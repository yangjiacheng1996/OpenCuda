#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 2.3 · run_qwen35.py —— Qwen3.5-2B（Gated DeltaNet 混合架构, bf16）文本贪心运行器。

命脉考验面（vs MinerU 视觉 / Qwen2.5 fp16）：
  * 18 层 Gated DeltaNet（linear_attn.in_proj_qkv 等 GEMM，torch fallback 走 cublas）；
  * 6 层 Gated Attention（attention GEMM + torch SDPA 范围外）；
  * **248320 词表 lm_head**（2048→248320 巨大 N GEMM，tie_word_embeddings）；
  * MLP gate/up/down（2048→6144）；
  * 全 bf16 → opencuda_*_gemm_bf16_launch_count 主路径。

方法论对齐 SA-0093/run_mineru：贪心 + 固定种子 + 预热 + 钩子快照差值 + lib_evidence
+ 首步 logits 落盘。A(官方)/B(OpenCuda) 各跑 → 对比 token / 文本 / logits。

用法：
  python run_qwen35.py --phase-tag A --model-dir <Qwen3.5-2B> --out-dir <runs/q35A>
"""
from __future__ import annotations
import argparse, ctypes, hashlib, json, os, sys, time

SEED = 0
CARRIER_SONAMES = ["libcudart.so.13", "libcublas.so.13", "libcublasLt.so.13", "libcudnn.so.9"]

# 8 prompt（中英/长短/代码/数学混合 —— 验不同序列下的 GEMM 形状）
PROMPTS = [
    ("zh_short", "用一句话介绍杭州。"),
    ("zh_long", "人工智能是当今科技领域最热门的研究方向之一，它涵盖了机器学习、深度学习、自然语言处理等多个子领域。近年来，大语言模型取得了令人瞩目的进展，能够完成对话、写作、代码生成等多种任务。请简要说明其意义。"),
    ("en_short", "What is the capital of France?"),
    ("en_long", "The theory of relativity fundamentally changed our understanding of space and time. Please explain its significance in simple terms."),
    ("code", "Write a Python function that checks whether a word is a palindrome."),
    ("math", "计算 37 乘以 48 的结果是："),
    ("zh_en_mix", "解释一下 transformer 架构中 self-attention 的作用。"),
    ("ultra_short", "你好"),
]

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 22), b""): h.update(c)
    return h.hexdigest()

def sha256_bytes(b): return hashlib.sha256(b).hexdigest()

HOOK_CANDIDATES = {
    "libcublasLt.so.13": ["opencuda_gemm_half_launch_count", "opencuda_gemm_bf16_launch_count",
        "opencuda_gemm_half_gemv_count", "opencuda_cublaslt_admit_local_count",
        "opencuda_cublaslt_admit_reject_count"],
    "libcublas.so.13": ["opencuda_cublas_gemm_half_launch_count", "opencuda_cublas_gemm_bf16_launch_count",
        "opencuda_cublas_gemm_half_gemv_count", "opencuda_cublas_gemmex_admit_local_count",
        "opencuda_cublas_gemmex_admit_reject_count"],
    "libcudnn.so.9": ["opencuda_cudnn_conv_own_count", "opencuda_cudnn_conv_forward_count",
        "opencuda_cudnn_conv_fail_count"],
}

def _maps_paths():
    found = {s: [] for s in CARRIER_SONAMES}
    try:
        with open("/proc/self/maps") as fh:
            for line in fh:
                for s in CARRIER_SONAMES:
                    if s in line:
                        p = line.rstrip("\n").split(" ")[-1]
                        if p.startswith("/") and p not in found[s]: found[s].append(p)
    except OSError: pass
    return found

def _pick(paths):
    for p in paths:
        if "site-packages" in p: return p
    return paths[0] if paths else None

def read_observability():
    out = {"hooks_available": False, "counts": {}, "lib_evidence": {}}
    maps = _maps_paths(); out["maps_paths"] = maps
    ev = {}
    for s, paths in maps.items():
        rows = []
        for p in paths:
            try: rows.append({"path": p, "sha256": sha256_file(p)})
            except OSError as e: rows.append({"path": p, "error": str(e)})
        if rows: ev[s] = rows
    out["lib_evidence"] = ev
    for soname, names in HOOK_CANDIDATES.items():
        p = _pick(maps.get(soname, []))
        if not p: continue
        try: lib = ctypes.CDLL(p, mode=os.RTLD_NOW | os.RTLD_LOCAL)
        except OSError as e: out["counts"][soname] = {"error": str(e)}; continue
        c = {}
        for nm in names:
            fn = getattr(lib, nm, None)
            if fn is None: continue
            fn.restype = ctypes.c_ulonglong
            try: c[nm.replace("opencuda_", "")] = int(fn())
            except Exception: pass
        if c: out["hooks_available"] = True
        out["counts"][soname] = c
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase-tag", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t_start = time.time()

    import torch
    import transformers
    from transformers import Qwen3_5ForCausalLM, AutoTokenizer

    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = Qwen3_5ForCausalLM.from_pretrained(args.model_dir, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model = model.to("cuda:0").eval()
    dev = model.device
    load_s = time.time() - t0
    cfg = model.config
    print(f"[{args.phase_tag}] 加载 {load_s:.1f}s | params={sum(p.numel() for p in model.parameters())/1e9:.3f}B | bf16", flush=True)

    # 预热
    with torch.inference_mode():
        wtxt = tok.apply_chat_template([{"role": "user", "content": "Hi"}], tokenize=False, add_generation_prompt=True)
        wids = tok(wtxt, return_tensors="pt").input_ids.to(dev)
        _ = model.generate(**{"input_ids": wids}, max_new_tokens=4, do_sample=False)
    torch.cuda.synchronize(); del wids
    print(f"[{args.phase_tag}] 预热完成", flush=True)

    obs_s0 = read_observability()

    results = []
    for pi, (cat, prompt) in enumerate(PROMPTS):
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").input_ids.to(dev)
        in_len = int(ids.shape[1])
        with torch.inference_mode():
            torch.cuda.synchronize(); t_p = time.perf_counter()
            first_logits = None
            fwd = model(input_ids=ids)
            first_logits = fwd.logits[0, -1].float().detach().cpu()
            del fwd
            out = model.generate(input_ids=ids, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
            torch.cuda.synchronize(); dt = time.perf_counter() - t_p
        gen_ids = out[0, in_len:].tolist()
        gen_text = tok.decode(out[0, in_len:], skip_special_tokens=True)
        logits_bin = ""
        if first_logits is not None:
            logits_bin = f"{args.phase_tag}_p{pi:02d}_first_logits.bin"
            with open(os.path.join(args.out_dir, logits_bin), "wb") as fh:
                fh.write(first_logits.numpy().tobytes())
        results.append({
            "prompt_id": pi, "category": cat, "prompt_sha256": sha256_bytes(prompt.encode()),
            "input_ids_sha256": sha256_bytes(ids.cpu().numpy().tobytes()), "input_len": in_len,
            "generated_token_ids": gen_ids, "generated_n": len(gen_ids),
            "generated_text": gen_text, "generated_text_preview": gen_text[:200],
            "wall_ms": round(dt * 1e3, 1), "tok_per_s": round(len(gen_ids) / dt, 1) if dt > 0 else None,
            "first_logits_bin": logits_bin,
            "first_logits_sha256": sha256_file(os.path.join(args.out_dir, logits_bin)) if logits_bin else "",
        })
        print(f"[{args.phase_tag}] p{pi:02d} ({cat}) in={in_len} gen={len(gen_ids)} {dt*1e3:.0f}ms | {gen_text[:50]!r}", flush=True)
        del ids, out

    obs_s1 = read_observability()
    delta = {}
    for soname in CARRIER_SONAMES:
        s0 = obs_s0["counts"].get(soname, {}); s1 = obs_s1["counts"].get(soname, {})
        d = {}
        for k in set(list(s0.keys()) + list(s1.keys())):
            try: d[k] = int(s1.get(k, 0)) - int(s0.get(k, 0))
            except (TypeError, ValueError): pass
        if d: delta[soname] = d

    result = {
        "schema": "opencuda/phase23-qwen35-run/v1",
        "phase_tag": args.phase_tag, "wall_s": round(time.time() - t_start, 1),
        "model_load_s": round(load_s, 1), "model_dir": args.model_dir, "dtype": "bf16", "seed": SEED,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "python": sys.version.split()[0], "cuda": torch.version.cuda,
                     "device": torch.cuda.get_device_name(0)},
        "config": {"model_type": cfg.model_type, "hidden_size": cfg.hidden_size,
                   "vocab_size": cfg.vocab_size, "num_hidden_layers": cfg.num_hidden_layers,
                   "layer_types_linear": sum(1 for x in getattr(cfg, "layer_types", []) if x == "linear_attention"),
                   "layer_types_full": sum(1 for x in getattr(cfg, "layer_types", []) if x == "full_attention")},
        "prompts": results,
        "observability": {"hooks_available_s1": obs_s1["hooks_available"],
                          "s1_counts": obs_s1["counts"], "delta": delta,
                          "lib_evidence_s1": obs_s1["lib_evidence"]},
        "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }
    out_json = os.path.join(args.out_dir, f"{args.phase_tag}_result.json")
    with open(out_json, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False); fh.write("\n")
    print(f"[{args.phase_tag}] result → {out_json}", flush=True)
    print(f"[{args.phase_tag}] 钩子差值（计量区）:", flush=True)
    for soname, d in delta.items():
        nz = {k: v for k, v in d.items() if v}
        if nz: print(f"  {soname}: {nz}", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())