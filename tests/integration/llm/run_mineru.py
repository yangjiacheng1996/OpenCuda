#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 2.3 · run_mineru.py —— MinerU2.5-Pro-1.2B（Qwen2VL, bf16）VLM 贪心运行器。

目的：把 LLM 命脉验证从「纯文本 fp16 causal LM」扩展到「文档 VLM bf16」：
  * 视觉编码器（depth=32, embed=1280, patch=14）—— 全新 GEMM 形状（+ 可能 cudnn conv）；
  * 文本解码器（hidden=896, 24 层, lm_head→151936）—— bf16 GEMM；
  * bf16 dtype —— 激活 opencuda_*_gemm_bf16_launch_count（Qwen2.5 fp16 时代恒为 0 的面）。

方法论对齐 SA-0093 run_llm.py：贪心 + 固定种子 + 预热 + 钩子快照差值 + lib_evidence
（/proc/self/maps 实际加载路径 + sha256）+ 逐步 logits 落盘（fp32 .bin）。
A(官方库) / B(OpenCuda 库) 各跑一次 → 对比 token 序列 / 文本 / 首步 logits。

用法：
  python run_mineru.py --phase-tag A --model-dir <MinerU> --out-dir <runs/A> \
      --images-dir <test_images> [--max-new-tokens 256]
"""
from __future__ import annotations
import argparse, ctypes, hashlib, json, os, sys, time

SEED = 0
CARRIER_SONAMES = ["libcudart.so.13", "libcublas.so.13", "libcublasLt.so.13", "libcudnn.so.9"]

# MinerU 文档解析提示（与 mineru-vl-utils 的指令风格一致，触发 markdown 抽取）
PROMPT = ("Extract the document content from this image. "
          "Output the text as Markdown, preserving structure (headings, paragraphs, "
          "tables as Markdown tables, formulas as LaTeX where possible).")

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 22), b""): h.update(c)
    return h.hexdigest()

def sha256_bytes(b): return hashlib.sha256(b).hexdigest()

# ── 钩子读取（bf16 重点 + 全景；官方栈无钩子 → hooks_available=false）──────────
HOOK_CANDIDATES = {
    "libcublasLt.so.13": [
        "opencuda_gemm_half_launch_count", "opencuda_gemm_bf16_launch_count",
        "opencuda_gemm_half_gemv_count", "opencuda_gemm_fp32_launch_count",
        "opencuda_cublaslt_admit_local_count", "opencuda_cublaslt_admit_reject_count",
    ],
    "libcublas.so.13": [
        "opencuda_cublas_gemm_half_launch_count", "opencuda_cublas_gemm_bf16_launch_count",
        "opencuda_cublas_gemm_half_gemv_count",
        "opencuda_cublas_gemmex_admit_local_count", "opencuda_cublas_gemmex_admit_reject_count",
    ],
    "libcudnn.so.9": [
        "opencuda_cudnn_conv_own_count", "opencuda_cudnn_conv_forward_count",
        "opencuda_cudnn_conv_fail_count", "opencuda_cudnn_rebuild_ok_count",
    ],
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
    maps = _maps_paths()
    out["maps_paths"] = maps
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
        try:
            lib = ctypes.CDLL(p, mode=os.RTLD_NOW | os.RTLD_LOCAL)
        except OSError as e:
            out["counts"][soname] = {"error": str(e)}; continue
        c = {}
        for nm in names:
            fn = getattr(lib, nm, None)
            if fn is None: continue
            fn.restype = ctypes.c_ulonglong
            try: c[nm.replace("opencuda_", "")] = int(fn())
            except Exception: pass
        if c: out["hooks_available"] = True
        out["counts"][soname] = c
    # reject summary（字符串钩子）
    for soname, nm in [("libcublasLt.so.13", "opencuda_cublaslt_admit_reject_summary")]:
        p = _pick(maps.get(soname, []))
        if not p: continue
        try:
            lib = ctypes.CDLL(p, mode=os.RTLD_NOW | os.RTLD_LOCAL)
            fn = getattr(lib, nm, None)
            if fn is not None:
                fn.restype = ctypes.c_char_p
                raw = fn()
                out["counts"].setdefault(soname, {})["reject_summary"] = raw.decode("utf-8", "replace") if raw else ""
        except Exception: pass
    return out

# ── 主流程 ──────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase-tag", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--save-first-logits", type=int, default=1)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t_start = time.time()

    import torch
    import transformers
    from PIL import Image
    from transformers import Qwen2VLForConditionalGeneration, AutoImageProcessor, AutoTokenizer

    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False

    # ── 模型 + processor（bf16，与 config 一致）──
    t0 = time.time()
    # v5.27.0：AutoProcessor/Qwen2VLProcessor 撞 video_processor=None 校验 bug
    #   （VIDEO_PROCESSOR_MAPPING._extra_content）且 Qwen2VLVideoProcessor 硬要 torchvision。
    #   MinerU 只做图像解析 → 绕过 processor，用 tokenizer.apply_chat_template +
    #   image_processor 手动构造输入（probe_manual_inputs.py 已验证）。
    image_processor = AutoImageProcessor.from_pretrained(args.model_dir)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    try:
        model = Qwen2VLForConditionalGeneration.from_pretrained(args.model_dir, dtype=torch.bfloat16)
    except TypeError:
        model = Qwen2VLForConditionalGeneration.from_pretrained(args.model_dir, torch_dtype=torch.bfloat16)
    model = model.to("cuda:0").eval()
    load_s = time.time() - t0
    dev = model.device
    model_dtype = torch.bfloat16

    images = sorted(f for f in os.listdir(args.images_dir) if f.lower().endswith(".png"))
    print(f"[{args.phase_tag}] 加载 {load_s:.1f}s | 图像 {len(images)} 张 | dtype=bf16", flush=True)

    # ── 预热（触发惰性初始化，不计入计量）──
    def build_inputs(img_path):
        """手动构造（绕过 Qwen2VLProcessor）：tokenizer.apply_chat_template 插占位
        → image_processor 出 pixel_values/image_grid_thw → 把单个 <|image_pad|> 展开成
        grid.prod()//merge_size² 个 → tokenize → 组装。probe_manual_inputs.py 已验证。"""
        img = Image.open(img_path).convert("RGB")
        uri = "file://" + os.path.abspath(img_path)
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": uri},
            {"type": "text", "text": PROMPT},
        ]}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ii = image_processor(images=img, return_tensors="pt")
        merge_length = image_processor.merge_size ** 2
        n_img_tokens = int(ii["image_grid_thw"][0].prod().item()) // merge_length
        text = text.replace("<|image_pad|>", "<|image_pad|>" * n_img_tokens, 1)
        enc = tok(text, return_tensors="pt")
        # mm_token_type_ids（v5 Qwen2VL M-RoPE 必需；复刻 processor.create_mm_token_type_ids：
        #   Qwen2VL 不覆写 image_token_ids → 只标 <|image_pad|>=1，其余 0；纯图像无 video/audio）
        image_pad_id = tok.convert_tokens_to_ids("<|image_pad|>")
        mm = torch.zeros_like(enc["input_ids"])
        mm[enc["input_ids"] == image_pad_id] = 1
        inputs = {
            "input_ids": enc["input_ids"].to(dev),
            "attention_mask": enc["attention_mask"].to(dev),
            "pixel_values": ii["pixel_values"].to(dev).to(model_dtype),
            "image_grid_thw": ii["image_grid_thw"].to(dev),
            "mm_token_type_ids": mm.to(dev),
        }
        return inputs, img

    warm_path = os.path.join(args.images_dir, images[0])
    with torch.inference_mode():
        wi, _ = build_inputs(warm_path)
        _ = model.generate(**wi, max_new_tokens=8, do_sample=False)
    torch.cuda.synchronize()
    del wi
    print(f"[{args.phase_tag}] 预热完成", flush=True)

    # ── 钩子快照 S0 ──
    obs_s0 = read_observability()

    # ── 计量：每页贪心抽取 ──
    results = []
    for pi, fn in enumerate(images):
        path = os.path.join(args.images_dir, fn)
        psha = sha256_file(path)
        inputs, img = build_inputs(path)
        in_len = int(inputs["input_ids"].shape[1])
        with torch.inference_mode():
            torch.cuda.synchronize(); t_p = time.perf_counter()
            # 首步 logits（手动 prefill forward，= generate 第 0 步）
            first_logits = None
            if args.save_first_logits:
                fwd = model(**inputs)
                first_logits = fwd.logits[0, -1].float().detach().cpu()
                del fwd
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
            torch.cuda.synchronize(); dt = time.perf_counter() - t_p
        gen_ids = out[0, in_len:].tolist()
        gen_text = tok.decode(out[0, in_len:], skip_special_tokens=True)
        # 首步 logits 落盘
        logits_bin = ""
        if first_logits is not None:
            logits_bin = f"{args.phase_tag}_p{pi:02d}_first_logits.bin"
            with open(os.path.join(args.out_dir, logits_bin), "wb") as fh:
                fh.write(first_logits.numpy().tobytes())
        results.append({
            "page_id": pi, "image": fn, "image_sha256": psha, "input_len": in_len,
            "generated_token_ids": gen_ids, "generated_n": len(gen_ids),
            "generated_text": gen_text, "generated_text_preview": gen_text[:300],
            "wall_ms": round(dt * 1e3, 1), "tok_per_s": round(len(gen_ids) / dt, 1) if dt > 0 else None,
            "first_logits_bin": logits_bin,
            "first_logits_sha256": sha256_file(os.path.join(args.out_dir, logits_bin)) if logits_bin else "",
        })
        print(f"[{args.phase_tag}] p{pi:02d} {fn} in={in_len} gen={len(gen_ids)} "
              f"{dt*1e3:.0f}ms | {gen_text[:60]!r}", flush=True)
        del inputs, img, out, gen_ids, gen_text

    # ── 钩子快照 S1 + 差值 ──
    obs_s1 = read_observability()
    delta = {}
    for soname in CARRIER_SONAMES:
        s0 = obs_s0["counts"].get(soname, {}); s1 = obs_s1["counts"].get(soname, {})
        d = {}
        for k in set(list(s0.keys()) + list(s1.keys())):
            if k == "reject_summary": continue
            try: d[k] = int(s1.get(k, 0)) - int(s0.get(k, 0))
            except (TypeError, ValueError): pass
        if d: delta[soname] = d
        if "reject_summary" in s1: delta.setdefault(soname, {})["reject_summary"] = s1["reject_summary"]

    result = {
        "schema": "opencuda/phase23-mineru-run/v1",
        "phase_tag": args.phase_tag, "wall_s": round(time.time() - t_start, 1),
        "model_load_s": round(load_s, 1), "model_dir": args.model_dir, "dtype": "bf16", "seed": SEED,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "python": sys.version.split()[0], "cuda": torch.version.cuda,
                     "device": torch.cuda.get_device_name(0)},
        "config": {"model_type": model.config.model_type, "hidden_size": model.config.hidden_size,
                   "vocab_size": model.config.vocab_size,
                   "vision_depth": getattr(model.config.vision_config, "depth", None),
                   "vision_embed": getattr(model.config.vision_config, "embed_dim", None)},
        "prompt_sha256": sha256_bytes(PROMPT.encode()),
        "pages": results,
        "observability": {"hooks_available_s0": obs_s0["hooks_available"],
                          "hooks_available_s1": obs_s1["hooks_available"],
                          "s1_counts": obs_s1["counts"], "delta": delta,
                          "lib_evidence_s1": obs_s1["lib_evidence"]},
    }
    out_json = os.path.join(args.out_dir, f"{args.phase_tag}_result.json")
    with open(out_json, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False); fh.write("\n")
    print(f"[{args.phase_tag}] result → {out_json}", flush=True)
    print(f"[{args.phase_tag}] 钩子差值（计量区）:", flush=True)
    for soname, d in delta.items():
        nz = {k: v for k, v in d.items() if k != "reject_summary" and v}
        print(f"  {soname}: {nz}", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())