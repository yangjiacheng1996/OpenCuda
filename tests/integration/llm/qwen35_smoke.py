#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 2.3 · Qwen3.5-2B 冒烟测试：纯文本 Qwen3_5ForCausalLM 加载 + 显存 + 短生成。
   回答四个问题：① 纯文本类能否从 ConditionalGeneration checkpoint 加载（前缀映射）？
   ② 显存够不够（text-only ~3.75G vs ~5G 空闲）？③ Gated DeltaNet torch fallback 能跑吗？
   ④ 生成连贯吗？失败则给诊断（不崩）。"""
import os, sys, time, traceback
# 用法：qwen35_smoke.py <model_dir>（阶段 2.3 实测：~/phase23/models/Qwen3.5-2B）
if len(sys.argv) < 2:
    raise SystemExit("用法: qwen35_smoke.py <model_dir>")
MODEL = os.path.expanduser(sys.argv[1])

def main():
    import torch
    print(f"torch {torch.__version__} | cuda {torch.version.cuda}", flush=True)
    import transformers
    print(f"transformers {transformers.__version__}", flush=True)
    free, total = torch.cuda.mem_get_info()
    print(f"GPU 显存: free={free/1e9:.2f}GB total={total/1e9:.2f}GB", flush=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    print(f"tokenizer: {type(tok).__name__} | vocab={tok.vocab_size}", flush=True)

    # ① 试纯文本类加载（low_cpu_mem_usage 降峰值）
    print("\n=== 试 Qwen3_5ForCausalLM（纯文本）加载 ===", flush=True)
    try:
        from transformers import Qwen3_5ForCausalLM
        t0 = time.time()
        model = Qwen3_5ForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, low_cpu_mem_usage=True)
        print(f"  ✓ 加载成功 {time.time()-t0:.1f}s（CPU）", flush=True)
    except Exception as e:
        print(f"  ✗ Qwen3_5ForCausalLM 加载失败: {type(e).__name__}", flush=True)
        msg = str(e)
        print("  诊断（前 1500 字）:", flush=True)
        print(msg[:1500], flush=True)
        print("\n  → 需 weight 重映射（model.language_model.* → model.*）或改用全量类", flush=True)
        return 2

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  参数量: {n_params/1e9:.3f}B | dtype={next(model.parameters()).dtype}", flush=True)
    print(f"  config: layers={model.config.num_hidden_layers} hidden={model.config.hidden_size} vocab={model.config.vocab_size}", flush=True)
    lt = getattr(model.config, "layer_types", None)
    if lt:
        n_lin = sum(1 for x in lt if x == "linear_attention"); n_full = sum(1 for x in lt if x == "full_attention")
        print(f"  layer_types: linear_attention={n_lin} full_attention={n_full}", flush=True)

    # ② 移到 GPU + 显存
    print("\n=== 移到 GPU ===", flush=True)
    try:
        model = model.to("cuda:0").eval()
        torch.cuda.synchronize()
        alloc = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        print(f"  ✓ GPU 显存: allocated={alloc:.2f}GB reserved={reserved:.2f}GB", flush=True)
    except torch.cuda.OutOfMemoryError as e:
        print(f"  ✗ OOM: {e}", flush=True)
        print("  → 显存不足，需更短序列 / 卸载视觉 / CPU offload", flush=True)
        return 3

    # ③④ 短生成（验 Gated DeltaNet torch fallback + 连贯性）
    print("\n=== 短生成（16 token，验 DeltaNet fallback）===")
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    prompt = "用一句话介绍杭州。"
    try:
        msgs = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").to("cuda:0")
        print(f"  input_ids: {tuple(ids.input_ids.shape)}", flush=True)
        with torch.inference_mode():
            torch.cuda.synchronize(); t0 = time.perf_counter()
            out = model.generate(**ids, max_new_tokens=16, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
            torch.cuda.synchronize(); dt = time.perf_counter() - t0
        gen = tok.decode(out[0, ids.input_ids.shape[1]:], skip_special_tokens=True)
        print(f"  ✓ 生成 16 token 耗时 {dt*1e3:.0f}ms ({16/dt:.1f} tok/s)", flush=True)
        print(f"  输出: {gen!r}", flush=True)
        alloc2 = torch.cuda.memory_allocated() / 1e9
        peak = torch.cuda.max_memory_allocated() / 1e9
        print(f"  生成后显存: allocated={alloc2:.2f}GB peak={peak:.2f}GB", flush=True)
        print(f"\n=== SMOKE: {'PASS' if len(gen) > 0 else 'FAIL'} ===", flush=True)
        return 0
    except torch.cuda.OutOfMemoryError as e:
        print(f"  ✗ 生成 OOM: {e}", flush=True)
        print("  → 模型加载了但生成时显存不足（DeltaNet 状态/激活）", flush=True)
        return 4
    except Exception as e:
        print(f"  ✗ 生成失败: {type(e).__name__}: {e}", flush=True)
        traceback.print_exc()
        print("\n  → 可能 Gated DeltaNet torch fallback 有问题，或需 attn_implementation/特殊配置", flush=True)
        return 5

if __name__ == "__main__":
    raise SystemExit(main())