#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""B vs B2 确定性核查：同一 OpenCuda 库两次独立运行 → token + logits sha256 + 钩子差值必须逐位一致。
   一致 = 我们的内核确定 → A/B 漂移 = 系统性累积序差（官方 vs 我们 GEMM），非不稳定/非 bug。
   阶段 2.3 实测（2026-12-11，Qwen3.5-2B bf16）：PASS（B2==B 逐位，周报 §7.47）。

   ⚠️ 只比内容 sha256 —— 不比 first_logits_bin 文件名（带 phase_tag 前缀，B_/B2_ legitimately 不同；
      第一版检查脚本就栽在这里，误报 FAIL）。

用法：check_q35_determinism.py <dir_B> <dir_B2>
   各目录含且仅含一个 run_qwen35.py 产出的 *_result.json（自动探测）。"""
import glob, json, os, sys


def load(d):
    d = os.path.expanduser(d)
    cands = sorted(glob.glob(os.path.join(d, "*_result.json")))
    if len(cands) != 1:
        raise SystemExit(f"{d}: 应有且仅有 1 个 *_result.json，实有 {len(cands)}")
    with open(cands[0], encoding="utf-8") as fh:
        return json.load(fh)


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    B, B2 = load(sys.argv[1]), load(sys.argv[2])
    tok_ok = True; logits_ok = True; hooks_ok = True
    print("=== B vs B2 逐 prompt 确定性 ===")
    for pb, pb2 in zip(B["prompts"], B2["prompts"]):
        t = pb["generated_token_ids"] == pb2["generated_token_ids"]
        l = pb["first_logits_sha256"] == pb2["first_logits_sha256"]
        tok_ok &= t; logits_ok &= l
        print(f"  p{pb['prompt_id']:02d} {pb['category']:12s} tokens {'✅' if t else '❌'} "
              f"logits_sha256 {'✅' if l else '❌'} (n={pb['generated_n']})")
    hb = B["observability"]["delta"]; hb2 = B2["observability"]["delta"]
    for soname in hb:
        if hb.get(soname) != hb2.get(soname):
            hooks_ok = False
            print(f"  钩子 {soname} 不一致: B={hb.get(soname)} B2={hb2.get(soname)}")
    print(f"\n=== 判定 ===")
    print(f"  token 逐位一致: {tok_ok} | logits sha256 一致: {logits_ok} | 钩子差值一致: {hooks_ok}")
    verdict = tok_ok and logits_ok and hooks_ok
    print(f"  → DETERMINISM: {'PASS ✅（B2==B 逐位，A/B 漂移=系统性累积序差，非不稳定）' if verdict else 'FAIL ❌（存在非确定性，需查）'}")
    return 0 if verdict else 1


if __name__ == "__main__":
    raise SystemExit(main())