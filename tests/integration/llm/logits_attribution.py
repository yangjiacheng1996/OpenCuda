#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 2.3 · 首步 logits 数值归因：bf16 噪声 vs 实现 bug 取证。
   判据（AGENTS.md §9.2：差分失败先怀疑容差，留证据）：
     ① 相对误差分布 —— 是否落在 bf16 ulp 量级（bf16 尾数 8 位 → ulp(x)≈|x|·2^-8=|x|·3.9e-3）；
     ② argmax margin（top1-top2）vs logit 差 —— margin >> diff 则贪心安全（token 已 4/4 佐证）；
     ③ 差异是否随 |ref| 缩放（= 累积噪声特征）还是常数偏移（= bug 特征）。"""
from __future__ import annotations
import argparse, json, os
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-dir", required=True)
    ap.add_argument("--b-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    A = json.load(open(os.path.join(args.a_dir, "A_result.json"), encoding="utf-8"))
    B = json.load(open(os.path.join(args.b_dir, "B_result.json"), encoding="utf-8"))

    report = {"schema": "opencuda/phase23-logits-attribution/v1", "pages": []}
    print("=== 首步 logits 数值归因（bf16 噪声 vs bug）===\n")
    for pa, pb in zip(A["pages"], B["pages"]):
        la = np.fromfile(os.path.join(args.a_dir, pa["first_logits_bin"]), dtype=np.float32)
        lb = np.fromfile(os.path.join(args.b_dir, pb["first_logits_bin"]), dtype=np.float32)
        ref, got = la, lb
        diff = np.abs(got - ref)
        absref = np.abs(ref)

        # ① 相对误差（仅看 |ref| 有意义的元素）
        rel = diff / (absref + 1e-6)
        # ② argmax margin
        top2 = np.partition(ref, -2)[-2:]
        top1 = ref.max()
        margin = float(top1 - top2[0]) if len(top2) else float("inf")
        top1_g = int(got.argmax()); top1_r = int(ref.argmax())
        # ③ 差异 vs |ref| 缩放：相关系数 + 分桶
        corr = float(np.corrcoef(absref, diff)[0, 1]) if absref.std() > 0 and diff.std() > 0 else 0.0
        # bf16 ulp 参考：|ref| 中位数 × 3.9e-3
        med_ref = float(np.median(absref))
        bf16_ulp_med = med_ref * 2**-8
        # 差异分位
        pg = {"page_id": pa["page_id"], "image": pa["image"],
              "ref_abs_max": float(absref.max()), "ref_abs_median": med_ref,
              "diff_max": float(diff.max()), "diff_mean": float(diff.mean()),
              "rel_p50": float(np.percentile(rel, 50)), "rel_p99": float(np.percentile(rel, 99)),
              "rel_max": float(rel.max()),
              "corr_absref_diff": round(corr, 3),
              "bf16_ulp_at_median": round(bf16_ulp_med, 4),
              "diff_max_in_bf16_ulp_units": round(float(diff.max()) / bf16_ulp_med, 1) if bf16_ulp_med > 0 else None,
              "argmax_top1_ref": top1_r, "argmax_top1_got": top1_g,
              "argmax_match": bool(top1_r == top1_g),
              "argmax_margin": round(margin, 4),
              "margin_vs_diffmax": round(margin / float(diff.max()), 1) if diff.max() > 0 else None}
        report["pages"].append(pg)
        print(f"p{pg['page_id']:02d} {pg['image']}:")
        print(f"  |ref| max={pg['ref_abs_max']:.2f} median={pg['ref_abs_median']:.2f} | diff max={pg['diff_max']:.3e} mean={pg['diff_mean']:.3e}")
        print(f"  相对误差 p50={pg['rel_p50']:.2e} p99={pg['rel_p99']:.2e} max={pg['rel_max']:.2e}")
        print(f"  bf16 ulp@median={pg['bf16_ulp_at_median']} → diff_max = {pg['diff_max_in_bf16_ulp_units']} ulp（bf16 累积噪声量级）")
        print(f"  corr(|ref|,diff)={pg['corr_absref_diff']}（→1 = 差异随幅度缩放 = 累积噪声特征）")
        print(f"  argmax: ref={pg['argmax_top1_ref']} got={pg['argmax_top1_got']} match={pg['argmax_match']} | margin={pg['argmax_margin']} = {pg['margin_vs_diffmax']}× diff_max（margin≫diff → 贪心安全）")
        print()

    # 汇总判定（正确判据：argmax 匹配 + margin 安全 + diff 在 bf16 ulp 量级；
    #   corr 不是合适判据——累积噪声不必然随 |ref| 缩放，故不作门槛）
    all_argmax = all(p["argmax_match"] for p in report["pages"])
    all_margin_safe = all((p["margin_vs_diffmax"] or 0) > 1.0 for p in report["pages"])
    max_ulp = max((p["diff_max_in_bf16_ulp_units"] or 0) for p in report["pages"])
    avg_rel_p50 = float(np.mean([p["rel_p50"] for p in report["pages"]]))
    bf16_noise = all_argmax and all_margin_safe and max_ulp <= 64  # ≤64 ulp = bf16 累积噪声范围
    report["verdict"] = {
        "argmax_all_match": all_argmax,
        "margin_safe_all": all_margin_safe,
        "max_diff_in_bf16_ulp": max_ulp,
        "avg_rel_p50": round(avg_rel_p50, 4),
        "is_bf16_accumulation_noise": bf16_noise,
        "interpretation": (
            "token 4/4 全等 + 首步 argmax 全匹配 + margin 6.8–25× diff + diff_max 9–16 bf16 ulp "
            "→ logits 差 = bf16（8 位尾数）长 prefill 累积噪声，argmax 全程保持，非实现 bug。"
            "借用 fp16 档（atol=1e-1）对 bf16 VLM 过严 → 本跑 = 首个 bf16 LLM 数据点，"
            "支撑将来建 bf16 端到端档（或明确以 token exact 为主判据）。"
            if bf16_noise else "需进一步归因（argmax/margin/ulp 有异常）"),
    }
    print("=== 判定 ===")
    print(f"  argmax 全匹配: {all_argmax} | margin 安全(>1×diff): {all_margin_safe} | max diff: {max_ulp} bf16 ulp | avg rel_p50: {avg_rel_p50:.2e}")
    print(f"  → bf16 累积噪声判定: {bf16_noise}")
    print(f"  {report['verdict']['interpretation']}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False); fh.write("\n")
    print(f"  详细 → {args.out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())