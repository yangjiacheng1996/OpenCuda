#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 2.3 · compare_mineru.py —— MinerU VLM A(官方) vs B(OpenCuda) 严格对照。

判据（对齐 SA-0093 compare_llm.py + tolerance.json）：
  * token 序列：**主判据** exact（贪心固定种子；漂移则记首个分歧步 + 量化归因）；
  * 首步 logits：**次判据** numeric —— bf16 LLM 无现成条目（tolerance.json 注明
    「数据驱动，不提前造」），**借用** models.llm_greedy_inference_fp16.logits
    （rtol=1e-2/atol=1e-1，恰 = cublas_lt_gemm.bf16）；本跑 = 首个 bf16 LLM 数据点；
  * 钩子：B 侧 bf16 GEMM / conv Δ>0 = 我们的内核真在算（命脉激活证据）。
"""
from __future__ import annotations
import argparse, json, os
import numpy as np

def load_json(p):
    with open(p, encoding="utf-8") as fh: return json.load(fh)

def compare_tier(ref, got, rtol, atol):
    diff = np.abs(got - ref)
    bound = atol + rtol * np.abs(ref)
    viol = int((diff > bound).sum())
    return {"max_abs": float(diff.max()) if diff.size else 0.0,
            "n_elements": int(diff.size), "n_violations": viol,
            "verdict": "PASS" if viol == 0 else "FAIL"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-dir", required=True)
    ap.add_argument("--b-dir", required=True)
    ap.add_argument("--tolerance-json", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tol = load_json(args.tolerance_json)
    # bf16 正式档（2026-12-18 建档：E2E 数据驱动，触发条件成熟 —— fp16 档 derivation
    # 明载「bf16 无实测数据不建条目」；E2E MinerU+Qwen3.5 数据点后建档）
    tier = tol["models"]["llm_greedy_inference_bf16"]["logits"]
    rtol, atol = tier["rtol"], tier["atol"]

    A = load_json(os.path.join(args.a_dir, "A_result.json"))
    B = load_json(os.path.join(args.b_dir, "B_result.json"))

    out = {"schema": "opencuda/phase23-mineru-compare/v1",
           "tier": {"source": "models.llm_greedy_inference_bf16.logits（正式档，2026-12-18 建档）",
                    "borrowed": False, "rtol": rtol, "atol": atol},
           "pages": []}

    n_tok_match = 0; n_text_match = 0; logits_all_pass = True
    for pa, pb in zip(A["pages"], B["pages"]):
        ta, tb = pa["generated_token_ids"], pb["generated_token_ids"]
        tok_match = ta == tb
        first_div = None
        if not tok_match:
            for i in range(min(len(ta), len(tb))):
                if ta[i] != tb[i]: first_div = i; break
            if first_div is None: first_div = min(len(ta), len(tb))
        n_tok_match += int(tok_match)
        text_match = pa["generated_text"] == pb["generated_text"]
        n_text_match += int(text_match)

        # 首步 logits 对照
        la_path = os.path.join(args.a_dir, pa["first_logits_bin"])
        lb_path = os.path.join(args.b_dir, pb["first_logits_bin"])
        lg = {}
        if pa["first_logits_bin"] and pb["first_logits_bin"] and os.path.isfile(la_path) and os.path.isfile(lb_path):
            la = np.fromfile(la_path, dtype=np.float32)
            lb = np.fromfile(lb_path, dtype=np.float32)
            if la.shape == lb.shape:
                cmp = compare_tier(la, lb, rtol, atol)
                cmp["bit_exact"] = bool(np.array_equal(la, lb))
                cmp["sha256_match"] = pa["first_logits_sha256"] == pb["first_logits_sha256"]
                logits_all_pass &= cmp["verdict"] == "PASS"
                lg = cmp
            else: lg = {"error": f"shape mismatch {la.shape} vs {lb.shape}"}
        else: lg = {"error": "logits bin 缺失"}

        out["pages"].append({
            "page_id": pa["page_id"], "image": pa["image"],
            "image_sha256_match": pa["image_sha256"] == pb["image_sha256"],
            "input_len_a": pa["input_len"], "input_len_b": pb["input_len"],
            "token_match": tok_match, "first_divergence": first_div,
            "a_n": len(ta), "b_n": len(tb),
            "text_match": text_match,
            "a_preview": pa["generated_text_preview"][:120],
            "b_preview": pb["generated_text_preview"][:120],
            "a_wall_ms": pa["wall_ms"], "b_wall_ms": pb["wall_ms"],
            "b_over_a": round(pb["wall_ms"] / pa["wall_ms"], 2) if pa["wall_ms"] else None,
            "first_logits": lg,
        })

    out["token_summary"] = {"n_pages": len(A["pages"]), "n_match": n_tok_match,
                            "all_match": n_tok_match == len(A["pages"])}
    out["text_summary"] = {"n_match": n_text_match, "all_match": n_text_match == len(A["pages"])}
    out["logits_summary"] = {"all_pass": logits_all_pass,
                             "max_abs_overall": max((p["first_logits"].get("max_abs", 0) for p in out["pages"]), default=0.0)}
    # 钩子（B 侧）
    out["b_hooks_delta"] = B["observability"]["delta"]
    out["b_hooks_available"] = B["observability"]["hooks_available_s1"]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False); fh.write("\n")

    # ── 摘要 ──
    print("=== 阶段 2.3 · MinerU VLM A(官方) vs B(OpenCuda) 对照摘要 ===")
    ts = out["token_summary"]; tx = out["text_summary"]; ls = out["logits_summary"]
    print(f"token 序列（主判据 exact）: {ts['n_match']}/{ts['n_pages']} 一致 {'✅' if ts['all_match'] else '❌ 有漂移'}")
    for p in out["pages"]:
        if not p["token_match"]:
            print(f"  drift: p{p['page_id']:02d} {p['image']} first_div={p['first_divergence']} A_n={p['a_n']} B_n={p['b_n']}")
    print(f"文本完全一致: {tx['n_match']}/{len(A['pages'])} {'✅' if tx['all_match'] else '❌'}")
    print(f"首步 logits（借用 rtol={rtol} atol={atol}）: max_abs={ls['max_abs_overall']:.3e} "
          f"判定={'全 PASS ✅' if ls['all_pass'] else '有 FAIL ❌'}")
    for p in out["pages"]:
        lg = p["first_logits"]
        if "max_abs" in lg:
            print(f"  p{p['page_id']:02d} {p['image']}: max_abs={lg['max_abs']:.3e} viol={lg['n_violations']} "
                  f"bit_exact={lg.get('bit_exact')} sha256_match={lg.get('sha256_match')} B/A={p['b_over_a']}×")
    print(f"\n钩子（B 侧，命脉激活证据）: hooks_available={out['b_hooks_available']}")
    for soname, d in out["b_hooks_delta"].items():
        nz = {k: v for k, v in d.items() if k != "reject_summary" and v}
        if nz: print(f"  {soname}: {nz}")
    print(f"\n详细 → {args.out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())