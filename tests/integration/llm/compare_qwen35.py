#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 2.3 · compare_qwen35.py —— Qwen3.5-2B A(官方) vs B(OpenCuda) 严格对照。
   主判据 token exact；次判据首步 logits（借用 fp16 档，bf16 首个文本数据点）；钩子 Δ。"""
from __future__ import annotations
import argparse, json, os
import numpy as np

def load_json(p):
    with open(p, encoding="utf-8") as fh: return json.load(fh)

def compare_tier(ref, got, rtol, atol):
    diff = np.abs(got - ref); bound = atol + rtol * np.abs(ref)
    viol = int((diff > bound).sum())
    return {"max_abs": float(diff.max()) if diff.size else 0.0, "n_elements": int(diff.size),
            "n_violations": viol, "verdict": "PASS" if viol == 0 else "FAIL"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-dir", required=True); ap.add_argument("--b-dir", required=True)
    ap.add_argument("--tolerance-json", required=True); ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tol = load_json(args.tolerance_json)
    # bf16 正式档（2026-12-18 建档：E2E 数据驱动，触发条件成熟）
    tier = tol["models"]["llm_greedy_inference_bf16"]["logits"]
    rtol, atol = tier["rtol"], tier["atol"]
    A = load_json(os.path.join(args.a_dir, "A_result.json"))
    B = load_json(os.path.join(args.b_dir, "B_result.json"))

    out = {"schema": "opencuda/phase23-qwen35-compare/v1",
           "tier": {"source": "models.llm_greedy_inference_bf16.logits（正式档，2026-12-18 建档）",
                    "borrowed": False, "rtol": rtol, "atol": atol}, "prompts": []}
    n_tok = 0; n_text = 0; logits_pass = True
    for pa, pb in zip(A["prompts"], B["prompts"]):
        ta, tb = pa["generated_token_ids"], pb["generated_token_ids"]
        tok_match = ta == tb; first_div = None
        if not tok_match:
            for i in range(min(len(ta), len(tb))):
                if ta[i] != tb[i]: first_div = i; break
            if first_div is None: first_div = min(len(ta), len(tb))
        n_tok += int(tok_match)
        text_match = pa["generated_text"] == pb["generated_text"]; n_text += int(text_match)
        lg = {}
        la_p = os.path.join(args.a_dir, pa["first_logits_bin"]); lb_p = os.path.join(args.b_dir, pb["first_logits_bin"])
        if pa["first_logits_bin"] and pb["first_logits_bin"] and os.path.isfile(la_p) and os.path.isfile(lb_p):
            la = np.fromfile(la_p, dtype=np.float32); lb = np.fromfile(lb_p, dtype=np.float32)
            if la.shape == lb.shape:
                c = compare_tier(la, lb, rtol, atol); c["bit_exact"] = bool(np.array_equal(la, lb))
                c["sha256_match"] = pa["first_logits_sha256"] == pb["first_logits_sha256"]
                # argmax margin
                top1 = la.max(); top2 = np.partition(la, -2)[-2]; margin = float(top1 - top2)
                c["argmax_match"] = bool(la.argmax() == lb.argmax()); c["argmax_margin"] = round(margin, 4)
                c["margin_vs_diffmax"] = round(margin / float(np.abs(lb-la).max()), 1) if np.abs(lb-la).max() > 0 else None
                logits_pass &= c["verdict"] == "PASS"; lg = c
            else: lg = {"error": f"shape {la.shape} vs {lb.shape}"}
        out["prompts"].append({
            "prompt_id": pa["prompt_id"], "category": pa["category"],
            "token_match": tok_match, "first_divergence": first_div, "a_n": len(ta), "b_n": len(tb),
            "text_match": text_match, "a_preview": pa["generated_text_preview"][:100],
            "b_preview": pb["generated_text_preview"][:100],
            "a_wall_ms": pa["wall_ms"], "b_wall_ms": pb["wall_ms"],
            "b_over_a": round(pb["wall_ms"]/pa["wall_ms"], 2) if pa["wall_ms"] else None,
            "first_logits": lg})
    out["token_summary"] = {"n": len(A["prompts"]), "match": n_tok, "all_match": n_tok == len(A["prompts"])}
    out["text_summary"] = {"match": n_text, "all_match": n_text == len(A["prompts"])}
    out["logits_summary"] = {"all_pass": logits_pass,
        "max_abs": max((p["first_logits"].get("max_abs", 0) for p in out["prompts"]), default=0.0)}
    out["b_hooks_delta"] = B["observability"]["delta"]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False); fh.write("\n")

    print("=== 阶段 2.3 · Qwen3.5-2B A(官方) vs B(OpenCuda) 对照摘要 ===")
    ts = out["token_summary"]; tx = out["text_summary"]; ls = out["logits_summary"]
    print(f"token 序列（主判据 exact）: {ts['match']}/{ts['n']} 一致 {'✅' if ts['all_match'] else '⚠️ 有漂移'}")
    for p in out["prompts"]:
        flag = "✅" if p["token_match"] else "⚠️ drift"
        print(f"  p{p['prompt_id']:02d} {p['category']:12s} {flag} A_n={p['a_n']} B_n={p['b_n']}"
              + (f" first_div={p['first_divergence']}" if not p["token_match"] else "")
              + f" B/A={p['b_over_a']}×")
        if not p["token_match"]:
            print(f"      A: {p['a_preview'][:80]!r}")
            print(f"      B: {p['b_preview'][:80]!r}")
    print(f"文本一致: {tx['match']}/{len(A['prompts'])} | 首步 logits（借用 rtol={rtol} atol={atol}）: max_abs={ls['max_abs']:.3e} {'全PASS✅' if ls['all_pass'] else '有FAIL（bf16 噪声，看 argmax）'}")
    for p in out["prompts"]:
        lg = p["first_logits"]
        if "argmax_match" in lg:
            print(f"  p{p['prompt_id']:02d}: logits max_abs={lg['max_abs']:.3e} viol={lg['n_violations']} "
                  f"argmax_match={lg['argmax_match']} margin={lg['argmax_margin']}={lg['margin_vs_diffmax']}×diff bit_exact={lg.get('bit_exact')}")
    print(f"\n钩子（B 侧）:")
    for soname, d in out["b_hooks_delta"].items():
        nz = {k: v for k, v in d.items() if v}
        if nz: print(f"  {soname}: {nz}")
    print(f"\n详细 → {args.out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())