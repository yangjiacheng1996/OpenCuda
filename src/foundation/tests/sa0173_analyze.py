#!/usr/bin/env python3
"""SA-0173 — large-m GEMM microbench statistics (pure stdlib).

Reads a `sa0173_run_bigm.sh` run dir, parses the sa0173 probe logs (PGEMM
lines with m in the key), and produces per (family, m) statistics with the
SA-0172 significance methodology IMPORTED VERBATIM from sa0172_analyze
(welch: pooled-sd rule + Welch t + Cohen's d — methodology identity with
SA-0172 by construction, not re-implementation).

Usage:
  python3 sa0173_analyze.py --rundir <run dir> [--out <stats.md>]
"""
import argparse
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sa0172_analyze import (  # methodology identity: same functions
    fmt,
    mean,
    median,
    read_lines,
    stdev,
    verdict_glyph,
    welch,
)

RX_GEMM = re.compile(
    r"^PGEMM (\S+) bf16 linear m=(\d+) n=(\d+) k=(\d+) "
    r"dev_us=([\d.]+) tflops=([\d.]+)")

FAMILIES = ["q_proj", "o_proj", "gate_up", "down", "lm_head"]
M_VALUES = [121, 512, 1024, 2048, 4096]


def parse_run(path):
    """One probe log -> {(family, m): (dev_us, tflops)}."""
    out = {}
    for ln in read_lines(path):
        m = RX_GEMM.match(ln)
        if m:
            fam = m.group(1)
            mv = int(m.group(2))
            out[(fam, mv)] = (float(m.group(5)), float(m.group(6)))
    return out


def load_run_dir(rundir):
    """-> data[stack][(family, m)] = [(idx, dev_us, tflops, temp_after)]."""
    data = {"official": {}, "full": {}}
    mpath = os.path.join(rundir, "manifest.tsv")
    for ln in read_lines(mpath):
        parts = ln.split("\t")
        if len(parts) != 7:
            continue
        kind, stack, idx, rc, dur_s, temp_after, log = parts
        if kind != "meas" or int(rc) != 0:
            continue
        vals = parse_run(log)
        t_after = float(temp_after) if temp_after else float("nan")
        slot = data.setdefault(stack, {})
        for key, (us, tf) in vals.items():
            slot.setdefault(key, []).append((int(idx), us, tf, t_after))
    return data


def build_report(rundir, data, tag=""):
    L = []
    ap = L.append
    ap("# SA-0173 · 大 m 形状 GEMM 微基准（统计分析报告）")
    ap("")
    ap(f"- run dir: `{rundir}`" + (f"  tag: `{tag}`" if tag else ""))
    n_off = len({i for v in data["official"].values() for i, *_ in v})
    n_full = len({i for v in data["full"].values() for i, *_ in v})
    ap(f"- measured runs: official={n_off} full={n_full}")
    ap("- 方法学 = SA-0172 逐字（sa0172_analyze.welch 导入）：交错 A/B + "
       "冷却 + N-run；判定 = 合并 stddev 规则（|Δ|>2·sd→SIGNAL / sd<|Δ|≤2·sd"
       "→WEAK / ≤sd→NOISE）+ Welch t + Cohen's d。")
    ap("")
    for fam in FAMILIES:
        rows = [mv for mv in M_VALUES
                if (fam, mv) in data["official"] and (fam, mv) in data["full"]]
        if not rows:
            continue
        ap(f"## {fam}")
        ap("")
        ap("| m | 官方 mean±sd (CV) µs | FULL mean±sd (CV) µs | 比值 F/O | "
           "Δ µs | 合并sd | d | t (df) | p | 判定 | 官方 TF | FULL TF |")
        ap("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for mv in rows:
            off = [us for _, us, _, _ in data["official"][(fam, mv)]]
            full = [us for _, us, _, _ in data["full"][(fam, mv)]]
            st = welch(full, off)  # diff = FULL - OFFICIAL
            tf_off = mean([tf for _, _, tf, _ in data["official"][(fam, mv)]])
            tf_full = mean([tf for _, _, tf, _ in data["full"][(fam, mv)]])
            ap(f"| {mv} | {fmt(st['m2'],1)}±{fmt(st['sd2'],1)} "
               f"({fmt(st['cv2']*100,1)}%) | {fmt(st['m1'],1)}±{fmt(st['sd1'],1)} "
               f"({fmt(st['cv1']*100,1)}%) | {fmt(st['ratio'],3)} | "
               f"{fmt(st['diff'],1)} | {fmt(st['pooled_sd'],1)} | {fmt(st['d'])} | "
               f"{fmt(st['t'])} ({fmt(st['df'],1)}) | {fmt(st['p'],4)} | "
               f"{verdict_glyph(st['verdict'])} | {fmt(tf_off,1)} | {fmt(tf_full,1)} |")
        ap("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rundir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    rundir = os.path.abspath(args.rundir)
    if not os.path.isdir(rundir):
        print(f"rundir not found: {rundir}", file=sys.stderr)
        return 2
    data = load_run_dir(rundir)
    report = build_report(rundir, data, args.tag)
    out = args.out or os.path.join(rundir, "bigm_stats.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    print(report)
    print(f"\n[written: {out}]", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
