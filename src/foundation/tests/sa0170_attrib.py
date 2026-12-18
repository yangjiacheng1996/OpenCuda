#!/usr/bin/env python3
"""SA-0170 Stage 1 — workload-weighted gap attribution (analysis-only).

Reads the two prefill-probe logs (official / FULL compat) and answers:
WHICH shape classes contribute HOW MUCH of the prefill wall gap — i.e.
weights each family's per-shape device time by its per-layer occurrence
count, then attributes the total gap (compat - official) by class.

Two workloads:
  TEXT  : Qwen2.5-1.5B prefill (m=121) — families x layers + lm_head x1.
          Geometry from config.json (read-only): hidden 1536, inter 8960,
          layers 28, vocab 151936 (SA-0167 §2.3).
  VISION: qwen2_vl tower (MinerU) — per-layer qkv/o/mlp(x2)/down + merger
          (x1 per image). Geometry: embed_dim 1280, heads 16, mlp_ratio 4
          -> inter 5120, depth 32 (config read-only). m = merged stream 256
          for attn/out/merger... NOTE: qkv/attn run on the PATCH stream
          (1024 tokens pre-merge), MLP too; only the merger runs on merged
          tokens. Per SA-0169 §3.3: tower = conv 9ms (24%, ours 0.93x =
          favorable, dilutes) + blocks+merger 28ms (76%, the GEMM gap).

Output: per-class off_us / compat_us / ratio / gap_us_weighted / gap_share%.
"""
import argparse
import re
import sys

PG = re.compile(
    r"^PGEMM (\S+) (\S+) (\S+) m=(\d+) n=(\d+) k=(\d+) dev_us=([\d.]+) "
    r"tflops=([\d.]+)")


def load(path, dtype, route):
    out = {}
    with open(path) as f:
        for line in f:
            m = PG.match(line)
            if not m:
                continue
            fam, dt, rt = m.group(1), m.group(2), m.group(3)
            if dt != dtype or rt != route:
                continue
            out[fam] = (float(m.group(7)), float(m.group(8)))
    return out


def attribute(name, off, comp, counts):
    """counts: family -> occurrences. Returns table + totals."""
    print(f"\n== {name} attribution (per-layer occurrence weighted) ==")
    print(f"{'family':<14}{'cnt':>4}{'off_us':>10}{'compat_us':>11}"
          f"{'ratio':>7}{'gap_us_w':>11}{'share%':>8}")
    rows = []
    t_off = t_comp = gap_tot = 0.0
    for fam, c in counts.items():
        if fam not in off or fam not in comp:
            print(f"{fam:<14} MISSING in one stack")
            continue
        o, p = off[fam][0], comp[fam][0]
        gap = (p - o) * c
        rows.append((fam, c, o, p, p / o if o else 0, gap))
        t_off += o * c
        t_comp += p * c
        gap_tot += gap
    for fam, c, o, p, r, gap in sorted(rows, key=lambda x: -x[5]):
        share = 100.0 * gap / gap_tot if gap_tot else 0.0
        print(f"{fam:<14}{c:>4}{o:>10.1f}{p:>11.1f}{r:>7.2f}"
              f"{gap:>11.1f}{share:>8.1f}")
    print(f"{'TOTAL':<14}{'':>4}{t_off:>10.1f}{t_comp:>11.1f}"
          f"{t_comp / t_off if t_off else 0:>7.2f}{gap_tot:>11.1f}"
          f"{100.0:>8.1f}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", required=True)
    ap.add_argument("--compat", required=True)
    ap.add_argument("--e5", default=None,
                    help="sa0170 deepopt log (its DIRECTORY is scanned for "
                    "the official/compat pair)")
    args = ap.parse_args()

    # --- TEXT: Qwen2.5-1.5B prefill, m=121, bf16, linear route (model route)
    off = load(args.official, "bf16", "linear")
    comp = load(args.compat, "bf16", "linear")
    if not off:
        print("no bf16 linear rows in official log", file=sys.stderr)
        sys.exit(2)
    text_counts = {
        "q_proj": 28, "k_proj": 28, "v_proj": 28, "o_proj": 28,
        "gate_up": 28, "down": 28, "lm_head": 1,
    }
    attribute("TEXT prefill (Qwen2.5-1.5B, m=121, 28 layers + lm_head)",
              off, comp, text_counts)

    # --- VISION: qwen2_vl tower classes (from the E5 scan, sa0170 deepopt
    # logs would be ideal; here we use the prefill-log families where the
    # geometry matches, else report the E5 ratios directly). The prefill
    # probe has no vision shapes, so vision attribution uses the sa0170
    # e5 log if provided via --e5; else skip with a note.
    e5 = getattr(args, "e5", None)
    if e5:
        eoff, ec = load_e5(e5)
        if eoff and ec:
            # per image: 32 layers x (qkv + o + mlp-up + mlp-down) + merger
            # (fc1+fc2) x1. qkv/attn stream = patch stream (m=1024 here);
            # merger stream = merged (m=256).
            v_counts = {
                "patch1024-qkv": 32, "patch1024-o": 32,
                "patch1024-mlp": 32, "patch1024-down": 32,
                "merger-fc1": 1, "merger-fc2": 1,
            }
            attribute("VISION tower (qwen2_vl MinerU, 32 layers + merger)",
                      eoff, ec, v_counts)


def load_e5(path):
    """Parse sa0170 deepopt e5 lines from an official/compat log pair."""
    def one(p):
        out = {}
        rx = re.compile(
            r"^DP e5 (\S+) bf16 m=(\d+) n=(\d+) k=(\d+) dev_us=([\d.]+)")
        with open(p) as f:
            for line in f:
                m = rx.match(line)
                if m:
                    out[m.group(1)] = (float(m.group(5)), 0.0)
        return out
    # the caller passes a single log; pair files are named *_official.log /
    # *_compat.log in the same dir
    import os
    d = os.path.dirname(path)
    o = one(os.path.join(d, "deepopt_official.log"))
    c = one(os.path.join(d, "deepopt_compat.log"))
    return o, c


if __name__ == "__main__":
    main()
