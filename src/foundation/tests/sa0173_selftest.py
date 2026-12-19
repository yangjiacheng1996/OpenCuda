#!/usr/bin/env python3
"""SA-0173 — analyzer selftest (NO GPU): parser + statistics identity.

Validates BEFORE the battery fires (SA-0172 pitfall-1 discipline):
  1. welch() imported from sa0172_analyze reproduces the textbook check
     (t=2.048, df=28 -> two-sided p ~= 0.05);
  2. the PGEMM parser extracts (family, m, dev_us, tflops) incl. multi-m
     keys (the SA-0172 parser would COLLIDE on multi-m — this one must not);
  3. synthetic run dir -> end-to-end report contains every (family, m) row.
Exit 0 = all green.
"""
import math
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sa0172_analyze import t_two_sided_p  # same stats core
import sa0173_analyze as A

fails = 0

# 1. statistics identity (textbook anchor, SA-0172 selftest same value)
p = t_two_sided_p(2.048, 28)
ok = abs(p - 0.05) < 0.002
print(f"selftest t_two_sided_p(2.048, 28) = {p:.4f} (expect ~0.05) "
      f"{'PASS' if ok else 'FAIL'}")
fails += 0 if ok else 1

# 2. parser: multi-m keys distinct
line = "PGEMM down bf16 linear m=4096 n=1536 k=8960 dev_us=5678.9 tflops=20.10"
import re
m = A.RX_GEMM.match(line)
ok = (m and m.group(1) == "down" and int(m.group(2)) == 4096
      and float(m.group(5)) == 5678.9 and float(m.group(6)) == 20.10)
print(f"selftest RX_GEMM multi-m parse {'PASS' if ok else 'FAIL'}: {line}")
fails += 0 if ok else 1

# 3. end-to-end synthetic run dir
with tempfile.TemporaryDirectory() as td:
    rundir = os.path.join(td, "run")
    os.makedirs(rundir)
    # NOTE: >=2 runs per stack — welch pooled-sd needs n>=2 (single-run
    # synthetic -> ZeroDivisionError; real batteries are N=15).
    for stack, base_us, tf in (("official", 100.0, 10.0), ("full", 150.0, 8.0)):
        for run_i in (1, 2):
            logp = os.path.join(rundir, f"meas_{stack}_{run_i:02d}.log")
            with open(logp, "w") as fh:
                for fam, n, k in [("q_proj", 1536, 1536),
                                  ("o_proj", 1536, 1536),
                                  ("gate_up", 8960, 1536),
                                  ("down", 1536, 8960),
                                  ("lm_head", 151936, 1536)]:
                    for mv in A.M_VALUES:
                        fh.write(f"PGEMM {fam} bf16 linear m={mv} n={n} k={k} "
                                 f"dev_us={base_us+mv+run_i:.1f} "
                                 f"tflops={tf}\n")
                fh.write("S173-BIGM-DONE\n")
    with open(os.path.join(rundir, "manifest.tsv"), "w") as fh:
        for stack in ("official", "full"):
            for run_i in (1, 2):
                fh.write(f"meas\t{stack}\t{run_i}\t0\t10\t45\t"
                         f"{os.path.join(rundir, f'meas_{stack}_{run_i:02d}.log')}\n")
    data = A.load_run_dir(rundir)
    n_keys = sum(len(v) for v in data.values())
    ok = n_keys == 2 * len(A.FAMILIES) * len(A.M_VALUES)
    print(f"selftest synthetic load keys = {n_keys} "
          f"(expect {2*len(A.FAMILIES)*len(A.M_VALUES)}) "
          f"{'PASS' if ok else 'FAIL'}")
    fails += 0 if ok else 1
    rep = A.build_report(rundir, data, "selftest")
    missing = [f"{f}|{m}" for f in A.FAMILIES for m in A.M_VALUES
               if f"| {m} |" not in rep]
    ok = not missing
    print(f"selftest report rows complete {'PASS' if ok else 'FAIL'} "
          f"(missing: {missing[:3]})")
    fails += 0 if ok else 1

print(f"SA0173-SELFTEST {'PASS' if fails == 0 else 'FAIL ('+str(fails)+')'}")
sys.exit(1 if fails else 0)
