#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""量化 logits 非确定性幅度：比较两个 run 的 first_logits .bin（max_abs / ulp 量级）。
   用法：check_logits_magnitude.py <dir1> <prefix1> <dir2> <prefix2> <label>"""
import json, os, sys
import numpy as np
d1, p1, d2, p2, label = sys.argv[1:6]
R1 = json.load(open(os.path.join(os.path.expanduser(d1), f"{p1}_result.json"), encoding="utf-8"))
R2 = json.load(open(os.path.join(os.path.expanduser(d2), f"{p2}_result.json"), encoding="utf-8"))
print(f"=== logits 幅度对比：{label} ===")
all_max = 0.0
for a, b in zip(R1["prompts"], R2["prompts"]):
    f1 = os.path.join(os.path.expanduser(d1), a["first_logits_bin"])
    f2 = os.path.join(os.path.expanduser(d2), b["first_logits_bin"])
    if not (os.path.isfile(f1) and os.path.isfile(f2)):
        print(f"  p{a['prompt_id']:02d}: bin 缺失"); continue
    x = np.fromfile(f1, dtype=np.float32); y = np.fromfile(f2, dtype=np.float32)
    diff = np.abs(x - y)
    # bf16 ulp 量级：|x| 中位数 × 2^-8
    med = float(np.median(np.abs(x))); ulp = med * 2**-8 if med > 0 else 1e-9
    all_max = max(all_max, float(diff.max()))
    print(f"  p{a['prompt_id']:02d} {a['category']:12s} max_abs={diff.max():.3e} mean={diff.mean():.3e} "
          f"= {diff.max()/ulp:.2f} bf16-ulp@median | bit_exact={np.array_equal(x,y)} | tokens_match={a['generated_token_ids']==b['generated_token_ids']}")
print(f"  → 全体 max_abs={all_max:.3e}")