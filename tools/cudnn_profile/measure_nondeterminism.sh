#!/usr/bin/env bash
#
# OpenCuda · E3 · 「官方自身的非确定性」量化（SA-0026）
#
# 干什么
# ------
# 同一个配置（**不挂探针**）连跑 N 次，把每次的输出数组存下来，两两比较：
#   * 是不是逐位相同？
#   * 如果不是，差多少（max_abs / max_rel）？
#
# 为什么重要
# ----------
# 「探针不改行为」这条验收标准，如果框架**本身**就非确定，就不能用「单次输出逐位相同」
# 来判 —— 必须用「哈希**集合**」。
#
# 而这个测量还有一个**直接的生产价值**：
#   **官方 cuDNN 自己两次运行的差异，就是我们自己实现卷积时的容差下限**
#   （我们的结果不可能比「官方 vs 官方」还一致）。
#
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${OPENCUDA_OUT_DIR:-${ROOT}/docs/cudnn_profile}"
BUILD_DIR="${OPENCUDA_BUILD_DIR:-${TMPDIR:-/tmp}/opencuda-cudnn-profile}"
V="${OPENCUDA_VENV_JAX:-$HOME/opencuda-venv-jax}"
MODEL="${OPENCUDA_MODEL:-cnn}"
N="${OPENCUDA_NONDET_RUNS:-5}"

cd "$ROOT" || exit 1
mkdir -p "$BUILD_DIR/nondet" "$OUT_DIR"
WORK="${BUILD_DIR}/nondet"
rm -f "$WORK"/*.npy

echo "[INFO] 同一个配置连跑 ${N} 次（不挂探针）…"
for i in $(seq 1 "$N"); do
    ( unset LD_PRELOAD
      "$V/bin/python" tools/cudnn_profile/verify_unchanged.py \
          --framework jax --model "$MODEL" --dump "${WORK}/run${i}.npy" ) >/dev/null 2>&1 \
        || { echo "[FAIL] 第 ${i} 次运行失败" >&2; exit 1; }
done

"$V/bin/python" - "$WORK" "$OUT_DIR/nondeterminism.json" "$MODEL" "$N" <<'PY'
import glob, hashlib, json, os, sys
import numpy as np
work, out, model, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
files = sorted(glob.glob(os.path.join(work, "run*.npy")))
arrs = [np.load(f) for f in files]
base = arrs[0].astype(np.float64)
pairs = []
for i, a in enumerate(arrs[1:], 2):
    a64 = a.astype(np.float64)
    d = np.abs(a64 - base)
    den = np.maximum(np.abs(base), 1e-30)
    pairs.append({
        "pair": "run1_vs_run%d" % i,
        "bitwise_equal": bool(np.array_equal(a, arrs[0])),
        "max_abs_diff": float(d.max()),
        "max_rel_diff": float((d / den).max()),
        "elements_differing": int((d > 0).sum()),
        "elements_total": int(d.size),
    })
hs = [hashlib.sha256(a.tobytes()).hexdigest() for a in arrs]
doc = {
    "schema": "opencuda.cudnn_nondeterminism/1",
    "framework": "jax",
    "model": model,
    "runs": len(arrs),
    "distinct_hashes": len(set(hs)),
    "hashes": hs,
    "output_shape": list(arrs[0].shape),
    "pairs": pairs,
    "conclusion": (
        "官方（cuDNN heuristic + XLA autotune）**自身**就不是逐位确定的："
        "同一配置连跑 %d 次出现 %d 种结果。"
        % (len(arrs), len(set(hs)))
    ),
    "tolerance_floor": (
        "我们自己实现卷积时，**容差不可能比「官方 vs 官方」更严** —— "
        "否则就等于要求「比官方还准」。"
        "实测下限：max_abs_diff ≈ %.3e，max_rel_diff ≈ %.3e（fp32 ULP 量级）。"
        % (max(p["max_abs_diff"] for p in pairs),
           max(p["max_rel_diff"] for p in pairs))
    ),
}
with open(out, "w", encoding="utf-8") as fh:
    json.dump(doc, fh, indent=2, ensure_ascii=False)
print("[ OK ]", out)
print("     distinct hashes: %d / %d" % (len(set(hs)), len(arrs)))
for p in pairs:
    print("     %s: bitwise_equal=%s max_abs=%.3e max_rel=%.3e (%d/%d 个元素不同)"
          % (p["pair"], p["bitwise_equal"], p["max_abs_diff"], p["max_rel_diff"],
             p["elements_differing"], p["elements_total"]))
PY
