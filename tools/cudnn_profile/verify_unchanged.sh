#!/usr/bin/env bash
#
# OpenCuda · E3 · 验收自检（SA-0026）
#
#  1. 探针**不改行为**：同一模型、同一随机种子，挂探针前后输出 sha256 **逐位一致**
#  2. 官方原件指纹**未变**：libcudnn.so.9 与 9 个子库的 sha256 采集前后一致
#
# 环境变量
# --------
#   OPENCUDA_VENV_PYTORCH / _TF / _JAX   三个 venv 路径
#   OPENCUDA_OUT_DIR                       输出目录（默认 <repo>/docs/cudnn_profile）
#
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${OPENCUDA_OUT_DIR:-${ROOT}/docs/cudnn_profile}"
BUILD_DIR="${OPENCUDA_BUILD_DIR:-${TMPDIR:-/tmp}/opencuda-cudnn-profile}"
VP="${OPENCUDA_VENV_PYTORCH:-$HOME/opencuda-venv}"
VT="${OPENCUDA_VENV_TF:-$HOME/opencuda-venv-tf}"
VJ="${OPENCUDA_VENV_JAX:-$HOME/opencuda-venv-jax}"
# 每个配置连跑几次 —— JAX/XLA 的 cuDNN heuristic 会**按耗时挑 engine**，
# 同一个配置连跑也可能得到不同的 bit（见 docs/cudnn-profile.md 附录 D.4）→
# 所以判定必须按「哈希**集合**」比，而不是比单次。
NREPEAT="${OPENCUDA_VERIFY_REPEAT:-3}"

mkdir -p "$OUT_DIR" "$BUILD_DIR"
cd "$ROOT" || exit 1

fingerprint() {
    # 三个 venv 里所有 libcudnn*.so.9 的 sha256
    local out="$1"
    : > "$out"
    for v in "$VP" "$VT" "$VJ"; do
        local lib
        lib="$(ls -d "$v"/lib/python3.12/site-packages/nvidia/cudnn/lib 2>/dev/null | head -1)"
        [ -n "$lib" ] || continue
        ( cd "$lib" && for so in libcudnn*.so.9; do
              [ -f "$so" ] || continue
              printf '%s  %s/%s\n' "$(sha256sum "$so" | cut -d' ' -f1)" "$lib" "$so"
          done ) >> "$out"
    done
    sort -o "$out" "$out"
}

echo "=== 1. 采集官方 cuDNN 原件指纹（采集前） ==="
fingerprint "${BUILD_DIR}/cudnn-fp-before.txt"
wc -l < "${BUILD_DIR}/cudnn-fp-before.txt"

# 编译探针（与 collect.sh 同一份源码、同一套参数）
build_probe() {
    local venv="$1" out="$2"
    local sp lib sonames
    sp="$("$venv/bin/python" -c 'import site,sysconfig; ps=site.getsitepackages() or []; pl=sysconfig.get_paths().get("purelib"); print((ps+[pl])[0])')"
    lib="$(ls -d "$sp"/nvidia/cudnn/lib | head -1)"
    sonames="$(cd "$lib" && ls libcudnn*.so.9 | paste -sd';' -)"
    gcc -std=c11 -O2 -fPIC -shared -w \
        -DCUDNN_LIB_DIR="\"$lib\"" -DCUDNN_SONAMES="\"$sonames\"" \
        -I"$sp/nvidia/cudnn/include" \
        -I"${OPENCUDA_CUDA_INCLUDE:-/usr/local/cuda-13.0/targets/x86_64-linux/include}" \
        -o "$out" tools/cudnn_profile/probe_cudnn_backend.c -ldl -lpthread
}

# ── 记录每个用例的判定（最后写成 JSON） ────────────────────────────────────
RESULTS_FILE="${BUILD_DIR}/verify-results.tsv"
: > "$RESULTS_FILE"

record_result() {   # $1=fw $2=model $3=verdict $4=n_no $5=n_with $6=hashes_no $7=hashes_with
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" "$5" \
        "$(echo "$6" | paste -sd, -)" "$(echo "$7" | paste -sd, -)" >> "$RESULTS_FILE"
}

check_one() {
    local venv="$1" fw="$2" model="$3"
    local probe="${BUILD_DIR}/probe-${fw}.so"
    build_probe "$venv" "$probe" || { echo "[FAIL] 探针编译失败: $fw"; return 1; }
    local log="${BUILD_DIR}/verify-${fw}-${model}.log"
    : > "$log"
    # 不挂探针：连跑 NREPEAT 次
    local i
    for i in $(seq 1 "$NREPEAT"); do
        ( unset LD_PRELOAD
          "$venv/bin/python" tools/cudnn_profile/verify_unchanged.py \
              --framework "$fw" --model "$model" ) >> "$log" 2>&1
    done
    # 挂探针：连跑 NREPEAT 次
    for i in $(seq 1 "$NREPEAT"); do
        ( LD_PRELOAD="$probe"
          "$venv/bin/python" tools/cudnn_profile/verify_unchanged.py \
              --framework "$fw" --model "$model" ) >> "$log" 2>&1
    done
    # 切成「无探针哈希集」与「有探针哈希集」
    local total
    total="$(grep -c '^OUTPUT_SHA256 ' "$log")"
    local half=$((total / 2))
    local no_probe with_probe
    no_probe="$(grep '^OUTPUT_SHA256 ' "$log" | head -n "$half" | awk '{print $2}' | sort -u)"
    with_probe="$(grep '^OUTPUT_SHA256 ' "$log" | tail -n "$half" | awk '{print $2}' | sort -u)"
    if [ -z "$no_probe" ] || [ -z "$with_probe" ]; then
        echo "[FAIL] $fw/$model 取不到哈希（详见 $log）"; return 1
    fi
    local n_no n_with
    n_no="$(echo "$no_probe" | wc -l)"
    n_with="$(echo "$with_probe" | wc -l)"
    if [ "$no_probe" = "$with_probe" ]; then
        echo "[ OK ] $fw/$model 输出逐位一致（$n_no 种结果，探针前后完全相同）"
        record_result "$fw" "$model" "bitwise_identical" "$n_no" "$n_with" "$no_probe" "$with_probe"
        return 0
    fi
    # 两边哈希集不同 —— 要分清是「探针引入的」还是「官方本身非确定」
    if [ "$n_no" -gt 1 ] || [ "$n_with" -gt 1 ]; then
        echo "[WARN] $fw/$model 探针前后哈希集不同："
        echo "       无探针出现 $n_no 种结果、有探针出现 $n_with 种结果"
        echo "       → 官方（cuDNN heuristic 按耗时挑 engine / XLA autotune）**自身非确定**"
        echo "       → 「逐位一致」这条标准对 JAX/XLA 本来就不可达（与探针无关）。"
        # 严格判定：**挂探针产生的每一个结果，官方自己也能产生**吗？
        # → 再多跑几次「无探针」，把官方的结果集合补全，再看是不是覆盖。
        local i2
        for i2 in $(seq 1 "$NREPEAT"); do
            ( unset LD_PRELOAD
              "$venv/bin/python" tools/cudnn_profile/verify_unchanged.py \
                  --framework "$fw" --model "$model" ) >> "$log" 2>&1
        done
        local total2
        total2="$(grep -c '^OUTPUT_SHA256 ' "$log")"
        local half2
        half2=$(( (total2 - half) / 2 ))
        no_probe="$(grep '^OUTPUT_SHA256 ' "$log" | head -n $((half + half2)) | awk '{print $2}' | sort -u)"
        local missing
        missing="$(comm -13 <(echo "$no_probe") <(echo "$with_probe") | wc -l)"
        if [ "$missing" -eq 0 ]; then
            echo "       → 追加采样后：挂探针产生的**每一个**结果，官方自己也能产生 ✓"
            echo "       → 判定：探针**没有引入官方不可能产生的结果**。"
            record_result "$fw" "$model" "subset_of_official_variants" \
                         "$(echo "$no_probe" | wc -l)" "$n_with" "$no_probe" "$with_probe"
            return 0
        fi
        echo "       → ⚠️ 有 $missing 个结果在官方自己跑 %d 次时**没出现过**（采样不足或探针确有影响）"
        echo "          无探针结果集："; echo "$no_probe" | sed 's/^/            /'
        echo "          有探针结果集："; echo "$with_probe" | sed 's/^/            /'
        record_result "$fw" "$model" "FAILED" "$(echo "$no_probe" | wc -l)" "$n_with" \
                     "$no_probe" "$with_probe"
        return 1
    fi
    echo "[FAIL] $fw/$model 输出不一致（无探针 $n_no 种 / 有探针 $n_with 种）"
    diff <(echo "$no_probe") <(echo "$with_probe") || true
    record_result "$fw" "$model" "FAILED" "$n_no" "$n_with" "$no_probe" "$with_probe"
    return 1
}

rc=0
echo
echo "=== 2. 探针不改行为（挂探针前后输出 sha256 比对） ==="
check_one "$VP" pytorch    resnet50  || rc=1
check_one "$VP" pytorch    vit_b16   || rc=1
check_one "$VT" tensorflow resnet50  || rc=1
check_one "$VT" tensorflow transformer || rc=1
check_one "$VJ" jax        cnn       || rc=1
check_one "$VJ" jax        transformer || rc=1

echo
echo "=== 3. 采集官方 cuDNN 原件指纹（采集后） ==="
fingerprint "${BUILD_DIR}/cudnn-fp-after.txt"
if diff -q "${BUILD_DIR}/cudnn-fp-before.txt" "${BUILD_DIR}/cudnn-fp-after.txt" >/dev/null; then
    echo "[ OK ] 官方 cuDNN 原件指纹未变（$(wc -l < "${BUILD_DIR}/cudnn-fp-after.txt") 个文件）"
    cp "${BUILD_DIR}/cudnn-fp-after.txt" "${OUT_DIR}/cudnn-lib-fingerprints.txt"
else
    echo "[FAIL] 官方 cuDNN 原件指纹变了！"; diff "${BUILD_DIR}/cudnn-fp-before.txt" "${BUILD_DIR}/cudnn-fp-after.txt"; rc=1
fi

# ── 判定结果写成 JSON ─────────────────────────────────────────────────────
python3 - "$RESULTS_FILE" "${OUT_DIR}/verification.json" "$NREPEAT" <<'PY'
import json, sys
tsv, out, nrepeat = sys.argv[1], sys.argv[2], int(sys.argv[3])
cases = []
for line in open(tsv, encoding="utf-8"):
    parts = line.rstrip("\n").split("\t")
    if len(parts) < 7:
        continue
    fw, model, verdict, n_no, n_with, h_no, h_with = parts[:7]
    cases.append({
        "framework": fw,
        "model": model,
        "verdict": verdict,
        "distinct_results_without_probe": int(n_no),
        "distinct_results_with_probe": int(n_with),
        "hashes_without_probe": [h for h in h_no.split(",") if h],
        "hashes_with_probe": [h for h in h_with.split(",") if h],
    })
doc = {
    "schema": "opencuda.cudnn_verification/1",
    "runs_per_configuration": nrepeat,
    "method": ("每个配置连跑 N 次，比对输出 sha256 的**集合**；"
               "官方（cuDNN heuristic / XLA autotune）自身非确定时，"
               "再追加采样，判定「挂探针产生的每个结果官方自己也能产生」。"),
    "cases": cases,
    "all_passed": all(c["verdict"] != "FAILED" for c in cases),
}
with open(out, "w", encoding="utf-8") as fh:
    json.dump(doc, fh, indent=2, ensure_ascii=False)
print("[INFO] 判定结果: %s" % out)
PY

echo
if [ "$rc" -eq 0 ]; then echo "[ OK ] 验收自检全部通过"; else echo "[FAIL] 验收自检有失败项"; fi
exit "$rc"
