#!/usr/bin/env bash
#
# OpenCuda · 差分测试入口（E4 交付物）
#
# 接口契约由 scripts/run_all.sh 固化，**不要改**：
#   环境变量 OPENCUDA_OUT_DIR     差分结果输出目录（默认 tests/differential/out）
#   环境变量 OPENCUDA_TOLERANCE   容差配置路径（默认 tests/differential/tolerance.json）
#   退出码 0 = 全部通过，非 0 = 有失败
#   产出：每条用例一行的结果 + 一份汇总
#
# 额外可调（都有安全默认值）：
#   OPENCUDA_VENV          差分专用 venv（默认 /home/lucy/opencuda-venv-diff）
#                          ⚠️ 绝不指向 E3/E5 在用的 opencuda-venv
#   OPENCUDA_IMPL_LIB_DIR  本实现（OpenCuda）产物目录（默认 ~/opencuda-build/lib）
#   OPENCUDA_WORK_DIR      工作目录（默认 ${TMPDIR:-/tmp}/opencuda-diff）—— 必须在 ext4 上
#   OPENCUDA_MANIFEST      版本锁定清单（默认 docs/versions/manifest.lock）
#   OPENCUDA_LOCK_FILE     排他锁文件（默认 /tmp/opencuda-differential.lock）
#
# 流程（AGENTS.md §1.8 测试协调协议）：
#   ① 排他锁（测试串行，R7）
#   ② 前置检查（venv 隔离 / GPU / 红线）
#   ③ 演练：故意让还原失败，确认工具能检出（退出码 3 = 检出成功）
#   ④ 备份官方库（目录清单 + sha256）        ← §1.8 ③
#   ⑤ 同一进程内跑「官方基线」与「被测」两段  ← §9.2
#   ⑥ 替换官方库                              ← §1.8 ④
#   ⑦ 跑「替换后」那一侧（端到端）
#   ⑧ 还原（finally 语义）                    ← §1.8 ⑥
#   ⑨ 校验还原（存在 + sha256 + dlopen）       ← §1.8 ⑦（失败 = P0，立即停）
#   ⑩ 比对 → results.tsv / summary.json / summary.md
#
set -uo pipefail

# 不要在仓库里落下 __pycache__（tests/differential/ 是入库目录）
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
LIBDIR="$HERE/lib"
CASES="$HERE/cases/cudart_cases.json"
# cuBLAS / cuBLASLt（M2）：独立的用例目录与结果目录，不影响 libcudart 的流程
CUBLAS_CASES="$HERE/cases/cublas_cases.json"
# cuDNN（M3）：第四个产物 libcudnn.so.9 —— 独立的用例目录与结果目录
CUDNN_CASES="$HERE/cases/cudnn_cases.json"

# 被测目标：cudart（默认，M1 的流程）| cublas（M2）| cudnn（M3）| all
TARGET="${OPENCUDA_TARGET:-cudart}"

# ── 默认值（可被环境变量覆盖）─────────────────────────────────────────────
OUT_DIR="${OPENCUDA_OUT_DIR:-$HERE/out}"
CUBLAS_OUT_DIR="$OUT_DIR/cublas"
CUDNN_OUT_DIR="$OUT_DIR/cudnn"
TOLERANCE="${OPENCUDA_TOLERANCE:-$HERE/tolerance.json}"
VENV="${OPENCUDA_VENV:-/home/lucy/opencuda-venv-diff}"
IMPL_LIB_DIR="${OPENCUDA_IMPL_LIB_DIR:-$HOME/opencuda-build/lib}"
WORK_DIR="${OPENCUDA_WORK_DIR:-${TMPDIR:-/tmp}/opencuda-diff}"
MANIFEST="${OPENCUDA_MANIFEST:-$ROOT/docs/versions/manifest.lock}"
LOCK_FILE="${OPENCUDA_LOCK_FILE:-/tmp/opencuda-differential.lock}"

# 共享 venv（E3 / E5 正在用）—— 绝不允许在这里做替换
FORBIDDEN_VENVS="${OPENCUDA_FORBIDDEN_VENVS:-/home/lucy/opencuda-venv}"

DRILL_ONLY=0
KEEP_WORK=0
SUBJECT_LIB=""

# 退出码
EXIT_OK=0
EXIT_DIFF_FAIL=1
EXIT_USAGE=2
EXIT_LOCKED=4
EXIT_ISOLATION=5
EXIT_P0_RESTORE=6
EXIT_ENV=7

# ── 输出helpers ──────────────────────────────────────────────────────────
if [ -t 1 ]; then
    C_INFO=$'\033[1;36m'; C_OK=$'\033[1;32m'; C_WARN=$'\033[1;33m'
    C_ERR=$'\033[1;31m';  C_DIM=$'\033[2m';    C_OFF=$'\033[0m'
else
    C_INFO=""; C_OK=""; C_WARN=""; C_ERR=""; C_DIM=""; C_OFF=""
fi
info() { printf '%s[INFO]%s %s\n' "$C_INFO" "$C_OFF" "$*"; }
ok()   { printf '%s[ OK ]%s %s\n' "$C_OK"   "$C_OFF" "$*"; }
warn() { printf '%s[WARN]%s %s\n' "$C_WARN" "$C_OFF" "$*"; }
err()  { printf '%s[FAIL]%s %s\n' "$C_ERR"  "$C_OFF" "$*" >&2; }
step() { printf '\n%s==> %s%s\n' "$C_INFO" "$C_OFF" "$*"; }
dim()  { printf '%s      %s%s\n' "$C_DIM" "$*" "$C_OFF"; }

usage() {
    cat <<EOF
OpenCuda 差分测试（CUDA 13.0 · 分支 13_0 · E4）

用法：
  $0 [选项]

选项：
  --out-dir DIR         结果输出目录（默认 $HERE/out）
  --tolerance FILE      容差配置（默认 $HERE/tolerance.json）
  --venv DIR            差分专用 venv（默认 $VENV）
  --impl-lib-dir DIR    本实现产物目录（默认 $IMPL_LIB_DIR）
  --work-dir DIR        工作目录（默认 $WORK_DIR）
  --drill-only          只跑「替换/还原工具演练」，不做差分
  --keep-work           保留工作目录（调试用）
  --list-cases          列出用例目录
  --target TARGET       被测目标：cudart（默认，M1）| cublas（M2）| cudnn（M3）| all
  --help, -h            本帮助

退出码：
  0 全部通过 · 1 有差分失败 · 2 参数错误 · 4 排他锁被占（已有测试在跑）
  5 隔离失败（P0：两段可能是同一个对象，结果无效）· 6 还原校验失败（P0）
  7 环境/前置检查不通过
EOF
}

# ── 参数 ─────────────────────────────────────────────────────────────────
while [ $# -gt 0 ]; do
    case "$1" in
        --out-dir)        OUT_DIR="$2"; shift 2 ;;
        --tolerance)      TOLERANCE="$2"; shift 2 ;;
        --venv)           VENV="$2"; shift 2 ;;
        --impl-lib-dir)   IMPL_LIB_DIR="$2"; shift 2 ;;
        --work-dir)       WORK_DIR="$2"; shift 2 ;;
        --drill-only)     DRILL_ONLY=1; shift ;;
        --keep-work)      KEEP_WORK=1; shift ;;
        --list-cases)     DRILL_ONLY=2; shift ;;
        --target)         TARGET="$2"; shift 2 ;;
        --help|-h)        usage; exit 0 ;;
        *) echo "未知参数: $1" >&2; usage >&2; exit $EXIT_USAGE ;;
    esac
done

# ── 改名副本区（转发层要按【绝对路径】dlopen 它）────────────────────────────
# ⚠️ **本块必须在参数解析之后**（SA-0075 / SA-0072 抓到的 bug）：
#    推导块原来在参数解析之前 → `--impl-lib-dir` 对推导无效
#    （推导仍用默认 $HOME/opencuda-build/lib 的上级）→ 首跑 0/47 全红。
#    现在：显式环境变量 OPENCUDA_REAL_LIB_DIR > 推导值；
#    推导的基准是**解析后**的 IMPL_LIB_DIR（--impl-lib-dir 生效）。
#
# 本实现的产物是**转发桩**：未实现的符号转发给官方库的【改名副本】
# （AGENTS.md §5.3「改名而非覆盖」）。副本由 scripts/build.sh 放在
# **产物目录的同级** cuda-real/ 里：
#     $BUILD_DIR/cuda-real/     ← 改名副本（DT_SONAME 已改）
#     $BUILD_DIR/lib/           ← 差分框架的产物目录（OPENCUDA_IMPL_LIB_DIR）
# → 改名副本区 = $IMPL_LIB_DIR/../cuda-real
#
# ⚠️ 不设这个变量 → 转发层找不到副本 → **每个转发调用返回 500** →
#    差分全红，**而且看不出是配置问题**（PM 踩过一次）。
#    所以这里自动推导；OPENCUDA_REAL_LIB_DIR 仍然可以覆盖。
if [ -z "${OPENCUDA_REAL_LIB_DIR:-}" ]; then
    _impl_parent="$(cd "$IMPL_LIB_DIR/.." 2>/dev/null && pwd || echo "")"
    if [ -n "$_impl_parent" ] && [ -d "$_impl_parent/cuda-real" ]; then
        export OPENCUDA_REAL_LIB_DIR="$_impl_parent/cuda-real"
    fi
fi

# ── JSON 小工具（jq 未安装，用 python 代替）──────────────────────────────
PY=""
jget() {
    "$PY" - "$1" "$2" <<'PYEOF'
import json, sys
doc = json.load(open(sys.argv[1], encoding="utf-8"))
cur = doc
for key in sys.argv[2].split('.'):
    if isinstance(cur, list):
        cur = cur[int(key)]
    else:
        cur = cur[key]
if isinstance(cur, (list, dict)):
    print(json.dumps(cur, ensure_ascii=False))
else:
    print(cur)
PYEOF
}

list_cases() {
    local cat="$CASES"
    [ "$TARGET" = "cublas" ] && cat="$CUBLAS_CASES"
    [ "$TARGET" = "cudnn" ] && cat="$CUDNN_CASES"
    "$PY" - "$cat" <<'PYEOF'
import json, sys
doc = json.load(open(sys.argv[1], encoding="utf-8"))
print(f"用例目录：{sys.argv[1]}  （{len(doc['cases'])} 个用例）\n")
for c in doc["cases"]:
    tags = ",".join(c.get("tags", []))
    print(f"  {c['id']:<36} {c['symbol']:<26} expect={c.get('expect')} "
          f"rc={c.get('expect_error_code')}  [{tags}]")
    print(f"      {c.get('title','')}")
if doc.get("configs"):
    print(f"\n代表性配置（{len(doc['configs'])} 个）：")
    for cfg in doc["configs"]:
        # cuBLAS 的配置有 m/n/k/layout/trans_a 等字段；cuDNN 的没有 →
        # 有就按 cuBLAS 的格式打印，没有就打印标题（两个目录共用本函数）
        if "m" in cfg and "n" in cfg and "k" in cfg:
            print(f"  {cfg['id']:<28} m={cfg['m']:<6} n={cfg['n']:<6} k={cfg['k']:<6} "
                  f"{cfg.get('dtype','fp32'):<5} {cfg.get('layout','row')} "
                  f"ta={cfg.get('trans_a','n')} tb={cfg.get('trans_b','n')}")
        else:
            print(f"  {cfg['id']:<28} {cfg.get('title','')}")
PYEOF
}

# ── cuBLAS / cuBLASLt 差分（M2）──────────────────────────────────────────
# 与 libcudart 流程的**关键差异**：
#   · **不替换任何官方 .so**（本轮只读官方库）→ 不需要备份/还原/演练；
#   · 隔离靠「改名副本 + 改 DT_NEEDED」的**自洽集合**（见 README §5.1，SA-0014）；
#   · 两侧在同一进程内跑（probe_cublas.py two-segment），并用 dladdr 反查归属。
run_cublas_flow() {
    local site_packages
    site_packages="$(cd "$VENV/lib/python3.12/site-packages" 2>/dev/null && pwd || echo "")"
    if [ -z "$site_packages" ]; then
        err "找不到 venv 的 site-packages：$VENV"; return $EXIT_ENV
    fi
    local culib="$site_packages/nvidia/cu13/lib"
    local official_cublas="$culib/libcublas.so.13"
    local official_lt="$culib/libcublasLt.so.13"
    if [ ! -f "$official_cublas" ] || [ ! -f "$official_lt" ]; then
        err "在 $culib 找不到官方 libcublas.so.13 / libcublasLt.so.13"; return $EXIT_ENV
    fi
    ok "官方 cuBLAS：  $official_cublas"
    ok "官方 cuBLASLt：$official_lt"

    # 被测侧：优先用本实现产物；没有则进入 M0 自检模式
    local subj_dir="$WORK_DIR/cublas-subject"
    mkdir -p "$subj_dir"
    local subj_cublas="$subj_dir/libcublas.so.13"
    local subj_lt="$subj_dir/libcublasLt.so.13"
    local subject_kind="official_copy"
    if [ -f "$IMPL_LIB_DIR/libcublas.so.13" ] && [ -f "$IMPL_LIB_DIR/libcublasLt.so.13" ]; then
        cp -f "$IMPL_LIB_DIR/libcublas.so.13" "$subj_cublas"
        cp -f "$IMPL_LIB_DIR/libcublasLt.so.13" "$subj_lt"
        subject_kind="opencuda"
    else
        warn "本实现产物里没有 libcublas.so.13 / libcublasLt.so.13（$IMPL_LIB_DIR）"
        dim "→ 进入 **M0 自检模式**：用官方库的副本当被测，跑通整条流水线"
        dim "  （隔离 / 两段 / 归属反查 / 比对 全部真实执行，不是空跑）"
        cp -f "$official_cublas" "$subj_cublas"
        cp -f "$official_lt" "$subj_lt"
    fi
    ok "被测侧：$subj_cublas（kind=$subject_kind）"

    step "隔离 + 同一进程内跑「官方基线」与「被测」两段"
    "$PY" "$LIBDIR/probe_cublas.py" two-segment \
        --baseline-lib "$official_cublas" \
        --baseline-lt-lib "$official_lt" \
        --subject-lib "$subj_cublas" \
        --subject-lt-lib "$subj_lt" \
        --cases "$CUBLAS_CASES" \
        --out-dir "$WORK_DIR/cublas-segments" \
        --work-dir "$WORK_DIR/cublas-iso" \
        --subject-kind "$subject_kind" \
        --isolation-mode strict
    local drv_rc=$?
    if [ $drv_rc -ne 0 ]; then
        err "cuBLAS 两段差分运行失败（退出码 $drv_rc）"
        if [ $drv_rc -eq 5 ]; then
            err "隔离失效：两段可能加载到同一个对象，或「cuBLAS → cuBLASLt」的跨库绑定"
            err "漏到了别处的 Lt 实现 —— 差分结果无效（P0，不会给出假绿）"
            err "也可能是「被测侧其实就是官方代码」（产物目录里放了官方库）"
        fi
        return $EXIT_ISOLATION
    fi

    step "比对（容差来自 $TOLERANCE）"
    "$PY" "$LIBDIR/compare.py" \
        --tolerance "$TOLERANCE" \
        --catalogue "$CUBLAS_CASES" \
        --pair "inproc=$WORK_DIR/cublas-segments/baseline.json,$WORK_DIR/cublas-segments/subject.json" \
        --out-dir "$CUBLAS_OUT_DIR" \
        --baseline-source "$official_cublas" \
        --subject-source "$subj_cublas (kind=$subject_kind)" \
        --environment "$(uname -srm) · $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
    local cmp_rc=$?
    dim "结果表：$CUBLAS_OUT_DIR/results.tsv"
    dim "汇总：  $CUBLAS_OUT_DIR/summary.json / summary.md"
    return $cmp_rc
}

# ── cuDNN 差分（M3）────────────────────────────────────────────────────────
# 与 cuBLAS 流程的**关键差异**：
#   · 官方 cuDNN 落在**另一个 pip 目录**里（nvidia/cudnn/lib，不是 nvidia/cu13/lib）；
#   · 官方 libcudnn.so.9 只有 129 KB，是个**调度壳** → 真正的算子在 **9 个子库**里，
#     运行时 dlopen（走 $ORIGIN）→ 隔离副本必须把子库**符号链接**进去，
#     否则壳直接 **abort()**（ADR-001 §5.2 / README §18）；
#   · 隔离判据必须**区分「壳」与「子库」**：子库**就是**官方原件，
#     它们**应该**在进程里 → 只有壳算「泄漏」。
run_cudnn_flow() {
    local site_packages
    site_packages="$(cd "$VENV/lib/python3.12/site-packages" 2>/dev/null && pwd || echo "")"
    if [ -z "$site_packages" ]; then
        err "找不到 venv 的 site-packages：$VENV"; return $EXIT_ENV
    fi
    local cudnn_dir="$site_packages/nvidia/cudnn/lib"
    local official_cudnn="$cudnn_dir/libcudnn.so.9"
    local culib="$site_packages/nvidia/cu13/lib"
    local official_cudart="$culib/libcudart.so.13"
    if [ ! -f "$official_cudnn" ]; then
        err "在 $cudnn_dir 找不到官方 libcudnn.so.9"; return $EXIT_ENV
    fi
    ok "官方 cuDNN：  $official_cudnn"
    if [ ! -f "$official_cudart" ]; then
        err "在 $culib 找不到官方 libcudart.so.13"
        dim "→ cuDNN 的 engine 需要 CUDA Runtime（缺了 heuristics 会返回 0 个可用引擎）"
        return $EXIT_ENV
    fi
    ok "官方 CUDA Runtime：$official_cudart"

    # 官方原件指纹（**壳 + 9 个子库**）—— 跑完必须一字不差
    local fp_before fp_after
    fp_before="$(sha256sum "$cudnn_dir"/libcudnn*.so.9 2>/dev/null | sort)"
    dim "官方原件指纹已记录（壳 + $(echo "$fp_before" | wc -l) 个子库）"

    # 被测侧：优先用本实现产物；没有则进入 M0 自检模式
    local subj_dir="$WORK_DIR/cudnn-subject"
    mkdir -p "$subj_dir"
    local subj_cudnn="$subj_dir/libcudnn.so.9"
    local subject_kind="official_copy"
    local subject_is_product=""
    if [ -f "$IMPL_LIB_DIR/libcudnn.so.9" ]; then
        cp -f "$IMPL_LIB_DIR/libcudnn.so.9" "$subj_cudnn"
        subject_kind="opencuda"
        subject_is_product="--subject-is-product"
    else
        warn "本实现产物里没有 libcudnn.so.9（$IMPL_LIB_DIR）"
        dim "→ 进入 **M0 自检模式**：用官方库的副本当被测，跑通整条流水线"
        dim "  （隔离 / 两段 / 归属反查 / 比对 全部真实执行，不是空跑）"
        cp -f "$official_cudnn" "$subj_cudnn"
    fi
    ok "被测侧：$subj_cudnn（kind=$subject_kind）"

    step "隔离 + 同一进程内跑「官方基线」与「被测」两段"
    "$PY" "$LIBDIR/probe_cudnn.py" two-segment \
        --baseline-lib "$official_cudnn" \
        --subject-lib "$subj_cudnn" \
        --sublib-dir "$cudnn_dir" \
        --cudart-lib "$official_cudart" \
        $subject_is_product \
        --cases "$CUDNN_CASES" \
        --out-dir "$WORK_DIR/cudnn-segments" \
        --work-dir "$WORK_DIR/cudnn-iso" \
        --subject-kind "$subject_kind" \
        --isolation-mode strict
    local drv_rc=$?
    if [ $drv_rc -ne 0 ]; then
        err "cuDNN 两段差分运行失败（退出码 $drv_rc）"
        if [ $drv_rc -eq 5 ]; then
            err "隔离失效：两段可能加载到同一个对象，或官方原件（壳）混进了进程"
            err "—— 差分结果无效（P0，不会给出假绿）"
            err "也可能是「被测侧其实就是官方代码」（产物目录里放了官方库）"
        fi
        return $EXIT_ISOLATION
    fi

    step "比对（容差来自 $TOLERANCE）"
    "$PY" "$LIBDIR/compare.py" \
        --tolerance "$TOLERANCE" \
        --catalogue "$CUDNN_CASES" \
        --pair "inproc=$WORK_DIR/cudnn-segments/baseline.json,$WORK_DIR/cudnn-segments/subject.json" \
        --out-dir "$CUDNN_OUT_DIR" \
        --baseline-source "$official_cudnn" \
        --subject-source "$subj_cudnn (kind=$subject_kind)" \
        --environment "$(uname -srm) · $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
    local cmp_rc=$?
    dim "结果表：$CUDNN_OUT_DIR/results.tsv"
    dim "汇总：  $CUDNN_OUT_DIR/summary.json / summary.md"

    # 官方原件指纹复核（官方库**全程只读** —— AGENTS.md §7.2）
    fp_after="$(sha256sum "$cudnn_dir"/libcudnn*.so.9 2>/dev/null | sort)"
    if [ "$fp_before" != "$fp_after" ]; then
        err "P0：官方 cuDNN 原件的指纹变了 —— 差分环境被污染"
        diff <(echo "$fp_before") <(echo "$fp_after") || true
        return $EXIT_P0_RESTORE
    fi
    ok "官方 cuDNN 原件（壳 + 子库）指纹未变"

    return $cmp_rc
}

# 取某个 soname 对应的绝对路径（soname 里带点，不能用点分路径）
jget_lib() {
    "$PY" - "$1" "$2" <<'PYEOF'
import json, sys
doc = json.load(open(sys.argv[1], encoding="utf-8"))
print(doc.get("libraries", {}).get(sys.argv[2], ""))
PYEOF
}

# ── 前置检查 ─────────────────────────────────────────────────────────────
preflight() {
    local rc=0

    if [ ! -x "$VENV/bin/python" ]; then
        err "差分专用 venv 不存在或没有 python：$VENV"
        dim "创建：python3 -m venv $VENV && $VENV/bin/pip install torch==2.14.1+cu130 numpy \\"
        dim "      --index-url https://download.pytorch.org/whl/cu130"
        return $EXIT_ENV
    fi
    PY="$VENV/bin/python"

    # 隔离红线：绝不能动 E3/E5 在用的 venv
    local venv_real forbidden_real
    venv_real="$(readlink -f "$VENV")"
    for f in $FORBIDDEN_VENVS; do
        forbidden_real="$(readlink -f "$f" 2>/dev/null || echo "$f")"
        if [ "$venv_real" = "$forbidden_real" ]; then
            err "红线：差分 venv 指向了共享 venv $forbidden_real"
            dim "E3/E5 正在该 venv 上跑框架 —— 在那里替换官方 .so 会把它们的进程一起搞崩。"
            dim "请用独立 venv（默认 /home/lucy/opencuda-venv-diff）。"
            return $EXIT_ENV
        fi
    done

    if [ ! -f "$TOLERANCE" ]; then
        err "容差配置不存在：$TOLERANCE"; return $EXIT_ENV
    fi
    if [ ! -f "$CASES" ]; then
        err "用例目录不存在：$CASES"; return $EXIT_ENV
    fi
    if [ ! -f "$MANIFEST" ]; then
        err "版本清单不存在：$MANIFEST"; return $EXIT_ENV
    fi

    # 改名副本区（转发层按绝对路径 dlopen 它）。没有它 → 转发调用全返回 500
    # → 差分全红且看不出是配置问题（PM 踩过）。已在参数解析后自动推导（SA-0075）。
    if [ -n "${OPENCUDA_REAL_LIB_DIR:-}" ]; then
        if [ -d "$OPENCUDA_REAL_LIB_DIR" ]; then
            ok "改名副本区：$OPENCUDA_REAL_LIB_DIR"
            # manifest 陈旧护栏（SA-0075 · 已踩 6 次）：manifest 钉的是**绝对路径**，
            # 构建目录换代后（cp -r 旧 cuda-real）条目仍指向旧副本 → 基线侧静默
            # 加载旧目录。这里**只检测不修改**（消费点的行为修法待 PM 决策）。
            _real_dir="${OPENCUDA_REAL_LIB_DIR%/}"
            _m="$_real_dir/real_libs.manifest"
            if [ -f "$_m" ]; then
                _stale="$(grep -v '^#' "$_m" | grep -v '^[[:space:]]*$' |
                          awk -v d="$_real_dir/" '{ if (index($2, d) != 1) print }')"
                if [ -n "$_stale" ]; then
                    warn "real_libs.manifest 可能陈旧：有条目的副本路径不在 $_real_dir/ 内"
                    printf '%s\n' "$_stale" | while IFS= read -r _l; do dim "  $_l"; done
                    dim "  → 转发层会按 manifest 的绝对路径加载（可能是**旧构建目录**的副本）"
                    dim "  → 实际来源以日志「已加载官方库改名副本: <soname> -> <路径>」为准"
                    dim "  → 修复：python3 tools/forward/prepare_real_libs.py --out-dir $_real_dir"
                fi
            fi
        else
            warn "OPENCUDA_REAL_LIB_DIR 指向的目录不存在：$OPENCUDA_REAL_LIB_DIR"
            dim "  → 转发层会找不到官方库的改名副本 → 转发调用全部返回 500 → 差分会全红"
        fi
    else
        dim "改名副本区：未设置（转发层会用编译期默认值；若转发调用大量返回 500，先查这里）"
    fi

    # GPU
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        err "找不到 nvidia-smi —— 差分测试需要 GPU"; return $EXIT_ENV
    fi
    if ! nvidia-smi >/dev/null 2>&1; then
        err "nvidia-smi 执行失败 —— GPU 不可用"; return $EXIT_ENV
    fi

    mkdir -p "$OUT_DIR" || { err "无法创建输出目录：$OUT_DIR"; return $EXIT_ENV; }
    return $rc
}

# ── 还原（finally 语义）──────────────────────────────────────────────────
RESTORE_NEEDED=0
BACKUP_DIR=""

do_restore() {
    [ "$RESTORE_NEEDED" = "1" ] || return 0
    RESTORE_NEEDED=0
    step "还原官方 CUDA（finally 语义）"
    "$PY" "$LIBDIR/replace_libs.py" --allow-root "$ALLOW_ROOT" \
        restore --backup "$BACKUP_DIR" || { err "还原过程失败"; return 1; }
    "$PY" "$LIBDIR/replace_libs.py" --allow-root "$ALLOW_ROOT" \
        verify --backup "$BACKUP_DIR"
    local vr=$?
    if [ $vr -ne 0 ]; then
        err "还原校验失败 —— P0 事故：立即停止后续测试并上报人类"
        return $EXIT_P0_RESTORE
    fi
    ok "还原完成并通过校验（存在 + sha256 + 可 dlopen）"
    return 0
}

cleanup() {
    local rc=$?
    if [ "$RESTORE_NEEDED" = "1" ]; then
        warn "退出前触发还原（finally 语义）"
        do_restore || true
    fi
    # 只清理「看起来确实是临时工作目录」的路径，避免误删
    if [ "$KEEP_WORK" = "0" ] && [ -n "$WORK_DIR" ] && [ -d "$WORK_DIR" ] && [ "$DRILL_ONLY" != "2" ]; then
        case "$WORK_DIR" in
            /tmp/*|"${TMPDIR:-/tmp}"/*) rm -rf "$WORK_DIR" 2>/dev/null || true ;;
            *) warn "工作目录不在 /tmp 下，跳过清理：$WORK_DIR" ;;
        esac
    fi
    exit $rc
}

# ── 主流程 ───────────────────────────────────────────────────────────────
main() {
    printf '%s╔══════════════════════════════════════════════════════════════╗%s\n' "$C_INFO" "$C_OFF"
    printf '%s║  OpenCuda 差分测试 · CUDA 13.0 · 分支 13_0 · E4             ║%s\n' "$C_INFO" "$C_OFF"
    printf '%s╚══════════════════════════════════════════════════════════════╝%s\n' "$C_INFO" "$C_OFF"

    # ① 排他锁 —— 差分测试必须串行（R7 / §1.8）
    mkdir -p "$(dirname "$LOCK_FILE")" 2>/dev/null || true
    exec 9>"$LOCK_FILE" || { err "无法打开排他锁：$LOCK_FILE"; exit $EXIT_ENV; }
    if ! flock -n 9; then
        err "另一个差分测试正在运行（排他锁 $LOCK_FILE）—— 串行要求，本次退出"
        exit $EXIT_LOCKED
    fi
    info "已获得排他锁：$LOCK_FILE"

    step "前置检查"
    preflight
    local pfrc=$?
    if [ $pfrc -ne 0 ]; then
        err "前置检查不通过（退出码 $pfrc）"
        exit $pfrc
    fi
    ok "前置检查通过"

    # 只列用例目录（不跑任何东西）—— 必须在 cuBLAS 分支**之前**判定
    if [ "$DRILL_ONLY" = "2" ]; then
        list_cases
        exit $EXIT_OK
    fi

    # ── cuBLAS / cuBLASLt（M2）：独立分支，**不替换任何官方 .so** ──────────
    if [ "$TARGET" = "cublas" ] || [ "$TARGET" = "all" ]; then
        step "目标：cuBLAS / cuBLASLt 差分（M2）"
        run_cublas_flow
        local cublas_rc=$?
        if [ $cublas_rc -ne 0 ]; then
            err "cuBLAS 差分未通过（退出码 $cublas_rc）"
            [ "$TARGET" = "all" ] || exit $cublas_rc
        else
            ok "cuBLAS 差分全部通过"
            [ "$TARGET" = "all" ] || exit $EXIT_OK
        fi
    fi

    # ── cuDNN（M3）：独立分支，**不替换任何官方 .so** ─────────────────────
    if [ "$TARGET" = "cudnn" ] || [ "$TARGET" = "all" ]; then
        step "目标：cuDNN 差分（M3）"
        run_cudnn_flow
        local cudnn_rc=$?
        if [ $cudnn_rc -ne 0 ]; then
            err "cuDNN 差分未通过（退出码 $cudnn_rc）"
            [ "$TARGET" = "all" ] || exit $cudnn_rc
        else
            ok "cuDNN 差分全部通过"
            [ "$TARGET" = "all" ] || exit $EXIT_OK
        fi
    fi

    # 比较器自检：证明判定逻辑有判别力（差分框架最危险的失效模式是「永远全绿」）
    step "比较器自检（有判别力，不是橡皮图章）"
    if ! "$PY" "$LIBDIR/selftest_compare.py"; then
        err "比较器自检未通过 —— 判定逻辑不可信，必须先修比较器"
        exit $EXIT_ENV
    fi
    ok "比较器自检通过"

    # 定位可替换面
    step "定位可替换面（pip 落位）"
    local SITE_PACKAGES
    SITE_PACKAGES="$(cd "$VENV/lib/python3.12/site-packages" 2>/dev/null && pwd || echo "")"
    if [ -z "$SITE_PACKAGES" ]; then
        err "找不到 venv 的 site-packages：$VENV"; exit $EXIT_ENV
    fi
    ALLOW_ROOT="$SITE_PACKAGES"
    dim "site-packages：$SITE_PACKAGES"

    mkdir -p "$WORK_DIR"
    local LOC_JSON="$WORK_DIR/located.json"
    "$PY" "$LIBDIR/locate_libs.py" --manifest "$MANIFEST" \
        --site-packages "$SITE_PACKAGES" --out "$LOC_JSON" || { err "定位可替换面失败"; exit $EXIT_ENV; }

    local unresolved
    unresolved="$(jget "$LOC_JSON" unresolved)"
    if [ "$unresolved" != "[]" ]; then
        warn "manifest.lock 里有清单项在 pip 落位找不到对应文件（**已跳过，不静默**）："
        dim "$unresolved"
    fi
    local official_cudart
    official_cudart="$(jget_lib "$LOC_JSON" libcudart.so.13)"
    if [ -z "$official_cudart" ] || [ ! -f "$official_cudart" ]; then
        err "在 $SITE_PACKAGES 里找不到官方 libcudart.so.13 —— 无法建立官方基线"
        exit $EXIT_ENV
    fi
    ok "官方 libcudart：$official_cudart"

    # ③ 演练：故意让还原失败，确认工具能检出
    step "替换/还原工具演练（故意制造还原失败）"
    local DRILL_DIR="$WORK_DIR/drill"
    rm -rf "$DRILL_DIR"; mkdir -p "$DRILL_DIR"
    "$PY" "$LIBDIR/replace_libs.py" --allow-root "$ALLOW_ROOT" \
        drill --sandbox "$DRILL_DIR/sandbox" --lib "$official_cudart"
    local drill_rc=$?
    if [ $drill_rc -eq 3 ]; then
        ok "演练按预期检出注入的故障（退出码 3 = 检出成功）"
    elif [ $drill_rc -eq 4 ]; then
        err "演练未能检出注入的故障 —— 替换/还原工具不可信，必须先修工具"
        exit $EXIT_ENV
    else
        err "演练异常退出（退出码 $drill_rc）"
        exit $EXIT_ENV
    fi

    if [ "$DRILL_ONLY" = "1" ]; then
        ok "仅演练模式结束"
        exit $EXIT_OK
    fi

    # 确定「被测」那一侧
    step "确定被测实现"
    local SUBJECT_DIR="$WORK_DIR/subject"
    mkdir -p "$SUBJECT_DIR"
    local SUBJECT_KIND="opencuda"
    if [ -d "$IMPL_LIB_DIR" ]; then
        local n
        n="$(ls -1 "$IMPL_LIB_DIR" 2>/dev/null | wc -l)"
        if [ "$n" -gt 0 ]; then
            cp -f "$IMPL_LIB_DIR"/* "$SUBJECT_DIR"/ 2>/dev/null || true
            SUBJECT_KIND="opencuda"
            dim "本实现产物目录：$IMPL_LIB_DIR（$n 个文件）"
        fi
    fi
    if [ ! -f "$SUBJECT_DIR/libcudart.so.13" ]; then
        # M0 自检模式：没有本实现产物 → 用官方库的字节副本当被测
        SUBJECT_KIND="official_copy"
        cp -f "$official_cudart" "$SUBJECT_DIR/libcudart.so.13"
        warn "没有找到本实现的 libcudart.so.13（$IMPL_LIB_DIR）"
        dim "→ 进入 **M0 自检模式**：用官方库的字节副本当被测，跑通整条流水线"
        dim "  （替换 / 还原 / 校验 / 两段隔离 / 比对 全部真实执行，不是空跑）"
    fi
    SUBJECT_LIB="$SUBJECT_DIR/libcudart.so.13"
    ok "被测侧：$SUBJECT_LIB（kind=$SUBJECT_KIND）"

    # 「产物放错」防线（SA-0018 第二轮）
    # 产物目录里若是**官方原件**（误放 / 构建错 / 被官方原件顶替）→
    # 被测侧其实还是官方 → 差分必然全绿（假绿），**而且失败方式是「绿色」**。
    # 这是最常见的人为失误。
    #
    # ⚠️ 判的是【源文件】不是隔离副本：隔离副本的 DT_SONAME 被**原地**改写过
    #    → 它的 sha256 必然与官方不同 → 判它没有意义（永远判不出「放错」）。
    # ⚠️ M0 自检模式（official_copy）**不判**：那里的被测侧**就是**官方副本，
    #    那是声明式的流水线自检，不是「放错」。
    #
    # 说明：cuBLAS 流程的同一道防线在**探针里**（probe_cublas.py 的
    # --subject-kind），因为它对「直接调用探针」的场景也有效；
    # libcudart 流程走 diff_driver.py（不在本轮白名单）→ 防线放在这里。
    if [ "$SUBJECT_KIND" = "opencuda" ]; then
        local _h_official _h_subject
        _h_official="$(sha256sum "$official_cudart" 2>/dev/null | cut -d' ' -f1)"
        _h_subject="$(sha256sum "$SUBJECT_LIB" 2>/dev/null | cut -d' ' -f1)"
        if [ -n "$_h_official" ] && [ "$_h_official" = "$_h_subject" ]; then
            err "P0：被测侧其实就是官方代码 —— 差分必然全绿（假绿），拒绝产出"
            dim "  被测侧 $SUBJECT_LIB 与官方原件 $official_cudart 逐字节相同"
            dim "  → 产物目录里放的是官方库？或产物被官方原件顶替？"
            dim "  → 检查产物目录：$IMPL_LIB_DIR"
            exit $EXIT_ISOLATION
        fi
    fi

    # ④ 备份官方库
    step "备份官方 CUDA（目录清单 + sha256）"
    BACKUP_DIR="$WORK_DIR/backup"
    rm -rf "$BACKUP_DIR"
    # 备份「清单里声明可替换、且磁盘上确实存在」的每一个文件
    local libfiles=()
    while IFS= read -r f; do
        [ -n "$f" ] && libfiles+=(--libfile "$f")
    done < <("$PY" - "$LOC_JSON" <<'PYEOF'
import json, sys
doc = json.load(open(sys.argv[1], encoding="utf-8"))
for path in doc["libraries"].values():
    print(path)
PYEOF
)
    if [ ${#libfiles[@]} -eq 0 ]; then
        err "找不到任何可替换的库文件"; exit $EXIT_ENV
    fi
    "$PY" "$LIBDIR/replace_libs.py" --allow-root "$ALLOW_ROOT" \
        backup "${libfiles[@]}" --out "$BACKUP_DIR" \
        || { err "备份失败"; exit $EXIT_ENV; }
    ok "已备份（清单：$BACKUP_DIR/manifest.tsv · 目录清单：$BACKUP_DIR/listing.txt）"

    trap cleanup EXIT

    # ⑤ 同一进程内跑两段
    step "同一进程内跑「官方基线」与「被测」两段（AGENTS.md §9.2）"
    "$PY" "$LIBDIR/diff_driver.py" two-segment \
        --baseline-lib "$official_cudart" \
        --subject-lib "$SUBJECT_LIB" \
        --cases "$CASES" \
        --out-dir "$WORK_DIR/segments" \
        --work-dir "$WORK_DIR/iso"
    local drv_rc=$?
    if [ $drv_rc -ne 0 ]; then
        err "两段差分运行失败（退出码 $drv_rc）"
        if [ $drv_rc -eq 5 ]; then
            err "隔离失败：两段可能加载到同一个对象 —— 结果无效（P0）"
        fi
        exit $EXIT_ISOLATION
    fi

    # ⑥ 替换官方库
    step "替换官方 libcudart（本实现占用原 soname）"
    RESTORE_NEEDED=1
    "$PY" "$LIBDIR/replace_libs.py" --allow-root "$ALLOW_ROOT" \
        replace --backup "$BACKUP_DIR" --source-dir "$SUBJECT_DIR" \
        || { err "替换失败"; exit $EXIT_ENV; }

    # ⑦ 跑「替换后」那一侧
    step "跑「替换后」那一侧（端到端）"
    local installed="$SITE_PACKAGES/nvidia/cu13/lib/libcudart.so.13"
    "$PY" "$LIBDIR/diff_driver.py" probe \
        --lib "$installed" --cases "$CASES" \
        --out "$WORK_DIR/segments/subject_installed.json" \
        || { err "替换后运行失败"; exit $EXIT_ENV; }

    # ⑧⑨ 还原 + 校验（finally 语义）
    do_restore
    local restore_rc=$?
    if [ $restore_rc -ne 0 ]; then
        err "还原校验失败 —— P0 事故：后续测试全部停止，已上报"
        exit $restore_rc
    fi

    # ⑩ 比对
    step "比对（容差来自 $TOLERANCE）"
    "$PY" "$LIBDIR/compare.py" \
        --tolerance "$TOLERANCE" \
        --catalogue "$CASES" \
        --pair "inproc=$WORK_DIR/segments/baseline.json,$WORK_DIR/segments/subject.json" \
        --pair "installed=$WORK_DIR/segments/baseline.json,$WORK_DIR/segments/subject_installed.json" \
        --out-dir "$OUT_DIR" \
        --baseline-source "$official_cudart" \
        --subject-source "$SUBJECT_LIB (kind=$SUBJECT_KIND)" \
        --environment "$(uname -srm) · $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
    local cmp_rc=$?

    # 最终完整性复核
    step "最终完整性复核（官方库校验和是否与备份一致）"
    "$PY" "$LIBDIR/replace_libs.py" --allow-root "$ALLOW_ROOT" \
        verify --backup "$BACKUP_DIR" || { err "最终复核失败 —— P0"; exit $EXIT_P0_RESTORE; }
    ok "官方库已完全还原"

    step "结果"
    dim "结果表：$OUT_DIR/results.tsv"
    dim "汇总：  $OUT_DIR/summary.json / $OUT_DIR/summary.md"

    if [ $cmp_rc -ne 0 ]; then
        err "差分比对未通过"
        exit $EXIT_DIFF_FAIL
    fi
    ok "差分比对全部通过"
    exit $EXIT_OK
}

main "$@"
