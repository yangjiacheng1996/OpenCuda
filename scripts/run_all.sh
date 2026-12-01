#!/usr/bin/env bash
#
# OpenCuda · 全流程入口脚本（E1 产出物）
#
# 串联顺序（每一步都做存在性检查；缺失的步骤给出清晰提示并跳过，不静默失败）：
#
#   1. setup       环境复现        → scripts/setup_env.sh          （E1 交付，本脚本拥有）
#   2. build       构建 + 单测     → scripts/build.sh              （PM 交付）
#   3. baseline    官方基线复跑    → tests/models/run_baseline.sh （E5 交付）
#   4. callgraph   调用图采集      → tools/callgraph/collect.sh    （E3 交付）
#   5. differential 差分测试       → tests/differential/run.sh      （E4 交付）
#   6. integration 端到端集成测试  → scripts/integration.sh         （PM 交付）
#   7. coverage    覆盖率报告生成  → tools/coverage/gen_coverage.py （E3 交付）
#
# 本脚本**只定义接口与调用顺序**，不实现 E3 / E4 的具体工作。
# 缺步骤时打印「缺什么 / 谁负责 / 期望的接口」并继续往下跑。
#
# 用法：
#   ./scripts/run_all.sh                 # 跑全部步骤
#   ./scripts/run_all.sh --skip-setup   # 跳过环境安装（假设环境已就绪）
#   ./scripts/run_all.sh --only callgraph differential
#   ./scripts/run_all.sh --list          # 只列出步骤与状态，不执行
#   ./scripts/run_all.sh --help
#
# 退出码：0 = 全部已执行步骤成功；1 = 有步骤失败；2 = 参数错误；
#         3 = 所有步骤都因「脚本尚不存在」被跳过（什么都没跑）。
#
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# ── 步骤定义（路径相对仓库根）──────────────────────────────────────────────
STEP_SETUP="scripts/setup_env.sh"
STEP_BUILD="scripts/build.sh"
STEP_BASELINE="tests/models/run_baseline.sh"
STEP_CALLGRAPH="tools/callgraph/collect.sh"
STEP_DIFFERENTIAL="tests/differential/run.sh"
STEP_INTEGRATION="scripts/integration.sh"
STEP_COVERAGE="tools/coverage/gen_coverage.py"

# 各步骤的执行入口：优先用同名的 .sh / .py；不存在时给出提示
declare -A STEP_CMD=(
    [setup]="$STEP_SETUP"
    [build]="$STEP_BUILD"
    [baseline]="$STEP_BASELINE"
    [callgraph]="$STEP_CALLGRAPH"
    [differential]="$STEP_DIFFERENTIAL"
    [integration]="$STEP_INTEGRATION"
    [coverage]="$STEP_COVERAGE"
)

declare -A STEP_OWNER=(
    [setup]="E1（环境与版本锁定 Agent）"
    [build]="PM（转发层构建入口）"
    [baseline]="E5（官方基线复现 Agent）"
    [callgraph]="E3（调用图采集 Agent）"
    [differential]="E4（差分测试框架 Agent）"
    [integration]="PM（端到端集成测试）"
    [coverage]="E3（调用图采集 Agent）"
)

declare -A STEP_PURPOSE=(
    [setup]="环境复现：apt 国内源 / 工具链 / Docker / CUDA 13.0 / venv + PyTorch"
    [build]="构建转发层产物（libcudart.so.13）+ 单元测试 + 产物体检 + 准备改名副本"
    [baseline]="在「未经改动的官方 CUDA 13.0」上跑通选定模型，留下带指纹的基线输出"
    [callgraph]="采集框架在真实模型上调用到的 CUDA 库与符号，产出 docs/callgraph/*.json"
    [differential]="同输入、同设备、同调用序列下对比「官方 CUDA」与「OpenCuda」的行为"
    [integration]="在专用目录里用我们的产物顶替官方库，跑模型并与官方基线逐位比对"
    [coverage]="读 coverage.csv 与调用图 JSON，生成覆盖率报告 docs/reports/coverage.md"
)

declare -A STEP_ORDER=( [setup]=1 [build]=2 [baseline]=3 [callgraph]=4 [differential]=5 [integration]=6 [coverage]=7 )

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
step() { printf '\n%s==> %s%s\n' "$C_INFO" "$*" "$C_OFF"; }
dim()  { printf '%s      %s%s\n' "$C_DIM" "$*" "$C_OFF"; }

usage() {
    cat <<EOF
OpenCuda 全流程入口（CUDA 13.0 · 分支 13_0）

用法：
  $0 [选项] [步骤名...]

步骤（按此顺序执行）：
  setup         $STEP_SETUP
                ${STEP_PURPOSE[setup]}
  build         $STEP_BUILD
                ${STEP_PURPOSE[build]}
  baseline      $STEP_BASELINE
                ${STEP_PURPOSE[baseline]}
  callgraph     $STEP_CALLGRAPH
                ${STEP_PURPOSE[callgraph]}
  differential  $STEP_DIFFERENTIAL
                ${STEP_PURPOSE[differential]}
  integration   $STEP_INTEGRATION
                ${STEP_PURPOSE[integration]}
  coverage      $STEP_COVERAGE
                ${STEP_PURPOSE[coverage]}

选项：
  --skip-setup   跳过 setup 步骤（环境已就绪时用）
  --only <步骤…> 只跑指定步骤（可给多个）
  --list         只列出步骤与存在状态，不执行
  --help, -h     显示本帮助

环境变量：
  OPENCUDA_SETUP_ARGS  传给 setup 步骤的额外参数（如 "--skip-torch"）

退出码：0 全部成功 · 1 有步骤失败 · 2 参数错误 · 3 全部步骤被跳过
EOF
}

# ── 参数解析 ───────────────────────────────────────────────────────────────
SKIP_SETUP=0
LIST_ONLY=0
declare -a ONLY=()

while [ $# -gt 0 ]; do
    case "$1" in
        --skip-setup) SKIP_SETUP=1 ;;
        --only)
            shift
            while [ $# -gt 0 ] && [ "$1" != "--" ] && [[ "$1" != -* ]]; do
                ONLY+=("$1"); shift
            done
            ;;
        --list) LIST_ONLY=1 ;;
        --help|-h) usage; exit 0 ;;
        *) echo "未知参数: $1" >&2; echo >&2; usage >&2; exit 2 ;;
    esac
    shift
done

for s in "${ONLY[@]+"${ONLY[@]}"}"; do
    if [ -z "${STEP_CMD[$s]+x}" ]; then
        err "未知步骤: $s"
        err "可用步骤: setup build baseline callgraph differential integration coverage"
        exit 2
    fi
done

wanted() {
    local name="$1"
    if [ "${#ONLY[@]}" -gt 0 ]; then
        local s
        for s in "${ONLY[@]}"; do [ "$s" = "$name" ] && return 0; done
        return 1
    fi
    return 0
}

# ── 步骤状态 ───────────────────────────────────────────────────────────────
step_exists() {
    local p="$1"
    [ -f "${ROOT}/${p}" ] && [ -x "${ROOT}/${p}" ]
}

list_steps() {
    step "步骤清单"
    local name p
    for name in setup build baseline callgraph differential integration coverage; do
        p="${STEP_CMD[$name]}"
        if step_exists "$p"; then
            printf '  %s%-12s%s %s %s(exists)%s\n' "$C_OK" "$name" "$C_OFF" "$p" "$C_DIM" "$C_OFF"
        else
            printf '  %s%-12s%s %s %s(missing — 由 %s 提供)%s\n' \
                "$C_WARN" "$name" "$C_OFF" "$p" "$C_DIM" "${STEP_OWNER[$name]}" "$C_OFF"
        fi
    done
}

# ── 执行单个步骤 ───────────────────────────────────────────────────────────
RUN_SKIPPED=0
RUN_FAILED=0

run_step() {
    local name="$1"
    local p="${STEP_CMD[$name]}"

    step "步骤 ${STEP_ORDER[$name]} · $name —— ${STEP_PURPOSE[$name]}"

    if ! step_exists "$p"; then
        warn "脚本不存在，跳过：${p}"
        dim "负责方：${STEP_OWNER[$name]}"
        dim "期望接口：可执行文件，接受下列环境变量并以退出码表示成败 ——"
        case "$name" in
            setup)
                dim "    OPENCUDA_VENV    venv 路径"
                dim "    --check           只做断言不安装"
                ;;
            baseline)
                dim "    --check           复跑并与基线逐位比对（不重写基线）"
                ;;
            build)
                dim "    BUILD_DIR         构建目录（默认 ~/opencuda-build，必须在 ext4 上）"
                dim "    OPENCUDA_TEST_FILTER  只跑匹配的测试 suite"
                dim "    OPENCUDA_SKIP_TESTS=1  只构建不跑测试"
                ;;
            callgraph)
                dim "    OPENCUDA_MODEL    模型标识（决定输出文件名）"
                dim "    OPENCUDA_OUT_DIR  调用图 JSON 输出目录（默认 docs/callgraph）"
                ;;
            differential)
                dim "    OPENCUDA_OUT_DIR  差分结果输出目录（默认 tests/differential/out）"
                dim "    OPENCUDA_TOLERANCE 容差配置路径（默认 tests/differential/tolerance.json）"
                ;;
            integration)
                dim "    ART               我们的产物路径（默认 \$BUILD_DIR/libcudart.so.13）"
                dim "    OFF_VENV / IMP_VENV  官方侧 / 本实现侧 venv"
                ;;
            coverage)
                dim "    OPENCUDA_OUT_DIR  报告输出目录（默认 docs/reports）"
                dim "    OPENCUDA_COVERAGE_CSV 覆盖率矩阵路径（默认 docs/callgraph/coverage.csv）"
                ;;
        esac
        RUN_SKIPPED=$((RUN_SKIPPED + 1))
        return 0
    fi

    dim "执行：${p}"
    if [ "${p##*.}" = "py" ]; then
        python3 "${ROOT}/${p}"
    elif [ "$name" = "setup" ] && [ -n "${OPENCUDA_SETUP_ARGS:-}" ]; then
        # shellcheck disable=SC2086
        "${ROOT}/${p}" ${OPENCUDA_SETUP_ARGS}
    else
        "${ROOT}/${p}"
    fi
    local rc=$?
    if [ "$rc" -ne 0 ]; then
        err "${name} 失败（退出码 ${rc}）"
        RUN_FAILED=$((RUN_FAILED + 1))
        return 1
    fi
    ok "${name} 完成"
    return 0
}

# ── 主流程 ─────────────────────────────────────────────────────────────────
main() {
    printf '%s╔══════════════════════════════════════════════════════════════╗%s\n' "$C_INFO" "$C_OFF"
    printf '%s║  OpenCuda 全流程 · CUDA 13.0 · 分支 13_0                     ║%s\n' "$C_INFO" "$C_OFF"
    printf '%s╚══════════════════════════════════════════════════════════════╝%s\n' "$C_INFO" "$C_OFF"
    dim "仓库根：${ROOT}"

    list_steps

    if [ "$LIST_ONLY" -eq 1 ]; then
        step "只列清单，不执行（--list）"
        exit 0
    fi

    if [ "$SKIP_SETUP" -eq 1 ]; then
        info "已跳过 setup（--skip-setup）"
    elif wanted setup; then
        run_step setup
    fi

    if wanted build;       then run_step build;       fi
    if wanted baseline;    then run_step baseline;    fi
    if wanted callgraph;   then run_step callgraph;   fi
    if wanted differential; then run_step differential; fi
    if wanted integration;  then
        # 集成测试需要产物；没有就先提醒，而不是让 integration.sh 自己失败
        if [ ! -f "${BUILD_DIR:-$HOME/opencuda-build}/libcudart.so.13" ]; then
            warn "还没有构建产物，先跑 build 步骤（或用 ART=<路径> 指定产物）"
        fi
        run_step integration
    fi
    if wanted coverage;     then run_step coverage;     fi

    printf '\n%s════════ 汇总 ════════%s\n' "$C_INFO" "$C_OFF"
    dim "失败：${RUN_FAILED} · 跳过（脚本不存在）：${RUN_SKIPPED}"

    if [ "$RUN_FAILED" -gt 0 ]; then
        err "有 ${RUN_FAILED} 个步骤失败"
        exit 1
    fi
    if [ "$RUN_SKIPPED" -gt 0 ] && [ "$RUN_FAILED" -eq 0 ]; then
        if [ "${#ONLY[@]}" -gt 0 ] || [ "$SKIP_SETUP" -eq 1 ]; then
            warn "所有请求的步骤都因「脚本尚不存在」被跳过 —— 什么都没跑"
        else
            warn "部分步骤因「脚本尚不存在」被跳过 —— 等待 E3 / E4 交付后重跑"
        fi
        exit 3
    fi
    ok "全部步骤完成"
    exit 0
}

main "$@"
