#!/usr/bin/env bash
#
# OpenCuda · 容器内运行入口（E2 产出物）
#
# 用途：在 WSL2 的 Ubuntu-24.04（OpenCuda 专用发行版）里，以 NVIDIA 官方 CUDA 13.0
#       镜像为底，跑 OpenCuda 自己的构建 / 差分探针 / 官方基线对照。
#
# ⚠️ 边界（最容易被误解的地方，详见 docker/README.md）：
#   容器镜像 ≠ 框架跑官方 CUDA 的地方。
#   PyTorch 真正加载的官方 CUDA 库在 <venv>/.../site-packages/nvidia/cu13/lib/，
#   由 libtorch_cuda.so 的 RPATH 决定 —— 既不是 apt 的路径，也不是镜像里的。
#   框架在宿主 venv 里跑；本脚本只负责「我们自己的程序」与「隔离对照」。
#
# 用法：
#   ./scripts/run_container.sh                 # 交互式 shell（推荐）
#   ./scripts/run_container.sh --check         # 自检：GPU 可见 + 库解析路径 + 三条红线
#   ./scripts/run_container.sh -- nvcc --version
#   ./scripts/run_container.sh --build         # 构建镜像（便捷封装；构建权属构建 Agent）
#
# 退出码：0 成功 · 1 容器内命令失败 · 2 参数/环境错误
#
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# ── 默认值 ───────────────────────────────────────────────────────────────────
IMAGE="${OPENCUDA_IMAGE:-opencuda:13.0.3-base}"
GPU_SPEC="${OPENCUDA_GPU_SPEC:-all}"
BUILD_DIR="${OPENCUDA_BUILD_DIR:-${HOME}/opencuda-build}"
BUILD_MOUNT="/opt/opencuda-build"
REPO="${ROOT}"
REPO_MOUNT="/workspace/OpenCuda"
LIB_DIR=""
LIB_MOUNT="/opt/opencuda/lib"
EXPECT_GPU="${OPENCUDA_EXPECT_GPU:-RTX 4070}"

MODE="shell"
DO_BUILD=0
DO_PULL=0
MOUNT_REPO=1
MOUNT_REPO_RW=0
CMD_OVERRIDE=()
MOUNT_ARGS=()
GPU_ARGS=()
ENV_ARGS=()
WORKDIR_ARGS=()

# ── 输出 helpers ─────────────────────────────────────────────────────────────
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
OpenCuda 容器入口（CUDA 13.0 · 分支 13_0 · 镜像 nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04）

用法：
  $0 [选项] [-- 容器内命令...]

选项：
  --image <tag>       镜像 tag（默认 ${IMAGE}）
  --gpus <spec>       GPU 透传给 docker（默认 all；写 none 表示不传 --gpus）
  --check             自检模式：进容器跑 nvidia-smi + 库解析路径 + 三条红线
  --build             构建镜像（docker build -f docker/Dockerfile.cuda13.0 ...）
  --pull              拉取镜像（docker pull）
  --repo <dir>        挂进容器的仓库路径（默认：脚本所在仓库）
  --build-dir <dir>   构建目录（默认 ${BUILD_DIR}）——**必须在 WSL 本地 ext4 上**
  --lib-dir <dir>     本实现 .so 的宿主目录（默认 <build-dir>/lib），非空时挂到 ${LIB_MOUNT}
  --rw                仓库以可写方式挂载（默认只读）
  --no-mount          不挂载仓库与构建目录（纯镜像自检）
  --expect-gpu <s>    期望看到的 GPU 名称（默认 ${EXPECT_GPU}）
  --help, -h          显示本帮助

环境变量：
  OPENCUDA_IMAGE / OPENCUDA_GPU_SPEC / OPENCUDA_BUILD_DIR / OPENCUDA_EXPECT_GPU

红线（脚本内已做检查）：
  · 构建目录不得放在 /mnt/*（9p/DrvFs）—— 小文件 I/O 极慢，会把编译拖垮
  · 绝不挂载覆盖 /usr/lib/wsl/lib 与 /usr/lib/wsl/drivers（宿主驱动栈）
  · 绝不把 /usr/local/cuda/compat 加进 LD_LIBRARY_PATH（会盖掉宿主驱动 → CUDA 崩）
EOF
}

# ── 参数解析 ─────────────────────────────────────────────────────────────────
while [ $# -gt 0 ]; do
    case "$1" in
        --image)
            shift; [ $# -gt 0 ] || { err "--image 缺参数"; exit 2; }; IMAGE="$1" ;;
        --gpus)
            shift; [ $# -gt 0 ] || { err "--gpus 缺参数"; exit 2; }; GPU_SPEC="$1" ;;
        --check)
            MODE="check" ;;
        --build)
            DO_BUILD=1 ;;
        --pull)
            DO_PULL=1 ;;
        --repo)
            shift; [ $# -gt 0 ] || { err "--repo 缺参数"; exit 2; }; REPO="$1" ;;
        --build-dir)
            shift; [ $# -gt 0 ] || { err "--build-dir 缺参数"; exit 2; }; BUILD_DIR="$1" ;;
        --lib-dir)
            shift; [ $# -gt 0 ] || { err "--lib-dir 缺参数"; exit 2; }; LIB_DIR="$1" ;;
        --rw)
            MOUNT_REPO_RW=1 ;;
        --no-mount)
            MOUNT_REPO=0 ;;
        --expect-gpu)
            shift; [ $# -gt 0 ] || { err "--expect-gpu 缺参数"; exit 2; }; EXPECT_GPU="$1" ;;
        --help|-h)
            usage; exit 0 ;;
        --)
            shift
            while [ $# -gt 0 ]; do CMD_OVERRIDE+=("$1"); shift; done
            [ "$MODE" = "check" ] || MODE="cmd"
            ;;
        *)
            err "未知参数: $1"; echo >&2; usage >&2; exit 2 ;;
    esac
    shift
done

# ── 环境检查 ─────────────────────────────────────────────────────────────────
ensure_docker() {
    if ! command -v docker >/dev/null 2>&1; then
        err "找不到 docker 命令 —— 本脚本必须在装了 Docker CE 的 WSL2 Ubuntu-24.04 内运行"
        exit 2
    fi
    if ! docker info >/dev/null 2>&1; then
        err "无法访问 Docker API。"
        err "若是「permission denied while trying to connect to the docker API」："
        err "  · 组关系在「登录时」继承 → 退出并重进 WSL（wsl -d Ubuntu-24.04）即可"
        err "  · 临时方案：newgrp docker"
        err "  · **不要**用 sudo docker 代替（会污染容器内文件属主）"
        exit 2
    fi
}

# 构建目录必须在 WSL 本地 ext4 上（AGENTS.md §8.2）：/mnt/* 是 9p/DrvFs，小文件 I/O 极慢。
check_build_dir() {
    case "$BUILD_DIR" in
        /mnt/*|/media/*|/drives/*|/mnt)
            err "构建目录不能放在 /mnt/* 上：那是 9p/DrvFs，小文件 I/O 极慢，会把编译时间拖成几十倍。"
            err "请改用 WSL 本地 ext4 目录，例如： --build-dir \$HOME/opencuda-build"
            exit 2
            ;;
    esac
    if [ ! -d "$BUILD_DIR" ]; then
        info "创建构建目录：${BUILD_DIR}"
        mkdir -p "$BUILD_DIR" || { err "创建失败：${BUILD_DIR}"; exit 2; }
    fi
    if ! touch "$BUILD_DIR/.opencuda-write-test" 2>/dev/null; then
        err "构建目录不可写：${BUILD_DIR}"; exit 2
    fi
    rm -f "$BUILD_DIR/.opencuda-write-test"
}

# ── 镜像构建 / 拉取（便捷封装；正式构建权归构建 Agent，见 AGENTS.md §1.13）──
do_build() {
    step "构建镜像 ${IMAGE}"
    dim "context : ${ROOT}/docker"
    dim "file    : ${ROOT}/docker/Dockerfile.cuda13.0"
    docker build \
        -f "${ROOT}/docker/Dockerfile.cuda13.0" \
        -t "${IMAGE}" \
        "${ROOT}/docker" \
        || { err "docker build 失败"; exit 1; }
    ok "镜像 ${IMAGE} 构建完成"
}

do_pull() {
    step "拉取镜像 ${IMAGE}"
    docker pull "${IMAGE}" || { err "docker pull 失败（Docker Hub 直连不通时依赖 daemon.json 里的 registry-mirrors）"; exit 1; }
    ok "镜像 ${IMAGE} 拉取完成"
}

# ── 组装 docker run 参数 ────────────────────────────────────────────────────
GPU_ARGS=()
if [ "${GPU_SPEC}" != "none" ]; then
    GPU_ARGS=(--gpus "${GPU_SPEC}")
fi

ENV_ARGS=(
    -e "OPENCUDA_REPO=${REPO_MOUNT}"
    -e "OPENCUDA_BUILD_DIR=${BUILD_MOUNT}"
    -e "OPENCUDA_BUILD_HOST_DIR=${BUILD_DIR}"
    -e "OPENCUDA_LIB_DIR=${LIB_MOUNT}"
    -e "OPENCUDA_EXPECT_GPU=${EXPECT_GPU}"
)

WORKDIR_ARGS=()

# 组装挂载参数。**必须在 LIB_DIR / BUILD_DIR 定下来之后**才调用。
build_docker_args() {
    MOUNT_ARGS=()
    WORKDIR_ARGS=()

    if [ "$MOUNT_REPO" -eq 0 ]; then
        return 0
    fi

    # 红线 R3：绝不挂载 /usr/lib/wsl/lib 与 /usr/lib/wsl/drivers（宿主驱动栈）。
    RO="ro"; [ "$MOUNT_REPO_RW" -eq 1 ] && RO="rw"
    MOUNT_ARGS+=(-v "${REPO}:${REPO_MOUNT}:${RO}")
    # 构建目录：WSL 本地 ext4 → 容器内 /opt/opencuda-build
    MOUNT_ARGS+=(-v "${BUILD_DIR}:${BUILD_MOUNT}:rw")
    # 本实现 .so 安装点：宿主构建产物 → 容器内 /opt/opencuda/lib
    if [ -n "$LIB_DIR" ] && [ -d "$LIB_DIR" ] && [ -n "$(ls -A "$LIB_DIR" 2>/dev/null)" ]; then
        MOUNT_ARGS+=(-v "${LIB_DIR}:${LIB_MOUNT}:ro")
        dim "安装点挂载：${LIB_DIR} → ${LIB_MOUNT}（本实现 .so 优先于官方同名 soname）"
    else
        dim "安装点：${LIB_MOUNT} 为空（未挂载宿主产物；若已把 .so 放进 docker/artifacts/ 则用镜像内置的）"
    fi

    WORKDIR_ARGS=(-w "${REPO_MOUNT}")
}

# ── 主流程 ───────────────────────────────────────────────────────────────────
main() {
    printf '%s╔══════════════════════════════════════════════════════════════╗%s\n' "$C_INFO" "$C_OFF"
    printf '%s║  OpenCuda 容器入口 · CUDA 13.0 · 分支 13_0                    ║%s\n' "$C_INFO" "$C_OFF"
    printf '%s╚══════════════════════════════════════════════════════════════╝%s\n' "$C_INFO" "$C_OFF"
    dim "仓库根   : ${ROOT}"
    dim "镜像     : ${IMAGE}"
    dim "GPU 透传 : ${GPU_SPEC}"

    ensure_docker

    if [ "$DO_PULL" -eq 1 ]; then do_pull; fi
    if [ "$DO_BUILD" -eq 1 ]; then do_build; fi

    # 只在真的要进容器时才检查构建目录
    if [ "$MOUNT_REPO" -eq 1 ]; then
        check_build_dir
        if [ -z "$LIB_DIR" ]; then
            LIB_DIR="${BUILD_DIR}/lib"
            if [ ! -d "$LIB_DIR" ]; then mkdir -p "$LIB_DIR" 2>/dev/null || true; fi
        fi
    fi

    build_docker_args

    # 镜像是否存在
    if ! docker image inspect "${IMAGE}" >/dev/null 2>&1; then
        warn "本地没有镜像 ${IMAGE}"
        warn "请先构建（--build）或拉取（--pull）："
        warn "  docker build -f docker/Dockerfile.cuda13.0 -t ${IMAGE} docker"
        exit 2
    fi

    step "启动容器"
    dim "docker run --rm ${GPU_SPEC:+--gpus ${GPU_SPEC}} ... ${IMAGE}"

    case "$MODE" in
        check)
            docker run --rm \
                "${GPU_ARGS[@]}" \
                "${MOUNT_ARGS[@]}" \
                "${ENV_ARGS[@]}" \
                "${WORKDIR_ARGS[@]}" \
                "${IMAGE}" \
                /usr/local/bin/opencuda-check-driver
            rc=$?
            if [ "$rc" -eq 0 ]; then
                ok "自检通过"
            else
                err "自检未通过（退出码 ${rc}）"
            fi
            exit "$rc"
            ;;
        cmd)
            docker run --rm \
                "${GPU_ARGS[@]}" \
                "${MOUNT_ARGS[@]}" \
                "${ENV_ARGS[@]}" \
                "${WORKDIR_ARGS[@]}" \
                "${IMAGE}" \
                "${CMD_OVERRIDE[@]}"
            exit $?
            ;;
        shell)
            if [ -t 0 ] && [ -t 1 ]; then
                docker run --rm -it \
                    "${GPU_ARGS[@]}" \
                    "${MOUNT_ARGS[@]}" \
                    "${ENV_ARGS[@]}" \
                    "${WORKDIR_ARGS[@]}" \
                    "${IMAGE}" \
                    bash
            else
                warn "当前不是交互式终端，改用非交互模式（提示符不会出现）"
                docker run --rm \
                    "${GPU_ARGS[@]}" \
                    "${MOUNT_ARGS[@]}" \
                    "${ENV_ARGS[@]}" \
                    "${WORKDIR_ARGS[@]}" \
                    "${IMAGE}" \
                    bash
            fi
            exit $?
            ;;
    esac
}

main "$@"
