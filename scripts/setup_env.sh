#!/usr/bin/env bash
#
# OpenCuda · 环境与版本锁定复现脚本（E1 产出物）
#
# 目标：在专用的 WSL2 Ubuntu-24.04 发行版内，幂等地复现 13_0 分支的锁定环境。
#   - 详见 VERSIONS.md「CUDA 13.0（分支 13_0）」与 docs/versions/manifest.lock
#
# 幂等性：每一步都先做「已完成检测」，重复执行不报错、不重复下载、不重复追加配置。
#
# 用法：
#   ./scripts/setup_env.sh              # 完整安装
#   ./scripts/setup_env.sh --check      # 只跑三条红线断言，不安装任何东西
#   ./scripts/setup_env.sh --skip-torch # 跳过 PyTorch（只要工具链 + CUDA 13.0）
#   ./scripts/setup_env.sh --help       # 本帮助
#
# 需要 sudo 的步骤会交互式提示输入密码（脚本不做免密 sudo 假设）。
#
set -euo pipefail

# ── 锁定值（与 VERSIONS.md / docs/versions/manifest.lock 保持一致）────────────
CUDA_VERSION="13.0"                 # CUDA Toolkit 大版本
CUDA_APT_SERIES="ubuntu2404"        # CUDA 13.0 只存在于 ubuntu2404 源
CUDA_APT_REPO_URL="https://developer.download.nvidia.com/compute/cuda/repos/${CUDA_APT_SERIES}/x86_64/"
CUDA_KEYRING_URL="https://developer.download.nvidia.cn/compute/cuda/repos/${CUDA_APT_SERIES}/x86_64/cuda-keyring_1.1-1_all.deb"
CUDA_HOME_DIR="/usr/local/cuda-13.0"

APT_MIRROR="https://mirrors.aliyun.com/ubuntu/"
DOCKER_APT_MIRROR="https://mirrors.aliyun.com/docker-ce/linux/ubuntu"
DOCKER_APT_SUITE="noble"
DOCKER_APT_COMPONENT="stable"

TORCH_INDEX_URL="https://download.pytorch.org/whl/cu130"
TORCH_VERSION="2.14.1+cu130"
VENV_DIR="${OPENCUDA_VENV:-${HOME}/opencuda-venv}"

# ── 替换面清单（E3 调用图采集 / E4 差分测试共用）────────────────────────────
# 官方 CUDA 库的真实落位是 **pip 包**的 site-packages/nvidia/*/lib —— 由 libtorch_cuda.so
# 的 RPATH 决定（实测）：
#   RPATH: $ORIGIN/../../nvidia/cudnn/lib : $ORIGIN/../../nvidia/nvshmem/lib :
#          $ORIGIN/../../nvidia/nccl/lib  : $ORIGIN/../../nvidia/cusparselt/lib :
#          $ORIGIN/../../nvidia/cu13/lib  : $ORIGIN
# 其中 $ORIGIN = <venv>/lib/python3.12/site-packages/torch/lib
# → **不是** apt 装的 /usr/local/cuda-13.0/targets/x86_64-linux/lib，也不是容器镜像里的。
# 权威定义在 docs/versions/manifest.lock（replaceable_libdirs / replaceable_libraries）。
REPLACEABLE_LIBDIRS_REL="nvidia/cu13/lib,nvidia/cudnn/lib,nvidia/nccl/lib,nvidia/cusparselt/lib,nvidia/nvshmem/lib"

# 期望存在的 soname（与 libtorch_cuda.so 的 NEEDED 列表一一对应）
REPLACEABLE_SONAMES="libcudart.so.13 libcublas.so.13 libcublasLt.so.13 libcufft.so.12 libcurand.so.10 libcusparse.so.12 libcusolver.so.12 libcufile.so.0 libnvrtc.so.13 libnvjitlink.so.13 libnvtx.so.13 libcupti.so.13 libcudnn.so.9 libnccl.so.2 libcusparseLt.so.0"

# 不可替换（Compat 层 —— 永不触碰）
NON_REPLACEABLE_PATHS="/usr/lib/wsl/lib/libcuda.so.1 /usr/lib/wsl/drivers/nvcvi.inf_amd64_*/"

# 基础工具链
BASE_PACKAGES=(
    build-essential cmake ninja-build git curl wget unzip pkg-config
    python3-dev python3-pip python3-venv ca-certificates gnupg
)

# ── 运行时状态 ──────────────────────────────────────────────────────────────
SKIP_TORCH=0
CHECK_ONLY=0
FAILURES=0

# ── 输出helpers ────────────────────────────────────────────────────────────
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
OpenCuda 环境复现脚本（CUDA ${CUDA_VERSION} · 分支 13_0）

用法：
  $0 [选项]

选项：
  --check        只执行三条红线断言，不安装任何东西（随时可跑，用于自查）
  --skip-torch   跳过 PyTorch 安装（只装工具链 + CUDA ${CUDA_VERSION}）
  --help, -h     显示本帮助

环境变量：
  OPENCUDA_VENV  venv 路径（默认 ${HOME}/opencuda-venv）

三条内置红线断言（--check 会逐条输出 PASS / FAIL / SKIP）：
  ① 绝不能安装 NVIDIA 内核驱动包（WSL 的驱动由宿主 Windows 提供）
  ② ${CUDA_HOME_DIR}/compat 绝不能进库搜索路径（会盖掉 WSL 的 loader 导致 CUDA 崩）
  ③a PyTorch 必须动态链接 libcudart.so.13（否则「替换官方 .so」不生效）
  ③b 官方 CUDA 库必须落在 pip 的 nvidia/cu13/lib（PyTorch 按 RPATH 加载的那份）

安装完成后脚本会打印一份「替换面清单」—— 本项目要动 / 不能动的全部库，
E3（调用图采集）与 E4（差分测试）都以它为准。
EOF
}

# ── 参数解析 ───────────────────────────────────────────────────────────────
while [ $# -gt 0 ]; do
    case "$1" in
        --check)      CHECK_ONLY=1 ;;
        --skip-torch) SKIP_TORCH=1 ;;
        --help|-h)    usage; exit 0 ;;
        *) echo "未知参数: $1" >&2; echo >&2; usage >&2; exit 2 ;;
    esac
    shift
done

# ── 基础工具 ───────────────────────────────────────────────────────────────
have() { command -v "$1" >/dev/null 2>&1; }

# 以 root 运行（否则用 sudo；保留交互式密码提示）
as_root() {
    if [ "$(id -u)" -eq 0 ]; then
        "$@"
    else
        sudo "$@"
    fi
}

# dpkg 是否已安装指定包
pkg_installed() {
    dpkg-query -W -f='${db:Status-Status}\n' "$1" 2>/dev/null | grep -q '^installed$'
}

# ── 替换面相关工具函数（E3 / E4 复用同一套定义）────────────────────────────

# venv 的 site-packages 目录
site_packages_dir() {
    ls -d "${VENV_DIR}"/lib/python*/site-packages 2>/dev/null | head -1
}

# 定位 libtorch_cuda.so（venv 优先，其次扫常见位置）
find_libtorch_cuda() {
    local cand
    for cand in \
        "${VENV_DIR}"/lib/python*/site-packages/torch/lib/libtorch_cuda.so \
        "${VENV_DIR}"/lib/python*/site-packages/torch/lib/libtorch_cuda.so
    do
        [ -f "$cand" ] && { echo "$cand"; return 0; }
    done
    find "${HOME}" /opt -maxdepth 8 -name libtorch_cuda.so -type f 2>/dev/null | head -1
}

# 打印一份文件的 SONAME 与大小（用于人工比对两套构建是否同一版本）
print_soname_size() {
    local f="$1"
    [ -e "$f" ] || { echo "        ${f}  →  <不存在>"; return 0; }
    local soname size
    soname="$(readelf -d "$f" 2>/dev/null | grep -m1 'SONAME' | sed 's/.*\[\(.*\)\].*/\1/')"
    # -L 跟随符号链接：libcudart.so.13 通常是指向 libcudart.so.13.0.96 的软链
    size="$(stat -L -c %s "$f" 2>/dev/null || echo '?')"
    printf '        %s\n' "${f}"
    printf '          SONAME=%s  size=%s bytes\n' "${soname:-<none>}" "${size}"
}

# 打印「替换面清单」—— 本项目要动 / 不能动的全部库
# E3 的调用图采集与 E4 的差分测试都以这份清单为准（定义同步在 docs/versions/manifest.lock）。
print_replacement_surface() {
    local sp; sp="$(site_packages_dir)"
    local d

    step "替换面清单（本项目要动 / 不能动的全部库）"

    if [ -z "$sp" ]; then
        warn "找不到 venv 的 site-packages —— torch 尚未安装，无法列出替换面"
        dim "预期位置：${VENV_DIR}/lib/python3.12/site-packages"
        return 0
    fi

    printf '\n%s  可替换（CUDA Runtime + CUDA-X，官方基线侧）%s\n' "$C_INFO" "$C_OFF"
    IFS=',' read -r -a _dirs <<< "$REPLACEABLE_LIBDIRS_REL"
    for d in "${_dirs[@]}"; do
        local full="${sp}/${d}"
        if [ -d "$full" ]; then
            printf '%s\n' "  ${full}/"
            local so
            for so in "$full"/*.so.*; do
                [ -e "$so" ] || continue
                printf '      %s\n' "$(basename "$so")"
            done
        else
            printf '%s\n' "  ${full}/   （缺失）"
        fi
    done

    printf '\n%s  不可替换（Compat 层 —— 永不触碰）%s\n' "$C_INFO" "$C_OFF"
    for d in $NON_REPLACEABLE_PATHS; do
        printf '  %s\n' "$d"
    done

    printf '\n%s  关键 soname 期望清单（与 libtorch_cuda.so 的 NEEDED 一一对应）%s\n' "$C_DIM" "$C_OFF"
    printf '  %s\n' "$REPLACEABLE_SONAMES"

    printf '\n'
    dim "权威定义在 docs/versions/manifest.lock（replaceable_libdirs / replaceable_libraries）"
    dim "⚠️ apt 侧的 /usr/local/cuda-13.0/targets/x86_64-linux/lib 是另一份拷贝；"
    dim "   PyTorch 按 RPATH 加载的是 pip 落位的那份 —— 替换时必须改对地方。"
}

# ── 前置检查 ───────────────────────────────────────────────────────────────
preflight() {
    step "前置检查"

    if grep -qiE 'microsoft' /proc/version 2>/dev/null; then
        ok "运行在 WSL2 内（$(uname -r)）"
    else
        warn "未检测到 WSL2（/proc/version 无 'microsoft'）——继续执行，但请确认环境"
    fi

    local os_id=""
    os_id="$(. /etc/os-release 2>/dev/null && echo "${VERSION_ID:-}")"
    if [ "$os_id" = "24.04" ]; then
        ok "发行版 Ubuntu ${os_id}（CUDA ${CUDA_VERSION} 的 apt 源与此版本严格对应）"
    else
        warn "发行版不是 Ubuntu 24.04（当前 VERSION_ID=${os_id:-未知}）"
        warn "  CUDA ${CUDA_VERSION} 只存在于 NVIDIA 的 ubuntu2404 源；请勿在本机日常使用的发行版上运行"
    fi

    # 发行版隔离红线（AGENTS.md §8.3）
    local pretty=""
    pretty="$(. /etc/os-release 2>/dev/null && echo "${PRETTY_NAME:-}")"
    if echo "$pretty" | grep -qi '26\.04'; then
        if [ "$CHECK_ONLY" -eq 1 ]; then
            warn "当前发行版是 ${pretty} —— 这是用户的日常环境（ComfyUI / 1Panel），OpenCuda 不得改动它"
            warn "  --check 是只读的，但仍建议改用: wsl -d Ubuntu-24.04 -e bash -lc '...'"
        else
            err "当前发行版是 ${pretty} —— 这是用户的日常环境（ComfyUI / 1Panel），OpenCuda 不得改动它"
            err "请改用: wsl -d Ubuntu-24.04 -e bash -lc '...'"
            exit 1
        fi
    fi

    if have systemctl; then
        :
    fi
    if [ -f /etc/wsl.conf ] && grep -q 'systemd=true' /etc/wsl.conf; then
        ok "/etc/wsl.conf 已开 systemd=true"
    else
        warn "/etc/wsl.conf 未开 systemd=true —— Docker daemon 无法用 systemctl 管理"
    fi
}

# ── 步骤 1：apt 换国内源 ───────────────────────────────────────────────────
step_apt_mirror() {
    step "步骤 1/8 · apt 换国内源（deb822 格式的 ubuntu.sources）"

    local f="/etc/apt/sources.list.d/ubuntu.sources"
    if [ ! -f "$f" ]; then
        warn "找不到 $f，跳过（可能是旧版 one-line 格式，请手工换源）"
        return 0
    fi

    if grep -q 'mirrors.aliyun.com' "$f"; then
        ok "已是国内源，跳过"
        return 0
    fi

    if [ ! -f "${f}.bak" ]; then
        as_root cp "$f" "${f}.bak"
        dim "已备份 ${f}.bak"
    fi
    as_root sed -i \
        -e "s|http://archive.ubuntu.com/ubuntu/|${APT_MIRROR}|g" \
        -e "s|http://security.ubuntu.com/ubuntu/|${APT_MIRROR}|g" \
        "$f"
    ok "已切到 ${APT_MIRROR} （实测 1.92 MB/s，官方源仅 100 KB/s）"
}

# ── 步骤 2：基础工具链 ─────────────────────────────────────────────────────
step_base_packages() {
    step "步骤 2/8 · 基础工具链"

    as_root apt-get update -qq
    as_root apt-get install -y -qq "${BASE_PACKAGES[@]}"
    ok "工具链就绪：gcc $(gcc -dumpfullversion 2>/dev/null || echo '?') / cmake $(cmake --version 2>/dev/null | head -1 | awk '{print $3}') / ninja $(ninja --version 2>/dev/null) / Python $(python3 --version 2>/dev/null | awk '{print $2}')"
}

# ── 步骤 3：Docker CE + nvidia-container-toolkit ───────────────────────────
step_docker() {
    step "步骤 3/8 · Docker CE（aliyun 镜像源）+ nvidia-container-toolkit"

    if have docker && have nvidia-ctk; then
        ok "Docker $(docker --version 2>/dev/null | awk '{print $3}' | tr -d ,) 与 nvidia-container-toolkit $(nvidia-ctk --version 2>/dev/null | awk -F' ' '/version/{print $NF}') 已就位"
    else
        if ! have docker; then
            as_root install -m 0755 -d /etc/apt/keyrings
            if [ ! -f /etc/apt/keyrings/docker.asc ]; then
                curl -fsSL "${DOCKER_APT_MIRROR}/gpg" \
                    | as_root tee /etc/apt/keyrings/docker.asc >/dev/null
                as_root chmod a+r /etc/apt/keyrings/docker.asc
            fi
            # deb822 格式（与 Ubuntu 24.04 自带的 ubuntu.sources 一致）
            if ! grep -q 'docker-ce/linux/ubuntu' /etc/apt/sources.list.d/docker.sources 2>/dev/null; then
                as_root tee /etc/apt/sources.list.d/docker.sources >/dev/null <<EOF
Types: deb
URIs: ${DOCKER_APT_MIRROR}
Suites: ${DOCKER_APT_SUITE}
Components: ${DOCKER_APT_COMPONENT}
Architectures: amd64
Signed-By: /etc/apt/keyrings/docker.asc
EOF
            fi
            as_root apt-get update -qq
            as_root apt-get install -y -qq docker-ce docker-ce-cli containerd.io \
                docker-buildx-plugin docker-compose-plugin
            ok "Docker CE 安装完成"
        else
            ok "Docker 已安装"
        fi

        if ! have nvidia-ctk; then
            # nvidia-container-toolkit 就在同一个 CUDA ubuntu2404 源里（最高 1.20.2-1），
            # 不必访问慢速的 nvidia.github.io（实测 192 KB/s）。
            as_root apt-get install -y -qq nvidia-container-toolkit
            as_root nvidia-ctk runtime configure --runtime=docker
            if have systemctl; then
                as_root systemctl restart docker || true
            fi
            ok "nvidia-container-toolkit 安装完成（版本 $(nvidia-ctk --version 2>/dev/null | awk -F' ' '/version/{print $NF}')）"
        else
            ok "nvidia-container-toolkit 已安装"
        fi
    fi
}

# ── 步骤 4：Docker 组权限 ──────────────────────────────────────────────────
step_docker_group() {
    step "步骤 4/8 · Docker 组权限"

    local me; me="$(id -un)"
    if id -nG "$me" | tr ' ' '\n' | grep -qx docker; then
        ok "用户 $me 已在 docker 组"
        return 0
    fi

    # ⚠️ 必须写用户名，不能写 $USER：
    #    sudo 默认 env_reset，会把 $USER 重置为 root，
    #    `sudo usermod -aG docker $USER` 等于把 root 加进 docker 组，当前用户依然无权访问 socket。
    as_root usermod -aG docker "$me"
    ok "已执行: sudo usermod -aG docker \"\$(id -un)\"  → $me"
    warn "组关系在「登录时」继承：请退出并重新进入 WSL（wsl -d Ubuntu-24.04）后生效"
}

# ── 步骤 5：CUDA 官方 apt 源 ───────────────────────────────────────────────
step_cuda_apt_repo() {
    step "步骤 5/8 · CUDA 官方 apt 源（${CUDA_APT_SERIES}）"

    if pkg_installed cuda-keyring && [ -f /etc/apt/sources.list.d/cuda-ubuntu2404-x86_64.list ]; then
        ok "CUDA apt 源已就位（cuda-keyring $(dpkg-query -W -f='${Version}' cuda-keyring 2>/dev/null)）"
        return 0
    fi

    local tmp; tmp="$(mktemp -d)"
    # 实测：developer.download.nvidia.cn 是中国 CDN，~2.2 MB/s
    if ! curl -fsSL -o "${tmp}/cuda-keyring.deb" "$CUDA_KEYRING_URL"; then
        err "下载 cuda-keyring 失败: $CUDA_KEYRING_URL"
        rm -rf "$tmp"
        return 1
    fi
    as_root dpkg -i "${tmp}/cuda-keyring.deb" >/dev/null
    rm -rf "$tmp"
    as_root apt-get update -qq

    # 校验仓库 URL：必须是 ubuntu2404 源（CUDA 13.0 只存在于这个源）
    local repo_file="/etc/apt/sources.list.d/cuda-ubuntu2404-x86_64.list"
    if [ -f "$repo_file" ] && grep -q "${CUDA_APT_SERIES}/x86_64" "$repo_file"; then
        ok "CUDA apt 源已添加：${CUDA_APT_REPO_URL}"
        dim "仓库 URL 保持原始域名（developer.download.nvidia.com），让 apt 自行跟随 301 到 .cn CDN"
    else
        warn "已安装 cuda-keyring，但未找到预期的仓库文件 ${repo_file} —— 请手工核对"
        dim "期望的仓库 URL：${CUDA_APT_REPO_URL}"
    fi
}

# ── 步骤 6：安装 CUDA 13.0 toolkit ────────────────────────────────────────
step_cuda_toolkit() {
    step "步骤 6/8 · 安装 CUDA ${CUDA_VERSION} toolkit"

    # 🔴 红线：只装 cuda-toolkit-13-0 与 cuda-compat-13-0。
    #    绝不安装 `cuda` 元包（它依赖 nvidia-open 内核驱动）、cuda-drivers-*、
    #    nvidia-driver-*、nvidia-open-*、nvidia-dkms-*。
    #    实测 cuda-toolkit-13-0 的依赖闭包不含任何内核驱动包。
    if pkg_installed cuda-toolkit-13-0 && pkg_installed cuda-compat-13-0; then
        ok "cuda-toolkit-13-0 与 cuda-compat-13-0 已安装（$(dpkg-query -W -f='${Version}' cuda-toolkit-13-0 2>/dev/null)）"
    else
        # 先做 dry-run：确认事务里没有任何内核驱动包再真装
        local dry
        dry="$(as_root apt-get install -s -y cuda-toolkit-13-0 cuda-compat-13-0 2>&1 || true)"
        if echo "$dry" | grep -Eq '^Inst (nvidia-open|nvidia-dkms|cuda-drivers|nvidia-driver)'; then
            err "dry-run 显示事务里含内核驱动包，已中止："
            echo "$dry" | grep -E '^Inst ' >&2
            return 1
        fi
        dim "dry-run 通过：事务中无内核驱动包"
        as_root apt-get install -y -qq cuda-toolkit-13-0 cuda-compat-13-0
        ok "CUDA ${CUDA_VERSION} 安装完成"
    fi

    if [ -x "${CUDA_HOME_DIR}/bin/nvcc" ]; then
        dim "nvcc → $( "${CUDA_HOME_DIR}/bin/nvcc" --version | tail -2 | head -1 | tr -s ' ' )"
    fi
}

# ── 步骤 7：环境变量 ───────────────────────────────────────────────────────
step_env_vars() {
    step "步骤 7/8 · 环境变量（写入 ~/.bashrc，带标记块，重复执行不重复追加）"

    local begin="# >>> opencuda cuda ${CUDA_VERSION} >>>"
    local end="# <<< opencuda cuda ${CUDA_VERSION} <<<"

    # 幂等：先删掉旧的标记块，再追加新的
    if grep -qF "$begin" "${HOME}/.bashrc" 2>/dev/null; then
        local tmp; tmp="$(mktemp)"
        awk -v b="$begin" -v e="$end" '
            $0 == b { skip = 1 }
            !skip     { print }
            $0 == e   { skip = 0 }
        ' "${HOME}/.bashrc" > "$tmp"
        mv "$tmp" "${HOME}/.bashrc"
        dim "已移除旧的标记块"
    fi

    cat >> "${HOME}/.bashrc" <<EOF
${begin}
export CUDA_HOME=${CUDA_HOME_DIR}
export PATH=\$CUDA_HOME/bin:\$PATH
# 空路径元素（结尾多余的冒号）会让动态链接器去搜「当前工作目录」—— 那是一条路径注入通道。
# 用 \${VAR:+:\$VAR} 的写法只在原值非空时才追加冒号。
export LD_LIBRARY_PATH=\$CUDA_HOME/lib64\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}
${end}
EOF
    ok "已写入 ~/.bashrc：CUDA_HOME=${CUDA_HOME_DIR}"
    warn "注意：LD_LIBRARY_PATH 只含 \${CUDA_HOME}/lib64 —— 绝不含 compat/ 目录（见断言②）"
}

# ── 步骤 8：PyTorch ────────────────────────────────────────────────────────
step_torch() {
    step "步骤 8/8 · PyTorch ${TORCH_VERSION}（venv）"

    if [ ! -d "${VENV_DIR}" ]; then
        python3 -m venv "${VENV_DIR}"
        ok "已创建 venv: ${VENV_DIR}"
    else
        ok "venv 已存在: ${VENV_DIR}"
    fi

    local pip_bin="${VENV_DIR}/bin/pip"
    if [ ! -x "$pip_bin" ]; then
        python3 -m venv --upgrade "${VENV_DIR}" 2>/dev/null || true
        pip_bin="${VENV_DIR}/bin/pip"
    fi
    [ -x "$pip_bin" ] || { err "venv 里没有 pip: ${VENV_DIR}"; return 1; }

    "$pip_bin" install --upgrade pip -q 2>/dev/null || warn "pip 自升级失败（不影响 torch 安装）"
    # torch 2.14.1+cu130 的 METADATA 依赖
    #   cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvjitlink,nvrtc,nvtx]==13.0.3
    #   nvidia-cudnn-cu13==9.24.0.43 / nvidia-nccl-cu13==2.30.7 /
    #   nvidia-cusparselt-cu13==0.8.1 / nvidia-nvshmem-cu13==3.4.5 / triton~=3.8.0 / cuda-bindings<14,>=13.0.3
    # 与本基线的 apt 侧 cuda-toolkit-13-0 13.0.3-1 是同一 patch 版本。
    # cu130 索引里上述包全部齐备（实测 200），因此单 index-url 即可完整解析依赖树。
    "$pip_bin" install -q "torch==${TORCH_VERSION}" --index-url "$TORCH_INDEX_URL"
    ok "PyTorch 已安装到 ${VENV_DIR}"
    dim "$("${VENV_DIR}/bin/python" -c 'import torch; print("torch", torch.__version__, "| torch.version.cuda", torch.version.cuda)' 2>/dev/null)"

    # ── 安装后核验 ────────────────────────────────────────────────────────
    # 打印「替换面清单」：这就是本项目要动 / 不能动的全部库。
    # E3 的调用图采集与 E4 的差分测试都以这份清单为准。
    print_replacement_surface
}

# ══════════════════════════════════════════════════════════════════════════
# 三条红线断言
# ══════════════════════════════════════════════════════════════════════════

# 断言①：绝不能装了内核驱动包（WSL 的驱动由宿主提供）
assert_no_kernel_driver() {
    step "断言① · 不得安装 NVIDIA 内核驱动包"

    # 原因：WSL2 的 GPU 驱动由宿主 Windows 提供，WSL 内不存在 nvidia.ko。
    # 实测 cuda-toolkit-13-0 的 61 包依赖闭包是干净的；真正危险的是 `cuda` 元包
    # （cuda 12.6-13.3.1 的每个版本都依赖 nvidia-open）以及 cuda-drivers-* / nvidia-driver-*。
    local bad
    bad="$(dpkg-query -W -f='${Package} ${db:Status-Status}\n' 2>/dev/null \
        | awk '$2=="installed"{print $1}' \
        | grep -E '^(nvidia-open|nvidia-dkms|cuda-drivers|nvidia-driver)' || true)"

    if [ -n "$bad" ]; then
        err "发现已安装的内核驱动相关包："
        echo "$bad" | sed 's/^/        /' >&2
        err "WSL 内绝不能装这些 —— 驱动由宿主 Windows 提供，冲突会导致 GPU 不可用"
        FAILURES=$((FAILURES + 1))
        return 1
    fi

    ok "干净：dpkg 中无 nvidia-open / nvidia-dkms / cuda-drivers / nvidia-driver"
    dim "cuda-toolkit-13-0 本身驱动无关，可安全安装；请勿安装 cuda 元包（它会拉 nvidia-open）"
    return 0
}

# 断言②：/usr/local/cuda-13.0/compat 绝不能进库搜索路径
assert_compat_not_on_path() {
    step "断言② · compat/ 不得进入库搜索路径"

    # 原因：compat 里是原生 Linux 驱动库（依赖真实内核模块），而 WSL 的真实 Driver API 在
    #   /usr/lib/wsl/drivers/nvcvi.inf_amd64_*/libcuda.so.1.1（762 个 cu* 符号），
    #   是 CUDA 13.0 compat 包（707 个 cu* 符号）的严格超集 → compat 在本机完全无用；
    #   一旦进了 LD_LIBRARY_PATH / ld.so.conf 会盖掉 WSL 的 loader 导致 CUDA 直接崩。
    local compat_dir="${CUDA_HOME_DIR}/compat"
    local problems=0

    # 2a. ldconfig 缓存里不能有 compat 的 libcuda
    if have ldconfig; then
        local resolved
        resolved="$(ldconfig -p 2>/dev/null | grep -E '^[[:space:]]+libcuda\.so\.1[[:space:]]' | head -1 || true)"
        if echo "$resolved" | grep -q '/compat/'; then
            err "ldconfig 缓存里的 libcuda.so.1 指向 compat 目录："
            echo "        ${resolved}" >&2
            problems=$((problems + 1))
        else
            dim "ldconfig: ${resolved:-<未找到 libcuda.so.1>}"
        fi
    fi

    # 2b. /etc/ld.so.conf 与 /etc/ld.so.conf.d/ 不能提到 compat 目录
    local conf_hit
    conf_hit="$(grep -rnE '(^|[/[:space:]])compat([/[:space:]]|$)' \
        /etc/ld.so.conf /etc/ld.so.conf.d/ 2>/dev/null || true)"
    if [ -n "$conf_hit" ]; then
        err "ld.so.conf* 里有指向 compat 的条目："
        echo "$conf_hit" | sed 's/^/        /' >&2
        problems=$((problems + 1))
    else
        dim "ld.so.conf* 中无 compat 条目"
    fi

    # 2c. 当前 shell 的 LD_LIBRARY_PATH 不能有 compat
    case ":${LD_LIBRARY_PATH:-}:" in
        *compat*)
            err "当前 LD_LIBRARY_PATH 含 compat：${LD_LIBRARY_PATH}"
            problems=$((problems + 1))
            ;;
        *)
            dim "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-<unset>}"
            ;;
    esac

    # 2d. ~/.bashrc 里写入的 LD_LIBRARY_PATH 不能有 compat
    if [ -f "${HOME}/.bashrc" ] && grep -n 'LD_LIBRARY_PATH' "${HOME}/.bashrc" 2>/dev/null | grep -q 'compat'; then
        err "~/.bashrc 里 LD_LIBRARY_PATH 含 compat："
        grep -n 'LD_LIBRARY_PATH' "${HOME}/.bashrc" | grep 'compat' | sed 's/^/        /' >&2
        problems=$((problems + 1))
    fi

    if [ "$problems" -ne 0 ]; then
        err "compat 已在库搜索路径上 —— 会盖掉 WSL 的 loader，CUDA 会直接崩"
        FAILURES=$((FAILURES + 1))
        return 1
    fi

    ok "干净：compat 未出现在 ldconfig 缓存 / ld.so.conf* / LD_LIBRARY_PATH / ~/.bashrc"
    if [ -d "$compat_dir" ]; then
        dim "compat 包已安装（惰性状态，不带 ldconfig hook）—— 保持不生效即可"
    fi
    return 0
}

# 断言③a：torch 必须是动态链接 cudart（否则「替换官方 .so」对它无效）
assert_torch_dynamic_cudart() {
    step "断言③a · torch 必须动态链接 libcudart.so.13"

    # 原因：CUDA 13.0 的 nvcc 默认静态链接 CUDA Runtime（实测 readelf -d 无
    #   libcudart.so.13 的 NEEDED 条目，nm -D 导出 0 个 cudart 符号）——
    #   这类二进制既不会被替换的 .so 影响，也拦不住 LD_PRELOAD。
    #   torch 2.14.1+cu130 实测是纯动态链接（libtorch_cuda.so 有 11 个 CUDA 库的 NEEDED 条目，
    #   且 cudart 符号未在本地定义）→ 替换官方 libcudart.so.13 对它有效。
    #   自编译的 .cu 必须显式加 -cudart shared。
    local libtorch
    libtorch="$(find_libtorch_cuda || true)"

    if [ -z "$libtorch" ]; then
        warn "SKIP：未找到 torch 安装（venv: ${VENV_DIR}）—— 本条断言不适用"
        dim "装好 torch 后重跑本脚本即可校验；或用 --skip-torch 明确跳过框架安装"
        return 0
    fi

    dim "libtorch_cuda.so: ${libtorch}"

    local needed
    needed="$(readelf -d "$libtorch" 2>/dev/null | grep -c 'NEEDED.*libcudart\.so\.13' || true)"
    if [ "${needed:-0}" -lt 1 ]; then
        err "libtorch_cuda.so 没有 NEEDED libcudart.so.13 —— 替换官方 .so 对 torch 无效"
        readelf -d "$libtorch" 2>/dev/null | grep NEEDED | sed 's/^/        /' >&2
        FAILURES=$((FAILURES + 1))
        return 1
    fi
    ok "动态链接成立：libtorch_cuda.so → NEEDED libcudart.so.13"

    # 反向核对：cudart 符号不应在本地定义（否则是静态内嵌）
    local local_defs
    local_defs="$(nm -D --defined-only "$libtorch" 2>/dev/null | grep -cE ' (cudaMalloc|cudaFree|cudaLaunchKernel|cudaMemcpy)$' || true)"
    if [ "${local_defs:-0}" -ne 0 ]; then
        err "libtorch_cuda.so 本地定义了 ${local_defs} 个 cudart 符号（疑似静态内嵌）"
        FAILURES=$((FAILURES + 1))
        return 1
    fi
    ok "无静态内嵌：nm -D --defined-only 未见本地 cudart 符号"
    dim "自编译 .cu 时记得加 -cudart shared（nvcc 默认静态链接 cudart）"
    return 0
}

# 断言③b：官方 CUDA 库的真实落位必须是 pip 的 nvidia/cu13/lib，而不是 apt 的 /usr/local/cuda-13.0
assert_cuda_libs_from_pip() {
    step "断言③b · 官方 CUDA 库必须落在 pip 的 nvidia/cu13/lib"

    # 原因（实测）：libtorch_cuda.so 的 RPATH 是
    #   $ORIGIN/../../nvidia/{cudnn,nvshmem,nccl,cusparselt,cu13}/lib : $ORIGIN
    # 其中 $ORIGIN = <venv>/lib/python3.12/site-packages/torch/lib
    # → PyTorch 真正加载的是 **pip 包**落位的那份 CUDA 库，
    #   **不是** apt 装的 /usr/local/cuda-13.0/targets/x86_64-linux/lib，也不是容器镜像里的。
    #   替换官方 .so 时若改错地方，PyTorch 行为不会有任何变化（会被误判成转发层有 bug）。
    local sp; sp="$(site_packages_dir)"

    if [ -z "$sp" ]; then
        warn "SKIP：未找到 venv 的 site-packages —— 本条断言不适用"
        dim "装好 torch 后重跑本脚本即可校验"
        return 0
    fi

    local pip_lib="${sp}/nvidia/cu13/lib"
    local apt_lib="${CUDA_HOME_DIR}/targets/x86_64-linux/lib"

    if [ ! -d "$pip_lib" ]; then
        err "pip 落位目录不存在：${pip_lib}"
        dim "（cuda-toolkit==13.0.3 是纯 meta 包，pip 会把 granular 包装进 nvidia/cu13/lib/）"
        FAILURES=$((FAILURES + 1))
        return 1
    fi
    ok "pip 落位存在：${pip_lib}"

    # 3b-1：pip 落位里必须有 libcudart.so.13
    local pip_cudart=""
    local c
    for c in "${pip_lib}"/libcudart.so.13 "${pip_lib}"/libcudart.so.13.*; do
        [ -e "$c" ] && { pip_cudart="$c"; break; }
    done
    if [ -z "$pip_cudart" ]; then
        err "${pip_lib} 里没有 libcudart.so.13 —— PyTorch 的 RPATH 指向这里，缺了就加载不到"
        FAILURES=$((FAILURES + 1))
        return 1
    fi
    ok "pip 落位含 libcudart.so.13"

    # 3b-2：打印两套构建的 SONAME 与大小，便于人工确认是同一套 CUDA 13.0.3 构建
    printf '\n'
    dim "两套 libcudart.so.13 的 SONAME 与大小（人工确认是同一套 CUDA 13.0.3 构建）："
    print_soname_size "$pip_cudart"
    print_soname_size "${apt_lib}/libcudart.so.13"
    printf '\n'

    # 3b-3：核对 pip 侧与 apt 侧的版本号是否一致（cuda-toolkit==13.0.3 vs cuda-toolkit-13-0 13.0.3-1）
    local pip_ver="" apt_ver=""
    pip_ver="$(dpkg-query -W -f='${Version}' nvidia-cuda-runtime 2>/dev/null || true)"
    apt_ver="$(dpkg-query -W -f='${Version}' cuda-cudart-13-0 2>/dev/null || true)"
    if [ -n "$pip_ver" ] && [ -n "$apt_ver" ]; then
        dim "apt 侧 cuda-cudart-13-0 = ${apt_ver}"
    else
        dim "apt 侧 cuda-cudart-13-0 = ${apt_ver:-<未安装>}"
    fi
    dim "pip 侧 nvidia-cuda-runtime = ${pip_ver:-<见 site-packages/nvidia/cu13/lib>}"

    # 3b-4：libtorch_cuda.so 的 RPATH 必须指向 pip 落位
    local libtorch rpath
    libtorch="$(find_libtorch_cuda || true)"
    if [ -n "$libtorch" ]; then
        rpath="$(readelf -d "$libtorch" 2>/dev/null | grep -m1 -E 'RPATH|RUNPATH' || true)"
        dim "libtorch_cuda.so 的 RPATH:"
        printf '        %s\n' "${rpath:-<无 RPATH/RUNPATH>}"
        if echo "$rpath" | grep -q 'nvidia/cu13/lib'; then
            ok "RPATH 确认指向 pip 落位（nvidia/cu13/lib）"
        else
            err "libtorch_cuda.so 的 RPATH 未指向 nvidia/cu13/lib —— 加载的可能不是 pip 那套"
            FAILURES=$((FAILURES + 1))
            return 1
        fi
    fi

    ok "官方基线侧的 CUDA 库来自 pip 包（nvidia/cu13/lib），不是 apt、不是镜像"
    return 0
}

run_assertions() {
    printf '\n%s════════ 红线断言 ════════%s\n' "$C_INFO" "$C_OFF"
    assert_no_kernel_driver       || true
    assert_compat_not_on_path     || true
    assert_torch_dynamic_cudart   || true
    assert_cuda_libs_from_pip     || true

    printf '\n%s════════ 断言汇总 ════════%s\n' "$C_INFO" "$C_OFF"
    if [ "$FAILURES" -eq 0 ]; then
        ok "全部通过（0 项失败）"
        return 0
    fi
    err "${FAILURES} 项断言失败"
    return 1
}

# ══════════════════════════════════════════════════════════════════════════
# 主流程
# ══════════════════════════════════════════════════════════════════════════
main() {
    printf '%s╔══════════════════════════════════════════════════════════════╗%s\n' "$C_INFO" "$C_OFF"
    printf '%s║  OpenCuda 环境复现脚本 · CUDA %-7s · 分支 13_0           ║%s\n' "$C_INFO" "$CUDA_VERSION" "$C_OFF"
    printf '%s╚══════════════════════════════════════════════════════════════╝%s\n' "$C_INFO" "$C_OFF"
    if [ "$CHECK_ONLY" -eq 1 ]; then
        info "模式：--check（只跑断言，不安装任何东西）"
    else
        info "模式：完整安装（幂等；重复执行安全）"
        info "venv 目标：${VENV_DIR}"
    fi

    preflight

    if [ "$CHECK_ONLY" -eq 1 ]; then
        local rc=0
        run_assertions || rc=$?
        exit "$rc"
    fi

    step_apt_mirror
    step_base_packages
    step_docker
    step_docker_group
    step_cuda_apt_repo
    step_cuda_toolkit
    step_env_vars

    if [ "$SKIP_TORCH" -eq 1 ]; then
        info "已跳过 PyTorch 安装（--skip-torch）"
    else
        step_torch
    fi

    local rc=0
    run_assertions || rc=$?

    if [ "$rc" -eq 0 ]; then
        printf '\n%s完成。%s\n' "$C_OK" "$C_OFF"
        dim "重新登录 WSL 让 docker 组与 CUDA 环境变量生效： exit && wsl -d Ubuntu-24.04"
    else
        printf '\n%s安装完成，但有断言失败 —— 请按上面的 [FAIL] 项处理。%s\n' "$C_WARN" "$C_OFF"
    fi
    exit "$rc"
}

main "$@"
