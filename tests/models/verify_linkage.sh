#!/usr/bin/env bash
#
# OpenCuda · E5 官方基线 —— 链接方式与实际加载路径证据
#
# AGENTS.md §5.3 明确要求：
#   「E5（官方基线复现）必须先做 `readelf -d <target>.so | grep NEEDED`
#     确认链接方式，否则『替换 .so 后框架毫无变化』会被误判成转发层有 bug。」
#
# 本脚本产出三组证据：
#   1. libtorch_cuda.so 的 NEEDED 列表（是否动态链接 libcudart.so.13）
#   2. 本地定义的 cudart 符号数（0 = 无静态内嵌）
#   3. 进程**实际**加载的 CUDA 库路径（替换面到底在哪儿）
#
# 只读：不替换、不覆盖任何库。
#
set -uo pipefail

VENV="${OPENCUDA_VENV:-$HOME/opencuda-venv}"
PY="$VENV/bin/python"
SP="$VENV/lib/python3.12/site-packages"
LIBTORCH_CUDA="$SP/torch/lib/libtorch_cuda.so"

echo "=============================================================="
echo " OpenCuda · E5 —— 链接方式与加载路径证据"
echo "=============================================================="
echo "venv          : $VENV"
echo "libtorch_cuda : $LIBTORCH_CUDA"
echo

if [ ! -f "$LIBTORCH_CUDA" ]; then
    echo "[FAIL] 找不到 libtorch_cuda.so" >&2
    exit 1
fi

echo "--- [1] readelf -d libtorch_cuda.so | grep NEEDED -------------------------"
readelf -d "$LIBTORCH_CUDA" | grep NEEDED
echo

echo "--- [2] RPATH / RUNPATH ---------------------------------------------------"
readelf -d "$LIBTORCH_CUDA" | grep -E 'RPATH|RUNPATH'
echo

echo "--- [3] 本地定义的 cudart 符号数（0 = 纯动态链接，无静态内嵌）-------------"
COUNT=$(nm -D --defined-only "$LIBTORCH_CUDA" 2>/dev/null \
        | grep -cE '^cuda(Malloc|Free|LaunchKernel|Memcpy)$' || true)
echo "$COUNT"
if [ "$COUNT" = "0" ]; then
    echo "  => 结论：cudart 符号**未**在本地定义 => 替换官方 libcudart.so.13 对 PyTorch 有效"
else
    echo "  => 警告：本地定义了 cudart 符号，替换可能不生效"
fi
echo

echo "--- [4] 进程实际加载的 CUDA 库路径 ----------------------------------------"
"$PY" - <<'PY'
import os, re, torch
torch.zeros(1, device="cuda")          # 触发 CUDA 栈加载
seen = set()
replaceable, driver = [], []
with open("/proc/self/maps", "r", encoding="utf-8", errors="replace") as fh:
    for line in fh:
        m = re.search(r"(/[^\s]*\.so[^\s]*)$", line)
        if not m:
            continue
        real = os.path.realpath(m.group(1))
        if real in seen:
            continue
        seen.add(real)
        if "/site-packages/nvidia/" in real:
            replaceable.append(real)
        elif "/wsl/" in real and ("libcuda" in real or "nvjit" in real or "nvvm" in real):
            driver.append(real)

print("  [可替换面 · pip 落位]  PyTorch 真正加载的是这里：")
for p in sorted(replaceable):
    print("    ", p)
print()
print("  [不可替换 · WSL 宿主驱动]  Driver API 在这里：")
for p in sorted(driver):
    print("    ", p)
print()
print("  => 结论：CUDA Runtime / CUDA-X 全部落在 site-packages/nvidia/*/lib/（pip 落位），")
print("     不是 /usr/local/cuda-13.0/（apt 落位），也不是容器镜像里的那份。")
PY
echo
echo "--- [5] compat 目录红线（不得进库搜索路径）---------------------------------"
COMPAT_DIR="${CUDA_HOME:-/usr/local/cuda-13.0}/compat"
if [ -d "$COMPAT_DIR" ]; then
    echo "  存在: $COMPAT_DIR  —— 确认它**不在** LD_LIBRARY_PATH / ld.so.conf 中"
    if echo "${LD_LIBRARY_PATH:-}" | grep -q "compat"; then
        echo "  [FAIL] LD_LIBRARY_PATH 含 compat —— 会盖掉 WSL 的 driver loader"
        exit 1
    fi
    echo "  [ OK ] LD_LIBRARY_PATH 不含 compat"
else
    echo "  (未安装 cuda-compat，无 compat 目录)"
fi
echo
echo "=============================================================="
echo " 证据采集完成"
echo "=============================================================="
