# OpenCuda · 顶层构建
#
# 目标（AGENTS.md §4 M1 / §5 架构）：构建一个**占用官方 soname** 的共享库，
# 使框架（PyTorch 等）无需改动即可把官方 CUDA 库换成我们的实现。
#
# 硬性约束（AGENTS.md §8.2）：
#   * C++17 + gcc/g++；禁用 MinGW-w64（ABI 与 MSVC 不兼容）；不使用 MSVC。
#   * 构建目录必须落在 WSL 本地 ext4（~/opencuda-build），**不要**写在 /mnt/* 上
#     （9p/DrvFs 的小文件 I/O 极慢）。本文件在 configure 阶段就做硬拦截。
#   * 产物是共享库；SONAME 必须能设成官方 soname（如 libcudart.so.13）。
#
# 互斥开关（任务书 §2.1）：OPENCUDA_MODE = ours | official
#   ours    —— 构建「本实现」：src/forward + src/common + src/libcudart（后续 Agent 落地）
#   official —— 不构建本实现，只把**官方库**摆到输出目录，作为差分对照的「官方那侧」。
#               两侧共用同一个输出槽位，因此天然互斥（不会出现两份同名 soname）。

cmake_minimum_required(VERSION 3.20)
project(OpenCuda VERSION 0.1.0 LANGUAGES CXX)

# ── 工具链约束 ────────────────────────────────────────────────────────────────
if(MSVC)
  message(FATAL_ERROR "OpenCuda 不使用 MSVC（AGENTS.md §8.2）：产物必须能被 gcc 侧链接。")
endif()
if(MINGW)
  message(FATAL_ERROR
    "禁用 MinGW-w64（AGENTS.md §8.2）：其 ABI 与 MSVC 不兼容，产物无法与 Linux 侧链接。\n"
    "请在 WSL2 (Ubuntu) 内用 gcc/g++ 构建。")
endif()
if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  message(FATAL_ERROR
    "OpenCuda 统一使用 gcc/g++（AGENTS.md §8.2），当前编译器为 ${CMAKE_CXX_COMPILER_ID}。")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ── CUDA toolkit（可选）：只为把自写内核编译成 PTX ───────────────────────────
#
# ⚠️ **本项目刻意不把 CUDA 作为「项目语言」**（不写 enable_language(CUDA)，
#    也不写 CMAKE_CUDA_* 的任何东西）。理由是**架构性的**：
#
#   自写内核（M2 第二阶段的 GEMM）**不进 .so 的代码段** —— 它被编译成 **PTX**，
#   运行时由 **CUDA 驱动**（libcuda.so.1，官方保留不替换）用 cuModuleLoadData 加载。
#
#   这样做的三个直接后果：
#     ① 产物里**没有 cudart 的任何代码** → 不需要链接 libcudart
#        → 不会出现「同一个进程里两份 cudart 实例」（AGENTS.md §5.3 的核心纪律）；
#     ② 我们的产物**不依赖 libcudart.so.13** → 加 NEEDED 不会触发
#        「差分隔离检查：官方原件混进进程」（tests/differential/lib/probe_cublas.py）；
#     ③ 与官方架构一致 —— 实测官方 libcublasLt.so.13 的 NEEDED 里
#        **既没有 libcudart 也没有 libcuda**（它运行时 dlopen 驱动）。
#
#   为什么用**驱动 API**而不是运行时 API（这是本项目的既定选择）：
#     · 差分探针（tests/differential/lib/probe_cublas.py）**只用驱动 API**
#       （cuInit / cuDevicePrimaryCtxRetain / cuMemAlloc_v2）—— 它**完全不碰 cudart**。
#       若我们的实现走运行时 API，探针进程里就会多出一套 cudart 实例，
#       而上下文/流/句柄属于两套不同的运行时 → 行为不可预期。
#     · 框架侧（PyTorch）用的是 cudart，但 cudart 底层同样是驱动；
#       驱动 API 的「当前上下文」在 cudart 建好 primary context 后就是它 →
#       同一个上下文，同一批流 → 我们的内核与框架的 kernel 在同一张卡上排队。
#
#   PTX 的目标架构：默认 compute_80（Ampere 基线，AGENTS.md §2.1「Ampere 及后续」），
#   驱动会在运行时 JIT 到实际 sm_XX（sm_86 / sm_89 / sm_90 均可）。
#   → **只编一份 PTX**：多编多份会让 .so 变大，而 PTX 本身就是向前兼容的。
set(OPENCUDA_PTX_ARCH "80" CACHE STRING
    "自写内核的 PTX 目标架构（compute_XX 的 XX）。驱动会 JIT 到实际 sm_XX。")

find_program(OPENCUDA_NVCC nvcc
  HINTS /usr/local/cuda-13.0/bin /usr/local/cuda/bin /usr/local/cuda-13/bin
  ENV{CUDA_HOME}/bin ENV{CUDA_PATH}/bin
  DOC "nvcc 路径：只用来把 src/kernels/*.cu 编译成 PTX")
if(OPENCUDA_NVCC)
  message(STATUS "OpenCuda · nvcc（PTX 编译）：${OPENCUDA_NVCC}  arch=compute_${OPENCUDA_PTX_ARCH}")
else()
  message(STATUS "OpenCuda · 未找到 nvcc → 不编译自写内核（转发层与差分框架不受影响）")
endif()

# 把 PTX 变成一个 C 头文件（字符串字面量），供 .so 内嵌。
# ⚠️ **为什么必须内嵌**：产物要能单独拷贝使用，不能依赖旁边的 .ptx 文件
#   （差分框架会把产物目录单独搬走）。
find_program(OPENCUDA_PYTHON3 python3 DOC "生成 PTX 头文件用的 python3")

# ── 构建目录不得落在仓库内 ────────────────────────────────────────────────────
# 仓库位于 Windows 盘（DrvFs/9p），在上面编译会淹没在文件 I/O 里（AGENTS.md §8.2）。
get_filename_component(_oc_src_dir "${CMAKE_CURRENT_SOURCE_DIR}" REALPATH)
get_filename_component(_oc_bin_dir "${CMAKE_CURRENT_BINARY_DIR}" REALPATH)
if(_oc_bin_dir STREQUAL _oc_src_dir OR _oc_bin_dir MATCHES "^${_oc_src_dir}/")
  message(FATAL_ERROR
    "构建目录必须放在 WSL 本地 ext4（例如 ~/opencuda-build），不能放在仓库内：\n"
    "  当前 binary dir = ${_oc_bin_dir}\n"
    "  正确做法：cmake -S /mnt/d/workspace/github/OpenCuda -B ~/opencuda-build")
endif()

# ── 选项 ──────────────────────────────────────────────────────────────────────
set(OPENCUDA_MODE "ours" CACHE STRING "ours（本实现） | official（官方库，仅差分对照）")
set_property(CACHE OPENCUDA_MODE PROPERTY STRINGS ours official)

set(OPENCUDA_SONAME "libcudart.so.13" CACHE STRING
    "libcudart 产物的 DT_SONAME。必须与被替换的官方库完全一致，否则框架的 NEEDED 条目解析不到我们。")

set(OPENCUDA_CUBLAS_SONAME "libcublas.so.13" CACHE STRING
    "libcublas 产物的 DT_SONAME（框架的 NEEDED: libcublas.so.13）。")

set(OPENCUDA_CUBLASLT_SONAME "libcublasLt.so.13" CACHE STRING
    "libcublasLt 产物的 DT_SONAME（框架的 NEEDED: libcublasLt.so.13）。")

set(OPENCUDA_CUDNN_SONAME "libcudnn.so.9" CACHE STRING
    "libcudnn 产物的 DT_SONAME（框架的 NEEDED: libcudnn.so.9；注意是 .9 不是 .13）。")

set(OPENCUDA_REAL_LIB_DIR "/opt/opencuda/cuda-real" CACHE PATH
    "官方库「改名区」：prepare_real_libs.py 把官方库复制并改过 DT_SONAME 后放在这里。")

# 注：OPENCUDA_OFFICIAL_CUDART 与 OPENCUDA_CUDA_INCLUDE_DIR **故意不在这里预置** ——
#     预置成空串会让后面的 find_path / find_file 变成死代码（见该处的说明）。
#     它们自己会创建缓存项，用户用 -D 指定时会保留用户的值。

set(OPENCUDA_GENERATE_FORWARDERS "ON" CACHE BOOL
    "是否自动生成「转发兜底桩」：为尚未被本项目实现的官方公开符号生成弱符号转发定义。")

set(OPENCUDA_BUILD_TESTS "ON" CACHE BOOL "是否构建单元测试。")

option(OPENCUDA_WERROR "把编译警告当错误" OFF)

# ── CUDA 公开头文件（只读声明，不 vendor 进仓库；AGENTS.md §7.2）─────────────
#
# ⚠️ **不要**先用 `set(OPENCUDA_CUDA_INCLUDE_DIR "" CACHE PATH ...)` 预置一个空串：
#
#   CMake 的 `find_path` 在**缓存变量已存在**时**直接跳过搜索** ——
#   空串不等于 `NOTFOUND`，会被当作「已找到」→ 自动探测变成死代码 →
#   不带 `-D` 的 configure 必然失败（实测：构建 Agent 的最小复现，
#   四变体对照里只有「不预置 CACHE」与「先 unset CACHE」两种能搜到）。
#
# 正确写法（变体 B）：直接调 `find_path`。
#   * 未指定 → 它搜索并把结果写进缓存；
#   * 用 `-DOPENCUDA_CUDA_INCLUDE_DIR=<dir>` 指定 → 缓存项已存在，它会跳过
#     搜索并**保留用户的值**（这正是我们想要的优先级）。
#
# 探测顺序按「版本锁定目录 → alternatives 软链 → 环境变量」排列，
# 与 docs/versions/manifest.lock 的 cuda_toolkit_prefix（/usr/local/cuda-13.0）对齐。
find_path(OPENCUDA_CUDA_INCLUDE_DIR
  NAMES cuda_runtime_api.h
  HINTS
    /usr/local/cuda-13.0/targets/x86_64-linux/include
    /usr/local/cuda/include
    ENV{CUDA_HOME}/include
    ENV{CUDA_PATH}/include
  DOC "CUDA 公开头文件目录（含 cuda_runtime_api.h）")
if(NOT OPENCUDA_CUDA_INCLUDE_DIR)
  message(FATAL_ERROR
    "找不到 CUDA 公开头文件（cuda_runtime_api.h）。\n"
    "请用 -DOPENCUDA_CUDA_INCLUDE_DIR=<dir> 指定，或设置 CUDA_HOME。\n"
    "已探测的位置：/usr/local/cuda-13.0/targets/x86_64-linux/include、"
    "/usr/local/cuda/include、$CUDA_HOME/include、$CUDA_PATH/include\n"
    "版本基线见 docs/versions/manifest.lock（cuda_toolkit_prefix=/usr/local/cuda-13.0）。")
endif()
# find_path 在缓存项已存在（用户用 -D 指定）时**只保留值、不校验内容** ——
# 路径写错要到编译期才报「cuda_runtime_api.h: No such file」，那时错误信息
# 离原因已经很远。这里在 configure 期就明确指出「你指定的目录里没有那个头文件」。
if(NOT EXISTS "${OPENCUDA_CUDA_INCLUDE_DIR}/cuda_runtime_api.h")
  message(FATAL_ERROR
    "指定的 CUDA 头文件目录里没有 cuda_runtime_api.h：\n"
    "  OPENCUDA_CUDA_INCLUDE_DIR = ${OPENCUDA_CUDA_INCLUDE_DIR}\n"
    "请改成**包含** cuda_runtime_api.h 的那个目录（例如 "
    "/usr/local/cuda-13.0/targets/x86_64-linux/include），或删掉该 -D 让构建自动探测。")
endif()
message(STATUS "OpenCuda · CUDA 公开头文件：${OPENCUDA_CUDA_INCLUDE_DIR}")

# ── 官方 libcudart.so.13 的定位 ──────────────────────────────────────────────
#
# 用途：① 生成转发兜底桩（只**读**它的公开导出符号表）；② official 模式的对照侧。
#
# 与上面同样的坑：`find_file` 在缓存变量已存在时跳过搜索 —— 所以**不预置**空串。
#
# 探测顺序（与 docs/versions/manifest.lock 一致）：
#   1. pip 落位（框架真正加载的那份：nvidia/cu13/lib）
#   2. apt 落位（cuda_toolkit_prefix）
#   3. 环境变量 OPENCUDA_SITE_PACKAGES 指定的 site-packages
#
# ⚠️ **必须用 `$ENV{HOME}` 而不是 `$HOME`**：CMake 只展开 `$ENV{...}` 形式，
#    裸的 `$HOME` 会被当成**字面字符串**（实测：find_file 用 `$HOME/...` 直接
#    返回 X-NOTFOUND；用 `$ENV{HOME}/...` 才命中）。
#    之前写成 `$HOME` 时，靠后面的 apt 落位兜底才没暴露 —— 属于「恰好能用」，
#    一旦机器上只有 pip 落位就会找不到。
#
# 三份落位实测**逐字节相同**（sha256 96c42e41…），所以取哪一份对产物无影响。
find_file(OPENCUDA_OFFICIAL_CUDART
  NAMES libcudart.so.13
  HINTS
    $ENV{OPENCUDA_SITE_PACKAGES}/nvidia/cu13/lib
    $ENV{HOME}/opencuda-venv/lib/python3.12/site-packages/nvidia/cu13/lib
    /usr/local/cuda-13.0/targets/x86_64-linux/lib
    /usr/local/cuda/lib64
  DOC "官方 libcudart.so.13 的绝对路径（只读其公开导出符号表）")
# 同上：用户用 -D 指定时 find_file 不校验存在性 —— 在 configure 期就查清楚。
if(OPENCUDA_OFFICIAL_CUDART AND NOT EXISTS "${OPENCUDA_OFFICIAL_CUDART}")
  message(FATAL_ERROR
    "指定的官方 libcudart.so.13 不存在：\n"
    "  OPENCUDA_OFFICIAL_CUDART = ${OPENCUDA_OFFICIAL_CUDART}\n"
    "请改成真实存在的绝对路径，或删掉该 -D 让构建自动探测。")
endif()
if(OPENCUDA_OFFICIAL_CUDART)
  message(STATUS "OpenCuda · 官方 libcudart：${OPENCUDA_OFFICIAL_CUDART}")
endif()

# ── 官方 libcublas.so.13 / libcublasLt.so.13 的定位 ──────────────────────────
#
# 用途：与 libcudart 相同 —— ① 生成对应库的转发兜底桩（只**读**公开导出符号表）；
#        ② official 模式的对照侧。
#
# ⚠️ **cuBLASLt 有 541 MB**（实测）→ 每次读取它的符号表都要几秒。
#    这是无法回避的成本：兜底桩必须按**官方导出的符号集**生成，
#    否则会漏掉框架真正引用的符号（AGENTS.md §3.1）。
find_file(OPENCUDA_OFFICIAL_CUBLAS
  NAMES libcublas.so.13
  HINTS
    $ENV{OPENCUDA_SITE_PACKAGES}/nvidia/cu13/lib
    $ENV{HOME}/opencuda-venv/lib/python3.12/site-packages/nvidia/cu13/lib
    /usr/local/cuda-13.0/targets/x86_64-linux/lib
    /usr/local/cuda/lib64
  DOC "官方 libcublas.so.13 的绝对路径（只读其公开导出符号表）")
if(OPENCUDA_OFFICIAL_CUBLAS AND NOT EXISTS "${OPENCUDA_OFFICIAL_CUBLAS}")
  message(FATAL_ERROR
    "指定的官方 libcublas.so.13 不存在：\n"
    "  OPENCUDA_OFFICIAL_CUBLAS = ${OPENCUDA_OFFICIAL_CUBLAS}\n"
    "请改成真实存在的绝对路径，或删掉该 -D 让构建自动探测。")
endif()
if(OPENCUDA_OFFICIAL_CUBLAS)
  message(STATUS "OpenCuda · 官方 libcublas：${OPENCUDA_OFFICIAL_CUBLAS}")
endif()

find_file(OPENCUDA_OFFICIAL_CUBLASLT
  NAMES libcublasLt.so.13
  HINTS
    $ENV{OPENCUDA_SITE_PACKAGES}/nvidia/cu13/lib
    $ENV{HOME}/opencuda-venv/lib/python3.12/site-packages/nvidia/cu13/lib
    /usr/local/cuda-13.0/targets/x86_64-linux/lib
    /usr/local/cuda/lib64
  DOC "官方 libcublasLt.so.13 的绝对路径（只读其公开导出符号表）")
if(OPENCUDA_OFFICIAL_CUBLASLT AND NOT EXISTS "${OPENCUDA_OFFICIAL_CUBLASLT}")
  message(FATAL_ERROR
    "指定的官方 libcublasLt.so.13 不存在：\n"
    "  OPENCUDA_OFFICIAL_CUBLASLT = ${OPENCUDA_OFFICIAL_CUBLASLT}\n"
    "请改成真实存在的绝对路径，或删掉该 -D 让构建自动探测。")
endif()
if(OPENCUDA_OFFICIAL_CUBLASLT)
  message(STATUS "OpenCuda · 官方 libcublasLt：${OPENCUDA_OFFICIAL_CUBLASLT}")
endif()

# ── cuDNN 的公开头文件 / 官方库 ───────────────────────────────────────────────
#
# ⚠️ **cuDNN 的头文件不在 CUDA toolkit 里**（实测）：
#    `/usr/local/cuda-13.0/targets/x86_64-linux/include/` 下**没有任何**
#    `cudnn*.h` → 它们只随 **pip 包** `nvidia-cudnn-cu13` 落位在
#    `<site-packages>/nvidia/cudnn/include/`。
#    → 必须**单独探测**（不能复用 OPENCUDA_CUDA_INCLUDE_DIR）。
#
# ⚠️ **探测不到时【不得】FATAL_ERROR**：
#    cuDNN 是**可选**依赖 —— 没装 cuDNN 的机器连 configure 都过不去的话，
#    连「构建 libcudart」这种最基本的事都做不了。
#    → 探测不到就**跳过 cuDNN 产物**并打印提示（与 CUDA 头文件探测的
#      「找不到就明确报错」不同，理由见上面的「可选依赖」）。
#
# 与 CUDA 头文件探测同样的坑（见上文）：**不预置**空串的 CACHE 变量，
# 否则 find_path 会跳过搜索、变成死代码。
#
# ⚠️ **先定位官方库，再定头文件目录** —— 顺序有讲究：
#    头文件与库**必须来自同一个 cuDNN 版本**（cuDNN 8 与 9 的 API 布局不同，
#    拿 8 的头去声明 9 的符号 → 签名错 → ABI 漂移）。
#    所以头文件目录的**首选**是「官方库旁边的 include/」（同一个 pip 包里），
#    而不是系统里随便一个 cudnn.h。
find_file(OPENCUDA_OFFICIAL_CUDNN
  NAMES libcudnn.so.9
  HINTS
    $ENV{OPENCUDA_SITE_PACKAGES}/nvidia/cudnn/lib
    $ENV{HOME}/opencuda-venv/lib/python3.12/site-packages/nvidia/cudnn/lib
    /usr/local/cuda-13.0/targets/x86_64-linux/lib
    /usr/local/cuda/lib64
  DOC "官方 libcudnn.so.9 的绝对路径（只读其公开导出符号表）")

find_path(OPENCUDA_CUDNN_INCLUDE_DIR
  NAMES cudnn.h
  HINTS
    # 首选：官方库同级的 include/（同一个 pip 包 → 版本必然一致）
    $ENV{OPENCUDA_SITE_PACKAGES}/nvidia/cudnn/include
    $ENV{HOME}/opencuda-venv/lib/python3.12/site-packages/nvidia/cudnn/include
  DOC "cuDNN 公开头文件目录（含 cudnn.h）；cuDNN 的头【不在】CUDA toolkit 里")
if(OPENCUDA_OFFICIAL_CUDNN)
  get_filename_component(_oc_cudnn_lib_dir "${OPENCUDA_OFFICIAL_CUDNN}" DIRECTORY)
  get_filename_component(_oc_cudnn_pkg_dir "${_oc_cudnn_lib_dir}" DIRECTORY)
  if(EXISTS "${_oc_cudnn_pkg_dir}/include/cudnn.h"
     AND NOT "${OPENCUDA_CUDNN_INCLUDE_DIR}" STREQUAL "${_oc_cudnn_pkg_dir}/include")
    message(STATUS "OpenCuda · cuDNN 头文件：改用官方库同级的 include/（版本一致优先）")
    set(OPENCUDA_CUDNN_INCLUDE_DIR "${_oc_cudnn_pkg_dir}/include" CACHE PATH
        "cuDNN 公开头文件目录（含 cudnn.h）；cuDNN 的头【不在】CUDA toolkit 里" FORCE)
  endif()
endif()

# 「能不能做 cuDNN 产物」的两个前提：头文件（要抄声明）+ 官方库（要抄符号表）。
set(OPENCUDA_HAVE_CUDNN OFF)
if(OPENCUDA_CUDNN_INCLUDE_DIR AND EXISTS "${OPENCUDA_CUDNN_INCLUDE_DIR}/cudnn.h"
   AND OPENCUDA_OFFICIAL_CUDNN AND EXISTS "${OPENCUDA_OFFICIAL_CUDNN}")
  set(OPENCUDA_HAVE_CUDNN ON)
  message(STATUS "OpenCuda · cuDNN 公开头文件：${OPENCUDA_CUDNN_INCLUDE_DIR}")
  message(STATUS "OpenCuda · 官方 libcudnn：${OPENCUDA_OFFICIAL_CUDNN}")
else()
  message(STATUS
    "OpenCuda · 未找到 cuDNN 头文件或官方 libcudnn.so.9 → **跳过 libcudnn.so.9 产物**\n"
    "           （cuDNN 是可选依赖；不影响 libcudart / libcublas / libcublasLt 三个产物）\n"
    "           已探测：$ENV{OPENCUDA_SITE_PACKAGES}/nvidia/cudnn/{include,lib}、"
    "$ENV{HOME}/opencuda-venv/lib/python3.12/site-packages/nvidia/cudnn/{include,lib}")
endif()

# 分支名（写进版本信息，便于现场排查产物来自哪条分支）
execute_process(COMMAND git rev-parse --abbrev-ref HEAD
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  OUTPUT_VARIABLE OPENCUDA_GIT_BRANCH
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_QUIET)
if(NOT OPENCUDA_GIT_BRANCH)
  set(OPENCUDA_GIT_BRANCH "unknown")
endif()

# ── 公共编译选项 ──────────────────────────────────────────────────────────────
add_library(opencuda_flags INTERFACE)
target_compile_options(opencuda_flags INTERFACE
  -Wall -Wextra -Wno-unused-parameter
  $<$<BOOL:${OPENCUDA_WERROR}>:-Werror>)
target_compile_definitions(opencuda_flags INTERFACE
  OPENCUDA_BRANCH="${OPENCUDA_GIT_BRANCH}"
  OPENCUDA_DEFAULT_REAL_LIB_DIR="${OPENCUDA_REAL_LIB_DIR}")

# ── 核心：公共设施 + 转发层 ──────────────────────────────────────────────────
# 用 OBJECT 库而不是 STATIC 库：单元测试需要直接链接这些内部符号（测转发机制本身），
# 而共享库需要把它们「原样」带进产物。
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

# official 模式只摆官方库，不需要编译本实现 —— 整个核心库跳过。
if(OPENCUDA_MODE STREQUAL "ours")
  add_library(opencuda_core OBJECT
    src/common/common_log.cc
    src/common/common_error.cc
    src/common/common_path.cc
    src/common/common_version.cc
    src/forward/forward_manifest.cc
    src/forward/forward_library.cc
    src/forward/forward_symbol.cc
    src/forward/forward_counter.cc
    src/forward/forward_dispatch.cc)

  target_include_directories(opencuda_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${OPENCUDA_CUDA_INCLUDE_DIR}")
  target_link_libraries(opencuda_core PUBLIC ${CMAKE_DL_LIBS} Threads::Threads)

  # ── 后续 Agent 落地的 CUDA API 实现（src/libcudart/**）──────────────────────
  # 用 GLOB + CONFIGURE_DEPENDS：后续 Agent 只要把文件放进对应子目录即可，
  # 不需要改本文件（避免并行 Agent 争抢同一个 CMakeLists）。
  #
  # ⚠️ **按产物切分**：M2/M3 阶段本项目要产出**四个**共享库，每个库只装**自己**的符号：
  #     src/libcudart/**            → libcudart.so.13
  #     src/libcudart/cublas/       → libcublas.so.13
  #     src/libcudart/cublaslt/     → libcublasLt.so.13
  #     src/libcudart/cudnn/        → libcudnn.so.9
  #   切分用**独立的 GLOB**（不改目录布局）—— cuBLAS 的 Agent 可能还在写那些目录。
  file(GLOB_RECURSE OPENCUDA_IMPL_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/libcudart/*.cc")
  list(SORT OPENCUDA_IMPL_SOURCES)

  # cuBLAS / cuBLASLt 的实现源（各自一个产物）。
  file(GLOB_RECURSE OPENCUDA_CUBLAS_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/libcudart/cublas/*.cc")
  list(SORT OPENCUDA_CUBLAS_SOURCES)
  file(GLOB_RECURSE OPENCUDA_CUBLASLT_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/libcudart/cublaslt/*.cc")
  list(SORT OPENCUDA_CUBLASLT_SOURCES)

  # cuDNN 的实现源（第四个产物）。
  # ⚠️ **本目录当前【不存在】** —— cuDNN 的实现是下一阶段的事（描述符模型）。
  #    GLOB 对不存在的目录返回空列表 → **不报错** → 本产物此刻只有兜底桩。
  file(GLOB_RECURSE OPENCUDA_CUDNN_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/libcudart/cudnn/*.cc")
  list(SORT OPENCUDA_CUDNN_SOURCES)

  # libcudart 产物**排除**三个子目录（否则同一批符号会出现在两个产物里）。
  set(OPENCUDA_CUDART_SOURCES "")
  foreach(_f IN LISTS OPENCUDA_IMPL_SOURCES)
    if(NOT _f MATCHES "/src/libcudart/cublas/" AND NOT _f MATCHES "/src/libcudart/cublaslt/"
       AND NOT _f MATCHES "/src/libcudart/cudnn/")
      list(APPEND OPENCUDA_CUDART_SOURCES "${_f}")
    endif()
  endforeach()

  # ── 转发兜底桩（自动生成；弱符号，可被本项目的强实现覆盖）──────────────────
  # 每个库**一份**：兜底桩必须按该库官方导出的符号集生成，且只进该库的产品
  # —— 否则两个产物的导出符号集会重叠（框架解析时可能命中错的那个）。
  set(OPENCUDA_GENERATED_SOURCES "")
  set(OPENCUDA_GENERATED_CUBLAS_SOURCES "")
  set(OPENCUDA_GENERATED_CUBLASLT_SOURCES "")
  set(OPENCUDA_GENERATED_CUDNN_SOURCES "")
  if(OPENCUDA_GENERATE_FORWARDERS)
    if(NOT OPENCUDA_OFFICIAL_CUDART)
      message(FATAL_ERROR
        "OPENCUDA_GENERATE_FORWARDERS=ON 需要找到官方 libcudart.so.13。\n"
        "已自动探测：$ENV{OPENCUDA_SITE_PACKAGES}/nvidia/cu13/lib、"
        "$HOME/opencuda-venv/lib/python3.12/site-packages/nvidia/cu13/lib、"
        "/usr/local/cuda-13.0/targets/x86_64-linux/lib、/usr/local/cuda/lib64\n"
        "该文件只用于**读取公开导出符号表**（不复制、不反编译），路径见 docs/versions/manifest.lock。\n"
        "可用 -DOPENCUDA_OFFICIAL_CUDART=<绝对路径> 显式指定；\n"
        "若只想先编译核心转发层，可加 -DOPENCUDA_GENERATE_FORWARDERS=OFF。")
    endif()
    if(NOT OPENCUDA_OFFICIAL_CUBLAS OR NOT OPENCUDA_OFFICIAL_CUBLASLT)
      message(FATAL_ERROR
        "OPENCUDA_GENERATE_FORWARDERS=ON 需要找到官方 libcublas.so.13 与 libcublasLt.so.13。\n"
        "已自动探测：$ENV{OPENCUDA_SITE_PACKAGES}/nvidia/cu13/lib、"
        "$HOME/opencuda-venv/lib/python3.12/site-packages/nvidia/cu13/lib、"
        "/usr/local/cuda-13.0/targets/x86_64-linux/lib、/usr/local/cuda/lib64\n"
        "这两个文件只用于**读取公开导出符号表**（不复制、不反编译）。\n"
        "可用 -DOPENCUDA_OFFICIAL_CUBLAS=<路径> / -DOPENCUDA_OFFICIAL_CUBLASLT=<路径> 显式指定；\n"
        "若只想先编译核心转发层，可加 -DOPENCUDA_GENERATE_FORWARDERS=OFF。")
    endif()
    set(_oc_gen_cc "${CMAKE_CURRENT_BINARY_DIR}/generated/opencuda_forwarders_cudart.cc")
    add_custom_command(
      OUTPUT "${_oc_gen_cc}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
      COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/tools/forward/gen_forwarders.py"
              --library libcudart
              --official-lib "${OPENCUDA_OFFICIAL_CUDART}"
              --cuda-include "${OPENCUDA_CUDA_INCLUDE_DIR}"
              --repo-root "${CMAKE_CURRENT_SOURCE_DIR}"
              --out "${_oc_gen_cc}"
      # ⚠️ **必须 DEPENDS 实现源**（SA-0031 实测踩到）：只 DEPENDS 生成器的话，
      #    新增/修改实现后**桩文件不会重新生成** → 留下一份陈旧的弱桩 →
      #    「这个符号在桩里出现 0 次」的验收会挂 → 误判成「实现没生效」。
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tools/forward/gen_forwarders.py"
              "${CMAKE_CURRENT_SOURCE_DIR}/docs/versions/carriers.toml"
              ${OPENCUDA_CUDART_SOURCES}
      COMMENT "生成 libcudart 转发兜底桩（弱符号转发到官方实现）"
      VERBATIM)
    list(APPEND OPENCUDA_GENERATED_SOURCES "${_oc_gen_cc}")

    set(_oc_gen_cublas_cc "${CMAKE_CURRENT_BINARY_DIR}/generated/opencuda_forwarders_cublas.cc")
    add_custom_command(
      OUTPUT "${_oc_gen_cublas_cc}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
      COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/tools/forward/gen_forwarders.py"
              --library cublas
              --official-lib "${OPENCUDA_OFFICIAL_CUBLAS}"
              --cuda-include "${OPENCUDA_CUDA_INCLUDE_DIR}"
              --repo-root "${CMAKE_CURRENT_SOURCE_DIR}"
              --out "${_oc_gen_cublas_cc}"
      # ⚠️ **必须 DEPENDS 实现源**（SA-0031 实测踩到）：只 DEPENDS 生成器的话，
      #    新增/修改实现后**桩文件不会重新生成** → 留下一份陈旧的弱桩 →
      #    「这个符号在桩里出现 0 次」的验收会挂 → 误判成「实现没生效」。
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tools/forward/gen_forwarders.py"
              "${CMAKE_CURRENT_SOURCE_DIR}/docs/versions/carriers.toml"
              ${OPENCUDA_CUBLAS_SOURCES}
      COMMENT "生成 libcublas 转发兜底桩（弱符号转发到官方实现）"
      VERBATIM)
    list(APPEND OPENCUDA_GENERATED_CUBLAS_SOURCES "${_oc_gen_cublas_cc}")

    set(_oc_gen_cublaslt_cc "${CMAKE_CURRENT_BINARY_DIR}/generated/opencuda_forwarders_cublaslt.cc")
    add_custom_command(
      OUTPUT "${_oc_gen_cublaslt_cc}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
      COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/tools/forward/gen_forwarders.py"
              --library cublasLt
              --official-lib "${OPENCUDA_OFFICIAL_CUBLASLT}"
              --cuda-include "${OPENCUDA_CUDA_INCLUDE_DIR}"
              --repo-root "${CMAKE_CURRENT_SOURCE_DIR}"
              --out "${_oc_gen_cublaslt_cc}"
      # ⚠️ **必须 DEPENDS 实现源**（SA-0031 实测踩到）：只 DEPENDS 生成器的话，
      #    新增/修改实现后**桩文件不会重新生成** → 留下一份陈旧的弱桩 →
      #    「这个符号在桩里出现 0 次」的验收会挂 → 误判成「实现没生效」。
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tools/forward/gen_forwarders.py"
              "${CMAKE_CURRENT_SOURCE_DIR}/docs/versions/carriers.toml"
              ${OPENCUDA_CUBLASLT_SOURCES}
      COMMENT "生成 libcublasLt 转发兜底桩（弱符号转发到官方实现）"
      VERBATIM)
    list(APPEND OPENCUDA_GENERATED_CUBLASLT_SOURCES "${_oc_gen_cublaslt_cc}")

    # ── cuDNN 的兜底桩（第四个产物 libcudnn.so.9）──────────────────────────
    # ⚠️ **cuDNN 是【可选】依赖** → 与上面三个库不同，这里**不 FATAL_ERROR**：
    #    没装 cuDNN 的机器跳过这一段即可（OPENCUDA_HAVE_CUDNN 为 OFF）。
    #    「找不到 cuDNN 就整个构建失败」是**过度反应** —— cuDNN 只是四个产物之一。
    if(OPENCUDA_HAVE_CUDNN)
      set(_oc_gen_cudnn_cc "${CMAKE_CURRENT_BINARY_DIR}/generated/opencuda_forwarders_cudnn.cc")
      add_custom_command(
        OUTPUT "${_oc_gen_cudnn_cc}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
        COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/tools/forward/gen_forwarders.py"
                --library cudnn
                --official-lib "${OPENCUDA_OFFICIAL_CUDNN}"
                --cuda-include "${OPENCUDA_CUDA_INCLUDE_DIR}"
                --cudnn-include "${OPENCUDA_CUDNN_INCLUDE_DIR}"
                --repo-root "${CMAKE_CURRENT_SOURCE_DIR}"
                --out "${_oc_gen_cudnn_cc}"
        # ⚠️ **必须 DEPENDS 实现源**（SA-0031 实测踩到）：只 DEPENDS 生成器的话，
      #    新增/修改实现后**桩文件不会重新生成** → 留下一份陈旧的弱桩 →
      #    「这个符号在桩里出现 0 次」的验收会挂 → 误判成「实现没生效」。
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tools/forward/gen_forwarders.py"
              "${CMAKE_CURRENT_SOURCE_DIR}/docs/versions/carriers.toml"
              ${OPENCUDA_CUDNN_SOURCES}
        COMMENT "生成 libcudnn 转发兜底桩（弱符号转发到官方实现）"
        VERBATIM)
      list(APPEND OPENCUDA_GENERATED_CUDNN_SOURCES "${_oc_gen_cudnn_cc}")
    endif()
  endif()

  # ── 自写内核（M2 第二阶段：GEMM）────────────────────────────────────────────
  #
  # 目录约定（AGENTS.md §8.1 / §8.2）：
  #   src/kernels/*.cu   —— **只有 __global__ 内核**，编译成 PTX，不进 .so 的代码段
  #   src/kernels/*.cc   —— 主机侧启动器（CUDA 驱动 API），进 .so 的代码段
  #
  # 为什么内核**不进** .so：
  #   内核代码必须由**驱动**加载（cuModuleLoadData），而不是由 .so 的加载器重定位。
  #   若把内核编进 .so，就要么依赖 cudart（→ 两份 cudart 实例），
  #   要么依赖驱动的模块注册 API（那正是 PTX 方案要绕开的复杂度）。
  #   PTX + cuModuleLoadData 是**唯一**既不引入 cudart、又不引入额外依赖的做法。
  #
  # 产物归属：**cuBLAS 与 cuBLASLt 两个产物各带一份内核**。
  #
  #   * `cublasLtMatmul`（cuBLASLt 家族）在 **libcublasLt.so.13**；
  #   * `cublasSgemm_v2` 等**经典 API**（cuBLAS 家族）在 **libcublas.so.13**。
  #
  # 为什么不改成「libcublas 调 libcublasLt」（官方就是这个依赖形状：
  # 官方 libcublas.so.13 的 NEEDED 里**确实有** libcublasLt.so.13）：
  #   * 官方那样做是因为它的经典 API **内部委托给 Lt**；
  #   * 我们把内核**各放一份**，两个产物就都**自包含** ——
  #     少一条跨产物依赖，差分的隔离检查也不用多一条链；
  #   * 代价：PTX 在两个产物里各存一份（每个约 280 KB 的字符串）。
  #     实测驱动的 JIT 只要 **5.4 ms**（227 KB 的 PTX）→ 可接受。
  set(OPENCUDA_KERNEL_SOURCES "")
  set(OPENCUDA_KERNEL_HOST_SOURCES "")
  file(GLOB OPENCUDA_KERNEL_CU CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/*.cu")
  list(SORT OPENCUDA_KERNEL_CU)
  file(GLOB OPENCUDA_KERNEL_CC CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/*.cc")
  list(SORT OPENCUDA_KERNEL_CC)

  if(OPENCUDA_KERNEL_CU AND (NOT OPENCUDA_NVCC OR NOT OPENCUDA_PYTHON3))
    message(FATAL_ERROR
      "src/kernels/ 下有 .cu 内核，但找不到 nvcc 或 python3。\n"
      "  nvcc   = ${OPENCUDA_NVCC}\n"
      "  python3= ${OPENCUDA_PYTHON3}\n"
      "内核必须先编译成 PTX 才能内嵌进产物（见上面「CUDA toolkit」一节的架构理由）。")
  endif()

  foreach(_f IN LISTS OPENCUDA_KERNEL_CU)
    get_filename_component(_name "${_f}" NAME_WE)
    set(_ptx "${CMAKE_CURRENT_BINARY_DIR}/generated/${_name}.ptx")
    set(_hdr "${CMAKE_CURRENT_BINARY_DIR}/generated/${_name}_ptx.h")
    add_custom_command(
      OUTPUT "${_hdr}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
      COMMAND "${OPENCUDA_NVCC}" -ptx
              "-arch=compute_${OPENCUDA_PTX_ARCH}"
              "-I${CMAKE_CURRENT_SOURCE_DIR}/include"
              "-I${CMAKE_CURRENT_SOURCE_DIR}/src"
              "-I${OPENCUDA_CUDA_INCLUDE_DIR}"
              "${_f}" -o "${_ptx}"
      COMMAND "${OPENCUDA_PYTHON3}"
              "${CMAKE_CURRENT_SOURCE_DIR}/tools/kernels/ptx_to_header.py"
              --ptx "${_ptx}" --out "${_hdr}" --symbol "${_name}"
      DEPENDS "${_f}"
              "${CMAKE_CURRENT_SOURCE_DIR}/tools/kernels/ptx_to_header.py"
      COMMENT "编译自写内核 ${_name}.cu → PTX（compute_${OPENCUDA_PTX_ARCH}）并内嵌成头文件"
      VERBATIM)
    list(APPEND OPENCUDA_KERNEL_SOURCES "${_hdr}")
  endforeach()
  list(APPEND OPENCUDA_KERNEL_HOST_SOURCES ${OPENCUDA_KERNEL_CC})
  if(OPENCUDA_KERNEL_CU)
    message(STATUS "OpenCuda · 自写内核：${OPENCUDA_KERNEL_CU}")
  endif()

  # ── 版本脚本：让版本化引用（cudaMalloc@libcudart.so.13）能被满足 ───────────
  # 框架的未定义符号带版本号（实测 libtorch_cuda.so: UND cudaMalloc@libcudart.so.13）。
  # 若产物没有同名版本节点，动态链接器会拒绝绑定 → 框架直接起不来。
  #
  # 三个产物各带**同名**版本节点（框架的 VERNEED 实测：
  #   libcudart.so.13(v15) · libcublasLt.so.13(v14) · libcublas.so.13(v3)）
  # → 节点名必须**逐字**等于官方 soname。
  set(_oc_version_script "${CMAKE_CURRENT_BINARY_DIR}/opencuda_cudart.map")
  file(WRITE "${_oc_version_script}"
"${OPENCUDA_SONAME} {
  global:
    cuda*;
    __cuda*;
    opencuda_*;
  local:
    *;
};
")

  # ⚠️ **libcublas 的 global 列表不能只写 `cublas*`** —— 那会**同时**匹配
  #    `cublasLt*`，而 libcublasLt.so.13 也要导出 `cublasLt*` → 两个产物的
  #    导出符号集重叠 → 框架解析 `cublasLtMatmul@libcublasLt.so.13` 时可能命中错的那个。
  #
  #    实测（官方库，两个库的导出集本就**完全不重叠**，comm -12 为空）：
  #      官方 libcublas.so.13   导出 756 个，其中 `cublasLt*` 前缀的有 **0** 个
  #      官方 libcublasLt.so.13 导出 184 个，**全部**是 `cublasLt*`
  #    → 我们按同样的前缀切分，就与官方一致。
  #
  #    GNU ld 的版本脚本 glob 支持**字符类**（实测构建通过）：
  #      cublas[!L]*    → 开头是 "cublas" 且下一个字符**不是** 'L'
  #      cublasL[!t]*   → 开头是 "cublasL" 且下一个字符**不是** 't'
  #                    （覆盖 cublasLoggerConfigure 等，排除 cublasLt*）
  #    两段合起来 = 官方 libcublas 的真实导出集（实测用 ld 验证：
  #    导出 756 个，一个不多一个不少，且 `cublasLt*` 为 0）。
  #    ⚠️ 不能写成 `local: cublasLt*;` —— 实测 GNU ld 里 `global:` 优先于
  #    后面的 `local:`（同一节点内先匹配 global 的即为 global），减不掉。
  set(_oc_version_script_cublas "${CMAKE_CURRENT_BINARY_DIR}/opencuda_cublas.map")
  file(WRITE "${_oc_version_script_cublas}"
"${OPENCUDA_CUBLAS_SONAME} {
  global:
    cublas[!L]*;
    cublasL[!t]*;
    opencuda_cublas_*;
  local:
    *;
};
")

  # ⚠️ **为什么这里的 `opencuda_*` 收窄成 `opencuda_cublas_*`**：
  #   `src/kernels/gemm_launcher.cc` 在**文件作用域**定义了
  #   `opencuda_gemm_fp32_launch_count`（观测钩子）。而内核现在**两个产物都带**
  #   （libcublasLt 装 cuBLASLt 家族、libcublas 装经典 API 家族）
  #   → 若两个产物的版本脚本都放行 `opencuda_*`，**两个产物会导出同一个符号**
  #   → 导出符号集重叠 → 框架解析时可能命中错的那个 → 体检判 FAIL。
  #   → 每个产物只放行**自己那侧**的钩子：
  #       libcublasLt → opencuda_gemm_fp32_launch_count
  #       libcublas   → opencuda_cublas_gemm_fp32_launch_count
  #   （钩子的**定义**仍由共享的 gemm_launcher.cc 提供，只是**放行范围**按产物区分。）

  set(_oc_version_script_cublaslt "${CMAKE_CURRENT_BINARY_DIR}/opencuda_cublaslt.map")
  file(WRITE "${_oc_version_script_cublaslt}"
"${OPENCUDA_CUBLASLT_SONAME} {
  global:
    cublasLt*;
    opencuda_*;
  local:
    *;
};
")

  # ── cuDNN 的版本脚本（第四个产物）─────────────────────────────────────────
  # 节点名必须**逐字**是 `libcudnn.so.9` —— 框架的版本化引用按它绑定
  # （实测：libtorch_cuda.so 的 VERNEED 里有 `libcudnn.so.9`，
  #  UND 形如 `cudnnBackendCreateDescriptor@libcudnn.so.9`）。
  # 官方实测（readelf -V）：VERDEF 两个条目 —— BASE + `libcudnn.so.9`。
  #
  # 导出规则：`cudnn*`（官方 232 个导出**全部**是 cudnn* 前缀 —— 实测 comm -12 为空）。
  # `cudnn*` 与 `cuda*` **不冲突**（"cudnn" 第 4 个字符是 'n' 不是 'a'）。
  set(_oc_version_script_cudnn "${CMAKE_CURRENT_BINARY_DIR}/opencuda_cudnn.map")
  file(WRITE "${_oc_version_script_cudnn}"
"${OPENCUDA_CUDNN_SONAME} {
  global:
    cudnn*;
    opencuda_cudnn_*;
  local:
    *;
};
")

  # ⚠️ **为什么这里的 `opencuda_*` 收窄成 `opencuda_cudnn_*`**（与 libcublas 同一理由）：
  #   M3 · S2 起 libcudnn.so.9 也要装 `src/kernels/`（im2col + Kahan GEMM），
  #   于是 `gemm_launcher.cc` 的文件作用域钩子 `opencuda_gemm_fp32_launch_count`
  #   会同时出现在 libcublasLt.so.13 与 libcudnn.so.9 里 → 两个产物导出同名符号
  #   → 体检「导出符号集两两交集」判 FAIL（实测就是这条先炸的）。
  #   → 每个产物只放行自己那侧的钩子：cuDNN 侧全部是 `opencuda_cudnn_*`
  #     （实测 8 个），共享的内核钩子不再从 cuDNN 导出。
  #   cuDNN 自己的「自算卷积」观测用 §4.4 的 `opencuda_cudnn_conv_*` 钩子，够用。
endif()

# ── 共享库（本实现）───────────────────────────────────────────────────────────
#
# **四个产物**，各带自己的 soname / 版本节点 / 导出规则：
#
#   产物              源                          导出规则                       版本节点
#   ────────────────  ──────────────────────────  ────────────────────────────  ──────────────────
#   libcudart.so.13   src/libcudart/**（除子目录） cuda* __cuda* opencuda_*      libcudart.so.13
#   libcublas.so.13   src/libcudart/cublas/**     cublas* opencuda_*             libcublas.so.13
#   libcublasLt.so.13 src/libcudart/cublaslt/**   cublasLt* opencuda_*           libcublasLt.so.13
#   libcudnn.so.9     src/libcudart/cudnn/**      cudnn* opencuda_*              libcudnn.so.9
#
# **为什么必须拆成四个**（AGENTS.md §5.3 + 框架的 VERNEED 实测）：
#   框架 libtorch_cuda.so 的动态段：
#     NEEDED:  libcudart.so.13 · libcublas.so.13 · libcublasLt.so.13 · libcudnn.so.9
#     VERNEED: libcudart.so.13(v15) · libcublasLt.so.13(v14) · libcublas.so.13(v3)
#              · libcudnn.so.9(v10)
#   框架对 cuBLASLt / cuDNN 符号的引用是**版本化**的：
#     `cublasLtMatmul@libcublasLt.so.13` / `cudnnBackendCreateDescriptor@libcudnn.so.9`
#   版本化引用要求提供方的**版本节点名**与引用方**逐字一致** → 单产物做不到
#   （一个 .so 只能有一个同名版本节点；节点名叫 libcudart.so.13 时，
#   框架的 cublasLtMatmul@libcublasLt.so.13 直接 "symbol lookup error"）。
#
# **四个产物各自的转发层核心**（`$<TARGET_OBJECTS:opencuda_core>`）：
#   OBJECT 库天然支持被多个目标各链接一份 → 每个产物有**自己**的转发层实例。
#   代价：每个产物有自己的一份计数表与符号缓存（AGENTS.md §6.2「转发层即探针」
#   的计数因此**按库分开**，这反而更清楚 —— 见交付说明）。
if(OPENCUDA_MODE STREQUAL "ours")
  # 公共属性：一个函数把四个产物的差异收敛到「名字 / 源 / 版本脚本 / soname」四项。
  function(opencuda_add_product target soname version_script)
    add_library(${target} SHARED
      $<TARGET_OBJECTS:opencuda_core>
      ${ARGN})

    target_link_libraries(${target} PRIVATE opencuda_flags)
    target_include_directories(${target} PUBLIC
      "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
      "$<INSTALL_INTERFACE:include>"
      "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>"
      # 内嵌 PTX 的头文件落在构建目录的 generated/ 下（由 ptx_to_header.py 生成）
      "$<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/generated>"
      "${OPENCUDA_CUDA_INCLUDE_DIR}")

    # SONAME 必须等于被替换的官方 soname：框架的 NEEDED libcudart.so.13 才能解析到我们。
    #
    # 文件名也必须是**恰好** <soname>（如 libcudart.so.13），不能是 lib<soname> 或
    # <soname>.so —— 因为替换工具（E4 的 replace_libs.py）按**文件名**覆盖目标文件，
    # 多一层后缀就覆盖不上（实测坑：CMake 的 OUTPUT_NAME 会自动加 "lib" 前缀和 ".so" 后缀）。
    #   OUTPUT_NAME = "libcudart.so.13" + PREFIX = "" + SUFFIX = ""  →  libcudart.so.13
    #
    # -Bsymbolic：与官方 libcudart 的 (SYMBOLIC) 动态标志**对齐**。
    #   官方实测 `readelf -d libcudart.so.13` 有 `(SYMBOLIC) 0x0` → 官方库内部的引用
    #   【自绑定】，不会被同名符号劫持。没有它时，我们的内部引用会走全局符号查找，
    #   理论上可能被先加载的同名符号劫持。
    #   实测加它之后：导出符号数不变（392）、T/W 比例不变（39/352）、单元测试 75/75 通过，
    #   且「转发层解析到官方改名副本」「产物符号属于我们」两条判据仍然成立。
    set_target_properties(${target} PROPERTIES
      PREFIX ""
      SUFFIX ""
      OUTPUT_NAME "${soname}"
      LINK_FLAGS "-Wl,-soname,${soname} -Wl,-Bsymbolic -Wl,--version-script=${version_script}")

    install(TARGETS ${target} LIBRARY DESTINATION lib)
  endfunction()

  opencuda_add_product(opencuda_cudart "${OPENCUDA_SONAME}" "${_oc_version_script}"
    ${OPENCUDA_CUDART_SOURCES} ${OPENCUDA_GENERATED_SOURCES})

  opencuda_add_product(opencuda_cublas "${OPENCUDA_CUBLAS_SONAME}" "${_oc_version_script_cublas}"
    ${OPENCUDA_CUBLAS_SOURCES} ${OPENCUDA_GENERATED_CUBLAS_SOURCES}
    ${OPENCUDA_KERNEL_HOST_SOURCES} ${OPENCUDA_KERNEL_SOURCES})

  opencuda_add_product(opencuda_cublaslt "${OPENCUDA_CUBLASLT_SONAME}" "${_oc_version_script_cublaslt}"
    ${OPENCUDA_CUBLASLT_SOURCES} ${OPENCUDA_GENERATED_CUBLASLT_SOURCES}
    ${OPENCUDA_KERNEL_HOST_SOURCES} ${OPENCUDA_KERNEL_SOURCES})

  # ── 第四个产物：libcudnn.so.9 ─────────────────────────────────────────────
  # ⚠️ **装内核**（M3 · S2 起）：cuDNN 侧自己算卷积走「im2col + Kahan GEMM」，
  #    两者都是 `src/kernels/` 里的内核 → 必须把 PTX 头与主机侧启动器一起链进来，
  #    否则 libcudnn.so.9 里没有 `LaunchGemmFp32` / `LaunchIm2Col`。
  #
  #    代价与 cuBLAS 两个产物一样：`src/kernels/*.cu` 的 PTX 会**各嵌一份**
  #    （三个 .so 各一份）。M3 之后若嫌大，再改成精确列表 —— 现在按「同一套内核
  #    服务所有产物」处理，避免每个产物各维护一份文件清单。
  #
  # ⚠️ **可选产物**：cuDNN 的头文件 / 官方库找不到时**整体跳过**（见上面
  #    OPENCUDA_HAVE_CUDNN）—— 不影响另外三个产物。
  if(OPENCUDA_HAVE_CUDNN)
    opencuda_add_product(opencuda_cudnn "${OPENCUDA_CUDNN_SONAME}" "${_oc_version_script_cudnn}"
      ${OPENCUDA_CUDNN_SOURCES} ${OPENCUDA_GENERATED_CUDNN_SOURCES}
      ${OPENCUDA_KERNEL_HOST_SOURCES} ${OPENCUDA_KERNEL_SOURCES})
    # cuDNN 的头文件目录**只给 cuDNN 产物**（它的兜底桩 include <cudnn.h>）。
    # cuDNN 的头不在 CUDA toolkit 里 → 必须单独加（否则 <cudnn.h> 找不到）。
    target_include_directories(opencuda_cudnn PUBLIC "${OPENCUDA_CUDNN_INCLUDE_DIR}")
  endif()

  # 生成桩里有些官方 API 已废弃：定义它们会触发 deprecation 警告，与本项目无关。
  if(OPENCUDA_GENERATED_SOURCES)
    set_source_files_properties(${OPENCUDA_GENERATED_SOURCES}
      PROPERTIES COMPILE_OPTIONS "-Wno-deprecated-declarations")
  endif()
  if(OPENCUDA_GENERATED_CUDNN_SOURCES)
    set_source_files_properties(${OPENCUDA_GENERATED_CUDNN_SOURCES}
      PROPERTIES COMPILE_OPTIONS "-Wno-deprecated-declarations")
  endif()

  install(DIRECTORY include/opencuda DESTINATION include)
elseif(OPENCUDA_MODE STREQUAL "official")
  # 差分对照的「官方那侧」：不编译本实现，只把官方库摆进同一个输出槽位。
  # 两侧输出路径相同 → 天然互斥（AGENTS.md §5.3 的 soname 冲突陷阱不会发生）。
  if(NOT OPENCUDA_OFFICIAL_CUDART)
    message(FATAL_ERROR
      "OPENCUDA_MODE=official 需要 -DOPENCUDA_OFFICIAL_CUDART=<官方 libcudart.so.13 路径>。")
  endif()
  set(_oc_official_out "${CMAKE_CURRENT_BINARY_DIR}/official")
  add_custom_target(opencuda_official ALL
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_oc_official_out}"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "${OPENCUDA_OFFICIAL_CUDART}" "${_oc_official_out}/${OPENCUDA_SONAME}"
    COMMENT "摆放官方 ${OPENCUDA_SONAME} 作为差分对照侧"
    VERBATIM)
  install(FILES "${_oc_official_out}/${OPENCUDA_SONAME}" DESTINATION lib)
else()
  message(FATAL_ERROR "OPENCUDA_MODE 只能是 ours 或 official（当前：${OPENCUDA_MODE}）")
endif()

# ── 单元测试 ──────────────────────────────────────────────────────────────────
if(OPENCUDA_BUILD_TESTS AND OPENCUDA_MODE STREQUAL "ours")
  enable_testing()
  file(GLOB_RECURSE OPENCUDA_UNIT_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit/*.cc")
  list(SORT OPENCUDA_UNIT_SOURCES)

  add_executable(opencuda_unit_tests
    $<TARGET_OBJECTS:opencuda_core>
    ${OPENCUDA_UNIT_SOURCES}
    # 自写内核的主机侧启动器也链进单测 —— 内核必须能被**单独**测（AGENTS.md §9.1）：
    # 「差分测试要官方对照，单元测试要能证明内核自己算得对」。
    ${OPENCUDA_KERNEL_HOST_SOURCES} ${OPENCUDA_KERNEL_SOURCES})
  target_link_libraries(opencuda_unit_tests PRIVATE opencuda_flags ${CMAKE_DL_LIBS})
  target_include_directories(opencuda_unit_tests PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit"
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_BINARY_DIR}/generated"
    "${OPENCUDA_CUDA_INCLUDE_DIR}")
  target_compile_definitions(opencuda_unit_tests PRIVATE
    OPENCUDA_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")

  add_test(NAME opencuda_unit_tests COMMAND opencuda_unit_tests)
endif()

message(STATUS "OpenCuda · 模式=${OPENCUDA_MODE}  SONAME=${OPENCUDA_SONAME}")
message(STATUS "OpenCuda · 真实库目录=${OPENCUDA_REAL_LIB_DIR}")
message(STATUS "OpenCuda · 本项目实现文件=${OPENCUDA_IMPL_SOURCES}")
if(OPENCUDA_HAVE_CUDNN)
  message(STATUS "OpenCuda · cuDNN 产物=${OPENCUDA_CUDNN_SONAME}（头文件=${OPENCUDA_CUDNN_INCLUDE_DIR}）")
else()
  message(STATUS "OpenCuda · cuDNN 产物=（跳过：未找到 cuDNN 头文件或官方 libcudnn.so.9）")
endif()
