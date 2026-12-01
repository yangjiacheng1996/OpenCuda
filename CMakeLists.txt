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
  # ⚠️ **按产物切分**：M2 阶段本项目要产出**三个**共享库，每个库只装**自己**的符号：
  #     src/libcudart/**            → libcudart.so.13
  #     src/libcudart/cublas/       → libcublas.so.13
  #     src/libcudart/cublaslt/     → libcublasLt.so.13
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

  # libcudart 产物**排除**两个 cuBLAS 子目录（否则同一批符号会出现在两个产物里）。
  set(OPENCUDA_CUDART_SOURCES "")
  foreach(_f IN LISTS OPENCUDA_IMPL_SOURCES)
    if(NOT _f MATCHES "/src/libcudart/cublas/" AND NOT _f MATCHES "/src/libcudart/cublaslt/")
      list(APPEND OPENCUDA_CUDART_SOURCES "${_f}")
    endif()
  endforeach()

  # ── 转发兜底桩（自动生成；弱符号，可被本项目的强实现覆盖）──────────────────
  # 每个库**一份**：兜底桩必须按该库官方导出的符号集生成，且只进该库的产品
  # —— 否则两个产物的导出符号集会重叠（框架解析时可能命中错的那个）。
  set(OPENCUDA_GENERATED_SOURCES "")
  set(OPENCUDA_GENERATED_CUBLAS_SOURCES "")
  set(OPENCUDA_GENERATED_CUBLASLT_SOURCES "")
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
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tools/forward/gen_forwarders.py"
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
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tools/forward/gen_forwarders.py"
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
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tools/forward/gen_forwarders.py"
      COMMENT "生成 libcublasLt 转发兜底桩（弱符号转发到官方实现）"
      VERBATIM)
    list(APPEND OPENCUDA_GENERATED_CUBLASLT_SOURCES "${_oc_gen_cublaslt_cc}")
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
    opencuda_*;
  local:
    *;
};
")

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
endif()

# ── 共享库（本实现）───────────────────────────────────────────────────────────
#
# **三个产物**，各带自己的 soname / 版本节点 / 导出规则：
#
#   产物              源                          导出规则                       版本节点
#   ────────────────  ──────────────────────────  ────────────────────────────  ──────────────────
#   libcudart.so.13   src/libcudart/**（除 cuBLAS） cuda* __cuda* opencuda_*      libcudart.so.13
#   libcublas.so.13   src/libcudart/cublas/**     cublas* opencuda_*             libcublas.so.13
#   libcublasLt.so.13 src/libcudart/cublaslt/**   cublasLt* opencuda_*           libcublasLt.so.13
#
# **为什么必须拆成三个**（AGENTS.md §5.3 + 框架的 VERNEED 实测）：
#   框架 libtorch_cuda.so 的动态段：
#     NEEDED:  libcudart.so.13 · libcublas.so.13 · libcublasLt.so.13
#     VERNEED: libcudart.so.13(v15) · libcublasLt.so.13(v14) · libcublas.so.13(v3)
#   框架对 cuBLASLt 符号的引用是**版本化**的：`cublasLtMatmul@libcublasLt.so.13`。
#   版本化引用要求提供方的**版本节点名**与引用方**逐字一致** → 单产物做不到
#   （一个 .so 只能有一个同名版本节点；节点名叫 libcudart.so.13 时，
#   框架的 cublasLtMatmul@libcublasLt.so.13 直接 "symbol lookup error"）。
#
# **三个产物各自的转发层核心**（`$<TARGET_OBJECTS:opencuda_core>`）：
#   OBJECT 库天然支持被多个目标各链接一份 → 每个产物有**自己**的转发层实例。
#   代价：每个产物有自己的一份计数表与符号缓存（AGENTS.md §6.2「转发层即探针」
#   的计数因此**按库分开**，这反而更清楚 —— 见交付说明）。
if(OPENCUDA_MODE STREQUAL "ours")
  # 公共属性：一个函数把三个产物的差异收敛到「名字 / 源 / 版本脚本 / soname」四项。
  function(opencuda_add_product target soname version_script)
    add_library(${target} SHARED
      $<TARGET_OBJECTS:opencuda_core>
      ${ARGN})

    target_link_libraries(${target} PRIVATE opencuda_flags)
    target_include_directories(${target} PUBLIC
      "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
      "$<INSTALL_INTERFACE:include>"
      "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>"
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
    ${OPENCUDA_CUBLAS_SOURCES} ${OPENCUDA_GENERATED_CUBLAS_SOURCES})

  opencuda_add_product(opencuda_cublaslt "${OPENCUDA_CUBLASLT_SONAME}" "${_oc_version_script_cublaslt}"
    ${OPENCUDA_CUBLASLT_SOURCES} ${OPENCUDA_GENERATED_CUBLASLT_SOURCES})

  # 生成桩里有些官方 API 已废弃：定义它们会触发 deprecation 警告，与本项目无关。
  if(OPENCUDA_GENERATED_SOURCES)
    set_source_files_properties(${OPENCUDA_GENERATED_SOURCES}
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
    ${OPENCUDA_UNIT_SOURCES})
  target_link_libraries(opencuda_unit_tests PRIVATE opencuda_flags ${CMAKE_DL_LIBS})
  target_include_directories(opencuda_unit_tests PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit"
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${OPENCUDA_CUDA_INCLUDE_DIR}")
  target_compile_definitions(opencuda_unit_tests PRIVATE
    OPENCUDA_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")

  add_test(NAME opencuda_unit_tests COMMAND opencuda_unit_tests)
endif()

message(STATUS "OpenCuda · 模式=${OPENCUDA_MODE}  SONAME=${OPENCUDA_SONAME}")
message(STATUS "OpenCuda · 真实库目录=${OPENCUDA_REAL_LIB_DIR}")
message(STATUS "OpenCuda · 本项目实现文件=${OPENCUDA_IMPL_SOURCES}")
