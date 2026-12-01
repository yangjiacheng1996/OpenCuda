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
    "产物的 DT_SONAME。必须与被替换的官方库完全一致，否则框架的 NEEDED 条目解析不到我们。")

set(OPENCUDA_REAL_LIB_DIR "/opt/opencuda/cuda-real" CACHE PATH
    "官方库「改名区」：prepare_real_libs.py 把官方库复制并改过 DT_SONAME 后放在这里。")

set(OPENCUDA_OFFICIAL_CUDART "" CACHE FILEPATH
    "官方 libcudart.so.13 的绝对路径。用于：① 生成转发兜底桩；② official 模式的对照侧。")

set(OPENCUDA_CUDA_INCLUDE_DIR "" CACHE PATH
    "CUDA 公开头文件目录（含 cuda_runtime_api.h）。留空则自动探测。")

set(OPENCUDA_GENERATE_FORWARDERS "ON" CACHE BOOL
    "是否自动生成「转发兜底桩」：为尚未被本项目实现的官方公开符号生成弱符号转发定义。")

set(OPENCUDA_BUILD_TESTS "ON" CACHE BOOL "是否构建单元测试。")

option(OPENCUDA_WERROR "把编译警告当错误" OFF)

# ── CUDA 公开头文件（只读声明，不 vendor 进仓库；AGENTS.md §7.2）─────────────
if(NOT OPENCUDA_CUDA_INCLUDE_DIR)
  find_path(OPENCUDA_CUDA_INCLUDE_DIR
    NAMES cuda_runtime_api.h
    HINTS
      ENV{CUDA_HOME}/include
      ENV{CUDA_PATH}/include
      /usr/local/cuda-13.0/targets/x86_64-linux/include
      /usr/local/cuda/include
    DOC "CUDA 公开头文件目录")
endif()
if(NOT OPENCUDA_CUDA_INCLUDE_DIR)
  message(FATAL_ERROR
    "找不到 CUDA 公开头文件（cuda_runtime_api.h）。\n"
    "请用 -DOPENCUDA_CUDA_INCLUDE_DIR=<dir> 指定，或设置 CUDA_HOME。\n"
    "版本基线见 docs/versions/manifest.lock（cuda_toolkit_prefix=/usr/local/cuda-13.0）。")
endif()
message(STATUS "OpenCuda · CUDA 公开头文件：${OPENCUDA_CUDA_INCLUDE_DIR}")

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
  file(GLOB_RECURSE OPENCUDA_IMPL_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/libcudart/*.cc")
  list(SORT OPENCUDA_IMPL_SOURCES)

  # ── 转发兜底桩（自动生成；弱符号，可被本项目的强实现覆盖）──────────────────
  set(OPENCUDA_GENERATED_SOURCES "")
  if(OPENCUDA_GENERATE_FORWARDERS)
    if(NOT OPENCUDA_OFFICIAL_CUDART)
      message(FATAL_ERROR
        "OPENCUDA_GENERATE_FORWARDERS=ON 需要 -DOPENCUDA_OFFICIAL_CUDART=<官方 libcudart.so.13 路径>。\n"
        "该文件只用于**读取公开导出符号表**（不复制、不反编译），路径见 docs/versions/manifest.lock。\n"
        "若只想先编译核心转发层，可加 -DOPENCUDA_GENERATE_FORWARDERS=OFF。")
    endif()
    set(_oc_gen_cc "${CMAKE_CURRENT_BINARY_DIR}/generated/opencuda_forwarders.cc")
    add_custom_command(
      OUTPUT "${_oc_gen_cc}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
      COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/tools/forward/gen_forwarders.py"
              --official-lib "${OPENCUDA_OFFICIAL_CUDART}"
              --cuda-include "${OPENCUDA_CUDA_INCLUDE_DIR}"
              --repo-root "${CMAKE_CURRENT_SOURCE_DIR}"
              --out "${_oc_gen_cc}"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tools/forward/gen_forwarders.py"
      COMMENT "生成转发兜底桩（弱符号转发到官方实现）"
      VERBATIM)
    list(APPEND OPENCUDA_GENERATED_SOURCES "${_oc_gen_cc}")
  endif()

  # ── 版本脚本：让版本化引用（cudaMalloc@libcudart.so.13）能被满足 ───────────
  # 框架的未定义符号带版本号（实测 libtorch_cuda.so: UND cudaMalloc@libcudart.so.13）。
  # 若产物没有同名版本节点，动态链接器会拒绝绑定 → 框架直接起不来。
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
endif()

# ── 共享库（本实现）───────────────────────────────────────────────────────────
if(OPENCUDA_MODE STREQUAL "ours")
  add_library(opencuda_cudart SHARED
    $<TARGET_OBJECTS:opencuda_core>
    ${OPENCUDA_IMPL_SOURCES}
    ${OPENCUDA_GENERATED_SOURCES})

  target_link_libraries(opencuda_cudart PRIVATE opencuda_flags)
  target_include_directories(opencuda_cudart PUBLIC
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
  set_target_properties(opencuda_cudart PROPERTIES
    PREFIX ""
    SUFFIX ""
    OUTPUT_NAME "${OPENCUDA_SONAME}"
    LINK_FLAGS "-Wl,-soname,${OPENCUDA_SONAME} -Wl,--version-script=${_oc_version_script}")

  # 生成桩里有些官方 API 已废弃：定义它们会触发 deprecation 警告，与本项目无关。
  if(OPENCUDA_GENERATED_SOURCES)
    set_source_files_properties(${OPENCUDA_GENERATED_SOURCES}
      PROPERTIES COMPILE_OPTIONS "-Wno-deprecated-declarations")
  endif()

  install(TARGETS opencuda_cudart
    LIBRARY DESTINATION lib)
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
