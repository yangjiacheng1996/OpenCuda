// OpenCuda · 单元测试 · libcudart launch 组
//
// ── 本组负责的符号 ────────────────────────────────────────────────────────
//
//   __cudaLaunchKernel                             （P0，实测 67 次/模型运行）
//   __cudaLaunchKernel_ptsz
//   cudaLaunchKernel
//   cudaLaunchKernelExC
//   cudaFuncSetAttribute
//   cudaFuncGetAttributes
//   cudaOccupancyMaxActiveBlocksPerMultiprocessor
//
// ── 测试什么、不测什么 ─────────────────────────────────────────────────────
//
// 【要测】**转发行为**（AGENTS.md §9.1 的单元测试层）：
//   1. 参数**原样**送到官方（用「官方对不同参数给出不同结果」的可观测差异做判据）；
//   2. 返回值 / 错误码**原样**透传（含非 0 错误码）；
//   3. 输出缓冲**原样**透传（逐字节比对）；
//   4. 调用被**计数**（转发层即覆盖率探针，§6.2）；
//   5. 解析确实落到了**官方改名副本**（dladdr 反查，§5.3 的归属自检）；
//   6. 解析失败时**不伪造成功**（返回错误码而不是 cudaSuccess）。
//
// 【不测】CUDA 语义本身 —— 「cudaFuncSetAttribute 到底该返回什么」是**官方**的行为，
//   由差分测试框架（E4）比对（§9.2）。本层只断言「我们转发的返回值 == 官方那份
//   直接调用的返回值」，**不写死**任何官方错误码的数值。
//
// ── 为什么不再用「文本包含」把被测实现塞进测试单元 ──────────────────────────
//
// 【历史】本文件曾经用预处理指令把
// `src/libcudart/launch/launch_func_attributes.cc`
// 与 `src/libcudart/launch/launch_kernel.cc`
// 这两个**源文件**直接**文本包含**进测试单元。三个问题：
//
//   1. **测的是源码，不是产物** —— 包含进来的是一份**副本**，
//      与框架真正加载的 `libcudart.so.13` 里那一份**不是同一个东西**。
//   2. **重复符号的定时炸弹** —— 单元测试目标（CMakeLists.txt 的
//      `opencuda_unit_tests`）只链接 `opencuda_core`（common + forward），
//      **不含** `src/libcudart/**`。一旦有人把 `src/libcudart/**` 加进
//      单元测试目标，立刻变成 **duplicate symbol** 链接错误。
//      这个坑「很隐蔽」：源码读着完全正常，只有在改构建配置时才炸。
//   3. **测试二进制自己导出这 7 个符号** —— 生产形态与测试形态不一致。
//
// 【现在】改成与 memory / stream_event 两组一致的**双层**范式：
//
//   * **本文件**：走转发层的公开入口 `opencuda::forward::ForwardCudart`，
//     复刻**转发链路**（解析 → 归属自检 → 计数 → 原样透传）——
//     与 `src/libcudart/launch/` 里那 7 个强实现的函数体**逐字同构**
//     （`OPENCUDA_FORWARD_CUDA` 宏展开后即此）。
//   * **test_cudart_launch_product.cc**：直接 `dlopen` 本项目构建出来的
//     `libcudart.so.13`，用 `dlsym` 取符号、用 `dladdr` 反查归属 ——
//     验证「那 7 个强实现**真的进了产物**」「归属是**我们**而不是官方改名副本」。
//
// ── 前置条件 ───────────────────────────────────────────────────────────────
//
// 需要**已准备好的官方改名副本**（tools/forward/prepare_real_libs.py 的产物）。
// 不满足时**跳过**而不是失败（§1.9：环境没准备好是部署状态，不是代码缺陷）。
//
// 非法输入一律用 **nullptr**：
//   官方对「非空的野指针 func」会**直接解引用** → 段错误（实测）。
//   用 nullptr 时官方返回 98 / 1，是安全的错误路径。

#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>

#include "common/common_path.h"
#include "forward/forward_dispatch.h"
#include "forward/forward_manifest.h"
#include "opencuda/cuda_runtime_internal.h"
#include "opencuda/opencuda_forward.h"
#include "test_framework.h"

namespace {

constexpr char kCudartSoname[] = "libcudart.so.13";

// ── 本组 7 个符号的官方函数指针类型 ────────────────────────────────────────
//
// 用 decltype(&::符号) 取**官方头文件里那个声明**的类型 —— 不手抄签名，
// 类型与官方实现逐字节一致（§5.3 的 ABI 零变更）。
//
// ⚠️ `__cudaLaunchKernel` / `__cudaLaunchKernel_ptsz` 的声明在官方
//    `crt/device_functions.h` 里，被 `#if defined(__CUDACC__)` 挡住了
//    （本项目用纯 g++ 编译，§8.2）—— 声明由 `opencuda/cuda_runtime_internal.h`
//    逐字抄录（只复制声明，符合 §7.2）。
//
// ⚠️ decltype 的操作数是**不求值**的 → 只取类型，不产生符号引用 →
//    即使单元测试目标不链接 src/libcudart/**，也不会有未定义符号。
using SetAttributeFn = decltype(&::cudaFuncSetAttribute);
using GetAttributesFn = decltype(&::cudaFuncGetAttributes);
using OccupancyFn = decltype(&::cudaOccupancyMaxActiveBlocksPerMultiprocessor);
using LaunchKernelFn = decltype(&::cudaLaunchKernel);
using LaunchKernelExFn = decltype(&::cudaLaunchKernelExC);
using InternalLaunchFn = decltype(&::__cudaLaunchKernel);
using InternalLaunchPtszFn = decltype(&::__cudaLaunchKernel_ptsz);

// 「我们那份」：走转发层的公开入口。
//
// 与 src/libcudart/launch/ 里 OPENCUDA_FORWARD_CUDA 宏展开后的调用完全一致：
//   ForwardCudart<Fn>(symbol, args...) = ResolveAs + ForwardCall
//
// 解析失败时它返回**官方的错误码** 500（cudaErrorSymbolNotFound），
// 绝不返回 cudaSuccess（§5.3「不要伪造成功」）。
template <typename Fn, typename... Args>
cudaError_t Forward(const char* symbol, Args&&... args) {
  return opencuda::forward::ForwardCudart<Fn>(symbol, std::forward<Args>(args)...);
}

// 改名副本是否就绪。返回副本的绝对路径；不在则返回空串。
std::string PreparedRealCopyPath() {
  const std::string path = opencuda::forward::FindRealLibraryPath(kCudartSoname);
  if (path.empty() || !opencuda::common::FileExists(path)) {
    return std::string();
  }
  return path;
}

// 官方改名副本的 dlopen 句柄（进程内只开一次）。
//
// 为什么不 dlclose：转发层自己持有一个句柄且**从不** dlclose
// （官方 runtime 的析构顺序敏感）。我们再 dlclose 只会让引用计数变化，
// 徒增「对象被卸载后又被重新加载」的变数 —— 地址会变，反查判据会变得难懂。
void* OfficialHandle() {
  static void* handle = nullptr;
  if (handle == nullptr) {
    const std::string path = PreparedRealCopyPath();
    if (path.empty()) {
      return nullptr;
    }
    handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  }
  return handle;
}

// 从官方改名副本里取一个符号（**绕过**我们自己的实现）。
template <typename Fn>
Fn OfficialSymbol(const char* name) {
  void* handle = OfficialHandle();
  if (handle == nullptr) {
    return nullptr;
  }
  return reinterpret_cast<Fn>(dlsym(handle, name));
}

// dladdr 反查：地址属于哪个共享对象文件。
std::string OwnerPathOf(const void* address) {
  Dl_info info;
  std::memset(&info, 0, sizeof(info));
  if (dladdr(address, &info) == 0 || info.dli_fname == nullptr) {
    return std::string();
  }
  return std::string(info.dli_fname);
}

// 两个路径是否指向同一个文件（用 dev/ino，副本可能是软链接）。
bool SameFile(const std::string& a, const std::string& b) {
  struct stat sa;
  struct stat sb;
  if (::stat(a.c_str(), &sa) != 0 || ::stat(b.c_str(), &sb) != 0) {
    return a == b;
  }
  return sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino;
}

// 一个「非空但非法」的 launch config —— cudaLaunchKernelExC 需要一个**有效**
// 的 config 指针（官方会解引用它；传 nullptr 直接段错误，实测）。
//
// 用**值初始化**而不是 memset：cudaLaunchConfig_t 的成员 dim3 有用户提供的
// 构造函数 → 它不是 trivially-copyable → memset 会触发 -Wclass-memaccess。
cudaLaunchConfig_t MakeLaunchConfig() {
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(1, 1, 1);
  config.blockDim = dim3(1, 1, 1);
  config.dynamicSmemBytes = 0;
  config.stream = 0;
  config.attrs = nullptr;
  config.numAttrs = 0;
  return config;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1. 参数原样透传 + 返回值原样透传：cudaFuncSetAttribute
// ════════════════════════════════════════════════════════════════════════════
//
// 判据设计（这是本组最关键的一条）：
//
//   官方对**合法 attr** 返回 98（函数无效），对**非法 attr** 返回 1（属性无效）——
//   官方**先**校验 attr，**还没**去碰 func 指针。这两个结果**不同**，
//   于是「我们送过去的 attr 是不是原值」就有了可观测的判据：
//   若我们把 attr 换成了别的值，两次调用的结果就会一样 → 判据失效。
//
// ⚠️ 这里**不断言** 98 / 1 这两个具体数值（那是官方的实现细节，写死等于逆向，
//    违反 §7.2）。只断言「我们 == 官方」。
TEST(CudartLaunch, ForwardsFuncSetAttributeArgumentsAndReturnCode) {
  SetAttributeFn official = OfficialSymbol<SetAttributeFn>("cudaFuncSetAttribute");
  if (official == nullptr) {
    SKIP_TEST("改名副本未准备（先跑 tools/forward/prepare_real_libs.py）");
  }

  // 合法 attr。
  const cudaError_t official_valid =
      official(nullptr, cudaFuncAttributeMaxDynamicSharedMemorySize, 1024);
  const cudaError_t ours_valid =
      Forward<SetAttributeFn>("cudaFuncSetAttribute", nullptr,
                              cudaFuncAttributeMaxDynamicSharedMemorySize, 1024);
  EXPECT_EQ(static_cast<int>(ours_valid), static_cast<int>(official_valid));

  // 非法 attr（官方会先在这里返回错误）。
  const cudaError_t official_bogus = official(nullptr, static_cast<cudaFuncAttribute>(99), 1024);
  const cudaError_t ours_bogus =
      Forward<SetAttributeFn>("cudaFuncSetAttribute", nullptr, static_cast<cudaFuncAttribute>(99), 1024);
  EXPECT_EQ(static_cast<int>(ours_bogus), static_cast<int>(official_bogus));

  // 判据本身必须有**分辨力**：官方对两种 attr 的结果必须不同。
  // 否则上面的相等只是「两边都返回同一个常量」，证明不了参数被原样送达。
  EXPECT_NE(static_cast<int>(official_valid), static_cast<int>(official_bogus));
  EXPECT_NE(static_cast<int>(ours_valid), static_cast<int>(ours_bogus));

  // 非 0 错误码不能被改写成成功（§5.3「不要伪造成功」）。
  EXPECT_NE(static_cast<int>(ours_valid), static_cast<int>(cudaSuccess));
  EXPECT_NE(static_cast<int>(ours_bogus), static_cast<int>(cudaSuccess));
}

// ════════════════════════════════════════════════════════════════════════════
// 2. 输出缓冲原样透传 + 第一个参数原样透传：cudaFuncGetAttributes
// ════════════════════════════════════════════════════════════════════════════
//
// 判据：
//   * 输出结构体逐字节一致（官方在错误路径上不写它 → 两次都保持哨兵值）；
//   * 官方对「输出指针为 NULL」与「输出指针非 NULL」给出**不同**结果
//     （1 vs 98）→ 证明第一个参数被原样送达。
TEST(CudartLaunch, ForwardsFuncGetAttributesOutputBuffer) {
  GetAttributesFn official = OfficialSymbol<GetAttributesFn>("cudaFuncGetAttributes");
  if (official == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  cudaFuncAttributes official_attrs;
  std::memset(&official_attrs, 0x5A, sizeof(official_attrs));
  cudaFuncAttributes our_attrs;
  std::memset(&our_attrs, 0x5A, sizeof(our_attrs));

  const cudaError_t official_rc = official(&official_attrs, nullptr);
  const cudaError_t our_rc = Forward<GetAttributesFn>("cudaFuncGetAttributes", &our_attrs, nullptr);

  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));

  // 输出缓冲逐字节一致（官方没写它；我们也不能多写/少写）。
  EXPECT_EQ(std::memcmp(&official_attrs, &our_attrs, sizeof(cudaFuncAttributes)), 0);

  // 第一个参数（输出指针）是否原样送达：NULL 与非 NULL 的官方结果必须不同。
  const cudaError_t official_null = official(nullptr, nullptr);
  const cudaError_t our_null = Forward<GetAttributesFn>("cudaFuncGetAttributes", nullptr, nullptr);
  EXPECT_EQ(static_cast<int>(our_null), static_cast<int>(official_null));
  EXPECT_NE(static_cast<int>(official_null), static_cast<int>(official_rc));
}

// ════════════════════════════════════════════════════════════════════════════
// 3. 输出参数 + 返回值原样透传：cudaOccupancyMaxActiveBlocksPerMultiprocessor
// ════════════════════════════════════════════════════════════════════════════
TEST(CudartLaunch, ForwardsOccupancyQuery) {
  OccupancyFn official =
      OfficialSymbol<OccupancyFn>("cudaOccupancyMaxActiveBlocksPerMultiprocessor");
  if (official == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  int official_blocks = -1;
  int our_blocks = -1;

  const cudaError_t official_rc = official(&official_blocks, nullptr, 128, 0);
  const cudaError_t our_rc = Forward<OccupancyFn>(
      "cudaOccupancyMaxActiveBlocksPerMultiprocessor", &our_blocks, nullptr, 128, size_t(0));

  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
  EXPECT_EQ(our_blocks, official_blocks);
}

// ════════════════════════════════════════════════════════════════════════════
// 4. 四个发射入口：返回值原样透传
// ════════════════════════════════════════════════════════════════════════════
//
// `__cudaLaunchKernel` 是 P0 符号（实测 67 次/模型运行）。
// 非法输入用 nullptr 的 kernel 句柄 —— 官方会返回错误码，不会解引用野指针
// （实测：非空的野指针会让官方段错误）。
TEST(CudartLaunch, ForwardsKernelLaunchSymbols) {
  InternalLaunchFn official_internal = OfficialSymbol<InternalLaunchFn>("__cudaLaunchKernel");
  InternalLaunchPtszFn official_internal_ptsz =
      OfficialSymbol<InternalLaunchPtszFn>("__cudaLaunchKernel_ptsz");
  LaunchKernelFn official_public = OfficialSymbol<LaunchKernelFn>("cudaLaunchKernel");
  LaunchKernelExFn official_public_ex = OfficialSymbol<LaunchKernelExFn>("cudaLaunchKernelExC");
  if (official_internal == nullptr || official_internal_ptsz == nullptr ||
      official_public == nullptr || official_public_ex == nullptr) {
    SKIP_TEST("改名副本未准备（或官方库未导出这批符号）");
  }

  // __cudaLaunchKernel
  const cudaError_t official_internal_rc =
      official_internal(nullptr, dim3(1, 1, 1), dim3(1, 1, 1), nullptr, 0, 0);
  const cudaError_t our_internal_rc = Forward<InternalLaunchFn>(
      "__cudaLaunchKernel", nullptr, dim3(1, 1, 1), dim3(1, 1, 1), nullptr, size_t(0),
      static_cast<cudaStream_t>(0));
  EXPECT_EQ(static_cast<int>(our_internal_rc), static_cast<int>(official_internal_rc));
  EXPECT_NE(static_cast<int>(our_internal_rc), static_cast<int>(cudaSuccess));

  // __cudaLaunchKernel_ptsz（per-thread 默认流变体）
  const cudaError_t official_ptsz_rc =
      official_internal_ptsz(nullptr, dim3(1, 1, 1), dim3(1, 1, 1), nullptr, 0, 0);
  const cudaError_t our_ptsz_rc = Forward<InternalLaunchPtszFn>(
      "__cudaLaunchKernel_ptsz", nullptr, dim3(1, 1, 1), dim3(1, 1, 1), nullptr, size_t(0),
      static_cast<cudaStream_t>(0));
  EXPECT_EQ(static_cast<int>(our_ptsz_rc), static_cast<int>(official_ptsz_rc));
  EXPECT_NE(static_cast<int>(our_ptsz_rc), static_cast<int>(cudaSuccess));

  // cudaLaunchKernel
  const cudaError_t official_public_rc =
      official_public(nullptr, dim3(1, 1, 1), dim3(1, 1, 1), nullptr, 0, 0);
  const cudaError_t our_public_rc = Forward<LaunchKernelFn>(
      "cudaLaunchKernel", nullptr, dim3(1, 1, 1), dim3(1, 1, 1), nullptr, size_t(0),
      static_cast<cudaStream_t>(0));
  EXPECT_EQ(static_cast<int>(our_public_rc), static_cast<int>(official_public_rc));
  EXPECT_NE(static_cast<int>(our_public_rc), static_cast<int>(cudaSuccess));

  // cudaLaunchKernelExC（config 必须有效 —— 官方会解引用它）
  cudaLaunchConfig_t config = MakeLaunchConfig();
  const cudaError_t official_ex_rc = official_public_ex(&config, nullptr, nullptr);
  const cudaError_t our_ex_rc = Forward<LaunchKernelExFn>("cudaLaunchKernelExC", &config, nullptr, nullptr);
  EXPECT_EQ(static_cast<int>(our_ex_rc), static_cast<int>(official_ex_rc));
  EXPECT_NE(static_cast<int>(our_ex_rc), static_cast<int>(cudaSuccess));
}

// ════════════════════════════════════════════════════════════════════════════
// 5. 调用计数正确（转发层即覆盖率探针，§6.2）
// ════════════════════════════════════════════════════════════════════════════
//
// coverage.csv 的 calls 列来自这里，所以计数口径必须是「每次经过转发层 +1」。
TEST(CudartLaunch, CountsForwardedCalls) {
  opencuda::forward::ResetCounts();

  const uint64_t before_set = opencuda::forward::CallCount("cudaFuncSetAttribute");
  const uint64_t before_launch = opencuda::forward::CallCount("__cudaLaunchKernel");

  for (int i = 0; i < 3; ++i) {
    Forward<SetAttributeFn>("cudaFuncSetAttribute", nullptr,
                            cudaFuncAttributeMaxDynamicSharedMemorySize, 1024);
  }
  for (int i = 0; i < 2; ++i) {
    Forward<InternalLaunchFn>("__cudaLaunchKernel", nullptr, dim3(1, 1, 1), dim3(1, 1, 1),
                              nullptr, size_t(0), static_cast<cudaStream_t>(0));
  }

  EXPECT_EQ(opencuda::forward::CallCount("cudaFuncSetAttribute") - before_set,
            static_cast<uint64_t>(3));
  EXPECT_EQ(opencuda::forward::CallCount("__cudaLaunchKernel") - before_launch,
            static_cast<uint64_t>(2));

  // 快照里也要能看到，且**全部**标记为「转发出去」。
  bool seen_set = false;
  bool seen_launch = false;
  for (const opencuda::forward::SymbolCount& item : opencuda::forward::SnapshotCounts()) {
    if (item.symbol == "cudaFuncSetAttribute") {
      seen_set = true;
      EXPECT_STR_EQ(item.library, "libcudart");
      EXPECT_EQ(item.calls - before_set, static_cast<uint64_t>(3));
      EXPECT_EQ(item.forwarded - before_set, static_cast<uint64_t>(3));
    }
    if (item.symbol == "__cudaLaunchKernel") {
      seen_launch = true;
      EXPECT_STR_EQ(item.library, "libcudart");
      EXPECT_EQ(item.calls - before_launch, static_cast<uint64_t>(2));
      EXPECT_EQ(item.forwarded - before_launch, static_cast<uint64_t>(2));
    }
  }
  EXPECT_TRUE(seen_set);
  EXPECT_TRUE(seen_launch);
}

// ════════════════════════════════════════════════════════════════════════════
// 6. 符号解析确实落到了「官方那份」（dladdr 归属自检，§5.3）
// ════════════════════════════════════════════════════════════════════════════
//
// 这是防「转发转自己 → 无限递归」的最后一道闸。
// 判据：转发层解析出的每个符号，其归属文件必须是**改名副本**，
// 且**不能**是本测试二进制自己。
TEST(CudartLaunch, ResolvesToOfficialRenamedCopy) {
  const std::string copy_path = PreparedRealCopyPath();
  if (copy_path.empty()) {
    SKIP_TEST("改名副本未准备");
  }

  const char* symbols[] = {"__cudaLaunchKernel",
                           "__cudaLaunchKernel_ptsz",
                           "cudaLaunchKernel",
                           "cudaLaunchKernelExC",
                           "cudaFuncSetAttribute",
                           "cudaFuncGetAttributes",
                           "cudaOccupancyMaxActiveBlocksPerMultiprocessor"};

  // 本测试二进制自己的归属路径（用作对照）。
  const std::string self_owner = OwnerPathOf(reinterpret_cast<const void*>(&OwnerPathOf));

  for (const char* name : symbols) {
    void* address = opencuda::forward::ResolveSymbolInLibrary("libcudart", name);
    ASSERT_TRUE(address != nullptr);

    const std::string owner = OwnerPathOf(address);
    EXPECT_TRUE(!owner.empty());
    if (owner.empty()) {
      continue;
    }

    // 归属必须是改名副本（dev/ino 比较：副本可能是软链接）。
    EXPECT_TRUE(SameFile(owner, copy_path));
    // 归属**不能**是我们自己。
    EXPECT_TRUE(owner != self_owner);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 7. 不伪造成功：解析失败时返回错误码，而不是假装成功
// ════════════════════════════════════════════════════════════════════════════
//
// 这个用例在**两种上下文**里都成立：
//
//   * 父进程（官方改名副本就绪）→ 官方返回它自己的错误码（实测 98）；
//   * 子进程（改名副本**不可用**，见下一个用例）→ 转发层解析失败，
//     必须给**官方的错误码** 500（cudaErrorSymbolNotFound），绝不是 cudaSuccess。
//
// 两种情况下都**不能**是 cudaSuccess —— 这正是 §5.3「不要伪造成功」的可观测形式。
TEST(CudartLaunch, NoRealLibraryYieldsErrorCode) {
  const bool have_library = !PreparedRealCopyPath().empty();

  const cudaError_t set_rc = Forward<SetAttributeFn>(
      "cudaFuncSetAttribute", nullptr, cudaFuncAttributeMaxDynamicSharedMemorySize, 1024);
  EXPECT_NE(static_cast<int>(set_rc), static_cast<int>(cudaSuccess));

  const cudaError_t launch_rc = Forward<InternalLaunchFn>(
      "__cudaLaunchKernel", nullptr, dim3(1, 1, 1), dim3(1, 1, 1), nullptr, size_t(0),
      static_cast<cudaStream_t>(0));
  EXPECT_NE(static_cast<int>(launch_rc), static_cast<int>(cudaSuccess));

  const cudaError_t get_rc = Forward<GetAttributesFn>("cudaFuncGetAttributes", nullptr, nullptr);
  EXPECT_NE(static_cast<int>(get_rc), static_cast<int>(cudaSuccess));

  if (!have_library) {
    // 官方库不可用 → 转发层解析失败 → 给官方错误码 500（cudaErrorSymbolNotFound）。
    EXPECT_EQ(static_cast<int>(set_rc), 500);
    EXPECT_EQ(static_cast<int>(launch_rc), 500);
    EXPECT_EQ(static_cast<int>(get_rc), 500);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 7b. 上一个用例的「官方库不可用」上下文：起一个子进程来构造它
// ════════════════════════════════════════════════════════════════════════════
//
// 为什么必须起子进程：转发层的官方库句柄是**进程级单例**（GetLibrary），
// 一旦在本进程里加载成功，就没法再让它「找不到」。
//
// 做法：fork + exec **本测试二进制自己**（/proc/self/exe），把改名区指到一个
// **不存在**的目录 → 子进程里转发层解析必然失败 → 子进程只跑上面那个用例
// （用 OPENCUDA_TEST_FILTER 过滤，见 tests/unit/test_main.cc）。
// 父进程断言子进程**退出码为 0**（即子进程里的断言全部成立）。
//
// ⚠️ 子进程用的是**另一个**用例名，不会递归。
TEST(CudartLaunch, MissingRealLibraryIsReportedAsErrorNotSuccess) {
  fflush(stdout);
  fflush(stderr);

  const pid_t pid = fork();
  if (pid == 0) {
    // 子进程：把改名区指到不存在的目录，并只跑目标用例。
    setenv("OPENCUDA_REAL_LIB_DIR", "/nonexistent-opencuda-launch-test", 1);
    setenv("OPENCUDA_REAL_LIB_MANIFEST", "/nonexistent-opencuda-launch-test/real_libs.manifest", 1);
    setenv("OPENCUDA_TEST_FILTER", "CudartLaunch.NoRealLibraryYieldsErrorCode", 1);
    execl("/proc/self/exe", "opencuda_unit_tests", static_cast<char*>(nullptr));
    _exit(127);  // exec 失败
  }

  ASSERT_TRUE(pid > 0);

  int status = 0;
  ASSERT_EQ(waitpid(pid, &status, 0), pid);

  EXPECT_TRUE(WIFEXITED(status));
  if (!WIFEXITED(status)) {
    // 子进程被信号打死（段错误等）→ 转发层在「库不可用」时崩了。
    // 上面那条 EXPECT_TRUE 已经记了失败，这里直接收尾。
    return;
  }
  EXPECT_EQ(WEXITSTATUS(status), 0);
}
