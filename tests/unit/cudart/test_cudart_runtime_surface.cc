// OpenCuda · 单元测试 · libcudart「导出面补成官方超集」这一批（8 个 missing 符号）
//
// 任务：T-m3-runtime-missing-8 · SA-0030
//
// ── 这一批在补什么 ──────────────────────────────────────────────────────────
//
// `docs/callgraph/full_surface.csv` 里 libcudart 有 8 个 `binding=missing`：
// 官方导出、我们**连兜底都没有** → 动态链接器在**加载期**就失败 →
// 任何用到它们的程序/框架**直接起不来**（不是优雅降级）。
//
//   __cudaGetProcAddress        cudaCreateChannelDesc
//   __cudaRegisterHostVar       cudaVDPAUGetDevice
//   __cudaRegisterUnifiedTable  cudaVDPAUSetVDPAUDevice
//                              cudaGraphicsVDPAURegisterVideoSurface
//                              cudaGraphicsVDPAURegisterOutputSurface
//
// ── 本文件的验证策略：「同一进程、同一状态、逐位比对」 ────────────────────────
//
// 对每一个符号：
//   * 从**产物**（我们那份）dlsym 取一份；
//   * 从**改名副本**（官方那份）dlsym 取一份；
//   * 在**同一个进程**里用**同样的调用序列**各调一次 → 比对返回值、出参、副作用。
//
// 之所以能并排比对，是因为两边跑的是**同一个 runtime 实例**：
// 产物内部的转发层指向的正是那份改名副本（AGENTS.md §5.3）。
// → 前置状态相同 → 状态相关的行为（VDPAU 的错误码）也必须相同。
//
// ── 前置条件 ────────────────────────────────────────────────────────────────
//
// 产物必须与测试可执行文件同目录（CMake 的输出目录）；改名副本必须已准备。
// 缺哪个就 SKIP（跳过）并打印原因 —— 那是**部署状态**，不是代码缺陷（§1.9）。
//
// ⚠️ **注释风格的一条硬约束（PM 已实测的坑）**────────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义。块注释里独占一行的签名会被误判成已实现。
// 本文件在 tests/ 下，不参与那个扫描；但仍只用 // 行注释，保持一致。

#include <dlfcn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include <cuda_runtime_api.h>

#include "cublaslt/cublas_test_support.h"  // QueryDynamicSymbol / SymbolBinding（通用 ELF 解析）
#include "cudart/cudart_test_support.h"
#include "test_framework.h"

namespace {

using opencuda::cudart_test::OfficialSymbol;
using opencuda::cudart_test::OwnerPathOf;
using opencuda::cudart_test::ProductSymbol;

// ── libvdpau 的 4 个类型（测试侧独立声明，不依赖 src/ 下的实现头）───────────
//
// 与 src/libcudart/runtime/runtime_vdpau.h 里的声明同形：全部是指针大小。
typedef void* TestVdpDevice;
typedef void* TestVdpVideoSurface;
typedef void* TestVdpOutputSurface;
typedef void (*TestVdpGetProcAddress)(const char* name, void** func);
typedef TestVdpGetProcAddress* TestVdpGetProcAddressPtr;

using VdpauGetDeviceFn = cudaError_t (*)(int*, TestVdpDevice, TestVdpGetProcAddressPtr);
using VdpauSetDeviceFn = cudaError_t (*)(int, TestVdpDevice, TestVdpGetProcAddressPtr);
using VdpauRegisterSurfaceFn = cudaError_t (*)(cudaGraphicsResource**, void*, unsigned int);

using ChannelDescFn = cudaChannelFormatDesc (*)(int, int, int, int, int);

// 本批的 8 个符号。
const char* const kEightSymbols[] = {
    "__cudaGetProcAddress",
    "__cudaRegisterHostVar",
    "__cudaRegisterUnifiedTable",
    "cudaCreateChannelDesc",
    "cudaVDPAUGetDevice",
    "cudaVDPAUSetVDPAUDevice",
    "cudaGraphicsVDPAURegisterOutputSurface",
    "cudaGraphicsVDPAURegisterVideoSurface",
};

// 官方实测（2026-12-03，CUDA 13.0）的行为常量。
//
// ⚠️ VDPAU 的错误码**依赖运行时状态**（实测：冷启动 46 / 运行时已初始化 708、201）。
//    所以本文件**不硬编码**期望值，而是与官方那份**当场比对**。
//    这里只记录「官方实测过的两组值」，用于人读对照。
constexpr int kVdpauGetDeviceInvalidValue = 1;  // cudaErrorInvalidValue

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// cudaCreateChannelDesc（原生实现）
// ════════════════════════════════════════════════════════════════════════════

// ── 逐字段与官方一致 ────────────────────────────────────────────────────────
//
// 官方实测：**纯参数透传** —— 5 个字段逐一等于对应入参，不校验、不转换、无副作用。
// 负数、超范围的 f 都照单全收。
TEST(RuntimeSurface, ChannelDescMatchesOfficialFieldByField) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13（应与测试可执行文件同目录）");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备（转发链路跑不起来）");
  }

  ChannelDescFn ours = ProductSymbol<ChannelDescFn>("cudaCreateChannelDesc");
  ChannelDescFn official = OfficialSymbol<ChannelDescFn>("cudaCreateChannelDesc");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const int cases[5][5] = {
      {8, 8, 0, 0, 0},        // 差分用例 runtime.channel_desc 用的这一组
      {0, 0, 0, 0, 0},
      {31, 16, 8, 4, 31},     // f = cudaChannelFormatKindUnsignedNormalized1010102
      {-1, -2, -3, -4, 1},    // 负数：官方照单全收
      {1, 2, 3, 4, 2},       // f = cudaChannelFormatKindFloat
  };

  for (const auto& c : cases) {
    const cudaChannelFormatDesc a = ours(c[0], c[1], c[2], c[3], c[4]);
    const cudaChannelFormatDesc b = official(c[0], c[1], c[2], c[3], c[4]);
    EXPECT_EQ(a.x, b.x);
    EXPECT_EQ(a.y, b.y);
    EXPECT_EQ(a.z, b.z);
    EXPECT_EQ(a.w, b.w);
    // ⚠️ `f` 是枚举 —— 断言前先转成 int（测试框架的失败消息用 std::to_string，
    //    枚举没有对应的重载）。
    EXPECT_EQ(static_cast<int>(a.f), static_cast<int>(b.f));
    // 再钉一次「纯透传」：字段必须等于入参本身。
    EXPECT_EQ(a.x, c[0]);
    EXPECT_EQ(a.y, c[1]);
    EXPECT_EQ(a.z, c[2]);
    EXPECT_EQ(a.w, c[3]);
    EXPECT_EQ(static_cast<int>(a.f), c[4]);
  }
}

// ── 结构体布局：20 字节，字段偏移固定 ───────────────────────────────────────
//
// 这是「按值返回 20 字节结构体」的 ABI 前提（SysV x86-64 走内存返回）。
TEST(RuntimeSurface, ChannelDescLayoutIsStable) {
  EXPECT_EQ(sizeof(cudaChannelFormatDesc), static_cast<size_t>(20));
  EXPECT_EQ(offsetof(cudaChannelFormatDesc, x), static_cast<size_t>(0));
  EXPECT_EQ(offsetof(cudaChannelFormatDesc, y), static_cast<size_t>(4));
  EXPECT_EQ(offsetof(cudaChannelFormatDesc, z), static_cast<size_t>(8));
  EXPECT_EQ(offsetof(cudaChannelFormatDesc, w), static_cast<size_t>(12));
  EXPECT_EQ(offsetof(cudaChannelFormatDesc, f), static_cast<size_t>(16));
}

// ════════════════════════════════════════════════════════════════════════════
// VDPAU 那 4 个（内部转发官方）
// ════════════════════════════════════════════════════════════════════════════

// ── cudaVDPAUGetDevice：错误码与出参都与官方一致 ────────────────────────────
//
// 官方实测（无 libvdpau 环境）：rc = 1（cudaErrorInvalidValue），
// 且 **`*device` 保持调用前的值**（官方在错误路径上不写出参）。
TEST(RuntimeSurface, VdpauGetDeviceMatchesOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  VdpauGetDeviceFn ours = ProductSymbol<VdpauGetDeviceFn>("cudaVDPAUGetDevice");
  VdpauGetDeviceFn official = OfficialSymbol<VdpauGetDeviceFn>("cudaVDPAUGetDevice");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  int our_device = -1;
  int official_device = -1;
  const cudaError_t our_rc = ours(&our_device, nullptr, nullptr);
  const cudaError_t official_rc = official(&official_device, nullptr, nullptr);

  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
  EXPECT_EQ(our_device, official_device);
  // 官方实测：无 libvdpau 时恒为 cudaErrorInvalidValue，且不写出参。
  EXPECT_EQ(static_cast<int>(our_rc), kVdpauGetDeviceInvalidValue);
  EXPECT_EQ(our_device, -1);
}

// ── cudaVDPAUSetVDPAUDevice：错误码与官方一致 ───────────────────────────────
//
// 官方实测的错误码**依赖运行时状态**（冷启动 46 / 运行时已初始化 708）→
// 这里只能与官方当场比对，不能硬编码。
TEST(RuntimeSurface, VdpauSetDeviceMatchesOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  VdpauSetDeviceFn ours = ProductSymbol<VdpauSetDeviceFn>("cudaVDPAUSetVDPAUDevice");
  VdpauSetDeviceFn official = OfficialSymbol<VdpauSetDeviceFn>("cudaVDPAUSetVDPAUDevice");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const cudaError_t our_rc = ours(0, nullptr, nullptr);
  const cudaError_t official_rc = official(0, nullptr, nullptr);
  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
}

// ── 两个 Register*Surface：错误码与出参都与官方一致 ─────────────────────────
//
// 官方实测：错误路径上 **`*resource` 保持调用前的值**（不写出参）。
TEST(RuntimeSurface, VdpauRegisterSurfacesMatchOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  VdpauRegisterSurfaceFn our_output =
      ProductSymbol<VdpauRegisterSurfaceFn>("cudaGraphicsVDPAURegisterOutputSurface");
  VdpauRegisterSurfaceFn official_output =
      OfficialSymbol<VdpauRegisterSurfaceFn>("cudaGraphicsVDPAURegisterOutputSurface");
  VdpauRegisterSurfaceFn our_video =
      ProductSymbol<VdpauRegisterSurfaceFn>("cudaGraphicsVDPAURegisterVideoSurface");
  VdpauRegisterSurfaceFn official_video =
      OfficialSymbol<VdpauRegisterSurfaceFn>("cudaGraphicsVDPAURegisterVideoSurface");
  ASSERT_TRUE(our_output != nullptr);
  ASSERT_TRUE(official_output != nullptr);
  ASSERT_TRUE(our_video != nullptr);
  ASSERT_TRUE(official_video != nullptr);

  cudaGraphicsResource* our_res = reinterpret_cast<cudaGraphicsResource*>(0x1234);
  cudaGraphicsResource* official_res = reinterpret_cast<cudaGraphicsResource*>(0x1234);
  const cudaError_t our_rc = our_output(&our_res, nullptr, 0);
  const cudaError_t official_rc = official_output(&official_res, nullptr, 0);
  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
  EXPECT_EQ(reinterpret_cast<uintptr_t>(our_res), reinterpret_cast<uintptr_t>(official_res));

  our_res = reinterpret_cast<cudaGraphicsResource*>(0x1234);
  official_res = reinterpret_cast<cudaGraphicsResource*>(0x1234);
  const cudaError_t our_vid_rc = our_video(&our_res, nullptr, 0);
  const cudaError_t official_vid_rc = official_video(&official_res, nullptr, 0);
  EXPECT_EQ(static_cast<int>(our_vid_rc), static_cast<int>(official_vid_rc));
  EXPECT_EQ(reinterpret_cast<uintptr_t>(our_res), reinterpret_cast<uintptr_t>(official_res));
}

// ════════════════════════════════════════════════════════════════════════════
// 那 3 个 __cuda*（1 个原生 + 2 个内部转发）
// ════════════════════════════════════════════════════════════════════════════

// ── __cudaGetProcAddress：恒返回 0，且**从不写**出参 ────────────────────────
//
// 官方实测：它的 ELF 符号表条目 st_size = 3 字节 → 只能是「清零并返回」的空桩；
// 行为验证（5 组不同参数形态）证实返回值恒为 0、出参指针从未被写过。
//
// ⚠️ 这里用**类型双关**调用（把函数指针转成带参数的原型再调）：
//    官方与我们的实现都**忽略全部实参**，所以双关在机器层面是等价的
//    （这正是「忽略实参」这个前提带来的好处）。
using GetProcAddressRawFn = long (*)(const char*, void**);

TEST(RuntimeSurface, GetProcAddressReturnsZeroAndDoesNotTouchOutParam) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  GetProcAddressRawFn ours =
      ProductSymbol<GetProcAddressRawFn>("__cudaGetProcAddress");
  GetProcAddressRawFn official =
      OfficialSymbol<GetProcAddressRawFn>("__cudaGetProcAddress");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  void* sentinel = reinterpret_cast<void*>(0x1234);
  const long our_rc = ours("cuInit", &sentinel);
  EXPECT_EQ(our_rc, 0L);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(sentinel), static_cast<uintptr_t>(0x1234));

  void* official_sentinel = reinterpret_cast<void*>(0x1234);
  const long official_rc = official("cuInit", &official_sentinel);
  EXPECT_EQ(official_rc, 0L);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(official_sentinel), static_cast<uintptr_t>(0x1234));
}

// ── 两个内部记账接口：**确实转发**给了官方（而不是退化成一个空实现）─────────
//
// 判据有两个：
//   1. 调用**不崩**（官方会解引用参数，全 NULL 是它唯一容忍的形态 ——
//      实测：伪造参数直接调用官方会 SIGSEGV）；
//   2. 产物里的观测钩子计数**增加了** → 证明走的是转发层，不是空实现。
//
// ⚠️ **必须放在隔离子进程里跑**（原因见下面那个用例的注释）。
TEST(RuntimeSurface, RegisterInternalEntriesForwardToOfficial) {
  if (std::getenv("OPENCUDA_RUNTIME_INTERNAL_CHILD") != nullptr) {
    SKIP_TEST("本用例只在主进程里跑（子进程由 RegisterInternalEntriesChildProbe 承担）");
  }

  fflush(stdout);
  fflush(stderr);

  const pid_t pid = fork();
  if (pid == 0) {
    setenv("OPENCUDA_RUNTIME_INTERNAL_CHILD", "1", 1);
    setenv("OPENCUDA_TEST_FILTER", "RuntimeSurface.RegisterInternalEntriesChildProbe", 1);
    execl("/proc/self/exe", "opencuda_unit_tests", static_cast<char*>(nullptr));
    _exit(127);  // exec 失败
  }

  ASSERT_TRUE(pid > 0);

  int status = 0;
  ASSERT_EQ(waitpid(pid, &status, 0), pid);

  EXPECT_TRUE(WIFEXITED(status));
  if (!WIFEXITED(status)) {
    // 子进程被信号打死（段错误等）→ 转发路径崩了。
    return;
  }
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

// 子进程里的探针：真正调用那两个内部记账接口。
//
// ⚠️ **为什么必须隔离**：官方的 `__cudaRegisterHostVar` / `__cudaRegisterUnifiedTable`
//    会**解引用参数**并把结果登记进 runtime 的**内部表**。实测（官方 libcudart，
//    CUDA 13.0）：用「全 NULL」的参数调用它**不崩**，但**之后同一个进程里的
//    runtime 就坏了** —— 后续的 cudaMalloc / cudaEventCreate / cudaGetDevice
//    全部返回 3（cudaErrorInitializationError），设备直接不可用。
//    → 这不是我们的实现的问题，是**官方自己的副作用**（我们只是忠实转发）。
//    → 所以这个探针必须跑在**一次性子进程**里，不能污染主进程。
//
// ⚠️ 这个用例在**主进程**里会被 SKIP（见上）。
TEST(RuntimeSurface, RegisterInternalEntriesChildProbe) {
  if (std::getenv("OPENCUDA_RUNTIME_INTERNAL_CHILD") == nullptr) {
    SKIP_TEST("只在隔离子进程里执行（官方的登记接口会破坏进程内的 runtime 状态）");
  }

  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  using ForwardCountFn = unsigned long long (*)(void);
  ForwardCountFn count_before = ProductSymbol<ForwardCountFn>("opencuda_cudart_runtime_forward_count");
  if (count_before == nullptr) {
    SKIP_TEST("产物里没有观测钩子 opencuda_cudart_runtime_forward_count");
  }

  // 官方那侧：全 NULL 的 8 个参数（官方唯一容忍的形态）。
  using RegisterFn = void (*)(void**, void**, void**, const char*, int, size_t, int, int);
  RegisterFn official_host = OfficialSymbol<RegisterFn>("__cudaRegisterHostVar");
  RegisterFn official_table = OfficialSymbol<RegisterFn>("__cudaRegisterUnifiedTable");
  ASSERT_TRUE(official_host != nullptr);
  ASSERT_TRUE(official_table != nullptr);

  // 官方自己被这样调用时**不崩**（基线：证明这组参数是安全的）。
  official_host(nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0);
  official_table(nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0);

  // 我们那侧：同样的 8 个 NULL 参数。
  using ProductRegisterFn = void (*)(unsigned long, ...);
  ProductRegisterFn our_host = ProductSymbol<ProductRegisterFn>("__cudaRegisterHostVar");
  ProductRegisterFn our_table = ProductSymbol<ProductRegisterFn>("__cudaRegisterUnifiedTable");
  ASSERT_TRUE(our_host != nullptr);
  ASSERT_TRUE(our_table != nullptr);

  const unsigned long long before = count_before();
  // ⚠️ 我们的实现是**变参**（签名未知 → 用「最多 12 个整数参数」原样转发），
  //    第一个具名参数是 unsigned long → 指针实参要写成 0（不能写 nullptr：
  //    nullptr 不能隐式转成整数类型）。
  our_host(0, 0, 0, 0, 0, 0, 0, 0);
  our_table(0, 0, 0, 0, 0, 0, 0, 0);
  const unsigned long long after = count_before();

  // 两次转发 → 计数 +2。
  EXPECT_EQ(after - before, 2ull);
}

// ════════════════════════════════════════════════════════════════════════════
// 产物级：这 8 个符号必须是【强定义】（T），不是弱桩（W）
// ════════════════════════════════════════════════════════════════════════════

// ── 产物里这 8 个符号都是 STB_GLOBAL（强实现） ──────────────────────────────
//
// 弱桩（W）意味着「我们只是转发」；强定义（T）意味着「我们自己有实现」。
// ADR-006 的阶段 2 判据：missing = 0 是硬指标，T 占比是软指标。
// 这一条把「missing 已清零」和「是强定义而非弱桩」两件事都钉住。
TEST(RuntimeSurface, ProductExportsEightStrongDefinitions) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  for (const char* symbol : kEightSymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == opencuda::cublas_test::SymbolBinding::kGlobal);
  }
}

// ── 产物里的符号归属是「我们自己」，转发目标才是官方那份 ────────────────────
//
// 这条把两件事分开：
//   * dlsym(产物) → 我们的实现（src/libcudart/runtime/）；
//   * 我们的实现内部再解析一次 → 改名副本（官方那份）。
// 若归属搞反，说明产物里根本没有我们的实现（只剩弱桩）。
TEST(RuntimeSurface, ProductSymbolBelongsToUsNotToOfficialCopy) {
  using opencuda::cudart_test::OpenProduct;
  using opencuda::cudart_test::ProductPath;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  const std::string product_path = ProductPath();
  const std::string official_path = opencuda::forward::FindRealLibraryPath("libcudart.so.13");

  void* address = dlsym(OpenProduct(), "cudaCreateChannelDesc");
  ASSERT_TRUE(address != nullptr);

  const std::string owner = OwnerPathOf(address);
  ASSERT_TRUE(!owner.empty());
  EXPECT_STR_EQ(owner, product_path);
  if (!official_path.empty()) {
    EXPECT_STR_NE(owner, official_path);
  }
}
