// OpenCuda · 单元测试 · libcudart「占用率查询」这一族（4 个符号）
//
// 任务：T-m2-runtime-occupancy · SA-0031
//
// ── 这一批在验证什么 ─────────────────────────────────────────────────────────
//
// `cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags` 是 libcudart 里
// **最后一个**「框架真的在调、而我们还只是转发」的符号（实测 540 次/稳态推理）。
// 这一批把它变成**自研**：走驱动 API（cuOccupancy*）算，结果与官方逐位一致。
//
// ── 验证策略：「同一进程、同一内核、逐位比对」 ───────────────────────────────
//
// 对每一个符号：
//   * 从**产物**（我们那份）dlsym 取一份；
//   * 从**改名副本**（官方那份）dlsym 取一份；
//   * 在**同一个进程**里用**同一个 CUfunction** 各调一次 → 比对返回值与出参。
//
// 之所以能并排比对：两边跑的是**同一个 runtime 实例**（产物内部的转发层
// 指向的正是那份改名副本，AGENTS.md §5.3）→ 前置状态相同 → 状态相关的行为
// （sticky error、错误码）也必须相同。
//
// ── 「函数指针」用什么 ───────────────────────────────────────────────────────
//
// runtime 的这 4 个入口收的是 `const void* func`，官方接受**两种**输入：
//   ① host stub（`__cudaRegisterFunction` 登记的那个）—— 框架的用法；
//   ② 已经是 CUfunction 的指针 —— 官方 C++ 模板（T = cudaFunction_t）允许。
//
// 本测试用 **②**：用**驱动 API** 加载一段**手写的最小 PTX** 拿到 CUfunction。
// 为什么不用 host stub：host stub 必须由 nvcc 编译的 TU 产生，而单元测试是
// **纯 g++** 编译的（CMakeLists 刻意不 enable_language(CUDA)）→ 拿不到。
// 而官方对 ② 的行为与对 ① 完全一致（同一个 CUfunction → 同一个驱动函数 →
// 同一个数），所以用 ② 验证等价性是成立的。
//
// ⚠ **注释风格的一条硬约束（PM 已实测的坑）** ───────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义。块注释里独占一行的签名会被误判成已实现。
// 本文件在 tests/ 下，不参与那个扫描；但仍只用 // 行注释，保持一致。

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#include "cublaslt/cublas_test_support.h"  // QueryDynamicSymbol / SymbolBinding（通用 ELF 解析）
#include "cudart/cudart_test_support.h"
#include "test_framework.h"

namespace {

using opencuda::cudart_test::OfficialSymbol;
using opencuda::cudart_test::OwnerPathOf;
using opencuda::cudart_test::ProductSymbol;

// ── 这 4 个符号的函数指针类型（**显式**写，不用 decltype） ─────────────────
//
// 理由与 tools/forward/gen_forwarders.py 的 _EXPLICIT_TYPE_SYMBOLS 一样：
// 官方头文件里同名但签名不同的重载会让 decltype 变二义。
using OccupancyBlocksWithFlagsFn = cudaError_t (*)(int*, const void*, int, size_t, unsigned int);
using OccupancyAvailableSmemFn = cudaError_t (*)(size_t*, const void*, int, int);
using OccupancyMaxActiveClustersFn = cudaError_t (*)(int*, const void*, const cudaLaunchConfig_t*);
using OccupancyMaxPotentialClusterFn = cudaError_t (*)(int*, const void*, const cudaLaunchConfig_t*);
using LocalCountFn = unsigned long long (*)(void);

// 这 4 个符号（产物级检查用）。
const char* const kFourSymbols[] = {
    "cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags",
    "cudaOccupancyAvailableDynamicSMemPerBlock",
    "cudaOccupancyMaxActiveClusters",
    "cudaOccupancyMaxPotentialClusterSize",
};

// 官方实测（2026-12-03，CUDA 13.0）的行为常量。
constexpr int kInvalidDeviceFunction = 98;  // cudaErrorInvalidDeviceFunction
constexpr int kInvalidValue = 1;            // cudaErrorInvalidValue

// ── 手写的最小 PTX（**我们自己写的**，不是 NVIDIA 的代码） ─────────────────
//
// 一个只有 `ret` 的内核：没有寄存器、没有共享内存 → 占用率与普通内核一致
// （实测：blockSize 32/64 → 24 块，128 → 12，256 → 6，512 → 3，1024 → 1）。
//
// 为什么手写而不是用 nvcc 编译一个 .cu：单元测试是**纯 g++** 编译的
// （CMakeLists 刻意不 enable_language(CUDA)），没有 .cu 的编译通道；
// 而 PTX 是**公开的、可写的**中间表示（AGENTS.md §7.2 净室：自己写，不抄）。
const char kProbePtx[] =
    ".version 7.0\n"
    ".target sm_52\n"
    ".address_size 64\n"
    "\n"
    ".visible .entry opencuda_occupancy_probe_kernel()\n"
    "{\n"
    "\tret;\n"
    "}\n";

// ── 驱动 API（全部 dlsym） ──────────────────────────────────────────────────
using DriverModuleLoadDataFn = CUresult (*)(CUmodule*, const void*);
using DriverModuleGetFunctionFn = CUresult (*)(CUfunction*, CUmodule, const char*);

struct DriverProbe {
  DriverModuleLoadDataFn module_load_data = nullptr;
  DriverModuleGetFunctionFn module_get_function = nullptr;
  bool ok = false;
};

// 取驱动 API（进程内只解析一次）。
const DriverProbe& GetDriverProbe() {
  static DriverProbe probe;
  static bool tried = false;
  if (!tried) {
    tried = true;
    void* handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (handle != nullptr) {
      probe.module_load_data = reinterpret_cast<DriverModuleLoadDataFn>(
          dlsym(handle, "cuModuleLoadData"));
      probe.module_get_function = reinterpret_cast<DriverModuleGetFunctionFn>(
          dlsym(handle, "cuModuleGetFunction"));
      probe.ok = probe.module_load_data != nullptr && probe.module_get_function != nullptr;
    }
  }
  return probe;
}

// ── 前置条件：官方 runtime 初始化 + 拿到探针内核的 CUfunction ──────────────
//
// 返回 nullptr 表示「前置条件不满足」→ 调用方 SKIP（不是失败）。
CUfunction PrepareProbeFunction() {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    return nullptr;
  }
  if (OpenOfficialCopy() == nullptr) {
    return nullptr;
  }
  const DriverProbe& driver = GetDriverProbe();
  if (!driver.ok) {
    return nullptr;
  }

  // 让官方 runtime 初始化：建 primary context 并设为当前线程的上下文。
  // （驱动 API 需要一个当前上下文才能装载模块、算占用率。）
  using SetDeviceFn = cudaError_t (*)(int);
  using FreeFn = cudaError_t (*)(void*);
  SetDeviceFn set_device = OfficialSymbol<SetDeviceFn>("cudaSetDevice");
  FreeFn free_ptr = OfficialSymbol<FreeFn>("cudaFree");
  if (set_device == nullptr || free_ptr == nullptr) {
    return nullptr;
  }
  if (set_device(0) != cudaSuccess) {
    return nullptr;
  }
  if (free_ptr(nullptr) != cudaSuccess) {
    return nullptr;
  }

  CUmodule module = nullptr;
  if (driver.module_load_data(&module, kProbePtx) != CUDA_SUCCESS) {
    return nullptr;
  }
  CUfunction function = nullptr;
  if (driver.module_get_function(&function, module, "opencuda_occupancy_probe_kernel") !=
      CUDA_SUCCESS) {
    return nullptr;
  }
  return function;
}

// 构造一份 launch 配置（runtime 侧的 cudaLaunchConfig_t）。
cudaLaunchConfig_t MakeLaunchConfig() {
  // ⚠ 用值初始化而不是 memset：cudaLaunchConfig_t 在 gcc 下会被报
  //    「non-trivial type」的 -Wclass-memaccess 警告。
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(1, 1, 1);
  config.blockDim = dim3(128, 1, 1);
  config.dynamicSmemBytes = 0;
  config.stream = nullptr;
  config.attrs = nullptr;
  config.numAttrs = 0;
  return config;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 产物级：这 4 个符号必须是【强定义】（T），不是弱桩（W）
// ════════════════════════════════════════════════════════════════════════════

// 弱桩（W）意味着「我们只是转发」；强定义（T）意味着「我们自己有实现」。
// ADR-006 的阶段 2 判据：missing = 0 是硬指标，T 占比是软指标。
TEST(RuntimeOccupancy, ProductExportsFourStrongDefinitions) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  for (const char* symbol : kFourSymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == opencuda::cublas_test::SymbolBinding::kGlobal);
  }
}

// ── 产物**不得**在链接期引用驱动 API ───────────────────────────────────────
//
// 驱动 API 必须全部 dlsym（任务书 §四.1）：一旦在链接期引用 cuOccupancy*，
// 产物就会多出 `NEEDED libcuda.so.1` → 违反 ADR-002「产物不得 NEEDED 任何
// 可被替换的库」，差分的隔离检查也会判 FAIL。
//
// 判据：产物的 .dynsym 里**不能**出现这些驱动符号的 UND（未定义）条目。
TEST(RuntimeOccupancy, ProductHasNoLinkTimeDriverDependency) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  const char* const driver_symbols[] = {
      "cuFuncGetAttribute",
      "cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags",
      "cuOccupancyAvailableDynamicSMemPerBlock",
      "cuOccupancyMaxActiveClusters",
      "cuOccupancyMaxPotentialClusterSize",
  };
  for (const char* symbol : driver_symbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_FALSE(info.defined);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 数值：与官方逐位一致
// ════════════════════════════════════════════════════════════════════════════

// ── cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags ──────────────────
//
// 判据：同一个 CUfunction、同一组 blockSize → **numBlocks 完全相等**
// （不是「接近」），返回值也相等。
TEST(RuntimeOccupancy, BlocksPerMultiprocessorMatchOfficialExactly) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备（转发链路跑不起来）");
  }
  CUfunction function = PrepareProbeFunction();
  if (function == nullptr) {
    SKIP_TEST("驱动不可用 / 没有当前 CUDA 上下文（前置条件不满足）");
  }

  OccupancyBlocksWithFlagsFn ours =
      ProductSymbol<OccupancyBlocksWithFlagsFn>(
          "cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags");
  OccupancyBlocksWithFlagsFn official =
      OfficialSymbol<OccupancyBlocksWithFlagsFn>(
          "cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const void* func = reinterpret_cast<const void*>(function);
  const int block_sizes[] = {32, 64, 128, 256, 512, 1024};
  for (int block_size : block_sizes) {
    int our_blocks = -999;
    int official_blocks = -999;
    const cudaError_t our_rc = ours(&our_blocks, func, block_size, 0, 0);
    const cudaError_t official_rc = official(&official_blocks, func, block_size, 0, 0);

    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(our_blocks, official_blocks);
    // 官方实测：这些 blockSize 下都是成功。
    EXPECT_EQ(static_cast<int>(our_rc), 0);
  }
}

// ── cudaOccupancyAvailableDynamicSMemPerBlock ──────────────────────────────
//
// 判据：出参 dynamicSmemSize **逐字节相等**（size_t 整体比较）。
TEST(RuntimeOccupancy, AvailableDynamicSmemMatchesOfficialExactly) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  CUfunction function = PrepareProbeFunction();
  if (function == nullptr) {
    SKIP_TEST("驱动不可用 / 没有当前 CUDA 上下文（前置条件不满足）");
  }

  OccupancyAvailableSmemFn ours =
      ProductSymbol<OccupancyAvailableSmemFn>("cudaOccupancyAvailableDynamicSMemPerBlock");
  OccupancyAvailableSmemFn official =
      OfficialSymbol<OccupancyAvailableSmemFn>("cudaOccupancyAvailableDynamicSMemPerBlock");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const void* func = reinterpret_cast<const void*>(function);
  const int block_sizes[] = {32, 64, 128, 256, 512, 1024};
  for (int block_size : block_sizes) {
    size_t our_smem = 12345;
    size_t official_smem = 12345;
    const cudaError_t our_rc = ours(&our_smem, func, 1, block_size);
    const cudaError_t official_rc = official(&official_smem, func, 1, block_size);

    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(our_smem, official_smem);
    EXPECT_EQ(static_cast<int>(our_rc), 0);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 错误路径
// ════════════════════════════════════════════════════════════════════════════

// ── func = nullptr：官方返回 98（cudaErrorInvalidDeviceFunction） ───────────
//
// 这是差分探针最容易写的一条用例（Python 里传 NULL 很自然）→ 必须逐位一致。
TEST(RuntimeOccupancy, NullFunctionMatchesOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  OccupancyBlocksWithFlagsFn ours =
      ProductSymbol<OccupancyBlocksWithFlagsFn>(
          "cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags");
  OccupancyBlocksWithFlagsFn official =
      OfficialSymbol<OccupancyBlocksWithFlagsFn>(
          "cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  int our_blocks = -999;
  int official_blocks = -999;
  const cudaError_t our_rc = ours(&our_blocks, nullptr, 128, 0, 0);
  const cudaError_t official_rc = official(&official_blocks, nullptr, 128, 0, 0);

  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
  EXPECT_EQ(static_cast<int>(our_rc), kInvalidDeviceFunction);
  // 官方在错误路径上**不写**出参（实测：保持调用前的值）。
  EXPECT_EQ(our_blocks, official_blocks);
}

// ── 非法参数：官方返回 1（cudaErrorInvalidValue） ───────────────────────────
//
// blockSize = 0 / flags = 99 / 出参为 NULL → 官方都是 1。
TEST(RuntimeOccupancy, InvalidParametersMatchOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  CUfunction function = PrepareProbeFunction();
  if (function == nullptr) {
    SKIP_TEST("驱动不可用 / 没有当前 CUDA 上下文（前置条件不满足）");
  }

  OccupancyBlocksWithFlagsFn ours =
      ProductSymbol<OccupancyBlocksWithFlagsFn>(
          "cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags");
  OccupancyBlocksWithFlagsFn official =
      OfficialSymbol<OccupancyBlocksWithFlagsFn>(
          "cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const void* func = reinterpret_cast<const void*>(function);

  // blockSize = 0
  {
    int our_blocks = -999;
    int official_blocks = -999;
    const cudaError_t our_rc = ours(&our_blocks, func, 0, 0, 0);
    const cudaError_t official_rc = official(&official_blocks, func, 0, 0, 0);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), kInvalidValue);
  }
  // 非法 flags
  {
    int our_blocks = -999;
    int official_blocks = -999;
    const cudaError_t our_rc = ours(&our_blocks, func, 128, 0, 99);
    const cudaError_t official_rc = official(&official_blocks, func, 128, 0, 99);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), kInvalidValue);
  }
  // 出参为 NULL
  {
    const cudaError_t our_rc = ours(nullptr, func, 128, 0, 0);
    const cudaError_t official_rc = official(nullptr, func, 128, 0, 0);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), kInvalidValue);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// cluster 两个函数
// ════════════════════════════════════════════════════════════════════════════

// ── cudaOccupancyMaxActiveClusters / cudaOccupancyMaxPotentialClusterSize ───
//
// 判据：同一份 launch 配置 → 返回值与出参与官方**完全一致**。
//
// ⚠ 已知局限：本机 GPU 是 sm_89（RTX 4070 Laptop）—— **线程块集群需要
//    计算能力 9.0+**，sm_89 不支持 → 这两个函数的返回值是**退化值**（0）。
//    因此本用例证明的是「两侧行为一致」，不是「集群语义正确」。
//    集群语义要在 CC 9.0+ 的机器上才能真正验证（已记在交付说明里）。
TEST(RuntimeOccupancy, ClusterFunctionsMatchOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  CUfunction function = PrepareProbeFunction();
  if (function == nullptr) {
    SKIP_TEST("驱动不可用 / 没有当前 CUDA 上下文（前置条件不满足）");
  }

  OccupancyMaxActiveClustersFn our_clusters =
      ProductSymbol<OccupancyMaxActiveClustersFn>("cudaOccupancyMaxActiveClusters");
  OccupancyMaxActiveClustersFn official_clusters =
      OfficialSymbol<OccupancyMaxActiveClustersFn>("cudaOccupancyMaxActiveClusters");
  OccupancyMaxPotentialClusterFn our_size =
      ProductSymbol<OccupancyMaxPotentialClusterFn>("cudaOccupancyMaxPotentialClusterSize");
  OccupancyMaxPotentialClusterFn official_size =
      OfficialSymbol<OccupancyMaxPotentialClusterFn>("cudaOccupancyMaxPotentialClusterSize");
  ASSERT_TRUE(our_clusters != nullptr);
  ASSERT_TRUE(official_clusters != nullptr);
  ASSERT_TRUE(our_size != nullptr);
  ASSERT_TRUE(official_size != nullptr);

  const void* func = reinterpret_cast<const void*>(function);
  const cudaLaunchConfig_t config = MakeLaunchConfig();

  {
    int our_value = -999;
    int official_value = -999;
    const cudaError_t our_rc = our_clusters(&our_value, func, &config);
    const cudaError_t official_rc = official_clusters(&official_value, func, &config);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(our_value, official_value);
  }
  {
    int our_value = -999;
    int official_value = -999;
    const cudaError_t our_rc = our_size(&our_value, func, &config);
    const cudaError_t official_rc = official_size(&official_value, func, &config);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(our_value, official_value);
  }
  // func = nullptr：官方返回 98
  {
    int our_value = -999;
    int official_value = -999;
    const cudaError_t our_rc = our_clusters(&our_value, nullptr, &config);
    const cudaError_t official_rc = official_clusters(&official_value, nullptr, &config);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), kInvalidDeviceFunction);
  }
}

// ── sticky error：成功后 runtime 必须是干净的 ────────────────────────────────
//
// 官方走「输入已经是 CUfunction」这条路时**不产生**任何 sticky error
// （实测：peek == 0）。我们的实现内部要问驱动「这是不是一个有效的 CUfunction」
// —— 驱动问句**不碰** runtime 的 sticky error → 两侧的 sticky 状态必须一致。
//
// ⚠ **清空要用 cudaGetLastError（取走即清除），不能用 cudaPeekAtLastError**
//   （它只看不清）—— 否则前一个用例留下的 pending error 会串到这里。
TEST(RuntimeOccupancy, StickyErrorStaysCleanAfterSuccess) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  CUfunction function = PrepareProbeFunction();
  if (function == nullptr) {
    SKIP_TEST("驱动不可用 / 没有当前 CUDA 上下文（前置条件不满足）");
  }

  OccupancyBlocksWithFlagsFn ours =
      ProductSymbol<OccupancyBlocksWithFlagsFn>(
          "cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags");
  OccupancyBlocksWithFlagsFn official =
      OfficialSymbol<OccupancyBlocksWithFlagsFn>(
          "cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags");
  using GetLastErrorFn = cudaError_t (*)(void);
  using PeekLastErrorFn = cudaError_t (*)(void);
  GetLastErrorFn take_last_error = OfficialSymbol<GetLastErrorFn>("cudaGetLastError");
  PeekLastErrorFn peek_last_error = OfficialSymbol<PeekLastErrorFn>("cudaPeekAtLastError");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);
  ASSERT_TRUE(take_last_error != nullptr);
  ASSERT_TRUE(peek_last_error != nullptr);

  const void* func = reinterpret_cast<const void*>(function);

  // 官方那侧：成功调用后 sticky 仍然是干净的。
  take_last_error();  // 先清空
  int official_blocks = -999;
  official(&official_blocks, func, 128, 0, 0);
  const cudaError_t official_peek = peek_last_error();

  // 我们那侧：同样要干净。
  take_last_error();
  int our_blocks = -999;
  ours(&our_blocks, func, 128, 0, 0);
  const cudaError_t our_peek = peek_last_error();
  take_last_error();

  EXPECT_EQ(static_cast<int>(official_peek), 0);
  EXPECT_EQ(static_cast<int>(our_peek), static_cast<int>(official_peek));
}

// ════════════════════════════════════════════════════════════════════════════
// 产物级：走的是本地路径，不是转发
// ════════════════════════════════════════════════════════════════════════════

// ── 观测钩子的计数必须增加 ──────────────────────────────────────────────────
//
// 本地路径（驱动 API）与转发路径的**返回值与数值完全一样** → 光看结果
// 分辨不出来 → 用观测钩子证明「我们的实现确实被调用了」。
TEST(RuntimeOccupancy, LocalImplementationIsUsed) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  CUfunction function = PrepareProbeFunction();
  if (function == nullptr) {
    SKIP_TEST("驱动不可用 / 没有当前 CUDA 上下文（前置条件不满足）");
  }

  LocalCountFn count_before = ProductSymbol<LocalCountFn>("opencuda_cudart_occupancy_local_count");
  if (count_before == nullptr) {
    SKIP_TEST("产物里没有观测钩子 opencuda_cudart_occupancy_local_count");
  }

  OccupancyBlocksWithFlagsFn ours =
      ProductSymbol<OccupancyBlocksWithFlagsFn>(
          "cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags");
  ASSERT_TRUE(ours != nullptr);

  const unsigned long long before = count_before();
  int blocks = -999;
  ours(&blocks, reinterpret_cast<const void*>(function), 128, 0, 0);
  const unsigned long long after = count_before();

  EXPECT_EQ(after - before, 1ull);
}

// ── 产物里的符号归属是「我们自己」 ──────────────────────────────────────────
//
// dlsym(产物) 拿到的必须是**我们的**实现（src/libcudart/runtime/），
// 而不是官方改名副本 —— 否则说明产物里根本没有我们的实现（只剩弱桩）。
TEST(RuntimeOccupancy, ProductSymbolBelongsToUsNotToOfficialCopy) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  using opencuda::cudart_test::ProductPath;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  const std::string product_path = ProductPath();
  const std::string official_path = opencuda::forward::FindRealLibraryPath("libcudart.so.13");

  void* address = dlsym(OpenProduct(), "cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags");
  ASSERT_TRUE(address != nullptr);

  const std::string owner = OwnerPathOf(address);
  ASSERT_TRUE(!owner.empty());
  EXPECT_STR_EQ(owner, product_path);
  if (!official_path.empty()) {
    EXPECT_STR_NE(owner, official_path);
  }
}
