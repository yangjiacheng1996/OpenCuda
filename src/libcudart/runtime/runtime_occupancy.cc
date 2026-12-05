// OpenCuda · libcudart · runtime · 占用率查询（occupancy）这一族 —— 自研实现
//
// 任务：T-m2-runtime-occupancy · SA-0031
//
// ── 本文件负责的 4 个符号 ─────────────────────────────────────────────────────
//
//   cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags
//   cudaOccupancyAvailableDynamicSMemPerBlock
//   cudaOccupancyMaxActiveClusters
//   cudaOccupancyMaxPotentialClusterSize
//
// 官方声明见 CUDA 13.0 的 `cuda_runtime_api.h`（只抄声明，不抄实现）。
// 本文件**不复写**那 4 条原型：一来头文件已经随 toolkit 提供，
// 二来避免 tools/forward/gen_forwarders.py 的行扫描把「注释里的完整签名」
// 误判成「已实现的强定义」（它不区分注释与代码，见 runtime_vdpau.cc）。
//
// ════════════════════════════════════════════════════════════════════════════
// 一、为什么这 4 个能「自研」而不用转发
// ════════════════════════════════════════════════════════════════════════════
//
// 官方的这 4 个函数是**驱动 API（cuOccupancy*）的薄封装**：
// 把输入的「函数指针」换成 CUfunction，然后交给驱动算。
// → 我们走**同一条路**（同一个 CUfunction、同一个驱动函数），
//   算出来的数与官方**逐位一致**（不是「按公式重推」，没有近似风险）。
//
// 实测（CUDA 13.0 · 官方 libcudart.so.13 · RTX 4070 Laptop sm_89 · 同一个内核）：
//
//   blockSize   驱动 cuOccupancy*   官方 cudaOccupancy*
//   ────────    ────────────────     ────────────────
//       32          24                   24
//       64          24                   24
//      128          12                   12
//      256           6                    6
//      512           3                    3
//     1024           1                    1
//
// → **逐位相同**（不是「接近」）。
//
// ════════════════════════════════════════════════════════════════════════════
// 二、唯一要解决的转换：「函数指针」→ CUfunction
// ════════════════════════════════════════════════════════════════════════════
//
// 官方接受**两种**输入（实测，CUDA 13.0）：
//
//   ① host stub —— `__cudaRegisterFunction` 登记的那个宿主侧桩。
//      **框架（PyTorch / TF / JAX）走的就是这条路**（实测 540 次/稳态推理）。
//      官方用 cudaGetFuncBySymbol 把它换成 CUfunction。
//
//   ② 已经是 CUfunction 的指针 —— 官方 C++ 模板把类型参数取成
//      cudaFunction_t 时就是这条路（官方头文件里的模板把实参转成
//      `const void*` 后原样交给 C 入口）。
//      实测：官方的 cudaGetFuncBySymbol 对它**解析不了**（返回 98），
//      但占用率函数本身照常工作、结果正确。
//
//   ③ 两者都不是 → 官方返回 **cudaErrorInvalidDeviceFunction(98)**
//      （实测：NULL 指针 → 98；野指针 → 官方**直接段错误**）。
//
// → 我们的解析顺序（与官方实测行为一一对应）：
//      ① 先问驱动：这是不是一个**有效的** CUfunction？
//         （cuFuncGetAttribute —— 实测：有效 → 0；NULL → 1；host stub → 400；
//           野指针 → 段错误，与官方一样）
//      ② 不是的话问官方：这是不是一个 host stub？（cudaGetFuncBySymbol）
//      ③ 都不是 → 返回 98。
//
// ⚠ **顺序不能反过来**（实测）：先问 runtime 的话，「已经是 CUfunction」那条路
//   会被 runtime 那次失败的查询写入 sticky error（98）→ 与官方不一致
//   （官方走这条路时 sticky error 保持不变）。详见 ResolveOccupancyFunction
//   处的完整说明。
//
// ⚠ **host stub → CUfunction 的转换我们【不】自己实现**：runtime 内部那张
//   登记表是**官方自己的**状态，我们复刻不了（复刻不了 = 静默改变行为，
//   比转发更糟）→ 走转发层问官方那一份（AGENTS.md §5.3），拿到与官方
//   **同一个** CUfunction → 结果逐位一致。
//
// ════════════════════════════════════════════════════════════════════════════
// 三、驱动 API 全部 dlsym（硬约束）
// ════════════════════════════════════════════════════════════════════════════
//
// 构建期**绝不**引用 cuOccupancy* —— 那会给产物新增 `NEEDED libcuda.so.1`
// → 违反 ADR-002「产物不得 NEEDED 任何可被替换的库」（驱动是官方保留件，
// 但依赖面检查会把它当成「可被替换的库」而判 FAIL）。
// → 运行时 dlopen("libcuda.so.1") + dlsym，进程内只解析一次
//   （与 src/kernels/gemm_launcher.cc 同一套做法）。
//
// ════════════════════════════════════════════════════════════════════════════
// 四、错误码映射
// ════════════════════════════════════════════════════════════════════════════
//
// 驱动返回 CUresult，runtime 要返回 cudaError_t。官方 runtime 内部就是
// 「数值直接对应」（实测：occupancy 这一族可能返回的 CUresult 与对应的
// cudaError_t **数值逐个相同**）→ 下面用 static_assert 把这件事变成
// **编译期事实**（换 CUDA 版本时若数值漂了，编译期就会报错，
// 而不是运行时静默返回错码）。
//
// ⚠ **不吞错误**：驱动返回什么就转成什么，绝不伪造成功（AGENTS.md §5.3）。
//
// ⚠ **注释风格的一条硬约束（PM 已实测的坑）** ───────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义。它**不区分注释与代码** —— 注释里独占一行的
// 完整签名会被误判成「已实现的强定义」→ 弱符号兜底桩不再生成 →
// 产物里直接缺这个符号 → 框架链接期起不来。
// 所以本文件只用 // 行注释，且注释里绝不写「独占一行的完整签名」。

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <dlfcn.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>

#include "common/driver_init.h"
#include "common/last_error.h"
#include "libcudart/runtime/runtime_occupancy.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

// ── 驱动 API 的函数指针类型（自己写，不依赖 cuda.h 的宏）──────────────────
//
// ⚠ cuda.h 里 cuMemcpyHtoD 等一批入口会被 __CUDA_API_PTSZ / __CUDA_API_PTDS
//    改名（per-thread default stream 编译开关）。occupancy 这一族没有
//    _ptsz/_ptds 变体，但我们仍然自己写类型 + 用字符串 dlsym，
//    就完全不受那些宏影响。
using DriverFuncGetAttributeFn = CUresult (*)(int*, CUfunction_attribute, CUfunction);
using DriverBlocksWithFlagsFn = CUresult (*)(int*, CUfunction, int, size_t, unsigned int);
using DriverAvailableSmemFn = CUresult (*)(size_t*, CUfunction, int, int);
using DriverMaxActiveClustersFn = CUresult (*)(int*, CUfunction, const CUlaunchConfig*);
using DriverMaxPotentialClusterFn = CUresult (*)(int*, CUfunction, const CUlaunchConfig*);

// 驱动 API 的入口集合（全部 dlsym，构建期不链接）。
struct DriverOccupancyApi {
  DriverFuncGetAttributeFn func_get_attribute = nullptr;
  DriverBlocksWithFlagsFn blocks_with_flags = nullptr;
  DriverAvailableSmemFn available_smem = nullptr;
  DriverMaxActiveClustersFn max_active_clusters = nullptr;
  DriverMaxPotentialClusterFn max_potential_cluster = nullptr;
  bool ok = false;
};

// dlopen libcuda.so.1（进程内只做一次）。
//
// ⚠ RTLD_LOCAL：occupancy 这几个入口不需要进全局作用域。
void* DriverHandle() {
  static void* handle = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  }
  return handle;
}

// 取驱动 API（进程内只解析一次）。
const DriverOccupancyApi& GetDriverApi() {
  static DriverOccupancyApi api;
  static std::once_flag once;
  std::call_once(once, []() {
    void* handle = DriverHandle();
    if (handle == nullptr) {
      return;
    }
    api.func_get_attribute = reinterpret_cast<DriverFuncGetAttributeFn>(
        dlsym(handle, "cuFuncGetAttribute"));
    api.blocks_with_flags = reinterpret_cast<DriverBlocksWithFlagsFn>(
        dlsym(handle, "cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags"));
    api.available_smem = reinterpret_cast<DriverAvailableSmemFn>(
        dlsym(handle, "cuOccupancyAvailableDynamicSMemPerBlock"));
    api.max_active_clusters = reinterpret_cast<DriverMaxActiveClustersFn>(
        dlsym(handle, "cuOccupancyMaxActiveClusters"));
    api.max_potential_cluster = reinterpret_cast<DriverMaxPotentialClusterFn>(
        dlsym(handle, "cuOccupancyMaxPotentialClusterSize"));
    api.ok = api.func_get_attribute != nullptr && api.blocks_with_flags != nullptr &&
             api.available_smem != nullptr && api.max_active_clusters != nullptr &&
             api.max_potential_cluster != nullptr;
  });
  return api;
}

// ── CUresult → cudaError_t ──────────────────────────────────────────────────
//
// 官方 runtime 内部就是「数值直接对应」。实测（CUDA 13.0）：occupancy 这一族
// 可能返回的 CUresult 与对应的 cudaError_t **数值逐个相同** ——
// 下面 8 条 static_assert 把这件事变成编译期事实。
static_assert(static_cast<int>(CUDA_SUCCESS) == static_cast<int>(cudaSuccess),
              "CUDA_SUCCESS 必须与 cudaSuccess 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_VALUE) == static_cast<int>(cudaErrorInvalidValue),
              "CUDA_ERROR_INVALID_VALUE 必须与 cudaErrorInvalidValue 同值");
static_assert(static_cast<int>(CUDA_ERROR_NOT_INITIALIZED) ==
                  static_cast<int>(cudaErrorInitializationError),
              "CUDA_ERROR_NOT_INITIALIZED 必须与 cudaErrorInitializationError 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_CONTEXT) ==
                  static_cast<int>(cudaErrorDeviceUninitialized),
              "CUDA_ERROR_INVALID_CONTEXT 必须与 cudaErrorDeviceUninitialized 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_HANDLE) ==
                  static_cast<int>(cudaErrorInvalidResourceHandle),
              "CUDA_ERROR_INVALID_HANDLE 必须与 cudaErrorInvalidResourceHandle 同值");
static_assert(static_cast<int>(CUDA_ERROR_NOT_SUPPORTED) == static_cast<int>(cudaErrorNotSupported),
              "CUDA_ERROR_NOT_SUPPORTED 必须与 cudaErrorNotSupported 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_CLUSTER_SIZE) ==
                  static_cast<int>(cudaErrorInvalidClusterSize),
              "CUDA_ERROR_INVALID_CLUSTER_SIZE 必须与 cudaErrorInvalidClusterSize 同值");
static_assert(static_cast<int>(CUDA_ERROR_UNKNOWN) == static_cast<int>(cudaErrorUnknown),
              "CUDA_ERROR_UNKNOWN 必须与 cudaErrorUnknown 同值");

cudaError_t ToCudaError(CUresult result) {
  // [SA-0055/0054b] last-error 写点（S2：一切同步失败都写；S3：成功 no-op）。
  // 映射逻辑本身一字未动（IIFE 原样保留各 case 的 return）；映射结果
  // 统一过 SetThreadLastError 再返回。
  const cudaError_t oc_mapped_ = [result] {
    return static_cast<cudaError_t>(static_cast<int>(result));
  }();
  ::opencuda::error::SetThreadLastError(oc_mapped_);
  return oc_mapped_;
}

// ── runtime 的 launch 配置 → 驱动的 launch 配置 ────────────────────────────
//
// ⚠ **这两个结构体是「同一个东西的两种口味」**（官方设计如此），实测
//   （gcc + offsetof，CUDA 13.0）两者 sizeof 都是 56，且每个字段偏移逐个相同：
//
//     gridDim  (gridDimX/Y/Z)   @ 0
//     blockDim (blockDimX/Y/Z)  @ 12
//     动态共享内存               @ 24
//     stream   (hStream)        @ 32
//     attrs                    @ 40
//     numAttrs                 @ 48
//
//   → 转换就是「逐字段搬过去」，**没有任何语义判断**。
//
//   唯一的宽度差异：runtime 那边动态共享内存是 size_t（8 字节），
//   驱动那边是 unsigned int（4 字节）—— 动态共享内存的上限是几百 KB
//   （sm_89 上 227 KB），截断不会丢信息。
//
// ⚠ 任务书里写的是「runtime 收的是 (clusterConfig, clusterSchedulingPolicy,
//   blockSize, dynamicSMemSize) 那一组参数」—— **实测与事实不符**：
//   CUDA 13.0 的官方声明里，这两个函数收的就是 `const cudaLaunchConfig_t *`
//   （与驱动同形），CUDA 13.0 的头文件里**根本不存在**任务书提到的那两个类型。
//   → 所以「转换」不是「组装」，而是「同形结构的逐字段搬运」。
//
// → 下面用 static_assert 把「布局一致」变成编译期事实（换 CUDA 版本时
//   若布局漂了，编译期就会报错，而不是运行时静默算错）。
static_assert(sizeof(cudaLaunchConfig_t) == sizeof(CUlaunchConfig),
              "cudaLaunchConfig_t 与 CUlaunchConfig 必须同尺寸");
static_assert(offsetof(cudaLaunchConfig_t, gridDim) == offsetof(CUlaunchConfig, gridDimX),
              "gridDim 的偏移必须一致");
static_assert(offsetof(cudaLaunchConfig_t, blockDim) == offsetof(CUlaunchConfig, blockDimX),
              "blockDim 的偏移必须一致");
static_assert(offsetof(cudaLaunchConfig_t, dynamicSmemBytes) ==
                  offsetof(CUlaunchConfig, sharedMemBytes),
              "动态共享内存字段的偏移必须一致");
static_assert(offsetof(cudaLaunchConfig_t, stream) == offsetof(CUlaunchConfig, hStream),
              "stream 字段的偏移必须一致");
static_assert(offsetof(cudaLaunchConfig_t, attrs) == offsetof(CUlaunchConfig, attrs),
              "attrs 字段的偏移必须一致");
static_assert(offsetof(cudaLaunchConfig_t, numAttrs) == offsetof(CUlaunchConfig, numAttrs),
              "numAttrs 字段的偏移必须一致");
static_assert(sizeof(cudaLaunchAttribute) == sizeof(CUlaunchAttribute),
              "cudaLaunchAttribute 与 CUlaunchAttribute 必须同尺寸");
static_assert(offsetof(cudaLaunchAttribute, id) == offsetof(CUlaunchAttribute, id),
              "launch attribute 的 id 偏移必须一致");
static_assert(offsetof(cudaLaunchAttribute, val) == offsetof(CUlaunchAttribute, value),
              "launch attribute 的 value 偏移必须一致");
static_assert(offsetof(cudaLaunchAttributeValue, clusterDim) ==
                  offsetof(CUlaunchAttributeValue, clusterDim),
              "clusterDim 在两个 union 里的偏移必须一致");
static_assert(offsetof(cudaLaunchAttributeValue, clusterSchedulingPolicyPreference) ==
                  offsetof(CUlaunchAttributeValue, clusterSchedulingPolicyPreference),
              "cluster 调度策略在两个 union 里的偏移必须一致");
static_assert(static_cast<int>(cudaLaunchAttributeClusterDimension) ==
                  static_cast<int>(CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION),
              "cluster 维度属性的枚举值必须一致");
static_assert(static_cast<int>(cudaLaunchAttributeClusterSchedulingPolicyPreference) ==
                  static_cast<int>(CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE),
              "cluster 调度策略属性的枚举值必须一致");

CUlaunchConfig TranslateLaunchConfig(const cudaLaunchConfig_t& source) {
  CUlaunchConfig target;
  target.gridDimX = source.gridDim.x;
  target.gridDimY = source.gridDim.y;
  target.gridDimZ = source.gridDim.z;
  target.blockDimX = source.blockDim.x;
  target.blockDimY = source.blockDim.y;
  target.blockDimZ = source.blockDim.z;
  // size_t → unsigned int：动态共享内存的上限远小于 4 GB，截断安全。
  target.sharedMemBytes = static_cast<unsigned int>(source.dynamicSmemBytes);
  target.hStream = reinterpret_cast<CUstream>(source.stream);
  // 布局一致性由上面的 static_assert 钉死（id / value 的偏移与枚举值都一致）。
  target.attrs = reinterpret_cast<CUlaunchAttribute*>(source.attrs);
  target.numAttrs = source.numAttrs;
  return target;
}

// ── 官方 runtime 内部的辅助入口（**不计入**转发层的调用计数）────────────────
//
// 为什么不用 OPENCUDA_FORWARD_CUDA：转发层每次调用都会 RecordCall，
// 而这个调用是**我们自己的内部实现细节**，不是框架的调用 ——
// 计进 coverage.csv 的 calls 列会**污染**调用图数据（框架每次调占用率
// 都会连带多出一次 cudaGetFuncBySymbol 的「调用」）。
// → 直接用 ResolveAs 解析 + 直接调用（任务书 §四.3 明确允许 ResolveAs）。
//
// ⚠ 解析不到时返回 nullptr → 调用方负责降级（绝不伪造成功）。
using OfficialGetFuncBySymbolFn = decltype(&::cudaGetFuncBySymbol);

OfficialGetFuncBySymbolFn OfficialGetFuncBySymbol() {
  static OfficialGetFuncBySymbolFn fn =
      ::opencuda::forward::ResolveAs<OfficialGetFuncBySymbolFn>("cudaGetFuncBySymbol",
                                                                  "libcudart");
  return fn;
}

// ── 把 runtime 的「函数指针」解析成驱动要的 CUfunction ──────────────────────
//
// 返回 cudaSuccess 表示解析成功；返回 cudaErrorInvalidDeviceFunction(98)
// 表示「这不是一个有效的函数」—— 与官方实测行为一致。
//
// ⚠ **解析顺序很关键**：先问驱动、再问官方 runtime。
//   这个顺序保证**运行时（runtime）的 sticky error 与官方逐位一致**：
//
//   * 输入已经是 CUfunction → 驱动验证成功 → **一次 runtime 调用都没有**
//     → sticky error 完全不受影响（官方走这条路时也不产生 sticky error）；
//   * 输入是 host stub → 驱动验证失败（400，**驱动**的错误，不碰 runtime 的
//     sticky error）→ 再问官方 cudaGetFuncBySymbol → 成功 → sticky error 干净；
//   * 输入无效（NULL） → 驱动验证失败（1）→ 官方 cudaGetFuncBySymbol 失败
//     → runtime 的 sticky error 变成 98 → 我们返回 98
//     → **与官方完全相同**（官方也是 98 + sticky 98）。
//
//   若反过来（先问 runtime），host stub 那条路虽然是热路径、但「已经是
//   CUfunction」那条路会被 runtime 的失败查询写入 sticky 98 —— 与官方不一致。
cudaError_t ResolveOccupancyFunction(const void* func, CUfunction* out_function) {
  const DriverOccupancyApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }

  // ① 问驱动：这是不是一个**有效的** CUfunction？
  //
  //    官方对「已经是 CUfunction」的输入就是直接透传给驱动（官方 C++ 模板把
  //    类型参数取成 cudaFunction_t 时就是这条路）。
  //
  //    实测（CUDA 13.0）：cuFuncGetAttribute 对有效 CUfunction 返回 0；
  //    对 NULL 返回 1；对 host stub 返回 400；对野指针**段错误**
  //    （官方对野指针也段错误 → 行为一致）。
  int attribute = 0;
  const CUresult validation = api.func_get_attribute(
      &attribute, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
      reinterpret_cast<CUfunction>(const_cast<void*>(func)));
  if (validation == CUDA_SUCCESS) {
    *out_function = reinterpret_cast<CUfunction>(const_cast<void*>(func));
    return cudaSuccess;
  }

  // ② 不是 CUfunction → 可能是 host stub（`__cudaRegisterFunction` 登记的
  //    那个宿主侧桩）—— **框架（PyTorch / TF / JAX）走的就是这条路**
  //    （实测 540 次/稳态推理）。走官方公开的转换 API 拿 CUfunction。
  //
  //    ⚠ 这条路成功时**不产生**任何 sticky error（实测：peek == 0）。
  cudaFunction_t resolved = nullptr;
  const OfficialGetFuncBySymbolFn get_func = OfficialGetFuncBySymbol();
  if (get_func != nullptr && get_func(&resolved, func) == cudaSuccess) {
    *out_function = reinterpret_cast<CUfunction>(resolved);
    return cudaSuccess;
  }

  // ③ 两者都不是 → 与官方一致：cudaErrorInvalidDeviceFunction(98)。
  //    （此时 runtime 里的 sticky error 也正好是 98 —— 官方同样如此，
  //      不做额外处理。）
  OC_RETURN_ERR(cudaErrorInvalidDeviceFunction);
}

// ── 观测钩子的计数 ──────────────────────────────────────────────────────────
std::atomic<uint64_t>& LocalCallCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

}  // namespace

namespace opencuda {
namespace cudart {

uint64_t OccupancyLocalCallCount() {
  return LocalCallCounter().load(std::memory_order_relaxed);
}

}  // namespace cudart
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// 4 个公开入口
// ════════════════════════════════════════════════════════════════════════════

// ── cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags ──────────────────
//
// 官方声明（cuda_runtime_api.h:4352）：返回「每个 SM 上最多能同时驻留的
// 线程块数」。flags 取值：cudaOccupancyDefault(0) /
// cudaOccupancyDisableCachingOverride(1) —— 与驱动的 CU_OCCUPANCY_* **同值**
// （官方头文件里就是同一组宏）。
//
// ⚠ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int* numBlocks, const void* func, int blockSize, size_t dynamicSMemSize, unsigned int flags) {
  OPENCUDA_RECORD_LOCAL(cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverOccupancyApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  CUfunction function = nullptr;
  const cudaError_t resolved = ResolveOccupancyFunction(func, &function);
  if (resolved != cudaSuccess) {
    return resolved;
  }
  const CUresult result =
      api.blocks_with_flags(numBlocks, function, blockSize, dynamicSMemSize, flags);
  return ToCudaError(result);
}

// ── cudaOccupancyAvailableDynamicSMemPerBlock ──────────────────────────────
//
// 官方声明（cuda_runtime_api.h:4306）：返回「启动 numBlocks 个线程块时，
// 每个线程块还能用多少动态共享内存」。
//
// ⚠ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cudaError_t cudaOccupancyAvailableDynamicSMemPerBlock(size_t* dynamicSmemSize, const void* func, int numBlocks, int blockSize) {
  OPENCUDA_RECORD_LOCAL(cudaOccupancyAvailableDynamicSMemPerBlock);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverOccupancyApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  CUfunction function = nullptr;
  const cudaError_t resolved = ResolveOccupancyFunction(func, &function);
  if (resolved != cudaSuccess) {
    return resolved;
  }
  const CUresult result = api.available_smem(dynamicSmemSize, function, numBlocks, blockSize);
  return ToCudaError(result);
}

// ── cudaOccupancyMaxActiveClusters ──────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:4428）：返回「最多能同时存在的线程块集群数」。
//
// ⚠ **NULL 配置的处理与官方不同（已知差异，已记录）**：
//   官方在配置指针为 NULL 时**直接解引用** → 段错误（实测）。
//   我们不复制这个「崩溃行为」→ 返回 cudaErrorInvalidValue(1)
//   （与驱动对 NULL 配置的返回值一致）。
//
// ⚠ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cudaError_t cudaOccupancyMaxActiveClusters(int* numClusters, const void* func, const cudaLaunchConfig_t* launchConfig) {
  OPENCUDA_RECORD_LOCAL(cudaOccupancyMaxActiveClusters);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverOccupancyApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  CUfunction function = nullptr;
  const cudaError_t resolved = ResolveOccupancyFunction(func, &function);
  if (resolved != cudaSuccess) {
    return resolved;
  }
  if (launchConfig == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  const CUlaunchConfig config = TranslateLaunchConfig(*launchConfig);
  const CUresult result = api.max_active_clusters(numClusters, function, &config);
  return ToCudaError(result);
}

// ── cudaOccupancyMaxPotentialClusterSize ────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:4388）：返回「该内核能用的最大集群尺寸」。
//
// ⚠ **NULL 配置的处理与官方不同（已知差异，已记录）**：同上一个函数。
//
// ⚠ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cudaError_t cudaOccupancyMaxPotentialClusterSize(int* clusterSize, const void* func, const cudaLaunchConfig_t* launchConfig) {
  OPENCUDA_RECORD_LOCAL(cudaOccupancyMaxPotentialClusterSize);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverOccupancyApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  CUfunction function = nullptr;
  const cudaError_t resolved = ResolveOccupancyFunction(func, &function);
  if (resolved != cudaSuccess) {
    return resolved;
  }
  if (launchConfig == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  const CUlaunchConfig config = TranslateLaunchConfig(*launchConfig);
  const CUresult result = api.max_potential_cluster(clusterSize, function, &config);
  return ToCudaError(result);
}

// ── 观测钩子（只读计数，不改行为） ──────────────────────────────────────────
//
// 单元测试用它证明「走的是本地路径（驱动 API）」而不是「转发给官方」——
// 这两条路径的返回值与数值完全一样，光看结果无法区分。
extern "C" unsigned long long opencuda_cudart_occupancy_local_count(void) {
  return ::opencuda::cudart::OccupancyLocalCallCount();
}
