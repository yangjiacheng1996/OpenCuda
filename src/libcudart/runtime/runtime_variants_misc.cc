// OpenCuda · libcudart · runtime · 「默认流变体余量（19）+ 零散（7）」实现
//
// 任务：T-m7-variants-remainder-and-misc · SA-0059（阶段 2 批次 E6）
//
// ── 本批的实测结论（**实测**，不是按文档措辞推断；完整表见
//    docs/reports/surface/SA-0059.md）────────────────────────────────────────
//
// 【1】14 个 `_ptsz`：「stream == cudaStreamDefault(0) → cudaStreamPerThread，
//      其余原样透传」对全部 14 个安全 —— 官方 `_ptsz`(stream=0) 与官方基名
//      (stream=0) 在全部错误路径上**逐项同码**（default / legacy / per-thread
//      三种形态 × 每符号的错误用例，独立进程实测），**没有**
//      cudaMemcpy3DBatchAsync_ptsz 那类「官方对 `_ptsz` 仍拒绝默认流」的例外。
//      其中 `cudaStreamGetId` 还给出了**确定性的翻译证据**：
//      `_ptsz`(0) 的 id = per-thread 的 id（14），基名(0) 的 id = legacy 的
//      id（7）→ `_ptsz`(0) ≡ 基名(cudaStreamPerThread)。
//      `cudaStreamCopyAttributes` 的**两个** stream 参数都要翻译（落点判据
//      实锤：priority 属性经 `_ptsz`(s4, 0) 从 per-thread 拷进了 s4）。
//      `cudaGetDriverEntryPoint_ptsz` **没有** stream 参数 → 「默认流」对它
//      无意义 → 直接调基名（与 SA-0034 的 GetDriverEntryPointByVersion_ptsz
//      同一处理）。
//
// 【2】5 个 `_ptds`（cudaMemcpyToArray / FromArray / ArrayToArray_ptds、
//      cudaMemset2D / Memset3D_ptds）：**保持转发**（SA-0034 已决事项，
//      不要自研）。理由：官方 CUDA 13.0 没有公开的「per-device 默认流」
//      句柄（SA-0034 §【2】grep 整个 include 树 0 命中），其排队语义实测为
//      「与调用线程自己的 per-thread 默认流排序」但在可分页主机内存路径上
//      与任何公开写法都不同（SA-0034 §【3】）→ 自研会引入可观测的排队语义
//      差异 → 转发官方的同名变体，保证返回值 / 数据 / 排队语义逐位一致。
//
// 【3】零散 7 个的处置（判定依据逐个实测）：
//      * cudaDriverGetVersion → **驱动直通** cuDriverGetVersion。
//        实测：官方 == 驱动（本机都是 13040）；NULL 出参 → 官方 1。
//      * cudaMemGetInfo → **驱动直通** cuMemGetInfo_v2。
//        实测：官方与驱动逐位相同（FREE=7396655104 / TOTAL=8585216000）；
//        ⚠ 官方**不校验 NULL 出参**（NULL → rc=0，只写非 NULL 的那个）→
//        我们同形：局部变量接驱动结果，按位写非 NULL 出参。
//      * cudaCtxResetPersistingL2Cache → **驱动直通**
//        cuCtxResetPersistingL2Cache。实测：有 context 时官方 == 驱动 == 0；
//        无 context 时两侧都是 201（CUDA_ERROR_INVALID_CONTEXT ==
//        cudaErrorDeviceUninitialized，数值对齐）→ 直通即可同码。
//      * cudaMallocPitch → **驱动直通** cuMemAllocPitch_v2（elementSize=4）。
//        实测：10 种 (width,height) 形状官方与驱动 es=4 的 pitch **逐个相同**
//        （es=8/16 也相同；es=1/2/32/128 驱动报错）→ 取 4。
//        校验顺序（实测）：devPtr/pitch 任一 NULL → 1（**不写出参**）→
//        width==0 或 height==0 → **0 且写出参 *devPtr=NULL / *pitch=0** →
//        驱动；驱动出错（溢出 / OOM）→ 官方**仍写出参**（写驱动的错误时输出）
//        → 我们也无条件写。
//      * cudaMalloc3D → **驱动直通** cuMemAllocPitch_v2（elementSize=4，
//        行数 = height*depth，**自然回绕**）。实测：短路条件 = width==0 或
//        height*depth==0（h*d 回绕成 0 也短路，rc=0，**四个字段全写**：
//        ptr=NULL / pitch=0 / xsize=width / ysize=height）；驱动出错时官方
//        写 ptr/pitch（驱动的错误时输出）、**不写** xsize/ysize；NULL 出参
//        先于短路（(NULL,{0,0,0}) → 1）。
//      * cudaSetValidDevices → **显式转发**（不本地自研）。理由：① 它写的是
//        runtime 内部的「设备候选列表」状态，驱动侧**没有**对应物
//        （libcuda 无 cuSetValidDevices）；② 我们的设备枚举路径（device/*，
//        驱动直通）不消费这张表，本地自研只能「校验 + 存」，复现不了
//        「设备选择顺序」的效果，而校验规则（实测 len>count → 1 **优先于**
//        设备号非法 → 101；len<0 → 1）转发天然保证；③ 转发与官方逐位一致
//        （含官方内部状态）。⚠ 终局注记：全部自研时此符号要喂给我们自己的
//        设备枚举/选择路径 —— 那需要改 device/*（白名单外），留给后续批次。
//      * cudaGetKernel → **显式转发**（判定：不能自研，与 cudaMemcpyToSymbol
//        同因，SA-0043 §三）。entryFuncAddr 是宿主侧「设备入口函数桩」的
//        地址，桩 → kernel 的映射表由 runtime 内部 fat-binary 注册机制
//        （__cudaRegisterFatBinary / __cudaRegisterVar，内部头
//        crt/host_runtime.h）建立；公开 API 没有「地址 → kernel」的反查，
//        模块句柄也不公开。实测：(NULL,NULL) → 1；未注册地址（NULL /
//        0x1234 / 栈地址）→ 98（InvalidDeviceFunction，**不段错误**）；
//        已注册桩（nvcc 生成）只有官方能解析 → 转发对两类输入都逐位一致。
//
// ── 实现方式 ─────────────────────────────────────────────────────────────────
//
//   `_ptsz` → 翻译默认流 → 调**我们自己的基名实现**（基名要么是驱动直通、
//             要么是显式转发 —— 都已是强定义 T）。这就是「变体 = 基名 +
//             换掉默认流的含义」的字面实现（与 SA-0034 同一机制）。
//   `_ptds` / cudaSetValidDevices / cudaGetKernel → OPENCUDA_FORWARD_CUDA
//             （转发官方同名符号，不自递归）。
//   5 个驱动直通零散符号 → dlopen("libcuda.so.1") + dlsym（**绝不**产生
//             NEEDED libcuda.so.1，ADR-002）；公开入口先调
//             EnsureDriverInitialized()（AGENTS.md §6.2 / ISSUE-0001）。
//
// ⚠ **签名必须写在一行里**：tools/forward/gen_forwarders.py 的
//   discover_implemented() 靠行扫描识别强定义；写成多行会被当成「没实现」
//   → 又生成一份弱桩。块注释里也不出现完整签名形态。
//
// ⚠ **ABI 零变更**：变体的参数列表与对应基名逐字相同（官方只是改了名字），
//   下面的 static_assert 逐个断言「变体类型 == 基名类型」。

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <dlfcn.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <type_traits>
#include <utility>

#include "common/driver_init.h"
#include "common/last_error.h"
#include "libcudart/runtime/runtime_default_stream_variants.h"
#include "libcudart/runtime/runtime_variants_misc.h"
#include "opencuda/opencuda_forward_template.h"

// 默认流的翻译规则在 runtime_default_stream_variants.h（SA-0034 实测确立）；
// 这里提到全局作用域，让下面每个变体的定义读起来就是「基名 + 换掉默认流」。
using opencuda::cudart::TranslateDefaultStream;

namespace {

// 本项目自己实现的「变体余量 + 零散直通」符号被调用的次数（观测钩子）。
std::atomic<uint64_t>& LocalCallCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

// 自研变体的公共分派：打点（转发层即覆盖率探针，AGENTS.md §6.2）→ 调基名实现。
// 与 SA-0034 的 DispatchVariant 同一机制（基名都是本产物里的强定义）。
template <typename Fn, typename... Args>
cudaError_t DispatchVariant(const char* symbol, Fn base, Args&&... args) {
  opencuda::forward::RecordCall("libcudart", symbol, /*forwarded=*/false);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);
  return base(std::forward<Args>(args)...);
}

// ── 驱动 API 的函数指针类型（自己写，不依赖 cuda.h 的宏）──────────────────
//
// ⚠ cuda.h 里 cuMemGetInfo / cuMemAllocPitch 的基名是**版本化宏**（_v2 才是
//   真身）→ 我们**自己写类型 + 用字符串 dlsym 取 _v2 名**，完全不受宏影响。
using DriverGetVersionFn = CUresult (*)(int*);
using DriverMemGetInfoFn = CUresult (*)(size_t*, size_t*);
using DriverCtxResetPersistingL2CacheFn = CUresult (*)(void);
using DriverMemAllocPitchFn = CUresult (*)(CUdeviceptr*, size_t*, size_t, size_t,
                                           unsigned int);

// 驱动 API 的入口集合（全部 dlsym，构建期不链接）。
struct DriverMiscApi {
  DriverGetVersionFn driver_get_version = nullptr;
  DriverMemGetInfoFn mem_get_info = nullptr;
  DriverCtxResetPersistingL2CacheFn ctx_reset_persisting_l2 = nullptr;
  DriverMemAllocPitchFn mem_alloc_pitch = nullptr;
  bool ok = false;
};

// dlopen libcuda.so.1（进程内只做一次）。
// ⚠ RTLD_LOCAL：这一族不需要进全局作用域。
// ⚠ **不写绝对路径**：与 stream_launch_dispatch_event.cc / graph_capture_chain.cc
//   同一做法（AGENTS.md §8.2 禁止硬编码绝对路径）。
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
const DriverMiscApi& GetDriverApi() {
  static DriverMiscApi api;
  static std::once_flag once;
  std::call_once(once, []() {
    void* handle = DriverHandle();
    if (handle == nullptr) {
      return;
    }
    api.driver_get_version = reinterpret_cast<DriverGetVersionFn>(
        dlsym(handle, "cuDriverGetVersion"));
    api.mem_get_info =
        reinterpret_cast<DriverMemGetInfoFn>(dlsym(handle, "cuMemGetInfo_v2"));
    api.ctx_reset_persisting_l2 =
        reinterpret_cast<DriverCtxResetPersistingL2CacheFn>(
            dlsym(handle, "cuCtxResetPersistingL2Cache"));
    // ⚠ 基名 cuMemAllocPitch 是 **v1 ABI** → 必须取 `_v2`。
    api.mem_alloc_pitch = reinterpret_cast<DriverMemAllocPitchFn>(
        dlsym(handle, "cuMemAllocPitch_v2"));
    api.ok = api.driver_get_version != nullptr && api.mem_get_info != nullptr &&
             api.ctx_reset_persisting_l2 != nullptr &&
             api.mem_alloc_pitch != nullptr;
  });
  return api;
}

// ── CUresult → cudaError_t ──────────────────────────────────────────────────
//
// 与 stream_launch_dispatch_event.cc 的 ToCudaError 同一套映射（数值对齐是
// 实测 + static_assert 钉死的；default 分支依赖「两套枚举刻意对齐」这一事实，
// 实测 400 / 401 / 801 等同值）。
// [SA-0055/0054b] 映射结果统一过 SetThreadLastError 再返回（S2：一切同步
// 失败都写；S3：成功 no-op）。
static_assert(static_cast<int>(CUDA_SUCCESS) == static_cast<int>(cudaSuccess),
              "CUDA_SUCCESS 必须与 cudaSuccess 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_VALUE) ==
                  static_cast<int>(cudaErrorInvalidValue),
              "CUDA_ERROR_INVALID_VALUE 必须与 cudaErrorInvalidValue 同值");
static_assert(static_cast<int>(CUDA_ERROR_OUT_OF_MEMORY) ==
                  static_cast<int>(cudaErrorMemoryAllocation),
              "CUDA_ERROR_OUT_OF_MEMORY 必须与 cudaErrorMemoryAllocation 同值");
static_assert(static_cast<int>(CUDA_ERROR_NOT_INITIALIZED) ==
                  static_cast<int>(cudaErrorInitializationError),
              "CUDA_ERROR_NOT_INITIALIZED 必须与 cudaErrorInitializationError 同值");
static_assert(static_cast<int>(CUDA_ERROR_NO_DEVICE) == static_cast<int>(cudaErrorNoDevice),
              "CUDA_ERROR_NO_DEVICE 必须与 cudaErrorNoDevice 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_DEVICE) ==
                  static_cast<int>(cudaErrorInvalidDevice),
              "CUDA_ERROR_INVALID_DEVICE 必须与 cudaErrorInvalidDevice 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_CONTEXT) ==
                  static_cast<int>(cudaErrorDeviceUninitialized),
              "CUDA_ERROR_INVALID_CONTEXT 必须与 cudaErrorDeviceUninitialized 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_HANDLE) ==
                  static_cast<int>(cudaErrorInvalidResourceHandle),
              "CUDA_ERROR_INVALID_HANDLE 必须与 cudaErrorInvalidResourceHandle 同值");
static_assert(static_cast<int>(CUDA_ERROR_ILLEGAL_STATE) == static_cast<int>(cudaErrorIllegalState),
              "CUDA_ERROR_ILLEGAL_STATE 必须与 cudaErrorIllegalState 同值");
static_assert(static_cast<int>(CUDA_ERROR_NOT_SUPPORTED) == static_cast<int>(cudaErrorNotSupported),
              "CUDA_ERROR_NOT_SUPPORTED 必须与 cudaErrorNotSupported 同值");
static_assert(static_cast<int>(CUDA_ERROR_UNKNOWN) == static_cast<int>(cudaErrorUnknown),
              "CUDA_ERROR_UNKNOWN 必须与 cudaErrorUnknown 同值");

cudaError_t ToCudaError(CUresult result) {
  const cudaError_t oc_mapped_ = [result] {
    switch (result) {
      case CUDA_SUCCESS:
        return cudaSuccess;
      case CUDA_ERROR_INVALID_VALUE:
        return cudaErrorInvalidValue;
      case CUDA_ERROR_OUT_OF_MEMORY:
        return cudaErrorMemoryAllocation;
      case CUDA_ERROR_NOT_INITIALIZED:
        return cudaErrorInitializationError;
      case CUDA_ERROR_NO_DEVICE:
        return cudaErrorNoDevice;
      case CUDA_ERROR_INVALID_DEVICE:
        return cudaErrorInvalidDevice;
      case CUDA_ERROR_INVALID_CONTEXT:
        return cudaErrorDeviceUninitialized;
      case CUDA_ERROR_INVALID_HANDLE:
        return cudaErrorInvalidResourceHandle;
      case CUDA_ERROR_ILLEGAL_STATE:
        return cudaErrorIllegalState;
      case CUDA_ERROR_NOT_SUPPORTED:
        return cudaErrorNotSupported;
      case CUDA_ERROR_UNKNOWN:
        return cudaErrorUnknown;
      default:
        // 其余的码：驱动的 CUresult 与 runtime 的 cudaError_t 数值逐个相同
        // （两套枚举是刻意对齐的）。
        return static_cast<cudaError_t>(static_cast<int>(result));
    }
  }();
  ::opencuda::error::SetThreadLastError(oc_mapped_);
  return oc_mapped_;
}

// cudaMallocPitch / cudaMalloc3D 传给 cuMemAllocPitch_v2 的 elementSizeBytes。
//
// 实测（2026-12-05，RTX 4070 Laptop · WSL · CUDA 13.0）：官方 cudaMallocPitch
// 与 cuMemAllocPitch_v2 在 10 种 (width,height) 形状上逐个同值
// （(1,1)/(3,5)/(17,3)/(255,2)/(256,4)/(511,2)/(512,1)/(1024,7)/(4096,3)/
// (65536,1) → pitch 全部一致）；es=4/8/16 都给同值，es=1/2/32/128 驱动报错
// → 取 4（最小可用对齐）。换 GPU / 驱动版本时若漂了，单测的 pitch 同值
// 断言会红（tests/unit/cudart/test_cudart_runtime_variants_misc.cc）。
constexpr unsigned int kPitchElementSizeBytes = 4;

}  // namespace

namespace opencuda {
namespace cudart {

uint64_t VariantsMiscLocalCallCount() {
  return LocalCallCounter().load(std::memory_order_relaxed);
}

}  // namespace cudart
}  // namespace opencuda

// ── 观测钩子（只读计数，不改行为） ──────────────────────────────────────────
//
// 单元测试用它证明「走的是我们的实现路径」而不是「转发给官方」——
// 纯转发符号（5 个 `_ptds` + cudaSetValidDevices + cudaGetKernel）不计。
extern "C" unsigned long long opencuda_cudart_variants_misc_local_count(void) {
  return ::opencuda::cudart::VariantsMiscLocalCallCount();
}

// ── ABI 守卫：19 个变体的类型必须与对应基名**完全一致** ─────────────────────
//
// 抄错一个字段 → 这里编译失败（而不是运行期静默读到错位的参数）。
// ⚠ 官方把 cudaGetDriverEntryPoint 与 cudaMemcpy{To,From}Array /
//   cudaMemcpyArrayToArray 这一族基名标成 deprecated → 取地址会触发告警 →
//   整块局部关掉（不是误用，是刻意实现它们；与
//   stream_launch_dispatch_event.cc 同一处理）。
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
static_assert(std::is_same<decltype(&::cudaGetDriverEntryPoint_ptsz),
                           decltype(&::cudaGetDriverEntryPoint)>::value,
              "cudaGetDriverEntryPoint_ptsz ABI");
static_assert(std::is_same<decltype(&::cudaLaunchCooperativeKernel_ptsz),
                           decltype(&::cudaLaunchCooperativeKernel)>::value,
              "cudaLaunchCooperativeKernel_ptsz ABI");
static_assert(std::is_same<decltype(&::cudaLaunchHostFunc_ptsz),
                           decltype(&::cudaLaunchHostFunc)>::value,
              "cudaLaunchHostFunc_ptsz ABI");
static_assert(std::is_same<decltype(&::cudaStreamAddCallback_ptsz),
                           decltype(&::cudaStreamAddCallback)>::value,
              "cudaStreamAddCallback_ptsz ABI");
static_assert(std::is_same<decltype(&::cudaStreamAttachMemAsync_ptsz),
                           decltype(&::cudaStreamAttachMemAsync)>::value,
              "cudaStreamAttachMemAsync_ptsz ABI");
static_assert(std::is_same<decltype(&::cudaStreamCopyAttributes_ptsz),
                           decltype(&::cudaStreamCopyAttributes)>::value,
              "cudaStreamCopyAttributes_ptsz ABI");
static_assert(std::is_same<decltype(&::cudaStreamGetAttribute_ptsz),
                           decltype(&::cudaStreamGetAttribute)>::value,
              "cudaStreamGetAttribute_ptsz ABI");
static_assert(std::is_same<decltype(&::cudaStreamGetDevice_ptsz),
                           decltype(&::cudaStreamGetDevice)>::value,
              "cudaStreamGetDevice_ptsz ABI");
static_assert(std::is_same<decltype(&::cudaStreamGetId_ptsz),
                           decltype(&::cudaStreamGetId)>::value,
              "cudaStreamGetId_ptsz ABI");
static_assert(std::is_same<decltype(&::cudaStreamGetPriority_ptsz),
                           decltype(&::cudaStreamGetPriority)>::value,
              "cudaStreamGetPriority_ptsz ABI");
static_assert(std::is_same<decltype(&::cudaStreamSetAttribute_ptsz),
                           decltype(&::cudaStreamSetAttribute)>::value,
              "cudaStreamSetAttribute_ptsz ABI");
static_assert(std::is_same<decltype(&::cudaStreamWaitEvent_ptsz),
                           decltype(&::cudaStreamWaitEvent)>::value,
              "cudaStreamWaitEvent_ptsz ABI");
static_assert(std::is_same<decltype(&::cudaSignalExternalSemaphoresAsync_ptsz),
                           decltype(&::cudaSignalExternalSemaphoresAsync)>::value,
              "cudaSignalExternalSemaphoresAsync_ptsz ABI");
static_assert(std::is_same<decltype(&::cudaWaitExternalSemaphoresAsync_ptsz),
                           decltype(&::cudaWaitExternalSemaphoresAsync)>::value,
              "cudaWaitExternalSemaphoresAsync_ptsz ABI");
static_assert(std::is_same<decltype(&::cudaMemcpyToArray_ptds),
                           decltype(&::cudaMemcpyToArray)>::value,
              "cudaMemcpyToArray_ptds ABI");
static_assert(std::is_same<decltype(&::cudaMemcpyFromArray_ptds),
                           decltype(&::cudaMemcpyFromArray)>::value,
              "cudaMemcpyFromArray_ptds ABI");
static_assert(std::is_same<decltype(&::cudaMemcpyArrayToArray_ptds),
                           decltype(&::cudaMemcpyArrayToArray)>::value,
              "cudaMemcpyArrayToArray_ptds ABI");
static_assert(std::is_same<decltype(&::cudaMemset2D_ptds),
                           decltype(&::cudaMemset2D)>::value,
              "cudaMemset2D_ptds ABI");
static_assert(std::is_same<decltype(&::cudaMemset3D_ptds),
                           decltype(&::cudaMemset3D)>::value,
              "cudaMemset3D_ptds ABI");
#pragma GCC diagnostic pop

// ══════════════════════════════════════════════════════════════════════════
//  `_ptsz` 这一族（14 个，带 stream 参数）：**自研**
//
//  规则（SA-0034 实测 + 本批逐个同码复核）：stream == cudaStreamDefault(0)
//  → cudaStreamPerThread(0x2)；其余（尤其 cudaStreamLegacy(0x1)）原样透传。
// ══════════════════════════════════════════════════════════════════════════

// 取驱动入口点。这个符号**没有 stream 参数** → 「默认流」对它无意义；
// 实测官方 `_ptsz` 与基名逐项相同（正常符号 rc=0/status=0/指针非空；
// 不存在的符号 rc=0/status=1/指针为空）→ 直接调基名即可。
// ⚠ 官方把基名标成 deprecated → 局部关掉告警（不是误用，是刻意实现它）。
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
extern "C" cudaError_t cudaGetDriverEntryPoint_ptsz(const char* symbol, void** funcPtr, unsigned long long flags, enum cudaDriverEntryPointQueryResult* driverStatus) {
  return DispatchVariant("cudaGetDriverEntryPoint_ptsz", &::cudaGetDriverEntryPoint, symbol, funcPtr, flags, driverStatus);
}
#pragma GCC diagnostic pop

// 合作式启动内核。我们的基名是**显式转发**（func 是宿主侧符号，驱动要
// CUfunction，公开 API 无法互转 → 见 stream_launch_dispatch_event.cc）→
// 翻译流之后经基名转发官方。
extern "C" cudaError_t cudaLaunchCooperativeKernel_ptsz(const void* func, dim3 gridDim, dim3 blockDim, void** args, size_t sharedMem, cudaStream_t stream) {
  return DispatchVariant("cudaLaunchCooperativeKernel_ptsz", &::cudaLaunchCooperativeKernel, func, gridDim, blockDim, args, sharedMem, TranslateDefaultStream(stream));
}

// 在流上排一个 host 函数。
extern "C" cudaError_t cudaLaunchHostFunc_ptsz(cudaStream_t stream, cudaHostFn_t fn, void* userData) {
  return DispatchVariant("cudaLaunchHostFunc_ptsz", &::cudaLaunchHostFunc, TranslateDefaultStream(stream), fn, userData);
}

// 给流加回调。
extern "C" cudaError_t cudaStreamAddCallback_ptsz(cudaStream_t stream, cudaStreamCallback_t callback, void* userData, unsigned int flags) {
  return DispatchVariant("cudaStreamAddCallback_ptsz", &::cudaStreamAddCallback, TranslateDefaultStream(stream), callback, userData, flags);
}

// 改变托管内存的流关联。
// ⚠ 实测例外（本批发现，已记录在 SA-0059.md）：官方**基名**对
//   stream==cudaStreamDefault(0) + flags==cudaMemAttachSingle(4) 返回 1
//   （而 stream==cudaStreamLegacy(0x1) 同组合返回 0）；官方 `_ptsz`(0) 返回 0
//   （0 被翻译成 per-thread，Single 关联在 per-thread 上合法）。
//   我们的翻译路径天然给出 0 → 与官方 `_ptsz` 同码 ✓。
extern "C" cudaError_t cudaStreamAttachMemAsync_ptsz(cudaStream_t stream, void* devPtr, size_t length, unsigned int flags) {
  return DispatchVariant("cudaStreamAttachMemAsync_ptsz", &::cudaStreamAttachMemAsync, TranslateDefaultStream(stream), devPtr, length, flags);
}

// 把 src 流的属性拷到 dst 流。
// ⚠ **两个** stream 参数都要翻译（落点判据实锤，SA-0059.md §四：
//   priority 属性经 `_ptsz`(s4, 0) 从 per-thread 拷进了 s4 → src 被翻译；
//   经 `_ptsz`(0, s) 拷进了 per-thread → dst 被翻译）。
extern "C" cudaError_t cudaStreamCopyAttributes_ptsz(cudaStream_t dstStream, cudaStream_t srcStream) {
  return DispatchVariant("cudaStreamCopyAttributes_ptsz", &::cudaStreamCopyAttributes, TranslateDefaultStream(dstStream), TranslateDefaultStream(srcStream));
}

// 读流的属性。
extern "C" cudaError_t cudaStreamGetAttribute_ptsz(cudaStream_t stream, cudaStreamAttrID attr, cudaStreamAttrValue* value) {
  return DispatchVariant("cudaStreamGetAttribute_ptsz", &::cudaStreamGetAttribute, TranslateDefaultStream(stream), attr, value);
}

// 读流所属的设备。
extern "C" cudaError_t cudaStreamGetDevice_ptsz(cudaStream_t hStream, int* device) {
  return DispatchVariant("cudaStreamGetDevice_ptsz", &::cudaStreamGetDevice, TranslateDefaultStream(hStream), device);
}

// 读流的 id。实测 `_ptsz`(0) 的 id == per-thread 的 id（14），
// 基名(0) 的 id == legacy 的 id（7）→ 翻译的确定性证据。
extern "C" cudaError_t cudaStreamGetId_ptsz(cudaStream_t hStream, unsigned long long* streamId) {
  return DispatchVariant("cudaStreamGetId_ptsz", &::cudaStreamGetId, TranslateDefaultStream(hStream), streamId);
}

// 读流的优先级。
extern "C" cudaError_t cudaStreamGetPriority_ptsz(cudaStream_t hStream, int* priority) {
  return DispatchVariant("cudaStreamGetPriority_ptsz", &::cudaStreamGetPriority, TranslateDefaultStream(hStream), priority);
}

// 设置流的属性。
extern "C" cudaError_t cudaStreamSetAttribute_ptsz(cudaStream_t stream, cudaStreamAttrID attr, const cudaStreamAttrValue* param) {
  return DispatchVariant("cudaStreamSetAttribute_ptsz", &::cudaStreamSetAttribute, TranslateDefaultStream(stream), attr, param);
}

// 让流等一个事件。
extern "C" cudaError_t cudaStreamWaitEvent_ptsz(cudaStream_t stream, cudaEvent_t event, unsigned int flags) {
  return DispatchVariant("cudaStreamWaitEvent_ptsz", &::cudaStreamWaitEvent, TranslateDefaultStream(stream), event, flags);
}

// 发外部信号量（异步）。
extern "C" cudaError_t cudaSignalExternalSemaphoresAsync_ptsz(const cudaExternalSemaphore_t* extSemArray, const struct cudaExternalSemaphoreSignalParams* paramsArray, unsigned int numExtSems, cudaStream_t stream) {
  return DispatchVariant("cudaSignalExternalSemaphoresAsync_ptsz", &::cudaSignalExternalSemaphoresAsync, extSemArray, paramsArray, numExtSems, TranslateDefaultStream(stream));
}

// 等外部信号量（异步）。
extern "C" cudaError_t cudaWaitExternalSemaphoresAsync_ptsz(const cudaExternalSemaphore_t* extSemArray, const struct cudaExternalSemaphoreWaitParams* paramsArray, unsigned int numExtSems, cudaStream_t stream) {
  return DispatchVariant("cudaWaitExternalSemaphoresAsync_ptsz", &::cudaWaitExternalSemaphoresAsync, extSemArray, paramsArray, numExtSems, TranslateDefaultStream(stream));
}

// ══════════════════════════════════════════════════════════════════════════
//  `_ptds` 这一族（5 个，**没有** stream 参数的同步函数）：**转发**
//
//  官方 CUDA 13.0 没有公开的「per-device 默认流」句柄 → 复现不了它的排队
//  语义（SA-0034 §【3】实测：与调用线程自己的 per-thread 默认流排序，但在
//  可分页主机内存路径上与任何公开写法都不同）→ 转发官方的同名变体，
//  保证返回值 / 数据 / 排队语义逐位一致。**不要自研**（SA-0034 已决）。
// ══════════════════════════════════════════════════════════════════════════

// 同步拷贝（主机 → cudaArray）。
// ⚠ 官方把 cudaMem*Array* 这一族基名标成 deprecated（建议用 Async 版）——
//   但官方**仍然导出**它们的 `_ptds` 变体，我们也要实现 → 局部关掉告警
//   （不是误用，是刻意实现它）。
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
extern "C" cudaError_t cudaMemcpyToArray_ptds(cudaArray_t dst, size_t wOffset, size_t hOffset, const void* src, size_t count, enum cudaMemcpyKind kind) {
  return OPENCUDA_FORWARD_CUDA(cudaMemcpyToArray_ptds, dst, wOffset, hOffset, src, count, kind);
}

// 同步拷贝（cudaArray → 主机）。
extern "C" cudaError_t cudaMemcpyFromArray_ptds(void* dst, cudaArray_const_t src, size_t wOffset, size_t hOffset, size_t count, enum cudaMemcpyKind kind) {
  return OPENCUDA_FORWARD_CUDA(cudaMemcpyFromArray_ptds, dst, src, wOffset, hOffset, count, kind);
}

// 同步拷贝（cudaArray → cudaArray）。
extern "C" cudaError_t cudaMemcpyArrayToArray_ptds(cudaArray_t dst, size_t wOffsetDst, size_t hOffsetDst, cudaArray_const_t src, size_t wOffsetSrc, size_t hOffsetSrc, size_t count, enum cudaMemcpyKind kind) {
  return OPENCUDA_FORWARD_CUDA(cudaMemcpyArrayToArray_ptds, dst, wOffsetDst, hOffsetDst, src, wOffsetSrc, hOffsetSrc, count, kind);
}
#pragma GCC diagnostic pop

// 同步 2D 填充。
extern "C" cudaError_t cudaMemset2D_ptds(void* devPtr, size_t pitch, int value, size_t width, size_t height) {
  return OPENCUDA_FORWARD_CUDA(cudaMemset2D_ptds, devPtr, pitch, value, width, height);
}

// 同步 3D 填充。
extern "C" cudaError_t cudaMemset3D_ptds(struct cudaPitchedPtr pitchedDevPtr, int value, struct cudaExtent extent) {
  return OPENCUDA_FORWARD_CUDA(cudaMemset3D_ptds, pitchedDevPtr, value, extent);
}

// ══════════════════════════════════════════════════════════════════════════
//  零散（7 个）：5 个驱动直通 + 2 个显式转发（判定依据见文件头 §【3】）
// ══════════════════════════════════════════════════════════════════════════

// 取驱动能支持的最新 CUDA 版本。
//
// 官方声明（cuda_runtime_api.h:9312）：出参 NULL → 1（实测）。
// 实测：官方 == 驱动 cuDriverGetVersion（本机都是 13040）。
// ⚠ 文档说「没装驱动时返回 0」—— 该分支在本机无法实测（驱动必在，锁定
//   基线）；我们按项目惯例在驱动初始化失败时返回 3，不伪造 0。
extern "C" cudaError_t cudaDriverGetVersion(int* driverVersion) {
  OPENCUDA_RECORD_LOCAL(cudaDriverGetVersion);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (driverVersion == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  const DriverMiscApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  int version = 0;
  const CUresult result = api.driver_get_version(&version);
  if (result != CUDA_SUCCESS) {
    return ToCudaError(result);
  }
  *driverVersion = version;
  return cudaSuccess;
}

// 取设备的空闲 / 总显存。
//
// 官方声明（cuda_runtime_api.h:5752）。
// ⚠ **官方不校验 NULL 出参**（实测：(NULL,NULL)/(NULL,&t)/(&f,NULL) 都返回 0，
//   只写非 NULL 的那个）→ 我们同形：局部变量接驱动结果，按位写非 NULL 出参。
//   绝不把 NULL 直接喂驱动（驱动对 NULL 的行为未测，可能崩）。
// 实测：官方与 cuMemGetInfo_v2 逐位相同（FREE=7396655104 / TOTAL=8585216000）。
extern "C" cudaError_t cudaMemGetInfo(size_t* free, size_t* total) {
  OPENCUDA_RECORD_LOCAL(cudaMemGetInfo);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverMiscApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  size_t free_value = 0;
  size_t total_value = 0;
  const CUresult result = api.mem_get_info(&free_value, &total_value);
  if (result != CUDA_SUCCESS) {
    return ToCudaError(result);
  }
  if (free != nullptr) {
    *free = free_value;
  }
  if (total != nullptr) {
    *total = total_value;
  }
  return cudaSuccess;
}

// 把 L2 的持久化行全部复位成普通状态。
//
// 官方声明（cuda_runtime_api.h:2091，无参）。
// 实测：有 context 时官方 == 驱动 == 0；无 context 时两侧都是 201
// （CUDA_ERROR_INVALID_CONTEXT == cudaErrorDeviceUninitialized，数值对齐）。
// 我们的入口先 EnsureDriverInitialized()（必有 context）→ 与官方在已初始化
// 进程里的行为同码。
extern "C" cudaError_t cudaCtxResetPersistingL2Cache(void) {
  OPENCUDA_RECORD_LOCAL(cudaCtxResetPersistingL2Cache);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverMiscApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.ctx_reset_persisting_l2());
}

// 按 pitch 分配设备内存。
//
// 官方声明（cuda_runtime_api.h:4661）。
// 校验顺序（实测，SA-0059.md §五）：
//   ① devPtr / pitch 任一 NULL → 1（**不写**任何出参）；
//   ② width == 0 或 height == 0 → **0 且写** *devPtr=NULL / *pitch=0
//      （垃圾预填被官方覆写 → 官方确实写了）；
//   ③ cuMemAllocPitch_v2(width, height, es=4)；驱动出错（溢出 → 1 /
//      巨量 → 2）时官方**仍写出参**（写驱动的错误时输出）→ 我们无条件写。
// pitch 同值实测：10 种形状官方 == 驱动 es=4（见 kPitchElementSizeBytes）。
extern "C" cudaError_t cudaMallocPitch(void** devPtr, size_t* pitch, size_t width, size_t height) {
  OPENCUDA_RECORD_LOCAL(cudaMallocPitch);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (devPtr == nullptr || pitch == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (width == 0 || height == 0) {
    // 官方实测：零 extent → 0 + 写出参 NULL / 0。
    *devPtr = nullptr;
    *pitch = 0;
    return cudaSuccess;
  }
  const DriverMiscApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  CUdeviceptr device_ptr = 0;
  size_t pitch_value = 0;
  const CUresult result = api.mem_alloc_pitch(&device_ptr, &pitch_value, width,
                                              height, kPitchElementSizeBytes);
  // 官方在驱动出错时也写出参 → 无条件写（错误时写的是驱动的错误时输出）。
  *devPtr = reinterpret_cast<void*>(device_ptr);
  *pitch = pitch_value;
  return ToCudaError(result);
}

// 分配 1D / 2D / 3D 的 pitch 内存对象。
//
// 官方声明（cuda_runtime_api.h:5113）。
// 语义（实测，SA-0059.md §五）：
//   ① pitchedDevPtr == NULL → 1（**先于**零 extent 短路：(NULL,{0,0,0}) → 1）；
//   ② 短路条件 = width == 0 或 height*depth == 0（乘法**自然回绕**：
//      (2, 2^62, 4) 的 h*d 回绕成 0 → 官方短路返回 0）→ 0 且**四个字段全写**：
//      ptr=NULL / pitch=0 / xsize=width / ysize=height；
//   ③ 正常路径 = cuMemAllocPitch_v2(width, height*depth, es=4)（分配量
//      ≥ width*height*depth，满足官方文档「at least」）；成功时写
//      ptr/pitch/xsize/ysize；驱动出错时官方只写 ptr/pitch（驱动的错误时
//      输出）、**不写** xsize/ysize → 我们同形。
extern "C" cudaError_t cudaMalloc3D(cudaPitchedPtr* pitchedDevPtr, cudaExtent extent) {
  OPENCUDA_RECORD_LOCAL(cudaMalloc3D);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (pitchedDevPtr == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // height*depth 自然回绕（与官方的短路行为一致，实测 (2,2^62,4) → 0）。
  const size_t rows = extent.height * extent.depth;
  if (extent.width == 0 || rows == 0) {
    pitchedDevPtr->ptr = nullptr;
    pitchedDevPtr->pitch = 0;
    pitchedDevPtr->xsize = extent.width;
    pitchedDevPtr->ysize = extent.height;
    return cudaSuccess;
  }
  const DriverMiscApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  CUdeviceptr device_ptr = 0;
  size_t pitch_value = 0;
  const CUresult result = api.mem_alloc_pitch(&device_ptr, &pitch_value,
                                              extent.width, rows,
                                              kPitchElementSizeBytes);
  pitchedDevPtr->ptr = reinterpret_cast<void*>(device_ptr);
  pitchedDevPtr->pitch = pitch_value;
  const cudaError_t mapped = ToCudaError(result);
  if (mapped == cudaSuccess) {
    pitchedDevPtr->xsize = extent.width;
    pitchedDevPtr->ysize = extent.height;
  }
  return mapped;
}

// 设置「设备候选列表」。
//
// 官方声明（cuda_runtime_api.h:1712）。**显式转发**，不自研（判定依据见
// 文件头 §【3】）：它写的是 runtime 内部的设备候选表，驱动侧没有对应物；
// 我们的设备枚举路径不消费这张表，本地自研复现不了「设备选择顺序」的效果。
// 实测代码表（转发后逐位一致）：(NULL,0)→0 · (arr,0)→0 · (NULL,len≠0)→1 ·
// len<0→1 · len>设备数→1（**优先于**设备号判定）· 设备号非法→101 · 合法→0。
extern "C" cudaError_t cudaSetValidDevices(int* deviceArr, int len) {
  return OPENCUDA_FORWARD_CUDA(cudaSetValidDevices, deviceArr, len);
}

// 按入口函数地址取 kernel。
//
// 官方声明（cuda_runtime_api.h:13781）。**显式转发**，不能自研（判定与
// cudaMemcpyToSymbol 同因，SA-0043 §三）：entryFuncAddr 是宿主侧设备入口
// 函数桩的地址，桩 → kernel 的映射表由 runtime 内部 fat-binary 注册机制
// 建立；公开 API 没有「地址 → kernel」的反查。
// 实测：(NULL,NULL) → 1；未注册地址（NULL / 0x1234 / 栈地址）→ 98
// （InvalidDeviceFunction，**不段错误**，出参不写）；已注册桩只有官方能
// 解析 → 转发对两类输入都逐位一致。
extern "C" cudaError_t cudaGetKernel(cudaKernel_t* kernelPtr, const void* entryFuncAddr) {
  return OPENCUDA_FORWARD_CUDA(cudaGetKernel, kernelPtr, entryFuncAddr);
}
