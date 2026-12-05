// OpenCuda · libcudart · memory · 「异步 `_ptsz` 收口 + 设备全局符号拷贝 + peer 拷贝」
//
// 任务：T-m7-async-ptsz-peer-closure · SA-0043（SA-0050 续派）· 阶段 2 批次 E2d
//
// ════════════════════════════════════════════════════════════════════════════
// 一、这个文件负责什么（13 个去重符号；任务书按 15 条计，两个 `_ptsz` 同属 A/B）
// ════════════════════════════════════════════════════════════════════════════
//
// A 组 · 9 个 `_ptsz` 变体（基名早已是 `T`，本批把变体从 `W` 变 `T`）：
//   cudaMallocAsync_ptsz        cudaFreeAsync_ptsz
//   cudaMallocFromPoolAsync_ptsz
//   cudaMemset2DAsync_ptsz      cudaMemset3DAsync_ptsz
//   cudaMemcpyToArrayAsync_ptsz cudaMemcpyFromArrayAsync_ptsz
//   cudaMemcpyToSymbolAsync_ptsz cudaMemcpyFromSymbolAsync_ptsz
//   实现 = **翻译默认流 → 调我们自己的基名**（SA-0034 已实测的规则：
//   stream == cudaStreamDefault(0) → cudaStreamPerThread(0x2)，其余原样透传；
//   翻译函数直接复用 SA-0034 的 TranslateDefaultStream，不复制实现）。
//
// B 组 · 设备全局符号拷贝的两个**基名**（显式转发 + 记录原因，见 §四）：
//   cudaMemcpyToSymbolAsync   cudaMemcpyFromSymbolAsync
//   它们的 `_ptsz` 变体在 A 组（翻译默认流 → 调这两个基名）。
//
// C 组 · peer 拷贝（驱动 API 直通）：
//   cudaMemcpyPeer   cudaMemcpyPeerAsync
//
// ── 为什么这批叫「收口」 ─────────────────────────────────────────────────────
//
// 基名是我们自己实现的强符号，但变体还挂着自动生成的弱桩 → 应用只要编译时定义
// `CUDA_API_PER_THREAD_DEFAULT_STREAM`（PyTorch 这类框架就会），拿到的就是弱桩
// → **我们的实现被静默绕过**，差分还全绿（走的是官方）。本批把这些洞堵上。
//
// ════════════════════════════════════════════════════════════════════════════
// 二、A 组的实测依据（2026-12-05 · CUDA 13.0 · RTX 4070 Laptop sm_89 · 独立进程）
// ════════════════════════════════════════════════════════════════════════════
//
// 官方 `_ptsz`(stream=0) 与官方基名(stream=0) 在**全部错误路径上返回码逐项相同**
// （探针实测，详见 docs/reports/surface/SA-0043.md）：
//   cudaMallocAsync        NULL 出参 → 1/1 · size=0 → 0/0（出参写 NULL）
//                          SIZE_MAX → 2/2 · NULL+0 → 1/1（出参先于 size 校验）
//   cudaFreeAsync          NULL → 0/0 · 主机指针 → 1/1
//   cudaMallocFromPoolAsync NULL 出参 / NULL 池 → 1/1 · 正常 → 0/0
//   cudaMemset2DAsync      NULL devPtr → 1/1
//   cudaMemset3DAsync      ysize=0/height=0 → 0/0（零 extent 短路）
//   cudaMemcpyToArrayAsync NULL array → 400/400（cudaErrorInvalidResourceHandle）
//   cudaMemcpyFromArrayAsync NULL array → 400/400
//   cudaMemcpyToSymbolAsync   symbol=NULL/0x1234/offset=SIZE_MAX/kind=99 → 13/13
//                            （cudaErrorInvalidSymbol）· count=0 → 0/0
//   cudaMemcpyFromSymbolAsync 同上
// → 没有任何一个 A 组符号出现 `cudaMemcpy3DBatchAsync_ptsz` 那类
//   「`_ptsz` 拒绝默认流」的例外 → **翻译 0 是安全的**（对全部 9 个）。
//
// 排队判据（legacy 流上有 170 ms 自旋内核时）：
//   cudaMallocAsync / cudaFreeAsync / cudaMallocFromPoolAsync：
//     基名(stream=0) 被拖住（13.9 / 25.7 / 25.1 ms），`_ptsz`(stream=0) 不被拖住
//     （0.6 ms 量级）→ **判据成立**（mempool 的分配/释放会等 legacy 上的活；
//     绝对值低于 SA-0034 的 50 ms 门槛是因为池操作只等部分排序，相对差 20~40 倍）。
//   cudaMemset2DAsync / cudaMemset3DAsync / cudaMemcpyToArrayAsync /
//   cudaMemcpyFromArrayAsync：调用本身是**入队**，两侧耗时都接近 0（不阻塞）；
//     但「落点」可确定性区分：基名(0) 的操作排在 legacy 上，`_ptsz`(0) 的操作
//     排在 per-thread 上（自旋门控 + cudaStreamQuery 实测，见 SA-0043.md）。
//     ⚠ 可分页主机内存的 array 拷贝官方会**先做一次流同步**（SA-0034 §【3】
//     同一现象）→ 两侧都阻塞、耗时相同 —— 这是官方行为，翻译路径原样继承。
//   cudaMemcpyToSymbolAsync_ptsz / cudaMemcpyFromSymbolAsync_ptsz：
//     纯 g++ 测试环境造不出合法的 device-global 符号（见 §四）→ 排队判据
//     退化为「错误码一致 + 计数钩子证明走本地路径」，如实记录。
//
// ════════════════════════════════════════════════════════════════════════════
// 三、C 组的实测依据（peer 拷贝；官方与驱动逐项对照过）
// ════════════════════════════════════════════════════════════════════════════
//
// 官方 cudaMemcpyPeer / cudaMemcpyPeerAsync 的校验顺序（实测）：
//   ① count == 0 → **0**（**先于**设备校验；不写任何字节）
//   ② 设备号非法（1 / -1 / 99，任一侧或两侧）→ **101**（cudaErrorInvalidDevice）
//   ③ 主机指针当 src 或 dst → **1**；NULL src / NULL dst → **1**；
//      count = SIZE_MAX → **1**
//   ④ 正常（同设备 0/0，设备指针）→ **0** + 数据逐字节一致
//      （复验 SA-0032 的记录：「1D 的 cudaMemcpyPeer 在同设备时返回 0」）
//
// 驱动 cuMemcpyPeer / cuMemcpyPeerAsync 对 ②③④ 的返回码与官方**逐项相同**
// （101 / 1 / 0；count=0 时驱动也返回 0 且不写）→ **直通即可**，
// 不需要像 3D peer（SA-0032）那样自己补「指针内存类型」检查。
//
// 设备号 → context：驱动要的是 `CUcontext` 不是设备编号 →
//   cuDevicePrimaryCtxRetain（SA-0037 的做法；顺带校验设备号，非法回 101）。
//   引用**缓存且不释放**（与 SA-0037 同一理由）。
//
// 流：基名默认流 = legacy → stream == 0 映射成 CU_STREAM_LEGACY
//   （实测驱动对 NULL(0) 与 LEGACY(0x1) 行为完全一致：都返回 0 且数据正确；
//    显式传 per-thread(0x2) 也正常 → 原样透传）。
//   ⚠ **已销毁的流**：官方 cudaMemcpyPeerAsync 与驱动 cuMemcpyPeerAsync
//     都**段错误**（实测 exit=139，两侧一致）→ 按 §9.2.1 第 3 条，
//     这条路径**不进单测/差分**，我们保持直通（行为自然一致）。
//
// ════════════════════════════════════════════════════════════════════════════
// 四、B 组为什么**只能显式转发**（判定过程；PM 会抄进 full_surface.csv 的 notes）
// ════════════════════════════════════════════════════════════════════════════
//
// cudaMemcpyToSymbolAsync 的 `symbol` 参数是**主机侧的 device-global 变量桩地址**
// （由 nvcc 生成的 host stub 给出）。要完成拷贝，必须把「桩地址 → 设备地址」
// 翻译出来，而这张映射表由 runtime **内部**的 fat-binary 注册机制建立：
//   `__cudaRegisterFatBinary` / `__cudaRegisterFatBinaryEnd` / `__cudaRegisterVar`
// （声明在内部头 crt/host_runtime.h，由程序启动时的 host stub 调用）。
//
// 自研的三条路都走不通（逐条判定）：
//   ① **复刻注册表**：等于复刻 runtime 内部记账 → 注册时机 / 句柄归属 /
//      多模块共存任何一处对不上都是「静默改变行为」→ 比转发更糟
//      （AGENTS.md §3.4 第 5 条 / docs/reports/stage2-batches.md §5 已把这两个
//      接口定为「永久只转发」）。
//   ② **驱动侧反查**：cuModuleGetGlobal 需要「模块句柄 + 符号名」，而 runtime
//      只给我们一个**地址** —— 公开 API 里**没有**「地址 → 名字」的反查；
//      模块句柄又是 runtime 内部的 fat-binary 句柄，不公开。
//   ③ **cudaGetSymbolAddress**：它自己也要先有注册表（同样走 ① 的路）。
//
// → 结论：**不能自研**。两个基名显式转发官方（OPENCUDA_FORWARD_CUDA →
//   改名副本），行为与官方逐位一致（含全部错误码：实测 13 / 1 / 0，见 §二）。
//   无 Async 的基名 cudaMemcpyToSymbol / cudaMemcpyFromSymbol 早就是显式转发
//   （memory_copy.cc，SA-0009/0032）→ Async 变体同一依赖、同一待遇。
//
// ⚠ 但 `_ptsz` 变体**由我们实现**（A 组）：翻译默认流 → 调**我们的**基名
//   （基名内部转发官方）→ `_ptsz` 走我们的代码路径（计数钩子可观测），
//   符号解析仍交给官方。实测官方 `_ptsz`(stream=0) 与基名(stream=0) 返回码
//   逐项相同（§二）→ 翻译路径不与官方分道扬镳。
//
// ════════════════════════════════════════════════════════════════════════════
// 五、实现约束（与全项目同一套）
// ════════════════════════════════════════════════════════════════════════════
//
// * 驱动 API 全部 dlsym（dlopen("libcuda.so.1")，库名不是绝对路径）→
//   构建期绝不链接 libcuda.so.1（ADR-002：产物不得 NEEDED 它）。
// * 每个公开入口先调 ::opencuda::common::EnsureDriverInitialized()
//   （SA-0039 立的规矩，修 ISSUE-0001）。
// * 签名**写在一行**（tools/forward/gen_forwarders.py 靠行扫描识别强定义；
//   多行 / 注释里的完整形态都会让弱桩误生成或不生成）。
// * 错误码原样透传（§5.3）：转发路径不映射；驱动直通路径用与官方同值的
//   CUresult → cudaError_t 映射（下面 static_assert 钉死关键同值项）。
// * 计数口径：9 个 `_ptsz` 走「翻译 → 调基名」本地路径时 +1；
//   2 个 peer 走「驱动直通」本地路径时 +1；B 组两个基名（纯转发）**不计**
//   （转发层自动打 forwarded=true 的计数，混进来会让「本地路径」判据失真）。

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <dlfcn.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/driver_init.h"
#include "common/last_error.h"
#include "libcudart/memory/async_ptsz_peer.h"
#include "libcudart/runtime/runtime_default_stream_variants.h"
#include "opencuda/opencuda_forward_template.h"

// 默认流的翻译规则在 SA-0034 里（实测结论）；这里直接复用，不复制实现。
using opencuda::cudart::TranslateDefaultStream;

namespace {

// ── 观测钩子的计数 ──────────────────────────────────────────────────────────
std::atomic<uint64_t>& LocalCallCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

// `_ptsz` 的公共分派：打点（本地路径）→ 调我们的基名。
// 与 SA-0034 的 DispatchVariant 同一手法（基名经 PLT 绑定到**产物内的强定义**：
// 单元测试以 RTLD_LOCAL dlopen 产物 → 产物的局部作用域里有它自己的强符号）。
template <typename Fn, typename... Args>
cudaError_t DispatchPtsz(const char* symbol, Fn base, Args&&... args) {
  opencuda::forward::RecordCall("libcudart", symbol, /*forwarded=*/false);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);
  return base(std::forward<Args>(args)...);
}

// ── 驱动 API（peer 拷贝；全部 dlsym，构建期不链接）─────────────────────────
//
// ⚠ cuda.h 里 cuMemcpyPeer / cuMemcpyPeerAsync 会被 __CUDA_API_PTDS/PTSZ 改名
//   （per-thread default stream 编译开关）。我们**自己写类型 + 字符串 dlsym**，
//   完全不受那些宏影响（与 mempool.cc 同一做法）。
using DrvMemcpyPeerFn = CUresult (*)(CUdeviceptr, CUcontext, CUdeviceptr, CUcontext, size_t);
using DrvMemcpyPeerAsyncFn = CUresult (*)(CUdeviceptr, CUcontext, CUdeviceptr, CUcontext, size_t,
                                          CUstream);
using DrvPrimaryCtxRetainFn = CUresult (*)(CUcontext*, CUdevice);

struct DriverPeerApi {
  DrvMemcpyPeerFn memcpy_peer = nullptr;
  DrvMemcpyPeerAsyncFn memcpy_peer_async = nullptr;
  DrvPrimaryCtxRetainFn device_primary_ctx_retain = nullptr;
  bool ok = false;
};

const DriverPeerApi& GetDriverPeerApi() {
  static const DriverPeerApi api = []() {
    DriverPeerApi a;
    void* handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
      return a;
    }
    a.memcpy_peer = reinterpret_cast<DrvMemcpyPeerFn>(dlsym(handle, "cuMemcpyPeer"));
    a.memcpy_peer_async =
        reinterpret_cast<DrvMemcpyPeerAsyncFn>(dlsym(handle, "cuMemcpyPeerAsync"));
    a.device_primary_ctx_retain =
        reinterpret_cast<DrvPrimaryCtxRetainFn>(dlsym(handle, "cuDevicePrimaryCtxRetain"));
    a.ok = a.memcpy_peer != nullptr && a.memcpy_peer_async != nullptr &&
           a.device_primary_ctx_retain != nullptr;
    return a;
  }();
  return api;
}

// ── 设备的主 context（**带缓存**，引用故意不释放；SA-0037 的做法）──────────
//
// 驱动要的是 CUcontext，runtime 给的是设备编号 → cuDevicePrimaryCtxRetain
// 换算（**顺带校验设备号**：非法设备驱动回 CUDA_ERROR_INVALID_DEVICE=101，
// 与官方 runtime 的 101 同值 —— 实测 device 1 / -1 / 99 全部如此）。
// 缓存 + 不释放的理由与 SA-0037 相同：peer 路径上 retain 过的 context
// 必须一直存活，且反复调用不应让引用计数无限增长。
CUcontext RetainPrimaryContext(int device, CUresult* out_result) {
  static std::mutex mutex;
  static std::vector<std::pair<int, CUcontext>> cache;

  const DriverPeerApi& api = GetDriverPeerApi();
  if (!api.ok) {
    if (out_result != nullptr) {
      *out_result = CUDA_ERROR_NOT_INITIALIZED;
    }
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(mutex);
  for (const auto& entry : cache) {
    if (entry.first == device) {
      return entry.second;
    }
  }
  CUcontext ctx = nullptr;
  const CUresult rc = api.device_primary_ctx_retain(&ctx, device);
  if (rc != CUDA_SUCCESS) {
    if (out_result != nullptr) {
      *out_result = rc;
    }
    return nullptr;
  }
  cache.emplace_back(device, ctx);
  return ctx;
}

// runtime 的流句柄 → 驱动的流句柄（与 mempool.cc 的 TranslateStream 同一约定）。
//
// ⚠ 基名（无 `_ptsz` 后缀）的默认流 = **legacy**（SA-0031 实测）→
//   stream == 0 映射成 CU_STREAM_LEGACY。实测驱动对 NULL(0) 与 LEGACY(0x1)
//   的 peer 行为完全一致（都返回 0 且数据正确）→ 统一用 LEGACY
//   （避免同一进程里出现两种默认流语义）。
CUstream TranslatePeerStream(cudaStream_t stream) {
  if (stream == nullptr) {
    return CU_STREAM_LEGACY;
  }
  if (stream == reinterpret_cast<cudaStream_t>(CU_STREAM_LEGACY)) {
    return CU_STREAM_LEGACY;
  }
  if (stream == reinterpret_cast<cudaStream_t>(CU_STREAM_PER_THREAD)) {
    return CU_STREAM_PER_THREAD;
  }
  return reinterpret_cast<CUstream>(stream);
}

// ── CUresult → cudaError_t（关键同值项用 static_assert 钉死）───────────────
static_assert(static_cast<int>(CUDA_ERROR_INVALID_VALUE) == static_cast<int>(cudaErrorInvalidValue),
              "CUDA_ERROR_INVALID_VALUE 必须与 cudaErrorInvalidValue 同值");
static_assert(static_cast<int>(CUDA_ERROR_OUT_OF_MEMORY) ==
                  static_cast<int>(cudaErrorMemoryAllocation),
              "CUDA_ERROR_OUT_OF_MEMORY 必须与 cudaErrorMemoryAllocation 同值");
static_assert(static_cast<int>(CUDA_ERROR_NOT_INITIALIZED) ==
                  static_cast<int>(cudaErrorInitializationError),
              "CUDA_ERROR_NOT_INITIALIZED 必须与 cudaErrorInitializationError 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_DEVICE) == static_cast<int>(cudaErrorInvalidDevice),
              "CUDA_ERROR_INVALID_DEVICE 必须与 cudaErrorInvalidDevice 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_HANDLE) ==
                  static_cast<int>(cudaErrorInvalidResourceHandle),
              "CUDA_ERROR_INVALID_HANDLE 必须与 cudaErrorInvalidResourceHandle 同值");

cudaError_t ToCudaError(CUresult result) {
  // [SA-0055/0054b] last-error 写点（S2：一切同步失败都写；S3：成功 no-op）。
  // 映射逻辑本身一字未动（IIFE 原样保留各 case 的 return）；映射结果
  // 统一过 SetThreadLastError 再返回。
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
      case CUDA_ERROR_INVALID_DEVICE:
        return cudaErrorInvalidDevice;
      case CUDA_ERROR_INVALID_HANDLE:
        return cudaErrorInvalidResourceHandle;
      default:
        // 其余的码：驱动的 CUresult 与 runtime 的 cudaError_t 数值逐个相同
        // （两套枚举刻意对齐；peer 路径实测出现过的 0 / 1 / 101 全部同值）。
        return static_cast<cudaError_t>(static_cast<int>(result));
    }
  }();
  ::opencuda::error::SetThreadLastError(oc_mapped_);
  return oc_mapped_;
}

}  // namespace

namespace opencuda {
namespace cudart {

uint64_t AsyncPtszPeerLocalCallCount() {
  return LocalCallCounter().load(std::memory_order_relaxed);
}

}  // namespace cudart
}  // namespace opencuda

// ── C 链接的观测钩子（版本脚本只导出 `cuda*` / `__cuda*` / `opencuda_*`）────
//
// 单元测试用它证明「`_ptsz` / peer 走的是我们的本地路径」而不是「转发给官方
// 的同名符号」—— 两条路径的返回值与数据完全一样，光看结果无法区分。
// ⚠ 这个名字不以 `cuda` / `__cuda` 开头 → gen_forwarders.py 不会把它当成
//   「已实现的 CUDA 符号」（与 mempool / ipc_p2p 的钩子同一套做法）。
extern "C" unsigned long long opencuda_cudart_async_ptsz_local_count(void) {
  return static_cast<unsigned long long>(LocalCallCounter().load(std::memory_order_relaxed));
}

// ════════════════════════════════════════════════════════════════════════════
// ABI 守卫：9 个 `_ptsz` 变体的类型必须与对应基名**完全一致**
// （官方只是改了名字，参数列表逐字相同；抄错一个字段 → 这里编译失败）。
// ════════════════════════════════════════════════════════════════════════════
static_assert(std::is_same<decltype(&::cudaMallocAsync_ptsz), decltype(&::cudaMallocAsync)>::value,
              "cudaMallocAsync_ptsz ABI");
static_assert(std::is_same<decltype(&::cudaFreeAsync_ptsz), decltype(&::cudaFreeAsync)>::value,
              "cudaFreeAsync_ptsz ABI");
static_assert(
    std::is_same<decltype(&::cudaMallocFromPoolAsync_ptsz), decltype(&::cudaMallocFromPoolAsync)>::value,
    "cudaMallocFromPoolAsync_ptsz ABI");
static_assert(
    std::is_same<decltype(&::cudaMemset2DAsync_ptsz), decltype(&::cudaMemset2DAsync)>::value,
    "cudaMemset2DAsync_ptsz ABI");
static_assert(
    std::is_same<decltype(&::cudaMemset3DAsync_ptsz), decltype(&::cudaMemset3DAsync)>::value,
    "cudaMemset3DAsync_ptsz ABI");
static_assert(
    std::is_same<decltype(&::cudaMemcpyToArrayAsync_ptsz), decltype(&::cudaMemcpyToArrayAsync)>::value,
    "cudaMemcpyToArrayAsync_ptsz ABI");
static_assert(
    std::is_same<decltype(&::cudaMemcpyFromArrayAsync_ptsz), decltype(&::cudaMemcpyFromArrayAsync)>::value,
    "cudaMemcpyFromArrayAsync_ptsz ABI");
static_assert(
    std::is_same<decltype(&::cudaMemcpyToSymbolAsync_ptsz), decltype(&::cudaMemcpyToSymbolAsync)>::value,
    "cudaMemcpyToSymbolAsync_ptsz ABI");
static_assert(
    std::is_same<decltype(&::cudaMemcpyFromSymbolAsync_ptsz), decltype(&::cudaMemcpyFromSymbolAsync)>::value,
    "cudaMemcpyFromSymbolAsync_ptsz ABI");

// ════════════════════════════════════════════════════════════════════════════
// A 组 · 9 个 `_ptsz`：**翻译默认流 → 调我们的基名**
//
// 规则（SA-0034 实测，本批在 9 个新符号上复验无例外，见 §二）：
//   stream == cudaStreamDefault(0) → cudaStreamPerThread(0x2)；
//   其余（尤其 cudaStreamLegacy(0x1)）原样透传。
// ════════════════════════════════════════════════════════════════════════════

// 异步分配（mempool 基名，SA-0038）。实测：size=0 短路（出参写 NULL）与
// 「出参 NULL 先于 size 校验」都在基名里 → 翻译流之后原样继承。
extern "C" cudaError_t cudaMallocAsync_ptsz(void** devPtr, size_t size, cudaStream_t hStream) {
  return DispatchPtsz("cudaMallocAsync_ptsz", &::cudaMallocAsync, devPtr, size,
                      TranslateDefaultStream(hStream));
}

// 异步入池释放（mempool 基名，SA-0038）。NULL 指针是合法 no-op（基名直通驱动）。
extern "C" cudaError_t cudaFreeAsync_ptsz(void* devPtr, cudaStream_t hStream) {
  return DispatchPtsz("cudaFreeAsync_ptsz", &::cudaFreeAsync, devPtr,
                      TranslateDefaultStream(hStream));
}

// 从指定池异步分配（mempool 基名，SA-0038）。
extern "C" cudaError_t cudaMallocFromPoolAsync_ptsz(void** ptr, size_t size, cudaMemPool_t memPool, cudaStream_t stream) {
  return DispatchPtsz("cudaMallocFromPoolAsync_ptsz", &::cudaMallocFromPoolAsync, ptr, size,
                      memPool, TranslateDefaultStream(stream));
}

// 2D 异步填充（runtime_memset_array 基名，SA-0040；驱动 cuMemsetD2D8Async 直通）。
extern "C" cudaError_t cudaMemset2DAsync_ptsz(void* devPtr, size_t pitch, int value, size_t width, size_t height, cudaStream_t stream) {
  return DispatchPtsz("cudaMemset2DAsync_ptsz", &::cudaMemset2DAsync, devPtr, pitch, value, width,
                      height, TranslateDefaultStream(stream));
}

// 3D 异步填充（runtime_memset_array 基名，SA-0040；逐层 2D memset 拼装）。
// 实测：零 extent（ysize=0 / height=0）→ 0（基名短路）→ 原样继承。
extern "C" cudaError_t cudaMemset3DAsync_ptsz(cudaPitchedPtr pitchedDevPtr, int value, cudaExtent extent, cudaStream_t stream) {
  return DispatchPtsz("cudaMemset3DAsync_ptsz", &::cudaMemset3DAsync, pitchedDevPtr, value, extent,
                      TranslateDefaultStream(stream));
}

// 异步拷进 cudaArray（runtime_memset_array 基名，SA-0040）。
// 实测：NULL array → 400（基名透传官方/驱动的同值码）。
extern "C" cudaError_t cudaMemcpyToArrayAsync_ptsz(cudaArray_t dst, size_t wOffset, size_t hOffset, const void* src, size_t count, enum cudaMemcpyKind kind, cudaStream_t stream) {
  return DispatchPtsz("cudaMemcpyToArrayAsync_ptsz", &::cudaMemcpyToArrayAsync, dst, wOffset,
                      hOffset, src, count, kind, TranslateDefaultStream(stream));
}

// 异步从 cudaArray 拷出（runtime_memset_array 基名，SA-0040）。
extern "C" cudaError_t cudaMemcpyFromArrayAsync_ptsz(void* dst, cudaArray_const_t src, size_t wOffset, size_t hOffset, size_t count, enum cudaMemcpyKind kind, cudaStream_t stream) {
  return DispatchPtsz("cudaMemcpyFromArrayAsync_ptsz", &::cudaMemcpyFromArrayAsync, dst, src,
                      wOffset, hOffset, count, kind, TranslateDefaultStream(stream));
}

// 异步拷到设备全局符号（B 组基名 → 显式转发官方；理由见 §四）。
// `_ptsz` 走我们的翻译路径（计数钩子可观测），符号解析交给官方。
extern "C" cudaError_t cudaMemcpyToSymbolAsync_ptsz(const void* symbol, const void* src, size_t count, size_t offset, enum cudaMemcpyKind kind, cudaStream_t stream) {
  return DispatchPtsz("cudaMemcpyToSymbolAsync_ptsz", &::cudaMemcpyToSymbolAsync, symbol, src,
                      count, offset, kind, TranslateDefaultStream(stream));
}

// 异步从设备全局符号拷出（同上）。
extern "C" cudaError_t cudaMemcpyFromSymbolAsync_ptsz(void* dst, const void* symbol, size_t count, size_t offset, enum cudaMemcpyKind kind, cudaStream_t stream) {
  return DispatchPtsz("cudaMemcpyFromSymbolAsync_ptsz", &::cudaMemcpyFromSymbolAsync, dst, symbol,
                      count, offset, kind, TranslateDefaultStream(stream));
}

// ════════════════════════════════════════════════════════════════════════════
// B 组 · 设备全局符号拷贝的两个基名：**显式转发**（理由见 §四，不许含糊）
//
// 「主机桩地址 → 设备地址」的映射表由 runtime 内部的 fat-binary 注册机制
// （__cudaRegisterVar / __cudaRegisterFatBinary，已定为「永久只转发」）建立；
// 公开 API 里没有「地址 → 符号名/模块」的反查 → 不能自研。
// 转发官方 → 返回值 / 数据 / 错误码（实测 13 / 1 / 0）逐位一致。
// ════════════════════════════════════════════════════════════════════════════

// 把主机数据异步拷到设备端全局符号。offset 是相对符号起点的字节偏移。
extern "C" cudaError_t cudaMemcpyToSymbolAsync(const void* symbol, const void* src, size_t count, size_t offset, enum cudaMemcpyKind kind, cudaStream_t stream) {
  return OPENCUDA_FORWARD_CUDA(cudaMemcpyToSymbolAsync, symbol, src, count, offset, kind, stream);
}

// 把设备端全局符号的数据异步拷回主机。
extern "C" cudaError_t cudaMemcpyFromSymbolAsync(void* dst, const void* symbol, size_t count, size_t offset, enum cudaMemcpyKind kind, cudaStream_t stream) {
  return OPENCUDA_FORWARD_CUDA(cudaMemcpyFromSymbolAsync, dst, symbol, count, offset, kind, stream);
}

// ════════════════════════════════════════════════════════════════════════════
// C 组 · peer 拷贝：**驱动 API 直通**（cuMemcpyPeer / cuMemcpyPeerAsync）
//
// 校验顺序（实测，见 §三）：count==0 短路（先于设备）→ 设备号（101）→
// 指针（驱动回 1）→ 正常（0）。count==0 的短路必须**自己挡**：
// 官方在设备校验**之前**就返回 0，若先 retain 设备会多出一个可观测差异
// （dst=99 + count=0 官方给 0，先校验设备会给 101）。
// ════════════════════════════════════════════════════════════════════════════

// 同步 peer 拷贝。dst/src 是**设备指针**，dstDevice/srcDevice 是它们所在的
// 设备编号（runtime 视角，与 cudaGetDevice 同一编号空间）。
extern "C" cudaError_t cudaMemcpyPeer(void* dst, int dstDevice, const void* src, int srcDevice, size_t count) {
  OPENCUDA_RECORD_LOCAL(cudaMemcpyPeer);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // ① count == 0 → 0（实测**先于**设备校验；不写任何字节）。
  if (count == 0) {
    return cudaSuccess;
  }
  const DriverPeerApi& api = GetDriverPeerApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // ② 设备号 → context（retain 顺带校验设备号；非法 → 101，与官方同值）。
  CUresult retain_rc = CUDA_SUCCESS;
  CUcontext dst_context = RetainPrimaryContext(dstDevice, &retain_rc);
  if (dst_context == nullptr) {
    return ToCudaError(retain_rc);
  }
  CUcontext src_context = RetainPrimaryContext(srcDevice, &retain_rc);
  if (src_context == nullptr) {
    return ToCudaError(retain_rc);
  }
  // ③④ 指针校验与拷贝都由驱动做（实测驱动对主机指针 / NULL / SIZE_MAX
  // 的返回码与官方逐项相同：1 / 1 / 1）。
  return ToCudaError(api.memcpy_peer(reinterpret_cast<CUdeviceptr>(dst), dst_context,
                                     reinterpret_cast<CUdeviceptr>(src), src_context, count));
}

// 异步 peer 拷贝。流语义与基名一致（默认流 = legacy → CU_STREAM_LEGACY）。
// ⚠ 已销毁的流：官方与驱动都段错误（实测一致）→ 保持直通，不进单测/差分。
extern "C" cudaError_t cudaMemcpyPeerAsync(void* dst, int dstDevice, const void* src, int srcDevice, size_t count, cudaStream_t stream) {
  OPENCUDA_RECORD_LOCAL(cudaMemcpyPeerAsync);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // ① count == 0 → 0（实测 PeerAsync 也先于设备校验；与同步版同一顺序）。
  if (count == 0) {
    return cudaSuccess;
  }
  const DriverPeerApi& api = GetDriverPeerApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  CUresult retain_rc = CUDA_SUCCESS;
  CUcontext dst_context = RetainPrimaryContext(dstDevice, &retain_rc);
  if (dst_context == nullptr) {
    return ToCudaError(retain_rc);
  }
  CUcontext src_context = RetainPrimaryContext(srcDevice, &retain_rc);
  if (src_context == nullptr) {
    return ToCudaError(retain_rc);
  }
  return ToCudaError(api.memcpy_peer_async(reinterpret_cast<CUdeviceptr>(dst), dst_context,
                                           reinterpret_cast<CUdeviceptr>(src), src_context, count,
                                           TranslatePeerStream(stream)));
}
