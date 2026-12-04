// OpenCuda · libcudart · runtime · 「默认流变体」这一族（26 个 `_ptsz` / `_ptds`）
//
// 任务：T-m7-runtime-default-stream-variants · SA-0034
//
// ── 这一族在做什么 ───────────────────────────────────────────────────────────
//
// CUDA 13.0 的 runtime 为每个「可能隐式用默认流」的函数导出了两个额外变体。
// 官方头文件（cuda_runtime_api.h:158-236）在 `CUDA_API_PER_THREAD_DEFAULT_STREAM`
// 打开时把它们展开出来 —— 本项目**不定义**那个宏（纯 g++ 编译，AGENTS.md §8.2），
// 所以这些变体在官方头文件里**没有声明**，需要本文件自己补（见 .h 的说明）。
//
// 无后缀的 runtime 函数用的是 **legacy** 默认流（SA-0031 实测）。
// 变体改的是「默认流」的含义：
//
//   `_ptsz`（带 stream 参数）→ 调用方传 cudaStreamDefault(0) 时，
//                             解释成 **per-thread 默认流**（cudaStreamPerThread = 0x2）
//   `_ptds`（无 stream 参数）→ 内部用的默认流改成 **per-device 默认流**
//
// ── 本批的结论（**实测**，不是按文档措辞推断）────────────────────────────────
//
// 【1】`_ptsz` 的语义 = 「把 stream == 0 换成 cudaStreamPerThread，其余原样透传」。
//      四个独立场景全部吻合（详见 docs/runtime-surface.md §C1）：
//        legacy 流上有活 → 同步：基名被阻塞 170 ms，`_ptsz` **不被阻塞**（0.01 ms）
//        阻塞流上有活   → 同步：基名被阻塞 170 ms，`_ptsz` **不被阻塞**（0.01 ms）
//        per-thread 有活 → 同步：两者都等（170 ms）
//        查询 legacy 是否有活：基名 600(NotReady)，`_ptsz` 0(Success)
//      且 `_ptsz`(stream=cudaStreamLegacy) 仍被阻塞流拖住 → **legacy 原样透传**。
//
// 【2】**CUDA 13.0 没有「per-device 默认流」的公开句柄**：
//      整个 toolkit 的头文件树里只有 cudaStreamDefault / cudaStreamLegacy /
//      cudaStreamPerThread（驱动侧只有 CU_STREAM_DEFAULT / LEGACY / PER_THREAD），
//      **没有** cudaStreamPerDevice（实测 grep 整个 include 树，0 命中）。
//      任务书 §二 问「驱动常量是哪个？—— 要测，别猜」→ 答案是：**不存在**。
//
// 【3】`_ptds` 的排队语义实测为「与**调用线程自己的 per-thread 默认流**排序」：
//        等 legacy 上的活（170 ms）· 等阻塞流上的活？**不等**（0.05 ms）
//        等本线程 per-thread 上的活（170 ms）· 等**别的线程**的 per-thread？**不等**
//        （多线程实测：基名等 219 ms，`_ptds` 只等 0.09 ms）
//      但**用公开 API 复现不了**：唯一能表达它的写法是
//      「在 cudaStreamPerThread 上下发 + 等它」，而实测官方与这种写法在
//      **可分页主机内存**这一条路径上**不同**：
//        官方 cudaMemcpy_ptds（可分页内存）在 legacy 有活时 → 0.03 ms（不等）
//        公开的 cudaMemcpyAsync(可分页内存, …, cudaStreamPerThread) → 170 ms（要等）
//      （CUDA 对「可分页内存的异步拷贝」会先做一次流同步。）
//      → 自研会引入**可观测的排队语义差异** → 这一族**转发**官方 `_ptds` 符号，
//        保证「返回值 / 数据 / 排队语义」与官方**逐位一致**。
//
// 【4】`cudaMemcpy3DBatchAsync_ptsz` 是**例外**：官方对这个 API 的 `_ptsz` 变体
//      **仍然拒绝默认流**（实测 stream=0 → 返回 1，与基名一致；
//      而基名接受 cudaStreamPerThread）→ 若按规则把 0 翻译成 per-thread，
//      就会与官方**分道扬镳** → 这个符号**转发**官方的 `_ptsz`。
//
// ── 实现方式 ─────────────────────────────────────────────────────────────────
//
//   `_ptsz` → 翻译默认流 → 调**我们自己的基名实现**（基名再转发给官方）。
//             这就是「变体 = 基名 + 换掉默认流的含义」这句话的字面实现。
//   `_ptds` / `cudaMemcpy3DBatchAsync_ptsz` → 转发官方的同名变体符号
//             （`opencuda::forward::ForwardCallInLibrary`，不自递归）。
//
// ⚠ **签名必须写在一行里**：tools/forward/gen_forwarders.py 的
//   `discover_implemented()` 靠行扫描识别强定义；写成多行会被当成「没实现」
//   → 又生成一份弱桩 → 排查时极易误判（本项目已有三个 Agent 踩过）。
//   块注释里也不出现完整签名形态。
//
// ⚠ **ABI 零变更**：变体的参数列表与对应基名**逐字相同**（官方只是改了名字），
//   下面的 static_assert 逐个断言「变体类型 == 基名类型」——
//   抄错一个字段就是**编译错误**，不会变成静默的 ABI 漂移。

#include <atomic>
#include <cstdint>
#include <type_traits>
#include <utility>

#include "libcudart/runtime/runtime_default_stream_variants.h"
#include "opencuda/opencuda_forward_template.h"

// 默认流的翻译规则在 opencuda::cudart 里；这里提到全局作用域，
// 让下面每个变体的定义读起来就是「基名 + 换掉默认流」。
using opencuda::cudart::TranslateDefaultStream;

namespace {

// 本项目自己实现的「默认流变体」被调用的次数（观测钩子）。
std::atomic<uint64_t>& LocalCallCounter() {
  static std::atomic<uint64_t> counter{0};
  return counter;
}

// 变体的公共分派：打点（转发层即覆盖率探针，AGENTS.md §6.2）→ 调基名实现。
template <typename Fn, typename... Args>
cudaError_t DispatchVariant(const char* symbol, Fn base, Args&&... args) {
  opencuda::forward::RecordCall("libcudart", symbol, /*forwarded=*/false);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);
  return base(std::forward<Args>(args)...);
}

}  // namespace

namespace opencuda {
namespace cudart {

uint64_t DefaultStreamVariantLocalCallCount() {
  return LocalCallCounter().load(std::memory_order_relaxed);
}

}  // namespace cudart
}  // namespace opencuda

// ── 观测钩子（只读计数，不改行为） ──────────────────────────────────────────
//
// 单元测试用它证明「走的是我们的翻译路径」而不是「转发给官方的 `_ptsz` 符号」——
// 这两条路径的返回值与数据完全一样，光看结果无法区分。
extern "C" unsigned long long opencuda_cudart_default_stream_variant_local_count(void) {
  return ::opencuda::cudart::DefaultStreamVariantLocalCallCount();
}

// ── ABI 守卫：变体的类型必须与对应基名**完全一致** ───────────────────────────
//
// 抄错一个字段 → 这里编译失败（而不是运行期静默读到错位的参数）。
static_assert(std::is_same<decltype(&::cudaEventRecord_ptsz), decltype(&::cudaEventRecord)>::value, "cudaEventRecord_ptsz ABI");
static_assert(std::is_same<decltype(&::cudaGetDriverEntryPointByVersion_ptsz), decltype(&::cudaGetDriverEntryPointByVersion)>::value, "cudaGetDriverEntryPointByVersion_ptsz ABI");
static_assert(std::is_same<decltype(&::cudaLaunchKernel_ptsz), decltype(&::cudaLaunchKernel)>::value, "cudaLaunchKernel_ptsz ABI");
static_assert(std::is_same<decltype(&::cudaLaunchKernelExC_ptsz), decltype(&::cudaLaunchKernelExC)>::value, "cudaLaunchKernelExC_ptsz ABI");
static_assert(std::is_same<decltype(&::cudaMemcpy2DAsync_ptsz), decltype(&::cudaMemcpy2DAsync)>::value, "cudaMemcpy2DAsync_ptsz ABI");
static_assert(std::is_same<decltype(&::cudaMemcpy2DFromArrayAsync_ptsz), decltype(&::cudaMemcpy2DFromArrayAsync)>::value, "cudaMemcpy2DFromArrayAsync_ptsz ABI");
static_assert(std::is_same<decltype(&::cudaMemcpy2DToArrayAsync_ptsz), decltype(&::cudaMemcpy2DToArrayAsync)>::value, "cudaMemcpy2DToArrayAsync_ptsz ABI");
static_assert(std::is_same<decltype(&::cudaMemcpy3DAsync_ptsz), decltype(&::cudaMemcpy3DAsync)>::value, "cudaMemcpy3DAsync_ptsz ABI");
static_assert(std::is_same<decltype(&::cudaMemcpy3DBatchAsync_ptsz), decltype(&::cudaMemcpy3DBatchAsync)>::value, "cudaMemcpy3DBatchAsync_ptsz ABI");
static_assert(std::is_same<decltype(&::cudaMemcpy3DPeerAsync_ptsz), decltype(&::cudaMemcpy3DPeerAsync)>::value, "cudaMemcpy3DPeerAsync_ptsz ABI");
static_assert(std::is_same<decltype(&::cudaMemcpyAsync_ptsz), decltype(&::cudaMemcpyAsync)>::value, "cudaMemcpyAsync_ptsz ABI");
static_assert(std::is_same<decltype(&::cudaMemsetAsync_ptsz), decltype(&::cudaMemsetAsync)>::value, "cudaMemsetAsync_ptsz ABI");
static_assert(std::is_same<decltype(&::cudaStreamGetFlags_ptsz), decltype(&::cudaStreamGetFlags)>::value, "cudaStreamGetFlags_ptsz ABI");
static_assert(std::is_same<decltype(&::cudaStreamIsCapturing_ptsz), decltype(&::cudaStreamIsCapturing)>::value, "cudaStreamIsCapturing_ptsz ABI");
static_assert(std::is_same<decltype(&::cudaStreamQuery_ptsz), decltype(&::cudaStreamQuery)>::value, "cudaStreamQuery_ptsz ABI");
static_assert(std::is_same<decltype(&::cudaStreamSynchronize_ptsz), decltype(&::cudaStreamSynchronize)>::value, "cudaStreamSynchronize_ptsz ABI");
static_assert(std::is_same<decltype(&::cudaMemcpy2D_ptds), decltype(&::cudaMemcpy2D)>::value, "cudaMemcpy2D_ptds ABI");
static_assert(std::is_same<decltype(&::cudaMemcpy2DFromArray_ptds), decltype(&::cudaMemcpy2DFromArray)>::value, "cudaMemcpy2DFromArray_ptds ABI");
static_assert(std::is_same<decltype(&::cudaMemcpy2DToArray_ptds), decltype(&::cudaMemcpy2DToArray)>::value, "cudaMemcpy2DToArray_ptds ABI");
static_assert(std::is_same<decltype(&::cudaMemcpy2DArrayToArray_ptds), decltype(&::cudaMemcpy2DArrayToArray)>::value, "cudaMemcpy2DArrayToArray_ptds ABI");
static_assert(std::is_same<decltype(&::cudaMemcpy3D_ptds), decltype(&::cudaMemcpy3D)>::value, "cudaMemcpy3D_ptds ABI");
static_assert(std::is_same<decltype(&::cudaMemcpy3DPeer_ptds), decltype(&::cudaMemcpy3DPeer)>::value, "cudaMemcpy3DPeer_ptds ABI");
static_assert(std::is_same<decltype(&::cudaMemcpyFromSymbol_ptds), decltype(&::cudaMemcpyFromSymbol)>::value, "cudaMemcpyFromSymbol_ptds ABI");
static_assert(std::is_same<decltype(&::cudaMemcpyToSymbol_ptds), decltype(&::cudaMemcpyToSymbol)>::value, "cudaMemcpyToSymbol_ptds ABI");
static_assert(std::is_same<decltype(&::cudaMemcpy_ptds), decltype(&::cudaMemcpy)>::value, "cudaMemcpy_ptds ABI");
static_assert(std::is_same<decltype(&::cudaMemset_ptds), decltype(&::cudaMemset)>::value, "cudaMemset_ptds ABI");

// ══════════════════════════════════════════════════════════════════════════
//  `_ptsz` 这一族（带 stream 参数）：**自研**
//
//  规则（实测）：stream == cudaStreamDefault(0) → cudaStreamPerThread(0x2)；
//                其余（尤其 cudaStreamLegacy(0x1)）原样透传。
// ══════════════════════════════════════════════════════════════════════════

// 在指定流上记录事件。
extern "C" cudaError_t cudaEventRecord_ptsz(cudaEvent_t event, cudaStream_t stream) {
  return DispatchVariant("cudaEventRecord_ptsz", &::cudaEventRecord, event, TranslateDefaultStream(stream));
}

// 取驱动入口点。这个符号**没有 stream 参数** → 「默认流」对它无意义；
// 实测官方的 `_ptsz` 变体与基名逐项相同（正常符号 rc=0/指针非空/status=0；
// 不存在的符号 rc=0/指针为空/status=1）→ 直接调基名即可。
extern "C" cudaError_t cudaGetDriverEntryPointByVersion_ptsz(const char* symbol, void** funcPtr, unsigned int cudaVersion, unsigned long long flags, enum cudaDriverEntryPointQueryResult* driverStatus) {
  return DispatchVariant("cudaGetDriverEntryPointByVersion_ptsz", &::cudaGetDriverEntryPointByVersion, symbol, funcPtr, cudaVersion, flags, driverStatus);
}

// 发射内核（旧的 6 参形态）。
extern "C" cudaError_t cudaLaunchKernel_ptsz(const void* func, dim3 gridDim, dim3 blockDim, void** args, size_t sharedMem, cudaStream_t stream) {
  return DispatchVariant("cudaLaunchKernel_ptsz", &::cudaLaunchKernel, func, gridDim, blockDim, args, sharedMem, TranslateDefaultStream(stream));
}

// 发射内核（带 launch config 的形态）。
//
// ⚠ **流在 config 里面**（cudaLaunchConfig_t::stream）→ 要翻译的是它。
// ⚠ **不改调用方的结构体**：config 是 const 指针 → 复制一份再改副本。
extern "C" cudaError_t cudaLaunchKernelExC_ptsz(const cudaLaunchConfig_t* config, const void* func, void** args) {
  opencuda::forward::RecordCall("libcudart", "cudaLaunchKernelExC_ptsz", /*forwarded=*/false);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);
  if (config == nullptr) {
    // 空指针**原样透传**给基名 → 由它报官方的错误码（错误码不许改写）。
    return cudaLaunchKernelExC(config, func, args);
  }
  cudaLaunchConfig_t translated = *config;
  translated.stream = TranslateDefaultStream(config->stream);
  return cudaLaunchKernelExC(&translated, func, args);
}

// 2D 异步拷贝。
extern "C" cudaError_t cudaMemcpy2DAsync_ptsz(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind, cudaStream_t stream) {
  return DispatchVariant("cudaMemcpy2DAsync_ptsz", &::cudaMemcpy2DAsync, dst, dpitch, src, spitch, width, height, kind, TranslateDefaultStream(stream));
}

// 2D 异步拷贝（从 cudaArray 读）。
extern "C" cudaError_t cudaMemcpy2DFromArrayAsync_ptsz(void* dst, size_t dpitch, cudaArray_const_t src, size_t wOffset, size_t hOffset, size_t width, size_t height, enum cudaMemcpyKind kind, cudaStream_t stream) {
  return DispatchVariant("cudaMemcpy2DFromArrayAsync_ptsz", &::cudaMemcpy2DFromArrayAsync, dst, dpitch, src, wOffset, hOffset, width, height, kind, TranslateDefaultStream(stream));
}

// 2D 异步拷贝（写进 cudaArray）。
extern "C" cudaError_t cudaMemcpy2DToArrayAsync_ptsz(cudaArray_t dst, size_t wOffset, size_t hOffset, const void* src, size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind, cudaStream_t stream) {
  return DispatchVariant("cudaMemcpy2DToArrayAsync_ptsz", &::cudaMemcpy2DToArrayAsync, dst, wOffset, hOffset, src, spitch, width, height, kind, TranslateDefaultStream(stream));
}

// 3D 异步拷贝。
extern "C" cudaError_t cudaMemcpy3DAsync_ptsz(const struct cudaMemcpy3DParms* p, cudaStream_t stream) {
  return DispatchVariant("cudaMemcpy3DAsync_ptsz", &::cudaMemcpy3DAsync, p, TranslateDefaultStream(stream));
}

// 3D 批量异步拷贝。
//
// ⚠ **官方对这个 API 的 `_ptsz` 变体仍然拒绝默认流**（实测：stream=0 → 1，
//   与基名一致；基名接受 cudaStreamPerThread）→ **不能**按规则翻译 → 转发。
extern "C" cudaError_t cudaMemcpy3DBatchAsync_ptsz(size_t numOps, struct cudaMemcpy3DBatchOp* opList, unsigned long long flags, cudaStream_t stream) {
  return OPENCUDA_FORWARD_CUDA(cudaMemcpy3DBatchAsync_ptsz, numOps, opList, flags, stream);
}

// 3D P2P 异步拷贝。
extern "C" cudaError_t cudaMemcpy3DPeerAsync_ptsz(const struct cudaMemcpy3DPeerParms* p, cudaStream_t stream) {
  return DispatchVariant("cudaMemcpy3DPeerAsync_ptsz", &::cudaMemcpy3DPeerAsync, p, TranslateDefaultStream(stream));
}

// 1D 异步拷贝。
extern "C" cudaError_t cudaMemcpyAsync_ptsz(void* dst, const void* src, size_t count, enum cudaMemcpyKind kind, cudaStream_t stream) {
  return DispatchVariant("cudaMemcpyAsync_ptsz", &::cudaMemcpyAsync, dst, src, count, kind, TranslateDefaultStream(stream));
}

// 异步填充。
extern "C" cudaError_t cudaMemsetAsync_ptsz(void* devPtr, int value, size_t count, cudaStream_t stream) {
  return DispatchVariant("cudaMemsetAsync_ptsz", &::cudaMemsetAsync, devPtr, value, count, TranslateDefaultStream(stream));
}

// 读流的标志位。
extern "C" cudaError_t cudaStreamGetFlags_ptsz(cudaStream_t hStream, unsigned int* flags) {
  return DispatchVariant("cudaStreamGetFlags_ptsz", &::cudaStreamGetFlags, TranslateDefaultStream(hStream), flags);
}

// 查询流是否处于图捕获状态。
extern "C" cudaError_t cudaStreamIsCapturing_ptsz(cudaStream_t stream, enum cudaStreamCaptureStatus* pCaptureStatus) {
  return DispatchVariant("cudaStreamIsCapturing_ptsz", &::cudaStreamIsCapturing, TranslateDefaultStream(stream), pCaptureStatus);
}

// 查询流是否已完成（不阻塞）。
extern "C" cudaError_t cudaStreamQuery_ptsz(cudaStream_t stream) {
  return DispatchVariant("cudaStreamQuery_ptsz", &::cudaStreamQuery, TranslateDefaultStream(stream));
}

// 阻塞直到流上的所有工作完成。
extern "C" cudaError_t cudaStreamSynchronize_ptsz(cudaStream_t stream) {
  return DispatchVariant("cudaStreamSynchronize_ptsz", &::cudaStreamSynchronize, TranslateDefaultStream(stream));
}

// ══════════════════════════════════════════════════════════════════════════
//  `_ptds` 这一族（**没有** stream 参数的同步函数）：**转发**
//
//  官方 CUDA 13.0 **没有**公开的「per-device 默认流」句柄 → 复现不了它的
//  排队语义（实测差异见文件头 §【3】）→ 转发官方的同名变体，保证逐位一致。
// ══════════════════════════════════════════════════════════════════════════

// 2D 同步拷贝。
extern "C" cudaError_t cudaMemcpy2D_ptds(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind) {
  return OPENCUDA_FORWARD_CUDA(cudaMemcpy2D_ptds, dst, dpitch, src, spitch, width, height, kind);
}

// 2D 同步拷贝（从 cudaArray 读）。
extern "C" cudaError_t cudaMemcpy2DFromArray_ptds(void* dst, size_t dpitch, cudaArray_const_t src, size_t wOffset, size_t hOffset, size_t width, size_t height, enum cudaMemcpyKind kind) {
  return OPENCUDA_FORWARD_CUDA(cudaMemcpy2DFromArray_ptds, dst, dpitch, src, wOffset, hOffset, width, height, kind);
}

// 2D 同步拷贝（写进 cudaArray）。
extern "C" cudaError_t cudaMemcpy2DToArray_ptds(cudaArray_t dst, size_t wOffset, size_t hOffset, const void* src, size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind) {
  return OPENCUDA_FORWARD_CUDA(cudaMemcpy2DToArray_ptds, dst, wOffset, hOffset, src, spitch, width, height, kind);
}

// 2D 同步拷贝（cudaArray → cudaArray）。
extern "C" cudaError_t cudaMemcpy2DArrayToArray_ptds(cudaArray_t dst, size_t wOffsetDst, size_t hOffsetDst, cudaArray_const_t src, size_t wOffsetSrc, size_t hOffsetSrc, size_t width, size_t height, enum cudaMemcpyKind kind) {
  return OPENCUDA_FORWARD_CUDA(cudaMemcpy2DArrayToArray_ptds, dst, wOffsetDst, hOffsetDst, src, wOffsetSrc, hOffsetSrc, width, height, kind);
}

// 3D 同步拷贝。
extern "C" cudaError_t cudaMemcpy3D_ptds(const struct cudaMemcpy3DParms* p) {
  return OPENCUDA_FORWARD_CUDA(cudaMemcpy3D_ptds, p);
}

// 3D P2P 同步拷贝。
extern "C" cudaError_t cudaMemcpy3DPeer_ptds(const struct cudaMemcpy3DPeerParms* p) {
  return OPENCUDA_FORWARD_CUDA(cudaMemcpy3DPeer_ptds, p);
}

// 把设备端全局符号的数据拷回主机。
extern "C" cudaError_t cudaMemcpyFromSymbol_ptds(void* dst, const void* symbol, size_t count, size_t offset, enum cudaMemcpyKind kind) {
  return OPENCUDA_FORWARD_CUDA(cudaMemcpyFromSymbol_ptds, dst, symbol, count, offset, kind);
}

// 把主机数据拷到设备端全局符号。
extern "C" cudaError_t cudaMemcpyToSymbol_ptds(const void* symbol, const void* src, size_t count, size_t offset, enum cudaMemcpyKind kind) {
  return OPENCUDA_FORWARD_CUDA(cudaMemcpyToSymbol_ptds, symbol, src, count, offset, kind);
}

// 1D 同步拷贝。
extern "C" cudaError_t cudaMemcpy_ptds(void* dst, const void* src, size_t count, enum cudaMemcpyKind kind) {
  return OPENCUDA_FORWARD_CUDA(cudaMemcpy_ptds, dst, src, count, kind);
}

// 同步填充。
extern "C" cudaError_t cudaMemset_ptds(void* devPtr, int value, size_t count) {
  return OPENCUDA_FORWARD_CUDA(cudaMemset_ptds, devPtr, value, count);
}
