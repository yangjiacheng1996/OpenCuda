// OpenCuda · cuBLAS · host↔device 拷贝助手家族（16 符号，组合实现、无新内核）
//
// 任务：T-cublas-hostcopy-family · SA-0110（类 (iii) 爬坡第一 batch）
//
// ── 本文件负责的符号（16 个；full_surface 实核，官方 libcublas.so.13 全部导出）──
//
//   向量族（8）：cublasSetVector · cublasSetVector_64 · cublasGetVector ·
//                cublasGetVector_64 · cublasSetVectorAsync ·
//                cublasSetVectorAsync_64 · cublasGetVectorAsync ·
//                cublasGetVectorAsync_64
//   矩阵族（8）：cublasSetMatrix · cublasSetMatrix_64 · cublasGetMatrix ·
//                cublasGetMatrix_64 · cublasSetMatrixAsync ·
//                cublasSetMatrixAsync_64 · cublasGetMatrixAsync ·
//                cublasGetMatrixAsync_64
//
//   语义（公开文档 + cublas_api.h 声明 + 差分三重锚定）：
//     Set = host → device（H2D）；Get = device → host（D2H）。
//     向量：n 个元素，第 i 个在 first_ptr[i*inc_first]、second_ptr[i*inc_second]
//           （inc 单位 = 元素）；Set 的 first=host(x/hostPtr)、second=device；
//           Get 反之（first=device、second=host）。
//     矩阵：rows×cols **列主序**（cuBLAS 恒定约定），第 (i,j) 个元素在
//           ptr[i + j*ld]（ld 单位 = 元素）；Set 的 A=host(lda)、B=device(ldb)；
//           Get 反之。
//     Async = 拷贝挂在给定 stream 上（返回时未必完成）；同步版 = 阻塞语义。
//     _64 = 维度/ld/inc/elemSize 全部 int64。
//   ⚠️ 这 16 个签名**没有 cublasHandle_t 参数**（legacy 助手，cublas_api.h
//   逐字核实）→ 不需要 cublasGetStream_v2 之类的公开 getter（任务书 §二
//   「stream 获取照既有模式」在本族不适用）；Async 的 stream 是**入参**，
//   原样透传给组合原语。
//
// ── 组合方式（类 (iii)：无新内核，组合已 T 原语）──────────────────────────────
//
//   本地路径 = **单次 cudaMemcpy2D / cudaMemcpy2DAsync**（官方拷贝引擎）：
//     向量：width=elemSize、height=n、pitch=inc*elemSize（两侧各自）；
//     矩阵：width=rows*elemSize（列主序：一列是 rows 个连续元素）、
//           height=cols、pitch=ld*elemSize（两侧各自）。
//   语义等价性：cudaMemcpy2D 的「pitch 步进的 width 字节 × height 行」与
//   inc/ld 步进的元素搬运逐字节同构 → 合法输入下与官方**逐位一致**（红线 A）。
//   性能诚实标注：每次家族调用 = 1 次 memcpy2D 调用（O(1) API 调用，无
//   逐元素循环）；数据搬运本身由官方引擎完成（与直接调 memcpy2D 同路径）。
//   这些是 legacy 助手、观测面 0 调用，性能非目标（任务书 §三注）。
//
//   ⚠️ 组合原语的解析路径：cudaMemcpy2D / cudaMemcpy2DAsync 的强定义住在
//   **libcudart.so.13 产物**（src/libcudart/runtime/runtime_memcpy_2d3d.cc，
//   SA-0032），而本文件编进 **libcublas.so.13 产物** —— ADR-002 硬约束：
//   产物不得 DT_NEEDED 任何可被替换的库 → **不能链接**调用，只能经转发层
//   ResolveAs("cudaMemcpy2D", "libcudart") 解析到**官方改名副本**（libcuRT）
//   再 ForwardCall。由此每次本地家族调用会附带一条
//   RecordCall("libcudart", "cudaMemcpy2D", forwarded=true) —— 诚实记账：
//   数据搬运确实由官方引擎执行，我们提供的是 strided/2D 的**语义组合**。
//   家族符号本身记 RecordCall("cublas", <sym>, forwarded=false)（本地路径）。
//
// ── 准入面（照 SA-0097 模式：保守缺省，没验证过的一律转发 + 原因计数）──────────
//
//   放行（全部满足才本地；任一不满足 → 转发 + 对应 reason 计数，首个即计数）：
//     ① src/dst 非空（NULL 的行为由官方定义 → 转发，官方自己面对）；
//     ② 维度非负（n/rows/cols < 0 → 转发；官方负维度语义未文档化，不猜）；
//     ③ elemSize ≥ 1（0 字节元素是病态输入 → 转发）；
//     ④ 向量：inc ≥ 1（cudaMemcpy2D 的 pitch ≥ width 约束要求；inc ≤ 0 的
//        官方语义未文档化 → 转发）；矩阵：lda ≥ rows && ldb ≥ rows（列主序
//        紧排要求；不满足 → 转发）；
//     ⑤ 零维度（n==0 / rows==0 / cols==0）→ **本地空操作**直接 SUCCESS
//        （不碰官方；官方对零维度同样返回 SUCCESS —— 独立进程探针实证，
//         见 docs/reports/surface/SA-0110.md §探针）；
//     ⑥ 溢出检查：pitch/width/span 的 int64 乘法/加法不溢出（_64 大维度 →
//        转发；任务书「范围检查后组合」）。
//   准入通过后本地 cudaMemcpy2D(Async) 若返回错误 → copy_failed 计数 + **转发**
//   （纯拷贝幂等：官方重做同一拷贝逐位安全；官方返回码原样透传，不伪造映射 ——
//   §5.3「不要伪造成功」的同款纪律）。
//   流捕获：Async 路径的 cudaMemcpy2DAsync 本身可被流捕获（memcpy 节点）→
//   无需捕获守卫；同步路径在捕获中会由 cudaMemcpy 报「不支持」→ copy_failed →
//   转发，官方自己面对。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D，/usr/local/cuda-13.0/lib64/libcublas.so.13）：16 个符号
// 全部由 libcublas.so.13 导出（T，@@libcublas.so.13）→ 库标识 = "cublas"。
//
// ── 签名陷阱（本族无陷阱，但仍用显式 typedef）──────────────────────────────────
//
// 这 16 个名字在 cublas_api.h 里**没有** static inline 重载（与 cublasGemmEx
// 不同，逐字核实），decltype(&::sym) 本不二义；但照 SA-0097/0105 先例统一用
// **显式 typedef**（逐字对齐官方 extern "C" 声明）—— 风格一致、且将来头文件
// 若加重载也不会被波及。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// gen_forwarders.py 用正则按「行首完整定义形态」扫 src/libcudart/** 的强定义，
// 块注释里独占一行的完整签名会被误判 → 本文件**只用 // 行注释**，且不在注释
// 里写任何符号的完整定义形态（强定义一律写在一行里，扫描要认出它们 →
// 弱桩自动剔除，16 个 W → T）。

#include <cublas_api.h>
#include <cuda_runtime_api.h>

#include <cstdint>

#include "forward/forward_dispatch.h"
#include "libcudart/cublas/cublas_host_copy_stats.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

// ── 16 个官方 extern "C" 签名的显式 typedef（逐字对齐 cublas_api.h）──────────
// ⚠️ 不用 decltype(&::sym)：虽然本族无 static inline 重载，但照 SA-0097/0105
//    先例统一手写（风格一致 + 防将来头文件加重载）。

using SetVectorFn = cublasStatus_t (*)(int, int, const void*, int, void*, int);
using SetVector64Fn =
    cublasStatus_t (*)(int64_t, int64_t, const void*, int64_t, void*, int64_t);
using GetVectorFn = cublasStatus_t (*)(int, int, const void*, int, void*, int);
using GetVector64Fn =
    cublasStatus_t (*)(int64_t, int64_t, const void*, int64_t, void*, int64_t);
using SetVectorAsyncFn =
    cublasStatus_t (*)(int, int, const void*, int, void*, int, cudaStream_t);
using SetVectorAsync64Fn = cublasStatus_t (*)(int64_t, int64_t, const void*,
                                              int64_t, void*, int64_t,
                                              cudaStream_t);
using GetVectorAsyncFn =
    cublasStatus_t (*)(int, int, const void*, int, void*, int, cudaStream_t);
using GetVectorAsync64Fn = cublasStatus_t (*)(int64_t, int64_t, const void*,
                                              int64_t, void*, int64_t,
                                              cudaStream_t);
using SetMatrixFn =
    cublasStatus_t (*)(int, int, int, const void*, int, void*, int);
using SetMatrix64Fn = cublasStatus_t (*)(int64_t, int64_t, int64_t, const void*,
                                         int64_t, void*, int64_t);
using GetMatrixFn =
    cublasStatus_t (*)(int, int, int, const void*, int, void*, int);
using GetMatrix64Fn = cublasStatus_t (*)(int64_t, int64_t, int64_t, const void*,
                                         int64_t, void*, int64_t);
using SetMatrixAsyncFn =
    cublasStatus_t (*)(int, int, int, const void*, int, void*, int, cudaStream_t);
using SetMatrixAsync64Fn = cublasStatus_t (*)(int64_t, int64_t, int64_t,
                                              const void*, int64_t, void*,
                                              int64_t, cudaStream_t);
using GetMatrixAsyncFn =
    cublasStatus_t (*)(int, int, int, const void*, int, void*, int, cudaStream_t);
using GetMatrixAsync64Fn = cublasStatus_t (*)(int64_t, int64_t, int64_t,
                                              const void*, int64_t, void*,
                                              int64_t, cudaStream_t);

// ── 组合原语的函数指针类型（官方改名副本 libcudart 的 memcpy2D 两形态）────────

using Memcpy2DFn = cudaError_t (*)(void*, size_t, const void*, size_t, size_t,
                                   size_t, cudaMemcpyKind);
using Memcpy2DAsyncFn = cudaError_t (*)(void*, size_t, const void*, size_t,
                                        size_t, size_t, cudaMemcpyKind,
                                        cudaStream_t);

// ── 本地拷贝计划（准入通过后组装；执行器只认它）──────────────────────────────

struct HostCopyPlan {
  bool noop = false;   // 零维度空操作（不调任何原语，直接 SUCCESS）
  bool async = false;  // true → cudaMemcpy2DAsync(stream)；false → cudaMemcpy2D
  const void* src = nullptr;
  void* dst = nullptr;
  size_t spitch = 0;
  size_t dpitch = 0;
  size_t width = 0;
  size_t height = 0;
  cudaMemcpyKind kind = cudaMemcpyHostToDevice;
  cudaStream_t stream = nullptr;
};

// ── 溢出检查的 int64 安全乘法/加法（GCC builtin；溢出 → false，绝不 UB）──────

bool CheckedMul(int64_t a, int64_t b, int64_t* out) {
  return !__builtin_mul_overflow(a, b, out);
}

bool CheckedAdd(int64_t a, int64_t b, int64_t* out) {
  return !__builtin_add_overflow(a, b, out);
}

void NoteReject(int reason) {
  opencuda::cublas::NoteHostCopyReject(reason);
}

// ── 向量族准入 + 计划组装 ────────────────────────────────────────────────────
//
// 检查顺序（= stats 枚举顺序的前半，首个拒绝即计数）：
//   ① 指针非空 → ② n ≥ 0 → ③ elemSize ≥ 1 → ④ inc ≥ 1（两侧）→
//   ⑤ n==0 → 本地空操作 → ⑥ pitch/span 不溢出。
// 返回 false → 转发放行（官方自己处理那些输入）。

bool TryBuildVectorPlan(int64_t n, int64_t elem_size, const void* src,
                        int64_t inc_src, void* dst, int64_t inc_dst,
                        cudaMemcpyKind kind, cudaStream_t stream, bool async,
                        HostCopyPlan* plan) {
  // ① 指针非空：官方对 NULL 数据指针的行为由官方定义（可能报错也可能段错误）
  //    → 交给官方（§9.2.1 第 3 条：官方段错误的路径不进共享测试）。
  if (src == nullptr || dst == nullptr) {
    NoteReject(opencuda::cublas::kHostCopyRejectNullPointer);
    return false;
  }
  // ② 维度非负：官方负维度语义未文档化 → 不猜 → 转发。
  if (n < 0) {
    NoteReject(opencuda::cublas::kHostCopyRejectNegativeShape);
    return false;
  }
  // ③ elemSize ≥ 1：0 字节元素是病态输入，官方行为未文档化 → 转发。
  if (elem_size < 1) {
    NoteReject(opencuda::cublas::kHostCopyRejectElemSize);
    return false;
  }
  // ④ 步长 ≥ 1：cudaMemcpy2D 要求 pitch ≥ width（inc ≥ 1 才满足）；
  //    inc ≤ 0 的官方语义未文档化 → 转发（不猜）。
  if (inc_src < 1 || inc_dst < 1) {
    NoteReject(opencuda::cublas::kHostCopyRejectInc);
    return false;
  }
  // ⑤ 零维度 → 本地空操作（探针实证官方同样返回 SUCCESS）。
  if (n == 0) {
    plan->noop = true;
    return true;
  }
  // ⑥ 溢出检查：pitch = inc*elemSize；span = (n-1)*pitch + elemSize（末元素
  //    末端偏移）。任一溢出 int64 → 转发（_64 大维度的范围检查，任务书 §二）。
  int64_t spitch = 0;
  int64_t dpitch = 0;
  if (!CheckedMul(inc_src, elem_size, &spitch) ||
      !CheckedMul(inc_dst, elem_size, &dpitch)) {
    NoteReject(opencuda::cublas::kHostCopyRejectOverflow);
    return false;
  }
  int64_t span_src = 0;
  int64_t span_dst = 0;
  int64_t tmp = 0;
  if (!CheckedMul(n - 1, spitch, &tmp) || !CheckedAdd(tmp, elem_size, &span_src) ||
      !CheckedMul(n - 1, dpitch, &tmp) || !CheckedAdd(tmp, elem_size, &span_dst)) {
    NoteReject(opencuda::cublas::kHostCopyRejectOverflow);
    return false;
  }
  plan->noop = false;
  plan->async = async;
  plan->src = src;
  plan->dst = dst;
  plan->spitch = static_cast<size_t>(spitch);
  plan->dpitch = static_cast<size_t>(dpitch);
  plan->width = static_cast<size_t>(elem_size);
  plan->height = static_cast<size_t>(n);
  plan->kind = kind;
  plan->stream = stream;
  return true;
}

// ── 矩阵族准入 + 计划组装 ────────────────────────────────────────────────────
//
// 列主序：第 (i,j) 个元素在 ptr[i + j*ld]（单位 = 元素）→ 一列是 rows 个连续
// 元素 → cudaMemcpy2D 的 width = rows*elemSize（每「行」= 一列的字节数）、
// height = cols（列数）、pitch = ld*elemSize。
// 检查顺序：① 指针 → ② rows/cols ≥ 0 → ③ elemSize ≥ 1 → ④ ld ≥ rows（两侧）→
// ⑤ 零维度 → 本地空操作 → ⑥ 溢出。

bool TryBuildMatrixPlan(int64_t rows, int64_t cols, int64_t elem_size,
                        const void* src, int64_t ld_src, void* dst,
                        int64_t ld_dst, cudaMemcpyKind kind, cudaStream_t stream,
                        bool async, HostCopyPlan* plan) {
  // ① 指针非空（同向量族①）。
  if (src == nullptr || dst == nullptr) {
    NoteReject(opencuda::cublas::kHostCopyRejectNullPointer);
    return false;
  }
  // ② 维度非负（同向量族②）。
  if (rows < 0 || cols < 0) {
    NoteReject(opencuda::cublas::kHostCopyRejectNegativeShape);
    return false;
  }
  // ③ elemSize ≥ 1（同向量族③）。
  if (elem_size < 1) {
    NoteReject(opencuda::cublas::kHostCopyRejectElemSize);
    return false;
  }
  // ④ 前导维 ≥ rows（列主序紧排要求；cudaMemcpy2D 的 pitch ≥ width 等价于
  //    ld ≥ rows）。不满足 → 转发（官方对非法 ld 的行为未文档化，不猜）。
  if (ld_src < rows || ld_dst < rows) {
    NoteReject(opencuda::cublas::kHostCopyRejectLeadingDim);
    return false;
  }
  // ⑤ 零维度 → 本地空操作（探针实证官方同样返回 SUCCESS）。
  if (rows == 0 || cols == 0) {
    plan->noop = true;
    return true;
  }
  // ⑥ 溢出检查：width = rows*elemSize；pitch = ld*elemSize；
  //    span = (cols-1)*pitch + width（末列末端偏移）。
  int64_t width = 0;
  int64_t spitch = 0;
  int64_t dpitch = 0;
  if (!CheckedMul(rows, elem_size, &width) ||
      !CheckedMul(ld_src, elem_size, &spitch) ||
      !CheckedMul(ld_dst, elem_size, &dpitch)) {
    NoteReject(opencuda::cublas::kHostCopyRejectOverflow);
    return false;
  }
  int64_t span_src = 0;
  int64_t span_dst = 0;
  int64_t tmp = 0;
  if (!CheckedMul(cols - 1, spitch, &tmp) || !CheckedAdd(tmp, width, &span_src) ||
      !CheckedMul(cols - 1, dpitch, &tmp) || !CheckedAdd(tmp, width, &span_dst)) {
    NoteReject(opencuda::cublas::kHostCopyRejectOverflow);
    return false;
  }
  plan->noop = false;
  plan->async = async;
  plan->src = src;
  plan->dst = dst;
  plan->spitch = static_cast<size_t>(spitch);
  plan->dpitch = static_cast<size_t>(dpitch);
  plan->width = static_cast<size_t>(width);
  plan->height = static_cast<size_t>(cols);
  plan->kind = kind;
  plan->stream = stream;
  return true;
}

// ── 执行器：按计划调组合原语（官方改名副本的 memcpy2D）───────────────────────
//
// 返回 cudaSuccess = 本地完成（已 RecordCall 本地打点 + local 计数）；
// 非 success = 本地拷贝失败（已计 copy_failed）→ 调用方**转发放行**
// （纯拷贝幂等：官方重做同一拷贝逐位安全；官方返回码原样透传）。
//
// 解析缓存：函数级 static（magic static，线程安全；与 OPENCUDA_FORWARD_CUDA
// 宏的 SA-0099·O1 同款 —— 改名副本加载一次、进程内不 dlclose → 终身有效）。

cudaError_t RunHostCopy(const char* symbol, const HostCopyPlan& plan) {
  if (plan.noop) {
    // 零维度空操作：本地完成（不碰官方），同样要本地打点（转发层即探针）。
    opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
    opencuda::cublas::NoteHostCopyLocal();
    return cudaSuccess;
  }
  cudaError_t err;
  if (plan.async) {
    static Memcpy2DAsyncFn real_async =
        opencuda::forward::ResolveAs<Memcpy2DAsyncFn>("cudaMemcpy2DAsync",
                                                      "libcudart");
    err = opencuda::forward::ForwardCall("libcudart", "cudaMemcpy2DAsync",
                                         real_async, plan.dst, plan.dpitch,
                                         plan.src, plan.spitch, plan.width,
                                         plan.height, plan.kind, plan.stream);
  } else {
    static Memcpy2DFn real_sync =
        opencuda::forward::ResolveAs<Memcpy2DFn>("cudaMemcpy2D", "libcudart");
    err = opencuda::forward::ForwardCall("libcudart", "cudaMemcpy2D", real_sync,
                                         plan.dst, plan.dpitch, plan.src,
                                         plan.spitch, plan.width, plan.height,
                                         plan.kind);
  }
  if (err == cudaSuccess) {
    opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
    opencuda::cublas::NoteHostCopyLocal();
    return cudaSuccess;
  }
  // 本地拷贝失败 → 归因 + 转发放行（见函数头说明；不伪造错误映射）。
  NoteReject(opencuda::cublas::kHostCopyRejectCopyFailed);
  return err;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 16 个强定义（写在一行里 —— gen_forwarders.py 的自动扫描要认出它们 →
// 弱桩自动剔除，16 个 W → T）。
// ════════════════════════════════════════════════════════════════════════════

// ── 向量族（同步）────────────────────────────────────────────────────────────

extern "C" cublasStatus_t cublasSetVector(int n, int elemSize, const void* x, int incx, void* devicePtr, int incy) {
  HostCopyPlan plan;
  if (TryBuildVectorPlan(n, elemSize, x, incx, devicePtr, incy,
                         cudaMemcpyHostToDevice, nullptr, false, &plan)) {
    if (RunHostCopy("cublasSetVector", plan) == cudaSuccess) {
      return CUBLAS_STATUS_SUCCESS;
    }
    // copy_failed（已计数）→ 落穿转发：官方重做同一拷贝（幂等、逐位安全）。
  }
  return opencuda::forward::ForwardCallInLibrary<SetVectorFn>(
      "cublas", "cublasSetVector", n, elemSize, x, incx, devicePtr, incy);
}

extern "C" cublasStatus_t cublasSetVector_64(int64_t n, int64_t elemSize, const void* x, int64_t incx, void* devicePtr, int64_t incy) {
  HostCopyPlan plan;
  if (TryBuildVectorPlan(n, elemSize, x, incx, devicePtr, incy,
                         cudaMemcpyHostToDevice, nullptr, false, &plan)) {
    if (RunHostCopy("cublasSetVector_64", plan) == cudaSuccess) {
      return CUBLAS_STATUS_SUCCESS;
    }
  }
  return opencuda::forward::ForwardCallInLibrary<SetVector64Fn>(
      "cublas", "cublasSetVector_64", n, elemSize, x, incx, devicePtr, incy);
}

extern "C" cublasStatus_t cublasGetVector(int n, int elemSize, const void* x, int incx, void* y, int incy) {
  HostCopyPlan plan;
  if (TryBuildVectorPlan(n, elemSize, x, incx, y, incy,
                         cudaMemcpyDeviceToHost, nullptr, false, &plan)) {
    if (RunHostCopy("cublasGetVector", plan) == cudaSuccess) {
      return CUBLAS_STATUS_SUCCESS;
    }
  }
  return opencuda::forward::ForwardCallInLibrary<GetVectorFn>(
      "cublas", "cublasGetVector", n, elemSize, x, incx, y, incy);
}

extern "C" cublasStatus_t cublasGetVector_64(int64_t n, int64_t elemSize, const void* x, int64_t incx, void* y, int64_t incy) {
  HostCopyPlan plan;
  if (TryBuildVectorPlan(n, elemSize, x, incx, y, incy,
                         cudaMemcpyDeviceToHost, nullptr, false, &plan)) {
    if (RunHostCopy("cublasGetVector_64", plan) == cudaSuccess) {
      return CUBLAS_STATUS_SUCCESS;
    }
  }
  return opencuda::forward::ForwardCallInLibrary<GetVector64Fn>(
      "cublas", "cublasGetVector_64", n, elemSize, x, incx, y, incy);
}

// ── 向量族（Async：stream 入参原样透传）──────────────────────────────────────

extern "C" cublasStatus_t cublasSetVectorAsync(int n, int elemSize, const void* hostPtr, int incx, void* devicePtr, int incy, cudaStream_t stream) {
  HostCopyPlan plan;
  if (TryBuildVectorPlan(n, elemSize, hostPtr, incx, devicePtr, incy,
                         cudaMemcpyHostToDevice, stream, true, &plan)) {
    if (RunHostCopy("cublasSetVectorAsync", plan) == cudaSuccess) {
      return CUBLAS_STATUS_SUCCESS;
    }
  }
  return opencuda::forward::ForwardCallInLibrary<SetVectorAsyncFn>(
      "cublas", "cublasSetVectorAsync", n, elemSize, hostPtr, incx, devicePtr,
      incy, stream);
}

extern "C" cublasStatus_t cublasSetVectorAsync_64(int64_t n, int64_t elemSize, const void* hostPtr, int64_t incx, void* devicePtr, int64_t incy, cudaStream_t stream) {
  HostCopyPlan plan;
  if (TryBuildVectorPlan(n, elemSize, hostPtr, incx, devicePtr, incy,
                         cudaMemcpyHostToDevice, stream, true, &plan)) {
    if (RunHostCopy("cublasSetVectorAsync_64", plan) == cudaSuccess) {
      return CUBLAS_STATUS_SUCCESS;
    }
  }
  return opencuda::forward::ForwardCallInLibrary<SetVectorAsync64Fn>(
      "cublas", "cublasSetVectorAsync_64", n, elemSize, hostPtr, incx,
      devicePtr, incy, stream);
}

extern "C" cublasStatus_t cublasGetVectorAsync(int n, int elemSize, const void* devicePtr, int incx, void* hostPtr, int incy, cudaStream_t stream) {
  HostCopyPlan plan;
  if (TryBuildVectorPlan(n, elemSize, devicePtr, incx, hostPtr, incy,
                         cudaMemcpyDeviceToHost, stream, true, &plan)) {
    if (RunHostCopy("cublasGetVectorAsync", plan) == cudaSuccess) {
      return CUBLAS_STATUS_SUCCESS;
    }
  }
  return opencuda::forward::ForwardCallInLibrary<GetVectorAsyncFn>(
      "cublas", "cublasGetVectorAsync", n, elemSize, devicePtr, incx, hostPtr,
      incy, stream);
}

extern "C" cublasStatus_t cublasGetVectorAsync_64(int64_t n, int64_t elemSize, const void* devicePtr, int64_t incx, void* hostPtr, int64_t incy, cudaStream_t stream) {
  HostCopyPlan plan;
  if (TryBuildVectorPlan(n, elemSize, devicePtr, incx, hostPtr, incy,
                         cudaMemcpyDeviceToHost, stream, true, &plan)) {
    if (RunHostCopy("cublasGetVectorAsync_64", plan) == cudaSuccess) {
      return CUBLAS_STATUS_SUCCESS;
    }
  }
  return opencuda::forward::ForwardCallInLibrary<GetVectorAsync64Fn>(
      "cublas", "cublasGetVectorAsync_64", n, elemSize, devicePtr, incx,
      hostPtr, incy, stream);
}

// ── 矩阵族（同步；列主序 rows×cols）──────────────────────────────────────────

extern "C" cublasStatus_t cublasSetMatrix(int rows, int cols, int elemSize, const void* A, int lda, void* B, int ldb) {
  HostCopyPlan plan;
  if (TryBuildMatrixPlan(rows, cols, elemSize, A, lda, B, ldb,
                         cudaMemcpyHostToDevice, nullptr, false, &plan)) {
    if (RunHostCopy("cublasSetMatrix", plan) == cudaSuccess) {
      return CUBLAS_STATUS_SUCCESS;
    }
  }
  return opencuda::forward::ForwardCallInLibrary<SetMatrixFn>(
      "cublas", "cublasSetMatrix", rows, cols, elemSize, A, lda, B, ldb);
}

extern "C" cublasStatus_t cublasSetMatrix_64(int64_t rows, int64_t cols, int64_t elemSize, const void* A, int64_t lda, void* B, int64_t ldb) {
  HostCopyPlan plan;
  if (TryBuildMatrixPlan(rows, cols, elemSize, A, lda, B, ldb,
                         cudaMemcpyHostToDevice, nullptr, false, &plan)) {
    if (RunHostCopy("cublasSetMatrix_64", plan) == cudaSuccess) {
      return CUBLAS_STATUS_SUCCESS;
    }
  }
  return opencuda::forward::ForwardCallInLibrary<SetMatrix64Fn>(
      "cublas", "cublasSetMatrix_64", rows, cols, elemSize, A, lda, B, ldb);
}

extern "C" cublasStatus_t cublasGetMatrix(int rows, int cols, int elemSize, const void* A, int lda, void* B, int ldb) {
  HostCopyPlan plan;
  if (TryBuildMatrixPlan(rows, cols, elemSize, A, lda, B, ldb,
                         cudaMemcpyDeviceToHost, nullptr, false, &plan)) {
    if (RunHostCopy("cublasGetMatrix", plan) == cudaSuccess) {
      return CUBLAS_STATUS_SUCCESS;
    }
  }
  return opencuda::forward::ForwardCallInLibrary<GetMatrixFn>(
      "cublas", "cublasGetMatrix", rows, cols, elemSize, A, lda, B, ldb);
}

extern "C" cublasStatus_t cublasGetMatrix_64(int64_t rows, int64_t cols, int64_t elemSize, const void* A, int64_t lda, void* B, int64_t ldb) {
  HostCopyPlan plan;
  if (TryBuildMatrixPlan(rows, cols, elemSize, A, lda, B, ldb,
                         cudaMemcpyDeviceToHost, nullptr, false, &plan)) {
    if (RunHostCopy("cublasGetMatrix_64", plan) == cudaSuccess) {
      return CUBLAS_STATUS_SUCCESS;
    }
  }
  return opencuda::forward::ForwardCallInLibrary<GetMatrix64Fn>(
      "cublas", "cublasGetMatrix_64", rows, cols, elemSize, A, lda, B, ldb);
}

// ── 矩阵族（Async）──────────────────────────────────────────────────────────

extern "C" cublasStatus_t cublasSetMatrixAsync(int rows, int cols, int elemSize, const void* A, int lda, void* B, int ldb, cudaStream_t stream) {
  HostCopyPlan plan;
  if (TryBuildMatrixPlan(rows, cols, elemSize, A, lda, B, ldb,
                         cudaMemcpyHostToDevice, stream, true, &plan)) {
    if (RunHostCopy("cublasSetMatrixAsync", plan) == cudaSuccess) {
      return CUBLAS_STATUS_SUCCESS;
    }
  }
  return opencuda::forward::ForwardCallInLibrary<SetMatrixAsyncFn>(
      "cublas", "cublasSetMatrixAsync", rows, cols, elemSize, A, lda, B, ldb,
      stream);
}

extern "C" cublasStatus_t cublasSetMatrixAsync_64(int64_t rows, int64_t cols, int64_t elemSize, const void* A, int64_t lda, void* B, int64_t ldb, cudaStream_t stream) {
  HostCopyPlan plan;
  if (TryBuildMatrixPlan(rows, cols, elemSize, A, lda, B, ldb,
                         cudaMemcpyHostToDevice, stream, true, &plan)) {
    if (RunHostCopy("cublasSetMatrixAsync_64", plan) == cudaSuccess) {
      return CUBLAS_STATUS_SUCCESS;
    }
  }
  return opencuda::forward::ForwardCallInLibrary<SetMatrixAsync64Fn>(
      "cublas", "cublasSetMatrixAsync_64", rows, cols, elemSize, A, lda, B,
      ldb, stream);
}

extern "C" cublasStatus_t cublasGetMatrixAsync(int rows, int cols, int elemSize, const void* A, int lda, void* B, int ldb, cudaStream_t stream) {
  HostCopyPlan plan;
  if (TryBuildMatrixPlan(rows, cols, elemSize, A, lda, B, ldb,
                         cudaMemcpyDeviceToHost, stream, true, &plan)) {
    if (RunHostCopy("cublasGetMatrixAsync", plan) == cudaSuccess) {
      return CUBLAS_STATUS_SUCCESS;
    }
  }
  return opencuda::forward::ForwardCallInLibrary<GetMatrixAsyncFn>(
      "cublas", "cublasGetMatrixAsync", rows, cols, elemSize, A, lda, B, ldb,
      stream);
}

extern "C" cublasStatus_t cublasGetMatrixAsync_64(int64_t rows, int64_t cols, int64_t elemSize, const void* A, int64_t lda, void* B, int64_t ldb, cudaStream_t stream) {
  HostCopyPlan plan;
  if (TryBuildMatrixPlan(rows, cols, elemSize, A, lda, B, ldb,
                         cudaMemcpyDeviceToHost, stream, true, &plan)) {
    if (RunHostCopy("cublasGetMatrixAsync_64", plan) == cudaSuccess) {
      return CUBLAS_STATUS_SUCCESS;
    }
  }
  return opencuda::forward::ForwardCallInLibrary<GetMatrixAsync64Fn>(
      "cublas", "cublasGetMatrixAsync_64", rows, cols, elemSize, A, lda, B,
      ldb, stream);
}

// ── 对外观测钩子（SA-0097 同款；opencuda_cublas_* → 被版本脚本导出；
//    零行为变化：只读计数，绝不影响准入判定、转发行为与返回值）──────────────────

// 某个拒绝原因的累计次数。reason 取 cublas_host_copy_stats.h 的枚举值；
// 越界（负数或 >= kHostCopyRejectReasonCount）返回 0。
extern "C" unsigned long long opencuda_cublas_hostcopy_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kHostCopyRejectReasonCount) {
    return 0;
  }
  opencuda::cublas::HostCopyStats& stats = opencuda::cublas::HostCopyStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}

// 准入通过（进入本地路径：真拷贝或零维度空操作）的累计次数 —— 拒绝计数的分母。
extern "C" unsigned long long opencuda_cublas_hostcopy_local_count(void) {
  opencuda::cublas::HostCopyStats& stats = opencuda::cublas::HostCopyStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local;
}

// 一行摘要（「name=count;...;name=count;local=N」，全部原因按枚举顺序）。
// 返回内部缓冲的指针：调用方不得保存，也不得跨线程使用（下一次计数会覆盖它）。
extern "C" const char* opencuda_cublas_hostcopy_reject_summary(void) {
  opencuda::cublas::HostCopyStats& stats = opencuda::cublas::HostCopyStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}

// 清空全部计数与摘要（单测/差分每个用例开始前调用，保证互不干扰）。
extern "C" void opencuda_cublas_hostcopy_reset_stats(void) {
  opencuda::cublas::HostCopyStats& stats = opencuda::cublas::HostCopyStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kHostCopyRejectReasonCount;
       ++reason) {
    stats.reject[reason] = 0;
  }
  stats.local = 0;
  stats.summary.clear();
}
