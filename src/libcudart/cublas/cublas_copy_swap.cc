// OpenCuda · cuBLAS · 经典 **copy / swap 家族**（纯内存操作 —— 本地路径 = DtoD 组合）
//
// 任务：T-cublas-copy-swap-family · SA-0111
//
// ── 本文件负责的符号（full_surface 实核 24 个；官方 libcublas.so.13 全部导出）──
//
//   v2（cublas_api.h 声明，16 个）：
//     (S|D|C|Z)copy_v2 / (S|D|C|Z)swap_v2            —— int n / int inc
//     (S|D|C|Z)copy_v2_64 / (S|D|C|Z)swap_v2_64      —— int64 n / int64 inc
//   v1 legacy（cublas.h 声明，8 个；**无 handle、void 返回**的旧原型）：
//     (S|D|C|Z)copy / (S|D|C|Z)swap
//
// 类型 → 元素大小：S=4B（float）· D=8B（double）· C=8B（cuComplex）· Z=16B
// （cuDoubleComplex）。**复数版仍是纯字节搬运**（无共轭/算术 —— 2026-12-09
// 官方探针实证：任意字节模式逐位原样搬运）。
//
// ── 语义（官方公开文档 + 头文件 + **差分实测**三重锚定）──────────────────────
//
//   copy: y[i] := x[i]（BLAS level-1；n = 元素个数）
//   swap: x[i] <-> y[i]（对称交换；无算术）
//   步长（incx / incy）的官方约定 —— 2026-12-09 值级探针实证
//   （~/sa0111/probe/incsem_*，5 组用例交叉验证）：
//     inc > 0 → 元素 i 在槽位 i·inc；
//     inc < 0 → 元素 i 在槽位 (n-1-i)·|inc|（**跨度内反向、无负偏移** ——
//               与 netlib 的 (1-n)·inc 约定不同；NVIDIA 口径保证访问落在
//               调用方分配的 n·|inc| 个元素之内）；
//     inc = 0 → 官方行为是「槽位 0 广播 / 重复交换」的奇特性
//               （偶数 n 的 swap 恒等 —— 重复交换的净效果）→ **不本地做**，转发。
//   对称负步长（incx=incy<0）的净效果 == 正步长（配对还原）；混合符号时
//   x / y 各自按自己的 inc 定位（探针 case B/C 实证）。
//
// ── 官方边界行为（探针实证，全部安全不崩 —— 可进共享单测）────────────────────
//
//   n ≤ 0            → rc=0 no-op（合法或 NULL 指针都一样）；
//   x 或 y = NULL    → rc=0（n>0 时官方不校验数据指针 —— 实测不崩、rc=0）；
//   handle = NULL    → rc=1（NOT_INITIALIZED；仅 v2 —— v1 无 handle 参数）；
//   inc = 0          → rc=0（copy 广播到槽位 0；swap 重复交换）。
//   → 以上四类全部**转发**（官方定真相；我们的拒绝计数只做归因）。
//
// ── 实现选择（任务书 §二）──────────────────────────────────────────────────────
//
//   copy 连续（incx=incy=1）：单段 cuMemcpyDtoDAsync_v2（字节数 = n·元素大小，
//     精确）—— 逐位一致由 memcpy 语义保证。
//   copy 非连续（inc>1 或 inc<0）：逐元素 DtoD（n 次入队；性能次优 ——
//     观测面 = 0 调用，诚实标注；语义与单段 DtoD 逐位等价）。
//   swap：经**流序临时缓冲** cuMemAllocAsync 的三段 DtoD（tmp←x, x←y, y←tmp）
//     + cuMemFreeAsync —— 全程在 cublas stream 上定序，无主机同步停顿，
//     流捕获安全（cuMemAllocAsync/cuMemcpyDtoDAsync 均支持捕获）。
//     临时缓冲 = 每调用一次流序分配（性能诚实标注；观测面 = 0 调用）。
//   stream：v2 照既有 handle→stream getter 模式（cublasGetStream_v2 公开 getter，
//     绝不解引用官方不透明结构体）；v1 无 handle → **legacy 默认流**（NULL ——
//     探针 v1order 实证：v1 的写入与 NULL 流上的前后操作定序）。
//   v1 的同步性：探针 v1sync2 实证 v1 **非主机同步**（预热后 128MB 调用
//     0.02ms，与 v2 同量级）→ 本地异步 DtoD 与官方时序契约一致。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D，pip 落位 nvidia/cu13/lib）：24 个符号全部由
// libcublas.so.13 导出（T，@@libcublas.so.13）；libcublasLt 不导出 →
// 库标识 = "cublas"。
//
// ── 签名陷阱与注释风格（SA-0097/0105 同款纪律）───────────────────────────────
//
//   * 兜底转发一律**显式 typedef**（24 个 Fn 类型手写，逐字对齐官方声明；
//     不依赖 decltype(&::sym)）；
//   * gen_forwarders.py 按「行首完整定义形态」扫强定义 → 强定义**写在一行里**，
//     且本文件只用 // 行注释、注释里不写任何符号的完整定义形态；
//   * v1 base 名（cublasScopy 等）在 cublas_v2.h 里有 `#define → _v2` 兼容宏，
//     但本文件**不含** cublas_v2.h（只含 cublas_api.h —— 它不声明 base 名、
//     无宏）→ 定义不被宏改写（SA-0077 的同款陷阱，这里天然免疫）。
//
// ── 错误处理（§5.3「不要伪造成功」）──────────────────────────────────────────
//
//   驱动错误绝不吞掉：入队失败 → 映射成真实 cublasStatus_t 返回。
//   ⚠ 入队**中途**失败（部分工作已入队）→ **绝不转发**（转发会二次执行）→
//   返回映射错误；只有「任何入队之前」的拒绝才转发放行。
//   v1 是 void 契约：本地路径的映射错误无法上报（官方 v1 同样无法上报）→
//   计数归因（driver_memcpy）后吞掉 —— 与官方可观察行为一致（void 无返回值）。

#include <cublas_api.h>
#include <cuda.h>   // CUresult / CUstream / CUdeviceptr（不调用任何驱动的头文件函数）

#include <cstdint>
#include <dlfcn.h>
#include <mutex>

#include "forward/forward_dispatch.h"
#include "libcudart/cublas/cublas_copy_swap_stats.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

using opencuda::cublas::NoteCopySwapLocal;
using opencuda::cublas::NoteCopySwapReject;

// 拒绝原因的短名（枚举定义在 cublas_copy_swap_stats.h；顺序 = 检查顺序）。
constexpr int kRNullHandle = opencuda::cublas::kCopySwapRejectNullHandle;
constexpr int kRNullPointer = opencuda::cublas::kCopySwapRejectNullPointer;
constexpr int kRNonPositiveN = opencuda::cublas::kCopySwapRejectNonPositiveN;
constexpr int kRZeroInc = opencuda::cublas::kCopySwapRejectZeroInc;
constexpr int kRStrideOverflow = opencuda::cublas::kCopySwapRejectStrideOverflow;
constexpr int kRStream = opencuda::cublas::kCopySwapRejectStream;
constexpr int kRTmpAlloc = opencuda::cublas::kCopySwapRejectTmpAlloc;
constexpr int kRDriverMemcpy = opencuda::cublas::kCopySwapRejectDriverMemcpy;

// ── 24 个官方签名的显式 typedef（逐字对齐 cublas_api.h / cublas.h）───────────
// v2 32 位（8 个；copy 的 x 是 const，swap 的 x/y 均非 const —— 官方声明如此）。
using ScopyV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const float*, int, float*, int);
using DcopyV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const double*, int, double*, int);
using CcopyV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const cuComplex*, int, cuComplex*, int);
using ZcopyV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const cuDoubleComplex*, int, cuDoubleComplex*, int);
using SswapV2Fn = cublasStatus_t (*)(cublasHandle_t, int, float*, int, float*, int);
using DswapV2Fn = cublasStatus_t (*)(cublasHandle_t, int, double*, int, double*, int);
using CswapV2Fn = cublasStatus_t (*)(cublasHandle_t, int, cuComplex*, int, cuComplex*, int);
using ZswapV2Fn = cublasStatus_t (*)(cublasHandle_t, int, cuDoubleComplex*, int, cuDoubleComplex*, int);
// v2 64 位（8 个）。
using Scopy64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const float*, int64_t, float*, int64_t);
using Dcopy64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const double*, int64_t, double*, int64_t);
using Ccopy64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const cuComplex*, int64_t, cuComplex*, int64_t);
using Zcopy64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const cuDoubleComplex*, int64_t, cuDoubleComplex*, int64_t);
using Sswap64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, float*, int64_t, float*, int64_t);
using Dswap64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, double*, int64_t, double*, int64_t);
using Cswap64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, cuComplex*, int64_t, cuComplex*, int64_t);
using Zswap64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, cuDoubleComplex*, int64_t, cuDoubleComplex*, int64_t);
// v1 legacy（8 个；cublas.h 旧原型：无 handle、void 返回）。
using ScopyV1Fn = void (*)(int, const float*, int, float*, int);
using DcopyV1Fn = void (*)(int, const double*, int, double*, int);
using CcopyV1Fn = void (*)(int, const cuComplex*, int, cuComplex*, int);
using ZcopyV1Fn = void (*)(int, const cuDoubleComplex*, int, cuDoubleComplex*, int);
using SswapV1Fn = void (*)(int, float*, int, float*, int);
using DswapV1Fn = void (*)(int, double*, int, double*, int);
using CswapV1Fn = void (*)(int, cuComplex*, int, cuComplex*, int);
using ZswapV1Fn = void (*)(int, cuDoubleComplex*, int, cuDoubleComplex*, int);

// ── 官方的公开 getter（不解引用官方的不透明结构体 —— §7.2 红线）──────────────
using GetStreamFn = decltype(&::cublasGetStream_v2);

GetStreamFn ResolveGetStream() {
  return opencuda::forward::ResolveAs<GetStreamFn>("cublasGetStream_v2", "cublas");
}

// ── 驱动子集（dlopen libcuda.so.1；与 cublas_gemm_batched_family.cc 同款 ——
//    绝不产生 NEEDED libcuda.so.1，ADR-002）──────────────────────────────────
struct DriverSubset {
  CUresult (*memcpy_dtod_async)(CUdeviceptr, CUdeviceptr, size_t, CUstream) = nullptr;
  CUresult (*mem_alloc_async)(CUdeviceptr*, size_t, CUstream) = nullptr;
  CUresult (*mem_free_async)(CUdeviceptr, CUstream) = nullptr;
  bool ok = false;
};

DriverSubset& DriverSubsetRef() {
  static DriverSubset* api = [] {
    DriverSubset* a = new DriverSubset();
    void* handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
      return a;
    }
    a->memcpy_dtod_async = reinterpret_cast<decltype(a->memcpy_dtod_async)>(
        dlsym(handle, "cuMemcpyDtoDAsync_v2"));
    a->mem_alloc_async = reinterpret_cast<decltype(a->mem_alloc_async)>(
        dlsym(handle, "cuMemAllocAsync"));
    a->mem_free_async = reinterpret_cast<decltype(a->mem_free_async)>(
        dlsym(handle, "cuMemFreeAsync"));
    a->ok = a->memcpy_dtod_async != nullptr && a->mem_alloc_async != nullptr &&
            a->mem_free_async != nullptr;
    return a;
  }();
  return *api;
}

// 驱动错误码 → cublasStatus_t（固定映射，不伪造成功）。与 cublas_gemm_ex.cc /
// cublas_gemm_batched_family.cc 的同名映射逐条一致（ADR-003 §2.4）。
cublasStatus_t MapDriverErrorToCublasStatus(int driver_error) {
  switch (driver_error) {
    case CUDA_ERROR_INVALID_CONTEXT:
    case CUDA_ERROR_NOT_INITIALIZED:
    case CUDA_ERROR_DEINITIALIZED:
    case CUDA_ERROR_NO_DEVICE:
    case CUDA_ERROR_INVALID_DEVICE:
      return CUBLAS_STATUS_NOT_INITIALIZED;
    default:
      return CUBLAS_STATUS_EXECUTION_FAILED;
  }
}

// |inc|（inc < 0 时 = ~inc + 1 —— 对 INT64_MIN 也安全，得到 2^63）。
uint64_t AbsInc(int64_t inc) {
  return (inc < 0) ? ((~static_cast<uint64_t>(inc)) + 1ULL)
                   : static_cast<uint64_t>(inc);
}

// 最大槽位（元素单位）= (n-1)·|inc|。n ≥ 1（准入已保证）。溢出 → false。
bool MaxSlot(int64_t n, int64_t inc, uint64_t* out) {
  const uint64_t mag = AbsInc(inc);
  const uint64_t count = static_cast<uint64_t>(n - 1);  // n ≥ 1 → ≥ 0
  if (mag != 0 && count > UINT64_MAX / mag) {
    return false;
  }
  *out = count * mag;
  return true;
}

// 跨度检查：两个向量各自的 (最大槽位 + 1)·元素大小 都必须放得进 size_t
// （连续路径 inc=1 时即 n·es —— 同一公式覆盖）。溢出 → false → 转发。
bool CheckSpanFits(int64_t n, int64_t incx, int64_t incy, size_t es) {
  uint64_t slot_x = 0, slot_y = 0;
  if (!MaxSlot(n, incx, &slot_x) || !MaxSlot(n, incy, &slot_y)) {
    return false;
  }
  if (slot_x == UINT64_MAX || slot_y == UINT64_MAX) {
    return false;
  }
  const uint64_t es64 = static_cast<uint64_t>(es);
  if (es64 != 0 && (slot_x + 1) > UINT64_MAX / es64) {
    return false;
  }
  if (es64 != 0 && (slot_y + 1) > UINT64_MAX / es64) {
    return false;
  }
  return true;
}

// 元素 i（0 ≤ i < n）的字节内槽位（元素单位）。
//   inc > 0 → i·inc；inc < 0 → (n-1-i)·|inc|（官方约定，见文件头）。
// 前提：CheckSpanFits 已过（本函数的输出必然 ≤ 已检查的最大槽位 → 不溢出；
// 保留检查是防御 —— 失败按执行错误处理，绝不伪造成功）。
bool ElementOffset(int64_t i, int64_t n, int64_t inc, uint64_t* out) {
  const uint64_t mag = AbsInc(inc);
  uint64_t index;
  if (inc > 0) {
    index = static_cast<uint64_t>(i);
  } else {
    index = static_cast<uint64_t>(n - 1 - i);  // 0 ≤ i < n → ≥ 0
  }
  if (mag != 0 && index > UINT64_MAX / mag) {
    return false;
  }
  *out = index * mag;
  return true;
}

// 一次 DtoD 入队。返回 0 = 成功；其他 = CUresult 原样（含驱动子集缺失）。
int EnqueueDtoD(CUdeviceptr dst, CUdeviceptr src, size_t bytes, CUstream stream) {
  DriverSubset& api = DriverSubsetRef();
  if (!api.ok) {
    return CUDA_ERROR_NOT_INITIALIZED;
  }
  return static_cast<int>(api.memcpy_dtod_async(dst, src, bytes, stream));
}

// ── 本地执行核心 ─────────────────────────────────────────────────────────────
// 准入（①–⑥，首个拒绝即计数 + 转发）→ 本地计数 → 入队（连续单段 / 逐元素）。
// 返回 true → 本地路径完结（*status = 最终返回值，**绝不**再转发）；
// 返回 false → 调用方转发放行（拒绝原因已计数；此时任何入队都还没发生）。
bool TryLocalCopySwap(cublasHandle_t handle, bool is_v2, int64_t n, int64_t incx,
                      int64_t incy, const void* x, void* y, size_t es,
                      bool is_swap, const char* symbol, cublasStatus_t* status) {
  // ① handle 非空（仅 v2；v1 无 handle 参数）。官方对 NULL handle 回
  //    NOT_INITIALIZED(1)（实测安全）→ 交给官方。
  if (is_v2 && handle == nullptr) {
    NoteCopySwapReject(kRNullHandle);
    return false;
  }
  // ② 数据指针非空：官方对 NULL x/y（n>0）回 rc=0（实测不崩）→ 交给官方。
  if (x == nullptr || y == nullptr) {
    NoteCopySwapReject(kRNullPointer);
    return false;
  }
  // ③ n ≥ 1：官方对 n ≤ 0 回 rc=0 no-op → 交给官方。
  if (n <= 0) {
    NoteCopySwapReject(kRNonPositiveN);
    return false;
  }
  // ④ inc ≠ 0：官方 inc=0 是「槽位 0 广播 / 重复交换」的奇特性（偶数 n swap
  //    恒等）—— 非文档化契约，不猜 → 交给官方。
  if (incx == 0 || incy == 0) {
    NoteCopySwapReject(kRZeroInc);
    return false;
  }
  // ⑤ 跨度/字节总量不溢出 size_t（_64 变体的大 n / 大 |inc| 在这里被拦）。
  if (!CheckSpanFits(n, incx, incy, es)) {
    NoteCopySwapReject(kRStrideOverflow);
    return false;
  }
  // ⑥ stream：v2 走公开 getter（读不到 → 无法定序 → 转发）；
  //    v1 无 handle → legacy 默认流（NULL；探针 v1order 实证官方口径）。
  CUstream stream = nullptr;
  if (is_v2) {
    GetStreamFn get_stream = ResolveGetStream();
    if (get_stream == nullptr) {
      NoteCopySwapReject(kRStream);
      return false;
    }
    cudaStream_t raw = nullptr;
    if (get_stream(handle, &raw) != CUBLAS_STATUS_SUCCESS) {
      NoteCopySwapReject(kRStream);
      return false;
    }
    stream = reinterpret_cast<CUstream>(raw);
  }

  // ── 准入通过 → 本地计数（之后入队成不成就绪由 driver_memcpy 计数回答；
  //    与 SA-0097 的「local 计入准入、launch 计入结果」同款）─────────────────
  NoteCopySwapLocal(is_swap);
  const CUdeviceptr dx =
      reinterpret_cast<CUdeviceptr>(const_cast<void*>(x));
  const CUdeviceptr dy = reinterpret_cast<CUdeviceptr>(y);
  const bool contiguous = (incx == 1 && incy == 1);
  int rc = 0;
  DriverSubset& api = DriverSubsetRef();

  if (contiguous) {
    // 连续：单段 DtoD（字节数 = n·es；⑤ 已保证不溢出）。
    const size_t bytes = static_cast<size_t>(static_cast<uint64_t>(n) * es);
    if (is_swap) {
      // 交换 = 流序临时缓冲的三段 DtoD（无主机同步；捕获安全）。
      CUdeviceptr tmp = 0;
      if (!api.ok ||
          api.mem_alloc_async(&tmp, bytes, stream) != CUDA_SUCCESS) {
        NoteCopySwapReject(kRTmpAlloc);
        return false;  // 尚未入队 → 转发安全
      }
      rc = EnqueueDtoD(tmp, dx, bytes, stream);          // tmp ← x
      if (rc == 0) rc = EnqueueDtoD(dx, dy, bytes, stream);   // x ← y
      if (rc == 0) rc = EnqueueDtoD(dy, tmp, bytes, stream);  // y ← tmp
      api.mem_free_async(tmp, stream);  // 流序清理（best-effort；失败不致命）
    } else {
      rc = EnqueueDtoD(dy, dx, bytes, stream);  // y ← x
    }
  } else {
    // 非连续（inc>1 或 inc<0）：逐元素 DtoD（n 次入队；性能次优 ——
    // 观测面 = 0 调用，诚实标注；语义与官方逐位等价，差分实证）。
    CUdeviceptr tmp = 0;
    if (is_swap) {
      if (!api.ok || api.mem_alloc_async(&tmp, es, stream) != CUDA_SUCCESS) {
        NoteCopySwapReject(kRTmpAlloc);
        return false;  // 尚未入队 → 转发安全
      }
    }
    for (int64_t i = 0; i < n; ++i) {
      uint64_t ox = 0, oy = 0;
      if (!ElementOffset(i, n, incx, &ox) || !ElementOffset(i, n, incy, &oy)) {
        // 理论不可达（⑤ 已检查最坏情形）→ 防御：按执行错误处理（不伪造成功）。
        rc = CUDA_ERROR_INVALID_VALUE;
        break;
      }
      const CUdeviceptr px = dx + ox * es;
      const CUdeviceptr py = dy + oy * es;
      if (is_swap) {
        rc = EnqueueDtoD(tmp, px, es, stream);
        if (rc == 0) rc = EnqueueDtoD(px, py, es, stream);
        if (rc == 0) rc = EnqueueDtoD(py, tmp, es, stream);
      } else {
        rc = EnqueueDtoD(py, px, es, stream);
      }
      if (rc != 0) break;
    }
    if (is_swap && api.ok && tmp != 0) {
      api.mem_free_async(tmp, stream);
    }
  }

  if (rc == 0) {
    // 本地路径要手动打点（转发层即探针，§6.2）。
    opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
    *status = CUBLAS_STATUS_SUCCESS;
    return true;
  }
  // 入队失败（**可能已部分入队 → 绝不转发**，转发会二次执行）：
  // 计数归因 + 映射成真实错误返回（§5.3 不伪造成功）。
  NoteCopySwapReject(kRDriverMemcpy);
  opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
  *status = MapDriverErrorToCublasStatus(rc);
  return true;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// v2 32 位（8 个）—— 签名写在一行里（gen_forwarders.py 的自动扫描要认出
// 它们是「已实现的强定义」→ 弱桩自动剔除）
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasScopy_v2(cublasHandle_t handle, int n, const float* x, int incx, float* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalCopySwap(handle, true, n, incx, incy, x, y, 4, false, "cublasScopy_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ScopyV2Fn>(
      "cublas", "cublasScopy_v2", handle, n, x, incx, y, incy);
}

extern "C" cublasStatus_t cublasDcopy_v2(cublasHandle_t handle, int n, const double* x, int incx, double* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalCopySwap(handle, true, n, incx, incy, x, y, 8, false, "cublasDcopy_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DcopyV2Fn>(
      "cublas", "cublasDcopy_v2", handle, n, x, incx, y, incy);
}

extern "C" cublasStatus_t cublasCcopy_v2(cublasHandle_t handle, int n, const cuComplex* x, int incx, cuComplex* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalCopySwap(handle, true, n, incx, incy, x, y, 8, false, "cublasCcopy_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CcopyV2Fn>(
      "cublas", "cublasCcopy_v2", handle, n, x, incx, y, incy);
}

extern "C" cublasStatus_t cublasZcopy_v2(cublasHandle_t handle, int n, const cuDoubleComplex* x, int incx, cuDoubleComplex* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalCopySwap(handle, true, n, incx, incy, x, y, 16, false, "cublasZcopy_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZcopyV2Fn>(
      "cublas", "cublasZcopy_v2", handle, n, x, incx, y, incy);
}

extern "C" cublasStatus_t cublasSswap_v2(cublasHandle_t handle, int n, float* x, int incx, float* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalCopySwap(handle, true, n, incx, incy, x, y, 4, true, "cublasSswap_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SswapV2Fn>(
      "cublas", "cublasSswap_v2", handle, n, x, incx, y, incy);
}

extern "C" cublasStatus_t cublasDswap_v2(cublasHandle_t handle, int n, double* x, int incx, double* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalCopySwap(handle, true, n, incx, incy, x, y, 8, true, "cublasDswap_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DswapV2Fn>(
      "cublas", "cublasDswap_v2", handle, n, x, incx, y, incy);
}

extern "C" cublasStatus_t cublasCswap_v2(cublasHandle_t handle, int n, cuComplex* x, int incx, cuComplex* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalCopySwap(handle, true, n, incx, incy, x, y, 8, true, "cublasCswap_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CswapV2Fn>(
      "cublas", "cublasCswap_v2", handle, n, x, incx, y, incy);
}

extern "C" cublasStatus_t cublasZswap_v2(cublasHandle_t handle, int n, cuDoubleComplex* x, int incx, cuDoubleComplex* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalCopySwap(handle, true, n, incx, incy, x, y, 16, true, "cublasZswap_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZswapV2Fn>(
      "cublas", "cublasZswap_v2", handle, n, x, incx, y, incy);
}

// ════════════════════════════════════════════════════════════════════════════
// v2 64 位（8 个）—— int64 n / int64 inc（范围检查在⑤：跨度溢出 → 转发）
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasScopy_v2_64(cublasHandle_t handle, int64_t n, const float* x, int64_t incx, float* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalCopySwap(handle, true, n, incx, incy, x, y, 4, false, "cublasScopy_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Scopy64Fn>(
      "cublas", "cublasScopy_v2_64", handle, n, x, incx, y, incy);
}

extern "C" cublasStatus_t cublasDcopy_v2_64(cublasHandle_t handle, int64_t n, const double* x, int64_t incx, double* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalCopySwap(handle, true, n, incx, incy, x, y, 8, false, "cublasDcopy_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Dcopy64Fn>(
      "cublas", "cublasDcopy_v2_64", handle, n, x, incx, y, incy);
}

extern "C" cublasStatus_t cublasCcopy_v2_64(cublasHandle_t handle, int64_t n, const cuComplex* x, int64_t incx, cuComplex* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalCopySwap(handle, true, n, incx, incy, x, y, 8, false, "cublasCcopy_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Ccopy64Fn>(
      "cublas", "cublasCcopy_v2_64", handle, n, x, incx, y, incy);
}

extern "C" cublasStatus_t cublasZcopy_v2_64(cublasHandle_t handle, int64_t n, const cuDoubleComplex* x, int64_t incx, cuDoubleComplex* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalCopySwap(handle, true, n, incx, incy, x, y, 16, false, "cublasZcopy_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zcopy64Fn>(
      "cublas", "cublasZcopy_v2_64", handle, n, x, incx, y, incy);
}

extern "C" cublasStatus_t cublasSswap_v2_64(cublasHandle_t handle, int64_t n, float* x, int64_t incx, float* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalCopySwap(handle, true, n, incx, incy, x, y, 4, true, "cublasSswap_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Sswap64Fn>(
      "cublas", "cublasSswap_v2_64", handle, n, x, incx, y, incy);
}

extern "C" cublasStatus_t cublasDswap_v2_64(cublasHandle_t handle, int64_t n, double* x, int64_t incx, double* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalCopySwap(handle, true, n, incx, incy, x, y, 8, true, "cublasDswap_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Dswap64Fn>(
      "cublas", "cublasDswap_v2_64", handle, n, x, incx, y, incy);
}

extern "C" cublasStatus_t cublasCswap_v2_64(cublasHandle_t handle, int64_t n, cuComplex* x, int64_t incx, cuComplex* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalCopySwap(handle, true, n, incx, incy, x, y, 8, true, "cublasCswap_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Cswap64Fn>(
      "cublas", "cublasCswap_v2_64", handle, n, x, incx, y, incy);
}

extern "C" cublasStatus_t cublasZswap_v2_64(cublasHandle_t handle, int64_t n, cuDoubleComplex* x, int64_t incx, cuDoubleComplex* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalCopySwap(handle, true, n, incx, incy, x, y, 16, true, "cublasZswap_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zswap64Fn>(
      "cublas", "cublasZswap_v2_64", handle, n, x, incx, y, incy);
}

// ════════════════════════════════════════════════════════════════════════════
// v1 legacy（8 个）—— cublas.h 旧原型：无 handle、void 返回。
// stream = legacy 默认流（NULL）；void 契约 → 本地路径的映射错误无法上报
// （官方 v1 同样无法上报）→ 计数归因后吞掉。
// ════════════════════════════════════════════════════════════════════════════

extern "C" void cublasScopy(int n, const float* x, int incx, float* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalCopySwap(nullptr, false, n, incx, incy, x, y, 4, false, "cublasScopy", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ScopyV1Fn>(
      "cublas", "cublasScopy", n, x, incx, y, incy);
}

extern "C" void cublasDcopy(int n, const double* x, int incx, double* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalCopySwap(nullptr, false, n, incx, incy, x, y, 8, false, "cublasDcopy", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<DcopyV1Fn>(
      "cublas", "cublasDcopy", n, x, incx, y, incy);
}

extern "C" void cublasCcopy(int n, const cuComplex* x, int incx, cuComplex* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalCopySwap(nullptr, false, n, incx, incy, x, y, 8, false, "cublasCcopy", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<CcopyV1Fn>(
      "cublas", "cublasCcopy", n, x, incx, y, incy);
}

extern "C" void cublasZcopy(int n, const cuDoubleComplex* x, int incx, cuDoubleComplex* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalCopySwap(nullptr, false, n, incx, incy, x, y, 16, false, "cublasZcopy", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ZcopyV1Fn>(
      "cublas", "cublasZcopy", n, x, incx, y, incy);
}

extern "C" void cublasSswap(int n, float* x, int incx, float* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalCopySwap(nullptr, false, n, incx, incy, x, y, 4, true, "cublasSswap", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<SswapV1Fn>(
      "cublas", "cublasSswap", n, x, incx, y, incy);
}

extern "C" void cublasDswap(int n, double* x, int incx, double* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalCopySwap(nullptr, false, n, incx, incy, x, y, 8, true, "cublasDswap", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<DswapV1Fn>(
      "cublas", "cublasDswap", n, x, incx, y, incy);
}

extern "C" void cublasCswap(int n, cuComplex* x, int incx, cuComplex* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalCopySwap(nullptr, false, n, incx, incy, x, y, 8, true, "cublasCswap", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<CswapV1Fn>(
      "cublas", "cublasCswap", n, x, incx, y, incy);
}

extern "C" void cublasZswap(int n, cuDoubleComplex* x, int incx, cuDoubleComplex* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalCopySwap(nullptr, false, n, incx, incy, x, y, 16, true, "cublasZswap", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ZswapV1Fn>(
      "cublas", "cublasZswap", n, x, incx, y, incy);
}

// ── 对外观测钩子（opencuda_cublas_* → 被版本脚本导出；零行为变化：只读计数，
//    绝不影响准入判定、转发行为与返回值）──────────────────────────────────────────

// copy 族本地路径累计次数（路由证明的分母之一）。
extern "C" unsigned long long opencuda_cublas_copy_local_count(void) {
  opencuda::cublas::CopySwapStats& stats = opencuda::cublas::CopySwapStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.copy_local;
}

// swap 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_swap_local_count(void) {
  opencuda::cublas::CopySwapStats& stats = opencuda::cublas::CopySwapStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.swap_local;
}

// 准入通过（进入本地路径）的总累计次数 = copy + swap。
extern "C" unsigned long long opencuda_cublas_copyswap_admit_local_count(void) {
  opencuda::cublas::CopySwapStats& stats = opencuda::cublas::CopySwapStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local;
}

// 某个准入拒绝原因的累计次数。reason 取 cublas_copy_swap_stats.h 的枚举值；
// 越界（负数或 >= kCopySwapRejectReasonCount）返回 0。
extern "C" unsigned long long opencuda_cublas_copyswap_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kCopySwapRejectReasonCount) {
    return 0;
  }
  opencuda::cublas::CopySwapStats& stats = opencuda::cublas::CopySwapStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}

// 一行摘要（「name=count;...;name=count;local=N」，全部原因按枚举顺序）。
// 返回内部缓冲的指针：调用方不得保存，也不得跨线程使用（下一次计数会覆盖它）。
extern "C" const char* opencuda_cublas_copyswap_reject_summary(void) {
  opencuda::cublas::CopySwapStats& stats = opencuda::cublas::CopySwapStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}

// 清空全部准入计数与摘要（单测/差分每个用例开始前调用，保证互不干扰）。
extern "C" void opencuda_cublas_copyswap_admit_reset_stats(void) {
  opencuda::cublas::CopySwapStats& stats = opencuda::cublas::CopySwapStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kCopySwapRejectReasonCount;
       ++reason) {
    stats.reject[reason] = 0;
  }
  stats.local = 0;
  stats.copy_local = 0;
  stats.swap_local = 0;
  stats.summary.clear();
}