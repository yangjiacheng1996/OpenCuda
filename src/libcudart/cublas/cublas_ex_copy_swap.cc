// OpenCuda · cuBLAS · **Ex untyped copy / swap 族**（4 个 —— 本地路径 = DtoD 组合，
// 机制照 SA-0111 cublas_copy_swap.cc 同款；Ex untyped = 类型分派包装）
//
// 任务：T-cublas-v1-l1-ex-family · SA-0117（类 (iii) 爬坡第八 batch）
//
// ── 本文件负责的符号（full_surface 实核 4 个；官方 libcublas.so.13 全部导出）──
//
//   cublasCopyEx / cublasCopyEx_64 / cublasSwapEx / cublasSwapEx_64（Ex API 仅 v2，
//   无 v1 legacy 变体 —— cublas.h 不声明）。
//
// ── 语义（官方公开文档 + 头文件 + **值级探针**三重锚定）──────────────────────
//
//   copy: y[i] := x[i]（BLAS level-1；n = 元素个数）
//   swap: x[i] <-> y[i]（对称交换；无算术）
//   步长约定 = SA-0111 typed 族同款（inc>0 → i·inc；inc<0 → (n-1-i)·|inc|
//   跨度内反向 —— copy/swap typed 已 T 的同款索引变换）。
//   **同型准入**（xType == yType ∈ {R_32F, R_64F, C_32F, C_64F}）：
//   2026-12-10 exfam 探针逐位实证与 typed 一致（copyex32/64/c32/z64 +
//   swapex32/64/c32/z64 全 bitwise=1）→ 类型分派到元素大小（4/8/8/16 字节）。
//   **混型（xType≠yType）官方 rc=15**（copyex_mix/swapex_mix 探针）→ 转发。
//   CopyEx R_16F 官方 rc=0（内部支持 half copy，本批不做 → 转发，ex_combo 计数）。
//   未知 xType → CopyEx rc=15（copyex_bad 探针）→ 转发。
//
// ── 官方边界行为（SA-0111 先例 + 本批探针，全部安全不崩 —— 可进共享单测）──────
//
//   n ≤ 0 → rc=0 no-op；x 或 y = NULL → rc=0；handle = NULL → rc=1；inc = 0 → rc=0
//   （奇特性）→ 以上全部**转发**（官方定真相；拒绝计数只做归因）。
//
// ── 实现选择（任务书 §二：复用 SA-0111 copy/swap —— 红线 B 既有零改动 → 新文件
//   同款机制，不复用其匿名 namespace 内部函数）──────────────────────────────────
//
//   copy 连续（incx=incy=1）：单段 cuMemcpyDtoDAsync_v2（字节数 = n·es，精确）。
//   copy 非连续：逐元素 DtoD（n 次入队；性能次优 —— 观测面 = 0 调用，诚实标注）。
//   swap：流序临时缓冲 cuMemAllocAsync 的三段 DtoD + cuMemFreeAsync（无主机同步，
//   流捕获安全 —— SA-0111 同款）。
//   stream：v2 公开 getter（cublasGetStream_v2，绝不解引用官方不透明结构体）。
//
// ── 错误处理（§5.3「不要伪造成功」）──────────────────────────────────────────
//
//   驱动错误绝不吞掉：入队失败 → 映射成真实 cublasStatus_t 返回。
//   ⚠ 入队**中途**失败（部分工作已入队）→ **绝不转发**（转发会二次执行）→
//   返回映射错误；只有「任何入队之前」的拒绝才转发放行。

#include <cublas_api.h>
#include <cuda.h>   // CUresult / CUstream / CUdeviceptr（不调用任何驱动的头文件函数）

#include <cstdint>
#include <dlfcn.h>
#include <mutex>

#include "forward/forward_dispatch.h"
#include "libcudart/cublas/cublas_ex_copy_swap_stats.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

using opencuda::cublas::NoteExCopySwapLocal;
using opencuda::cublas::NoteExCopySwapReject;

// 拒绝原因的短名（枚举定义在 cublas_ex_copy_swap_stats.h；顺序 = 检查顺序）。
constexpr int kRNullHandle = opencuda::cublas::kExCopySwapRejectNullHandle;
constexpr int kRNullPointer = opencuda::cublas::kExCopySwapRejectNullPointer;
constexpr int kRNonPositiveN = opencuda::cublas::kExCopySwapRejectNonPositiveN;
constexpr int kRZeroInc = opencuda::cublas::kExCopySwapRejectZeroInc;
constexpr int kRStrideOverflow = opencuda::cublas::kExCopySwapRejectStrideOverflow;
constexpr int kRExCombo = opencuda::cublas::kExCopySwapRejectExCombo;
constexpr int kRStream = opencuda::cublas::kExCopySwapRejectStream;
constexpr int kRTmpAlloc = opencuda::cublas::kExCopySwapRejectTmpAlloc;
constexpr int kRDriverMemcpy = opencuda::cublas::kExCopySwapRejectDriverMemcpy;

// ── 4 个官方签名的显式 typedef（逐字对齐 cublas_api.h）───────────────────────
using CopyExFn = cublasStatus_t (*)(cublasHandle_t, int, const void*, cudaDataType, int, void*, cudaDataType, int);
using CopyEx64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const void*, cudaDataType, int64_t, void*, cudaDataType, int64_t);
using SwapExFn = cublasStatus_t (*)(cublasHandle_t, int, void*, cudaDataType, int, void*, cudaDataType, int);
using SwapEx64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, void*, cudaDataType, int64_t, void*, cudaDataType, int64_t);

// ── 官方的公开 getter（不解引用官方的不透明结构体 —— §7.2 红线）──────────────
using GetStreamFn = decltype(&::cublasGetStream_v2);

GetStreamFn ResolveGetStream() {
  return opencuda::forward::ResolveAs<GetStreamFn>("cublasGetStream_v2", "cublas");
}

// ── 驱动子集（dlopen libcuda.so.1；与 cublas_copy_swap.cc 同款 ——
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

// 驱动错误码 → cublasStatus_t（与 cublas_copy_swap.cc 同款固定映射）。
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

// 跨度检查：两个向量各自的 (最大槽位 + 1)·元素大小 都必须放得进 size_t。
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
//   inc > 0 → i·inc；inc < 0 → (n-1-i)·|inc|（官方约定，SA-0111 同款）。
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

// Ex 同型组合 → 元素大小（字节）；非同型 / 非四类型 → false → 转发。
// （copyex_mix/swapex_mix 探针：混型官方 rc=15；copyex16：R_16F 官方 rc=0 但
//  本批不做 → 转发；copyex_bad：未知 rc=15。）
bool ExCopyComboToEs(cudaDataType xt, cudaDataType yt, size_t* es) {
  if (xt != yt) return false;  // 混型官方 rc=15（探针实证）
  switch (xt) {
    case CUDA_R_32F: *es = 4; return true;   // float
    case CUDA_R_64F: *es = 8; return true;   // double
    case CUDA_C_32F: *es = 8; return true;   // cuComplex（纯字节搬运）
    case CUDA_C_64F: *es = 16; return true;  // cuDoubleComplex（纯字节搬运）
    default: return false;  // R_16F/R_16BF/未知 → 转发
  }
}

// ── 本地执行核心 ─────────────────────────────────────────────────────────────
// 准入（①–⑦，首个拒绝即计数 + 转发）→ 本地计数 → 入队（连续单段 / 逐元素）。
// 返回 true → 本地路径完结（*status = 最终返回值，**绝不**再转发）；
// 返回 false → 调用方转发放行（拒绝原因已计数；此时任何入队都还没发生）。
bool TryLocalExCopySwap(cublasHandle_t handle, int64_t n, int64_t incx, int64_t incy,
                        const void* x, void* y, cudaDataType xt, cudaDataType yt,
                        bool is_swap, const char* symbol, cublasStatus_t* status) {
  // ① handle 非空。官方对 NULL handle 回 NOT_INITIALIZED(1)（SA-0111 实证）→ 转发。
  if (handle == nullptr) {
    NoteExCopySwapReject(kRNullHandle);
    return false;
  }
  // ② 数据指针非空：官方对 NULL x/y（n>0）回 rc=0（SA-0111 实证不崩）→ 转发。
  if (x == nullptr || y == nullptr) {
    NoteExCopySwapReject(kRNullPointer);
    return false;
  }
  // ③ n ≥ 1：官方对 n ≤ 0 回 rc=0 no-op → 转发。
  if (n <= 0) {
    NoteExCopySwapReject(kRNonPositiveN);
    return false;
  }
  // ④ inc ≠ 0：官方 inc=0 是「槽位 0 广播 / 重复交换」奇特性 → 转发。
  if (incx == 0 || incy == 0) {
    NoteExCopySwapReject(kRZeroInc);
    return false;
  }
  // ⑤ 同型四类型准入（混型/R_16F/未知 → 转发，官方 rc=15 或本批不做）。
  size_t es = 0;
  if (!ExCopyComboToEs(xt, yt, &es)) {
    NoteExCopySwapReject(kRExCombo);
    return false;
  }
  // ⑥ 跨度/字节总量不溢出 size_t（_64 变体的大 n / 大 |inc| 在这里被拦）。
  if (!CheckSpanFits(n, incx, incy, es)) {
    NoteExCopySwapReject(kRStrideOverflow);
    return false;
  }
  // ⑦ stream：v2 公开 getter（读不到 → 无法定序 → 转发）。
  GetStreamFn get_stream = ResolveGetStream();
  if (get_stream == nullptr) {
    NoteExCopySwapReject(kRStream);
    return false;
  }
  cudaStream_t raw = nullptr;
  if (get_stream(handle, &raw) != CUBLAS_STATUS_SUCCESS) {
    NoteExCopySwapReject(kRStream);
    return false;
  }
  const CUstream stream = reinterpret_cast<CUstream>(raw);

  // ── 准入通过 → 本地计数（之后入队成不成就绪由 driver_memcpy 计数回答）──────
  NoteExCopySwapLocal(is_swap ? opencuda::cublas::kExCopySwapFamSwap
                              : opencuda::cublas::kExCopySwapFamCopy);
  const CUdeviceptr dx = reinterpret_cast<CUdeviceptr>(const_cast<void*>(x));
  const CUdeviceptr dy = reinterpret_cast<CUdeviceptr>(y);
  const bool contiguous = (incx == 1 && incy == 1);
  int rc = 0;
  DriverSubset& api = DriverSubsetRef();

  if (contiguous) {
    const size_t bytes = static_cast<size_t>(static_cast<uint64_t>(n) * es);
    if (is_swap) {
      CUdeviceptr tmp = 0;
      if (!api.ok || api.mem_alloc_async(&tmp, bytes, stream) != CUDA_SUCCESS) {
        NoteExCopySwapReject(kRTmpAlloc);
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
    CUdeviceptr tmp = 0;
    if (is_swap) {
      if (!api.ok || api.mem_alloc_async(&tmp, es, stream) != CUDA_SUCCESS) {
        NoteExCopySwapReject(kRTmpAlloc);
        return false;  // 尚未入队 → 转发安全
      }
    }
    for (int64_t i = 0; i < n; ++i) {
      uint64_t ox = 0, oy = 0;
      if (!ElementOffset(i, n, incx, &ox) || !ElementOffset(i, n, incy, &oy)) {
        rc = CUDA_ERROR_INVALID_VALUE;  // 理论不可达（⑥ 已查最坏情形）→ 防御。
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
    opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
    *status = CUBLAS_STATUS_SUCCESS;
    return true;
  }
  // 入队失败（**可能已部分入队 → 绝不转发**）：计数归因 + 映射。
  NoteExCopySwapReject(kRDriverMemcpy);
  opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
  *status = MapDriverErrorToCublasStatus(rc);
  return true;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 4 个强定义 —— 同型四类型准入 → 本地 DtoD；其余 → 转发（ex_combo 计数）。
// 强定义写在一行（gen_forwarders.py 的自动扫描要认出它们是「已实现的强定义」）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasCopyEx(cublasHandle_t handle, int n, const void* x, cudaDataType xType, int incx, void* y, cudaDataType yType, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalExCopySwap(handle, n, incx, incy, x, y, xType, yType, false, "cublasCopyEx", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CopyExFn>(
      "cublas", "cublasCopyEx", handle, n, x, xType, incx, y, yType, incy);
}

extern "C" cublasStatus_t cublasCopyEx_64(cublasHandle_t handle, int64_t n, const void* x, cudaDataType xType, int64_t incx, void* y, cudaDataType yType, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalExCopySwap(handle, n, incx, incy, x, y, xType, yType, false, "cublasCopyEx_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CopyEx64Fn>(
      "cublas", "cublasCopyEx_64", handle, n, x, xType, incx, y, yType, incy);
}

extern "C" cublasStatus_t cublasSwapEx(cublasHandle_t handle, int n, void* x, cudaDataType xType, int incx, void* y, cudaDataType yType, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalExCopySwap(handle, n, incx, incy, x, y, xType, yType, true, "cublasSwapEx", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SwapExFn>(
      "cublas", "cublasSwapEx", handle, n, x, xType, incx, y, yType, incy);
}

extern "C" cublasStatus_t cublasSwapEx_64(cublasHandle_t handle, int64_t n, void* x, cudaDataType xType, int64_t incx, void* y, cudaDataType yType, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalExCopySwap(handle, n, incx, incy, x, y, xType, yType, true, "cublasSwapEx_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SwapEx64Fn>(
      "cublas", "cublasSwapEx_64", handle, n, x, xType, incx, y, yType, incy);
}

// ── 对外观测钩子（opencuda_cublas_excopy_* → 被 cublas 产物 hook_patterns 导出；
//    零行为变化：只读计数，绝不影响准入判定、转发行为与返回值）──────────────────

// Ex copy/swap 准入通过（进入本地路径）的总累计次数。
extern "C" unsigned long long opencuda_cublas_excopy_admit_local_count(void) {
  opencuda::cublas::ExCopySwapStats& stats = opencuda::cublas::ExCopySwapStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local;
}
// copy 族本地路径累计次数（CopyEx / CopyEx_64）。
extern "C" unsigned long long opencuda_cublas_excopy_copy_local_count(void) {
  opencuda::cublas::ExCopySwapStats& stats = opencuda::cublas::ExCopySwapStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.copy_local;
}
// swap 族本地路径累计次数（SwapEx / SwapEx_64）。
extern "C" unsigned long long opencuda_cublas_excopy_swap_local_count(void) {
  opencuda::cublas::ExCopySwapStats& stats = opencuda::cublas::ExCopySwapStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.swap_local;
}
// 某个准入拒绝原因的累计次数。reason 越界返回 0。
extern "C" unsigned long long opencuda_cublas_excopy_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kExCopySwapRejectReasonCount) {
    return 0;
  }
  opencuda::cublas::ExCopySwapStats& stats = opencuda::cublas::ExCopySwapStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}
// 一行摘要（「name=count;...;local=N」）。返回内部缓冲指针（调用方不得保存/跨线程）。
extern "C" const char* opencuda_cublas_excopy_reject_summary(void) {
  opencuda::cublas::ExCopySwapStats& stats = opencuda::cublas::ExCopySwapStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}
// 清空全部准入计数与摘要（单测/差分每个用例开始前调用）。
extern "C" void opencuda_cublas_excopy_admit_reset_stats(void) {
  opencuda::cublas::ExCopySwapStats& stats = opencuda::cublas::ExCopySwapStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kExCopySwapRejectReasonCount; ++reason) {
    stats.reject[reason] = 0;
  }
  stats.local = 0;
  stats.copy_local = 0;
  stats.swap_local = 0;
  stats.summary.clear();
}
