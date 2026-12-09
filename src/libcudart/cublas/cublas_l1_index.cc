// OpenCuda · cuBLAS · 经典 **V1 L1 index 族**（amin —— 本地路径 = amin 比较归约
// 内核；IaminEx 同构四类型复用 typed 内核）
//
// 任务：T-cublas-v1-l1-ex-family · SA-0117（类 (iii) 爬坡第八 batch）
//
// ── 本文件负责的符号（full_surface 实核 14 个；官方 libcublas.so.13 全部导出）──
//
//   amin 族（14 = **本地实现**）：I(samin|damax→**amin**|camax|zamax→**amin**)
//   × {v1 base, _v2, _v2_64}（12）+ IaminEx / IaminEx_64（2，同构四类型组合复用
//   typed 内核）。语义 = 探针钉死（2026-12-10，~/sa0117/probe/）：
//   * 判据：实数 = fabs(x)（mixsign 探针 {5,-9,3}→3 钉死幅值非值）；复数 =
//     hypot(re,im) **真幅值**（cplx_sqovf 探针 {(1.5e19,1.5e19),(2e19,0)}→2 钉死
//     非 re²+im² —— 平方判据两者皆 inf → 无 min → tie → 1，幅值判据 2e19 更小 → 2）；
//   * tie → 首个（tie {2,5,2}→1 / cplx_tie→1）；NaN 跳过（nan_first {nan,2,1}→3 /
//     nan_mid→3 / cplx_nan→2：NaN 比较恒 false）；全 NaN → idx=1（nan_all：无胜者
//     默认首元素，与 amax 先例一致）；±0/inf tie → 首个/非 min；
//   * 1-based 索引（base {5,2,9}→2；v64 int64 同值）；
//   * 内核结构 = SA-0114 amax（reduce_kernel.cu）的**比较反相**（独立新文件 ——
//     红线 B：既有内核零改动；单块条带 + 固定树合并；无 atomics；跨运行逐位一致）。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D）：14 个符号全部由 libcublas.so.13 导出；libcublasLt 不导出 →
// 库标识 = "cublas"。钩子 opencuda_cublas_l1index_* 只出现在本产物（carriers hook）。
//
// ── 签名陷阱与注释风格（SA-0097/0105/0111/0112/0113/0114 同款纪律）──────────────────
//
//   * 兜底转发一律**显式 typedef**（14 个 Fn 手写，逐字对齐 cublas_api.h / cublas.h）；
//   * gen_forwarders.py 按「行首完整定义形态」扫强定义 → 强定义**写在一行里**，
//     且本文件只用 // 行注释、注释里不写任何符号的完整定义形态；
//   * v1 base 名（cublasIsamin 等）在 cublas_v2.h 有 #define → _v2 兼容宏，但本文件
//     **不含** cublas_v2.h（只含 cublas_api.h —— 不声明 base 名、无宏）→ 定义不被改写。

#include <cublas_api.h>
#include <cuda.h>  // CUresult / CUstream / CUdeviceptr（不调用任何驱动的头文件函数）

#include <cmath>
#include <cstdint>
#include <dlfcn.h>
#include <mutex>

#include "forward/forward_dispatch.h"
#include "kernels/amin_launcher.h"
#include "libcudart/cublas/cublas_l1_index_stats.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

using opencuda::cublas::NoteL1IndexLocal;
using opencuda::cublas::NoteL1IndexReject;
using opencuda::kernels::AminKind;
using opencuda::kernels::AminProblem;
using opencuda::kernels::kAminIsamin;
using opencuda::kernels::kAminIdamin;
using opencuda::kernels::kAminIcamin;
using opencuda::kernels::kAminIzamin;

// 拒绝原因短名（枚举在 cublas_l1_index_stats.h；顺序 = 检查顺序）。
constexpr int kRNullHandle = opencuda::cublas::kL1IndexRejectNullHandle;
constexpr int kRNullPointer = opencuda::cublas::kL1IndexRejectNullPointer;
constexpr int kRNonPositiveN = opencuda::cublas::kL1IndexRejectNonPositiveN;
constexpr int kRZeroInc = opencuda::cublas::kL1IndexRejectZeroInc;
constexpr int kRNegativeInc = opencuda::cublas::kL1IndexRejectNegativeInc;
constexpr int kRStrideOverflow = opencuda::cublas::kL1IndexRejectStrideOverflow;
constexpr int kRDeviceMode = opencuda::cublas::kL1IndexRejectDeviceMode;
constexpr int kRStream = opencuda::cublas::kL1IndexRejectStream;
constexpr int kRExCombo = opencuda::cublas::kL1IndexRejectExCombo;
constexpr int kRDriverLaunch = opencuda::cublas::kL1IndexRejectDriverLaunch;

// ── 14 个官方签名的显式 typedef（逐字对齐 cublas_api.h / cublas.h）─────────────
// amin v2（4）。
using IsaminV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const float*, int, int*);
using IdaminV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const double*, int, int*);
using IcaminV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const cuComplex*, int, int*);
using IzaminV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const cuDoubleComplex*, int, int*);
// amin v2_64（4）。
using Isamin64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const float*, int64_t, int64_t*);
using Idamin64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const double*, int64_t, int64_t*);
using Icamin64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const cuComplex*, int64_t, int64_t*);
using Izamin64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const cuDoubleComplex*, int64_t, int64_t*);
// amin v1（4）：无 handle、返回值传值。
using IsaminV1Fn = int (*)(int, const float*, int);
using IdaminV1Fn = int (*)(int, const double*, int);
using IcaminV1Fn = int (*)(int, const cuComplex*, int);
using IzaminV1Fn = int (*)(int, const cuDoubleComplex*, int);
// Ex（2）。
using IaminExFn = cublasStatus_t (*)(cublasHandle_t, int, const void*, cudaDataType, int, int*);
using IaminEx64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const void*, cudaDataType, int64_t, int64_t*);

// ── 官方公开 getter（不解引用官方不透明结构体 —— §7.2 红线）────────────────────
using GetStreamFn = decltype(&::cublasGetStream_v2);
using GetPointerModeFn = decltype(&::cublasGetPointerMode_v2);

GetStreamFn ResolveGetStream() {
  return opencuda::forward::ResolveAs<GetStreamFn>("cublasGetStream_v2", "cublas");
}
GetPointerModeFn ResolveGetPointerMode() {
  return opencuda::forward::ResolveAs<GetPointerModeFn>("cublasGetPointerMode_v2", "cublas");
}

// 驱动错误码 → cublasStatus_t（与 cublas_reduce.cc 同款固定映射）。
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

// kind → 向量元素大小（字节）。
size_t ElemSizeOfAminKind(AminKind kind) {
  switch (kind) {
    case kAminIsamin: return 4;   // float
    case kAminIdamin: return 8;   // double
    case kAminIcamin: return 8;   // cuComplex
    case kAminIzamin: return 16;  // cuDoubleComplex
    default: return 0;
  }
}

// 跨度检查：(n-1)·inc·元素大小 + 元素大小 放得进 size_t（inc > 0 已由准入保证；
// 无符号计算防溢出）。
bool CheckSpanAmin(long long n, long long inc, size_t es) {
  const unsigned long long count = static_cast<unsigned long long>(n - 1);
  const unsigned long long mag = static_cast<unsigned long long>(inc);
  if (mag != 0 && count > UINT64_MAX / mag) return false;
  const unsigned long long slot = count * mag;
  const unsigned long long es64 = es;
  if (es64 != 0 && slot > (UINT64_MAX - es64) / es64) return false;
  return true;
}

// IaminEx 同构组合 → kind（四类型才准入；其余 R_16F/R_16BF/未知 → false → 转发，
// 官方对 R_16F/R_16BF 回 rc=0（本批不做）、未知 xType 回 rc=15 —— ex 探针实证）。
bool ExAminComboToKind(cudaDataType xt, AminKind* kind) {
  switch (xt) {
    case CUDA_R_32F: *kind = kAminIsamin; return true;
    case CUDA_R_64F: *kind = kAminIdamin; return true;
    case CUDA_C_32F: *kind = kAminIcamin; return true;
    case CUDA_C_64F: *kind = kAminIzamin; return true;
    default: return false;
  }
}

// ── amin 本地执行核心 ─────────────────────────────────────────────────────────
// 准入（①–⑧，首个拒绝即计数 + 转发；顺序 = stats 头枚举顺序）→ 启动内核 + 同步
// 回抄。is_v2=false（v1 legacy）：无 handle / 无指针模式 / 默认流。
// 返回 true → 本地路径完结（*status = 最终返回值，**绝不**再转发）；
// 返回 false → 调用方转发放行（拒绝原因已计数；此时任何启动都没发生）。
bool TryLocalAmin(cublasHandle_t handle, bool is_v2, AminKind kind, const void* x, long long n,
                  long long inc, void* result, int result_bytes,
                  opencuda::cublas::L1IndexFamily family, const char* symbol,
                  cublasStatus_t* status) {
  // ① handle 非空（仅 v2；v1 无 handle 参数）。官方对 NULL handle 回 NOT_INITIALIZED(1)。
  if (is_v2 && handle == nullptr) {
    NoteL1IndexReject(kRNullHandle);
    return false;
  }
  // ② x/result 非空（n > 0 时）：官方对 NULL x rc=11 但毒化上下文、对 NULL result
  //    段错误（amax 先例 degen 实证，同族不重复探）→ 转发，官方自己面对。
  if (x == nullptr || result == nullptr) {
    NoteL1IndexReject(kRNullPointer);
    return false;
  }
  // ③ n ≥ 1：官方对 n ≤ 0 回 rc=0 写 idx=0（n0/nneg 探针实证健康）→ 转发。
  if (n <= 0) {
    NoteL1IndexReject(kRNonPositiveN);
    return false;
  }
  // ④ inc ≠ 0：官方奇特性（idx=0；inc0 探针实证健康）→ 转发。
  if (inc == 0) {
    NoteL1IndexReject(kRZeroInc);
    return false;
  }
  // ⑤ inc > 0：负步长官方 idx=0 no-op（negstride 探针实证，与 amax 同）→ 统一转发。
  if (inc < 0) {
    NoteL1IndexReject(kRNegativeInc);
    return false;
  }
  // ⑥ 跨度/字节总量不溢出 size_t（_64 变体的大 n / 大 inc 在这里被拦）。
  if (!CheckSpanAmin(n, inc, ElemSizeOfAminKind(kind))) {
    NoteL1IndexReject(kRStrideOverflow);
    return false;
  }
  // ⑦ DEVICE 指针模式 → 转发（结果指针跟随模式 —— SA-0113 d3 政策：一律转发官方
  //    保证逐位忠实）。v1 无指针模式（恒主机）不受影响。
  CUstream stream = nullptr;
  if (is_v2) {
    GetPointerModeFn get_pm = ResolveGetPointerMode();
    if (get_pm == nullptr) {
      NoteL1IndexReject(kRStream);
      return false;
    }
    cublasPointerMode_t mode = CUBLAS_POINTER_MODE_HOST;
    if (get_pm(handle, &mode) != CUBLAS_STATUS_SUCCESS) {
      NoteL1IndexReject(kRStream);
      return false;
    }
    if (mode == CUBLAS_POINTER_MODE_DEVICE) {
      NoteL1IndexReject(kRDeviceMode);
      return false;
    }
    // ⑧ stream：v2 走公开 getter（读不到 → 无法定序 → 转发）；v1 → 默认流。
    GetStreamFn get_stream = ResolveGetStream();
    if (get_stream == nullptr) {
      NoteL1IndexReject(kRStream);
      return false;
    }
    cudaStream_t raw = nullptr;
    if (get_stream(handle, &raw) != CUBLAS_STATUS_SUCCESS) {
      NoteL1IndexReject(kRStream);
      return false;
    }
    stream = reinterpret_cast<CUstream>(raw);
  }

  // ── 准入通过 → 启动内核 + 同步回抄 ─────────────────────────────────────────
  AminProblem problem;
  problem.kind = kind;
  problem.x = x;
  problem.n = n;
  problem.inc = inc;
  problem.stream = stream;
  const int lrc = opencuda::kernels::LaunchAmin(problem, result, result_bytes);
  if (lrc == opencuda::kernels::kAminNoContext) {
    // 无当前上下文 → 什么都没启动 → 转发放行安全（官方经 handle 自管上下文）。
    return false;
  }
  NoteL1IndexLocal(family);  // 进入本地路径。
  if (lrc == 0) {
    opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
    *status = CUBLAS_STATUS_SUCCESS;
    return true;
  }
  // 启动/回抄失败（**可能已部分入队 → 绝不转发**，转发会二次执行）：计数归因 + 映射。
  NoteL1IndexReject(kRDriverLaunch);
  opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
  *status = MapDriverErrorToCublasStatus(lrc);
  return true;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// amin · v2（4 个）—— 强定义写在一行（gen_forwarders 自动剔除弱桩）。
// HOST 指针模式 + 合法输入 → 本地内核；其余 → 转发（原因计数见 stats 头）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasIsamin_v2(cublasHandle_t handle, int n, const float* x, int incx, int* result) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalAmin(handle, true, kAminIsamin, x, n, incx, result, 4,
                   opencuda::cublas::kL1IndexFamTyped, "cublasIsamin_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<IsaminV2Fn>("cublas", "cublasIsamin_v2", handle, n, x, incx, result);
}

extern "C" cublasStatus_t cublasIdamin_v2(cublasHandle_t handle, int n, const double* x, int incx, int* result) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalAmin(handle, true, kAminIdamin, x, n, incx, result, 4,
                   opencuda::cublas::kL1IndexFamTyped, "cublasIdamin_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<IdaminV2Fn>("cublas", "cublasIdamin_v2", handle, n, x, incx, result);
}

extern "C" cublasStatus_t cublasIcamin_v2(cublasHandle_t handle, int n, const cuComplex* x, int incx, int* result) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalAmin(handle, true, kAminIcamin, x, n, incx, result, 4,
                   opencuda::cublas::kL1IndexFamTyped, "cublasIcamin_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<IcaminV2Fn>("cublas", "cublasIcamin_v2", handle, n, x, incx, result);
}

extern "C" cublasStatus_t cublasIzamin_v2(cublasHandle_t handle, int n, const cuDoubleComplex* x, int incx, int* result) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalAmin(handle, true, kAminIzamin, x, n, incx, result, 4,
                   opencuda::cublas::kL1IndexFamTyped, "cublasIzamin_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<IzaminV2Fn>("cublas", "cublasIzamin_v2", handle, n, x, incx, result);
}

// ════════════════════════════════════════════════════════════════════════════
// amin · v2_64（4 个）—— int64 n/inc、int64 结果（回抄 8 字节）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasIsamin_v2_64(cublasHandle_t handle, int64_t n, const float* x, int64_t incx, int64_t* result) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalAmin(handle, true, kAminIsamin, x, n, incx, result, 8,
                   opencuda::cublas::kL1IndexFamTyped, "cublasIsamin_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Isamin64Fn>("cublas", "cublasIsamin_v2_64", handle, n, x, incx, result);
}

extern "C" cublasStatus_t cublasIdamin_v2_64(cublasHandle_t handle, int64_t n, const double* x, int64_t incx, int64_t* result) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalAmin(handle, true, kAminIdamin, x, n, incx, result, 8,
                   opencuda::cublas::kL1IndexFamTyped, "cublasIdamin_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Idamin64Fn>("cublas", "cublasIdamin_v2_64", handle, n, x, incx, result);
}

extern "C" cublasStatus_t cublasIcamin_v2_64(cublasHandle_t handle, int64_t n, const cuComplex* x, int64_t incx, int64_t* result) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalAmin(handle, true, kAminIcamin, x, n, incx, result, 8,
                   opencuda::cublas::kL1IndexFamTyped, "cublasIcamin_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Icamin64Fn>("cublas", "cublasIcamin_v2_64", handle, n, x, incx, result);
}

extern "C" cublasStatus_t cublasIzamin_v2_64(cublasHandle_t handle, int64_t n, const cuDoubleComplex* x, int64_t incx, int64_t* result) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalAmin(handle, true, kAminIzamin, x, n, incx, result, 8,
                   opencuda::cublas::kL1IndexFamTyped, "cublasIzamin_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Izamin64Fn>("cublas", "cublasIzamin_v2_64", handle, n, x, incx, result);
}

// ════════════════════════════════════════════════════════════════════════════
// amin · v1 legacy（4 个）—— 无 handle、返回值传值、默认流。本地路径 = 内核 +
// 同步回抄到栈上局部变量（v1 契约同步：调用返回后值可见）。准入失败 → 转发官方
// v1（官方自己面对；官方 v1 毒化共享堆 → 单测不调官方 v1，用 CPU 参照）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" int cublasIsamin(int n, const float* x, int incx) {
  int local_idx = -7;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalAmin(nullptr, false, kAminIsamin, x, n, incx, &local_idx, 4,
                   opencuda::cublas::kL1IndexFamTyped, "cublasIsamin", &status)) {
    return local_idx;
  }
  return opencuda::forward::ForwardCallInLibrary<IsaminV1Fn>("cublas", "cublasIsamin", n, x, incx);
}

extern "C" int cublasIdamin(int n, const double* x, int incx) {
  int local_idx = -7;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalAmin(nullptr, false, kAminIdamin, x, n, incx, &local_idx, 4,
                   opencuda::cublas::kL1IndexFamTyped, "cublasIdamin", &status)) {
    return local_idx;
  }
  return opencuda::forward::ForwardCallInLibrary<IdaminV1Fn>("cublas", "cublasIdamin", n, x, incx);
}

extern "C" int cublasIcamin(int n, const cuComplex* x, int incx) {
  int local_idx = -7;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalAmin(nullptr, false, kAminIcamin, x, n, incx, &local_idx, 4,
                   opencuda::cublas::kL1IndexFamTyped, "cublasIcamin", &status)) {
    return local_idx;
  }
  return opencuda::forward::ForwardCallInLibrary<IcaminV1Fn>("cublas", "cublasIcamin", n, x, incx);
}

extern "C" int cublasIzamin(int n, const cuDoubleComplex* x, int incx) {
  int local_idx = -7;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalAmin(nullptr, false, kAminIzamin, x, n, incx, &local_idx, 4,
                   opencuda::cublas::kL1IndexFamTyped, "cublasIzamin", &status)) {
    return local_idx;
  }
  return opencuda::forward::ForwardCallInLibrary<IzaminV1Fn>("cublas", "cublasIzamin", n, x, incx);
}

// ════════════════════════════════════════════════════════════════════════════
// IaminEx / IaminEx_64（2 个）—— 同构四类型组合（R_32F/R_64F/C_32F/C_64F，ex 探针
// 逐位实证与 typed 一致）复用 typed 内核；其余（R_16F/R_16BF/未知 xType）→ 转发
// （官方回 rc=0 或 rc=15 —— ex 探针实证），ex_combo 计数。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasIaminEx(cublasHandle_t handle, int n, const void* x, cudaDataType xType, int incx, int* result) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AminKind kind = kAminIsamin;
  if (ExAminComboToKind(xType, &kind)) {
    if (TryLocalAmin(handle, true, kind, x, n, incx, result, 4,
                     opencuda::cublas::kL1IndexFamEx, "cublasIaminEx", &status)) {
      return status;
    }
  } else {
    NoteL1IndexReject(kRExCombo);
  }
  return opencuda::forward::ForwardCallInLibrary<IaminExFn>("cublas", "cublasIaminEx", handle, n, x, xType, incx, result);
}

extern "C" cublasStatus_t cublasIaminEx_64(cublasHandle_t handle, int64_t n, const void* x, cudaDataType xType, int64_t incx, int64_t* result) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AminKind kind = kAminIsamin;
  if (ExAminComboToKind(xType, &kind)) {
    if (TryLocalAmin(handle, true, kind, x, n, incx, result, 8,
                     opencuda::cublas::kL1IndexFamEx, "cublasIaminEx_64", &status)) {
      return status;
    }
  } else {
    NoteL1IndexReject(kRExCombo);
  }
  return opencuda::forward::ForwardCallInLibrary<IaminEx64Fn>("cublas", "cublasIaminEx_64", handle, n, x, xType, incx, result);
}

// ── 对外观测钩子（opencuda_cublas_l1index_* → 被 cublas 产物 hook_patterns 导出；零行为变化）──

// index 族本地路径累计次数（typed + ex 两族之和）。
extern "C" unsigned long long opencuda_cublas_l1index_local_count(void) {
  opencuda::cublas::L1IndexStats& stats = opencuda::cublas::L1IndexStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local;
}
// typed 族本地路径累计次数（I*amin × v1/v2/_64）。
extern "C" unsigned long long opencuda_cublas_l1index_typed_local_count(void) {
  opencuda::cublas::L1IndexStats& stats = opencuda::cublas::L1IndexStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.typed_local;
}
// Ex 族本地路径累计次数（IaminEx / IaminEx_64 同构组合）。
extern "C" unsigned long long opencuda_cublas_l1index_ex_local_count(void) {
  opencuda::cublas::L1IndexStats& stats = opencuda::cublas::L1IndexStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.ex_local;
}
// 某个准入拒绝原因的累计次数。reason 越界返回 0。
extern "C" unsigned long long opencuda_cublas_l1index_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kL1IndexRejectReasonCount) {
    return 0;
  }
  opencuda::cublas::L1IndexStats& stats = opencuda::cublas::L1IndexStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}
// 一行摘要（「name=count;...;local=N」）。返回内部缓冲指针（调用方不得保存/跨线程）。
extern "C" const char* opencuda_cublas_l1index_reject_summary(void) {
  opencuda::cublas::L1IndexStats& stats = opencuda::cublas::L1IndexStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}
// 清空全部准入计数与摘要（单测/差分每个用例开始前调用）。
extern "C" void opencuda_cublas_l1index_admit_reset_stats(void) {
  opencuda::cublas::L1IndexStats& stats = opencuda::cublas::L1IndexStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kL1IndexRejectReasonCount; ++reason) {
    stats.reject[reason] = 0;
  }
  stats.local = 0;
  stats.typed_local = 0;
  stats.ex_local = 0;
  stats.summary.clear();
}
// 内核启动成功总次数（区分「准入通过」与「实际启动」）。
extern "C" unsigned long long opencuda_cublas_l1index_launch_count(void) {
  return opencuda::kernels::AminLaunchCount();
}
