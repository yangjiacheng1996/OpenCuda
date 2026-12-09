// OpenCuda · cuBLAS · 经典 **axpy / scal 家族**（元素级算术 —— 本地路径 = 自写小内核）
//
// 任务：T-cublas-axpy-scal-family · SA-0112（类 (iii) 爬坡第三 batch · 首批真内核）
//
// ── 本文件负责的符号（full_surface 实核 34 个；官方 libcublas.so.13 全部导出）──
//
//   axpy 族（14）：(S|D|C|Z)(axpy)_v2 / _v2_64 / v1 base + AxpyEx / AxpyEx_64
//   scal 族（20）：(S|D|C|Z|Cs|Zd)(scal)_v2 / _v2_64 / v1 base + ScalEx / ScalEx_64
//     —— scal 六型：Sscal/Dscal（实）、Cscal/Zscal（复数 alpha）、Csscal/Zdscal（实 alpha × 复数 x）。
//
// 类型 → 元素大小：S=4B（float）· D=8B（double）· C=8B（cuComplex=float2）· Z=16B
// （cuDoubleComplex=double2）。
//
// ── 语义（官方公开文档 + 头文件 + **值级探针**三重锚定，全部逐位钉死）──────────
//
//   axpy: y[i] := alpha * x[i] + y[i]；scal: x[i] := alpha * x[i]。
//   算术结构（~/sa0112/probe/ 值级探针 1920/1920 逐位实证；详见 axpy_scal_kernel.cu 头）：
//     实数 axpy=FMA、复数 axpy=cuCfma+FMA 收缩、实数 scal=单乘、复数 scal=cuCmull+首项 FMA、
//     Csscal/Zdscal=单乘。alpha==0：axpy 短路（不读 x）、scal 不短路（恒算 0*x）。
//   步长官方约定（SA-0111 doctrine 复核适用 axpy/scal）：inc>0 → i·inc；inc<0 → (n-1-i)·|inc|。
//
// ── alpha 的指针模式（探针 axpysem 实证 —— 本批关键发现）──────────────────────
//
//   官方 alpha 跟随 handle 指针模式：HOST（默认）→ alpha 主机指针；DEVICE → alpha 设备指针。
//   x/y 始终设备指针。算术与指针模式无关。本实现：
//     v2/Ex：查 cublasGetPointerMode_v2 → HOST 走按值内核（alpha_value=主机指针）、
//            DEVICE 走设备指针内核（alpha_dev）。
//     v1 legacy：alpha 传值 → 按值内核（alpha_value=&传值参数）。
//
// ── 官方边界行为（探针实证 —— 决定转发/进测）──────────────────────────────────
//
//   NULL handle（仅 v2）→ rc=1 健康；NULL x/y（n>0）→ rc=0 但**毒化上下文**；
//   NULL alpha → **段错误**（HOST）/毒化（DEVICE）；n≤0 → rc=0 no-op 健康；
//   inc=0 → rc=0 奇特性。→ 以上全部**转发**（官方定真相；拒绝计数只做归因）。
//   毒化/崩溃路径**不进共享单测**（SA-0111 doctrine + 任务书红线 D）。
//
// ── Ex 准入（探针实证）────────────────────────────────────────────────────────
//
//   同构 alphaType==xType==yType==execType ∈ {R_32F,R_64F,C_32F,C_64F} → 官方接受且与
//   typed 逐位一致 → 本地（复用 typed 内核）；混合/无效 → 官方 rc=15（NOT_SUPPORTED）→ 转发。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D）：34 个符号全部由 libcublas.so.13 导出；libcublasLt 不导出 →
// 库标识 = "cublas"。钩子 opencuda_cublas_* 只出现在本产物（carriers hook_patterns）。
//
// ── 签名陷阱与注释风格（SA-0097/0105/0111 同款纪律）───────────────────────────
//
//   * 兜底转发一律**显式 typedef**（34 个 Fn 手写，逐字对齐 cublas_api.h / cublas.h）；
//   * gen_forwarders.py 按「行首完整定义形态」扫强定义 → 强定义**写在一行里**，
//     且本文件只用 // 行注释、注释里不写任何符号的完整定义形态（坑 #4）；
//   * v1 base 名（cublasSaxpy 等）在 cublas_v2.h 有 #define → _v2 兼容宏，但本文件
//     **不含** cublas_v2.h（只含 cublas_api.h —— 不声明 base 名、无宏）→ 定义不被改写。

#include <cublas_api.h>
#include <cuda.h>  // CUresult / CUstream / CUdeviceptr（不调用任何驱动的头文件函数）

#include <cstdint>
#include <dlfcn.h>
#include <mutex>

#include "forward/forward_dispatch.h"
#include "kernels/axpy_scal_launcher.h"
#include "libcudart/cublas/cublas_axpy_scal_stats.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

using opencuda::cublas::NoteAxpyScalLocal;
using opencuda::cublas::NoteAxpyScalReject;
using opencuda::kernels::AxpyScalProblem;

// 拒绝原因短名（枚举在 cublas_axpy_scal_stats.h；顺序 = 检查顺序）。
constexpr int kRNullHandle = opencuda::cublas::kAxpyScalRejectNullHandle;
constexpr int kRNullPointer = opencuda::cublas::kAxpyScalRejectNullPointer;
constexpr int kRNullAlpha = opencuda::cublas::kAxpyScalRejectNullAlpha;
constexpr int kRNonPositiveN = opencuda::cublas::kAxpyScalRejectNonPositiveN;
constexpr int kRZeroInc = opencuda::cublas::kAxpyScalRejectZeroInc;
constexpr int kRStrideOverflow = opencuda::cublas::kAxpyScalRejectStrideOverflow;
constexpr int kRStream = opencuda::cublas::kAxpyScalRejectStream;
constexpr int kRExCombo = opencuda::cublas::kAxpyScalRejectExCombo;
constexpr int kRDriverLaunch = opencuda::cublas::kAxpyScalRejectDriverLaunch;

// ── 34 个官方签名的显式 typedef（逐字对齐 cublas_api.h / cublas.h）─────────────
// v2 axpy（4）。
using SaxpyV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const float*, const float*, int, float*, int);
using DaxpyV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const double*, const double*, int, double*, int);
using CaxpyV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const cuComplex*, const cuComplex*, int, cuComplex*, int);
using ZaxpyV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const cuDoubleComplex*, const cuDoubleComplex*, int, cuDoubleComplex*, int);
// v2 scal（6）。
using SscalV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const float*, float*, int);
using DscalV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const double*, double*, int);
using CscalV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const cuComplex*, cuComplex*, int);
using CsscalV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const float*, cuComplex*, int);
using ZscalV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const cuDoubleComplex*, cuDoubleComplex*, int);
using ZdscalV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const double*, cuDoubleComplex*, int);
// v2_64 axpy（4）/ scal（6）。
using Saxpy64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const float*, const float*, int64_t, float*, int64_t);
using Daxpy64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const double*, const double*, int64_t, double*, int64_t);
using Caxpy64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const cuComplex*, const cuComplex*, int64_t, cuComplex*, int64_t);
using Zaxpy64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const cuDoubleComplex*, const cuDoubleComplex*, int64_t, cuDoubleComplex*, int64_t);
using Sscal64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const float*, float*, int64_t);
using Dscal64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const double*, double*, int64_t);
using Cscal64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const cuComplex*, cuComplex*, int64_t);
using Csscal64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const float*, cuComplex*, int64_t);
using Zscal64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const cuDoubleComplex*, cuDoubleComplex*, int64_t);
using Zdscal64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const double*, cuDoubleComplex*, int64_t);
// v1 legacy axpy（4）/ scal（6）：无 handle、void 返回、alpha 传值。
using SaxpyV1Fn = void (*)(int, float, const float*, int, float*, int);
using DaxpyV1Fn = void (*)(int, double, const double*, int, double*, int);
using CaxpyV1Fn = void (*)(int, cuComplex, const cuComplex*, int, cuComplex*, int);
using ZaxpyV1Fn = void (*)(int, cuDoubleComplex, const cuDoubleComplex*, int, cuDoubleComplex*, int);
using SscalV1Fn = void (*)(int, float, float*, int);
using DscalV1Fn = void (*)(int, double, double*, int);
using CscalV1Fn = void (*)(int, cuComplex, cuComplex*, int);
using CsscalV1Fn = void (*)(int, float, cuComplex*, int);
using ZscalV1Fn = void (*)(int, cuDoubleComplex, cuDoubleComplex*, int);
using ZdscalV1Fn = void (*)(int, double, cuDoubleComplex*, int);
// Ex（4）。
using AxpyExFn = cublasStatus_t (*)(cublasHandle_t, int, const void*, cudaDataType, const void*, cudaDataType, int, void*, cudaDataType, int, cudaDataType);
using AxpyEx64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const void*, cudaDataType, const void*, cudaDataType, int64_t, void*, cudaDataType, int64_t, cudaDataType);
using ScalExFn = cublasStatus_t (*)(cublasHandle_t, int, const void*, cudaDataType, void*, cudaDataType, int, cudaDataType);
using ScalEx64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const void*, cudaDataType, void*, cudaDataType, int64_t, cudaDataType);

// ── 官方公开 getter（不解引用官方不透明结构体 —— §7.2 红线）────────────────────
using GetStreamFn = decltype(&::cublasGetStream_v2);
using GetPointerModeFn = decltype(&::cublasGetPointerMode_v2);

GetStreamFn ResolveGetStream() {
  return opencuda::forward::ResolveAs<GetStreamFn>("cublasGetStream_v2", "cublas");
}
GetPointerModeFn ResolveGetPointerMode() {
  return opencuda::forward::ResolveAs<GetPointerModeFn>("cublasGetPointerMode_v2", "cublas");
}

// 驱动错误码 → cublasStatus_t（与 cublas_copy_swap.cc / cublas_gemm_ex.cc 同款固定映射）。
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

// |inc|（inc<0 → ~inc+1，对 INT64_MIN 安全）。
uint64_t AbsInc(int64_t inc) {
  return (inc < 0) ? ((~static_cast<uint64_t>(inc)) + 1ULL) : static_cast<uint64_t>(inc);
}
// 最大槽位（元素单位）= (n-1)·|inc|。n≥1（准入已保证）。溢出 → false。
bool MaxSlot(int64_t n, int64_t inc, uint64_t* out) {
  const uint64_t mag = AbsInc(inc);
  const uint64_t count = static_cast<uint64_t>(n - 1);
  if (mag != 0 && count > UINT64_MAX / mag) return false;
  *out = count * mag;
  return true;
}
// 跨度检查：x（与 axpy 的 y）各自 (最大槽位+1)·元素大小 都要放得进 size_t。
bool CheckSpanFits(int64_t n, int64_t incx, int64_t incy, size_t es) {
  uint64_t slot_x = 0, slot_y = 0;
  if (!MaxSlot(n, incx, &slot_x) || !MaxSlot(n, incy, &slot_y)) return false;
  if (slot_x == UINT64_MAX || slot_y == UINT64_MAX) return false;
  const uint64_t es64 = static_cast<uint64_t>(es);
  if (es64 != 0 && (slot_x + 1) > UINT64_MAX / es64) return false;
  if (es64 != 0 && (slot_y + 1) > UINT64_MAX / es64) return false;
  return true;
}

// kind → 向量元素大小（字节）。axpy 的 x/y 同型；scal 的 x 型。
size_t ElemSizeOfKind(opencuda::kernels::AxpyScalKind kind) {
  using opencuda::kernels::AxpyScalKind;
  switch (kind) {
    case AxpyScalKind::kAxpyScalSaxpy:
    case AxpyScalKind::kAxpyScalSscal:
      return 4;   // float
    case AxpyScalKind::kAxpyScalDaxpy:
    case AxpyScalKind::kAxpyScalDscal:
      return 8;   // double
    case AxpyScalKind::kAxpyScalCaxpy:
    case AxpyScalKind::kAxpyScalCscal:
    case AxpyScalKind::kAxpyScalCsscal:
      return 8;   // cuComplex
    case AxpyScalKind::kAxpyScalZaxpy:
    case AxpyScalKind::kAxpyScalZscal:
    case AxpyScalKind::kAxpyScalZdscal:
      return 16;  // cuDoubleComplex
    default:
      return 0;
  }
}

// 查指针模式 → 解析 alpha 投递（HOST=按值 / DEVICE=设备指针）。查询失败 → false（调用方转发）。
// ⚠ handle==nullptr：无法查指针模式 → 置默认按值投递并返回 true，交给 TryLocal 的
//   ① null_handle 检查拒绝 + 计数 + 转发（否则 NULL handle 会在查询处提前转发、漏计
//   null_handle —— 单测 ForwardNullHandle 实测到的坑）。此时 alpha 源不会被用到。
bool ResolveAlphaSource(cublasHandle_t handle, const void* alpha, AxpyScalProblem* problem) {
  if (handle == nullptr) {
    problem->asrc = opencuda::kernels::kAxpyScalAlphaValue;
    problem->alpha_value = alpha;
    return true;
  }
  GetPointerModeFn get_pm = ResolveGetPointerMode();
  if (get_pm == nullptr) return false;
  cublasPointerMode_t mode = CUBLAS_POINTER_MODE_HOST;
  if (get_pm(handle, &mode) != CUBLAS_STATUS_SUCCESS) return false;
  if (mode == CUBLAS_POINTER_MODE_DEVICE) {
    problem->asrc = opencuda::kernels::kAxpyScalAlphaDevice;
    problem->alpha_dev = alpha;
  } else {
    problem->asrc = opencuda::kernels::kAxpyScalAlphaValue;
    problem->alpha_value = alpha;
  }
  return true;
}

// Ex 组合 → kind（同构四型才准入；否则 false → 转发，官方自己回 NOT_SUPPORTED）。
bool ExComboToKind(cudaDataType a, cudaDataType x, cudaDataType y, cudaDataType e, bool is_axpy,
                   opencuda::kernels::AxpyScalKind* kind) {
  using opencuda::kernels::AxpyScalKind;
  if (a != x || a != e) return false;
  if (is_axpy && x != y) return false;
  switch (a) {
    case CUDA_R_32F: *kind = is_axpy ? AxpyScalKind::kAxpyScalSaxpy : AxpyScalKind::kAxpyScalSscal; return true;
    case CUDA_R_64F: *kind = is_axpy ? AxpyScalKind::kAxpyScalDaxpy : AxpyScalKind::kAxpyScalDscal; return true;
    case CUDA_C_32F: *kind = is_axpy ? AxpyScalKind::kAxpyScalCaxpy : AxpyScalKind::kAxpyScalCscal; return true;
    case CUDA_C_64F: *kind = is_axpy ? AxpyScalKind::kAxpyScalZaxpy : AxpyScalKind::kAxpyScalZscal; return true;
    default: return false;
  }
}

// ── 本地执行核心 ─────────────────────────────────────────────────────────────
// 准入（①–⑦，首个拒绝即计数 + 转发）→ 启动内核。problem 已由调用方填好
// （kind/x/y/n/incx/incy + alpha 投递）。alpha_ptr = 原始 alpha 指针（NULL 检查用；
// v1 传值场景调用方给 &传值参数，永非空）。
// 返回 true → 本地路径完结（*status = 最终返回值，**绝不**再转发）；
// 返回 false → 调用方转发放行（拒绝原因已计数；此时任何启动都没发生）。
bool TryLocalAxpyScal(cublasHandle_t handle, bool is_v2, AxpyScalProblem& problem,
                      const void* alpha_ptr, bool is_axpy, const char* symbol,
                      cublasStatus_t* status) {
  // ① handle 非空（仅 v2；v1 无 handle 参数）。官方对 NULL handle 回 NOT_INITIALIZED(1)。
  if (is_v2 && handle == nullptr) {
    NoteAxpyScalReject(kRNullHandle);
    return false;
  }
  // ② 数据指针非空：官方对 NULL x/y（n>0）rc=0 但毒化上下文 → 交给官方。
  if (problem.x == nullptr || (is_axpy && problem.y == nullptr)) {
    NoteAxpyScalReject(kRNullPointer);
    return false;
  }
  // ③ alpha 非空：官方对 NULL alpha 段错误（HOST）/毒化（DEVICE）→ 交给官方。
  if (alpha_ptr == nullptr) {
    NoteAxpyScalReject(kRNullAlpha);
    return false;
  }
  // ④ n ≥ 1：官方对 n ≤ 0 回 rc=0 no-op → 交给官方。
  if (problem.n <= 0) {
    NoteAxpyScalReject(kRNonPositiveN);
    return false;
  }
  // ⑤ inc ≠ 0：官方 inc=0 是槽位 0 广播/重复的奇特性（同 SA-0111）→ 交给官方。
  if (problem.incx == 0 || (is_axpy && problem.incy == 0)) {
    NoteAxpyScalReject(kRZeroInc);
    return false;
  }
  // ⑥ 跨度/字节总量不溢出 size_t（_64 变体的大 n / 大 |inc| 在这里被拦）。
  if (!CheckSpanFits(problem.n, problem.incx, is_axpy ? problem.incy : 1,
                     ElemSizeOfKind(problem.kind))) {
    NoteAxpyScalReject(kRStrideOverflow);
    return false;
  }
  // ⑦ stream：v2 走公开 getter（读不到 → 无法定序 → 转发）；v1 无 handle → legacy 默认流（NULL）。
  CUstream stream = nullptr;
  if (is_v2) {
    GetStreamFn get_stream = ResolveGetStream();
    if (get_stream == nullptr) {
      NoteAxpyScalReject(kRStream);
      return false;
    }
    cudaStream_t raw = nullptr;
    if (get_stream(handle, &raw) != CUBLAS_STATUS_SUCCESS) {
      NoteAxpyScalReject(kRStream);
      return false;
    }
    stream = reinterpret_cast<CUstream>(raw);
  }
  problem.stream = stream;

  // ── 准入通过 → 启动内核 ──────────────────────────────────────────────────
  const int lrc = opencuda::kernels::LaunchAxpyScal(problem);
  if (lrc == opencuda::kernels::kAxpyScalNoContext) {
    // 无当前上下文 → 什么都没启动 → 转发放行安全（官方经 handle 自管上下文）。
    return false;
  }
  NoteAxpyScalLocal(is_axpy);  // 进入本地路径（local 计数 = 实际走本地的次数）。
  if (lrc == 0) {
    opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
    *status = CUBLAS_STATUS_SUCCESS;
    return true;
  }
  // 启动失败（**可能已部分入队 → 绝不转发**，转发会二次执行）：计数归因 + 映射真实错误。
  NoteAxpyScalReject(kRDriverLaunch);
  opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
  *status = MapDriverErrorToCublasStatus(lrc);
  return true;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// axpy · v2 32 位（4 个）—— 强定义写在一行（gen_forwarders 自动剔除弱桩）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSaxpy_v2(cublasHandle_t handle, int n, const float* alpha, const float* x, int incx, float* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AxpyScalProblem problem;
  problem.kind = opencuda::kernels::kAxpyScalSaxpy;
  problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
  if (ResolveAlphaSource(handle, alpha, &problem) &&
      TryLocalAxpyScal(handle, true, problem, alpha, true, "cublasSaxpy_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SaxpyV2Fn>("cublas", "cublasSaxpy_v2", handle, n, alpha, x, incx, y, incy);
}

extern "C" cublasStatus_t cublasDaxpy_v2(cublasHandle_t handle, int n, const double* alpha, const double* x, int incx, double* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AxpyScalProblem problem;
  problem.kind = opencuda::kernels::kAxpyScalDaxpy;
  problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
  if (ResolveAlphaSource(handle, alpha, &problem) &&
      TryLocalAxpyScal(handle, true, problem, alpha, true, "cublasDaxpy_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DaxpyV2Fn>("cublas", "cublasDaxpy_v2", handle, n, alpha, x, incx, y, incy);
}

extern "C" cublasStatus_t cublasCaxpy_v2(cublasHandle_t handle, int n, const cuComplex* alpha, const cuComplex* x, int incx, cuComplex* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AxpyScalProblem problem;
  problem.kind = opencuda::kernels::kAxpyScalCaxpy;
  problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
  if (ResolveAlphaSource(handle, alpha, &problem) &&
      TryLocalAxpyScal(handle, true, problem, alpha, true, "cublasCaxpy_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CaxpyV2Fn>("cublas", "cublasCaxpy_v2", handle, n, alpha, x, incx, y, incy);
}

extern "C" cublasStatus_t cublasZaxpy_v2(cublasHandle_t handle, int n, const cuDoubleComplex* alpha, const cuDoubleComplex* x, int incx, cuDoubleComplex* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AxpyScalProblem problem;
  problem.kind = opencuda::kernels::kAxpyScalZaxpy;
  problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
  if (ResolveAlphaSource(handle, alpha, &problem) &&
      TryLocalAxpyScal(handle, true, problem, alpha, true, "cublasZaxpy_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZaxpyV2Fn>("cublas", "cublasZaxpy_v2", handle, n, alpha, x, incx, y, incy);
}

// ════════════════════════════════════════════════════════════════════════════
// axpy · v2 64 位（4 个）—— int64 n/inc（范围检查在⑥）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSaxpy_v2_64(cublasHandle_t handle, int64_t n, const float* alpha, const float* x, int64_t incx, float* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AxpyScalProblem problem;
  problem.kind = opencuda::kernels::kAxpyScalSaxpy;
  problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
  if (ResolveAlphaSource(handle, alpha, &problem) &&
      TryLocalAxpyScal(handle, true, problem, alpha, true, "cublasSaxpy_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Saxpy64Fn>("cublas", "cublasSaxpy_v2_64", handle, n, alpha, x, incx, y, incy);
}

extern "C" cublasStatus_t cublasDaxpy_v2_64(cublasHandle_t handle, int64_t n, const double* alpha, const double* x, int64_t incx, double* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AxpyScalProblem problem;
  problem.kind = opencuda::kernels::kAxpyScalDaxpy;
  problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
  if (ResolveAlphaSource(handle, alpha, &problem) &&
      TryLocalAxpyScal(handle, true, problem, alpha, true, "cublasDaxpy_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Daxpy64Fn>("cublas", "cublasDaxpy_v2_64", handle, n, alpha, x, incx, y, incy);
}

extern "C" cublasStatus_t cublasCaxpy_v2_64(cublasHandle_t handle, int64_t n, const cuComplex* alpha, const cuComplex* x, int64_t incx, cuComplex* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AxpyScalProblem problem;
  problem.kind = opencuda::kernels::kAxpyScalCaxpy;
  problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
  if (ResolveAlphaSource(handle, alpha, &problem) &&
      TryLocalAxpyScal(handle, true, problem, alpha, true, "cublasCaxpy_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Caxpy64Fn>("cublas", "cublasCaxpy_v2_64", handle, n, alpha, x, incx, y, incy);
}

extern "C" cublasStatus_t cublasZaxpy_v2_64(cublasHandle_t handle, int64_t n, const cuDoubleComplex* alpha, const cuDoubleComplex* x, int64_t incx, cuDoubleComplex* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AxpyScalProblem problem;
  problem.kind = opencuda::kernels::kAxpyScalZaxpy;
  problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
  if (ResolveAlphaSource(handle, alpha, &problem) &&
      TryLocalAxpyScal(handle, true, problem, alpha, true, "cublasZaxpy_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zaxpy64Fn>("cublas", "cublasZaxpy_v2_64", handle, n, alpha, x, incx, y, incy);
}

// ════════════════════════════════════════════════════════════════════════════
// axpy · v1 legacy（4 个）—— 无 handle、void 返回、alpha 传值 → 按值内核、legacy 默认流。
// alpha_value = &传值参数（栈上，启动同步拷走，作用域内有效）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" void cublasSaxpy(int n, float alpha, const float* x, int incx, float* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AxpyScalProblem problem;
  problem.kind = opencuda::kernels::kAxpyScalSaxpy;
  problem.asrc = opencuda::kernels::kAxpyScalAlphaValue;
  problem.alpha_value = &alpha;
  problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
  if (TryLocalAxpyScal(nullptr, false, problem, &alpha, true, "cublasSaxpy", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<SaxpyV1Fn>("cublas", "cublasSaxpy", n, alpha, x, incx, y, incy);
}

extern "C" void cublasDaxpy(int n, double alpha, const double* x, int incx, double* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AxpyScalProblem problem;
  problem.kind = opencuda::kernels::kAxpyScalDaxpy;
  problem.asrc = opencuda::kernels::kAxpyScalAlphaValue;
  problem.alpha_value = &alpha;
  problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
  if (TryLocalAxpyScal(nullptr, false, problem, &alpha, true, "cublasDaxpy", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<DaxpyV1Fn>("cublas", "cublasDaxpy", n, alpha, x, incx, y, incy);
}

extern "C" void cublasCaxpy(int n, cuComplex alpha, const cuComplex* x, int incx, cuComplex* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AxpyScalProblem problem;
  problem.kind = opencuda::kernels::kAxpyScalCaxpy;
  problem.asrc = opencuda::kernels::kAxpyScalAlphaValue;
  problem.alpha_value = &alpha;
  problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
  if (TryLocalAxpyScal(nullptr, false, problem, &alpha, true, "cublasCaxpy", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<CaxpyV1Fn>("cublas", "cublasCaxpy", n, alpha, x, incx, y, incy);
}

extern "C" void cublasZaxpy(int n, cuDoubleComplex alpha, const cuDoubleComplex* x, int incx, cuDoubleComplex* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AxpyScalProblem problem;
  problem.kind = opencuda::kernels::kAxpyScalZaxpy;
  problem.asrc = opencuda::kernels::kAxpyScalAlphaValue;
  problem.alpha_value = &alpha;
  problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
  if (TryLocalAxpyScal(nullptr, false, problem, &alpha, true, "cublasZaxpy", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ZaxpyV1Fn>("cublas", "cublasZaxpy", n, alpha, x, incx, y, incy);
}

// ════════════════════════════════════════════════════════════════════════════
// scal · v2 32 位（6 个）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSscal_v2(cublasHandle_t handle, int n, const float* alpha, float* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AxpyScalProblem problem;
  problem.kind = opencuda::kernels::kAxpyScalSscal;
  problem.x = x; problem.y = nullptr; problem.n = n; problem.incx = incx; problem.incy = 1;
  if (ResolveAlphaSource(handle, alpha, &problem) &&
      TryLocalAxpyScal(handle, true, problem, alpha, false, "cublasSscal_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SscalV2Fn>("cublas", "cublasSscal_v2", handle, n, alpha, x, incx);
}

extern "C" cublasStatus_t cublasDscal_v2(cublasHandle_t handle, int n, const double* alpha, double* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AxpyScalProblem problem;
  problem.kind = opencuda::kernels::kAxpyScalDscal;
  problem.x = x; problem.y = nullptr; problem.n = n; problem.incx = incx; problem.incy = 1;
  if (ResolveAlphaSource(handle, alpha, &problem) &&
      TryLocalAxpyScal(handle, true, problem, alpha, false, "cublasDscal_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DscalV2Fn>("cublas", "cublasDscal_v2", handle, n, alpha, x, incx);
}

extern "C" cublasStatus_t cublasCscal_v2(cublasHandle_t handle, int n, const cuComplex* alpha, cuComplex* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AxpyScalProblem problem;
  problem.kind = opencuda::kernels::kAxpyScalCscal;
  problem.x = x; problem.y = nullptr; problem.n = n; problem.incx = incx; problem.incy = 1;
  if (ResolveAlphaSource(handle, alpha, &problem) &&
      TryLocalAxpyScal(handle, true, problem, alpha, false, "cublasCscal_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CscalV2Fn>("cublas", "cublasCscal_v2", handle, n, alpha, x, incx);
}

extern "C" cublasStatus_t cublasCsscal_v2(cublasHandle_t handle, int n, const float* alpha, cuComplex* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AxpyScalProblem problem;
  problem.kind = opencuda::kernels::kAxpyScalCsscal;
  problem.x = x; problem.y = nullptr; problem.n = n; problem.incx = incx; problem.incy = 1;
  if (ResolveAlphaSource(handle, alpha, &problem) &&
      TryLocalAxpyScal(handle, true, problem, alpha, false, "cublasCsscal_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CsscalV2Fn>("cublas", "cublasCsscal_v2", handle, n, alpha, x, incx);
}

extern "C" cublasStatus_t cublasZscal_v2(cublasHandle_t handle, int n, const cuDoubleComplex* alpha, cuDoubleComplex* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AxpyScalProblem problem;
  problem.kind = opencuda::kernels::kAxpyScalZscal;
  problem.x = x; problem.y = nullptr; problem.n = n; problem.incx = incx; problem.incy = 1;
  if (ResolveAlphaSource(handle, alpha, &problem) &&
      TryLocalAxpyScal(handle, true, problem, alpha, false, "cublasZscal_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZscalV2Fn>("cublas", "cublasZscal_v2", handle, n, alpha, x, incx);
}

extern "C" cublasStatus_t cublasZdscal_v2(cublasHandle_t handle, int n, const double* alpha, cuDoubleComplex* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AxpyScalProblem problem;
  problem.kind = opencuda::kernels::kAxpyScalZdscal;
  problem.x = x; problem.y = nullptr; problem.n = n; problem.incx = incx; problem.incy = 1;
  if (ResolveAlphaSource(handle, alpha, &problem) &&
      TryLocalAxpyScal(handle, true, problem, alpha, false, "cublasZdscal_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZdscalV2Fn>("cublas", "cublasZdscal_v2", handle, n, alpha, x, incx);
}

// ════════════════════════════════════════════════════════════════════════════
// scal · v2 64 位（6 个）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSscal_v2_64(cublasHandle_t handle, int64_t n, const float* alpha, float* x, int64_t incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AxpyScalProblem problem;
  problem.kind = opencuda::kernels::kAxpyScalSscal;
  problem.x = x; problem.y = nullptr; problem.n = n; problem.incx = incx; problem.incy = 1;
  if (ResolveAlphaSource(handle, alpha, &problem) &&
      TryLocalAxpyScal(handle, true, problem, alpha, false, "cublasSscal_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Sscal64Fn>("cublas", "cublasSscal_v2_64", handle, n, alpha, x, incx);
}

extern "C" cublasStatus_t cublasDscal_v2_64(cublasHandle_t handle, int64_t n, const double* alpha, double* x, int64_t incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AxpyScalProblem problem;
  problem.kind = opencuda::kernels::kAxpyScalDscal;
  problem.x = x; problem.y = nullptr; problem.n = n; problem.incx = incx; problem.incy = 1;
  if (ResolveAlphaSource(handle, alpha, &problem) &&
      TryLocalAxpyScal(handle, true, problem, alpha, false, "cublasDscal_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Dscal64Fn>("cublas", "cublasDscal_v2_64", handle, n, alpha, x, incx);
}

extern "C" cublasStatus_t cublasCscal_v2_64(cublasHandle_t handle, int64_t n, const cuComplex* alpha, cuComplex* x, int64_t incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AxpyScalProblem problem;
  problem.kind = opencuda::kernels::kAxpyScalCscal;
  problem.x = x; problem.y = nullptr; problem.n = n; problem.incx = incx; problem.incy = 1;
  if (ResolveAlphaSource(handle, alpha, &problem) &&
      TryLocalAxpyScal(handle, true, problem, alpha, false, "cublasCscal_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Cscal64Fn>("cublas", "cublasCscal_v2_64", handle, n, alpha, x, incx);
}

extern "C" cublasStatus_t cublasCsscal_v2_64(cublasHandle_t handle, int64_t n, const float* alpha, cuComplex* x, int64_t incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AxpyScalProblem problem;
  problem.kind = opencuda::kernels::kAxpyScalCsscal;
  problem.x = x; problem.y = nullptr; problem.n = n; problem.incx = incx; problem.incy = 1;
  if (ResolveAlphaSource(handle, alpha, &problem) &&
      TryLocalAxpyScal(handle, true, problem, alpha, false, "cublasCsscal_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Csscal64Fn>("cublas", "cublasCsscal_v2_64", handle, n, alpha, x, incx);
}

extern "C" cublasStatus_t cublasZscal_v2_64(cublasHandle_t handle, int64_t n, const cuDoubleComplex* alpha, cuDoubleComplex* x, int64_t incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AxpyScalProblem problem;
  problem.kind = opencuda::kernels::kAxpyScalZscal;
  problem.x = x; problem.y = nullptr; problem.n = n; problem.incx = incx; problem.incy = 1;
  if (ResolveAlphaSource(handle, alpha, &problem) &&
      TryLocalAxpyScal(handle, true, problem, alpha, false, "cublasZscal_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zscal64Fn>("cublas", "cublasZscal_v2_64", handle, n, alpha, x, incx);
}

extern "C" cublasStatus_t cublasZdscal_v2_64(cublasHandle_t handle, int64_t n, const double* alpha, cuDoubleComplex* x, int64_t incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AxpyScalProblem problem;
  problem.kind = opencuda::kernels::kAxpyScalZdscal;
  problem.x = x; problem.y = nullptr; problem.n = n; problem.incx = incx; problem.incy = 1;
  if (ResolveAlphaSource(handle, alpha, &problem) &&
      TryLocalAxpyScal(handle, true, problem, alpha, false, "cublasZdscal_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zdscal64Fn>("cublas", "cublasZdscal_v2_64", handle, n, alpha, x, incx);
}

// ════════════════════════════════════════════════════════════════════════════
// scal · v1 legacy（6 个）—— 无 handle、void 返回、alpha 传值 → 按值内核、legacy 默认流。
// ════════════════════════════════════════════════════════════════════════════

extern "C" void cublasSscal(int n, float alpha, float* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AxpyScalProblem problem;
  problem.kind = opencuda::kernels::kAxpyScalSscal;
  problem.asrc = opencuda::kernels::kAxpyScalAlphaValue;
  problem.alpha_value = &alpha;
  problem.x = x; problem.y = nullptr; problem.n = n; problem.incx = incx; problem.incy = 1;
  if (TryLocalAxpyScal(nullptr, false, problem, &alpha, false, "cublasSscal", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<SscalV1Fn>("cublas", "cublasSscal", n, alpha, x, incx);
}

extern "C" void cublasDscal(int n, double alpha, double* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AxpyScalProblem problem;
  problem.kind = opencuda::kernels::kAxpyScalDscal;
  problem.asrc = opencuda::kernels::kAxpyScalAlphaValue;
  problem.alpha_value = &alpha;
  problem.x = x; problem.y = nullptr; problem.n = n; problem.incx = incx; problem.incy = 1;
  if (TryLocalAxpyScal(nullptr, false, problem, &alpha, false, "cublasDscal", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<DscalV1Fn>("cublas", "cublasDscal", n, alpha, x, incx);
}

extern "C" void cublasCscal(int n, cuComplex alpha, cuComplex* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AxpyScalProblem problem;
  problem.kind = opencuda::kernels::kAxpyScalCscal;
  problem.asrc = opencuda::kernels::kAxpyScalAlphaValue;
  problem.alpha_value = &alpha;
  problem.x = x; problem.y = nullptr; problem.n = n; problem.incx = incx; problem.incy = 1;
  if (TryLocalAxpyScal(nullptr, false, problem, &alpha, false, "cublasCscal", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<CscalV1Fn>("cublas", "cublasCscal", n, alpha, x, incx);
}

extern "C" void cublasCsscal(int n, float alpha, cuComplex* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AxpyScalProblem problem;
  problem.kind = opencuda::kernels::kAxpyScalCsscal;
  problem.asrc = opencuda::kernels::kAxpyScalAlphaValue;
  problem.alpha_value = &alpha;
  problem.x = x; problem.y = nullptr; problem.n = n; problem.incx = incx; problem.incy = 1;
  if (TryLocalAxpyScal(nullptr, false, problem, &alpha, false, "cublasCsscal", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<CsscalV1Fn>("cublas", "cublasCsscal", n, alpha, x, incx);
}

extern "C" void cublasZscal(int n, cuDoubleComplex alpha, cuDoubleComplex* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AxpyScalProblem problem;
  problem.kind = opencuda::kernels::kAxpyScalZscal;
  problem.asrc = opencuda::kernels::kAxpyScalAlphaValue;
  problem.alpha_value = &alpha;
  problem.x = x; problem.y = nullptr; problem.n = n; problem.incx = incx; problem.incy = 1;
  if (TryLocalAxpyScal(nullptr, false, problem, &alpha, false, "cublasZscal", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ZscalV1Fn>("cublas", "cublasZscal", n, alpha, x, incx);
}

extern "C" void cublasZdscal(int n, double alpha, cuDoubleComplex* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AxpyScalProblem problem;
  problem.kind = opencuda::kernels::kAxpyScalZdscal;
  problem.asrc = opencuda::kernels::kAxpyScalAlphaValue;
  problem.alpha_value = &alpha;
  problem.x = x; problem.y = nullptr; problem.n = n; problem.incx = incx; problem.incy = 1;
  if (TryLocalAxpyScal(nullptr, false, problem, &alpha, false, "cublasZdscal", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ZdscalV1Fn>("cublas", "cublasZdscal", n, alpha, x, incx);
}

// ════════════════════════════════════════════════════════════════════════════
// Ex（4 个）—— 类型参数化。同构四型准入（复用 typed 内核）；其余转发（官方回 15）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasAxpyEx(cublasHandle_t handle, int n, const void* alpha, cudaDataType alphaType, const void* x, cudaDataType xType, int incx, void* y, cudaDataType yType, int incy, cudaDataType executiontype) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  opencuda::kernels::AxpyScalKind kind;
  if (ExComboToKind(alphaType, xType, yType, executiontype, true, &kind)) {
    AxpyScalProblem problem;
    problem.kind = kind;
    problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
    if (ResolveAlphaSource(handle, alpha, &problem) &&
        TryLocalAxpyScal(handle, true, problem, alpha, true, "cublasAxpyEx", &status)) {
      return status;
    }
  } else {
    NoteAxpyScalReject(kRExCombo);
  }
  return opencuda::forward::ForwardCallInLibrary<AxpyExFn>("cublas", "cublasAxpyEx", handle, n, alpha, alphaType, x, xType, incx, y, yType, incy, executiontype);
}

extern "C" cublasStatus_t cublasAxpyEx_64(cublasHandle_t handle, int64_t n, const void* alpha, cudaDataType alphaType, const void* x, cudaDataType xType, int64_t incx, void* y, cudaDataType yType, int64_t incy, cudaDataType executiontype) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  opencuda::kernels::AxpyScalKind kind;
  if (ExComboToKind(alphaType, xType, yType, executiontype, true, &kind)) {
    AxpyScalProblem problem;
    problem.kind = kind;
    problem.x = x; problem.y = y; problem.n = n; problem.incx = incx; problem.incy = incy;
    if (ResolveAlphaSource(handle, alpha, &problem) &&
        TryLocalAxpyScal(handle, true, problem, alpha, true, "cublasAxpyEx_64", &status)) {
      return status;
    }
  } else {
    NoteAxpyScalReject(kRExCombo);
  }
  return opencuda::forward::ForwardCallInLibrary<AxpyEx64Fn>("cublas", "cublasAxpyEx_64", handle, n, alpha, alphaType, x, xType, incx, y, yType, incy, executiontype);
}

extern "C" cublasStatus_t cublasScalEx(cublasHandle_t handle, int n, const void* alpha, cudaDataType alphaType, void* x, cudaDataType xType, int incx, cudaDataType executionType) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  opencuda::kernels::AxpyScalKind kind;
  if (ExComboToKind(alphaType, xType, xType, executionType, false, &kind)) {
    AxpyScalProblem problem;
    problem.kind = kind;
    problem.x = x; problem.y = nullptr; problem.n = n; problem.incx = incx; problem.incy = 1;
    if (ResolveAlphaSource(handle, alpha, &problem) &&
        TryLocalAxpyScal(handle, true, problem, alpha, false, "cublasScalEx", &status)) {
      return status;
    }
  } else {
    NoteAxpyScalReject(kRExCombo);
  }
  return opencuda::forward::ForwardCallInLibrary<ScalExFn>("cublas", "cublasScalEx", handle, n, alpha, alphaType, x, xType, incx, executionType);
}

extern "C" cublasStatus_t cublasScalEx_64(cublasHandle_t handle, int64_t n, const void* alpha, cudaDataType alphaType, void* x, cudaDataType xType, int64_t incx, cudaDataType executionType) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  opencuda::kernels::AxpyScalKind kind;
  if (ExComboToKind(alphaType, xType, xType, executionType, false, &kind)) {
    AxpyScalProblem problem;
    problem.kind = kind;
    problem.x = x; problem.y = nullptr; problem.n = n; problem.incx = incx; problem.incy = 1;
    if (ResolveAlphaSource(handle, alpha, &problem) &&
        TryLocalAxpyScal(handle, true, problem, alpha, false, "cublasScalEx_64", &status)) {
      return status;
    }
  } else {
    NoteAxpyScalReject(kRExCombo);
  }
  return opencuda::forward::ForwardCallInLibrary<ScalEx64Fn>("cublas", "cublasScalEx_64", handle, n, alpha, alphaType, x, xType, incx, executionType);
}

// ── 对外观测钩子（opencuda_cublas_* → 被 cublas 产物 hook_patterns 导出；零行为变化）──

// axpy 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_axpy_local_count(void) {
  opencuda::cublas::AxpyScalStats& stats = opencuda::cublas::AxpyScalStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.axpy_local;
}
// scal 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_scal_local_count(void) {
  opencuda::cublas::AxpyScalStats& stats = opencuda::cublas::AxpyScalStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.scal_local;
}
// 准入通过（进入本地路径）的总累计次数 = axpy + scal。
extern "C" unsigned long long opencuda_cublas_axpy_scal_admit_local_count(void) {
  opencuda::cublas::AxpyScalStats& stats = opencuda::cublas::AxpyScalStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local;
}
// 某个准入拒绝原因的累计次数。reason 越界返回 0。
extern "C" unsigned long long opencuda_cublas_axpy_scal_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kAxpyScalRejectReasonCount) {
    return 0;
  }
  opencuda::cublas::AxpyScalStats& stats = opencuda::cublas::AxpyScalStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}
// 一行摘要（「name=count;...;local=N」）。返回内部缓冲指针（调用方不得保存/跨线程）。
extern "C" const char* opencuda_cublas_axpy_scal_reject_summary(void) {
  opencuda::cublas::AxpyScalStats& stats = opencuda::cublas::AxpyScalStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}
// 清空全部准入计数与摘要（单测/差分每个用例开始前调用）。
extern "C" void opencuda_cublas_axpy_scal_admit_reset_stats(void) {
  opencuda::cublas::AxpyScalStats& stats = opencuda::cublas::AxpyScalStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kAxpyScalRejectReasonCount; ++reason) {
    stats.reject[reason] = 0;
  }
  stats.local = 0;
  stats.axpy_local = 0;
  stats.scal_local = 0;
  stats.summary.clear();
}
// 内核启动成功总次数（读启动器计数；区分「准入通过」与「实际启动」）。
extern "C" unsigned long long opencuda_cublas_axpy_scal_launch_count(void) {
  return opencuda::kernels::AxpyScalLaunchCount();
}