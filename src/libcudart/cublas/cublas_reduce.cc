// OpenCuda · cuBLAS · 经典 **归约家族**（dot / nrm2 / amax —— 本地路径 = amax 比较
// 归约内核；dot/nrm2 浮点累加按设计转发 EP 出口）
//
// 任务：T-cublas-dot-nrm2-amax-family · SA-0114（类 (iii) 爬坡第五 batch）
//
// ── 本文件负责的符号（full_surface 实核 44 个；官方 libcublas.so.13 全部导出）──
//
//   amax 族（14 = **本地实现**）：I(samax|damax|camax|zamax) × {v1 base, _v2,
//   _v2_64}（12）+ IamaxEx / IamaxEx_64（2，同构四类型组合复用 typed 内核）。
//   语义 = 探针钉死（2026-12-09，~/sa0114/probe/）：
//   * 判据：实数 = fabs(x)（mixsign 探针 {-9,5,3}→1 钉死幅值非值）；复数 =
//     hypot(re,im) **真幅值**（cplx_sqovf 探针 {(2e19,0),(1.5e19,1.5e19)}→2 钉死
//     非 re²+im² —— 平方判据两者皆 inf → tie → 1，幅值判据 2.12e19 > 2e19 → 2）；
//   * tie → 首个（tie_first/tie_all/tie_neg/cplx_tie）；NaN 跳过（nan_first/
//     nan_mid/cplx_nan：NaN 比较恒 false）；全 NaN → idx=1（nan_all：无胜者默认首）；
//   * 1-based 索引（base {5,9,3}→2；v64 int64 同值）；±0/inf tie → 首个。
//   内核 = 单块条带 + 固定树合并（(val,-idx) 字典序；无 atomics；跨运行逐位一致）。
//
//   dot 族（18）+ nrm2 族（12）= **按设计转发（EP 出口）**：官方浮点累加结构按 n
//   分档、kernel dispatch 不透明。判别输入（灾难消除 + 全尾数熵随机）+ 候选空间 v2
//   （顺序 sep/fma · 树 halve/fanin · 条带/分块 k∈{2..256} · warpT · vec4 · 反转序 ·
//   wide double 累加 · 小 n≤8 全枚举树形 × 正反映射 × f32/f64 精确积）在绝大多数 n
//   上 matchers=0（sdot n≥5 / ddot n≥129 / snrm2 n≥7 / dnrm2 n≥192 无候选全命中；
//   完整证据 = 交付报告 SA-0114.md + ~/sa0114/probe/out/）。官方逐位确定（det 探针
//   48 行跨进程一致）→ 累加序固定但净室不可复刻 → **不硬做、不猜、不伪 T**：强定义
//   存在但一律转发官方（任务书 EP 出口 + PM 预声明裁决权）。共轭位置已钉死（dotc =
//   conj(首参)·y，conj 探针 ±i + swap 实证）但累加结构不透明 → 复数 dot/nrm2 同转。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D）：44 个符号全部由 libcublas.so.13 导出；libcublasLt 不导出 →
// 库标识 = "cublas"。钩子 opencuda_cublas_reduce_* 只出现在本产物（carriers hook）。
//
// ── 签名陷阱与注释风格（SA-0097/0105/0111/0112/0113 同款纪律）───────────────────
//
//   * 兜底转发一律**显式 typedef**（44 个 Fn 手写，逐字对齐 cublas_api.h / cublas.h）；
//   * gen_forwarders.py 按「行首完整定义形态」扫强定义 → 强定义**写在一行里**，
//     且本文件只用 // 行注释、注释里不写任何符号的完整定义形态；
//   * v1 base 名（cublasSdot 等）在 cublas_v2.h 有 #define → _v2 兼容宏，但本文件
//     **不含** cublas_v2.h（只含 cublas_api.h —— 不声明 base 名、无宏）→ 定义不被改写。

#include <cublas_api.h>
#include <cuda.h>  // CUresult / CUstream / CUdeviceptr（不调用任何驱动的头文件函数）

#include <cmath>
#include <cstdint>
#include <dlfcn.h>
#include <mutex>

#include "forward/forward_dispatch.h"
#include "kernels/reduce_launcher.h"
#include "libcudart/cublas/cublas_reduce_stats.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

using opencuda::cublas::NoteReduceLocal;
using opencuda::cublas::NoteReduceReject;
using opencuda::kernels::AmaxKind;
using opencuda::kernels::AmaxProblem;
using opencuda::kernels::kAmaxIsamax;
using opencuda::kernels::kAmaxIdamax;
using opencuda::kernels::kAmaxIcamax;
using opencuda::kernels::kAmaxIzamax;

// 拒绝原因短名（枚举在 cublas_reduce_stats.h；顺序 = 检查顺序）。
constexpr int kRNullHandle = opencuda::cublas::kReduceRejectNullHandle;
constexpr int kRNullPointer = opencuda::cublas::kReduceRejectNullPointer;
constexpr int kRNonPositiveN = opencuda::cublas::kReduceRejectNonPositiveN;
constexpr int kRZeroInc = opencuda::cublas::kReduceRejectZeroInc;
constexpr int kRNegativeInc = opencuda::cublas::kReduceRejectNegativeInc;
constexpr int kRStrideOverflow = opencuda::cublas::kReduceRejectStrideOverflow;
constexpr int kRDeviceMode = opencuda::cublas::kReduceRejectDeviceMode;
constexpr int kRStream = opencuda::cublas::kReduceRejectStream;
constexpr int kRExCombo = opencuda::cublas::kReduceRejectExCombo;
constexpr int kRDriverLaunch = opencuda::cublas::kReduceRejectDriverLaunch;

// ── 44 个官方签名的显式 typedef（逐字对齐 cublas_api.h / cublas.h）─────────────
// amax v2（4）。
using IsamaxV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const float*, int, int*);
using IdamaxV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const double*, int, int*);
using IcamaxV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const cuComplex*, int, int*);
using IzamaxV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const cuDoubleComplex*, int, int*);
// amax v2_64（4）。
using Isamax64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const float*, int64_t, int64_t*);
using Idamax64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const double*, int64_t, int64_t*);
using Icamax64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const cuComplex*, int64_t, int64_t*);
using Izamax64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const cuDoubleComplex*, int64_t, int64_t*);
// amax v1（4）：无 handle、返回值传值。
using IsamaxV1Fn = int (*)(int, const float*, int);
using IdamaxV1Fn = int (*)(int, const double*, int);
using IcamaxV1Fn = int (*)(int, const cuComplex*, int);
using IzamaxV1Fn = int (*)(int, const cuDoubleComplex*, int);
// Ex（2）。
using IamaxExFn = cublasStatus_t (*)(cublasHandle_t, int, const void*, cudaDataType, int, int*);
using IamaxEx64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const void*, cudaDataType, int64_t, int64_t*);
// dot v2（6）。
using SdotV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const float*, int, const float*, int, float*);
using DdotV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const double*, int, const double*, int, double*);
using CdotuV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const cuComplex*, int, const cuComplex*, int, cuComplex*);
using CdotcV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const cuComplex*, int, const cuComplex*, int, cuComplex*);
using ZdotuV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const cuDoubleComplex*, int, const cuDoubleComplex*, int, cuDoubleComplex*);
using ZdotcV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const cuDoubleComplex*, int, const cuDoubleComplex*, int, cuDoubleComplex*);
// dot v2_64（6）。
using Sdot64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const float*, int64_t, const float*, int64_t, float*);
using Ddot64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const double*, int64_t, const double*, int64_t, double*);
using Cdotu64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const cuComplex*, int64_t, const cuComplex*, int64_t, cuComplex*);
using Cdotc64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const cuComplex*, int64_t, const cuComplex*, int64_t, cuComplex*);
using Zdotu64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, int64_t, cuDoubleComplex*);
using Zdotc64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, int64_t, cuDoubleComplex*);
// dot v1（6）：返回值传值。
using SdotV1Fn = float (*)(int, const float*, int, const float*, int);
using DdotV1Fn = double (*)(int, const double*, int, const double*, int);
using CdotuV1Fn = cuComplex (*)(int, const cuComplex*, int, const cuComplex*, int);
using CdotcV1Fn = cuComplex (*)(int, const cuComplex*, int, const cuComplex*, int);
using ZdotuV1Fn = cuDoubleComplex (*)(int, const cuDoubleComplex*, int, const cuDoubleComplex*, int);
using ZdotcV1Fn = cuDoubleComplex (*)(int, const cuDoubleComplex*, int, const cuDoubleComplex*, int);
// nrm2 v2（4）/ v2_64（4）/ v1（4）。
using Snrm2V2Fn = cublasStatus_t (*)(cublasHandle_t, int, const float*, int, float*);
using Dnrm2V2Fn = cublasStatus_t (*)(cublasHandle_t, int, const double*, int, double*);
using Scnrm2V2Fn = cublasStatus_t (*)(cublasHandle_t, int, const cuComplex*, int, float*);
using Dznrm2V2Fn = cublasStatus_t (*)(cublasHandle_t, int, const cuDoubleComplex*, int, double*);
using Snrm264Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const float*, int64_t, float*);
using Dnrm264Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const double*, int64_t, double*);
using Scnrm264Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const cuComplex*, int64_t, float*);
using Dznrm264Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const cuDoubleComplex*, int64_t, double*);
using Snrm2V1Fn = float (*)(int, const float*, int);
using Dnrm2V1Fn = double (*)(int, const double*, int);
using Scnrm2V1Fn = float (*)(int, const cuComplex*, int);
using Dznrm2V1Fn = double (*)(int, const cuDoubleComplex*, int);

// ── 官方公开 getter（不解引用官方不透明结构体 —— §7.2 红线）────────────────────
using GetStreamFn = decltype(&::cublasGetStream_v2);
using GetPointerModeFn = decltype(&::cublasGetPointerMode_v2);

GetStreamFn ResolveGetStream() {
  return opencuda::forward::ResolveAs<GetStreamFn>("cublasGetStream_v2", "cublas");
}
GetPointerModeFn ResolveGetPointerMode() {
  return opencuda::forward::ResolveAs<GetPointerModeFn>("cublasGetPointerMode_v2", "cublas");
}

// 驱动错误码 → cublasStatus_t（与 cublas_rot.cc 同款固定映射）。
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
size_t ElemSizeOfAmaxKind(AmaxKind kind) {
  switch (kind) {
    case kAmaxIsamax: return 4;   // float
    case kAmaxIdamax: return 8;   // double
    case kAmaxIcamax: return 8;   // cuComplex
    case kAmaxIzamax: return 16;  // cuDoubleComplex
    default: return 0;
  }
}

// 跨度检查：(n-1)·inc·元素大小 + 元素大小 放得进 size_t（inc > 0 已由准入保证；
// 无符号计算防溢出）。
bool CheckSpanAmax(long long n, long long inc, size_t es) {
  const unsigned long long count = static_cast<unsigned long long>(n - 1);
  const unsigned long long mag = static_cast<unsigned long long>(inc);
  if (mag != 0 && count > UINT64_MAX / mag) return false;
  const unsigned long long slot = count * mag;
  const unsigned long long es64 = es;
  if (es64 != 0 && slot > (UINT64_MAX - es64) / es64) return false;
  return true;
}

// IamaxEx 同构组合 → kind（四类型才准入；其余 R_16F/R_16BF/未知 → false → 转发，
// 官方对 R_16F/R_16BF 回 rc=0（本批不做）、未知 xType 回 rc=15 —— ex 探针实证）。
bool ExAmaxComboToKind(cudaDataType xt, AmaxKind* kind) {
  switch (xt) {
    case CUDA_R_32F: *kind = kAmaxIsamax; return true;
    case CUDA_R_64F: *kind = kAmaxIdamax; return true;
    case CUDA_C_32F: *kind = kAmaxIcamax; return true;
    case CUDA_C_64F: *kind = kAmaxIzamax; return true;
    default: return false;
  }
}

// ── amax 本地执行核心 ─────────────────────────────────────────────────────────
// 准入（①–⑧，首个拒绝即计数 + 转发；顺序 = stats 头枚举顺序）→ 启动内核 + 同步
// 回抄。is_v2=false（v1 legacy）：无 handle / 无指针模式 / 默认流。
// 返回 true → 本地路径完结（*status = 最终返回值，**绝不**再转发）；
// 返回 false → 调用方转发放行（拒绝原因已计数；此时任何启动都没发生）。
bool TryLocalAmax(cublasHandle_t handle, bool is_v2, AmaxKind kind, const void* x, long long n,
                  long long inc, void* result, int result_bytes,
                  opencuda::cublas::ReduceFamily family, const char* symbol,
                  cublasStatus_t* status) {
  // ① handle 非空（仅 v2；v1 无 handle 参数）。官方对 NULL handle 回 NOT_INITIALIZED(1)。
  if (is_v2 && handle == nullptr) {
    NoteReduceReject(kRNullHandle);
    return false;
  }
  // ② x/result 非空（n > 0 时）：官方对 NULL x rc=11 但毒化上下文（degen 实证）、
  //    对 NULL result 段错误（degen_sdot_nullres 实证）→ 转发，官方自己面对。
  if (x == nullptr || result == nullptr) {
    NoteReduceReject(kRNullPointer);
    return false;
  }
  // ③ n ≥ 1：官方对 n ≤ 0 回 rc=0 写 0.0/idx=0（degen 实证健康）→ 转发。
  if (n <= 0) {
    NoteReduceReject(kRNonPositiveN);
    return false;
  }
  // ④ inc ≠ 0：官方奇特性（dot 重复读 x[0]；amax idx=0；degen 实证健康）→ 转发。
  if (inc == 0) {
    NoteReduceReject(kRZeroInc);
    return false;
  }
  // ⑤ inc > 0：负步长官方 quirk（nrm2 写 0.0 疑似越界读；amax idx=0 no-op；
  //    negstride 探针实证）→ 统一转发（不做越界读复刻）。
  if (inc < 0) {
    NoteReduceReject(kRNegativeInc);
    return false;
  }
  // ⑥ 跨度/字节总量不溢出 size_t（_64 变体的大 n / 大 inc 在这里被拦）。
  if (!CheckSpanAmax(n, inc, ElemSizeOfAmaxKind(kind))) {
    NoteReduceReject(kRStrideOverflow);
    return false;
  }
  // ⑦ DEVICE 指针模式 → 转发（结果指针跟随模式 —— pmode 实证；SA-0113 d3 政策：
  //    一律转发官方保证逐位忠实）。v1 无指针模式（恒主机）不受影响。
  CUstream stream = nullptr;
  if (is_v2) {
    GetPointerModeFn get_pm = ResolveGetPointerMode();
    if (get_pm == nullptr) {
      NoteReduceReject(kRStream);
      return false;
    }
    cublasPointerMode_t mode = CUBLAS_POINTER_MODE_HOST;
    if (get_pm(handle, &mode) != CUBLAS_STATUS_SUCCESS) {
      NoteReduceReject(kRStream);
      return false;
    }
    if (mode == CUBLAS_POINTER_MODE_DEVICE) {
      NoteReduceReject(kRDeviceMode);
      return false;
    }
    // ⑧ stream：v2 走公开 getter（读不到 → 无法定序 → 转发）；v1 → 默认流。
    GetStreamFn get_stream = ResolveGetStream();
    if (get_stream == nullptr) {
      NoteReduceReject(kRStream);
      return false;
    }
    cudaStream_t raw = nullptr;
    if (get_stream(handle, &raw) != CUBLAS_STATUS_SUCCESS) {
      NoteReduceReject(kRStream);
      return false;
    }
    stream = reinterpret_cast<CUstream>(raw);
  }

  // ── 准入通过 → 启动内核 + 同步回抄 ─────────────────────────────────────────
  AmaxProblem problem;
  problem.kind = kind;
  problem.x = x;
  problem.n = n;
  problem.inc = inc;
  problem.stream = stream;
  const int lrc = opencuda::kernels::LaunchAmax(problem, result, result_bytes);
  if (lrc == opencuda::kernels::kReduceNoContext) {
    // 无当前上下文 → 什么都没启动 → 转发放行安全（官方经 handle 自管上下文）。
    return false;
  }
  NoteReduceLocal(family);  // 进入本地路径。
  if (lrc == 0) {
    opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
    *status = CUBLAS_STATUS_SUCCESS;
    return true;
  }
  // 启动/回抄失败（**可能已部分入队 → 绝不转发**，转发会二次执行）：计数归因 + 映射。
  NoteReduceReject(kRDriverLaunch);
  opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
  *status = MapDriverErrorToCublasStatus(lrc);
  return true;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// amax · v2（4 个）—— 强定义写在一行（gen_forwarders 自动剔除弱桩）。
// HOST 指针模式 + 合法输入 → 本地内核；其余 → 转发（原因计数见 stats 头）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasIsamax_v2(cublasHandle_t handle, int n, const float* x, int incx, int* result) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalAmax(handle, true, kAmaxIsamax, x, n, incx, result, 4,
                   opencuda::cublas::kReduceFamAmax, "cublasIsamax_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<IsamaxV2Fn>("cublas", "cublasIsamax_v2", handle, n, x, incx, result);
}

extern "C" cublasStatus_t cublasIdamax_v2(cublasHandle_t handle, int n, const double* x, int incx, int* result) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalAmax(handle, true, kAmaxIdamax, x, n, incx, result, 4,
                   opencuda::cublas::kReduceFamAmax, "cublasIdamax_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<IdamaxV2Fn>("cublas", "cublasIdamax_v2", handle, n, x, incx, result);
}

extern "C" cublasStatus_t cublasIcamax_v2(cublasHandle_t handle, int n, const cuComplex* x, int incx, int* result) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalAmax(handle, true, kAmaxIcamax, x, n, incx, result, 4,
                   opencuda::cublas::kReduceFamAmax, "cublasIcamax_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<IcamaxV2Fn>("cublas", "cublasIcamax_v2", handle, n, x, incx, result);
}

extern "C" cublasStatus_t cublasIzamax_v2(cublasHandle_t handle, int n, const cuDoubleComplex* x, int incx, int* result) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalAmax(handle, true, kAmaxIzamax, x, n, incx, result, 4,
                   opencuda::cublas::kReduceFamAmax, "cublasIzamax_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<IzamaxV2Fn>("cublas", "cublasIzamax_v2", handle, n, x, incx, result);
}

// ════════════════════════════════════════════════════════════════════════════
// amax · v2_64（4 个）—— int64 n/inc、int64 结果（回抄 8 字节）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasIsamax_v2_64(cublasHandle_t handle, int64_t n, const float* x, int64_t incx, int64_t* result) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalAmax(handle, true, kAmaxIsamax, x, n, incx, result, 8,
                   opencuda::cublas::kReduceFamAmax, "cublasIsamax_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Isamax64Fn>("cublas", "cublasIsamax_v2_64", handle, n, x, incx, result);
}

extern "C" cublasStatus_t cublasIdamax_v2_64(cublasHandle_t handle, int64_t n, const double* x, int64_t incx, int64_t* result) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalAmax(handle, true, kAmaxIdamax, x, n, incx, result, 8,
                   opencuda::cublas::kReduceFamAmax, "cublasIdamax_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Idamax64Fn>("cublas", "cublasIdamax_v2_64", handle, n, x, incx, result);
}

extern "C" cublasStatus_t cublasIcamax_v2_64(cublasHandle_t handle, int64_t n, const cuComplex* x, int64_t incx, int64_t* result) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalAmax(handle, true, kAmaxIcamax, x, n, incx, result, 8,
                   opencuda::cublas::kReduceFamAmax, "cublasIcamax_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Icamax64Fn>("cublas", "cublasIcamax_v2_64", handle, n, x, incx, result);
}

extern "C" cublasStatus_t cublasIzamax_v2_64(cublasHandle_t handle, int64_t n, const cuDoubleComplex* x, int64_t incx, int64_t* result) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalAmax(handle, true, kAmaxIzamax, x, n, incx, result, 8,
                   opencuda::cublas::kReduceFamAmax, "cublasIzamax_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Izamax64Fn>("cublas", "cublasIzamax_v2_64", handle, n, x, incx, result);
}

// ════════════════════════════════════════════════════════════════════════════
// amax · v1 legacy（4 个）—— 无 handle、返回值传值、默认流。本地路径 = 内核 +
// 同步回抄到栈上局部变量（v1 契约同步：调用返回后值可见）。准入失败 → 转发官方
// v1（官方自己面对；官方 v1 毒化共享堆 → 单测不调官方 v1，用 CPU 参照）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" int cublasIsamax(int n, const float* x, int incx) {
  int local_idx = -7;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalAmax(nullptr, false, kAmaxIsamax, x, n, incx, &local_idx, 4,
                   opencuda::cublas::kReduceFamAmax, "cublasIsamax", &status)) {
    return local_idx;
  }
  return opencuda::forward::ForwardCallInLibrary<IsamaxV1Fn>("cublas", "cublasIsamax", n, x, incx);
}

extern "C" int cublasIdamax(int n, const double* x, int incx) {
  int local_idx = -7;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalAmax(nullptr, false, kAmaxIdamax, x, n, incx, &local_idx, 4,
                   opencuda::cublas::kReduceFamAmax, "cublasIdamax", &status)) {
    return local_idx;
  }
  return opencuda::forward::ForwardCallInLibrary<IdamaxV1Fn>("cublas", "cublasIdamax", n, x, incx);
}

extern "C" int cublasIcamax(int n, const cuComplex* x, int incx) {
  int local_idx = -7;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalAmax(nullptr, false, kAmaxIcamax, x, n, incx, &local_idx, 4,
                   opencuda::cublas::kReduceFamAmax, "cublasIcamax", &status)) {
    return local_idx;
  }
  return opencuda::forward::ForwardCallInLibrary<IcamaxV1Fn>("cublas", "cublasIcamax", n, x, incx);
}

extern "C" int cublasIzamax(int n, const cuDoubleComplex* x, int incx) {
  int local_idx = -7;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalAmax(nullptr, false, kAmaxIzamax, x, n, incx, &local_idx, 4,
                   opencuda::cublas::kReduceFamAmax, "cublasIzamax", &status)) {
    return local_idx;
  }
  return opencuda::forward::ForwardCallInLibrary<IzamaxV1Fn>("cublas", "cublasIzamax", n, x, incx);
}

// ════════════════════════════════════════════════════════════════════════════
// IamaxEx / IamaxEx_64（2 个）—— 同构四类型组合（R_32F/R_64F/C_32F/C_64F，ex 探针
// 逐位实证与 typed 一致）复用 typed 内核；其余（R_16F/R_16BF/未知 xType）→ 转发
// （官方回 rc=0 或 rc=15 —— ex 探针实证），ex_combo 计数。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasIamaxEx(cublasHandle_t handle, int n, const void* x, cudaDataType xType, int incx, int* result) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AmaxKind kind = kAmaxIsamax;
  if (ExAmaxComboToKind(xType, &kind)) {
    if (TryLocalAmax(handle, true, kind, x, n, incx, result, 4,
                     opencuda::cublas::kReduceFamEx, "cublasIamaxEx", &status)) {
      return status;
    }
  } else {
    NoteReduceReject(kRExCombo);
  }
  return opencuda::forward::ForwardCallInLibrary<IamaxExFn>("cublas", "cublasIamaxEx", handle, n, x, xType, incx, result);
}

extern "C" cublasStatus_t cublasIamaxEx_64(cublasHandle_t handle, int64_t n, const void* x, cudaDataType xType, int64_t incx, int64_t* result) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  AmaxKind kind = kAmaxIsamax;
  if (ExAmaxComboToKind(xType, &kind)) {
    if (TryLocalAmax(handle, true, kind, x, n, incx, result, 8,
                     opencuda::cublas::kReduceFamEx, "cublasIamaxEx_64", &status)) {
      return status;
    }
  } else {
    NoteReduceReject(kRExCombo);
  }
  return opencuda::forward::ForwardCallInLibrary<IamaxEx64Fn>("cublas", "cublasIamaxEx_64", handle, n, x, xType, incx, result);
}

// ════════════════════════════════════════════════════════════════════════════
// dot · v2（6 个）—— **按设计转发（EP 出口）**：官方浮点累加结构按 n 分档、
// kernel dispatch 不透明（候选空间 v2 在绝大多数 n 上 matchers=0 —— 交付报告
// SA-0114.md 完整证据）→ 净室不可复刻 → 强定义存在但一律转发官方。共轭位置已
// 钉死（dotc = conj(首参)·y）但累加结构不透明 → 复数 dot 同转。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSdot_v2(cublasHandle_t handle, int n, const float* x, int incx, const float* y, int incy, float* result) {
  return opencuda::forward::ForwardCallInLibrary<SdotV2Fn>("cublas", "cublasSdot_v2", handle, n, x, incx, y, incy, result);
}

extern "C" cublasStatus_t cublasDdot_v2(cublasHandle_t handle, int n, const double* x, int incx, const double* y, int incy, double* result) {
  return opencuda::forward::ForwardCallInLibrary<DdotV2Fn>("cublas", "cublasDdot_v2", handle, n, x, incx, y, incy, result);
}

extern "C" cublasStatus_t cublasCdotu_v2(cublasHandle_t handle, int n, const cuComplex* x, int incx, const cuComplex* y, int incy, cuComplex* result) {
  return opencuda::forward::ForwardCallInLibrary<CdotuV2Fn>("cublas", "cublasCdotu_v2", handle, n, x, incx, y, incy, result);
}

extern "C" cublasStatus_t cublasCdotc_v2(cublasHandle_t handle, int n, const cuComplex* x, int incx, const cuComplex* y, int incy, cuComplex* result) {
  return opencuda::forward::ForwardCallInLibrary<CdotcV2Fn>("cublas", "cublasCdotc_v2", handle, n, x, incx, y, incy, result);
}

extern "C" cublasStatus_t cublasZdotu_v2(cublasHandle_t handle, int n, const cuDoubleComplex* x, int incx, const cuDoubleComplex* y, int incy, cuDoubleComplex* result) {
  return opencuda::forward::ForwardCallInLibrary<ZdotuV2Fn>("cublas", "cublasZdotu_v2", handle, n, x, incx, y, incy, result);
}

extern "C" cublasStatus_t cublasZdotc_v2(cublasHandle_t handle, int n, const cuDoubleComplex* x, int incx, const cuDoubleComplex* y, int incy, cuDoubleComplex* result) {
  return opencuda::forward::ForwardCallInLibrary<ZdotcV2Fn>("cublas", "cublasZdotc_v2", handle, n, x, incx, y, incy, result);
}

// ════════════════════════════════════════════════════════════════════════════
// dot · v2_64（6 个）—— 按设计转发（同上）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSdot_v2_64(cublasHandle_t handle, int64_t n, const float* x, int64_t incx, const float* y, int64_t incy, float* result) {
  return opencuda::forward::ForwardCallInLibrary<Sdot64Fn>("cublas", "cublasSdot_v2_64", handle, n, x, incx, y, incy, result);
}

extern "C" cublasStatus_t cublasDdot_v2_64(cublasHandle_t handle, int64_t n, const double* x, int64_t incx, const double* y, int64_t incy, double* result) {
  return opencuda::forward::ForwardCallInLibrary<Ddot64Fn>("cublas", "cublasDdot_v2_64", handle, n, x, incx, y, incy, result);
}

extern "C" cublasStatus_t cublasCdotu_v2_64(cublasHandle_t handle, int64_t n, const cuComplex* x, int64_t incx, const cuComplex* y, int64_t incy, cuComplex* result) {
  return opencuda::forward::ForwardCallInLibrary<Cdotu64Fn>("cublas", "cublasCdotu_v2_64", handle, n, x, incx, y, incy, result);
}

extern "C" cublasStatus_t cublasCdotc_v2_64(cublasHandle_t handle, int64_t n, const cuComplex* x, int64_t incx, const cuComplex* y, int64_t incy, cuComplex* result) {
  return opencuda::forward::ForwardCallInLibrary<Cdotc64Fn>("cublas", "cublasCdotc_v2_64", handle, n, x, incx, y, incy, result);
}

extern "C" cublasStatus_t cublasZdotu_v2_64(cublasHandle_t handle, int64_t n, const cuDoubleComplex* x, int64_t incx, const cuDoubleComplex* y, int64_t incy, cuDoubleComplex* result) {
  return opencuda::forward::ForwardCallInLibrary<Zdotu64Fn>("cublas", "cublasZdotu_v2_64", handle, n, x, incx, y, incy, result);
}

extern "C" cublasStatus_t cublasZdotc_v2_64(cublasHandle_t handle, int64_t n, const cuDoubleComplex* x, int64_t incx, const cuDoubleComplex* y, int64_t incy, cuDoubleComplex* result) {
  return opencuda::forward::ForwardCallInLibrary<Zdotc64Fn>("cublas", "cublasZdotc_v2_64", handle, n, x, incx, y, incy, result);
}

// ════════════════════════════════════════════════════════════════════════════
// dot · v1 legacy（6 个）—— 按设计转发（同上；v1 毒化共享堆 → 单测不调官方 v1）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" float cublasSdot(int n, const float* x, int incx, const float* y, int incy) {
  return opencuda::forward::ForwardCallInLibrary<SdotV1Fn>("cublas", "cublasSdot", n, x, incx, y, incy);
}

extern "C" double cublasDdot(int n, const double* x, int incx, const double* y, int incy) {
  return opencuda::forward::ForwardCallInLibrary<DdotV1Fn>("cublas", "cublasDdot", n, x, incx, y, incy);
}

extern "C" cuComplex cublasCdotu(int n, const cuComplex* x, int incx, const cuComplex* y, int incy) {
  return opencuda::forward::ForwardCallInLibrary<CdotuV1Fn>("cublas", "cublasCdotu", n, x, incx, y, incy);
}

extern "C" cuComplex cublasCdotc(int n, const cuComplex* x, int incx, const cuComplex* y, int incy) {
  return opencuda::forward::ForwardCallInLibrary<CdotcV1Fn>("cublas", "cublasCdotc", n, x, incx, y, incy);
}

extern "C" cuDoubleComplex cublasZdotu(int n, const cuDoubleComplex* x, int incx, const cuDoubleComplex* y, int incy) {
  return opencuda::forward::ForwardCallInLibrary<ZdotuV1Fn>("cublas", "cublasZdotu", n, x, incx, y, incy);
}

extern "C" cuDoubleComplex cublasZdotc(int n, const cuDoubleComplex* x, int incx, const cuDoubleComplex* y, int incy) {
  return opencuda::forward::ForwardCallInLibrary<ZdotcV1Fn>("cublas", "cublasZdotc", n, x, incx, y, incy);
}

// ════════════════════════════════════════════════════════════════════════════
// nrm2 · v2（4 个）/ v2_64（4 个）/ v1（4 个）—— **按设计转发（EP 出口）**：
// 同 dot（浮点累加结构不透明；snrm2 n≥7 / dnrm2 n≥192 起候选空间 matchers=0）。
// nrm2 公式（缩放式 vs 朴素 sqrt(Σx²)）因累加结构不可复刻而不单独构成钉死目标。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSnrm2_v2(cublasHandle_t handle, int n, const float* x, int incx, float* result) {
  return opencuda::forward::ForwardCallInLibrary<Snrm2V2Fn>("cublas", "cublasSnrm2_v2", handle, n, x, incx, result);
}

extern "C" cublasStatus_t cublasDnrm2_v2(cublasHandle_t handle, int n, const double* x, int incx, double* result) {
  return opencuda::forward::ForwardCallInLibrary<Dnrm2V2Fn>("cublas", "cublasDnrm2_v2", handle, n, x, incx, result);
}

extern "C" cublasStatus_t cublasScnrm2_v2(cublasHandle_t handle, int n, const cuComplex* x, int incx, float* result) {
  return opencuda::forward::ForwardCallInLibrary<Scnrm2V2Fn>("cublas", "cublasScnrm2_v2", handle, n, x, incx, result);
}

extern "C" cublasStatus_t cublasDznrm2_v2(cublasHandle_t handle, int n, const cuDoubleComplex* x, int incx, double* result) {
  return opencuda::forward::ForwardCallInLibrary<Dznrm2V2Fn>("cublas", "cublasDznrm2_v2", handle, n, x, incx, result);
}

extern "C" cublasStatus_t cublasSnrm2_v2_64(cublasHandle_t handle, int64_t n, const float* x, int64_t incx, float* result) {
  return opencuda::forward::ForwardCallInLibrary<Snrm264Fn>("cublas", "cublasSnrm2_v2_64", handle, n, x, incx, result);
}

extern "C" cublasStatus_t cublasDnrm2_v2_64(cublasHandle_t handle, int64_t n, const double* x, int64_t incx, double* result) {
  return opencuda::forward::ForwardCallInLibrary<Dnrm264Fn>("cublas", "cublasDnrm2_v2_64", handle, n, x, incx, result);
}

extern "C" cublasStatus_t cublasScnrm2_v2_64(cublasHandle_t handle, int64_t n, const cuComplex* x, int64_t incx, float* result) {
  return opencuda::forward::ForwardCallInLibrary<Scnrm264Fn>("cublas", "cublasScnrm2_v2_64", handle, n, x, incx, result);
}

extern "C" cublasStatus_t cublasDznrm2_v2_64(cublasHandle_t handle, int64_t n, const cuDoubleComplex* x, int64_t incx, double* result) {
  return opencuda::forward::ForwardCallInLibrary<Dznrm264Fn>("cublas", "cublasDznrm2_v2_64", handle, n, x, incx, result);
}

extern "C" float cublasSnrm2(int n, const float* x, int incx) {
  return opencuda::forward::ForwardCallInLibrary<Snrm2V1Fn>("cublas", "cublasSnrm2", n, x, incx);
}

extern "C" double cublasDnrm2(int n, const double* x, int incx) {
  return opencuda::forward::ForwardCallInLibrary<Dnrm2V1Fn>("cublas", "cublasDnrm2", n, x, incx);
}

extern "C" float cublasScnrm2(int n, const cuComplex* x, int incx) {
  return opencuda::forward::ForwardCallInLibrary<Scnrm2V1Fn>("cublas", "cublasScnrm2", n, x, incx);
}

extern "C" double cublasDznrm2(int n, const cuDoubleComplex* x, int incx) {
  return opencuda::forward::ForwardCallInLibrary<Dznrm2V1Fn>("cublas", "cublasDznrm2", n, x, incx);
}

// ── 对外观测钩子（opencuda_cublas_reduce_* → 被 cublas 产物 hook_patterns 导出；零行为变化）──

// 归约族本地路径累计次数（amax + ex 两族之和）。
extern "C" unsigned long long opencuda_cublas_reduce_local_count(void) {
  opencuda::cublas::ReduceStats& stats = opencuda::cublas::ReduceStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local;
}
// amax 族本地路径累计次数（Isamax/Idamax/Icamax/Izamax × v1/v2/_64）。
extern "C" unsigned long long opencuda_cublas_amax_local_count(void) {
  opencuda::cublas::ReduceStats& stats = opencuda::cublas::ReduceStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.amax_local;
}
// Ex 族本地路径累计次数（IamaxEx / IamaxEx_64 同构组合）。
extern "C" unsigned long long opencuda_cublas_ex_local_count(void) {
  opencuda::cublas::ReduceStats& stats = opencuda::cublas::ReduceStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.ex_local;
}
// 某个准入拒绝原因的累计次数。reason 越界返回 0。
extern "C" unsigned long long opencuda_cublas_reduce_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kReduceRejectReasonCount) {
    return 0;
  }
  opencuda::cublas::ReduceStats& stats = opencuda::cublas::ReduceStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}
// 一行摘要（「name=count;...;local=N」）。返回内部缓冲指针（调用方不得保存/跨线程）。
extern "C" const char* opencuda_cublas_reduce_reject_summary(void) {
  opencuda::cublas::ReduceStats& stats = opencuda::cublas::ReduceStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}
// 清空全部准入计数与摘要（单测/差分每个用例开始前调用）。
extern "C" void opencuda_cublas_reduce_admit_reset_stats(void) {
  opencuda::cublas::ReduceStats& stats = opencuda::cublas::ReduceStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kReduceRejectReasonCount; ++reason) {
    stats.reject[reason] = 0;
  }
  stats.local = 0;
  stats.amax_local = 0;
  stats.ex_local = 0;
  stats.summary.clear();
}
// 内核启动成功总次数（区分「准入通过」与「实际启动」）。
extern "C" unsigned long long opencuda_cublas_reduce_launch_count(void) {
  return opencuda::kernels::AmaxLaunchCount();
}