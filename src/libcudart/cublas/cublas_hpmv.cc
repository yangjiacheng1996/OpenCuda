// OpenCuda · cuBLAS · 经典 **hermitian packed matvec 族**（Chpmv/Zhpmv —— 本地路径
// = hpmv 内核；容差口径）
//
// 任务：T-cublas-v1-l1-ex-family · SA-0117（类 (iii) 爬坡第八 batch）
//
// ── 本文件负责的符号（full_surface 实核 6 个；官方 libcublas.so.13 全部导出）──
//
//   (Chpmv|Zhpmv) × {v1 base, _v2, _v2_64}（6 = **本地实现**）。
//   语义 = 探针钉死（2026-12-10，~/sa0117/probe/，详见 hpmv_kernel.cu 头注）：
//   * packed 布局：L → col j 存 A[j..n-1][j]（起点 j·n − j(j−1)/2）；
//     U → col j 存 A[0..j][j]（起点 j(j+1)/2）；
//   * hermitian 补全：未存储侧 = conj(转置元素)（basic_u 探针钉死共轭方向）；
//   * 对角**只取实部**（diag_imag 探针：A00=(2,5) → y0=(2,0)）；
//   * alpha/beta 短状态机（**与 beta 耦合**，5 观察钉死）：beta!=0 → alpha==0 短路
//     A/x（acc=0）；beta==0 → A/x 恒读（NaN 经 0·acc 传播）、y 不读、y=alpha·acc；
//   * 官方逐位确定（det 探针）但累加序净室不可复刻（= SA-0114 dot/nrm2 同款签名）
//     → 本地内核固定序（c 升序），与官方**容差**对照（gemm 先例）：
//     fp32 官方 vs CPU 参考 relerr 2.7e-7 / fp64 4.2e-16 → 单测容差
//     fp32 rtol=1e-5（≥35× 裕量）/ fp64 rtol=1e-10；跨运行自洽（固定序逐位）。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D）：6 个符号全部由 libcublas.so.13 导出；libcublasLt 不导出 →
// 库标识 = "cublas"。钩子 opencuda_cublas_hpmv_* 只出现在本产物（carriers hook）。
//
// ── 签名陷阱与注释风格（SA-0097/0105/0111/0112/0113/0114 同款纪律）──────────────────
//
//   * 兜底转发一律**显式 typedef**（6 个 Fn 手写，逐字对齐 cublas_api.h / cublas.h）；
//   * gen_forwarders.py 按「行首完整定义形态」扫强定义 → 强定义**写在一行里**，
//     且本文件只用 // 行注释、注释里不写任何符号的完整定义形态；
//   * v1 base 名（cublasChpmv 等）在 cublas_v2.h 有 #define → _v2 兼容宏，但本文件
//     **不含** cublas_v2.h（只含 cublas_api.h —— 不声明 base 名、无宏）→ 定义不被改写；
//   * v1 的 uplo 是 **char**（'L'/'U'），v2 是 cublasFillMode_t —— 两种形态都钉死。

#include <cublas_api.h>
#include <cuda.h>  // CUresult / CUstream / CUdeviceptr（不调用任何驱动的头文件函数）

#include <cmath>
#include <cstdint>
#include <dlfcn.h>
#include <mutex>

#include "forward/forward_dispatch.h"
#include "kernels/hpmv_launcher.h"
#include "libcudart/cublas/cublas_hpmv_stats.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

using opencuda::cublas::NoteHpmvLocal;
using opencuda::cublas::NoteHpmvReject;

// 拒绝原因短名（枚举在 cublas_hpmv_stats.h；顺序 = 检查顺序）。
constexpr int kRNullHandle = opencuda::cublas::kHpmvRejectNullHandle;
constexpr int kRNullPointer = opencuda::cublas::kHpmvRejectNullPointer;
constexpr int kRNonPositiveN = opencuda::cublas::kHpmvRejectNonPositiveN;
constexpr int kRZeroInc = opencuda::cublas::kHpmvRejectZeroInc;
constexpr int kRNegativeInc = opencuda::cublas::kHpmvRejectNegativeInc;
constexpr int kRStrideOverflow = opencuda::cublas::kHpmvRejectStrideOverflow;
constexpr int kROvloInvalid = opencuda::cublas::kHpmvRejectUploInvalid;
constexpr int kRDeviceMode = opencuda::cublas::kHpmvRejectDeviceMode;
constexpr int kRStream = opencuda::cublas::kHpmvRejectStream;
constexpr int kRDriverLaunch = opencuda::cublas::kHpmvRejectDriverLaunch;

// ── 6 个官方签名的显式 typedef（逐字对齐 cublas_api.h / cublas.h）──────────────
// v2（4）：alpha/beta 是指针（HOST 模式 = 主机指针）。
using ChpmvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const cuComplex*, const cuComplex*, const cuComplex*, int, const cuComplex*, cuComplex*, int);
using ZhpmvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const cuDoubleComplex*, const cuDoubleComplex*, const cuDoubleComplex*, int, const cuDoubleComplex*, cuDoubleComplex*, int);
using Chpmv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const cuComplex*, const cuComplex*, const cuComplex*, int64_t, const cuComplex*, cuComplex*, int64_t);
using Zhpmv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const cuDoubleComplex*, const cuDoubleComplex*, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, cuDoubleComplex*, int64_t);
// v1（2）：alpha/beta **传值**、uplo 是 char、无 handle、void 返回。
using ChpmvV1Fn = void (*)(char, int, cuComplex, const cuComplex*, const cuComplex*, int, cuComplex, cuComplex*, int);
using ZhpmvV1Fn = void (*)(char, int, cuDoubleComplex, const cuDoubleComplex*, const cuDoubleComplex*, int, cuDoubleComplex, cuDoubleComplex*, int);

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

// uplo 数值化：0 = lower，1 = upper；其他 → -1（非法 → 转发，官方 XERBLA 崩溃）。
int NormalizeUplo(cublasFillMode_t uplo) {
  if (uplo == CUBLAS_FILL_MODE_LOWER) return 0;
  if (uplo == CUBLAS_FILL_MODE_UPPER) return 1;
  return -1;
}

// v1 char uplo → 数值化（'L'/'l' → 0；'U'/'u' → 1；其他 → -1）。
// v1 探针只用 'L'（正确）；'l'/'u' 未探 → 只认大写（小写转发，不赌）。
int NormalizeUploChar(char uplo) {
  if (uplo == 'L') return 0;
  if (uplo == 'U') return 1;
  return -1;
}

// 跨度检查（无符号防溢出）：
//   AP：n(n+1)/2 元素；x/y：(n-1)·inc + 1 元素。es = 复数元素字节（8/16）。
bool CheckHpmvSpan(long long n, long long incx, long long incy, size_t es) {
  // AP 元素数 = n(n+1)/2（n ≥ 1 准入保证；n(n+1)/2 ≤ n² 防溢出用 __int128 替代：
  // 先查 n ≤ 2^31（int 域）再乘）。
  const unsigned long long nn = static_cast<unsigned long long>(n);
  if (nn > 0xFFFFFFFFull) return false;  // n(n+1)/2 溢出保护（int 域上限）
  const unsigned long long ap_count = nn * (nn + 1) / 2;
  const unsigned long long es64 = es;
  if (es64 != 0 && ap_count > (UINT64_MAX - es64) / es64) return false;
  // x/y 跨度：(n-1)·inc + 1。
  for (long long inc : {incx, incy}) {
    const unsigned long long count = static_cast<unsigned long long>(n - 1);
    const unsigned long long mag = static_cast<unsigned long long>(inc);
    if (mag != 0 && count > UINT64_MAX / mag) return false;
    const unsigned long long slot = count * mag + 1;
    if (es64 != 0 && slot > (UINT64_MAX - es64) / es64) return false;
  }
  return true;
}

// ── hpmv 本地执行核心 ─────────────────────────────────────────────────────────
// 准入（①–⑨，首个拒绝即计数 + 转发；顺序 = stats 头枚举顺序）→ 启动内核（异步）。
// alpha/beta：HOST 模式（准入保证）→ 主机侧读复数标量 → 分量传值入内核。
// is_v2=false（v1 legacy）：无 handle / 无指针模式 / 默认流 / alpha/beta 传值。
// 返回 true → 本地路径完结（*status = 最终返回值，**绝不**再转发）；
// 返回 false → 调用方转发放行（拒绝原因已计数；此时任何启动都没发生）。
bool TryLocalHpmv(cublasHandle_t handle, bool is_v2, bool is64, int uplo, long long n,
                  const void* alpha, const void* ap, const void* x, long long incx,
                  const void* beta, void* y, long long incy,
                  opencuda::cublas::HpmvFamily family, const char* symbol,
                  cublasStatus_t* status) {
  // ① handle 非空（仅 v2；v1 无 handle 参数）。
  if (is_v2 && handle == nullptr) {
    NoteHpmvReject(kRNullHandle);
    return false;
  }
  // ② AP/x/y 非空（n > 0 时）：沿同族先例转发（官方自己面对）。
  if (ap == nullptr || x == nullptr || y == nullptr) {
    NoteHpmvReject(kRNullPointer);
    return false;
  }
  // ③ n ≥ 1：官方对 n=0 回 rc=0 no-op（n0 探针实证健康）→ 转发。
  if (n <= 0) {
    NoteHpmvReject(kRNonPositiveN);
    return false;
  }
  // ④⑤ incx/incy：=0 / <0 未探全谱（负步长官方跨度内反向 —— negstride 探针单
  //    证据弱）→ 统一转发（不赌弱证据）。
  if (incx == 0 || incy == 0) {
    NoteHpmvReject(kRZeroInc);
    return false;
  }
  if (incx < 0 || incy < 0) {
    NoteHpmvReject(kRNegativeInc);
    return false;
  }
  // ⑥ 跨度/字节总量不溢出 size_t。
  if (!CheckHpmvSpan(n, incx, incy, is64 ? 16 : 8)) {
    NoteHpmvReject(kRStrideOverflow);
    return false;
  }
  // ⑦ uplo 合法（∉ {L,U} → 官方 XERBLA + 崩溃（uplo_bad 探针毒化）→ 转发）。
  if (uplo != 0 && uplo != 1) {
    NoteHpmvReject(kROvloInvalid);
    return false;
  }
  // ⑧⑨ DEVICE 模式 / stream（仅 v2；v1 无指针模式、默认流）。
  CUstream stream = nullptr;
  if (is_v2) {
    GetPointerModeFn get_pm = ResolveGetPointerMode();
    if (get_pm == nullptr) {
      NoteHpmvReject(kRStream);
      return false;
    }
    cublasPointerMode_t mode = CUBLAS_POINTER_MODE_HOST;
    if (get_pm(handle, &mode) != CUBLAS_STATUS_SUCCESS) {
      NoteHpmvReject(kRStream);
      return false;
    }
    if (mode == CUBLAS_POINTER_MODE_DEVICE) {
      NoteHpmvReject(kRDeviceMode);
      return false;
    }
    GetStreamFn get_stream = ResolveGetStream();
    if (get_stream == nullptr) {
      NoteHpmvReject(kRStream);
      return false;
    }
    cudaStream_t raw = nullptr;
    if (get_stream(handle, &raw) != CUBLAS_STATUS_SUCCESS) {
      NoteHpmvReject(kRStream);
      return false;
    }
    stream = reinterpret_cast<CUstream>(raw);
  }

  // ── 准入通过 → 读 alpha/beta 分量（HOST 模式 = 主机指针；v1 = 传值已在调用方解出）──
  opencuda::kernels::HpmvProblem problem;
  problem.is64 = is64;
  problem.uplo = uplo;
  problem.n = n;
  problem.ap = ap;
  problem.x = x;
  problem.incx = incx;
  problem.y = y;
  problem.incy = incy;
  problem.stream = stream;
  if (is64) {
    const cuDoubleComplex* a = static_cast<const cuDoubleComplex*>(alpha);
    const cuDoubleComplex* b = static_cast<const cuDoubleComplex*>(beta);
    problem.alpha_re = a->x; problem.alpha_im = a->y;
    problem.beta_re = b->x; problem.beta_im = b->y;
  } else {
    const cuComplex* a = static_cast<const cuComplex*>(alpha);
    const cuComplex* b = static_cast<const cuComplex*>(beta);
    problem.alpha_re = a->x; problem.alpha_im = a->y;
    problem.beta_re = b->x; problem.beta_im = b->y;
  }
  const int lrc = opencuda::kernels::LaunchHpmv(problem);
  if (lrc == opencuda::kernels::kHpmvNoContext) {
    // 无当前上下文 → 什么都没启动 → 转发放行安全（官方经 handle 自管上下文）。
    return false;
  }
  NoteHpmvLocal(family);  // 进入本地路径。
  if (lrc == 0) {
    opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
    *status = CUBLAS_STATUS_SUCCESS;
    return true;
  }
  // 启动失败（**可能已部分入队 → 绝不转发**）：计数归因 + 映射。
  NoteHpmvReject(kRDriverLaunch);
  opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
  *status = MapDriverErrorToCublasStatus(lrc);
  return true;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// hpmv · v2（4 个）—— 强定义写在一行（gen_forwarders 自动剔除弱桩）。
// HOST 指针模式 + 合法输入 → 本地内核（异步，y 在 stream 上定序）；其余 → 转发。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasChpmv_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, const cuComplex* alpha, const cuComplex* AP, const cuComplex* x, int incx, const cuComplex* beta, cuComplex* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHpmv(handle, true, false, NormalizeUplo(uplo), n, alpha, AP, x, incx, beta, y, incy,
                   opencuda::cublas::kHpmvFamC32, "cublasChpmv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ChpmvV2Fn>("cublas", "cublasChpmv_v2", handle, uplo, n, alpha, AP, x, incx, beta, y, incy);
}

extern "C" cublasStatus_t cublasZhpmv_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, const cuDoubleComplex* alpha, const cuDoubleComplex* AP, const cuDoubleComplex* x, int incx, const cuDoubleComplex* beta, cuDoubleComplex* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHpmv(handle, true, true, NormalizeUplo(uplo), n, alpha, AP, x, incx, beta, y, incy,
                   opencuda::cublas::kHpmvFamC64, "cublasZhpmv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZhpmvV2Fn>("cublas", "cublasZhpmv_v2", handle, uplo, n, alpha, AP, x, incx, beta, y, incy);
}

extern "C" cublasStatus_t cublasChpmv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, const cuComplex* alpha, const cuComplex* AP, const cuComplex* x, int64_t incx, const cuComplex* beta, cuComplex* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHpmv(handle, true, false, NormalizeUplo(uplo), n, alpha, AP, x, incx, beta, y, incy,
                   opencuda::cublas::kHpmvFamC32, "cublasChpmv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Chpmv64Fn>("cublas", "cublasChpmv_v2_64", handle, uplo, n, alpha, AP, x, incx, beta, y, incy);
}

extern "C" cublasStatus_t cublasZhpmv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, const cuDoubleComplex* alpha, const cuDoubleComplex* AP, const cuDoubleComplex* x, int64_t incx, const cuDoubleComplex* beta, cuDoubleComplex* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHpmv(handle, true, true, NormalizeUplo(uplo), n, alpha, AP, x, incx, beta, y, incy,
                   opencuda::cublas::kHpmvFamC64, "cublasZhpmv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zhpmv64Fn>("cublas", "cublasZhpmv_v2_64", handle, uplo, n, alpha, AP, x, incx, beta, y, incy);
}

// ════════════════════════════════════════════════════════════════════════════
// hpmv · v1 legacy（2 个）—— 无 handle、alpha/beta 传值、uplo 是 char、默认流、
// void 返回。本地路径 = 内核异步（v1 非主机同步 —— SA-0111 v1sync2 先例）。
// 准入失败 → 转发官方 v1（官方自己面对；官方 v1 毒化共享堆 → 单测不调官方 v1）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" void cublasChpmv(char uplo, int n, cuComplex alpha, const cuComplex* AP, const cuComplex* x, int incx, cuComplex beta, cuComplex* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHpmv(nullptr, false, false, NormalizeUploChar(uplo), n, &alpha, AP, x, incx, &beta, y, incy,
                   opencuda::cublas::kHpmvFamC32, "cublasChpmv", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ChpmvV1Fn>("cublas", "cublasChpmv", uplo, n, alpha, AP, x, incx, beta, y, incy);
}

extern "C" void cublasZhpmv(char uplo, int n, cuDoubleComplex alpha, const cuDoubleComplex* AP, const cuDoubleComplex* x, int incx, cuDoubleComplex beta, cuDoubleComplex* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHpmv(nullptr, false, true, NormalizeUploChar(uplo), n, &alpha, AP, x, incx, &beta, y, incy,
                   opencuda::cublas::kHpmvFamC64, "cublasZhpmv", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ZhpmvV1Fn>("cublas", "cublasZhpmv", uplo, n, alpha, AP, x, incx, beta, y, incy);
}

// ── 对外观测钩子（opencuda_cublas_hpmv_* → 被 cublas 产物 hook_patterns 导出；零行为变化）──

// hpmv 族本地路径累计次数（c32 + c64 两族之和）。
extern "C" unsigned long long opencuda_cublas_hpmv_local_count(void) {
  opencuda::cublas::HpmvStats& stats = opencuda::cublas::HpmvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local;
}
// Chpmv 族本地路径累计次数（v1/v2/_64）。
extern "C" unsigned long long opencuda_cublas_hpmv_c32_local_count(void) {
  opencuda::cublas::HpmvStats& stats = opencuda::cublas::HpmvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.c32_local;
}
// Zhpmv 族本地路径累计次数（v1/v2/_64）。
extern "C" unsigned long long opencuda_cublas_hpmv_c64_local_count(void) {
  opencuda::cublas::HpmvStats& stats = opencuda::cublas::HpmvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.c64_local;
}
// 某个准入拒绝原因的累计次数。reason 越界返回 0。
extern "C" unsigned long long opencuda_cublas_hpmv_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kHpmvRejectReasonCount) {
    return 0;
  }
  opencuda::cublas::HpmvStats& stats = opencuda::cublas::HpmvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}
// 一行摘要（「name=count;...;local=N」）。返回内部缓冲指针（调用方不得保存/跨线程）。
extern "C" const char* opencuda_cublas_hpmv_reject_summary(void) {
  opencuda::cublas::HpmvStats& stats = opencuda::cublas::HpmvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}
// 清空全部准入计数与摘要（单测/差分每个用例开始前调用）。
extern "C" void opencuda_cublas_hpmv_admit_reset_stats(void) {
  opencuda::cublas::HpmvStats& stats = opencuda::cublas::HpmvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kHpmvRejectReasonCount; ++reason) {
    stats.reject[reason] = 0;
  }
  stats.local = 0;
  stats.c32_local = 0;
  stats.c64_local = 0;
  stats.summary.clear();
}
// 内核启动成功总次数（区分「准入通过」与「实际启动」）。
extern "C" unsigned long long opencuda_cublas_hpmv_launch_count(void) {
  return opencuda::kernels::HpmvLaunchCount();
}
