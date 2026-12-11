// OpenCuda · cuBLAS · **trsv 三角求解族**（(S|D|C|Z)trsv{,_v2,_v2_64} —— 12 个强定义）
//
// 任务：T-cublas-v1-l2-trsv · SA-0124（阶段 3 攻坚难尾首批：trsv 12 符号 W→T）
//
// ── 本文件负责的符号（full_surface W 行实核 12 个）──────────────────────────────
//
//   (S|D|C|Z)trsv（v1 base，4）+ (S|D|C|Z)trsv_v2（4）+ (S|D|C|Z)trsv_v2_64（4）。
//   **无 alpha/beta**（签名同 trmv：uplo, trans, diag, n, A, lda, x, incx）；
//   x 既读（右端 b）既写（解）—— in/out。无标量 → 指针模式无关。
//
// ── 语义与实现方式（全部 SA-0124 探针钉死，2026-12-11，~/sa0124/probe/ + out/）──
//
//   **本地路径 = 新内核 trsv_kernel.cu**（单线程顺序前代/回代；4 类型入口）。
//   解 op(A)·x = b：op(A)(i,j)：N→A(i,j) / T→A(j,i) / C→conj(A(j,i))（共轭转置
//   A^H —— **复数 trans=C 本地支持**，双解释对照 err_conjH~1e-7 vs noconj~0.3 钉死；
//   异于 matvecstd 转发 C）。三角内才有项（uplo=L→i≥j；U→i≤j）；diag=UNIT → 对角
//   系数 1（不读存储）。前代 ⟺ (uplo=L∧trans=N) ∨ (uplo=U∧trans≠N)；其余回代。
//   **in-place 天然安全**（单线程先读 x[i]=b[i] 后写）→ 无 scratch（异于 trmv）。
//
//   **奇异/零对角**：官方 rc=0（不报错）+ x 含 inf/nan（无 info 出参；sing_* 探针）。
//   内核朴素除法自然复刻（IEEE 除零 → inf/nan）。准入**不**拒奇异（合法输入）。
//
//   **incx**：=1 正确；≥2 官方真按步长 stride（哨兵法实证，≠trmv 族 NO-OP）；
//   =0 → rc=7。本地只支持 incx==1（≥2/负 → 转发；官方自己面对 stride/边界）。
//
//   **容差口径**（trsv = BLAS-2 惯例，沿 SA-0118 gemv / SA-0120 matvecstd）：探针
//   实测裕量（良态）S/C max~1.4e-7 / D/Z max~2.6e-16 → 单测容差 fp32 族（S/C）
//   rtol=1e-5（≥70×）/ fp64 族（D/Z）rtol=1e-10；复数对照必须容差（SA-0118 坑#2）；
//   跨运行自洽 = 本地固定序逐位一致（det_* 探针 5 进程逐位一致）。
//
// ── 准入（拒绝即计数 + 转发；原因枚举见 cublas_trsv_stats.h）────────────────────
//
//   ① handle 非空（仅 v2；官方 NULL handle rc=1 不崩 —— 逐族探针）
//   ② 指针非空（A/x；官方 NULL 数据指针 rc=0 no-op —— 与 trmv 族同）
//   ③ uplo ∈ {L, U}（含 FULL=2/非法 → 官方 rc=7 XERBLA）
//   ④ trans ∈ {N, T, C}（**C=共轭转置本地支持**；非法枚举官方 rc=7）
//   ⑤ diag ∈ {NON_UNIT, UNIT}（官方 rc=7；cuBLAS 无 'D'）
//   ⑥ 维度为正（n>0；n=0 官方 rc=0 no-op；n<0 官方 rc=7）
//   ⑦ incx==1（官方 ≥2 真 stride / =0 rc=7；内核只表达连续 —— ≥2/负转发）
//   ⑧ lda 够（lda ≥ n；官方 rc=7）
//   ⑨ 维度 ≤ INT32_MAX 且 A 跨度 ≤ INT32_MAX（内核 int 索引 UB 防线；_64 超位转发）
//   ⑩ stream 可解析（v2 公开 getter；v1 = 默认流）
//   **无指针模式检查**（无标量 → 指针模式无关；DEVICE 模式也本地 —— 沿 trmv 先例）。
//   **无 in-place 检查**（x 既读既写是固有模式；单线程内核天然安全）。
//   无当前上下文（启动器 kGemmNoContext）→ 转发放行、**不计原因**（沿 SA-0117~0123
//   先例）；**启动中途失败 → 绝不转发**（driver_launch 计数）。
//
// ── v1 base（4 个）────────────────────────────────────────────────────────────
//
//   char 参数（cublas.h 实证）：uplo 'l'/'L'/'u'/'U'；trans 'n'/'N'/'t'/'T'/'c'/'C'；
//   diag 'n'/'N'/'u'/'U'（'d'/'D' → 官方 XERBLA no-op → 转发）。无 handle/默认流/
//   void 返回。官方 v1 trsv **不毒化**（v1_* 探针 create/destroy + v2 全 CLEAN ——
//   异于 v1 hemv 先例！但单测仍沿 SA-0120 纪律用 CPU 参照，不调官方 v1）。
//   v1 本地路径 = 内核异步（v1sync2 先例）。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D）：12 个符号全部由 libcublas.so.13 导出（full_surface 实核）；
// libcublasLt 不导出 → 库标识 = "cublas"。钩子 opencuda_cublas_trsv_* 只出现在
// 本产物（carriers hook_patterns ["opencuda_cublas_*"] 覆盖）。
//
// ── 签名陷阱与注释风格（SA-0097/0105/0111~0123 同款纪律）──────────────────────
//
//   * 兜底转发一律**显式 typedef**（12 个 Fn 手写，逐字对齐 cublas_api.h /
//     cublas.h）；
//   * gen_forwarders.py 按「行首完整定义形态」扫强定义 → 强定义**写在一行里**，
//     且本文件只用 // 行注释、注释里不写任何符号的完整定义形态；
//   * v1 base 名在 cublas_v2.h 有 #define → _v2 兼容宏，但本文件**不含**
//     cublas_v2.h / cublas.h（只含 cublas_api.h —— 不声明 base 名、无宏，实核
//     cublas_api.h 无 `#define cublas*`）→ 定义不被改写、无声明冲突。

#include <cublas_api.h>
#include <cuda.h>  // CUresult / CUstream / CUdeviceptr（不调用任何驱动的头文件函数）

#include <cstdint>

#include "forward/forward_dispatch.h"
#include "kernels/gemm_launcher.h"  // kGemmNoContext
#include "kernels/trsv_launcher.h"
#include "libcudart/cublas/cublas_trsv_stats.h"
#include "libcudart/cublas/cublas_typed_gemm_common.h"  // ResolveStream / MapDriverErrorToCublasStatus（只 include 不改）

namespace {

using opencuda::cublas::NoteTrsvLocal;
using opencuda::cublas::NoteTrsvReject;
using opencuda::kernels::TrsvProblem;
using opencuda::kernels::TrsvType;

// 拒绝原因短名（枚举在 cublas_trsv_stats.h；顺序 = 检查顺序）。
constexpr int kRNullHandle = opencuda::cublas::kTrsvRejectNullHandle;
constexpr int kRNullPointer = opencuda::cublas::kTrsvRejectNullPointer;
constexpr int kRUploInvalid = opencuda::cublas::kTrsvRejectUploInvalid;
constexpr int kRTransInvalid = opencuda::cublas::kTrsvRejectTransInvalid;
constexpr int kRDiagInvalid = opencuda::cublas::kTrsvRejectDiagInvalid;
constexpr int kRShapeNonPositive = opencuda::cublas::kTrsvRejectShapeNonPositive;
constexpr int kRIncNotOne = opencuda::cublas::kTrsvRejectIncNotOne;
constexpr int kRLeadingDim = opencuda::cublas::kTrsvRejectLeadingDim;
constexpr int kRDimTooLarge = opencuda::cublas::kTrsvRejectDimTooLarge;
constexpr int kRStream = opencuda::cublas::kTrsvRejectStream;
constexpr int kRDriverLaunch = opencuda::cublas::kTrsvRejectDriverLaunch;

using opencuda::cublas::typedgemm::MapDriverErrorToCublasStatus;
using opencuda::cublas::typedgemm::ResolveStream;

// ── 12 个官方签名的显式 typedef（逐字对齐 cublas_api.h / cublas.h）──────────────
// trsv v2（4）。
using StrsvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, const float*, int, float*, int);
using DtrsvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, const double*, int, double*, int);
using CtrsvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, const cuComplex*, int, cuComplex*, int);
using ZtrsvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, const cuDoubleComplex*, int, cuDoubleComplex*, int);
// trsv _v2_64（4）。
using Strsv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, const float*, int64_t, float*, int64_t);
using Dtrsv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, const double*, int64_t, double*, int64_t);
using Ctrsv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, const cuComplex*, int64_t, cuComplex*, int64_t);
using Ztrsv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, const cuDoubleComplex*, int64_t, cuDoubleComplex*, int64_t);
// trsv v1 base（4；cublas.h：char 参数、无 handle、void 返回）。
using StrsvV1Fn = void (*)(char, char, char, int, const float*, int, float*, int);
using DtrsvV1Fn = void (*)(char, char, char, int, const double*, int, double*, int);
using CtrsvV1Fn = void (*)(char, char, char, int, const cuComplex*, int, cuComplex*, int);
using ZtrsvV1Fn = void (*)(char, char, char, int, const cuDoubleComplex*, int, cuDoubleComplex*, int);

// ── 归一化（枚举/char → 内核整数；-1 = 转发）──────────────────────────────────
inline int NormalizeUplo(cublasFillMode_t uplo) {
  if (uplo == CUBLAS_FILL_MODE_LOWER) return 0;
  if (uplo == CUBLAS_FILL_MODE_UPPER) return 1;
  return -1;  // FULL=2 / 非法 → 官方 rc=7 XERBLA（deg uplo_full/uplo_inv）
}
inline int NormalizeUploChar(char uplo) {
  if (uplo == 'l' || uplo == 'L') return 0;
  if (uplo == 'u' || uplo == 'U') return 1;
  return -1;
}
inline int NormalizeTrans(cublasOperation_t trans) {
  if (trans == CUBLAS_OP_N) return 0;
  if (trans == CUBLAS_OP_T) return 1;
  if (trans == CUBLAS_OP_C) return 2;  // 共轭转置 A^H —— **本地支持**（内核表达共轭）
  return -1;  // 非法枚举 → 官方 rc=7（deg trans_inv）
}
inline int NormalizeTransChar(char trans) {
  if (trans == 'n' || trans == 'N') return 0;
  if (trans == 't' || trans == 'T') return 1;
  if (trans == 'c' || trans == 'C') return 2;
  return -1;  // 其余 → 官方 XERBLA no-op（v1deg trans_x）
}
inline int NormalizeDiag(cublasDiagType_t diag) {
  if (diag == CUBLAS_DIAG_NON_UNIT) return 0;
  if (diag == CUBLAS_DIAG_UNIT) return 1;
  return -1;  // 非法 → 官方 rc=7（cuBLAS 无 'D'）
}
inline int NormalizeDiagChar(char diag) {
  if (diag == 'n' || diag == 'N') return 0;
  if (diag == 'u' || diag == 'U') return 1;
  return -1;  // 'd'/'D' → 官方 XERBLA no-op（v1deg diag_d/diag_D）
}

// 维度上限：每参数 ≤ INT32_MAX 且 A 跨度 ≤ INT32_MAX（内核参数 int32；跨度检查
// 让「每参数都合法但乘积超 int32」的组合也转发 —— 内核 int 索引 UB 防线）。
constexpr int64_t kMaxDimension = 2147483647LL;

// 本地启动收尾：
//   kGemmNoContext → false（一批都没启动 → 上层转发放行，不计原因）；
//   0 / 其他       → true（计数 local；成功 SUCCESS / 失败映射、绝不转发）。
bool FinishTrsvLocal(int lrc, int type_fam, const char* symbol, cublasStatus_t* status) {
  if (lrc == opencuda::kernels::kGemmNoContext) {
    return false;
  }
  NoteTrsvLocal(type_fam);
  opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
  if (lrc == 0) {
    *status = CUBLAS_STATUS_SUCCESS;
    return true;
  }
  NoteTrsvReject(kRDriverLaunch);
  *status = MapDriverErrorToCublasStatus(lrc);
  return true;
}

// ── trsv 本地核心（base / _v2 / _v2_64 共用）—— 无 alpha/beta；in-place 固有 ──
// is_v2=false（v1）：跳过 ①⑩（无 handle/默认流）。
bool TryLocalTrsv(cublasHandle_t handle, bool is_v2, int uplo, int trans, int diag, int64_t n,
                  const void* A, int64_t lda, void* x, int64_t incx, TrsvType type, int type_fam,
                  const char* symbol, cublasStatus_t* status) {
  // ① handle 非空（仅 v2；官方 NULL handle rc=1 不崩 → 交给官方）。
  if (is_v2 && handle == nullptr) {
    NoteTrsvReject(kRNullHandle);
    return false;
  }
  // ② 指针非空（官方 NULL 数据指针 rc=0 no-op → 交给官方）。
  if (A == nullptr || x == nullptr) {
    NoteTrsvReject(kRNullPointer);
    return false;
  }
  // ③ uplo ∈ {L, U}（FULL/非法 → 官方 rc=7 XERBLA）。
  if (uplo < 0) {
    NoteTrsvReject(kRUploInvalid);
    return false;
  }
  // ④ trans ∈ {N, T, C}（C=共轭转置本地支持；非法枚举 → 官方 rc=7）。
  if (trans < 0) {
    NoteTrsvReject(kRTransInvalid);
    return false;
  }
  // ⑤ diag ∈ {NON_UNIT, UNIT}（cuBLAS 无 'D'）。
  if (diag < 0) {
    NoteTrsvReject(kRDiagInvalid);
    return false;
  }
  // ⑥ 维度为正（n=0 官方 rc=0 no-op；n<0 官方 rc=7 → 转发）。
  if (n <= 0) {
    NoteTrsvReject(kRShapeNonPositive);
    return false;
  }
  // ⑦ incx == 1（官方 ≥2 真 stride / =0 rc=7；内核只表达连续步长）。
  if (incx != 1) {
    NoteTrsvReject(kRIncNotOne);
    return false;
  }
  // ⑧ lda ≥ n（官方 rc=7）。
  if (lda < n) {
    NoteTrsvReject(kRLeadingDim);
    return false;
  }
  // ⑨ 维度上限 + A 跨度 (n-1)*lda + n ≤ INT32_MAX。
  if (n > kMaxDimension || lda > kMaxDimension) {
    NoteTrsvReject(kRDimTooLarge);
    return false;
  }
  if ((n - 1) * lda + n > kMaxDimension) {
    NoteTrsvReject(kRDimTooLarge);
    return false;
  }
  // ⑩ stream（仅 v2）。⚠ **无指针模式检查**（无标量 → 指针模式无关；DEVICE 模式
  //    也本地）；**无 in-place 检查**（固有模式，单线程内核天然安全）。
  CUstream stream = nullptr;
  if (is_v2) {
    if (!ResolveStream(handle, &stream)) {
      NoteTrsvReject(kRStream);
      return false;
    }
  }

  TrsvProblem p;
  p.a = A;
  p.x = x;  // 既读既写（内核：先读 x[i]=b[i] 后写 x[i]=解）
  p.n = static_cast<int>(n);
  p.lda = static_cast<int>(lda);
  p.uplo = uplo;
  p.trans = trans;
  p.diag = diag;
  p.stream = stream;
  const int lrc = opencuda::kernels::LaunchTrsv(type, p);
  return FinishTrsvLocal(lrc, type_fam, symbol, status);
}

// ── v1 本地核心（char 已归一化、无 handle、默认流）──────────────────────────────
// 返回 true → 本地路径完结（v1 无返回值；成功或启动失败都不再转发）；
// false → 转发官方 v1（官方自己面对；v1 不毒化已探针实证，但单测仍用 CPU 参照）。
bool TryLocalTrsvV1(int uplo, int trans, int diag, int n, const void* A, int lda, void* x,
                    int incx, TrsvType type, int type_fam, const char* symbol) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  return TryLocalTrsv(nullptr, false, uplo, trans, diag, n, A, lda, x, incx, type, type_fam,
                      symbol, &status);
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// trsv _v2（4 个）—— 强定义写在一行（gen_forwarders 自动剔除弱桩）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasStrsv_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int n, const float* A, int lda, float* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrsv(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                   A, lda, x, incx, TrsvType::kF32, opencuda::cublas::kTrsvTS, "cublasStrsv_v2",
                   &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<StrsvV2Fn>("cublas", "cublasStrsv_v2", handle, uplo, trans, diag, n, A, lda, x, incx);
}

extern "C" cublasStatus_t cublasDtrsv_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int n, const double* A, int lda, double* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrsv(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                   A, lda, x, incx, TrsvType::kF64, opencuda::cublas::kTrsvTD, "cublasDtrsv_v2",
                   &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DtrsvV2Fn>("cublas", "cublasDtrsv_v2", handle, uplo, trans, diag, n, A, lda, x, incx);
}

extern "C" cublasStatus_t cublasCtrsv_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int n, const cuComplex* A, int lda, cuComplex* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrsv(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                   A, lda, x, incx, TrsvType::kC32, opencuda::cublas::kTrsvTC, "cublasCtrsv_v2",
                   &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CtrsvV2Fn>("cublas", "cublasCtrsv_v2", handle, uplo, trans, diag, n, A, lda, x, incx);
}

extern "C" cublasStatus_t cublasZtrsv_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int n, const cuDoubleComplex* A, int lda, cuDoubleComplex* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrsv(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                   A, lda, x, incx, TrsvType::kZ64, opencuda::cublas::kTrsvTZ, "cublasZtrsv_v2",
                   &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZtrsvV2Fn>("cublas", "cublasZtrsv_v2", handle, uplo, trans, diag, n, A, lda, x, incx);
}

// ════════════════════════════════════════════════════════════════════════════
// trsv _v2_64（4 个；int64 维度 → ⑨ 范围检查）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasStrsv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t n, const float* A, int64_t lda, float* x, int64_t incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrsv(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                   A, lda, x, incx, TrsvType::kF32, opencuda::cublas::kTrsvTS, "cublasStrsv_v2_64",
                   &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Strsv64Fn>("cublas", "cublasStrsv_v2_64", handle, uplo, trans, diag, n, A, lda, x, incx);
}

extern "C" cublasStatus_t cublasDtrsv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t n, const double* A, int64_t lda, double* x, int64_t incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrsv(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                   A, lda, x, incx, TrsvType::kF64, opencuda::cublas::kTrsvTD, "cublasDtrsv_v2_64",
                   &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Dtrsv64Fn>("cublas", "cublasDtrsv_v2_64", handle, uplo, trans, diag, n, A, lda, x, incx);
}

extern "C" cublasStatus_t cublasCtrsv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t n, const cuComplex* A, int64_t lda, cuComplex* x, int64_t incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrsv(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                   A, lda, x, incx, TrsvType::kC32, opencuda::cublas::kTrsvTC, "cublasCtrsv_v2_64",
                   &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Ctrsv64Fn>("cublas", "cublasCtrsv_v2_64", handle, uplo, trans, diag, n, A, lda, x, incx);
}

extern "C" cublasStatus_t cublasZtrsv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t n, const cuDoubleComplex* A, int64_t lda, cuDoubleComplex* x, int64_t incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrsv(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                   A, lda, x, incx, TrsvType::kZ64, opencuda::cublas::kTrsvTZ, "cublasZtrsv_v2_64",
                   &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Ztrsv64Fn>("cublas", "cublasZtrsv_v2_64", handle, uplo, trans, diag, n, A, lda, x, incx);
}

// ════════════════════════════════════════════════════════════════════════════
// v1 legacy（4 个）—— 无 handle、char 参数、默认流、void 返回。
// 准入失败 → 转发官方 v1（官方自己面对；v1 不毒化已探针实证）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" void cublasStrsv(char uplo, char trans, char diag, int n, const float* A, int lda, float* x, int incx) {
  if (TryLocalTrsvV1(NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), n,
                     A, lda, x, incx, TrsvType::kF32, opencuda::cublas::kTrsvTS, "cublasStrsv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<StrsvV1Fn>("cublas", "cublasStrsv", uplo, trans, diag, n, A, lda, x, incx);
}

extern "C" void cublasDtrsv(char uplo, char trans, char diag, int n, const double* A, int lda, double* x, int incx) {
  if (TryLocalTrsvV1(NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), n,
                     A, lda, x, incx, TrsvType::kF64, opencuda::cublas::kTrsvTD, "cublasDtrsv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<DtrsvV1Fn>("cublas", "cublasDtrsv", uplo, trans, diag, n, A, lda, x, incx);
}

extern "C" void cublasCtrsv(char uplo, char trans, char diag, int n, const cuComplex* A, int lda, cuComplex* x, int incx) {
  if (TryLocalTrsvV1(NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), n,
                     A, lda, x, incx, TrsvType::kC32, opencuda::cublas::kTrsvTC, "cublasCtrsv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<CtrsvV1Fn>("cublas", "cublasCtrsv", uplo, trans, diag, n, A, lda, x, incx);
}

extern "C" void cublasZtrsv(char uplo, char trans, char diag, int n, const cuDoubleComplex* A, int lda, cuDoubleComplex* x, int incx) {
  if (TryLocalTrsvV1(NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), n,
                     A, lda, x, incx, TrsvType::kZ64, opencuda::cublas::kTrsvTZ, "cublasZtrsv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ZtrsvV1Fn>("cublas", "cublasZtrsv", uplo, trans, diag, n, A, lda, x, incx);
}

// ── 对外观测钩子（opencuda_cublas_trsv_* → 被 cublas 产物 hook_patterns
//    导出；零行为变化）──────────────────────────────────────────────────────────

// trsv 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_trsv_local_count(void) {
  opencuda::cublas::TrsvStats& stats = opencuda::cublas::TrsvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local;
}
// S 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_trsv_s_local_count(void) {
  opencuda::cublas::TrsvStats& stats = opencuda::cublas::TrsvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.s_local;
}
// D 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_trsv_d_local_count(void) {
  opencuda::cublas::TrsvStats& stats = opencuda::cublas::TrsvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.d_local;
}
// C 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_trsv_c_local_count(void) {
  opencuda::cublas::TrsvStats& stats = opencuda::cublas::TrsvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.c_local;
}
// Z 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_trsv_z_local_count(void) {
  opencuda::cublas::TrsvStats& stats = opencuda::cublas::TrsvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.z_local;
}
// 某个准入拒绝原因的累计次数。reason 越界返回 0。
extern "C" unsigned long long opencuda_cublas_trsv_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kTrsvRejectReasonCount) {
    return 0;
  }
  opencuda::cublas::TrsvStats& stats = opencuda::cublas::TrsvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}
// 一行摘要（「name=count;...;local=N」）。返回内部缓冲指针（调用方不得保存/跨线程）。
extern "C" const char* opencuda_cublas_trsv_reject_summary(void) {
  opencuda::cublas::TrsvStats& stats = opencuda::cublas::TrsvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}
// 清空全部准入计数与摘要（单测/差分每个用例开始前调用）。
extern "C" void opencuda_cublas_trsv_admit_reset_stats(void) {
  opencuda::cublas::TrsvStats& stats = opencuda::cublas::TrsvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kTrsvRejectReasonCount; ++reason) {
    stats.reject[static_cast<size_t>(reason)] = 0;
  }
  stats.local = 0;
  stats.s_local = 0;
  stats.d_local = 0;
  stats.c_local = 0;
  stats.z_local = 0;
  stats.summary.clear();
}
