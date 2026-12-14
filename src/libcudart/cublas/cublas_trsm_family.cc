// OpenCuda · cuBLAS · **trsm 三角求解（矩阵右端）族**（(S|D|C|Z)trsm{,_v2,_v2_64} 12 +
// (S|D|C|Z)trsmBatched{,_64} 8 —— 20 个强定义）
//
// 任务：T-cublas-v1-l2-trsm · SA-0126（阶段 3 批 3：trsm 20 符号 W→T）
//
// ── 本文件负责的符号（full_surface W 行实核 20 个）──────────────────────────────
//
//   (S|D|C|Z)trsm（v1 base，4）+ (S|D|C|Z)trsm_v2（4）+ (S|D|C|Z)trsm_v2_64（4）
//   + (S|D|C|Z)trsmBatched（4）+ (S|D|C|Z)trsmBatched_64（4）。
//   **cublasXt{S,D,C,Z}trsm 4 个不在本批** —— SA-0103 §3.4-a 范围尾政策（多 GPU
//   编排超出单卡目标平台；三框架无观测调用方）；维持现状 = 政策执行，不是缩范围。
//   签名：(handle, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb)；
//   **alpha 是指针**（v2/Batched；v1 base 传值）；**B 既读（右端）既写（解）in/out**；
//   **无 beta**（≠ trmm/gemm）。side=L：op(A) m×m、B m×n、lda≥m；side=R：op(A)
//   n×n、lda≥n；ldb≥m。全部 observed=0 → 无框架调用（full_surface 实核）。
//
// ── 语义与实现方式（全部 SA-0126 探针钉死，2026-12-14，~/sa0126/probe/ + out/）──
//
//   **本地路径 = 新内核 trsm_kernel.cu**（8 入口 = base 4 + batched 4）。
//   side=L：X = α·op(A)⁻¹·B —— 逐列解 op(A)·x = α·b（列间独立 → 一向量一线程）。
//   side=R：X = α·B·op(A)⁻¹ —— 逐行 = 对 N=op(A)ᵀ 的向量求解（行间独立）；
//   **前代方向与 L 相反**（side=R forward ⟺ (uplo=U∧trans=N) ∨ (uplo=L∧trans≠N)）。
//   op(A)(i,j)：N→A(i,j) / T→A(j,i) / C→conj(A(j,i))（共轭转置 A^H —— sem 探针
//   复数双解释对照 verdict=conjH ×16 钉死；实数 C=T 逐位 transcreal 探针）。
//   三角内才有项（uplo=L→i≥j；U→i≤j）；diag=UNIT → 对角 1（不读存储 ——
//   singunit NaN 毒化探针 UNIT_IGNORED ×4）。alpha **解后缩放**（X = α·solve(B)；
//   alpha=0 良态 → X=0 / alpha=0 奇异 → nan —— solve-then-scale 与官方角点一致，
//   alpha0 探针；alpha=±inf 组成差异诚实标注报告 §已知限制）。
//
//   **奇异/零对角**：官方 rc=0（不报错）+ B 含 inf/nan（无 info 出参；sing 探针）。
//   内核朴素除法自然复刻（IEEE 除零 → inf/nan）。准入**不**拒奇异（合法输入）。
//
//   **alpha 指针模式**：HOST（传值语义）→ 本地（启动器按类型解引用 host 指针）；
//   **DEVICE（设备指针）→ 转发 = hybrid 正常面（非 EP）**（ptrmode 探针官方 DEVICE
//   模式正确计算；沿标量族先例如实分类申报）。v1 base alpha **传值** → 指针模式
//   无关（沿 trmv/trsv 先例）。
//
//   **lda/ldb**：side=L lda≥m / side=R lda≥n（ldaR_ok 探针 lda=n 合法）/ ldb≥m；
//   违规官方 rc=7 XERBLA「param 9/11」→ 转发。
//
//   **m/n=0 → 官方 rc=0 no-op；m/n<0 → rc=7**（param 5/6）→ 转发。
//
//   **batched batchCount=0 → 官方 rc=0 no-op**（batdeg 探针 —— **≠ getrs 的 rc=13**，
//   LU/QR 坑#7「逐操作禁外推」再现）；<0 → rc=7 → 转发。
//
//   **NULL A/B（base）/ NULL 数组或条目（batched）→ 官方 rc=0 + 异步 fault(700)**
//   （deg/batdeg 探针 sync rc 钉死 —— LU/QR 坑#4 同款）。准入 null_pointer/device_array
//   → 转发（忠实官方；**不进共享套件** —— 污染上下文；由代码评审 + 隔离探针覆盖）。
//   NULL alpha → 官方 rc=7（同步拒）→ 转发。
//
//   **A==B 混叠 → 官方静默损坏**（alias 探针 relerr~1.0 rc=0）→ **混叠转发**
//   （getri 先例 SA-0125 决策#3：忠实官方含其 bug；base 指针比较 / batched 读回
//   条目比较；窄准入非 EP）。
//
//   **batched 数组面**：Aarray/Barray 设备指针数组读回校验（复用
//   typedgemm::ReadDevicePtrArray，沿 gemm_batched/luqr 先例；条目非空 / 无上下文 /
//   捕获中 / DtoH 失败 → device_array 计数 + 转发）。代价 = 每次调用主机同步停顿
//   （observed=0 诚实标注）。
//
//   **容差口径**（沿 SA-0124 trsv / SA-0125 luqr）：探针实测裕量（良态，tol_*）
//   S ≤5.9e-8 / C ≤6.9e-8 / D ≤1.6e-16 / Z ≤2.0e-16 → 单测容差 fp32 族（S/C）
//   rtol=1e-5（≥170×）/ fp64 族（D/Z）rtol=1e-10（»1e5×）；复数对照必须容差
//   （SA-0118 坑#2）；跨运行自洽 = 本地固定序逐位一致。
//
// ── 准入（拒绝即计数 + 转发；原因枚举见 cublas_trsm_stats.h）────────────────────
//
//   ① handle 非空（仅 v2；官方 NULL handle rc=1 不崩 —— 逐族探针）
//   ② 指针非空（alpha/A/B；官方 alpha NULL rc=7；A/B NULL rc=0+异步 fault 700）
//   ③ side ∈ {L, R}（官方 rc=7「param 1」）
//   ④ uplo ∈ {L, U}（含 FULL=2/非法 → 官方 rc=7「param 2」）
//   ⑤ trans ∈ {N, T, C}（**C=共轭转置本地支持**；OP_CONJG=3/非法 → 官方 rc=7「param 3」）
//   ⑥ diag ∈ {NON_UNIT, UNIT}（官方 rc=7「param 4」）
//   ⑦ 维度为正（m/n=0 官方 rc=0 no-op；<0 官方 rc=7 → 转发）
//   ⑧ 前导维够（side=L lda≥m / side=R lda≥n；ldb≥m；官方 rc=7「param 9/11」）
//   ⑨ 维度 ≤ INT32_MAX 且 A/B 跨度 ≤ INT32_MAX（内核 int 形参 UB 防线；_64 超位转发）
//   ⑩ pointer mode == HOST（仅 v2；DEVICE → 转发 = hybrid 正常面，非 EP）
//   ⑪ batched batchCount ∈ (0, INT32_MAX]（batch=0 官方 rc=0 no-op；<0 rc=7）
//   ⑫ stream 可解析（v2 公开 getter；v1 = 默认流）
//   ⑬ batched 设备指针数组读回校验（Aarray/Barray）
//   ⑭ A==B 混叠检测（base 指针 / batched 条目 → 转发；官方混叠静默损坏）
//   **无 in-place 检查**（B 既读既写是固有模式；内核逐向量先读后写天然安全）。
//   无当前上下文（启动器 kGemmNoContext）→ 转发放行、**不计原因**（沿 SA-0117~0125
//   先例）；**启动中途失败 → 绝不转发**（driver_launch 计数）。
//
// ── v1 base（4 个）────────────────────────────────────────────────────────────
//
//   char 参数（cublas.h 实证）：side 'l'/'L'/'r'/'R'；uplo 'l'/'L'/'u'/'U'；
//   trans 'n'/'N'/'t'/'T'/'c'/'C'；diag 'n'/'N'/'u'/'U'（v1c 探针 14 case 全接受 +
//   语义 = v2 同解释；非法 char → 官方 XERBLA no-op b_changed=0 → 转发）。
//   alpha **传值**（栈变量地址传内核）；无 handle/默认流/void 返回。
//   官方 v1 trsm **不毒化**（v1 探针 poison_clean=1 ×4 —— 沿 trsv；异于 v1 hemv
//   先例！但单测仍沿 SA-0120 纪律用 CPU 参照，不调官方 v1）。
//   v1 本地路径 = 内核异步（默认流；v1sync2 先例）。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D）：20 个符号全部由 libcublas.so.13 导出（full_surface 实核；
// cublasXt* 4 个同库但排除 = 政策）；libcublasLt 不导出 → 库标识 = "cublas"。
// 钩子 opencuda_cublas_trsm_* 只出现在本产物（carriers hook_patterns
// ["opencuda_cublas_*"] 覆盖）。
//
// ── 签名陷阱与注释风格（SA-0097/0105/0111~0125 同款纪律）──────────────────────
//
//   * 兜底转发一律**显式 typedef**（20 个 Fn 手写，逐字对齐 cublas_api.h /
//     cublas.h）；
//   * gen_forwarders.py 按「行首完整定义形态」扫强定义 → 强定义**写在一行里**，
//     且本文件只用 // 行注释、注释里不写任何符号的完整定义形态；
//   * v1 base 名在 cublas_v2.h 有 #define → _v2 兼容宏，但本文件**不含**
//     cublas_v2.h / cublas.h（只含 cublas_api.h —— 不声明 base 名、无宏，实核
//     cublas_api.h 无 `#define cublas*`）→ 定义不被改写、无声明冲突。

#include <cublas_api.h>
#include <cuda.h>  // CUresult / CUstream / CUdeviceptr（不调用任何驱动的头文件函数）

#include <cstdint>
#include <vector>

#include "forward/forward_dispatch.h"
#include "kernels/gemm_launcher.h"  // kGemmNoContext
#include "kernels/trsm_launcher.h"
#include "libcudart/cublas/cublas_trsm_stats.h"
#include "libcudart/cublas/cublas_typed_gemm_common.h"  // ResolveStream / ResolveGetPointerMode / ReadDevicePtrArray / MapDriverErrorToCublasStatus（只 include 不改）

namespace {

using opencuda::cublas::NoteTrsmLocal;
using opencuda::cublas::NoteTrsmReject;
using opencuda::kernels::TrsmType;

// 拒绝原因短名（枚举在 cublas_trsm_stats.h；顺序 = 检查顺序）。
constexpr int kRNullHandle = opencuda::cublas::kTrsmRejectNullHandle;
constexpr int kRNullPointer = opencuda::cublas::kTrsmRejectNullPointer;
constexpr int kRSideInvalid = opencuda::cublas::kTrsmRejectSideInvalid;
constexpr int kRUploInvalid = opencuda::cublas::kTrsmRejectUploInvalid;
constexpr int kRTransInvalid = opencuda::cublas::kTrsmRejectTransInvalid;
constexpr int kRDiagInvalid = opencuda::cublas::kTrsmRejectDiagInvalid;
constexpr int kRShapeNonPositive = opencuda::cublas::kTrsmRejectShapeNonPositive;
constexpr int kRLeadingDim = opencuda::cublas::kTrsmRejectLeadingDim;
constexpr int kRDimTooLarge = opencuda::cublas::kTrsmRejectDimTooLarge;
constexpr int kRPointerMode = opencuda::cublas::kTrsmRejectPointerMode;
constexpr int kRBatchNonPositive = opencuda::cublas::kTrsmRejectBatchNonPositive;
constexpr int kRStream = opencuda::cublas::kTrsmRejectStream;
constexpr int kRDeviceArray = opencuda::cublas::kTrsmRejectDeviceArray;
constexpr int kRAliasing = opencuda::cublas::kTrsmRejectAliasing;
constexpr int kRDriverLaunch = opencuda::cublas::kTrsmRejectDriverLaunch;

using opencuda::cublas::typedgemm::MapDriverErrorToCublasStatus;
using opencuda::cublas::typedgemm::ReadDevicePtrArray;
using opencuda::cublas::typedgemm::ResolveGetPointerMode;
using opencuda::cublas::typedgemm::ResolveStream;

// ── 20 个官方签名的显式 typedef（逐字对齐 cublas_api.h / cublas.h）──────────────
// trsm v2（4；int 维度；alpha 指针）。
using StrsmV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, int, const float*, const float*, int, float*, int);
using DtrsmV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, int, const double*, const double*, int, double*, int);
using CtrsmV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, int, const cuComplex*, const cuComplex*, int, cuComplex*, int);
using ZtrsmV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, int, const cuDoubleComplex*, const cuDoubleComplex*, int, cuDoubleComplex*, int);
// trsm _v2_64（4；int64 维度）。
using Strsm64Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, int64_t, const float*, const float*, int64_t, float*, int64_t);
using Dtrsm64Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, int64_t, const double*, const double*, int64_t, double*, int64_t);
using Ctrsm64Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, int64_t, const cuComplex*, const cuComplex*, int64_t, cuComplex*, int64_t);
using Ztrsm64Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, int64_t, const cuDoubleComplex*, const cuDoubleComplex*, int64_t, cuDoubleComplex*, int64_t);
// trsm Batched（4；设备指针数组 A[]/B[]；batchCount）。
using StrsmBatFn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, int, const float*, const float* const*, int, float* const*, int, int);
using DtrsmBatFn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, int, const double*, const double* const*, int, double* const*, int, int);
using CtrsmBatFn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, int, const cuComplex*, const cuComplex* const*, int, cuComplex* const*, int, int);
using ZtrsmBatFn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, int, const cuDoubleComplex*, const cuDoubleComplex* const*, int, cuDoubleComplex* const*, int, int);
// trsm Batched_64（4；int64 维度与 batchCount）。
using StrsmBat64Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, int64_t, const float*, const float* const*, int64_t, float* const*, int64_t, int64_t);
using DtrsmBat64Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, int64_t, const double*, const double* const*, int64_t, double* const*, int64_t, int64_t);
using CtrsmBat64Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, int64_t, const cuComplex*, const cuComplex* const*, int64_t, cuComplex* const*, int64_t, int64_t);
using ZtrsmBat64Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, int64_t, const cuDoubleComplex*, const cuDoubleComplex* const*, int64_t, cuDoubleComplex* const*, int64_t, int64_t);
// trsm v1 base（4；cublas.h：char 参数、无 handle、**alpha 传值**、void 返回）。
using StrsmV1Fn = void (*)(char, char, char, char, int, int, float, const float*, int, float*, int);
using DtrsmV1Fn = void (*)(char, char, char, char, int, int, double, const double*, int, double*, int);
using CtrsmV1Fn = void (*)(char, char, char, char, int, int, cuComplex, const cuComplex*, int, cuComplex*, int);
using ZtrsmV1Fn = void (*)(char, char, char, char, int, int, cuDoubleComplex, const cuDoubleComplex*, int, cuDoubleComplex*, int);

// ── 归一化（枚举/char → 内核整数；-1 = 转发）──────────────────────────────────
inline int NormalizeSide(cublasSideMode_t side) {
  if (side == CUBLAS_SIDE_LEFT) return 0;
  if (side == CUBLAS_SIDE_RIGHT) return 1;
  return -1;  // 非法 → 官方 rc=7 XERBLA「param 1」（deg side7）
}
inline int NormalizeSideChar(char side) {
  if (side == 'l' || side == 'L') return 0;
  if (side == 'r' || side == 'R') return 1;
  return -1;  // 其余 → 官方 XERBLA no-op（v1deg side_x；v1c 探针大小写全接受）
}
inline int NormalizeUplo(cublasFillMode_t uplo) {
  if (uplo == CUBLAS_FILL_MODE_LOWER) return 0;
  if (uplo == CUBLAS_FILL_MODE_UPPER) return 1;
  return -1;  // FULL=2 / 非法 → 官方 rc=7「param 2」（deg uplofull/uplo7）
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
  return -1;  // OP_CONJG=3 / 非法 → 官方 rc=7「param 3」（deg trans3/trans7）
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
  return -1;  // 非法 → 官方 rc=7「param 4」（deg diag2/diag7）
}
inline int NormalizeDiagChar(char diag) {
  if (diag == 'n' || diag == 'N') return 0;
  if (diag == 'u' || diag == 'U') return 1;
  return -1;  // 'd'/'D' → 官方 XERBLA no-op（v1deg diag_d/diag_D）
}

// 维度上限：每参数 ≤ INT32_MAX 且 A/B 跨度 ≤ INT32_MAX（内核 int 形参；跨度检查
// 让「每参数都合法但乘积超 int32」的组合也转发 —— 内核 int 索引 UB 防线）。
constexpr int64_t kMaxDimension = 2147483647LL;

// pointer mode 检查（必须 HOST —— DEVICE → 转发 = hybrid 正常面，非 EP）。
// ⚠ 不复用 typedgemm::CheckPointerModeHost（它计 typedgemm 的计数器 —— 会污染
// 别族观测）；用同一公开 getter + 本族计数器。
bool CheckPointerModeHostTrsm(cublasHandle_t handle) {
  opencuda::cublas::typedgemm::GetPointerModeFn get = ResolveGetPointerMode();
  if (get == nullptr) {
    NoteTrsmReject(kRPointerMode);
    return false;
  }
  cublasPointerMode_t mode = CUBLAS_POINTER_MODE_DEVICE;
  if (get(handle, &mode) != CUBLAS_STATUS_SUCCESS) {
    NoteTrsmReject(kRPointerMode);
    return false;
  }
  if (mode != CUBLAS_POINTER_MODE_HOST) {
    NoteTrsmReject(kRPointerMode);
    return false;
  }
  return true;
}

// 本地启动收尾：
//   kGemmNoContext → false（一批都没启动 → 上层转发放行，不计原因）；
//   0 / 其他       → true（计数 local；成功 SUCCESS / 失败映射、绝不转发）。
bool FinishTrsmLocal(int lrc, int type_fam, const char* symbol, cublasStatus_t* status) {
  if (lrc == opencuda::kernels::kGemmNoContext) {
    return false;
  }
  NoteTrsmLocal(type_fam);
  opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
  if (lrc == 0) {
    *status = CUBLAS_STATUS_SUCCESS;
    return true;
  }
  NoteTrsmReject(kRDriverLaunch);
  *status = MapDriverErrorToCublasStatus(lrc);
  return true;
}

// ── trsm 本地核心（v2 / _v2_64 / v1 共用）──────────────────────────────────────
// is_v2=false（v1）：跳过 ①（无 handle）与 ⑩（alpha 传值 → 指针模式无关）；流 = 默认。
bool TryLocalTrsm(cublasHandle_t handle, bool is_v2, int side, int uplo, int trans, int diag,
                  int64_t m, int64_t n, const void* alpha, const void* A, int64_t lda, void* B,
                  int64_t ldb, TrsmType type, int type_fam, const char* symbol,
                  cublasStatus_t* status) {
  // ① handle 非空（仅 v2；官方 NULL handle rc=1 不崩 → 交给官方）。
  if (is_v2 && handle == nullptr) {
    NoteTrsmReject(kRNullHandle);
    return false;
  }
  // ② 指针非空（官方：alpha NULL rc=7；A/B NULL rc=0 + 异步 fault 700 → 转发忠实）。
  if (alpha == nullptr || A == nullptr || B == nullptr) {
    NoteTrsmReject(kRNullPointer);
    return false;
  }
  // ③ side ∈ {L, R}。
  if (side < 0) {
    NoteTrsmReject(kRSideInvalid);
    return false;
  }
  // ④ uplo ∈ {L, U}（FULL/非法 → 官方 rc=7 XERBLA）。
  if (uplo < 0) {
    NoteTrsmReject(kRUploInvalid);
    return false;
  }
  // ⑤ trans ∈ {N, T, C}（C=共轭转置本地支持；OP_CONJG=3/非法 → 官方 rc=7）。
  if (trans < 0) {
    NoteTrsmReject(kRTransInvalid);
    return false;
  }
  // ⑥ diag ∈ {NON_UNIT, UNIT}。
  if (diag < 0) {
    NoteTrsmReject(kRDiagInvalid);
    return false;
  }
  // ⑦ 维度为正（m/n=0 官方 rc=0 no-op；<0 官方 rc=7 → 转发）。
  if (m <= 0 || n <= 0) {
    NoteTrsmReject(kRShapeNonPositive);
    return false;
  }
  // ⑧ 前导维够（side=L lda≥m / side=R lda≥n；ldb≥m；官方 rc=7「param 9/11」）。
  const int64_t lda_min = (side == 0) ? m : n;
  if (lda < lda_min || ldb < m) {
    NoteTrsmReject(kRLeadingDim);
    return false;
  }
  // ⑨ 维度上限 + A/B 跨度 ≤ INT32_MAX。
  if (m > kMaxDimension || n > kMaxDimension || lda > kMaxDimension ||
      ldb > kMaxDimension) {
    NoteTrsmReject(kRDimTooLarge);
    return false;
  }
  const int64_t kDim = (side == 0) ? m : n;
  if ((kDim - 1) * lda + kDim > kMaxDimension) {
    NoteTrsmReject(kRDimTooLarge);
    return false;
  }
  if ((n - 1) * ldb + m > kMaxDimension) {
    NoteTrsmReject(kRDimTooLarge);
    return false;
  }
  // ⑩ pointer mode == HOST（仅 v2；DEVICE → 转发 = hybrid 正常面）。
  //    v1 alpha 传值 → 指针模式无关（沿 trmv/trsv 先例）。
  if (is_v2 && !CheckPointerModeHostTrsm(handle)) {
    return false;
  }
  // ⑫ stream（仅 v2）。⚠ **无 in-place 检查**（B 既读既写是固有模式；内核逐向量
  //    先读后写天然安全 —— 单线程无竞态）。
  CUstream stream = nullptr;
  if (is_v2) {
    if (!ResolveStream(handle, &stream)) {
      NoteTrsmReject(kRStream);
      return false;
    }
  }
  // ⑭ A==B 混叠（官方静默损坏 —— alias 探针 relerr~1.0 → 转发忠实，getri 先例）。
  if (A == B) {
    NoteTrsmReject(kRAliasing);
    return false;
  }

  opencuda::kernels::TrsmProblem p;
  p.a = A;
  p.b = B;  // 既读（右端）既写（解）—— 内核逐向量先读后写
  p.alpha = alpha;  // host 指针（启动器按类型解引用；pointer mode HOST 已确认 / v1 传值栈地址）
  p.m = static_cast<int>(m);
  p.n = static_cast<int>(n);
  p.lda = static_cast<int>(lda);
  p.ldb = static_cast<int>(ldb);
  p.side = side;
  p.uplo = uplo;
  p.trans = trans;
  p.diag = diag;
  p.stream = stream;
  const int lrc = opencuda::kernels::LaunchTrsm(type, p);
  return FinishTrsmLocal(lrc, type_fam, symbol, status);
}

// ── trsm batched 本地核心（Batched / Batched_64 共用）───────────────────────────
// 准入 = base 链 + ⑪ batchCount + ⑬ 设备指针数组读回 + batched 混叠检测（条目比较）。
bool TryLocalTrsmBatched(cublasHandle_t handle, int side, int uplo, int trans, int diag,
                         int64_t m, int64_t n, const void* alpha, const void* Aarray, int64_t lda,
                         const void* Barray, int64_t ldb, int64_t batchCount, TrsmType type,
                         int type_fam, const char* symbol, cublasStatus_t* status) {
  if (handle == nullptr) {
    NoteTrsmReject(kRNullHandle);
    return false;
  }
  if (alpha == nullptr || Aarray == nullptr || Barray == nullptr) {
    NoteTrsmReject(kRNullPointer);
    return false;
  }
  if (side < 0) {
    NoteTrsmReject(kRSideInvalid);
    return false;
  }
  if (uplo < 0) {
    NoteTrsmReject(kRUploInvalid);
    return false;
  }
  if (trans < 0) {
    NoteTrsmReject(kRTransInvalid);
    return false;
  }
  if (diag < 0) {
    NoteTrsmReject(kRDiagInvalid);
    return false;
  }
  if (m <= 0 || n <= 0) {
    NoteTrsmReject(kRShapeNonPositive);
    return false;
  }
  const int64_t lda_min = (side == 0) ? m : n;
  if (lda < lda_min || ldb < m) {
    NoteTrsmReject(kRLeadingDim);
    return false;
  }
  if (m > kMaxDimension || n > kMaxDimension || lda > kMaxDimension ||
      ldb > kMaxDimension) {
    NoteTrsmReject(kRDimTooLarge);
    return false;
  }
  const int64_t kDim = (side == 0) ? m : n;
  if ((kDim - 1) * lda + kDim > kMaxDimension) {
    NoteTrsmReject(kRDimTooLarge);
    return false;
  }
  if ((n - 1) * ldb + m > kMaxDimension) {
    NoteTrsmReject(kRDimTooLarge);
    return false;
  }
  if (!CheckPointerModeHostTrsm(handle)) {
    return false;
  }
  // ⑪ batchCount（batch=0 官方 rc=0 no-op —— ≠ getrs 的 rc=13，逐操作禁外推；
  //    <0 官方 rc=7；> INT32_MAX 内核 int 形参防线 —— 同计入本原因，typedgemm
  //    CheckBatchCount 先例）。
  if (batchCount <= 0 || batchCount > kMaxDimension) {
    NoteTrsmReject(kRBatchNonPositive);
    return false;
  }
  CUstream stream = nullptr;
  if (!ResolveStream(handle, &stream)) {
    NoteTrsmReject(kRStream);
    return false;
  }
  // ⑬ 设备指针数组读回校验（条目非空；无上下文/捕获中/DtoH 失败 → 转发）。
  std::vector<void*> a_entries;
  std::vector<void*> b_entries;
  if (!ReadDevicePtrArray(Aarray, batchCount, &a_entries, stream) ||
      !ReadDevicePtrArray(Barray, batchCount, &b_entries, stream)) {
    NoteTrsmReject(kRDeviceArray);
    return false;
  }
  // ⑭ 混叠检测：任一条目 Aarray[b]==Barray[b] → 转发（官方混叠静默损坏 ——
  //    alias 探针；getri 先例 SA-0125 决策#3）。
  for (int64_t b = 0; b < batchCount; ++b) {
    if (a_entries[static_cast<size_t>(b)] == b_entries[static_cast<size_t>(b)]) {
      NoteTrsmReject(kRAliasing);
      return false;
    }
  }

  opencuda::kernels::TrsmBatchedProblem p;
  p.a_array = Aarray;
  p.b_array = Barray;
  p.alpha = alpha;  // host 指针（同上）
  p.m = static_cast<int>(m);
  p.n = static_cast<int>(n);
  p.lda = static_cast<int>(lda);
  p.ldb = static_cast<int>(ldb);
  p.side = side;
  p.uplo = uplo;
  p.trans = trans;
  p.diag = diag;
  p.batch_size = static_cast<int>(batchCount);
  p.stream = stream;
  const int lrc = opencuda::kernels::LaunchTrsmBatched(type, p);
  return FinishTrsmLocal(lrc, type_fam, symbol, status);
}

// ── v1 本地核心（char 已归一化、无 handle、alpha 传值栈地址、默认流）──────────────
// 返回 true → 本地路径完结（v1 无返回值；成功或启动失败都不再转发）；
// false → 转发官方 v1（官方自己面对；v1 不毒化已探针实证，但单测仍用 CPU 参照）。
bool TryLocalTrsmV1(int side, int uplo, int trans, int diag, int m, int n, const void* alpha,
                    const void* A, int lda, void* B, int ldb, TrsmType type, int type_fam,
                    const char* symbol) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  return TryLocalTrsm(nullptr, false, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb,
                      type, type_fam, symbol, &status);
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// trsm _v2（4 个）—— 强定义写在一行（gen_forwarders 自动剔除弱桩）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasStrsm_v2(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int m, int n, const float* alpha, const float* A, int lda, float* B, int ldb) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrsm(handle, true, NormalizeSide(side), NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), m, n, alpha, A, lda, B, ldb, TrsmType::kF32, opencuda::cublas::kTrsmTS, "cublasStrsm_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<StrsmV2Fn>("cublas", "cublasStrsm_v2", handle, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}

extern "C" cublasStatus_t cublasDtrsm_v2(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int m, int n, const double* alpha, const double* A, int lda, double* B, int ldb) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrsm(handle, true, NormalizeSide(side), NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), m, n, alpha, A, lda, B, ldb, TrsmType::kF64, opencuda::cublas::kTrsmTD, "cublasDtrsm_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DtrsmV2Fn>("cublas", "cublasDtrsm_v2", handle, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}

extern "C" cublasStatus_t cublasCtrsm_v2(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int m, int n, const cuComplex* alpha, const cuComplex* A, int lda, cuComplex* B, int ldb) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrsm(handle, true, NormalizeSide(side), NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), m, n, alpha, A, lda, B, ldb, TrsmType::kC32, opencuda::cublas::kTrsmTC, "cublasCtrsm_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CtrsmV2Fn>("cublas", "cublasCtrsm_v2", handle, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}

extern "C" cublasStatus_t cublasZtrsm_v2(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int m, int n, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int lda, cuDoubleComplex* B, int ldb) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrsm(handle, true, NormalizeSide(side), NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), m, n, alpha, A, lda, B, ldb, TrsmType::kZ64, opencuda::cublas::kTrsmTZ, "cublasZtrsm_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZtrsmV2Fn>("cublas", "cublasZtrsm_v2", handle, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}

// ════════════════════════════════════════════════════════════════════════════
// trsm _v2_64（4 个；int64 维度 → ⑨ 范围检查）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasStrsm_v2_64(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t m, int64_t n, const float* alpha, const float* A, int64_t lda, float* B, int64_t ldb) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrsm(handle, true, NormalizeSide(side), NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), m, n, alpha, A, lda, B, ldb, TrsmType::kF32, opencuda::cublas::kTrsmTS, "cublasStrsm_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Strsm64Fn>("cublas", "cublasStrsm_v2_64", handle, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}

extern "C" cublasStatus_t cublasDtrsm_v2_64(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t m, int64_t n, const double* alpha, const double* A, int64_t lda, double* B, int64_t ldb) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrsm(handle, true, NormalizeSide(side), NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), m, n, alpha, A, lda, B, ldb, TrsmType::kF64, opencuda::cublas::kTrsmTD, "cublasDtrsm_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Dtrsm64Fn>("cublas", "cublasDtrsm_v2_64", handle, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}

extern "C" cublasStatus_t cublasCtrsm_v2_64(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t m, int64_t n, const cuComplex* alpha, const cuComplex* A, int64_t lda, cuComplex* B, int64_t ldb) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrsm(handle, true, NormalizeSide(side), NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), m, n, alpha, A, lda, B, ldb, TrsmType::kC32, opencuda::cublas::kTrsmTC, "cublasCtrsm_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Ctrsm64Fn>("cublas", "cublasCtrsm_v2_64", handle, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}

extern "C" cublasStatus_t cublasZtrsm_v2_64(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t m, int64_t n, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int64_t lda, cuDoubleComplex* B, int64_t ldb) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrsm(handle, true, NormalizeSide(side), NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), m, n, alpha, A, lda, B, ldb, TrsmType::kZ64, opencuda::cublas::kTrsmTZ, "cublasZtrsm_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Ztrsm64Fn>("cublas", "cublasZtrsm_v2_64", handle, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}

// ════════════════════════════════════════════════════════════════════════════
// trsm Batched（4 个）—— 设备指针数组面（读回校验 + 混叠检测在准入）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasStrsmBatched(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int m, int n, const float* alpha, const float* const Aarray[], int lda, float* const Barray[], int ldb, int batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrsmBatched(handle, NormalizeSide(side), NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), m, n, alpha, reinterpret_cast<const void*>(Aarray), lda, reinterpret_cast<const void*>(Barray), ldb, batchCount, TrsmType::kF32, opencuda::cublas::kTrsmTS, "cublasStrsmBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<StrsmBatFn>("cublas", "cublasStrsmBatched", handle, side, uplo, trans, diag, m, n, alpha, Aarray, lda, Barray, ldb, batchCount);
}

extern "C" cublasStatus_t cublasDtrsmBatched(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int m, int n, const double* alpha, const double* const Aarray[], int lda, double* const Barray[], int ldb, int batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrsmBatched(handle, NormalizeSide(side), NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), m, n, alpha, reinterpret_cast<const void*>(Aarray), lda, reinterpret_cast<const void*>(Barray), ldb, batchCount, TrsmType::kF64, opencuda::cublas::kTrsmTD, "cublasDtrsmBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DtrsmBatFn>("cublas", "cublasDtrsmBatched", handle, side, uplo, trans, diag, m, n, alpha, Aarray, lda, Barray, ldb, batchCount);
}

extern "C" cublasStatus_t cublasCtrsmBatched(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int m, int n, const cuComplex* alpha, const cuComplex* const Aarray[], int lda, cuComplex* const Barray[], int ldb, int batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrsmBatched(handle, NormalizeSide(side), NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), m, n, alpha, reinterpret_cast<const void*>(Aarray), lda, reinterpret_cast<const void*>(Barray), ldb, batchCount, TrsmType::kC32, opencuda::cublas::kTrsmTC, "cublasCtrsmBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CtrsmBatFn>("cublas", "cublasCtrsmBatched", handle, side, uplo, trans, diag, m, n, alpha, Aarray, lda, Barray, ldb, batchCount);
}

extern "C" cublasStatus_t cublasZtrsmBatched(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int m, int n, const cuDoubleComplex* alpha, const cuDoubleComplex* const Aarray[], int lda, cuDoubleComplex* const Barray[], int ldb, int batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrsmBatched(handle, NormalizeSide(side), NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), m, n, alpha, reinterpret_cast<const void*>(Aarray), lda, reinterpret_cast<const void*>(Barray), ldb, batchCount, TrsmType::kZ64, opencuda::cublas::kTrsmTZ, "cublasZtrsmBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZtrsmBatFn>("cublas", "cublasZtrsmBatched", handle, side, uplo, trans, diag, m, n, alpha, Aarray, lda, Barray, ldb, batchCount);
}

// ════════════════════════════════════════════════════════════════════════════
// trsm Batched_64（4 个；int64 维度与 batchCount）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasStrsmBatched_64(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t m, int64_t n, const float* alpha, const float* const Aarray[], int64_t lda, float* const Barray[], int64_t ldb, int64_t batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrsmBatched(handle, NormalizeSide(side), NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), m, n, alpha, reinterpret_cast<const void*>(Aarray), lda, reinterpret_cast<const void*>(Barray), ldb, batchCount, TrsmType::kF32, opencuda::cublas::kTrsmTS, "cublasStrsmBatched_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<StrsmBat64Fn>("cublas", "cublasStrsmBatched_64", handle, side, uplo, trans, diag, m, n, alpha, Aarray, lda, Barray, ldb, batchCount);
}

extern "C" cublasStatus_t cublasDtrsmBatched_64(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t m, int64_t n, const double* alpha, const double* const Aarray[], int64_t lda, double* const Barray[], int64_t ldb, int64_t batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrsmBatched(handle, NormalizeSide(side), NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), m, n, alpha, reinterpret_cast<const void*>(Aarray), lda, reinterpret_cast<const void*>(Barray), ldb, batchCount, TrsmType::kF64, opencuda::cublas::kTrsmTD, "cublasDtrsmBatched_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DtrsmBat64Fn>("cublas", "cublasDtrsmBatched_64", handle, side, uplo, trans, diag, m, n, alpha, Aarray, lda, Barray, ldb, batchCount);
}

extern "C" cublasStatus_t cublasCtrsmBatched_64(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t m, int64_t n, const cuComplex* alpha, const cuComplex* const Aarray[], int64_t lda, cuComplex* const Barray[], int64_t ldb, int64_t batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrsmBatched(handle, NormalizeSide(side), NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), m, n, alpha, reinterpret_cast<const void*>(Aarray), lda, reinterpret_cast<const void*>(Barray), ldb, batchCount, TrsmType::kC32, opencuda::cublas::kTrsmTC, "cublasCtrsmBatched_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CtrsmBat64Fn>("cublas", "cublasCtrsmBatched_64", handle, side, uplo, trans, diag, m, n, alpha, Aarray, lda, Barray, ldb, batchCount);
}

extern "C" cublasStatus_t cublasZtrsmBatched_64(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t m, int64_t n, const cuDoubleComplex* alpha, const cuDoubleComplex* const Aarray[], int64_t lda, cuDoubleComplex* const Barray[], int64_t ldb, int64_t batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrsmBatched(handle, NormalizeSide(side), NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), m, n, alpha, reinterpret_cast<const void*>(Aarray), lda, reinterpret_cast<const void*>(Barray), ldb, batchCount, TrsmType::kZ64, opencuda::cublas::kTrsmTZ, "cublasZtrsmBatched_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZtrsmBat64Fn>("cublas", "cublasZtrsmBatched_64", handle, side, uplo, trans, diag, m, n, alpha, Aarray, lda, Barray, ldb, batchCount);
}

// ════════════════════════════════════════════════════════════════════════════
// v1 legacy（4 个）—— 无 handle、char 参数、**alpha 传值**、默认流、void 返回。
// 准入失败 → 转发官方 v1（官方自己面对；v1 不毒化已探针实证）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" void cublasStrsm(char side, char uplo, char trans, char diag, int m, int n, float alpha, const float* A, int lda, float* B, int ldb) {
  if (TryLocalTrsmV1(NormalizeSideChar(side), NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), m, n, &alpha, A, lda, B, ldb, TrsmType::kF32, opencuda::cublas::kTrsmTS, "cublasStrsm")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<StrsmV1Fn>("cublas", "cublasStrsm", side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}

extern "C" void cublasDtrsm(char side, char uplo, char trans, char diag, int m, int n, double alpha, const double* A, int lda, double* B, int ldb) {
  if (TryLocalTrsmV1(NormalizeSideChar(side), NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), m, n, &alpha, A, lda, B, ldb, TrsmType::kF64, opencuda::cublas::kTrsmTD, "cublasDtrsm")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<DtrsmV1Fn>("cublas", "cublasDtrsm", side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}

extern "C" void cublasCtrsm(char side, char uplo, char trans, char diag, int m, int n, cuComplex alpha, const cuComplex* A, int lda, cuComplex* B, int ldb) {
  if (TryLocalTrsmV1(NormalizeSideChar(side), NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), m, n, &alpha, A, lda, B, ldb, TrsmType::kC32, opencuda::cublas::kTrsmTC, "cublasCtrsm")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<CtrsmV1Fn>("cublas", "cublasCtrsm", side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}

extern "C" void cublasZtrsm(char side, char uplo, char trans, char diag, int m, int n, cuDoubleComplex alpha, const cuDoubleComplex* A, int lda, cuDoubleComplex* B, int ldb) {
  if (TryLocalTrsmV1(NormalizeSideChar(side), NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), m, n, &alpha, A, lda, B, ldb, TrsmType::kZ64, opencuda::cublas::kTrsmTZ, "cublasZtrsm")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ZtrsmV1Fn>("cublas", "cublasZtrsm", side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}

// ── 对外观测钩子（opencuda_cublas_trsm_* → 被 cublas 产物 hook_patterns
//    导出；零行为变化）──────────────────────────────────────────────────────────

// trsm 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_trsm_local_count(void) {
  opencuda::cublas::TrsmStats& stats = opencuda::cublas::TrsmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local;
}
// S 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_trsm_s_local_count(void) {
  opencuda::cublas::TrsmStats& stats = opencuda::cublas::TrsmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.s_local;
}
// D 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_trsm_d_local_count(void) {
  opencuda::cublas::TrsmStats& stats = opencuda::cublas::TrsmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.d_local;
}
// C 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_trsm_c_local_count(void) {
  opencuda::cublas::TrsmStats& stats = opencuda::cublas::TrsmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.c_local;
}
// Z 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_trsm_z_local_count(void) {
  opencuda::cublas::TrsmStats& stats = opencuda::cublas::TrsmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.z_local;
}
// 某个准入拒绝原因的累计次数。reason 越界返回 0。
extern "C" unsigned long long opencuda_cublas_trsm_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kTrsmRejectReasonCount) {
    return 0;
  }
  opencuda::cublas::TrsmStats& stats = opencuda::cublas::TrsmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}
// 一行摘要（「name=count;...;local=N」）。返回内部缓冲指针（调用方不得保存/跨线程）。
extern "C" const char* opencuda_cublas_trsm_reject_summary(void) {
  opencuda::cublas::TrsmStats& stats = opencuda::cublas::TrsmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}
// 清空全部准入计数与摘要（单测/差分每个用例开始前调用）。
extern "C" void opencuda_cublas_trsm_admit_reset_stats(void) {
  opencuda::cublas::TrsmStats& stats = opencuda::cublas::TrsmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kTrsmRejectReasonCount; ++reason) {
    stats.reject[static_cast<size_t>(reason)] = 0;
  }
  stats.local = 0;
  stats.s_local = 0;
  stats.d_local = 0;
  stats.c_local = 0;
  stats.z_local = 0;
  stats.summary.clear();
}
