// OpenCuda · cuBLAS · 经典 **matvec 标准格式族**（symv 对称 / trmv 三角无标量 /
// gbmv 带状 × {v1 base, _v2, _v2_64} —— 34 个强定义）
//
// 任务：T-cublas-v1-l2-matvec-std · SA-0120（阶段 1 批次 1/3：V1 L2 matvec 标准 34）
//
// ── 本文件负责的符号（full_surface W 行实核 34 个）──────────────────────────────
//
//   symv 10：cublas{S,D}symv{,_v2,_v2_64}（6）+ cublas{C,Z}symv{_v2,_v2_64}（4）。
//     ⚠ C/Z 的 v1 base 不在 W 面 —— legacy cublas.h 只声明 S/D symv（实核）。
//   trmv 12：cublas{S,D,C,Z}trmv{,_v2,_v2_64}（**无 alpha/beta** —— 签名异于
//     gemv/symv：y := op(A)·x）。
//   gbmv 12：cublas{S,D,C,Z}gbmv{,_v2,_v2_64}。
//
// ── 语义与实现方式（全部探针钉死，2026-12-10，~/sa0120/probe/ + out/）──────────
//
//   **本地路径 = 新内核 matvec_std_kernel.cu**（3 族 × 4 类型 = 12 入口 + trmv
//   copy ×4；block-per-output + 256 线程固定树归约 → 跨运行逐位自洽）。任务书
//   §二「复用 gemv 路径（n=1 GEMM 映射）」的复核结论：**symv/gbmv 的格式特异
//   存储（三角对称索引 / band 布局）GEMM 映射表达不了**（GEMM 读满矩阵/满列，
//   symv 只用一个三角、gbmv 只读带内 —— 映射过去会读到毒化区/错元素）→ 正确
//   复用面 = 新内核（任务书红线 B：「格式特异部分若需新内核 = 新文件」）。
//   trmv 无 alpha/beta + in-place 固有 → 单独路径（copy x→scratch + compute，
//   见内核文件头；n ≤ 262144 → 本地；超限转发 dim_too_large）。
//
//   symv：y[i] = alpha·Σ_j S(i,j)x[j] + beta·y[i]；S(i,j) = 存储三角元素
//     （uplo=L → A[max(i,j)+min(i,j)*lda]；U → A[min(i,j)+max(i,j)*lda]）；
//     A n×n 列主序 lda ≥ n；**复数无共轭**（对称 A=A^T，非 Hermitian —— C 族
//     双解释对照 e_noj=0 钉死）。
//   trmv：y := op(A)·x（N: A(i,j)；T: A(j,i)；C: conj(A(j,i)) —— 本地只 N/T，
//     C 转发）；三角内才有项（L: a≥b；U: a≤b）；diag=UNIT → 对角系数 1（不读
//     存储）；cuBLAS diag 只有 NON_UNIT/UNIT（**无 'D'** —— library_types.h +
//     v1 'd'/'D' XERBLA 探针）。
//   gbmv：**A 恒 m×n 列主序带状**（cuBLAS 文档 §2.6.1 + 非方形脉冲探针钉死 ——
//     **不是** netlib 的 trans 换维）：A(i,j) 存 slot = ku+(i-j)+j*lda；band
//     i-j ∈ [-ku, kl]；lda ≥ kl+ku+1；trans=N：y（长 m）= alpha·A·x（长 n）+
//     beta·y；trans=T：y（长 n）= alpha·A^T·x（长 m）+ beta·y（**x 长 m、y 长
//     n —— 与 trans=N 互换**）；C = 共轭（转发）。
//
//   **状态机（逐族探针钉死 —— 三族互不相同，且都 ≠ gemv/hpmv）**：
//   * symv：alpha==0 **也恒读 A/x**（0·NaN 传播 —— a0b0_anan/a0b1_anan → NaN）；
//     beta==0 不读 y；a0b0（clean）→ y = 0·acc = 0。
//   * gbmv：(alpha==0 ∧ beta≠0) → **不读 A/x**（y = beta·y 干净）；其余恒读
//     A/x；beta≠0 才读 y；a0b0 → y = 0·acc（NaN 传播）。
//   * trmv：无标量 → 无状态机；全量覆写。
//   内核逐族复刻（MatvecSymvBody 恒算 acc / MatvecGbmvBody need_acc 短路 /
//   MatvecTrmvBody 无标量）→ observable 逐组合单测断言。
//
//   **容差口径**（matvec = BLAS-2 惯例，沿 SA-0118 gemv）：探针实测裕量 symv
//   S 6.1e-8 / D 1.3e-15 / C 1.6e-7；trmv S 1.5e-7 / C 6.8e-7；gbmv S 5.8e-8 /
//   C 2.0e-7 → 单测容差 fp32 rtol=1e-5（≥15×）/ fp64 rtol=1e-10；复数对照
//   必须容差（SA-0118 坑#2）；跨运行自洽 = 本地固定序逐位一致（单测断言）。
//
// ── 准入（拒绝即计数 + 转发；原因枚举见 cublas_matvecstd_stats.h）──────────────
//
//   ① handle 非空（仅 v2；三族官方 NULL handle 都 rc=1 不崩 —— 逐族探针）
//   ② 指针非空（三族官方 NULL 数据指针 rc=0 no-op —— 与 gemv 的 rc=7 不同）
//   ③ uplo ∈ {L, U}（symv/trmv；含 FULL=2/非法 → 官方 rc=7 XERBLA）
//   ④ trans ∈ {N, T}（trmv/gbmv；复数 C=共轭转置内核不表达 → 转发；实数 C
//     沿 SA-0021 先例转发；非法枚举官方 rc=7）
//   ⑤ diag ∈ {NON_UNIT, UNIT}（trmv；官方 rc=7）
//   ⑥ 维度为正（n>0 symv/trmv；m>0∧n>0 gbmv；官方 rc=0 no-op）
//   ⑦ incx==1（symv/gbmv 还查 incy==1；官方 rc=0 且 no-op —— 与 gemv 的任意
//     步长正确不同；incx=0 官方 rc=7）
//   ⑧ band 合法（gbmv kl≥0 ∧ ku≥0；官方 rc=7）
//   ⑨ lda 够（symv/trmv lda≥n；gbmv lda≥kl+ku+1；官方 rc=7）
//   ⑩ 维度 ≤ INT32_MAX 且 A 跨度 ≤ INT32_MAX（trmv 还查 n ≤ 262144 scratch
//     容量；_64 变体超位 → 转发）
//   ⑪ x != y（symv/gbmv in-place → 转发 —— 官方正确支持，但本地 block-per-
//     output 内核读 x 写 y 有跨 block 竞态；trmv 无此条 —— in-place 固有，
//     scratch 两阶段本地支持）
//   ⑫ 指针模式 == HOST（symv/gbmv；DEVICE → d3 政策转发；trmv 无标量不查）
//   ⑬ stream 可解析（v2 公开 getter；v1 = 默认流）
//   无当前上下文（启动器 kGemmNoContext）→ 转发放行、**不计原因**（沿 SA-0117/
//   0118 先例）；**启动中途失败 → 绝不转发**（driver_launch 计数；trmv copy
//   成功 + compute 失败 → copy 已入队 → 同样绝不转发）。
//
// ── v1 base（10 个：S/D symv + 4×trmv + 4×gbmv）────────────────────────────────
//
//   char 参数（cublas.h 实证）：uplo 'l'/'L'/'u'/'U'；trans 'n'/'N'/'t'/'T'
//   （复数 'c' = 共轭 → 转发）；diag 'n'/'N'/'u'/'U'（'d'/'D' → 官方 XERBLA
//   no-op → 转发）。alpha/beta **传值**（symv/gbmv）→ 栈局部地址（恒 HOST 语义）。
//   无 handle/指针模式/默认流。官方 v1 毒化共享堆（SA-0111~0117 纪律）→ 单测
//   不调官方 v1（CPU 参照）；v1 本地路径 = 内核异步（v1sync2 先例）。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D）：34 个符号全部由 libcublas.so.13 导出（full_surface 实核）；
// libcublasLt 不导出 → 库标识 = "cublas"。钩子 opencuda_cublas_matvecstd_* 只
// 出现在本产物（carriers hook_patterns ["opencuda_cublas_*"] 覆盖）。
//
// ── 签名陷阱与注释风格（SA-0097/0105/0111~0119 同款纪律）──────────────────────
//
//   * 兜底转发一律**显式 typedef**（34 个 Fn 手写，逐字对齐 cublas_api.h /
//     cublas.h）；
//   * gen_forwarders.py 按「行首完整定义形态」扫强定义 → 强定义**写在一行里**，
//     且本文件只用 // 行注释、注释里不写任何符号的完整定义形态；
//   * v1 base 名在 cublas_v2.h 有 #define → _v2 兼容宏，但本文件**不含**
//     cublas_v2.h（只含 cublas_api.h —— 不声明 base 名、无宏）→ 定义不被改写；
//   * v1 的 alpha/beta 是**传值**（cublas.h 实证），v2 是指针 —— 两种形态都钉死。

#include <cublas_api.h>
#include <cuda.h>  // CUresult / CUstream / CUdeviceptr（不调用任何驱动的头文件函数）

#include <cstdint>

#include "forward/forward_dispatch.h"
#include "kernels/gemm_launcher.h"  // kGemmNoContext
#include "kernels/matvec_std_launcher.h"
#include "libcudart/cublas/cublas_matvecstd_stats.h"
#include "libcudart/cublas/cublas_typed_gemm_common.h"  // ResolveStream / MapDriverErrorToCublasStatus（只 include 不改）

namespace {

using opencuda::cublas::NoteMatvecStdLocal;
using opencuda::cublas::NoteMatvecStdReject;
using opencuda::kernels::MatvecGbmvProblem;
using opencuda::kernels::MatvecStdType;
using opencuda::kernels::MatvecSymvProblem;
using opencuda::kernels::MatvecTrmvProblem;

// 拒绝原因短名（枚举在 cublas_matvecstd_stats.h；顺序 = 检查顺序）。
constexpr int kRNullHandle = opencuda::cublas::kMatvecStdRejectNullHandle;
constexpr int kRNullPointer = opencuda::cublas::kMatvecStdRejectNullPointer;
constexpr int kRUploInvalid = opencuda::cublas::kMatvecStdRejectUploInvalid;
constexpr int kRTransUnsupported = opencuda::cublas::kMatvecStdRejectTransUnsupported;
constexpr int kRDiagInvalid = opencuda::cublas::kMatvecStdRejectDiagInvalid;
constexpr int kRShapeNonPositive = opencuda::cublas::kMatvecStdRejectShapeNonPositive;
constexpr int kRIncNotOne = opencuda::cublas::kMatvecStdRejectIncNotOne;
constexpr int kRBandInvalid = opencuda::cublas::kMatvecStdRejectBandInvalid;
constexpr int kRLeadingDim = opencuda::cublas::kMatvecStdRejectLeadingDim;
constexpr int kRDimTooLarge = opencuda::cublas::kMatvecStdRejectDimTooLarge;
constexpr int kRInplace = opencuda::cublas::kMatvecStdRejectInplace;
constexpr int kRDeviceMode = opencuda::cublas::kMatvecStdRejectDeviceMode;
constexpr int kRStream = opencuda::cublas::kMatvecStdRejectStream;
constexpr int kRDriverLaunch = opencuda::cublas::kMatvecStdRejectDriverLaunch;

using opencuda::cublas::typedgemm::MapDriverErrorToCublasStatus;
using opencuda::cublas::typedgemm::ResolveStream;

// ── 34 个官方签名的显式 typedef（逐字对齐 cublas_api.h / cublas.h）──────────────
// symv v2（4）。
using SsymvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const float*, const float*, int, const float*, int, const float*, float*, int);
using DsymvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const double*, const double*, int, const double*, int, const double*, double*, int);
using CsymvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const cuComplex*, const cuComplex*, int, const cuComplex*, int, const cuComplex*, cuComplex*, int);
using ZsymvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const cuDoubleComplex*, const cuDoubleComplex*, int, const cuDoubleComplex*, int, const cuDoubleComplex*, cuDoubleComplex*, int);
// symv _v2_64（4）。
using Ssymv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const float*, const float*, int64_t, const float*, int64_t, const float*, float*, int64_t);
using Dsymv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const double*, const double*, int64_t, const double*, int64_t, const double*, double*, int64_t);
using Csymv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const cuComplex*, const cuComplex*, int64_t, const cuComplex*, int64_t, const cuComplex*, cuComplex*, int64_t);
using Zsymv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const cuDoubleComplex*, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, cuDoubleComplex*, int64_t);
// trmv v2（4）/ _v2_64（4）—— 无 alpha/beta。
using StrmvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, const float*, int, float*, int);
using DtrmvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, const double*, int, double*, int);
using CtrmvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, const cuComplex*, int, cuComplex*, int);
using ZtrmvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, const cuDoubleComplex*, int, cuDoubleComplex*, int);
using Strmv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, const float*, int64_t, float*, int64_t);
using Dtrmv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, const double*, int64_t, double*, int64_t);
using Ctrmv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, const cuComplex*, int64_t, cuComplex*, int64_t);
using Ztrmv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, const cuDoubleComplex*, int64_t, cuDoubleComplex*, int64_t);
// gbmv v2（4）/ _v2_64（4）。
using SgbmvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, int, int, const float*, const float*, int, const float*, int, const float*, float*, int);
using DgbmvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, int, int, const double*, const double*, int, const double*, int, const double*, double*, int);
using CgbmvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, int, int, const cuComplex*, const cuComplex*, int, const cuComplex*, int, const cuComplex*, cuComplex*, int);
using ZgbmvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, int, int, const cuDoubleComplex*, const cuDoubleComplex*, int, const cuDoubleComplex*, int, const cuDoubleComplex*, cuDoubleComplex*, int);
using Sgbmv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int64_t, int64_t, int64_t, int64_t, const float*, const float*, int64_t, const float*, int64_t, const float*, float*, int64_t);
using Dgbmv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int64_t, int64_t, int64_t, int64_t, const double*, const double*, int64_t, const double*, int64_t, const double*, double*, int64_t);
using Cgbmv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int64_t, int64_t, int64_t, int64_t, const cuComplex*, const cuComplex*, int64_t, const cuComplex*, int64_t, const cuComplex*, cuComplex*, int64_t);
using Zgbmv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int64_t, int64_t, int64_t, int64_t, const cuDoubleComplex*, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, cuDoubleComplex*, int64_t);
// v1 base（10；cublas.h：char 参数、alpha/beta 传值、无 handle、void 返回）。
using SsymvV1Fn = void (*)(char, int, float, const float*, int, const float*, int, float, float*, int);
using DsymvV1Fn = void (*)(char, int, double, const double*, int, const double*, int, double, double*, int);
using StrmvV1Fn = void (*)(char, char, char, int, const float*, int, float*, int);
using DtrmvV1Fn = void (*)(char, char, char, int, const double*, int, double*, int);
using CtrmvV1Fn = void (*)(char, char, char, int, const cuComplex*, int, cuComplex*, int);
using ZtrmvV1Fn = void (*)(char, char, char, int, const cuDoubleComplex*, int, cuDoubleComplex*, int);
using SgbmvV1Fn = void (*)(char, int, int, int, int, float, const float*, int, const float*, int, float, float*, int);
using DgbmvV1Fn = void (*)(char, int, int, int, int, double, const double*, int, const double*, int, double, double*, int);
using CgbmvV1Fn = void (*)(char, int, int, int, int, cuComplex, const cuComplex*, int, const cuComplex*, int, cuComplex, cuComplex*, int);
using ZgbmvV1Fn = void (*)(char, int, int, int, int, cuDoubleComplex, const cuDoubleComplex*, int, const cuDoubleComplex*, int, cuDoubleComplex, cuDoubleComplex*, int);

// ── 归一化（枚举/char → 内核整数；-1 = 转发）──────────────────────────────────
inline int NormalizeUplo(cublasFillMode_t uplo) {
  if (uplo == CUBLAS_FILL_MODE_LOWER) return 0;
  if (uplo == CUBLAS_FILL_MODE_UPPER) return 1;
  return -1;  // FULL=2 / 非法 → 官方 rc=7 XERBLA（deg_* uplo2_full/uplo7）
}
inline int NormalizeUploChar(char uplo) {
  if (uplo == 'l' || uplo == 'L') return 0;
  if (uplo == 'u' || uplo == 'U') return 1;
  return -1;
}
inline int NormalizeTrans(cublasOperation_t trans) {
  if (trans == CUBLAS_OP_N) return 0;
  if (trans == CUBLAS_OP_T) return 1;
  return -1;  // C（复数共轭 / 实数按 T）/ 非法枚举 → 转发
}
inline int NormalizeTransChar(char trans) {
  if (trans == 'n' || trans == 'N') return 0;
  if (trans == 't' || trans == 'T') return 1;
  return -1;  // 'c'/'C'（共轭）/ 其余 → 转发
}
inline int NormalizeDiag(cublasDiagType_t diag) {
  if (diag == CUBLAS_DIAG_NON_UNIT) return 0;
  if (diag == CUBLAS_DIAG_UNIT) return 1;
  return -1;  // 非法 → 官方 rc=7（cuBLAS 无 'D'）
}
inline int NormalizeDiagChar(char diag) {
  if (diag == 'n' || diag == 'N') return 0;
  if (diag == 'u' || diag == 'U') return 1;
  return -1;  // 'd'/'D' → 官方 XERBLA no-op（v1_trmv diag=d/D 探针）
}

// ── 共用准入元素 ──────────────────────────────────────────────────────────────

// 指针模式必须 HOST（symv/gbmv；DEVICE → 转发，d3 政策）。getter 缺失 → stream
// 计数（沿 SA-0117/0118：环境/句柄基础设施问题归 stream）。
inline bool CheckMatvecPointerModeHost(cublasHandle_t handle) {
  using GetPointerModeFn = decltype(&::cublasGetPointerMode_v2);
  GetPointerModeFn get_pointer_mode =
      opencuda::forward::ResolveAs<GetPointerModeFn>("cublasGetPointerMode_v2", "cublas");
  if (get_pointer_mode == nullptr) {
    NoteMatvecStdReject(kRStream);
    return false;
  }
  cublasPointerMode_t pointer_mode = CUBLAS_POINTER_MODE_DEVICE;
  if (get_pointer_mode(handle, &pointer_mode) != CUBLAS_STATUS_SUCCESS) {
    NoteMatvecStdReject(kRStream);
    return false;
  }
  if (pointer_mode != CUBLAS_POINTER_MODE_HOST) {
    NoteMatvecStdReject(kRDeviceMode);
    return false;
  }
  return true;
}

// 维度上限：每参数 ≤ INT32_MAX 且 A 跨度 ≤ INT32_MAX（内核参数 int32；跨度检查
// 让「每参数都合法但乘积超 int32」的组合也转发 —— 内核 int 索引 UB 防线）。
constexpr int64_t kMaxDimension = 2147483647LL;

// 本地启动收尾（单批 / trmv 两阶段共用）：
//   kGemmNoContext → false（一批都没启动 → 上层转发放行，不计原因）；
//   0 / 其他       → true（计数 local；成功 SUCCESS / 失败映射、绝不转发）。
bool FinishMatvecLocal(int lrc, int family, int type_fam, const char* symbol,
                       cublasStatus_t* status) {
  if (lrc == opencuda::kernels::kGemmNoContext) {
    return false;
  }
  NoteMatvecStdLocal(family, type_fam);
  opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
  if (lrc == 0) {
    *status = CUBLAS_STATUS_SUCCESS;
    return true;
  }
  NoteMatvecStdReject(kRDriverLaunch);
  *status = MapDriverErrorToCublasStatus(lrc);
  return true;
}

// ── symv 本地核心（base / _v2 / _v2_64 共用）──────────────────────────────────
// is_v2=false（v1）：跳过 ①⑫⑬（无 handle/指针模式；默认流；alpha/beta 栈地址）。
bool TryLocalSymv(cublasHandle_t handle, bool is_v2, int uplo, int64_t n, const void* alpha,
                  const void* A, int64_t lda, const void* x, int64_t incx, const void* beta,
                  void* y, int64_t incy, MatvecStdType type, int type_fam, const char* symbol,
                  cublasStatus_t* status) {
  // ① handle 非空（仅 v2；官方 NULL handle rc=1 不崩 → 交给官方）。
  if (is_v2 && handle == nullptr) {
    NoteMatvecStdReject(kRNullHandle);
    return false;
  }
  // ② 指针非空（官方 NULL 数据指针 rc=0 no-op → 交给官方）。
  if (alpha == nullptr || beta == nullptr || A == nullptr || x == nullptr || y == nullptr) {
    NoteMatvecStdReject(kRNullPointer);
    return false;
  }
  // ③ uplo ∈ {L, U}（FULL/非法 → 官方 rc=7 XERBLA）。
  if (uplo < 0) {
    NoteMatvecStdReject(kRUploInvalid);
    return false;
  }
  // ⑥ 维度为正（n=0 官方 rc=0 no-op → 转发）。
  if (n <= 0) {
    NoteMatvecStdReject(kRShapeNonPositive);
    return false;
  }
  // ⑦ incx/incy == 1（官方 rc=0 且 no-op —— 与 gemv 的任意步长不同；内核不表达步长）。
  if (incx != 1 || incy != 1) {
    NoteMatvecStdReject(kRIncNotOne);
    return false;
  }
  // ⑨ lda ≥ n（官方 rc=7）。
  if (lda < n) {
    NoteMatvecStdReject(kRLeadingDim);
    return false;
  }
  // ⑩ 维度上限 + A 跨度 (n-1)*lda + n ≤ INT32_MAX。
  if (n > kMaxDimension || lda > kMaxDimension) {
    NoteMatvecStdReject(kRDimTooLarge);
    return false;
  }
  if ((n - 1) * lda + n > kMaxDimension) {
    NoteMatvecStdReject(kRDimTooLarge);
    return false;
  }
  // ⑪ x != y（in-place → 转发；官方正确支持但本地内核有跨 block 竞态）。
  if (x == y) {
    NoteMatvecStdReject(kRInplace);
    return false;
  }
  // ⑫⑬ 指针模式 HOST + stream（仅 v2；v1 = 默认流）。
  CUstream stream = nullptr;
  if (is_v2) {
    if (!CheckMatvecPointerModeHost(handle)) {
      return false;
    }
    if (!ResolveStream(handle, &stream)) {
      NoteMatvecStdReject(kRStream);
      return false;
    }
  }

  MatvecSymvProblem p;
  p.a = A;
  p.x = x;
  p.y = y;
  p.n = static_cast<int>(n);
  p.lda = static_cast<int>(lda);
  p.uplo = uplo;
  p.alpha = alpha;
  p.beta = beta;
  p.stream = stream;
  const int lrc = opencuda::kernels::LaunchMatvecSymv(type, p);
  return FinishMatvecLocal(lrc, opencuda::cublas::kMatvecStdFamSymv, type_fam, symbol, status);
}

// ── trmv 本地核心（base / _v2 / _v2_64 共用）—— 无 alpha/beta；in-place 固有 ──
bool TryLocalTrmv(cublasHandle_t handle, bool is_v2, int uplo, int trans, int diag, int64_t n,
                  const void* A, int64_t lda, void* x, int64_t incx, MatvecStdType type,
                  int type_fam, const char* symbol, cublasStatus_t* status) {
  // ① handle 非空（仅 v2）。
  if (is_v2 && handle == nullptr) {
    NoteMatvecStdReject(kRNullHandle);
    return false;
  }
  // ② 指针非空（无 alpha/beta —— 签名就没有）。
  if (A == nullptr || x == nullptr) {
    NoteMatvecStdReject(kRNullPointer);
    return false;
  }
  // ③ uplo ∈ {L, U}。
  if (uplo < 0) {
    NoteMatvecStdReject(kRUploInvalid);
    return false;
  }
  // ④ trans ∈ {N, T}（C=共轭转置内核不表达 → 转发；实数 C 沿先例转发）。
  if (trans < 0) {
    NoteMatvecStdReject(kRTransUnsupported);
    return false;
  }
  // ⑤ diag ∈ {NON_UNIT, UNIT}（cuBLAS 无 'D'）。
  if (diag < 0) {
    NoteMatvecStdReject(kRDiagInvalid);
    return false;
  }
  // ⑥ 维度为正。
  if (n <= 0) {
    NoteMatvecStdReject(kRShapeNonPositive);
    return false;
  }
  // ⑦ incx == 1。
  if (incx != 1) {
    NoteMatvecStdReject(kRIncNotOne);
    return false;
  }
  // ⑨ lda ≥ n。
  if (lda < n) {
    NoteMatvecStdReject(kRLeadingDim);
    return false;
  }
  // ⑩ 维度上限 + A 跨度 + **scratch 容量**（n ≤ 262144；in-place 两阶段内核的
  //    模块内固定缓冲装不下 → 转发 —— 官方自己面对）。
  if (n > kMaxDimension || lda > kMaxDimension) {
    NoteMatvecStdReject(kRDimTooLarge);
    return false;
  }
  if ((n - 1) * lda + n > kMaxDimension) {
    NoteMatvecStdReject(kRDimTooLarge);
    return false;
  }
  if (n > opencuda::kernels::kMatvecTrmvScratchElems) {
    NoteMatvecStdReject(kRDimTooLarge);
    return false;
  }
  // ⑫⑬ stream（仅 v2）。⚠ **无指针模式检查**（无标量 → 指针模式无关；DEVICE
  //    模式也本地）；**无 in-place 检查**（固有模式，scratch 两阶段支持）。
  CUstream stream = nullptr;
  if (is_v2) {
    if (!ResolveStream(handle, &stream)) {
      NoteMatvecStdReject(kRStream);
      return false;
    }
  }

  MatvecTrmvProblem p;
  p.a = A;
  p.x = x;  // 既读既写（内核：copy x→scratch + compute 读 scratch 写 x）
  p.n = static_cast<int>(n);
  p.lda = static_cast<int>(lda);
  p.uplo = uplo;
  p.trans = trans;
  p.diag = diag;
  p.stream = stream;
  const int lrc = opencuda::kernels::LaunchMatvecTrmv(type, p);
  return FinishMatvecLocal(lrc, opencuda::cublas::kMatvecStdFamTrmv, type_fam, symbol, status);
}

// ── gbmv 本地核心（base / _v2 / _v2_64 共用）──────────────────────────────────
bool TryLocalGbmv(cublasHandle_t handle, bool is_v2, int trans, int64_t m, int64_t n, int64_t kl,
                  int64_t ku, const void* alpha, const void* A, int64_t lda, const void* x,
                  int64_t incx, const void* beta, void* y, int64_t incy, MatvecStdType type,
                  int type_fam, const char* symbol, cublasStatus_t* status) {
  // ① handle 非空（仅 v2）。
  if (is_v2 && handle == nullptr) {
    NoteMatvecStdReject(kRNullHandle);
    return false;
  }
  // ② 指针非空。
  if (alpha == nullptr || beta == nullptr || A == nullptr || x == nullptr || y == nullptr) {
    NoteMatvecStdReject(kRNullPointer);
    return false;
  }
  // ④ trans ∈ {N, T}（symv 无 trans；gbmv 有）。
  if (trans < 0) {
    NoteMatvecStdReject(kRTransUnsupported);
    return false;
  }
  // ⑥ 维度为正（m=0/n=0 官方 rc=0 no-op）。
  if (m <= 0 || n <= 0) {
    NoteMatvecStdReject(kRShapeNonPositive);
    return false;
  }
  // ⑦ incx/incy == 1。
  if (incx != 1 || incy != 1) {
    NoteMatvecStdReject(kRIncNotOne);
    return false;
  }
  // ⑧ band 合法（kl/ku ≥ 0；官方 rc=7）。
  if (kl < 0 || ku < 0) {
    NoteMatvecStdReject(kRBandInvalid);
    return false;
  }
  // ⑨ lda ≥ kl+ku+1（官方 rc=7 —— cuBLAS 文档错误表）。
  if (lda < kl + ku + 1) {
    NoteMatvecStdReject(kRLeadingDim);
    return false;
  }
  // ⑩ 维度上限 + A 跨度 (n-1)*lda + kl + ku + 1 ≤ INT32_MAX。
  if (m > kMaxDimension || n > kMaxDimension || kl > kMaxDimension || ku > kMaxDimension ||
      lda > kMaxDimension) {
    NoteMatvecStdReject(kRDimTooLarge);
    return false;
  }
  if ((n - 1) * lda + kl + ku + 1 > kMaxDimension) {
    NoteMatvecStdReject(kRDimTooLarge);
    return false;
  }
  // ⑪ x != y（in-place → 转发；同 symv）。
  if (x == y) {
    NoteMatvecStdReject(kRInplace);
    return false;
  }
  // ⑫⑬ 指针模式 HOST + stream（仅 v2）。
  CUstream stream = nullptr;
  if (is_v2) {
    if (!CheckMatvecPointerModeHost(handle)) {
      return false;
    }
    if (!ResolveStream(handle, &stream)) {
      NoteMatvecStdReject(kRStream);
      return false;
    }
  }

  MatvecGbmvProblem p;
  p.a = A;
  p.x = x;  // trans=N 长 n；trans=T 长 m（cuBLAS 文档 + 脉冲探针）
  p.y = y;  // trans=N 长 m；trans=T 长 n
  p.m = static_cast<int>(m);
  p.n = static_cast<int>(n);
  p.kl = static_cast<int>(kl);
  p.ku = static_cast<int>(ku);
  p.lda = static_cast<int>(lda);
  p.trans = trans;
  p.alpha = alpha;
  p.beta = beta;
  p.stream = stream;
  const int lrc = opencuda::kernels::LaunchMatvecGbmv(type, p);
  return FinishMatvecLocal(lrc, opencuda::cublas::kMatvecStdFamGbmv, type_fam, symbol, status);
}

// ── v1 本地核心（char 已归一化、alpha/beta 传值已解出、无 handle、默认流）──────
// 返回 true → 本地路径完结（v1 无返回值；成功或启动失败都不再转发）；
// false → 转发官方 v1（官方自己面对；官方 v1 毒化共享堆 → 单测不调官方 v1）。
bool TryLocalSymvV1(int uplo, int n, const void* alpha, const void* A, int lda, const void* x,
                    int incx, const void* beta, void* y, int incy, MatvecStdType type,
                    int type_fam, const char* symbol) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  return TryLocalSymv(nullptr, false, uplo, n, alpha, A, lda, x, incx, beta, y, incy, type,
                      type_fam, symbol, &status);
}
bool TryLocalTrmvV1(int uplo, int trans, int diag, int n, const void* A, int lda, void* x,
                    int incx, MatvecStdType type, int type_fam, const char* symbol) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  return TryLocalTrmv(nullptr, false, uplo, trans, diag, n, A, lda, x, incx, type, type_fam,
                      symbol, &status);
}
bool TryLocalGbmvV1(int trans, int m, int n, int kl, int ku, const void* alpha, const void* A,
                    int lda, const void* x, int incx, const void* beta, void* y, int incy,
                    MatvecStdType type, int type_fam, const char* symbol) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  return TryLocalGbmv(nullptr, false, trans, m, n, kl, ku, alpha, A, lda, x, incx, beta, y, incy,
                      type, type_fam, symbol, &status);
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// symv _v2（4 个）—— 强定义写在一行（gen_forwarders 自动剔除弱桩）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSsymv_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, const float* alpha, const float* A, int lda, const float* x, int incx, const float* beta, float* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSymv(handle, true, NormalizeUplo(uplo), n, alpha, A, lda, x, incx, beta, y, incy,
                   MatvecStdType::kF32, opencuda::cublas::kMatvecStdTS, "cublasSsymv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SsymvV2Fn>("cublas", "cublasSsymv_v2", handle, uplo, n, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" cublasStatus_t cublasDsymv_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, const double* alpha, const double* A, int lda, const double* x, int incx, const double* beta, double* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSymv(handle, true, NormalizeUplo(uplo), n, alpha, A, lda, x, incx, beta, y, incy,
                   MatvecStdType::kF64, opencuda::cublas::kMatvecStdTD, "cublasDsymv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DsymvV2Fn>("cublas", "cublasDsymv_v2", handle, uplo, n, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" cublasStatus_t cublasCsymv_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, const cuComplex* alpha, const cuComplex* A, int lda, const cuComplex* x, int incx, const cuComplex* beta, cuComplex* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSymv(handle, true, NormalizeUplo(uplo), n, alpha, A, lda, x, incx, beta, y, incy,
                   MatvecStdType::kC32, opencuda::cublas::kMatvecStdTC, "cublasCsymv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CsymvV2Fn>("cublas", "cublasCsymv_v2", handle, uplo, n, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" cublasStatus_t cublasZsymv_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int lda, const cuDoubleComplex* x, int incx, const cuDoubleComplex* beta, cuDoubleComplex* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSymv(handle, true, NormalizeUplo(uplo), n, alpha, A, lda, x, incx, beta, y, incy,
                   MatvecStdType::kZ64, opencuda::cublas::kMatvecStdTZ, "cublasZsymv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZsymvV2Fn>("cublas", "cublasZsymv_v2", handle, uplo, n, alpha, A, lda, x, incx, beta, y, incy);
}

// ════════════════════════════════════════════════════════════════════════════
// symv _v2_64（4 个；int64 维度 → ⑩ 范围检查）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSsymv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, const float* alpha, const float* A, int64_t lda, const float* x, int64_t incx, const float* beta, float* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSymv(handle, true, NormalizeUplo(uplo), n, alpha, A, lda, x, incx, beta, y, incy,
                   MatvecStdType::kF32, opencuda::cublas::kMatvecStdTS, "cublasSsymv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Ssymv64Fn>("cublas", "cublasSsymv_v2_64", handle, uplo, n, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" cublasStatus_t cublasDsymv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, const double* alpha, const double* A, int64_t lda, const double* x, int64_t incx, const double* beta, double* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSymv(handle, true, NormalizeUplo(uplo), n, alpha, A, lda, x, incx, beta, y, incy,
                   MatvecStdType::kF64, opencuda::cublas::kMatvecStdTD, "cublasDsymv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Dsymv64Fn>("cublas", "cublasDsymv_v2_64", handle, uplo, n, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" cublasStatus_t cublasCsymv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, const cuComplex* alpha, const cuComplex* A, int64_t lda, const cuComplex* x, int64_t incx, const cuComplex* beta, cuComplex* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSymv(handle, true, NormalizeUplo(uplo), n, alpha, A, lda, x, incx, beta, y, incy,
                   MatvecStdType::kC32, opencuda::cublas::kMatvecStdTC, "cublasCsymv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Csymv64Fn>("cublas", "cublasCsymv_v2_64", handle, uplo, n, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" cublasStatus_t cublasZsymv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int64_t lda, const cuDoubleComplex* x, int64_t incx, const cuDoubleComplex* beta, cuDoubleComplex* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSymv(handle, true, NormalizeUplo(uplo), n, alpha, A, lda, x, incx, beta, y, incy,
                   MatvecStdType::kZ64, opencuda::cublas::kMatvecStdTZ, "cublasZsymv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zsymv64Fn>("cublas", "cublasZsymv_v2_64", handle, uplo, n, alpha, A, lda, x, incx, beta, y, incy);
}

// ════════════════════════════════════════════════════════════════════════════
// trmv _v2（4 个）—— 无 alpha/beta；in-place 固有（x 既读既写）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasStrmv_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int n, const float* A, int lda, float* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrmv(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                   A, lda, x, incx, MatvecStdType::kF32, opencuda::cublas::kMatvecStdTS,
                   "cublasStrmv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<StrmvV2Fn>("cublas", "cublasStrmv_v2", handle, uplo, trans, diag, n, A, lda, x, incx);
}

extern "C" cublasStatus_t cublasDtrmv_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int n, const double* A, int lda, double* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrmv(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                   A, lda, x, incx, MatvecStdType::kF64, opencuda::cublas::kMatvecStdTD,
                   "cublasDtrmv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DtrmvV2Fn>("cublas", "cublasDtrmv_v2", handle, uplo, trans, diag, n, A, lda, x, incx);
}

extern "C" cublasStatus_t cublasCtrmv_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int n, const cuComplex* A, int lda, cuComplex* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrmv(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                   A, lda, x, incx, MatvecStdType::kC32, opencuda::cublas::kMatvecStdTC,
                   "cublasCtrmv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CtrmvV2Fn>("cublas", "cublasCtrmv_v2", handle, uplo, trans, diag, n, A, lda, x, incx);
}

extern "C" cublasStatus_t cublasZtrmv_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int n, const cuDoubleComplex* A, int lda, cuDoubleComplex* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrmv(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                   A, lda, x, incx, MatvecStdType::kZ64, opencuda::cublas::kMatvecStdTZ,
                   "cublasZtrmv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZtrmvV2Fn>("cublas", "cublasZtrmv_v2", handle, uplo, trans, diag, n, A, lda, x, incx);
}

// ════════════════════════════════════════════════════════════════════════════
// trmv _v2_64（4 个）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasStrmv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t n, const float* A, int64_t lda, float* x, int64_t incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrmv(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                   A, lda, x, incx, MatvecStdType::kF32, opencuda::cublas::kMatvecStdTS,
                   "cublasStrmv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Strmv64Fn>("cublas", "cublasStrmv_v2_64", handle, uplo, trans, diag, n, A, lda, x, incx);
}

extern "C" cublasStatus_t cublasDtrmv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t n, const double* A, int64_t lda, double* x, int64_t incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrmv(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                   A, lda, x, incx, MatvecStdType::kF64, opencuda::cublas::kMatvecStdTD,
                   "cublasDtrmv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Dtrmv64Fn>("cublas", "cublasDtrmv_v2_64", handle, uplo, trans, diag, n, A, lda, x, incx);
}

extern "C" cublasStatus_t cublasCtrmv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t n, const cuComplex* A, int64_t lda, cuComplex* x, int64_t incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrmv(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                   A, lda, x, incx, MatvecStdType::kC32, opencuda::cublas::kMatvecStdTC,
                   "cublasCtrmv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Ctrmv64Fn>("cublas", "cublasCtrmv_v2_64", handle, uplo, trans, diag, n, A, lda, x, incx);
}

extern "C" cublasStatus_t cublasZtrmv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t n, const cuDoubleComplex* A, int64_t lda, cuDoubleComplex* x, int64_t incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrmv(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                   A, lda, x, incx, MatvecStdType::kZ64, opencuda::cublas::kMatvecStdTZ,
                   "cublasZtrmv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Ztrmv64Fn>("cublas", "cublasZtrmv_v2_64", handle, uplo, trans, diag, n, A, lda, x, incx);
}

// ════════════════════════════════════════════════════════════════════════════
// gbmv _v2（4 个）—— A 恒 m×n 带状；trans=T 时 x 长 m、y 长 n。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSgbmv_v2(cublasHandle_t handle, cublasOperation_t trans, int m, int n, int kl, int ku, const float* alpha, const float* A, int lda, const float* x, int incx, const float* beta, float* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGbmv(handle, true, NormalizeTrans(trans), m, n, kl, ku, alpha, A, lda, x, incx, beta, y, incy,
                   MatvecStdType::kF32, opencuda::cublas::kMatvecStdTS, "cublasSgbmv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SgbmvV2Fn>("cublas", "cublasSgbmv_v2", handle, trans, m, n, kl, ku, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" cublasStatus_t cublasDgbmv_v2(cublasHandle_t handle, cublasOperation_t trans, int m, int n, int kl, int ku, const double* alpha, const double* A, int lda, const double* x, int incx, const double* beta, double* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGbmv(handle, true, NormalizeTrans(trans), m, n, kl, ku, alpha, A, lda, x, incx, beta, y, incy,
                   MatvecStdType::kF64, opencuda::cublas::kMatvecStdTD, "cublasDgbmv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DgbmvV2Fn>("cublas", "cublasDgbmv_v2", handle, trans, m, n, kl, ku, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" cublasStatus_t cublasCgbmv_v2(cublasHandle_t handle, cublasOperation_t trans, int m, int n, int kl, int ku, const cuComplex* alpha, const cuComplex* A, int lda, const cuComplex* x, int incx, const cuComplex* beta, cuComplex* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGbmv(handle, true, NormalizeTrans(trans), m, n, kl, ku, alpha, A, lda, x, incx, beta, y, incy,
                   MatvecStdType::kC32, opencuda::cublas::kMatvecStdTC, "cublasCgbmv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CgbmvV2Fn>("cublas", "cublasCgbmv_v2", handle, trans, m, n, kl, ku, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" cublasStatus_t cublasZgbmv_v2(cublasHandle_t handle, cublasOperation_t trans, int m, int n, int kl, int ku, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int lda, const cuDoubleComplex* x, int incx, const cuDoubleComplex* beta, cuDoubleComplex* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGbmv(handle, true, NormalizeTrans(trans), m, n, kl, ku, alpha, A, lda, x, incx, beta, y, incy,
                   MatvecStdType::kZ64, opencuda::cublas::kMatvecStdTZ, "cublasZgbmv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZgbmvV2Fn>("cublas", "cublasZgbmv_v2", handle, trans, m, n, kl, ku, alpha, A, lda, x, incx, beta, y, incy);
}

// ════════════════════════════════════════════════════════════════════════════
// gbmv _v2_64（4 个）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSgbmv_v2_64(cublasHandle_t handle, cublasOperation_t trans, int64_t m, int64_t n, int64_t kl, int64_t ku, const float* alpha, const float* A, int64_t lda, const float* x, int64_t incx, const float* beta, float* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGbmv(handle, true, NormalizeTrans(trans), m, n, kl, ku, alpha, A, lda, x, incx, beta, y, incy,
                   MatvecStdType::kF32, opencuda::cublas::kMatvecStdTS, "cublasSgbmv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Sgbmv64Fn>("cublas", "cublasSgbmv_v2_64", handle, trans, m, n, kl, ku, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" cublasStatus_t cublasDgbmv_v2_64(cublasHandle_t handle, cublasOperation_t trans, int64_t m, int64_t n, int64_t kl, int64_t ku, const double* alpha, const double* A, int64_t lda, const double* x, int64_t incx, const double* beta, double* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGbmv(handle, true, NormalizeTrans(trans), m, n, kl, ku, alpha, A, lda, x, incx, beta, y, incy,
                   MatvecStdType::kF64, opencuda::cublas::kMatvecStdTD, "cublasDgbmv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Dgbmv64Fn>("cublas", "cublasDgbmv_v2_64", handle, trans, m, n, kl, ku, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" cublasStatus_t cublasCgbmv_v2_64(cublasHandle_t handle, cublasOperation_t trans, int64_t m, int64_t n, int64_t kl, int64_t ku, const cuComplex* alpha, const cuComplex* A, int64_t lda, const cuComplex* x, int64_t incx, const cuComplex* beta, cuComplex* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGbmv(handle, true, NormalizeTrans(trans), m, n, kl, ku, alpha, A, lda, x, incx, beta, y, incy,
                   MatvecStdType::kC32, opencuda::cublas::kMatvecStdTC, "cublasCgbmv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Cgbmv64Fn>("cublas", "cublasCgbmv_v2_64", handle, trans, m, n, kl, ku, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" cublasStatus_t cublasZgbmv_v2_64(cublasHandle_t handle, cublasOperation_t trans, int64_t m, int64_t n, int64_t kl, int64_t ku, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int64_t lda, const cuDoubleComplex* x, int64_t incx, const cuDoubleComplex* beta, cuDoubleComplex* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGbmv(handle, true, NormalizeTrans(trans), m, n, kl, ku, alpha, A, lda, x, incx, beta, y, incy,
                   MatvecStdType::kZ64, opencuda::cublas::kMatvecStdTZ, "cublasZgbmv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zgbmv64Fn>("cublas", "cublasZgbmv_v2_64", handle, trans, m, n, kl, ku, alpha, A, lda, x, incx, beta, y, incy);
}

// ════════════════════════════════════════════════════════════════════════════
// v1 legacy（10 个）—— 无 handle、char 参数、alpha/beta 传值、默认流、void 返回。
// 准入失败 → 转发官方 v1（官方自己面对；官方 v1 毒化共享堆 → 单测不调官方 v1）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" void cublasSsymv(char uplo, int n, float alpha, const float* A, int lda, const float* x, int incx, float beta, float* y, int incy) {
  if (TryLocalSymvV1(NormalizeUploChar(uplo), n, &alpha, A, lda, x, incx, &beta, y, incy,
                     MatvecStdType::kF32, opencuda::cublas::kMatvecStdTS, "cublasSsymv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<SsymvV1Fn>("cublas", "cublasSsymv", uplo, n, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" void cublasDsymv(char uplo, int n, double alpha, const double* A, int lda, const double* x, int incx, double beta, double* y, int incy) {
  if (TryLocalSymvV1(NormalizeUploChar(uplo), n, &alpha, A, lda, x, incx, &beta, y, incy,
                     MatvecStdType::kF64, opencuda::cublas::kMatvecStdTD, "cublasDsymv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<DsymvV1Fn>("cublas", "cublasDsymv", uplo, n, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" void cublasStrmv(char uplo, char trans, char diag, int n, const float* A, int lda, float* x, int incx) {
  if (TryLocalTrmvV1(NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), n,
                     A, lda, x, incx, MatvecStdType::kF32, opencuda::cublas::kMatvecStdTS,
                     "cublasStrmv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<StrmvV1Fn>("cublas", "cublasStrmv", uplo, trans, diag, n, A, lda, x, incx);
}

extern "C" void cublasDtrmv(char uplo, char trans, char diag, int n, const double* A, int lda, double* x, int incx) {
  if (TryLocalTrmvV1(NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), n,
                     A, lda, x, incx, MatvecStdType::kF64, opencuda::cublas::kMatvecStdTD,
                     "cublasDtrmv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<DtrmvV1Fn>("cublas", "cublasDtrmv", uplo, trans, diag, n, A, lda, x, incx);
}

extern "C" void cublasCtrmv(char uplo, char trans, char diag, int n, const cuComplex* A, int lda, cuComplex* x, int incx) {
  if (TryLocalTrmvV1(NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), n,
                     A, lda, x, incx, MatvecStdType::kC32, opencuda::cublas::kMatvecStdTC,
                     "cublasCtrmv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<CtrmvV1Fn>("cublas", "cublasCtrmv", uplo, trans, diag, n, A, lda, x, incx);
}

extern "C" void cublasZtrmv(char uplo, char trans, char diag, int n, const cuDoubleComplex* A, int lda, cuDoubleComplex* x, int incx) {
  if (TryLocalTrmvV1(NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), n,
                     A, lda, x, incx, MatvecStdType::kZ64, opencuda::cublas::kMatvecStdTZ,
                     "cublasZtrmv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ZtrmvV1Fn>("cublas", "cublasZtrmv", uplo, trans, diag, n, A, lda, x, incx);
}

extern "C" void cublasSgbmv(char trans, int m, int n, int kl, int ku, float alpha, const float* A, int lda, const float* x, int incx, float beta, float* y, int incy) {
  if (TryLocalGbmvV1(NormalizeTransChar(trans), m, n, kl, ku, &alpha, A, lda, x, incx, &beta, y,
                     incy, MatvecStdType::kF32, opencuda::cublas::kMatvecStdTS, "cublasSgbmv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<SgbmvV1Fn>("cublas", "cublasSgbmv", trans, m, n, kl, ku, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" void cublasDgbmv(char trans, int m, int n, int kl, int ku, double alpha, const double* A, int lda, const double* x, int incx, double beta, double* y, int incy) {
  if (TryLocalGbmvV1(NormalizeTransChar(trans), m, n, kl, ku, &alpha, A, lda, x, incx, &beta, y,
                     incy, MatvecStdType::kF64, opencuda::cublas::kMatvecStdTD, "cublasDgbmv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<DgbmvV1Fn>("cublas", "cublasDgbmv", trans, m, n, kl, ku, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" void cublasCgbmv(char trans, int m, int n, int kl, int ku, cuComplex alpha, const cuComplex* A, int lda, const cuComplex* x, int incx, cuComplex beta, cuComplex* y, int incy) {
  if (TryLocalGbmvV1(NormalizeTransChar(trans), m, n, kl, ku, &alpha, A, lda, x, incx, &beta, y,
                     incy, MatvecStdType::kC32, opencuda::cublas::kMatvecStdTC, "cublasCgbmv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<CgbmvV1Fn>("cublas", "cublasCgbmv", trans, m, n, kl, ku, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" void cublasZgbmv(char trans, int m, int n, int kl, int ku, cuDoubleComplex alpha, const cuDoubleComplex* A, int lda, const cuDoubleComplex* x, int incx, cuDoubleComplex beta, cuDoubleComplex* y, int incy) {
  if (TryLocalGbmvV1(NormalizeTransChar(trans), m, n, kl, ku, &alpha, A, lda, x, incx, &beta, y,
                     incy, MatvecStdType::kZ64, opencuda::cublas::kMatvecStdTZ, "cublasZgbmv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ZgbmvV1Fn>("cublas", "cublasZgbmv", trans, m, n, kl, ku, alpha, A, lda, x, incx, beta, y, incy);
}

// ── 对外观测钩子（opencuda_cublas_matvecstd_* → 被 cublas 产物 hook_patterns
//    导出；零行为变化）──────────────────────────────────────────────────────────

// matvec 标准格式族本地路径累计次数（三族之和）。
extern "C" unsigned long long opencuda_cublas_matvecstd_local_count(void) {
  opencuda::cublas::MatvecStdStats& stats = opencuda::cublas::MatvecStdStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local;
}
// symv 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_matvecstd_symv_local_count(void) {
  opencuda::cublas::MatvecStdStats& stats = opencuda::cublas::MatvecStdStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.symv_local;
}
// trmv 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_matvecstd_trmv_local_count(void) {
  opencuda::cublas::MatvecStdStats& stats = opencuda::cublas::MatvecStdStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.trmv_local;
}
// gbmv 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_matvecstd_gbmv_local_count(void) {
  opencuda::cublas::MatvecStdStats& stats = opencuda::cublas::MatvecStdStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.gbmv_local;
}
// S 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_matvecstd_s_local_count(void) {
  opencuda::cublas::MatvecStdStats& stats = opencuda::cublas::MatvecStdStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.s_local;
}
// D 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_matvecstd_d_local_count(void) {
  opencuda::cublas::MatvecStdStats& stats = opencuda::cublas::MatvecStdStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.d_local;
}
// C 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_matvecstd_c_local_count(void) {
  opencuda::cublas::MatvecStdStats& stats = opencuda::cublas::MatvecStdStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.c_local;
}
// Z 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_matvecstd_z_local_count(void) {
  opencuda::cublas::MatvecStdStats& stats = opencuda::cublas::MatvecStdStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.z_local;
}
// 某个准入拒绝原因的累计次数。reason 越界返回 0。
extern "C" unsigned long long opencuda_cublas_matvecstd_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kMatvecStdRejectReasonCount) {
    return 0;
  }
  opencuda::cublas::MatvecStdStats& stats = opencuda::cublas::MatvecStdStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}
// 一行摘要（「name=count;...;local=N」）。返回内部缓冲指针（调用方不得保存/跨线程）。
extern "C" const char* opencuda_cublas_matvecstd_reject_summary(void) {
  opencuda::cublas::MatvecStdStats& stats = opencuda::cublas::MatvecStdStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}
// 清空全部准入计数与摘要（单测/差分每个用例开始前调用）。
extern "C" void opencuda_cublas_matvecstd_admit_reset_stats(void) {
  opencuda::cublas::MatvecStdStats& stats = opencuda::cublas::MatvecStdStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kMatvecStdRejectReasonCount; ++reason) {
    stats.reject[static_cast<size_t>(reason)] = 0;
  }
  stats.local = 0;
  stats.symv_local = 0;
  stats.trmv_local = 0;
  stats.gbmv_local = 0;
  stats.s_local = 0;
  stats.d_local = 0;
  stats.c_local = 0;
  stats.z_local = 0;
  stats.summary.clear();
}