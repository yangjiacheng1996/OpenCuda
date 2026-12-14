// OpenCuda · cuBLAS · **trmm 三角矩阵乘族**（(S|D|C|Z)trmm{,_v2,_v2_64} —— 12 个强定义）
//
// 任务：T-cublas-v1-l3-trmm · SA-0130（阶段 3 批 6：trmm 12 符号 W→T）
//
// ── 本文件负责的符号（full_surface W 行实核 12 个 + nm 官方实核）──────────────────
//
//   (S|D|C|Z)trmm（v1 base，4）+ (S|D|C|Z)trmm_v2（4）+ (S|D|C|Z)trmm_v2_64（4）。
//   **cublasXt{S,D,C,Z}trmm 4 个不在本批** —— SA-0103 §3.4-a 范围尾政策（多 GPU
//   编排超出单卡目标平台；trsm/symm-hemm/syrk 批先例）；维持现状 = 政策执行。
//   **无 Batched 变体、无 _64 裸形态**（清单实核 + nm 官方实核：官方只导出
//   base/_v2/_v2_64 ×4 型 + Xt ×4；cublas_v2.h 的 trmm_64 宏 → _v2_64 非独立符号）。
//   签名（cublas_api.h L4322-4443 / cublas.h L838-883 实核）：
//     v2/_v2_64：(handle, side, uplo, trans, diag, m, n, alpha*, A, lda, **const B**,
//                ldb, **C**, ldc) —— B 只读、C 独立输出、**无 beta**；
//     v1 base：(side, uplo, transa, diag, m, n, alpha 传值, A, lda, **B in/out**, ldb)
//                —— **无 C**（原地）、void 返回、无 handle、默认流。
//   side=L：op(A) m×m、B m×n、C m×n、lda≥m；side=R：op(A) n×n、lda≥n；ldb/ldc≥m。
//   全部 observed=0 → 无框架调用（full_surface 实核）。
//
// ── 语义与实现方式（全部 SA-0130 探针钉死，2026-12-14，~/sa0130/probe/ + out/）──
//
//   **本地路径 = 新内核 trmm_kernel.cu**（4 入口；一向量（列/行）一线程 grid-stride；
//   **扫描方向按 (side,uplo,trans) 判定 = v1 原地安全的根基**；固定序 → 跨运行逐位自洽）。
//
//   **三角读取 = zero-outside（tri 哨兵探针 48/48 钉死）**：uplo 选被引用三角
//   （L：存储 r≥c；U：r≤c）；**三角外不读存储按 0 参与** —— **≠ symm/hemm 镜像补齐**
//   （= trsm「三角内才有项」）。zero-outside ⟹ 存在扫描方向使原地写安全（内核文件头
//   推导 + 单测全 12 (side,uplo,trans) 组合验证）。
//
//   **op(A)(i,j)**：N→A(i,j) / T→A(j,i) / **C→conj(A(j,i))（共轭转置 A^H ——
//   sem/tri 探针 zero+conj 命中钉死；⚠ 与 syrk 族 trans=C ≡ T 无共轭不同 ——
//   逐族独立探针）**。实数 C≡T（共轭=恒等）。
//
//   **diag=UNIT → 对角 = 1 不读存储**（unit 探针 32/32：leak 对角=7 + nan 对角均
//   命中 refIgnore，NaN 不传播）。NON_UNIT → 读存储（trans=C 共轭）。
//
//   **alpha = 纯自然 IEEE 无特例**（alpha 探针钉死）：α==0 → C=0·sum=0（写零是计算
//   结果 —— C 只写不读（无 β），a0_cnan C=NaN → 全零；a0_bnan B=NaN → 0·NaN=NaN
//   传播）；α=NaN → 全 NaN；α=±inf → S/D 全 inf / C/Z 全 NaN（复数自然）。
//   **≠ symm/hemm 的 α0∧β0 写零短路**（trmm 无 β）。**DEVICE 指针模式 → 转发 =
//   hybrid 正常面（非 EP）**（ptrmode 探针官方 DEVICE 模式与 HOST 逐位一致 ——
//   转发语义安全；沿 trsm/symmhemm 先例）。v1 alpha **传值** → 指针模式无关。
//
//   **lda/ldb/ldc**：side=L lda≥m / side=R lda≥n / ldb≥m / ldc≥m（违规官方 rc=7
//   XERBLA「param 9/11/13」—— deg 探针）；padding 不读不写（pad 探针 4/4）。
//
//   **m/n=0 → 官方 rc=0 no-op；m/n<0 → rc=7**（param 5/6）→ 转发。
//
//   **失败模式（deg 探针逐参数 × 逐类型钉死 —— dtype 分叉是官方真实行为）**：
//     NULL handle → rc=1 不崩（全类型）；NULL C → rc=7 同步拒（全类型）；
//     NULL alpha → **S/C rc=7 同步 / D/Z 段错误**（core dump —— 毒化！）；
//     NULL A/B → **S/C rc=7 同步 / D/Z rc=0 + 异步 fault 700**（毒化！）。
//     准入 null_pointer → 转发（忠实官方；**D/Z NULL 与 nullalpha 不进共享套件** ——
//     段错误/异步 fault 污染上下文；由代码评审 + 隔离探针 deg_* 覆盖）。
//
//   **混叠**：官方 C==B / C==A / v1 B==A **全部正确计算**（alias 探针 cb 3 尺寸 /
//   ca 双 side / v1ba 全类型容差内 —— **≠ trsm A==B 静默损坏先例**）。但本内核扫描
//   方向只对「B/C 同布局原地」（v1 固有）安全；**A 与 C/B 同缓冲跨线程行依赖不可
//   表达** → **混叠转发**（C==A / C==B / v1 B==A 指针相等窄准入；忠实官方 —— 官方
//   算对，转发也对；getri/trsm/symmhemm 先例）。部分重叠/偏移混叠不检测（沿先例
//   同款限制，诚实标注）。
//
//   **v1 legacy（4 个）**：char 参数（cublas.h 实证）：side 'l'/'L'/'r'/'R'；
//   uplo 'l'/'L'/'u'/'U'；trans 'n'/'N'/'t'/'T'/'c'/'C'；diag 'n'/'N'/'u'/'U'
//   （v1c 探针 384 组合 ×4 型全接受 + 语义 = v2 同解释；非法 char → 官方 XERBLA
//   no-op B 不变 → 转发）。alpha **传值**（栈变量地址传内核）；B **in/out 原地**；
//   无 handle/默认流/void 返回。官方 v1 trmm **不毒化**（v1 探针 poison_clean=1 ×4
//   —— 沿 trsm/trsv/symm；异于 v1 hemv 先例！但单测仍沿 SA-0120 纪律用 CPU 参照，
//   不调官方 v1）。v1 本地路径 = 内核异步（默认流；v1sync2 先例）。
//
//   **_v2_64 ≡ v2 逐位**（var264 探针 4/4 bitwise_same=1）。
//
//   **容差口径**（沿 SA-0124~0129）：探针实测裕量（良态三角，tol_*）
//   S ≤6.9e-8 / C ≤1.01e-7 / D ≤8.9e-17 / Z ≤1.2e-16 → 单测容差 fp32 族（S/C）
//   rtol=1e-5（≥98×）/ fp64 族（D/Z）rtol=1e-10（»1e6×）；复数对照必须容差
//   （SA-0118 坑#2）；跨运行自洽 = 本地固定序逐位一致。
//
// ── trsm/gemm 内核复用复核（任务书 §首 ⚠ 第 9 次纠正记录）────────────────────────
//
//   PM 预判「trsm/gemm 内核族 = trmm 复用候选」。**复核结论 = 独立实现**（三选一
//   授权中的「独立」），理由见 trmm_kernel.cu 文件头 §复用复核（trsm=求解递推+除法
//   不同构；gemm 无 uplo/diag 概念；symmhemm 镜像读取 ≠ zero-outside + 有 β；
//   trsv/lu_batched 不同构；性能非目标 observed=0）。既有内核/启动器/实现文件零改动。
//
// ── 准入（拒绝即计数 + 转发；原因枚举见 cublas_trmm_stats.h）────────────────────
//
//   ① handle 非空（仅 v2；官方 NULL handle rc=1 不崩 —— deg 探针全类型）
//   ② 指针非空（alpha/A/B/C；官方 NULL 形态 dtype 分叉 —— D/Z nullalpha 段错误 /
//      D/Z NULL A/B 异步 700 / 余 rc=7 同步 —— deg 探针；转发忠实）
//   ③ side ∈ {L, R}（官方 rc=7「param 1」）
//   ④ uplo ∈ {L, U}（含 FULL=2/非法 → 官方 rc=7「param 2」）
//   ⑤ trans ∈ {N, T, C}（**C=共轭转置本地支持**；OP_CONJG=3/非法 → 官方 rc=7「param 3」）
//   ⑥ diag ∈ {NON_UNIT, UNIT}（官方 rc=7「param 4」）
//   ⑦ 维度为正（m/n=0 官方 rc=0 no-op；<0 官方 rc=7「param 5/6」→ 转发）
//   ⑧ 前导维够（side=L lda≥m / side=R lda≥n；ldb≥m；ldc≥m；官方 rc=7「param 9/11/13」）
//   ⑨ 维度 ≤ INT32_MAX 且 A/B/C 跨度 ≤ INT32_MAX（内核 int 形参 UB 防线；_64 超位转发）
//   ⑩ pointer mode == HOST（仅 v2；DEVICE → 转发 = hybrid 正常面，非 EP）
//   ⑪ stream 可解析（v2 公开 getter；v1 = 默认流）
//   ⑫ 混叠检测（v2 C==A/C==B；v1 B==A → 转发；官方混叠正确计算但本内核 A-混叠
//      不可安全表达 —— 忠实转发）
//   **v1 无 in-place 拒绝**（B 既读既写是固有模式；内核扫描方向天然安全）。
//   无当前上下文（启动器 kGemmNoContext）→ 转发放行、**不计原因**（沿 SA-0117~0129
//   先例）；**启动中途失败 → 绝不转发**（driver_launch 计数）。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D ~/sa0130/out/nm_trmm.txt）：12 个符号全部由 libcublas.so.13 导出
// （full_surface 实核；cublasXt* 4 个同库但排除 = 政策）；libcublasLt 不导出 →
// 库标识 = "cublas"。钩子 opencuda_cublas_trmm_* 只出现在本产物（carriers
// hook_patterns ["opencuda_cublas_*"] 覆盖）。
//
// ── 签名陷阱与注释风格（SA-0097/0105/0111~0129 同款纪律）──────────────────────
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
#include "kernels/trmm_launcher.h"
#include "libcudart/cublas/cublas_trmm_stats.h"
#include "libcudart/cublas/cublas_typed_gemm_common.h"  // ResolveStream / ResolveGetPointerMode / MapDriverErrorToCublasStatus（只 include 不改）

namespace {

using opencuda::cublas::NoteTrmmLocal;
using opencuda::cublas::NoteTrmmReject;
using opencuda::kernels::TrmmType;

// 拒绝原因短名（枚举在 cublas_trmm_stats.h；顺序 = 检查顺序）。
constexpr int kRNullHandle = opencuda::cublas::kTrmmRejectNullHandle;
constexpr int kRNullPointer = opencuda::cublas::kTrmmRejectNullPointer;
constexpr int kRSideInvalid = opencuda::cublas::kTrmmRejectSideInvalid;
constexpr int kRUploInvalid = opencuda::cublas::kTrmmRejectUploInvalid;
constexpr int kRTransInvalid = opencuda::cublas::kTrmmRejectTransInvalid;
constexpr int kRDiagInvalid = opencuda::cublas::kTrmmRejectDiagInvalid;
constexpr int kRShapeNonPositive = opencuda::cublas::kTrmmRejectShapeNonPositive;
constexpr int kRLeadingDim = opencuda::cublas::kTrmmRejectLeadingDim;
constexpr int kRDimTooLarge = opencuda::cublas::kTrmmRejectDimTooLarge;
constexpr int kRPointerMode = opencuda::cublas::kTrmmRejectPointerMode;
constexpr int kRStream = opencuda::cublas::kTrmmRejectStream;
constexpr int kRAliasing = opencuda::cublas::kTrmmRejectAliasing;
constexpr int kRDriverLaunch = opencuda::cublas::kTrmmRejectDriverLaunch;

using opencuda::cublas::typedgemm::MapDriverErrorToCublasStatus;
using opencuda::cublas::typedgemm::ResolveGetPointerMode;
using opencuda::cublas::typedgemm::ResolveStream;

// ── 12 个官方签名的显式 typedef（逐字对齐 cublas_api.h / cublas.h）──────────────
// trmm v2（4；int 维度；alpha 指针；B const；C 输出）。
using StrmmV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, int, const float*, const float*, int, const float*, int, float*, int);
using DtrmmV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, int, const double*, const double*, int, const double*, int, double*, int);
using CtrmmV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, int, const cuComplex*, const cuComplex*, int, const cuComplex*, int, cuComplex*, int);
using ZtrmmV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, int, const cuDoubleComplex*, const cuDoubleComplex*, int, const cuDoubleComplex*, int, cuDoubleComplex*, int);
// trmm _v2_64（4；int64 维度）。
using Strmm64Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, int64_t, const float*, const float*, int64_t, const float*, int64_t, float*, int64_t);
using Dtrmm64Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, int64_t, const double*, const double*, int64_t, const double*, int64_t, double*, int64_t);
using Ctrmm64Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, int64_t, const cuComplex*, const cuComplex*, int64_t, const cuComplex*, int64_t, cuComplex*, int64_t);
using Ztrmm64Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, int64_t, const cuDoubleComplex*, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, int64_t, cuDoubleComplex*, int64_t);
// trmm v1 base（4；cublas.h：char 参数、无 handle、**alpha 传值**、**B in/out 无 C**、void 返回）。
using StrmmV1Fn = void (*)(char, char, char, char, int, int, float, const float*, int, float*, int);
using DtrmmV1Fn = void (*)(char, char, char, char, int, int, double, const double*, int, double*, int);
using CtrmmV1Fn = void (*)(char, char, char, char, int, int, cuComplex, const cuComplex*, int, cuComplex*, int);
using ZtrmmV1Fn = void (*)(char, char, char, char, int, int, cuDoubleComplex, const cuDoubleComplex*, int, cuDoubleComplex*, int);

// ── 归一化（枚举/char → 内核整数；-1 = 转发）──────────────────────────────────
inline int NormalizeSide(cublasSideMode_t side) {
  if (side == CUBLAS_SIDE_LEFT) return 0;
  if (side == CUBLAS_SIDE_RIGHT) return 1;
  return -1;  // 非法 → 官方 rc=7 XERBLA「param 1」（deg side7）
}
inline int NormalizeSideChar(char side) {
  if (side == 'l' || side == 'L') return 0;
  if (side == 'r' || side == 'R') return 1;
  return -1;  // 其余 → 官方 XERBLA no-op（v1c 探针 bad_side noop=1；大小写全接受）
}
inline int NormalizeUplo(cublasFillMode_t uplo) {
  if (uplo == CUBLAS_FILL_MODE_LOWER) return 0;
  if (uplo == CUBLAS_FILL_MODE_UPPER) return 1;
  return -1;  // FULL=2 / 非法 → 官方 rc=7「param 2」（deg uplofull/uplo7）
}
inline int NormalizeUploChar(char uplo) {
  if (uplo == 'l' || uplo == 'L') return 0;
  if (uplo == 'u' || uplo == 'U') return 1;
  return -1;  // 其余 → 官方 XERBLA no-op（v1c bad_uplo noop=1）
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
  return -1;  // 其余 → 官方 XERBLA no-op（v1c bad_trans noop=1）
}
inline int NormalizeDiag(cublasDiagType_t diag) {
  if (diag == CUBLAS_DIAG_NON_UNIT) return 0;
  if (diag == CUBLAS_DIAG_UNIT) return 1;
  return -1;  // 非法 → 官方 rc=7「param 4」（deg diag2/diag7）
}
inline int NormalizeDiagChar(char diag) {
  if (diag == 'n' || diag == 'N') return 0;
  if (diag == 'u' || diag == 'U') return 1;
  return -1;  // 'd'/'D' → 官方 XERBLA no-op（v1c bad_diag noop=1）
}

// 维度上限：每参数 ≤ INT32_MAX 且 A/B/C 跨度 ≤ INT32_MAX（内核 int 形参；跨度检查
// 让「每参数都合法但乘积超 int32」的组合也转发 —— 内核 int 索引 UB 防线）。
constexpr int64_t kMaxDimension = 2147483647LL;

// pointer mode 检查（必须 HOST —— DEVICE → 转发 = hybrid 正常面，非 EP）。
// ⚠ 不复用 typedgemm::CheckPointerModeHost（它计 typedgemm 的计数器 —— 会污染
// 别族观测）；用同一公开 getter + 本族计数器。
bool CheckPointerModeHostTrmm(cublasHandle_t handle) {
  opencuda::cublas::typedgemm::GetPointerModeFn get = ResolveGetPointerMode();
  if (get == nullptr) {
    NoteTrmmReject(kRPointerMode);
    return false;
  }
  cublasPointerMode_t mode = CUBLAS_POINTER_MODE_DEVICE;
  if (get(handle, &mode) != CUBLAS_STATUS_SUCCESS) {
    NoteTrmmReject(kRPointerMode);
    return false;
  }
  if (mode != CUBLAS_POINTER_MODE_HOST) {
    NoteTrmmReject(kRPointerMode);
    return false;
  }
  return true;
}

// 本地启动收尾：
//   kGemmNoContext → false（一批都没启动 → 上层转发放行，不计原因）；
//   0 / 其他       → true（计数 local；成功 SUCCESS / 失败映射、绝不转发）。
bool FinishTrmmLocal(int lrc, int type_fam, const char* symbol, cublasStatus_t* status) {
  if (lrc == opencuda::kernels::kGemmNoContext) {
    return false;
  }
  NoteTrmmLocal(type_fam);
  opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
  if (lrc == 0) {
    *status = CUBLAS_STATUS_SUCCESS;
    return true;
  }
  NoteTrmmReject(kRDriverLaunch);
  *status = MapDriverErrorToCublasStatus(lrc);
  return true;
}

// ── trmm 本地核心（v2 / _v2_64 / v1 共用）──────────────────────────────────────
// is_v1=false（v2/_64）：B 只读 + C 独立输出 + handle/pointer mode/stream 检查。
// is_v1=true（v1）：B in/out（c==b 同指针）+ 无 handle/pointer mode/stream；
// 混叠检查分叉：v2 = C==A || C==B；v1 = B==A（C==B 是固有模式不查）。
bool TryLocalTrmm(cublasHandle_t handle, bool is_v1, int side, int uplo, int trans, int diag,
                  int64_t m, int64_t n, const void* alpha, const void* A, int64_t lda,
                  const void* B, int64_t ldb, void* C, int64_t ldc, TrmmType type, int type_fam,
                  const char* symbol, cublasStatus_t* status) {
  // ① handle 非空（仅 v2；官方 NULL handle rc=1 不崩 —— deg 探针全类型 → 交给官方）。
  if (!is_v1 && handle == nullptr) {
    NoteTrmmReject(kRNullHandle);
    return false;
  }
  // ② 指针非空（官方 NULL 形态 dtype 分叉 —— S/C 同步 rc=7 / D/Z 段错误（alpha）
  //    或异步 700（A/B）—— deg 探针；转发忠实；D/Z NULL 不进共享套件）。
  //    v1：alpha 传值栈地址恒非空；C 无（c==b）。
  if (alpha == nullptr || A == nullptr || B == nullptr || (!is_v1 && C == nullptr)) {
    NoteTrmmReject(kRNullPointer);
    return false;
  }
  // ③ side ∈ {L, R}。
  if (side < 0) {
    NoteTrmmReject(kRSideInvalid);
    return false;
  }
  // ④ uplo ∈ {L, U}（FULL/非法 → 官方 rc=7 XERBLA）。
  if (uplo < 0) {
    NoteTrmmReject(kRUploInvalid);
    return false;
  }
  // ⑤ trans ∈ {N, T, C}（C=共轭转置本地支持；OP_CONJG=3/非法 → 官方 rc=7）。
  if (trans < 0) {
    NoteTrmmReject(kRTransInvalid);
    return false;
  }
  // ⑥ diag ∈ {NON_UNIT, UNIT}。
  if (diag < 0) {
    NoteTrmmReject(kRDiagInvalid);
    return false;
  }
  // ⑦ 维度为正（m/n=0 官方 rc=0 no-op；<0 官方 rc=7「param 5/6」→ 转发）。
  if (m <= 0 || n <= 0) {
    NoteTrmmReject(kRShapeNonPositive);
    return false;
  }
  // ⑧ 前导维够（side=L lda≥m / side=R lda≥n；ldb≥m；v2 ldc≥m；官方 rc=7「param 9/11/13」）。
  const int64_t lda_min = (side == 0) ? m : n;
  if (lda < lda_min || ldb < m || (!is_v1 && ldc < m)) {
    NoteTrmmReject(kRLeadingDim);
    return false;
  }
  // ⑨ 维度上限 + A/B/C 跨度 ≤ INT32_MAX。
  if (m > kMaxDimension || n > kMaxDimension || lda > kMaxDimension || ldb > kMaxDimension ||
      (!is_v1 && ldc > kMaxDimension)) {
    NoteTrmmReject(kRDimTooLarge);
    return false;
  }
  const int64_t kDim = (side == 0) ? m : n;
  if ((kDim - 1) * lda + kDim > kMaxDimension) {
    NoteTrmmReject(kRDimTooLarge);
    return false;
  }
  if ((n - 1) * ldb + m > kMaxDimension) {
    NoteTrmmReject(kRDimTooLarge);
    return false;
  }
  if (!is_v1 && (n - 1) * ldc + m > kMaxDimension) {
    NoteTrmmReject(kRDimTooLarge);
    return false;
  }
  // ⑩ pointer mode == HOST（仅 v2；DEVICE → 转发 = hybrid 正常面）。
  //    v1 alpha 传值 → 指针模式无关（沿 trsm/trsv/symm 先例）。
  if (!is_v1 && !CheckPointerModeHostTrmm(handle)) {
    return false;
  }
  // ⑪ stream（仅 v2）。⚠ **v1 无 in-place 拒绝**（B 既读既写是固有模式；内核
  //    扫描方向天然安全 —— 单线程无竞态）。
  CUstream stream = nullptr;
  if (!is_v1) {
    if (!ResolveStream(handle, &stream)) {
      NoteTrmmReject(kRStream);
      return false;
    }
  }
  // ⑫ 混叠（官方混叠正确计算 —— alias 探针；但本内核 A-混叠跨线程行依赖不可安全
  //    表达 → 转发忠实）。v2：C==A / C==B；v1：B==A。
  if (is_v1) {
    if (A == B) {
      NoteTrmmReject(kRAliasing);
      return false;
    }
  } else if (C == A || C == B) {
    NoteTrmmReject(kRAliasing);
    return false;
  }

  opencuda::kernels::TrmmProblem p;
  p.a = A;
  p.b = B;
  p.c = is_v1 ? const_cast<void*>(B) : C;  // v1 原地：c==b（v1 B 本即 in/out 可变；
  // 内核扫描方向保证安全）；v2：c = C（独立输出）。
  p.alpha = alpha;  // host 指针（启动器按类型解引用；pointer mode HOST 已确认 / v1 传值栈地址）
  p.m = static_cast<int>(m);
  p.n = static_cast<int>(n);
  p.lda = static_cast<int>(lda);
  p.ldb = static_cast<int>(ldb);
  p.ldc = is_v1 ? static_cast<int>(ldb) : static_cast<int>(ldc);  // v1：C 即 B（ldc=ldb）
  p.side = side;
  p.uplo = uplo;
  p.trans = trans;
  p.diag = diag;
  p.stream = stream;
  const int lrc = opencuda::kernels::LaunchTrmm(type, p);
  return FinishTrmmLocal(lrc, type_fam, symbol, status);
}

// ── v1 本地核心（char 已归一化、无 handle、alpha 传值栈地址、默认流）──────────────
// 返回 true → 本地路径完结（v1 无返回值；成功或启动失败都不再转发）；
// false → 转发官方 v1（官方自己面对；v1 不毒化已探针实证，但单测仍用 CPU 参照）。
bool TryLocalTrmmV1(int side, int uplo, int trans, int diag, int m, int n, const void* alpha,
                    const void* A, int lda, void* B, int ldb, TrmmType type, int type_fam,
                    const char* symbol) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  return TryLocalTrmm(nullptr, true, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb, B, 0,
                      type, type_fam, symbol, &status);
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// trmm _v2（4 个）—— 强定义写在一行（gen_forwarders 自动剔除弱桩）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasStrmm_v2(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int m, int n, const float* alpha, const float* A, int lda, const float* B, int ldb, float* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrmm(handle, false, NormalizeSide(side), NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), m, n, alpha, A, lda, B, ldb, C, ldc, TrmmType::kF32, opencuda::cublas::kTrmmTS, "cublasStrmm_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<StrmmV2Fn>("cublas", "cublasStrmm_v2", handle, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb, C, ldc);
}

extern "C" cublasStatus_t cublasDtrmm_v2(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int m, int n, const double* alpha, const double* A, int lda, const double* B, int ldb, double* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrmm(handle, false, NormalizeSide(side), NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), m, n, alpha, A, lda, B, ldb, C, ldc, TrmmType::kF64, opencuda::cublas::kTrmmTD, "cublasDtrmm_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DtrmmV2Fn>("cublas", "cublasDtrmm_v2", handle, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb, C, ldc);
}

extern "C" cublasStatus_t cublasCtrmm_v2(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int m, int n, const cuComplex* alpha, const cuComplex* A, int lda, const cuComplex* B, int ldb, cuComplex* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrmm(handle, false, NormalizeSide(side), NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), m, n, alpha, A, lda, B, ldb, C, ldc, TrmmType::kC32, opencuda::cublas::kTrmmTC, "cublasCtrmm_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CtrmmV2Fn>("cublas", "cublasCtrmm_v2", handle, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb, C, ldc);
}

extern "C" cublasStatus_t cublasZtrmm_v2(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int m, int n, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int lda, const cuDoubleComplex* B, int ldb, cuDoubleComplex* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrmm(handle, false, NormalizeSide(side), NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), m, n, alpha, A, lda, B, ldb, C, ldc, TrmmType::kZ64, opencuda::cublas::kTrmmTZ, "cublasZtrmm_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZtrmmV2Fn>("cublas", "cublasZtrmm_v2", handle, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb, C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// trmm _v2_64（4 个；int64 维度 → ⑨ 范围检查）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasStrmm_v2_64(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t m, int64_t n, const float* alpha, const float* A, int64_t lda, const float* B, int64_t ldb, float* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrmm(handle, false, NormalizeSide(side), NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), m, n, alpha, A, lda, B, ldb, C, ldc, TrmmType::kF32, opencuda::cublas::kTrmmTS, "cublasStrmm_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Strmm64Fn>("cublas", "cublasStrmm_v2_64", handle, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb, C, ldc);
}

extern "C" cublasStatus_t cublasDtrmm_v2_64(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t m, int64_t n, const double* alpha, const double* A, int64_t lda, const double* B, int64_t ldb, double* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrmm(handle, false, NormalizeSide(side), NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), m, n, alpha, A, lda, B, ldb, C, ldc, TrmmType::kF64, opencuda::cublas::kTrmmTD, "cublasDtrmm_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Dtrmm64Fn>("cublas", "cublasDtrmm_v2_64", handle, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb, C, ldc);
}

extern "C" cublasStatus_t cublasCtrmm_v2_64(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t m, int64_t n, const cuComplex* alpha, const cuComplex* A, int64_t lda, const cuComplex* B, int64_t ldb, cuComplex* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrmm(handle, false, NormalizeSide(side), NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), m, n, alpha, A, lda, B, ldb, C, ldc, TrmmType::kC32, opencuda::cublas::kTrmmTC, "cublasCtrmm_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Ctrmm64Fn>("cublas", "cublasCtrmm_v2_64", handle, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb, C, ldc);
}

extern "C" cublasStatus_t cublasZtrmm_v2_64(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t m, int64_t n, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int64_t lda, const cuDoubleComplex* B, int64_t ldb, cuDoubleComplex* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTrmm(handle, false, NormalizeSide(side), NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), m, n, alpha, A, lda, B, ldb, C, ldc, TrmmType::kZ64, opencuda::cublas::kTrmmTZ, "cublasZtrmm_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Ztrmm64Fn>("cublas", "cublasZtrmm_v2_64", handle, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb, C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// v1 legacy（4 个）—— 无 handle、char 参数、**alpha 传值**、**B in/out 原地（无 C）**、
// 默认流、void 返回。准入失败 → 转发官方 v1（官方自己面对；v1 不毒化已探针实证）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" void cublasStrmm(char side, char uplo, char trans, char diag, int m, int n, float alpha, const float* A, int lda, float* B, int ldb) {
  if (TryLocalTrmmV1(NormalizeSideChar(side), NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), m, n, &alpha, A, lda, B, ldb, TrmmType::kF32, opencuda::cublas::kTrmmTS, "cublasStrmm")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<StrmmV1Fn>("cublas", "cublasStrmm", side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}

extern "C" void cublasDtrmm(char side, char uplo, char trans, char diag, int m, int n, double alpha, const double* A, int lda, double* B, int ldb) {
  if (TryLocalTrmmV1(NormalizeSideChar(side), NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), m, n, &alpha, A, lda, B, ldb, TrmmType::kF64, opencuda::cublas::kTrmmTD, "cublasDtrmm")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<DtrmmV1Fn>("cublas", "cublasDtrmm", side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}

extern "C" void cublasCtrmm(char side, char uplo, char trans, char diag, int m, int n, cuComplex alpha, const cuComplex* A, int lda, cuComplex* B, int ldb) {
  if (TryLocalTrmmV1(NormalizeSideChar(side), NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), m, n, &alpha, A, lda, B, ldb, TrmmType::kC32, opencuda::cublas::kTrmmTC, "cublasCtrmm")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<CtrmmV1Fn>("cublas", "cublasCtrmm", side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}

extern "C" void cublasZtrmm(char side, char uplo, char trans, char diag, int m, int n, cuDoubleComplex alpha, const cuDoubleComplex* A, int lda, cuDoubleComplex* B, int ldb) {
  if (TryLocalTrmmV1(NormalizeSideChar(side), NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), m, n, &alpha, A, lda, B, ldb, TrmmType::kZ64, opencuda::cublas::kTrmmTZ, "cublasZtrmm")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ZtrmmV1Fn>("cublas", "cublasZtrmm", side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}

// ── 对外观测钩子（opencuda_cublas_trmm_* → 被 cublas 产物 hook_patterns
//    导出；零行为变化）──────────────────────────────────────────────────────────

// trmm 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_trmm_local_count(void) {
  opencuda::cublas::TrmmStats& stats = opencuda::cublas::TrmmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local;
}
// S 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_trmm_s_local_count(void) {
  opencuda::cublas::TrmmStats& stats = opencuda::cublas::TrmmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.s_local;
}
// D 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_trmm_d_local_count(void) {
  opencuda::cublas::TrmmStats& stats = opencuda::cublas::TrmmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.d_local;
}
// C 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_trmm_c_local_count(void) {
  opencuda::cublas::TrmmStats& stats = opencuda::cublas::TrmmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.c_local;
}
// Z 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_trmm_z_local_count(void) {
  opencuda::cublas::TrmmStats& stats = opencuda::cublas::TrmmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.z_local;
}
// 某个准入拒绝原因的累计次数。reason 越界返回 0。
extern "C" unsigned long long opencuda_cublas_trmm_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kTrmmRejectReasonCount) {
    return 0;
  }
  opencuda::cublas::TrmmStats& stats = opencuda::cublas::TrmmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}
// 一行摘要（「name=count;...;local=N」）。返回内部缓冲指针（调用方不得保存/跨线程）。
extern "C" const char* opencuda_cublas_trmm_reject_summary(void) {
  opencuda::cublas::TrmmStats& stats = opencuda::cublas::TrmmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}
// 清空全部准入计数与摘要（单测/差分每个用例开始前调用）。
extern "C" void opencuda_cublas_trmm_admit_reset_stats(void) {
  opencuda::cublas::TrmmStats& stats = opencuda::cublas::TrmmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kTrmmRejectReasonCount; ++reason) {
    stats.reject[static_cast<size_t>(reason)] = 0;
  }
  stats.local = 0;
  stats.s_local = 0;
  stats.d_local = 0;
  stats.c_local = 0;
  stats.z_local = 0;
  stats.summary.clear();
}
