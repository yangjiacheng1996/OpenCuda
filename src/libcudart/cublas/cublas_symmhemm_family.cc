// OpenCuda · cuBLAS · **symm/hemm 对称/Hermitian 矩阵乘族**（(S|D|C|Z)symm{,_v2,_v2_64} 12 +
// (C|Z)hemm{,_v2,_v2_64} 6 —— 18 个强定义）
//
// 任务：T-cublas-v1-l3-symmhemm · SA-0128（阶段 3 批 4：symm/hemm 18 符号 W→T）
//
// ── 本文件负责的符号（full_surface W 行实核 18 个）──────────────────────────────
//
//   (S|D|C|Z)symm（v1 base，4）+ (S|D|C|Z)symm_v2（4）+ (S|D|C|Z)symm_v2_64（4）
//   + (C|Z)hemm（v1 base，2）+ (C|Z)hemm_v2（2）+ (C|Z)hemm_v2_64（2）。
//   **hemm 无实数型**（Hermitian 复数专属 —— cublas.h 实核只有 Chemm/Zhemm；
//   Shemm/Dhemm 不存在）。**cublasXt 6 个不在本批** —— SA-0103 §3.4-a 范围尾政策
//   （多 GPU 编排超出单卡目标平台；trsm 批 Xt 4 排除先例）；维持现状 = 政策执行。
//   签名：(handle, side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc)；
//   **有 uplo**（第 3 参 —— 任务书「symm 无 uplo」与 cublas_api.h L4044-4176 不符，
//   已报 PM）；**无 trans/diag**；alpha/beta 是指针（v2；v1 base 传值）；C 既读
//   （βC）既写（输出）in/out。side=L：A m×m、B m×n、lda≥m；side=R：A n×n、lda≥n；
//   ldb/ldc≥m。全部 observed=0 → 无框架调用（full_surface 实核）。
//
// ── 语义与实现方式（全部 SA-0128 探针钉死，2026-12-14，~/sa0128/probe/ + out/）──
//
//   **本地路径 = 新内核 symmhemm_kernel.cu**（4 入口；symm/hemm 共用 —— herm 运行时
//   分派；一输出元素一线程 grid-stride；固定序 → 跨运行逐位自洽）。
//
//   **三角读取（本族核心语义 —— tri/sem/semstore 探针钉死）**：uplo 选「被引用三角」
//   （L：i≥j；U：i≤j）；另一三角**不读存储，按镜像补齐**：
//   symm：Aeff(i,j) = 三角内 ? A(i,j) : A(j,i)（镜像，无共轭 —— sem 四类型全
//   side×uplo mirror* 命中，zero/full 不中；tri mirror=100%）。
//   hemm：Aeff(i,j) = 三角内 ? (i==j ? re(A(i,i)) : A(i,j)) : conj(A(j,i))
//   （共轭镜像 + **对角虚部忽略** —— tri mirCz=100% + diagan=zeroed ×3；sem mirrorC*）。
//   镜像读取天然产出 Hermitian 阵 → side=R 无额外 A^H（数学不可观测 —— mirCz
//   side=R 直接命中；semstore 二次判别 mirror≡full 自洽）。
//   side=L：C = α·A·B + βC；side=R：C = α·B·A + βC（k = side=L?m:n）。
//
//   **alpha/beta 状态机（ab 探针钉死 —— ⚠ 初版结论被单测证伪后修正）**：
//   α==0∧β==0（精确零；复数两分量皆零）→ **C := 0**（写零且**不读 C** ——
//   a0b0_cnan C=NaN → 输出全零；a0b0_csent C=7 → 输出 0；内核写零分支复刻。
//   ⚠ 初版探针按名字解析 α/β 有 bug（"a0b0_csent" 不含 "_b0" → β 实际 = 1）→
//   「不写 C」结论出自误解析案例；单测证伪后修正版探针钉死）。
//   β==0（精确，α≠0）→ **不读 C**（输出 = α·sum 有限 —— a1b0_cnan C=NaN →
//   输出有限；内核以 0 代入复刻）。否则朴素 IEEE：α=NaN / β=NaN（非精确零对）→
//   全 NaN 自然传播（anan_b0/a0_bnan）。
//
//   **指针模式**：HOST（传值语义）→ 本地（启动器按类型解引用 host 指针）；
//   **DEVICE（设备指针）→ 转发 = hybrid 正常面（非 EP）**（ptrmode 探针官方 DEVICE
//   模式与 HOST **逐位一致** —— 转发语义安全；沿 trsm/标量族先例如实分类申报）。
//   v1 base alpha/beta **传值** → 指针模式无关（沿 trsm/trsv 先例）。
//
//   **lda/ldb/ldc**：side=L lda≥m / side=R lda≥n / ldb≥m / ldc≥m（违规官方 rc=7
//   XERBLA「param 7/9/12」→ 转发）；padding（lda/ldb/ldc > 最小）官方不读不写
//   （pad 探针 6/6 字节级不变）。
//
//   **m/n=0 → 官方 rc=0 no-op；m/n<0 → rc=7**（param 3/4）→ 转发。
//
//   **NULL handle → rc=1 不崩**（沿 trsm/trsv）；**NULL alpha/beta/C → rc=7**（同步拒
//   —— C 是输出指针，官方同步校验，**≠ A/B**）；**NULL A/B → rc=0 + 异步 fault(700)**
//   （deg 探针 sync rc 钉死 —— LU/QR 坑#4 同款）。准入 null_pointer → 转发（忠实官方；
//   **不进共享套件** —— 污染上下文；由代码评审 + 隔离探针覆盖）。
//
//   **C==A / C==B 混叠 → 官方静默损坏**（alias 探针 relerr 0.12~0.55 rc=0）→
//   **混叠转发**（getri 先例 SA-0125 决策#3 / trsm A==B 先例：忠实官方含其 bug；
//   指针比较；窄准入非 EP）。部分重叠/偏移混叠不检测（沿 trsm 同款限制，诚实标注）。
//
//   **v1 legacy（6 个）**：char 参数（cublas.h 实证）：side 'l'/'L'/'r'/'R'；
//   uplo 'l'/'L'/'u'/'U'（v1deg 探针非法 char → 官方 XERBLA no-op C 不变 → 转发）。
//   alpha/beta **传值**（栈变量地址传内核）；无 handle/默认流/void 返回。
//   官方 v1 symm/hemm **不毒化**（v1 探针 poison_clean=1 ×6 —— 沿 trsm；异于 v1 hemv
//   先例！但单测仍沿 SA-0120 纪律用 CPU 参照，不调官方 v1）。
//   v1 本地路径 = 内核异步（默认流；v1sync2 先例）。
//
//   **_v2_64 ≡ v2 逐位**（var264 探针 6/6 bitwise_same=1）。
//
//   **容差口径**（沿 SA-0124~0126）：探针实测裕量（良态对角占优，tol_*）
//   S ≤6.9e-8 / C ≤1.07e-7 / D ≤1.1e-16 / Z ≤2.9e-16 → 单测容差 fp32 族（S/C）
//   rtol=1e-5（≥93×）/ fp64 族（D/Z）rtol=1e-10（»1e5×）；复数对照必须容差
//   （SA-0118 坑#2）；跨运行自洽 = 本地固定序逐位一致。
//
// ── gemm 内核复用复核（任务书 §首 ⚠ 第 7 次纠正记录）────────────────────────────
//
//   PM 预判「gemm 内核族 = symm/hemm 复用候选」。**复核结论 = 独立实现**（三选一
//   授权中的「独立」），理由见 symmhemm_kernel.cu 文件头 §复用复核（三角/共轭语义
//   在 gemm flag 面不可表达；复用需 symmetrize 临时缓冲 + 每次分配；trsm_kernel
//   先例；性能非目标 observed=0）。既有内核/启动器/实现文件零改动。
//
// ── 准入（拒绝即计数 + 转发；原因枚举见 cublas_symmhemm_stats.h）────────────────
//
//   ① handle 非空（仅 v2；官方 NULL handle rc=1 不崩 —— 逐族探针）
//   ② 指针非空（alpha/beta/A/B/C；官方 alpha/beta/C NULL rc=7；A/B NULL rc=0+异步
//      fault 700）
//   ③ side ∈ {L, R}（官方 rc=7「param 1」）
//   ④ uplo ∈ {L, U}（含 FULL=2/非法 → 官方 rc=7「param 2」）
//   ⑤ 维度为正（m/n=0 官方 rc=0 no-op；<0 官方 rc=7 → 转发）
//   ⑥ 前导维够（side=L lda≥m / side=R lda≥n；ldb≥m；ldc≥m；官方 rc=7「param 7/9/12」）
//   ⑦ 维度 ≤ INT32_MAX 且 A/B/C 跨度 ≤ INT32_MAX（内核 int 形参 UB 防线；_64 超位转发；
//      C 跨度 + ldc≥m ⟹ m·n ≤ INT32_MAX —— 内核 int total 安全）
//   ⑧ pointer mode == HOST（仅 v2；DEVICE → 转发 = hybrid 正常面，非 EP）
//   ⑨ stream 可解析（v2 公开 getter；v1 = 默认流）
//   ⑩ C==A / C==B 混叠检测（→ 转发；官方混叠静默损坏）
//   **无 in-place 拒绝**（C 既读既写是固有模式；内核逐元素先读后写天然安全）。
//   无当前上下文（启动器 kGemmNoContext）→ 转发放行、**不计原因**（沿 SA-0117~0126
//   先例）；**启动中途失败 → 绝不转发**（driver_launch 计数）。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D）：18 个符号全部由 libcublas.so.13 导出（full_surface 实核；
// cublasXt* 6 个同库但排除 = 政策）；libcublasLt 不导出 → 库标识 = "cublas"。
// 钩子 opencuda_cublas_symmhemm_* 只出现在本产物（carriers hook_patterns
// ["opencuda_cublas_*"] 覆盖）。
//
// ── 签名陷阱与注释风格（SA-0097/0105/0111~0126 同款纪律）──────────────────────
//
//   * 兜底转发一律**显式 typedef**（18 个 Fn 手写，逐字对齐 cublas_api.h /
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
#include "kernels/gemm_launcher.h"      // kGemmNoContext
#include "kernels/symmhemm_launcher.h"
#include "libcudart/cublas/cublas_symmhemm_stats.h"
#include "libcudart/cublas/cublas_typed_gemm_common.h"  // ResolveStream / ResolveGetPointerMode / MapDriverErrorToCublasStatus（只 include 不改）

namespace {

using opencuda::cublas::NoteShmLocal;
using opencuda::cublas::NoteShmReject;
using opencuda::kernels::SymmHemmType;

// 拒绝原因短名（枚举在 cublas_symmhemm_stats.h；顺序 = 检查顺序）。
constexpr int kRNullHandle = opencuda::cublas::kShmRejectNullHandle;
constexpr int kRNullPointer = opencuda::cublas::kShmRejectNullPointer;
constexpr int kRSideInvalid = opencuda::cublas::kShmRejectSideInvalid;
constexpr int kRUploInvalid = opencuda::cublas::kShmRejectUploInvalid;
constexpr int kRShapeNonPositive = opencuda::cublas::kShmRejectShapeNonPositive;
constexpr int kRLeadingDim = opencuda::cublas::kShmRejectLeadingDim;
constexpr int kRDimTooLarge = opencuda::cublas::kShmRejectDimTooLarge;
constexpr int kRPointerMode = opencuda::cublas::kShmRejectPointerMode;
constexpr int kRStream = opencuda::cublas::kShmRejectStream;
constexpr int kRAliasing = opencuda::cublas::kShmRejectAliasing;
constexpr int kRDriverLaunch = opencuda::cublas::kShmRejectDriverLaunch;

using opencuda::cublas::typedgemm::MapDriverErrorToCublasStatus;
using opencuda::cublas::typedgemm::ResolveGetPointerMode;
using opencuda::cublas::typedgemm::ResolveStream;

// ── 18 个官方签名的显式 typedef（逐字对齐 cublas_api.h / cublas.h）──────────────
// symm v2（S/D/C/Z；int 维度；alpha/beta 指针）。
using SsymmV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, int, int, const float*, const float*, int, const float*, int, const float*, float*, int);
using DsymmV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, int, int, const double*, const double*, int, const double*, int, const double*, double*, int);
using CsymmV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, int, int, const cuComplex*, const cuComplex*, int, const cuComplex*, int, const cuComplex*, cuComplex*, int);
using ZsymmV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, int, int, const cuDoubleComplex*, const cuDoubleComplex*, int, const cuDoubleComplex*, int, const cuDoubleComplex*, cuDoubleComplex*, int);
// symm _v2_64（S/D/C/Z；int64 维度）。
using Ssymm64Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, int64_t, int64_t, const float*, const float*, int64_t, const float*, int64_t, const float*, float*, int64_t);
using Dsymm64Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, int64_t, int64_t, const double*, const double*, int64_t, const double*, int64_t, const double*, double*, int64_t);
using Csymm64Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, int64_t, int64_t, const cuComplex*, const cuComplex*, int64_t, const cuComplex*, int64_t, const cuComplex*, cuComplex*, int64_t);
using Zsymm64Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, int64_t, int64_t, const cuDoubleComplex*, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, cuDoubleComplex*, int64_t);
// hemm v2（C/Z；复数专属）。
using ChemmV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, int, int, const cuComplex*, const cuComplex*, int, const cuComplex*, int, const cuComplex*, cuComplex*, int);
using ZhemmV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, int, int, const cuDoubleComplex*, const cuDoubleComplex*, int, const cuDoubleComplex*, int, const cuDoubleComplex*, cuDoubleComplex*, int);
// hemm _v2_64（C/Z；int64 维度）。
using Chemm64Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, int64_t, int64_t, const cuComplex*, const cuComplex*, int64_t, const cuComplex*, int64_t, const cuComplex*, cuComplex*, int64_t);
using Zhemm64Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, int64_t, int64_t, const cuDoubleComplex*, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, cuDoubleComplex*, int64_t);
// symm v1 base（S/D/C/Z；cublas.h：char side/uplo、无 handle、**alpha/beta 传值**、void 返回）。
using SsymmV1Fn = void (*)(char, char, int, int, float, const float*, int, const float*, int, float, float*, int);
using DsymmV1Fn = void (*)(char, char, int, int, double, const double*, int, const double*, int, double, double*, int);
using CsymmV1Fn = void (*)(char, char, int, int, cuComplex, const cuComplex*, int, const cuComplex*, int, cuComplex, cuComplex*, int);
using ZsymmV1Fn = void (*)(char, char, int, int, cuDoubleComplex, const cuDoubleComplex*, int, const cuDoubleComplex*, int, cuDoubleComplex, cuDoubleComplex*, int);
// hemm v1 base（C/Z）。
using ChemmV1Fn = void (*)(char, char, int, int, cuComplex, const cuComplex*, int, const cuComplex*, int, cuComplex, cuComplex*, int);
using ZhemmV1Fn = void (*)(char, char, int, int, cuDoubleComplex, const cuDoubleComplex*, int, const cuDoubleComplex*, int, cuDoubleComplex, cuDoubleComplex*, int);

// ── 归一化（枚举/char → 内核整数；-1 = 转发）──────────────────────────────────
inline int NormalizeSide(cublasSideMode_t side) {
  if (side == CUBLAS_SIDE_LEFT) return 0;
  if (side == CUBLAS_SIDE_RIGHT) return 1;
  return -1;  // 非法 → 官方 rc=7 XERBLA「param 1」（deg side7）
}
inline int NormalizeSideChar(char side) {
  if (side == 'l' || side == 'L') return 0;
  if (side == 'r' || side == 'R') return 1;
  return -1;  // 其余 → 官方 XERBLA no-op（v1deg side_x；v1 探针大小写全接受）
}
inline int NormalizeUplo(cublasFillMode_t uplo) {
  if (uplo == CUBLAS_FILL_MODE_LOWER) return 0;
  if (uplo == CUBLAS_FILL_MODE_UPPER) return 1;
  return -1;  // FULL=2 / 非法 → 官方 rc=7「param 2」（deg uplofull/uplo7）
}
inline int NormalizeUploChar(char uplo) {
  if (uplo == 'l' || uplo == 'L') return 0;
  if (uplo == 'u' || uplo == 'U') return 1;
  return -1;  // 其余 → 官方 XERBLA no-op（v1deg uplo_x）
}

// 维度上限：每参数 ≤ INT32_MAX 且 A/B/C 跨度 ≤ INT32_MAX（内核 int 形参；跨度检查
// 让「每参数都合法但乘积超 int32」的组合也转发 —— 内核 int 索引 UB 防线）。
// C 跨度 (n-1)*ldc + m ≤ INT32_MAX 且 ldc ≥ m ⟹ m·n ≤ INT32_MAX（内核 total 安全）。
constexpr int64_t kMaxDimension = 2147483647LL;

// pointer mode 检查（必须 HOST —— DEVICE → 转发 = hybrid 正常面，非 EP）。
// ⚠ 不复用 typedgemm::CheckPointerModeHost（它计 typedgemm 的计数器 —— 会污染
// 别族观测）；用同一公开 getter + 本族计数器。
bool CheckPointerModeHostShm(cublasHandle_t handle) {
  opencuda::cublas::typedgemm::GetPointerModeFn get = ResolveGetPointerMode();
  if (get == nullptr) {
    NoteShmReject(kRPointerMode);
    return false;
  }
  cublasPointerMode_t mode = CUBLAS_POINTER_MODE_DEVICE;
  if (get(handle, &mode) != CUBLAS_STATUS_SUCCESS) {
    NoteShmReject(kRPointerMode);
    return false;
  }
  if (mode != CUBLAS_POINTER_MODE_HOST) {
    NoteShmReject(kRPointerMode);
    return false;
  }
  return true;
}

// 本地启动收尾：
//   kGemmNoContext → false（一批都没启动 → 上层转发放行，不计原因）；
//   0 / 其他       → true（计数 local；成功 SUCCESS / 失败映射、绝不转发）。
bool FinishShmLocal(int lrc, int type_fam, const char* symbol, cublasStatus_t* status) {
  if (lrc == opencuda::kernels::kGemmNoContext) {
    return false;
  }
  NoteShmLocal(type_fam);
  opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
  if (lrc == 0) {
    *status = CUBLAS_STATUS_SUCCESS;
    return true;
  }
  NoteShmReject(kRDriverLaunch);
  *status = MapDriverErrorToCublasStatus(lrc);
  return true;
}

// ── symm/hemm 本地核心（v2 / _v2_64 / v1 共用）──────────────────────────────────
// is_v2=false（v1）：跳过 ①（无 handle）与 ⑧⑨（alpha/beta 传值 → 指针模式无关；
// 默认流）。herm：0 = symm；1 = hemm。
bool TryLocalSymmHemm(cublasHandle_t handle, bool is_v2, int side, int uplo, int64_t m, int64_t n,
                      const void* alpha, const void* A, int64_t lda, const void* B, int64_t ldb,
                      const void* beta, void* C, int64_t ldc, SymmHemmType type, int type_fam,
                      const char* symbol, int herm, cublasStatus_t* status) {
  // ① handle 非空（仅 v2；官方 NULL handle rc=1 不崩 → 交给官方）。
  if (is_v2 && handle == nullptr) {
    NoteShmReject(kRNullHandle);
    return false;
  }
  // ② 指针非空（官方：alpha/beta/C NULL rc=7 同步拒；A/B NULL rc=0 + 异步 fault 700
  //    → 转发忠实）。
  if (alpha == nullptr || beta == nullptr || A == nullptr || B == nullptr || C == nullptr) {
    NoteShmReject(kRNullPointer);
    return false;
  }
  // ③ side ∈ {L, R}。
  if (side < 0) {
    NoteShmReject(kRSideInvalid);
    return false;
  }
  // ④ uplo ∈ {L, U}（FULL/非法 → 官方 rc=7 XERBLA）。
  if (uplo < 0) {
    NoteShmReject(kRUploInvalid);
    return false;
  }
  // ⑤ 维度为正（m/n=0 官方 rc=0 no-op；<0 官方 rc=7 → 转发）。
  if (m <= 0 || n <= 0) {
    NoteShmReject(kRShapeNonPositive);
    return false;
  }
  // ⑥ 前导维够（side=L lda≥m / side=R lda≥n；ldb≥m；ldc≥m；官方 rc=7「param 7/9/12」）。
  const int64_t lda_min = (side == 0) ? m : n;
  if (lda < lda_min || ldb < m || ldc < m) {
    NoteShmReject(kRLeadingDim);
    return false;
  }
  // ⑦ 维度上限 + A/B/C 跨度 ≤ INT32_MAX。
  if (m > kMaxDimension || n > kMaxDimension || lda > kMaxDimension ||
      ldb > kMaxDimension || ldc > kMaxDimension) {
    NoteShmReject(kRDimTooLarge);
    return false;
  }
  const int64_t kDim = (side == 0) ? m : n;
  if ((kDim - 1) * lda + kDim > kMaxDimension) {
    NoteShmReject(kRDimTooLarge);
    return false;
  }
  if ((n - 1) * ldb + m > kMaxDimension) {
    NoteShmReject(kRDimTooLarge);
    return false;
  }
  if ((n - 1) * ldc + m > kMaxDimension) {
    NoteShmReject(kRDimTooLarge);
    return false;
  }
  // ⑧ pointer mode == HOST（仅 v2；DEVICE → 转发 = hybrid 正常面）。
  //    v1 alpha/beta 传值 → 指针模式无关（沿 trsm/trsv 先例）。
  if (is_v2 && !CheckPointerModeHostShm(handle)) {
    return false;
  }
  // ⑨ stream（仅 v2）。⚠ **无 in-place 拒绝**（C 既读既写是固有模式；内核逐元素
  //    先读后写天然安全 —— 单线程无竞态）。
  CUstream stream = nullptr;
  if (is_v2) {
    if (!ResolveStream(handle, &stream)) {
      NoteShmReject(kRStream);
      return false;
    }
  }
  // ⑩ C==A / C==B 混叠（官方静默损坏 —— alias 探针 relerr 0.12~0.55 → 转发忠实，
  //    getri/trsm 先例）。部分重叠/偏移混叠不检测（沿 trsm 同款限制）。
  if (C == A || C == B) {
    NoteShmReject(kRAliasing);
    return false;
  }

  opencuda::kernels::SymmHemmProblem p;
  p.a = A;
  p.b = B;
  p.c = C;  // 既读（βC）既写（输出）—— 内核逐元素先读后写
  p.alpha = alpha;  // host 指针（启动器按类型解引用；pointer mode HOST 已确认 / v1 传值栈地址）
  p.beta = beta;    // 同上
  p.m = static_cast<int>(m);
  p.n = static_cast<int>(n);
  p.lda = static_cast<int>(lda);
  p.ldb = static_cast<int>(ldb);
  p.ldc = static_cast<int>(ldc);
  p.side = side;
  p.uplo = uplo;
  p.herm = herm;
  p.stream = stream;
  const int lrc = opencuda::kernels::LaunchSymmHemm(type, p);
  return FinishShmLocal(lrc, type_fam, symbol, status);
}

// ── v1 本地核心（char 已归一化、无 handle、alpha/beta 传值栈地址、默认流）──────────
// 返回 true → 本地路径完结（v1 无返回值；成功或启动失败都不再转发）；
// false → 转发官方 v1（官方自己面对；v1 不毒化已探针实证，但单测仍用 CPU 参照）。
bool TryLocalSymmHemmV1(int side, int uplo, int m, int n, const void* alpha, const void* A,
                        int64_t lda, const void* B, int64_t ldb, const void* beta, void* C,
                        int64_t ldc, SymmHemmType type, int type_fam, const char* symbol, int herm) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  return TryLocalSymmHemm(nullptr, false, side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc,
                          type, type_fam, symbol, herm, &status);
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// symm _v2（4 个）—— 强定义写在一行（gen_forwarders 自动剔除弱桩）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSsymm_v2(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, int m, int n, const float* alpha, const float* A, int lda, const float* B, int ldb, const float* beta, float* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSymmHemm(handle, true, NormalizeSide(side), NormalizeUplo(uplo), m, n, alpha, A, lda, B, ldb, beta, C, ldc, SymmHemmType::kF32, opencuda::cublas::kShmTS, "cublasSsymm_v2", 0, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SsymmV2Fn>("cublas", "cublasSsymm_v2", handle, side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" cublasStatus_t cublasDsymm_v2(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, int m, int n, const double* alpha, const double* A, int lda, const double* B, int ldb, const double* beta, double* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSymmHemm(handle, true, NormalizeSide(side), NormalizeUplo(uplo), m, n, alpha, A, lda, B, ldb, beta, C, ldc, SymmHemmType::kF64, opencuda::cublas::kShmTD, "cublasDsymm_v2", 0, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DsymmV2Fn>("cublas", "cublasDsymm_v2", handle, side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" cublasStatus_t cublasCsymm_v2(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, int m, int n, const cuComplex* alpha, const cuComplex* A, int lda, const cuComplex* B, int ldb, const cuComplex* beta, cuComplex* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSymmHemm(handle, true, NormalizeSide(side), NormalizeUplo(uplo), m, n, alpha, A, lda, B, ldb, beta, C, ldc, SymmHemmType::kC32, opencuda::cublas::kShmTC, "cublasCsymm_v2", 0, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CsymmV2Fn>("cublas", "cublasCsymm_v2", handle, side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" cublasStatus_t cublasZsymm_v2(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, int m, int n, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int lda, const cuDoubleComplex* B, int ldb, const cuDoubleComplex* beta, cuDoubleComplex* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSymmHemm(handle, true, NormalizeSide(side), NormalizeUplo(uplo), m, n, alpha, A, lda, B, ldb, beta, C, ldc, SymmHemmType::kZ64, opencuda::cublas::kShmTZ, "cublasZsymm_v2", 0, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZsymmV2Fn>("cublas", "cublasZsymm_v2", handle, side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// symm _v2_64（4 个；int64 维度 → ⑦ 范围检查）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSsymm_v2_64(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, int64_t m, int64_t n, const float* alpha, const float* A, int64_t lda, const float* B, int64_t ldb, const float* beta, float* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSymmHemm(handle, true, NormalizeSide(side), NormalizeUplo(uplo), m, n, alpha, A, lda, B, ldb, beta, C, ldc, SymmHemmType::kF32, opencuda::cublas::kShmTS, "cublasSsymm_v2_64", 0, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Ssymm64Fn>("cublas", "cublasSsymm_v2_64", handle, side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" cublasStatus_t cublasDsymm_v2_64(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, int64_t m, int64_t n, const double* alpha, const double* A, int64_t lda, const double* B, int64_t ldb, const double* beta, double* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSymmHemm(handle, true, NormalizeSide(side), NormalizeUplo(uplo), m, n, alpha, A, lda, B, ldb, beta, C, ldc, SymmHemmType::kF64, opencuda::cublas::kShmTD, "cublasDsymm_v2_64", 0, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Dsymm64Fn>("cublas", "cublasDsymm_v2_64", handle, side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" cublasStatus_t cublasCsymm_v2_64(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, int64_t m, int64_t n, const cuComplex* alpha, const cuComplex* A, int64_t lda, const cuComplex* B, int64_t ldb, const cuComplex* beta, cuComplex* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSymmHemm(handle, true, NormalizeSide(side), NormalizeUplo(uplo), m, n, alpha, A, lda, B, ldb, beta, C, ldc, SymmHemmType::kC32, opencuda::cublas::kShmTC, "cublasCsymm_v2_64", 0, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Csymm64Fn>("cublas", "cublasCsymm_v2_64", handle, side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" cublasStatus_t cublasZsymm_v2_64(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, int64_t m, int64_t n, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int64_t lda, const cuDoubleComplex* B, int64_t ldb, const cuDoubleComplex* beta, cuDoubleComplex* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSymmHemm(handle, true, NormalizeSide(side), NormalizeUplo(uplo), m, n, alpha, A, lda, B, ldb, beta, C, ldc, SymmHemmType::kZ64, opencuda::cublas::kShmTZ, "cublasZsymm_v2_64", 0, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zsymm64Fn>("cublas", "cublasZsymm_v2_64", handle, side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// hemm _v2（2 个；复数专属 —— 共轭镜像 + 对角虚部忽略）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasChemm_v2(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, int m, int n, const cuComplex* alpha, const cuComplex* A, int lda, const cuComplex* B, int ldb, const cuComplex* beta, cuComplex* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSymmHemm(handle, true, NormalizeSide(side), NormalizeUplo(uplo), m, n, alpha, A, lda, B, ldb, beta, C, ldc, SymmHemmType::kC32, opencuda::cublas::kShmTC, "cublasChemm_v2", 1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ChemmV2Fn>("cublas", "cublasChemm_v2", handle, side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" cublasStatus_t cublasZhemm_v2(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, int m, int n, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int lda, const cuDoubleComplex* B, int ldb, const cuDoubleComplex* beta, cuDoubleComplex* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSymmHemm(handle, true, NormalizeSide(side), NormalizeUplo(uplo), m, n, alpha, A, lda, B, ldb, beta, C, ldc, SymmHemmType::kZ64, opencuda::cublas::kShmTZ, "cublasZhemm_v2", 1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZhemmV2Fn>("cublas", "cublasZhemm_v2", handle, side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// hemm _v2_64（2 个；int64 维度）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasChemm_v2_64(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, int64_t m, int64_t n, const cuComplex* alpha, const cuComplex* A, int64_t lda, const cuComplex* B, int64_t ldb, const cuComplex* beta, cuComplex* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSymmHemm(handle, true, NormalizeSide(side), NormalizeUplo(uplo), m, n, alpha, A, lda, B, ldb, beta, C, ldc, SymmHemmType::kC32, opencuda::cublas::kShmTC, "cublasChemm_v2_64", 1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Chemm64Fn>("cublas", "cublasChemm_v2_64", handle, side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" cublasStatus_t cublasZhemm_v2_64(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, int64_t m, int64_t n, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int64_t lda, const cuDoubleComplex* B, int64_t ldb, const cuDoubleComplex* beta, cuDoubleComplex* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSymmHemm(handle, true, NormalizeSide(side), NormalizeUplo(uplo), m, n, alpha, A, lda, B, ldb, beta, C, ldc, SymmHemmType::kZ64, opencuda::cublas::kShmTZ, "cublasZhemm_v2_64", 1, &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zhemm64Fn>("cublas", "cublasZhemm_v2_64", handle, side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// v1 legacy（6 个）—— 无 handle、char side/uplo、**alpha/beta 传值**、默认流、
// void 返回。准入失败 → 转发官方 v1（官方自己面对；v1 不毒化已探针实证）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" void cublasSsymm(char side, char uplo, int m, int n, float alpha, const float* A, int lda, const float* B, int ldb, float beta, float* C, int ldc) {
  if (TryLocalSymmHemmV1(NormalizeSideChar(side), NormalizeUploChar(uplo), m, n, &alpha, A, lda, B, ldb, &beta, C, ldc, SymmHemmType::kF32, opencuda::cublas::kShmTS, "cublasSsymm", 0)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<SsymmV1Fn>("cublas", "cublasSsymm", side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" void cublasDsymm(char side, char uplo, int m, int n, double alpha, const double* A, int lda, const double* B, int ldb, double beta, double* C, int ldc) {
  if (TryLocalSymmHemmV1(NormalizeSideChar(side), NormalizeUploChar(uplo), m, n, &alpha, A, lda, B, ldb, &beta, C, ldc, SymmHemmType::kF64, opencuda::cublas::kShmTD, "cublasDsymm", 0)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<DsymmV1Fn>("cublas", "cublasDsymm", side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" void cublasCsymm(char side, char uplo, int m, int n, cuComplex alpha, const cuComplex* A, int lda, const cuComplex* B, int ldb, cuComplex beta, cuComplex* C, int ldc) {
  if (TryLocalSymmHemmV1(NormalizeSideChar(side), NormalizeUploChar(uplo), m, n, &alpha, A, lda, B, ldb, &beta, C, ldc, SymmHemmType::kC32, opencuda::cublas::kShmTC, "cublasCsymm", 0)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<CsymmV1Fn>("cublas", "cublasCsymm", side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" void cublasZsymm(char side, char uplo, int m, int n, cuDoubleComplex alpha, const cuDoubleComplex* A, int lda, const cuDoubleComplex* B, int ldb, cuDoubleComplex beta, cuDoubleComplex* C, int ldc) {
  if (TryLocalSymmHemmV1(NormalizeSideChar(side), NormalizeUploChar(uplo), m, n, &alpha, A, lda, B, ldb, &beta, C, ldc, SymmHemmType::kZ64, opencuda::cublas::kShmTZ, "cublasZsymm", 0)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ZsymmV1Fn>("cublas", "cublasZsymm", side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" void cublasChemm(char side, char uplo, int m, int n, cuComplex alpha, const cuComplex* A, int lda, const cuComplex* B, int ldb, cuComplex beta, cuComplex* C, int ldc) {
  if (TryLocalSymmHemmV1(NormalizeSideChar(side), NormalizeUploChar(uplo), m, n, &alpha, A, lda, B, ldb, &beta, C, ldc, SymmHemmType::kC32, opencuda::cublas::kShmTC, "cublasChemm", 1)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ChemmV1Fn>("cublas", "cublasChemm", side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
}

extern "C" void cublasZhemm(char side, char uplo, int m, int n, cuDoubleComplex alpha, const cuDoubleComplex* A, int lda, const cuDoubleComplex* B, int ldb, cuDoubleComplex beta, cuDoubleComplex* C, int ldc) {
  if (TryLocalSymmHemmV1(NormalizeSideChar(side), NormalizeUploChar(uplo), m, n, &alpha, A, lda, B, ldb, &beta, C, ldc, SymmHemmType::kZ64, opencuda::cublas::kShmTZ, "cublasZhemm", 1)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ZhemmV1Fn>("cublas", "cublasZhemm", side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
}

// ── 对外观测钩子（opencuda_cublas_symmhemm_* → 被 cublas 产物 hook_patterns
//    导出；零行为变化）──────────────────────────────────────────────────────────

// symm/hemm 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_symmhemm_local_count(void) {
  opencuda::cublas::ShmStats& stats = opencuda::cublas::ShmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local;
}
// S 类型本地路径累计次数（仅 symm 贡献）。
extern "C" unsigned long long opencuda_cublas_symmhemm_s_local_count(void) {
  opencuda::cublas::ShmStats& stats = opencuda::cublas::ShmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.s_local;
}
// D 类型本地路径累计次数（仅 symm 贡献）。
extern "C" unsigned long long opencuda_cublas_symmhemm_d_local_count(void) {
  opencuda::cublas::ShmStats& stats = opencuda::cublas::ShmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.d_local;
}
// C 类型本地路径累计次数（symm + hemm 贡献）。
extern "C" unsigned long long opencuda_cublas_symmhemm_c_local_count(void) {
  opencuda::cublas::ShmStats& stats = opencuda::cublas::ShmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.c_local;
}
// Z 类型本地路径累计次数（symm + hemm 贡献）。
extern "C" unsigned long long opencuda_cublas_symmhemm_z_local_count(void) {
  opencuda::cublas::ShmStats& stats = opencuda::cublas::ShmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.z_local;
}
// 某个准入拒绝原因的累计次数。reason 越界返回 0。
extern "C" unsigned long long opencuda_cublas_symmhemm_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kShmRejectReasonCount) {
    return 0;
  }
  opencuda::cublas::ShmStats& stats = opencuda::cublas::ShmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}
// 一行摘要（「name=count;...;local=N」）。返回内部缓冲指针（调用方不得保存/跨线程）。
extern "C" const char* opencuda_cublas_symmhemm_reject_summary(void) {
  opencuda::cublas::ShmStats& stats = opencuda::cublas::ShmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}
// 清空全部准入计数与摘要（单测/差分每个用例开始前调用）。
extern "C" void opencuda_cublas_symmhemm_admit_reset_stats(void) {
  opencuda::cublas::ShmStats& stats = opencuda::cublas::ShmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kShmRejectReasonCount; ++reason) {
    stats.reject[static_cast<size_t>(reason)] = 0;
  }
  stats.local = 0;
  stats.s_local = 0;
  stats.d_local = 0;
  stats.c_local = 0;
  stats.z_local = 0;
  stats.summary.clear();
}
