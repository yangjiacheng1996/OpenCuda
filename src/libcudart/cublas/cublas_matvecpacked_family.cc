// OpenCuda · cuBLAS · 经典 **matvec packed/banded 族**（tbmv 三角 band / tpmv packed
// 三角 / sbmv 对称 band / hbmv Hermitian band / hemv Hermitian 满矩阵 × {v1 base,
// _v2, _v2_64} —— 42 个强定义）
//
// 任务：T-cublas-v1-l2-matvec-packed · SA-0122（阶段 1 收官批：V1 L2 matvec packed/banded 42）
//
// ── 本文件负责的符号（full_surface W 行实核 42 个）──────────────────────────────
//
//   tbmv 12：cublas{S,D,C,Z}tbmv{,_v2,_v2_64}（**无 alpha/beta** —— x := op(A)·x
//     in-place；签名异于 symv/gbmv：有 uplo/trans/diag/k/lda，无标量）。
//   tpmv 12：cublas{S,D,C,Z}tpmv{,_v2,_v2_64}（**无 alpha/beta**，packed 三角 ——
//     无 k/lda 参数）。
//   sbmv 6：cublas{S,D}sbmv{,_v2,_v2_64}（对称 band；C/Z 的 v1 base 不在 W 面）。
//   hbmv 6：cublas{C,Z}hbmv{,_v2,_v2_64}（Hermitian band）。
//   hemv 6：cublas{C,Z}hemv{,_v2,_v2_64}（Hermitian **满矩阵** lda≥max(1,n) ——
//     **非 packed/band**！文档 §2.6.17 + 头文件实核；无 k 参数）。
//
// ── 语义与实现方式（全部探针钉死，2026-12-10，~/sa0122/probe/ + out/）──────────
//
//   **本地路径 = 新内核 matvec_packed_kernel.cu**（18 入口）。任务书 §二「GEMM
//   映射表达不了 packed/banded 存储」的复核结论：**成立**（band/packed 格式特异
//   存储 GEMM 读满矩阵/满列表达不了 → 新内核；红线 B 授权）。
//
//   **⚠ 任务书「packed」标签复核（SA-0122 §3 决策#0）**：只有 tpmv 是真 packed；
//   tbmv/sbmv/hbmv = strided band（lda ≥ k+1）；hemv = 满矩阵（lda ≥ max(1,n)）。
//   五族的实现方式统一为新内核（格式特异存储一致地 GEMM 表达不了）。
//
//   tbmv（uplo, trans, diag, n, k, A lda≥k+1, x, incx）—— x := op(A)·x **in-place**：
//     band 存储（文档 §2.6.11 + 脉冲探针）：uplo=L → slot=(i-j)+j·lda，band
//     0≤i-j≤k；uplo=U → slot=k+(i-j)+j·lda，band -k≤i-j≤0。trans N/T（C 转发）；
//     diag UNIT → 对角系数 1。**无标量 → 无状态机**；in-place → scratch 两阶段
//     （copy x→g_matvec_pb_scratch + compute 读 scratch 写 x；n ≤ 262144）。
//   tpmv（uplo, trans, diag, n, AP, x, incx）—— 同上，packed 存储 = LAPACK 0-based
//     （文档 §2.6.13 公式乱码 → 脉冲探针金标准 60/60）：L → i+j(2n-j-1)/2（i≥j）；
//     U → j(j+1)/2+i（i≤j）。
//   sbmv（uplo, n, k, alpha, A lda≥k+1, x, beta, y）—— y = alpha·A·x + beta·y：
//     band 布局同 tbmv；**对称无共轭**：A(i,j) = 带内存储 / 带外镜像 stored(j,i)。
//   hbmv（uplo, n, k, alpha, A lda≥k+1, x, beta, y；C/Z）—— Hermitian band：
//     band 布局同 sbmv；带外 = **conj**(stored(j,i))；**对角虚部强制 0**
//     （4 假设模型对照钉死：conj_mirror=1 ∧ diag_zero=1 唯一命中）。
//   hemv（uplo, n, alpha, A **lda≥max(1,n)** 满矩阵, x, beta, y；C/Z）—— Hermitian
//     满矩阵：只读 uplo 三角；三角外 = conj(stored(j,i))；对角虚部强制 0。
//
//   **状态机（逐族探针钉死 —— sbmv/hbmv/hemv 三族一致 = symv 风格；SA-0122 §3）**：
//   alpha==0 **也恒读 A/x**（0·NaN 传播）；beta==0 不读 y；a0b0（clean）→ y=0。
//   **与 gbmv（a0∧b1 不读 A/x）不同！与 symv（SA-0120）相同！** tbmv/tpmv 无标量。
//   内核逐族复刻（MatvecPbSbmvBody/HbmvBody/HemvBody acc 恒计算 + epilogue
//   beta≠0 才读 y）→ observable 逐组合单测断言。
//
//   **容差口径**（matvec = BLAS-2 惯例，沿 SA-0120/0121）：探针实测裕量 tbmv S
//   3.5e-8 / C 7.5e-9；tpmv S 3.4e-8；sbmv S 5.8e-8 / D 0；hbmv C 4.0e-8 / Z 0；
//   hemv C 3.4e-8 / Z 0 → 单测容差 fp32 rtol=1e-5（≥15×）/ fp64 rtol=1e-10；
//   复数对照必须容差（SA-0118 坑#2）；跨运行自洽 = 本地固定序逐位一致（det ×5
//   族 5/5 进程逐位稳定）。
//
// ── 准入（拒绝即计数 + 转发；原因枚举见 cublas_matvecpacked_stats.h）──────────────
//
//   ① handle 非空（仅 v2；五族官方 NULL handle 都 rc=1 不崩 —— 逐族探针）
//   ② 指针非空（**五族 rc 逐族不同**：tbmv/tpmv/hbmv rc=0 毒化 / sbmv 混合 /
//     hemv rc=7 校验 —— 全部转发；NULL 数据指针绝不进共享套件）
//   ③ uplo ∈ {L, U}（五族；含 FULL=2/非法 → 官方 rc=7 XERBLA）
//   ④ trans ∈ {N, T}（tbmv/tpmv；复数 C=共轭转置内核不表达 → 转发；实数 C 沿
//     SA-0021 先例转发；非法枚举官方 rc=7）
//   ⑤ diag ∈ {NON_UNIT, UNIT}（tbmv/tpmv；cuBLAS 无 'D'；非法官方 rc=7）
//   ⑥ 维度为正（n>0；官方 n=0 rc=0 no-op / 负维 rc=7）
//   ⑦ k ≥ 0（tbmv/sbmv/hbmv；tpmv/hemv 无 k；官方 k<0 rc=7）
//   ⑧ incx==1（sbmv/hbmv/hemv 还查 incy==1；**官方 inc≠1 rc=0 且正确计算** ——
//     与 matvec std 族的 no-op 不同！incx=0 官方 rc=7）
//   ⑨ lda 够（tbmv/sbmv/hbmv lda≥k+1；hemv lda≥n；官方不足 rc=7）
//   ⑩ 维度 ≤ INT32_MAX 且 A 跨度 ≤ INT32_MAX（tbmv/tpmv 还查 n ≤ 262144 scratch
//     容量；_64 变体超位 → 转发）
//   ⑪ x != y（sbmv/hbmv/hemv；官方 rc=0 接受但本地 block-per-output 内核有跨
//     block 竞态 → 转发；tbmv/tpmv 无此条 —— in-place 固有，scratch 支持）
//   ⑫ 指针模式 == HOST（sbmv/hbmv/hemv v2；DEVICE → d3 政策转发；tbmv/tpmv 无
//     标量不查 —— DEVICE 模式也本地）
//   ⑬ stream 可解析（v2 公开 getter；v1 = 默认流）
//   无当前上下文（启动器 kGemmNoContext）→ 转发放行、**不计原因**（沿先例）；
//   **启动中途失败 → 绝不转发**（driver_launch 计数；tbmv/tpmv copy 成功 +
//   compute 失败 → copy 已入队 → 同样绝不转发）。
//
// ── v1 base（14 个：4×tbmv + 4×tpmv + 2×sbmv + 2×hbmv + 2×hemv）────────────────
//
//   char 参数（cublas.h 实证）：uplo 'l'/'L'/'u'/'U'；trans 'n'/'N'/'t'/'T'
//   （复数 'c' = 共轭 → 转发）；diag 'n'/'N'/'u'/'U'（'d'/'D' → 官方 XERBLA
//   no-op → 转发）。alpha/beta **传值**（sbmv/hbmv/hemv）→ 栈局部地址（恒 HOST
//   语义）。无 handle/指针模式/默认流。**官方 v1 毒化共享堆到堆损坏级**（v1_hemv
//   → malloc corrupted → abort RC=134 —— SA-0122 新证据）→ 单测不调官方 v1
//   （CPU 参照）；v1 本地路径 = 内核异步（v1sync2 先例）。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D）：42 个符号全部由 libcublas.so.13 导出（full_surface 实核）；
// libcublasLt 不导出 → 库标识 = "cublas"。钩子 opencuda_cublas_matvecpacked_* 只
// 出现在本产物（carriers hook_patterns ["opencuda_cublas_*"] 覆盖）。
//
// ── 签名陷阱与注释风格（SA-0097/0105/0111~0121 同款纪律）──────────────────────
//
//   * 兜底转发一律**显式 typedef**（42 个 Fn 手写，逐字对齐 cublas_api.h /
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
#include "kernels/matvec_packed_launcher.h"
#include "libcudart/cublas/cublas_matvecpacked_stats.h"
#include "libcudart/cublas/cublas_typed_gemm_common.h"  // ResolveStream / MapDriverErrorToCublasStatus（只 include 不改）

namespace {

using opencuda::cublas::NoteMatvecPbLocal;
using opencuda::cublas::NoteMatvecPbReject;
using opencuda::kernels::MatvecPbBandProblem;
using opencuda::kernels::MatvecPbHemvProblem;
using opencuda::kernels::MatvecPbTriProblem;
using opencuda::kernels::MatvecPbType;

// 拒绝原因短名（枚举在 cublas_matvecpacked_stats.h；顺序 = 检查顺序）。
constexpr int kRNullHandle = opencuda::cublas::kMatvecPbRejectNullHandle;
constexpr int kRNullPointer = opencuda::cublas::kMatvecPbRejectNullPointer;
constexpr int kRUploInvalid = opencuda::cublas::kMatvecPbRejectUploInvalid;
constexpr int kRTransUnsupported = opencuda::cublas::kMatvecPbRejectTransUnsupported;
constexpr int kRDiagInvalid = opencuda::cublas::kMatvecPbRejectDiagInvalid;
constexpr int kRShapeNonPositive = opencuda::cublas::kMatvecPbRejectShapeNonPositive;
constexpr int kRIncNotOne = opencuda::cublas::kMatvecPbRejectIncNotOne;
constexpr int kRBandInvalid = opencuda::cublas::kMatvecPbRejectBandInvalid;
constexpr int kRLeadingDim = opencuda::cublas::kMatvecPbRejectLeadingDim;
constexpr int kRDimTooLarge = opencuda::cublas::kMatvecPbRejectDimTooLarge;
constexpr int kRAlias = opencuda::cublas::kMatvecPbRejectAlias;
constexpr int kRDeviceMode = opencuda::cublas::kMatvecPbRejectDeviceMode;
constexpr int kRStream = opencuda::cublas::kMatvecPbRejectStream;
constexpr int kRDriverLaunch = opencuda::cublas::kMatvecPbRejectDriverLaunch;

using opencuda::cublas::typedgemm::MapDriverErrorToCublasStatus;
using opencuda::cublas::typedgemm::ResolveStream;

// ── 42 个官方签名的显式 typedef（逐字对齐 cublas_api.h / cublas.h）──────────────
// tbmv v2（4）/ _v2_64（4）—— 无 alpha/beta。
using StbmvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, int, const float*, int, float*, int);
using DtbmvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, int, const double*, int, double*, int);
using CtbmvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, int, const cuComplex*, int, cuComplex*, int);
using ZtbmvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, int, const cuDoubleComplex*, int, cuDoubleComplex*, int);
using Stbmv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, int64_t, const float*, int64_t, float*, int64_t);
using Dtbmv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, int64_t, const double*, int64_t, double*, int64_t);
using Ctbmv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, int64_t, const cuComplex*, int64_t, cuComplex*, int64_t);
using Ztbmv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, int64_t, const cuDoubleComplex*, int64_t, cuDoubleComplex*, int64_t);
// tpmv v2（4）/ _v2_64（4）—— 无 alpha/beta、无 k/lda。
using StpmvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, const float*, float*, int);
using DtpmvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, const double*, double*, int);
using CtpmvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, const cuComplex*, cuComplex*, int);
using ZtpmvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, const cuDoubleComplex*, cuDoubleComplex*, int);
using Stpmv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, const float*, float*, int64_t);
using Dtpmv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, const double*, double*, int64_t);
using Ctpmv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, const cuComplex*, cuComplex*, int64_t);
using Ztpmv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, const cuDoubleComplex*, cuDoubleComplex*, int64_t);
// sbmv v2（2）/ _v2_64（2）。
using SsbmvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, int, const float*, const float*, int, const float*, int, const float*, float*, int);
using DsbmvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, int, const double*, const double*, int, const double*, int, const double*, double*, int);
using Ssbmv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, int64_t, const float*, const float*, int64_t, const float*, int64_t, const float*, float*, int64_t);
using Dsbmv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, int64_t, const double*, const double*, int64_t, const double*, int64_t, const double*, double*, int64_t);
// hbmv v2（2）/ _v2_64（2）。
using ChbmvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, int, const cuComplex*, const cuComplex*, int, const cuComplex*, int, const cuComplex*, cuComplex*, int);
using ZhbmvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, int, const cuDoubleComplex*, const cuDoubleComplex*, int, const cuDoubleComplex*, int, const cuDoubleComplex*, cuDoubleComplex*, int);
using Chbmv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, int64_t, const cuComplex*, const cuComplex*, int64_t, const cuComplex*, int64_t, const cuComplex*, cuComplex*, int64_t);
using Zhbmv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, int64_t, const cuDoubleComplex*, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, cuDoubleComplex*, int64_t);
// hemv v2（2）/ _v2_64（2）—— 无 k（满矩阵）。
using ChemvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const cuComplex*, const cuComplex*, int, const cuComplex*, int, const cuComplex*, cuComplex*, int);
using ZhemvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const cuDoubleComplex*, const cuDoubleComplex*, int, const cuDoubleComplex*, int, const cuDoubleComplex*, cuDoubleComplex*, int);
using Chemv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const cuComplex*, const cuComplex*, int64_t, const cuComplex*, int64_t, const cuComplex*, cuComplex*, int64_t);
using Zhemv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const cuDoubleComplex*, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, cuDoubleComplex*, int64_t);
// v1 base（14；cublas.h：char 参数、alpha/beta 传值、无 handle、void 返回）。
using StbmvV1Fn = void (*)(char, char, char, int, int, const float*, int, float*, int);
using DtbmvV1Fn = void (*)(char, char, char, int, int, const double*, int, double*, int);
using CtbmvV1Fn = void (*)(char, char, char, int, int, const cuComplex*, int, cuComplex*, int);
using ZtbmvV1Fn = void (*)(char, char, char, int, int, const cuDoubleComplex*, int, cuDoubleComplex*, int);
using StpmvV1Fn = void (*)(char, char, char, int, const float*, float*, int);
using DtpmvV1Fn = void (*)(char, char, char, int, const double*, double*, int);
using CtpmvV1Fn = void (*)(char, char, char, int, const cuComplex*, cuComplex*, int);
using ZtpmvV1Fn = void (*)(char, char, char, int, const cuDoubleComplex*, cuDoubleComplex*, int);
using SsbmvV1Fn = void (*)(char, int, int, float, const float*, int, const float*, int, float, float*, int);
using DsbmvV1Fn = void (*)(char, int, int, double, const double*, int, const double*, int, double, double*, int);
using ChbmvV1Fn = void (*)(char, int, int, cuComplex, const cuComplex*, int, const cuComplex*, int, cuComplex, cuComplex*, int);
using ZhbmvV1Fn = void (*)(char, int, int, cuDoubleComplex, const cuDoubleComplex*, int, const cuDoubleComplex*, int, cuDoubleComplex, cuDoubleComplex*, int);
using ChemvV1Fn = void (*)(char, int, cuComplex, const cuComplex*, int, const cuComplex*, int, cuComplex, cuComplex*, int);
using ZhemvV1Fn = void (*)(char, int, cuDoubleComplex, const cuDoubleComplex*, int, const cuDoubleComplex*, int, cuDoubleComplex, cuDoubleComplex*, int);

// ── 归一化（枚举/char → 内核整数；-1 = 转发）──────────────────────────────────
inline int NormalizeUplo(cublasFillMode_t uplo) {
  if (uplo == CUBLAS_FILL_MODE_LOWER) return 0;
  if (uplo == CUBLAS_FILL_MODE_UPPER) return 1;
  return -1;  // FULL=2 / 非法 → 官方 rc=7 XERBLA（五族都校验）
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
  return -1;  // 'd'/'D' → 官方 XERBLA no-op（SA-0120 坑#4 同款）
}

// ── 共用准入元素 ──────────────────────────────────────────────────────────────

// 指针模式必须 HOST（sbmv/hbmv/hemv；DEVICE → 转发，d3 政策）。getter 缺失 →
// stream 计数（沿 SA-0117/0118：环境/句柄基础设施问题归 stream）。
inline bool CheckMatvecPbPointerModeHost(cublasHandle_t handle) {
  using GetPointerModeFn = decltype(&::cublasGetPointerMode_v2);
  GetPointerModeFn get_pointer_mode =
      opencuda::forward::ResolveAs<GetPointerModeFn>("cublasGetPointerMode_v2", "cublas");
  if (get_pointer_mode == nullptr) {
    NoteMatvecPbReject(kRStream);
    return false;
  }
  cublasPointerMode_t pointer_mode = CUBLAS_POINTER_MODE_DEVICE;
  if (get_pointer_mode(handle, &pointer_mode) != CUBLAS_STATUS_SUCCESS) {
    NoteMatvecPbReject(kRStream);
    return false;
  }
  if (pointer_mode != CUBLAS_POINTER_MODE_HOST) {
    NoteMatvecPbReject(kRDeviceMode);
    return false;
  }
  return true;
}

// 维度上限：每参数 ≤ INT32_MAX 且 A 跨度 ≤ INT32_MAX（内核参数 int32；跨度检查
// 让「每参数都合法但乘积超 int32」的组合也转发 —— 内核 int 索引 UB 防线）。
constexpr int64_t kMaxPbDimension = 2147483647LL;

// 单阶段本地启动收尾（sbmv/hbmv/hemv）：
//   kGemmNoContext → false（一批都没启动 → 上层转发放行，不计原因）；
//   0 / 其他       → true（计数 local；成功 SUCCESS / 失败映射、绝不转发）。
bool FinishMatvecPbLocal(int lrc, int family, int type_fam, const char* symbol,
                         cublasStatus_t* status) {
  if (lrc == opencuda::kernels::kGemmNoContext) {
    return false;
  }
  NoteMatvecPbLocal(family, type_fam);
  opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
  if (lrc == 0) {
    *status = CUBLAS_STATUS_SUCCESS;
    return true;
  }
  NoteMatvecPbReject(kRDriverLaunch);
  *status = MapDriverErrorToCublasStatus(lrc);
  return true;
}

// tbmv/tpmv 两阶段收尾：copy 的 kGemmNoContext → false（未入队 → 转发放行）；
// copy 失败 / compute 任何非 0（含 copy 成功后）→ driver_launch 计数 + 映射、
// **绝不转发**（copy 可能已入队）。
bool FinishMatvecPbTriLocal(int lrc_copy, int lrc_compute, int family, int type_fam,
                            const char* symbol, cublasStatus_t* status) {
  if (lrc_copy == opencuda::kernels::kGemmNoContext) {
    return false;
  }
  if (lrc_copy != 0 || lrc_compute != 0) {
    NoteMatvecPbLocal(family, type_fam);
    opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
    NoteMatvecPbReject(kRDriverLaunch);
    *status = MapDriverErrorToCublasStatus(lrc_copy != 0 ? lrc_copy : lrc_compute);
    return true;
  }
  NoteMatvecPbLocal(family, type_fam);
  opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
  *status = CUBLAS_STATUS_SUCCESS;
  return true;
}

// ── tbmv/tpmv 本地核心（base / _v2 / _v2_64 共用）—— 无 alpha/beta；in-place 固有 ──
bool TryLocalTri(cublasHandle_t handle, bool is_v2, int uplo, int trans, int diag, int64_t n,
                 int64_t k, int64_t lda, const void* A, void* x, int64_t incx, int packed,
                 MatvecPbType type, int type_fam, int family, const char* symbol,
                 cublasStatus_t* status) {
  // ① handle 非空（仅 v2）。
  if (is_v2 && handle == nullptr) {
    NoteMatvecPbReject(kRNullHandle);
    return false;
  }
  // ② 指针非空（无 alpha/beta —— 签名就没有；官方 NULL 数据 rc 逐族不同但都转发）。
  if (A == nullptr || x == nullptr) {
    NoteMatvecPbReject(kRNullPointer);
    return false;
  }
  // ③ uplo ∈ {L, U}。
  if (uplo < 0) {
    NoteMatvecPbReject(kRUploInvalid);
    return false;
  }
  // ④ trans ∈ {N, T}（C=共轭转置内核不表达 → 转发；实数 C 沿先例转发）。
  if (trans < 0) {
    NoteMatvecPbReject(kRTransUnsupported);
    return false;
  }
  // ⑤ diag ∈ {NON_UNIT, UNIT}（cuBLAS 无 'D'）。
  if (diag < 0) {
    NoteMatvecPbReject(kRDiagInvalid);
    return false;
  }
  // ⑥ 维度为正。
  if (n <= 0) {
    NoteMatvecPbReject(kRShapeNonPositive);
    return false;
  }
  // ⑦ k ≥ 0（仅 band —— tbmv；tpmv 无 k）。
  if (packed == 0 && k < 0) {
    NoteMatvecPbReject(kRBandInvalid);
    return false;
  }
  // ⑧ incx == 1（官方 inc≠1 rc=0 且正确计算 —— 本地只 inc=1）。
  if (incx != 1) {
    NoteMatvecPbReject(kRIncNotOne);
    return false;
  }
  // ⑨ lda ≥ k+1（仅 band —— tbmv；tpmv 无 lda）。
  if (packed == 0 && lda < k + 1) {
    NoteMatvecPbReject(kRLeadingDim);
    return false;
  }
  // ⑩ 维度上限 + A 跨度 + **scratch 容量**（n ≤ 262144；in-place 两阶段内核的
  //    模块内固定缓冲装不下 → 转发）。
  if (n > kMaxPbDimension || k > kMaxPbDimension || lda > kMaxPbDimension) {
    NoteMatvecPbReject(kRDimTooLarge);
    return false;
  }
  if (packed == 0 && (n - 1) * lda + k + 1 > kMaxPbDimension) {
    NoteMatvecPbReject(kRDimTooLarge);
    return false;
  }
  if (n > opencuda::kernels::kMatvecPbScratchElems) {
    NoteMatvecPbReject(kRDimTooLarge);
    return false;
  }
  // ⑫⑬ stream（仅 v2）。⚠ **无指针模式检查**（无标量 → 指针模式无关；DEVICE
  //    模式也本地）；**无 in-place/alias 检查**（固有模式，scratch 两阶段支持）。
  CUstream stream = nullptr;
  if (is_v2) {
    if (!ResolveStream(handle, &stream)) {
      NoteMatvecPbReject(kRStream);
      return false;
    }
  }

  MatvecPbTriProblem p;
  p.a = A;
  p.x = x;  // 既读既写（内核：copy x→scratch + compute 读 scratch 写 x）
  p.n = static_cast<int>(n);
  p.k = static_cast<int>(k);
  p.lda = static_cast<int>(lda);
  p.uplo = uplo;
  p.trans = trans;
  p.diag = diag;
  p.packed = packed;
  p.stream = stream;
  const int lrc_copy = opencuda::kernels::LaunchMatvecPbTriCopy(type, p);
  if (lrc_copy == opencuda::kernels::kGemmNoContext) {
    return false;  // 未入队 → 转发放行、不计原因。
  }
  int lrc_compute = 0;
  if (lrc_copy == 0) {
    lrc_compute = opencuda::kernels::LaunchMatvecPbTri(type, p);
  }
  return FinishMatvecPbTriLocal(lrc_copy, lrc_compute, family, type_fam, symbol, status);
}

// ── sbmv/hbmv 本地核心（base / _v2 / _v2_64 共用）—— 对称/Hermitian band ──────
bool TryLocalBand(cublasHandle_t handle, bool is_v2, int uplo, int64_t n, int64_t k,
                  const void* alpha, const void* A, int64_t lda, const void* x, int64_t incx,
                  const void* beta, void* y, int64_t incy, MatvecPbType type, int type_fam,
                  int family, const char* symbol, cublasStatus_t* status) {
  // ① handle 非空（仅 v2）。
  if (is_v2 && handle == nullptr) {
    NoteMatvecPbReject(kRNullHandle);
    return false;
  }
  // ② 指针非空（官方 NULL 数据 rc 逐族不同 —— sbmv 混合 / hbmv 毒化；都转发）。
  if (alpha == nullptr || beta == nullptr || A == nullptr || x == nullptr || y == nullptr) {
    NoteMatvecPbReject(kRNullPointer);
    return false;
  }
  // ③ uplo ∈ {L, U}。
  if (uplo < 0) {
    NoteMatvecPbReject(kRUploInvalid);
    return false;
  }
  // ⑥ 维度为正。
  if (n <= 0) {
    NoteMatvecPbReject(kRShapeNonPositive);
    return false;
  }
  // ⑦ k ≥ 0（官方 rc=7）。
  if (k < 0) {
    NoteMatvecPbReject(kRBandInvalid);
    return false;
  }
  // ⑧ incx/incy == 1（官方 inc≠1 rc=0 且正确计算 —— 本地只 inc=1）。
  if (incx != 1 || incy != 1) {
    NoteMatvecPbReject(kRIncNotOne);
    return false;
  }
  // ⑨ lda ≥ k+1（官方 rc=7）。
  if (lda < k + 1) {
    NoteMatvecPbReject(kRLeadingDim);
    return false;
  }
  // ⑩ 维度上限 + A 跨度 (n-1)*lda + k + 1 ≤ INT32_MAX。
  if (n > kMaxPbDimension || k > kMaxPbDimension || lda > kMaxPbDimension) {
    NoteMatvecPbReject(kRDimTooLarge);
    return false;
  }
  if ((n - 1) * lda + k + 1 > kMaxPbDimension) {
    NoteMatvecPbReject(kRDimTooLarge);
    return false;
  }
  // ⑪ x != y（in-place 别名 → 转发；官方 rc=0 接受但本地内核有跨 block 竞态）。
  if (x == y) {
    NoteMatvecPbReject(kRAlias);
    return false;
  }
  // ⑫⑬ 指针模式 HOST + stream（仅 v2）。
  CUstream stream = nullptr;
  if (is_v2) {
    if (!CheckMatvecPbPointerModeHost(handle)) {
      return false;
    }
    if (!ResolveStream(handle, &stream)) {
      NoteMatvecPbReject(kRStream);
      return false;
    }
  }

  MatvecPbBandProblem p;
  p.a = A;
  p.x = x;
  p.y = y;
  p.n = static_cast<int>(n);
  p.k = static_cast<int>(k);
  p.lda = static_cast<int>(lda);
  p.uplo = uplo;
  p.alpha = alpha;
  p.beta = beta;
  p.stream = stream;
  const int lrc = (family == opencuda::cublas::kMatvecPbFamSbmv)
                      ? opencuda::kernels::LaunchMatvecPbSbmv(type, p)
                      : opencuda::kernels::LaunchMatvecPbHbmv(type, p);
  return FinishMatvecPbLocal(lrc, family, type_fam, symbol, status);
}

// ── hemv 本地核心（base / _v2 / _v2_64 共用）—— Hermitian 满矩阵（无 k）────────
bool TryLocalHemv(cublasHandle_t handle, bool is_v2, int uplo, int64_t n, const void* alpha,
                  const void* A, int64_t lda, const void* x, int64_t incx, const void* beta,
                  void* y, int64_t incy, MatvecPbType type, int type_fam, const char* symbol,
                  cublasStatus_t* status) {
  // ① handle 非空（仅 v2）。
  if (is_v2 && handle == nullptr) {
    NoteMatvecPbReject(kRNullHandle);
    return false;
  }
  // ② 指针非空（官方 hemv NULL 数据 rc=7 校验 —— 与 tbmv/sbmv 的 rc=0 不同；转发）。
  if (alpha == nullptr || beta == nullptr || A == nullptr || x == nullptr || y == nullptr) {
    NoteMatvecPbReject(kRNullPointer);
    return false;
  }
  // ③ uplo ∈ {L, U}。
  if (uplo < 0) {
    NoteMatvecPbReject(kRUploInvalid);
    return false;
  }
  // ⑥ 维度为正。
  if (n <= 0) {
    NoteMatvecPbReject(kRShapeNonPositive);
    return false;
  }
  // ⑧ incx/incy == 1。
  if (incx != 1 || incy != 1) {
    NoteMatvecPbReject(kRIncNotOne);
    return false;
  }
  // ⑨ lda ≥ n（满矩阵；n>0 已查 → lda ≥ max(1,n)；官方 rc=7）。
  if (lda < n) {
    NoteMatvecPbReject(kRLeadingDim);
    return false;
  }
  // ⑩ 维度上限 + A 跨度 (n-1)*lda + n ≤ INT32_MAX。
  if (n > kMaxPbDimension || lda > kMaxPbDimension) {
    NoteMatvecPbReject(kRDimTooLarge);
    return false;
  }
  if ((n - 1) * lda + n > kMaxPbDimension) {
    NoteMatvecPbReject(kRDimTooLarge);
    return false;
  }
  // ⑪ x != y（别名 → 转发；同 sbmv）。
  if (x == y) {
    NoteMatvecPbReject(kRAlias);
    return false;
  }
  // ⑫⑬ 指针模式 HOST + stream（仅 v2）。
  CUstream stream = nullptr;
  if (is_v2) {
    if (!CheckMatvecPbPointerModeHost(handle)) {
      return false;
    }
    if (!ResolveStream(handle, &stream)) {
      NoteMatvecPbReject(kRStream);
      return false;
    }
  }

  MatvecPbHemvProblem p;
  p.a = A;
  p.x = x;
  p.y = y;
  p.n = static_cast<int>(n);
  p.lda = static_cast<int>(lda);
  p.uplo = uplo;
  p.alpha = alpha;
  p.beta = beta;
  p.stream = stream;
  const int lrc = opencuda::kernels::LaunchMatvecPbHemv(type, p);
  return FinishMatvecPbLocal(lrc, opencuda::cublas::kMatvecPbFamHemv, type_fam, symbol, status);
}

// ── v1 本地核心（char 已归一化、alpha/beta 传值已解出、无 handle、默认流）──────
// 返回 true → 本地路径完结（v1 无返回值；成功或启动失败都不再转发）；
// false → 转发官方 v1（官方 v1 毒化共享堆到堆损坏级 → 单测不调官方 v1）。
bool TryLocalTriV1(int uplo, int trans, int diag, int n, int k, int lda, const void* A, void* x,
                   int incx, int packed, MatvecPbType type, int type_fam, int family,
                   const char* symbol) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  return TryLocalTri(nullptr, false, uplo, trans, diag, n, k, lda, A, x, incx, packed, type,
                     type_fam, family, symbol, &status);
}
bool TryLocalBandV1(int uplo, int n, int k, const void* alpha, const void* A, int lda, const void* x,
                    int incx, const void* beta, void* y, int incy, MatvecPbType type, int type_fam,
                    int family, const char* symbol) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  return TryLocalBand(nullptr, false, uplo, n, k, alpha, A, lda, x, incx, beta, y, incy, type,
                      type_fam, family, symbol, &status);
}
bool TryLocalHemvV1(int uplo, int n, const void* alpha, const void* A, int lda, const void* x,
                    int incx, const void* beta, void* y, int incy, MatvecPbType type, int type_fam,
                    const char* symbol) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  return TryLocalHemv(nullptr, false, uplo, n, alpha, A, lda, x, incx, beta, y, incy, type,
                      type_fam, symbol, &status);
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// tbmv _v2（4 个）—— 无 alpha/beta；x := op(A)·x in-place（scratch 两阶段）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasStbmv_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int n, int k, const float* A, int lda, float* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTri(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                  k, lda, A, x, incx, 0, MatvecPbType::kF32, opencuda::cublas::kMatvecPbTS,
                  opencuda::cublas::kMatvecPbFamTbmv, "cublasStbmv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<StbmvV2Fn>("cublas", "cublasStbmv_v2", handle, uplo, trans, diag, n, k, A, lda, x, incx);
}

extern "C" cublasStatus_t cublasDtbmv_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int n, int k, const double* A, int lda, double* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTri(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                  k, lda, A, x, incx, 0, MatvecPbType::kF64, opencuda::cublas::kMatvecPbTD,
                  opencuda::cublas::kMatvecPbFamTbmv, "cublasDtbmv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DtbmvV2Fn>("cublas", "cublasDtbmv_v2", handle, uplo, trans, diag, n, k, A, lda, x, incx);
}

extern "C" cublasStatus_t cublasCtbmv_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int n, int k, const cuComplex* A, int lda, cuComplex* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTri(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                  k, lda, A, x, incx, 0, MatvecPbType::kC32, opencuda::cublas::kMatvecPbTC,
                  opencuda::cublas::kMatvecPbFamTbmv, "cublasCtbmv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CtbmvV2Fn>("cublas", "cublasCtbmv_v2", handle, uplo, trans, diag, n, k, A, lda, x, incx);
}

extern "C" cublasStatus_t cublasZtbmv_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int n, int k, const cuDoubleComplex* A, int lda, cuDoubleComplex* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTri(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                  k, lda, A, x, incx, 0, MatvecPbType::kZ64, opencuda::cublas::kMatvecPbTZ,
                  opencuda::cublas::kMatvecPbFamTbmv, "cublasZtbmv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZtbmvV2Fn>("cublas", "cublasZtbmv_v2", handle, uplo, trans, diag, n, k, A, lda, x, incx);
}

// ════════════════════════════════════════════════════════════════════════════
// tbmv _v2_64（4 个；int64 维度 → ⑩ 范围检查）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasStbmv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t n, int64_t k, const float* A, int64_t lda, float* x, int64_t incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTri(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                  k, lda, A, x, incx, 0, MatvecPbType::kF32, opencuda::cublas::kMatvecPbTS,
                  opencuda::cublas::kMatvecPbFamTbmv, "cublasStbmv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Stbmv64Fn>("cublas", "cublasStbmv_v2_64", handle, uplo, trans, diag, n, k, A, lda, x, incx);
}

extern "C" cublasStatus_t cublasDtbmv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t n, int64_t k, const double* A, int64_t lda, double* x, int64_t incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTri(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                  k, lda, A, x, incx, 0, MatvecPbType::kF64, opencuda::cublas::kMatvecPbTD,
                  opencuda::cublas::kMatvecPbFamTbmv, "cublasDtbmv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Dtbmv64Fn>("cublas", "cublasDtbmv_v2_64", handle, uplo, trans, diag, n, k, A, lda, x, incx);
}

extern "C" cublasStatus_t cublasCtbmv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t n, int64_t k, const cuComplex* A, int64_t lda, cuComplex* x, int64_t incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTri(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                  k, lda, A, x, incx, 0, MatvecPbType::kC32, opencuda::cublas::kMatvecPbTC,
                  opencuda::cublas::kMatvecPbFamTbmv, "cublasCtbmv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Ctbmv64Fn>("cublas", "cublasCtbmv_v2_64", handle, uplo, trans, diag, n, k, A, lda, x, incx);
}

extern "C" cublasStatus_t cublasZtbmv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t n, int64_t k, const cuDoubleComplex* A, int64_t lda, cuDoubleComplex* x, int64_t incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTri(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                  k, lda, A, x, incx, 0, MatvecPbType::kZ64, opencuda::cublas::kMatvecPbTZ,
                  opencuda::cublas::kMatvecPbFamTbmv, "cublasZtbmv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Ztbmv64Fn>("cublas", "cublasZtbmv_v2_64", handle, uplo, trans, diag, n, k, A, lda, x, incx);
}

// ════════════════════════════════════════════════════════════════════════════
// tpmv _v2（4 个）—— 无 alpha/beta、无 k/lda；packed 三角；in-place。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasStpmv_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int n, const float* AP, float* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTri(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                  0, 0, AP, x, incx, 1, MatvecPbType::kF32, opencuda::cublas::kMatvecPbTS,
                  opencuda::cublas::kMatvecPbFamTpmv, "cublasStpmv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<StpmvV2Fn>("cublas", "cublasStpmv_v2", handle, uplo, trans, diag, n, AP, x, incx);
}

extern "C" cublasStatus_t cublasDtpmv_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int n, const double* AP, double* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTri(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                  0, 0, AP, x, incx, 1, MatvecPbType::kF64, opencuda::cublas::kMatvecPbTD,
                  opencuda::cublas::kMatvecPbFamTpmv, "cublasDtpmv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DtpmvV2Fn>("cublas", "cublasDtpmv_v2", handle, uplo, trans, diag, n, AP, x, incx);
}

extern "C" cublasStatus_t cublasCtpmv_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int n, const cuComplex* AP, cuComplex* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTri(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                  0, 0, AP, x, incx, 1, MatvecPbType::kC32, opencuda::cublas::kMatvecPbTC,
                  opencuda::cublas::kMatvecPbFamTpmv, "cublasCtpmv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CtpmvV2Fn>("cublas", "cublasCtpmv_v2", handle, uplo, trans, diag, n, AP, x, incx);
}

extern "C" cublasStatus_t cublasZtpmv_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int n, const cuDoubleComplex* AP, cuDoubleComplex* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTri(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                  0, 0, AP, x, incx, 1, MatvecPbType::kZ64, opencuda::cublas::kMatvecPbTZ,
                  opencuda::cublas::kMatvecPbFamTpmv, "cublasZtpmv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZtpmvV2Fn>("cublas", "cublasZtpmv_v2", handle, uplo, trans, diag, n, AP, x, incx);
}

// ════════════════════════════════════════════════════════════════════════════
// tpmv _v2_64（4 个）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasStpmv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t n, const float* AP, float* x, int64_t incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTri(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                  0, 0, AP, x, incx, 1, MatvecPbType::kF32, opencuda::cublas::kMatvecPbTS,
                  opencuda::cublas::kMatvecPbFamTpmv, "cublasStpmv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Stpmv64Fn>("cublas", "cublasStpmv_v2_64", handle, uplo, trans, diag, n, AP, x, incx);
}

extern "C" cublasStatus_t cublasDtpmv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t n, const double* AP, double* x, int64_t incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTri(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                  0, 0, AP, x, incx, 1, MatvecPbType::kF64, opencuda::cublas::kMatvecPbTD,
                  opencuda::cublas::kMatvecPbFamTpmv, "cublasDtpmv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Dtpmv64Fn>("cublas", "cublasDtpmv_v2_64", handle, uplo, trans, diag, n, AP, x, incx);
}

extern "C" cublasStatus_t cublasCtpmv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t n, const cuComplex* AP, cuComplex* x, int64_t incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTri(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                  0, 0, AP, x, incx, 1, MatvecPbType::kC32, opencuda::cublas::kMatvecPbTC,
                  opencuda::cublas::kMatvecPbFamTpmv, "cublasCtpmv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Ctpmv64Fn>("cublas", "cublasCtpmv_v2_64", handle, uplo, trans, diag, n, AP, x, incx);
}

extern "C" cublasStatus_t cublasZtpmv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t n, const cuDoubleComplex* AP, cuDoubleComplex* x, int64_t incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTri(handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n,
                  0, 0, AP, x, incx, 1, MatvecPbType::kZ64, opencuda::cublas::kMatvecPbTZ,
                  opencuda::cublas::kMatvecPbFamTpmv, "cublasZtpmv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Ztpmv64Fn>("cublas", "cublasZtpmv_v2_64", handle, uplo, trans, diag, n, AP, x, incx);
}

// ════════════════════════════════════════════════════════════════════════════
// sbmv _v2（2 个）—— 对称 band；y = alpha·A·x + beta·y。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSsbmv_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, int k, const float* alpha, const float* A, int lda, const float* x, int incx, const float* beta, float* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalBand(handle, true, NormalizeUplo(uplo), n, k, alpha, A, lda, x, incx, beta, y, incy,
                   MatvecPbType::kF32, opencuda::cublas::kMatvecPbTS,
                   opencuda::cublas::kMatvecPbFamSbmv, "cublasSsbmv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SsbmvV2Fn>("cublas", "cublasSsbmv_v2", handle, uplo, n, k, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" cublasStatus_t cublasDsbmv_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, int k, const double* alpha, const double* A, int lda, const double* x, int incx, const double* beta, double* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalBand(handle, true, NormalizeUplo(uplo), n, k, alpha, A, lda, x, incx, beta, y, incy,
                   MatvecPbType::kF64, opencuda::cublas::kMatvecPbTD,
                   opencuda::cublas::kMatvecPbFamSbmv, "cublasDsbmv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DsbmvV2Fn>("cublas", "cublasDsbmv_v2", handle, uplo, n, k, alpha, A, lda, x, incx, beta, y, incy);
}

// ════════════════════════════════════════════════════════════════════════════
// sbmv _v2_64（2 个）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSsbmv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, int64_t k, const float* alpha, const float* A, int64_t lda, const float* x, int64_t incx, const float* beta, float* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalBand(handle, true, NormalizeUplo(uplo), n, k, alpha, A, lda, x, incx, beta, y, incy,
                   MatvecPbType::kF32, opencuda::cublas::kMatvecPbTS,
                   opencuda::cublas::kMatvecPbFamSbmv, "cublasSsbmv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Ssbmv64Fn>("cublas", "cublasSsbmv_v2_64", handle, uplo, n, k, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" cublasStatus_t cublasDsbmv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, int64_t k, const double* alpha, const double* A, int64_t lda, const double* x, int64_t incx, const double* beta, double* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalBand(handle, true, NormalizeUplo(uplo), n, k, alpha, A, lda, x, incx, beta, y, incy,
                   MatvecPbType::kF64, opencuda::cublas::kMatvecPbTD,
                   opencuda::cublas::kMatvecPbFamSbmv, "cublasDsbmv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Dsbmv64Fn>("cublas", "cublasDsbmv_v2_64", handle, uplo, n, k, alpha, A, lda, x, incx, beta, y, incy);
}

// ════════════════════════════════════════════════════════════════════════════
// hbmv _v2（2 个）—— Hermitian band；共轭镜像 + 对角虚部 0。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasChbmv_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, int k, const cuComplex* alpha, const cuComplex* A, int lda, const cuComplex* x, int incx, const cuComplex* beta, cuComplex* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalBand(handle, true, NormalizeUplo(uplo), n, k, alpha, A, lda, x, incx, beta, y, incy,
                   MatvecPbType::kC32, opencuda::cublas::kMatvecPbTC,
                   opencuda::cublas::kMatvecPbFamHbmv, "cublasChbmv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ChbmvV2Fn>("cublas", "cublasChbmv_v2", handle, uplo, n, k, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" cublasStatus_t cublasZhbmv_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, int k, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int lda, const cuDoubleComplex* x, int incx, const cuDoubleComplex* beta, cuDoubleComplex* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalBand(handle, true, NormalizeUplo(uplo), n, k, alpha, A, lda, x, incx, beta, y, incy,
                   MatvecPbType::kZ64, opencuda::cublas::kMatvecPbTZ,
                   opencuda::cublas::kMatvecPbFamHbmv, "cublasZhbmv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZhbmvV2Fn>("cublas", "cublasZhbmv_v2", handle, uplo, n, k, alpha, A, lda, x, incx, beta, y, incy);
}

// ════════════════════════════════════════════════════════════════════════════
// hbmv _v2_64（2 个）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasChbmv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, int64_t k, const cuComplex* alpha, const cuComplex* A, int64_t lda, const cuComplex* x, int64_t incx, const cuComplex* beta, cuComplex* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalBand(handle, true, NormalizeUplo(uplo), n, k, alpha, A, lda, x, incx, beta, y, incy,
                   MatvecPbType::kC32, opencuda::cublas::kMatvecPbTC,
                   opencuda::cublas::kMatvecPbFamHbmv, "cublasChbmv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Chbmv64Fn>("cublas", "cublasChbmv_v2_64", handle, uplo, n, k, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" cublasStatus_t cublasZhbmv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, int64_t k, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int64_t lda, const cuDoubleComplex* x, int64_t incx, const cuDoubleComplex* beta, cuDoubleComplex* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalBand(handle, true, NormalizeUplo(uplo), n, k, alpha, A, lda, x, incx, beta, y, incy,
                   MatvecPbType::kZ64, opencuda::cublas::kMatvecPbTZ,
                   opencuda::cublas::kMatvecPbFamHbmv, "cublasZhbmv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zhbmv64Fn>("cublas", "cublasZhbmv_v2_64", handle, uplo, n, k, alpha, A, lda, x, incx, beta, y, incy);
}

// ════════════════════════════════════════════════════════════════════════════
// hemv _v2（2 个）—— Hermitian 满矩阵（无 k）；共轭镜像 + 对角虚部 0。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasChemv_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, const cuComplex* alpha, const cuComplex* A, int lda, const cuComplex* x, int incx, const cuComplex* beta, cuComplex* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHemv(handle, true, NormalizeUplo(uplo), n, alpha, A, lda, x, incx, beta, y, incy,
                   MatvecPbType::kC32, opencuda::cublas::kMatvecPbTC, "cublasChemv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ChemvV2Fn>("cublas", "cublasChemv_v2", handle, uplo, n, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" cublasStatus_t cublasZhemv_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int lda, const cuDoubleComplex* x, int incx, const cuDoubleComplex* beta, cuDoubleComplex* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHemv(handle, true, NormalizeUplo(uplo), n, alpha, A, lda, x, incx, beta, y, incy,
                   MatvecPbType::kZ64, opencuda::cublas::kMatvecPbTZ, "cublasZhemv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZhemvV2Fn>("cublas", "cublasZhemv_v2", handle, uplo, n, alpha, A, lda, x, incx, beta, y, incy);
}

// ════════════════════════════════════════════════════════════════════════════
// hemv _v2_64（2 个）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasChemv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, const cuComplex* alpha, const cuComplex* A, int64_t lda, const cuComplex* x, int64_t incx, const cuComplex* beta, cuComplex* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHemv(handle, true, NormalizeUplo(uplo), n, alpha, A, lda, x, incx, beta, y, incy,
                   MatvecPbType::kC32, opencuda::cublas::kMatvecPbTC, "cublasChemv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Chemv64Fn>("cublas", "cublasChemv_v2_64", handle, uplo, n, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" cublasStatus_t cublasZhemv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int64_t lda, const cuDoubleComplex* x, int64_t incx, const cuDoubleComplex* beta, cuDoubleComplex* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHemv(handle, true, NormalizeUplo(uplo), n, alpha, A, lda, x, incx, beta, y, incy,
                   MatvecPbType::kZ64, opencuda::cublas::kMatvecPbTZ, "cublasZhemv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zhemv64Fn>("cublas", "cublasZhemv_v2_64", handle, uplo, n, alpha, A, lda, x, incx, beta, y, incy);
}

// ════════════════════════════════════════════════════════════════════════════
// v1 legacy（14 个）—— 无 handle、char 参数、alpha/beta 传值、默认流、void 返回。
// 准入失败 → 转发官方 v1（官方 v1 毒化共享堆到堆损坏级 → 单测不调官方 v1）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" void cublasStbmv(char uplo, char trans, char diag, int n, int k, const float* A, int lda, float* x, int incx) {
  if (TryLocalTriV1(NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), n,
                    k, lda, A, x, incx, 0, MatvecPbType::kF32, opencuda::cublas::kMatvecPbTS,
                    opencuda::cublas::kMatvecPbFamTbmv, "cublasStbmv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<StbmvV1Fn>("cublas", "cublasStbmv", uplo, trans, diag, n, k, A, lda, x, incx);
}

extern "C" void cublasDtbmv(char uplo, char trans, char diag, int n, int k, const double* A, int lda, double* x, int incx) {
  if (TryLocalTriV1(NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), n,
                    k, lda, A, x, incx, 0, MatvecPbType::kF64, opencuda::cublas::kMatvecPbTD,
                    opencuda::cublas::kMatvecPbFamTbmv, "cublasDtbmv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<DtbmvV1Fn>("cublas", "cublasDtbmv", uplo, trans, diag, n, k, A, lda, x, incx);
}

extern "C" void cublasCtbmv(char uplo, char trans, char diag, int n, int k, const cuComplex* A, int lda, cuComplex* x, int incx) {
  if (TryLocalTriV1(NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), n,
                    k, lda, A, x, incx, 0, MatvecPbType::kC32, opencuda::cublas::kMatvecPbTC,
                    opencuda::cublas::kMatvecPbFamTbmv, "cublasCtbmv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<CtbmvV1Fn>("cublas", "cublasCtbmv", uplo, trans, diag, n, k, A, lda, x, incx);
}

extern "C" void cublasZtbmv(char uplo, char trans, char diag, int n, int k, const cuDoubleComplex* A, int lda, cuDoubleComplex* x, int incx) {
  if (TryLocalTriV1(NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), n,
                    k, lda, A, x, incx, 0, MatvecPbType::kZ64, opencuda::cublas::kMatvecPbTZ,
                    opencuda::cublas::kMatvecPbFamTbmv, "cublasZtbmv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ZtbmvV1Fn>("cublas", "cublasZtbmv", uplo, trans, diag, n, k, A, lda, x, incx);
}

extern "C" void cublasStpmv(char uplo, char trans, char diag, int n, const float* AP, float* x, int incx) {
  if (TryLocalTriV1(NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), n,
                    0, 0, AP, x, incx, 1, MatvecPbType::kF32, opencuda::cublas::kMatvecPbTS,
                    opencuda::cublas::kMatvecPbFamTpmv, "cublasStpmv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<StpmvV1Fn>("cublas", "cublasStpmv", uplo, trans, diag, n, AP, x, incx);
}

extern "C" void cublasDtpmv(char uplo, char trans, char diag, int n, const double* AP, double* x, int incx) {
  if (TryLocalTriV1(NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), n,
                    0, 0, AP, x, incx, 1, MatvecPbType::kF64, opencuda::cublas::kMatvecPbTD,
                    opencuda::cublas::kMatvecPbFamTpmv, "cublasDtpmv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<DtpmvV1Fn>("cublas", "cublasDtpmv", uplo, trans, diag, n, AP, x, incx);
}

extern "C" void cublasCtpmv(char uplo, char trans, char diag, int n, const cuComplex* AP, cuComplex* x, int incx) {
  if (TryLocalTriV1(NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), n,
                    0, 0, AP, x, incx, 1, MatvecPbType::kC32, opencuda::cublas::kMatvecPbTC,
                    opencuda::cublas::kMatvecPbFamTpmv, "cublasCtpmv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<CtpmvV1Fn>("cublas", "cublasCtpmv", uplo, trans, diag, n, AP, x, incx);
}

extern "C" void cublasZtpmv(char uplo, char trans, char diag, int n, const cuDoubleComplex* AP, cuDoubleComplex* x, int incx) {
  if (TryLocalTriV1(NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), n,
                    0, 0, AP, x, incx, 1, MatvecPbType::kZ64, opencuda::cublas::kMatvecPbTZ,
                    opencuda::cublas::kMatvecPbFamTpmv, "cublasZtpmv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ZtpmvV1Fn>("cublas", "cublasZtpmv", uplo, trans, diag, n, AP, x, incx);
}

extern "C" void cublasSsbmv(char uplo, int n, int k, float alpha, const float* A, int lda, const float* x, int incx, float beta, float* y, int incy) {
  if (TryLocalBandV1(NormalizeUploChar(uplo), n, k, &alpha, A, lda, x, incx, &beta, y, incy,
                     MatvecPbType::kF32, opencuda::cublas::kMatvecPbTS,
                     opencuda::cublas::kMatvecPbFamSbmv, "cublasSsbmv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<SsbmvV1Fn>("cublas", "cublasSsbmv", uplo, n, k, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" void cublasDsbmv(char uplo, int n, int k, double alpha, const double* A, int lda, const double* x, int incx, double beta, double* y, int incy) {
  if (TryLocalBandV1(NormalizeUploChar(uplo), n, k, &alpha, A, lda, x, incx, &beta, y, incy,
                     MatvecPbType::kF64, opencuda::cublas::kMatvecPbTD,
                     opencuda::cublas::kMatvecPbFamSbmv, "cublasDsbmv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<DsbmvV1Fn>("cublas", "cublasDsbmv", uplo, n, k, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" void cublasChbmv(char uplo, int n, int k, cuComplex alpha, const cuComplex* A, int lda, const cuComplex* x, int incx, cuComplex beta, cuComplex* y, int incy) {
  if (TryLocalBandV1(NormalizeUploChar(uplo), n, k, &alpha, A, lda, x, incx, &beta, y, incy,
                     MatvecPbType::kC32, opencuda::cublas::kMatvecPbTC,
                     opencuda::cublas::kMatvecPbFamHbmv, "cublasChbmv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ChbmvV1Fn>("cublas", "cublasChbmv", uplo, n, k, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" void cublasZhbmv(char uplo, int n, int k, cuDoubleComplex alpha, const cuDoubleComplex* A, int lda, const cuDoubleComplex* x, int incx, cuDoubleComplex beta, cuDoubleComplex* y, int incy) {
  if (TryLocalBandV1(NormalizeUploChar(uplo), n, k, &alpha, A, lda, x, incx, &beta, y, incy,
                     MatvecPbType::kZ64, opencuda::cublas::kMatvecPbTZ,
                     opencuda::cublas::kMatvecPbFamHbmv, "cublasZhbmv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ZhbmvV1Fn>("cublas", "cublasZhbmv", uplo, n, k, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" void cublasChemv(char uplo, int n, cuComplex alpha, const cuComplex* A, int lda, const cuComplex* x, int incx, cuComplex beta, cuComplex* y, int incy) {
  if (TryLocalHemvV1(NormalizeUploChar(uplo), n, &alpha, A, lda, x, incx, &beta, y, incy,
                     MatvecPbType::kC32, opencuda::cublas::kMatvecPbTC, "cublasChemv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ChemvV1Fn>("cublas", "cublasChemv", uplo, n, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" void cublasZhemv(char uplo, int n, cuDoubleComplex alpha, const cuDoubleComplex* A, int lda, const cuDoubleComplex* x, int incx, cuDoubleComplex beta, cuDoubleComplex* y, int incy) {
  if (TryLocalHemvV1(NormalizeUploChar(uplo), n, &alpha, A, lda, x, incx, &beta, y, incy,
                     MatvecPbType::kZ64, opencuda::cublas::kMatvecPbTZ, "cublasZhemv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ZhemvV1Fn>("cublas", "cublasZhemv", uplo, n, alpha, A, lda, x, incx, beta, y, incy);
}

// ── 对外观测钩子（opencuda_cublas_matvecpacked_* → 被 cublas 产物 hook_patterns
//    导出；零行为变化）──────────────────────────────────────────────────────────

// matvec packed/banded 族本地路径累计次数（五族之和）。
extern "C" unsigned long long opencuda_cublas_matvecpacked_local_count(void) {
  opencuda::cublas::MatvecPbStats& stats = opencuda::cublas::MatvecPbStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local;
}
// tbmv 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_matvecpacked_tbmv_local_count(void) {
  opencuda::cublas::MatvecPbStats& stats = opencuda::cublas::MatvecPbStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.tbmv_local;
}
// tpmv 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_matvecpacked_tpmv_local_count(void) {
  opencuda::cublas::MatvecPbStats& stats = opencuda::cublas::MatvecPbStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.tpmv_local;
}
// sbmv 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_matvecpacked_sbmv_local_count(void) {
  opencuda::cublas::MatvecPbStats& stats = opencuda::cublas::MatvecPbStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.sbmv_local;
}
// hbmv 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_matvecpacked_hbmv_local_count(void) {
  opencuda::cublas::MatvecPbStats& stats = opencuda::cublas::MatvecPbStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.hbmv_local;
}
// hemv 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_matvecpacked_hemv_local_count(void) {
  opencuda::cublas::MatvecPbStats& stats = opencuda::cublas::MatvecPbStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.hemv_local;
}
// S 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_matvecpacked_s_local_count(void) {
  opencuda::cublas::MatvecPbStats& stats = opencuda::cublas::MatvecPbStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.s_local;
}
// D 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_matvecpacked_d_local_count(void) {
  opencuda::cublas::MatvecPbStats& stats = opencuda::cublas::MatvecPbStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.d_local;
}
// C 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_matvecpacked_c_local_count(void) {
  opencuda::cublas::MatvecPbStats& stats = opencuda::cublas::MatvecPbStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.c_local;
}
// Z 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_matvecpacked_z_local_count(void) {
  opencuda::cublas::MatvecPbStats& stats = opencuda::cublas::MatvecPbStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.z_local;
}
// 某个准入拒绝原因的累计次数。reason 越界返回 0。
extern "C" unsigned long long opencuda_cublas_matvecpacked_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kMatvecPbRejectReasonCount) {
    return 0;
  }
  opencuda::cublas::MatvecPbStats& stats = opencuda::cublas::MatvecPbStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}
// 一行摘要（「name=count;...;local=N」）。返回内部缓冲指针（调用方不得保存/跨线程）。
extern "C" const char* opencuda_cublas_matvecpacked_reject_summary(void) {
  opencuda::cublas::MatvecPbStats& stats = opencuda::cublas::MatvecPbStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}
// 清空全部准入计数与摘要（单测/差分每个用例开始前调用）。
// 摘要**重建**而非清空（SA-0121 决策#7：reset 后摘要钩子语义 = 全 0 摘要，随时可查）。
extern "C" void opencuda_cublas_matvecpacked_admit_reset_stats(void) {
  opencuda::cublas::MatvecPbStats& stats = opencuda::cublas::MatvecPbStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kMatvecPbRejectReasonCount; ++reason) {
    stats.reject[static_cast<size_t>(reason)] = 0;
  }
  stats.local = 0;
  stats.tbmv_local = 0;
  stats.tpmv_local = 0;
  stats.sbmv_local = 0;
  stats.hbmv_local = 0;
  stats.hemv_local = 0;
  stats.s_local = 0;
  stats.d_local = 0;
  stats.c_local = 0;
  stats.z_local = 0;
  opencuda::cublas::RebuildMatvecPbSummaryLocked(&stats);
}
