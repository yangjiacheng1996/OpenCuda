// OpenCuda · cuBLAS · 经典 **rank-k update 族**（ger/gerc/geru rank-1 + syr/syr2
// 对称 rank-1/2 + hpr/hpr2 hermitian packed rank-1/2 × {v1 base, _v2, _v2_64}
// —— 50 个强定义）
//
// 任务：T-cublas-v1-l2-rankk-update · SA-0121（阶段 1 批次 2/3：V1 L2 rank-k
// update 50）。
//
// ── 本文件负责的符号（full_surface W 行实核 50 个）──────────────────────────────
//
//   ger 6：cublas{S,D}ger{,_v2,_v2_64}。
//   gerc 6 / geru 6：cublas{C,Z}gerc{,_v2,_v2_64} / cublas{C,Z}geru{,_v2,_v2_64}。
//     **geru 无共轭（= ger 语义）—— v1 与 v2 都是**：探针钉死
//     （v1 geru_z_dump / geru_c_dump：x=1+2i,y=1+i → 官方 = x·y = -1+3i；
//      v2 sem_ger geru C/Z：noconj 解释 err≈0，conj-x 解释 err≈4.7/3.4）。
//     → Cgeru/Zgeru（v1/v2）都走 variant=0（plain）；v1 计入 ger 族，
//     v2 计入 geru 族（符号归属，计数语义见 stats 头）。
//   syr 10 / syr2 10：cublas{S,D}{syr,syr2}{,_v2,_v2_64} +
//     cublas{C,Z}{syr,syr2}{_v2,_v2_64}（C/Z 的 v1 base 不在 W 面 —— legacy
//     cublas.h 只声明 S/D，full_surface 实核，非遗漏）。
//   hpr 6 / hpr2 6：cublas{C,Z}hpr{,_v2,_v2_64} / cublas{C,Z}hpr2{,_v2,_v2_64}
//     （**packed，无 lda 形参**；hpr alpha **实数** / hpr2 alpha 复数）。
//
// ── 语义与实现方式（全部探针钉死，2026-12-10，~/sa0121/probe/ + out/）──────────
//
//   **本地路径 = 新内核 update_rankk_kernel.cu**（16 入口；元素级无归约：
//   ger grid-stride 全 m×n / syr,syr2,hpr,hpr2 column-per-block grid=n；每元素
//   恰一线程读改写 → 无跨元素竞态；A in-place 固有安全）。
//   FMA 结构（实数族逐位口径；探针 100% 命中）：ger = fma(alpha*x, y, A)；
//   syr = fma(alpha, x*x, A)；syr2 = 嵌套 fma。**三族结构互不相同** —— 逐族
//   扫描钉死。复数 / hpr / hpr2 = 容差口径（SA-0118 坑#2）。
//   状态机（五族逐族探针钉死 —— 恰好一致）：alpha==0 → A/AP 完全不动（内核
//   早退）。与 matvec symv（恒读）不同。
//   packed 布局（0-based LAPACK 公式，脉冲探针 4/4 + 文档 §2.6.22/23 双锚定）：
//   lower slot = i + j(2n-j-1)/2（i>=j）；upper slot = j(j+1)/2 + i（i<=j）。
//   对角虚部 → 强制 0（探针 + 文档「assumed and set to zero」双证）。
//
// ── 准入（拒绝即计数 + 转发；原因枚举见 cublas_rankkupd_stats.h）──────────────
//
//   ① handle 非空（仅 v2；五族官方 NULL handle 都 rc=1 不崩 —— 逐族探针）
//   ② 指针非空（官方 NULL 数据指针 rc=0 no-op **但毒化后续 create** ——
//      SA-0120 坑#3 同款，poison_nulldata 逐族探针；绝不进共享套件）
//   ③ uplo ∈ {L, U}（syr/syr2/hpr/hpr2；含 FULL=2/非法 → 官方 rc=7 XERBLA）
//   ④ 维度为正（n>0 / m>0∧n>0；n=0 官方 rc=0 no-op；负数官方 rc=7）
//   ⑤ incx==1（ger/syr2/hpr2 还查 incy==1；官方 rc=0 **且正确计算** —— 与
//      matvec 的 no-op 不同！本地内核只 inc=1 → 转发；incx=0 官方 rc=7）
//   ⑥ lda 够（ger lda>=m；syr/syr2 lda>=n；官方 rc=7；hpr/hpr2 无 lda 不查）
//   ⑦ 维度 ≤ INT32_MAX 且 A 跨度 / packed 长度 n(n+1)/2 ≤ INT32_MAX
//      （_64 变体超位 → 转发；官方超位 rc=7 或 15）
//   ⑧ x != A 且 y != A（别名 → 转发；官方 rc=0 接受但本地内核有跨线程竞态
//      —— x[i]=A(i,0) 被其他线程写）
//   ⑨ 指针模式 == HOST（v2；DEVICE → d3 政策转发；五族官方都工作）
//   ⑩ stream 可解析（v2 公开 getter；v1 = 默认流）
//   无当前上下文（启动器 kGemmNoContext）→ 转发放行、**不计原因**（沿
//   SA-0117~0120 先例）；**启动中途失败 → 绝不转发**（driver_launch 计数）。
//
// ── v1 base（16 个：2+2+2 ger 族 + 2+2 syr/syr2 + 2+2 hpr/hpr2）───────────────
//
//   char 参数（cublas.h 实证）：uplo 'l'/'L'/'u'/'U'（'x' → 官方 XERBLA no-op
//   —— v1 syr_uplo_bad/hpr_uplo_bad 探针）；alpha **传值**（hpr 是**实数**
//   float/double；hpr2 复数）→ 栈局部地址（恒 HOST 语义）。无 handle/指针模式/
//   默认流。**v1 geru = ger（无共轭）** → variant 0 + ger 族计数。官方 v1 毒化
//   共享堆（SA-0111~0117 纪律）→ 单测不调官方 v1（CPU 参照）；v1 本地路径 =
//   内核异步（v1sync2 先例）。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D）：50 个符号全部由 libcublas.so.13 导出（full_surface 实核）；
// libcublasLt 不导出 → 库标识 = "cublas"。钩子 opencuda_cublas_rankkupd_* 只
// 出现在本产物（carriers hook_patterns ["opencuda_cublas_*"] 覆盖）。
//
// ── 签名陷阱与注释风格（SA-0097/0105/0111~0120 同款纪律）──────────────────────
//
//   * 兜底转发一律**显式 typedef**（50 个 Fn 手写，逐字对齐 cublas_api.h /
//     cublas.h）；
//   * gen_forwarders.py 按「行首完整定义形态」扫强定义 → 强定义**写在一行里**，
//     且本文件只用 // 行注释、注释里不写任何符号的完整定义形态；
//   * v1 base 名在 cublas_v2.h 有 #define → _v2 兼容宏，但本文件**不含**
//     cublas_v2.h（只含 cublas_api.h —— 不声明 base 名、无宏）→ 定义不被改写；
//   * v1 的 alpha 是**传值**（cublas.h 实证；hpr 实数 / hpr2 复数），v2 是指针
//     —— 两种形态都钉死。

#include <cublas_api.h>
#include <cuda.h>  // CUresult / CUstream / CUdeviceptr（不调用任何驱动的头文件函数）

#include <cstdint>

#include "forward/forward_dispatch.h"
#include "kernels/gemm_launcher.h"  // kGemmNoContext
#include "kernels/update_rankk_launcher.h"
#include "libcudart/cublas/cublas_rankkupd_stats.h"
#include "libcudart/cublas/cublas_typed_gemm_common.h"  // ResolveStream / MapDriverErrorToCublasStatus（只 include 不改）

namespace {

using opencuda::cublas::NoteRankUpdLocal;
using opencuda::cublas::NoteRankUpdReject;
using opencuda::kernels::UpdateGerProblem;
using opencuda::kernels::UpdateHpr2Problem;
using opencuda::kernels::UpdateHprProblem;
using opencuda::kernels::UpdateSyr2Problem;
using opencuda::kernels::UpdateSyrProblem;

// 拒绝原因短名（枚举在 cublas_rankkupd_stats.h；顺序 = 检查顺序）。
constexpr int kRNullHandle = opencuda::cublas::kRankUpdRejectNullHandle;
constexpr int kRNullPointer = opencuda::cublas::kRankUpdRejectNullPointer;
constexpr int kRUploInvalid = opencuda::cublas::kRankUpdRejectUploInvalid;
constexpr int kRShapeNonPositive = opencuda::cublas::kRankUpdRejectShapeNonPositive;
constexpr int kRIncNotOne = opencuda::cublas::kRankUpdRejectIncNotOne;
constexpr int kRLeadingDim = opencuda::cublas::kRankUpdRejectLeadingDim;
constexpr int kRDimTooLarge = opencuda::cublas::kRankUpdRejectDimTooLarge;
constexpr int kRAlias = opencuda::cublas::kRankUpdRejectAlias;
constexpr int kRDeviceMode = opencuda::cublas::kRankUpdRejectDeviceMode;
constexpr int kRStream = opencuda::cublas::kRankUpdRejectStream;
constexpr int kRDriverLaunch = opencuda::cublas::kRankUpdRejectDriverLaunch;

using opencuda::cublas::typedgemm::MapDriverErrorToCublasStatus;
using opencuda::cublas::typedgemm::ResolveStream;

// ── 50 个官方签名的显式 typedef（逐字对齐 cublas_api.h / cublas.h）─────────────
// ger v2（S/D）。
using SgerV2Fn = cublasStatus_t (*)(cublasHandle_t, int, int, const float*, const float*, int, const float*, int, float*, int);
using DgerV2Fn = cublasStatus_t (*)(cublasHandle_t, int, int, const double*, const double*, int, const double*, int, double*, int);
// ger v2_64（S/D）。
using Sger64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, int64_t, const float*, const float*, int64_t, const float*, int64_t, float*, int64_t);
using Dger64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, int64_t, const double*, const double*, int64_t, const double*, int64_t, double*, int64_t);
// gerc/geru v2（C/Z）。
//   **v2 geru 也无共轭（= ger 语义）** —— 探针 sem_ger 钉死：
//   geru C/Z max_err_noconj≈0（1.19e-06 / 0.000e+00）而 conj-x 解释 err≈4.7/3.4。
//   → v1/v2 geru 都走 variant=0（plain）；v1 计 ger 族、v2 计 geru 族（符号归属）。
using CgercV2Fn = cublasStatus_t (*)(cublasHandle_t, int, int, const cuComplex*, const cuComplex*, int, const cuComplex*, int, cuComplex*, int);
using ZgercV2Fn = cublasStatus_t (*)(cublasHandle_t, int, int, const cuDoubleComplex*, const cuDoubleComplex*, int, const cuDoubleComplex*, int, cuDoubleComplex*, int);
using CgeruV2Fn = cublasStatus_t (*)(cublasHandle_t, int, int, const cuComplex*, const cuComplex*, int, const cuComplex*, int, cuComplex*, int);
using ZgeruV2Fn = cublasStatus_t (*)(cublasHandle_t, int, int, const cuDoubleComplex*, const cuDoubleComplex*, int, const cuDoubleComplex*, int, cuDoubleComplex*, int);
// gerc/geru v2_64（C/Z）。
using Cgerc64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, int64_t, const cuComplex*, const cuComplex*, int64_t, const cuComplex*, int64_t, cuComplex*, int64_t);
using Zgerc64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, int64_t, const cuDoubleComplex*, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, int64_t, cuDoubleComplex*, int64_t);
using Cgeru64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, int64_t, const cuComplex*, const cuComplex*, int64_t, const cuComplex*, int64_t, cuComplex*, int64_t);
using Zgeru64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, int64_t, const cuDoubleComplex*, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, int64_t, cuDoubleComplex*, int64_t);
// syr v2（S/D/C/Z）/ v2_64（S/D/C/Z）。
using SsyrV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const float*, const float*, int, float*, int);
using DsyrV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const double*, const double*, int, double*, int);
using CsyrV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const cuComplex*, const cuComplex*, int, cuComplex*, int);
using ZsyrV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const cuDoubleComplex*, const cuDoubleComplex*, int, cuDoubleComplex*, int);
using Ssyr64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const float*, const float*, int64_t, float*, int64_t);
using Dsyr64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const double*, const double*, int64_t, double*, int64_t);
using Csyr64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const cuComplex*, const cuComplex*, int64_t, cuComplex*, int64_t);
using Zsyr64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const cuDoubleComplex*, const cuDoubleComplex*, int64_t, cuDoubleComplex*, int64_t);
// syr2 v2（S/D/C/Z）/ v2_64（S/D/C/Z）。
using Ssyr2V2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const float*, const float*, int, const float*, int, float*, int);
using Dsyr2V2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const double*, const double*, int, const double*, int, double*, int);
using Csyr2V2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const cuComplex*, const cuComplex*, int, const cuComplex*, int, cuComplex*, int);
using Zsyr2V2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const cuDoubleComplex*, const cuDoubleComplex*, int, const cuDoubleComplex*, int, cuDoubleComplex*, int);
using Ssyr264Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const float*, const float*, int64_t, const float*, int64_t, float*, int64_t);
using Dsyr264Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const double*, const double*, int64_t, const double*, int64_t, double*, int64_t);
using Csyr264Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const cuComplex*, const cuComplex*, int64_t, const cuComplex*, int64_t, cuComplex*, int64_t);
using Zsyr264Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const cuDoubleComplex*, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, int64_t, cuDoubleComplex*, int64_t);
// hpr v2（C/Z；alpha **实数**指针；**无 lda**）/ v2_64（C/Z）。
using ChprV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const float*, const cuComplex*, int, cuComplex*);
using ZhprV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const double*, const cuDoubleComplex*, int, cuDoubleComplex*);
using Chpr64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const float*, const cuComplex*, int64_t, cuComplex*);
using Zhpr64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const double*, const cuDoubleComplex*, int64_t, cuDoubleComplex*);
// hpr2 v2（C/Z；alpha 复数；无 lda）/ v2_64（C/Z）。
using Chpr2V2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const cuComplex*, const cuComplex*, int, const cuComplex*, int, cuComplex*);
using Zhpr2V2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const cuDoubleComplex*, const cuDoubleComplex*, int, const cuDoubleComplex*, int, cuDoubleComplex*);
using Chpr264Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const cuComplex*, const cuComplex*, int64_t, const cuComplex*, int64_t, cuComplex*);
using Zhpr264Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const cuDoubleComplex*, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, int64_t, cuDoubleComplex*);
// v1 base（16；cublas.h：char uplo、alpha 传值（hpr 实数 / hpr2 复数）、无
// handle、void 返回、hpr/hpr2 无 lda）。
using SgerV1Fn = void (*)(int, int, float, const float*, int, const float*, int, float*, int);
using DgerV1Fn = void (*)(int, int, double, const double*, int, const double*, int, double*, int);
using CgercV1Fn = void (*)(int, int, cuComplex, const cuComplex*, int, const cuComplex*, int, cuComplex*, int);
using ZgercV1Fn = void (*)(int, int, cuDoubleComplex, const cuDoubleComplex*, int, const cuDoubleComplex*, int, cuDoubleComplex*, int);
using CgeruV1Fn = void (*)(int, int, cuComplex, const cuComplex*, int, const cuComplex*, int, cuComplex*, int);
using ZgeruV1Fn = void (*)(int, int, cuDoubleComplex, const cuDoubleComplex*, int, const cuDoubleComplex*, int, cuDoubleComplex*, int);
using SsyrV1Fn = void (*)(char, int, float, const float*, int, float*, int);
using DsyrV1Fn = void (*)(char, int, double, const double*, int, double*, int);
using Ssyr2V1Fn = void (*)(char, int, float, const float*, int, const float*, int, float*, int);
using Dsyr2V1Fn = void (*)(char, int, double, const double*, int, const double*, int, double*, int);
using ChprV1Fn = void (*)(char, int, float, const cuComplex*, int, cuComplex*);
using ZhprV1Fn = void (*)(char, int, double, const cuDoubleComplex*, int, cuDoubleComplex*);
using Chpr2V1Fn = void (*)(char, int, cuComplex, const cuComplex*, int, const cuComplex*, int, cuComplex*);
using Zhpr2V1Fn = void (*)(char, int, cuDoubleComplex, const cuDoubleComplex*, int, const cuDoubleComplex*, int, cuDoubleComplex*);

// ── 归一化（枚举/char → 内核整数；-1 = 转发）──────────────────────────────────
inline int NormalizeUplo(cublasFillMode_t uplo) {
  if (uplo == CUBLAS_FILL_MODE_LOWER) return 0;
  if (uplo == CUBLAS_FILL_MODE_UPPER) return 1;
  return -1;  // FULL=2 / 非法 → 官方 rc=7 XERBLA（deg_* uplo7/uplofull）
}
inline int NormalizeUploChar(char uplo) {
  if (uplo == 'l' || uplo == 'L') return 0;
  if (uplo == 'u' || uplo == 'U') return 1;
  return -1;  // 'x' 等 → 官方 XERBLA no-op（v1 syr_uplo_bad/hpr_uplo_bad 探针）
}

// 维度上限：每参数 ≤ INT32_MAX 且 A 跨度 ≤ INT32_MAX（内核参数 int32；跨度
// 检查让「每参数都合法但乘积超 int32」的组合也转发 —— 内核 int 索引 UB 防线）。
constexpr int64_t kMaxDimension = 2147483647LL;

// ── 共用准入元素 ──────────────────────────────────────────────────────────────

// 指针模式必须 HOST（v2；DEVICE → 转发，d3 政策）。getter 缺失 → stream 计数
// （沿 SA-0117~0120：环境/句柄基础设施问题归 stream）。
inline bool CheckRankUpdPointerModeHost(cublasHandle_t handle) {
  using GetPointerModeFn = decltype(&::cublasGetPointerMode_v2);
  GetPointerModeFn get_pointer_mode =
      opencuda::forward::ResolveAs<GetPointerModeFn>("cublasGetPointerMode_v2", "cublas");
  if (get_pointer_mode == nullptr) {
    NoteRankUpdReject(kRStream);
    return false;
  }
  cublasPointerMode_t pointer_mode = CUBLAS_POINTER_MODE_DEVICE;
  if (get_pointer_mode(handle, &pointer_mode) != CUBLAS_STATUS_SUCCESS) {
    NoteRankUpdReject(kRStream);
    return false;
  }
  if (pointer_mode != CUBLAS_POINTER_MODE_HOST) {
    NoteRankUpdReject(kRDeviceMode);
    return false;
  }
  return true;
}

// 本地启动收尾：kGemmNoContext → false（一批都没启动 → 上层转发放行，不计
// 原因）；0 / 其他 → true（计数 local；成功 SUCCESS / 失败映射、绝不转发）。
bool FinishRankUpdLocal(int lrc, int family, int type_fam, const char* symbol,
                        cublasStatus_t* status) {
  if (lrc == opencuda::kernels::kGemmNoContext) {
    return false;
  }
  NoteRankUpdLocal(family, type_fam);
  opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
  if (lrc == 0) {
    *status = CUBLAS_STATUS_SUCCESS;
    return true;
  }
  NoteRankUpdReject(kRDriverLaunch);
  *status = MapDriverErrorToCublasStatus(lrc);
  return true;
}

// ── ger 族本地核心（ger/gerc/geru × base/_v2/_v2_64 共用）─────────────────────
// variant：0=plain（ger；**v1/v2 geru 都走 0** —— 无共轭，探针钉死）；
// 1=conj(y)（gerc）；2=conj(x)（保留，当前无符号使用）。
// family 计数：ger / gerc / geru（v1 geru 计 ger；v2 geru 计 geru）。
bool TryLocalGer(cublasHandle_t handle, bool is_v2, int64_t m, int64_t n, const void* alpha,
                 const void* x, int64_t incx, const void* y, int64_t incy, void* a, int64_t lda,
                 int variant, int family, int type, int type_fam, const char* symbol,
                 cublasStatus_t* status) {
  // ① handle 非空（仅 v2；官方 NULL handle rc=1 不崩 → 交给官方）。
  if (is_v2 && handle == nullptr) {
    NoteRankUpdReject(kRNullHandle);
    return false;
  }
  // ② 指针非空（官方 NULL 数据指针 rc=0 no-op 但毒化 create → 交给官方）。
  if (alpha == nullptr || x == nullptr || y == nullptr || a == nullptr) {
    NoteRankUpdReject(kRNullPointer);
    return false;
  }
  // ④ 维度为正（n=0 官方 rc=0 no-op；负数官方 rc=7）。
  if (m <= 0 || n <= 0) {
    NoteRankUpdReject(kRShapeNonPositive);
    return false;
  }
  // ⑤ incx/incy == 1（官方 rc=0 且正确计算 —— 与 matvec 的 no-op 不同！本地
  //    内核只 inc=1 → 转发）。
  if (incx != 1 || incy != 1) {
    NoteRankUpdReject(kRIncNotOne);
    return false;
  }
  // ⑥ lda >= m（官方 rc=7）。
  if (lda < m) {
    NoteRankUpdReject(kRLeadingDim);
    return false;
  }
  // ⑦ 维度上限 + A 跨度 (m-1)*lda + m ≤ INT32_MAX。
  if (m > kMaxDimension || n > kMaxDimension || lda > kMaxDimension) {
    NoteRankUpdReject(kRDimTooLarge);
    return false;
  }
  if ((m - 1) * lda + m > kMaxDimension) {
    NoteRankUpdReject(kRDimTooLarge);
    return false;
  }
  // ⑧ x != A 且 y != A（别名 → 转发；本地内核有跨线程竞态）。
  if (x == a || y == a) {
    NoteRankUpdReject(kRAlias);
    return false;
  }
  // ⑨⑩ 指针模式 HOST + stream（仅 v2；v1 = 默认流）。
  CUstream stream = nullptr;
  if (is_v2) {
    if (!CheckRankUpdPointerModeHost(handle)) {
      return false;
    }
    if (!ResolveStream(handle, &stream)) {
      NoteRankUpdReject(kRStream);
      return false;
    }
  }

  UpdateGerProblem p;
  p.a = a;
  p.x = x;
  p.y = y;
  p.m = static_cast<int>(m);
  p.n = static_cast<int>(n);
  p.lda = static_cast<int>(lda);
  p.variant = variant;
  p.alpha = alpha;
  p.stream = stream;
  const int lrc = opencuda::kernels::LaunchUpdateGer(type, p);
  return FinishRankUpdLocal(lrc, family, type_fam, symbol, status);
}

// ── syr 本地核心（base/_v2/_v2_64 共用）───────────────────────────────────────
bool TryLocalSyr(cublasHandle_t handle, bool is_v2, int uplo, int64_t n, const void* alpha,
                 const void* x, int64_t incx, void* a, int64_t lda, int type, int type_fam,
                 const char* symbol, cublasStatus_t* status) {
  if (is_v2 && handle == nullptr) {
    NoteRankUpdReject(kRNullHandle);
    return false;
  }
  if (alpha == nullptr || x == nullptr || a == nullptr) {
    NoteRankUpdReject(kRNullPointer);
    return false;
  }
  if (uplo < 0) {
    NoteRankUpdReject(kRUploInvalid);
    return false;
  }
  if (n <= 0) {
    NoteRankUpdReject(kRShapeNonPositive);
    return false;
  }
  if (incx != 1) {
    NoteRankUpdReject(kRIncNotOne);
    return false;
  }
  if (lda < n) {
    NoteRankUpdReject(kRLeadingDim);
    return false;
  }
  if (n > kMaxDimension || lda > kMaxDimension) {
    NoteRankUpdReject(kRDimTooLarge);
    return false;
  }
  if ((n - 1) * lda + n > kMaxDimension) {
    NoteRankUpdReject(kRDimTooLarge);
    return false;
  }
  if (x == a) {
    NoteRankUpdReject(kRAlias);
    return false;
  }
  CUstream stream = nullptr;
  if (is_v2) {
    if (!CheckRankUpdPointerModeHost(handle)) {
      return false;
    }
    if (!ResolveStream(handle, &stream)) {
      NoteRankUpdReject(kRStream);
      return false;
    }
  }

  UpdateSyrProblem p;
  p.a = a;
  p.x = x;
  p.n = static_cast<int>(n);
  p.lda = static_cast<int>(lda);
  p.uplo = uplo;
  p.alpha = alpha;
  p.stream = stream;
  const int lrc = opencuda::kernels::LaunchUpdateSyr(type, p);
  return FinishRankUpdLocal(lrc, opencuda::cublas::kRankUpdFamSyr, type_fam, symbol, status);
}

// ── syr2 本地核心 ─────────────────────────────────────────────────────────────
bool TryLocalSyr2(cublasHandle_t handle, bool is_v2, int uplo, int64_t n, const void* alpha,
                  const void* x, int64_t incx, const void* y, int64_t incy, void* a, int64_t lda,
                  int type, int type_fam, const char* symbol, cublasStatus_t* status) {
  if (is_v2 && handle == nullptr) {
    NoteRankUpdReject(kRNullHandle);
    return false;
  }
  if (alpha == nullptr || x == nullptr || y == nullptr || a == nullptr) {
    NoteRankUpdReject(kRNullPointer);
    return false;
  }
  if (uplo < 0) {
    NoteRankUpdReject(kRUploInvalid);
    return false;
  }
  if (n <= 0) {
    NoteRankUpdReject(kRShapeNonPositive);
    return false;
  }
  if (incx != 1 || incy != 1) {
    NoteRankUpdReject(kRIncNotOne);
    return false;
  }
  if (lda < n) {
    NoteRankUpdReject(kRLeadingDim);
    return false;
  }
  if (n > kMaxDimension || lda > kMaxDimension) {
    NoteRankUpdReject(kRDimTooLarge);
    return false;
  }
  if ((n - 1) * lda + n > kMaxDimension) {
    NoteRankUpdReject(kRDimTooLarge);
    return false;
  }
  if (x == a || y == a) {
    NoteRankUpdReject(kRAlias);
    return false;
  }
  CUstream stream = nullptr;
  if (is_v2) {
    if (!CheckRankUpdPointerModeHost(handle)) {
      return false;
    }
    if (!ResolveStream(handle, &stream)) {
      NoteRankUpdReject(kRStream);
      return false;
    }
  }

  UpdateSyr2Problem p;
  p.a = a;
  p.x = x;
  p.y = y;
  p.n = static_cast<int>(n);
  p.lda = static_cast<int>(lda);
  p.uplo = uplo;
  p.alpha = alpha;
  p.stream = stream;
  const int lrc = opencuda::kernels::LaunchUpdateSyr2(type, p);
  return FinishRankUpdLocal(lrc, opencuda::cublas::kRankUpdFamSyr2, type_fam, symbol, status);
}

// ── hpr 本地核心（packed；alpha 实数；无 lda）─────────────────────────────────
bool TryLocalHpr(cublasHandle_t handle, bool is_v2, int uplo, int64_t n, const void* alpha,
                 const void* x, int64_t incx, void* ap, int packed_type, int type_fam,
                 const char* symbol, cublasStatus_t* status) {
  if (is_v2 && handle == nullptr) {
    NoteRankUpdReject(kRNullHandle);
    return false;
  }
  if (alpha == nullptr || x == nullptr || ap == nullptr) {
    NoteRankUpdReject(kRNullPointer);
    return false;
  }
  if (uplo < 0) {
    NoteRankUpdReject(kRUploInvalid);
    return false;
  }
  if (n <= 0) {
    NoteRankUpdReject(kRShapeNonPositive);
    return false;
  }
  if (incx != 1) {
    NoteRankUpdReject(kRIncNotOne);
    return false;
  }
  // ⑦ packed 长度 n(n+1)/2 ≤ INT32_MAX（内核 int 索引防线；官方超位 rc=15）。
  if (n > kMaxDimension) {
    NoteRankUpdReject(kRDimTooLarge);
    return false;
  }
  if ((n * (n + 1)) / 2 > kMaxDimension) {
    NoteRankUpdReject(kRDimTooLarge);
    return false;
  }
  if (x == ap) {
    NoteRankUpdReject(kRAlias);
    return false;
  }
  CUstream stream = nullptr;
  if (is_v2) {
    if (!CheckRankUpdPointerModeHost(handle)) {
      return false;
    }
    if (!ResolveStream(handle, &stream)) {
      NoteRankUpdReject(kRStream);
      return false;
    }
  }

  UpdateHprProblem p;
  p.ap = ap;
  p.x = x;
  p.n = static_cast<int>(n);
  p.uplo = uplo;
  p.alpha = alpha;
  p.stream = stream;
  const int lrc = opencuda::kernels::LaunchUpdateHpr(packed_type, p);
  return FinishRankUpdLocal(lrc, opencuda::cublas::kRankUpdFamHpr, type_fam, symbol, status);
}

// ── hpr2 本地核心（packed；alpha 复数；无 lda）────────────────────────────────
bool TryLocalHpr2(cublasHandle_t handle, bool is_v2, int uplo, int64_t n, const void* alpha,
                  const void* x, int64_t incx, const void* y, int64_t incy, void* ap,
                  int packed_type, int type_fam, const char* symbol, cublasStatus_t* status) {
  if (is_v2 && handle == nullptr) {
    NoteRankUpdReject(kRNullHandle);
    return false;
  }
  if (alpha == nullptr || x == nullptr || y == nullptr || ap == nullptr) {
    NoteRankUpdReject(kRNullPointer);
    return false;
  }
  if (uplo < 0) {
    NoteRankUpdReject(kRUploInvalid);
    return false;
  }
  if (n <= 0) {
    NoteRankUpdReject(kRShapeNonPositive);
    return false;
  }
  if (incx != 1 || incy != 1) {
    NoteRankUpdReject(kRIncNotOne);
    return false;
  }
  if (n > kMaxDimension) {
    NoteRankUpdReject(kRDimTooLarge);
    return false;
  }
  if ((n * (n + 1)) / 2 > kMaxDimension) {
    NoteRankUpdReject(kRDimTooLarge);
    return false;
  }
  if (x == ap || y == ap) {
    NoteRankUpdReject(kRAlias);
    return false;
  }
  CUstream stream = nullptr;
  if (is_v2) {
    if (!CheckRankUpdPointerModeHost(handle)) {
      return false;
    }
    if (!ResolveStream(handle, &stream)) {
      NoteRankUpdReject(kRStream);
      return false;
    }
  }

  UpdateHpr2Problem p;
  p.ap = ap;
  p.x = x;
  p.y = y;
  p.n = static_cast<int>(n);
  p.uplo = uplo;
  p.alpha = alpha;
  p.stream = stream;
  const int lrc = opencuda::kernels::LaunchUpdateHpr2(packed_type, p);
  return FinishRankUpdLocal(lrc, opencuda::cublas::kRankUpdFamHpr2, type_fam, symbol, status);
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// ger 族 _v2（S/D ger；C/Z gerc variant=1；C/Z geru **variant=0 —— 无共轭**）
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSger_v2(cublasHandle_t handle, int m, int n, const float* alpha, const float* x, int incx, const float* y, int incy, float* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGer(handle, true, m, n, alpha, x, incx, y, incy, A, lda,
                  opencuda::kernels::kUpdateGerPlain, opencuda::cublas::kRankUpdFamGer, 0,
                  opencuda::cublas::kRankUpdTS, "cublasSger_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SgerV2Fn>("cublas", "cublasSger_v2", handle, m, n, alpha, x, incx, y, incy, A, lda);
}

extern "C" cublasStatus_t cublasDger_v2(cublasHandle_t handle, int m, int n, const double* alpha, const double* x, int incx, const double* y, int incy, double* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGer(handle, true, m, n, alpha, x, incx, y, incy, A, lda,
                  opencuda::kernels::kUpdateGerPlain, opencuda::cublas::kRankUpdFamGer, 1,
                  opencuda::cublas::kRankUpdTD, "cublasDger_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DgerV2Fn>("cublas", "cublasDger_v2", handle, m, n, alpha, x, incx, y, incy, A, lda);
}

extern "C" cublasStatus_t cublasCgerc_v2(cublasHandle_t handle, int m, int n, const cuComplex* alpha, const cuComplex* x, int incx, const cuComplex* y, int incy, cuComplex* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGer(handle, true, m, n, alpha, x, incx, y, incy, A, lda,
                  opencuda::kernels::kUpdateGerConjY, opencuda::cublas::kRankUpdFamGerc, 2,
                  opencuda::cublas::kRankUpdTC, "cublasCgerc_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CgercV2Fn>("cublas", "cublasCgerc_v2", handle, m, n, alpha, x, incx, y, incy, A, lda);
}

extern "C" cublasStatus_t cublasZgerc_v2(cublasHandle_t handle, int m, int n, const cuDoubleComplex* alpha, const cuDoubleComplex* x, int incx, const cuDoubleComplex* y, int incy, cuDoubleComplex* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGer(handle, true, m, n, alpha, x, incx, y, incy, A, lda,
                  opencuda::kernels::kUpdateGerConjY, opencuda::cublas::kRankUpdFamGerc, 3,
                  opencuda::cublas::kRankUpdTZ, "cublasZgerc_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZgercV2Fn>("cublas", "cublasZgerc_v2", handle, m, n, alpha, x, incx, y, incy, A, lda);
}

extern "C" cublasStatus_t cublasCgeru_v2(cublasHandle_t handle, int m, int n, const cuComplex* alpha, const cuComplex* x, int incx, const cuComplex* y, int incy, cuComplex* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGer(handle, true, m, n, alpha, x, incx, y, incy, A, lda,
                  opencuda::kernels::kUpdateGerPlain, opencuda::cublas::kRankUpdFamGera, 2,
                  opencuda::cublas::kRankUpdTC, "cublasCgeru_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CgeruV2Fn>("cublas", "cublasCgeru_v2", handle, m, n, alpha, x, incx, y, incy, A, lda);
}

extern "C" cublasStatus_t cublasZgeru_v2(cublasHandle_t handle, int m, int n, const cuDoubleComplex* alpha, const cuDoubleComplex* x, int incx, const cuDoubleComplex* y, int incy, cuDoubleComplex* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGer(handle, true, m, n, alpha, x, incx, y, incy, A, lda,
                  opencuda::kernels::kUpdateGerPlain, opencuda::cublas::kRankUpdFamGera, 3,
                  opencuda::cublas::kRankUpdTZ, "cublasZgeru_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZgeruV2Fn>("cublas", "cublasZgeru_v2", handle, m, n, alpha, x, incx, y, incy, A, lda);
}

// ════════════════════════════════════════════════════════════════════════════
// ger 族 _v2_64（int64 维度 → ⑦ 范围检查）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSger_v2_64(cublasHandle_t handle, int64_t m, int64_t n, const float* alpha, const float* x, int64_t incx, const float* y, int64_t incy, float* A, int64_t lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGer(handle, true, m, n, alpha, x, incx, y, incy, A, lda,
                  opencuda::kernels::kUpdateGerPlain, opencuda::cublas::kRankUpdFamGer, 0,
                  opencuda::cublas::kRankUpdTS, "cublasSger_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Sger64Fn>("cublas", "cublasSger_v2_64", handle, m, n, alpha, x, incx, y, incy, A, lda);
}

extern "C" cublasStatus_t cublasDger_v2_64(cublasHandle_t handle, int64_t m, int64_t n, const double* alpha, const double* x, int64_t incx, const double* y, int64_t incy, double* A, int64_t lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGer(handle, true, m, n, alpha, x, incx, y, incy, A, lda,
                  opencuda::kernels::kUpdateGerPlain, opencuda::cublas::kRankUpdFamGer, 1,
                  opencuda::cublas::kRankUpdTD, "cublasDger_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Dger64Fn>("cublas", "cublasDger_v2_64", handle, m, n, alpha, x, incx, y, incy, A, lda);
}

extern "C" cublasStatus_t cublasCgerc_v2_64(cublasHandle_t handle, int64_t m, int64_t n, const cuComplex* alpha, const cuComplex* x, int64_t incx, const cuComplex* y, int64_t incy, cuComplex* A, int64_t lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGer(handle, true, m, n, alpha, x, incx, y, incy, A, lda,
                  opencuda::kernels::kUpdateGerConjY, opencuda::cublas::kRankUpdFamGerc, 2,
                  opencuda::cublas::kRankUpdTC, "cublasCgerc_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Cgerc64Fn>("cublas", "cublasCgerc_v2_64", handle, m, n, alpha, x, incx, y, incy, A, lda);
}

extern "C" cublasStatus_t cublasZgerc_v2_64(cublasHandle_t handle, int64_t m, int64_t n, const cuDoubleComplex* alpha, const cuDoubleComplex* x, int64_t incx, const cuDoubleComplex* y, int64_t incy, cuDoubleComplex* A, int64_t lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGer(handle, true, m, n, alpha, x, incx, y, incy, A, lda,
                  opencuda::kernels::kUpdateGerConjY, opencuda::cublas::kRankUpdFamGerc, 3,
                  opencuda::cublas::kRankUpdTZ, "cublasZgerc_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zgerc64Fn>("cublas", "cublasZgerc_v2_64", handle, m, n, alpha, x, incx, y, incy, A, lda);
}

extern "C" cublasStatus_t cublasCgeru_v2_64(cublasHandle_t handle, int64_t m, int64_t n, const cuComplex* alpha, const cuComplex* x, int64_t incx, const cuComplex* y, int64_t incy, cuComplex* A, int64_t lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGer(handle, true, m, n, alpha, x, incx, y, incy, A, lda,
                  opencuda::kernels::kUpdateGerPlain, opencuda::cublas::kRankUpdFamGera, 2,
                  opencuda::cublas::kRankUpdTC, "cublasCgeru_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Cgeru64Fn>("cublas", "cublasCgeru_v2_64", handle, m, n, alpha, x, incx, y, incy, A, lda);
}

extern "C" cublasStatus_t cublasZgeru_v2_64(cublasHandle_t handle, int64_t m, int64_t n, const cuDoubleComplex* alpha, const cuDoubleComplex* x, int64_t incx, const cuDoubleComplex* y, int64_t incy, cuDoubleComplex* A, int64_t lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGer(handle, true, m, n, alpha, x, incx, y, incy, A, lda,
                  opencuda::kernels::kUpdateGerPlain, opencuda::cublas::kRankUpdFamGera, 3,
                  opencuda::cublas::kRankUpdTZ, "cublasZgeru_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zgeru64Fn>("cublas", "cublasZgeru_v2_64", handle, m, n, alpha, x, incx, y, incy, A, lda);
}

// ════════════════════════════════════════════════════════════════════════════
// syr _v2（S/D/C/Z）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSsyr_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, const float* alpha, const float* x, int incx, float* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyr(handle, true, NormalizeUplo(uplo), n, alpha, x, incx, A, lda, 0,
                  opencuda::cublas::kRankUpdTS, "cublasSsyr_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SsyrV2Fn>("cublas", "cublasSsyr_v2", handle, uplo, n, alpha, x, incx, A, lda);
}

extern "C" cublasStatus_t cublasDsyr_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, const double* alpha, const double* x, int incx, double* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyr(handle, true, NormalizeUplo(uplo), n, alpha, x, incx, A, lda, 1,
                  opencuda::cublas::kRankUpdTD, "cublasDsyr_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DsyrV2Fn>("cublas", "cublasDsyr_v2", handle, uplo, n, alpha, x, incx, A, lda);
}

extern "C" cublasStatus_t cublasCsyr_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, const cuComplex* alpha, const cuComplex* x, int incx, cuComplex* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyr(handle, true, NormalizeUplo(uplo), n, alpha, x, incx, A, lda, 2,
                  opencuda::cublas::kRankUpdTC, "cublasCsyr_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CsyrV2Fn>("cublas", "cublasCsyr_v2", handle, uplo, n, alpha, x, incx, A, lda);
}

extern "C" cublasStatus_t cublasZsyr_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, const cuDoubleComplex* alpha, const cuDoubleComplex* x, int incx, cuDoubleComplex* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyr(handle, true, NormalizeUplo(uplo), n, alpha, x, incx, A, lda, 3,
                  opencuda::cublas::kRankUpdTZ, "cublasZsyr_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZsyrV2Fn>("cublas", "cublasZsyr_v2", handle, uplo, n, alpha, x, incx, A, lda);
}

// ════════════════════════════════════════════════════════════════════════════
// syr _v2_64。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSsyr_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, const float* alpha, const float* x, int64_t incx, float* A, int64_t lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyr(handle, true, NormalizeUplo(uplo), n, alpha, x, incx, A, lda, 0,
                  opencuda::cublas::kRankUpdTS, "cublasSsyr_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Ssyr64Fn>("cublas", "cublasSsyr_v2_64", handle, uplo, n, alpha, x, incx, A, lda);
}

extern "C" cublasStatus_t cublasDsyr_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, const double* alpha, const double* x, int64_t incx, double* A, int64_t lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyr(handle, true, NormalizeUplo(uplo), n, alpha, x, incx, A, lda, 1,
                  opencuda::cublas::kRankUpdTD, "cublasDsyr_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Dsyr64Fn>("cublas", "cublasDsyr_v2_64", handle, uplo, n, alpha, x, incx, A, lda);
}

extern "C" cublasStatus_t cublasCsyr_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, const cuComplex* alpha, const cuComplex* x, int64_t incx, cuComplex* A, int64_t lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyr(handle, true, NormalizeUplo(uplo), n, alpha, x, incx, A, lda, 2,
                  opencuda::cublas::kRankUpdTC, "cublasCsyr_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Csyr64Fn>("cublas", "cublasCsyr_v2_64", handle, uplo, n, alpha, x, incx, A, lda);
}

extern "C" cublasStatus_t cublasZsyr_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, const cuDoubleComplex* alpha, const cuDoubleComplex* x, int64_t incx, cuDoubleComplex* A, int64_t lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyr(handle, true, NormalizeUplo(uplo), n, alpha, x, incx, A, lda, 3,
                  opencuda::cublas::kRankUpdTZ, "cublasZsyr_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zsyr64Fn>("cublas", "cublasZsyr_v2_64", handle, uplo, n, alpha, x, incx, A, lda);
}

// ════════════════════════════════════════════════════════════════════════════
// syr2 _v2（S/D/C/Z）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSsyr2_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, const float* alpha, const float* x, int incx, const float* y, int incy, float* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyr2(handle, true, NormalizeUplo(uplo), n, alpha, x, incx, y, incy, A, lda, 0,
                   opencuda::cublas::kRankUpdTS, "cublasSsyr2_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Ssyr2V2Fn>("cublas", "cublasSsyr2_v2", handle, uplo, n, alpha, x, incx, y, incy, A, lda);
}

extern "C" cublasStatus_t cublasDsyr2_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, const double* alpha, const double* x, int incx, const double* y, int incy, double* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyr2(handle, true, NormalizeUplo(uplo), n, alpha, x, incx, y, incy, A, lda, 1,
                   opencuda::cublas::kRankUpdTD, "cublasDsyr2_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Dsyr2V2Fn>("cublas", "cublasDsyr2_v2", handle, uplo, n, alpha, x, incx, y, incy, A, lda);
}

extern "C" cublasStatus_t cublasCsyr2_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, const cuComplex* alpha, const cuComplex* x, int incx, const cuComplex* y, int incy, cuComplex* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyr2(handle, true, NormalizeUplo(uplo), n, alpha, x, incx, y, incy, A, lda, 2,
                   opencuda::cublas::kRankUpdTC, "cublasCsyr2_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Csyr2V2Fn>("cublas", "cublasCsyr2_v2", handle, uplo, n, alpha, x, incx, y, incy, A, lda);
}

extern "C" cublasStatus_t cublasZsyr2_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, const cuDoubleComplex* alpha, const cuDoubleComplex* x, int incx, const cuDoubleComplex* y, int incy, cuDoubleComplex* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyr2(handle, true, NormalizeUplo(uplo), n, alpha, x, incx, y, incy, A, lda, 3,
                   opencuda::cublas::kRankUpdTZ, "cublasZsyr2_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zsyr2V2Fn>("cublas", "cublasZsyr2_v2", handle, uplo, n, alpha, x, incx, y, incy, A, lda);
}

// ════════════════════════════════════════════════════════════════════════════
// syr2 _v2_64。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSsyr2_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, const float* alpha, const float* x, int64_t incx, const float* y, int64_t incy, float* A, int64_t lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyr2(handle, true, NormalizeUplo(uplo), n, alpha, x, incx, y, incy, A, lda, 0,
                   opencuda::cublas::kRankUpdTS, "cublasSsyr2_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Ssyr264Fn>("cublas", "cublasSsyr2_v2_64", handle, uplo, n, alpha, x, incx, y, incy, A, lda);
}

extern "C" cublasStatus_t cublasDsyr2_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, const double* alpha, const double* x, int64_t incx, const double* y, int64_t incy, double* A, int64_t lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyr2(handle, true, NormalizeUplo(uplo), n, alpha, x, incx, y, incy, A, lda, 1,
                   opencuda::cublas::kRankUpdTD, "cublasDsyr2_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Dsyr264Fn>("cublas", "cublasDsyr2_v2_64", handle, uplo, n, alpha, x, incx, y, incy, A, lda);
}

extern "C" cublasStatus_t cublasCsyr2_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, const cuComplex* alpha, const cuComplex* x, int64_t incx, const cuComplex* y, int64_t incy, cuComplex* A, int64_t lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyr2(handle, true, NormalizeUplo(uplo), n, alpha, x, incx, y, incy, A, lda, 2,
                   opencuda::cublas::kRankUpdTC, "cublasCsyr2_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Csyr264Fn>("cublas", "cublasCsyr2_v2_64", handle, uplo, n, alpha, x, incx, y, incy, A, lda);
}

extern "C" cublasStatus_t cublasZsyr2_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, const cuDoubleComplex* alpha, const cuDoubleComplex* x, int64_t incx, const cuDoubleComplex* y, int64_t incy, cuDoubleComplex* A, int64_t lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyr2(handle, true, NormalizeUplo(uplo), n, alpha, x, incx, y, incy, A, lda, 3,
                   opencuda::cublas::kRankUpdTZ, "cublasZsyr2_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zsyr264Fn>("cublas", "cublasZsyr2_v2_64", handle, uplo, n, alpha, x, incx, y, incy, A, lda);
}

// ════════════════════════════════════════════════════════════════════════════
// hpr _v2（C/Z；alpha **实数**指针；packed 无 lda）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasChpr_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, const float* alpha, const cuComplex* x, int incx, cuComplex* AP) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHpr(handle, true, NormalizeUplo(uplo), n, alpha, x, incx, AP, 0,
                  opencuda::cublas::kRankUpdTC, "cublasChpr_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ChprV2Fn>("cublas", "cublasChpr_v2", handle, uplo, n, alpha, x, incx, AP);
}

extern "C" cublasStatus_t cublasZhpr_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, const double* alpha, const cuDoubleComplex* x, int incx, cuDoubleComplex* AP) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHpr(handle, true, NormalizeUplo(uplo), n, alpha, x, incx, AP, 1,
                  opencuda::cublas::kRankUpdTZ, "cublasZhpr_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZhprV2Fn>("cublas", "cublasZhpr_v2", handle, uplo, n, alpha, x, incx, AP);
}

// ════════════════════════════════════════════════════════════════════════════
// hpr _v2_64。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasChpr_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, const float* alpha, const cuComplex* x, int64_t incx, cuComplex* AP) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHpr(handle, true, NormalizeUplo(uplo), n, alpha, x, incx, AP, 0,
                  opencuda::cublas::kRankUpdTC, "cublasChpr_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Chpr64Fn>("cublas", "cublasChpr_v2_64", handle, uplo, n, alpha, x, incx, AP);
}

extern "C" cublasStatus_t cublasZhpr_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, const double* alpha, const cuDoubleComplex* x, int64_t incx, cuDoubleComplex* AP) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHpr(handle, true, NormalizeUplo(uplo), n, alpha, x, incx, AP, 1,
                  opencuda::cublas::kRankUpdTZ, "cublasZhpr_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zhpr64Fn>("cublas", "cublasZhpr_v2_64", handle, uplo, n, alpha, x, incx, AP);
}

// ════════════════════════════════════════════════════════════════════════════
// hpr2 _v2（C/Z；alpha 复数；packed 无 lda）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasChpr2_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, const cuComplex* alpha, const cuComplex* x, int incx, const cuComplex* y, int incy, cuComplex* AP) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHpr2(handle, true, NormalizeUplo(uplo), n, alpha, x, incx, y, incy, AP, 0,
                   opencuda::cublas::kRankUpdTC, "cublasChpr2_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Chpr2V2Fn>("cublas", "cublasChpr2_v2", handle, uplo, n, alpha, x, incx, y, incy, AP);
}

extern "C" cublasStatus_t cublasZhpr2_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, const cuDoubleComplex* alpha, const cuDoubleComplex* x, int incx, const cuDoubleComplex* y, int incy, cuDoubleComplex* AP) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHpr2(handle, true, NormalizeUplo(uplo), n, alpha, x, incx, y, incy, AP, 1,
                   opencuda::cublas::kRankUpdTZ, "cublasZhpr2_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zhpr2V2Fn>("cublas", "cublasZhpr2_v2", handle, uplo, n, alpha, x, incx, y, incy, AP);
}

// ════════════════════════════════════════════════════════════════════════════
// hpr2 _v2_64。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasChpr2_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, const cuComplex* alpha, const cuComplex* x, int64_t incx, const cuComplex* y, int64_t incy, cuComplex* AP) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHpr2(handle, true, NormalizeUplo(uplo), n, alpha, x, incx, y, incy, AP, 0,
                   opencuda::cublas::kRankUpdTC, "cublasChpr2_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Chpr264Fn>("cublas", "cublasChpr2_v2_64", handle, uplo, n, alpha, x, incx, y, incy, AP);
}

extern "C" cublasStatus_t cublasZhpr2_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, const cuDoubleComplex* alpha, const cuDoubleComplex* x, int64_t incx, const cuDoubleComplex* y, int64_t incy, cuDoubleComplex* AP) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHpr2(handle, true, NormalizeUplo(uplo), n, alpha, x, incx, y, incy, AP, 1,
                   opencuda::cublas::kRankUpdTZ, "cublasZhpr2_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zhpr264Fn>("cublas", "cublasZhpr2_v2_64", handle, uplo, n, alpha, x, incx, y, incy, AP);
}

// ════════════════════════════════════════════════════════════════════════════
// v1 legacy（16 个）—— 无 handle、char uplo、alpha 传值（hpr 实数 / hpr2 复数）、
// 默认流、void 返回、hpr/hpr2 无 lda。准入失败 → 转发官方 v1（官方自己面对；
// 官方 v1 毒化共享堆 → 单测不调官方 v1）。
// **v1 geru = ger（无共轭）** —— variant 0 + ger 族计数（探针钉死的 v1 怪癖）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" void cublasSger(int m, int n, float alpha, const float* x, int incx, const float* y, int incy, float* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGer(nullptr, false, m, n, &alpha, x, incx, y, incy, A, lda,
                  opencuda::kernels::kUpdateGerPlain, opencuda::cublas::kRankUpdFamGer, 0,
                  opencuda::cublas::kRankUpdTS, "cublasSger", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<SgerV1Fn>("cublas", "cublasSger", m, n, alpha, x, incx, y, incy, A, lda);
}

extern "C" void cublasDger(int m, int n, double alpha, const double* x, int incx, const double* y, int incy, double* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGer(nullptr, false, m, n, &alpha, x, incx, y, incy, A, lda,
                  opencuda::kernels::kUpdateGerPlain, opencuda::cublas::kRankUpdFamGer, 1,
                  opencuda::cublas::kRankUpdTD, "cublasDger", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<DgerV1Fn>("cublas", "cublasDger", m, n, alpha, x, incx, y, incy, A, lda);
}

extern "C" void cublasCgerc(int m, int n, cuComplex alpha, const cuComplex* x, int incx, const cuComplex* y, int incy, cuComplex* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGer(nullptr, false, m, n, &alpha, x, incx, y, incy, A, lda,
                  opencuda::kernels::kUpdateGerConjY, opencuda::cublas::kRankUpdFamGerc, 2,
                  opencuda::cublas::kRankUpdTC, "cublasCgerc", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<CgercV1Fn>("cublas", "cublasCgerc", m, n, alpha, x, incx, y, incy, A, lda);
}

extern "C" void cublasZgerc(int m, int n, cuDoubleComplex alpha, const cuDoubleComplex* x, int incx, const cuDoubleComplex* y, int incy, cuDoubleComplex* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGer(nullptr, false, m, n, &alpha, x, incx, y, incy, A, lda,
                  opencuda::kernels::kUpdateGerConjY, opencuda::cublas::kRankUpdFamGerc, 3,
                  opencuda::cublas::kRankUpdTZ, "cublasZgerc", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ZgercV1Fn>("cublas", "cublasZgerc", m, n, alpha, x, incx, y, incy, A, lda);
}

// v1 geru：**无共轭（= ger）** —— 探针 v1 geru_z_dump/geru_c_dump 钉死
// （x=1+2i,y=1+i → 官方 = x·y = -1+3i）。variant 0 + ger 族计数。
extern "C" void cublasCgeru(int m, int n, cuComplex alpha, const cuComplex* x, int incx, const cuComplex* y, int incy, cuComplex* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGer(nullptr, false, m, n, &alpha, x, incx, y, incy, A, lda,
                  opencuda::kernels::kUpdateGerPlain, opencuda::cublas::kRankUpdFamGer, 2,
                  opencuda::cublas::kRankUpdTC, "cublasCgeru", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<CgeruV1Fn>("cublas", "cublasCgeru", m, n, alpha, x, incx, y, incy, A, lda);
}

extern "C" void cublasZgeru(int m, int n, cuDoubleComplex alpha, const cuDoubleComplex* x, int incx, const cuDoubleComplex* y, int incy, cuDoubleComplex* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGer(nullptr, false, m, n, &alpha, x, incx, y, incy, A, lda,
                  opencuda::kernels::kUpdateGerPlain, opencuda::cublas::kRankUpdFamGer, 3,
                  opencuda::cublas::kRankUpdTZ, "cublasZgeru", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ZgeruV1Fn>("cublas", "cublasZgeru", m, n, alpha, x, incx, y, incy, A, lda);
}

extern "C" void cublasSsyr(char uplo, int n, float alpha, const float* x, int incx, float* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyr(nullptr, false, NormalizeUploChar(uplo), n, &alpha, x, incx, A, lda, 0,
                  opencuda::cublas::kRankUpdTS, "cublasSsyr", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<SsyrV1Fn>("cublas", "cublasSsyr", uplo, n, alpha, x, incx, A, lda);
}

extern "C" void cublasDsyr(char uplo, int n, double alpha, const double* x, int incx, double* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyr(nullptr, false, NormalizeUploChar(uplo), n, &alpha, x, incx, A, lda, 1,
                  opencuda::cublas::kRankUpdTD, "cublasDsyr", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<DsyrV1Fn>("cublas", "cublasDsyr", uplo, n, alpha, x, incx, A, lda);
}

extern "C" void cublasSsyr2(char uplo, int n, float alpha, const float* x, int incx, const float* y, int incy, float* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyr2(nullptr, false, NormalizeUploChar(uplo), n, &alpha, x, incx, y, incy, A, lda, 0,
                   opencuda::cublas::kRankUpdTS, "cublasSsyr2", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<Ssyr2V1Fn>("cublas", "cublasSsyr2", uplo, n, alpha, x, incx, y, incy, A, lda);
}

extern "C" void cublasDsyr2(char uplo, int n, double alpha, const double* x, int incx, const double* y, int incy, double* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSyr2(nullptr, false, NormalizeUploChar(uplo), n, &alpha, x, incx, y, incy, A, lda, 1,
                   opencuda::cublas::kRankUpdTD, "cublasDsyr2", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<Dsyr2V1Fn>("cublas", "cublasDsyr2", uplo, n, alpha, x, incx, y, incy, A, lda);
}

extern "C" void cublasChpr(char uplo, int n, float alpha, const cuComplex* x, int incx, cuComplex* AP) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHpr(nullptr, false, NormalizeUploChar(uplo), n, &alpha, x, incx, AP, 0,
                  opencuda::cublas::kRankUpdTC, "cublasChpr", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ChprV1Fn>("cublas", "cublasChpr", uplo, n, alpha, x, incx, AP);
}

extern "C" void cublasZhpr(char uplo, int n, double alpha, const cuDoubleComplex* x, int incx, cuDoubleComplex* AP) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHpr(nullptr, false, NormalizeUploChar(uplo), n, &alpha, x, incx, AP, 1,
                  opencuda::cublas::kRankUpdTZ, "cublasZhpr", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ZhprV1Fn>("cublas", "cublasZhpr", uplo, n, alpha, x, incx, AP);
}

extern "C" void cublasChpr2(char uplo, int n, cuComplex alpha, const cuComplex* x, int incx, const cuComplex* y, int incy, cuComplex* AP) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHpr2(nullptr, false, NormalizeUploChar(uplo), n, &alpha, x, incx, y, incy, AP, 0,
                   opencuda::cublas::kRankUpdTC, "cublasChpr2", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<Chpr2V1Fn>("cublas", "cublasChpr2", uplo, n, alpha, x, incx, y, incy, AP);
}

extern "C" void cublasZhpr2(char uplo, int n, cuDoubleComplex alpha, const cuDoubleComplex* x, int incx, const cuDoubleComplex* y, int incy, cuDoubleComplex* AP) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalHpr2(nullptr, false, NormalizeUploChar(uplo), n, &alpha, x, incx, y, incy, AP, 1,
                   opencuda::cublas::kRankUpdTZ, "cublasZhpr2", &status)) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<Zhpr2V1Fn>("cublas", "cublasZhpr2", uplo, n, alpha, x, incx, y, incy, AP);
}

// ── 对外观测钩子（opencuda_cublas_rankkupd_* → 被 cublas 产物 hook_patterns
//    导出；零行为变化）──────────────────────────────────────────────────────────

// rank-k update 族本地路径累计次数（七族之和）。
extern "C" unsigned long long opencuda_cublas_rankkupd_local_count(void) {
  opencuda::cublas::RankUpdStats& stats = opencuda::cublas::RankUpdStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local;
}
// ger 族本地路径累计次数（含 v1 geru —— 无共轭 = ger 语义）。
extern "C" unsigned long long opencuda_cublas_rankkupd_ger_local_count(void) {
  opencuda::cublas::RankUpdStats& stats = opencuda::cublas::RankUpdStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.ger_local;
}
// gerc 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_rankkupd_gerc_local_count(void) {
  opencuda::cublas::RankUpdStats& stats = opencuda::cublas::RankUpdStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.gerc_local;
}
// geru 族本地路径累计次数（v2；v1 geru 计入 ger）。
extern "C" unsigned long long opencuda_cublas_rankkupd_geru_local_count(void) {
  opencuda::cublas::RankUpdStats& stats = opencuda::cublas::RankUpdStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.geru_local;
}
// syr 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_rankkupd_syr_local_count(void) {
  opencuda::cublas::RankUpdStats& stats = opencuda::cublas::RankUpdStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.syr_local;
}
// syr2 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_rankkupd_syr2_local_count(void) {
  opencuda::cublas::RankUpdStats& stats = opencuda::cublas::RankUpdStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.syr2_local;
}
// hpr 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_rankkupd_hpr_local_count(void) {
  opencuda::cublas::RankUpdStats& stats = opencuda::cublas::RankUpdStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.hpr_local;
}
// hpr2 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_rankkupd_hpr2_local_count(void) {
  opencuda::cublas::RankUpdStats& stats = opencuda::cublas::RankUpdStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.hpr2_local;
}
// S 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_rankkupd_s_local_count(void) {
  opencuda::cublas::RankUpdStats& stats = opencuda::cublas::RankUpdStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.s_local;
}
// D 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_rankkupd_d_local_count(void) {
  opencuda::cublas::RankUpdStats& stats = opencuda::cublas::RankUpdStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.d_local;
}
// C 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_rankkupd_c_local_count(void) {
  opencuda::cublas::RankUpdStats& stats = opencuda::cublas::RankUpdStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.c_local;
}
// Z 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_rankkupd_z_local_count(void) {
  opencuda::cublas::RankUpdStats& stats = opencuda::cublas::RankUpdStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.z_local;
}
// 某个准入拒绝原因的累计次数。reason 越界返回 0。
extern "C" unsigned long long opencuda_cublas_rankkupd_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kRankUpdRejectReasonCount) {
    return 0;
  }
  opencuda::cublas::RankUpdStats& stats = opencuda::cublas::RankUpdStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}
// 一行摘要（「name=count;...;local=N」）。返回内部缓冲指针（调用方不得保存/跨线程）。
extern "C" const char* opencuda_cublas_rankkupd_reject_summary(void) {
  opencuda::cublas::RankUpdStats& stats = opencuda::cublas::RankUpdStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}
// 清空全部准入计数与摘要（单测/差分每个用例开始前调用）。
extern "C" void opencuda_cublas_rankkupd_admit_reset_stats(void) {
  opencuda::cublas::RankUpdStats& stats = opencuda::cublas::RankUpdStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kRankUpdRejectReasonCount; ++reason) {
    stats.reject[static_cast<size_t>(reason)] = 0;
  }
  stats.local = 0;
  stats.ger_local = 0;
  stats.gerc_local = 0;
  stats.geru_local = 0;
  stats.syr_local = 0;
  stats.syr2_local = 0;
  stats.hpr_local = 0;
  stats.hpr2_local = 0;
  stats.s_local = 0;
  stats.d_local = 0;
  stats.c_local = 0;
  stats.z_local = 0;
  // 摘要重建（而非 clear）：reset 后 summary 语义 = 全 0 摘要，钩子随时可查。
  opencuda::cublas::RebuildRankUpdSummaryLocked(&stats);
}