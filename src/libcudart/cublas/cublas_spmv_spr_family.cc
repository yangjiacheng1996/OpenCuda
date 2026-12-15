// OpenCuda · cuBLAS · **spmv/spr/spr2 对称 packed 族**
// （{S,D}spmv{,_v2,_v2_64} + {S,D}spr{,_v2,_v2_64} + {S,D}spr2{,_v2,_v2_64} —— 18 个强定义）
//
// 任务：T-cublas-v1-l3-spmvsprs · SA-0135（阶段 3 批 11：spmv/spr/spr2 18 符号 W→T）
//
// ── 本文件负责的符号（full_surface W 行实核 18 个）──────────────────────────────
//
//   {S,D}spmv（v1 base，2）+ {S,D}spmv_v2（2）+ {S,D}spmv_v2_64（2）
//   + {S,D}spr（v1 base，2）+ {S,D}spr_v2（2）+ {S,D}spr_v2_64（2）
//   + {S,D}spr2（v1 base，2）+ {S,D}spr2_v2（2）+ {S,D}spr2_v2_64（2）。
//   **仅实数**（复数无此族 —— fact-base 实核 + cublas_api.h 实核）；零 Xt 零 Batched。
//   spmv 有 α/β（v2 指针 → pointer mode 面存在；v1 传值）；**spr/spr2 无 beta**
//   （cublas_api.h L2302-2326 / L2492-2534 实核 —— 任务书「spr/spr2 有 αβ」描述
//   与头文件不符，预设纠正实例申报）。
//
// ── 语义与实现方式（全部 SA-0135 探针钉死，2026-12-15，~/sa0135/probe/ + out/）──
//
//   **本地路径 = 新内核 spmv_spr_kernel.cu**（spmv 镜像读取 + M-E 状态机；spr/spr2
//   packed 更新 c2/d1 FMA 结构逐位）。
//   **packed 布局 H0（锚定钉死）**：L = 列主序下三角 packed（列 j = rows j..n-1，
//   slot = i + j(2n-j-1)/2）；U = 列主序上三角 packed（列 j = rows 0..j，slot =
//   j(j+1)/2 + i）。证据：anchor_*（官方 symm 完整矩阵锚 vs spmv **逐位一致**
//   S/D × L/U）+ mirror_*（非对称判别：M0+H0 e=0 / 只读存储 e=106·112 / 行主序
//   H1 e=4.0 全分离）+ spr/spr2 H1 对照 e~7e10。
//   **spmv 镜像读取（M0，symm 先例 packed 形态）**：读 uplo 三角 + 三角外**转置
//   交换**读 (j,i) 镜像补齐。⚠ (max,min) 公式对 U 不等价（探针首版 bug 已修）。
//   **spmv α/β 状态机 M-E（11 case × 4 组合）**：
//     β==0      → y[i] = α·sum_i（朴素读 AP/x —— α=0 时 0·NaN=NaN 仍传播；不读 y）；
//     α==0∧β≠0 → y[i] = β·y[i]（完全不读 AP/x）；
//     其余      → y[i] = α·sum_i + β·y[i]（朴素全读；NaN/inf 自然传播）。
//   ⚠ 与 symm α0β0 写零语义、symv 恒读先例都不同 —— 禁外推纪律的回报。
//   **spr FMA c2 = fma(α·x_i, x_j, old)**（S/D × L/U 全 28/28 逐位；⚠ ≠ SA-0121
//   syr 的 c1 = fma(α, x_i·x_j, old) —— packed 与完整矩阵版结构异）。
//   **spr2 FMA d1 = fma(α·y_i, x_j, fma(α·x_i, y_j, old))**（嵌套；内层 = x·y 项；
//   28/28 逐位；= SA-0121 syr2 同款）。**spr/spr2 α==0 → AP 完全不动**（不读 x
//   不写 —— a0_* 4 组合）。**写域严格 n(n+1)/2**（NaN padding 审计 8/8 保持）。
//
//   **incx/incy**：=1 本地；=0 → rc=7（spmv XERBLA p6/p9；spr p5）；≥2 官方真
//   stride / 负值官方自有效果（不崩）—— 本地只支持 inc==1（余转发；官方自己面对）。
//
//   **混叠**：y==x / x==AP / y==AP —— 官方不校验（rc=0 输出未定义，alias_* 探针）
//   → 本地 overlap 判据拒绝转发（精确保持官方行为；spmv/spr2 三对区间、spr 一对）。
//
//   **NULL（null_* 探针 13 case）**：handle → rc=1 不崩不毒化；AP/x/y → rc=0 但
//   **毒化 create**（异步 fault 族）→ 绝不本地、绝不进共享套件；alpha/beta →
//   rc=7 同步拒（干净）。全部转发忠实。
//
//   **容差口径**：spmv = matvec 族容差（tol_* 探针 480 组合：S worst 1.2e-7 →
//   rtol=1e-5 裕量 83×；D 2.5e-16 → rtol=1e-10）；spr/spr2 = **逐位**（c2/d1
//   结构钉死 —— SA-0121 实数 update 族逐位先例）。
//
// ── 准入（拒绝即计数 + 转发；原因枚举见 cublas_spmv_spr_stats.h）────────────────
//
//   ① handle 非空（仅 v2；官方 NULL handle rc=1 不崩 —— null_handle 探针）
//   ② 指针非空（AP/x 恒；y 对 spmv/spr2；alpha 恒；beta 对 spmv。官方 NULL 数据
//      指针 rc=0 但毒化 create / NULL alpha·beta rc=7 —— 都转发忠实）
//   ③ uplo ∈ {L, U}（含 FULL=2/非法 → 官方 rc=7 XERBLA p1）
//   ④ 维度为正（n>0；n=0 官方 rc=0 no-op；n<0 官方 rc=7 p2）
//   ⑤ incx == 1（且 spmv/spr2 incy == 1；官方 =0 rc=7 / ≥2 真 stride / 负值自有
//      效果 —— 内核只表达连续步长）
//   ⑥ 维度 ≤ INT32_MAX 且 AP 跨度 n(n+1)/2 ≤ INT32_MAX（内核 int 索引 UB 防线；
//      _64 超位转发）
//   ⑦ **无混叠**（AP/x/y 地址区间两两不重叠；重叠 → 转发保持官方行为）
//   ⑧ pointer mode == HOST（仅 v2；DEVICE 官方工作且与 HOST 逐位一致 —— pm_*
//      探针 → 转发 = hybrid 正常面，非 EP）
//   ⑨ stream 可解析（v2 公开 getter；v1 = 默认流）
//   无上下文 → 转发放行不计原因；启动失败 → 绝不转发（driver_launch）。
//
// ── v1 base（6 个：spmv 2 + spr 2 + spr2 2）────────────────────────────────────
//
//   char 参数（cublas.h 实证：spmv L427-429 / spr L489-490 / spr2 L521-523）：
//   uplo 'l'/'L'/'u'/'U'；无 handle/默认流/void 返回；spmv α/β **传值**（栈地址
//   天然 HOST）；spr/spr2 α 传值。官方 v1 **不毒化**（v1_poison 探针：v1 后
//   create+v2 全正确 —— 与 trsv/tpsv/symm 同，异于 v1 hemv 先例）。v1 本地路径 =
//   内核异步（v1sync2 先例）。单测仍沿 SA-0120 纪律用 CPU 参照，不调官方 v1。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D）：18 个符号全部由 libcublas.so.13 导出（full_surface 实核）；
// libcublasLt 不导出 → 库标识 = "cublas"。钩子 opencuda_cublas_{spmv,spr,spr2}_*
// 只出现在本产物（carriers hook_patterns ["opencuda_cublas_*"] 覆盖）。
//
// ── 签名陷阱与注释风格（SA-0097/0105/0111~0134 同款纪律）──────────────────────
//
//   * 兜底转发一律**显式 typedef**（18 个 Fn 手写，逐字对齐 cublas_api.h /
//     cublas.h）；
//   * gen_forwarders.py 按「行首完整定义形态」扫强定义 → 强定义**写在一行里**，
//     且本文件只用 // 行注释、注释里不写任何符号的完整定义形态；
//   * v1 base 名在 cublas_v2.h 有 #define → _v2 兼容宏，但本文件**不含**
//     cublas_v2.h / cublas.h（只含 cublas_api.h —— 不声明 base 名、无宏）→
//     定义不被改写、无声明冲突。

#include <cublas_api.h>
#include <cuda.h>  // CUresult / CUstream / CUdeviceptr（不调用任何驱动的头文件函数）

#include <cstdint>

#include "forward/forward_dispatch.h"
#include "kernels/gemm_launcher.h"  // kGemmNoContext
#include "kernels/spmv_spr_launcher.h"
#include "libcudart/cublas/cublas_spmv_spr_stats.h"
#include "libcudart/cublas/cublas_typed_gemm_common.h"  // ResolveStream / ResolveGetPointerMode / MapDriverErrorToCublasStatus（只 include 不改）

namespace {

using opencuda::cublas::NoteSpmvSprLocal;
using opencuda::cublas::NoteSpmvSprReject;
using opencuda::kernels::SpmvProblem;
using opencuda::kernels::SprProblem;
using opencuda::kernels::Spr2Problem;
using opencuda::kernels::SpmvSprType;

// 拒绝原因短名（枚举在 cublas_spmv_spr_stats.h；顺序 = 检查顺序）。
constexpr int kRNullHandle = opencuda::cublas::kSpmvSprRejectNullHandle;
constexpr int kRNullPointer = opencuda::cublas::kSpmvSprRejectNullPointer;
constexpr int kRUploInvalid = opencuda::cublas::kSpmvSprRejectUploInvalid;
constexpr int kRShapeNonPositive = opencuda::cublas::kSpmvSprRejectShapeNonPositive;
constexpr int kRIncNotOne = opencuda::cublas::kSpmvSprRejectIncNotOne;
constexpr int kRDimTooLarge = opencuda::cublas::kSpmvSprRejectDimTooLarge;
constexpr int kROverlap = opencuda::cublas::kSpmvSprRejectOverlap;
constexpr int kRPointerMode = opencuda::cublas::kSpmvSprRejectPointerMode;
constexpr int kRStream = opencuda::cublas::kSpmvSprRejectStream;
constexpr int kRDriverLaunch = opencuda::cublas::kSpmvSprRejectDriverLaunch;

using opencuda::cublas::typedgemm::MapDriverErrorToCublasStatus;
using opencuda::cublas::typedgemm::ResolveGetPointerMode;
using opencuda::cublas::typedgemm::ResolveStream;

// ── 18 个官方签名的显式 typedef（逐字对齐 cublas_api.h / cublas.h）──────────────
// spmv v2（S/D；int 维度；alpha/beta 指针）。
using SspmvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const float*, const float*, const float*, int, const float*, float*, int);
using DspmvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const double*, const double*, const double*, int, const double*, double*, int);
// spmv _v2_64（S/D；int64 维度）。
using Sspmv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const float*, const float*, const float*, int64_t, const float*, float*, int64_t);
using Dspmv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const double*, const double*, const double*, int64_t, const double*, double*, int64_t);
// spr v2（S/D；**无 beta**）。
using SsprV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const float*, const float*, int, float*);
using DsprV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const double*, const double*, int, double*);
// spr _v2_64（S/D）。
using Sspr64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const float*, const float*, int64_t, float*);
using Dspr64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const double*, const double*, int64_t, double*);
// spr2 v2（S/D；**无 beta**）。
using Sspr2V2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const float*, const float*, int, const float*, int, float*);
using Dspr2V2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const double*, const double*, int, const double*, int, double*);
// spr2 _v2_64（S/D）。
using Sspr264Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const float*, const float*, int64_t, const float*, int64_t, float*);
using Dspr264Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const double*, const double*, int64_t, const double*, int64_t, double*);
// spmv v1 base（S/D；cublas.h：char 参数、无 handle、**alpha/beta 传值**、void 返回）。
using SspmvV1Fn = void (*)(char, int, float, const float*, const float*, int, float, float*, int);
using DspmvV1Fn = void (*)(char, int, double, const double*, const double*, int, double, double*, int);
// spr v1 base（S/D）。
using SsprV1Fn = void (*)(char, int, float, const float*, int, float*);
using DsprV1Fn = void (*)(char, int, double, const double*, int, double*);
// spr2 v1 base（S/D）。
using Sspr2V1Fn = void (*)(char, int, float, const float*, int, const float*, int, float*);
using Dspr2V1Fn = void (*)(char, int, double, const double*, int, const double*, int, double*);

// ── 归一化（枚举/char → 内核整数；-1 = 转发）──────────────────────────────────
inline int NormalizeUplo(cublasFillMode_t uplo) {
  if (uplo == CUBLAS_FILL_MODE_LOWER) return 0;
  if (uplo == CUBLAS_FILL_MODE_UPPER) return 1;
  return -1;  // FULL=2 / 非法 → 官方 rc=7 XERBLA p1（deg_uplo7/uplofull 探针）
}
inline int NormalizeUploChar(char uplo) {
  if (uplo == 'l' || uplo == 'L') return 0;
  if (uplo == 'u' || uplo == 'U') return 1;
  return -1;  // 其余 → 官方 XERBLA no-op（v1 面；SA-0128 v1deg 同款）
}

// 维度上限：每参数 ≤ INT32_MAX 且 AP 跨度 ≤ INT32_MAX（内核 int 索引；跨度检查
// 让「每参数都合法但乘积超 int32」的组合也转发）。
constexpr int64_t kMaxDimension = 2147483647LL;

// 元素字节数（overlap 字节计算用；仅实数 4/8）。
inline int64_t ElemSize(SpmvSprType t) {
  return (t == SpmvSprType::kF32) ? 4 : 8;
}

// pointer mode 检查（必须 HOST —— DEVICE → 转发 = hybrid 正常面，非 EP；pm_*
// 探针：官方 DEVICE 与 HOST 逐位一致）。⚠ 不复用 typedgemm::CheckPointerModeHost
// （它计 typedgemm 的计数器 —— 会污染别族观测）；用同一公开 getter + 本族计数器
// （symmhemm 同款）。
bool CheckPointerModeHostSpmvSpr(cublasHandle_t handle) {
  opencuda::cublas::typedgemm::GetPointerModeFn get = ResolveGetPointerMode();
  if (get == nullptr) {
    NoteSpmvSprReject(kRPointerMode);
    return false;
  }
  cublasPointerMode_t mode = CUBLAS_POINTER_MODE_DEVICE;
  if (get(handle, &mode) != CUBLAS_STATUS_SUCCESS) {
    NoteSpmvSprReject(kRPointerMode);
    return false;
  }
  if (mode != CUBLAS_POINTER_MODE_HOST) {
    NoteSpmvSprReject(kRPointerMode);
    return false;
  }
  return true;
}

// 本地启动收尾（tpsv/symmhemm 同款）：
//   kGemmNoContext → false（一批都没启动 → 上层转发放行，不计原因）；
//   0 / 其他       → true（计数 local；成功 SUCCESS / 失败映射、绝不转发）。
bool FinishSpmvSprLocal(int lrc, int op_fam, int type_fam, const char* symbol,
                        cublasStatus_t* status) {
  if (lrc == opencuda::kernels::kGemmNoContext) {
    return false;
  }
  NoteSpmvSprLocal(op_fam, type_fam);
  opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
  if (lrc == 0) {
    *status = CUBLAS_STATUS_SUCCESS;
    return true;
  }
  NoteSpmvSprReject(kRDriverLaunch);
  *status = MapDriverErrorToCublasStatus(lrc);
  return true;
}

// ── spmv/spr/spr2 本地核心（v1/v2/_v2/_v2_64 共用）──────────────────────────────
// op：kSpmvSprOpSpmv / kSpmvSprOpSpr / kSpmvSprOpSpr2。
// spr：beta/y/incy 忽略（传 nullptr/0）；spmv：全用；spr2：y/incy 用、beta 无。
// is_v2=false（v1）：跳过 ①⑧⑨（无 handle/指针模式无关（传值栈地址）/默认流）。
bool TryLocalSpmvSpr(int op, cublasHandle_t handle, bool is_v2, int uplo, int64_t n,
                     const void* alpha, const void* beta, const void* AP, const void* x,
                     int64_t incx, const void* y, int64_t incy, SpmvSprType type, int op_fam,
                     int type_fam, const char* symbol, cublasStatus_t* status) {
  // ① handle 非空（仅 v2；官方 NULL handle rc=1 不崩不毒化 → 交给官方）。
  if (is_v2 && handle == nullptr) {
    NoteSpmvSprReject(kRNullHandle);
    return false;
  }
  // ② 指针非空（官方：AP/x/y NULL → rc=0 但毒化 create；alpha/beta NULL → rc=7
  //    同步拒 —— 都转发忠实，绝不本地）。
  if (AP == nullptr || x == nullptr || alpha == nullptr) {
    NoteSpmvSprReject(kRNullPointer);
    return false;
  }
  if (op != opencuda::cublas::kSpmvSprOpSpr && y == nullptr) {
    NoteSpmvSprReject(kRNullPointer);
    return false;
  }
  if (op == opencuda::cublas::kSpmvSprOpSpmv && beta == nullptr) {
    NoteSpmvSprReject(kRNullPointer);
    return false;
  }
  // ③ uplo ∈ {L, U}（FULL/非法 → 官方 rc=7 XERBLA p1）。
  if (uplo < 0) {
    NoteSpmvSprReject(kRUploInvalid);
    return false;
  }
  // ④ 维度为正（n=0 官方 rc=0 no-op；n<0 官方 rc=7 p2 → 转发）。
  if (n <= 0) {
    NoteSpmvSprReject(kRShapeNonPositive);
    return false;
  }
  // ⑤ incx == 1（且 spmv/spr2 incy == 1；官方 =0 rc=7 / ≥2 真 stride / 负值官方
  //    自有效果 —— 内核只表达连续步长；余转发，官方自己面对）。
  if (incx != 1) {
    NoteSpmvSprReject(kRIncNotOne);
    return false;
  }
  if (op != opencuda::cublas::kSpmvSprOpSpr && incy != 1) {
    NoteSpmvSprReject(kRIncNotOne);
    return false;
  }
  // ⑥ 维度上限 + AP 跨度（内核 int 索引 UB 防线；_64 超位转发）。
  if (n > kMaxDimension) {
    NoteSpmvSprReject(kRDimTooLarge);
    return false;
  }
  const int64_t ap_elems = n * (n + 1) / 2;  // n ≤ INT32_MAX → ≤ ~2^62，int64 安全
  if (ap_elems > kMaxDimension) {
    NoteSpmvSprReject(kRDimTooLarge);
    return false;
  }
  // ⑦ 混叠：AP/x/y 地址区间两两重叠 → 转发（官方不校验输出未定义 —— alias_*
  //    探针；转发精确保持官方行为）。半开区间 [base, base+bytes)。
  //    spmv/spr2：AP/x/y 三对；spr：AP/x 一对（y 无）。
  {
    const int64_t es = ElemSize(type);
    const int64_t ap_bytes = ap_elems * es;  // ≤ 2^31 · 8 = 2^34，int64 安全
    const int64_t n_bytes = n * es;
    const uintptr_t ap_addr = reinterpret_cast<uintptr_t>(AP);
    const uintptr_t x_addr = reinterpret_cast<uintptr_t>(x);
    auto overlaps = [](uintptr_t a, int64_t ab, uintptr_t b, int64_t bb) {
      return (a < b + static_cast<uintptr_t>(bb)) && (b < a + static_cast<uintptr_t>(ab));
    };
    bool ov = overlaps(ap_addr, ap_bytes, x_addr, n_bytes);
    if (!ov && y != nullptr) {
      const uintptr_t y_addr = reinterpret_cast<uintptr_t>(y);
      ov = overlaps(ap_addr, ap_bytes, y_addr, n_bytes) ||
           overlaps(x_addr, n_bytes, y_addr, n_bytes);
    }
    if (ov) {
      NoteSpmvSprReject(kROverlap);
      return false;
    }
  }
  // ⑧ pointer mode == HOST（仅 v2；DEVICE → 转发 = hybrid 正常面）。
  //    v1 alpha/beta 传值（栈地址）→ 指针模式无关（沿 trsm/symm 先例）。
  if (is_v2 && !CheckPointerModeHostSpmvSpr(handle)) {
    return false;
  }
  // ⑨ stream（仅 v2）。
  CUstream stream = nullptr;
  if (is_v2) {
    if (!ResolveStream(handle, &stream)) {
      NoteSpmvSprReject(kRStream);
      return false;
    }
  }

  if (op == opencuda::cublas::kSpmvSprOpSpr) {
    SprProblem p;
    p.ap = const_cast<void*>(AP);  // in-place 读改写（官方签名 float* AP 非 const）
    p.x = x;
    p.n = static_cast<int>(n);
    p.uplo = uplo;
    p.alpha = alpha;  // host 指针（准入已确认 HOST / v1 栈地址；启动器按值解引用）
    p.stream = stream;
    const int lrc = opencuda::kernels::LaunchSpr(type, p);
    return FinishSpmvSprLocal(lrc, op_fam, type_fam, symbol, status);
  }
  if (op == opencuda::cublas::kSpmvSprOpSpr2) {
    Spr2Problem p;
    p.ap = const_cast<void*>(AP);
    p.x = x;
    p.y = y;
    p.n = static_cast<int>(n);
    p.uplo = uplo;
    p.alpha = alpha;
    p.stream = stream;
    const int lrc = opencuda::kernels::LaunchSpr2(type, p);
    return FinishSpmvSprLocal(lrc, op_fam, type_fam, symbol, status);
  }
  SpmvProblem p;
  p.ap = AP;
  p.x = x;
  p.y = const_cast<void*>(y);
  p.n = static_cast<int>(n);
  p.uplo = uplo;
  p.alpha = alpha;
  p.beta = beta;
  p.stream = stream;
  const int lrc = opencuda::kernels::LaunchSpmv(type, p);
  return FinishSpmvSprLocal(lrc, op_fam, type_fam, symbol, status);
}

// ── v1 本地核心（char 已归一化、无 handle、alpha/beta 传值栈地址、默认流）──────────
// 返回 true → 本地路径完结（v1 无返回值；成功或启动失败都不再转发）；
// false → 转发官方 v1（官方自己面对；v1 不毒化已探针实证，但单测仍用 CPU 参照）。
bool TryLocalSpmvV1(int uplo, int n, float alpha, const void* AP, const void* x, int incx,
                    float beta, void* y, int incy, SpmvSprType type, int type_fam,
                    const char* symbol) {
  const float alpha_v = alpha;  // 传值 → 栈地址（天然 HOST）
  const float beta_v = beta;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  return TryLocalSpmvSpr(opencuda::cublas::kSpmvSprOpSpmv, nullptr, false, uplo, n, &alpha_v,
                         &beta_v, AP, x, incx, y, incy, type,
                         opencuda::cublas::kSpmvSprOpSpmv, type_fam, symbol, &status);
}
bool TryLocalSpmvV1D(int uplo, int n, double alpha, const void* AP, const void* x, int incx,
                     double beta, void* y, int incy, SpmvSprType type, int type_fam,
                     const char* symbol) {
  const double alpha_v = alpha;
  const double beta_v = beta;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  return TryLocalSpmvSpr(opencuda::cublas::kSpmvSprOpSpmv, nullptr, false, uplo, n, &alpha_v,
                         &beta_v, AP, x, incx, y, incy, type,
                         opencuda::cublas::kSpmvSprOpSpmv, type_fam, symbol, &status);
}
bool TryLocalSprV1(int uplo, int n, float alpha, const void* x, int incx, void* AP,
                   SpmvSprType type, int type_fam, const char* symbol) {
  const float alpha_v = alpha;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  return TryLocalSpmvSpr(opencuda::cublas::kSpmvSprOpSpr, nullptr, false, uplo, n, &alpha_v,
                         nullptr, AP, x, incx, nullptr, 0, type,
                         opencuda::cublas::kSpmvSprOpSpr, type_fam, symbol, &status);
}
bool TryLocalSprV1D(int uplo, int n, double alpha, const void* x, int incx, void* AP,
                    SpmvSprType type, int type_fam, const char* symbol) {
  const double alpha_v = alpha;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  return TryLocalSpmvSpr(opencuda::cublas::kSpmvSprOpSpr, nullptr, false, uplo, n, &alpha_v,
                         nullptr, AP, x, incx, nullptr, 0, type,
                         opencuda::cublas::kSpmvSprOpSpr, type_fam, symbol, &status);
}
bool TryLocalSpr2V1(int uplo, int n, float alpha, const void* x, int incx, const void* y,
                    int incy, void* AP, SpmvSprType type, int type_fam, const char* symbol) {
  const float alpha_v = alpha;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  return TryLocalSpmvSpr(opencuda::cublas::kSpmvSprOpSpr2, nullptr, false, uplo, n, &alpha_v,
                         nullptr, AP, x, incx, y, incy, type,
                         opencuda::cublas::kSpmvSprOpSpr2, type_fam, symbol, &status);
}
bool TryLocalSpr2V1D(int uplo, int n, double alpha, const void* x, int incx, const void* y,
                     int incy, void* AP, SpmvSprType type, int type_fam, const char* symbol) {
  const double alpha_v = alpha;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  return TryLocalSpmvSpr(opencuda::cublas::kSpmvSprOpSpr2, nullptr, false, uplo, n, &alpha_v,
                         nullptr, AP, x, incx, y, incy, type,
                         opencuda::cublas::kSpmvSprOpSpr2, type_fam, symbol, &status);
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// spmv _v2（2 个）—— 强定义写在一行（gen_forwarders 自动剔除弱桩）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSspmv_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, const float* alpha, const float* AP, const float* x, int incx, const float* beta, float* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSpmvSpr(opencuda::cublas::kSpmvSprOpSpmv, handle, true, NormalizeUplo(uplo), n, alpha, beta, AP, x, incx, y, incy, SpmvSprType::kF32, opencuda::cublas::kSpmvSprOpSpmv, opencuda::cublas::kSpmvSprTS, "cublasSspmv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SspmvV2Fn>("cublas", "cublasSspmv_v2", handle, uplo, n, alpha, AP, x, incx, beta, y, incy);
}

extern "C" cublasStatus_t cublasDspmv_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, const double* alpha, const double* AP, const double* x, int incx, const double* beta, double* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSpmvSpr(opencuda::cublas::kSpmvSprOpSpmv, handle, true, NormalizeUplo(uplo), n, alpha, beta, AP, x, incx, y, incy, SpmvSprType::kF64, opencuda::cublas::kSpmvSprOpSpmv, opencuda::cublas::kSpmvSprTD, "cublasDspmv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DspmvV2Fn>("cublas", "cublasDspmv_v2", handle, uplo, n, alpha, AP, x, incx, beta, y, incy);
}

// ════════════════════════════════════════════════════════════════════════════
// spmv _v2_64（2 个；int64 维度 → ⑥ 范围检查）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSspmv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, const float* alpha, const float* AP, const float* x, int64_t incx, const float* beta, float* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSpmvSpr(opencuda::cublas::kSpmvSprOpSpmv, handle, true, NormalizeUplo(uplo), n, alpha, beta, AP, x, incx, y, incy, SpmvSprType::kF32, opencuda::cublas::kSpmvSprOpSpmv, opencuda::cublas::kSpmvSprTS, "cublasSspmv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Sspmv64Fn>("cublas", "cublasSspmv_v2_64", handle, uplo, n, alpha, AP, x, incx, beta, y, incy);
}

extern "C" cublasStatus_t cublasDspmv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, const double* alpha, const double* AP, const double* x, int64_t incx, const double* beta, double* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSpmvSpr(opencuda::cublas::kSpmvSprOpSpmv, handle, true, NormalizeUplo(uplo), n, alpha, beta, AP, x, incx, y, incy, SpmvSprType::kF64, opencuda::cublas::kSpmvSprOpSpmv, opencuda::cublas::kSpmvSprTD, "cublasDspmv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Dspmv64Fn>("cublas", "cublasDspmv_v2_64", handle, uplo, n, alpha, AP, x, incx, beta, y, incy);
}

// ════════════════════════════════════════════════════════════════════════════
// spr _v2（2 个；无 beta —— 签名实核）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSspr_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, const float* alpha, const float* x, int incx, float* AP) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSpmvSpr(opencuda::cublas::kSpmvSprOpSpr, handle, true, NormalizeUplo(uplo), n, alpha, nullptr, AP, x, incx, nullptr, 0, SpmvSprType::kF32, opencuda::cublas::kSpmvSprOpSpr, opencuda::cublas::kSpmvSprTS, "cublasSspr_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SsprV2Fn>("cublas", "cublasSspr_v2", handle, uplo, n, alpha, x, incx, AP);
}

extern "C" cublasStatus_t cublasDspr_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, const double* alpha, const double* x, int incx, double* AP) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSpmvSpr(opencuda::cublas::kSpmvSprOpSpr, handle, true, NormalizeUplo(uplo), n, alpha, nullptr, AP, x, incx, nullptr, 0, SpmvSprType::kF64, opencuda::cublas::kSpmvSprOpSpr, opencuda::cublas::kSpmvSprTD, "cublasDspr_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DsprV2Fn>("cublas", "cublasDspr_v2", handle, uplo, n, alpha, x, incx, AP);
}

// ════════════════════════════════════════════════════════════════════════════
// spr _v2_64（2 个）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSspr_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, const float* alpha, const float* x, int64_t incx, float* AP) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSpmvSpr(opencuda::cublas::kSpmvSprOpSpr, handle, true, NormalizeUplo(uplo), n, alpha, nullptr, AP, x, incx, nullptr, 0, SpmvSprType::kF32, opencuda::cublas::kSpmvSprOpSpr, opencuda::cublas::kSpmvSprTS, "cublasSspr_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Sspr64Fn>("cublas", "cublasSspr_v2_64", handle, uplo, n, alpha, x, incx, AP);
}

extern "C" cublasStatus_t cublasDspr_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, const double* alpha, const double* x, int64_t incx, double* AP) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSpmvSpr(opencuda::cublas::kSpmvSprOpSpr, handle, true, NormalizeUplo(uplo), n, alpha, nullptr, AP, x, incx, nullptr, 0, SpmvSprType::kF64, opencuda::cublas::kSpmvSprOpSpr, opencuda::cublas::kSpmvSprTD, "cublasDspr_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Dspr64Fn>("cublas", "cublasDspr_v2_64", handle, uplo, n, alpha, x, incx, AP);
}

// ════════════════════════════════════════════════════════════════════════════
// spr2 _v2（2 个；无 beta）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSspr2_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, const float* alpha, const float* x, int incx, const float* y, int incy, float* AP) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSpmvSpr(opencuda::cublas::kSpmvSprOpSpr2, handle, true, NormalizeUplo(uplo), n, alpha, nullptr, AP, x, incx, y, incy, SpmvSprType::kF32, opencuda::cublas::kSpmvSprOpSpr2, opencuda::cublas::kSpmvSprTS, "cublasSspr2_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Sspr2V2Fn>("cublas", "cublasSspr2_v2", handle, uplo, n, alpha, x, incx, y, incy, AP);
}

extern "C" cublasStatus_t cublasDspr2_v2(cublasHandle_t handle, cublasFillMode_t uplo, int n, const double* alpha, const double* x, int incx, const double* y, int incy, double* AP) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSpmvSpr(opencuda::cublas::kSpmvSprOpSpr2, handle, true, NormalizeUplo(uplo), n, alpha, nullptr, AP, x, incx, y, incy, SpmvSprType::kF64, opencuda::cublas::kSpmvSprOpSpr2, opencuda::cublas::kSpmvSprTD, "cublasDspr2_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Dspr2V2Fn>("cublas", "cublasDspr2_v2", handle, uplo, n, alpha, x, incx, y, incy, AP);
}

// ════════════════════════════════════════════════════════════════════════════
// spr2 _v2_64（2 个）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSspr2_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, const float* alpha, const float* x, int64_t incx, const float* y, int64_t incy, float* AP) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSpmvSpr(opencuda::cublas::kSpmvSprOpSpr2, handle, true, NormalizeUplo(uplo), n, alpha, nullptr, AP, x, incx, y, incy, SpmvSprType::kF32, opencuda::cublas::kSpmvSprOpSpr2, opencuda::cublas::kSpmvSprTS, "cublasSspr2_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Sspr264Fn>("cublas", "cublasSspr2_v2_64", handle, uplo, n, alpha, x, incx, y, incy, AP);
}

extern "C" cublasStatus_t cublasDspr2_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, int64_t n, const double* alpha, const double* x, int64_t incx, const double* y, int64_t incy, double* AP) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalSpmvSpr(opencuda::cublas::kSpmvSprOpSpr2, handle, true, NormalizeUplo(uplo), n, alpha, nullptr, AP, x, incx, y, incy, SpmvSprType::kF64, opencuda::cublas::kSpmvSprOpSpr2, opencuda::cublas::kSpmvSprTD, "cublasDspr2_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Dspr264Fn>("cublas", "cublasDspr2_v2_64", handle, uplo, n, alpha, x, incx, y, incy, AP);
}

// ════════════════════════════════════════════════════════════════════════════
// v1 legacy（6 个）—— 无 handle、char 参数、默认流、void 返回。
// 准入失败 → 转发官方 v1（官方自己面对；v1 不毒化已探针实证）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" void cublasSspmv(char uplo, int n, float alpha, const float* AP, const float* x, int incx, float beta, float* y, int incy) {
  if (TryLocalSpmvV1(NormalizeUploChar(uplo), n, alpha, AP, x, incx, beta, y, incy, SpmvSprType::kF32, opencuda::cublas::kSpmvSprTS, "cublasSspmv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<SspmvV1Fn>("cublas", "cublasSspmv", uplo, n, alpha, AP, x, incx, beta, y, incy);
}

extern "C" void cublasDspmv(char uplo, int n, double alpha, const double* AP, const double* x, int incx, double beta, double* y, int incy) {
  if (TryLocalSpmvV1D(NormalizeUploChar(uplo), n, alpha, AP, x, incx, beta, y, incy, SpmvSprType::kF64, opencuda::cublas::kSpmvSprTD, "cublasDspmv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<DspmvV1Fn>("cublas", "cublasDspmv", uplo, n, alpha, AP, x, incx, beta, y, incy);
}

extern "C" void cublasSspr(char uplo, int n, float alpha, const float* x, int incx, float* AP) {
  if (TryLocalSprV1(NormalizeUploChar(uplo), n, alpha, x, incx, AP, SpmvSprType::kF32, opencuda::cublas::kSpmvSprTS, "cublasSspr")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<SsprV1Fn>("cublas", "cublasSspr", uplo, n, alpha, x, incx, AP);
}

extern "C" void cublasDspr(char uplo, int n, double alpha, const double* x, int incx, double* AP) {
  if (TryLocalSprV1D(NormalizeUploChar(uplo), n, alpha, x, incx, AP, SpmvSprType::kF64, opencuda::cublas::kSpmvSprTD, "cublasDspr")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<DsprV1Fn>("cublas", "cublasDspr", uplo, n, alpha, x, incx, AP);
}

extern "C" void cublasSspr2(char uplo, int n, float alpha, const float* x, int incx, const float* y, int incy, float* AP) {
  if (TryLocalSpr2V1(NormalizeUploChar(uplo), n, alpha, x, incx, y, incy, AP, SpmvSprType::kF32, opencuda::cublas::kSpmvSprTS, "cublasSspr2")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<Sspr2V1Fn>("cublas", "cublasSspr2", uplo, n, alpha, x, incx, y, incy, AP);
}

extern "C" void cublasDspr2(char uplo, int n, double alpha, const double* x, int incx, const double* y, int incy, double* AP) {
  if (TryLocalSpr2V1D(NormalizeUploChar(uplo), n, alpha, x, incx, y, incy, AP, SpmvSprType::kF64, opencuda::cublas::kSpmvSprTD, "cublasDspr2")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<Dspr2V1Fn>("cublas", "cublasDspr2", uplo, n, alpha, x, incx, y, incy, AP);
}

// ── 对外观测钩子（opencuda_cublas_{spmv,spr,spr2}_* → 被 cublas 产物
//    hook_patterns 导出；零行为变化）。**惯例申报：三操作各自一套**，
//    共享 cublas_spmv_spr_stats.h 的同一计数体（**任一套 reset 清三套**）。──

// spmv 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_spmv_local_count(void) {
  opencuda::cublas::SpmvSprStats& stats = opencuda::cublas::SpmvSprStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.spmv_local;
}
// spmv S 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_spmv_s_local_count(void) {
  opencuda::cublas::SpmvSprStats& stats = opencuda::cublas::SpmvSprStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.spmv_s_local;
}
// spmv D 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_spmv_d_local_count(void) {
  opencuda::cublas::SpmvSprStats& stats = opencuda::cublas::SpmvSprStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.spmv_d_local;
}
// spr 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_spr_local_count(void) {
  opencuda::cublas::SpmvSprStats& stats = opencuda::cublas::SpmvSprStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.spr_local;
}
// spr S 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_spr_s_local_count(void) {
  opencuda::cublas::SpmvSprStats& stats = opencuda::cublas::SpmvSprStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.spr_s_local;
}
// spr D 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_spr_d_local_count(void) {
  opencuda::cublas::SpmvSprStats& stats = opencuda::cublas::SpmvSprStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.spr_d_local;
}
// spr2 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_spr2_local_count(void) {
  opencuda::cublas::SpmvSprStats& stats = opencuda::cublas::SpmvSprStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.spr2_local;
}
// spr2 S 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_spr2_s_local_count(void) {
  opencuda::cublas::SpmvSprStats& stats = opencuda::cublas::SpmvSprStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.spr2_s_local;
}
// spr2 D 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_spr2_d_local_count(void) {
  opencuda::cublas::SpmvSprStats& stats = opencuda::cublas::SpmvSprStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.spr2_d_local;
}
// 某个准入拒绝原因的累计次数（三操作共享枚举）。reason 越界返回 0。
extern "C" unsigned long long opencuda_cublas_spmv_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kSpmvSprRejectReasonCount) {
    return 0;
  }
  opencuda::cublas::SpmvSprStats& stats = opencuda::cublas::SpmvSprStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}
// spr 同款（共享同一计数体 —— 三钩子读数恒等，申报见 stats 头）。
extern "C" unsigned long long opencuda_cublas_spr_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kSpmvSprRejectReasonCount) {
    return 0;
  }
  opencuda::cublas::SpmvSprStats& stats = opencuda::cublas::SpmvSprStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}
// spr2 同款。
extern "C" unsigned long long opencuda_cublas_spr2_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kSpmvSprRejectReasonCount) {
    return 0;
  }
  opencuda::cublas::SpmvSprStats& stats = opencuda::cublas::SpmvSprStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}
// 一行摘要（「name=count;...;spmv_local=N;spr_local=M;spr2_local=K」）。返回内部
// 缓冲指针（调用方不得保存/跨线程）。
extern "C" const char* opencuda_cublas_spmv_reject_summary(void) {
  opencuda::cublas::SpmvSprStats& stats = opencuda::cublas::SpmvSprStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}
// spr 同款（共享同一摘要缓冲）。
extern "C" const char* opencuda_cublas_spr_reject_summary(void) {
  opencuda::cublas::SpmvSprStats& stats = opencuda::cublas::SpmvSprStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}
// spr2 同款。
extern "C" const char* opencuda_cublas_spr2_reject_summary(void) {
  opencuda::cublas::SpmvSprStats& stats = opencuda::cublas::SpmvSprStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}
// 清空全部准入计数与摘要（三操作一次清；单测/差分每个用例开始前调用）。
// reset 后**重建**全 0 摘要（SA-0121 决策#7：summary 随时可查，不返回空串）。
extern "C" void opencuda_cublas_spmv_admit_reset_stats(void) {
  opencuda::cublas::SpmvSprStats& stats = opencuda::cublas::SpmvSprStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kSpmvSprRejectReasonCount; ++reason) {
    stats.reject[static_cast<size_t>(reason)] = 0;
  }
  stats.spmv_local = 0;
  stats.spmv_s_local = 0;
  stats.spmv_d_local = 0;
  stats.spr_local = 0;
  stats.spr_s_local = 0;
  stats.spr_d_local = 0;
  stats.spr2_local = 0;
  stats.spr2_s_local = 0;
  stats.spr2_d_local = 0;
  opencuda::cublas::RebuildSpmvSprSummaryLocked(&stats);
}
// spr 同款（共享计数体 —— 任一套钩子 reset 都清三套；申报见 stats 头）。
extern "C" void opencuda_cublas_spr_admit_reset_stats(void) {
  opencuda::cublas::SpmvSprStats& stats = opencuda::cublas::SpmvSprStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kSpmvSprRejectReasonCount; ++reason) {
    stats.reject[static_cast<size_t>(reason)] = 0;
  }
  stats.spmv_local = 0;
  stats.spmv_s_local = 0;
  stats.spmv_d_local = 0;
  stats.spr_local = 0;
  stats.spr_s_local = 0;
  stats.spr_d_local = 0;
  stats.spr2_local = 0;
  stats.spr2_s_local = 0;
  stats.spr2_d_local = 0;
  opencuda::cublas::RebuildSpmvSprSummaryLocked(&stats);
}
// spr2 同款。
extern "C" void opencuda_cublas_spr2_admit_reset_stats(void) {
  opencuda::cublas::SpmvSprStats& stats = opencuda::cublas::SpmvSprStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kSpmvSprRejectReasonCount; ++reason) {
    stats.reject[static_cast<size_t>(reason)] = 0;
  }
  stats.spmv_local = 0;
  stats.spmv_s_local = 0;
  stats.spmv_d_local = 0;
  stats.spr_local = 0;
  stats.spr_s_local = 0;
  stats.spr_d_local = 0;
  stats.spr2_local = 0;
  stats.spr2_s_local = 0;
  stats.spr2_d_local = 0;
  opencuda::cublas::RebuildSpmvSprSummaryLocked(&stats);
}
