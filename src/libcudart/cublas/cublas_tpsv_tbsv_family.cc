// OpenCuda · cuBLAS · **tpsv packed + tbsv band 三角求解族**
// （{S,D,C,Z}tpsv{,_v2,_v2_64} + {S,D,C,Z}tbsv{,_v2,_v2_64} —— 24 个强定义）
//
// 任务：T-cublas-v1-l3-tpsvtbsv · SA-0134（阶段 3 批 10：tpsv/tbsv 24 符号 W→T）
//
// ── 本文件负责的符号（full_surface W 行实核 24 个）──────────────────────────────
//
//   {S,D,C,Z}tpsv（v1 base，4）+ {S,D,C,Z}tpsv_v2（4）+ {S,D,C,Z}tpsv_v2_64（4）
//   + {S,D,C,Z}tbsv（v1 base，4）+ {S,D,C,Z}tbsv_v2（4）+ {S,D,C,Z}tbsv_v2_64（4）。
//   **无 alpha/beta**（tpsv：uplo, trans, diag, n, AP, x, incx；tbsv 多 k, lda）；
//   x 既读（右端 b）既写（解）—— in/out。无标量 → pointer mode 面不存在
//   （ptrmode_S 探针钉死：DEVICE ≡ HOST 逐位一致）。
//
// ── 语义与实现方式（全部 SA-0134 探针钉死，2026-12-15，~/sa0134/probe/ + out/）──
//
//   **本地路径 = 新内核 tpsv_tbsv_kernel.cu**（单线程顺序前代/回代；4 类型 × 2 操作）。
//   解 op(A)·x = b：op(A)(i,j)：N→A(i,j) / T→A(j,i) / C→conj(A(j,i))（共轭转置
//   A^H —— 复数双解释对照 e_conj~1e-7 vs e_noconj~0.1-0.7 钉死，trsv 同款；实数
//   C ≡ T）。三角内才有项（uplo=L→存储下三角；U→上三角）；带外 = 0（tbsv）。
//   diag=UNIT → 对角系数 1（不读存储）。前代 ⟺ (uplo=L∧trans=N) ∨ (uplo=U∧trans≠N)。
//   **存储布局（锚定探针钉死，trsv 独立锚）**：
//     tpsv L：slot(i,j) = j*n - j*(j-1)/2 + (i-j)，i>=j（列主序下三角 packed）；
//     tpsv U：slot(i,j) = i + j*(j+1)/2，i<=j（列主序上三角 packed）；
//     tbsv L：row = i-j（对角 row 0），slot = row + j*lda；
//     tbsv U：row = k-(j-i)（对角 row k），slot = row + j*lda。
//   **in-place 天然安全**（单线程先读 x[i]=b[i] 后写）→ 无 scratch。
//
//   **奇异/零对角**：官方 rc=0（不报错）+ x 含 inf/nan（无 info 出参；sing_* 探针）。
//   内核朴素除法自然复刻。准入**不**拒奇异（合法输入）。
//
//   **incx**：=1 正确；=0 → rc=7（XERBLA p7）；≥2 官方真 stride / 负值官方自有
//   效果（不崩，inc_* 探针）—— 本地只支持 incx==1（余转发；官方自己面对）。
//
//   **k（tbsv）**：=0 合法（纯对角，edges 探针）；k<0 → rc=7（p5）；lda < k+1 →
//   rc=7（p7，k 过大同）；**k > n-1 合法**（带被矩阵尺寸截断，micro_kn5 探针）。
//
//   **混叠**：x 与 AP/A 地址区间重叠 —— 官方不校验（rc=0 + 垃圾输出，alias 探针）
//   → 本地拒绝转发（overlap 判据；精确保持官方行为）。
//
//   **容差口径**（trsv 系 = BLAS-2 惯例，沿 SA-0118/0120/0124）：htol_* 探针实测
//   裕量（良态对角占优）S/C max~1.4e-7 / D/Z max~2.3e-16 → 单测容差 fp32 族
//   （S/C）rtol=1e-5（≥70×）/ fp64 族（D/Z）rtol=1e-10；不追求 bitwise。
//
// ── 准入（拒绝即计数 + 转发；原因枚举见 cublas_tpsv_tbsv_stats.h）────────────────
//
//   ① handle 非空（仅 v2；官方 NULL handle rc=1 不崩 —— fail_* 探针）
//   ② 指针非空（AP/A 与 x；官方 NULL 数据指针 rc=0 no-op —— trsv 同款）
//   ③ uplo ∈ {L, U}（含 FULL=2/非法 → 官方 rc=7 XERBLA p1）
//   ④ trans ∈ {N, T, C}（**C=共轭转置本地支持**；非法枚举官方 rc=7 p2）
//   ⑤ diag ∈ {NON_UNIT, UNIT}（官方 rc=7 p3；cuBLAS 无 'D'）
//   ⑥ 维度为正（n>0；n=0 官方 rc=0 no-op；n<0 官方 rc=7 p4）
//   ⑦ tbsv：k ≥ 0（k<0 官方 rc=7 p5；k=0 合法）
//   ⑧ tbsv：lda ≥ k+1（官方 rc=7 p7）
//   ⑨ incx == 1（官方 ≥2 真 stride / =0 rc=7 / 负值官方自有效果）
//   ⑩ 维度 ≤ INT32_MAX 且 A 跨度 ≤ INT32_MAX（内核 int 索引 UB 防线；_64 超位转发）
//   ⑪ **无混叠**（x 与 AP/A 地址区间不重叠；重叠 → 转发保持官方行为）
//   ⑫ stream 可解析（v2 公开 getter；v1 = 默认流）
//   **无指针模式检查**（无标量 → 指针模式无关；DEVICE 模式也本地 —— ptrmode 探针）。
//   **无 in-place 检查**（x 既读既写是固有模式；单线程内核天然安全）。
//   无当前上下文（启动器 kGemmNoContext）→ 转发放行、**不计原因**（沿先例）；
//   **启动中途失败 → 绝不转发**（driver_launch 计数）。
//
// ── v1 base（8 个：tpsv 4 + tbsv 4）────────────────────────────────────────────
//
//   char 参数（cublas.h 实证）：uplo 'l'/'L'/'u'/'U'；trans 'n'/'N'/'t'/'T'/'c'/'C'；
//   diag 'n'/'N'/'u'/'U'。无 handle/默认流/void 返回。官方 v1 tpsv/tbsv **不毒化**
//   （v1_poison 探针：v1 后 create+v2 全正确 —— 与 trsv 同）。v1 本地路径 = 内核
//   异步（v1sync2 先例）。单测仍沿 SA-0120 纪律用 CPU 参照，不调官方 v1。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D）：24 个符号全部由 libcublas.so.13 导出（full_surface 实核）；
// libcublasLt 不导出 → 库标识 = "cublas"。钩子 opencuda_cublas_{tpsv,tbsv}_*
// 只出现在本产物（carriers hook_patterns ["opencuda_cublas_*"] 覆盖）。
//
// ── 签名陷阱与注释风格（SA-0097/0105/0111~0133 同款纪律）──────────────────────
//
//   * 兜底转发一律**显式 typedef**（24 个 Fn 手写，逐字对齐 cublas_api.h /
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
#include "kernels/tpsv_tbsv_launcher.h"
#include "libcudart/cublas/cublas_tpsv_tbsv_stats.h"
#include "libcudart/cublas/cublas_typed_gemm_common.h"  // ResolveStream / MapDriverErrorToCublasStatus（只 include 不改）

namespace {

using opencuda::cublas::NoteTpsvTbsvLocal;
using opencuda::cublas::NoteTpsvTbsvReject;
using opencuda::kernels::TpsvProblem;
using opencuda::kernels::TbsvProblem;
using opencuda::kernels::TpsvTbsvType;

// 拒绝原因短名（枚举在 cublas_tpsv_tbsv_stats.h；顺序 = 检查顺序）。
constexpr int kRNullHandle = opencuda::cublas::kTpsvTbsvRejectNullHandle;
constexpr int kRNullPointer = opencuda::cublas::kTpsvTbsvRejectNullPointer;
constexpr int kRUploInvalid = opencuda::cublas::kTpsvTbsvRejectUploInvalid;
constexpr int kRTransInvalid = opencuda::cublas::kTpsvTbsvRejectTransInvalid;
constexpr int kRDiagInvalid = opencuda::cublas::kTpsvTbsvRejectDiagInvalid;
constexpr int kRShapeNonPositive = opencuda::cublas::kTpsvTbsvRejectShapeNonPositive;
constexpr int kRKNegative = opencuda::cublas::kTpsvTbsvRejectKNegative;
constexpr int kRLeadingDim = opencuda::cublas::kTpsvTbsvRejectLeadingDim;
constexpr int kRIncNotOne = opencuda::cublas::kTpsvTbsvRejectIncNotOne;
constexpr int kRDimTooLarge = opencuda::cublas::kTpsvTbsvRejectDimTooLarge;
constexpr int kROverlap = opencuda::cublas::kTpsvTbsvRejectOverlap;
constexpr int kRStream = opencuda::cublas::kTpsvTbsvRejectStream;
constexpr int kRDriverLaunch = opencuda::cublas::kTpsvTbsvRejectDriverLaunch;

using opencuda::cublas::typedgemm::MapDriverErrorToCublasStatus;
using opencuda::cublas::typedgemm::ResolveStream;

// ── 24 个官方签名的显式 typedef（逐字对齐 cublas_api.h / cublas.h）──────────────
// tpsv v2（4）。
using StrpsvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, const float*, float*, int);
using DtrpsvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, const double*, double*, int);
using CtrpsvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, const cuComplex*, cuComplex*, int);
using ZtrpsvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, const cuDoubleComplex*, cuDoubleComplex*, int);
// tpsv _v2_64（4）。
using Strpsv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, const float*, float*, int64_t);
using Dtrpsv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, const double*, double*, int64_t);
using Ctrpsv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, const cuComplex*, cuComplex*, int64_t);
using Ztrpsv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, const cuDoubleComplex*, cuDoubleComplex*, int64_t);
// tpsv v1 base（4；cublas.h：char 参数、无 handle、void 返回）。
using StrpsvV1Fn = void (*)(char, char, char, int, const float*, float*, int);
using DtrpsvV1Fn = void (*)(char, char, char, int, const double*, double*, int);
using CtrpsvV1Fn = void (*)(char, char, char, int, const cuComplex*, cuComplex*, int);
using ZtrpsvV1Fn = void (*)(char, char, char, int, const cuDoubleComplex*, cuDoubleComplex*, int);
// tbsv v2（4）。
using StbsvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, int, const float*, int, float*, int);
using DtbsvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, int, const double*, int, double*, int);
using CtbsvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, int, const cuComplex*, int, cuComplex*, int);
using ZtbsvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, int, const cuDoubleComplex*, int, cuDoubleComplex*, int);
// tbsv _v2_64（4）。
using Stbsv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, int64_t, const float*, int64_t, float*, int64_t);
using Dtbsv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, int64_t, const double*, int64_t, double*, int64_t);
using Ctbsv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, int64_t, const cuComplex*, int64_t, cuComplex*, int64_t);
using Ztbsv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, int64_t, const cuDoubleComplex*, int64_t, cuDoubleComplex*, int64_t);
// tbsv v1 base（4）。
using StbsvV1Fn = void (*)(char, char, char, int, int, const float*, int, float*, int);
using DtbsvV1Fn = void (*)(char, char, char, int, int, const double*, int, double*, int);
using CtbsvV1Fn = void (*)(char, char, char, int, int, const cuComplex*, int, cuComplex*, int);
using ZtbsvV1Fn = void (*)(char, char, char, int, int, const cuDoubleComplex*, int, cuDoubleComplex*, int);

// ── 归一化（枚举/char → 内核整数；-1 = 转发）──────────────────────────────────
inline int NormalizeUplo(cublasFillMode_t uplo) {
  if (uplo == CUBLAS_FILL_MODE_LOWER) return 0;
  if (uplo == CUBLAS_FILL_MODE_UPPER) return 1;
  return -1;  // FULL=2 / 非法 → 官方 rc=7 XERBLA p1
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
  return -1;  // 非法枚举 → 官方 rc=7 p2
}
inline int NormalizeTransChar(char trans) {
  if (trans == 'n' || trans == 'N') return 0;
  if (trans == 't' || trans == 'T') return 1;
  if (trans == 'c' || trans == 'C') return 2;
  return -1;  // 其余 → 官方 XERBLA no-op（v1 面；fail_* 探针同款）
}
inline int NormalizeDiag(cublasDiagType_t diag) {
  if (diag == CUBLAS_DIAG_NON_UNIT) return 0;
  if (diag == CUBLAS_DIAG_UNIT) return 1;
  return -1;  // 非法 → 官方 rc=7 p3（cuBLAS 无 'D'）
}
inline int NormalizeDiagChar(char diag) {
  if (diag == 'n' || diag == 'N') return 0;
  if (diag == 'u' || diag == 'U') return 1;
  return -1;
}

// 维度上限：每参数 ≤ INT32_MAX 且 A 跨度 ≤ INT32_MAX（内核 int 索引；跨度检查
// 让「每参数都合法但乘积超 int32」的组合也转发）。
constexpr int64_t kMaxDimension = 2147483647LL;

// 元素字节数（overlap 字节计算用）。
inline int64_t ElemSize(TpsvTbsvType t) {
  switch (t) {
    case TpsvTbsvType::kF32: return 4;
    case TpsvTbsvType::kF64: return 8;
    case TpsvTbsvType::kC32: return 8;
    case TpsvTbsvType::kZ64: return 16;
  }
  return 0;
}

// 本地启动收尾（trsv 同款）：
//   kGemmNoContext → false（一批都没启动 → 上层转发放行，不计原因）；
//   0 / 其他       → true（计数 local；成功 SUCCESS / 失败映射、绝不转发）。
bool FinishTpsvTbsvLocal(int lrc, int op_fam, int type_fam, const char* symbol,
                         cublasStatus_t* status) {
  if (lrc == opencuda::kernels::kGemmNoContext) {
    return false;
  }
  NoteTpsvTbsvLocal(op_fam, type_fam);
  opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
  if (lrc == 0) {
    *status = CUBLAS_STATUS_SUCCESS;
    return true;
  }
  NoteTpsvTbsvReject(kRDriverLaunch);
  *status = MapDriverErrorToCublasStatus(lrc);
  return true;
}

// ── tpsv/tbsv 本地核心（v1/v2/_v2/_v2_64 共用）—— 无 alpha/beta；in-place 固有 ──
// tbsv=false → tpsv（k/lda 忽略）；is_v2=false（v1）：跳过 ①⑫（无 handle/默认流）。
bool TryLocalTpsvTbsv(bool tbsv, cublasHandle_t handle, bool is_v2, int uplo, int trans, int diag,
                      int64_t n, int64_t k, int64_t lda, const void* A, void* x, int64_t incx,
                      TpsvTbsvType type, int op_fam, int type_fam, const char* symbol,
                      cublasStatus_t* status) {
  // ① handle 非空（仅 v2；官方 NULL handle rc=1 不崩 → 交给官方）。
  if (is_v2 && handle == nullptr) {
    NoteTpsvTbsvReject(kRNullHandle);
    return false;
  }
  // ② 指针非空（官方 NULL 数据指针 rc=0 no-op → 交给官方）。
  if (A == nullptr || x == nullptr) {
    NoteTpsvTbsvReject(kRNullPointer);
    return false;
  }
  // ③ uplo ∈ {L, U}（FULL/非法 → 官方 rc=7 XERBLA p1）。
  if (uplo < 0) {
    NoteTpsvTbsvReject(kRUploInvalid);
    return false;
  }
  // ④ trans ∈ {N, T, C}（C=共轭转置本地支持；非法枚举 → 官方 rc=7 p2）。
  if (trans < 0) {
    NoteTpsvTbsvReject(kRTransInvalid);
    return false;
  }
  // ⑤ diag ∈ {NON_UNIT, UNIT}（cuBLAS 无 'D'）。
  if (diag < 0) {
    NoteTpsvTbsvReject(kRDiagInvalid);
    return false;
  }
  // ⑥ 维度为正（n=0 官方 rc=0 no-op；n<0 官方 rc=7 p4 → 转发）。
  if (n <= 0) {
    NoteTpsvTbsvReject(kRShapeNonPositive);
    return false;
  }
  // ⑦ tbsv：k ≥ 0（k<0 官方 rc=7 p5；k=0 合法 —— edges 探针）。
  if (tbsv && k < 0) {
    NoteTpsvTbsvReject(kRKNegative);
    return false;
  }
  // ⑧ tbsv：lda ≥ k+1（官方 rc=7 p7；k 过大触发同判据 —— fail_tbsv 探针）。
  if (tbsv && lda < k + 1) {
    NoteTpsvTbsvReject(kRLeadingDim);
    return false;
  }
  // ⑨ incx == 1（官方 ≥2 真 stride / =0 rc=7 p7 / 负值官方自有效果 —— 内核只
  //    表达连续步长；余转发，官方自己面对）。
  if (incx != 1) {
    NoteTpsvTbsvReject(kRIncNotOne);
    return false;
  }
  // ⑩ 维度上限 + A 跨度（内核 int 索引 UB 防线；_64 超位转发）。
  if (n > kMaxDimension) {
    NoteTpsvTbsvReject(kRDimTooLarge);
    return false;
  }
  int64_t a_elems = 0;
  if (tbsv) {
    if (k > kMaxDimension || lda > kMaxDimension) {
      NoteTpsvTbsvReject(kRDimTooLarge);
      return false;
    }
    a_elems = n * lda;  // n ≤ INT32_MAX ∧ lda ≤ INT32_MAX → ≤ 2^62，int64 安全
    if (a_elems > kMaxDimension) {
      NoteTpsvTbsvReject(kRDimTooLarge);
      return false;
    }
  } else {
    // tpsv packed：跨度 = n(n+1)/2（n ≤ INT32_MAX → ≤ ~2^62，int64 安全）。
    a_elems = n * (n + 1) / 2;
    if (a_elems > kMaxDimension) {
      NoteTpsvTbsvReject(kRDimTooLarge);
      return false;
    }
  }
  // ⑪ 混叠：x 与 A 地址区间重叠 → 转发（官方不校验输出垃圾 —— alias 探针；
  //    转发精确保持官方行为）。半开区间 [A, A+a_bytes) vs [x, x+x_bytes)。
  {
    const int64_t es = ElemSize(type);
    const int64_t a_bytes = a_elems * es;   // ≤ 2^31 · 16 = 2^35，int64 安全
    const int64_t x_bytes = n * es;         // 同上
    const uintptr_t a_addr = reinterpret_cast<uintptr_t>(A);
    const uintptr_t x_addr = reinterpret_cast<uintptr_t>(x);
    const bool overlap = (a_addr < x_addr + (uintptr_t)x_bytes) &&
                         (x_addr < a_addr + (uintptr_t)a_bytes);
    if (overlap) {
      NoteTpsvTbsvReject(kROverlap);
      return false;
    }
  }
  // ⑫ stream（仅 v2）。⚠ **无指针模式检查**（无标量 → 指针模式无关；DEVICE 模式
  //    也本地 —— ptrmode_S 探针）；**无 in-place 检查**（固有模式，单线程内核安全）。
  CUstream stream = nullptr;
  if (is_v2) {
    if (!ResolveStream(handle, &stream)) {
      NoteTpsvTbsvReject(kRStream);
      return false;
    }
  }

  if (tbsv) {
    TbsvProblem p;
    p.a = A;
    p.x = x;  // 既读既写（内核：先读 x[i]=b[i] 后写 x[i]=解）
    p.n = static_cast<int>(n);
    p.k = static_cast<int>(k);
    p.lda = static_cast<int>(lda);
    p.uplo = uplo;
    p.trans = trans;
    p.diag = diag;
    p.stream = stream;
    const int lrc = opencuda::kernels::LaunchTbsv(type, p);
    return FinishTpsvTbsvLocal(lrc, op_fam, type_fam, symbol, status);
  }
  TpsvProblem p;
  p.ap = A;
  p.x = x;
  p.n = static_cast<int>(n);
  p.uplo = uplo;
  p.trans = trans;
  p.diag = diag;
  p.stream = stream;
  const int lrc = opencuda::kernels::LaunchTpsv(type, p);
  return FinishTpsvTbsvLocal(lrc, op_fam, type_fam, symbol, status);
}

// ── v1 本地核心（char 已归一化、无 handle、默认流）──────────────────────────────
// 返回 true → 本地路径完结（v1 无返回值；成功或启动失败都不再转发）；
// false → 转发官方 v1（官方自己面对；v1 不毒化已探针实证，但单测仍用 CPU 参照）。
bool TryLocalTpsvV1(int uplo, int trans, int diag, int64_t n, const void* AP, void* x, int64_t incx,
                    TpsvTbsvType type, int type_fam, const char* symbol) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  return TryLocalTpsvTbsv(false, nullptr, false, uplo, trans, diag, n, 0, 0, AP, x, incx, type,
                          opencuda::cublas::kTpsvTbsvOpTpsv, type_fam, symbol, &status);
}
bool TryLocalTbsvV1(int uplo, int trans, int diag, int64_t n, int64_t k, const void* A, int64_t lda,
                    void* x, int64_t incx, TpsvTbsvType type, int type_fam, const char* symbol) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  return TryLocalTpsvTbsv(true, nullptr, false, uplo, trans, diag, n, k, lda, A, x, incx, type,
                          opencuda::cublas::kTpsvTbsvOpTbsv, type_fam, symbol, &status);
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// tpsv _v2（4 个）—— 强定义写在一行（gen_forwarders 自动剔除弱桩）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasStpsv_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int n, const float* AP, float* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTpsvTbsv(false, handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n, 0, 0, AP, x, incx, TpsvTbsvType::kF32, opencuda::cublas::kTpsvTbsvOpTpsv, opencuda::cublas::kTpsvTbsvTS, "cublasStpsv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<StrpsvV2Fn>("cublas", "cublasStpsv_v2", handle, uplo, trans, diag, n, AP, x, incx);
}

extern "C" cublasStatus_t cublasDtpsv_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int n, const double* AP, double* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTpsvTbsv(false, handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n, 0, 0, AP, x, incx, TpsvTbsvType::kF64, opencuda::cublas::kTpsvTbsvOpTpsv, opencuda::cublas::kTpsvTbsvTD, "cublasDtpsv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DtrpsvV2Fn>("cublas", "cublasDtpsv_v2", handle, uplo, trans, diag, n, AP, x, incx);
}

extern "C" cublasStatus_t cublasCtpsv_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int n, const cuComplex* AP, cuComplex* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTpsvTbsv(false, handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n, 0, 0, AP, x, incx, TpsvTbsvType::kC32, opencuda::cublas::kTpsvTbsvOpTpsv, opencuda::cublas::kTpsvTbsvTC, "cublasCtpsv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CtrpsvV2Fn>("cublas", "cublasCtpsv_v2", handle, uplo, trans, diag, n, AP, x, incx);
}

extern "C" cublasStatus_t cublasZtpsv_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int n, const cuDoubleComplex* AP, cuDoubleComplex* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTpsvTbsv(false, handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n, 0, 0, AP, x, incx, TpsvTbsvType::kZ64, opencuda::cublas::kTpsvTbsvOpTpsv, opencuda::cublas::kTpsvTbsvTZ, "cublasZtpsv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZtrpsvV2Fn>("cublas", "cublasZtpsv_v2", handle, uplo, trans, diag, n, AP, x, incx);
}

// ════════════════════════════════════════════════════════════════════════════
// tpsv _v2_64（4 个；int64 维度 → ⑩ 范围检查）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasStpsv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t n, const float* AP, float* x, int64_t incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTpsvTbsv(false, handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n, 0, 0, AP, x, incx, TpsvTbsvType::kF32, opencuda::cublas::kTpsvTbsvOpTpsv, opencuda::cublas::kTpsvTbsvTS, "cublasStpsv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Strpsv64Fn>("cublas", "cublasStpsv_v2_64", handle, uplo, trans, diag, n, AP, x, incx);
}

extern "C" cublasStatus_t cublasDtpsv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t n, const double* AP, double* x, int64_t incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTpsvTbsv(false, handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n, 0, 0, AP, x, incx, TpsvTbsvType::kF64, opencuda::cublas::kTpsvTbsvOpTpsv, opencuda::cublas::kTpsvTbsvTD, "cublasDtpsv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Dtrpsv64Fn>("cublas", "cublasDtpsv_v2_64", handle, uplo, trans, diag, n, AP, x, incx);
}

extern "C" cublasStatus_t cublasCtpsv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t n, const cuComplex* AP, cuComplex* x, int64_t incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTpsvTbsv(false, handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n, 0, 0, AP, x, incx, TpsvTbsvType::kC32, opencuda::cublas::kTpsvTbsvOpTpsv, opencuda::cublas::kTpsvTbsvTC, "cublasCtpsv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Ctrpsv64Fn>("cublas", "cublasCtpsv_v2_64", handle, uplo, trans, diag, n, AP, x, incx);
}

extern "C" cublasStatus_t cublasZtpsv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t n, const cuDoubleComplex* AP, cuDoubleComplex* x, int64_t incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTpsvTbsv(false, handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n, 0, 0, AP, x, incx, TpsvTbsvType::kZ64, opencuda::cublas::kTpsvTbsvOpTpsv, opencuda::cublas::kTpsvTbsvTZ, "cublasZtpsv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Ztrpsv64Fn>("cublas", "cublasZtpsv_v2_64", handle, uplo, trans, diag, n, AP, x, incx);
}

// ════════════════════════════════════════════════════════════════════════════
// tbsv _v2（4 个）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasStbsv_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int n, int k, const float* A, int lda, float* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTpsvTbsv(true, handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n, k, lda, A, x, incx, TpsvTbsvType::kF32, opencuda::cublas::kTpsvTbsvOpTbsv, opencuda::cublas::kTpsvTbsvTS, "cublasStbsv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<StbsvV2Fn>("cublas", "cublasStbsv_v2", handle, uplo, trans, diag, n, k, A, lda, x, incx);
}

extern "C" cublasStatus_t cublasDtbsv_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int n, int k, const double* A, int lda, double* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTpsvTbsv(true, handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n, k, lda, A, x, incx, TpsvTbsvType::kF64, opencuda::cublas::kTpsvTbsvOpTbsv, opencuda::cublas::kTpsvTbsvTD, "cublasDtbsv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DtbsvV2Fn>("cublas", "cublasDtbsv_v2", handle, uplo, trans, diag, n, k, A, lda, x, incx);
}

extern "C" cublasStatus_t cublasCtbsv_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int n, int k, const cuComplex* A, int lda, cuComplex* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTpsvTbsv(true, handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n, k, lda, A, x, incx, TpsvTbsvType::kC32, opencuda::cublas::kTpsvTbsvOpTbsv, opencuda::cublas::kTpsvTbsvTC, "cublasCtbsv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CtbsvV2Fn>("cublas", "cublasCtbsv_v2", handle, uplo, trans, diag, n, k, A, lda, x, incx);
}

extern "C" cublasStatus_t cublasZtbsv_v2(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int n, int k, const cuDoubleComplex* A, int lda, cuDoubleComplex* x, int incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTpsvTbsv(true, handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n, k, lda, A, x, incx, TpsvTbsvType::kZ64, opencuda::cublas::kTpsvTbsvOpTbsv, opencuda::cublas::kTpsvTbsvTZ, "cublasZtbsv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZtbsvV2Fn>("cublas", "cublasZtbsv_v2", handle, uplo, trans, diag, n, k, A, lda, x, incx);
}

// ════════════════════════════════════════════════════════════════════════════
// tbsv _v2_64（4 个；int64 维度 → ⑩ 范围检查）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasStbsv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t n, int64_t k, const float* A, int64_t lda, float* x, int64_t incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTpsvTbsv(true, handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n, k, lda, A, x, incx, TpsvTbsvType::kF32, opencuda::cublas::kTpsvTbsvOpTbsv, opencuda::cublas::kTpsvTbsvTS, "cublasStbsv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Stbsv64Fn>("cublas", "cublasStbsv_v2_64", handle, uplo, trans, diag, n, k, A, lda, x, incx);
}

extern "C" cublasStatus_t cublasDtbsv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t n, int64_t k, const double* A, int64_t lda, double* x, int64_t incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTpsvTbsv(true, handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n, k, lda, A, x, incx, TpsvTbsvType::kF64, opencuda::cublas::kTpsvTbsvOpTbsv, opencuda::cublas::kTpsvTbsvTD, "cublasDtbsv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Dtbsv64Fn>("cublas", "cublasDtbsv_v2_64", handle, uplo, trans, diag, n, k, A, lda, x, incx);
}

extern "C" cublasStatus_t cublasCtbsv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t n, int64_t k, const cuComplex* A, int64_t lda, cuComplex* x, int64_t incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTpsvTbsv(true, handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n, k, lda, A, x, incx, TpsvTbsvType::kC32, opencuda::cublas::kTpsvTbsvOpTbsv, opencuda::cublas::kTpsvTbsvTC, "cublasCtbsv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Ctbsv64Fn>("cublas", "cublasCtbsv_v2_64", handle, uplo, trans, diag, n, k, A, lda, x, incx);
}

extern "C" cublasStatus_t cublasZtbsv_v2_64(cublasHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t n, int64_t k, const cuDoubleComplex* A, int64_t lda, cuDoubleComplex* x, int64_t incx) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTpsvTbsv(true, handle, true, NormalizeUplo(uplo), NormalizeTrans(trans), NormalizeDiag(diag), n, k, lda, A, x, incx, TpsvTbsvType::kZ64, opencuda::cublas::kTpsvTbsvOpTbsv, opencuda::cublas::kTpsvTbsvTZ, "cublasZtbsv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Ztbsv64Fn>("cublas", "cublasZtbsv_v2_64", handle, uplo, trans, diag, n, k, A, lda, x, incx);
}

// ════════════════════════════════════════════════════════════════════════════
// v1 legacy（8 个）—— 无 handle、char 参数、默认流、void 返回。
// 准入失败 → 转发官方 v1（官方自己面对；v1 不毒化已探针实证）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" void cublasStpsv(char uplo, char trans, char diag, int n, const float* AP, float* x, int incx) {
  if (TryLocalTpsvV1(NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), n, AP, x, incx, TpsvTbsvType::kF32, opencuda::cublas::kTpsvTbsvTS, "cublasStpsv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<StrpsvV1Fn>("cublas", "cublasStpsv", uplo, trans, diag, n, AP, x, incx);
}

extern "C" void cublasDtpsv(char uplo, char trans, char diag, int n, const double* AP, double* x, int incx) {
  if (TryLocalTpsvV1(NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), n, AP, x, incx, TpsvTbsvType::kF64, opencuda::cublas::kTpsvTbsvTD, "cublasDtpsv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<DtrpsvV1Fn>("cublas", "cublasDtpsv", uplo, trans, diag, n, AP, x, incx);
}

extern "C" void cublasCtpsv(char uplo, char trans, char diag, int n, const cuComplex* AP, cuComplex* x, int incx) {
  if (TryLocalTpsvV1(NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), n, AP, x, incx, TpsvTbsvType::kC32, opencuda::cublas::kTpsvTbsvTC, "cublasCtpsv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<CtrpsvV1Fn>("cublas", "cublasCtpsv", uplo, trans, diag, n, AP, x, incx);
}

extern "C" void cublasZtpsv(char uplo, char trans, char diag, int n, const cuDoubleComplex* AP, cuDoubleComplex* x, int incx) {
  if (TryLocalTpsvV1(NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), n, AP, x, incx, TpsvTbsvType::kZ64, opencuda::cublas::kTpsvTbsvTZ, "cublasZtpsv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ZtrpsvV1Fn>("cublas", "cublasZtpsv", uplo, trans, diag, n, AP, x, incx);
}

extern "C" void cublasStbsv(char uplo, char trans, char diag, int n, int k, const float* A, int lda, float* x, int incx) {
  if (TryLocalTbsvV1(NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), n, k, A, lda, x, incx, TpsvTbsvType::kF32, opencuda::cublas::kTpsvTbsvTS, "cublasStbsv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<StbsvV1Fn>("cublas", "cublasStbsv", uplo, trans, diag, n, k, A, lda, x, incx);
}

extern "C" void cublasDtbsv(char uplo, char trans, char diag, int n, int k, const double* A, int lda, double* x, int incx) {
  if (TryLocalTbsvV1(NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), n, k, A, lda, x, incx, TpsvTbsvType::kF64, opencuda::cublas::kTpsvTbsvTD, "cublasDtbsv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<DtbsvV1Fn>("cublas", "cublasDtbsv", uplo, trans, diag, n, k, A, lda, x, incx);
}

extern "C" void cublasCtbsv(char uplo, char trans, char diag, int n, int k, const cuComplex* A, int lda, cuComplex* x, int incx) {
  if (TryLocalTbsvV1(NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), n, k, A, lda, x, incx, TpsvTbsvType::kC32, opencuda::cublas::kTpsvTbsvTC, "cublasCtbsv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<CtbsvV1Fn>("cublas", "cublasCtbsv", uplo, trans, diag, n, k, A, lda, x, incx);
}

extern "C" void cublasZtbsv(char uplo, char trans, char diag, int n, int k, const cuDoubleComplex* A, int lda, cuDoubleComplex* x, int incx) {
  if (TryLocalTbsvV1(NormalizeUploChar(uplo), NormalizeTransChar(trans), NormalizeDiagChar(diag), n, k, A, lda, x, incx, TpsvTbsvType::kZ64, opencuda::cublas::kTpsvTbsvTZ, "cublasZtbsv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ZtbsvV1Fn>("cublas", "cublasZtbsv", uplo, trans, diag, n, k, A, lda, x, incx);
}

// ── 对外观测钩子（opencuda_cublas_{tpsv,tbsv}_* → 被 cublas 产物
//    hook_patterns 导出；零行为变化）。**惯例申报：两操作各自一套**，
//    共享 cublas_tpsv_tbsv_stats.h 的同一计数体（reset 一次清两套）。──

// tpsv 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_tpsv_local_count(void) {
  opencuda::cublas::TpsvTbsvStats& stats = opencuda::cublas::TpsvTbsvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.tpsv_local;
}
// tpsv S 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_tpsv_s_local_count(void) {
  opencuda::cublas::TpsvTbsvStats& stats = opencuda::cublas::TpsvTbsvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.tpsv_s_local;
}
// tpsv D 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_tpsv_d_local_count(void) {
  opencuda::cublas::TpsvTbsvStats& stats = opencuda::cublas::TpsvTbsvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.tpsv_d_local;
}
// tpsv C 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_tpsv_c_local_count(void) {
  opencuda::cublas::TpsvTbsvStats& stats = opencuda::cublas::TpsvTbsvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.tpsv_c_local;
}
// tpsv Z 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_tpsv_z_local_count(void) {
  opencuda::cublas::TpsvTbsvStats& stats = opencuda::cublas::TpsvTbsvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.tpsv_z_local;
}
// tbsv 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_tbsv_local_count(void) {
  opencuda::cublas::TpsvTbsvStats& stats = opencuda::cublas::TpsvTbsvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.tbsv_local;
}
// tbsv S 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_tbsv_s_local_count(void) {
  opencuda::cublas::TpsvTbsvStats& stats = opencuda::cublas::TpsvTbsvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.tbsv_s_local;
}
// tbsv D 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_tbsv_d_local_count(void) {
  opencuda::cublas::TpsvTbsvStats& stats = opencuda::cublas::TpsvTbsvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.tbsv_d_local;
}
// tbsv C 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_tbsv_c_local_count(void) {
  opencuda::cublas::TpsvTbsvStats& stats = opencuda::cublas::TpsvTbsvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.tbsv_c_local;
}
// tbsv Z 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_tbsv_z_local_count(void) {
  opencuda::cublas::TpsvTbsvStats& stats = opencuda::cublas::TpsvTbsvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.tbsv_z_local;
}
// 某个准入拒绝原因的累计次数（两操作共享枚举）。reason 越界返回 0。
extern "C" unsigned long long opencuda_cublas_tpsv_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kTpsvTbsvRejectReasonCount) {
    return 0;
  }
  opencuda::cublas::TpsvTbsvStats& stats = opencuda::cublas::TpsvTbsvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}
// tbsv 同款（共享同一计数体 —— 两钩子读数恒等，申报见 stats 头）。
extern "C" unsigned long long opencuda_cublas_tbsv_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kTpsvTbsvRejectReasonCount) {
    return 0;
  }
  opencuda::cublas::TpsvTbsvStats& stats = opencuda::cublas::TpsvTbsvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}
// 一行摘要（「name=count;...;tpsv_local=N;tbsv_local=M」）。返回内部缓冲指针
// （调用方不得保存/跨线程）。
extern "C" const char* opencuda_cublas_tpsv_reject_summary(void) {
  opencuda::cublas::TpsvTbsvStats& stats = opencuda::cublas::TpsvTbsvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}
// tbsv 同款（共享同一摘要缓冲）。
extern "C" const char* opencuda_cublas_tbsv_reject_summary(void) {
  opencuda::cublas::TpsvTbsvStats& stats = opencuda::cublas::TpsvTbsvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}
// 清空全部准入计数与摘要（两操作一次清；单测/差分每个用例开始前调用）。
extern "C" void opencuda_cublas_tpsv_admit_reset_stats(void) {
  opencuda::cublas::TpsvTbsvStats& stats = opencuda::cublas::TpsvTbsvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kTpsvTbsvRejectReasonCount; ++reason) {
    stats.reject[static_cast<size_t>(reason)] = 0;
  }
  stats.tpsv_local = 0;
  stats.tpsv_s_local = 0;
  stats.tpsv_d_local = 0;
  stats.tpsv_c_local = 0;
  stats.tpsv_z_local = 0;
  stats.tbsv_local = 0;
  stats.tbsv_s_local = 0;
  stats.tbsv_d_local = 0;
  stats.tbsv_c_local = 0;
  stats.tbsv_z_local = 0;
  stats.summary.clear();
}
// tbsv 同款（共享计数体 —— 任一套钩子 reset 都清两套；申报见 stats 头）。
extern "C" void opencuda_cublas_tbsv_admit_reset_stats(void) {
  opencuda::cublas::TpsvTbsvStats& stats = opencuda::cublas::TpsvTbsvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kTpsvTbsvRejectReasonCount; ++reason) {
    stats.reject[static_cast<size_t>(reason)] = 0;
  }
  stats.tpsv_local = 0;
  stats.tpsv_s_local = 0;
  stats.tpsv_d_local = 0;
  stats.tpsv_c_local = 0;
  stats.tpsv_z_local = 0;
  stats.tbsv_local = 0;
  stats.tbsv_s_local = 0;
  stats.tbsv_d_local = 0;
  stats.tbsv_c_local = 0;
  stats.tbsv_z_local = 0;
  stats.summary.clear();
}
