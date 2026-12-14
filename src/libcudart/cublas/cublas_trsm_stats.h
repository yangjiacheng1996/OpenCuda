// OpenCuda · cuBLAS · **trsm 三角求解（矩阵右端）族**（(S|D|C|Z)trsm{,_v2,_v2_64} +
// (S|D|C|Z)trsmBatched{,_64} —— 20 符号）准入拒绝的 per-reason 计数（纯观测 · SA-0126）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0126 给 trsm 20 个 W 符号加强定义（阶段 3 批 3）：
//   * (S|D|C|Z)trsm{,_v2,_v2_64}（12）+ (S|D|C|Z)trsmBatched{,_64}（8）
//     （full_surface W 行实核 20 个；cublasXt{S,D,C,Z}trsm 4 个**排除** =
//     SA-0103 §3.4-a 范围尾政策 —— 多 GPU 编排超出单卡目标平台，不动）。
//   * 签名：(handle, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb)；
//     **alpha 是指针**（v2/Batched；v1 base 传值）；B 既读（右端）既写（解）in/out；
//     **无 beta**（≠ trmm/gemm）。side=L：op(A) m×m、B m×n、lda≥m；side=R：op(A)
//     n×n、lda≥n；ldb≥m。
//   * 本地路径 = **新内核 trsm_kernel.cu**（base 一向量一线程 / batched 一矩阵一
//     线程 grid-stride；向量/矩阵间独立无竞态；固定序 → 跨运行逐位自洽）。
//   * 容差口径（沿 SA-0124 trsv / SA-0125 luqr）：探针实测裕量（良态，~/sa0126/out/
//     tol_*）S ≤5.9e-8 / C ≤6.9e-8 / D ≤1.6e-16 / Z ≤2.0e-16 → 单测容差 fp32 族
//     （S/C）rtol=1e-5（≥170×）/ fp64 族（D/Z）rtol=1e-10（»1e5×）；**复数对照必须
//     容差**（SA-0118 坑#2）；跨运行自洽 = 本地固定序逐位一致。
//   * 语义（全部 SA-0126 探针钉死，~/sa0126/probe/ + out/）：
//     - side=L：X = α·op(A)⁻¹·B（逐列）；side=R：X = α·B·op(A)⁻¹（逐行 = 对
//       op(A)ᵀ 的向量求解；**前代方向与 L 相反**）。
//     - op(A)(i,j)：N→A(i,j) / T→A(j,i) / C→conj(A(j,i))（共轭转置 A^H ——
//       sem 探针复数双解释对照 verdict=conjH ×16 钉死；实数 C=T 逐位）。
//     - **奇异/零对角 → rc=0（不报错）+ B 含 inf/nan**（无 info 出参；sing 探针）。
//       内核朴素除法自然复刻。准入**不**拒奇异（合法输入）。
//     - **diag=UNIT → 存储对角被忽略**（singunit NaN 毒化探针 UNIT_IGNORED ×4）。
//     - **alpha**：=0 良态 → X 全零（alpha0 探针）；=0 奇异 → nan（solve-then-scale
//       自然复刻，官方同）；=NaN → 全 nan；**=±inf → 官方 inf/nan 混合组成与我们
//       （全 ±inf）不同**（alphaspec 探针 S/D 6inf+6nan / C/Z 全 nan；rc 一致=0；
//       病态角点无框架观测 —— 诚实标注报告 §已知限制）。**DEVICE 指针模式 → 转发**
//       （hybrid 正常面，非 EP；ptrmode 探针官方 DEVICE 模式正确计算）。
//     - **lda/ldb**：side=L lda≥m / side=R lda≥n / ldb≥m（违规 rc=7 XERBLA
//       param 9/11；ldaR_ok 探针 side=R lda=n 合法）。
//     - **m/n=0 → rc=0 no-op；m/n<0 → rc=7**（param 5/6）。
//     - **batched batchCount=0 → rc=0 no-op**（≠ getrs 的 rc=13 —— LU/QR 坑#7
//       「逐操作禁外推」再现；batchCount<0 → rc=7）。
//     - **NULL A/B（base）/ NULL 数组或条目（batched）→ rc=0 + 异步 fault(700)**
//       （deg/batdeg 探针 sync rc 钉死 —— LU/QR 坑#4 同款；**不进共享套件**；
//       null_pointer 准入由代码评审 + 隔离探针覆盖）。NULL alpha → rc=7（同步拒）。
//     - **A==B 混叠 → 官方静默损坏**（alias 探针 relerr~1.0 rc=0）→ **混叠转发**
//       （getri 先例 SA-0125 决策#3：忠实官方含其 bug；窄准入非 EP）。
//     - **v1 legacy**：char 参数（side l/L r/R；uplo l/L u/U；trans n/N t/T c/C；
//       diag n/N u/U —— v1c 探针全接受 + 语义 = v2 同解释）；alpha **传值**；无
//       handle；void 返回；默认流。**v1 不毒化**（v1 探针 poison_clean=1 ×4 ——
//       沿 trsv；异于 v1 hemv 先例）。非法 char → XERBLA no-op（b_changed=0）。
//     - **_v2_64 ≡ v2 逐位**（var264 S 全 24 组合 + D/C/Z 代表）；**Batched_64 ≡
//       Batched 逐位**（bat 探针）；Batched(3) ≈ v2 逐矩阵（relerr ~5e-8，非逐位
//       —— 官方内部 kernel 不同；信息性）。
//   与 SA-0097/0105/0111~0125 同款动机：「自研路径为什么没被走到」只能推断为
//   准入转发、无法定位是哪条判据拒的 → 每条判据一个计数器。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响**准入判定、转发行为与返回值；
//   * 每条判据一个计数器：拒绝即对应计数 +1，放行不计（准入通过单独计入 local；
//     s/d/c/z 四类型各一个 local 计数 —— 单测路由证明）。
//
// ── 枚举的稳定性（对外契约，与 cublas_trsv_stats.h 同款）───────────────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 kTrsmRejectReasonCount 之前；
//   * 外部工具用 opencuda_cublas_trsm_reject_count(int) 按数值取计数，
//     用 opencuda_cublas_trsm_reject_summary() 拿「名字=数值」的一行摘要。
//
// ── 检查顺序（首个拒绝即计数，短路语义；= 枚举顺序）────────────────────────────
//
//   null_handle → null_pointer → side_invalid → uplo_invalid → trans_invalid →
//   diag_invalid → shape_nonpositive → leading_dim → dim_too_large → pointer_mode →
//   batch_nonpositive → stream → device_array → aliasing → driver_launch
//
//   ⚠ driver_launch 不是「准入拒绝」而是「本地路径执行失败」（入队/启动中途）：
//   启动失败可能已部分入队 → 绝不转发。列进同一套计数器只为归因完整。
//
// ── 官方行为锚点（2026-12-14 实测，~/sa0126/out/，一进程一 case）───────────────
//
//   * NULL handle（仅 v2）：rc=1 不崩（deg_S_nullhandle —— 与 trsv/luqr 同）→ 转发。
//   * NULL alpha：rc=7（XERBLA 同步拒，无 fault）→ 转发。
//   * NULL A/B（base）：rc=0 + **异步 fault(700)**（deg_S_nullA/nullB sync=700）→
//     转发（忠实官方；不进共享套件）。
//   * m/n=0：rc=0 no-op（deg m0/n0 b_changed=0）；m/n<0：rc=7（param 5/6）→ 转发。
//   * side 非法（7）：rc=7 XERBLA「param 1」；uplo 非法（FULL=2/7）：rc=7「param 2」；
//     trans 非法（**OP_CONJG=3 也拒**/7）：rc=7「param 3」；diag 非法（2/7）：rc=7
//     「param 4」→ 全转发。
//   * lda 不足：side=L lda<m → rc=7「param 9」；side=R lda=n **合法**（ldaR_ok
//     rc=0 b_changed=1）、lda<n → rc=7；ldb<m → rc=7「param 11」→ 转发。
//   * 奇异/零对角：rc=0 + B 含 inf/nan（sing_S/D/C/Z）→ 本地朴素除法复刻；共享
//     套件只断言 rc（inf/nan 值比对无意义）。
//   * batched batchCount=0：rc=0 no-op（batdeg_S/Z batch0）；<0：rc=7；NULL 数组/
//     条目：rc=0 + 异步 fault(700)（batdeg null* sync=700）→ 转发 + 不进共享套件。
//   * batchCount=100000（条目混叠）：rc=0 + 10.2ms（batchhuge）—— 无溢出问题。
//   * v1 legacy：('l','l','n','n') 正确（v1_S/D/C/Z vs CPU 参考全 PASS）；**v1 不
//     毒化**（v1_* poison_clean=1）；char 大小写全接受（v1c 14 case）；非法 char →
//     XERBLA no-op 不崩（v1deg b_changed=0）。
//   * _v2_64 与 v2 **逐位一致**（var264 bitwise_same=1）；Batched_64 ≡ Batched 逐位。
//   * 无当前上下文（启动器 kGemmNoContext）→ 转发放行、**不计原因**（沿 SA-0117~0125
//     先例：环境状态不是准入拒绝）。

#ifndef OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_TRSM_STATS_H_
#define OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_TRSM_STATS_H_

#include <mutex>
#include <string>

namespace opencuda {
namespace cublas {

// 哨兵：「还没记下任何原因」（准入通过或外部传错）。
constexpr int kTrsmRejectNone = -1;

// 准入拒绝原因（顺序 = 检查顺序；只追加不改动 —— 见文件头）。
enum TrsmRejectReason {
  kTrsmRejectNullHandle = 0,     // v2 handle == nullptr（官方 rc=1 不崩）
  kTrsmRejectNullPointer,        // alpha / A / B 任一 nullptr（官方：alpha NULL rc=7；
                                 // A/B NULL rc=0 + 异步 fault 700 —— 转发忠实官方）
  kTrsmRejectSideInvalid,        // side ∉ {L, R}（官方 rc=7 XERBLA「param 1」）
  kTrsmRejectUploInvalid,        // uplo ∉ {L, U}（含 FULL=2/非法 —— 官方 rc=7「param 2」）
  kTrsmRejectTransInvalid,       // trans ∉ {N, T, C}（**OP_CONJG=3 也拒** —— 官方 rc=7
                                 // 「param 3」；C=共轭转置本地支持）
  kTrsmRejectDiagInvalid,        // diag ∉ {NON_UNIT, UNIT}（官方 rc=7「param 4」）
  kTrsmRejectShapeNonPositive,   // m <= 0 或 n <= 0（m/n=0 官方 rc=0 no-op；<0 rc=7）
  kTrsmRejectLeadingDim,         // lda < (side=L?m:n) 或 ldb < m（官方 rc=7「param 9/11」）
  kTrsmRejectDimTooLarge,        // 维度 / A·B 跨度 > INT32_MAX（内核 int 形参 UB 防线）
  kTrsmRejectPointerMode,        // pointer mode != HOST（DEVICE → 转发；hybrid 正常面，
                                 // 非 EP —— ptrmode 探针官方 DEVICE 模式正确计算）
  kTrsmRejectBatchNonPositive,   // batched batchCount <= 0（batch=0 官方 rc=0 no-op ——
                                 // ≠ getrs 的 rc=13，逐操作禁外推；<0 rc=7）
  kTrsmRejectStream,             // 公开 getter 读不到 stream
  kTrsmRejectDeviceArray,        // batched 设备指针数组读回失败（无上下文/捕获中/
                                 // DtoH 失败/条目空指针 —— 沿 gemm_batched/luqr 先例）
  kTrsmRejectAliasing,           // A==B 混叠（base 指针相同 / batched 条目相同 →
                                 // 转发；官方混叠静默损坏 —— alias 探针；getri 先例）
  kTrsmRejectDriverLaunch,       // 内核启动失败（可能已部分入队 → 绝不转发）

  // 哨兵 = 原因总数（新原因加在这一行**之前**，数值只追加不改动）。
  kTrsmRejectReasonCount,
};

// 原因名（与枚举同序；索引 = 枚举值）。越界返回 "unknown"。
inline const char* TrsmRejectReasonName(int reason) {
  static const char* const kNames[] = {
      "null_handle",
      "null_pointer",
      "side_invalid",
      "uplo_invalid",
      "trans_invalid",
      "diag_invalid",
      "shape_nonpositive",
      "leading_dim",
      "dim_too_large",
      "pointer_mode",
      "batch_nonpositive",
      "stream",
      "device_array",
      "aliasing",
      "driver_launch",
  };
  if (reason < 0 || reason >= kTrsmRejectReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

// ── 共享计数体（形态与 cublas_trsv_stats.h 同款）────────────────────────────────

struct TrsmStats {
  std::mutex mutex;
  unsigned long long reject[kTrsmRejectReasonCount] = {};
  unsigned long long local = 0;   // 准入通过、进入本地路径的总次数
  unsigned long long s_local = 0; // 其中 S 类型（fp32）
  unsigned long long d_local = 0; // 其中 D 类型（fp64）
  unsigned long long c_local = 0; // 其中 C 类型（cuComplex）
  unsigned long long z_local = 0; // 其中 Z 类型（cuDoubleComplex）
  std::string summary;            // 「name=count;...;local=N」一行摘要（缓存）
};

inline TrsmStats& TrsmStatsRef() {
  static TrsmStats* stats = new TrsmStats();
  return *stats;
}

// 重建摘要（调用方必须持锁）。
inline void RebuildTrsmSummaryLocked(TrsmStats* stats) {
  std::string out;
  for (int reason = 0; reason < kTrsmRejectReasonCount; ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += TrsmRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[reason]);
  }
  out += ";local=";
  out += std::to_string(stats->local);
  stats->summary = std::move(out);
}

// 记一次准入拒绝（reason 越界则丢弃 —— 防御，正常路径不会越界）。
inline void NoteTrsmReject(int reason) {
  if (reason < 0 || reason >= kTrsmRejectReasonCount) {
    return;
  }
  try {
    TrsmStats& stats = TrsmStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[reason];
    RebuildTrsmSummaryLocked(&stats);
  } catch (...) {
  }
}

// 类型标识（local 计数分类型）。
enum TrsmTypeFam { kTrsmTS = 0, kTrsmTD, kTrsmTC, kTrsmTZ };

// 记一次准入通过（type 分类型；local = 总数）。任何异常都不许影响行为。
inline void NoteTrsmLocal(int type) {
  try {
    TrsmStats& stats = TrsmStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local;
    switch (type) {
      case kTrsmTS: ++stats.s_local; break;
      case kTrsmTD: ++stats.d_local; break;
      case kTrsmTC: ++stats.c_local; break;
      case kTrsmTZ: ++stats.z_local; break;
      default: break;
    }
    RebuildTrsmSummaryLocked(&stats);
  } catch (...) {
  }
}

}  // namespace cublas
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_TRSM_STATS_H_
