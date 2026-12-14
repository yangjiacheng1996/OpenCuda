// OpenCuda · cuBLAS · **trmm 三角矩阵乘族**（(S|D|C|Z)trmm{,_v2,_v2_64} —— 12 符号）
// 准入拒绝的 per-reason 计数（纯观测 · SA-0130）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0130 给 trmm 12 个 W 符号加强定义（阶段 3 批 6）：
//   * (S|D|C|Z)trmm{,_v2,_v2_64}（12）
//     （full_surface W 行实核 12 个；cublasXt{S,D,C,Z}trmm 4 个**排除** =
//     SA-0103 §3.4-a 范围尾政策 —— 多 GPU 编排超出单卡目标平台，不动；
//     **无 Batched 变体**、**无 _64 裸形态** —— 清单实核）。
//   * 签名：v2/_v2_64 = (handle, side, uplo, trans, diag, m, n, alpha*, A, lda,
//     **const B**, ldb, **C**, ldc) —— B 只读、C 独立输出、**无 beta**；
//     v1 base = (side, uplo, transa, diag, m, n, alpha 传值, A, lda, **B in/out**,
//     ldb) —— **无 C**（原地）、void 返回、无 handle、默认流。
//     side=L：op(A) m×m、B m×n、C m×n、lda≥m；side=R：op(A) n×n、lda≥n；
//     ldb/ldc≥m。
//   * 本地路径 = **新内核 trmm_kernel.cu**（4 入口；一向量（列/行）一线程
//     grid-stride；**扫描方向按 (side,uplo,trans) 判定** —— v1 in-place 安全
//     的关键，见 trmm_kernel.cu 文件头）。
//   * 语义（全部 SA-0130 探针钉死，~/sa0130/probe/ + out/）：
//     - side=L：C = α·op(A)·B（逐列）；side=R：C = α·B·op(A)（逐行）。
//     - op(A)(i,j)：N→A(i,j) / T→A(j,i) / C→conj(A(j,i))（共轭转置 A^H ——
//       sem 探针复数双解释对照钉死；**trmm 独立探针，勿外推 syrk 族**）。
//     - 三角读取模式：sem/tri 探针钉死（见 trmm_kernel.cu 文件头 —— 本族核心）。
//     - diag=UNIT → 对角 = 1（不读存储 —— unit 探针 leak/nan 钉死）。
//     - alpha：=0 语义（写零 vs 不写 vs 计算传播 —— alpha 探针钉死）；
//       =NaN / ±inf 角点诚实标注。**DEVICE 指针模式 → 转发**（hybrid 正常面，
//       非 EP；ptrmode 探针官方 DEVICE 模式正确计算）。
//     - lda/ldb/ldc：side=L lda≥m / side=R lda≥n / ldb≥m / ldc≥m（违规 rc=7
//       XERBLA —— deg 探针 param 编号钉死）。
//     - m/n=0 → rc=0 no-op；m/n<0 → rc=7（deg 探针）。
//     - NULL C / NULL A/B / NULL alpha / NULL handle → rc 形态 deg 探针逐参数钉死。
//     - C==A / C==B 混叠 → 官方行为 alias 探针钉死（→ 混叠转发忠实）。
//     - v1 legacy：char 参数（side l/L r/R；uplo l/L u/U；trans n/N t/T c/C；
//       diag n/N u/U —— v1c 探针全接受 + 语义 = v2 同解释）；alpha **传值**；
//       B **in/out 原地**；void 返回；默认流。**v1 毒化面** v1 探针钉死。
//     - _v2_64 ≡ v2 逐位（var264 探针）。
//   与 SA-0097/0105/0111~0129 同款动机：「自研路径为什么没被走到」只能推断为
//   准入转发、无法定位是哪条判据拒的 → 每条判据一个计数器。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响**准入判定、转发行为与返回值；
//   * 每条判据一个计数器：拒绝即对应计数 +1，放行不计（准入通过单独计入 local；
//     s/d/c/z 四类型各一个 local 计数 —— 单测路由证明）。
//
// ── 枚举的稳定性（对外契约，与 cublas_trsm_stats.h 同款）───────────────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 kTrmmRejectReasonCount 之前；
//   * 外部工具用 opencuda_cublas_trmm_reject_count(int) 按数值取计数，
//     用 opencuda_cublas_trmm_reject_summary() 拿「名字=数值」的一行摘要。
//
// ── 检查顺序（首个拒绝即计数，短路语义；= 枚举顺序）────────────────────────────
//
//   null_handle → null_pointer → side_invalid → uplo_invalid → trans_invalid →
//   diag_invalid → shape_nonpositive → leading_dim → dim_too_large → pointer_mode →
//   stream → aliasing → driver_launch
//
//   ⚠ driver_launch 不是「准入拒绝」而是「本地路径执行失败」（入队/启动中途）：
//   启动失败可能已部分入队 → 绝不转发。列进同一套计数器只为归因完整。

#ifndef OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_TRMM_STATS_H_
#define OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_TRMM_STATS_H_

#include <mutex>
#include <string>

namespace opencuda {
namespace cublas {

// 哨兵：「还没记下任何原因」（准入通过或外部传错）。
constexpr int kTrmmRejectNone = -1;

// 准入拒绝原因（顺序 = 检查顺序；只追加不改动 —— 见文件头）。
enum TrmmRejectReason {
  kTrmmRejectNullHandle = 0,     // v2 handle == nullptr（官方 rc 形态 deg 探针钉死）
  kTrmmRejectNullPointer,        // alpha / A / B / C 任一 nullptr（官方 rc 形态 deg
                                 // 探针逐参数钉死 —— 转发忠实官方）
  kTrmmRejectSideInvalid,        // side ∉ {L, R}（官方 rc=7 XERBLA）
  kTrmmRejectUploInvalid,        // uplo ∉ {L, U}（含 FULL=2/非法 —— 官方 rc=7）
  kTrmmRejectTransInvalid,       // trans ∉ {N, T, C}（**OP_CONJG=3 也拒** —— 官方
                                 // rc=7；C=共轭转置本地支持）
  kTrmmRejectDiagInvalid,        // diag ∉ {NON_UNIT, UNIT}（官方 rc=7）
  kTrmmRejectShapeNonPositive,   // m <= 0 或 n <= 0（m/n=0 官方 rc=0 no-op；<0 rc=7）
  kTrmmRejectLeadingDim,         // lda < (side=L?m:n) 或 ldb < m 或 ldc < m（官方 rc=7）
  kTrmmRejectDimTooLarge,        // 维度 / A·B·C 跨度 > INT32_MAX（内核 int 形参 UB 防线）
  kTrmmRejectPointerMode,        // pointer mode != HOST（DEVICE → 转发；hybrid 正常面，
                                 // 非 EP —— ptrmode 探针官方 DEVICE 模式正确计算）
  kTrmmRejectStream,             // 公开 getter 读不到 stream
  kTrmmRejectAliasing,           // C==A / C==B 混叠（v2 指针相同 / v1 B==A →
                                 // 转发；官方行为 alias 探针钉死）
  kTrmmRejectDriverLaunch,       // 内核启动失败（可能已部分入队 → 绝不转发）

  // 哨兵 = 原因总数（新原因加在这一行**之前**，数值只追加不改动）。
  kTrmmRejectReasonCount,
};

// 原因名（与枚举同序；索引 = 枚举值）。越界返回 "unknown"。
inline const char* TrmmRejectReasonName(int reason) {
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
      "stream",
      "aliasing",
      "driver_launch",
  };
  if (reason < 0 || reason >= kTrmmRejectReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

// ── 共享计数体（形态与 cublas_trsm_stats.h 同款）────────────────────────────────

struct TrmmStats {
  std::mutex mutex;
  unsigned long long reject[kTrmmRejectReasonCount] = {};
  unsigned long long local = 0;   // 准入通过、进入本地路径的总次数
  unsigned long long s_local = 0; // 其中 S 类型（fp32）
  unsigned long long d_local = 0; // 其中 D 类型（fp64）
  unsigned long long c_local = 0; // 其中 C 类型（cuComplex）
  unsigned long long z_local = 0; // 其中 Z 类型（cuDoubleComplex）
  std::string summary;            // 「name=count;...;local=N」一行摘要（缓存）
};

inline TrmmStats& TrmmStatsRef() {
  static TrmmStats* stats = new TrmmStats();
  return *stats;
}

// 重建摘要（调用方必须持锁）。
inline void RebuildTrmmSummaryLocked(TrmmStats* stats) {
  std::string out;
  for (int reason = 0; reason < kTrmmRejectReasonCount; ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += TrmmRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[reason]);
  }
  out += ";local=";
  out += std::to_string(stats->local);
  stats->summary = std::move(out);
}

// 记一次准入拒绝（reason 越界则丢弃 —— 防御，正常路径不会越界）。
inline void NoteTrmmReject(int reason) {
  if (reason < 0 || reason >= kTrmmRejectReasonCount) {
    return;
  }
  try {
    TrmmStats& stats = TrmmStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[reason];
    RebuildTrmmSummaryLocked(&stats);
  } catch (...) {
  }
}

// 类型标识（local 计数分类型）。
enum TrmmTypeFam { kTrmmTS = 0, kTrmmTD, kTrmmTC, kTrmmTZ };

// 记一次准入通过（type 分类型；local = 总数）。任何异常都不许影响行为。
inline void NoteTrmmLocal(int type) {
  try {
    TrmmStats& stats = TrmmStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local;
    switch (type) {
      case kTrmmTS: ++stats.s_local; break;
      case kTrmmTD: ++stats.d_local; break;
      case kTrmmTC: ++stats.c_local; break;
      case kTrmmTZ: ++stats.z_local; break;
      default: break;
    }
    RebuildTrmmSummaryLocked(&stats);
  } catch (...) {
  }
}

}  // namespace cublas
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_TRMM_STATS_H_
