// OpenCuda · cuBLAS · **trsv 三角求解族**（(S|D|C|Z)trsv{,_v2,_v2_64} —— 12 符号）
// 准入拒绝的 per-reason 计数（纯观测 · SA-0124）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0124 给 trsv 三角求解 12 个 W 符号加强定义（阶段 3 攻坚难尾首批）：
//   * (S|D|C|Z)trsv{,_v2,_v2_64}（full_surface W 行实核 12 个）。
//   * **无 alpha/beta**（签名同 trmv：uplo, trans, diag, n, A, lda, x, incx）；
//     x 既读（右端 b）既写（解）—— in/out。无标量 → 指针模式无关。
//   * 本地路径 = **新内核 trsv_kernel.cu**（单线程顺序前代/回代；in-place 天然
//     安全 → 无 scratch；固定序 → 跨运行逐位自洽）。
//   * 容差口径（trsv = BLAS-2 惯例，沿 SA-0118 gemv / SA-0120 matvecstd）：探针
//     实测裕量（良态，~/sa0124/out/）S/C max~1.4e-7 / D/Z max~2.6e-16 → 单测容差
//     fp32 族（S/C）rtol=1e-5（≥70×）/ fp64 族（D/Z）rtol=1e-10（»1000×）；
//     **复数对照必须容差**（SA-0118 坑#2）；跨运行自洽 = 本地固定序逐位一致。
//   * 语义（全部 SA-0124 探针钉死，~/sa0124/probe/ + out/）：
//     - 解 op(A)·x = b（x in/out）；op(A)(i,j)：N→A(i,j) / T→A(j,i) / C→conj(A(j,i))。
//     - **复数 trans=C = 共轭转置 A^H**（双解释对照 err_conjH~1e-7 vs noconj~0.3）。
//     - **奇异/零对角 → rc=0（不报错）+ x 含 inf/nan**（无 info 出参；内核朴素除法
//       自然复刻）。准入**不**拒奇异（奇异是合法输入）。
//     - **incx**：=1 正确；≥2 官方真按步长 stride（≠trmv 族 NO-OP！）；=0 → rc=7。
//       本地只支持 incx==1（≥2/负 → 转发；官方自己面对 stride/边界）。
//   与 SA-0097/0105/0111~0123 同款动机：「自研路径为什么没被走到」只能推断为
//   准入转发、无法定位是哪条判据拒的 → 每条判据一个计数器。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响**准入判定、转发行为与返回值；
//   * 每条判据一个计数器：拒绝即对应计数 +1，放行不计（准入通过单独计入 local；
//     s/d/c/z 四类型各一个 local 计数 —— 单测路由证明）。
//
// ── 枚举的稳定性（对外契约，与 cublas_matvecstd_stats.h 同款）───────────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 kTrsvRejectReasonCount 之前；
//   * 外部工具用 opencuda_cublas_trsv_reject_count(int) 按数值取计数，
//     用 opencuda_cublas_trsv_reject_summary() 拿「名字=数值」的一行摘要。
//
// ── 检查顺序（首个拒绝即计数，短路语义；= 枚举顺序）────────────────────────────
//
//   null_handle → null_pointer → uplo_invalid → trans_invalid → diag_invalid →
//   shape_nonpositive → inc_not_one → leading_dim → dim_too_large → stream →
//   driver_launch
//
//   ⚠ driver_launch 不是「准入拒绝」而是「本地路径执行失败」（入队/启动中途）：
//   启动失败可能已部分入队 → 绝不转发。列进同一套计数器只为归因完整。
//
// ── 官方行为锚点（2026-12-11 实测，~/sa0124/out/，一进程一 case）───────────────
//
//   * NULL handle（仅 v2）：rc=1 不崩（nullhandle 探针 —— 与 trmv/symv/gbmv 同）→ 转发。
//   * NULL 数据指针（A/x）：rc=0 no-op 不崩（nullptr_S_a/x 探针 —— 与 trmv 族同）→
//     转发（沿 SA-0117/0120 纪律：共享套件只断言 rc + 计数，不断言 x 值）。
//   * n=0：rc=0 no-op（deg_S_n_zero）；n<0：rc=7 XERBLA（deg_S_n_neg「param 4」）→ 转发。
//   * uplo 非法（含 FULL=2 / 枚举 7）：rc=7 XERBLA（deg「param 1」）→ 转发。
//   * trans 非法（枚举 7）：rc=7 XERBLA（deg「param 2」）→ 转发。**trans=C 合法**
//     （共轭转置，本地支持 —— 异于 matvecstd 转发 C）。
//   * diag 非法（枚举 7）：rc=7 XERBLA（deg「param 3」）→ 转发。
//   * lda < n：rc=7 XERBLA（deg_S_lda_small「param 6」）→ 转发。
//   * incx=0：rc=7 XERBLA（deg「param 8」）；incx≥2：rc=0 且**真按步长**（incx_S_2/3
//     哨兵法：哨兵完好 + 解匹配）→ 本地只收 incx==1，余转发。
//   * 奇异/零对角：rc=0 + x 含 inf/nan（sing_S/D/C/Z）→ 本地朴素除法复刻；共享套件
//     只断言 rc（inf/nan 值比对无意义）。
//   * v1 legacy：char uplo/trans/diag；('l','n','n') 正确（v1_S/D/C/Z vs CPU 参考
//     全 PASS）；**v1 不毒化**（v1_* 毒化检查 create/destroy + v2 全 CLEAN —— 异于
//     v1 hemv 先例！但单测仍沿 SA-0120 纪律用 CPU 参照，不调官方 v1）；非法 char →
//     XERBLA no-op 不崩（v1deg_S_*：uplo='x'/trans='x'/diag='d'/'D' → 消息 + x 不变）。
//   * _v2_64 与 v2 **逐位一致**（v264_S/D bitwise_same=1）→ 只是 int64 包装。
//   * 无当前上下文（启动器 kGemmNoContext）→ 转发放行、**不计原因**（沿 SA-0117~0123
//     先例：环境状态不是准入拒绝）。

#ifndef OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_TRSV_STATS_H_
#define OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_TRSV_STATS_H_

#include <mutex>
#include <string>

namespace opencuda {
namespace cublas {

// 哨兵：「还没记下任何原因」（准入通过或外部传错）。
constexpr int kTrsvRejectNone = -1;

// 准入拒绝原因（顺序 = 检查顺序；只追加不改动 —— 见文件头）。
enum TrsvRejectReason {
  kTrsvRejectNullHandle = 0,   // v2 handle == nullptr（官方 rc=1 不崩）
  kTrsvRejectNullPointer,      // A / x 任一 nullptr（官方 rc=0 no-op —— 与 trmv 族同）
  kTrsvRejectUploInvalid,      // uplo ∉ {L, U}（含 FULL=2/非法 —— 官方 rc=7 XERBLA）
  kTrsvRejectTransInvalid,     // trans ∉ {N, T, C}（官方 rc=7）。**C 合法**（共轭转置，
                               // 本地支持 —— 异于 matvecstd 转发 C）
  kTrsvRejectDiagInvalid,      // diag ∉ {NON_UNIT, UNIT}（官方 rc=7；cuBLAS 无 'D'）
  kTrsvRejectShapeNonPositive, // n <= 0（n=0 官方 rc=0 no-op；n<0 官方 rc=7）
  kTrsvRejectIncNotOne,        // incx != 1（官方 ≥2 真 stride / =0 rc=7；本地只收 1）
  kTrsvRejectLeadingDim,       // lda < n（官方 rc=7）
  kTrsvRejectDimTooLarge,      // 维度 / A 跨度 > INT32_MAX（内核 int 索引 UB 防线）
  kTrsvRejectStream,           // v2 公开 getter 读不到 stream
  kTrsvRejectDriverLaunch,     // 内核启动失败（可能已部分入队 → 绝不转发）

  // 哨兵 = 原因总数（新原因加在这一行**之前**，数值只追加不改动）。
  kTrsvRejectReasonCount,
};

// 原因名（与枚举同序；索引 = 枚举值）。越界返回 "unknown"。
inline const char* TrsvRejectReasonName(int reason) {
  static const char* const kNames[] = {
      "null_handle",
      "null_pointer",
      "uplo_invalid",
      "trans_invalid",
      "diag_invalid",
      "shape_nonpositive",
      "inc_not_one",
      "leading_dim",
      "dim_too_large",
      "stream",
      "driver_launch",
  };
  if (reason < 0 || reason >= kTrsvRejectReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

// ── 共享计数体（形态与 cublas_matvecstd_stats.h 同款）──────────────────────────

struct TrsvStats {
  std::mutex mutex;
  unsigned long long reject[kTrsvRejectReasonCount] = {};
  unsigned long long local = 0;   // 准入通过、进入本地路径的总次数
  unsigned long long s_local = 0; // 其中 S 类型（fp32）
  unsigned long long d_local = 0; // 其中 D 类型（fp64）
  unsigned long long c_local = 0; // 其中 C 类型（cuComplex）
  unsigned long long z_local = 0; // 其中 Z 类型（cuDoubleComplex）
  std::string summary;            // 「name=count;...;local=N」一行摘要（缓存）
};

inline TrsvStats& TrsvStatsRef() {
  static TrsvStats* stats = new TrsvStats();
  return *stats;
}

// 重建摘要（调用方必须持锁）。
inline void RebuildTrsvSummaryLocked(TrsvStats* stats) {
  std::string out;
  for (int reason = 0; reason < kTrsvRejectReasonCount; ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += TrsvRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[reason]);
  }
  out += ";local=";
  out += std::to_string(stats->local);
  stats->summary = std::move(out);
}

// 记一次准入拒绝（reason 越界则丢弃 —— 防御，正常路径不会越界）。
inline void NoteTrsvReject(int reason) {
  if (reason < 0 || reason >= kTrsvRejectReasonCount) {
    return;
  }
  try {
    TrsvStats& stats = TrsvStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[reason];
    RebuildTrsvSummaryLocked(&stats);
  } catch (...) {
  }
}

// 类型标识（local 计数分类型）。
enum TrsvTypeFam { kTrsvTS = 0, kTrsvTD, kTrsvTC, kTrsvTZ };

// 记一次准入通过（type 分类型；local = 总数）。任何异常都不许影响行为。
inline void NoteTrsvLocal(int type) {
  try {
    TrsvStats& stats = TrsvStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local;
    switch (type) {
      case kTrsvTS: ++stats.s_local; break;
      case kTrsvTD: ++stats.d_local; break;
      case kTrsvTC: ++stats.c_local; break;
      case kTrsvTZ: ++stats.z_local; break;
      default: break;
    }
    RebuildTrsvSummaryLocked(&stats);
  } catch (...) {
  }
}

}  // namespace cublas
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_TRSV_STATS_H_
