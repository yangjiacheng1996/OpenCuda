// OpenCuda · cuBLAS · **tpttr/trttp 三角 packed↔full 转换族**
// （{S,D,C,Z}tpttr + {S,D,C,Z}trttp —— 8 符号）
// 准入拒绝的 per-reason 计数（纯观测 · SA-0136）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0136 给 tpttr/trttp 转换族 8 个 W 符号加强定义（阶段 3 批 12）：
//   * {S,D,C,Z}tpttr 4（packed → full）+ {S,D,C,Z}trttp 4（full → packed）。
//   * **无 alpha/beta**（转换族纯搬运 → pointer mode 面不存在；tpsv/dgmm 先例）。
//   * 本地路径 = **新内核 tpttr_trttp_kernel.cu**（grid-stride 一元素一线程；
//     H0 packed 布局 —— SA-0134/0135 同款，本批 layout/roundtrip 探针独立重验）。
//   * 语义（全部 SA-0136 探针钉死，~/sa0136/out/layout.log + roundtrip.log）：
//     - packed 布局 H0（列主序）：L = 列 j 存 rows j..n-1；U = 列 j 存 rows 0..j。
//       layout 探针 4 类型 × 2 uplo × n{1,2,5} × lda{n,n+2}：H0 bad=0；
//       竞争映射 H1（行主序）bad=10、swap（三角互换）bad=13 —— 全分离。
//     - tpttr **只写 uplo 三角**；非 uplo 三角与 lda padding **原样保留**
//       （sentinel 探针 other_same=全部 / padwrite=0）。
//     - trttp **只读 uplo 三角**。
//     - **逐位**：纯搬运无算术 → 产物 vs 官方逐位（layout/roundtrip 探针
//       bitwise 全等；SA-0135 标杆水位线）。
//     - round-trip：trttp(tpttr(A)) uplo 三角 ≡ A；tpttr(trttp(p)) ≡ p
//       （8 组合 tri_diff=0 / p_same=1）。
//     - **in-place**：官方支持 A==AP（inplace 探针 4 类型 bad=0）；本内核不表达
//       混叠 → family 层 overlap 判据拒绝转发（忠实保持官方 in-place 行为）。
//     - **NULL**：handle → rc=1 不崩不毒化；AP/A 数据指针 → rc=0 但**毒化
//       create**（null_* 探针 reclean=1）→ 绝不本地、绝不进共享套件。
//     - **退化**：n=0 → rc=0 no-op；n<0 → rc=7（p2）；uplo=FULL/非法 → rc=7（p1）；
//       lda<n → rc=7（tpttr p5 / trttp p4 —— XERBLA param 逐族实证）。
//     - **v1/v2**：本族**无 v1 base、无 _v2/_v2_64 变体**（full_surface 实核：
//       只有 cublas{S,D,C,Z}{tpttr,trttp} 8 个 base 名）。
//   与 SA-0097/0105/0111~0135 同款动机：「自研路径为什么没被走到」只能推断为
//   准入转发、无法定位是哪条判据拒的 → 每条判据一个计数器。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响**准入判定、转发行为与返回值；
//   * 每条判据一个计数器：拒绝即对应计数 +1，放行不计（准入通过单独计入 local；
//     s/d/c/z 四类型 × tpttr/trttp 两操作各一个 local 计数 —— 单测路由证明）。
//
// ── 钩子命名（本批申报的惯例）──────────────────────────────────────────────────
//
//   **两操作各自一套**：opencuda_cublas_tpttr_{local,s,d,c,z}_local_count /
//   reject_count(int) / reject_summary / admit_reset_stats 与
//   opencuda_cublas_trttp_* 同款（carriers hook_patterns ["opencuda_cublas_*"]
//   已覆盖，不改 carriers.toml）。两套钩子共享本 stats 结构（reset 一次清两套）。
//
// ── 枚举的稳定性（对外契约，与 cublas_tpsv_tbsv_stats.h 同款）───────────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 kTpttrTrttpRejectReasonCount 之前；
//   * 外部工具用 opencuda_cublas_{tpttr,trttp}_reject_count(int) 按数值取计数，
//     用 opencuda_cublas_{tpttr,trttp}_reject_summary() 拿「名字=数值」的一行摘要。
//
// ── 检查顺序（首个拒绝即计数，短路语义；= 枚举顺序）────────────────────────────
//
//   null_handle → null_pointer → uplo_invalid → shape_nonpositive → leading_dim →
//   dim_too_large → overlap → stream → driver_launch
//
//   ⚠ dim_too_large 在 overlap **之前**：跨度/维度先钳到 INT32_MAX 以内，overlap
//   的字节数计算（n·lda·esz / slots·esz）才不会溢出。
//
//   ⚠ driver_launch 不是「准入拒绝」而是「本地路径执行失败」（入队/启动中途）：
//   启动失败可能已部分入队 → 绝不转发。列进同一套计数器只为归因完整。

#ifndef OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_TPTTR_TRTTP_STATS_H_
#define OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_TPTTR_TRTTP_STATS_H_

#include <mutex>
#include <string>

namespace opencuda {
namespace cublas {

// 哨兵：「还没记下任何原因」（准入通过或外部传错）。
constexpr int kTpttrTrttpRejectNone = -1;

// 准入拒绝原因（顺序 = 检查顺序；只追加不改动 —— 见文件头）。
enum TpttrTrttpRejectReason {
  kTpttrTrttpRejectNullHandle = 0,  // handle == nullptr（官方 rc=1 不崩不毒化）
  kTpttrTrttpRejectNullPointer,     // AP/A 任一 nullptr（官方 rc=0 但毒化 create ——
                                    // 转发忠实；**绝不本地**）
  kTpttrTrttpRejectUploInvalid,     // uplo ∉ {L, U}（含 FULL=2/非法 —— 官方 rc=7 XERBLA p1）
  kTpttrTrttpRejectShapeNonPositive,  // n <= 0（n=0 官方 rc=0 no-op；n<0 官方 rc=7 p2）
  kTpttrTrttpRejectLeadingDim,      // lda < n（官方 rc=7：tpttr p5 / trttp p4）
  kTpttrTrttpRejectDimTooLarge,     // 维度 / 跨度 > INT32_MAX（内核 int 索引 UB 防线；
                                    // 先于 overlap —— 跨度钳位后字节数计算不溢出）
  kTpttrTrttpRejectOverlap,         // AP 与 A 地址区间重叠（官方支持 in-place ——
                                    // 本内核不表达混叠 → 转发忠实保持官方行为）
  kTpttrTrttpRejectStream,          // 公开 getter 读不到 stream
  kTpttrTrttpRejectDriverLaunch,    // 内核启动失败（可能已部分入队 → 绝不转发）

  // 哨兵 = 原因总数（新原因加在这一行**之前**，数值只追加不改动）。
  kTpttrTrttpRejectReasonCount,
};

// 原因名（与枚举同序；索引 = 枚举值）。越界返回 "unknown"。
inline const char* TpttrTrttpRejectReasonName(int reason) {
  static const char* const kNames[] = {
      "null_handle",
      "null_pointer",
      "uplo_invalid",
      "shape_nonpositive",
      "leading_dim",
      "dim_too_large",
      "overlap",
      "stream",
      "driver_launch",
  };
  if (reason < 0 || reason >= kTpttrTrttpRejectReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

// ── 共享计数体（形态与 cublas_tpsv_tbsv_stats.h 同款；两操作 × 四类型 local 分开）───

struct TpttrTrttpStats {
  std::mutex mutex;
  unsigned long long reject[kTpttrTrttpRejectReasonCount] = {};
  unsigned long long tpttr_local = 0;  // tpttr 准入通过、进入本地路径的总次数
  unsigned long long tpttr_s_local = 0;
  unsigned long long tpttr_d_local = 0;
  unsigned long long tpttr_c_local = 0;
  unsigned long long tpttr_z_local = 0;
  unsigned long long trttp_local = 0;  // trttp 同上
  unsigned long long trttp_s_local = 0;
  unsigned long long trttp_d_local = 0;
  unsigned long long trttp_c_local = 0;
  unsigned long long trttp_z_local = 0;
  std::string summary;  // 「name=count;...;tpttr_local=N;trttp_local=M」一行摘要（缓存）
};

inline TpttrTrttpStats& TpttrTrttpStatsRef() {
  static TpttrTrttpStats* stats = new TpttrTrttpStats();
  return *stats;
}

// 重建摘要（调用方必须持锁）。
inline void RebuildTpttrTrttpSummaryLocked(TpttrTrttpStats* stats) {
  std::string out;
  for (int reason = 0; reason < kTpttrTrttpRejectReasonCount; ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += TpttrTrttpRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[reason]);
  }
  out += ";tpttr_local=";
  out += std::to_string(stats->tpttr_local);
  out += ";trttp_local=";
  out += std::to_string(stats->trttp_local);
  stats->summary = std::move(out);
}

// 记一次准入拒绝（reason 越界则丢弃 —— 防御，正常路径不会越界）。
inline void NoteTpttrTrttpReject(int reason) {
  if (reason < 0 || reason >= kTpttrTrttpRejectReasonCount) {
    return;
  }
  try {
    TpttrTrttpStats& stats = TpttrTrttpStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[reason];
    RebuildTpttrTrttpSummaryLocked(&stats);
  } catch (...) {
  }
}

// 操作标识（local 计数分操作）。
enum TpttrTrttpOp { kTpttrTrttpOpTpttr = 0, kTpttrTrttpOpTrttp };

// 类型标识（local 计数分类型）。
enum TpttrTrttpTypeFam { kTpttrTrttpTS = 0, kTpttrTrttpTD, kTpttrTrttpTC, kTpttrTrttpTZ };

// 记一次准入通过（op × type 分类型；local = 该操作总数）。任何异常都不许影响行为。
inline void NoteTpttrTrttpLocal(int op, int type) {
  try {
    TpttrTrttpStats& stats = TpttrTrttpStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    unsigned long long* total = nullptr;
    unsigned long long* per_type = nullptr;
    if (op == kTpttrTrttpOpTrttp) {
      total = &stats.trttp_local;
      per_type = (type == kTpttrTrttpTS)   ? &stats.trttp_s_local
                 : (type == kTpttrTrttpTD) ? &stats.trttp_d_local
                 : (type == kTpttrTrttpTC) ? &stats.trttp_c_local
                                           : &stats.trttp_z_local;
    } else {
      total = &stats.tpttr_local;
      per_type = (type == kTpttrTrttpTS)   ? &stats.tpttr_s_local
                 : (type == kTpttrTrttpTD) ? &stats.tpttr_d_local
                 : (type == kTpttrTrttpTC) ? &stats.tpttr_c_local
                                           : &stats.tpttr_z_local;
    }
    ++*total;
    ++*per_type;
    RebuildTpttrTrttpSummaryLocked(&stats);
  } catch (...) {
  }
}

}  // namespace cublas
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_TPTTR_TRTTP_STATS_H_
