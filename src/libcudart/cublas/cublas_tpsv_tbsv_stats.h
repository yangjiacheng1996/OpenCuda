// OpenCuda · cuBLAS · **tpsv packed + tbsv band 三角求解族**
// （{S,D,C,Z}tpsv{,_v2,_v2_64} + {S,D,C,Z}tbsv{,_v2,_v2_64} —— 24 符号）
// 准入拒绝的 per-reason 计数（纯观测 · SA-0134）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0134 给 tpsv/tbsv 三角求解 24 个 W 符号加强定义（阶段 3 批 10）：
//   * {S,D,C,Z}tpsv{,_v2,_v2_64} 12 + {S,D,C,Z}tbsv{,_v2,_v2_64} 12。
//   * **无 alpha/beta**（tpsv：uplo, trans, diag, n, AP, x, incx；tbsv 多 k, lda）；
//     x 既读（右端 b）既写（解）—— in/out。**无标量 → pointer mode 面不存在**
//     （ptrmode_S 探针：DEVICE 与 HOST 逐位一致；dgmm 先例的同款判定）。
//   * 本地路径 = **新内核 tpsv_tbsv_kernel.cu**（单线程顺序前代/回代；packed/band
//     槽访问器 —— 第 5 扩展点复核结论：trsv_kernel 完整矩阵寻址不可表达，独立内核；
//     in-place 天然安全 → 无 scratch；固定序 → 跨运行逐位自洽）。
//   * 容差口径（trsv 系 = BLAS-2 惯例，沿 SA-0118 gemv / SA-0120 matvecstd /
//     SA-0124 trsv）：htol_* 探针实测裕量（良态对角占优，固定种子）S/C max~1.4e-7 /
//     D/Z max~2.3e-16 → 单测容差 fp32 族（S/C）rtol=1e-5（≥70×）/ fp64 族（D/Z）
//     rtol=1e-10（»1000×）；复数对照必须容差（SA-0118 坑#2）；跨运行自洽 = 本地
//     固定序逐位一致。
//   * 语义（全部 SA-0134 探针钉死，~/sa0134/out/anchor_* + sem_* + micro_kn5）：
//     - tpsv packed：L = 列主序下三角（列 j = rows j..n-1）；U = 列主序上三角
//       （列 j = rows 0..j）。锚定 L_V1/U_V1 err~1e-8/1e-17（trsv 独立锚）。
//     - tbsv band：L = row i-j（对角 row 0）；U = row k-(j-i)（对角 row k）。
//       锚定 err=0；micro_kn5 n=2..6 × lda 富余 × k=6>n 全对。
//     - op(A) 语义 = trsv 同款：trans N/T/C；C = 共轭转置 A^H（复数双解释对照
//       e_conj~1e-7 vs e_noconj~0.1-0.7）；前代 ⟺ (L∧N) ∨ (U∧¬N)。
//     - **奇异/零对角 → rc=0（不报错）+ x 含 inf/nan**（无 info 出参；sing_* 探针）。
//       准入**不**拒奇异（奇异是合法输入）。
//     - **incx**：=1 正确；=0 → rc=7（XERBLA p7）；≥2 官方真 stride / 负值官方
//       自有效果（不崩）—— 本地只支持 incx==1（余转发；官方自己面对）。
//     - **k**：=0 合法（纯对角）；k<0 → rc=7（p5）；lda < k+1 → rc=7（p7，含 k
//       过大）；k > n-1 合法（带被矩阵尺寸截断）。
//     - **混叠**：x 与 AP/A 地址区间重叠 —— 官方不校验（rc=0 + 垃圾输出，alias
//       探针）→ 本地拒绝转发（overlap；精确保持官方行为）。
//     - **v1 legacy**：char 语义 vs CPU 参照全 PASS（v1_* 探针）；**v1 不毒化**
//       （v1_poison：v1 后 create+v2 全正确 —— 与 trsv 同，异于 v1 hemv 先例）。
//     - _v2_64 与 v2 **逐位一致**（v264_* 探针 bitwise_same=1）→ 只是 int64 包装。
//     - XERBLA param（不含 handle；tpsv p1-p7 = uplo/trans/diag/n/AP/x/incx；
//       tbsv p1-p9 多 k(p5)/lda(p7)）—— 转发后官方自己打印。
//   与 SA-0097/0105/0111~0133 同款动机：「自研路径为什么没被走到」只能推断为
//   准入转发、无法定位是哪条判据拒的 → 每条判据一个计数器。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响**准入判定、转发行为与返回值；
//   * 每条判据一个计数器：拒绝即对应计数 +1，放行不计（准入通过单独计入 local；
//     s/d/c/z 四类型 × tpsv/tbsv 两操作各一个 local 计数 —— 单测路由证明）。
//
// ── 钩子命名（本批申报的惯例）──────────────────────────────────────────────────
//
//   **两操作各自一套**：opencuda_cublas_tpsv_{local,s,d,c,z}_local_count /
//   reject_count(int) / reject_summary / admit_reset_stats 与
//   opencuda_cublas_tbsv_* 同款（carriers hook_patterns ["opencuda_cublas_*"]
//   已覆盖，不改 carriers.toml）。两套钩子共享本 stats 结构（reset 一次清两套）。
//
// ── 枚举的稳定性（对外契约，与 cublas_trsv_stats.h 同款）───────────────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 kTpsvTbsvRejectReasonCount 之前；
//   * 外部工具用 opencuda_cublas_{tpsv,tbsv}_reject_count(int) 按数值取计数，
//     用 opencuda_cublas_{tpsv,tbsv}_reject_summary() 拿「名字=数值」的一行摘要。
//
// ── 检查顺序（首个拒绝即计数，短路语义；= 枚举顺序）────────────────────────────
//
//   null_handle → null_pointer → uplo_invalid → trans_invalid → diag_invalid →
//   shape_nonpositive → k_negative(tbsv) → leading_dim(tbsv) → inc_not_one →
//   dim_too_large → overlap → stream → driver_launch
//
//   ⚠ dim_too_large 在 overlap **之前**：跨度/维度先钳到 INT32_MAX 以内，overlap
//   的字节数计算（n·esz / 跨度·esz）才不会溢出。
//
//   ⚠ driver_launch 不是「准入拒绝」而是「本地路径执行失败」（入队/启动中途）：
//   启动失败可能已部分入队 → 绝不转发。列进同一套计数器只为归因完整。

#ifndef OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_TPSV_TBSV_STATS_H_
#define OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_TPSV_TBSV_STATS_H_

#include <mutex>
#include <string>

namespace opencuda {
namespace cublas {

// 哨兵：「还没记下任何原因」（准入通过或外部传错）。
constexpr int kTpsvTbsvRejectNone = -1;

// 准入拒绝原因（顺序 = 检查顺序；只追加不改动 —— 见文件头）。
// tpsv 与 tbsv 共享一套枚举（tpsv 不产生 k_negative / leading_dim）。
enum TpsvTbsvRejectReason {
  kTpsvTbsvRejectNullHandle = 0,  // v2 handle == nullptr（官方 rc=1 不崩）
  kTpsvTbsvRejectNullPointer,     // AP/A 或 x 任一 nullptr（官方 rc=0 no-op）
  kTpsvTbsvRejectUploInvalid,     // uplo ∉ {L, U}（含 FULL=2/非法 —— 官方 rc=7 XERBLA p1）
  kTpsvTbsvRejectTransInvalid,    // trans ∉ {N, T, C}（官方 rc=7 p2）。**C 合法**
                                  // （共轭转置，本地支持 —— 与 trsv 同）
  kTpsvTbsvRejectDiagInvalid,     // diag ∉ {NON_UNIT, UNIT}（官方 rc=7 p3；cuBLAS 无 'D'）
  kTpsvTbsvRejectShapeNonPositive,  // n <= 0（n=0 官方 rc=0 no-op；n<0 官方 rc=7 p4）
  kTpsvTbsvRejectKNegative,       // tbsv k < 0（官方 rc=7 p5）。k=0 合法不拒
  kTpsvTbsvRejectLeadingDim,      // tbsv lda < k+1（官方 rc=7 p7，含 k 过大触发）
  kTpsvTbsvRejectIncNotOne,       // incx != 1（官方 =0 rc=7 p7；≥2 真 stride / 负值
                                  // 官方自有效果 —— 本地只收 1，余转发）
  kTpsvTbsvRejectDimTooLarge,     // 维度 / 跨度 > INT32_MAX（内核 int 索引 UB 防线；
                                  // 先于 overlap —— 跨度钳位后字节数计算不溢出）
  kTpsvTbsvRejectOverlap,         // x 与 AP/A 地址区间重叠（官方不校验输出垃圾 ——
                                  // 转发精确保持官方行为；本批特有判据）
  kTpsvTbsvRejectStream,          // v2 公开 getter 读不到 stream
  kTpsvTbsvRejectDriverLaunch,    // 内核启动失败（可能已部分入队 → 绝不转发）

  // 哨兵 = 原因总数（新原因加在这一行**之前**，数值只追加不改动）。
  kTpsvTbsvRejectReasonCount,
};

// 原因名（与枚举同序；索引 = 枚举值）。越界返回 "unknown"。
inline const char* TpsvTbsvRejectReasonName(int reason) {
  static const char* const kNames[] = {
      "null_handle",
      "null_pointer",
      "uplo_invalid",
      "trans_invalid",
      "diag_invalid",
      "shape_nonpositive",
      "k_negative",
      "leading_dim",
      "inc_not_one",
      "dim_too_large",
      "overlap",
      "stream",
      "driver_launch",
  };
  if (reason < 0 || reason >= kTpsvTbsvRejectReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

// ── 共享计数体（形态与 cublas_trsv_stats.h 同款；两操作 × 四类型 local 分开）───

struct TpsvTbsvStats {
  std::mutex mutex;
  unsigned long long reject[kTpsvTbsvRejectReasonCount] = {};
  unsigned long long tpsv_local = 0;   // tpsv 准入通过、进入本地路径的总次数
  unsigned long long tpsv_s_local = 0;
  unsigned long long tpsv_d_local = 0;
  unsigned long long tpsv_c_local = 0;
  unsigned long long tpsv_z_local = 0;
  unsigned long long tbsv_local = 0;   // tbsv 同上
  unsigned long long tbsv_s_local = 0;
  unsigned long long tbsv_d_local = 0;
  unsigned long long tbsv_c_local = 0;
  unsigned long long tbsv_z_local = 0;
  std::string summary;  // 「name=count;...;tpsv_local=N;tbsv_local=M」一行摘要（缓存）
};

inline TpsvTbsvStats& TpsvTbsvStatsRef() {
  static TpsvTbsvStats* stats = new TpsvTbsvStats();
  return *stats;
}

// 重建摘要（调用方必须持锁）。
inline void RebuildTpsvTbsvSummaryLocked(TpsvTbsvStats* stats) {
  std::string out;
  for (int reason = 0; reason < kTpsvTbsvRejectReasonCount; ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += TpsvTbsvRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[reason]);
  }
  out += ";tpsv_local=";
  out += std::to_string(stats->tpsv_local);
  out += ";tbsv_local=";
  out += std::to_string(stats->tbsv_local);
  stats->summary = std::move(out);
}

// 记一次准入拒绝（reason 越界则丢弃 —— 防御，正常路径不会越界）。
inline void NoteTpsvTbsvReject(int reason) {
  if (reason < 0 || reason >= kTpsvTbsvRejectReasonCount) {
    return;
  }
  try {
    TpsvTbsvStats& stats = TpsvTbsvStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[reason];
    RebuildTpsvTbsvSummaryLocked(&stats);
  } catch (...) {
  }
}

// 操作标识（local 计数分操作）。
enum TpsvTbsvOp { kTpsvTbsvOpTpsv = 0, kTpsvTbsvOpTbsv };

// 类型标识（local 计数分类型）。
enum TpsvTbsvTypeFam { kTpsvTbsvTS = 0, kTpsvTbsvTD, kTpsvTbsvTC, kTpsvTbsvTZ };

// 记一次准入通过（op × type 分类型；local = 该操作总数）。任何异常都不许影响行为。
inline void NoteTpsvTbsvLocal(int op, int type) {
  try {
    TpsvTbsvStats& stats = TpsvTbsvStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    if (op == kTpsvTbsvOpTbsv) {
      ++stats.tbsv_local;
      switch (type) {
        case kTpsvTbsvTS: ++stats.tbsv_s_local; break;
        case kTpsvTbsvTD: ++stats.tbsv_d_local; break;
        case kTpsvTbsvTC: ++stats.tbsv_c_local; break;
        case kTpsvTbsvTZ: ++stats.tbsv_z_local; break;
        default: break;
      }
    } else {
      ++stats.tpsv_local;
      switch (type) {
        case kTpsvTbsvTS: ++stats.tpsv_s_local; break;
        case kTpsvTbsvTD: ++stats.tpsv_d_local; break;
        case kTpsvTbsvTC: ++stats.tpsv_c_local; break;
        case kTpsvTbsvTZ: ++stats.tpsv_z_local; break;
        default: break;
      }
    }
    RebuildTpsvTbsvSummaryLocked(&stats);
  } catch (...) {
  }
}

}  // namespace cublas
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_TPSV_TBSV_STATS_H_
