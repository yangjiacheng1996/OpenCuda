// OpenCuda · cuBLAS · **symm/hemm 对称/Hermitian 矩阵乘族**（(S|D|C|Z)symm{,_v2,_v2_64} 12 +
// (C|Z)hemm{,_v2,_v2_64} 6 —— 18 符号）准入拒绝的 per-reason 计数（纯观测 · SA-0128）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0128 给 symm/hemm 18 个 W 符号加强定义（阶段 3 批 4）：
//   * (S|D|C|Z)symm{,_v2,_v2_64}（12）+ (C|Z)hemm{,_v2,_v2_64}（6）
//     （full_surface W 行实核 18 个；cublasXt{S,D,C,Z}{symm,hemm} 6 个**排除** =
//     SA-0103 §3.4-a 范围尾政策 —— 多 GPU 编排超出单卡目标平台，不动）。
//   * **hemm 无实数型**（Hermitian 复数专属 —— cublas.h 实核只有 Chemm/Zhemm；
//     Shemm/Dhemm 不存在，别找）。
//   * 签名：(handle, side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc)；
//     **有 uplo**（任务书「symm 无 uplo」与 cublas_api.h 不符 —— 已报 PM）；
//     **无 trans/diag**（≠ trsm/gemm）；alpha/beta 是指针（v2；v1 base 传值）；
//     C 既读（βC）既写（输出）in/out。side=L：A m×m、B m×n、lda≥m；side=R：A n×n、
//     lda≥n；ldb/ldc≥m。
//   * 本地路径 = **新内核 symmhemm_kernel.cu**（一输出元素一线程 grid-stride；
//     元素间独立无竞态；固定序 → 跨运行逐位自洽）。
//   * 容差口径（沿 SA-0124~0126）：探针实测裕量（良态对角占优，~/sa0128/out/tol_*）
//     S ≤6.9e-8 / C ≤1.07e-7 / D ≤1.1e-16 / Z ≤2.9e-16 → 单测容差 fp32 族（S/C）
//     rtol=1e-5（≥93×）/ fp64 族（D/Z）rtol=1e-10（»1e5×）；**复数对照必须容差**
//     （SA-0118 坑#2）；跨运行自洽 = 本地固定序逐位一致。
//   * 语义（全部 SA-0128 探针钉死，~/sa0128/probe/ + out/）：
//     - **三角读取（核心）**：uplo 选被引用三角（L：i≥j；U：i≤j）；另一三角**镜像**
//       补齐 —— symm：A(j,i)（无共轭）；hemm：conj(A(j,i)) + **对角虚部忽略**
//       （tri mirror=100% / mirCz=100% + diagan=zeroed；sem/semstore 二次判别）。
//     - side=L：C = α·A·B + βC；side=R：C = α·B·A + βC（镜像读取天然 Hermitian →
//       side=R 无额外 A^H —— 数学不可观测，mirCz side=R 直接命中）。
//     - **alpha/beta**：α==0∧β==0（精确零）→ **C := 0**（写零且不读 C —— a0b0_cnan
//       C=NaN → 全零；a0b0_csent C=7 → 输出 0；⚠ 初版「不写 C」结论出自误解析探针
//       案例，单测证伪后修正）；β==0（精确，α≠0）→ **不读 C**（输出 = α·sum 有限 ——
//       a1b0_cnan）；否则朴素 IEEE（α/β=NaN → 全 NaN 自然传播）。**DEVICE 指针模式 →
//       转发**（hybrid 正常面，非 EP；ptrmode 探针官方 DEVICE 模式与 HOST **逐位一致**）。
//     - **lda/ldb/ldc**：side=L lda≥m / side=R lda≥n / ldb≥m / ldc≥m（违规 rc=7
//       XERBLA param 7/9/12）；padding 不读不写（pad 探针字节级）。
//     - **m/n=0 → 官方 rc=0 no-op；m/n<0 → rc=7**（param 3/4）→ 转发。
//     - **NULL handle → rc=1 不崩**；**NULL alpha/beta/C → rc=7**（同步拒）；
//       **NULL A/B → rc=0 + 异步 fault(700)**（LU/QR 坑#4 同款；不进共享套件）。
//     - **C==A / C==B 混叠 → 官方静默损坏**（alias 探针 relerr 0.12~0.55 rc=0）→
//       **混叠转发**（getri/trsm 先例 SA-0125 决策#3：忠实官方含其 bug；窄准入非 EP）。
//     - **v1 legacy**：char side 'l/L/r/R'、uplo 'l/L/u/U'（v1deg 探针非法 char →
//       XERBLA no-op C 不变）；alpha/beta **传值**；无 handle；void 返回；默认流。
//       **v1 不毒化**（v1 探针 poison_clean=1 ×6 —— 沿 trsm；异于 v1 hemv 先例）。
//     - **_v2_64 ≡ v2 逐位**（var264 探针 6/6 bitwise_same=1）。
//   与 SA-0097/0105/0111~0126 同款动机：「自研路径为什么没被走到」只能推断为
//   准入转发、无法定位是哪条判据拒的 → 每条判据一个计数器。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响**准入判定、转发行为与返回值；
//   * 每条判据一个计数器：拒绝即对应计数 +1，放行不计（准入通过单独计入 local；
//     s/d/c/z 四类型各一个 local 计数 —— 单测路由证明；hemm 只贡献 c/z）。
//
// ── 枚举的稳定性（对外契约，与 cublas_trsm_stats.h 同款）───────────────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 kShmRejectReasonCount 之前；
//   * 外部工具用 opencuda_cublas_symmhemm_reject_count(int) 按数值取计数，
//     用 opencuda_cublas_symmhemm_reject_summary() 拿「名字=数值」的一行摘要。
//
// ── 检查顺序（首个拒绝即计数，短路语义；= 枚举顺序）────────────────────────────
//
//   null_handle → null_pointer → side_invalid → uplo_invalid → shape_nonpositive →
//   leading_dim → dim_too_large → pointer_mode → stream → aliasing → driver_launch
//
//   ⚠ driver_launch 不是「准入拒绝」而是「本地路径执行失败」（入队/启动中途）：
//   启动失败可能已部分入队 → 绝不转发。列进同一套计数器只为归因完整。
//
// ── 官方行为锚点（2026-12-14 实测，~/sa0128/out/，一进程一 case）───────────────
//
//   * NULL handle（仅 v2）：rc=1 不崩（deg_S/hC_nullhandle —— 与 trsm/trsv 同）→ 转发。
//   * NULL alpha/beta：rc=7（XERBLA 同步拒，无 fault）→ 转发。
//   * NULL C：rc=7（同步拒 —— **≠ A/B 的异步 fault**；输出指针官方同步校验）→ 转发。
//   * NULL A/B：rc=0 + **异步 fault(700)**（deg_S_nullA/nullB sync=700）→ 转发
//     （忠实官方；不进共享套件 —— 污染上下文）。
//   * m/n=0：rc=0 no-op（deg m0/n0）；m/n<0：rc=7（param 3/4）→ 转发。
//   * side 非法（7）：rc=7 XERBLA「param 1」；uplo 非法（FULL=2/7）：rc=7「param 2」
//     → 全转发。
//   * lda 不足：side=L lda<m / side=R lda<n → rc=7「param 7」；ldb<m → rc=7「param 9」；
//     ldc<m → rc=7「param 12」；side=R lda≥n **合法**（deg ldaRok rc=0）→ 转发。
//   * 混叠 C==B / C==A：rc=0 + 静默损坏（alias relerr 0.12~0.55）→ 混叠转发。
//   * v1 legacy：('l','l')/('L','L')/('r','u') 正确（v1 探针 vs CPU 参考全 PASS）；
//     **v1 不毒化**（v1_* poison_clean=1 ×6）；非法 char → XERBLA no-op 不崩
//     （v1deg b_changed=0）。
//   * _v2_64 与 v2 **逐位一致**（var264 bitwise_same=1 ×6）。
//   * 无当前上下文（启动器 kGemmNoContext）→ 转发放行、**不计原因**（沿 SA-0117~0126
//     先例：环境状态不是准入拒绝）。

#ifndef OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_SYMMHEMM_STATS_H_
#define OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_SYMMHEMM_STATS_H_

#include <mutex>
#include <string>

namespace opencuda {
namespace cublas {

// 哨兵：「还没记下任何原因」（准入通过或外部传错）。
constexpr int kShmRejectNone = -1;

// 准入拒绝原因（顺序 = 检查顺序；只追加不改动 —— 见文件头）。
enum ShmRejectReason {
  kShmRejectNullHandle = 0,     // v2 handle == nullptr（官方 rc=1 不崩）
  kShmRejectNullPointer,        // alpha / beta / A / B / C 任一 nullptr（官方：alpha/beta/C
                                // NULL rc=7 同步拒；A/B NULL rc=0 + 异步 fault 700 —— 转发忠实）
  kShmRejectSideInvalid,        // side ∉ {L, R}（官方 rc=7 XERBLA「param 1」）
  kShmRejectUploInvalid,        // uplo ∉ {L, U}（含 FULL=2/非法 —— 官方 rc=7「param 2」）
  kShmRejectShapeNonPositive,   // m <= 0 或 n <= 0（m/n=0 官方 rc=0 no-op；<0 rc=7 param 3/4）
  kShmRejectLeadingDim,         // lda < (side=L?m:n) 或 ldb < m 或 ldc < m（官方 rc=7 param 7/9/12）
  kShmRejectDimTooLarge,        // 维度 / A·B·C 跨度 > INT32_MAX（内核 int 形参 UB 防线）
  kShmRejectPointerMode,        // pointer mode != HOST（DEVICE → 转发；hybrid 正常面，
                                // 非 EP —— ptrmode 探针官方 DEVICE 与 HOST 逐位一致）
  kShmRejectStream,             // 公开 getter 读不到 stream
  kShmRejectAliasing,           // C==A / C==B 混叠 → 转发；官方混叠静默损坏
                                // （alias 探针 relerr 0.12~0.55；getri/trsm 先例）
  kShmRejectDriverLaunch,       // 内核启动失败（可能已部分入队 → 绝不转发）

  // 哨兵 = 原因总数（新原因加在这一行**之前**，数值只追加不改动）。
  kShmRejectReasonCount,
};

// 原因名（与枚举同序；索引 = 枚举值）。越界返回 "unknown"。
inline const char* ShmRejectReasonName(int reason) {
  static const char* const kNames[] = {
      "null_handle",
      "null_pointer",
      "side_invalid",
      "uplo_invalid",
      "shape_nonpositive",
      "leading_dim",
      "dim_too_large",
      "pointer_mode",
      "stream",
      "aliasing",
      "driver_launch",
  };
  if (reason < 0 || reason >= kShmRejectReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

// ── 共享计数体（形态与 cublas_trsm_stats.h 同款）────────────────────────────────

struct ShmStats {
  std::mutex mutex;
  unsigned long long reject[kShmRejectReasonCount] = {};
  unsigned long long local = 0;   // 准入通过、进入本地路径的总次数
  unsigned long long s_local = 0; // 其中 S 类型（fp32；仅 symm）
  unsigned long long d_local = 0; // 其中 D 类型（fp64；仅 symm）
  unsigned long long c_local = 0; // 其中 C 类型（cuComplex；symm + hemm）
  unsigned long long z_local = 0; // 其中 Z 类型（cuDoubleComplex；symm + hemm）
  std::string summary;            // 「name=count;...;local=N」一行摘要（缓存）
};

inline ShmStats& ShmStatsRef() {
  static ShmStats* stats = new ShmStats();
  return *stats;
}

// 重建摘要（调用方必须持锁）。
inline void RebuildShmSummaryLocked(ShmStats* stats) {
  std::string out;
  for (int reason = 0; reason < kShmRejectReasonCount; ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += ShmRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[reason]);
  }
  out += ";local=";
  out += std::to_string(stats->local);
  stats->summary = std::move(out);
}

// 记一次准入拒绝（reason 越界则丢弃 —— 防御，正常路径不会越界）。
inline void NoteShmReject(int reason) {
  if (reason < 0 || reason >= kShmRejectReasonCount) {
    return;
  }
  try {
    ShmStats& stats = ShmStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[reason];
    RebuildShmSummaryLocked(&stats);
  } catch (...) {
  }
}

// 类型标识（local 计数分类型；hemm 只贡献 c/z）。
enum ShmTypeFam { kShmTS = 0, kShmTD, kShmTC, kShmTZ };

// 记一次准入通过（type 分类型；local = 总数）。任何异常都不许影响行为。
inline void NoteShmLocal(int type) {
  try {
    ShmStats& stats = ShmStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local;
    switch (type) {
      case kShmTS: ++stats.s_local; break;
      case kShmTD: ++stats.d_local; break;
      case kShmTC: ++stats.c_local; break;
      case kShmTZ: ++stats.z_local; break;
      default: break;
    }
    RebuildShmSummaryLocked(&stats);
  } catch (...) {
  }
}

}  // namespace cublas
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_SYMMHEMM_STATS_H_
