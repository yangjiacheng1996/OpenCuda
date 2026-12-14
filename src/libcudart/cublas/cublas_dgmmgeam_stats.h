// OpenCuda · cuBLAS · **dgmm/geam 族**（(S|D|C|Z)dgmm{,_64} + (S|D|C|Z)geam{,_64}
// —— 16 符号）准入拒绝的 per-reason 计数（纯观测 · SA-0131）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0131 给 dgmm/geam 16 个 W 符号加强定义（阶段 3 批 7）：
//   * (S|D|C|Z)dgmm{,_64}（8）+ (S|D|C|Z)geam{,_64}（8）= 16
//     （full_surface W 行实核 16 个；**零 Xt 零 Batched 零 v1**：cublas.h 无
//     dgmm/geam legacy 声明、nm 官方实核无 v1 符号 —— 与 trmm 族不同！）。
//   * 签名（cublas_api.h L5078-5183 / L5306-5394 实核）：
//     dgmm：(handle, mode, m, n, A, lda, x, incx, C, ldc) —— **无 alpha**！
//       mode ∈ {SIDE_LEFT, SIDE_RIGHT}（语义 = 探针钉死，见 family 文件头）；
//       A m×n 列主序（lda≥m）、C m×n（ldc≥m）、x 向量设备缓冲（incx 步长）。
//     geam：(handle, transa, transb, m, n, alpha, A, lda, beta, B, ldb, C, ldc)
//       —— C := α·op(A) + β·op(B)；transa/transb ∈ {N, T, C}；
//       trans=N：A/B 存储 m×n（ld≥m）；trans=T/C：存储 n×m（ld≥n）；C m×n（ldc≥m）。
//     _64 变体：m/n/lda/ldb/ldc/incx = int64_t（其余同 base）。
//   * 本地路径 = **新内核 dgmmgeam_kernel.cu**（8 入口：dgmm_{f32,f64,c32,z64} +
//     geam_{f32,f64,c32,z64}；逐元素一线程 grid-stride —— 两操作都是逐元素族，
//     无矩阵乘累加）。
//   * 语义（全部 SA-0131 探针钉死，~/sa0131/probe/ + out/）：
//     - dgmm mode 语义（dsem 探针）；incx 语义（dinc/dincx0/dnegincx 探针）；
//     - geam α/β 状态机（gAB 探针 12 variant × 4T —— **α0∧β0 语义独立钉死**）；
//     - geam trans=C 共轭（gsem 探针双解释对照 —— 逐族独立，勿外推 trmm/syrk）；
//     - 原地/混叠（dalias/galias 探针 —— 官方行为实证 → 准入策略）；
//     - 失败模式（dnull/gnull/dbad/gbad 探针逐参数逐类型 —— dtype 分叉官方真实行为）；
//     - pointer mode（dptr/gptr 探针 —— dgmm 无 alpha/beta 应无关；geam DEVICE →
//       转发 = hybrid 正常面，非 EP）。
//   与 SA-0097/0105/0111~0130 同款动机：「自研路径为什么没被走到」只能推断为
//   准入转发、无法定位是哪条判据拒的 → 每条判据一个计数器。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响**准入判定、转发行为与返回值；
//   * 每条判据一个计数器：拒绝即对应计数 +1，放行不计（准入通过单独计入 local；
//     s/d/c/z 四类型各一个 local 计数 + dgmm/geam 两操作各一个 local 计数 ——
//     单测路由证明）。
//
// ── 枚举的稳定性（对外契约，与 cublas_trmm_stats.h 同款）───────────────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 kDgmmGeamRejectReasonCount 之前；
//   * 外部工具用 opencuda_cublas_dgmmgeam_reject_count(int) 按数值取计数，
//     用 opencuda_cublas_dgmmgeam_reject_summary() 拿「名字=数值」的一行摘要。
//
// ── 检查顺序（首个拒绝即计数，短路语义；= 枚举顺序）────────────────────────────
//
//   null_handle → null_pointer → mode_invalid → trans_invalid → incx_invalid →
//   shape_nonpositive → leading_dim → dim_too_large → pointer_mode → stream →
//   aliasing → driver_launch
//
//   ⚠ mode_invalid 只对 dgmm 生效（geam 无 mode）；trans_invalid 只对 geam 生效
//   （dgmm 无 trans）；incx_invalid 只对 dgmm 生效（geam 无 x/incx）—— 共用枚举，
//   各操作只走自己有的判据。
//   ⚠ driver_launch 不是「准入拒绝」而是「本地路径执行失败」（入队/启动中途）：
//   启动失败可能已部分入队 → 绝不转发。列进同一套计数器只为归因完整。

#ifndef OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_DGMMGEAM_STATS_H_
#define OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_DGMMGEAM_STATS_H_

#include <mutex>
#include <string>

namespace opencuda {
namespace cublas {

// 哨兵：「还没记下任何原因」（准入通过或外部传错）。
constexpr int kDgmmGeamRejectNone = -1;

// 准入拒绝原因（顺序 = 检查顺序；只追加不改动 —— 见文件头）。
enum DgmmGeamRejectReason {
  kDgmmGeamRejectNullHandle = 0,  // handle == nullptr（官方 rc 形态 deg 探针钉死）
  kDgmmGeamRejectNullPointer,     // dgmm：A/x/C；geam：alpha/beta/A/B/C 任一 nullptr
                                  //（官方 rc 形态 dnull/gnull 探针逐参数逐类型钉死
                                  // —— 转发忠实官方）
  kDgmmGeamRejectModeInvalid,     // dgmm mode ∉ {SIDE_LEFT, SIDE_RIGHT}（官方 rc=7
                                  // XERBLA —— dbad 探针 param 编号钉死）
  kDgmmGeamRejectTransInvalid,    // geam transa/transb ∉ {N, T, C}（官方 rc=7 ——
                                  // gbad 探针钉死；C=共轭与否 = gsem 探针钉死）
  kDgmmGeamRejectIncxInvalid,     // dgmm incx 超出本地支持域（官方行为 dincx0/dnegincx
                                  // 探针钉死 → 支持域界定；超域转发忠实）
  kDgmmGeamRejectShapeNonPositive,  // m <= 0 或 n <= 0（m/n=0 官方 rc=0 no-op；
                                    // <0 官方 rc=7 —— dbad/gbad 探针）
  kDgmmGeamRejectLeadingDim,      // dgmm：lda<m 或 ldc<m；geam：lda/ldb < (trans=N?m:n)
                                  // 或 ldc<m（官方 rc=7 —— dbad/gbad 探针 param 钉死）
  kDgmmGeamRejectDimTooLarge,     // 维度 / A·B·C·x 跨度 > INT32_MAX（内核 int 形参
                                  // UB 防线；_64 超位转发）
  kDgmmGeamRejectPointerMode,     // geam pointer mode != HOST（DEVICE → 转发；hybrid
                                  // 正常面，非 EP —— gptr 探针官方 DEVICE 模式正确
                                  // 计算）。dgmm 无 alpha/beta → **不检查**（dptr
                                  // 探针实证官方 dgmm 与 pointer mode 无关）
  kDgmmGeamRejectStream,          // 公开 getter 读不到 stream
  kDgmmGeamRejectAliasing,        // 混叠转发：dgmm C==A（官方 S/D 写 padding + C/Z
                                  // 堆损坏崩溃 —— dalias 探针）/ C==x（官方正确但本
                                  // 内核竞态 —— daliascx）；geam C==A/B ∧ trans≠N
                                  //（官方 rc=7 静默拒 —— galias 探针）。geam C==A/B
                                  // ∧ N/N 不在此列（官方正确 + 本内核同元素安全 → 本地）
  kDgmmGeamRejectDriverLaunch,    // 内核启动失败（可能已部分入队 → 绝不转发）

  // 哨兵 = 原因总数（新原因加在这一行**之前**，数值只追加不改动）。
  kDgmmGeamRejectReasonCount,
};

// 原因名（与枚举同序；索引 = 枚举值）。越界返回 "unknown"。
inline const char* DgmmGeamRejectReasonName(int reason) {
  static const char* const kNames[] = {
      "null_handle",
      "null_pointer",
      "mode_invalid",
      "trans_invalid",
      "incx_invalid",
      "shape_nonpositive",
      "leading_dim",
      "dim_too_large",
      "pointer_mode",
      "stream",
      "aliasing",
      "driver_launch",
  };
  if (reason < 0 || reason >= kDgmmGeamRejectReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

// ── 共享计数体（形态与 cublas_trmm_stats.h 同款 + 分操作计数）───────────────────

struct DgmmGeamStats {
  std::mutex mutex;
  unsigned long long reject[kDgmmGeamRejectReasonCount] = {};
  unsigned long long local = 0;       // 准入通过、进入本地路径的总次数
  unsigned long long s_local = 0;     // 其中 S 类型（fp32）
  unsigned long long d_local = 0;     // 其中 D 类型（fp64）
  unsigned long long c_local = 0;     // 其中 C 类型（cuComplex）
  unsigned long long z_local = 0;     // 其中 Z 类型（cuDoubleComplex）
  unsigned long long dgmm_local = 0;  // 其中 dgmm 操作（分操作计数 —— 任务书要求）
  unsigned long long geam_local = 0;  // 其中 geam 操作
  std::string summary;  // 「name=count;...;local=N;dgmm_local=..;geam_local=..」缓存
};

inline DgmmGeamStats& DgmmGeamStatsRef() {
  static DgmmGeamStats* stats = new DgmmGeamStats();
  return *stats;
}

// 重建摘要（调用方必须持锁）。
inline void RebuildDgmmGeamSummaryLocked(DgmmGeamStats* stats) {
  std::string out;
  for (int reason = 0; reason < kDgmmGeamRejectReasonCount; ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += DgmmGeamRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[reason]);
  }
  out += ";local=";
  out += std::to_string(stats->local);
  out += ";dgmm_local=";
  out += std::to_string(stats->dgmm_local);
  out += ";geam_local=";
  out += std::to_string(stats->geam_local);
  stats->summary = std::move(out);
}

// 记一次准入拒绝（reason 越界则丢弃 —— 防御，正常路径不会越界）。
inline void NoteDgmmGeamReject(int reason) {
  if (reason < 0 || reason >= kDgmmGeamRejectReasonCount) {
    return;
  }
  try {
    DgmmGeamStats& stats = DgmmGeamStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[reason];
    RebuildDgmmGeamSummaryLocked(&stats);
  } catch (...) {
  }
}

// 操作标识（local 计数分操作）。
enum DgmmGeamOp { kDgmmGeamOpDgmm = 0, kDgmmGeamOpGeam };

// 类型标识（local 计数分类型）。
enum DgmmGeamTypeFam { kDgmmGeamTS = 0, kDgmmGeamTD, kDgmmGeamTC, kDgmmGeamTZ };

// 记一次准入通过（op + type 双维度分类型；local = 总数）。任何异常都不许影响行为。
inline void NoteDgmmGeamLocal(int op, int type) {
  try {
    DgmmGeamStats& stats = DgmmGeamStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local;
    if (op == kDgmmGeamOpDgmm) {
      ++stats.dgmm_local;
    } else {
      ++stats.geam_local;
    }
    switch (type) {
      case kDgmmGeamTS: ++stats.s_local; break;
      case kDgmmGeamTD: ++stats.d_local; break;
      case kDgmmGeamTC: ++stats.c_local; break;
      case kDgmmGeamTZ: ++stats.z_local; break;
      default: break;
    }
    RebuildDgmmGeamSummaryLocked(&stats);
  } catch (...) {
  }
}

}  // namespace cublas
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_DGMMGEAM_STATS_H_
