// OpenCuda · cuBLAS · **batched solvers 族**（geqrf/gels/matinv Batched —— 12 符号 = 10 T + 2 EP）
// 准入拒绝的 per-reason 计数（纯观测 · SA-0133）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0133 给 batched solvers 12 个 W 符号做 W→T（阶段 3 批 9）：
//   * (S|D|C|Z){gels,geqrf,matinv}Batched（full_surface W 行实核 12 个）。
//   * **分类（逐符号如实）**：matinv ×4 = T；gels ×4 = T；geqrf S/D ×2 = T；
//     **geqrf C/Z ×2 = EP（转发 + 证据注记）** —— 复数 Householder 约定未完全钉死
//     （官方 step0 = kRealSignBeta 逐位匹配但 step≥1 与两种候选约定分歧 + 跳步 tau
//     行为 2×2/3×3 不一致；~/sa0133/out/ micro3 cplx_22/cplx_33_dd）。EP 符号无强定义
//     → 弱桩保留 → 本头不为它们计数（计数仅覆盖本地路径的 10 个符号）。
//   * **batched 数组面**：Aarray/TauArray/Carray/AinvArray/devInfo/info 全设备指针/数组
//     （info 例外：geqrf/gels 的 info = **host 标量**；matinv 的 info = **设备数组** ——
//     逐操作不一致是 batched LAPACK 族的已知病灶（SA-0125 锚点），本批逐操作探针钉死）。
//   * 本地路径 = **新内核 bs_batched_kernel.cu**（10 入口；一矩阵一线程 grid-stride；
//     矩阵内串行递推 —— SA-0124 坑#6）。geqrf/gels = Householder QR（LAPACK 约定：
//     beta=-sign(alpha)·r，sign(0)=+1；xnorm2==0 → 跳过 tau=0 列不动）；
//     matinv = 部分主元 LU（第一最大 |a|）+ Method-B 逐列求逆（≟ getri∘getrf 值级
//     判别：数学相等 maxdiff 1.1e-16，非逐位）。
//   * 容差口径（探针标定，逐操作）：geqrf fp32 ≤2.4e-7 / fp64 ≤4.4e-16；gels（解）
//     fp32 ≤1.4e-7 / fp64 ≤8.3e-17；matinv fp32 ≤7.0e-8 / fp64 ≤1.2e-16 →
//     单测 rtol=1e-5（fp32，≥41×）/ 1e-10（fp64，»1e5×）。不追求 bitwise（§7.3）。
//   与 SA-0097/0105/0111~0132 同款动机：「自研路径为什么没被走到」只能推断为准入转发、
//   无法定位是哪条判据拒的 → 每条判据一个计数器。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响**准入判定、转发行为与返回值；
//   * 每条判据一个计数器：拒绝即对应计数 +1，放行不计（准入通过单独计入 local；
//     s/d/c/z 四类型各一个 local 计数 + geqrf/gels/matinv 三操作各一个 local 计数
//     —— 单测路由证明；EP 的 geqrf C/Z 永不计入）。
//
// ── 枚举的稳定性（对外契约，与 cublas_luqr_stats.h 同款）───────────────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 kBsRejectReasonCount 之前；
//   * 外部工具用 opencuda_cublas_bs_reject_count(int) 按数值取计数，
//     用 opencuda_cublas_bs_reject_summary() 拿「名字=数值」的一行摘要。
//
// ── 检查顺序（首个拒绝即计数，短路语义；= 枚举顺序）────────────────────────────
//
//   null_handle → shape_nonpositive → leading_dim → batch_nonpositive → null_pointer →
//   trans_unsupported → shape_unsupported → stream → device_array → aliasing → driver_launch
//
//   ⚠ driver_launch 不是「准入拒绝」而是「本地路径执行失败」（入队/启动中途）：
//   启动失败可能已部分入队 → 绝不转发。列进同一套计数器只为归因完整。
//   ⚠ device_array 含「无当前上下文 / 流捕获中 / DtoH 失败 / 条目空指针」（读回校验失败）
//   —— 沿 gemm_batched ReadDevicePtrArray 先例。aliasing：gels A==C / matinv A==Ainv
//   （文档 UB → 转发，窄准入非 EP）。
//
// ── 官方行为锚点（2026-12-15 实测，~/sa0133/out/，一进程一 case）───────────────
//
//   * NULL handle：rc=1（NOT_INITIALIZED）不崩（deg_*_nullHandle）→ 转发。
//   * m/n/nrhs < 0：rc=7（deg_*_mNeg/nNeg/nrhsNeg；gels XERBLA param 编号按官方内部
//     顺序 m=1,nrhs=2,n=3,… 与头文件参数序不同 —— 转发后官方写，我不复刻）→ 转发。
//   * m=0/n=0（geqrf）：rc=0 no-op（geqrf_m0/n0）→ 转发。
//   * lda<max(1,m)（geqrf/gels）/ lda<n 或 lda_inv<n（matinv）：rc=7
//     （deg_*_ldaSmall/ldcSmall；matinv XERBLA「parameter number -3/-5」= lda/lda_inv
//     不含 handle）→ 转发。
//   * batchSize=0：三操作均 rc=0 no-op（deg_*_batch0）；batchSize<0：rc=7 → 转发。
//   * NULL Aarray：geqrf/matinv rc=0 no-op（deg_*_nullA）；**gels rc=14 INTERNAL_ERROR**
//     （deg_gels_nullA —— 逐操作不一致！）；NULL 条目：geqrf/matinv rc=0（deg_*_nullEntry）；
//     **gels rc=14**（deg_gels_nullEntry）→ 全转发。
//   * NULL info：geqrf/gels rc=7（host 标量校验；deg_*_nullInfo —— **与 getrs 的 rc=0
//     不同**）；matinv rc=0 no-op（设备数组 NULL → 不算，deg_minv_nullInfo）→ 转发。
//   * gels trans≠N / m<n：rc=15 NOT_SUPPORTED（gels_transT/transC/trans7/mlt_n；
//     devInfo 不被写）→ 转发。
//   * gels nrhs=0：**官方段错误**（gels_nrhs0 exit=139，隔离探针）→ 转发（忠实崩溃）。
//   * matinv n>32：rc=7（minv_n33；文档「doesn't work if n>32」）→ 转发。
//   * gels devInfoArray=NULL：rc=0 正常解（ishape_gels_nulldev；文档「optional」）→ 本地。
//   * gels devInfoArray=host 指针：rc=14 + C 被清零（ishape_gels_devinf_host）→ 调用方
//     违文档，转发。
//   * matinv info=host 指针：rc=0 但**不算**（Ainv 全 0；ishape_matinv_host）→ 调用方
//     违文档（info=设备数组），转发。
//   * geqrf info=device 指针：**官方段错误**（ishape_geqrf_dev exit=139；SA-0125 getrs
//     同款病灶）→ 调用方违文档，转发。
//   * 奇异：matinv info=k（getrf 风格 1-based；minv_sing row2=row1 → info=3）+ Ainv
//     **有限值**（≠ getri 的 inf/nan；文档未指定面 → 奇异只比 rc+info）；gels zero_col
//     devInfo=2 + C=inf/nan（朴素除零）；gels sing_dup（近奇异 fp 非精确零）devInfo=0
//     + C 巨大有限值（fp 路径敏感 → 申报）。
//   * matinv A 只读（A_survives=1）；Ainv padding（lda_inv>n）不动（inv_pad_ok=1）。
//   * geqrf wide m<n：**官方堆损坏崩溃**（geqrf_S_24「free(): corrupted unsorted
//     chunks」abort，隔离探针）→ 转发（忠实）。
//   * 无当前上下文（启动器 kGemmNoContext）→ 转发放行、**不计原因**（沿 SA-0117~0132
//     先例）。

#ifndef OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_BS_STATS_H_
#define OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_BS_STATS_H_

#include <mutex>
#include <string>

namespace opencuda {
namespace cublas {

// 哨兵：「还没记下任何原因」（准入通过或外部传错）。
constexpr int kBsRejectNone = -1;

// 准入拒绝原因（顺序 = 检查顺序；只追加不改动 —— 见文件头）。
enum BsRejectReason {
  kBsRejectNullHandle = 0,   // handle == nullptr（官方 rc=1 不崩）
  kBsRejectShapeNonPositive, // m/n/nrhs <= 0（geqrf m=0/n=0 rc=0；负值 rc=7；nrhs=0 官方崩）
  kBsRejectLeadingDim,       // lda<max(1,m)（geqrf/gels）；lda/lda_inv<n（matinv）（官方 rc=7）
  kBsRejectBatchNonPositive, // batchSize <= 0（三操作均 rc=0 no-op；负值 rc=7）
  kBsRejectNullPointer,      // Aarray/TauArray/Carray/AinvArray/info 任一 nullptr
                             // （geqrf/matinv rc=0；gels rc=14；matinv info NULL rc=0）
  kBsRejectTransUnsupported, // gels trans != CUBLAS_OP_N（官方 rc=15；文档「Non-transpose
                             // only supported」）
  kBsRejectShapeUnsupported, // gels m < n（官方 rc=15）；matinv n > 32（官方 rc=7）；
                             // geqrf m < n（官方堆损坏崩溃 → 忠实转发）
  kBsRejectStream,           // v2 公开 getter 读不到 stream
  kBsRejectDeviceArray,      // 读回校验失败（无上下文 / 捕获中 / DtoH 失败 / 条目空指针）
  kBsRejectAliasing,         // gels Aarray[b]==Carray[b]；matinv Aarray[b]==AinvArray[b]
                             // （文档 UB → 转发，窄准入）
  kBsRejectDriverLaunch,     // 内核启动失败（可能已部分入队 → 绝不转发）

  // 哨兵 = 原因总数（新原因加在这一行**之前**，数值只追加不改动）。
  kBsRejectReasonCount,
};

// 原因名（与枚举同序；索引 = 枚举值）。越界返回 "unknown"。
inline const char* BsRejectReasonName(int reason) {
  static const char* const kNames[] = {
      "null_handle",
      "shape_nonpositive",
      "leading_dim",
      "batch_nonpositive",
      "null_pointer",
      "trans_unsupported",
      "shape_unsupported",
      "stream",
      "device_array",
      "aliasing",
      "driver_launch",
  };
  if (reason < 0 || reason >= kBsRejectReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

// ── 共享计数体（形态与 cublas_luqr_stats.h 同款 + 分操作计数）────────────────────

struct BsStats {
  std::mutex mutex;
  unsigned long long reject[kBsRejectReasonCount] = {};
  unsigned long long local = 0;       // 准入通过、进入本地路径的总次数
  unsigned long long s_local = 0;     // 其中 S 类型（fp32）
  unsigned long long d_local = 0;     // 其中 D 类型（fp64）
  unsigned long long c_local = 0;     // 其中 C 类型（cuComplex）
  unsigned long long z_local = 0;     // 其中 Z 类型（cuDoubleComplex）
  unsigned long long geqrf_local = 0; // 其中 geqrf 操作（仅 S/D —— C/Z = EP 永不计）
  unsigned long long gels_local = 0;  // 其中 gels 操作
  unsigned long long matinv_local = 0;// 其中 matinv 操作
  std::string summary;                // 「name=count;...;local=N」一行摘要（缓存）
};

inline BsStats& BsStatsRef() {
  static BsStats* stats = new BsStats();
  return *stats;
}

// 重建摘要（调用方必须持锁）。
inline void RebuildBsSummaryLocked(BsStats* stats) {
  std::string out;
  for (int reason = 0; reason < kBsRejectReasonCount; ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += BsRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[reason]);
  }
  out += ";local=";
  out += std::to_string(stats->local);
  stats->summary = std::move(out);
}

// 记一次准入拒绝（reason 越界则丢弃 —— 防御，正常路径不会越界）。
inline void NoteBsReject(int reason) {
  if (reason < 0 || reason >= kBsRejectReasonCount) {
    return;
  }
  try {
    BsStats& stats = BsStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[reason];
    RebuildBsSummaryLocked(&stats);
  } catch (...) {
  }
}

// 类型标识（local 计数分类型）。
enum BsTypeFam { kBsTS = 0, kBsTD, kBsTC, kBsTZ };

// 操作标识（local 计数分操作）。
enum BsOpFam { kBsOpGeqrf = 0, kBsOpGels, kBsOpMatinv };

// 记一次准入通过（type + op 分维度；local = 总数）。任何异常都不许影响行为。
inline void NoteBsLocal(int type, int op) {
  try {
    BsStats& stats = BsStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local;
    switch (type) {
      case kBsTS: ++stats.s_local; break;
      case kBsTD: ++stats.d_local; break;
      case kBsTC: ++stats.c_local; break;
      case kBsTZ: ++stats.z_local; break;
      default: break;
    }
    switch (op) {
      case kBsOpGeqrf: ++stats.geqrf_local; break;
      case kBsOpGels: ++stats.gels_local; break;
      case kBsOpMatinv: ++stats.matinv_local; break;
      default: break;
    }
    RebuildBsSummaryLocked(&stats);
  } catch (...) {
  }
}

}  // namespace cublas
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_BS_STATS_H_
