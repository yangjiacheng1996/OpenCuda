// OpenCuda · cuBLAS · 经典 **GEMV 族**（(S|D|C|Z)gemv × {v1, _v2, _v2_64,
// Batched, Batched_64, StridedBatched, StridedBatched_64}）准入拒绝的
// per-reason 计数（纯观测 · SA-0118）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0118 给 V1 L2 gemv 族 27 个 W 符号加强定义（cublasSgemv_v2 已是 T ——
//   SA-0021，不在本批）：
//   * 本地路径 = **复用 n=1 GEMM 映射**（SA-0021 先例，独立探针复核）：
//     y = alpha·op(A)·x + beta·y 当「n_gemm=1 的 GEMM」发射 ——
//     trans N → m_gemm=m / k_gemm=n / trans_a=false；trans T → m_gemm=n /
//     k_gemm=m / trans_a=true；A 列主序 m×n（lda ≥ m 两种 trans 都一样）；
//     B=x（k×1，ld=1）、C=D=y（in-place，ld=1）→ LaunchTypedGemm（fp32/fp64/
//     复数 4 内核，Kahan/朴素累加各自的固定序）。
//   * 容差口径（gemm/hpmv 先例：matvec = BLAS-2 矩阵运算惯例）：官方逐位确定
//     （S/D/Z 跨进程逐位稳定 —— det 探针 5/5）但**C 族有跨进程 1-ulp 抖动**
//     （地址/对齐相关 —— det 探针双峰 3/5 vs 2/5，进程内稳定）→ 本地固定序
//     与官方**容差**对照：探针实测裕量 S 8.7e-8 / D 1.5e-16 / C 1.2e-7 /
//     Z 1.9e-16 → 单测容差 fp32 rtol=1e-5（≥100× 裕量）/ fp64 rtol=1e-10；
//     **复数对照必须容差**（官方 C 自身跨进程都不逐位）；跨运行自洽 = 本地
//     固定序逐位一致（单测断言）。
//   * alpha/beta 短状态机（SA-0117 坑#1 纪律：2×2 逐组合探针，S+C 全矩阵）：
//     官方 gemv = alpha==0 → 不读 A/B；beta==0 → 不读 C；alpha==0∧beta==0 →
//     y:=0（**无 NaN 传播** —— 与 hpmv 的 beta==0 恒读 A/x 不同！）；
//     我方 4 个 GEMM 内核同约定（源码核对：alpha_nonzero/beta_nonzero 短路）→
//     observable 行为一致（单测逐组合断言）。
//   与 SA-0097/0105/0111/0112/0113/0114/0117 同款动机：「自研路径为什么没被
//   走到」只能推断为准入转发、无法定位是哪条判据拒的 → 每条判据一个计数器。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响**准入判定、转发行为与返回值；
//   * 每条判据一个计数器：拒绝即对应计数 +1，放行不计（准入通过单独计入 local；
//     s / d / c / z 四族各一个 local 计数 —— 单测的路由证明）。
//
// ── 枚举的稳定性（对外契约，与 cublas_hpmv_stats.h 同款）───────────────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 kGemvRejectReasonCount 之前；
//   * 外部工具用 opencuda_cublas_gemv_reject_count(int) 按数值取计数，
//     用 opencuda_cublas_gemv_reject_summary() 拿「名字=数值」的一行摘要。
//
// ── 检查顺序（首个拒绝即计数，短路语义；各变体的实际顺序见注释）─────────────────
//
//   null_handle → null_pointer → trans_unsupported → shape_nonpositive →
//   inc_not_one → leading_dim → dim_too_large → batch_count → stride →
//   device_mode → stream → device_array → driver_launch
//
//   v2/v1 base 走 ①–⑥ + ⑨⑩；Batched 族走 ①–⑦ + ⑨⑩⑪；Strided 族走 ①–⑧ +
//   ⑨⑩。⚠ driver_launch 不是「准入拒绝」而是「本地路径执行失败」（入队/启动
//   中途）：启动失败可能已部分入队 → 绝不转发。列进同一套计数器只为归因完整。
//
// ── 官方行为锚点（2026-12-10 实测，~/sa0118/probe/，一进程一 case）──────────────
//
//   * NULL handle（仅 v2）：rc=1（NOT_INITIALIZED）不崩（deg_null_handle）→ 转发。
//   * NULL 数据指针：rc=7（INVALID_VALUE）不崩（deg_null_x）→ 转发；沿 SA-0117
//     纪律**不进共享测试**（§9.2.1#3）。
//   * m=0 / n=0：rc=0 no-op，y 不变（deg_m0 / deg_n0）→ 转发（可进共享套件）。
//   * incx=0：rc=0，**步长 0 广播**语义（y 正确 —— deg_incx0；与 hpmv incx=0 的
//     XERBLA rc=7 不同！）→ 转发（本地 n=1 GEMM 映射表达不了步长 ≠ 1）；
//     共享套件只断言 rc+计数（不钉死广播 quirk）。
//   * incx=2：rc=0，官方正确按步长读（deg_inc2）→ 转发（同上，可进共享套件）。
//   * incx<0 / incy<0：rc=0 但官方**越界读/写**（deg_incxneg / deg_incy_neg ——
//     UB，探针没崩是运气）→ 转发；**不进共享套件**（崩溃风险）。
//   * trans=C（实数 S/D）：rc=0，官方按 T 处理（deg_trans_c_real）→ 转发
//     （沿 SA-0021 / typed GEMM OP_C 先例：本地只做 N/T）。
//   * trans=C（复数 C/Z）：**共轭转置**（sem_c_c 手算核对钉死）—— 复数 GEMM
//     内核无共轭 → 表达不了 → 转发（typed GEMM OP_C 先例同款）。
//   * trans=2（非法枚举）：rc=0，官方不校验、按 T 处理（deg_trans_bad —— 与
//     hpmv uplo 非法的 XERBLA 崩溃不同！）→ 转发；套件只断言 rc+计数。
//   * lda < m（trans=T）：rc=7（lda_bad_s / lda_bad_d —— SA-0021 S 先例在 D
//     延续成立）→ 转发（可进共享套件）。
//   * batchCount=0：rc=0 no-op（deg_batch0）；batchCount<0：rc=7（deg_batch_neg）
//     → 转发（都可进共享套件）。
//   * strideA<0：rc=0 但官方越界读（strided_neg —— UB）→ 转发；不进共享套件。
//   * DEVICE 指针模式：官方工作正确（devmode 探针 —— **设备标量缓冲**，SA-0117
//     坑#2 纪律）→ 沿 d3 政策一律转发（保证逐位忠实，不为单符号开模式分叉）。
//   * batched 数组含 NULL 条目：rc=0 但**毒化后续 cublasCreate**（rc=1 ——
//     batched_null_entry 探针，SA-0115「rc=0 奇特性」复核成立）→ 转发（设备数组
//     读回在启动前拒绝空条目）；不进共享套件。
//   * v2_64 超位维度（m=2^31, n=1, lda=1）：rc=0 无可见写入无崩溃
//     （deg_v64_bigdim —— 行为不透明，疑内部 int32 截断后 no-op）→ 转发
//     （dim_too_large 计数）；不进共享套件。
//   * v1 legacy：char trans 'n'/'N'/'t'/'T' 都工作（v1_sn/st/sN/sT 探针）；
//     复数 'c' = 共轭转置（v1_cc —— 表达不了 → 转发）；官方 v1 在最小探针进程
//     未毒化后续 create/v2（v1poison）—— 但沿 SA-0111~0117 纪律，**单测不调
//     官方 v1**（CPU 参照）；v1 本地路径 = 内核异步（v1 非主机同步 —— SA-0111
//     v1sync2 先例）。
//   * 无当前上下文（仅 v2 启动器路径）：kGemmNoContext → 转发放行、**不计原因**
//     （沿 SA-0117 hpmv 先例：环境状态不是准入拒绝）。

#ifndef OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_GEMV_STATS_H_
#define OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_GEMV_STATS_H_

#include <mutex>
#include <string>

namespace opencuda {
namespace cublas {

// 哨兵：「还没记下任何原因」（准入通过或外部传错）。
constexpr int kGemvRejectNone = -1;

// 准入拒绝原因（顺序 = 检查顺序；只追加不改动 —— 见文件头）。
enum GemvRejectReason {
  kGemvRejectNullHandle = 0,      // v2 handle == nullptr（v1 无 handle 参数）
  kGemvRejectNullPointer,         // alpha/beta/A/x/y（或 batched 三数组）任一 nullptr
  kGemvRejectTransUnsupported,    // trans ∉ {N, T}（复数 C=共轭转置表达不了；实数 C=
                                  // T 但沿先例转发；非法枚举官方不校验 → 转发）
  kGemvRejectShapeNonPositive,    // m <= 0 || n <= 0（官方 rc=0 no-op）
  kGemvRejectIncNotOne,           // incx != 1 || incy != 1
                                  // （n=1 GEMM 映射表达不了步长；官方支持任意步长 → 转发）
  kGemvRejectLeadingDim,          // lda < m（官方 rc=7；两种 trans 都是 lda ≥ m）
  kGemvRejectDimTooLarge,         // m/n/lda > INT32_MAX 或 A 跨度 (n-1)*lda+m 超 int32
  kGemvRejectBatchCount,          // batchCount <= 0 或 > INT32_MAX（Batched 族）
  kGemvRejectStride,              // strideA/stridex/stridey < 0 或偏移溢出（Strided 族）
  kGemvRejectDeviceMode,          // DEVICE 指针模式（SA-0113 d3 政策：一律转发）
  kGemvRejectStream,              // v2 公开 getter 读不到 stream
  kGemvRejectDeviceArray,         // 设备指针数组读回失败（无上下文/捕获中/DtoH 失败/
                                  // 同步失败/空条目 —— 官方对空条目 rc=0 但毒化后续
                                  // create → 转发在启动前）
  kGemvRejectDriverLaunch,        // 内核启动失败（可能已部分入队 → 绝不转发）

  // 哨兵 = 原因总数（新原因加在这一行**之前**，数值只追加不改动）。
  kGemvRejectReasonCount,
};

// 原因名（与枚举同序；索引 = 枚举值）。越界返回 "unknown"。
inline const char* GemvRejectReasonName(int reason) {
  static const char* const kNames[] = {
      "null_handle",
      "null_pointer",
      "trans_unsupported",
      "shape_nonpositive",
      "inc_not_one",
      "leading_dim",
      "dim_too_large",
      "batch_count",
      "stride",
      "device_mode",
      "stream",
      "device_array",
      "driver_launch",
  };
  if (reason < 0 || reason >= kGemvRejectReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

// ── 共享计数体（形态与 cublas_hpmv_stats.h 同款）──────────────────────────────

struct GemvStats {
  std::mutex mutex;
  unsigned long long reject[kGemvRejectReasonCount] = {};
  unsigned long long local = 0;      // 准入通过、进入本地路径的总次数
  unsigned long long s_local = 0;    // 其中 S 族（fp32）
  unsigned long long d_local = 0;    // 其中 D 族（fp64）
  unsigned long long c_local = 0;    // 其中 C 族（cuComplex）
  unsigned long long z_local = 0;    // 其中 Z 族（cuDoubleComplex）
  std::string summary;               // 「name=count;...;local=N」一行摘要（缓存）
};

inline GemvStats& GemvStatsRef() {
  static GemvStats* stats = new GemvStats();
  return *stats;
}

// 重建摘要（调用方必须持锁）。
inline void RebuildGemvSummaryLocked(GemvStats* stats) {
  std::string out;
  for (int reason = 0; reason < kGemvRejectReasonCount; ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += GemvRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[reason]);
  }
  out += ";local=";
  out += std::to_string(stats->local);
  stats->summary = std::move(out);
}

// 记一次准入拒绝（reason 越界则丢弃 —— 防御，正常路径不会越界）。
inline void NoteGemvReject(int reason) {
  if (reason < 0 || reason >= kGemvRejectReasonCount) {
    return;
  }
  try {
    GemvStats& stats = GemvStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[reason];
    RebuildGemvSummaryLocked(&stats);
  } catch (...) {
  }
}

// 族标识（local 计数分族）。
enum GemvFamily { kGemvFamS = 0, kGemvFamD, kGemvFamC, kGemvFamZ };

// 记一次准入通过（family 分族；local = 四族之和）。任何异常都不许影响行为。
inline void NoteGemvLocal(int family) {
  try {
    GemvStats& stats = GemvStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local;
    switch (family) {
      case kGemvFamS: ++stats.s_local; break;
      case kGemvFamD: ++stats.d_local; break;
      case kGemvFamC: ++stats.c_local; break;
      case kGemvFamZ: ++stats.z_local; break;
      default: break;
    }
    RebuildGemvSummaryLocked(&stats);
  } catch (...) {
  }
}

}  // namespace cublas
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_GEMV_STATS_H_