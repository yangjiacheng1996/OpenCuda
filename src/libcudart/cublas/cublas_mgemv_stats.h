// OpenCuda · cuBLAS · **混合精度 GEMV 族**（{HSH,HSS,TSS,TST}gemv × {Batched,
// Batched_64, StridedBatched, StridedBatched_64} —— 16 符号）准入拒绝的
// per-reason 计数（纯观测 · SA-0119）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0119 给混合精度 gemv 族 16 个 W 符号加强定义（full_surface W 行实核；
//   observed=0）：
//   * 命名解读：三字母 = (A, x, y) 类型 —— H=fp16 / S=fp32 / T=bf16；alpha/beta
//     恒 fp32。HSH=half/half/half · HSS=half/half/float · TSS=bf16/bf16/float ·
//     TST=bf16/bf16/bf16（cublas_api.h 逐字实读）。
//   * 本地路径 = **新内核 gemv_mixed_kernel.cu**（fp32 累加 + gemv 状态机；
//     A/x ∈ {fp16,bf16}、y ∈ {fp16,bf16,fp32} 解耦 —— gemm_half 的 gemv 入口
//     C/D 同类型，表达不了 HSS/TSS 的 fp32 y，故新内核统一四模式）。
//     batched = 设备指针数组读回（ReadDevicePtrArray）逐批发射；strided = 基址 +
//     stride（元素数；A/x 2 字节、y 2|4 字节 —— 逐操作数 elem size）偏移逐批发射。
//   * 容差口径（matvec = BLAS-2 惯例，沿 SA-0118 gemv）：官方 4 模式跨进程逐位
//     稳定（det 探针 5/5，**无 SA-0118 C 族那种抖动**）→ 本地固定序与官方**容差**
//     对照。裕量分档（探针 tol_* 实测）：**fp32 输出（HSS/TSS）rtol=1e-5**（裕量
//     ≤1e-7，≥100×）；**half 输出（HSH）rtol=1e-2**、**bf16 输出（TST）rtol=4e-2**
//     —— 后两者的地板是**输出类型量化**（half ulp ~5e-4 / bf16 ulp ~4e-3），非累加
//     噪声（任务书「fp32 累加 rtol=1e-5」未覆盖输出量化 → 分档放宽，报 PM 裁决）。
//   * alpha/beta 短状态机（SA-0118 坑#1 纪律：逐族逐符号 2×2×毒化探针）：官方混合
//     精度 gemv = **gemv 约定**（alpha==0 → 不读 A/x；beta==0 → 不读 y；
//     alpha==0∧beta==0 → y:=0 无 NaN 传播）—— 与 SA-0118 gemv 相同、与 hpmv 不同。
//     新内核同约定（源码即按此写）→ observable 逐组合复刻（单测断言）。
//   与 SA-0097/0105/0111~0118 同款动机：「自研路径为什么没被走到」只能推断为准入
//   转发、无法定位是哪条判据拒的 → 每条判据一个计数器。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响**准入判定、转发行为与返回值；
//   * 每条判据一个计数器：拒绝即对应计数 +1，放行不计（准入通过单独计入 local；
//     hsh / hss / tss / tst 四族各一个 local 计数 —— 单测的路由证明）。
//
// ── 枚举的稳定性（对外契约，与 cublas_gemv_stats.h 同款）───────────────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 kMgemvRejectReasonCount 之前；
//   * 外部工具用 opencuda_cublas_mgemv_reject_count(int) 按数值取计数，
//     用 opencuda_cublas_mgemv_reject_summary() 拿「名字=数值」的一行摘要。
//
// ── 检查顺序（首个拒绝即计数，短路语义）────────────────────────────────────────
//
//   null_handle → null_pointer → trans_unsupported → shape_nonpositive →
//   inc_not_one → leading_dim → dim_too_large → batch_count → stride →
//   device_mode → stream → device_array → driver_launch
//
//   Batched 族走 ①–⑦ + ⑨⑩⑪⑫；Strided 族走 ①–⑧ + ⑨⑩⑪。⚠ driver_launch 不是
//   「准入拒绝」而是「本地路径执行失败」（入队/启动中途）：启动失败可能已部分入队
//   → 绝不转发。列进同一套计数器只为归因完整。
//
// ── 官方行为锚点（2026-12-10 实测，~/sa0119/probe/，一进程一 case，129 case）──────
//
//   * NULL handle：**官方段错误**（deg_null_handle exit=139 —— 混合精度 gemv 不做
//     handle 空检查，与 SA-0118 gemv 的 rc=1 不崩**不同**！）→ 转发（沿「交给官方」
//     纪律）；**不进共享套件**（崩溃路径，§9.2.1#3）。
//   * NULL 数据指针（A）：rc=7（deg_null_a）→ 转发；沿 SA-0117 纪律不进共享测试。
//   * m=0 / n=0：rc=0 no-op，y 不变（deg_m0 / deg_n0）→ 转发（可进共享套件）。
//   * lda < m：rc=7（deg_lda_bad）→ 转发（可进共享套件）。
//   * incx=0 / incx=2 / incy=2：rc=0（deg_inc0/inc2/incy2 —— 官方不报错）→ 转发
//     （本地内核不表达步长 ≠1；沿 SA-0118 先例不钉官方 inc quirk；共享套件只断言
//     rc + 计数）。
//   * trans=C（CUBLAS_OP_C=2）：rc=0（deg_trans_c —— 实数按 T 处理，沿 SA-0021
//     先例转发）；trans=7（非法枚举）：**rc=7**（deg_trans_bad —— 混合 gemv 官方
//     **校验** trans，与 SA-0118 gemv「不校验按 T」不同！）→ 都转发；套件只断言
//     rc + 计数（不钉 y quirk）。
//   * batchCount=0：rc=0 no-op（bat0）；batchCount<0 + NULL 数组：rc=7（bat_neg_null）；
//     batchCount<0 + 有效数组：**rc=13**（bat_neg_valid —— SA-0118 坑#6 复核成立，
//     EXECUTION_FAILED 反常）→ 都转发；单测 batchNeg 走 NULL 数组路径（rc=7 健康）。
//   * batched 数组含 NULL 条目：rc=0 但**毒化后续 cublasCreate**（rc=1 ——
//     bat_null_entry，SA-0118 坑#5 复核成立）→ 设备数组读回在启动前拒绝空条目 →
//     转发安全；不进共享套件。
//   * strideA<0：rc=0 但官方越界读（str_HSH_n_neg —— UB）→ 转发；不进共享套件。
//     stride=0：官方共享同一块矩阵，健康（str_HSH_n_zero batch0 对照命中；探针
//     batch1/2 的大 relerr 是参考构造 bug —— stride=0 应全用 batch0 数据）。
//   * DEVICE 指针模式：官方工作正确（devmode rc=0 —— **设备标量缓冲**，SA-0117
//     坑#2 纪律）→ 沿 d3 政策一律转发。
//   * _64 超位维度（m=INT32_MAX, n=1, lda=1）：rc=7（deg_v64_bigdim —— lda<m 触发；
//     m>INT32_MAX 的纯超位行为未探，本地 dim_too_large 转发，官方自己面对）。
//   * 无当前上下文（启动器 kGemmNoContext）：转发放行、**不计原因**（沿 SA-0117
//     hpmv / SA-0118 gemv 先例：环境状态不是准入拒绝）。

#ifndef OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_MGEMV_STATS_H_
#define OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_MGEMV_STATS_H_

#include <mutex>
#include <string>

namespace opencuda {
namespace cublas {

// 哨兵：「还没记下任何原因」（准入通过或外部传错）。
constexpr int kMgemvRejectNone = -1;

// 准入拒绝原因（顺序 = 检查顺序；只追加不改动 —— 见文件头）。
enum MgemvRejectReason {
  kMgemvRejectNullHandle = 0,      // handle == nullptr（官方段错误 → 转发，不进套件）
  kMgemvRejectNullPointer,         // alpha/beta/A(x)/x(y)/y 数组（或 strided 三指针）任一 nullptr
  kMgemvRejectTransUnsupported,    // trans ∉ {N, T}（C=共轭/实数按 T；非法枚举官方 rc=7）
  kMgemvRejectShapeNonPositive,    // m <= 0 || n <= 0（官方 rc=0 no-op）
  kMgemvRejectIncNotOne,           // incx != 1 || incy != 1（本地内核不表达步长；官方支持 → 转发）
  kMgemvRejectLeadingDim,          // lda < m（官方 rc=7；两种 trans 都是 lda ≥ m）
  kMgemvRejectDimTooLarge,         // m/n/lda > INT32_MAX 或 A 跨度 (n-1)*lda+m 超 int32
  kMgemvRejectBatchCount,          // batchCount <= 0 或 > INT32_MAX（官方 0→rc=0 / 负→rc=7或13）
  kMgemvRejectStride,              // strideA/stridex/stridey < 0 或偏移溢出（Strided 族）
  kMgemvRejectDeviceMode,          // DEVICE 指针模式（SA-0113 d3 政策：一律转发）
  kMgemvRejectStream,              // 公开 getter 读不到 stream
  kMgemvRejectDeviceArray,         // 设备指针数组读回失败（无上下文/捕获中/DtoH 失败/
                                   // 同步失败/空条目 —— 官方对空条目 rc=0 但毒化后续
                                   // create → 转发在启动前）
  kMgemvRejectDriverLaunch,        // 内核启动失败（可能已部分入队 → 绝不转发）

  // 哨兵 = 原因总数（新原因加在这一行**之前**，数值只追加不改动）。
  kMgemvRejectReasonCount,
};

// 原因名（与枚举同序；索引 = 枚举值）。越界返回 "unknown"。
inline const char* MgemvRejectReasonName(int reason) {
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
  if (reason < 0 || reason >= kMgemvRejectReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

// ── 共享计数体（形态与 cublas_gemv_stats.h 同款）──────────────────────────────

struct MgemvStats {
  std::mutex mutex;
  unsigned long long reject[kMgemvRejectReasonCount] = {};
  unsigned long long local = 0;     // 准入通过、进入本地路径的总次数
  unsigned long long hsh_local = 0; // 其中 HSH 族（half/half/half）
  unsigned long long hss_local = 0; // 其中 HSS 族（half/half/float）
  unsigned long long tss_local = 0; // 其中 TSS 族（bf16/bf16/float）
  unsigned long long tst_local = 0; // 其中 TST 族（bf16/bf16/bf16）
  std::string summary;              // 「name=count;...;local=N」一行摘要（缓存）
};

inline MgemvStats& MgemvStatsRef() {
  static MgemvStats* stats = new MgemvStats();
  return *stats;
}

// 重建摘要（调用方必须持锁）。
inline void RebuildMgemvSummaryLocked(MgemvStats* stats) {
  std::string out;
  for (int reason = 0; reason < kMgemvRejectReasonCount; ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += MgemvRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[reason]);
  }
  out += ";local=";
  out += std::to_string(stats->local);
  stats->summary = std::move(out);
}

// 记一次准入拒绝（reason 越界则丢弃 —— 防御，正常路径不会越界）。
inline void NoteMgemvReject(int reason) {
  if (reason < 0 || reason >= kMgemvRejectReasonCount) {
    return;
  }
  try {
    MgemvStats& stats = MgemvStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[reason];
    RebuildMgemvSummaryLocked(&stats);
  } catch (...) {
  }
}

// 族标识（local 计数分族）。
enum MgemvFamily { kMgemvFamHSH = 0, kMgemvFamHSS, kMgemvFamTSS, kMgemvFamTST };

// 记一次准入通过（family 分族；local = 四族之和）。任何异常都不许影响行为。
inline void NoteMgemvLocal(int family) {
  try {
    MgemvStats& stats = MgemvStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local;
    switch (family) {
      case kMgemvFamHSH: ++stats.hsh_local; break;
      case kMgemvFamHSS: ++stats.hss_local; break;
      case kMgemvFamTSS: ++stats.tss_local; break;
      case kMgemvFamTST: ++stats.tst_local; break;
      default: break;
    }
    RebuildMgemvSummaryLocked(&stats);
  } catch (...) {
  }
}

}  // namespace cublas
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_MGEMV_STATS_H_