// OpenCuda · cuBLAS · copy/swap 家族准入（admission）拒绝的 per-reason 计数（纯观测）
//
// 任务：T-cublas-copy-swap-family · SA-0111
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0111 给 (S|D|C|Z)(copy|swap) 及 _v2/_v2_64 变体（full_surface 实核 24 个）
//   加强定义：纯内存操作 —— copy = 设备内搬运（DtoD 组合），swap = 经临时缓冲
//   的三段 DtoD；其余一律转发官方。与 SA-0097/0105 同款动机：「自研路径为什么
//   没被走到」只能推断为准入转发、无法定位是哪条判据拒的 → 每条判据一个计数器。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响** copy/swap 的准入判定、转发行为与返回值；
//   * 每条判据一个计数器：**拒绝即对应计数 +1，放行不计**（准入通过单独计入
//     local_count 作分母；copy / swap 两族各一个 local 计数 —— 单测的路由证明）。
//
// ── 枚举的稳定性（对外契约，与 cublas_gemm_ex_admit_stats.h 同款）───────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 kCopySwapRejectReasonCount 之前；
//   * 外部工具用 opencuda_cublas_copyswap_reject_count(int) 按数值取计数，
//     用 opencuda_cublas_copyswap_reject_summary() 拿「名字=数值」的一行摘要。
//
// ── 枚举顺序 = 检查顺序（首个拒绝即计数，短路语义）──────────────────────────────
//
//   null_handle → null_pointer → n_nonpositive → zero_inc → stride_overflow →
//   stream → tmp_alloc → driver_memcpy
//
//   ⚠ tmp_alloc / driver_memcpy 不是「准入拒绝」而是「本地路径执行失败」：
//   tmp_alloc 发生在任何入队之前（转发仍安全）；driver_memcpy 发生在入队中途
//   （**已入队的工作不可撤销 → 绝不转发，返回映射错误**）。列进同一套计数器
//   只为归因完整（与 SA-0097 的 launch_no_context 同性质）。
//
// ── 官方行为锚点（2026-12-09 实测，~/sa0111/probe/）────────────────────────────
//
//   * n ≤ 0 / x,y = NULL（n>0）/ inc = 0：官方一律 rc=0（no-op 或槽位 0 广播；
//     inc=0 的 swap = 槽位 0 重复交换 n 次 → 偶数 n 恒等）→ 全部转发（官方定真相）。
//   * NULL handle（仅 v2）：官方 rc=1（NOT_INITIALIZED）→ 转发。
//   * inc < 0：官方约定 = 元素 i 在槽位 (n-1-i)·|inc|（跨度内反向、无负偏移；
//     与 netlib 的 (1-n)·inc 约定**不同**）→ 本地按此约定逐元素实现。
//   * inc = 0 不本地做：官方行为是「重复交换/广播」的奇特性（偶数 n swap 恒等），
//     不是文档化契约 → 转发（零风险）。

#ifndef OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_COPY_SWAP_STATS_H_
#define OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_COPY_SWAP_STATS_H_

#include <mutex>
#include <string>

namespace opencuda {
namespace cublas {

// 哨兵：「还没记下任何原因」（准入通过或外部传错）。
constexpr int kCopySwapRejectNone = -1;

// 准入拒绝原因（顺序 = 检查顺序；只追加不改动 —— 见文件头）。
enum CopySwapRejectReason {
  // ── 空指针类（交给官方：官方对 NULL handle 回 NOT_INITIALIZED、对 NULL 数据
  //    指针回 rc=0 no-op —— 实测安全；这两类必须转发，官方自己面对那些输入）──
  kCopySwapRejectNullHandle = 0,  // v2 handle == nullptr（v1 无 handle 参数）
  kCopySwapRejectNullPointer,     // x / y 任一为 nullptr（n > 0 时）

  // ── 维度 / 步长（官方对 n ≤ 0 回 rc=0 no-op；inc=0 是重复交换/广播的奇特性
  //    —— 语义由官方定义，不猜 → 转发）────────────────────────────────────────
  kCopySwapRejectNonPositiveN,    // n <= 0
  kCopySwapRejectZeroInc,         // incx == 0 || incy == 0

  // ── 溢出（(n-1)·|inc| 或 ×元素大小 放不进 size_t → 本地无法表达 → 转发）───
  kCopySwapRejectStrideOverflow,  // 元素跨度或字节总量溢出

  // ── 流（v2 公开 getter 读不到 handle 的 stream → 无法定序 → 转发）──────────
  kCopySwapRejectStream,          // cublasGetStream_v2 缺失 / 调用失败

  // ── 本地路径执行失败（不是准入拒绝；列进来归因才完整）──────────────────────
  kCopySwapRejectTmpAlloc,        // swap 的 cuMemAllocAsync 失败（尚未入队 → 转发安全）
  kCopySwapRejectDriverMemcpy,    // cuMemcpyDtoDAsync 入队失败（可能已部分入队 → 绝不转发）

  // 哨兵 = 原因总数（新原因加在这一行**之前**，数值只追加不改动）。
  kCopySwapRejectReasonCount,
};

// 原因名（与枚举同序；索引 = 枚举值）。越界返回 "unknown"。
inline const char* CopySwapRejectReasonName(int reason) {
  static const char* const kNames[] = {
      "null_handle",
      "null_pointer",
      "n_nonpositive",
      "zero_inc",
      "stride_overflow",
      "stream",
      "tmp_alloc",
      "driver_memcpy",
  };
  if (reason < 0 || reason >= kCopySwapRejectReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

// ── 共享计数体（形态与 cublas_gemm_ex_admit_stats.h 逐字同款：堆上单例 +
//    互斥量；inline + 函数内 static → 全产物唯一一份）──────────────────────────

struct CopySwapStats {
  std::mutex mutex;
  unsigned long long reject[kCopySwapRejectReasonCount] = {};
  unsigned long long local = 0;      // 准入通过、进入本地路径的总次数
  unsigned long long copy_local = 0; // 其中 copy 族（含 v1/v2/_64）
  unsigned long long swap_local = 0; // 其中 swap 族
  std::string summary;               // 「name=count;...;local=N」一行摘要（缓存）
};

inline CopySwapStats& CopySwapStatsRef() {
  static CopySwapStats* stats = new CopySwapStats();
  return *stats;
}

// 重建摘要（调用方必须持锁）。
inline void RebuildCopySwapSummaryLocked(CopySwapStats* stats) {
  std::string out;
  for (int reason = 0; reason < kCopySwapRejectReasonCount; ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += CopySwapRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[reason]);
  }
  out += ";local=";
  out += std::to_string(stats->local);
  stats->summary = std::move(out);
}

// 记一次准入拒绝（reason 越界则丢弃 —— 防御，正常路径不会越界）。
// 任何异常都不许影响 copy/swap 入口的行为。
inline void NoteCopySwapReject(int reason) {
  if (reason < 0 || reason >= kCopySwapRejectReasonCount) {
    return;
  }
  try {
    CopySwapStats& stats = CopySwapStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[reason];
    RebuildCopySwapSummaryLocked(&stats);
  } catch (...) {
  }
}

// 记一次准入通过（is_swap 区分 copy/swap 族；local = 两族之和）。
// 任何异常都不许影响行为。
inline void NoteCopySwapLocal(bool is_swap) {
  try {
    CopySwapStats& stats = CopySwapStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local;
    if (is_swap) {
      ++stats.swap_local;
    } else {
      ++stats.copy_local;
    }
    RebuildCopySwapSummaryLocked(&stats);
  } catch (...) {
  }
}

}  // namespace cublas
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_COPY_SWAP_STATS_H_