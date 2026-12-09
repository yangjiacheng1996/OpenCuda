// OpenCuda · cuBLAS · Ex untyped copy/swap 族准入（admission）拒绝的 per-reason
// 计数（纯观测 · SA-0117）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0117 给 CopyEx / CopyEx_64 / SwapEx / SwapEx_64（4 个）加强定义：
//   * 全部 4 个 = 本地路径（元素级 DtoD 组合 —— 机制照 SA-0111 cublas_copy_swap.cc
//     同款：连续单段 DtoD / 非连续逐元素 DtoD / swap 流序临时缓冲三段 DtoD；
//     Ex untyped = 类型分派包装，**同型准入**）；
//   * 准入面（2026-12-10 ~/sa0117/probe/ exfam 探针实证）：
//     - 同型四类型（R_32F/R_64F/C_32F/C_64F × xType==yType）→ 与 typed **逐位一致**
//       （copyex32/64/c32/z64 + swapex32/64/c32/z64 探针 bitwise=1）→ 本地；
//     - **混型（xType≠yType）→ 官方 rc=15**（copyex_mix/swapex_mix 探针）→ 转发；
//     - CopyEx R_16F → 官方 rc=0（内部支持 half copy，本批不做 → 转发，
//       ex_combo 计数；SwapEx R_16F 未单独探 —— 沿同型准入）；
//     - 未知 xType → CopyEx rc=15（copyex_bad 探针）→ 转发。
//   与 SA-0097/0105/0111/0112/0113/0114 同款动机：「自研路径为什么没被走到」只能
//   推断为准入转发、无法定位是哪条判据拒的 → 每条判据一个计数器。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响**准入判定、转发行为与返回值；
//   * 每条判据一个计数器：拒绝即对应计数 +1，放行不计（准入通过单独计入 local；
//     copy / swap 两族各一个 local 计数 —— 单测的路由证明）。
//
// ── 枚举的稳定性（对外契约，与 cublas_copy_swap_stats.h 同款）─────────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 kExCopySwapRejectReasonCount 之前；
//   * 外部工具用 opencuda_cublas_excopy_reject_count(int) 按数值取计数，
//     用 opencuda_cublas_excopy_reject_summary() 拿「名字=数值」的一行摘要。
//
// ── 枚举顺序 = 检查顺序（首个拒绝即计数，短路语义）──────────────────────────────
//
//   null_handle → null_pointer → n_nonpositive → zero_inc → stride_overflow →
//   ex_combo → stream → tmp_alloc → driver_memcpy
//
//   ⚠ driver_memcpy 不是「准入拒绝」而是「本地路径执行失败」（入队中途）：
//   入队失败可能已部分入队 → 绝不转发。列进同一套计数器只为归因完整。
//
// ── 官方行为锚点（2026-12-10 实测，~/sa0117/probe/ + SA-0111 先例）──────────────
//
//   * NULL handle（v2）：官方 rc=1（NOT_INITIALIZED；SA-0111 实证）→ 转发。
//   * NULL x/y（n>0）：官方 rc=0 不崩（SA-0111 实证）→ 转发。
//   * n ≤ 0：官方 rc=0 no-op（SA-0111 实证）→ 转发。
//   * inc = 0：官方「槽位 0 广播 / 重复交换」奇特性（SA-0111 实证）→ 转发。
//   * 负步长：官方「跨度内反向」约定（SA-0111 实证，与 copy/swap typed 同）→
//     **本批本地支持**（ElementOffset 同款索引变换 —— typed 族已 T 的同款机制）。
//   * DEVICE 指针模式：copy/swap 无标量参数 → 不适用（SA-0111 typed 族无此拒因）。

#ifndef OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_EX_COPY_SWAP_STATS_H_
#define OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_EX_COPY_SWAP_STATS_H_

#include <mutex>
#include <string>

namespace opencuda {
namespace cublas {

// 哨兵：「还没记下任何原因」（准入通过或外部传错）。
constexpr int kExCopySwapRejectNone = -1;

// 准入拒绝原因（顺序 = 检查顺序；只追加不改动 —— 见文件头）。
enum ExCopySwapRejectReason {
  kExCopySwapRejectNullHandle = 0,  // handle == nullptr（官方 rc=1 健康）
  kExCopySwapRejectNullPointer,     // x / y 任一为 nullptr（官方 rc=0 不崩）
  kExCopySwapRejectNonPositiveN,    // n <= 0（官方 rc=0 no-op）
  kExCopySwapRejectZeroInc,         // incx / incy == 0（官方奇特性）
  kExCopySwapRejectStrideOverflow,  // 跨度/字节总量溢出 size_t
  kExCopySwapRejectExCombo,         // 非同型四类型（混型 rc=15 / R_16F 本批不做 / 未知）
  kExCopySwapRejectStream,          // v2 公开 getter 读不到 stream
  kExCopySwapRejectTmpAlloc,        // swap 临时缓冲分配失败（尚未入队 → 转发安全）
  kExCopySwapRejectDriverMemcpy,    // DtoD 入队失败（可能已部分入队 → 绝不转发）

  // 哨兵 = 原因总数（新原因加在这一行**之前**，数值只追加不改动）。
  kExCopySwapRejectReasonCount,
};

// 原因名（与枚举同序；索引 = 枚举值）。越界返回 "unknown"。
inline const char* ExCopySwapRejectReasonName(int reason) {
  static const char* const kNames[] = {
      "null_handle",
      "null_pointer",
      "n_nonpositive",
      "zero_inc",
      "stride_overflow",
      "ex_combo",
      "stream",
      "tmp_alloc",
      "driver_memcpy",
  };
  if (reason < 0 || reason >= kExCopySwapRejectReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

// ── 共享计数体（形态与 cublas_copy_swap_stats.h 同款）──────────────────────────

struct ExCopySwapStats {
  std::mutex mutex;
  unsigned long long reject[kExCopySwapRejectReasonCount] = {};
  unsigned long long local = 0;     // 准入通过、进入本地路径的总次数
  unsigned long long copy_local = 0;  // 其中 copy 族（CopyEx / CopyEx_64）
  unsigned long long swap_local = 0;  // 其中 swap 族（SwapEx / SwapEx_64）
  std::string summary;               // 「name=count;...;local=N」一行摘要（缓存）
};

inline ExCopySwapStats& ExCopySwapStatsRef() {
  static ExCopySwapStats* stats = new ExCopySwapStats();
  return *stats;
}

// 重建摘要（调用方必须持锁）。
inline void RebuildExCopySwapSummaryLocked(ExCopySwapStats* stats) {
  std::string out;
  for (int reason = 0; reason < kExCopySwapRejectReasonCount; ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += ExCopySwapRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[reason]);
  }
  out += ";local=";
  out += std::to_string(stats->local);
  stats->summary = std::move(out);
}

// 记一次准入拒绝（reason 越界则丢弃 —— 防御，正常路径不会越界）。
inline void NoteExCopySwapReject(int reason) {
  if (reason < 0 || reason >= kExCopySwapRejectReasonCount) {
    return;
  }
  try {
    ExCopySwapStats& stats = ExCopySwapStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[reason];
    RebuildExCopySwapSummaryLocked(&stats);
  } catch (...) {
  }
}

// 族标识（local 计数分族）。
enum ExCopySwapFamily { kExCopySwapFamCopy = 0, kExCopySwapFamSwap };

// 记一次准入通过（family 分族；local = 两族之和）。任何异常都不许影响行为。
inline void NoteExCopySwapLocal(int family) {
  try {
    ExCopySwapStats& stats = ExCopySwapStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local;
    if (family == kExCopySwapFamCopy) {
      ++stats.copy_local;
    } else {
      ++stats.swap_local;
    }
    RebuildExCopySwapSummaryLocked(&stats);
  } catch (...) {
  }
}

}  // namespace cublas
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_EX_COPY_SWAP_STATS_H_
