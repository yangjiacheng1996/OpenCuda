// OpenCuda · cuBLAS · axpy/scal 家族准入（admission）拒绝的 per-reason 计数（纯观测 · SA-0112）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0112 给 (S|D|C|Z)(axpy|scal) 及 _v2/_v2_64/v1/Ex 变体（full_surface 实核 34 个）
//   加强定义：本地路径 = 元素级小内核（axpy/scal 四数值域）；其余转发官方。与
//   SA-0097/0105/0111 同款动机：「自研路径为什么没被走到」只能推断为准入转发、无法
//   定位是哪条判据拒的 → 每条判据一个计数器。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响** axpy/scal 的准入判定、转发行为与返回值；
//   * 每条判据一个计数器：拒绝即对应计数 +1，放行不计（准入通过单独计入 local；
//     axpy / scal 两族各一个 local 计数 —— 单测的路由证明）。
//
// ── 枚举的稳定性（对外契约，与 cublas_copy_swap_stats.h 同款）───────────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 kAxpyScalRejectReasonCount 之前；
//   * 外部工具用 opencuda_cublas_axpy_scal_reject_count(int) 按数值取计数，
//     用 opencuda_cublas_axpy_scal_reject_summary() 拿「名字=数值」的一行摘要。
//
// ── 枚举顺序 = 检查顺序（首个拒绝即计数，短路语义）──────────────────────────────
//
//   null_handle → null_pointer → null_alpha → n_nonpositive → zero_inc →
//   stride_overflow → stream → ex_combo → driver_launch
//
//   ⚠ driver_launch 不是「准入拒绝」而是「本地路径执行失败」（入队/启动中途）：
//   启动失败可能已部分入队 → 绝不转发。列进同一套计数器只为归因完整。
//
// ── 官方行为锚点（2026-12-09 实测，~/sa0112/probe/）────────────────────────────
//
//   * NULL handle（仅 v2）：官方 rc=1（NOT_INITIALIZED），健康 → 转发。
//   * NULL x/y（n>0）：官方 rc=0 但**毒化上下文**（后续 illegal address）→ 转发，不进共享测试。
//   * NULL alpha：官方**段错误**（HOST 模式解引用 NULL）/ 毒化（DEVICE）→ 转发，不进共享测试。
//   * n ≤ 0：官方 rc=0 no-op，健康 → 转发。
//   * inc = 0：官方 rc=0（槽位 0 广播/重复的奇特性，同 SA-0111）→ 转发（不本地做）。
//   * alpha 跟随指针模式：HOST（默认）→ 主机指针；DEVICE → 设备指针（两种都本地支持）。
//   * Ex 同构 {R_32F,R_64F,C_32F,C_64F} → 官方接受且与 typed 逐位一致；混合/无效 → rc=15。

#ifndef OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_AXPY_SCAL_STATS_H_
#define OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_AXPY_SCAL_STATS_H_

#include <mutex>
#include <string>

namespace opencuda {
namespace cublas {

// 哨兵：「还没记下任何原因」（准入通过或外部传错）。
constexpr int kAxpyScalRejectNone = -1;

// 准入拒绝原因（顺序 = 检查顺序；只追加不改动 —— 见文件头）。
enum AxpyScalRejectReason {
  // ── 空指针类（交给官方：官方对 NULL handle 回 NOT_INITIALIZED、对 NULL 数据指针
  //    rc=0 但毒化上下文、对 NULL alpha 段错误/毒化 —— 全部必须转发，官方自己面对）──
  kAxpyScalRejectNullHandle = 0,  // v2 handle == nullptr（v1 无 handle 参数）
  kAxpyScalRejectNullPointer,     // x / y（axpy）任一为 nullptr（n > 0 时）
  kAxpyScalRejectNullAlpha,       // alpha == nullptr

  // ── 维度 / 步长（官方对 n ≤ 0 回 rc=0 no-op；inc=0 是奇特性 —— 语义由官方定义）──
  kAxpyScalRejectNonPositiveN,    // n <= 0
  kAxpyScalRejectZeroInc,         // incx == 0 || incy == 0（axpy）/ incx == 0（scal）

  // ── 溢出（(n-1)·|inc| 或 ×元素大小 放不进 size_t → 本地无法表达 → 转发）─────────
  kAxpyScalRejectStrideOverflow,

  // ── 流（v2 公开 getter 读不到 handle 的 stream → 无法定序 → 转发）──────────────
  kAxpyScalRejectStream,

  // ── Ex 组合（非同款四型 → 官方回 NOT_SUPPORTED(15) → 转发，官方自己回错误码）────
  kAxpyScalRejectExCombo,

  // ── 本地路径执行失败（不是准入拒绝；列进来归因才完整）──────────────────────────
  kAxpyScalRejectDriverLaunch,    // 内核启动失败（可能已部分入队 → 绝不转发）

  // 哨兵 = 原因总数（新原因加在这一行**之前**，数值只追加不改动）。
  kAxpyScalRejectReasonCount,
};

// 原因名（与枚举同序；索引 = 枚举值）。越界返回 "unknown"。
inline const char* AxpyScalRejectReasonName(int reason) {
  static const char* const kNames[] = {
      "null_handle",
      "null_pointer",
      "null_alpha",
      "n_nonpositive",
      "zero_inc",
      "stride_overflow",
      "stream",
      "ex_combo",
      "driver_launch",
  };
  if (reason < 0 || reason >= kAxpyScalRejectReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

// ── 共享计数体（形态与 cublas_copy_swap_stats.h 逐字同款）──────────────────────

struct AxpyScalStats {
  std::mutex mutex;
  unsigned long long reject[kAxpyScalRejectReasonCount] = {};
  unsigned long long local = 0;       // 准入通过、进入本地路径的总次数
  unsigned long long axpy_local = 0;  // 其中 axpy 族（含 v1/v2/_64/Ex）
  unsigned long long scal_local = 0;  // 其中 scal 族
  std::string summary;                // 「name=count;...;local=N」一行摘要（缓存）
};

inline AxpyScalStats& AxpyScalStatsRef() {
  static AxpyScalStats* stats = new AxpyScalStats();
  return *stats;
}

// 重建摘要（调用方必须持锁）。
inline void RebuildAxpyScalSummaryLocked(AxpyScalStats* stats) {
  std::string out;
  for (int reason = 0; reason < kAxpyScalRejectReasonCount; ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += AxpyScalRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[reason]);
  }
  out += ";local=";
  out += std::to_string(stats->local);
  stats->summary = std::move(out);
}

// 记一次准入拒绝（reason 越界则丢弃 —— 防御，正常路径不会越界）。
// 任何异常都不许影响 axpy/scal 入口的行为。
inline void NoteAxpyScalReject(int reason) {
  if (reason < 0 || reason >= kAxpyScalRejectReasonCount) {
    return;
  }
  try {
    AxpyScalStats& stats = AxpyScalStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[reason];
    RebuildAxpyScalSummaryLocked(&stats);
  } catch (...) {
  }
}

// 记一次准入通过（is_axpy 区分 axpy/scal 族；local = 两族之和）。任何异常都不许影响行为。
inline void NoteAxpyScalLocal(bool is_axpy) {
  try {
    AxpyScalStats& stats = AxpyScalStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local;
    if (is_axpy) {
      ++stats.axpy_local;
    } else {
      ++stats.scal_local;
    }
    RebuildAxpyScalSummaryLocked(&stats);
  } catch (...) {
  }
}

}  // namespace cublas
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_AXPY_SCAL_STATS_H_