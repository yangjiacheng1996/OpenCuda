// OpenCuda · cuBLAS · V1 L1 index 族（amin / IaminEx）准入（admission）拒绝的
// per-reason 计数（纯观测 · SA-0117）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0117 给 I(samin|damax→**amin**|camax|zamax→**amin**) × {v1 base, _v2,
//   _v2_64}（12）+ IaminEx / IaminEx_64（2）共 14 个符号加强定义：
//   * 全部 14 个 = 本地路径（amin 比较归约内核：实数 min|x| / 复数 min hypot，
//     tie→首个，NaN 跳过，全 NaN→idx=1，1-based —— 探针钉死，见 amin_kernel.cu
//     头注；语义 = SA-0114 amax 的比较反相，逐 op 探针对照不假设全同）；
//   * IaminEx 同构四类型（R_32F/R_64F/C_32F/C_64F）复用 typed 内核（ex 探针
//     逐位实证与 typed 一致）；R_16F/R_16BF 官方 rc=0（内部支持，本批不做 →
//     转发，ex_combo 计数）；未知 xType 官方 rc=15 → 转发。
//   与 SA-0097/0105/0111/0112/0113/0114 同款动机：「自研路径为什么没被走到」只能
//   推断为准入转发、无法定位是哪条判据拒的 → 每条判据一个计数器。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响**准入判定、转发行为与返回值；
//   * 每条判据一个计数器：拒绝即对应计数 +1，放行不计（准入通过单独计入 local；
//     typed / ex 两族各一个 local 计数 —— 单测的路由证明）。
//
// ── 枚举的稳定性（对外契约，与 cublas_reduce_stats.h 同款）───────────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 kL1IndexRejectReasonCount 之前；
//   * 外部工具用 opencuda_cublas_l1index_reject_count(int) 按数值取计数，
//     用 opencuda_cublas_l1index_reject_summary() 拿「名字=数值」的一行摘要。
//
// ── 枚举顺序 = 检查顺序（首个拒绝即计数，短路语义）──────────────────────────────
//
//   null_handle → null_pointer → n_nonpositive → zero_inc → negative_inc →
//   stride_overflow → device_mode → stream → ex_combo → driver_launch
//
//   ⚠ driver_launch 不是「准入拒绝」而是「本地路径执行失败」（入队/启动/回抄中途）：
//   启动失败可能已部分入队 → 绝不转发。列进同一套计数器只为归因完整。
//
// ── 官方行为锚点（2026-12-10 实测，~/sa0117/probe/）────────────────────────────
//
//   * NULL handle（仅 v2）：官方 rc=1（NOT_INITIALIZED），健康 → 转发。
//   * NULL x / NULL result：探针未单独跑（amin 与 amax 同族 —— amax 先例：NULL x
//     rc=11 毒化上下文 / NULL result 段错误）→ 一律转发（官方自己面对），
//     不进共享测试（§9.2.1#3 + 红线 D）。
//   * n ≤ 0：官方 rc=0 写 idx=0（n0/nneg 探针实证健康）→ 转发。
//   * inc = 0：官方 idx=0（inc0 探针实证健康）→ 转发。
//   * inc < 0：官方 idx=0 no-op（negstride 探针实证，与 amax 同）→ 统一转发。
//   * DEVICE 指针模式：沿 SA-0113 d3 政策**一律转发**（保证逐位忠实）。
//   * v1 legacy：官方 v1 毒化共享进程堆（SA-0111/0112/0113/0114 复核成立）→
//     单测不调官方 v1，用 CPU 参照；本实现 v1 本地路径 = 内核 + 同步回抄。
//   * IaminEx：同构四类型逐位 MATCH typed（ex32/ex64/ex32c/ex64c 探针）；
//     R_16F/R_16BF 官方 rc=0 且 idx 正确（half/bf16 内部支持，本批不做 → 转发）；
//     未知 xType（999）官方 rc=15 → 转发。

#ifndef OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_L1_INDEX_STATS_H_
#define OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_L1_INDEX_STATS_H_

#include <mutex>
#include <string>

namespace opencuda {
namespace cublas {

// 哨兵：「还没记下任何原因」（准入通过或外部传错）。
constexpr int kL1IndexRejectNone = -1;

// 准入拒绝原因（顺序 = 检查顺序；只追加不改动 —— 见文件头）。
enum L1IndexRejectReason {
  // ── 空指针类（交给官方：官方对 NULL handle 回 NOT_INITIALIZED、对 NULL 数据
  //    指针毒化上下文/段错误（amax 先例）—— 全部必须转发）──────────────────────
  kL1IndexRejectNullHandle = 0,  // v2 handle == nullptr（v1 无 handle 参数）
  kL1IndexRejectNullPointer,     // x / result 任一为 nullptr（n > 0 时）

  // ── 维度 / 步长（官方对 n ≤ 0 / inc=0 / inc<0 各有 quirk —— 语义由官方定义）──
  kL1IndexRejectNonPositiveN,    // n <= 0（官方写 idx=0）
  kL1IndexRejectZeroInc,         // inc == 0（官方 idx=0 奇特性）
  kL1IndexRejectNegativeInc,     // inc < 0（官方 idx=0 no-op）

  // ── 溢出（(n-1)·inc·元素大小 放不进 size_t → 本地无法表达 → 转发）────────────
  kL1IndexRejectStrideOverflow,

  // ── DEVICE 指针模式（SA-0113 d3 政策：一律转发官方，保证逐位忠实）────────────
  kL1IndexRejectDeviceMode,

  // ── 流（v2 公开 getter 读不到 handle 的 stream → 无法定序 → 转发）────────────
  kL1IndexRejectStream,

  // ── Ex 组合（非四个同构类型 → 官方 rc=15 或本批不做（R_16F/R_16BF rc=0））──
  kL1IndexRejectExCombo,

  // ── 本地路径执行失败（不是准入拒绝；列进来归因才完整）──────────────────────────
  kL1IndexRejectDriverLaunch,    // 内核启动/回抄失败（可能已部分入队 → 绝不转发）

  // 哨兵 = 原因总数（新原因加在这一行**之前**，数值只追加不改动）。
  kL1IndexRejectReasonCount,
};

// 原因名（与枚举同序；索引 = 枚举值）。越界返回 "unknown"。
inline const char* L1IndexRejectReasonName(int reason) {
  static const char* const kNames[] = {
      "null_handle",
      "null_pointer",
      "n_nonpositive",
      "zero_inc",
      "negative_inc",
      "stride_overflow",
      "device_mode",
      "stream",
      "ex_combo",
      "driver_launch",
  };
  if (reason < 0 || reason >= kL1IndexRejectReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

// ── 共享计数体（形态与 cublas_reduce_stats.h 逐字同款）──────────────────────────

struct L1IndexStats {
  std::mutex mutex;
  unsigned long long reject[kL1IndexRejectReasonCount] = {};
  unsigned long long local = 0;        // 准入通过、进入本地路径的总次数
  unsigned long long typed_local = 0;  // 其中 typed 族（I*amin × v1/v2/_64）
  unsigned long long ex_local = 0;     // 其中 IaminEx / IaminEx_64（同构组合）
  std::string summary;                 // 「name=count;...;local=N」一行摘要（缓存）
};

inline L1IndexStats& L1IndexStatsRef() {
  static L1IndexStats* stats = new L1IndexStats();
  return *stats;
}

// 重建摘要（调用方必须持锁）。
inline void RebuildL1IndexSummaryLocked(L1IndexStats* stats) {
  std::string out;
  for (int reason = 0; reason < kL1IndexRejectReasonCount; ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += L1IndexRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[reason]);
  }
  out += ";local=";
  out += std::to_string(stats->local);
  stats->summary = std::move(out);
}

// 记一次准入拒绝（reason 越界则丢弃 —— 防御，正常路径不会越界）。
// 任何异常都不许影响行为。
inline void NoteL1IndexReject(int reason) {
  if (reason < 0 || reason >= kL1IndexRejectReasonCount) {
    return;
  }
  try {
    L1IndexStats& stats = L1IndexStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[reason];
    RebuildL1IndexSummaryLocked(&stats);
  } catch (...) {
  }
}

// 族标识（local 计数分族）。
enum L1IndexFamily { kL1IndexFamTyped = 0, kL1IndexFamEx };

// 记一次准入通过（family 分族；local = 两族之和）。任何异常都不许影响行为。
inline void NoteL1IndexLocal(int family) {
  try {
    L1IndexStats& stats = L1IndexStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local;
    if (family == kL1IndexFamTyped) {
      ++stats.typed_local;
    } else if (family == kL1IndexFamEx) {
      ++stats.ex_local;
    }
    RebuildL1IndexSummaryLocked(&stats);
  } catch (...) {
  }
}

}  // namespace cublas
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_L1_INDEX_STATS_H_
