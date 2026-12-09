// OpenCuda · cuBLAS · 归约族（dot/nrm2/amax）准入（admission）拒绝的 per-reason 计数
// （纯观测 · SA-0114）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0114 给 (S|D)dot + (C|Z)(dotc|dotu) + (S|D|Sc|Dz)nrm2 + I(samax|damax|
//   camax|zamax) + IamaxEx{,_64}（full_surface 实核 44 个）加强定义：
//   * amax 族 14 个 = 本地路径（比较归约内核：实数 max|x| / 复数 max hypot，
//     tie→首个，NaN 跳过，1-based 索引 —— 探针钉死，见 reduce_kernel.cu 头注）；
//   * dot 18 + nrm2 12 = **按设计转发**（EP 出口）：官方浮点累加结构按 n 分档、
//     kernel dispatch 不透明 —— 判别输入 + 候选空间 v2（顺序/树/条带/分块/warp/
//     vec4/反转/wide/小 n 全枚举）在绝大多数 n 上 matchers=0（探针证据见交付报告）
//     → 净室不可复刻 → 强定义存在但一律转发官方（不硬做、不猜、不伪 T）。
//   与 SA-0097/0105/0111/0112/0113 同款动机：「自研路径为什么没被走到」只能
//   推断为准入转发、无法定位是哪条判据拒的 → 每条判据一个计数器。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响**归约族的准入判定、转发行为与返回值；
//   * 每条判据一个计数器：拒绝即对应计数 +1，放行不计（准入通过单独计入 local；
//     amax / ex 两族各一个 local 计数 —— 单测的路由证明）。
//
// ── 枚举的稳定性（对外契约，与 cublas_rot_stats.h 同款）───────────────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 kReduceRejectReasonCount 之前；
//   * 外部工具用 opencuda_cublas_reduce_reject_count(int) 按数值取计数，
//     用 opencuda_cublas_reduce_reject_summary() 拿「名字=数值」的一行摘要。
//
// ── 枚举顺序 = 检查顺序（首个拒绝即计数，短路语义）──────────────────────────────
//
//   null_handle → null_pointer → n_nonpositive → zero_inc → negative_inc →
//   stride_overflow → device_mode → stream → ex_combo → driver_launch
//
//   ⚠ driver_launch 不是「准入拒绝」而是「本地路径执行失败」（入队/启动/回抄中途）：
//   启动失败可能已部分入队 → 绝不转发。列进同一套计数器只为归因完整。
//
// ── 官方行为锚点（2026-12-09 实测，~/sa0114/probe/）────────────────────────────
//
//   * NULL handle（仅 v2）：官方 rc=1（NOT_INITIALIZED），健康 → 转发。
//   * NULL x（n>0）：官方 rc=11 但**毒化上下文**（degen_sdot_nullx 实证：后续调用
//     rc=13）；NULL result：官方**段错误**（degen_sdot_nullres 实证）→ 转发。
//   * n ≤ 0：官方 rc=0，dot/nrm2 写 0.0、amax 写 idx=0（degen 实证健康）→ 转发。
//   * inc = 0：官方奇特性（dot 重复读 x[0]；amax idx=0；degen 实证健康）→ 转发。
//   * inc < 0：官方 quirk（nrm2 写 0.0 —— 疑似 i·inc 负偏移越界读；amax idx=0
//     no-op；dot 标准约定但单证据弱）→ **统一转发**（不做越界读复刻）。
//   * DEVICE 指针模式：结果指针跟随模式（pmode 实证：amax 写设备缓冲）；dot 的
//     HOST/DEVICE 舍入探针一致（5a49bf73）但 nrm2 未钉 → 按 SA-0113 d3 政策
//     **DEVICE 一律转发**（保证逐位忠实）。
//   * IamaxEx 同构组合（R_32F/R_64F/C_32F/C_64F × {,_64}）→ 与 typed **逐位一致**
//     （ex 探针实证）→ 复用 typed 内核；R_16F/R_16BF 官方 rc=0（无 typed 对应，
//     本批不做 → 转发）；其余 xType → 官方 rc=15（NOT_SUPPORTED）→ 转发。
//   * v1 legacy：官方 v1 毒化共享进程堆（SA-0111/0112/0113 复核成立）→ 单测不调
//     官方 v1，用 CPU 参照；本实现 v1 本地路径 = 内核 + 同步回抄（v1 契约同步）。

#ifndef OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_REDUCE_STATS_H_
#define OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_REDUCE_STATS_H_

#include <mutex>
#include <string>

namespace opencuda {
namespace cublas {

// 哨兵：「还没记下任何原因」（准入通过或外部传错）。
constexpr int kReduceRejectNone = -1;

// 准入拒绝原因（顺序 = 检查顺序；只追加不改动 —— 见文件头）。
enum ReduceRejectReason {
  // ── 空指针类（交给官方：官方对 NULL handle 回 NOT_INITIALIZED、对 NULL 数据
  //    指针 rc=11 但毒化上下文、对 NULL result 段错误 —— 全部必须转发）─────────
  kReduceRejectNullHandle = 0,  // v2 handle == nullptr（v1 无 handle 参数）
  kReduceRejectNullPointer,     // x / result 任一为 nullptr（n > 0 时）

  // ── 维度 / 步长（官方对 n ≤ 0 / inc=0 / inc<0 各有 quirk —— 语义由官方定义）──
  kReduceRejectNonPositiveN,    // n <= 0（官方写 0.0 / idx=0）
  kReduceRejectZeroInc,         // inc == 0（官方奇特性：重复读首元素 / idx=0）
  kReduceRejectNegativeInc,     // inc < 0（官方 quirk：nrm2→0.0 / amax→idx=0）

  // ── 溢出（(n-1)·inc·元素大小 放不进 size_t → 本地无法表达 → 转发）────────────
  kReduceRejectStrideOverflow,

  // ── DEVICE 指针模式（结果指针跟随模式；SA-0113 d3 政策：一律转发官方，保证
  //    逐位忠实 —— nrm2 的 DEVICE 舍入未钉死，dot 虽探针一致也不单独开本地路径）──
  kReduceRejectDeviceMode,

  // ── 流（v2 公开 getter 读不到 handle 的 stream → 无法定序 → 转发）────────────
  kReduceRejectStream,

  // ── Ex 组合（非四个同构类型 → 官方 rc=15 或本批不做（R_16F/R_16BF）→ 转发）──
  kReduceRejectExCombo,

  // ── 本地路径执行失败（不是准入拒绝；列进来归因才完整）──────────────────────────
  kReduceRejectDriverLaunch,    // 内核启动/回抄失败（可能已部分入队 → 绝不转发）

  // 哨兵 = 原因总数（新原因加在这一行**之前**，数值只追加不改动）。
  kReduceRejectReasonCount,
};

// 原因名（与枚举同序；索引 = 枚举值）。越界返回 "unknown"。
inline const char* ReduceRejectReasonName(int reason) {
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
  if (reason < 0 || reason >= kReduceRejectReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

// ── 共享计数体（形态与 cublas_rot_stats.h 逐字同款）──────────────────────────────

struct ReduceStats {
  std::mutex mutex;
  unsigned long long reject[kReduceRejectReasonCount] = {};
  unsigned long long local = 0;       // 准入通过、进入本地路径的总次数
  unsigned long long amax_local = 0;  // 其中 amax 族（Isamax/Idamax/Icamax/Izamax
                                      //   × v1/v2/_64；本批本地实现的全部）
  unsigned long long ex_local = 0;    // 其中 IamaxEx / IamaxEx_64（同构组合）
  std::string summary;                // 「name=count;...;local=N」一行摘要（缓存）
};

inline ReduceStats& ReduceStatsRef() {
  static ReduceStats* stats = new ReduceStats();
  return *stats;
}

// 重建摘要（调用方必须持锁）。
inline void RebuildReduceSummaryLocked(ReduceStats* stats) {
  std::string out;
  for (int reason = 0; reason < kReduceRejectReasonCount; ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += ReduceRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[reason]);
  }
  out += ";local=";
  out += std::to_string(stats->local);
  stats->summary = std::move(out);
}

// 记一次准入拒绝（reason 越界则丢弃 —— 防御，正常路径不会越界）。
// 任何异常都不许影响归约入口的行为。
inline void NoteReduceReject(int reason) {
  if (reason < 0 || reason >= kReduceRejectReasonCount) {
    return;
  }
  try {
    ReduceStats& stats = ReduceStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[reason];
    RebuildReduceSummaryLocked(&stats);
  } catch (...) {
  }
}

// 族标识（local 计数分族）。
enum ReduceFamily { kReduceFamAmax = 0, kReduceFamEx };

// 记一次准入通过（family 分族；local = 两族之和）。任何异常都不许影响行为。
inline void NoteReduceLocal(int family) {
  try {
    ReduceStats& stats = ReduceStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local;
    if (family == kReduceFamAmax) {
      ++stats.amax_local;
    } else if (family == kReduceFamEx) {
      ++stats.ex_local;
    }
    RebuildReduceSummaryLocked(&stats);
  } catch (...) {
  }
}

}  // namespace cublas
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_REDUCE_STATS_H_