// OpenCuda · cuBLAS · rot 族准入（admission）拒绝的 per-reason 计数（纯观测 · SA-0113）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0113 给 (S|D|C|Cs|Z|Zd)(rot|rotg|rotm|rotmg) 及 _v2/_v2_64/v1/Ex 变体
//   （full_surface 实核 42 个）加强定义：本地路径 = rot/rotm 元素级内核 +
//   rotg/rotmg 标量公式（主机计算 / 设备内核）；其余转发官方。与 SA-0097/0105/
//   0111/0112 同款动机：「自研路径为什么没被走到」只能推断为准入转发、无法定位
//   是哪条判据拒的 → 每条判据一个计数器。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响** rot 族的准入判定、转发行为与返回值；
//   * 每条判据一个计数器：拒绝即对应计数 +1，放行不计（准入通过单独计入 local；
//     rot / rotg / rotm / rotmg 四族各一个 local 计数 —— 单测的路由证明）。
//
// ── 枚举的稳定性（对外契约，与 cublas_axpy_scal_stats.h 同款）───────────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 kRotRejectReasonCount 之前；
//   * 外部工具用 opencuda_cublas_rot_reject_count(int) 按数值取计数，
//     用 opencuda_cublas_rot_reject_summary() 拿「名字=数值」的一行摘要。
//
// ── 枚举顺序 = 检查顺序（首个拒绝即计数，短路语义）──────────────────────────────
//
//   null_handle → null_pointer → null_cs → n_nonpositive → zero_inc →
//   stride_overflow → device_mode → stream → nonfinite_scalar → ex_combo →
//   driver_launch
//
//   ⚠ driver_launch 不是「准入拒绝」而是「本地路径执行失败」（入队/启动中途）：
//   启动失败可能已部分入队 → 绝不转发。列进同一套计数器只为归因完整。
//
// ── 官方行为锚点（2026-12-09 实测，~/sa0113/probe/）────────────────────────────
//
//   * NULL handle（仅 v2）：官方 rc=1（NOT_INITIALIZED），健康 → 转发。
//   * NULL x/y（n>0）：官方 rc=0 但**毒化上下文**（SA-0112 同款）→ 转发。
//   * NULL c/s（rot）：HOST 模式官方**段错误**（rotsem cfg1 实证）→ 转发。
//   * NULL param（rotm）/ NULL a/b/c/s（rotg）/ NULL d1..（rotmg）：见 degen 探针。
//   * n ≤ 0：官方 rc=0 no-op，健康 → 转发。
//   * inc = 0：官方 rc=0 奇特性（同 SA-0111/0112）→ 转发。
//   * c/s/param/标量 跟随 handle 指针模式：HOST（默认）→ 主机指针；DEVICE → 设备
//     指针（rotsem/rotgsem 探针实证；错误组合 = 段错误/毒化 → 转发官方自己面对）。
//   * rotg 标量非有限（inf/nan）：官方产出 NaN/Inf 图谱（rotg 探针）→ 转发。
//   * rotmg d1=inf：官方**挂起**（不返回 —— rotmg 探针 timeout 120s 实证）→ 转发。
//   * Ex 同构组合 → 与 typed 逐位一致（ex 探针）→ 复用 typed 内核；其余 → 转发。

#ifndef OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_ROT_STATS_H_
#define OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_ROT_STATS_H_

#include <mutex>
#include <string>

namespace opencuda {
namespace cublas {

// 哨兵：「还没记下任何原因」（准入通过或外部传错）。
constexpr int kRotRejectNone = -1;

// 准入拒绝原因（顺序 = 检查顺序；只追加不改动 —— 见文件头）。
enum RotRejectReason {
  // ── 空指针类（交给官方：官方对 NULL handle 回 NOT_INITIALIZED、对 NULL 数据指针
  //    rc=0 但毒化上下文、对 NULL c/s 段错误 —— 全部必须转发，官方自己面对）──
  kRotRejectNullHandle = 0,  // v2 handle == nullptr（v1 无 handle 参数）
  kRotRejectNullPointer,     // x / y（rot/rotm）任一为 nullptr（n > 0 时）
  kRotRejectNullCs,          // c / s（rot）/ param（rotm）/ a,b,c,s（rotg）/
                             // d1,d2,x1,y1,param（rotmg）任一为 nullptr

  // ── 维度 / 步长（官方对 n ≤ 0 回 rc=0 no-op；inc=0 是奇特性 —— 语义由官方定义）──
  kRotRejectNonPositiveN,    // n <= 0
  kRotRejectZeroInc,         // incx == 0 || incy == 0

  // ── 溢出（(n-1)·|inc| 或 ×元素大小 放不进 size_t → 本地无法表达 → 转发）─────────
  kRotRejectStrideOverflow,

  // ── DEVICE 指针模式（rot/rotg 的官方 device kernel 舍入与 host 模式差 ±1 LSB ——
  //    2026-12-09 probe 实证：rot Crot y[2].im、rotg ~1e-300 的 r/s 在 HOST/DEVICE
  //    两模式下官方自身就不一致；净室不可复刻 → DEVICE 模式一律转发官方，保证逐位
  //    忠实。HOST 模式（默认、绝大多数）仍走本地内核/公式。）──────────────────────
  kRotRejectDeviceMode,

  // ── 流（v2 公开 getter 读不到 handle 的 stream / 指针模式 → 无法定序 → 转发）──
  kRotRejectStream,

  // ── 标量非有限（rotg 主机路径：a/b 含 inf/nan → 官方产 NaN/Inf 图谱（探针
  //    rotg 实证），本地公式不覆盖该域 → 转发，官方自己面对）─────────────────────
  kRotRejectNonFiniteScalar,

  // ── Ex 组合（非同款 → 官方回 NOT_SUPPORTED(15) 或语义不可复用 → 转发）──────────
  kRotRejectExCombo,

  // ── 本地路径执行失败（不是准入拒绝；列进来归因才完整）──────────────────────────
  kRotRejectDriverLaunch,    // 内核启动失败（可能已部分入队 → 绝不转发）

  // 哨兵 = 原因总数（新原因加在这一行**之前**，数值只追加不改动）。
  kRotRejectReasonCount,
};

// 原因名（与枚举同序；索引 = 枚举值）。越界返回 "unknown"。
inline const char* RotRejectReasonName(int reason) {
  static const char* const kNames[] = {
      "null_handle",
      "null_pointer",
      "null_cs",
      "n_nonpositive",
      "zero_inc",
      "stride_overflow",
      "device_mode",
      "stream",
      "nonfinite_scalar",
      "ex_combo",
      "driver_launch",
  };
  if (reason < 0 || reason >= kRotRejectReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

// ── 共享计数体（形态与 cublas_axpy_scal_stats.h 逐字同款）──────────────────────

struct RotStats {
  std::mutex mutex;
  unsigned long long reject[kRotRejectReasonCount] = {};
  unsigned long long local = 0;          // 准入通过、进入本地路径的总次数
  unsigned long long rot_local = 0;      // 其中 rot 族（含 v1/v2/_64/Ex）
  unsigned long long rotg_local = 0;     // 其中 rotg 族
  unsigned long long rotm_local = 0;     // 其中 rotm 族
  unsigned long long rotmg_local = 0;    // 其中 rotmg 族
  std::string summary;                   // 「name=count;...;local=N」一行摘要（缓存）
};

inline RotStats& RotStatsRef() {
  static RotStats* stats = new RotStats();
  return *stats;
}

// 重建摘要（调用方必须持锁）。
inline void RebuildRotSummaryLocked(RotStats* stats) {
  std::string out;
  for (int reason = 0; reason < kRotRejectReasonCount; ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += RotRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[reason]);
  }
  out += ";local=";
  out += std::to_string(stats->local);
  stats->summary = std::move(out);
}

// 记一次准入拒绝（reason 越界则丢弃 —— 防御，正常路径不会越界）。
// 任何异常都不许影响 rot 入口的行为。
inline void NoteRotReject(int reason) {
  if (reason < 0 || reason >= kRotRejectReasonCount) {
    return;
  }
  try {
    RotStats& stats = RotStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[reason];
    RebuildRotSummaryLocked(&stats);
  } catch (...) {
  }
}

// 族标识（local 计数分族）。
enum RotFamily { kRotFamRot = 0, kRotFamRotg, kRotFamRotm, kRotFamRotmg };

// 记一次准入通过（family 分族；local = 四族之和）。任何异常都不许影响行为。
inline void NoteRotLocal(int family) {
  try {
    RotStats& stats = RotStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local;
    switch (family) {
      case kRotFamRot: ++stats.rot_local; break;
      case kRotFamRotg: ++stats.rotg_local; break;
      case kRotFamRotm: ++stats.rotm_local; break;
      case kRotFamRotmg: ++stats.rotmg_local; break;
      default: break;
    }
    RebuildRotSummaryLocked(&stats);
  } catch (...) {
  }
}

}  // namespace cublas
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_ROT_STATS_H_
