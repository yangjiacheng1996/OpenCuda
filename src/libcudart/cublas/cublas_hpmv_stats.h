// OpenCuda · cuBLAS · hermitian packed matvec 族（Chpmv/Zhpmv）准入（admission）
// 拒绝的 per-reason 计数（纯观测 · SA-0117）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0117 给 (Chpmv|Zhpmv) × {v1 base, _v2, _v2_64}（6 个）加强定义：
//   * 全部 6 个 = 本地路径（hpmv 内核：packed 布局 + hermitian 补全 + 对角实部 +
//     alpha/beta 短状态机 —— 探针钉死，见 hpmv_kernel.cu 头注）；
//   * 容差口径（gemm 先例：matvec 累加序天然实现相关）：官方逐位确定（det 探针）
//     但序净室不可复刻 → 本地内核固定序，与官方容差对照（fp32 rtol=1e-5 /
//     fp64 rtol=1e-10，探针实测裕量 ≥35×）；跨运行自洽（同输入逐位一致）。
//   与 SA-0097/0105/0111/0112/0113/0114 同款动机：「自研路径为什么没被走到」只能
//   推断为准入转发、无法定位是哪条判据拒的 → 每条判据一个计数器。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响**准入判定、转发行为与返回值；
//   * 每条判据一个计数器：拒绝即对应计数 +1，放行不计（准入通过单独计入 local；
//     c32 / c64 两族各一个 local 计数 —— 单测的路由证明）。
//
// ── 枚举的稳定性（对外契约，与 cublas_reduce_stats.h 同款）───────────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 kHpmvRejectReasonCount 之前；
//   * 外部工具用 opencuda_cublas_hpmv_reject_count(int) 按数值取计数，
//     用 opencuda_cublas_hpmv_reject_summary() 拿「名字=数值」的一行摘要。
//
// ── 枚举顺序 = 检查顺序（首个拒绝即计数，短路语义）──────────────────────────────
//
//   null_handle → null_pointer → n_nonpositive → zero_inc → negative_inc →
//   stride_overflow → uplo_invalid → device_mode → stream → driver_launch
//
//   ⚠ driver_launch 不是「准入拒绝」而是「本地路径执行失败」（入队/启动中途）：
//   启动失败可能已部分入队 → 绝不转发。列进同一套计数器只为归因完整。
//
// ── 官方行为锚点（2026-12-10 实测，~/sa0117/probe/）────────────────────────────
//
//   * NULL handle（仅 v2）：沿 amax/amin 先例 rc=1（NOT_INITIALIZED）→ 转发
//     （hpmv 未单独探 NULL handle —— 同族先例，不重复毒化探针）。
//   * NULL AP/x/y：沿同族先例转发（官方自己面对），不进共享测试（§9.2.1#3）。
//   * n = 0：官方 rc=0 no-op（n0 探针实证：y 不变）→ 转发。
//   * incx/incy = 0 / < 0：**未探**（负步长官方「跨度内反向」约定 —— negstride
//     探针实证 y=[(0,0)(0,0)(4,0)] 与 SA-0111 copy 同款，但族内语义未全谱钉死）
//     → 统一转发（不赌弱证据；§11.4「定不了就停下来」的工程化落地）。
//   * uplo 非法（如 2）：官方 **XERBLA 报错 + 进程崩溃**（uplo_bad 探针实证：
//     "On entry to CHPMV parameter number 1 had an illegal value" 后段错误）
//     → **毒化路径**：转发（官方自己面对），不进共享测试（红线 D）。
//   * DEVICE 指针模式：官方 DEVICE 模式工作正确（pmode_dev 探针：y 正确）——
//     沿 SA-0113 d3 政策**一律转发**（保证逐位忠实，不为单符号开模式分叉）。
//   * v1 legacy：官方 v1 毒化共享进程堆（SA-0111/0112/0113/0114 复核成立）→
//     单测不调官方 v1，用 CPU 参照（容差口径）；本实现 v1 本地路径 = 内核异步
//     （v1 非主机同步 —— SA-0111 v1sync2 先例）。

#ifndef OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_HPMV_STATS_H_
#define OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_HPMV_STATS_H_

#include <mutex>
#include <string>

namespace opencuda {
namespace cublas {

// 哨兵：「还没记下任何原因」（准入通过或外部传错）。
constexpr int kHpmvRejectNone = -1;

// 准入拒绝原因（顺序 = 检查顺序；只追加不改动 —— 见文件头）。
enum HpmvRejectReason {
  kHpmvRejectNullHandle = 0,  // v2 handle == nullptr（v1 无 handle 参数）
  kHpmvRejectNullPointer,     // AP / x / y 任一为 nullptr（n > 0 时）
  kHpmvRejectNonPositiveN,    // n <= 0（官方 rc=0 no-op）
  kHpmvRejectZeroInc,         // incx / incy == 0（未探 quirk → 转发）
  kHpmvRejectNegativeInc,     // incx / incy < 0（官方跨度内反向 → 转发不赌）
  kHpmvRejectStrideOverflow,  // 跨度/字节总量溢出 size_t
  kHpmvRejectUploInvalid,     // uplo ∉ {L, U}（官方 XERBLA + 崩溃 → 转发）
  kHpmvRejectDeviceMode,      // DEVICE 指针模式（SA-0113 d3 政策：一律转发）
  kHpmvRejectStream,          // v2 公开 getter 读不到 stream
  kHpmvRejectDriverLaunch,    // 内核启动失败（可能已部分入队 → 绝不转发）

  // 哨兵 = 原因总数（新原因加在这一行**之前**，数值只追加不改动）。
  kHpmvRejectReasonCount,
};

// 原因名（与枚举同序；索引 = 枚举值）。越界返回 "unknown"。
inline const char* HpmvRejectReasonName(int reason) {
  static const char* const kNames[] = {
      "null_handle",
      "null_pointer",
      "n_nonpositive",
      "zero_inc",
      "negative_inc",
      "stride_overflow",
      "uplo_invalid",
      "device_mode",
      "stream",
      "driver_launch",
  };
  if (reason < 0 || reason >= kHpmvRejectReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

// ── 共享计数体（形态与 cublas_reduce_stats.h 同款）──────────────────────────────

struct HpmvStats {
  std::mutex mutex;
  unsigned long long reject[kHpmvRejectReasonCount] = {};
  unsigned long long local = 0;     // 准入通过、进入本地路径的总次数
  unsigned long long c32_local = 0;  // 其中 Chpmv 族（v1/v2/_64）
  unsigned long long c64_local = 0;  // 其中 Zhpmv 族（v1/v2/_64）
  std::string summary;               // 「name=count;...;local=N」一行摘要（缓存）
};

inline HpmvStats& HpmvStatsRef() {
  static HpmvStats* stats = new HpmvStats();
  return *stats;
}

// 重建摘要（调用方必须持锁）。
inline void RebuildHpmvSummaryLocked(HpmvStats* stats) {
  std::string out;
  for (int reason = 0; reason < kHpmvRejectReasonCount; ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += HpmvRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[reason]);
  }
  out += ";local=";
  out += std::to_string(stats->local);
  stats->summary = std::move(out);
}

// 记一次准入拒绝（reason 越界则丢弃 —— 防御，正常路径不会越界）。
inline void NoteHpmvReject(int reason) {
  if (reason < 0 || reason >= kHpmvRejectReasonCount) {
    return;
  }
  try {
    HpmvStats& stats = HpmvStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[reason];
    RebuildHpmvSummaryLocked(&stats);
  } catch (...) {
  }
}

// 族标识（local 计数分族）。
enum HpmvFamily { kHpmvFamC32 = 0, kHpmvFamC64 };

// 记一次准入通过（family 分族；local = 两族之和）。任何异常都不许影响行为。
inline void NoteHpmvLocal(int family) {
  try {
    HpmvStats& stats = HpmvStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local;
    if (family == kHpmvFamC32) {
      ++stats.c32_local;
    } else {
      ++stats.c64_local;
    }
    RebuildHpmvSummaryLocked(&stats);
  } catch (...) {
  }
}

}  // namespace cublas
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_HPMV_STATS_H_
