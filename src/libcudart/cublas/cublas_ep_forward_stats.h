// OpenCuda · cuBLAS · **EP 出口**（按设计转发）族的 per-reason 计数（纯观测 · SA-0117）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0117 给以下 20 个符号加强定义（**全部 = 按设计转发，EP 出口**）：
//   * typed asum 12：(Sasum|Dasum|Scasum|Dzasum) × {v1 base, _v2, _v2_64}；
//   * Ex untyped 8：AsumEx{,_64} + DotEx{,_64} + DotcEx{,_64} + Nrm2Ex{,_64}。
//
//   **EP 判定证据**（2026-12-10，~/sa0117/probe/ + SA-0114 先例）：
//   * asum = sum|x| 的官方累加序**净室不可复刻**：判别输入（全尾数熵）+ 候选空间
//     （顺序/树/条带 k∈{2..256}/分块/wide/vec4）在**所有 n 上无一候选全命中**
//     （best stripe128 = 46/48 n —— 结构按 n 变化，= SA-0114 dot/nrm2 同款签名：
//     「序固定（det 探针逐位确定）≠ 序可复刻」）；复数判据已钉死 = **L1
//     （|re|+|im|）**（cplxjudge 探针 x0=(3,4)→7，非 hypot=5）—— 记录在案供
//     未来复刻批用，但累加结构不透明 → 不硬做、不猜、不伪 T。
//   * AsumEx/DotEx/DotcEx/Nrm2Ex 同构组合与 typed **逐位一致**（exfam 探针
//     bitwise=1）→ typed EP 结论（SA-0114 dot/nrm2 + 本批 asum）**自动传导**到 Ex。
//   * 任务书 §六 PM 预声明：「asum/dot/nrm2 Ex 若累加序不透明，诚实 EP，
//     不硬做、不猜、不伪 T」→ 本文件 = 该裁决的落地。
//
//   强定义存在（binding W→T）但一律转发官方（行为与弱桩等价 + 钩子可观测 +
//   证据落盘）。计数 = 「EP 转发被走到」的次数（路由证明：单测断言 Δ）。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响**转发行为与返回值；
//   * 每个 EP 族一个计数器（asum / dot / nrm2 —— Ex 按族归类）。
//
// ── 枚举的稳定性（对外契约）────────────────────────────────────────────────────
//
//   * 数值**只追加不改动**：新 EP 族加在 kEpForwardReasonCount 之前；
//   * 外部工具用 opencuda_cublas_ep_forward_count(int) 按数值取计数。
//
// ── 官方行为锚点（2026-12-10 实测，~/sa0117/probe/）────────────────────────────
//
//   * AsumEx 复数类型（C_32F/C_64F）官方 **rc=15**（asumex32c/64c 探针：typed
//     Scasum/Dzasum rc=0 但 Ex 复数不支持）→ 转发（官方自己面对）；
//   * DotEx/Nrm2Ex/AsumEx R_16F 官方 rc=15（与 IamaxEx half rc=0 **不同** ——
//     Ex 族准入面逐符号钉死，SA-0113 坑#6「rc=0 ≠ 支持」同款纪律）；
//   * DotEx/Nrm2Ex 未知 xType 官方 rc=7（INVALID_VALUE）；AsumEx/CopyEx rc=15；
//   * 全部 → 转发（EP 出口不做准入分派 —— 纯转发，官方自己面对一切）。

#ifndef OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_EP_FORWARD_STATS_H_
#define OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_EP_FORWARD_STATS_H_

#include <mutex>
#include <string>

namespace opencuda {
namespace cublas {

// EP 转发族（计数分族；数值只追加不改动）。
enum EpForwardReason {
  kEpForwardAsum = 0,  // typed asum 12 + AsumEx{,_64} 2 = 14
  kEpForwardDot,       // DotEx{,_64} + DotcEx{,_64} = 4
  kEpForwardNrm2,      // Nrm2Ex{,_64} = 2

  // 哨兵 = 族总数（新族加在这一行**之前**）。
  kEpForwardReasonCount,
};

// 族名（与枚举同序）。越界返回 "unknown"。
inline const char* EpForwardReasonName(int reason) {
  static const char* const kNames[] = {
      "asum_ep",
      "dot_ep",
      "nrm2_ep",
  };
  if (reason < 0 || reason >= kEpForwardReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

// ── 共享计数体（形态与 cublas_reduce_stats.h 同款）──────────────────────────────

struct EpForwardStats {
  std::mutex mutex;
  unsigned long long count[kEpForwardReasonCount] = {};
  unsigned long long total = 0;  // 三族之和
  std::string summary;           // 「name=count;...;total=N」一行摘要（缓存）
};

inline EpForwardStats& EpForwardStatsRef() {
  static EpForwardStats* stats = new EpForwardStats();
  return *stats;
}

// 重建摘要（调用方必须持锁）。
inline void RebuildEpForwardSummaryLocked(EpForwardStats* stats) {
  std::string out;
  for (int reason = 0; reason < kEpForwardReasonCount; ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += EpForwardReasonName(reason);
    out += '=';
    out += std::to_string(stats->count[reason]);
  }
  out += ";total=";
  out += std::to_string(stats->total);
  stats->summary = std::move(out);
}

// 记一次 EP 转发（reason 越界则丢弃 —— 防御）。任何异常都不许影响行为。
inline void NoteEpForward(int reason) {
  if (reason < 0 || reason >= kEpForwardReasonCount) {
    return;
  }
  try {
    EpForwardStats& stats = EpForwardStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.count[reason];
    ++stats.total;
    RebuildEpForwardSummaryLocked(&stats);
  } catch (...) {
  }
}

}  // namespace cublas
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_EP_FORWARD_STATS_H_
