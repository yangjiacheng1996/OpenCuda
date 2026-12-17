// OpenCuda · cuDNN · legacy CTC 损失族 —— 准入计数存储 + 对外观测钩子
//（SA-0148 · T-cudnn-v1-xl-ctc）
//
// ── 这个文件负责什么 ──────────────────────────────────────────────────────────
//
//   * 2 个 hybrid 符号（cudnnCTCLoss / cudnnCTCLoss_v8）的 per-reason 拒绝计数
//     + local/forwarded/fail 计数（堆上单例 + 互斥量；多线程框架下不撕裂）；
//   * 对外钩子 `opencuda_cudnn_ctc_*`（承载清单 hook_patterns `opencuda_cudnn_*`
//     已覆盖；只读计数，绝不影响准入判定、转发行为与返回值）。
//
// ── 钩子命名（惯例申报，见 docs/reports/surface/SA-0148.md）───────────────────
//
//   逐符号：opencuda_cudnn_ctc_<sym>_local_count / _forward_count / _fail_count /
//           _admit_reject_count(int reason)
//   全局：  opencuda_cudnn_ctc_admit_reset_stats / _admit_reject_summary(int sym)
//   <sym> ∈ {loss, loss_v8}

#include <cuda_runtime_api.h>

#include <mutex>
#include <string>

#include "libcudart/cudnn/cudnn_ctc_admit_stats.h"

namespace opencuda {
namespace cudnn {
namespace ctc {
namespace {

struct CtcStats {
  std::mutex mutex;
  unsigned long long local[kSymCount] = {};
  unsigned long long forwarded[kSymCount] = {};
  unsigned long long fail[kSymCount] = {};
  unsigned long long reject[kSymCount][kRejectReasonCount] = {};
  std::string summary[kSymCount];
};

CtcStats& StatsRef() {
  static CtcStats* stats = new CtcStats();
  return *stats;
}

void RebuildSummaryLocked(CtcStats* stats, int sym) {
  std::string out;
  for (int reason = 0; reason < kRejectReasonCount; ++reason) {
    if (stats->reject[sym][reason] == 0) {
      continue;  // 摘要只列非零（短）。
    }
    if (!out.empty()) {
      out += ';';
    }
    out += CtcRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[sym][reason]);
  }
  out += ";local=";
  out += std::to_string(stats->local[sym]);
  out += ";forwarded=";
  out += std::to_string(stats->forwarded[sym]);
  out += ";fail=";
  out += std::to_string(stats->fail[sym]);
  stats->summary[sym] = std::move(out);
}

}  // namespace

const char* CtcSymbolName(int sym) {
  switch (sym) {
    case kSymCtcLoss: return "cudnnCTCLoss";
    case kSymCtcLossV8: return "cudnnCTCLoss_v8";
    default: return "?";
  }
}

const char* CtcRejectReasonName(int reason) {
  switch (reason) {
    case kRejectNullHandle: return "null_handle";
    case kRejectNullPointer: return "null_pointer";
    case kRejectDescGetter: return "desc_getter";
    case kRejectDataType: return "data_type";
    case kRejectRank: return "rank";
    case kRejectLayout: return "layout";
    case kRejectCompType: return "comp_type";
    case kRejectNormMode: return "norm_mode";
    case kRejectAlgo: return "algo";
    case kRejectShape: return "shape";
    case kRejectLabels: return "labels";
    case kRejectOob: return "oob";
    case kRejectGradPair: return "grad_pair";
    case kRejectWorkspace: return "workspace";
    case kRejectLaunchNoContext: return "launch_no_context";
    case kRejectLaunchFail: return "launch_fail";
    default: return "?";
  }
}

void CtcNoteLocal(int sym) {
  if (sym < 0 || sym >= kSymCount) return;
  try {
    CtcStats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local[sym];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

void CtcNoteForwarded(int sym) {
  if (sym < 0 || sym >= kSymCount) return;
  try {
    CtcStats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.forwarded[sym];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

void CtcNoteFail(int sym) {
  if (sym < 0 || sym >= kSymCount) return;
  try {
    CtcStats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.fail[sym];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

void CtcNoteReject(int sym, int reason) {
  if (sym < 0 || sym >= kSymCount) return;
  if (reason < 0 || reason >= kRejectReasonCount) return;
  try {
    CtcStats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[sym][reason];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

}  // namespace ctc
}  // namespace cudnn
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// 对外钩子（extern "C"；承载清单 hook_patterns 已覆盖）
// ════════════════════════════════════════════════════════════════════════════
namespace {

using namespace opencuda::cudnn::ctc;

unsigned long long CtcGetLocal(int sym) {
  CtcStats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local[sym];
}
unsigned long long CtcGetForwarded(int sym) {
  CtcStats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.forwarded[sym];
}
unsigned long long CtcGetFail(int sym) {
  CtcStats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.fail[sym];
}
unsigned long long CtcGetReject(int sym, int reason) {
  if (sym < 0 || sym >= kSymCount) return 0;
  if (reason < 0 || reason >= kRejectReasonCount) return 0;
  CtcStats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[sym][reason];
}

// 逐符号钩子生成宏（SYM_ENUM / SYM_NAME 拼接钩子名）。
// ⚠️ 每个函数名的 ## 链必须在**同一逻辑行**（断行会让 ## 只粘一半 —— B1/B2/C1/D1/C2b/STF/MHA 同款坑）。
#define OPENCUDA_CTC_DEFINE_SYM_HOOKS(SYM_ENUM, SYM_NAME)                      \
  extern "C" unsigned long long                                                \
  opencuda_cudnn_ctc_##SYM_NAME##_local_count(void) {                         \
    return CtcGetLocal(SYM_ENUM);                                              \
  }                                                                            \
  extern "C" unsigned long long                                                \
  opencuda_cudnn_ctc_##SYM_NAME##_forward_count(void) {                       \
    return CtcGetForwarded(SYM_ENUM);                                          \
  }                                                                            \
  extern "C" unsigned long long                                                \
  opencuda_cudnn_ctc_##SYM_NAME##_fail_count(void) {                          \
    return CtcGetFail(SYM_ENUM);                                               \
  }                                                                            \
  extern "C" unsigned long long                                                \
  opencuda_cudnn_ctc_##SYM_NAME##_admit_reject_count(int reason) {            \
    return CtcGetReject(SYM_ENUM, reason);                                     \
  }

OPENCUDA_CTC_DEFINE_SYM_HOOKS(kSymCtcLoss, loss)
OPENCUDA_CTC_DEFINE_SYM_HOOKS(kSymCtcLossV8, loss_v8)

#undef OPENCUDA_CTC_DEFINE_SYM_HOOKS

// 清空全部计数与摘要（单测/差分每个用例开始前调用，保证互不干扰）。
extern "C" void opencuda_cudnn_ctc_admit_reset_stats(void) {
  CtcStats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int sym = 0; sym < kSymCount; ++sym) {
    stats.local[sym] = 0;
    stats.forwarded[sym] = 0;
    stats.fail[sym] = 0;
    for (int reason = 0; reason < kRejectReasonCount; ++reason) {
      stats.reject[sym][reason] = 0;
    }
    stats.summary[sym].clear();
  }
}

// 某符号的一行摘要（「name=count;...;local=N;forwarded=N;fail=N」）。
// 返回内部缓冲的指针：调用方不得保存，也不得跨线程使用（下一次计数会覆盖它）。
extern "C" const char* opencuda_cudnn_ctc_admit_reject_summary(int sym) {
  if (sym < 0 || sym >= kSymCount) {
    return "";
  }
  CtcStats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary[sym].c_str();
}

}  // namespace