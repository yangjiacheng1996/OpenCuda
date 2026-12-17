// OpenCuda · cuDNN · RNN 家族（persistent RNN 引擎面）—— 准入计数存储 + 对外观测钩子
//（SA-0150 · T-cudnn-v1-xl-rnn）
//
// ── 这个文件负责什么 ──────────────────────────────────────────────────────────
//
//   * 4 个符号（cudnnBuildRNNDynamic = EP；cudnnRNNForward /
//     cudnnRNNBackwardData_v8 / cudnnRNNBackwardWeights_v8 = hybrid 可行但本批
//     未落地）的 id/钩子**保留但恒 0**（无强定义 → W 弱桩不经过准入计数；
//     对外钩子面不缩，工具引用不破 —— 沿 SA-0149 FusedOps / SA-0146 判例）；
//   * 本批**无强定义、无准入路径** → Note* 入口永不调用（结构保留作
//     append-only 契约；见 cudnn_rnn_stats.h 文件头）；
//   * 对外钩子 `opencuda_cudnn_rnn_*`（承载清单 hook_patterns `opencuda_cudnn_*`
//     已覆盖；只读计数，绝不影响转发行为与返回值）。
//
// ── 钩子命名（惯例申报，见 docs/reports/surface/SA-0150.md）───────────────────
//
//   逐符号：opencuda_cudnn_rnn_<sym>_local_count / _forward_count / _fail_count /
//           _admit_reject_count(int reason)
//   全局：  opencuda_cudnn_rnn_admit_reset_stats / _admit_reject_summary(int sym)
//   <sym> ∈ {build_dyn, fwd, bwd_data, bwd_weights}

#include <mutex>
#include <string>

#include "libcudart/cudnn/cudnn_rnn_stats.h"

namespace opencuda {
namespace cudnn {
namespace rnn {
namespace {

struct RnnStats {
  std::mutex mutex;
  unsigned long long local[kSymCount] = {};
  unsigned long long forwarded[kSymCount] = {};
  unsigned long long fail[kSymCount] = {};
  unsigned long long reject[kSymCount][kRejectReasonCount] = {};
  std::string summary[kSymCount];
};

RnnStats& StatsRef() {
  static RnnStats* stats = new RnnStats();
  return *stats;
}

void RebuildSummaryLocked(RnnStats* stats, int sym) {
  std::string out;
  for (int reason = 0; reason < kRejectReasonCount; ++reason) {
    if (stats->reject[sym][reason] == 0) {
      continue;  // 摘要只列非零（短）。
    }
    if (!out.empty()) {
      out += ';';
    }
    out += RnnRejectReasonName(reason);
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

const char* RnnSymbolName(int sym) {
  switch (sym) {
    case kSymBuildDyn: return "cudnnBuildRNNDynamic";
    case kSymFwd: return "cudnnRNNForward";
    case kSymBwdData: return "cudnnRNNBackwardData_v8";
    case kSymBwdWeights: return "cudnnRNNBackwardWeights_v8";
    default: return "?";
  }
}

const char* RnnRejectReasonName(int reason) {
  switch (reason) {
    case kRejectEpExit: return "ep_exit";
    // SA-0151 追加（与枚举顺序一致；只追加）。
    case 1: return "null_handle";
    case 2: return "null_pointer";
    case 3: return "desc_getter";
    case 4: return "form";
    case 5: return "data_type";
    case 6: return "layout";
    case 7: return "shape";
    case 8: return "dropout";
    case 9: return "seq_lens";
    case 10: return "workspace";
    case 11: return "weight_layout";
    case 12: return "launch_no_context";
    // SA-0152 追加（与枚举顺序一致；只追加）。
    case 13: return "reserve_cap";
    case 14: return "reserve_invalid";
    default: return "?";
  }
}

void RnnNoteLocal(int sym) {
  if (sym < 0 || sym >= kSymCount) return;
  try {
    RnnStats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local[sym];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

void RnnNoteForwarded(int sym) {
  if (sym < 0 || sym >= kSymCount) return;
  try {
    RnnStats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.forwarded[sym];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

void RnnNoteFail(int sym) {
  if (sym < 0 || sym >= kSymCount) return;
  try {
    RnnStats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.fail[sym];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

void RnnNoteReject(int sym, int reason) {
  if (sym < 0 || sym >= kSymCount) return;
  if (reason < 0 || reason >= kRejectReasonCount) return;
  try {
    RnnStats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[sym][reason];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

}  // namespace rnn
}  // namespace cudnn
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// 对外钩子（extern "C"；承载清单 hook_patterns 已覆盖）
// ════════════════════════════════════════════════════════════════════════════
namespace {

using namespace opencuda::cudnn::rnn;

unsigned long long RnnGetLocal(int sym) {
  RnnStats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local[sym];
}
unsigned long long RnnGetForwarded(int sym) {
  RnnStats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.forwarded[sym];
}
unsigned long long RnnGetFail(int sym) {
  RnnStats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.fail[sym];
}
unsigned long long RnnGetReject(int sym, int reason) {
  if (sym < 0 || sym >= kSymCount) return 0;
  if (reason < 0 || reason >= kRejectReasonCount) return 0;
  RnnStats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[sym][reason];
}

// 逐符号钩子生成宏（SYM_ENUM / SYM_NAME 拼接钩子名）。
// ⚠️ 每个函数名的 ## 链必须在**同一逻辑行**（断行会让 ## 只粘一半 —— B1/B2/C1/D1/C2b/STF/FusedOps 同款坑）。
#define OPENCUDA_RNN_DEFINE_SYM_HOOKS(SYM_ENUM, SYM_NAME)                       \
  extern "C" unsigned long long                                                 \
  opencuda_cudnn_rnn_##SYM_NAME##_local_count(void) {                           \
    return RnnGetLocal(SYM_ENUM);                                               \
  }                                                                             \
  extern "C" unsigned long long                                                 \
  opencuda_cudnn_rnn_##SYM_NAME##_forward_count(void) {                         \
    return RnnGetForwarded(SYM_ENUM);                                           \
  }                                                                             \
  extern "C" unsigned long long                                                 \
  opencuda_cudnn_rnn_##SYM_NAME##_fail_count(void) {                            \
    return RnnGetFail(SYM_ENUM);                                                \
  }                                                                             \
  extern "C" unsigned long long                                                 \
  opencuda_cudnn_rnn_##SYM_NAME##_admit_reject_count(int reason) {              \
    return RnnGetReject(SYM_ENUM, reason);                                      \
  }

OPENCUDA_RNN_DEFINE_SYM_HOOKS(kSymBuildDyn, build_dyn)
OPENCUDA_RNN_DEFINE_SYM_HOOKS(kSymFwd, fwd)
OPENCUDA_RNN_DEFINE_SYM_HOOKS(kSymBwdData, bwd_data)
OPENCUDA_RNN_DEFINE_SYM_HOOKS(kSymBwdWeights, bwd_weights)

#undef OPENCUDA_RNN_DEFINE_SYM_HOOKS

// 清空全部计数与摘要（单测/差分每个用例开始前调用，保证互不干扰）。
extern "C" void opencuda_cudnn_rnn_admit_reset_stats(void) {
  RnnStats& stats = StatsRef();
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
extern "C" const char* opencuda_cudnn_rnn_admit_reject_summary(int sym) {
  if (sym < 0 || sym >= kSymCount) {
    return "";
  }
  RnnStats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary[sym].c_str();
}

}  // namespace
