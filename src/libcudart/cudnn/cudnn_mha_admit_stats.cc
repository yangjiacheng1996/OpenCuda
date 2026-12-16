// OpenCuda · cuDNN · legacy MHA 族 —— 准入计数存储 + 对外观测钩子
//（SA-0147 · T-cudnn-v1-mha）
//
// ── 这个文件负责什么 ──────────────────────────────────────────────────────────
//
//   * 3 个 hybrid 符号（MHA fwd / bwdData / bwdWeights）的 per-reason 拒绝计数
//     + local/forwarded/fail 计数（堆上单例 + 互斥量；多线程框架下不撕裂）；
//   * 对外钩子 `opencuda_cudnn_mha_*`（承载清单 hook_patterns `opencuda_cudnn_*`
//     已覆盖；只读计数，绝不影响准入判定、转发行为与返回值）。
//
// ── 钩子命名（惯例申报，见 docs/reports/surface/SA-0147.md）───────────────────
//
//   逐符号：opencuda_cudnn_mha_<sym>_local_count / _forward_count / _fail_count /
//           _admit_reject_count(int reason)
//   全局：  opencuda_cudnn_mha_admit_reset_stats / _admit_reject_summary(int sym)
//   <sym> ∈ {fwd, bwd_data, bwd_weights}

#include <cuda_runtime_api.h>

#include <mutex>
#include <string>

#include "libcudart/cudnn/cudnn_mha_admit_stats.h"

namespace opencuda {
namespace cudnn {
namespace mha {
namespace {

struct MhaStats {
  std::mutex mutex;
  unsigned long long local[kSymCount] = {};
  unsigned long long forwarded[kSymCount] = {};
  unsigned long long fail[kSymCount] = {};
  unsigned long long reject[kSymCount][kRejectReasonCount] = {};
  std::string summary[kSymCount];
};

MhaStats& StatsRef() {
  static MhaStats* stats = new MhaStats();
  return *stats;
}

void RebuildSummaryLocked(MhaStats* stats, int sym) {
  std::string out;
  for (int reason = 0; reason < kRejectReasonCount; ++reason) {
    if (stats->reject[sym][reason] == 0) {
      continue;  // 摘要只列非零（短）。
    }
    if (!out.empty()) {
      out += ';';
    }
    out += MhaRejectReasonName(reason);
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

const char* MhaSymbolName(int sym) {
  switch (sym) {
    case kSymMhaFwd: return "cudnnMultiHeadAttnForward";
    case kSymMhaBwdData: return "cudnnMultiHeadAttnBackwardData";
    case kSymMhaBwdWeights: return "cudnnMultiHeadAttnBackwardWeights";
    default: return "?";
  }
}

const char* MhaRejectReasonName(int reason) {
  switch (reason) {
    case kRejectNullHandle: return "null_handle";
    case kRejectNullPointer: return "null_pointer";
    case kRejectDescGetter: return "desc_getter";
    case kRejectDataType: return "data_type";
    case kRejectComputeType: return "compute_type";
    case kRejectDropout: return "dropout";
    case kRejectBeam: return "beam";
    case kRejectCurrIdx: return "curr_idx";
    case kRejectShape: return "shape";
    case kRejectLayout: return "layout";
    case kRejectWindow: return "window";
    case kRejectSeqLen: return "seq_len";
    case kRejectWeightLayout: return "weight_layout";
    case kRejectWorkBudget: return "work_budget";
    case kRejectReserve: return "reserve";
    case kRejectLaunchNoContext: return "launch_no_context";
    case kRejectLaunchFail: return "launch_fail";
    default: return "?";
  }
}

void MhaNoteLocal(int sym) {
  if (sym < 0 || sym >= kSymCount) return;
  try {
    MhaStats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local[sym];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

void MhaNoteForwarded(int sym) {
  if (sym < 0 || sym >= kSymCount) return;
  try {
    MhaStats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.forwarded[sym];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

void MhaNoteFail(int sym) {
  if (sym < 0 || sym >= kSymCount) return;
  try {
    MhaStats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.fail[sym];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

void MhaNoteReject(int sym, int reason) {
  if (sym < 0 || sym >= kSymCount) return;
  if (reason < 0 || reason >= kRejectReasonCount) return;
  try {
    MhaStats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[sym][reason];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

}  // namespace mha
}  // namespace cudnn
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// 对外钩子（extern "C"；承载清单 hook_patterns 已覆盖）
// ════════════════════════════════════════════════════════════════════════════
namespace {

using namespace opencuda::cudnn::mha;

unsigned long long MhaGetLocal(int sym) {
  MhaStats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local[sym];
}
unsigned long long MhaGetForwarded(int sym) {
  MhaStats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.forwarded[sym];
}
unsigned long long MhaGetFail(int sym) {
  MhaStats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.fail[sym];
}
unsigned long long MhaGetReject(int sym, int reason) {
  if (sym < 0 || sym >= kSymCount) return 0;
  if (reason < 0 || reason >= kRejectReasonCount) return 0;
  MhaStats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[sym][reason];
}

// 逐符号钩子生成宏（SYM_ENUM / SYM_NAME 拼接钩子名）。
// ⚠️ 每个函数名的 ## 链必须在**同一逻辑行**（断行会让 ## 只粘一半 —— B1/B2/C1/D1/C2b/STF 同款坑）。
#define OPENCUDA_MHA_DEFINE_SYM_HOOKS(SYM_ENUM, SYM_NAME)                      \
  extern "C" unsigned long long                                                \
  opencuda_cudnn_mha_##SYM_NAME##_local_count(void) {                         \
    return MhaGetLocal(SYM_ENUM);                                              \
  }                                                                            \
  extern "C" unsigned long long                                                \
  opencuda_cudnn_mha_##SYM_NAME##_forward_count(void) {                       \
    return MhaGetForwarded(SYM_ENUM);                                          \
  }                                                                            \
  extern "C" unsigned long long                                                \
  opencuda_cudnn_mha_##SYM_NAME##_fail_count(void) {                          \
    return MhaGetFail(SYM_ENUM);                                               \
  }                                                                            \
  extern "C" unsigned long long                                                \
  opencuda_cudnn_mha_##SYM_NAME##_admit_reject_count(int reason) {            \
    return MhaGetReject(SYM_ENUM, reason);                                     \
  }

OPENCUDA_MHA_DEFINE_SYM_HOOKS(kSymMhaFwd, fwd)
OPENCUDA_MHA_DEFINE_SYM_HOOKS(kSymMhaBwdData, bwd_data)
OPENCUDA_MHA_DEFINE_SYM_HOOKS(kSymMhaBwdWeights, bwd_weights)

#undef OPENCUDA_MHA_DEFINE_SYM_HOOKS

// 清空全部计数与摘要（单测/差分每个用例开始前调用，保证互不干扰）。
extern "C" void opencuda_cudnn_mha_admit_reset_stats(void) {
  MhaStats& stats = StatsRef();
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
extern "C" const char* opencuda_cudnn_mha_admit_reject_summary(int sym) {
  if (sym < 0 || sym >= kSymCount) {
    return "";
  }
  MhaStats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary[sym].c_str();
}

}  // namespace
