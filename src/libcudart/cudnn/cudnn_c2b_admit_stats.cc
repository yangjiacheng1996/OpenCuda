// OpenCuda · cuDNN · 批 C2b 散件族 —— 准入计数存储 + 对外观测钩子
//（SA-0144 · T-cudnn-v1-c2b-misc）
//
// ── 这个文件负责什么 ──────────────────────────────────────────────────────────
//
//   * 7 个符号的 per-reason 拒绝计数 + local/forwarded/fail 计数（堆上单例 +
//     互斥量；多线程框架下不撕裂）；
//   * 对外钩子 `opencuda_cudnn_c2b_*`（承载清单 hook_patterns `opencuda_cudnn_*`
//     已覆盖；只读计数，绝不影响准入判定、转发行为与返回值）。
//
// ── 钩子命名（惯例申报，见 docs/reports/surface/SA-0144.md）───────────────────
//
//   逐符号：opencuda_cudnn_c2b_<sym>_local_count / _forward_count / _fail_count /
//           _admit_reject_count(int reason)
//   全局：  opencuda_cudnn_c2b_admit_reset_stats / _admit_reject_summary(int sym)
//   <sym> ∈ {lrn_fwd, lrn_bwd, divn_fwd, divn_bwd, drop_fwd, drop_bwd, pool_bwd}

#include <cuda_runtime_api.h>

#include <mutex>
#include <string>

#include "libcudart/cudnn/cudnn_c2b_admit_stats.h"

namespace opencuda {
namespace cudnn {
namespace c2b {
namespace {

struct C2BStats {
  std::mutex mutex;
  unsigned long long local[kSymCount] = {};
  unsigned long long forwarded[kSymCount] = {};
  unsigned long long fail[kSymCount] = {};
  unsigned long long reject[kSymCount][kRejectReasonCount] = {};
  std::string summary[kSymCount];
};

C2BStats& StatsRef() {
  static C2BStats* stats = new C2BStats();
  return *stats;
}

void RebuildSummaryLocked(C2BStats* stats, int sym) {
  std::string out;
  for (int reason = 0; reason < kRejectReasonCount; ++reason) {
    if (stats->reject[sym][reason] == 0) {
      continue;  // 摘要只列非零（短）。
    }
    if (!out.empty()) {
      out += ';';
    }
    out += C2BRejectReasonName(reason);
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

const char* C2BSymbolName(int sym) {
  switch (sym) {
    case kSymLrnFwd: return "cudnnLRNCrossChannelForward";
    case kSymLrnBwd: return "cudnnLRNCrossChannelBackward";
    case kSymDivnFwd: return "cudnnDivisiveNormalizationForward";
    case kSymDivnBwd: return "cudnnDivisiveNormalizationBackward";
    case kSymDropFwd: return "cudnnDropoutForward";
    case kSymDropBwd: return "cudnnDropoutBackward";
    case kSymPoolBwd: return "cudnnPoolingBackward";
    default: return "?";
  }
}

const char* C2BRejectReasonName(int reason) {
  switch (reason) {
    case kRejectNullHandle: return "null_handle";
    case kRejectNullPointer: return "null_pointer";
    case kRejectDescGetter: return "desc_getter";
    case kRejectMode: return "mode";
    case kRejectMeans: return "means";
    case kRejectDataType: return "data_type";
    case kRejectRank: return "rank";
    case kRejectNonContiguous: return "non_contiguous";
    case kRejectShape: return "shape";
    case kRejectAlphaBeta: return "alpha_beta";
    case kRejectInPlace: return "in_place";
    case kRejectEpExit: return "ep_exit";
    case kRejectLaunchNoContext: return "launch_no_context";
    case kRejectLaunchFail: return "launch_fail";
    default: return "?";
  }
}

void C2BNoteLocal(int sym) {
  if (sym < 0 || sym >= kSymCount) return;
  try {
    C2BStats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local[sym];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

void C2BNoteForwarded(int sym) {
  if (sym < 0 || sym >= kSymCount) return;
  try {
    C2BStats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.forwarded[sym];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

void C2BNoteFail(int sym) {
  if (sym < 0 || sym >= kSymCount) return;
  try {
    C2BStats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.fail[sym];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

void C2BNoteReject(int sym, int reason) {
  if (sym < 0 || sym >= kSymCount) return;
  if (reason < 0 || reason >= kRejectReasonCount) return;
  try {
    C2BStats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[sym][reason];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

}  // namespace c2b
}  // namespace cudnn
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// 对外钩子（extern "C"；承载清单 hook_patterns 已覆盖）
// ════════════════════════════════════════════════════════════════════════════
namespace {

using namespace opencuda::cudnn::c2b;

unsigned long long C2BGetLocal(int sym) {
  C2BStats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local[sym];
}
unsigned long long C2BGetForwarded(int sym) {
  C2BStats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.forwarded[sym];
}
unsigned long long C2BGetFail(int sym) {
  C2BStats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.fail[sym];
}
unsigned long long C2BGetReject(int sym, int reason) {
  if (sym < 0 || sym >= kSymCount) return 0;
  if (reason < 0 || reason >= kRejectReasonCount) return 0;
  C2BStats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[sym][reason];
}

// 逐符号钩子生成宏（SYM_ENUM / SYM_NAME 拼接钩子名）。
// ⚠️ 每个函数名的 ## 链必须在**同一逻辑行**（断行会让 ## 只粘一半 —— B1/B2/C1/D1 同款坑）。
#define OPENCUDA_C2B_DEFINE_SYM_HOOKS(SYM_ENUM, SYM_NAME)                       \
  extern "C" unsigned long long                                                 \
  opencuda_cudnn_c2b_##SYM_NAME##_local_count(void) {                          \
    return C2BGetLocal(SYM_ENUM);                                               \
  }                                                                             \
  extern "C" unsigned long long                                                 \
  opencuda_cudnn_c2b_##SYM_NAME##_forward_count(void) {                        \
    return C2BGetForwarded(SYM_ENUM);                                           \
  }                                                                             \
  extern "C" unsigned long long                                                 \
  opencuda_cudnn_c2b_##SYM_NAME##_fail_count(void) {                           \
    return C2BGetFail(SYM_ENUM);                                                \
  }                                                                             \
  extern "C" unsigned long long                                                 \
  opencuda_cudnn_c2b_##SYM_NAME##_admit_reject_count(int reason) {             \
    return C2BGetReject(SYM_ENUM, reason);                                      \
  }

OPENCUDA_C2B_DEFINE_SYM_HOOKS(kSymLrnFwd, lrn_fwd)
OPENCUDA_C2B_DEFINE_SYM_HOOKS(kSymLrnBwd, lrn_bwd)
OPENCUDA_C2B_DEFINE_SYM_HOOKS(kSymDivnFwd, divn_fwd)
OPENCUDA_C2B_DEFINE_SYM_HOOKS(kSymDivnBwd, divn_bwd)
OPENCUDA_C2B_DEFINE_SYM_HOOKS(kSymDropFwd, drop_fwd)
OPENCUDA_C2B_DEFINE_SYM_HOOKS(kSymDropBwd, drop_bwd)
OPENCUDA_C2B_DEFINE_SYM_HOOKS(kSymPoolBwd, pool_bwd)

#undef OPENCUDA_C2B_DEFINE_SYM_HOOKS

// 清空全部计数与摘要（单测/差分每个用例开始前调用，保证互不干扰）。
extern "C" void opencuda_cudnn_c2b_admit_reset_stats(void) {
  C2BStats& stats = StatsRef();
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
extern "C" const char* opencuda_cudnn_c2b_admit_reject_summary(int sym) {
  if (sym < 0 || sym >= kSymCount) {
    return "";
  }
  C2BStats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary[sym].c_str();
}

}  // namespace
