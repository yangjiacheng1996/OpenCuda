// OpenCuda · cuDNN · SpatialTf 空间变换族 —— 准入计数存储 + 对外观测钩子
//（SA-0146 · T-cudnn-v1-spatialtf）
//
// ── 这个文件负责什么 ──────────────────────────────────────────────────────────
//
//   * 2 个 hybrid 符号（Sampler fwd/bwd）的 per-reason 拒绝计数 +
//     local/forwarded/fail 计数（堆上单例 + 互斥量；多线程框架下不撕裂）；
//   * 2 个 EP 符号（GridGenerator fwd/bwd）的 id/钩子**保留但恒 0**（W 弱桩
//     不经过准入计数 —— C2b 裁决 #3 判例；对外钩子面不缩，工具引用不破）；
//   * 对外钩子 `opencuda_cudnn_stf_*`（承载清单 hook_patterns `opencuda_cudnn_*`
//     已覆盖；只读计数，绝不影响准入判定、转发行为与返回值）。
//
// ── 钩子命名（惯例申报，见 docs/reports/surface/SA-0146.md）───────────────────
//
//   逐符号：opencuda_cudnn_stf_<sym>_local_count / _forward_count / _fail_count /
//           _admit_reject_count(int reason)
//   全局：  opencuda_cudnn_stf_admit_reset_stats / _admit_reject_summary(int sym)
//   <sym> ∈ {gg_fwd, gg_bwd, sf_fwd, sf_bwd}

#include <cuda_runtime_api.h>

#include <mutex>
#include <string>

#include "libcudart/cudnn/cudnn_stf_admit_stats.h"

namespace opencuda {
namespace cudnn {
namespace stf {
namespace {

struct StfStats {
  std::mutex mutex;
  unsigned long long local[kSymCount] = {};
  unsigned long long forwarded[kSymCount] = {};
  unsigned long long fail[kSymCount] = {};
  unsigned long long reject[kSymCount][kRejectReasonCount] = {};
  std::string summary[kSymCount];
};

StfStats& StatsRef() {
  static StfStats* stats = new StfStats();
  return *stats;
}

void RebuildSummaryLocked(StfStats* stats, int sym) {
  std::string out;
  for (int reason = 0; reason < kRejectReasonCount; ++reason) {
    if (stats->reject[sym][reason] == 0) {
      continue;  // 摘要只列非零（短）。
    }
    if (!out.empty()) {
      out += ';';
    }
    out += StfRejectReasonName(reason);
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

const char* StfSymbolName(int sym) {
  switch (sym) {
    case kSymGgFwd: return "cudnnSpatialTfGridGeneratorForward";
    case kSymGgBwd: return "cudnnSpatialTfGridGeneratorBackward";
    case kSymSfFwd: return "cudnnSpatialTfSamplerForward";
    case kSymSfBwd: return "cudnnSpatialTfSamplerBackward";
    default: return "?";
  }
}

const char* StfRejectReasonName(int reason) {
  switch (reason) {
    case kRejectNullHandle: return "null_handle";
    case kRejectNullPointer: return "null_pointer";
    case kRejectDescGetter: return "desc_getter";
    case kRejectDataType: return "data_type";
    case kRejectRank: return "rank";
    case kRejectNonContiguous: return "non_contiguous";
    case kRejectShape: return "shape";
    case kRejectInPlace: return "in_place";
    case kRejectEpExit: return "ep_exit";
    case kRejectLaunchNoContext: return "launch_no_context";
    case kRejectLaunchFail: return "launch_fail";
    default: return "?";
  }
}

void StfNoteLocal(int sym) {
  if (sym < 0 || sym >= kSymCount) return;
  try {
    StfStats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local[sym];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

void StfNoteForwarded(int sym) {
  if (sym < 0 || sym >= kSymCount) return;
  try {
    StfStats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.forwarded[sym];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

void StfNoteFail(int sym) {
  if (sym < 0 || sym >= kSymCount) return;
  try {
    StfStats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.fail[sym];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

void StfNoteReject(int sym, int reason) {
  if (sym < 0 || sym >= kSymCount) return;
  if (reason < 0 || reason >= kRejectReasonCount) return;
  try {
    StfStats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[sym][reason];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

}  // namespace stf
}  // namespace cudnn
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// 对外钩子（extern "C"；承载清单 hook_patterns 已覆盖）
// ════════════════════════════════════════════════════════════════════════════
namespace {

using namespace opencuda::cudnn::stf;

unsigned long long StfGetLocal(int sym) {
  StfStats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local[sym];
}
unsigned long long StfGetForwarded(int sym) {
  StfStats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.forwarded[sym];
}
unsigned long long StfGetFail(int sym) {
  StfStats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.fail[sym];
}
unsigned long long StfGetReject(int sym, int reason) {
  if (sym < 0 || sym >= kSymCount) return 0;
  if (reason < 0 || reason >= kRejectReasonCount) return 0;
  StfStats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[sym][reason];
}

// 逐符号钩子生成宏（SYM_ENUM / SYM_NAME 拼接钩子名）。
// ⚠️ 每个函数名的 ## 链必须在**同一逻辑行**（断行会让 ## 只粘一半 —— B1/B2/C1/D1/C2b 同款坑）。
#define OPENCUDA_STF_DEFINE_SYM_HOOKS(SYM_ENUM, SYM_NAME)                      \
  extern "C" unsigned long long                                                \
  opencuda_cudnn_stf_##SYM_NAME##_local_count(void) {                         \
    return StfGetLocal(SYM_ENUM);                                              \
  }                                                                            \
  extern "C" unsigned long long                                                \
  opencuda_cudnn_stf_##SYM_NAME##_forward_count(void) {                       \
    return StfGetForwarded(SYM_ENUM);                                          \
  }                                                                            \
  extern "C" unsigned long long                                                \
  opencuda_cudnn_stf_##SYM_NAME##_fail_count(void) {                          \
    return StfGetFail(SYM_ENUM);                                               \
  }                                                                            \
  extern "C" unsigned long long                                                \
  opencuda_cudnn_stf_##SYM_NAME##_admit_reject_count(int reason) {            \
    return StfGetReject(SYM_ENUM, reason);                                     \
  }

OPENCUDA_STF_DEFINE_SYM_HOOKS(kSymGgFwd, gg_fwd)
OPENCUDA_STF_DEFINE_SYM_HOOKS(kSymGgBwd, gg_bwd)
OPENCUDA_STF_DEFINE_SYM_HOOKS(kSymSfFwd, sf_fwd)
OPENCUDA_STF_DEFINE_SYM_HOOKS(kSymSfBwd, sf_bwd)

#undef OPENCUDA_STF_DEFINE_SYM_HOOKS

// 清空全部计数与摘要（单测/差分每个用例开始前调用，保证互不干扰）。
extern "C" void opencuda_cudnn_stf_admit_reset_stats(void) {
  StfStats& stats = StatsRef();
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
extern "C" const char* opencuda_cudnn_stf_admit_reject_summary(int sym) {
  if (sym < 0 || sym >= kSymCount) {
    return "";
  }
  StfStats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary[sym].c_str();
}

}  // namespace
