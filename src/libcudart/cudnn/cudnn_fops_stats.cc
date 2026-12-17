// OpenCuda · cuDNN · FusedOps 融合算子框架族 —— 准入计数存储 + 对外观测钩子
//（SA-0149 · T-cudnn-v1-xl-fusedops）
//
// ── 这个文件负责什么 ──────────────────────────────────────────────────────────
//
//   * 2 个 EP 符号（cudnnMakeFusedOpsPlan / cudnnFusedOpsExecute —— 双双维持
//     W typed 弱桩，C2b 裁决 #3 判例）的 id/钩子**保留但恒 0**（W 弱桩不经过
//     准入计数；对外钩子面不缩，工具引用不破 —— 沿 SA-0146 GridGenerator 判例）；
//   * 本批**无强定义、无准入路径** → Note* 入口永不调用（结构保留作
//     append-only 契约；见 cudnn_fops_stats.h 文件头）；
//   * 对外钩子 `opencuda_cudnn_fops_*`（承载清单 hook_patterns `opencuda_cudnn_*`
//     已覆盖；只读计数，绝不影响转发行为与返回值）。
//
// ── 钩子命名（惯例申报，见 docs/reports/surface/SA-0149.md）───────────────────
//
//   逐符号：opencuda_cudnn_fops_<sym>_local_count / _forward_count / _fail_count /
//           _admit_reject_count(int reason)
//   全局：  opencuda_cudnn_fops_admit_reset_stats / _admit_reject_summary(int sym)
//   <sym> ∈ {make_plan, exec}

#include <mutex>
#include <string>

#include "libcudart/cudnn/cudnn_fops_stats.h"

namespace opencuda {
namespace cudnn {
namespace fops {
namespace {

struct FopsStats {
  std::mutex mutex;
  unsigned long long local[kSymCount] = {};
  unsigned long long forwarded[kSymCount] = {};
  unsigned long long fail[kSymCount] = {};
  unsigned long long reject[kSymCount][kRejectReasonCount] = {};
  std::string summary[kSymCount];
};

FopsStats& StatsRef() {
  static FopsStats* stats = new FopsStats();
  return *stats;
}

void RebuildSummaryLocked(FopsStats* stats, int sym) {
  std::string out;
  for (int reason = 0; reason < kRejectReasonCount; ++reason) {
    if (stats->reject[sym][reason] == 0) {
      continue;  // 摘要只列非零（短）。
    }
    if (!out.empty()) {
      out += ';';
    }
    out += FopsRejectReasonName(reason);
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

const char* FopsSymbolName(int sym) {
  switch (sym) {
    case kSymMakePlan: return "cudnnMakeFusedOpsPlan";
    case kSymExecute: return "cudnnFusedOpsExecute";
    default: return "?";
  }
}

const char* FopsRejectReasonName(int reason) {
  switch (reason) {
    case kRejectEpExit: return "ep_exit";
    default: return "?";
  }
}

void FopsNoteLocal(int sym) {
  if (sym < 0 || sym >= kSymCount) return;
  try {
    FopsStats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local[sym];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

void FopsNoteForwarded(int sym) {
  if (sym < 0 || sym >= kSymCount) return;
  try {
    FopsStats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.forwarded[sym];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

void FopsNoteFail(int sym) {
  if (sym < 0 || sym >= kSymCount) return;
  try {
    FopsStats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.fail[sym];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

void FopsNoteReject(int sym, int reason) {
  if (sym < 0 || sym >= kSymCount) return;
  if (reason < 0 || reason >= kRejectReasonCount) return;
  try {
    FopsStats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[sym][reason];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

}  // namespace fops
}  // namespace cudnn
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// 对外钩子（extern "C"；承载清单 hook_patterns 已覆盖）
// ════════════════════════════════════════════════════════════════════════════
namespace {

using namespace opencuda::cudnn::fops;

unsigned long long FopsGetLocal(int sym) {
  FopsStats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local[sym];
}
unsigned long long FopsGetForwarded(int sym) {
  FopsStats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.forwarded[sym];
}
unsigned long long FopsGetFail(int sym) {
  FopsStats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.fail[sym];
}
unsigned long long FopsGetReject(int sym, int reason) {
  if (sym < 0 || sym >= kSymCount) return 0;
  if (reason < 0 || reason >= kRejectReasonCount) return 0;
  FopsStats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[sym][reason];
}

// 逐符号钩子生成宏（SYM_ENUM / SYM_NAME 拼接钩子名）。
// ⚠️ 每个函数名的 ## 链必须在**同一逻辑行**（断行会让 ## 只粘一半 —— B1/B2/C1/D1/C2b/STF 同款坑）。
#define OPENCUDA_FOPS_DEFINE_SYM_HOOKS(SYM_ENUM, SYM_NAME)                      \
  extern "C" unsigned long long                                                \
  opencuda_cudnn_fops_##SYM_NAME##_local_count(void) {                         \
    return FopsGetLocal(SYM_ENUM);                                              \
  }                                                                            \
  extern "C" unsigned long long                                                \
  opencuda_cudnn_fops_##SYM_NAME##_forward_count(void) {                       \
    return FopsGetForwarded(SYM_ENUM);                                          \
  }                                                                            \
  extern "C" unsigned long long                                                \
  opencuda_cudnn_fops_##SYM_NAME##_fail_count(void) {                          \
    return FopsGetFail(SYM_ENUM);                                               \
  }                                                                            \
  extern "C" unsigned long long                                                \
  opencuda_cudnn_fops_##SYM_NAME##_admit_reject_count(int reason) {            \
    return FopsGetReject(SYM_ENUM, reason);                                     \
  }

OPENCUDA_FOPS_DEFINE_SYM_HOOKS(kSymMakePlan, make_plan)
OPENCUDA_FOPS_DEFINE_SYM_HOOKS(kSymExecute, exec)

#undef OPENCUDA_FOPS_DEFINE_SYM_HOOKS

// 清空全部计数与摘要（单测/差分每个用例开始前调用，保证互不干扰）。
extern "C" void opencuda_cudnn_fops_admit_reset_stats(void) {
  FopsStats& stats = StatsRef();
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
extern "C" const char* opencuda_cudnn_fops_admit_reject_summary(int sym) {
  if (sym < 0 || sym >= kSymCount) {
    return "";
  }
  FopsStats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary[sym].c_str();
}

}  // namespace
