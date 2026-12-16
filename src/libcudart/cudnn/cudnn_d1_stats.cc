// OpenCuda · cuDNN · 批 D1 CausalConv1d 族 —— 准入计数存储 + 对外观测钩子
//（SA-0142 · T-cudnn-v1-d1-causalconv1d）
//
// ── 这个文件负责什么 ──────────────────────────────────────────────────────────
//
//   * 6 个符号的 per-reason 拒绝计数 + local/forwarded/fail 计数（堆上单例 +
//     互斥量；多线程框架下不撕裂）；
//   * 对外钩子 `opencuda_cudnn_d1_*`（承载清单 hook_patterns `opencuda_cudnn_*`
//     已覆盖；只读计数，绝不影响准入判定、转发行为与返回值）。
//
// ── 钩子命名（惯例申报，见 docs/reports/surface/SA-0142.md）───────────────────
//
//   逐符号：opencuda_cudnn_d1_<sym>_local_count / _forward_count / _fail_count /
//           _admit_reject_count(int reason)
//   全局：  opencuda_cudnn_d1_admit_reset_stats / _admit_reject_summary(int sym)
//   <sym> ∈ {causal_fwd, causal_bwd, causal_nwh_fwd, causal_nwh_bwd,
//            b2b_causal_fwd, b2b_causal_bwd}

#include <cuda_runtime_api.h>

#include <mutex>
#include <string>

#include "libcudart/cudnn/cudnn_d1_admit_stats.h"

namespace opencuda {
namespace cudnn {
namespace d1 {
namespace {

struct D1Stats {
  std::mutex mutex;
  unsigned long long local[kSymCount] = {};
  unsigned long long forwarded[kSymCount] = {};
  unsigned long long fail[kSymCount] = {};
  unsigned long long reject[kSymCount][kRejectReasonCount] = {};
  std::string summary[kSymCount];
};

D1Stats& StatsRef() {
  static D1Stats* stats = new D1Stats();
  return *stats;
}

void RebuildSummaryLocked(D1Stats* stats, int sym) {
  std::string out;
  for (int reason = 0; reason < kRejectReasonCount; ++reason) {
    if (stats->reject[sym][reason] == 0) {
      continue;  // 摘要只列非零（短）。
    }
    if (!out.empty()) {
      out += ';';
    }
    out += D1RejectReasonName(reason);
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

const char* D1SymbolName(int sym) {
  switch (sym) {
    case kSymCausalFwd: return "cudnnCausalConv1dForward";
    case kSymCausalBwd: return "cudnnCausalConv1dBackward";
    case kSymCausalNwhFwd: return "cudnnCausalConv1dNwhForward";
    case kSymCausalNwhBwd: return "cudnnCausalConv1dNwhBackward";
    case kSymB2BCausalFwd: return "cudnnB2BCausalConv1dForward";
    case kSymB2BCausalBwd: return "cudnnB2BCausalConv1dBackward";
    default: return "?";
  }
}

const char* D1RejectReasonName(int reason) {
  switch (reason) {
    case kRejectNullPointer: return "null_pointer";
    case kRejectDims: return "dims";
    case kRejectKernelSize: return "kernel_size";
    case kRejectDataType: return "data_type";
    case kRejectDwDataType: return "dw_data_type";
    case kRejectActivation: return "activation";
    case kRejectB2BKsizes: return "b2b_kernel_sizes";
    case kRejectOverflow: return "overflow";
    case kRejectLaunchNoContext: return "launch_no_context";
    case kRejectLaunchFail: return "launch_fail";
    default: return "?";
  }
}

void D1NoteLocal(int sym) {
  if (sym < 0 || sym >= kSymCount) return;
  try {
    D1Stats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local[sym];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

void D1NoteForwarded(int sym) {
  if (sym < 0 || sym >= kSymCount) return;
  try {
    D1Stats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.forwarded[sym];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

void D1NoteFail(int sym) {
  if (sym < 0 || sym >= kSymCount) return;
  try {
    D1Stats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.fail[sym];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

void D1NoteReject(int sym, int reason) {
  if (sym < 0 || sym >= kSymCount) return;
  if (reason < 0 || reason >= kRejectReasonCount) return;
  try {
    D1Stats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[sym][reason];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

}  // namespace d1
}  // namespace cudnn
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// 对外钩子（extern "C"；承载清单 hook_patterns 已覆盖）
// ════════════════════════════════════════════════════════════════════════════
namespace {

using namespace opencuda::cudnn::d1;

unsigned long long D1GetLocal(int sym) {
  D1Stats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local[sym];
}
unsigned long long D1GetForwarded(int sym) {
  D1Stats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.forwarded[sym];
}
unsigned long long D1GetFail(int sym) {
  D1Stats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.fail[sym];
}
unsigned long long D1GetReject(int sym, int reason) {
  if (sym < 0 || sym >= kSymCount) return 0;
  if (reason < 0 || reason >= kRejectReasonCount) return 0;
  D1Stats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[sym][reason];
}

// 逐符号钩子生成宏（SYM_ENUM / SYM_NAME 拼接钩子名）。
// ⚠️ 每个函数名的 ## 链必须在**同一逻辑行**（断行会让 ## 只粘一半 —— B1/B2/C1 同款坑）。
#define OPENCUDA_D1_DEFINE_SYM_HOOKS(SYM_ENUM, SYM_NAME)                        \
  extern "C" unsigned long long                                                 \
  opencuda_cudnn_d1_##SYM_NAME##_local_count(void) {                           \
    return D1GetLocal(SYM_ENUM);                                               \
  }                                                                            \
  extern "C" unsigned long long                                                 \
  opencuda_cudnn_d1_##SYM_NAME##_forward_count(void) {                         \
    return D1GetForwarded(SYM_ENUM);                                           \
  }                                                                            \
  extern "C" unsigned long long                                                 \
  opencuda_cudnn_d1_##SYM_NAME##_fail_count(void) {                            \
    return D1GetFail(SYM_ENUM);                                                \
  }                                                                            \
  extern "C" unsigned long long                                                 \
  opencuda_cudnn_d1_##SYM_NAME##_admit_reject_count(int reason) {              \
    return D1GetReject(SYM_ENUM, reason);                                      \
  }

OPENCUDA_D1_DEFINE_SYM_HOOKS(kSymCausalFwd, causal_fwd)
OPENCUDA_D1_DEFINE_SYM_HOOKS(kSymCausalBwd, causal_bwd)
OPENCUDA_D1_DEFINE_SYM_HOOKS(kSymCausalNwhFwd, causal_nwh_fwd)
OPENCUDA_D1_DEFINE_SYM_HOOKS(kSymCausalNwhBwd, causal_nwh_bwd)
OPENCUDA_D1_DEFINE_SYM_HOOKS(kSymB2BCausalFwd, b2b_causal_fwd)
OPENCUDA_D1_DEFINE_SYM_HOOKS(kSymB2BCausalBwd, b2b_causal_bwd)

#undef OPENCUDA_D1_DEFINE_SYM_HOOKS

// 清空全部计数与摘要（单测/差分每个用例开始前调用，保证互不干扰）。
extern "C" void opencuda_cudnn_d1_admit_reset_stats(void) {
  D1Stats& stats = StatsRef();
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
extern "C" const char* opencuda_cudnn_d1_admit_reject_summary(int sym) {
  if (sym < 0 || sym >= kSymCount) {
    return "";
  }
  D1Stats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary[sym].c_str();
}

}  // namespace
