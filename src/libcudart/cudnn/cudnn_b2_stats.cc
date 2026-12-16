// OpenCuda · cuDNN · 批 B2 transform 族 —— 准入计数存储 + 对外观测钩子
//（SA-0140 · T-cudnn-v1-b2-transform）
//
// ── 这个文件负责什么 ──────────────────────────────────────────────────────────
//
//   * 3 个符号的 per-reason 拒绝计数 + local/forwarded/fail 计数（堆上单例 +
//     互斥量；多线程框架下不撕裂）；
//   * 对外钩子 `opencuda_cudnn_b2_*`（承载清单 hook_patterns `opencuda_cudnn_*`
//     已覆盖；只读计数，绝不影响准入判定、转发行为与返回值）。
//
// ── 钩子命名（惯例申报，见 docs/reports/surface/SA-0140.md）───────────────────
//
//   逐符号：opencuda_cudnn_b2_<sym>_local_count / _forward_count / _fail_count /
//           _admit_reject_count(int reason)
//   全局：  opencuda_cudnn_b2_admit_reset_stats / _admit_reject_summary(int sym)
//   <sym> ∈ {im2col, transform_tensor, transform_tensor_ex}

#include <cuda_runtime_api.h>

#include <mutex>
#include <string>

#include "libcudart/cudnn/cudnn_b2_admit_stats.h"

namespace opencuda {
namespace cudnn {
namespace b2 {
namespace {

struct B2Stats {
  std::mutex mutex;
  unsigned long long local[kSymCount] = {};
  unsigned long long forwarded[kSymCount] = {};
  unsigned long long fail[kSymCount] = {};
  unsigned long long reject[kSymCount][kRejectReasonCount] = {};
  std::string summary[kSymCount];
};

B2Stats& StatsRef() {
  static B2Stats* stats = new B2Stats();
  return *stats;
}

void RebuildSummaryLocked(B2Stats* stats, int sym) {
  std::string out;
  for (int reason = 0; reason < kRejectReasonCount; ++reason) {
    if (stats->reject[sym][reason] == 0) {
      continue;  // 摘要只列非零（短）。
    }
    if (!out.empty()) {
      out += ';';
    }
    out += B2RejectReasonName(reason);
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

const char* B2SymbolName(int sym) {
  switch (sym) {
    case kSymIm2Col: return "cudnnIm2Col";
    case kSymTransformTensor: return "cudnnTransformTensor";
    case kSymTransformTensorEx: return "cudnnTransformTensorEx";
    default: return "?";
  }
}

const char* B2RejectReasonName(int reason) {
  switch (reason) {
    case kRejectNullHandle: return "null_handle";
    case kRejectNullPointer: return "null_pointer";
    case kRejectDescGetter: return "desc_getter";
    case kRejectDataType: return "data_type";
    case kRejectRank: return "rank";
    case kRejectNonContiguous: return "non_contiguous";
    case kRejectAliasing: return "aliasing";
    case kRejectAlphaBeta: return "alpha_beta";
    case kRejectEnumValue: return "enum_value";
    case kRejectShape: return "shape";
    case kRejectTransDesc: return "trans_desc";
    case kRejectLaunchNoContext: return "launch_no_context";
    case kRejectLaunchFail: return "launch_fail";
    default: return "?";
  }
}

void B2NoteLocal(int sym) {
  if (sym < 0 || sym >= kSymCount) return;
  try {
    B2Stats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local[sym];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

void B2NoteForwarded(int sym) {
  if (sym < 0 || sym >= kSymCount) return;
  try {
    B2Stats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.forwarded[sym];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

void B2NoteFail(int sym) {
  if (sym < 0 || sym >= kSymCount) return;
  try {
    B2Stats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.fail[sym];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

void B2NoteReject(int sym, int reason) {
  if (sym < 0 || sym >= kSymCount) return;
  if (reason < 0 || reason >= kRejectReasonCount) return;
  try {
    B2Stats& stats = StatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[sym][reason];
    RebuildSummaryLocked(&stats, sym);
  } catch (...) {
  }
}

}  // namespace b2
}  // namespace cudnn
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// 对外钩子（extern "C"；承载清单 hook_patterns 已覆盖）
// ════════════════════════════════════════════════════════════════════════════
namespace {

using namespace opencuda::cudnn::b2;

unsigned long long B2GetLocal(int sym) {
  B2Stats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local[sym];
}
unsigned long long B2GetForwarded(int sym) {
  B2Stats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.forwarded[sym];
}
unsigned long long B2GetFail(int sym) {
  B2Stats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.fail[sym];
}
unsigned long long B2GetReject(int sym, int reason) {
  if (sym < 0 || sym >= kSymCount) return 0;
  if (reason < 0 || reason >= kRejectReasonCount) return 0;
  B2Stats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[sym][reason];
}

// 逐符号钩子生成宏（SYM_ENUM / SYM_NAME 拼接钩子名）。
// ⚠️ 每个函数名的 ## 链必须在**同一逻辑行**（断行会让 ## 只粘一半 —— B1 同款坑）。
#define OPENCUDA_B2_DEFINE_SYM_HOOKS(SYM_ENUM, SYM_NAME)                       \
  extern "C" unsigned long long                                                \
  opencuda_cudnn_b2_##SYM_NAME##_local_count(void) {                           \
    return B2GetLocal(SYM_ENUM);                                               \
  }                                                                            \
  extern "C" unsigned long long                                                \
  opencuda_cudnn_b2_##SYM_NAME##_forward_count(void) {                         \
    return B2GetForwarded(SYM_ENUM);                                           \
  }                                                                            \
  extern "C" unsigned long long                                                \
  opencuda_cudnn_b2_##SYM_NAME##_fail_count(void) {                            \
    return B2GetFail(SYM_ENUM);                                                \
  }                                                                            \
  extern "C" unsigned long long                                                \
  opencuda_cudnn_b2_##SYM_NAME##_admit_reject_count(int reason) {              \
    return B2GetReject(SYM_ENUM, reason);                                      \
  }

OPENCUDA_B2_DEFINE_SYM_HOOKS(kSymIm2Col, im2col)
OPENCUDA_B2_DEFINE_SYM_HOOKS(kSymTransformTensor, transform_tensor)
OPENCUDA_B2_DEFINE_SYM_HOOKS(kSymTransformTensorEx, transform_tensor_ex)

#undef OPENCUDA_B2_DEFINE_SYM_HOOKS

// 清空全部计数与摘要（单测/差分每个用例开始前调用，保证互不干扰）。
extern "C" void opencuda_cudnn_b2_admit_reset_stats(void) {
  B2Stats& stats = StatsRef();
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
extern "C" const char* opencuda_cudnn_b2_admit_reject_summary(int sym) {
  if (sym < 0 || sym >= kSymCount) {
    return "";
  }
  B2Stats& stats = StatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary[sym].c_str();
}

}  // namespace