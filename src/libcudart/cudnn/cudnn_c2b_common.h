// OpenCuda · cuDNN · 批 C2b 散件族 —— 共享准入 + 本地执行（SA-0144 · 内部头，
// 不导出）
//
// 任务：T-cudnn-v1-c2b-misc
//
// 4 个实现文件（cudnn_c2b_lrn / divnorm / pooling_bwd / dropout.cc）共用的：
//   * 官方 getter 解析与 desc 快照（复用 cudnn_b1_common.h 的 TensorSnapshot /
//     ReadTensorSnapshot / IsContiguous / SameShape / TensorTotal /
//     ReadScalarAsDouble / ResolveStreamChoice —— B1 已钉死的读取件；
//     **不解引用**官方不透明结构，读不到不猜 → 转发）；
//   * LRN / pooling / dropout 三个 desc 的快照读取件（本文件新增 ——
//     cudnnGetLRNDescriptor / cudnnGetPoolingNdDescriptor /
//     cudnnGetDropoutDescriptor / cudnnDropoutGetReserveSpaceSize 全经
//     ResolveAs → 改名副本）；
//   * 5 条本地路径的准入构建器（TryBuildLocal* —— 判据顺序 = 拒绝原因枚举
//     顺序，首个拒绝即计数）+ 本地执行器（RunLocal* —— 流三态判据 + 入队 +
//     兜底同步 + RecordCall false）。
//
// ── 语义 grounding（全部来自 SA-0144 探针，~/sa0144/probe_out/）──────────────
//
//   * LRN fwd：y = α_o·x·(k + (α_d/lrnN)·Σ_{W(c)} x²)^(−β_d) + β_o·y_old；
//     W = dim1 通道窗 [c−lb, c+la]（lb=(N−1)/2, la=N−lb−1），越界裁剪；
//     dtype FLOAT / rank {3,4,5} / α_o=1,β_o=0 / x≠y（全探针 mismatch=0）；
//   * LRN bwd：T 用**反向窗** Wrev(j)=[j−la, j+lb]（偶数 N 判据 —— lrn_bwd_n4）；
//     **y 不被消费**（y_garbage 探针）；其余同 fwd；
//   * DivNorm fwd：空间窗（最后 nd 维各 lrnN extent）+ α_d/lrnN^nd + **分子=x**；
//     **means=NULL 准入**（means≠NULL 官方本平台行为不稳 —— divn_fwd2 毒化
//     上下文判例）；dtype FLOAT / rank {4,5}（divn_sweep + divn_rank5 全对）；
//   * PoolingBackward：MAX→首个 argmax（y 不消费；NaN：NOT_PROP 跳过 /
//     PROP 首个 NaN 获胜）；AVG_INC→dy/Π窗；AVG_EXC→dy/在界数；重叠累加；
//     nd=2 准入（1D 官方 3000；3D MAX 平局未钉死 —— pb_3d）；dtype FLOAT；
//   * Dropout bwd：dx = dy·mask·(1/(1−p))；mask = reserveSpace H1 位掩码
//     （1 bit/元素，LSB first，bit=1=keep —— 注入双向复核）；p 经官方
//     getter 读回；reserveSize ≥ 期望；dtype FLOAT / rank [2,5]；
//   * alpha/beta（全部符号）= **host float***（FLOAT 张量；b1 规则 —— 官方
//     CPU 侧读）；blend 已钉死（lrn_blend / pb_blend）但 v1 内核不含 blend →
//     只准入 1.0f/0.0f；
//   * 全写语义（sentinels 探针）：5 条本地路径的输出官方都全量覆写 →
//     单内核失败后转发安全。
//
// ── EP×2 → W 弱桩（PM 裁决 2026-12-16；证据链保留）──────────────────────────
//
//   * cudnnDropoutForward：官方掩码 = 内部 RNG（per-handle 确定性钉死 ——
//     drop_det：同 seed 同掩码、state 不前进 —— 但净室无法复刻 RNG 序列）；
//   * cudnnDivisiveNormalizationBackward：dx 钉死但 dMeans 钉不死
//     （divn_dm_col：dm 支撑集 = {spike}，非任何窗耦合梯度形态）。
//   二者**无强定义**（生成器弱桩转发；W 桩有调用计数 = 覆盖率探针）——
//   kSymDropFwd/kSymDivnBwd/kRejectEpExit 按 append-only 契约保留作文档
//   （不再触发；对应钩子恒 0）。裁决依据五条全文见 SA-0144.md §6。

#ifndef OPENCUDA_LIBCUDART_CUDNN_CUDNN_C2B_COMMON_H_
#define OPENCUDA_LIBCUDART_CUDNN_CUDNN_C2B_COMMON_H_

#include <cudnn.h>

#include <cmath>
#include <cstdint>

#include "forward/forward_dispatch.h"
#include "kernels/c2b_dropout_launcher.h"
#include "kernels/c2b_norm_launcher.h"
#include "kernels/c2b_pooling_bwd_launcher.h"
#include "kernels/im2col_launcher.h"  // 只用其中的 SynchronizeStream（兜底同步）
#include "libcudart/cudnn/cudnn_b1_common.h"
#include "libcudart/cudnn/cudnn_c2b_admit_stats.h"
#include "opencuda/opencuda_forward_template.h"

namespace opencuda {
namespace cudnn {
namespace c2b {

using namespace opencuda::cudnn::b1;  // TensorSnapshot 等（B1 已钉死的读取件）

// ── 官方公开 getter（**只读**，不解引用官方不透明结构体 —— §7.2 红线）──────────
// ⚠️ 走转发层解析（ResolveAs → 改名副本），不走我们自己的弱桩（SA-0029 同款：
// 弱桩会多记一次调用计数，污染 coverage）。

using GetLRNDescriptorFn = decltype(&::cudnnGetLRNDescriptor);
using GetPoolingNdDescriptorFn = decltype(&::cudnnGetPoolingNdDescriptor);
using GetDropoutDescriptorFn = decltype(&::cudnnGetDropoutDescriptor);
using GetDropoutReserveSizeFn = decltype(&::cudnnDropoutGetReserveSpaceSize);

inline GetLRNDescriptorFn ResolveGetLRNDescriptor() {
  return opencuda::forward::ResolveAs<GetLRNDescriptorFn>(
      "cudnnGetLRNDescriptor", "cudnn");
}
inline GetPoolingNdDescriptorFn ResolveGetPoolingNdDescriptor() {
  return opencuda::forward::ResolveAs<GetPoolingNdDescriptorFn>(
      "cudnnGetPoolingNdDescriptor", "cudnn");
}
inline GetDropoutDescriptorFn ResolveGetDropoutDescriptor() {
  return opencuda::forward::ResolveAs<GetDropoutDescriptorFn>(
      "cudnnGetDropoutDescriptor", "cudnn");
}
inline GetDropoutReserveSizeFn ResolveGetDropoutReserveSize() {
  return opencuda::forward::ResolveAs<GetDropoutReserveSizeFn>(
      "cudnnDropoutGetReserveSpaceSize", "cudnn");
}

// ── desc 快照 ────────────────────────────────────────────────────────────────

struct LrnSnapshot {
  unsigned n = 0;
  double alpha = 0.0;
  double beta = 0.0;
  double k = 0.0;
};

inline bool ReadLrnSnapshot(GetLRNDescriptorFn getter,
                            const cudnnLRNDescriptor_t desc,
                            LrnSnapshot* out) {
  if (getter == nullptr || desc == nullptr || out == nullptr) {
    return false;
  }
  unsigned n = 0;
  double a = 0.0, b = 0.0, k = 0.0;
  if (getter(desc, &n, &a, &b, &k) != CUDNN_STATUS_SUCCESS) {
    return false;
  }
  out->n = n;
  out->alpha = a;
  out->beta = b;
  out->k = k;
  return true;
}

struct PoolSnapshot {
  int mode = -1;
  int nan_opt = -1;
  int nb_dims = -1;  // 空间维数（官方写回实际值，可能 > 5 → 拒绝）
  int window[5] = {};
  int padding[5] = {};
  int stride[5] = {};
};

// 读 pooling 描述符（nbDimsRequested=5，同 PoolingForward 的读取件 ——
// pooling_ops.cc 的同款逻辑；官方写回实际 nb_dims，数组只收前 5 → 不越界）。
inline bool ReadPoolSnapshot(GetPoolingNdDescriptorFn getter,
                             const cudnnPoolingDescriptor_t desc,
                             PoolSnapshot* out) {
  if (getter == nullptr || desc == nullptr || out == nullptr) {
    return false;
  }
  cudnnPoolingMode_t mode = CUDNN_POOLING_MAX;
  cudnnNanPropagation_t nan_opt = CUDNN_NOT_PROPAGATE_NAN;
  int nb = -1;
  int window[5] = {};
  int padding[5] = {};
  int stride[5] = {};
  if (getter(desc, 5, &mode, &nan_opt, &nb, window, padding, stride) !=
      CUDNN_STATUS_SUCCESS) {
    return false;
  }
  out->mode = static_cast<int>(mode);
  out->nan_opt = static_cast<int>(nan_opt);
  out->nb_dims = nb;
  for (int i = 0; i < 5; ++i) {
    out->window[i] = window[i];
    out->padding[i] = padding[i];
    out->stride[i] = stride[i];
  }
  return true;
}

// 读 dropout 描述符（p 是唯一被本地路径消费的量；states/seed 不需要 ——
// bwd 只消费 reserveSpace 掩码）。
inline bool ReadDropoutP(GetDropoutDescriptorFn getter, cudnnHandle_t handle,
                         const cudnnDropoutDescriptor_t desc, float* p_out) {
  if (getter == nullptr || desc == nullptr || handle == nullptr ||
      p_out == nullptr) {
    return false;
  }
  float p = 0.0f;
  void* states = nullptr;
  unsigned long long seed = 0;
  if (getter(desc, handle, &p, &states, &seed) != CUDNN_STATUS_SUCCESS) {
    return false;
  }
  *p_out = p;
  return true;
}

// dropout reserve 期望尺寸（官方 getter —— 权威；读不到 → 转发）。
inline bool ReadDropoutReserveExpect(GetDropoutReserveSizeFn getter,
                                     const cudnnTensorDescriptor_t desc,
                                     size_t* out) {
  if (getter == nullptr || desc == nullptr || out == nullptr) {
    return false;
  }
  size_t size = 0;
  if (getter(desc, &size) != CUDNN_STATUS_SUCCESS) {
    return false;
  }
  *out = size;
  return true;
}

// ── 作业包 ───────────────────────────────────────────────────────────────────

struct LrnForwardJobs {
  opencuda::kernels::C2bLrnForwardProblem prob;
  int n = 0;
};

struct LrnBackwardJobs {
  opencuda::kernels::C2bLrnBackwardProblem prob;
};

struct DivnForwardJobs {
  opencuda::kernels::C2bDivNormForwardProblem prob;
};

struct DropBwdJobs {
  opencuda::kernels::C2bDropBwdProblem prob;
};

struct PoolBwdJobs {
  opencuda::kernels::C2bPoolBwdProblem prob;
};

// RecordCall 用的符号名（= 官方符号名）。
inline const char* ForwardSymbolName(int sym) {
  return C2BSymbolName(sym);
}

// 公共执行尾：兜底同步 + RecordCall(false) + NoteLocal。
// 返回 true = 本地完成；false = 调用方应转发（已计数）。
inline bool FinishLocal(int sym, const opencuda::cudnn::StreamChoice& choice,
                        int launch_rc, int no_context_sentinel) {
  if (launch_rc == 0) {
    if (choice.need_sync) {
      const int sync_rc = opencuda::kernels::SynchronizeStream(nullptr);
      if (sync_rc != 0) {
        C2BNoteFail(sym);
        return false;
      }
    }
    opencuda::forward::RecordCall("cudnn", ForwardSymbolName(sym),
                                  /*forwarded=*/false);
    C2BNoteLocal(sym);
    return true;
  }
  if (launch_rc == no_context_sentinel) {
    C2BNoteReject(sym, kRejectLaunchNoContext);
  } else {
    C2BNoteFail(sym);
  }
  return false;
}

// ════════════════════════════════════════════════════════════════════════════
// LRN 前向
// ════════════════════════════════════════════════════════════════════════════

inline bool TryBuildLocalLrnForward(
    int sym, cudnnHandle_t handle, cudnnLRNDescriptor_t norm_desc,
    int lrn_mode, const void* alpha, const cudnnTensorDescriptor_t x_desc,
    const void* x, const void* beta, const cudnnTensorDescriptor_t y_desc,
    void* y, LrnForwardJobs* jobs) {
  auto reject = [sym](int reason) {
    C2BNoteReject(sym, reason);
    return false;
  };
  if (jobs == nullptr) {
    return reject(kRejectShape);
  }
  // ① handle（NULL：官方段错误 —— 探针；转发忠实，该路径严禁进测试）。
  if (handle == nullptr) {
    return reject(kRejectNullHandle);
  }
  // ② 必需指针（NULL alpha/beta/xDesc：官方段错误；x/y/yDesc：官方 2000 ——
  //    全部转发，官方行为原样）。
  if (norm_desc == nullptr || x_desc == nullptr || y_desc == nullptr ||
      alpha == nullptr || beta == nullptr || x == nullptr || y == nullptr) {
    return reject(kRejectNullPointer);
  }
  // ③ 描述符状态：问官方 getter（读不到不猜）。
  GetTensorNdDescriptorFn getter = ResolveGetTensorNdDescriptor();
  TensorSnapshot xs;
  TensorSnapshot ys;
  LrnSnapshot lrn;
  if (!ReadTensorSnapshot(getter, x_desc, &xs) ||
      !ReadTensorSnapshot(getter, y_desc, &ys) ||
      !ReadLrnSnapshot(ResolveGetLRNDescriptor(), norm_desc, &lrn)) {
    return reject(kRejectDescGetter);
  }
  // ④ lrnMode == CROSS_CHANNEL_DIM1(0)（越枚举值官方 rc=0 且与 0 逐位一致
  //    —— mode_vals 探针；只准入枚举值，其余转发 = 行为不变）。
  if (lrn_mode != CUDNN_LRN_CROSS_CHANNEL_DIM1) {
    return reject(kRejectMode);
  }
  // ⑤ dtype：x/y 全 FLOAT（BF16 官方 3000；DOUBLE/HALF 官方值级对但 v1 只
  //    fp32 内核 → 转发）。
  if (xs.data_type != CUDNN_DATA_FLOAT || ys.data_type != CUDNN_DATA_FLOAT) {
    return reject(kRejectDataType);
  }
  // ⑥ rank ∈ {3,4,5}（rank-2 官方 2000；>5 未探针 → 转发）。
  if (xs.nb_dims < 3 || xs.nb_dims > 5 || ys.nb_dims != xs.nb_dims) {
    return reject(kRejectRank);
  }
  // ⑦ 连续性（打包步长；官方对非连续的行为未逐探针 → 我们按连续写 → 转发）。
  if (!IsContiguous(xs) || !IsContiguous(ys)) {
    return reject(kRejectNonContiguous);
  }
  // ⑧ 形状：x/y 同形、dims>0、total ≤ int32；lrnN ∈ [1,16]（官方 Set 已
  //    限；getter 回读防御）。
  if (!SameShape(xs, ys)) {
    return reject(kRejectShape);
  }
  for (int d = 0; d < xs.nb_dims; ++d) {
    if (xs.dims[d] <= 0) {
      return reject(kRejectShape);
    }
  }
  long long total = 0;
  if (!TensorTotal(xs, &total) || total > 2147483647LL) {
    return reject(kRejectShape);
  }
  if (lrn.n == 0 || lrn.n > 16) {
    return reject(kRejectShape);
  }
  // ⑨ alpha/beta == 1.0f/0.0f（**host float***（FLOAT 张量，b1 规则）；
  //    blend 已钉死但 v1 不含 → 非 1/0 转发）。
  double alpha_val = 0.0, beta_val = 0.0;
  if (!ReadScalarAsDouble(alpha, xs.data_type, &alpha_val) ||
      !ReadScalarAsDouble(beta, ys.data_type, &beta_val) ||
      alpha_val != 1.0 || beta_val != 0.0) {
    return reject(kRejectAlphaBeta);
  }
  // ⑩ in-place（官方支持 —— lrn_inplace 探针；我们单趟内核有读写竞态 → 转发）。
  if (x == y) {
    return reject(kRejectInPlace);
  }

  // ── 组装 ───────────────────────────────────────────────────────────────────
  *jobs = LrnForwardJobs();
  jobs->n = xs.dims[0];
  jobs->prob.x = static_cast<const float*>(x);
  jobs->prob.y = static_cast<float*>(y);
  jobs->prob.n_count = xs.dims[0];
  jobs->prob.c_count = xs.dims[1];
  long long hw = 1;
  for (int d = 2; d < xs.nb_dims; ++d) hw *= xs.dims[d];
  jobs->prob.hw = hw;
  jobs->prob.lrn_n = static_cast<int>(lrn.n);
  jobs->prob.a_eff = static_cast<float>(lrn.alpha / static_cast<double>(lrn.n));
  jobs->prob.beta = static_cast<float>(lrn.beta);
  jobs->prob.k = static_cast<float>(lrn.k);
  jobs->prob.alpha_o = 1.0f;
  jobs->prob.beta_o = 0.0f;
  return true;
}

inline bool RunLocalLrnForward(int sym,
                               const opencuda::cudnn::StreamChoice& choice,
                               LrnForwardJobs* jobs) {
  const int rc = opencuda::kernels::LaunchC2bLrnForward(jobs->prob,
                                                        choice.stream);
  return FinishLocal(sym, choice, rc, opencuda::kernels::kC2bNormNoContext);
}

// ════════════════════════════════════════════════════════════════════════════
// LRN 反向
// ════════════════════════════════════════════════════════════════════════════

inline bool TryBuildLocalLrnBackward(
    int sym, cudnnHandle_t handle, cudnnLRNDescriptor_t norm_desc,
    int lrn_mode, const void* alpha, const cudnnTensorDescriptor_t y_desc,
    const void* y, const cudnnTensorDescriptor_t dy_desc, const void* dy,
    const cudnnTensorDescriptor_t x_desc, const void* x, const void* beta,
    const cudnnTensorDescriptor_t dx_desc, void* dx, LrnBackwardJobs* jobs) {
  auto reject = [sym](int reason) {
    C2BNoteReject(sym, reason);
    return false;
  };
  if (jobs == nullptr) {
    return reject(kRejectShape);
  }
  // ① handle（NULL：官方段错误 —— 探针）。
  if (handle == nullptr) {
    return reject(kRejectNullHandle);
  }
  // ② 必需指针（y/yDesc：官方 NULL → rc=0 但出参语义未验证 → 保守要求
  //    非空，NULL → 转发；其余 NULL 官方 2000/段错误 → 转发）。
  if (norm_desc == nullptr || y_desc == nullptr || y == nullptr ||
      dy_desc == nullptr || dy == nullptr || x_desc == nullptr || x == nullptr ||
      alpha == nullptr || beta == nullptr || dx_desc == nullptr || dx == nullptr) {
    return reject(kRejectNullPointer);
  }
  // ③ 描述符（x/dy/dx/y 四快照 + LRN desc；y 虽不被内核消费，形状仍核对
  //    —— 保守面）。
  GetTensorNdDescriptorFn getter = ResolveGetTensorNdDescriptor();
  TensorSnapshot xs, dys, dxs, ysn;
  LrnSnapshot lrn;
  if (!ReadTensorSnapshot(getter, x_desc, &xs) ||
      !ReadTensorSnapshot(getter, dy_desc, &dys) ||
      !ReadTensorSnapshot(getter, dx_desc, &dxs) ||
      !ReadTensorSnapshot(getter, y_desc, &ysn) ||
      !ReadLrnSnapshot(ResolveGetLRNDescriptor(), norm_desc, &lrn)) {
    return reject(kRejectDescGetter);
  }
  // ④ lrnMode == 0。
  if (lrn_mode != CUDNN_LRN_CROSS_CHANNEL_DIM1) {
    return reject(kRejectMode);
  }
  // ⑤ dtype 全 FLOAT。
  if (xs.data_type != CUDNN_DATA_FLOAT || dys.data_type != CUDNN_DATA_FLOAT ||
      dxs.data_type != CUDNN_DATA_FLOAT || ysn.data_type != CUDNN_DATA_FLOAT) {
    return reject(kRejectDataType);
  }
  // ⑥ rank ∈ {3,4,5}（四张量同 rank）。
  if (xs.nb_dims < 3 || xs.nb_dims > 5 || dys.nb_dims != xs.nb_dims ||
      dxs.nb_dims != xs.nb_dims || ysn.nb_dims != xs.nb_dims) {
    return reject(kRejectRank);
  }
  // ⑦ 连续性。
  if (!IsContiguous(xs) || !IsContiguous(dys) || !IsContiguous(dxs) ||
      !IsContiguous(ysn)) {
    return reject(kRejectNonContiguous);
  }
  // ⑧ 形状：四张量同形、dims>0、total ≤ int32、lrnN ∈ [1,16]。
  if (!SameShape(xs, dys) || !SameShape(xs, dxs) || !SameShape(xs, ysn)) {
    return reject(kRejectShape);
  }
  for (int d = 0; d < xs.nb_dims; ++d) {
    if (xs.dims[d] <= 0) {
      return reject(kRejectShape);
    }
  }
  long long total = 0;
  if (!TensorTotal(xs, &total) || total > 2147483647LL) {
    return reject(kRejectShape);
  }
  if (lrn.n == 0 || lrn.n > 16) {
    return reject(kRejectShape);
  }
  // ⑨ alpha/beta == 1/0（host float*）。
  double alpha_val = 0.0, beta_val = 0.0;
  if (!ReadScalarAsDouble(alpha, xs.data_type, &alpha_val) ||
      !ReadScalarAsDouble(beta, xs.data_type, &beta_val) ||
      alpha_val != 1.0 || beta_val != 0.0) {
    return reject(kRejectAlphaBeta);
  }
  // ⑩ 别名（dx 与 x/dy 别名 → 单趟内核读写竞态 → 转发；官方原地语义
  //    未探针 → 保守）。
  if (dx == x || dx == dy) {
    return reject(kRejectInPlace);
  }

  // ── 组装 ───────────────────────────────────────────────────────────────────
  *jobs = LrnBackwardJobs();
  jobs->prob.x = static_cast<const float*>(x);
  jobs->prob.dy = static_cast<const float*>(dy);
  jobs->prob.dx = static_cast<float*>(dx);
  jobs->prob.n_count = xs.dims[0];
  jobs->prob.c_count = xs.dims[1];
  long long hw = 1;
  for (int d = 2; d < xs.nb_dims; ++d) hw *= xs.dims[d];
  jobs->prob.hw = hw;
  jobs->prob.lrn_n = static_cast<int>(lrn.n);
  jobs->prob.a_eff = static_cast<float>(lrn.alpha / static_cast<double>(lrn.n));
  jobs->prob.beta = static_cast<float>(lrn.beta);
  jobs->prob.k = static_cast<float>(lrn.k);
  jobs->prob.alpha_o = 1.0f;
  jobs->prob.beta_o = 0.0f;
  return true;
}

inline bool RunLocalLrnBackward(int sym,
                                const opencuda::cudnn::StreamChoice& choice,
                                LrnBackwardJobs* jobs) {
  const int rc = opencuda::kernels::LaunchC2bLrnBackward(jobs->prob,
                                                         choice.stream);
  return FinishLocal(sym, choice, rc, opencuda::kernels::kC2bNormNoContext);
}

// ════════════════════════════════════════════════════════════════════════════
// DivNorm 前向（means=NULL 准入面）
// ════════════════════════════════════════════════════════════════════════════

inline bool TryBuildLocalDivnForward(
    int sym, cudnnHandle_t handle, cudnnLRNDescriptor_t norm_desc,
    int divn_mode, const void* alpha, const cudnnTensorDescriptor_t x_desc,
    const void* x, const void* means, void* temp, void* temp2,
    const void* beta, const cudnnTensorDescriptor_t y_desc, void* y,
    DivnForwardJobs* jobs) {
  auto reject = [sym](int reason) {
    C2BNoteReject(sym, reason);
    return false;
  };
  if (jobs == nullptr) {
    return reject(kRejectShape);
  }
  // ① handle（NULL：官方段错误 —— 探针）。
  if (handle == nullptr) {
    return reject(kRejectNullHandle);
  }
  // ② 必需指针（means 可空 —— 头文件钉死「NULL → 零均值」且**只准入 NULL**；
  //    temp/temp2：官方要求非空（NULL → 2000 探针），我们内核不写它们但
  //    保守要求非空 —— 官方契约面）。
  if (norm_desc == nullptr || x_desc == nullptr || y_desc == nullptr ||
      alpha == nullptr || beta == nullptr || x == nullptr || temp == nullptr ||
      temp2 == nullptr || y == nullptr) {
    return reject(kRejectNullPointer);
  }
  // ③ 描述符（x/y 快照 + LRN desc）。
  GetTensorNdDescriptorFn getter = ResolveGetTensorNdDescriptor();
  TensorSnapshot xs, ys;
  LrnSnapshot lrn;
  if (!ReadTensorSnapshot(getter, x_desc, &xs) ||
      !ReadTensorSnapshot(getter, y_desc, &ys) ||
      !ReadLrnSnapshot(ResolveGetLRNDescriptor(), norm_desc, &lrn)) {
    return reject(kRejectDescGetter);
  }
  // ④ mode == PRECOMPUTED_MEANS(0)。
  if (divn_mode != CUDNN_DIVNORM_PRECOMPUTED_MEANS) {
    return reject(kRejectMode);
  }
  // ⑤ means 必须 NULL（非 NULL 官方本平台行为不稳 —— divn_fwd2 毒化判例
  //    → 转发，官方行为原样）。
  if (means != nullptr) {
    return reject(kRejectMeans);
  }
  // ⑥ dtype 全 FLOAT。
  if (xs.data_type != CUDNN_DATA_FLOAT || ys.data_type != CUDNN_DATA_FLOAT) {
    return reject(kRejectDataType);
  }
  // ⑦ rank ∈ {4,5}（rank-2/3 官方 2000；两者值级全对 —— divn_sweep/divn_rank5）。
  if (xs.nb_dims != 4 && xs.nb_dims != 5) {
    return reject(kRejectRank);
  }
  if (ys.nb_dims != xs.nb_dims) {
    return reject(kRejectRank);
  }
  // ⑧ 连续性。
  if (!IsContiguous(xs) || !IsContiguous(ys)) {
    return reject(kRejectNonContiguous);
  }
  // ⑨ 形状：x/y 同形、dims>0、total ≤ int32、lrnN ∈ [1,16]。
  if (!SameShape(xs, ys)) {
    return reject(kRejectShape);
  }
  for (int d = 0; d < xs.nb_dims; ++d) {
    if (xs.dims[d] <= 0) {
      return reject(kRejectShape);
    }
  }
  long long total = 0;
  if (!TensorTotal(xs, &total) || total > 2147483647LL) {
    return reject(kRejectShape);
  }
  if (lrn.n == 0 || lrn.n > 16) {
    return reject(kRejectShape);
  }
  // ⑩ alpha/beta == 1/0（host float*）。
  double alpha_val = 0.0, beta_val = 0.0;
  if (!ReadScalarAsDouble(alpha, xs.data_type, &alpha_val) ||
      !ReadScalarAsDouble(beta, ys.data_type, &beta_val) ||
      alpha_val != 1.0 || beta_val != 0.0) {
    return reject(kRejectAlphaBeta);
  }
  // ⑪ in-place（同 LRN：单趟内核竞态 → 转发）。
  if (x == y) {
    return reject(kRejectInPlace);
  }

  // ── 组装 ───────────────────────────────────────────────────────────────────
  *jobs = DivnForwardJobs();
  const int nd = xs.nb_dims - 2;
  jobs->prob.x = static_cast<const float*>(x);
  jobs->prob.y = static_cast<float*>(y);
  jobs->prob.n_count = xs.dims[0];
  jobs->prob.c_count = xs.dims[1];
  long long spatial = 1;
  for (int d = 2; d < xs.nb_dims; ++d) spatial *= xs.dims[d];
  jobs->prob.spatial = spatial;
  jobs->prob.nd = nd;
  if (nd == 2) {
    jobs->prob.d0 = xs.dims[2];  // H
    jobs->prob.d1 = xs.dims[3];  // W
    jobs->prob.d2 = 0;
  } else {
    jobs->prob.d2 = xs.dims[2];  // D
    jobs->prob.d0 = xs.dims[3];  // H
    jobs->prob.d1 = xs.dims[4];  // W
  }
  jobs->prob.lrn_n = static_cast<int>(lrn.n);
  jobs->prob.a_eff = static_cast<float>(
      lrn.alpha / std::pow(static_cast<double>(lrn.n), nd));
  jobs->prob.beta = static_cast<float>(lrn.beta);
  jobs->prob.k = static_cast<float>(lrn.k);
  jobs->prob.alpha_o = 1.0f;
  jobs->prob.beta_o = 0.0f;
  return true;
}

inline bool RunLocalDivnForward(int sym,
                                const opencuda::cudnn::StreamChoice& choice,
                                DivnForwardJobs* jobs) {
  const int rc = opencuda::kernels::LaunchC2bDivNormForward(jobs->prob,
                                                            choice.stream);
  return FinishLocal(sym, choice, rc, opencuda::kernels::kC2bNormNoContext);
}

// ════════════════════════════════════════════════════════════════════════════
// Dropout 反向（real；fwd 是 EP —— 见文件头）
// ════════════════════════════════════════════════════════════════════════════

inline bool TryBuildLocalDropBwd(
    int sym, cudnnHandle_t handle, const cudnnDropoutDescriptor_t drop_desc,
    const cudnnTensorDescriptor_t dy_desc, const void* dy,
    const cudnnTensorDescriptor_t dx_desc, void* dx, void* reserve_space,
    size_t reserve_size, DropBwdJobs* jobs) {
  auto reject = [sym](int reason) {
    C2BNoteReject(sym, reason);
    return false;
  };
  if (jobs == nullptr) {
    return reject(kRejectShape);
  }
  // ① handle（NULL：官方 2000 —— 探针；转发忠实）。
  if (handle == nullptr) {
    return reject(kRejectNullHandle);
  }
  // ② 必需指针（desc/dy/dx/reserve NULL 官方 2000；dydesc/dxdesc NULL
  //    官方**段错误** —— 全部转发）。
  if (drop_desc == nullptr || dy_desc == nullptr || dx_desc == nullptr ||
      dy == nullptr || dx == nullptr || reserve_space == nullptr) {
    return reject(kRejectNullPointer);
  }
  // ③ 描述符：p（官方 getter —— hybrid 正常面）+ reserve 期望尺寸 +
  //    dy/dx 张量快照（读不到不猜 → 转发）。
  GetTensorNdDescriptorFn tgetter = ResolveGetTensorNdDescriptor();
  TensorSnapshot dys, dxs;
  float p = 0.0f;
  size_t reserve_expect = 0;
  if (!ReadDropoutP(ResolveGetDropoutDescriptor(), handle, drop_desc, &p) ||
      !ReadDropoutReserveExpect(ResolveGetDropoutReserveSize(), dy_desc,
                                &reserve_expect) ||
      !ReadTensorSnapshot(tgetter, dy_desc, &dys) ||
      !ReadTensorSnapshot(tgetter, dx_desc, &dxs)) {
    return reject(kRejectDescGetter);
  }
  // ④ dtype 全 FLOAT（BF16 官方 3000；DOUBLE/HALF 值级对但 v1 只 fp32）。
  if (dys.data_type != CUDNN_DATA_FLOAT || dxs.data_type != CUDNN_DATA_FLOAT) {
    return reject(kRejectDataType);
  }
  // ⑤ rank ∈ [2,5]（rank-1 官方 **abort** —— drop_rank2 探针；>5 未探针）。
  if (dys.nb_dims < 2 || dys.nb_dims > 5 || dxs.nb_dims != dys.nb_dims) {
    return reject(kRejectRank);
  }
  // ⑥ 连续性。
  if (!IsContiguous(dys) || !IsContiguous(dxs)) {
    return reject(kRejectNonContiguous);
  }
  // ⑦ 形状：dy/dx 同形、dims>0、total ≤ int32。
  if (!SameShape(dys, dxs)) {
    return reject(kRejectShape);
  }
  for (int d = 0; d < dys.nb_dims; ++d) {
    if (dys.dims[d] <= 0) {
      return reject(kRejectShape);
    }
  }
  long long total = 0;
  if (!TensorTotal(dys, &total) || total > 2147483647LL) {
    return reject(kRejectShape);
  }
  // ⑧ reserveSize ≥ 官方期望（一半官方 2000；+64 超配官方 rc=0 —— 探针；
  //    我们内核只读 ceil(total/8) ≤ 期望字节 → 超配安全）。
  if (reserve_size < reserve_expect) {
    return reject(kRejectShape);
  }
  // ⑨ p ∈ [0,1)（p=1 → scale 无穷 → 转发；p<0 非法域 → 转发）。
  if (!(p >= 0.0f && p < 1.0f)) {
    return reject(kRejectShape);
  }
  // ⑩ 别名（dx==dy：逐元素同址读写本内核安全，但官方原地语义未探针 →
  //    保守转发）。
  if (dx == dy) {
    return reject(kRejectInPlace);
  }

  // ── 组装 ───────────────────────────────────────────────────────────────────
  *jobs = DropBwdJobs();
  jobs->prob.dy = static_cast<const float*>(dy);
  jobs->prob.dx = static_cast<float*>(dx);
  jobs->prob.reserve = static_cast<const unsigned char*>(reserve_space);
  jobs->prob.scale = static_cast<float>(1.0 / (1.0 - static_cast<double>(p)));
  jobs->prob.total = total;
  return true;
}

inline bool RunLocalDropBwd(int sym,
                            const opencuda::cudnn::StreamChoice& choice,
                            DropBwdJobs* jobs) {
  const int rc =
      opencuda::kernels::LaunchC2bDropBwd(jobs->prob, choice.stream);
  return FinishLocal(sym, choice, rc, opencuda::kernels::kC2bDropBwdNoContext);
}

// ════════════════════════════════════════════════════════════════════════════
// PoolingBackward（nd=2 准入面）
// ════════════════════════════════════════════════════════════════════════════

inline bool TryBuildLocalPoolBwd(
    int sym, cudnnHandle_t handle, const cudnnPoolingDescriptor_t pool_desc,
    const void* alpha, const cudnnTensorDescriptor_t y_desc, const void* y,
    const cudnnTensorDescriptor_t dy_desc, const void* dy,
    const cudnnTensorDescriptor_t x_desc, const void* x, const void* beta,
    const cudnnTensorDescriptor_t dx_desc, void* dx, PoolBwdJobs* jobs) {
  auto reject = [sym](int reason) {
    C2BNoteReject(sym, reason);
    return false;
  };
  if (jobs == nullptr) {
    return reject(kRejectShape);
  }
  // ① handle（NULL：官方 2000 —— 探针；PoolingForward 同款不崩溃面）。
  if (handle == nullptr) {
    return reject(kRejectNullHandle);
  }
  // ② 必需指针（官方对全部 NULL 回 2000 —— 探针；y 虽不被内核消费，
  //    官方契约要求非空 → 保守一致）。
  if (pool_desc == nullptr || alpha == nullptr || y_desc == nullptr ||
      y == nullptr || dy_desc == nullptr || dy == nullptr || x_desc == nullptr ||
      x == nullptr || beta == nullptr || dx_desc == nullptr || dx == nullptr) {
    return reject(kRejectNullPointer);
  }
  // ③ 描述符：pooling 快照 + 四张量快照（读不到不猜）。
  PoolSnapshot pool;
  if (!ReadPoolSnapshot(ResolveGetPoolingNdDescriptor(), pool_desc, &pool)) {
    return reject(kRejectDescGetter);
  }
  GetTensorNdDescriptorFn getter = ResolveGetTensorNdDescriptor();
  TensorSnapshot xs, ys, dys, dxs;
  if (!ReadTensorSnapshot(getter, x_desc, &xs) ||
      !ReadTensorSnapshot(getter, y_desc, &ys) ||
      !ReadTensorSnapshot(getter, dy_desc, &dys) ||
      !ReadTensorSnapshot(getter, dx_desc, &dxs)) {
    return reject(kRejectDescGetter);
  }
  // ④ mode ∈ {MAX, AVG_INC, AVG_EXC, MAX_DET}；nan_opt ∈ {0,1}。
  if (pool.mode != CUDNN_POOLING_MAX &&
      pool.mode != CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING &&
      pool.mode != CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING &&
      pool.mode != CUDNN_POOLING_MAX_DETERMINISTIC) {
    return reject(kRejectMode);
  }
  if (pool.nan_opt != CUDNN_NOT_PROPAGATE_NAN &&
      pool.nan_opt != CUDNN_PROPAGATE_NAN) {
    return reject(kRejectMode);
  }
  // ⑤ 空间维数 nd == 2（1D 官方 3000；3D 官方 rc=0 但 MAX 平局未钉死 ——
  //    pb_3d mode0 mismatch=7 → v1 转发，申报在案）。
  if (pool.nb_dims != 2) {
    return reject(kRejectRank);
  }
  // ⑥ dtype 全 FLOAT（四 dtype 官方值级全对 —— pb_dtype_vals；v1 只 fp32）。
  if (xs.data_type != CUDNN_DATA_FLOAT || ys.data_type != CUDNN_DATA_FLOAT ||
      dys.data_type != CUDNN_DATA_FLOAT || dxs.data_type != CUDNN_DATA_FLOAT) {
    return reject(kRejectDataType);
  }
  // ⑦ rank == 4（nd=2 → NCHW）。
  if (xs.nb_dims != 4 || ys.nb_dims != 4 || dys.nb_dims != 4 ||
      dxs.nb_dims != 4) {
    return reject(kRejectRank);
  }
  // ⑧ 连续性。
  if (!IsContiguous(xs) || !IsContiguous(ys) || !IsContiguous(dys) ||
      !IsContiguous(dxs)) {
    return reject(kRejectNonContiguous);
  }
  // ⑨ 形状：window/stride > 0、pad ≥ 0；x/y/dy/dx dims > 0；y 形状 ==
  //    池化输出公式；dy == y 形；dx == x 形；窗积 ≤ 1024；total ≤ int32。
  for (int d = 0; d < 2; ++d) {
    if (pool.window[d] <= 0 || pool.stride[d] <= 0 || pool.padding[d] < 0) {
      return reject(kRejectShape);
    }
  }
  for (int d = 0; d < 4; ++d) {
    if (xs.dims[d] <= 0 || ys.dims[d] <= 0 || dys.dims[d] <= 0 ||
        dxs.dims[d] <= 0) {
      return reject(kRejectShape);
    }
  }
  for (int d = 0; d < 2; ++d) {
    const long long out_dim = (static_cast<long long>(xs.dims[2 + d]) +
                               2 * pool.padding[d] - pool.window[d]) /
                                  pool.stride[d] +
                              1;
    if (out_dim <= 0 || ys.dims[2 + d] != out_dim ||
        dys.dims[2 + d] != out_dim) {
      return reject(kRejectShape);
    }
  }
  if (!SameShape(xs, dxs)) {
    return reject(kRejectShape);
  }
  const long long win_prod =
      static_cast<long long>(pool.window[0]) * pool.window[1];
  if (win_prod > 1024) {
    return reject(kRejectShape);
  }
  long long total = 0;
  if (!TensorTotal(xs, &total) || total > 2147483647LL) {
    return reject(kRejectShape);
  }
  // ⑩ alpha/beta == 1/0（host float*；blend 已钉死未实现 —— pb_blend）。
  double alpha_val = 0.0, beta_val = 0.0;
  if (!ReadScalarAsDouble(alpha, xs.data_type, &alpha_val) ||
      !ReadScalarAsDouble(beta, xs.data_type, &beta_val) ||
      alpha_val != 1.0 || beta_val != 0.0) {
    return reject(kRejectAlphaBeta);
  }
  // ⑪ 别名（dx 与 x/dy 别名 → 原子累加竞态 → 转发）。
  if (dx == x || dx == dy) {
    return reject(kRejectInPlace);
  }

  // ── 组装 ───────────────────────────────────────────────────────────────────
  *jobs = PoolBwdJobs();
  jobs->prob.x = static_cast<const float*>(x);
  jobs->prob.dy = static_cast<const float*>(dy);
  jobs->prob.dx = static_cast<float*>(dx);
  jobs->prob.n_count = xs.dims[0];
  jobs->prob.c_count = xs.dims[1];
  jobs->prob.xh = xs.dims[2];
  jobs->prob.xw = xs.dims[3];
  jobs->prob.yh = ys.dims[2];
  jobs->prob.yw = ys.dims[3];
  jobs->prob.win_h = pool.window[0];
  jobs->prob.win_w = pool.window[1];
  jobs->prob.pad_h = pool.padding[0];
  jobs->prob.pad_w = pool.padding[1];
  jobs->prob.str_h = pool.stride[0];
  jobs->prob.str_w = pool.stride[1];
  jobs->prob.mode = pool.mode;
  jobs->prob.nan_opt = pool.nan_opt;
  return true;
}

inline bool RunLocalPoolBwd(int sym,
                            const opencuda::cudnn::StreamChoice& choice,
                            PoolBwdJobs* jobs) {
  const int rc =
      opencuda::kernels::LaunchC2bPoolBwd(jobs->prob, choice.stream);
  return FinishLocal(sym, choice, rc, opencuda::kernels::kC2bPoolBwdNoContext);
}

}  // namespace c2b
}  // namespace cudnn
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUDNN_CUDNN_C2B_COMMON_H_
