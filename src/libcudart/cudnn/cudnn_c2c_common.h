// OpenCuda · cuDNN · 批 C2c Normalization 新 API 族 —— 共享准入 + 本地执行
// （SA-0145 · T-cudnn-v1-c2c-normalization · 内部头，不导出）
//
// 任务：把 3 个 v7 代 Normalization API 符号 W→T（cuDNN 9.24 仍导出、
// CUDNN_DEPRECATED；**族定位更正**：不是 v8+ 新 API —— 无 BN/LN/IN/GRN 模式
// 枚举，mode 只有 PER_ACTIVATION/PER_CHANNEL，见报告 §1）。
//
// 3 个实现文件（cudnn_c2c_inference.cc / cudnn_c2c_training.cc /
// cudnn_c2c_backward.cc）共用的：
//   * 官方 getter 解析与 desc 快照（复用 cudnn_b1_common.h 的 TensorSnapshot /
//     ReadTensorSnapshot / IsContiguous / ResolveStreamChoice —— B1 已钉死的
//     读取件；**不解引用**官方不透明结构，读不到不猜 → 转发）；
//   * 三符号的准入构建器（TryBuildLocalC2c* —— 判据顺序 = 拒绝原因枚举顺序，
//     首个拒绝即计数；结构判据先于标量判据 —— c2a 顺序纪律）；
//   * 本地执行器（RunLocalC2c* —— 流三态判据 + 入队 + 兜底同步 +
//     RecordCall false；失败窗口语义见 bn_training_launcher.h）。
//
// ── 第 22 次预警的判别结论（新 API vs legacy BN 计算体关系）= **复用** ────────
//
//   * ForwardInference 的 PER_CHANNEL+NORM 与 cudnnBatchNormalization-
//     ForwardInference(SPATIAL) **逐位一致**（inf_pc 探针：bit_mismatch=0，
//     eps∈{1e-5, 0.5} 两档）；PER_ACTIVATION+NORM 的公式与 bn_inference 内核
//     的 per_activation=1 分支同式（inf_pa 探针对 CPU 参照 mismatch=0）。
//     → **直接复用 LaunchBnInference**（bn_inference_launcher，SA-0102；
//     该内核原生支持双 mode —— per_activation 0/1），零新内核。
//   * ForwardTraining 的 PER_CHANNEL 语义与 legacy BN 训练（C2a 已钉死）**完全
//     一致**：y 用 batch biased 统计、running 更新 f*batch+(1-f)*old、
//     run_var 走**无偏** m/(m-1)、resultSaveInvVariance 实为**逆标准差**
//     1/sqrt(biased_var+eps)（train_pc 探针全 mismatch=0 + 双轮链式）
//     → **直接复用 C2a 三段**（LaunchBnTrainingStats + LaunchBnInference +
//     LaunchBnTrainingFinalize），零新内核。
//   * Backward 的 dx/dscale/dbias 与 C2a 反向内核同式（bwd_pc 探针：解析参照
//     + 数值 VJP 双独立互证 mismatch=0；savedInvVariance 按**逆标准差**消费、
//     saved 双 NULL → 官方从 x 重算 —— 内核 saved-null 路径同款）
//     → **直接复用 LaunchBnTrainingBackward**，零新内核。
//
// ── 语义 grounding（全部来自 SA-0145 探针，~/sa0145/probe_out/_run_final.log）─
//
//   * alpha/beta（含反向 4 标量）= **host float***（官方 CPU 侧读；double 缓冲
//     → 低 32 位读成 0 → 输出全 0；设备指针 → 官方段错误 —— err alpha_device
//     三符号同命）；blend 语义已钉死（y = α·norm + β·y_old）但 v1 内核不含
//     blend → 只准入 1.0f/0.0f；
//   * mode 接受域：inf {0,1}（双 mode 值级钉死）；trn/bwd 只 1（PER_CHANNEL ——
//     stats 内核形态 + mode=0 bwd 官方 dx ≠ 官方前向数值梯度 4/120 → 转发）；
//   * normOps 只 0（融合面 ops≥1 × 全部 7 激活 mode 官方本平台全 3000 ——
//     与 C2a Ex 融合「ws 查询绿但引擎无」同款判例）；
//   * algo 只 0（PERSIST(1) 值级逐位一致但官方注记 CC 值域限制 → 保守转发，
//     c2a SPATIAL_PERSISTENT 判例）；groupCnt 只 1（0/2/-1 官方 3000）；
//   * dtype 只 FLOAT（HALF 官方 2000；BF16 官方 3000/2000；DOUBLE 官方 rc=0
//     值对但无 fp64 内核 → 转发）；rank：官方 fwd {4,5}、bwd 只 {4} ——
//     v1 内核 rank-4 → 只准入 4（rank-5 转发，官方自处理）；
//   * eps ≥ 0（0 可；-1 官方 2000）；
//   * 失败模式（err 矩阵全表）：inf/bwd 的 NULL handle/desc 官方**段错误**
//     （转发即忠实，严禁进测试）；trn 全 NULL 2000 无段错误；trn NULL running
//     官方 rc=0 容忍不更新（我们不准入 → 转发）；save/saved 必须配对或全 NULL
//     （单独给 → 官方 2000）；bwd 的 y/dz/normBiasData 不被消费（NULL rc=0、
//     垃圾值无影响 —— ygarbage/dz/bias 探针）；
//   * workspace/reserveSpace：准入面忽略（mode=1 实跑 ws=NULL/0 官方 rc=0 ——
//     train_pc/bwd_pc 探针；ws 查询 helper 对 mode=1 回 2000 但实跑不需要 ——
//     查询件不可靠判例在案）。

#ifndef OPENCUDA_LIBCUDART_CUDNN_CUDNN_C2C_COMMON_H_
#define OPENCUDA_LIBCUDART_CUDNN_CUDNN_C2C_COMMON_H_

#include <cudnn.h>

#include <cstdint>

#include "forward/forward_dispatch.h"
#include "kernels/bn_inference_launcher.h"
#include "kernels/bn_training_launcher.h"
#include "kernels/im2col_launcher.h"  // 只用其中的 SynchronizeStream（兜底同步）
#include "libcudart/cudnn/cudnn_b1_common.h"
#include "libcudart/cudnn/cudnn_c2c_admit_stats.h"
#include "opencuda/opencuda_forward_template.h"

namespace opencuda {
namespace cudnn {
namespace c2c {

using namespace opencuda::cudnn::b1;  // TensorSnapshot 等（B1 已钉死的读取件）

// ── 作业包 ────────────────────────────────────────────────────────────────────
//
// inf：单段（复用推理归一化 —— mean/var 是调用方缓冲，无 scratch）。
struct C2cInfJobs {
  opencuda::kernels::BnInferenceProblem infer;
  int n = 0;
  int c = 0;
  int h = 0;
  int w = 0;
};

// trn：三段（stats → 复用推理归一化 → finalize；与 c2a BnForwardJobs 同构）。
struct C2cTrnJobs {
  opencuda::kernels::BnTrainingStatsProblem stats;
  opencuda::kernels::BnInferenceProblem infer;  // mean/var 由执行器填 scratch
  opencuda::kernels::BnTrainingFinalizeProblem fin;
  int n = 0;
  int c = 0;
  int h = 0;
  int w = 0;
};

// bwd：单内核（dx/dscale/dbias；saved 可空 = 官方重算路径）。
struct C2cBwdJobs {
  opencuda::kernels::BnTrainingBackwardProblem bwd;
  int n = 0;
  int c = 0;
  int h = 0;
  int w = 0;
};

// RecordCall 用的符号名（= 官方符号名，与 C2CSymbolName 同表）。
inline const char* ForwardSymbolName(int sym) {
  return C2CSymbolName(sym);
}

// ── 共用形状核对（stats desc 布局；mode=1 → [1,C,1,1]；mode=0 → [1,C,H,W]）──
//
// 连续性已由 IsContiguous 保证（打包步长）→ 这里只核 dims。
inline bool StatsDescMatchesMode(const TensorSnapshot& s, int mode, int n,
                                 int c, int h, int w) {
  if (s.nb_dims != 4) {
    return false;
  }
  if (s.dims[0] != 1) {
    return false;
  }
  if (mode == 1) {  // PER_CHANNEL：[1,C,1,1]
    return s.dims[1] == c && s.dims[2] == 1 && s.dims[3] == 1;
  }
  // PER_ACTIVATION：[1,C,H,W]
  return s.dims[1] == c && s.dims[2] == h && s.dims[3] == w;
}

// ── ForwardInference 准入构建 ─────────────────────────────────────────────────
//
// 消费链：x/y/scale/bias/mean/var + 4 描述符。zDesc/z/activationDesc 在
// normOps=0 下不被消费（ops0_extra 探针：合法 zDesc/zData/actDesc 给入官方
// rc=0 且 y 逐位不变）→ 不设判据、不读取。
inline bool TryBuildLocalC2cInf(
    int sym, cudnnHandle_t handle, int mode, int norm_ops, int algo,
    const void* alpha, const void* beta, const cudnnTensorDescriptor_t x_desc,
    const void* x, const cudnnTensorDescriptor_t sb_desc, const void* scale,
    const void* bias, const cudnnTensorDescriptor_t mv_desc,
    const void* mean, const void* var, const cudnnTensorDescriptor_t y_desc,
    void* y, double epsilon, int group_cnt, C2cInfJobs* jobs) {
  auto reject = [sym](int reason) {
    C2CNoteReject(sym, reason);
    return false;
  };
  if (jobs == nullptr) {
    return reject(kRejectShape);
  }
  // ① handle 非空（NULL handle：官方**段错误** —— 探针；转发即忠实，
  //    该路径严禁进任何测试，§9.2.1 第 3 条）。
  if (handle == nullptr) {
    return reject(kRejectNullHandle);
  }
  // ② 消费链指针非空（其余 NULL 官方 2000 —— err 矩阵；转发即忠实）。
  if (alpha == nullptr || beta == nullptr || x_desc == nullptr ||
      x == nullptr || sb_desc == nullptr || scale == nullptr ||
      bias == nullptr || mv_desc == nullptr || mean == nullptr ||
      var == nullptr || y_desc == nullptr || y == nullptr) {
    return reject(kRejectNullPointer);
  }
  // ③ 描述符状态：问官方 getter（状态住在官方不透明对象 —— 读不到不猜）。
  GetTensorNdDescriptorFn getter = ResolveGetTensorNdDescriptor();
  TensorSnapshot xs;
  TensorSnapshot ys;
  TensorSnapshot sbs;
  TensorSnapshot mvs;
  if (!ReadTensorSnapshot(getter, x_desc, &xs) ||
      !ReadTensorSnapshot(getter, y_desc, &ys) ||
      !ReadTensorSnapshot(getter, sb_desc, &sbs) ||
      !ReadTensorSnapshot(getter, mv_desc, &mvs)) {
    return reject(kRejectDescGetter);
  }
  // ④ mode ∈ {PER_ACTIVATION(0), PER_CHANNEL(1)}（双 mode 值级钉死 ——
  //    inf_pc/inf_pa 探针；越枚举值官方 3000 → 转发）。
  if (mode != CUDNN_NORM_PER_ACTIVATION && mode != CUDNN_NORM_PER_CHANNEL) {
    return reject(kRejectMode);
  }
  // ⑤ normOps == NORM(0)（融合面官方全 3000 —— inf_act/inf_add 探针）。
  if (norm_ops != CUDNN_NORM_OPS_NORM) {
    return reject(kRejectNormOps);
  }
  // ⑥ algo == STANDARD(0)（PERSIST 值级一致但值域注记 → 保守转发）。
  if (algo != CUDNN_NORM_ALGO_STANDARD) {
    return reject(kRejectAlgo);
  }
  // ⑦ dtype：x/y/stats 全 FLOAT（HALF 2000 / BF16 3000 / DOUBLE 转发 ——
  //    inf_dtypes 探针）。⚠️ 结构判据先于标量判据（枚举头顺序纪律）。
  if (xs.data_type != CUDNN_DATA_FLOAT || ys.data_type != CUDNN_DATA_FLOAT ||
      sbs.data_type != CUDNN_DATA_FLOAT || mvs.data_type != CUDNN_DATA_FLOAT) {
    return reject(kRejectDataType);
  }
  // ⑧ rank：全 4（官方 fwd 收 rank-5 但 v1 内核 rank-4 形态 → 转发；
  //    rank-2/3 官方 2000 —— inf_ranks 探针）。
  if (xs.nb_dims != 4 || ys.nb_dims != 4 || sbs.nb_dims != 4 ||
      mvs.nb_dims != 4) {
    return reject(kRejectRank);
  }
  // ⑨ 连续性（NCHW / stats 打包步长）。
  if (!IsContiguous(xs) || !IsContiguous(ys) || !IsContiguous(sbs) ||
      !IsContiguous(mvs)) {
    return reject(kRejectNonContiguous);
  }
  // ⑩ 形状：x/y 同形且 dims>0；stats desc 按 mode 布局；总量 ≤ int32。
  for (int d = 0; d < 4; ++d) {
    if (xs.dims[d] <= 0 || ys.dims[d] <= 0) {
      return reject(kRejectShape);
    }
  }
  if (ys.dims[0] != xs.dims[0] || ys.dims[1] != xs.dims[1] ||
      ys.dims[2] != xs.dims[2] || ys.dims[3] != xs.dims[3] ||
      ys.strides[0] != xs.strides[0] || ys.strides[1] != xs.strides[1] ||
      ys.strides[2] != xs.strides[2] || ys.strides[3] != xs.strides[3]) {
    return reject(kRejectShape);
  }
  const int n = xs.dims[0];
  const int c = xs.dims[1];
  const int h = xs.dims[2];
  const int w = xs.dims[3];
  if (!StatsDescMatchesMode(sbs, mode, n, c, h, w) ||
      !StatsDescMatchesMode(mvs, mode, n, c, h, w)) {
    return reject(kRejectShape);
  }
  const long long total = static_cast<long long>(n) * c * h * w;
  constexpr long long kMaxTotal = 2147483647LL;
  if (total > kMaxTotal) {
    return reject(kRejectShape);
  }
  // ⑪ epsilon ≥ 0（eps=0 官方 rc=0 值对；-1 官方 2000 —— inf_eps 探针）。
  if (epsilon < 0.0) {
    return reject(kRejectEpsilon);
  }
  // ⑫ groupCnt == 1（头文件「should be set to 1 now」；0/2/-1 官方 3000 ——
  //    inf_group 探针）。
  if (group_cnt != 1) {
    return reject(kRejectGroupCnt);
  }
  // ⑬ alpha/beta == 1.0f/0.0f（**host float*** —— 探针判例；blend 已钉死但
  //    v1 内核不含 blend → 非 1/0 转发，c2a 同款纪律）。
  const float alpha_val = *static_cast<const float*>(alpha);
  const float beta_val = *static_cast<const float*>(beta);
  if (alpha_val != 1.0f || beta_val != 0.0f) {
    return reject(kRejectAlphaBeta);
  }

  // ── 组装 ───────────────────────────────────────────────────────────────────
  *jobs = C2cInfJobs();
  jobs->n = n;
  jobs->c = c;
  jobs->h = h;
  jobs->w = w;
  jobs->infer.x = static_cast<const float*>(x);
  jobs->infer.y = static_cast<float*>(y);
  jobs->infer.scale = static_cast<const float*>(scale);
  jobs->infer.bias = static_cast<const float*>(bias);
  jobs->infer.mean = static_cast<const float*>(mean);
  jobs->infer.var = static_cast<const float*>(var);
  jobs->infer.n_count = n;
  jobs->infer.c_count = c;
  jobs->infer.h_size = h;
  jobs->infer.w_size = w;
  jobs->infer.per_activation =
      (mode == CUDNN_NORM_PER_ACTIVATION) ? 1 : 0;  // 内核双 mode 原生支持
  jobs->infer.epsilon = static_cast<float>(epsilon);
  return true;
}

// ── ForwardInference 本地执行（单段；β=0 → 失败后转发安全：官方全量覆写 y）──
inline bool RunLocalC2cInf(int sym, cudnnHandle_t handle,
                           const C2cInfJobs& jobs) {
  const opencuda::cudnn::StreamChoice choice = ResolveStreamChoice(handle);
  const int rc = opencuda::kernels::LaunchBnInference(jobs.infer, choice.stream);
  if (rc != 0) {
    if (rc == opencuda::kernels::kBNInferNoContext) {
      C2CNoteReject(sym, kRejectLaunchNoContext);
    } else {
      C2CNoteFail(sym);
    }
    return false;
  }
  if (choice.need_sync) {
    if (opencuda::kernels::SynchronizeStream(nullptr) != 0) {
      C2CNoteFail(sym);
      return false;
    }
  }
  opencuda::forward::RecordCall("cudnn", ForwardSymbolName(sym),
                                /*forwarded=*/false);
  C2CNoteLocal(sym);
  return true;
}

// ── ForwardTraining 准入构建 ──────────────────────────────────────────────────
//
// 消费链：x/y/scale/bias/running + 4 描述符。saveMean/saveInvVar 可空但必须
// **配对**（单独给 → 官方 2000 —— trn 探针）。actDesc/zDesc/zData/
// workspace/reserveSpace 在 normOps=0 下不被消费（ops0_extra 探针）→ 不设
// 判据；workspace 官方需求 0（train_pc 探针 ws=NULL/0 rc=0）→ 忽略。
inline bool TryBuildLocalC2cTrn(
    int sym, cudnnHandle_t handle, int mode, int norm_ops, int algo,
    const void* alpha, const void* beta, const cudnnTensorDescriptor_t x_desc,
    const void* x, const cudnnTensorDescriptor_t sb_desc, const void* scale,
    const void* bias, double factor, const cudnnTensorDescriptor_t mv_desc,
    void* run_mean, void* run_var, double epsilon, void* save_mean,
    void* save_inv_var, const cudnnTensorDescriptor_t y_desc, void* y,
    int group_cnt, C2cTrnJobs* jobs) {
  auto reject = [sym](int reason) {
    C2CNoteReject(sym, reason);
    return false;
  };
  if (jobs == nullptr) {
    return reject(kRejectShape);
  }
  // ① handle（NULL handle：trn 官方 2000 无段错误 —— err 矩阵；转发忠实）。
  if (handle == nullptr) {
    return reject(kRejectNullHandle);
  }
  // ② 消费链指针非空（running 必须非空 —— 我们 finalize 必须写 running；
  //    官方对 NULL running rc=0 容忍不更新 → 转发，官方行为原样，c2a 同款）。
  if (alpha == nullptr || beta == nullptr || x_desc == nullptr ||
      x == nullptr || sb_desc == nullptr || scale == nullptr ||
      bias == nullptr || mv_desc == nullptr || run_mean == nullptr ||
      run_var == nullptr || y_desc == nullptr || y == nullptr) {
    return reject(kRejectNullPointer);
  }
  // ③ 描述符读取。
  GetTensorNdDescriptorFn getter = ResolveGetTensorNdDescriptor();
  TensorSnapshot xs;
  TensorSnapshot ys;
  TensorSnapshot sbs;
  TensorSnapshot mvs;
  if (!ReadTensorSnapshot(getter, x_desc, &xs) ||
      !ReadTensorSnapshot(getter, y_desc, &ys) ||
      !ReadTensorSnapshot(getter, sb_desc, &sbs) ||
      !ReadTensorSnapshot(getter, mv_desc, &mvs)) {
    return reject(kRejectDescGetter);
  }
  // ④ mode == PER_CHANNEL(1)。mode=0（PER_ACTIVATION）官方训练面 rc=0 值级对
  //    （train_pa 探针）但我们的 stats 内核是「每通道归约 N*H*W」形态，
  //    PER_ACT 是「每 (c,h,w) 归约 N」→ 需另一内核族 → v1 转发（c2a 同款）。
  if (mode != CUDNN_NORM_PER_CHANNEL) {
    return reject(kRejectMode);
  }
  // ⑤ normOps == NORM(0)（融合面官方全 3000 —— train_act 探针）。
  if (norm_ops != CUDNN_NORM_OPS_NORM) {
    return reject(kRejectNormOps);
  }
  // ⑥ algo == STANDARD(0)（extras 探针：algo=1 值级逐位一致，但保守转发）。
  if (algo != CUDNN_NORM_ALGO_STANDARD) {
    return reject(kRejectAlgo);
  }
  // ⑦ dtype 全 FLOAT（train_dtypes 探针：HALF/BF16 官方 2000；DOUBLE 转发）。
  if (xs.data_type != CUDNN_DATA_FLOAT || ys.data_type != CUDNN_DATA_FLOAT ||
      sbs.data_type != CUDNN_DATA_FLOAT || mvs.data_type != CUDNN_DATA_FLOAT) {
    return reject(kRejectDataType);
  }
  // ⑧ rank 全 4（train_ranks 探针：官方收 rank-5 → 转发；rank-2/3 官方 2000）。
  if (xs.nb_dims != 4 || ys.nb_dims != 4 || sbs.nb_dims != 4 ||
      mvs.nb_dims != 4) {
    return reject(kRejectRank);
  }
  // ⑨ 连续性。
  if (!IsContiguous(xs) || !IsContiguous(ys) || !IsContiguous(sbs) ||
      !IsContiguous(mvs)) {
    return reject(kRejectNonContiguous);
  }
  // ⑩ 形状：x/y 同形且 dims>0；stats desc [1,C,1,1]（mode=1）；m ≥ 2
  //    （无偏方差 var*m/(m-1) 除零防御 + 官方 m=1 行为未验证）；总量 ≤ int32。
  for (int d = 0; d < 4; ++d) {
    if (xs.dims[d] <= 0 || ys.dims[d] <= 0) {
      return reject(kRejectShape);
    }
  }
  if (ys.dims[0] != xs.dims[0] || ys.dims[1] != xs.dims[1] ||
      ys.dims[2] != xs.dims[2] || ys.dims[3] != xs.dims[3] ||
      ys.strides[0] != xs.strides[0] || ys.strides[1] != xs.strides[1] ||
      ys.strides[2] != xs.strides[2] || ys.strides[3] != xs.strides[3]) {
    return reject(kRejectShape);
  }
  const int n = xs.dims[0];
  const int c = xs.dims[1];
  const int h = xs.dims[2];
  const int w = xs.dims[3];
  if (!StatsDescMatchesMode(sbs, 1, n, c, h, w) ||
      !StatsDescMatchesMode(mvs, 1, n, c, h, w)) {
    return reject(kRejectShape);
  }
  const long long m = static_cast<long long>(n) * h * w;
  if (m <= 1) {
    return reject(kRejectShape);
  }
  const long long total = m * c;
  constexpr long long kMaxTotal = 2147483647LL;
  if (total > kMaxTotal) {
    return reject(kRejectShape);
  }
  // ⑪ epsilon ≥ 0。
  if (epsilon < 0.0) {
    return reject(kRejectEpsilon);
  }
  // ⑫ groupCnt == 1。
  if (group_cnt != 1) {
    return reject(kRejectGroupCnt);
  }
  // ⑬ alpha/beta == 1.0f/0.0f（host float*；blend 不实现 → 转发）。
  const float alpha_val = *static_cast<const float*>(alpha);
  const float beta_val = *static_cast<const float*>(beta);
  if (alpha_val != 1.0f || beta_val != 0.0f) {
    return reject(kRejectAlphaBeta);
  }
  // ⑭ factor ∈ [0,1]（官方 [0,1] 外仿射外推 rc=0 —— train_factor 探针，
  //    但外部精度未验证 → 保守转发，c2a 同款）。
  if (!(factor >= 0.0 && factor <= 1.0)) {
    return reject(kRejectFactor);
  }
  // ⑮ save 配对（单独给 → 官方 2000 → 转发；双 NULL → finalize 不写 save）。
  if ((save_mean == nullptr) != (save_inv_var == nullptr)) {
    return reject(kRejectSavePairing);
  }

  // ── 组装 ───────────────────────────────────────────────────────────────────
  *jobs = C2cTrnJobs();
  jobs->n = n;
  jobs->c = c;
  jobs->h = h;
  jobs->w = w;
  jobs->stats.x = static_cast<const float*>(x);
  jobs->stats.n_count = n;
  jobs->stats.c_count = c;
  jobs->stats.h_size = h;
  jobs->stats.w_size = w;
  // scratch 指针由执行器（EnsureBnTrainingScratch）填。
  jobs->infer.x = static_cast<const float*>(x);
  jobs->infer.y = static_cast<float*>(y);
  jobs->infer.scale = static_cast<const float*>(scale);
  jobs->infer.bias = static_cast<const float*>(bias);
  jobs->infer.n_count = n;
  jobs->infer.c_count = c;
  jobs->infer.h_size = h;
  jobs->infer.w_size = w;
  jobs->infer.per_activation = 0;  // 只准入 PER_CHANNEL
  jobs->infer.epsilon = static_cast<float>(epsilon);
  jobs->fin.run_mean = static_cast<float*>(run_mean);
  jobs->fin.run_var = static_cast<float*>(run_var);
  jobs->fin.save_mean = static_cast<float*>(save_mean);
  jobs->fin.save_invstd = static_cast<float*>(save_inv_var);
  jobs->fin.c_count = c;
  jobs->fin.factor = factor;
  jobs->fin.eps = epsilon;
  jobs->fin.m = static_cast<int>(m);
  return true;
}

// ── ForwardTraining 本地执行（三段入队；失败窗口语义见 bn_training_launcher.h
//    —— running/save 只由最后一段 finalize 触碰，前两段失败转发安全）──────────
inline bool RunLocalC2cTrn(int sym, cudnnHandle_t handle, C2cTrnJobs* jobs) {
  if (jobs == nullptr) {
    C2CNoteFail(sym);
    return false;
  }
  const opencuda::cudnn::StreamChoice choice = ResolveStreamChoice(handle);
  void* stream = choice.stream;

  // scratch（stats → 复用推理段的中转；按上下文缓存、只增不缩）。
  const float* scratch_mean = nullptr;
  const float* scratch_var = nullptr;
  const int scratch_rc =
      opencuda::kernels::EnsureBnTrainingScratch(jobs->c, &scratch_mean,
                                                 &scratch_var);
  if (scratch_rc != 0) {
    if (scratch_rc == opencuda::kernels::kBNTrainingNoContext) {
      C2CNoteReject(sym, kRejectLaunchNoContext);
    } else {
      C2CNoteFail(sym);
    }
    return false;
  }
  jobs->stats.scratch_mean = const_cast<float*>(scratch_mean);
  jobs->stats.scratch_var = const_cast<float*>(scratch_var);
  jobs->infer.mean = scratch_mean;
  jobs->infer.var = scratch_var;
  jobs->fin.scratch_mean = scratch_mean;
  jobs->fin.scratch_var = scratch_var;

  // ① stats（只写 scratch —— running/save 未被碰）。
  int rc = opencuda::kernels::LaunchBnTrainingStats(jobs->stats, stream);
  if (rc != 0) {
    if (rc == opencuda::kernels::kBNTrainingNoContext) {
      C2CNoteReject(sym, kRejectLaunchNoContext);
    } else {
      C2CNoteFail(sym);
    }
    return false;
  }
  // ② 归一化 y（**复用** bn_inference 启动器 —— 第 22 次预警判别已钉死）。
  //    入队失败 → running/save 未被碰 → 转发安全（y 由官方全量覆写）。
  rc = opencuda::kernels::LaunchBnInference(jobs->infer, stream);
  if (rc != 0) {
    if (rc == opencuda::kernels::kBNInferNoContext) {
      C2CNoteReject(sym, kRejectLaunchNoContext);
    } else {
      C2CNoteFail(sym);
    }
    return false;
  }
  // ③ finalize（EMA + save；**最后**入队 —— 它失败时 running 未被我们更新，
  //    转发安全：官方重算 y 幂等 + 官方做一次 EMA）。
  rc = opencuda::kernels::LaunchBnTrainingFinalize(jobs->fin, stream);
  if (rc != 0) {
    if (rc == opencuda::kernels::kBNTrainingNoContext) {
      C2CNoteReject(sym, kRejectLaunchNoContext);
    } else {
      C2CNoteFail(sym);
    }
    return false;
  }
  // 兜底路径必须同步（只有「拿不到官方流」那种才同步；正常路径不同步 ——
  // 官方也是异步的）。⚠️ 同步失败 → 转发存在双 EMA 窗口（驱动级故障，
  // 概率≈0 —— 申报在案，见 bn_training_launcher.h）。
  if (choice.need_sync) {
    if (opencuda::kernels::SynchronizeStream(nullptr) != 0) {
      C2CNoteFail(sym);
      return false;
    }
  }
  opencuda::forward::RecordCall("cudnn", ForwardSymbolName(sym),
                                /*forwarded=*/false);
  C2CNoteLocal(sym);
  return true;
}

// ── Backward 准入构建 ─────────────────────────────────────────────────────────
//
// 消费链：x/dy/dx/scale/dscale/dbias + saved（配对或全 NULL）+ 5 描述符
// （x/dy/dx/dSb/mv）。**不消费面**（无判据、不读取）：yDesc/yData（官方不读
// y —— ygarbage 探针 dx 逐位一致；NULL y 官方 rc=0）、dzDesc/dzData（ops=0
// 官方不写 dz —— bwd_dz 探针；NULL dz 官方 rc=0）、normBiasData（ops=0 的
// dx/dscale/dbias 公式不含 bias —— null_bias 探针官方 rc=0）、actDesc、
// workspace/reserveSpace（bwd_pc 探针 ws=NULL/0 rc=0）。
inline bool TryBuildLocalC2cBwd(
    int sym, cudnnHandle_t handle, int mode, int norm_ops, int algo,
    const void* alpha_data_diff, const void* beta_data_diff,
    const void* alpha_param_diff, const void* beta_param_diff,
    const cudnnTensorDescriptor_t x_desc, const void* x,
    const cudnnTensorDescriptor_t dy_desc, const void* dy,
    const cudnnTensorDescriptor_t dx_desc, void* dx,
    const cudnnTensorDescriptor_t dsb_desc, const void* scale, void* dscale,
    void* dbias, double epsilon, const cudnnTensorDescriptor_t mv_desc,
    const void* saved_mean, const void* saved_inv_var, int group_cnt,
    C2cBwdJobs* jobs) {
  auto reject = [sym](int reason) {
    C2CNoteReject(sym, reason);
    return false;
  };
  if (jobs == nullptr) {
    return reject(kRejectShape);
  }
  // ① handle（NULL handle：官方**段错误** —— err 矩阵；转发即忠实，
  //    该路径严禁进任何测试）。
  if (handle == nullptr) {
    return reject(kRejectNullHandle);
  }
  // ② 消费链指针非空（其余 NULL 官方 2000 或 rc=0 不消费 —— err 矩阵）。
  if (alpha_data_diff == nullptr || beta_data_diff == nullptr ||
      alpha_param_diff == nullptr || beta_param_diff == nullptr ||
      x_desc == nullptr || x == nullptr || dy_desc == nullptr || dy == nullptr ||
      dx_desc == nullptr || dx == nullptr || dsb_desc == nullptr ||
      scale == nullptr || dscale == nullptr || dbias == nullptr ||
      mv_desc == nullptr) {
    return reject(kRejectNullPointer);
  }
  // ③ 描述符读取（x/dy/dx/dSb/mv —— y/dz 不读：不消费）。
  GetTensorNdDescriptorFn getter = ResolveGetTensorNdDescriptor();
  TensorSnapshot xs;
  TensorSnapshot dys;
  TensorSnapshot dxs;
  TensorSnapshot sbns;
  TensorSnapshot mvs;
  if (!ReadTensorSnapshot(getter, x_desc, &xs) ||
      !ReadTensorSnapshot(getter, dy_desc, &dys) ||
      !ReadTensorSnapshot(getter, dx_desc, &dxs) ||
      !ReadTensorSnapshot(getter, dsb_desc, &sbns) ||
      !ReadTensorSnapshot(getter, mv_desc, &mvs)) {
    return reject(kRejectDescGetter);
  }
  // ④ mode == PER_CHANNEL(1)。mode=0 官方 bwd rc=0 但 dx ≠ 官方前向数值
  //    梯度（4/120 mismatch，max 361 —— bwd_pa 探针）→ 语义钉不死 → 转发。
  if (mode != CUDNN_NORM_PER_CHANNEL) {
    return reject(kRejectMode);
  }
  // ⑤ normOps == NORM(0)（融合反向官方全 3000 —— bwd_act/bwd_add 探针）。
  if (norm_ops != CUDNN_NORM_OPS_NORM) {
    return reject(kRejectNormOps);
  }
  // ⑥ algo == STANDARD(0)（extras 探针：algo=1 dx 逐位一致，保守转发）。
  if (algo != CUDNN_NORM_ALGO_STANDARD) {
    return reject(kRejectAlgo);
  }
  // ⑦ dtype 全 FLOAT（bwd_dtypes_ranks 探针：HALF 2000；BF16 fwd 2000/bwd
  //    3000；DOUBLE 转发）。
  if (xs.data_type != CUDNN_DATA_FLOAT || dys.data_type != CUDNN_DATA_FLOAT ||
      dxs.data_type != CUDNN_DATA_FLOAT || sbns.data_type != CUDNN_DATA_FLOAT ||
      mvs.data_type != CUDNN_DATA_FLOAT) {
    return reject(kRejectDataType);
  }
  // ⑧ rank 全 4（官方 bwd 接受 {4,5} —— bwd_ranks_clean 干净复检；第一版
  //    探针的「bwd rank-5 → 2000」是 dyData=NULL 混杂。v1 内核 rank-4 形态
  //    → rank-5 转发；rank-2/3 官方 2000）。
  if (xs.nb_dims != 4 || dys.nb_dims != 4 || dxs.nb_dims != 4 ||
      sbns.nb_dims != 4 || mvs.nb_dims != 4) {
    return reject(kRejectRank);
  }
  // ⑨ 连续性。
  if (!IsContiguous(xs) || !IsContiguous(dys) || !IsContiguous(dxs) ||
      !IsContiguous(sbns) || !IsContiguous(mvs)) {
    return reject(kRejectNonContiguous);
  }
  // ⑩ 形状：dy/dx 与 x 同形且 dims>0；stats desc [1,C,1,1]；m ≥ 2；
  //    总量 ≤ int32。
  for (int d = 0; d < 4; ++d) {
    if (xs.dims[d] <= 0 || dys.dims[d] <= 0 || dxs.dims[d] <= 0) {
      return reject(kRejectShape);
    }
  }
  if (dys.dims[0] != xs.dims[0] || dys.dims[1] != xs.dims[1] ||
      dys.dims[2] != xs.dims[2] || dys.dims[3] != xs.dims[3] ||
      dxs.dims[0] != xs.dims[0] || dxs.dims[1] != xs.dims[1] ||
      dxs.dims[2] != xs.dims[2] || dxs.dims[3] != xs.dims[3]) {
    return reject(kRejectShape);
  }
  const int n = xs.dims[0];
  const int c = xs.dims[1];
  const int h = xs.dims[2];
  const int w = xs.dims[3];
  if (!StatsDescMatchesMode(sbns, 1, n, c, h, w) ||
      !StatsDescMatchesMode(mvs, 1, n, c, h, w)) {
    return reject(kRejectShape);
  }
  const long long m = static_cast<long long>(n) * h * w;
  if (m <= 1) {
    return reject(kRejectShape);
  }
  const long long total = m * c;
  constexpr long long kMaxTotal = 2147483647LL;
  if (total > kMaxTotal) {
    return reject(kRejectShape);
  }
  // ⑪ epsilon ≥ 0。
  if (epsilon < 0.0) {
    return reject(kRejectEpsilon);
  }
  // ⑫ groupCnt == 1。
  if (group_cnt != 1) {
    return reject(kRejectGroupCnt);
  }
  // ⑬ 4 标量 == 1.0f/0.0f/1.0f/0.0f（host float*；blend 已钉死（dx =
  //    aD·grad + bD·old）但 v1 内核不含 blend → 非 1/0 转发。**β=0 同时是
  //    「失败后转发安全」的前提** —— 官方全量覆写 dx/dscale/dbias）。
  const float a_dd = *static_cast<const float*>(alpha_data_diff);
  const float b_dd = *static_cast<const float*>(beta_data_diff);
  const float a_pd = *static_cast<const float*>(alpha_param_diff);
  const float b_pd = *static_cast<const float*>(beta_param_diff);
  if (a_dd != 1.0f || b_dd != 0.0f || a_pd != 1.0f || b_pd != 0.0f) {
    return reject(kRejectAlphaBeta);
  }
  // ⑭ saved 配对（单独给 → 官方 2000 → 转发；双 NULL → 内核从 x 重算路径，
  //    与官方 bwd_savednull 探针闭环：dx == 数值 VJP mismatch=0）。
  if ((saved_mean == nullptr) != (saved_inv_var == nullptr)) {
    return reject(kRejectSavePairing);
  }

  // ── 组装 ───────────────────────────────────────────────────────────────────
  *jobs = C2cBwdJobs();
  jobs->n = n;
  jobs->c = c;
  jobs->h = h;
  jobs->w = w;
  jobs->bwd.x = static_cast<const float*>(x);
  jobs->bwd.dy = static_cast<const float*>(dy);
  jobs->bwd.dx = static_cast<float*>(dx);
  jobs->bwd.scale = static_cast<const float*>(scale);
  jobs->bwd.saved_mean = static_cast<const float*>(saved_mean);
  jobs->bwd.saved_invstd = static_cast<const float*>(saved_inv_var);
  jobs->bwd.dscale = static_cast<float*>(dscale);
  jobs->bwd.dbias = static_cast<float*>(dbias);
  jobs->bwd.n_count = n;
  jobs->bwd.c_count = c;
  jobs->bwd.h_size = h;
  jobs->bwd.w_size = w;
  jobs->bwd.eps = static_cast<float>(epsilon);
  return true;
}

// ── Backward 本地执行（单内核；β=0 → 失败后转发安全：官方全量覆写三输出）─────
inline bool RunLocalC2cBwd(int sym, cudnnHandle_t handle,
                           const C2cBwdJobs& jobs) {
  const opencuda::cudnn::StreamChoice choice = ResolveStreamChoice(handle);
  const int rc = opencuda::kernels::LaunchBnTrainingBackward(jobs.bwd,
                                                             choice.stream);
  if (rc != 0) {
    if (rc == opencuda::kernels::kBNTrainingNoContext) {
      C2CNoteReject(sym, kRejectLaunchNoContext);
    } else {
      C2CNoteFail(sym);
    }
    return false;
  }
  if (choice.need_sync) {
    if (opencuda::kernels::SynchronizeStream(nullptr) != 0) {
      C2CNoteFail(sym);
      return false;
    }
  }
  opencuda::forward::RecordCall("cudnn", ForwardSymbolName(sym),
                                /*forwarded=*/false);
  C2CNoteLocal(sym);
  return true;
}

}  // namespace c2c
}  // namespace cudnn
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUDNN_CUDNN_C2C_COMMON_H_