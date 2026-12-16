// OpenCuda · cuDNN · 批 C2a BN 训练族 —— 共享准入 + 本地执行（SA-0143 · 内部头，不导出）
//
// 任务：T-cudnn-v1-c2a-bntraining
//
// 2 个实现文件（cudnn_c2a_forward.cc / cudnn_c2a_backward.cc）共用的：
//   * 官方 getter 解析与 desc 快照（复用 cudnn_b1_common.h 的 TensorSnapshot /
//     ReadTensorSnapshot / IsContiguous / ResolveStreamChoice —— B1 已钉死的
//     读取件；**不解引用**官方不透明结构，读不到不猜 → 转发）；
//   * 前向/反向的准入构建器（TryBuildLocalBn* —— 判据顺序 = 拒绝原因枚举顺序，
//     首个拒绝即计数）；
//   * 本地执行器（RunLocalBn* —— 流三态判据 + 三段入队 + 兜底同步 +
//     RecordCall false；失败窗口语义见 bn_training_launcher.h）。
//
// ── 语义 grounding（全部来自 SA-0143 探针，~/sa0143/probe_out/）──────────────
//
//   * alpha/beta（含反向 4 标量）= **host float***（官方 CPU 侧读；设备指针 →
//     官方解引用设备 VA 段错误 —— 探针定位判例；double 缓冲 → 低 32 位读成 0）；
//   * batch variance = biased（1/m）；running_var 用**无偏**（m/(m-1)）；
//   * resultSaveInvVariance 实为**逆标准差** 1/sqrt(var_biased+eps)；
//   * 反向 savedInvVariance 按**逆标准差**消费（与前向 save 约定闭环）；
//   * 归一化 y 复用 bn_inference 计算体（reuse 探针：训练 y == 推理 y[batch
//     stats]，max_abs 6e-8 = fp32 舍入级）；
//   * 融合面（bnOps ≥ 1）官方本平台全部 3000 → 只准入 bnOps=BN(0)；
//   * mode 只准入 SPATIAL(1)；dtype 只准入 FLOAT；rank 只准入 4（NCHW 连续）。

#ifndef OPENCUDA_LIBCUDART_CUDNN_CUDNN_C2A_COMMON_H_
#define OPENCUDA_LIBCUDART_CUDNN_CUDNN_C2A_COMMON_H_

#include <cudnn.h>

#include <cstdint>

#include "forward/forward_dispatch.h"
#include "kernels/bn_inference_launcher.h"
#include "kernels/bn_training_launcher.h"
#include "kernels/im2col_launcher.h"  // 只用其中的 SynchronizeStream（兜底同步）
#include "libcudart/cudnn/cudnn_b1_common.h"
#include "libcudart/cudnn/cudnn_c2a_admit_stats.h"
#include "opencuda/opencuda_forward_template.h"

namespace opencuda {
namespace cudnn {
namespace c2a {

using namespace opencuda::cudnn::b1;  // TensorSnapshot 等（B1 已钉死的读取件）

// ── 前向作业包（三段：stats → 复用推理归一化 → finalize）─────────────────────
struct BnForwardJobs {
  opencuda::kernels::BnTrainingStatsProblem stats;
  opencuda::kernels::BnInferenceProblem infer;  // mean/var 由执行器填 scratch
  opencuda::kernels::BnTrainingFinalizeProblem fin;
  int n = 0;
  int c = 0;
  int h = 0;
  int w = 0;
};

// ── 反向作业包 ────────────────────────────────────────────────────────────────
struct BnBackwardJobs {
  opencuda::kernels::BnTrainingBackwardProblem bwd;
  int n = 0;
  int c = 0;
  int h = 0;
  int w = 0;
};

// RecordCall 用的符号名（= 官方符号名，与 C2ASymbolName 同表）。
inline const char* ForwardSymbolName(int sym) {
  return C2ASymbolName(sym);
}

// ── 前向准入构建（ForwardTraining / ForwardTrainingEx 共用）───────────────────
//
//   bn_ops < 0      → 非 Ex 符号（跳过 bnOps/actDesc/z 检查）；
//   bn_ops >= 0     → Ex 符号：bnOps 必须 == BN(0)；actDesc 非空则必须可读
//                     （任意 mode —— ops=0 时官方不消费 act，RELU 探针实证）。
//   save_mean/save_invstd 可空但必须**配对**（只给一个 → 官方行为未验证 → 转发）。
inline bool TryBuildLocalBnForward(
    int sym, cudnnHandle_t handle, cudnnBatchNormMode_t mode, int bn_ops,
    const void* alpha, const void* beta, const cudnnTensorDescriptor_t x_desc,
    const void* x, const cudnnTensorDescriptor_t y_desc, void* y,
    const cudnnTensorDescriptor_t bn_desc, const void* bn_scale,
    const void* bn_bias, double factor, void* run_mean, void* run_var,
    double epsilon, void* save_mean, void* save_invstd,
    const cudnnActivationDescriptor_t act_desc, BnForwardJobs* jobs) {
  auto reject = [sym](int reason) {
    C2ANoteReject(sym, reason);
    return false;
  };
  if (jobs == nullptr) {
    return reject(kRejectShape);
  }
  // ① handle 非空（NULL handle：ForwardTraining 官方 2000 —— 探针；转发忠实）。
  if (handle == nullptr) {
    return reject(kRejectNullHandle);
  }
  // ② 必需指针非空（NULL runningMean/Var 官方 rc=0 容忍不更新 —— 但我们内核
  //    必须写 running → 不准入 → 转发，官方行为原样）。
  if (alpha == nullptr || beta == nullptr || x_desc == nullptr ||
      y_desc == nullptr || bn_desc == nullptr || x == nullptr || y == nullptr ||
      bn_scale == nullptr || bn_bias == nullptr || run_mean == nullptr ||
      run_var == nullptr) {
    return reject(kRejectNullPointer);
  }
  // ③ 描述符状态：问官方 getter（状态住在官方不透明对象 —— 读不到不猜）。
  GetTensorNdDescriptorFn getter = ResolveGetTensorNdDescriptor();
  TensorSnapshot xs;
  TensorSnapshot ys;
  TensorSnapshot bs;
  if (!ReadTensorSnapshot(getter, x_desc, &xs) ||
      !ReadTensorSnapshot(getter, y_desc, &ys) ||
      !ReadTensorSnapshot(getter, bn_desc, &bs)) {
    return reject(kRejectDescGetter);
  }
  // Ex 的 actDesc：非空则必须可读（ops=0 时官方不消费 —— RELU 探针实证）。
  if (bn_ops >= 0 && act_desc != nullptr) {
    GetActivationDescriptorFn act_getter = ResolveGetActivationDescriptor();
    cudnnActivationMode_t amode = CUDNN_ACTIVATION_SIGMOID;
    cudnnNanPropagation_t nanopt = CUDNN_NOT_PROPAGATE_NAN;
    double coef = 0.0;
    if (act_getter == nullptr ||
        act_getter(act_desc, &amode, &nanopt, &coef) != CUDNN_STATUS_SUCCESS) {
      return reject(kRejectDescGetter);
    }
  }
  // ④ mode == SPATIAL(1)（PERACT/PERSISTENT → 转发，理由见 admit_stats.h）。
  if (mode != CUDNN_BATCHNORM_SPATIAL) {
    return reject(kRejectMode);
  }
  // ⑤ Ex：bnOps == BN(0)（融合面官方本平台全 3000 —— ex_fuse 探针）。
  if (bn_ops >= 0 && bn_ops != 0) {
    return reject(kRejectBnOps);
  }
  // ⑥ dtype：x/y/bn 全 FLOAT（HALF/BF16 官方 2000；DOUBLE 官方 rc=0 但我们
  //    只有 fp32 内核 → 转发）。⚠️ 结构判据先于标量判据（枚举头顺序纪律）。
  if (xs.data_type != CUDNN_DATA_FLOAT || ys.data_type != CUDNN_DATA_FLOAT ||
      bs.data_type != CUDNN_DATA_FLOAT) {
    return reject(kRejectDataType);
  }
  // ⑦ rank：x/y/bn 全 4 维（rank-5 官方 rc=0 但 v1 内核 NCHW rank-4 形态；
  //    rank-3/2 官方 2000）。
  if (xs.nb_dims != 4 || ys.nb_dims != 4 || bs.nb_dims != 4) {
    return reject(kRejectRank);
  }
  // ⑧ 连续性（NCHW 打包步长；官方对非连续 rc=0 —— 我们内核按连续写 → 转发）。
  if (!IsContiguous(xs) || !IsContiguous(ys) || !IsContiguous(bs)) {
    return reject(kRejectNonContiguous);
  }
  // ⑨ 形状：x/y 同形且 dims>0；bn desc == [1,C,1,1]；m = N*H*W ≥ 2
  //     （无偏方差 var*m/(m-1) 除零防御 + 官方 m=1 行为未验证）；总量 ≤ int32。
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
  if (bs.dims[0] != 1 || bs.dims[2] != 1 || bs.dims[3] != 1 ||
      bs.dims[1] != xs.dims[1] || bs.strides[0] != xs.dims[1] ||
      bs.strides[1] != 1 || bs.strides[2] != 1 || bs.strides[3] != 1) {
    return reject(kRejectShape);
  }
  const long long m = static_cast<long long>(xs.dims[0]) * xs.dims[2] *
                      xs.dims[3];
  if (m <= 1) {
    return reject(kRejectShape);
  }
  const long long total = m * xs.dims[1];
  constexpr long long kMaxTotal = 2147483647LL;
  if (total > kMaxTotal) {
    return reject(kRejectShape);
  }
  // ⑩ epsilon ≥ 0（官方下界 CUDNN_BN_MIN_EPSILON = 0.0，公开头）。
  if (epsilon < 0.0) {
    return reject(kRejectEpsilon);
  }
  // ⑪ alpha/beta == 1.0f/0.0f（**host float*** —— 探针判例；blend 已钉死但
  //    v1 内核不含 blend → 非 1/0 转发，SA-0097/0102 同款纪律）。
  const float alpha_val = *static_cast<const float*>(alpha);
  const float beta_val = *static_cast<const float*>(beta);
  if (alpha_val != 1.0f || beta_val != 0.0f) {
    return reject(kRejectAlphaBeta);
  }
  // ⑫ factor ∈ [0,1]（官方对任意 double rc=0 仿射外推 —— 但 [0,1] 外内部
  //    精度未验证 → 保守转发）。
  if (!(factor >= 0.0 && factor <= 1.0)) {
    return reject(kRejectFactor);
  }
  // ⑬ save 配对（只给一个 → 官方行为未验证 → 转发）。
  if ((save_mean == nullptr) != (save_invstd == nullptr)) {
    return reject(kRejectSavePairing);
  }

  // ── 组装 ───────────────────────────────────────────────────────────────────
  *jobs = BnForwardJobs();
  jobs->n = xs.dims[0];
  jobs->c = xs.dims[1];
  jobs->h = xs.dims[2];
  jobs->w = xs.dims[3];
  jobs->stats.x = static_cast<const float*>(x);
  jobs->stats.n_count = jobs->n;
  jobs->stats.c_count = jobs->c;
  jobs->stats.h_size = jobs->h;
  jobs->stats.w_size = jobs->w;
  // scratch 指针由执行器（EnsureBnTrainingScratch）填。
  jobs->infer.x = static_cast<const float*>(x);
  jobs->infer.y = static_cast<float*>(y);
  jobs->infer.scale = static_cast<const float*>(bn_scale);
  jobs->infer.bias = static_cast<const float*>(bn_bias);
  jobs->infer.n_count = jobs->n;
  jobs->infer.c_count = jobs->c;
  jobs->infer.h_size = jobs->h;
  jobs->infer.w_size = jobs->w;
  jobs->infer.per_activation = 0;  // SPATIAL
  jobs->infer.epsilon = static_cast<float>(epsilon);
  jobs->fin.run_mean = static_cast<float*>(run_mean);
  jobs->fin.run_var = static_cast<float*>(run_var);
  jobs->fin.save_mean = static_cast<float*>(save_mean);
  jobs->fin.save_invstd = static_cast<float*>(save_invstd);
  jobs->fin.c_count = jobs->c;
  jobs->fin.factor = factor;
  jobs->fin.eps = epsilon;
  jobs->fin.m = static_cast<int>(m);
  return true;
}

// ── 前向本地执行（三段入队；失败窗口语义见 bn_training_launcher.h）───────────
//
//   返回 true = 本地完成（RecordCall false 已打）；false = 调用方应转发。
//   失败归因：无上下文 → kRejectLaunchNoContext；其余（scratch 分配/启动/
//   同步）→ C2ANoteFail（随后仍转发）。
inline bool RunLocalBnForward(int sym, cudnnHandle_t handle,
                              BnForwardJobs* jobs) {
  if (jobs == nullptr) {
    C2ANoteFail(sym);
    return false;
  }
  // 流三态判据（cudnn_conv_stream.h 纯函数；与 S 线 conv/BN 推理同一套）。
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
      C2ANoteReject(sym, kRejectLaunchNoContext);
    } else {
      C2ANoteFail(sym);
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
      C2ANoteReject(sym, kRejectLaunchNoContext);
    } else {
      C2ANoteFail(sym);
    }
    return false;
  }
  // ② 归一化 y（**复用** bn_inference 启动器 —— 值级判别已钉死）。
  //    入队失败 → running/save 未被碰 → 转发安全（y 由官方全量覆写）。
  rc = opencuda::kernels::LaunchBnInference(jobs->infer, stream);
  if (rc != 0) {
    if (rc == opencuda::kernels::kBNInferNoContext) {
      C2ANoteReject(sym, kRejectLaunchNoContext);
    } else {
      C2ANoteFail(sym);
    }
    return false;
  }
  // ③ finalize（EMA + save；**最后**入队 —— 它失败时 running 未被我们更新，
  //    转发安全：官方重算 y 幂等 + 官方做一次 EMA）。
  rc = opencuda::kernels::LaunchBnTrainingFinalize(jobs->fin, stream);
  if (rc != 0) {
    if (rc == opencuda::kernels::kBNTrainingNoContext) {
      C2ANoteReject(sym, kRejectLaunchNoContext);
    } else {
      C2ANoteFail(sym);
    }
    return false;
  }
  // 兜底路径必须同步（只有「拿不到官方流」那种才同步；正常路径不同步 ——
  // 官方也是异步的，SA-0029/0102 同款）。⚠️ 同步失败 → 转发存在双 EMA 窗口
  // （驱动级故障，概率≈0 —— 申报在案，见 launcher.h）。
  if (choice.need_sync) {
    const int sync_rc = opencuda::kernels::SynchronizeStream(nullptr);
    if (sync_rc != 0) {
      C2ANoteFail(sym);
      return false;
    }
  }
  // 本地路径要手动打点（转发层即探针，§6.2）。
  opencuda::forward::RecordCall("cudnn", ForwardSymbolName(sym),
                                /*forwarded=*/false);
  C2ANoteLocal(sym);
  return true;
}

// ── 反向准入构建（Backward / BackwardEx 共用）────────────────────────────────
//
//   bn_ops < 0   → 非 Ex 符号（y_desc/dz_desc 传 nullptr 哨兵；跳过检查）；
//   bn_ops >= 0  → Ex：y/dz 描述符与数据必须非空且可读同形（ops=0 时官方
//                  不消费它们 —— dz 未触碰探针实证；但「官方是否校验 garbage
//                  dzDesc」未验证 → 保守：读得到且与 x 同形才准入）；
//                  actDesc 非空则必须可读。
inline bool TryBuildLocalBnBackward(
    int sym, cudnnHandle_t handle, cudnnBatchNormMode_t mode, int bn_ops,
    const void* alpha_data_diff, const void* beta_data_diff,
    const void* alpha_param_diff, const void* beta_param_diff,
    const cudnnTensorDescriptor_t x_desc, const void* x,
    const cudnnTensorDescriptor_t dy_desc, const void* dy,
    const cudnnTensorDescriptor_t dx_desc, void* dx,
    const cudnnTensorDescriptor_t bn_desc, const void* bn_scale,
    void* dscale, void* dbias, double epsilon, const void* saved_mean,
    const void* saved_invstd, const cudnnActivationDescriptor_t act_desc,
    const cudnnTensorDescriptor_t y_desc, const void* y,
    const cudnnTensorDescriptor_t dz_desc, void* dz, BnBackwardJobs* jobs) {
  auto reject = [sym](int reason) {
    C2ANoteReject(sym, reason);
    return false;
  };
  if (jobs == nullptr) {
    return reject(kRejectShape);
  }
  // ① handle（NULL handle：Backward 官方**段错误** —— 探针；转发即忠实，
  //    该路径严禁进任何测试，§9.2.1 第 3 条）。
  if (handle == nullptr) {
    return reject(kRejectNullHandle);
  }
  // ② 必需指针非空（Ex 的 y/dz 亦须非空 —— 保守面；NULL x/dy/dx 官方 2000）。
  if (alpha_data_diff == nullptr || beta_data_diff == nullptr ||
      alpha_param_diff == nullptr || beta_param_diff == nullptr ||
      x_desc == nullptr || x == nullptr || dy_desc == nullptr || dy == nullptr ||
      dx_desc == nullptr || dx == nullptr || bn_desc == nullptr ||
      bn_scale == nullptr || dscale == nullptr || dbias == nullptr) {
    return reject(kRejectNullPointer);
  }
  if (bn_ops >= 0 &&
      (y_desc == nullptr || y == nullptr || dz_desc == nullptr || dz == nullptr)) {
    return reject(kRejectNullPointer);
  }
  // ③ 描述符读取（x/dy/dx/bn；Ex 加 y/dz —— 读不到不猜）。
  GetTensorNdDescriptorFn getter = ResolveGetTensorNdDescriptor();
  TensorSnapshot xs;
  TensorSnapshot dys;
  TensorSnapshot dxs;
  TensorSnapshot bns;
  if (!ReadTensorSnapshot(getter, x_desc, &xs) ||
      !ReadTensorSnapshot(getter, dy_desc, &dys) ||
      !ReadTensorSnapshot(getter, dx_desc, &dxs) ||
      !ReadTensorSnapshot(getter, bn_desc, &bns)) {
    return reject(kRejectDescGetter);
  }
  if (bn_ops >= 0) {
    TensorSnapshot ysn;
    TensorSnapshot dzsn;
    if (!ReadTensorSnapshot(getter, y_desc, &ysn) ||
        !ReadTensorSnapshot(getter, dz_desc, &dzsn)) {
      return reject(kRejectDescGetter);
    }
    // 保守：Ex 的 y/dz 与 x 同形（探针用的就是同形合法 desc；官方对异形
    // desc 的校验行为未验证 → 异形转发）。
    if (ysn.nb_dims != xs.nb_dims || dzsn.nb_dims != xs.nb_dims) {
      return reject(kRejectShape);
    }
    for (int d = 0; d < xs.nb_dims; ++d) {
      if (ysn.dims[d] != xs.dims[d] || dzsn.dims[d] != xs.dims[d]) {
        return reject(kRejectShape);
      }
    }
  }
  // Ex 的 actDesc：非空则必须可读（ops=0 官方不消费 —— 结构论证 + BNONLY+RELU
  // 探针 dx 逐位一致）。
  if (bn_ops >= 0 && act_desc != nullptr) {
    // 可读性经官方 getter（b1 已解析）；mode 任意（ops=0 不消费）。
    cudnnActivationMode_t amode = CUDNN_ACTIVATION_SIGMOID;
    cudnnNanPropagation_t nanopt = CUDNN_NOT_PROPAGATE_NAN;
    double coef = 0.0;
    GetActivationDescriptorFn act_getter = ResolveGetActivationDescriptor();
    if (act_getter == nullptr ||
        act_getter(act_desc, &amode, &nanopt, &coef) != CUDNN_STATUS_SUCCESS) {
      return reject(kRejectDescGetter);
    }
  }
  // ④ mode == SPATIAL。
  if (mode != CUDNN_BATCHNORM_SPATIAL) {
    return reject(kRejectMode);
  }
  // ⑤ Ex：bnOps == BN(0)（融合反向官方本平台 3000 —— bwd_ex 探针）。
  if (bn_ops >= 0 && bn_ops != 0) {
    return reject(kRejectBnOps);
  }
  // ⑥ dtype 全 FLOAT（⚠️ 结构判据先于标量判据 —— 枚举头顺序纪律）。
  if (xs.data_type != CUDNN_DATA_FLOAT || dys.data_type != CUDNN_DATA_FLOAT ||
      dxs.data_type != CUDNN_DATA_FLOAT || bns.data_type != CUDNN_DATA_FLOAT) {
    return reject(kRejectDataType);
  }
  // ⑧ rank 全 4。
  if (xs.nb_dims != 4 || dys.nb_dims != 4 || dxs.nb_dims != 4 ||
      bns.nb_dims != 4) {
    return reject(kRejectRank);
  }
  // ⑧ 连续性。
  if (!IsContiguous(xs) || !IsContiguous(dys) || !IsContiguous(dxs) ||
      !IsContiguous(bns)) {
    return reject(kRejectNonContiguous);
  }
  // ⑨ 形状：x/dy/dx 同形且 dims>0；bn == [1,C,1,1]；m ≥ 2；总量 ≤ int32。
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
  if (bns.dims[0] != 1 || bns.dims[2] != 1 || bns.dims[3] != 1 ||
      bns.dims[1] != xs.dims[1] || bns.strides[0] != xs.dims[1] ||
      bns.strides[1] != 1 || bns.strides[2] != 1 || bns.strides[3] != 1) {
    return reject(kRejectShape);
  }
  const long long m = static_cast<long long>(xs.dims[0]) * xs.dims[2] *
                      xs.dims[3];
  if (m <= 1) {
    return reject(kRejectShape);
  }
  const long long total = m * xs.dims[1];
  constexpr long long kMaxTotal = 2147483647LL;
  if (total > kMaxTotal) {
    return reject(kRejectShape);
  }
  // ⑩ epsilon ≥ 0。
  if (epsilon < 0.0) {
    return reject(kRejectEpsilon);
  }
  // ⑪ 4 标量 == 1.0f/0.0f（host float*；blend 已钉死（C 探针：dx =
  //    aD·grad + bD·old）但 v1 内核不含 blend → 非 1/0 转发。β=0 同时是
  //    「失败后转发安全」的前提 —— 官方全量覆写 dx/dscale/dbias）。
  const float a_dd = *static_cast<const float*>(alpha_data_diff);
  const float b_dd = *static_cast<const float*>(beta_data_diff);
  const float a_pd = *static_cast<const float*>(alpha_param_diff);
  const float b_pd = *static_cast<const float*>(beta_param_diff);
  if (a_dd != 1.0f || b_dd != 0.0f || a_pd != 1.0f || b_pd != 0.0f) {
    return reject(kRejectAlphaBeta);
  }
  // ⑫ saved 配对（只给一个 → 官方行为未验证 → 转发）。
  if ((saved_mean == nullptr) != (saved_invstd == nullptr)) {
    return reject(kRejectSavePairing);
  }

  // ── 组装 ───────────────────────────────────────────────────────────────────
  *jobs = BnBackwardJobs();
  jobs->n = xs.dims[0];
  jobs->c = xs.dims[1];
  jobs->h = xs.dims[2];
  jobs->w = xs.dims[3];
  jobs->bwd.x = static_cast<const float*>(x);
  jobs->bwd.dy = static_cast<const float*>(dy);
  jobs->bwd.dx = static_cast<float*>(dx);
  jobs->bwd.scale = static_cast<const float*>(bn_scale);
  jobs->bwd.saved_mean = static_cast<const float*>(saved_mean);
  jobs->bwd.saved_invstd = static_cast<const float*>(saved_invstd);
  jobs->bwd.dscale = static_cast<float*>(dscale);
  jobs->bwd.dbias = static_cast<float*>(dbias);
  jobs->bwd.n_count = jobs->n;
  jobs->bwd.c_count = jobs->c;
  jobs->bwd.h_size = jobs->h;
  jobs->bwd.w_size = jobs->w;
  jobs->bwd.eps = static_cast<float>(epsilon);
  return true;
}

// ── 反向本地执行（单内核；β=0 → 失败后转发安全：官方全量覆写三输出）─────────
inline bool RunLocalBnBackward(int sym, cudnnHandle_t handle,
                               const BnBackwardJobs& jobs) {
  const opencuda::cudnn::StreamChoice choice = ResolveStreamChoice(handle);
  const int rc = opencuda::kernels::LaunchBnTrainingBackward(jobs.bwd,
                                                             choice.stream);
  if (rc != 0) {
    if (rc == opencuda::kernels::kBNTrainingNoContext) {
      C2ANoteReject(sym, kRejectLaunchNoContext);
    } else {
      C2ANoteFail(sym);
    }
    return false;
  }
  if (choice.need_sync) {
    const int sync_rc = opencuda::kernels::SynchronizeStream(nullptr);
    if (sync_rc != 0) {
      C2ANoteFail(sym);
      return false;
    }
  }
  opencuda::forward::RecordCall("cudnn", ForwardSymbolName(sym),
                                /*forwarded=*/false);
  C2ANoteLocal(sym);
  return true;
}

}  // namespace c2a
}  // namespace cudnn
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUDNN_CUDNN_C2A_COMMON_H_
