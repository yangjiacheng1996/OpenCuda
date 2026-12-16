// OpenCuda · cuDNN · 「自己算 BatchNormalization 训练前向」的强定义
//
// 任务：T-cudnn-v1-c2a-bntraining · SA-0143（cudnn 阶段批 C2a —— BN 训练族）
//
// ── 本文件负责的符号 ──────────────────────────────────────────────────────────
//
//   cudnnBatchNormalizationForwardTraining      （训练前向 + running stats 更新）
//   cudnnBatchNormalizationForwardTrainingEx    （+ z 残差 + bias + activation
//                                                融合 + workspace 模式 —— 但
//                                                融合面官方本平台全 3000，
//                                                只准入 bnOps=BN，见下）
//
//   全部 observed=0（legacy 覆盖率爬坡；full_surface.csv W 行，PM fact-base
//   实核 2026-12-16）。族邻 cudnnBatchNormalizationForwardInference 已 T
//   （bn_inference，SA-0102）—— 本文件是 BN 族的**训练面**。
//
// ── 设计：准入 → 三段自研（stats → 复用推理归一化 → finalize）；其余一律转发 ──
//
//   与 cudnn_bn_inference.cc 同一纪律：
//   1. **准入面**（TryBuildLocalBnForward）只放行「官方行为已实测 + 自研内核
//      已数值验证」的组合；每个拒绝点记一个 reason 计数（首个拒绝即计数）；
//   2. 准入通过 → 流三态判据（cudnn_conv_stream.h）→ 三段入队（见
//      bn_training_launcher.h 的失败窗口语义：running/save 只由最后一段
//      finalize 触碰，前两段失败转发安全）；
//   3. 其余一切 → **转发放行**，官方自己面对（错误码原样透传，§5.3）。
//
// ── 语义 grounding（官方公开头 cudnn_ops_v9.h + SA-0143 探针实测）──────────
//
//   探针全表见 docs/reports/surface/SA-0143.md（~/sa0143/probe_out/）：
//   * y = BN(x) 用 **batch** 统计（SPATIAL：每通道 N*H*W 归约）；batch variance
//     = **biased**（1/m）—— fwd_basic A：y vs biased 参照 mismatch=0、vs
//     unbiased mismatch=80 → 钉死；
//   * running 更新 = f*batch + (1-f)*old（头文件公式；6 轮多因子迭代探针钉死
//     方向：|official-ema|=1.8e-7 vs |official-alt|=4.8e-1）；**run_var 用
//     无偏方差** var*m/(m-1)（A/F 探针钉死）；
//   * resultSaveMean = batch mean；resultSaveInvVariance = **逆标准差**
//     1/sqrt(var_biased+eps)（名字骗人！A/E 探针钉死，eps 两档均验）；
//   * alpha/beta = **host float***（C 探针：double 缓冲 → y 全 0；设备指针 →
//     官方段错误 —— 探针定位判例）；blend 语义 y = α·bn + β·y_old 已钉死
//     （B 探针）但 v1 内核不含 blend → 只准入 α=1/β=0；
//   * in-place（x==y）byte 级一致（D 探针）；
//   * 归一化计算体**复用** bn_inference（reuse 探针：训练 y == 推理 y[batch
//     stats] max_abs 6e-8 = fp32 舍入级 → 第 20 次预警的判别结论 = **复用**）；
//   * 接受域（dtypes/ranks/modes/ws/ex_fuse 探针）：dtype 只 FLOAT（HALF/BF16
//     官方 2000；DOUBLE 官方 rc=0 但我们无 fp64 内核 → 转发）；rank 只 4
//     （rank-5 官方 rc=0 → 转发；rank-3/2 官方 2000）；mode 只 SPATIAL
//     （PERACT 值级全对但需另一内核族 → 转发；PERSISTENT 值同 SPATIAL 但官方
//     注记值域限制 → 转发）；融合面（bnOps ≥ 1 × 全部 7 激活 mode）官方本平台
//     **全部 3000 NOT_SUPPORTED**（ws 查询 0 但实跑 3000 —— 融合引擎不存在于
//     legacy 面）→ 只准入 bnOps=BN(0)；
//   * 失败模式：ForwardTraining 的 NULL handle/desc/x/y/scale/bias/alpha/beta
//     官方全 2000 无段错误（与 Backward 不同命 —— bwd 的 NULL handle/desc 是
//     段错误）；NULL runningMean/Var 官方 rc=0（容忍不更新；我们不准入 →
//     转发，行为原样）。
//
// ── 句柄方案（红线 D；与 SA-0102 一致）───────────────────────────────────────
//
//   cudnnCreate 仍转发官方 → handle 是**官方不透明形态**。本文件不解引用它：
//   * 流：问官方公开 getter cudnnGetStream（ResolveAs → 改名副本；三态判据）；
//   * 描述符状态：问官方公开 getter cudnnGetTensorNdDescriptor。
//
// ── 注释与签名的写法（PM 已实测的坑，别改）─────────────────────────────────
//
// tools/forward/gen_forwarders.py 的 discover_implemented() 用正则扫
// src/libcudart/** 下的强定义，据此跳过为这些符号生成弱桩：
//   * 真正的定义**必须能被「行首完整定义形态」的正则认出**（定义写在一行里）；
//   * 块注释里独占一行的完整签名会被误判 → 本文件只用 // 行注释，
//     且不在注释里写出完整形态的签名。

#include <cudnn.h>

#include "libcudart/cudnn/cudnn_c2a_common.h"

// 执行一次 BN 训练前向（准入 → 三段自研；其余转发放行）。
extern "C" cudnnStatus_t cudnnBatchNormalizationForwardTraining(cudnnHandle_t handle, cudnnBatchNormMode_t mode, const void *alpha, const void *beta, const cudnnTensorDescriptor_t xDesc, const void *x, const cudnnTensorDescriptor_t yDesc, void *y, const cudnnTensorDescriptor_t bnScaleBiasMeanVarDesc, const void *bnScale, const void *bnBias, double exponentialAverageFactor, void *resultRunningMean, void *resultRunningVariance, double epsilon, void *resultSaveMean, void *resultSaveInvVariance) {
  opencuda::cudnn::c2a::BnForwardJobs jobs;
  // bn_ops = -1 → 非 Ex 符号（跳过 bnOps/actDesc 检查）；act_desc = nullptr。
  if (opencuda::cudnn::c2a::TryBuildLocalBnForward(
          opencuda::cudnn::c2a::kSymFwdTrain, handle, mode, -1, alpha, beta,
          xDesc, x, yDesc, y, bnScaleBiasMeanVarDesc, bnScale, bnBias,
          exponentialAverageFactor, resultRunningMean, resultRunningVariance,
          epsilon, resultSaveMean, resultSaveInvVariance, nullptr, &jobs) &&
      opencuda::cudnn::c2a::RunLocalBnForward(
          opencuda::cudnn::c2a::kSymFwdTrain, handle, &jobs)) {
    return CUDNN_STATUS_SUCCESS;
  }
  // 转发放行（参数与返回值原样透传，§5.3「不要伪造成功」）。
  opencuda::cudnn::c2a::C2ANoteForwarded(opencuda::cudnn::c2a::kSymFwdTrain);
  return OPENCUDA_FORWARD_LIBRARY(
      "cudnn", cudnnBatchNormalizationForwardTraining, handle, mode, alpha,
      beta, xDesc, x, yDesc, y, bnScaleBiasMeanVarDesc, bnScale, bnBias,
      exponentialAverageFactor, resultRunningMean, resultRunningVariance,
      epsilon, resultSaveMean, resultSaveInvVariance);
}

// 执行一次 BN 训练前向 Ex（融合面只准入 bnOps=BN —— 其余官方 3000 原样透传）。
extern "C" cudnnStatus_t cudnnBatchNormalizationForwardTrainingEx(cudnnHandle_t handle, cudnnBatchNormMode_t mode, cudnnBatchNormOps_t bnOps, const void *alpha, const void *beta, const cudnnTensorDescriptor_t xDesc, const void *xData, const cudnnTensorDescriptor_t zDesc, const void *zData, const cudnnTensorDescriptor_t yDesc, void *yData, const cudnnTensorDescriptor_t bnScaleBiasMeanVarDesc, const void *bnScale, const void *bnBias, double exponentialAverageFactor, void *resultRunningMean, void *resultRunningVariance, double epsilon, void *resultSaveMean, void *resultSaveInvVariance, cudnnActivationDescriptor_t activationDesc, void *workspace, size_t workSpaceSizeInBytes, void *reserveSpace, size_t reserveSpaceSizeInBytes) {
  opencuda::cudnn::c2a::BnForwardJobs jobs;
  // workspace/reserveSpace 不透给作业包：SPATIAL fp32 官方需求 = 0（ws 探针），
  // 我们三段自研也不需要 → 准入面忽略之（官方对任意 workspace 值 rc=0 实证）。
  if (opencuda::cudnn::c2a::TryBuildLocalBnForward(
          opencuda::cudnn::c2a::kSymFwdTrainEx, handle, mode,
          static_cast<int>(bnOps), alpha, beta, xDesc, xData, yDesc, yData,
          bnScaleBiasMeanVarDesc, bnScale, bnBias, exponentialAverageFactor,
          resultRunningMean, resultRunningVariance, epsilon, resultSaveMean,
          resultSaveInvVariance, activationDesc, &jobs) &&
      opencuda::cudnn::c2a::RunLocalBnForward(
          opencuda::cudnn::c2a::kSymFwdTrainEx, handle, &jobs)) {
    return CUDNN_STATUS_SUCCESS;
  }
  opencuda::cudnn::c2a::C2ANoteForwarded(opencuda::cudnn::c2a::kSymFwdTrainEx);
  return OPENCUDA_FORWARD_LIBRARY(
      "cudnn", cudnnBatchNormalizationForwardTrainingEx, handle, mode, bnOps,
      alpha, beta, xDesc, xData, zDesc, zData, yDesc, yData,
      bnScaleBiasMeanVarDesc, bnScale, bnBias, exponentialAverageFactor,
      resultRunningMean, resultRunningVariance, epsilon, resultSaveMean,
      resultSaveInvVariance, activationDesc, workspace, workSpaceSizeInBytes,
      reserveSpace, reserveSpaceSizeInBytes);
}
