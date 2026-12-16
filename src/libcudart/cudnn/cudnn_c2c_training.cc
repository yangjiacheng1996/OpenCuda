// OpenCuda · cuDNN · 「自己算 Normalization 训练前向（v7 代 API）」的强定义
//
// 任务：T-cudnn-v1-c2c-normalization · SA-0145（cudnn 阶段批 C2c）
//
// ── 本文件负责的符号 ──────────────────────────────────────────────────────────
//
//   cudnnNormalizationForwardTraining（v7 代 Normalization API 训练前向 +
//   running stats 更新；CUDNN_DEPRECATED —— 族定位更正见 inference 文件头与
//   报告 §1）。observed=0（legacy 覆盖率爬坡）。
//
// ── 设计：准入 → 三段复用（stats → 复用推理归一化 → finalize；与 C2a 同构）──
//
//   与 cudnn_c2a_forward.cc 同一纪律（准入面/转发透传/句柄方案/签名写法 ——
//   逐条理由见那边文件头与 bn_training_launcher.h）。
//
// ── 语义 grounding（官方公开头 cudnn_ops.h + SA-0145 探针实测）──────────────
//
//   探针全表见 docs/reports/surface/SA-0145.md（~/sa0145/probe_out/）：
//   * y 用 **batch** 统计（PER_CHANNEL：每通道 N*H*W 归约，biased 1/m）——
//     train_pc 探针对 CPU 参照 mismatch=0；
//   * running 更新 = f*batch + (1-f)*old（runmean mismatch=0）；**run_var 用
//     无偏方差** var*m/(m-1)（runvar unbiased 假设 mismatch=0、biased 假设
//     mismatch=3 拒）—— **与 C2a legacy BN 训练判例完全一致**；
//   * resultSaveMean = batch mean（mismatch=0）；resultSaveInvVariance 实为
//     **逆标准差** 1/sqrt(biased_var+eps)（名字骗人！invstd 假设 mismatch=0、
//     invvar 假设 mismatch=3 拒）—— C2a 判例同款；
//   * 多轮链式（round2 factor=0.9 续 running）y/runmean mismatch=0 —— 迭代
//     一致性钉死（纪律⑤⑥）；
//   * alpha/beta = **host float***（同族判例）；blend 不实现 → 只准入 1/0；
//   * factor ∈ [0,1]（官方 [0,1] 外仿射外推 rc=0 但精度未验证 → 保守转发）；
//     y 与 factor 无关（跨因子逐位一致 —— NumGradVJP 用 factor=0 的前提）；
//   * 融合面（normOps ≥ 1）官方本平台全 3000（train_act 探针；ws 查询 rc=0
//     size=0 但实跑 3000）→ 只准入 normOps=NORM(0)；ops=0 时 actDesc/zDesc/
//     zData 不被消费（ops0_extra 探针）→ 不设判据；workspace/reserveSpace
//     官方需求 0（train_pc 探针 ws=NULL/0 rc=0；ws 查询 helper 对 mode=1
//     回 2000 但实跑不需要 —— 查询件不可靠判例）→ 忽略；
//   * mode 只准入 PER_CHANNEL(1)（mode=0 官方训练面 rc=0 值级对 —— train_pa
//     探针，但 stats 内核是「每通道归约」形态，PER_ACT 需另一内核族 → 转发，
//     c2a 同款）；
//   * 接受域：dtype 只 FLOAT（HALF/BF16 官方 2000；DOUBLE 转发）；rank 官方
//     收 {4,5} → v1 只准入 4；eps ≥ 0；groupCnt 只 1；
//   * 失败模式：NULL handle/desc/x/y/scale/bias/alpha 官方全 2000 无段错误
//     （与 inf/bwd 不同命 —— err 矩阵）；NULL runningMean/Var 官方 rc=0 容忍
//     不更新（我们 finalize 必须写 running → 不准入 → 转发，官方行为原样）；
//     **save 必须配对或全 NULL**（sm 单独 / sv 单独 官方均 2000 —— trn 探针；
//     第一版探针把未分配的 savevd 当「sv 单独」是假 rc=0 —— 教训在案）。
//
// ── 注释与签名的写法（gen_forwarders.py 正则约束，别改）─────────────────────
//
//   定义写在一行里；注释只用 // 且不写完整形态签名。

#include <cudnn.h>

#include "libcudart/cudnn/cudnn_c2c_common.h"

// 执行一次 Normalization 训练前向（准入 → 三段复用；其余转发放行）。
extern "C" cudnnStatus_t cudnnNormalizationForwardTraining(cudnnHandle_t handle, cudnnNormMode_t mode, cudnnNormOps_t normOps, cudnnNormAlgo_t algo, const void *alpha, const void *beta, const cudnnTensorDescriptor_t xDesc, const void *xData, const cudnnTensorDescriptor_t normScaleBiasDesc, const void *normScale, const void *normBias, double exponentialAverageFactor, const cudnnTensorDescriptor_t normMeanVarDesc, void *resultRunningMean, void *resultRunningVariance, double epsilon, void *resultSaveMean, void *resultSaveInvVariance, cudnnActivationDescriptor_t activationDesc, const cudnnTensorDescriptor_t zDesc, const void *zData, const cudnnTensorDescriptor_t yDesc, void *yData, void *workspace, size_t workSpaceSizeInBytes, void *reserveSpace, size_t reserveSpaceSizeInBytes, int groupCnt) {
  opencuda::cudnn::c2c::C2cTrnJobs jobs;
  // activationDesc/zDesc/zData/workspace/reserveSpace 不透给作业包：
  // normOps=0 时官方不消费（ops0_extra 探针）；workspace 官方需求 0
  // （train_pc 探针）→ 我们三段自研也不需要。
  if (opencuda::cudnn::c2c::TryBuildLocalC2cTrn(
          opencuda::cudnn::c2c::kSymTrn, handle, static_cast<int>(mode),
          static_cast<int>(normOps), static_cast<int>(algo), alpha, beta,
          xDesc, xData, normScaleBiasDesc, normScale, normBias,
          exponentialAverageFactor, normMeanVarDesc, resultRunningMean,
          resultRunningVariance, epsilon, resultSaveMean, resultSaveInvVariance,
          yDesc, yData, groupCnt, &jobs) &&
      opencuda::cudnn::c2c::RunLocalC2cTrn(
          opencuda::cudnn::c2c::kSymTrn, handle, &jobs)) {
    return CUDNN_STATUS_SUCCESS;
  }
  opencuda::cudnn::c2c::C2CNoteForwarded(opencuda::cudnn::c2c::kSymTrn);
  return OPENCUDA_FORWARD_LIBRARY(
      "cudnn", cudnnNormalizationForwardTraining, handle, mode, normOps, algo,
      alpha, beta, xDesc, xData, normScaleBiasDesc, normScale, normBias,
      exponentialAverageFactor, normMeanVarDesc, resultRunningMean,
      resultRunningVariance, epsilon, resultSaveMean, resultSaveInvVariance,
      activationDesc, zDesc, zData, yDesc, yData, workspace,
      workSpaceSizeInBytes, reserveSpace, reserveSpaceSizeInBytes, groupCnt);
}