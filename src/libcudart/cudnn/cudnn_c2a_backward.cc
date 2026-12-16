// OpenCuda · cuDNN · 「自己算 BatchNormalization 训练反向」的强定义
//
// 任务：T-cudnn-v1-c2a-bntraining · SA-0143（cudnn 阶段批 C2a —— BN 训练族）
//
// ── 本文件负责的符号 ──────────────────────────────────────────────────────────
//
//   cudnnBatchNormalizationBackward     （dx/dscale/dbias + workspace 模式）
//   cudnnBatchNormalizationBackwardEx   （同 Backward + z/融合面 —— 融合面
//                                        官方本平台 3000，只准入 bnOps=BN）
//
//   全部 observed=0（legacy 覆盖率爬坡）。
//
// ── 设计：准入 → 单内核自研（一线程一通道）；其余一律转发 ────────────────────
//
//   与 cudnn_c2a_forward.cc 同一纪律（准入面/转发透传/句柄方案/签名写法 ——
//   逐条理由见那边文件头与 bn_training_launcher.h）。
//
// ── 语义 grounding（SA-0143 探针实测；全表见 docs/reports/surface/SA-0143.md）─
//
//   * 公开标准公式（A/B/E 探针对官方 mismatch=0）：
//       xhat = (x-mean)*invstd；m = N*H*W
//       dscale[c] = Σ dy*xhat；dbias[c] = Σ dy
//       dx[i] = scale[c]*invstd * (dy[i] - dbias[c]/m - xhat[i]*dscale[c]/m)
//   * savedMean/savedInvVariance **缺省（NULL）→ 官方从 x 重算**（biased
//     variance + invstd=1/sqrt(var+eps) —— B 探针钉死）；提供时按**逆标准差**
//     消费（A 探针：与前向 save 的逆标准差约定闭环，dx/dscale mismatch=0）；
//   * 4 标量语义（C 探针钉死）：dx = aD·grad + bD·dx_old；
//     dscale/dbias = aP·grad + bP·old —— v1 只准入 aD=bD=aP=bP 的 1/0/1/0
//     （blend 已钉死但不实现）；**β=0 同时是失败后转发安全的前提**（官方
//     全量覆写三输出，不读旧值 —— C1 kRejectBeta 同款纪律）；
//   * 标量类型 = **host float***（D 探针：double 缓冲 → dx 全 0）；
//   * BackwardEx 与 Backward 的差异实证（bwd_ex 探针）：ops=BN(0) 时
//     dx/dscale **逐位一致**（byte_diff=0）、dbias fp32 舍入级；**dz 不被
//     触碰**（预填 7.0 全幸存 120/120）；yData 不被消费（dx 与「不用 y」的
//     参照逐位一致）；actDesc 任意（ops=0 不消费 —— RELU 探针 dx 逐位一致）；
//     ops ≥ 1 官方 3000 → 转发；
//   * 接受域：dtype 只 FLOAT / rank 只 4 / mode 只 SPATIAL / NCHW 连续 /
//     m ≥ 2 / eps ≥ 0 / saved 配对（同前向，判据顺序见 admit_stats.h）；
//   * 失败模式：NULL handle / NULL xDesc 官方**段错误**（与 ForwardTraining
//     不同命 —— 转发即忠实；该路径严禁进任何测试，§9.2.1 第 3 条）；其余
//     NULL（x/dy/dx/scale/dscale/dbias）官方 2000。
//
// ── 注释与签名的写法（gen_forwarders.py 正则约束，别改）─────────────────────
//
//   定义写在一行里；注释只用 // 且不写完整形态签名（见 forward 文件头）。

#include <cudnn.h>

#include "libcudart/cudnn/cudnn_c2a_common.h"

// 执行一次 BN 训练反向（准入 → 单内核自研；其余转发放行）。
extern "C" cudnnStatus_t cudnnBatchNormalizationBackward(cudnnHandle_t handle, cudnnBatchNormMode_t mode, const void *alphaDataDiff, const void *betaDataDiff, const void *alphaParamDiff, const void *betaParamDiff, const cudnnTensorDescriptor_t xDesc, const void *x, const cudnnTensorDescriptor_t dyDesc, const void *dy, const cudnnTensorDescriptor_t dxDesc, void *dx, const cudnnTensorDescriptor_t dBnScaleBiasDesc, const void *bnScale, void *dBnScaleResult, void *dBnBiasResult, double epsilon, const void *savedMean, const void *savedInvVariance) {
  opencuda::cudnn::c2a::BnBackwardJobs jobs;
  // bn_ops = -1 → 非 Ex（y/dz 哨兵 nullptr）；act/y/dz 全 nullptr。
  if (opencuda::cudnn::c2a::TryBuildLocalBnBackward(
          opencuda::cudnn::c2a::kSymBackward, handle, mode, -1, alphaDataDiff,
          betaDataDiff, alphaParamDiff, betaParamDiff, xDesc, x, dyDesc, dy,
          dxDesc, dx, dBnScaleBiasDesc, bnScale, dBnScaleResult,
          dBnBiasResult, epsilon, savedMean, savedInvVariance, nullptr,
          nullptr, nullptr, nullptr, nullptr, &jobs) &&
      opencuda::cudnn::c2a::RunLocalBnBackward(opencuda::cudnn::c2a::kSymBackward,
                                               handle, jobs)) {
    return CUDNN_STATUS_SUCCESS;
  }
  opencuda::cudnn::c2a::C2ANoteForwarded(opencuda::cudnn::c2a::kSymBackward);
  return OPENCUDA_FORWARD_LIBRARY(
      "cudnn", cudnnBatchNormalizationBackward, handle, mode, alphaDataDiff,
      betaDataDiff, alphaParamDiff, betaParamDiff, xDesc, x, dyDesc, dy,
      dxDesc, dx, dBnScaleBiasDesc, bnScale, dBnScaleResult, dBnBiasResult,
      epsilon, savedMean, savedInvVariance);
}

// 执行一次 BN 训练反向 Ex（融合面只准入 bnOps=BN —— 其余官方 3000 原样透传）。
extern "C" cudnnStatus_t cudnnBatchNormalizationBackwardEx(cudnnHandle_t handle, cudnnBatchNormMode_t mode, cudnnBatchNormOps_t bnOps, const void *alphaDataDiff, const void *betaDataDiff, const void *alphaParamDiff, const void *betaParamDiff, const cudnnTensorDescriptor_t xDesc, const void *xData, const cudnnTensorDescriptor_t yDesc, const void *yData, const cudnnTensorDescriptor_t dyDesc, const void *dyData, const cudnnTensorDescriptor_t dzDesc, void *dzData, const cudnnTensorDescriptor_t dxDesc, void *dxData, const cudnnTensorDescriptor_t dBnScaleBiasDesc, const void *bnScaleData, const void *bnBiasData, void *dBnScaleData, void *dBnBiasData, double epsilon, const void *savedMean, const void *savedInvVariance, cudnnActivationDescriptor_t activationDesc, void *workSpace, size_t workSpaceSizeInBytes, void *reserveSpace, size_t reserveSpaceSizeInBytes) {
  opencuda::cudnn::c2a::BnBackwardJobs jobs;
  // workspace/reserveSpace 不透给作业包（ops=BN 官方需求 0 —— bwd_ex 探针；
  // 我们单内核也不需要）。dz 不写（官方 ops=0 不触碰 —— 探针实证，我们一致）。
  if (opencuda::cudnn::c2a::TryBuildLocalBnBackward(
          opencuda::cudnn::c2a::kSymBackwardEx, handle, mode,
          static_cast<int>(bnOps), alphaDataDiff, betaDataDiff, alphaParamDiff,
          betaParamDiff, xDesc, xData, dyDesc, dyData, dxDesc, dxData,
          dBnScaleBiasDesc, bnScaleData, dBnScaleData, dBnBiasData, epsilon,
          savedMean, savedInvVariance, activationDesc, yDesc, yData, dzDesc,
          dzData, &jobs) &&
      opencuda::cudnn::c2a::RunLocalBnBackward(
          opencuda::cudnn::c2a::kSymBackwardEx, handle, jobs)) {
    return CUDNN_STATUS_SUCCESS;
  }
  opencuda::cudnn::c2a::C2ANoteForwarded(opencuda::cudnn::c2a::kSymBackwardEx);
  return OPENCUDA_FORWARD_LIBRARY(
      "cudnn", cudnnBatchNormalizationBackwardEx, handle, mode, bnOps,
      alphaDataDiff, betaDataDiff, alphaParamDiff, betaParamDiff, xDesc,
      xData, yDesc, yData, dyDesc, dyData, dzDesc, dzData, dxDesc, dxData,
      dBnScaleBiasDesc, bnScaleData, bnBiasData, dBnScaleData, dBnBiasData,
      epsilon, savedMean, savedInvVariance, activationDesc, workSpace,
      workSpaceSizeInBytes, reserveSpace, reserveSpaceSizeInBytes);
}
