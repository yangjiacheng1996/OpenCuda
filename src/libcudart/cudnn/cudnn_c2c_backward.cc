// OpenCuda · cuDNN · 「自己算 Normalization 反向（v7 代 API）」的强定义
//
// 任务：T-cudnn-v1-c2c-normalization · SA-0145（cudnn 阶段批 C2c）
//
// ── 本文件负责的符号 ──────────────────────────────────────────────────────────
//
//   cudnnNormalizationBackward（v7 代 Normalization API 反向：dx/dscale/dbias；
//   CUDNN_DEPRECATED —— 族定位更正见 inference 文件头与报告 §1）。
//   observed=0（legacy 覆盖率爬坡）。
//
// ── 设计：准入 → 单内核复用（LaunchBnTrainingBackward，C2a 同款）；其余转发 ──
//
//   与 cudnn_c2a_backward.cc 同一纪律（准入面/转发透传/句柄方案/签名写法）。
//
// ── 语义 grounding（官方公开头 cudnn_ops.h + SA-0145 探针实测）──────────────
//
//   探针全表见 docs/reports/surface/SA-0145.md（~/sa0145/probe_out/）：
//   * **双独立互证钉死**（bwd_pc 探针）：
//       ① 解析参照（用官方写出的 save 张量）：dx = scale*invstd*(dy - mean(dy)
//          - xhat*mean(dy*xhat))（耦合项，均值对 N*H*W 归约；xhat=(x-mu)*invstd）
//          mismatch=0；dscale = Σ dy*xhat、dbias = Σ dy mismatch=0；
//       ② 数值 VJP（官方训练前向中心差分 factor=0，不依赖任何解析假设）：
//          dx mismatch=0 max 9.7e-5 —— 两条腿各自独立正确；
//   * savedInvVariance 按**逆标准差**消费（invstd 假设 mismatch=0、invvar
//     假设 mismatch=120 拒 —— 与前向 save 约定闭环，C2a 判例同款）；
//   * savedMean/savedInvVariance 双 NULL → 官方从 x 重算（bwd_savednull 探针：
//     rc=0 且 dx == 数值 VJP）—— 内核 saved-null 路径同款；**单独给一个 →
//     官方 2000** → 转发（save 配对纪律）；
//   * **yData 不被消费**（bwd_ygarbage 探针：垃圾 y=999 与正确 y 的 dx 逐位
//     一致 —— 官方从 x 重算；NULL y 官方 rc=0）；**dzData 不被写**（bwd_dz
//     探针：ops=0 预填 999 全幸存；NULL dz 官方 rc=0）；**normBiasData 不被读**
//     （ops=0 的 dx/dscale/dbias 公式不含 bias —— null_bias 探针官方 rc=0）
//     → 三者不设判据、不读取；
//   * 4 标量 = **host float***（err alpha_device：设备指针官方段错误）；
//     blend 已钉死（dx = aD·grad + bD·old）但 v1 内核不含 blend → 只准入
//     1/0/1/0；**β=0 同时是失败后转发安全的前提**（官方全量覆写三输出）；
//   * 融合面（normOps ≥ 1）官方全 3000（bwd_act/bwd_add 探针）→ 只准入
//     normOps=NORM(0)；
//   * mode 只准入 PER_CHANNEL(1)：mode=0 官方 bwd rc=0 但 **dx ≠ 官方前向
//     数值梯度**（bwd_pa 探针：4/120 mismatch，max 361 —— 官方 mode-0 反向
//     的梯度语义与其前向不闭环）→ 钉不死 → 转发；
//   * 接受域：dtype 只 FLOAT（HALF 2000；BF16 fwd 2000/bwd 3000 不同命；
//     DOUBLE 转发）；rank：官方三符号均接受 {4,5}（**bwd_ranks_clean 干净
//     复检** —— 第一版探针的「bwd rank-5 → 2000」是 dyData=NULL 混杂，
//     err 矩阵 NULL dy → 2000；rank-2/3 官方 2000），但 v1 内核是 NCHW
//     rank-4 形态 → 只准入 4（rank-5 转发，官方自处理）；eps ≥ 0；
//     groupCnt 只 1；
//   * 失败模式：NULL handle / NULL xDesc 官方**段错误**（与 ForwardTraining
//     不同命 —— err 矩阵；转发即忠实；严禁进测试，§9.2.1 第 3 条）；
//     NULL y/dz/normBiasData 官方 rc=0（不消费）；其余 NULL（x/dy/dx/scale/
//     dscale/dbias/alphaDataDiff）官方 2000。
//
// ── 注释与签名的写法（gen_forwarders.py 正则约束，别改）─────────────────────
//
//   定义写在一行里；注释只用 // 且不写完整形态签名。

#include <cudnn.h>

#include "libcudart/cudnn/cudnn_c2c_common.h"

// 执行一次 Normalization 反向（准入 → 单内核复用；其余转发放行）。
extern "C" cudnnStatus_t cudnnNormalizationBackward(cudnnHandle_t handle, cudnnNormMode_t mode, cudnnNormOps_t normOps, cudnnNormAlgo_t algo, const void *alphaDataDiff, const void *betaDataDiff, const void *alphaParamDiff, const void *betaParamDiff, const cudnnTensorDescriptor_t xDesc, const void *xData, const cudnnTensorDescriptor_t yDesc, const void *yData, const cudnnTensorDescriptor_t dyDesc, const void *dyData, const cudnnTensorDescriptor_t dzDesc, void *dzData, const cudnnTensorDescriptor_t dxDesc, void *dxData, const cudnnTensorDescriptor_t dNormScaleBiasDesc, const void *normScaleData, const void *normBiasData, void *dNormScaleData, void *dNormBiasData, double epsilon, const cudnnTensorDescriptor_t normMeanVarDesc, const void *savedMean, const void *savedInvVariance, cudnnActivationDescriptor_t activationDesc, void *workSpace, size_t workSpaceSizeInBytes, void *reserveSpace, size_t reserveSpaceSizeInBytes, int groupCnt) {
  opencuda::cudnn::c2c::C2cBwdJobs jobs;
  // yDesc/yData/dzDesc/dzData/normBiasData/activationDesc/workSpace/
  // reserveSpace 不透给作业包：normOps=0 下官方均不消费（ygarbage/bwd_dz/
  // null_bias/bwd_pc 探针实证）→ 准入面无判据；dz 不写（与官方一致）。
  if (opencuda::cudnn::c2c::TryBuildLocalC2cBwd(
          opencuda::cudnn::c2c::kSymBwd, handle, static_cast<int>(mode),
          static_cast<int>(normOps), static_cast<int>(algo), alphaDataDiff,
          betaDataDiff, alphaParamDiff, betaParamDiff, xDesc, xData, dyDesc,
          dyData, dxDesc, dxData, dNormScaleBiasDesc, normScaleData,
          dNormScaleData, dNormBiasData, epsilon, normMeanVarDesc, savedMean,
          savedInvVariance, groupCnt, &jobs) &&
      opencuda::cudnn::c2c::RunLocalC2cBwd(opencuda::cudnn::c2c::kSymBwd,
                                           handle, jobs)) {
    return CUDNN_STATUS_SUCCESS;
  }
  opencuda::cudnn::c2c::C2CNoteForwarded(opencuda::cudnn::c2c::kSymBwd);
  return OPENCUDA_FORWARD_LIBRARY(
      "cudnn", cudnnNormalizationBackward, handle, mode, normOps, algo,
      alphaDataDiff, betaDataDiff, alphaParamDiff, betaParamDiff, xDesc,
      xData, yDesc, yData, dyDesc, dyData, dzDesc, dzData, dxDesc, dxData,
      dNormScaleBiasDesc, normScaleData, normBiasData, dNormScaleData,
      dNormBiasData, epsilon, normMeanVarDesc, savedMean, savedInvVariance,
      activationDesc, workSpace, workSpaceSizeInBytes, reserveSpace,
      reserveSpaceSizeInBytes, groupCnt);
}