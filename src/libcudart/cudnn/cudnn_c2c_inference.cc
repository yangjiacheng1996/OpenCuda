// OpenCuda · cuDNN · 「自己算 Normalization 推理前向（v7 代 API）」的强定义
//
// 任务：T-cudnn-v1-c2c-normalization · SA-0145（cudnn 阶段批 C2c）
//
// ── 本文件负责的符号 ──────────────────────────────────────────────────────────
//
//   cudnnNormalizationForwardInference（v7 代 Normalization API 推理前向；
//   cuDNN 9.24 仍导出、CUDNN_DEPRECATED —— **族定位更正**：不是 v8+ 新 API，
//   无 BN/LN/IN/GRN 模式枚举；mode 只有 PER_ACTIVATION/PER_CHANNEL，
//   mean/var 由调用方给定。详见 docs/reports/surface/SA-0145.md §1。）
//
//   observed=0（legacy 覆盖率爬坡；full_surface.csv W 行，PM fact-base 实核
//   2026-12-16）。族邻 cudnnBatchNormalizationForwardInference 已 T（bn_inference，
//   SA-0102）—— 本符号的 PER_CHANNEL+NORM 面与它**逐位一致**（inf_pc 探针），
//   计算体**复用** bn_inference 启动器（第 22 次预警判别 = 复用，零新内核）。
//
// ── 设计：准入 → 单段复用（LaunchBnInference 双 mode 原生）；其余一律转发 ────
//
//   与 cudnn_bn_inference.cc / cudnn_c2a_forward.cc 同一纪律：
//   1. **准入面**（TryBuildLocalC2cInf）只放行「官方行为已实测 + 自研内核
//      已数值验证」的组合；每个拒绝点记一个 reason 计数（首个拒绝即计数）；
//   2. 准入通过 → 流三态判据（cudnn_conv_stream.h）→ 单段入队 → 兜底同步；
//   3. 其余一切 → **转发放行**，官方自己面对（错误码原样透传，§5.3）。
//
// ── 语义 grounding（官方公开头 cudnn_ops.h + SA-0145 探针实测）──────────────
//
//   探针全表见 docs/reports/surface/SA-0145.md（~/sa0145/probe_out/）：
//   * y = scale[k]*(x-mean[k])/sqrt(var[k]+eps)+bias[k]；k：PER_CHANNEL→c
//     （stats [1,C,1,1]）/ PER_ACTIVATION→c*H*W+h*W+w（stats [1,C,H,W]，
//     对 N 广播）—— 头文件文档公式 + inf_pc/inf_pa 探针对 CPU 参照
//     mismatch=0（fp32 舍入级 ≤3e-6）；
//   * **与 legacy BN 推理逐位一致**（PER_CHANNEL+NORM vs
//     cudnnBatchNormalizationForwardInference SPATIAL：bit_mismatch=0，
//     eps∈{1e-5,0.5} 两档）→ 复用判别钉死；
//   * alpha/beta = **host float***（double 缓冲 → 低 32 位读成 0 → y 全 0；
//     设备指针 → 官方段错误）；blend 语义 y = α·norm + β·y_old 已钉死
//     （a=2/b=0.5 mismatch=0）但 v1 内核不含 blend → 只准入 1/0；
//   * 融合面（normOps ≥ 1 × 全部 7 激活 mode）官方本平台**全 3000**
//     （inf_act/inf_add 探针；ws 查询 rc=0 但实跑 3000 —— C2a Ex 同款判例）
//     → 只准入 normOps=NORM(0)；ops=0 时 zDesc/z/actDesc 不被消费
//     （ops0_extra 探针：给入 rc=0 且 y 逐位不变）→ 不设判据；
//   * algo 只准入 STANDARD(0)（PERSIST(1) 值级逐位一致但官方注记 CC 值域
//     限制 → 保守转发，c2a 判例）；groupCnt 只 1（0/2/-1 官方 3000）；
//   * 接受域：dtype 只 FLOAT（HALF 2000 / BF16 3000 / DOUBLE 官方 rc=0 值对
//     但无 fp64 内核 → 转发）；rank 官方 fwd 收 {4,5} 但 v1 内核 rank-4 →
//     只准入 4（rank-5 转发；rank-2/3 官方 2000）；eps ≥ 0（-1 官方 2000）；
//   * 失败模式：NULL handle / NULL xDesc / NULL yDesc / NULL sbDesc /
//     NULL mvDesc 官方**段错误**（转发即忠实 —— 严禁进测试，§9.2.1 第 3 条）；
//     其余 NULL（x/y/scale/bias/mean/var/alpha/beta）官方 2000。
//
// ── 句柄方案（红线 D；与 SA-0102/0143 一致）──────────────────────────────────
//
//   cudnnCreate 仍转发官方 → handle 是**官方不透明形态**。本文件不解引用它：
//   * 流：问官方公开 getter cudnnGetStream（ResolveAs → 改名副本；三态判据）；
//   * 描述符状态：问官方公开 getter cudnnGetTensorNdDescriptor。
//
// ── 注释与签名的写法（gen_forwarders.py 正则约束，别改）─────────────────────
//
//   定义写在一行里；注释只用 // 且不写完整形态签名（见 c2a forward 文件头）。

#include <cudnn.h>

#include "libcudart/cudnn/cudnn_c2c_common.h"

// 执行一次 Normalization 推理前向（准入 → 单段复用；其余转发放行）。
extern "C" cudnnStatus_t cudnnNormalizationForwardInference(cudnnHandle_t handle, cudnnNormMode_t mode, cudnnNormOps_t normOps, cudnnNormAlgo_t algo, const void *alpha, const void *beta, const cudnnTensorDescriptor_t xDesc, const void *x, const cudnnTensorDescriptor_t normScaleBiasDesc, const void *normScale, const void *normBias, const cudnnTensorDescriptor_t normMeanVarDesc, const void *estimatedMean, const void *estimatedVariance, const cudnnTensorDescriptor_t zDesc, const void *z, cudnnActivationDescriptor_t activationDesc, const cudnnTensorDescriptor_t yDesc, void *y, double epsilon, int groupCnt) {
  opencuda::cudnn::c2c::C2cInfJobs jobs;
  // zDesc/z/activationDesc 不透给作业包：normOps=0 时官方不消费（ops0_extra
  // 探针实证）→ 准入面无判据。
  if (opencuda::cudnn::c2c::TryBuildLocalC2cInf(
          opencuda::cudnn::c2c::kSymInf, handle, static_cast<int>(mode),
          static_cast<int>(normOps), static_cast<int>(algo), alpha, beta,
          xDesc, x, normScaleBiasDesc, normScale, normBias, normMeanVarDesc,
          estimatedMean, estimatedVariance, yDesc, y, epsilon, groupCnt,
          &jobs) &&
      opencuda::cudnn::c2c::RunLocalC2cInf(
          opencuda::cudnn::c2c::kSymInf, handle, jobs)) {
    return CUDNN_STATUS_SUCCESS;
  }
  // 转发放行（参数与返回值原样透传，§5.3「不要伪造成功」）。
  opencuda::cudnn::c2c::C2CNoteForwarded(opencuda::cudnn::c2c::kSymInf);
  return OPENCUDA_FORWARD_LIBRARY(
      "cudnn", cudnnNormalizationForwardInference, handle, mode, normOps,
      algo, alpha, beta, xDesc, x, normScaleBiasDesc, normScale, normBias,
      normMeanVarDesc, estimatedMean, estimatedVariance, zDesc, z,
      activationDesc, yDesc, y, epsilon, groupCnt);
}