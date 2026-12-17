// OpenCuda · cuDNN · 「自己算 persistent RNN 反向权重梯度」的强定义
//
// 任务：T-cudnn-v1-rnn-bwd · SA-0152（cudnn 阶段 follow-up 实现批 b =
// cudnn 爬坡真收官批）
//
// ── 本文件负责的符号 ──────────────────────────────────────────────────────────
//
//   cudnnRNNBackwardWeights_v8（persistent RNN 反向权重梯度 dW/db；descriptor
//   形态 —— SA-0150 §2.1 头文件实证；**仅 ADD 模式官方 rc=0，SET → 3000**）。
//   observed=0（legacy 覆盖率爬坡；full_surface.csv W 行 L1540，PM fact-base
//   实核）。分类：**hybrid**（准入面本地实算 + 余量转发）。
//
// ── 设计：准入 → 内核；其余一律转发 ─────────────────────────────────────────
//
//   与 cudnn_rnn_forward.cc 同一纪律：
//   1. **准入面**（TryBuildLocalRnnBwdWeights；cudnn_rnn_bwd_common.h）只放行
//      「官方行为已探针钉死 + 自研内核已数值验证」的组合（v1：与 fwd 同构 +
//      私有 reserve magic + **私有 δ dump magic**（BwdData 写的 δz/g_t —— dy
//      载体，bwchain 矩阵钉死）+ **仅 ADD**）；每个拒绝点记一个 reason 计数；
//   2. 准入通过 → 流三态判据 → P2 内核入队（dweight += grad；ADD 累加语义
//      dep⑤ 钉死）→ 成功本地打点；失败/无上下文 → 归因 + 转发；
//   3. 其余一切 → **转发放行**（含 SET → 官方 3000 原样透传）。
//
// ── 语义 grounding（SA-0152 探针全表见 docs/reports/surface/SA-0152.md）──────
//
//   dW 布局 == weightSpace（bias **双侧写同值** —— dwfit 钉死；侧别归属选择
//   注明见报告）/ ADD 累加 / dy 经 BwdData 的 dump 传递 —— 全部见
//   rnn_bwd_launcher.h 文件头。数值 = fp32 存储 + double 累加（不复刻 TF32）。
//
// ── 私有链声明（已知限制，报告申报）─────────────────────────────────────────
//
//   本地 BwdWeights 消费本地 BwdData 写的私有 dump（dy 载体）—— 调用序必须
//   「本地 fwd(TRAIN) → 本地 BwdData → 本地 BwdWeights」（同 reserve/workSpace
//   缓冲）。缺任一环节（magic 缺失/维度不符）→ 拒绝转发。**混合链不受支持**。
//
// ── 注释与签名的写法（PM 已实测的坑，别改）─────────────────────────────────
//
//   tools/forward/gen_forwarders.py 的 discover_implemented() 用正则扫
//   src/libcudart/** 下的强定义，据此跳过为这些符号生成弱桩：
//     * 真正的定义**必须能被「行首完整定义形态」的正则认出**（定义写在一行里）；
//     * 块注释里独占一行的完整签名会被误判 → 本文件只用 // 行注释，
//     * 且不在注释里写出完整形态的签名。

#include <cudnn.h>

#include "libcudart/cudnn/cudnn_rnn_bwd_common.h"

// 执行一次 persistent RNN 反向权重梯度（准入 → 内核；其余转发放行）。
extern "C" cudnnStatus_t cudnnRNNBackwardWeights_v8(cudnnHandle_t handle, cudnnRNNDescriptor_t rnnDesc, cudnnWgradMode_t addGrad, const int32_t devSeqLengths[], cudnnRNNDataDescriptor_t xDesc, const void *x, cudnnTensorDescriptor_t hDesc, const void *hx, cudnnRNNDataDescriptor_t yDesc, const void *y, size_t weightSpaceSize, void *dweightSpace, size_t workSpaceSize, void *workSpace, size_t reserveSpaceSize, void *reserveSpace) {
  opencuda::cudnn::rnn::RnnBwdWeightsLocal local{};
  if (opencuda::cudnn::rnn::TryBuildLocalRnnBwdWeights(
          opencuda::cudnn::rnn::kSymBwdWeights, handle, rnnDesc, addGrad,
          devSeqLengths, xDesc, x, hDesc, hx, yDesc, y, weightSpaceSize,
          dweightSpace, workSpaceSize, workSpace, reserveSpaceSize,
          reserveSpace, &local)) {
    const opencuda::cudnn::StreamChoice choice =
        opencuda::cudnn::b1::ResolveStreamChoice(handle);
    if (opencuda::cudnn::rnn::RunLocalRnnBwdWeights(
            opencuda::cudnn::rnn::kSymBwdWeights, choice, &local)) {
      return CUDNN_STATUS_SUCCESS;
    }
  }
  // 转发放行（参数与返回值原样透传，§5.3「不要伪造成功」；SET → 官方 3000）。
  opencuda::cudnn::rnn::RnnNoteForwarded(opencuda::cudnn::rnn::kSymBwdWeights);
  return OPENCUDA_FORWARD_LIBRARY(
      "cudnn", cudnnRNNBackwardWeights_v8, handle, rnnDesc, addGrad,
      devSeqLengths, xDesc, x, hDesc, hx, yDesc, y, weightSpaceSize,
      dweightSpace, workSpaceSize, workSpace, reserveSpaceSize, reserveSpace);
}
