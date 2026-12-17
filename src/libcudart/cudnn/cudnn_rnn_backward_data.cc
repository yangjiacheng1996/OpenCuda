// OpenCuda · cuDNN · 「自己算 persistent RNN 反向数据梯度」的强定义
//
// 任务：T-cudnn-v1-rnn-bwd · SA-0152（cudnn 阶段 follow-up 实现批 b =
// cudnn 爬坡真收官批）
//
// ── 本文件负责的符号 ──────────────────────────────────────────────────────────
//
//   cudnnRNNBackwardData_v8（persistent RNN 反向数据梯度 dx/dhx/dcx；descriptor
//   形态 —— SA-0150 §2.1 头文件实证）。observed=0（legacy 覆盖率爬坡；
//   full_surface.csv W 行 L1539，PM fact-base 实核）。分类：**hybrid**（准入面
//   本地实算 + 余量转发；desc 经官方 getter 读 + 权重布局经 GetRNNWeightParams
//   解码 + ws 需求经官方查询 = 正常面非 EP）。沿 cudnnRNNForward（SA-0151）/
//   CTC（SA-0148）判例。
//
// ── 设计：准入 → 内核；其余一律转发 ─────────────────────────────────────────
//
//   与 cudnn_rnn_forward.cc 同一纪律：
//   1. **准入面**（TryBuildLocalRnnBwdData；cudnn_rnn_bwd_common.h）只放行
//      「官方行为已探针钉死 + 自研内核已数值验证」的组合（v1：与 fwd 同构 +
//      **私有 reserve magic + 维度匹配 + 容量足** —— SA-0152 出路 (b) 链）；
//      每个拒绝点记一个 reason 计数（首个拒绝即计数）；
//   2. 准入通过 → 流三态判据 → 内核入队（dx/dhx/dcx + δ dump 写 workSpace
//      私有区 —— BwdWeights 的 dy 载体，bwchain 钉死）→ 成功本地打点；
//      失败/无上下文 → 归因 + 转发；
//   3. 其余一切 → **转发放行**，官方自己面对（错误码原样透传，§5.3）。
//      本族失败面全优雅（SA-0150 err 矩阵 + SA-0152 E1/E2：NULL → 2000，
//      无段错误）—— 准入拒绝 → 转发 → 官方 2000 = 忠实。
//
// ── 语义 grounding（SA-0152 探针全表见 docs/reports/surface/SA-0152.md）──────
//
//   反向公式 / dx pad=0 / len0 恒等 / dhy/dcy 注入点 / NULL 容忍 / ADD 语义 /
//   dW 布局 / dy 经 reserve 有状态传递 —— 全部见 rnn_bwd_launcher.h 文件头。
//   数值 = fp32 存储 + double 累加（不复刻 TF32 —— 申报，沿 SA-0151）。
//
// ── 私有链声明（已知限制，报告申报）─────────────────────────────────────────
//
//   本地 bwd 消费本地 fwd 写的私有 reserve（magic 自描述）+ 本地 BwdData 写
//   私有 dump。**混合链不受支持**（本地 fwd + 官方 bwd / 官方 fwd + 本地 bwd /
//   缺 BwdData 的 BwdWeights）—— magic 校验阻断本地路径，余量转发。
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

// 执行一次 persistent RNN 反向数据梯度（准入 → 内核；其余转发放行）。
extern "C" cudnnStatus_t cudnnRNNBackwardData_v8(cudnnHandle_t handle, cudnnRNNDescriptor_t rnnDesc, const int32_t devSeqLengths[], cudnnRNNDataDescriptor_t yDesc, const void *y, const void *dy, cudnnRNNDataDescriptor_t xDesc, void *dx, cudnnTensorDescriptor_t hDesc, const void *hx, const void *dhy, void *dhx, cudnnTensorDescriptor_t cDesc, const void *cx, const void *dcy, void *dcx, size_t weightSpaceSize, const void *weightSpace, size_t workSpaceSize, void *workSpace, size_t reserveSpaceSize, void *reserveSpace) {
  opencuda::cudnn::rnn::RnnBwdDataLocal local{};
  if (opencuda::cudnn::rnn::TryBuildLocalRnnBwdData(
          opencuda::cudnn::rnn::kSymBwdData, handle, rnnDesc, devSeqLengths,
          yDesc, y, dy, xDesc, dx, hDesc, hx, dhy, dhx, cDesc, cx, dcy, dcx,
          weightSpaceSize, weightSpace, workSpaceSize, workSpace,
          reserveSpaceSize, reserveSpace, &local)) {
    const opencuda::cudnn::StreamChoice choice =
        opencuda::cudnn::b1::ResolveStreamChoice(handle);
    if (opencuda::cudnn::rnn::RunLocalRnnBwdData(
            opencuda::cudnn::rnn::kSymBwdData, choice, &local)) {
      return CUDNN_STATUS_SUCCESS;
    }
  }
  // 转发放行（参数与返回值原样透传，§5.3「不要伪造成功」）。
  opencuda::cudnn::rnn::RnnNoteForwarded(opencuda::cudnn::rnn::kSymBwdData);
  return OPENCUDA_FORWARD_LIBRARY(
      "cudnn", cudnnRNNBackwardData_v8, handle, rnnDesc, devSeqLengths, yDesc,
      y, dy, xDesc, dx, hDesc, hx, dhy, dhx, cDesc, cx, dcy, dcx,
      weightSpaceSize, weightSpace, workSpaceSize, workSpace, reserveSpaceSize,
      reserveSpace);
}
