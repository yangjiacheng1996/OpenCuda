// OpenCuda · cuDNN · 「自己算 legacy MHA 多头注意力反向」的强定义
//（BackwardData + BackwardWeights）
//
// 任务：T-cudnn-v1-mha · SA-0147（cudnn 阶段批 MHA —— 多头注意力族）
//
// ── 本文件负责的符号 ──────────────────────────────────────────────────────────
//
//   cudnnMultiHeadAttnBackwardData（注意力反向 —— dQ/dK/dV；full_surface
//   W 行 L1528）
//   cudnnMultiHeadAttnBackwardWeights（权重反向 —— dW 四组，SET/ADD；
//   full_surface W 行 L1529）
//
//   observed=0（legacy 覆盖率爬坡）。分类：**hybrid**（同 fwd —— desc/权重
//   布局经官方 getter 查询 = 正常面非 EP；余量全转发）。
//
// ── 语义 grounding（P4b 三方对照钉死：解析参照 = 官方 = 数值伴随）────────────
//
//   公式见 mha_launcher.h 文件头。要点（SA-0147 探针）：
//     * 官方 bwdData = 官方 fwd 的精确伴随（numleg 中心差分独立真相腿，
//       nonsquare 干净 fp32 形状 diff ~1e-4 = 有限差分噪声）；
//     * 官方 bwd 读 reserve（污染 → dQ 全变 —— reserve-corrupt 探针）→
//       本地路径用 16B 头配对（magic + 指纹），重算不依赖 reserve 内容；
//     * addGrad：SET 覆写 / ADD 累加（ADD(zero)==SET 位级、2×ADD==2·SET
//       —— wgrad 探针）；
//     * bwdWeights 签名**无窗口/dev 长度参数**（官方从 reserve 取）→ 本地
//       假设全窗 + 全长（header 存在 ⇒ fwd 兼容 ⇒ 假设成立）；
//     * 失败模式：无 fwd 直接 bwdData → 官方 rc=0（不校验 reserve，读垃圾）；
//       推理 reserve（NULL/0）bwdData → 官方 2000；无 bwdData 直接
//       bwdWeights → 官方 rc=0（errbwd 探针）。本地路径：reserve 头不配对
//       → 转发（官方原样行为）。
//     * 确定性：官方 bwdData 两次运行 bitwise 一致（reserve 恢复后 —— det
//       探针；此前「8/16 差异」是 reserve 消费伪影）；本地内核顺序循环无
//       atomic → 确定性（determinism 测试 ≥5 复跑）。
//
// ── 设计：准入 → 内核；其余一律转发 ─────────────────────────────────────────
//
//   与 cudnn_stf_sampler.cc / cudnn_mha_forward.cc 同一纪律（准入面逐 reason
//   计数；失败/无上下文归因 + 转发；余量转发放行官方原样面对）。
//
// ── 注释与签名的写法（PM 已实测的坑，别改）─────────────────────────────────
//
//   tools/forward/gen_forwarders.py 的 discover_implemented() 用正则扫
//   src/libcudart/** 下的强定义，据此跳过为这些符号生成弱桩：
//     * 真正的定义**必须能被「行首完整定义形态」的正则认出**（定义写在一行里）；
//     * 块注释里独占一行的完整签名会被误判 → 本文件只用 // 行注释，
//       且不在注释里写出完整形态的签名。

#include <cudnn.h>

#include "libcudart/cudnn/cudnn_mha_common.h"

// 执行一次 legacy MHA 反向数据梯度（准入 → 双内核 dQ + dK/dV；其余转发）。
extern "C" cudnnStatus_t cudnnMultiHeadAttnBackwardData(cudnnHandle_t handle, const cudnnAttnDescriptor_t attnDesc, const int loWinIdx[], const int hiWinIdx[], const int devSeqLengthsDQDO[], const int devSeqLengthsDKDV[], const cudnnSeqDataDescriptor_t doDesc, const void *dout, const cudnnSeqDataDescriptor_t dqDesc, void *dqueries, const void *queries, const cudnnSeqDataDescriptor_t dkDesc, void *dkeys, const void *keys, const cudnnSeqDataDescriptor_t dvDesc, void *dvalues, const void *values, size_t weightSizeInBytes, const void *weights, size_t workSpaceSizeInBytes, void *workSpace, size_t reserveSpaceSizeInBytes, void *reserveSpace) {
  opencuda::kernels::MhaBwdDataProblem jobs;
  if (opencuda::cudnn::mha::TryBuildLocalMhaBwdData(
          opencuda::cudnn::mha::kSymMhaBwdData, handle, attnDesc, loWinIdx,
          hiWinIdx, devSeqLengthsDQDO, devSeqLengthsDKDV, doDesc, dout, dqDesc,
          dqueries, queries, dkDesc, dkeys, keys, dvDesc, dvalues, values,
          weightSizeInBytes, weights, workSpaceSizeInBytes, workSpace,
          reserveSpaceSizeInBytes, reserveSpace, &jobs)) {
    const opencuda::cudnn::StreamChoice choice =
        opencuda::cudnn::b1::ResolveStreamChoice(handle);
    if (opencuda::cudnn::mha::RunLocalMhaBwdData(
            opencuda::cudnn::mha::kSymMhaBwdData, choice, &jobs)) {
      return CUDNN_STATUS_SUCCESS;
    }
  }
  // 转发放行（参数与返回值原样透传，§5.3「不要伪造成功」）。
  opencuda::cudnn::mha::MhaNoteForwarded(opencuda::cudnn::mha::kSymMhaBwdData);
  return OPENCUDA_FORWARD_LIBRARY(
      "cudnn", cudnnMultiHeadAttnBackwardData, handle, attnDesc, loWinIdx,
      hiWinIdx, devSeqLengthsDQDO, devSeqLengthsDKDV, doDesc, dout, dqDesc,
      dqueries, queries, dkDesc, dkeys, keys, dvDesc, dvalues, values,
      weightSizeInBytes, weights, workSpaceSizeInBytes, workSpace,
      reserveSpaceSizeInBytes, reserveSpace);
}

// 执行一次 legacy MHA 反向权重梯度（准入 → 内核；其余转发）。
extern "C" cudnnStatus_t cudnnMultiHeadAttnBackwardWeights(cudnnHandle_t handle, const cudnnAttnDescriptor_t attnDesc, cudnnWgradMode_t addGrad, const cudnnSeqDataDescriptor_t qDesc, const void *queries, const cudnnSeqDataDescriptor_t kDesc, const void *keys, const cudnnSeqDataDescriptor_t vDesc, const void *values, const cudnnSeqDataDescriptor_t doDesc, const void *dout, size_t weightSizeInBytes, const void *weights, void *dweights, size_t workSpaceSizeInBytes, void *workSpace, size_t reserveSpaceSizeInBytes, void *reserveSpace) {
  opencuda::kernels::MhaBwdWeightsProblem jobs;
  if (opencuda::cudnn::mha::TryBuildLocalMhaBwdWeights(
          opencuda::cudnn::mha::kSymMhaBwdWeights, handle, attnDesc, addGrad,
          qDesc, queries, kDesc, keys, vDesc, values, doDesc, dout,
          weightSizeInBytes, weights, dweights, workSpaceSizeInBytes, workSpace,
          reserveSpaceSizeInBytes, reserveSpace, &jobs)) {
    const opencuda::cudnn::StreamChoice choice =
        opencuda::cudnn::b1::ResolveStreamChoice(handle);
    if (opencuda::cudnn::mha::RunLocalMhaBwdWeights(
            opencuda::cudnn::mha::kSymMhaBwdWeights, choice, &jobs)) {
      return CUDNN_STATUS_SUCCESS;
    }
  }
  // 转发放行（参数与返回值原样透传，§5.3「不要伪造成功」）。
  opencuda::cudnn::mha::MhaNoteForwarded(opencuda::cudnn::mha::kSymMhaBwdWeights);
  return OPENCUDA_FORWARD_LIBRARY(
      "cudnn", cudnnMultiHeadAttnBackwardWeights, handle, attnDesc, addGrad,
      qDesc, queries, kDesc, keys, vDesc, values, doDesc, dout, weightSizeInBytes,
      weights, dweights, workSpaceSizeInBytes, workSpace,
      reserveSpaceSizeInBytes, reserveSpace);
}
