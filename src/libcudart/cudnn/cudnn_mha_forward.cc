// OpenCuda · cuDNN · 「自己算 legacy MHA 多头注意力前向」的强定义
//
// 任务：T-cudnn-v1-mha · SA-0147（cudnn 阶段批 MHA —— 多头注意力族）
//
// ── 本文件负责的符号 ──────────────────────────────────────────────────────────
//
//   cudnnMultiHeadAttnForward（多头注意力前向：投影 + 缩放点积注意力 + 输出
//   投影 + 残差；cuDNN 9.0 代 attn API —— 与 graph API SDPA 不同代，
//   deprecated 但官方仍导出且可执行 —— P2 探针全配置 rc=0）。
//
//   observed=0（legacy 覆盖率爬坡；full_surface.csv W 行 L1530，PM fact-base
//   实核 2026-12-16）。分类：**hybrid**（准入面本地实算；attnDesc/SeqDataDesc
//   经官方 getter 读 + 权重布局经官方 cudnnGetMultiHeadAttnWeights 查询 =
//   正常面非 EP；余量全转发）。
//
// ── 同批其余 2 个符号 ────────────────────────────────────────────────────────
//
//   cudnnMultiHeadAttnBackwardData / cudnnMultiHeadAttnBackwardWeights 在
//   cudnn_mha_backward.cc（同批 hybrid —— P4b 三方对照钉死：解析参照 = 官方 =
//   数值伴随）。
//
// ── 设计：准入 → 内核；其余一律转发 ─────────────────────────────────────────
//
//   与 cudnn_stf_sampler.cc 同一纪律：
//   1. **准入面**（TryBuildLocalMhaForward）只放行「官方行为已实测 + 自研内核
//      已数值验证」的组合；每个拒绝点记一个 reason 计数（首个拒绝即计数）；
//   2. 准入通过 → 流三态判据（b1 ResolveStreamChoice）→ 内核入队 →
//      成功本地打点；失败/无上下文 → 归因 + 转发；
//   3. 其余一切 → **转发放行**，官方自己面对（错误码原样透传，§5.3）。
//
// ── reserve 配对 ─────────────────────────────────────────────────────────────
//
//   训练态（reserve 非空）且全窗 + 全长 → 内核写 16B 头（magic + 配置指纹）
//   → 后续 bwd 本地路径校验配对。推理态/非兼容配置 → 不写头 → bwd 转发
//   （官方面对自己的 reserve —— 官方 bwdData 对垃圾 reserve 也 rc=0 读垃圾，
//   errbwd 探针 —— 转发忠实）。
//
// ── 语义 grounding（SA-0147 探针全表见 docs/reports/surface/SA-0147.md）──────
//
//   公式 / 权重布局 / 写入域 / 窗口 / softmax —— 见 mha_launcher.h 文件头
//   （逐条探针标注）。数值：fp32 存储 + double 累加 → vs 官方干净 fp32 路径
//   ~1e-6（容差档 models.cudnn_conv.fp32）。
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

// 执行一次 legacy MHA 多头注意力前向（准入 → 内核；其余转发放行）。
extern "C" cudnnStatus_t cudnnMultiHeadAttnForward(cudnnHandle_t handle, const cudnnAttnDescriptor_t attnDesc, int currIdx, const int loWinIdx[], const int hiWinIdx[], const int devSeqLengthsQO[], const int devSeqLengthsKV[], const cudnnSeqDataDescriptor_t qDesc, const void *queries, const void *residuals, const cudnnSeqDataDescriptor_t kDesc, const void *keys, const cudnnSeqDataDescriptor_t vDesc, const void *values, const cudnnSeqDataDescriptor_t oDesc, void *out, size_t weightSizeInBytes, const void *weights, size_t workSpaceSizeInBytes, void *workSpace, size_t reserveSpaceSizeInBytes, void *reserveSpace) {
  opencuda::kernels::MhaForwardProblem jobs;
  if (opencuda::cudnn::mha::TryBuildLocalMhaForward(
          opencuda::cudnn::mha::kSymMhaFwd, handle, attnDesc, currIdx, loWinIdx,
          hiWinIdx, devSeqLengthsQO, devSeqLengthsKV, qDesc, queries, residuals,
          kDesc, keys, vDesc, values, oDesc, out, weightSizeInBytes, weights,
          workSpaceSizeInBytes, workSpace, reserveSpaceSizeInBytes, reserveSpace,
          &jobs)) {
    const opencuda::cudnn::StreamChoice choice =
        opencuda::cudnn::b1::ResolveStreamChoice(handle);
    if (opencuda::cudnn::mha::RunLocalMhaForward(
            opencuda::cudnn::mha::kSymMhaFwd, choice, &jobs)) {
      return CUDNN_STATUS_SUCCESS;
    }
  }
  // 转发放行（参数与返回值原样透传，§5.3「不要伪造成功」）。
  opencuda::cudnn::mha::MhaNoteForwarded(opencuda::cudnn::mha::kSymMhaFwd);
  return OPENCUDA_FORWARD_LIBRARY(
      "cudnn", cudnnMultiHeadAttnForward, handle, attnDesc, currIdx, loWinIdx,
      hiWinIdx, devSeqLengthsQO, devSeqLengthsKV, qDesc, queries, residuals,
      kDesc, keys, vDesc, values, oDesc, out, weightSizeInBytes, weights,
      workSpaceSizeInBytes, workSpace, reserveSpaceSizeInBytes, reserveSpace);
}
