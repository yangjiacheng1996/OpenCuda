// OpenCuda · cuDNN · 「自己算 legacy CTC 损失」的强定义
//
// 任务：T-cudnn-v1-xl-ctc · SA-0148（cudnn 阶段批 D3+ XL-a —— CTC 损失族）
//
// ── 本文件负责的符号 ──────────────────────────────────────────────────────────
//
//   cudnnCTCLoss（CTC 损失 + 梯度，legacy 版：labels/lengths 在 host 内存；
//   cuDNN 9.0 代 legacy API —— deprecated 但官方仍导出且可执行 —— 全模式探针
//   rc=0）。
//
//   observed=0（legacy 覆盖率爬坡；full_surface.csv W 行 L1385，PM fact-base
//   实核 2026-12-16）。分类：**hybrid**（准入面本地实算；CTCLossDesc/TensorDesc
//   经官方 getter 读 + workspace 需求经官方 WsSize 查询 = 正常面非 EP；余量全
//   转发）。沿 MHA（SA-0147）判例。
//
// ── 同批另一符号 ──────────────────────────────────────────────────────────────
//
//   cudnnCTCLoss_v8（labels/lengths 在设备）在 cudnn_ctc_loss_v8.cc（同批
//   hybrid —— v8 模式探针钉死：有效输入下与 legacy bitwise 一致）。
//
// ── 设计：准入 → 内核；其余一律转发 ─────────────────────────────────────────
//
//   与 cudnn_mha_forward.cc 同一纪律：
//   1. **准入面**（TryBuildLocalCtcLoss）只放行「官方行为已实测 + 自研内核
//      已数值验证」的组合；每个拒绝点记一个 reason 计数（首个拒绝即计数）；
//   2. 准入通过 → 流三态判据（b1 ResolveStreamChoice）→ 内核入队 →
//      成功本地打点；失败/无上下文 → 归因 + 转发；
//   3. 其余一切 → **转发放行**，官方自己面对（错误码原样透传，§5.3）。
//      含官方段错误路径（NULL handle/probsDesc/ctcLossDesc —— fail0/1/4 探针）：
//      准入拒绝 → 转发 → 官方段错误 = 忠实（红线 D：不进共享套件）。
//
// ── 语义 grounding（SA-0148 探针全表见 docs/reports/surface/SA-0148.md）──────
//
//   CTC forward-backward + blank=0 + runs-first 折叠 + 梯度修正项（NONE：
//   g + p·1[g==0]；SOFTMAX：Jacobian∘g）+ OOB 拒绝转发 —— 全部见 ctc_launcher.h
//   文件头（逐条探针标注）。数值：fp32 存储 + double 累加 → vs 官方干净 fp32
//   路径 ~1e-6（容差档 models.cudnn_conv.fp32；suite 5 形状族钉死）。
//
// ── 注释与签名的写法（PM 已实测的坑，别改）─────────────────────────────────
//
//   tools/forward/gen_forwarders.py 的 discover_implemented() 用正则扫
//   src/libcudart/** 下的强定义，据此跳过为这些符号生成弱桩：
//     * 真正的定义**必须能被「行首完整定义形态」的正则认出**（定义写在一行里）；
//     * 块注释里独占一行的完整签名会被误判 → 本文件只用 // 行注释，
//     * 且不在注释里写出完整形态的签名。

#include <cudnn.h>

#include "libcudart/cudnn/cudnn_ctc_common.h"

// 执行一次 legacy CTC 损失（准入 → 内核；其余转发放行）。
extern "C" cudnnStatus_t cudnnCTCLoss(cudnnHandle_t handle, const cudnnTensorDescriptor_t probsDesc, const void *probs, const int hostLabels[], const int hostLabelLengths[], const int hostInputLengths[], void *costs, const cudnnTensorDescriptor_t gradientsDesc, void *gradients, cudnnCTCLossAlgo_t algo, cudnnCTCLossDescriptor_t ctcLossDesc, void *workspace, size_t workSpaceSizeInBytes) {
  opencuda::kernels::CtcLossProblem problem{};
  if (opencuda::cudnn::ctc::TryBuildLocalCtcLoss(
          opencuda::cudnn::ctc::kSymCtcLoss, handle, probsDesc, probs,
          hostLabels, hostLabelLengths, hostInputLengths, costs, gradientsDesc,
          gradients, static_cast<int>(algo), ctcLossDesc, workspace,
          workSpaceSizeInBytes, &problem)) {
    const opencuda::cudnn::StreamChoice choice =
        opencuda::cudnn::b1::ResolveStreamChoice(handle);
    if (opencuda::cudnn::ctc::RunLocalCtc(
            opencuda::cudnn::ctc::kSymCtcLoss, choice, &problem)) {
      return CUDNN_STATUS_SUCCESS;
    }
  }
  // 转发放行（参数与返回值原样透传，§5.3「不要伪造成功」）。
  opencuda::cudnn::ctc::CtcNoteForwarded(opencuda::cudnn::ctc::kSymCtcLoss);
  return OPENCUDA_FORWARD_LIBRARY(
      "cudnn", cudnnCTCLoss, handle, probsDesc, probs, hostLabels,
      hostLabelLengths, hostInputLengths, costs, gradientsDesc, gradients,
      algo, ctcLossDesc, workspace, workSpaceSizeInBytes);
}