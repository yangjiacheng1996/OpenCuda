// OpenCuda · cuDNN · 「自己算 legacy CTC 损失 v8」的强定义
//
// 任务：T-cudnn-v1-xl-ctc · SA-0148（cudnn 阶段批 D3+ XL-a —— CTC 损失族）
//
// ── 本文件负责的符号 ──────────────────────────────────────────────────────────
//
//   cudnnCTCLoss_v8（CTC 损失 + 梯度，v8 版：**labels/lengths 在 GPU 内存**
//   —— 与 legacy 的唯一语义差异（头文件文档明言）+ 参数顺序差异（algo/desc
//   提前；workSpaceSizeInBytes 在 workspace **之前**））。
//
//   observed=0（legacy 覆盖率爬坡；full_surface.csv W 行 L1386，PM fact-base
//   实核 2026-12-16）。分类：**hybrid**（同 cudnnCTCLoss —— v8 模式探针钉死：
//   有效输入下 cost/grads 与 legacy **bitwise 一致**）。
//
// ── v8 专属门控细节 ──────────────────────────────────────────────────────────
//
//   labels/lengths 在设备 → 门控经 CtcMemcpyDtoH 拉 host 副本校验（标签域 /
//   OOB / 形状）；D2H 失败（无上下文 / 图捕获中同步拷贝非法）→ 拒绝 → 转发
//   （忠实 —— 官方面对自己的设备数组）。内核直读调用方设备数组（不走
//   workspace 暂存 —— 与 legacy 的差异只在门控侧）。
//
// ── 设计：准入 → 内核；其余一律转发 ─────────────────────────────────────────
//
//   与 cudnn_ctc_loss.cc 同一纪律（TryBuildLocalCtcLossV8 + RunLocalCtc）；
//   官方段错误路径（v8failnull 探针：NULL labels → 官方 rc=0 读垃圾 —— 准入
//   拒绝 → 转发忠实）。
//
// ── 语义 grounding ────────────────────────────────────────────────────────────
//
//   见 ctc_launcher.h 文件头（公式 / 自动机 / blank=0 / 折叠序 / 梯度修正项 /
//   OOB / 写入域 —— 逐条探针标注）。
//
// ── 注释与签名的写法（PM 已实测的坑，别改）─────────────────────────────────
//
//   discover_implemented() 正则要求定义在**一行里**；注释里不写完整形态签名。

#include <cudnn.h>

#include "libcudart/cudnn/cudnn_ctc_common.h"

// 执行一次 legacy CTC 损失 v8（准入 → 内核；其余转发放行）。
extern "C" cudnnStatus_t cudnnCTCLoss_v8(cudnnHandle_t handle, cudnnCTCLossAlgo_t algo, cudnnCTCLossDescriptor_t ctcLossDesc, const cudnnTensorDescriptor_t probsDesc, const void *probs, const int labels[], const int labelLengths[], const int inputLengths[], void *costs, const cudnnTensorDescriptor_t gradientsDesc, void *gradients, size_t workSpaceSizeInBytes, void *workspace) {
  opencuda::kernels::CtcLossProblem problem{};
  if (opencuda::cudnn::ctc::TryBuildLocalCtcLossV8(
          opencuda::cudnn::ctc::kSymCtcLossV8, handle, static_cast<int>(algo),
          ctcLossDesc, probsDesc, probs, labels, labelLengths, inputLengths,
          costs, gradientsDesc, gradients, workSpaceSizeInBytes, workspace,
          &problem)) {
    const opencuda::cudnn::StreamChoice choice =
        opencuda::cudnn::b1::ResolveStreamChoice(handle);
    if (opencuda::cudnn::ctc::RunLocalCtc(
            opencuda::cudnn::ctc::kSymCtcLossV8, choice, &problem)) {
      return CUDNN_STATUS_SUCCESS;
    }
  }
  // 转发放行（参数与返回值原样透传，§5.3「不要伪造成功」）。
  opencuda::cudnn::ctc::CtcNoteForwarded(opencuda::cudnn::ctc::kSymCtcLossV8);
  return OPENCUDA_FORWARD_LIBRARY(
      "cudnn", cudnnCTCLoss_v8, handle, algo, ctcLossDesc, probsDesc, probs,
      labels, labelLengths, inputLengths, costs, gradientsDesc, gradients,
      workSpaceSizeInBytes, workspace);
}