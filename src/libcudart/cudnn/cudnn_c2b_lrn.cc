// OpenCuda · cuDNN · 「自己算 LRN 跨通道归一化前向/反向」的强定义
//
// 任务：T-cudnn-v1-c2b-misc · SA-0144（cudnn 阶段批 C2b —— 散件族）
//
// ── 本文件负责的符号 ──────────────────────────────────────────────────────────
//
//   cudnnLRNCrossChannelForward   （局部响应归一化前向 —— dim1 通道窗归约）
//   cudnnLRNCrossChannelBackward  （局部响应归一化反向 —— T 用反向窗）
//
//   全部 observed=0（legacy 覆盖率爬坡；full_surface.csv W 行，PM fact-base
// 实核 2026-12-16）。分类：**real**（准入面本地实算；余量全转发）。
//
// ── 设计：准入 → 单内核全写；其余一律转发 ─────────────────────────────────────
//
//   与 cudnn_c2a_forward.cc 同一纪律：
//   1. **准入面**（TryBuildLocalLrn*）只放行「官方行为已实测 + 自研内核已
//      数值验证」的组合；每个拒绝点记一个 reason 计数（首个拒绝即计数）；
//   2. 准入通过 → 流三态判据（b1 ResolveStreamChoice）→ 单内核入队 →
//      成功本地打点；失败/无上下文 → 归因 + 转发（**全写语义** —— sentinels
//      探针钉死官方全量覆写 → 失败后转发安全）；
//   3. 其余一切 → **转发放行**，官方自己面对（错误码原样透传，§5.3）。
//
// ── 语义 grounding（官方公开头 cudnn_ops_v9.h + SA-0144 探针实测）──────────
//
//   探针全表见 docs/reports/surface/SA-0144.md（~/sa0144/probe_out/）：
//   * 前向公式（lrn_formula 三组参数 + lrn_bounds 六边界 + lrn_ranks 三 rank
//     + lrn_dtypes 三 dtype 全 mismatch=0）：
//       y = α_o·x·(k + (α_d/lrnN)·Σ_{j∈W(c)} x[j]²)^(−β_d) + β_o·y_old
//     W(c) = [c−lb, c+la]∩[0,C)，lb=(lrnN−1)/2，la=lrnN−lb−1（官方头钉死）；
//     **α_d 除以 lrnN**（F2 判据：F1 no-/N mismatch=96/96，F2 /N mismatch=0）；
//   * 反向公式（lrn_bwd B2 + lrn_bwd_n4 + lrn_bwd_blend 全 mismatch=0）：
//       dx = α_o·(D_j·dy_j − 2·(α_d/lrnN)·β_d·x_j·T_j) + β_o·dx_old
//       T_j = Σ_{i∈Wrev(j)} dy_i·x_i·base_i^(−β_d−1)，Wrev(j)=[j−la, j+lb]
//     （**反向窗** —— 偶数 lrnN 判据：lrn_bwd_n4 rev 窗 mismatch=0）；
//     **y 不被消费**（y_garbage 探针：垃圾 y 与正确 y 的 dx 逐位一致）；
//   * 接受域：dtype 只 FLOAT（BF16 官方 3000；DOUBLE/HALF 官方值级对但 v1
//     只 fp32 内核）；rank {3,4,5}（rank-2 官方 2000）；lrnMode 只 0（越枚举
//     值官方 rc=0 且与 0 逐位一致 —— mode_vals；只准入枚举值 = 行为不变）；
//     α_o/β_o 只 1/0（blend 已钉死未实现）；x≠y（官方支持原地 —— lrn_inplace
//     探针值级全对 —— 我们单趟内核有读写竞态 → 原地转发）；
//   * 失败模式（err 矩阵，独立进程实证）：fwd 的 NULL handle/normDesc/
//     alpha/beta/xDesc 官方**段错误**，x/y/yDesc 官方 2000；bwd 的 NULL
//     handle/normDesc/beta/xDesc/dyDesc/dxDesc **段错误**，alpha/y/yDesc 官方
//     rc=0（出参语义未验证 → 转发），x/dy/dx 官方 2000。→ 段错误路径严禁进
//     测试（§9.2.1 第 3 条）；准入面要求全指针非空 → 天然走转发（忠实）。
//
// ── 句柄方案（红线 D；与 C2a 一致）───────────────────────────────────────────
//
//   cudnnCreate 仍转发官方 → handle 是**官方不透明形态**。本文件不解引用它：
//   * 流：问官方公开 getter cudnnGetStream（ResolveAs → 改名副本；三态判据）；
//   * 描述符状态：问官方公开 getter（cudnnGetTensorNdDescriptor /
//     cudnnGetLRNDescriptor）。
//
// ── 注释与签名的写法（PM 已实测的坑，别改）─────────────────────────────────
//
// tools/forward/gen_forwarders.py 的 discover_implemented() 用正则扫
// src/libcudart/** 下的强定义，据此跳过为这些符号生成弱桩：
//   * 真正的定义**必须能被「行首完整定义形态」的正则认出**（定义写在一行里）；
//   * 块注释里独占一行的完整签名会被误判 → 本文件只用 // 行注释，
//     且不在注释里写出完整形态的签名。

#include <cudnn.h>

#include "libcudart/cudnn/cudnn_c2b_common.h"

// 执行一次 LRN 跨通道前向（准入 → 单内核；其余转发放行）。
extern "C" cudnnStatus_t cudnnLRNCrossChannelForward(cudnnHandle_t handle, cudnnLRNDescriptor_t normDesc, cudnnLRNMode_t lrnMode, const void *alpha, const cudnnTensorDescriptor_t xDesc, const void *x, const void *beta, const cudnnTensorDescriptor_t yDesc, void *y) {
  opencuda::cudnn::c2b::LrnForwardJobs jobs;
  if (opencuda::cudnn::c2b::TryBuildLocalLrnForward(
          opencuda::cudnn::c2b::kSymLrnFwd, handle, normDesc,
          static_cast<int>(lrnMode), alpha, xDesc, x, beta, yDesc, y,
          &jobs)) {
    const opencuda::cudnn::StreamChoice choice =
        opencuda::cudnn::b1::ResolveStreamChoice(handle);
    if (opencuda::cudnn::c2b::RunLocalLrnForward(
            opencuda::cudnn::c2b::kSymLrnFwd, choice, &jobs)) {
      return CUDNN_STATUS_SUCCESS;
    }
  }
  // 转发放行（参数与返回值原样透传，§5.3「不要伪造成功」）。
  opencuda::cudnn::c2b::C2BNoteForwarded(opencuda::cudnn::c2b::kSymLrnFwd);
  return OPENCUDA_FORWARD_LIBRARY(
      "cudnn", cudnnLRNCrossChannelForward, handle, normDesc, lrnMode, alpha,
      xDesc, x, beta, yDesc, y);
}

// 执行一次 LRN 跨通道反向（准入 → 单内核；y 不被消费 —— 探针钉死）。
extern "C" cudnnStatus_t cudnnLRNCrossChannelBackward(cudnnHandle_t handle, cudnnLRNDescriptor_t normDesc, cudnnLRNMode_t lrnMode, const void *alpha, const cudnnTensorDescriptor_t yDesc, const void *y, const cudnnTensorDescriptor_t dyDesc, const void *dy, const cudnnTensorDescriptor_t xDesc, const void *x, const void *beta, const cudnnTensorDescriptor_t dxDesc, void *dx) {
  opencuda::cudnn::c2b::LrnBackwardJobs jobs;
  if (opencuda::cudnn::c2b::TryBuildLocalLrnBackward(
          opencuda::cudnn::c2b::kSymLrnBwd, handle, normDesc,
          static_cast<int>(lrnMode), alpha, yDesc, y, dyDesc, dy, xDesc, x,
          beta, dxDesc, dx, &jobs)) {
    const opencuda::cudnn::StreamChoice choice =
        opencuda::cudnn::b1::ResolveStreamChoice(handle);
    if (opencuda::cudnn::c2b::RunLocalLrnBackward(
            opencuda::cudnn::c2b::kSymLrnBwd, choice, &jobs)) {
      return CUDNN_STATUS_SUCCESS;
    }
  }
  opencuda::cudnn::c2b::C2BNoteForwarded(opencuda::cudnn::c2b::kSymLrnBwd);
  return OPENCUDA_FORWARD_LIBRARY(
      "cudnn", cudnnLRNCrossChannelBackward, handle, normDesc, lrnMode, alpha,
      yDesc, y, dyDesc, dy, xDesc, x, beta, dxDesc, dx);
}
