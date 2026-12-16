// OpenCuda · cuDNN · 分隔归一化（DivisiveNormalization）前向强定义
// （反向 = EP → **W 弱桩**，PM 裁决回退）
//
// 任务：T-cudnn-v1-c2b-misc · SA-0144（cudnn 阶段批 C2b —— 散件族）
//
// ── 本文件负责的符号（1 个强定义 + 1 个 W 注记）───────────────────────────────
//
//   cudnnDivisiveNormalizationForward   → **real**（means=NULL 准入面本地
//     实算；与 LRN 是**同族不同轴**邻族 —— 第 21 次预警之判别结论：LRN 窗
//     在 dim1（通道）、DivNorm 窗在**空间维**（每维 lrnN extent）；α 缩放
//     α/lrnN vs α/lrnN^nd；分子都是 x（means 只进 S —— divn_means_sentinel
//     反解钉死）。**独立内核，不共模板**（归约轴与缩放都不同；共模板的
//     参数化复杂度 > 收益））。
//
//   cudnnDivisiveNormalizationBackward  → **EP → 维持 W（弱桩，生成器自动）**。
//     **PM 裁决 2026-12-16（follow-up #3）**：EP×2 回退为弱桩，不保持强
//     定义恒转发 —— 依据（既定判例）：① SA-0136 先例（bdmm ×4 EP 维持 W，
//     BdmmStayWeak 显式断言）；② cudnn triage 先例（4 EP 符号在 W 桶）；
//     ③ d_d 判例（EP = 注记 + 不计进展 —— 强定义 = T = 虚增实现率）；
//     ④ 「壳不爬」判例（SA-0102：恒转发强定义是壳，T 只数真实现）；
//     ⑤ T 轨迹诚实性（用户可见的 T 轨迹不得含壳）。
//     EP 证据链保留（docs/reports/surface/SA-0144.md §1.3）：dx 公式已钉死
//     （空间窗 + α/lrnN^nd + **前向窗** T 求和域 —— 偶数 lrnN 判据与 LRN
//     反向的反向窗约定**不同**），但 **dMeans 钉不死**：divn_dm_col 探针
//     （dy=单尖峰）显示官方 dMeans 的支撑集 = **{spike} 本身** —— 任何
//     「y 对 means 的窗耦合梯度」形态都必然在窗口邻域非零 → 官方 dMeans
//     不是该前向公式的解析梯度；5 个解析候选全拒（divn_dm_dump）。dx 对而
//     dMeans 错 = 半成品 → 整符号出口（任务书：定不了 → 出口 + 证据）。
//
//   observed=0（legacy 覆盖率爬坡）。
//
// ── 设计 ──────────────────────────────────────────────────────────────────────
//
//   前向：准入（TryBuildLocalDivnForward —— means 必须 NULL；dtype FLOAT；
//   rank {4,5}；α_o/β_o=1/0；x≠y）→ 流三态 → 单内核全写 → 打点；余量转发。
//
// ── 语义 grounding（官方公开头 cudnn_ops_v9.h + SA-0144 探针实测）──────────
//
//   探针全表见 docs/reports/surface/SA-0144.md：
//   * 前向公式（divn_sweep lrnN∈{1..5} 全 mismatch=0 + divn_rank5 rank-5
//     mismatch=0 + divn_solve E1）：
//       y = α_o·x·(k + (α_d/lrnN^nd)·Σ_{j∈W(i)} x[j]²)^(−β_d) + β_o·y_old
//     W = 空间窗（最后 nd=rank−2 维，每维 lrnN extent [c−lb, c+la]，越界裁剪）；
//     **分子 = x**（divn_means_sentinel：means=777 时 y[0]=0.0020365 =
//     x[0]/√(k+(α/9)·Σ(x−777)²) 反解精确命中 —— 分子若为 (x−means) 应得
//     −4.75 量级）；
//   * means≠NULL **不准入**（divn_fwd2 判例）：host 指针 → 官方 no-op 全零；
//     device 常量（777）→ 按上式算；device 图案值 → **设备端非法访问毒化
//     上下文**（后续全部调用 2000）—— 官方本平台行为不稳 → 转发（官方行为
//     原样）；
//   * mode 只 0（越枚举值官方 rc=0 且逐位一致 —— mode_vals）；
//   * 失败模式（err 矩阵）：NULL handle/normDesc/xDesc/yDesc 官方**段错误**；
//     NULL alpha/beta 官方 **2000**（与 LRN 不同命！LRN 的 alpha NULL 是
//     段错误）；x/y/temp/temp2/dy/dx 官方 2000；
//   * temp/temp2 是官方契约的 [out] 临时量（「do not have to be preserved」）
//     —— 我们的内核**不写**它们（不写不违约；写与官方不同的内容反而造假）。
//
// ── 注释与签名的写法（gen_forwarders.py 的坑，别改；同 cudnn_c2b_lrn.cc）───
// ⚠️ cudnnDivisiveNormalizationBackward 的强定义已按 PM 裁决删除
// （2026-12-16）—— 本文件不得再出现它的行首完整定义形态（否则
// discover_implemented() 会跳过弱桩生成，EP=W 回退失效）。

#include <cudnn.h>

#include "libcudart/cudnn/cudnn_c2b_common.h"

// 执行一次分隔归一化前向（means=NULL 准入 → 单内核；其余转发放行）。
extern "C" cudnnStatus_t cudnnDivisiveNormalizationForward(cudnnHandle_t handle, cudnnLRNDescriptor_t normDesc, cudnnDivNormMode_t mode, const void *alpha, const cudnnTensorDescriptor_t xDesc, const void *x, const void *means, void *temp, void *temp2, const void *beta, const cudnnTensorDescriptor_t yDesc, void *y) {
  opencuda::cudnn::c2b::DivnForwardJobs jobs;
  if (opencuda::cudnn::c2b::TryBuildLocalDivnForward(
          opencuda::cudnn::c2b::kSymDivnFwd, handle, normDesc,
          static_cast<int>(mode), alpha, xDesc, x, means, temp, temp2, beta,
          yDesc, y, &jobs)) {
    const opencuda::cudnn::StreamChoice choice =
        opencuda::cudnn::b1::ResolveStreamChoice(handle);
    if (opencuda::cudnn::c2b::RunLocalDivnForward(
            opencuda::cudnn::c2b::kSymDivnFwd, choice, &jobs)) {
      return CUDNN_STATUS_SUCCESS;
    }
  }
  // 转发放行（参数与返回值原样透传，§5.3「不要伪造成功」）。
  opencuda::cudnn::c2b::C2BNoteForwarded(opencuda::cudnn::c2b::kSymDivnFwd);
  return OPENCUDA_FORWARD_LIBRARY(
      "cudnn", cudnnDivisiveNormalizationForward, handle, normDesc, mode,
      alpha, xDesc, x, means, temp, temp2, beta, yDesc, y);
}
