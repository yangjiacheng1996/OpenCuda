// OpenCuda · cuDNN · 「自己算 SpatialTf 采样前向」的强定义
//
// 任务：T-cudnn-v1-spatialtf · SA-0146（cudnn 阶段批 SpatialTf —— 空间变换族）
//
// ── 本文件负责的符号 ──────────────────────────────────────────────────────────
//
//   cudnnSpatialTfSamplerForward   （按网格采样输入 —— 双线性 + 零填充）
//
//   observed=0（legacy 覆盖率爬坡；full_surface.csv W 行，PM fact-base 实核
// 2026-12-16）。分类：**hybrid**（准入面本地实算；张量 desc 经官方 getter
// 读 = 正常面非 EP；余量全转发）。
//
// ── 同批其余 3 个符号 = 出口 → W 弱桩（本文件无它们的强定义）─────────────────
//
//   * cudnnSpatialTfGridGeneratorForward / cudnnSpatialTfGridGeneratorBackward
//     （**EP**）：grid 形状/dtype/rank 唯一来源是 stDesc（签名无张量 desc），
//     stDesc **无公开 getter** → 本地路径不可行 → 维持 W typed 弱桩（C2b
//     裁决 #3 判例）。证据链：docs/reports/surface/SA-0146.md §EP。
//   * cudnnSpatialTfSamplerBackward（**诚实出口**）：官方 bwd 有 stDesc 验证
//     门（stDesc 空间维 == dyDesc 空间维，否则 2000 —— probe3 c1–c6 钉死），
//     stDesc 无 getter → 该门不可验证 → 本地路径无法保证错误透传（会伪造
//     成功，§5.3）→ 维持 W。计算语义已钉死（sb/sb2/sb_numleg bit-exact）并
//     记录于 SA-0146.md §bwd-出口（PM 裁决改判可复活）。
//
// ── 设计：准入 → 单内核全写；其余一律转发 ─────────────────────────────────────
//
//   与 cudnn_c2b_lrn.cc 同一纪律：
//   1. **准入面**（TryBuildLocalSfForward）只放行「官方行为已实测 + 自研内核
//      已数值验证」的组合；每个拒绝点记一个 reason 计数（首个拒绝即计数）；
//   2. 准入通过 → 流三态判据（b1 ResolveStreamChoice）→ 内核入队 →
//      成功本地打点；失败/无上下文 → 归因 + 转发（**全写语义** —— sentinels
//      探针钉死官方全量覆写 y → 失败后转发安全）；
//   3. 其余一切 → **转发放行**，官方自己面对（错误码原样透传，§5.3）。
//
// ── 语义 grounding（官方公开头 cudnn_ops_v9.h + SA-0146 探针实测）──────────
//
//   探针全表见 docs/reports/surface/SA-0146.md（~/sa0146/probe_out/）：
//   * 前向（sf_identity / sf_formula / sf_boundary / sf_alpha_beta /
//     sf_shapes / sf_dtype 全 mismatch=0）：
//       y[n,c,oh,ow] = α·bilinear(x[n,c], grid[n,oh,ow]) + β·y_old
//       x_pix = (gx+1)(W−1)/2（align_corners=true 逆变换）；floor；
//       **零填充边界**；逐通道；输出形状 = yDesc 空间维（fwd 无 stDesc
//       验证门 —— 8+ 探针实证）；grid [N,OH,OW,2] 通道序 (x,y)；
//       dtype = 张量 desc dtype（stDesc.dataType 调用时死亡）；
//   * 接受域：dtype 只 FLOAT（v1 只 fp32 内核；DOUBLE/HALF 官方值级全对 →
//     转发）；rank 只 4（官方调用门；stDesc rank 无关）；空间维 ≥ 2；
//     连续；α/β 任意值（blend 已实现 —— 与 c2b 不同）；x==y 别名 → 转发；
//   * 失败模式（err 矩阵，独立进程实证）：NULL handle 官方 2000；NULL
//     stDesc 官方**段错误**（全族）；sf_fwd 的 alpha/beta/xDesc/yDesc NULL
//     **段错误**、alpha 设备指针**段错误**（标量 host 侧读，纪律⑮）；x/grid/
//     y NULL 官方 2000。→ 段错误路径严禁进测试（§9.2.1 第 3 条）；准入面
//     要求全指针非空 → 天然走转发（忠实）。
//
// ── 句柄方案（红线 D；与 C2b 一致）───────────────────────────────────────────
//
//   cudnnCreate 仍转发官方 → handle 是**官方不透明形态**。本文件不解引用它：
//   * 流：问官方公开 getter cudnnGetStream（ResolveAs → 改名副本；三态判据）；
//   * 描述符状态：问官方公开 getter（cudnnGetTensorNdDescriptor）。
//   stDesc 本身**不读**（探针钉死 fwd 调用时它行为死亡：形状/dtype/rank 全
//   由张量 desc 决定 —— 见 cudnn_stf_admit_stats.h 文件头）。
//
// ── 注释与签名的写法（PM 已实测的坑，别改）─────────────────────────────────
//
// tools/forward/gen_forwarders.py 的 discover_implemented() 用正则扫
// src/libcudart/** 下的强定义，据此跳过为这些符号生成弱桩：
//   * 真正的定义**必须能被「行首完整定义形态」的正则认出**（定义写在一行里）；
//   * 块注释里独占一行的完整签名会被误判 → 本文件只用 // 行注释，
//     且不在注释里写出完整形态的签名。

#include <cudnn.h>

#include "libcudart/cudnn/cudnn_stf_common.h"

// 执行一次 SpatialTf 采样前向（准入 → 单内核；其余转发放行）。
extern "C" cudnnStatus_t cudnnSpatialTfSamplerForward(cudnnHandle_t handle, cudnnSpatialTransformerDescriptor_t stDesc, const void *alpha, const cudnnTensorDescriptor_t xDesc, const void *x, const void *grid, const void *beta, cudnnTensorDescriptor_t yDesc, void *y) {
  opencuda::kernels::StfSfForwardProblem jobs;
  if (opencuda::cudnn::stf::TryBuildLocalSfForward(
          opencuda::cudnn::stf::kSymSfFwd, handle, stDesc, alpha, xDesc, x,
          grid, beta, yDesc, y, &jobs)) {
    const opencuda::cudnn::StreamChoice choice =
        opencuda::cudnn::b1::ResolveStreamChoice(handle);
    if (opencuda::cudnn::stf::RunLocalSfForward(
            opencuda::cudnn::stf::kSymSfFwd, choice, &jobs)) {
      return CUDNN_STATUS_SUCCESS;
    }
  }
  // 转发放行（参数与返回值原样透传，§5.3「不要伪造成功」）。
  opencuda::cudnn::stf::StfNoteForwarded(opencuda::cudnn::stf::kSymSfFwd);
  return OPENCUDA_FORWARD_LIBRARY(
      "cudnn", cudnnSpatialTfSamplerForward, handle, stDesc, alpha, xDesc, x,
      grid, beta, yDesc, y);
}
