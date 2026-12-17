// OpenCuda · cuDNN · 「自己算 persistent RNN 前向」的强定义
//
// 任务：T-cudnn-v1-rnn-fwd · SA-0151（cudnn 阶段 follow-up 实现批 a）
//
// ── 本文件负责的符号 ──────────────────────────────────────────────────────────
//
//   cudnnRNNForward（persistent RNN 前向，descriptor 形态 —— RNNDataDescriptor
//   + TensorDescriptor，单 fwdMode 参数；SA-0150 坑④钉死，非 v6 分立数组）。
//
//   observed=0（legacy 覆盖率爬坡；full_surface.csv W 行 L1541，PM fact-base
//   实核）。分类：**hybrid**（准入面本地实算；RNNDesc/RNNDataDesc/TensorDesc
//   经官方 getter 读 + 权重布局经 GetRNNWeightParams 解码 + ws 需求经官方
//   查询 = 正常面非 EP；余量全转发）。沿 CTC（SA-0148）/ MHA（SA-0147）判例。
//   SA-0150 已钉死 hybrid 准入成立（引擎驱动配方 §2.7 + 谓词链 §4 + 权重解码
//   §5）；本批落地本地时序核 + 钉死权重布局语义（报告 §SA-0151）。
//
// ── 设计：准入 → 内核；其余一律转发 ─────────────────────────────────────────
//
//   与 cudnn_ctc_loss.cc 同一纪律：
//   1. **准入面**（TryBuildLocalRnnForward）只放行「官方行为已探针钉死 + 自研
//      内核已数值验证」的组合（v1：LSTM / DOUBLE_BIAS / UNI 1L / FLOAT /
//      DEFAULT math / proj>0 / aux EN / dd=NULL 或 rate==0 / SEQ_MAJOR_UNPACKED /
//      h,c 4d 连续 / seqLen∈[0,T] 且与 desc 一致 / ws 三件套 ≥ 官方查询值）；
//      每个拒绝点记一个 reason 计数（首个拒绝即计数）；
//   2. 准入通过 → 流三态判据（b1 ResolveStreamChoice）→ 逐伪层内核入队 →
//      成功本地打点；失败/无上下文 → 归因 + 转发；
//   3. 其余一切 → **转发放行**，官方自己面对（错误码原样透传，§5.3）。
//      含官方段错误路径：本族失败面全优雅（SA-0150 err 矩阵：NULL → 2000，
//      无段错误）—— 准入拒绝 → 转发 → 官方 2000 = 忠实。
//
// ── 语义 grounding（SA-0151 探针全表见 docs/reports/surface/SA-0151.md）──────
//
//   投影 LSTM 公式 / 权重布局（9 tile + 尾部 bias side-major）/ [T][N][V] 布局 /
//   padding 跳过 + y 写 padFill / hy=y[T-1] / hx,cx NULL→零 / TRAIN y==INFERENCE
//   bitwise / INFERENCE 忽略 dropout / 引擎默认 TF32（本核 fp32 精确，不复刻
//   TF32 —— 容差档 models.cudnn_conv.fp32 覆盖干净 fp32 路径 ~1e-6）—— 全部见
//   rnn_fwd_launcher.h 文件头（逐条探针标注）。
//
// ── TRAINING 准入声明（已知限制，报告申报）───────────────────────────────────
//
//   本地 TRAIN 的 y 与 INFERENCE bitwise 同（探针钉死）+ reserve 空间本地内核
//   **不写** —— 官方 reserve 供 BackwardData/BackwardWeights 消费；本地 TRAIN
//   的 reserve 不保证官方兼容。需要梯度的调用方不得依赖本地 TRAIN 的 reserve
//   （observed=0；SA-0152 落地 backward 时再评估 reserve 兼容策略）。
//
// ── 注释与签名的写法（PM 已实测的坑，别改）─────────────────────────────────
//
//   tools/forward/gen_forwarders.py 的 discover_implemented() 用正则扫
//   src/libcudart/** 下的强定义，据此跳过为这些符号生成弱桩：
//     * 真正的定义**必须能被「行首完整定义形态」的正则认出**（定义写在一行里）；
//     * 块注释里独占一行的完整签名会被误判 → 本文件只用 // 行注释，
//     * 且不在注释里写出完整形态的签名。

#include <cudnn.h>

#include "libcudart/cudnn/cudnn_rnn_common.h"

// 执行一次 persistent RNN 前向（准入 → 内核；其余转发放行）。
extern "C" cudnnStatus_t cudnnRNNForward(cudnnHandle_t handle, cudnnRNNDescriptor_t rnnDesc, cudnnForwardMode_t fwdMode, const int32_t devSeqLengths[], cudnnRNNDataDescriptor_t xDesc, const void *x, cudnnRNNDataDescriptor_t yDesc, void *y, cudnnTensorDescriptor_t hDesc, const void *hx, void *hy, cudnnTensorDescriptor_t cDesc, const void *cx, void *cy, size_t weightSpaceSize, const void *weightSpace, size_t workSpaceSize, void *workSpace, size_t reserveSpaceSize, void *reserveSpace) {
  opencuda::cudnn::rnn::RnnFwdLocal local{};
  if (opencuda::cudnn::rnn::TryBuildLocalRnnForward(
          opencuda::cudnn::rnn::kSymFwd, handle, rnnDesc, fwdMode,
          devSeqLengths, xDesc, x, yDesc, y, hDesc, hx, hy, cDesc, cx, cy,
          weightSpaceSize, weightSpace, workSpaceSize, workSpace,
          reserveSpaceSize, reserveSpace, &local)) {
    const opencuda::cudnn::StreamChoice choice =
        opencuda::cudnn::b1::ResolveStreamChoice(handle);
    if (opencuda::cudnn::rnn::RunLocalRnnForward(
            opencuda::cudnn::rnn::kSymFwd, choice, &local)) {
      return CUDNN_STATUS_SUCCESS;
    }
  }
  // 转发放行（参数与返回值原样透传，§5.3「不要伪造成功」）。
  opencuda::cudnn::rnn::RnnNoteForwarded(opencuda::cudnn::rnn::kSymFwd);
  return OPENCUDA_FORWARD_LIBRARY(
      "cudnn", cudnnRNNForward, handle, rnnDesc, fwdMode, devSeqLengths, xDesc,
      x, yDesc, y, hDesc, hx, hy, cDesc, cx, cy, weightSpaceSize, weightSpace,
      workSpaceSize, workSpace, reserveSpaceSize, reserveSpace);
}
