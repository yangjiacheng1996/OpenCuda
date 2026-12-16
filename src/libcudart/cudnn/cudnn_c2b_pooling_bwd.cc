// OpenCuda · cuDNN · 「自己算 PoolingBackward」的强定义
//
// 任务：T-cudnn-v1-c2b-misc · SA-0144（cudnn 阶段批 C2b —— 散件族）
//
// ── 本文件负责的符号 ──────────────────────────────────────────────────────────
//
//   cudnnPoolingBackward   （池化反向 —— MAX 路由 / AVG 均匀 scatter）
//
//   observed=0（legacy 覆盖率爬坡）。分类：**real**（nd=2 准入面本地实算；
//   余量全转发）。族邻 cudnnPoolingForward 已 T（SA-0102，pooling_ops.cc）——
//   本文件是池化族的**反向面**。
//
// ── 与 PoolingForward 的内核复用判别（第 21 次预警之二；值级判别结论）────────
//
//   **新内核，不复用**：fwd 是「每输出位归约（max/mean）写 y」；bwd 是
//   「每输出位把 dy **路由/scatter** 回输入位（MAX → 首个 argmax；AVG →
//   均匀分摊）+ 重叠累加（原子）」。计算方向、写模式（scatter/atomic vs
//   直写）、消费量（bwd 读 x 找 argmax，**不读 y** —— pb_y_consumed 探针）
//   全不同 → pooling_nd_kernel.cu 无可用件（只读参照，零修改）。
//
// ── workspace 角色判别（任务书红线 A 第 2 项）────────────────────────────────
//
//   **本符号无 workspace 参数**（官方头 cudnn_ops_v9.h 钉死 —— 任务书猜测
//   的 workspaceDesc/bDesc **不存在**）；fwd 也不写 indices/argmax 缓存
//   （PoolingForward 准入面 ws=0 同款）→ bwd 从 x **重算** argmax（x==y 比较
//   假设被 pb_y_consumed 否决：垃圾 y 与正确 y 的 dx 逐位一致）。
//
// ── 设计：准入 → 清零 + 原子内核（两段全写）；其余一律转发 ───────────────────
//
//   失败窗口语义：memset 成功 + 内核入队失败 → dx 被我们清零过 → 转发后
//   官方全量覆写（sentinels 探针：预填 777 → 0 残留）→ 安全；memset 失败 →
//   dx 未被碰 → 转发安全。
//
// ── 语义 grounding（官方公开头 cudnn_ops_v9.h + SA-0144 探针实测）──────────
//
//   探针全表见 docs/reports/surface/SA-0144.md：
//   * MAX(0)/MAX_DETERMINISTIC(3)：dy → 窗口内 x 的**首个 argmax**（行优先；
//     平局 → 第一个 —— pb_ties：x=[5,5,1,1] dy=3 → dx=[3,0,0,0]）；两 mode
//     值级同语义（pb_basic mode0/mode3 同参照 mismatch=0）；
//   * NaN（pb_nan）：NOT_PROPAGATE 跳过 NaN（梯度给非 NaN 最大值）；
//     PROPAGATE **首个 NaN 获胜**（dx=[0,0,0,1]）；
//   * AVG_COUNT_INCLUDE_PADDING(1)：dx[在界位] += dy/Π(window)；
//     AVG_COUNT_EXCLUDE_PADDING(2)：+= dy/count(在界位)；全 padding 窗 →
//     不 scatter（pb_basic 全 mode + pb_dump 逐元素核对 mismatch=0）；
//   * 重叠窗累加（+= 语义；原子实现 → 重叠处浮点次序不定 —— 官方同类
//     非确定面的同款性质，申报在案）；
//   * 接受域：nd=2（1D 官方 3000 —— pb_accept；3D 官方 rc=0 但 MAX 平局
//     未钉死 —— pb_3d mode0 mismatch=7 → v1 转发）；dtype FLOAT（四 dtype
//     官方值级全对 —— pb_dtype_vals；v1 只 fp32）；rank=4；α_o/β_o=1/0
//     （blend 已钉死 —— pb_blend 2*ref+0.5*old mismatch=0）；dx 不与 x/dy
//     别名（原子竞态）；
//   * 失败模式（err 矩阵）：**全部 NULL（handle/poolingDesc/alpha/yDesc/y/
//     dyDesc/dy/xDesc/x/beta/dxDesc/dx）官方 2000 不崩溃**（与 PoolingForward
//     同款安全面 —— 可以进测试：产物 vs 官方 rc 相等）。
//
// ── 注释与签名的写法（gen_forwarders.py 的坑，别改；同 cudnn_c2b_lrn.cc）───
// ⚠️ 词边界：cudnnPoolingBackward 与 cudnnPoolingForward 是两个符号 ——
// grep 核对时用词边界（SA-0090 坑 #4）。

#include <cudnn.h>

#include "libcudart/cudnn/cudnn_c2b_common.h"

// 执行一次池化反向（nd=2 准入 → 清零+原子内核；其余转发放行）。
extern "C" cudnnStatus_t cudnnPoolingBackward(cudnnHandle_t handle, const cudnnPoolingDescriptor_t poolingDesc, const void *alpha, const cudnnTensorDescriptor_t yDesc, const void *y, const cudnnTensorDescriptor_t dyDesc, const void *dy, const cudnnTensorDescriptor_t xDesc, const void *x, const void *beta, const cudnnTensorDescriptor_t dxDesc, void *dx) {
  opencuda::cudnn::c2b::PoolBwdJobs jobs;
  if (opencuda::cudnn::c2b::TryBuildLocalPoolBwd(
          opencuda::cudnn::c2b::kSymPoolBwd, handle, poolingDesc, alpha,
          yDesc, y, dyDesc, dy, xDesc, x, beta, dxDesc, dx, &jobs)) {
    const opencuda::cudnn::StreamChoice choice =
        opencuda::cudnn::b1::ResolveStreamChoice(handle);
    if (opencuda::cudnn::c2b::RunLocalPoolBwd(opencuda::cudnn::c2b::kSymPoolBwd,
                                              choice, &jobs)) {
      return CUDNN_STATUS_SUCCESS;
    }
  }
  // 转发放行（参数与返回值原样透传，§5.3「不要伪造成功」）。
  opencuda::cudnn::c2b::C2BNoteForwarded(opencuda::cudnn::c2b::kSymPoolBwd);
  return OPENCUDA_FORWARD_LIBRARY(
      "cudnn", cudnnPoolingBackward, handle, poolingDesc, alpha, yDesc, y,
      dyDesc, dy, xDesc, x, beta, dxDesc, dx);
}
