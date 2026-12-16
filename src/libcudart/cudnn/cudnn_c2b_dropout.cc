// OpenCuda · cuDNN · Dropout 反向强定义（前向 = EP → **W 弱桩**，PM 裁决回退）
//
// 任务：T-cudnn-v1-c2b-misc · SA-0144（cudnn 阶段批 C2b —— 散件族）
//
// ── 本文件负责的符号（1 个强定义 + 1 个 W 注记）───────────────────────────────
//
//   cudnnDropoutBackward  → **real**（本地实算）—— 任务书判据「bwd 给定
//     掩码确定 → 可准入」全部钉死：
//     * dx = dy·mask·(1/(1−p))（drop_bwd：p=0.5 → 256/256 逐位；
//       drop_bwd2：p=0.25/0.75 双容差 256/256）；
//     * mask 格式 H1（drop_fmt + fmt-recheck + **注入双向复核**）：
//       reserveSpace = 位掩码，1 bit/元素，64-bit 小端字，bit=1 → keep；
//       全 0xFF → 全 keep 256/256；全 0x00 → 全 0 256/256；
//       异配置复核（seed=7777 p=0.3 n=99）99/99；
//     * 确定性（drop_bwd：同 reserve 两次 bwd 字节级 1024/1024 same）；
//     * zero-reserve → dx 全 0（掩码消费证据）；
//     * p 经官方 getter cudnnGetDropoutDescriptor 读回（hybrid 正常面 ——
//       drop_bwd2 get_drop：p/seed/states 回读一致）。
//
//   cudnnDropoutForward   → **EP → 维持 W（弱桩，生成器自动）**。
//     **PM 裁决 2026-12-16（follow-up #3）**：EP×2 回退为弱桩，不保持强
//     定义恒转发 —— 依据（既定判例）：① SA-0136 先例（bdmm ×4 EP 维持 W，
//     BdmmStayWeak 显式断言）；② cudnn triage 先例（4 EP 符号在 W 桶）；
//     ③ d_d 判例（EP = 注记 + 不计进展 —— 强定义 = T = 虚增实现率）；
//     ④ 「壳不爬」判例（SA-0102：恒转发强定义是壳，T 只数真实现）；
//     ⑤ T 轨迹诚实性（用户可见的 T 轨迹不得含壳）。
//     EP 证据链保留（docs/reports/surface/SA-0144.md §1.5）：官方掩码 =
//     内部 RNG；per-handle 确定性已钉死（drop_det：同 seed 同掩码、state
//     不前进、跨 handle 一致）但净室无法复刻序列 → 官方 fwd 输出对差分
//     本质不可逐位复现。可观测性由 W 形态满足（转发层即覆盖率探针 ——
//     W 桩有调用计数）。
//
//   observed=0（legacy 覆盖率爬坡）。
//
// ── 语义 grounding（官方公开头 cudnn_ops_v9.h + SA-0144 探针实测）──────────
//
//   * scale = 1/(1−p)：**fwd 与 bwd 都缩放**（drop_scale：p=0.25 → 保留位
//     y = 1.33333 = 1/(1−p)；bwd 同 scale）—— 链式两次缩放是官方行为
//     （legacy cudnn dropout 的既定语义，探针实证，不评述）；
//   * p=0 → y=x 全保留；p=1 → 全零（drop_scale 边界）；
//   * BF16 官方 3000（fwd/bwd 同）；DOUBLE/HALF 官方值级全对（64/64）——
//     v1 只准入 FLOAT；
//   * rank：2/3/4/5 官方 rc=0（rank-2 值级 48/48）；**rank-1 官方 abort**
//     （drop_rank2 探针）→ 准入 [2,5]，其余转发（转发即忠实）；
//   * reserveSize：≥ 期望（+64 超配官方 rc=0；一半 → 2000）；我们内核只读
//     ceil(total/8) ≤ 期望字节 → 超配安全；期望值经官方 getter
//     cudnnDropoutGetReserveSpaceSize 查询（读不到 → 转发）；
//   * 失败模式（err 矩阵）：desc/dy/dx/reserve NULL 官方 2000；handle NULL
//     官方 2000；**dydesc/dxdesc/xdesc NULL 官方段错误** → 段错误路径严禁进
//     测试；准入面要求全指针非空 → 天然走转发；
//   * 全写语义（sentinels：dx 预填 777 → drop 位写 0，0 残留）→ 单内核
//     失败后转发安全。
//
// ── 注释与签名的写法（gen_forwarders.py 的坑，别改；同 cudnn_c2b_lrn.cc）───
// ⚠️ cudnnDropoutForward 的强定义已按 PM 裁决删除（2026-12-16）—— 本文件
// 不得再出现它的行首完整定义形态（否则 discover_implemented() 会跳过弱桩
// 生成，EP=W 回退失效）。

#include <cudnn.h>

#include "libcudart/cudnn/cudnn_c2b_common.h"

// Dropout 反向（准入 → 单内核全写；mask = reserveSpace H1 位掩码）。
extern "C" cudnnStatus_t cudnnDropoutBackward(cudnnHandle_t handle, const cudnnDropoutDescriptor_t dropoutDesc, const cudnnTensorDescriptor_t dydesc, const void *dy, const cudnnTensorDescriptor_t dxdesc, void *dx, void *reserveSpace, size_t reserveSpaceSizeInBytes) {
  opencuda::cudnn::c2b::DropBwdJobs jobs;
  if (opencuda::cudnn::c2b::TryBuildLocalDropBwd(
          opencuda::cudnn::c2b::kSymDropBwd, handle, dropoutDesc, dydesc, dy,
          dxdesc, dx, reserveSpace, reserveSpaceSizeInBytes, &jobs)) {
    const opencuda::cudnn::StreamChoice choice =
        opencuda::cudnn::b1::ResolveStreamChoice(handle);
    if (opencuda::cudnn::c2b::RunLocalDropBwd(opencuda::cudnn::c2b::kSymDropBwd,
                                              choice, &jobs)) {
      return CUDNN_STATUS_SUCCESS;
    }
  }
  // 转发放行（参数与返回值原样透传，§5.3「不要伪造成功」）。
  opencuda::cudnn::c2b::C2BNoteForwarded(opencuda::cudnn::c2b::kSymDropBwd);
  return OPENCUDA_FORWARD_LIBRARY(
      "cudnn", cudnnDropoutBackward, handle, dropoutDesc, dydesc, dy, dxdesc,
      dx, reserveSpace, reserveSpaceSizeInBytes);
}
