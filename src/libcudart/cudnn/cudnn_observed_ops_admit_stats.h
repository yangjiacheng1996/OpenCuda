// OpenCuda · cuDNN · 观测面算子批的准入（admission）拒绝 per-reason 计数（纯观测）
//
// 任务：T-cudnn-observed-ops · SA-0102（cudnn 观测面算子批 W→T 爬坡第一批）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0102 给观测符号加强定义（⚠️ 2026-12-08 PM 决策回退后 = **3 个**真实现）：
//     * cudnnBatchNormalizationForwardInference —— 准入到自研 elementwise 内核；
//     * cudnnPoolingForward                     —— 准入到自研 Nd pooling 内核；
//     * cudnnGetVersion                         —— 本地实现（值 = 官方副本的
//       实测值，grounding 见交付说明；解析不到时回退基线常量 92400）。
//   描述符三件套（cudnnCreate/DestroyPoolingDescriptor / cudnnSetPoolingNdDescriptor）
//   按 doctrine d_d「壳不爬」**维持 W（生成器弱桩）**，不做纯转发强壳
//   （状态住在官方不透明对象，SA-0090/SA-0104 论证；处置记录见交付报告 §9 增补节）。
//   本文件**没有**三件套专属的枚举条目（它们无准入面 —— 纯转发/弱桩，无拒绝判据）。
//   与 SA-0092（cublasLt）/ SA-0095/0097（cublas）同款动机：「自研计算为什么
//   没被走到」只能推断为准入转发、无法定位是哪条判据拒的 → 每条判据一个计数器。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响**准入判定、转发行为与返回值；
//   * 每条判据一个计数器：**拒绝即对应计数 +1，放行不计**（准入通过单独计入
//     local 作分母；启动器报「无上下文」单独计入 launch_no_context ——
//     它不是准入拒绝，但同为「没走本地路径」的静默分支，列进来归因才完整）。
//
// ── 枚举的稳定性（对外契约，与 cublas_gemm_ex_admit_stats.h 同款）───────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 *RejectReasonCount 之前；
//   * 外部工具用 opencuda_cudnn_*_admit_reject_count(int) 按数值取计数，
//     用 opencuda_cudnn_*_admit_reject_summary() 拿「名字=数值」的一行摘要。
//
// ── 枚举顺序 = 实现文件里准入检查的先后顺序（首个拒绝即计数）───────────────────
//
// ── 准入面的证据锚点（SA-0102 官方行为探针，~/sa0102/probe/）────────────────────
//
//   BN 推理（cudnn 9.24.0 实测）：
//     * alpha/beta 是 **const float***（double 缓冲的低 32 位被读成 0 → 输出
//       全零，实证）；完整语义 y = alpha*(norm+bias) + beta*y_old（blend_v2
//       参考差 5.1e-6 实证）→ 准入只放 alpha==1.0f && beta==0.0f（观测形状
//       PyTorch 就是这么发的；非 1/0 → 转发，SA-0097 同款纪律）；
//     * 公式 y = scale*(x-mean)/sqrt(var+eps) + bias：vs 主机 double 参考
//       ≤ 2.6e-6（fp32 舍入量级）；SPATIAL_PERSISTENT(2) 与 SPATIAL 同值
//       （但有「值域限制」的官方注记且非观测面 → 转发）；
//     * **只支持 FLOAT**：全 HALF 描述符 → 2000；half-x + float-stats → 2000
//       （官方 legacy API 自己拒绝 → 我们转发，行为一致）；
//     * 错误路径：NULL handle / xDesc / statsDesc → **段错误**（严禁进测试，
//       §9.2.1 第 3 条；我们转发 → 官方段错误，行为一致）；
//       NULL x / y / alpha → 2000（不崩溃，可进测试）。
//   pooling（cudnn 9.24.0 实测）：
//     * y = alpha*pool(x) + beta*y_old，alpha/beta 是 **const float***
//       （blend 参考差 3.8e-6 实证）→ 准入只放 alpha==1/beta==0；
//     * MAX(0)/MAX_DETERMINISTIC(3) 数值相同（逐值一致实证）；padding 不参与；
//     * AVG_INC = Σ(在界内)/Π(window)、AVG_EXC = Σ(在界内)/count(在界内)
//       （vs 主机参考 ≤ 9e-8）；
//     * NaN：NOT_PROPAGATE 忽略 / PROPAGATE 传播（实证）；
//     * 3D Nd 可行（与参考逐位一致）；nd > 5 转发（内核定长展开上限，
//       任务书 §二 允许的「维度取舍 + 报告写明限制」）；
//     * 错误路径：NULL handle / poolingDesc / x → 2000（不崩溃，可进测试）。

#ifndef OPENCUDA_LIBCUDART_CUDNN_CUDNN_OBSERVED_OPS_ADMIT_STATS_H_
#define OPENCUDA_LIBCUDART_CUDNN_CUDNN_OBSERVED_OPS_ADMIT_STATS_H_

namespace opencuda {
namespace cudnn {

// ── cudnnBatchNormalizationForwardInference 的准入拒绝原因 ─────────────────────

constexpr int kBNInferRejectNone = -1;

enum BnInferRejectReason {
  // ── 空指针类（交给官方：NULL handle/xDesc/statsDesc 官方段错误 —— 我们转发
  //    后行为一致；NULL x/y/alpha 官方回 2000。两类都必须转发，官方自己面对）──
  kBNInferRejectNullHandle = 0,  // handle == nullptr
  kBNInferRejectNullPointer,     // 描述符 / 数据指针 / alpha / beta 任一为 nullptr

  // ── mode / alpha·beta（本地路径只支持这一档）────────────────────────────────
  kBNInferRejectMode,            // mode ∉ {SPATIAL(1), PER_ACTIVATION(0)}
                                 //   （SPATIAL_PERSISTENT(2) 值同 SPATIAL 但官方
                                 //     注记「值域限制」且非观测面 → 转发）
  kBNInferRejectAlphaBeta,       // alpha != 1.0f 或 beta != 0.0f（float* 确认后解引用）

  // ── 描述符读取（状态住在官方不透明对象 → 只能问官方 getter；读不到不猜）──────
  kBNInferRejectDescGetter,      // 官方 cudnnGetTensorNdDescriptor 返回错误

  // ── dtype / 形状（本地内核只支持这一档）──────────────────────────────────────
  kBNInferRejectDataType,        // x/y/stats 非全 FLOAT（官方 legacy API 拒绝 HALF）
  kBNInferRejectShape,           // nbDims != 4 / 非连续 NCHW / yDesc != xDesc /
                                 //   stats 形状不符 / 维度 <= 0
  kBNInferRejectEpsilon,         // epsilon < 0（官方下界 CUDNN_BN_MIN_EPSILON = 0）

  // ── 尺寸上限（内核参数是 int32/long long 中转；grid_x 是 unsigned int）───────
  kBNInferRejectDimTooLarge,     // 总元素数 > INT32_MAX 或单维超界

  // ── 准入**通过之后**的静默转发分支（不是准入拒绝，列进来归因才完整）──────────
  kBNInferRejectLaunchNoContext,  // 启动器报「无当前上下文」→ 转发

  // 哨兵 = 原因总数（新原因加在这一行**之前**，数值只追加不改动）。
  kBNInferRejectReasonCount,
};

inline const char* BnInferRejectReasonName(int reason) {
  static const char* const kNames[] = {
      "null_handle",
      "null_pointer",
      "mode",
      "alpha_beta",
      "desc_getter",
      "data_type",
      "shape",
      "epsilon",
      "dim_too_large",
      "launch_no_context",
  };
  if (reason < 0 || reason >= kBNInferRejectReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

// ── cudnnPoolingForward 的准入拒绝原因 ─────────────────────────────────────────

constexpr int kPoolFwdRejectNone = -1;

enum PoolingFwdRejectReason {
  // ── 空指针类（官方对 NULL handle/poolingDesc/x 回 2000 不崩溃 —— 实测；
  //    我们转发，行为一致）──────────────────────────────────────────────────────
  kPoolFwdRejectNullHandle = 0,  // handle == nullptr
  kPoolFwdRejectNullPointer,     // poolingDesc / xDesc / yDesc / x / y / alpha / beta

  // ── alpha/beta（本地路径只支持 alpha==1 && beta==0；float* 确认后解引用）──────
  kPoolFwdRejectAlphaBeta,

  // ── 描述符读取（官方 getter；读不到不猜）──────────────────────────────────────
  kPoolFwdRejectDescGetter,      // cudnnGetPoolingNdDescriptor / GetTensorNdDescriptor 错误

  // ── mode / nan_opt（本地路径只支持这一档）─────────────────────────────────────
  kPoolFwdRejectMode,            // mode ∉ {MAX(0), AVG_INC(1), AVG_EXC(2), MAX_DET(3)}
  kPoolFwdRejectNanOpt,          // maxpoolingNanOpt ∉ {NOT_PROPAGATE(0), PROPAGATE(1)}

  // ── dtype / 形状（本地内核只支持 fp32 + 连续布局 + nd ≤ 5）────────────────────
  kPoolFwdRejectDataType,        // x/y 非 FLOAT（pooling 观测 dtype = float32）
  kPoolFwdRejectShape,           // nd 越界 / nbDims 不符 / 非连续 / yDesc 与计算不符 /
                                 //   window<=0 / stride<=0 / pad<0 / 输出维 <= 0

  // ── 尺寸上限 ──────────────────────────────────────────────────────────────────
  kPoolFwdRejectDimTooLarge,     // 输出总元素数 > INT32_MAX

  // ── 准入通过之后的静默转发分支 ─────────────────────────────────────────────────
  kPoolFwdRejectLaunchNoContext,  // 启动器报「无当前上下文」→ 转发

  kPoolFwdRejectReasonCount,
};

inline const char* PoolingFwdRejectReasonName(int reason) {
  static const char* const kNames[] = {
      "null_handle",
      "null_pointer",
      "alpha_beta",
      "desc_getter",
      "mode",
      "nan_opt",
      "data_type",
      "shape",
      "dim_too_large",
      "launch_no_context",
  };
  if (reason < 0 || reason >= kPoolFwdRejectReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

}  // namespace cudnn
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUDNN_CUDNN_OBSERVED_OPS_ADMIT_STATS_H_