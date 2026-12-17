// OpenCuda · cuDNN · RNN 家族（persistent RNN 引擎面）的准入（admission）计数与观测钩子
//（SA-0150 · T-cudnn-v1-xl-rnn · 纯观测）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0150 给 cudnn RNN 家族 4 个本体符号定分类（PM fact-base 实核
//   full_surface W 行 L1384/L1539/L1540/L1541）：
//     * cudnnBuildRNNDynamic      = **EP → 维持 W typed 弱桩**（C2b 裁决 #3 判例）：
//       文档驱动面（PERSIST_DYNAMIC algo desc）在本基线不可达（Set→3000）；
//       职能 = NVRTC 引擎编译；产物（编译态 persistent 核）引擎内部、无公开锚；
//       STANDARD desc 上 Build rc=0 但 Forward 输出零变化（纯转发壳=零功能增益，
//       SA-0102 §15.5 d_d）；官方日志（LOGLEVEL_DBG=3）自曝内部名
//       cudnnGraphLibraryConfigInit 等（无公开锚铁证）。
//     * cudnnRNNForward / cudnnRNNBackwardData_v8 / cudnnRNNBackwardWeights_v8
//       = **hybrid 可行，本批未落地（上下文预算 → follow-up）**：官方引擎在本基线
//       可驱动成功（INFERENCE/TRAIN rc=0；BackwardData rc=0；BackwardWeights
//       ADD 模式 rc=0、SET 模式 3000）；desc 经官方 getter 全字段可读（14 字段 +
//       RNNDataDescriptor 全字段）；权重布局经 GetRNNWeightParams 解码
//       （9 tile/伪层结构，见 docs/reports/surface/SA-0150.md §权重布局）；
//       但本地实算需**新专用时序核**（第 27 次预警：既有 T 算子无法框架级组合
//       persistent 引擎的时序递推）+ 投影 LSTM 公式经验推导 —— 工作量大，
//       本批如实申报「分类钉死 + 解码蓝图就绪 + 实现 follow-up」（任务书 §〇
//       「上下文吃紧时如实申报已完成面 + 剩余面」）。
//   本批**没有任何强定义**（生成器弱桩继续转发官方）→ 没有准入路径 →
//   所有计数**恒 0**。钩子保留的意义（沿 SA-0149 FusedOps / SA-0146 GridGenerator 判例）：
//     * 对外钩子面不缩（工具引用不破）；
//     * 单测可断言「W 桩符号不经过准入计数」这一不变量
//       （test_cudnn_rnn.cc · CudnnRnnHooksZero）；
//     * append-only 契约为 follow-up 批次保留结构（若 PM 裁决落地某符号的本地路径，
//       Note* 入口与计数数组直接可用，不移位任何已发布数值）。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响**转发行为与返回值；
//   * 本批 4 符号均无准入路径（EP 维持 W / hybrid 未落地）→ 计数恒 0
//     （Note* 入口本批**永不调用** —— 保留作文档）。
//
// ── 枚举的稳定性（对外契约，只追加不改动）──────────────────────────────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 *RejectReasonCount 之前；
//   * 外部工具用 opencuda_cudnn_rnn_<sym>_admit_reject_count(int) 按数值取计数，
//     用 opencuda_cudnn_rnn_admit_reject_summary(int sym) 拿「名字=数值」摘要。

#ifndef OPENCUDA_LIBCUDART_CUDNN_CUDNN_RNN_STATS_H_
#define OPENCUDA_LIBCUDART_CUDNN_CUDNN_RNN_STATS_H_

namespace opencuda {
namespace cudnn {
namespace rnn {

// ── 准入拒绝原因（跨符号共享；语义逐符号见各实现/报告）──────────────────────────
//
//   ⚠️ SA-0150 探针实证（失败模式逐函数，err 矩阵一进程一 case）：
//   * 4 符号的 NULL handle / NULL desc / NULL workspace(sz>0) / 非法枚举
//     → 官方一律 **2000** BAD_PARAM（验证门先于解引用，不崩溃 —— 与 FusedOps
//     的段错误面不同，本族失败面全优雅）；
//   * BuildRNNDynamic miniBatch ≤ 0 → 2000；PERSIST_DYNAMIC algo desc → Set 即 3000。
//   → 本批 4 符号均无准入路径（EP / hybrid 未落地），以下原因**全部不触发**
//   （kRejectEpExit 保留作文档）。
enum RejectReason {
  kRejectEpExit = 0,  // **EP 出口**（cudnnBuildRNNDynamic —— ⚠️ 不再被任何代码
                      // 路径触发：EP = 维持 W 弱桩（C2b 裁决 #3 判例），W 桩不经
                      // 过准入计数。本条目按 append-only 契约保留作文档。
                      // 证据链：本文件头 + SA-0150.md §EP）
  // follow-up 若落地 fwd/bwd 本地路径，新拒绝原因（dtype/形态/dropout/模式准入
  // 判据）加在这里（kRejectReasonCount 之前）—— 只追加不移位。

  kRejectReasonCount
};

// ── 符号 id（钩子按符号取计数）────────────────────────────────────────────────
// ⚠️ append-only：四符号均无代码路径触发（EP 维持 W / hybrid 未落地）；保留不移位。
enum SymbolId {
  kSymBuildDyn = 0,  // cudnnBuildRNNDynamic        —— EP → W（保留不触发）
  kSymFwd,           // cudnnRNNForward             —— hybrid 可行未落地 → W（保留不触发）
  kSymBwdData,       // cudnnRNNBackwardData_v8     —— hybrid 可行未落地 → W（保留不触发）
  kSymBwdWeights,    // cudnnRNNBackwardWeights_v8  —— hybrid 可行未落地 → W（保留不触发）
  kSymCount
};

// 符号名 / 拒绝原因名（钩子摘要用；只读静态表）。
const char* RnnSymbolName(int sym);
const char* RnnRejectReasonName(int reason);

// ── 计数入口（实现文件调用；纯观测，零行为影响）───────────────────────────────
// ⚠️ 本批（四符号均无强定义）**永不调用** —— 保留作 append-only 契约结构
// （未来批次复活本地路径时直接可用）。对应钩子恒 0。
void RnnNoteLocal(int sym);     // 准入通过 + 启动成功 + 完成（= RecordCall false）
void RnnNoteForwarded(int sym); // 转发放行（准入拒绝或启动失败）
void RnnNoteFail(int sym);      // 本地启动/执行失败（随后仍转发；归因用）
void RnnNoteReject(int sym, int reason);  // 准入拒绝（reason 越界则丢弃）

}  // namespace rnn
}  // namespace cudnn
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUDNN_CUDNN_RNN_STATS_H_
