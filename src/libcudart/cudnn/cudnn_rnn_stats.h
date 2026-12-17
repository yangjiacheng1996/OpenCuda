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
//   * SA-0150：4 符号均无准入路径（EP 维持 W / hybrid 未落地）→ 计数恒 0；
//   * SA-0151 更新：cudnnRNNForward 落地本地路径（hybrid W→T）→ kSymFwd 的
//     计数开始流动（local/forwarded/fail/reject）；其余 3 符号维持恒 0
//     （BuildDyn = EP 维持 W；BwdData/BwdWeights = follow-up SA-0152）。
//   * SA-0152 更新：cudnnRNNBackwardData_v8 / cudnnRNNBackwardWeights_v8 落地
//     本地路径（hybrid W→T；准入面见 cudnn_rnn_bwd_common.h）→ kSymBwdData /
//     kSymBwdWeights 计数开始流动；仅 cudnnBuildRNNDynamic 维持恒 0（EP）。
//     新增拒绝原因 kRejectReserveCap=13 / kRejectReserveInvalid=14（只追加）。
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
  // ── SA-0151 追加（cudnnRNNForward 本地路径准入判据；只追加不移位）──────────
  // 判据顺序 = TryBuildLocalRnnForward 的检查顺序（首个拒绝即计数）。
  kRejectNullHandle,      // handle / rnnDesc / xDesc / yDesc / hDesc / cDesc 为 NULL
  kRejectNullPointer,     // x / y / weightSpace(sz>0) / workSpace(sz>0) /
                          // devSeqLengths / reserve(rs>0) 为 NULL
  kRejectDescGetter,      // 官方 getter 读取失败（读不到不猜 → 转发）
  kRejectForm,            // 形态不支持：algo≠STANDARD / cell≠LSTM / bias≠DOUBLE /
                          // dir≠UNI / inmode≠LINEAR / mathType≠DEFAULT / proj≤0 /
                          // layers≠1（v1）/ aux 无 ENABLED 位 / mode 非法 / 超 caps
  kRejectDataType,        // x/y/h/c dtype ≠ FLOAT
  kRejectLayout,          // x/y layout ≠ SEQ_MAJOR_UNPACKED / h/c desc 非
                          // 4d 连续 [1,N,proj|hid,1]
  kRejectShape,           // 形状不一致（vectorSize/dims 与 desc 字段互斥）
  kRejectDropout,         // dropoutDesc ≠ NULL 且 rate ≠ 0（>0 转发 ——
                          // DropoutForward 判例 + SA-0151 钉死 rate>0 消费 RNG）
  kRejectSeqLens,         // seqLen 越界 [0,T] / 与 desc seqLengthArray 不一致 /
                          // D2H 失败归 kRejectLaunchNoContext
  kRejectWorkspace,       // ws / workSpace / reserve < 官方查询值（按调用方
                          // desc+mode 查询 —— 引擎按 mode/dropout 校验 ws）
  kRejectWeightLayout,    // GetRNNWeightParams tile 布局与预期不符（dims/覆盖）
  kRejectLaunchNoContext, // 无 CUDA 上下文 / D2H 失败（图捕获等场景天然转发）
  // ── SA-0152 追加（BwdData/BwdWeights 本地路径 + fwd TRAIN reserve 容量；
  //    只追加不移位。检查时机：workspace(10) 之后、weight_layout(11) 之前 ——
  //    链断（magic 缺失）早暴露；weight decode getter 代价更高放后。）──────────
  kRejectReserveCap,      // 私有格式容量不足：fwd TRAIN reserve < 64+20·H·T·N；
                          // bwd dump（workSpace 区）容量不足。
  kRejectReserveInvalid,  // 私有 reserve/dump magic 缺失或维度/版本不匹配
                          // （链断：fwd 被转发 / BwdData 未经本地跑 —— 转发）

  kRejectReasonCount
};

// ── 符号 id（钩子按符号取计数）────────────────────────────────────────────────
// ⚠️ append-only：四符号均无代码路径触发（EP 维持 W / hybrid 未落地）；保留不移位。
enum SymbolId {
  kSymBuildDyn = 0,  // cudnnBuildRNNDynamic        —— EP → W（保留不触发）
  kSymFwd,           // cudnnRNNForward             —— SA-0151 落地本地路径（W→T）：
                     //   准入面见 cudnn_rnn_common.h 文件头；计数开始流动
  kSymBwdData,       // cudnnRNNBackwardData_v8     —— SA-0152 落地本地路径（W→T）：
                     //   准入面见 cudnn_rnn_bwd_common.h；计数开始流动
  kSymBwdWeights,    // cudnnRNNBackwardWeights_v8  —— SA-0152 落地本地路径（W→T）：
                     //   准入面见 cudnn_rnn_bwd_common.h（仅 ADD）；计数开始流动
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
