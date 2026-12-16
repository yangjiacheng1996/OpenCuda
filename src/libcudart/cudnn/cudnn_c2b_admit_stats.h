// OpenCuda · cuDNN · 批 C2b 散件族的准入（admission）拒绝 per-reason 计数
//（纯观测；SA-0144 · T-cudnn-v1-c2b-misc）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0144 给 7 个 legacy cudnn 符号加强定义（W→T）：LRN×2 / DivNorm×2 /
//   Dropout×2 / PoolingBackward。「自研计算为什么没被走到」只能推断为准入
//   转发、无法定位是哪条判据拒的 → **每条判据一个计数器**（与 C2a/B1/C1/D1
//   同款动机）。
//
//   ⚠️ **PM 裁决 2026-12-16（follow-up #3）**：EP×2（cudnnDropoutForward /
//   cudnnDivisiveNormalizationBackward）**回退为 W 弱桩**（SA-0136 bdmm 先例
//   + d_d「EP = 注记 + 不计进展」+「壳不爬」+ T 轨迹诚实性 —— 五条依据全文
//   见 docs/reports/surface/SA-0144.md §6）。因此：
//   * kSymDropFwd / kSymDivnBwd / kRejectEpExit **按 append-only 契约保留**
//     （删枚举会移位后续符号的计数值）—— 但三者**不再被任何代码路径触发**
//     （W 桩不经过准入计数），保留作文档；
//   * opencuda_cudnn_c2b_drop_fwd_* / divn_bwd_* 钩子**保留但恒 0**（同上 ——
//     对外钩子面不缩，工具引用不破）；
//   * 这两个符号的「为什么转发」证据链在报告 §1.3/§1.5（EP 注记）+
//     DoD#5 台账（full_surface.csv notes，PM 侧重生成时落）。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响**准入判定、转发行为与返回值；
//   * 每条判据一个计数器：**拒绝即对应计数 +1，放行不计**（准入通过单独计入
//     local 作分母；执行失败单独计入 fail）。
//
// ── 枚举的稳定性（对外契约，只追加不改动）──────────────────────────────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 *RejectReasonCount 之前；
//   * 外部工具用 opencuda_cudnn_c2b_<sym>_admit_reject_count(int) 按数值取计数，
//     用 opencuda_cudnn_c2b_admit_reject_summary(int sym) 拿「名字=数值」摘要。
//
// ── 枚举顺序 = 实现文件里准入检查的先后顺序（首个拒绝即计数）───────────────────

#ifndef OPENCUDA_LIBCUDART_CUDNN_CUDNN_C2B_ADMIT_STATS_H_
#define OPENCUDA_LIBCUDART_CUDNN_CUDNN_C2B_ADMIT_STATS_H_

namespace opencuda {
namespace cudnn {
namespace c2b {

// ── 准入拒绝原因（跨符号共享；语义逐符号见各实现文件）──────────────────────────
enum RejectReason {
  //    ⚠️ SA-0144 探针实证（同族不同命判例再+1）：
  //    LRN fwd 的 NULL handle/normDesc/alpha/beta/xDesc 官方**段错误**，
  //    x/y/yDesc 官方 2000；LRN bwd 的 NULL handle/normDesc/beta/xDesc/
  //    dyDesc/dxDesc **段错误**，alpha/y/yDesc 官方 rc=0（出参语义未验证 →
  //    转发），x/dy/dx 官方 2000；DivNorm fwd/bwd 的 NULL handle/normDesc/
  //    xDesc（bwd 加 dXdMeansDesc）**段错误**，alpha/beta 官方 2000（与 LRN
  //    不同命！），x/y/temp/temp2/dy/dx 官方 2000；PoolingBackward 全部
  //    NULL 官方 2000（不崩溃）；Dropout 的 desc/dy/dx/reserve NULL 官方
  //    2000、handle NULL 官方 2000，dydesc/dxdesc/xdesc NULL **段错误**。
  //    → 所有段错误路径**严禁进测试**（§9.2.1 第 3 条）；我们的准入面要求
  //    全指针非空 → 段错误路径天然走转发（忠实）。
  kRejectNullHandle = 0,  // handle == nullptr
  kRejectNullPointer,     // 描述符 / 数据指针任一为 nullptr（EP 符号除外 ——
                          //   它们不进准入，直接 kRejectEpExit）

  // ── 描述符读取（desc 状态住在官方不透明对象 → 经官方 getter 读；读不到不猜）──
  kRejectDescGetter,      // 官方 getter 解析不到 / 返回错误 / desc 不可读
                          //   （LRN desc / Dropout desc / pooling desc /
                          //    tensor desc / reserve 期望尺寸查询）

  // ── 准入面（本地路径只支持已探针钉死的组合）────────────────────────────────
  //    ⚠️ 顺序纪律（C2a 路由测试判例）：**结构判据先于标量判据**。
  kRejectMode,            // lrnMode/divNormMode ≠ CROSS_CHANNEL/PRECOMPUTED(0)
                          //   （mode_vals 探针：越枚举值官方 rc=0 且与 mode 0
                          //   逐位一致 —— 官方忽略之；我们只准入枚举值 0，
                          //   其余转发 = 行为不变）；pooling mode ∉ {0,1,2,3}
                          //   或 nan_opt ∉ {0,1}。
  kRejectMeans,           // DivNorm：means ≠ NULL。官方本平台 means 路径**行为
                          //   不稳**（divn_means_sentinel / divn_fwd2 探针：
                          //   host 指针 → no-op 全零；device 常量 → 按公式算；
                          //   device 图案值 → **设备端非法访问毒化上下文**）→
                          //   只准入 means=NULL（公式钉死：divn_sweep 全 lrnN
                          //   mismatch=0），其余转发（官方行为原样）。
  kRejectDataType,        // dtype ≠ FLOAT（LRN：BF16 官方 3000，DOUBLE/HALF
                          //   官方值级对但 v1 只 fp32 内核；DivNorm 同；
                          //   PoolingBackward：四 dtype 官方值级全对但 v1 只
                          //   fp32；Dropout：BF16 官方 3000，DOUBLE/HALF 值级
                          //   对但 v1 只 fp32）。
  kRejectRank,            // rank 越接受域：LRN 只 {3,4,5}（rank-2 官方 2000；
                          //   >5 未探针）；DivNorm 只 {4,5}（rank-2/3 官方
                          //   2000）；PoolingBackward 只 4（nd=2：1D 官方 3000，
                          //   3D 官方 rc=0 但 MAX 平局未钉死 —— pb_3d）；
                          //   Dropout 只 [2,5]（rank-1 官方 **abort**）。
  kRejectNonContiguous,   // 任一参与张量非连续（官方对非连续的行为未逐探针 →
                          //   我们内核按连续写 → 转发）。
  kRejectShape,           // 形状/尺寸判据：x/y 不同形 / dims ≤ 0 / total >
                          //   int32 / pooling y 形状 ≠ 输出公式 / 窗积 > 1024 /
                          //   dropout reserveSize < 期望 / p ∉ [0,1)。
  kRejectAlphaBeta,       // alpha/beta（host float*，FLOAT 张量）≠ 1.0f/0.0f
                          //   （blend 已钉死未实现：lrn_blend / lrn_bwd_blend /
                          //   pb_blend 探针 —— 非 1/0 转发）。
  kRejectInPlace,         // x==y（LRN/DivNorm fwd：官方支持原地 —— lrn_inplace
                          //   探针值级全对 —— 但我们单趟内核有读写竞态 →
                          //   转发）；bwd 的 dx 与 x/dy 别名同理。
  kRejectEpExit,          // **EP 出口**（⚠️ PM 裁决 2026-12-16 后**不再触发**
                          //   —— EP×2 回退 W 弱桩（SA-0136 bdmm 先例 + d_d
                          //   「EP = 注记 + 不计进展」+「壳不爬」+ T 轨迹诚实
                          //   性；五条依据全文见 SA-0144.md §6）。本条目按
                          //   append-only 契约保留作文档。原语义：DropoutForward
                          //   = 官方掩码由内部 RNG 生成（per-handle 确定性已
                          //   钉死 —— drop_det：同 seed 同掩码、state 不前进
                          //   —— 但净室无法复刻 RNG 序列 → 差分本质不可复现）；
                          //   DivisiveNormalizationBackward = dx 公式已钉死但
                          //   **dMeans 钉不死**（divn_dm_col 探针：dm 支撑集 =
                          //   {spike} 本身，非任何窗耦合梯度形态；5 个解析候选
                          //   全拒）。证据链：SA-0144.md §1.3/§1.5）
  kRejectLaunchNoContext,  // 当前无 CUDA 上下文
  kRejectLaunchFail,       // 启动/清零失败（随后仍转发；本族全单内核/两段全写
                           //   → 转发安全：官方全量覆写，sentinels 钉死）

  kRejectReasonCount
};

// ── 符号 id（钩子按符号取计数）────────────────────────────────────────────────
// ⚠️ append-only：kSymDivnBwd / kSymDropFwd **保留**（删除会移位后续符号的
// 计数值）。PM 裁决 2026-12-16 后二者无代码路径触发（EP×2 回退 W —— W 桩
// 不经过准入计数），对应钩子保留但恒 0（对外钩子面不缩，工具引用不破）。
enum SymbolId {
  kSymLrnFwd = 0,
  kSymLrnBwd,
  kSymDivnFwd,
  kSymDivnBwd,   // EP → W（保留不触发）
  kSymDropFwd,   // EP → W（保留不触发）
  kSymDropBwd,
  kSymPoolBwd,
  kSymCount
};

// 符号名 / 拒绝原因名（钩子摘要用；只读静态表）。
const char* C2BSymbolName(int sym);
const char* C2BRejectReasonName(int reason);

// ── 计数入口（实现文件调用；纯观测，零行为影响）───────────────────────────────
void C2BNoteLocal(int sym);     // 准入通过 + 启动成功 + 完成（= RecordCall false）
void C2BNoteForwarded(int sym); // 转发放行（准入拒绝或启动失败）
void C2BNoteFail(int sym);      // 本地启动/执行失败（随后仍转发；归因用）
void C2BNoteReject(int sym, int reason);  // 准入拒绝（reason 越界则丢弃）

}  // namespace c2b
}  // namespace cudnn
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUDNN_CUDNN_C2B_ADMIT_STATS_H_
