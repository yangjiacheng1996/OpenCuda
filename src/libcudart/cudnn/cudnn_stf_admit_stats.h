// OpenCuda · cuDNN · SpatialTf 空间变换族的准入（admission）拒绝 per-reason
// 计数（纯观测；SA-0146 · T-cudnn-v1-spatialtf）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0146 给 4 个 legacy cudnn SpatialTf 符号定分类（W→T 或出口维持 W）：
//   SamplerForward = **hybrid**（本地实算；张量 desc 经官方 getter 读 ——
//   正常面）；GridGenerator×2 = **EP → W**（stDesc 无 getter）；
//   SamplerBackward = **诚实出口 → W**（官方 stDesc 验证门不可验证）。「自研
//   计算为什么没被走到」只能推断为准入转发、无法定位是哪条判据拒的 →
//   **每条判据一个计数器**（与 C2a/C2b/B1 同款动机）。
//
// ── GridGenerator×2 = EP → W（PM 裁决沿用 C2b 裁决 #3 判例；证据链）──────────
//
//   * cudnnSpatialTfGridGeneratorForward / cudnnSpatialTfGridGeneratorBackward
//     的签名里**没有任何张量 desc** —— grid 的形状（[N,H,W,2] 的 H/W）、
//     dtype、rank 的**唯一来源**是 stDesc（cudnnSpatialTransformerDescriptor_t）；
//   * 官方公开头（cudnn_ops.h / cudnn_ops_v9.h，cuDNN 9.24）**没有** stDesc 的
//     getter（grep 全头文件实证：无 cudnnGetSpatialTransformer*）—— 不透明结构
//     不可解引用（§7.2 净室红线）→ 本地路径无法得知输出尺寸/dtype/rank；
//   * 探针实证（SA-0146 gg_shapes / gg_dtype / gg_rank / badset）：grid 写入量
//     = N·H·W·2 且 H/W 随 stDesc 空间维变化（5 组形状全对）；grid dtype =
//     stDesc.dataType（FLOAT/DOUBLE/HALF 三档值级全对）；调用时 rank ≠ 4 →
//     官方 3000（Set 接受 nbDims 1–8 但调用拒绝）—— stDesc 状态**全部**被官方
//     消费且**全部**不可读；
//   * → 钉不死 → **维持 W typed 弱桩**（生成器弱桩转发；W 桩有调用计数 =
//     覆盖率探针）。kSymGgFwd / kSymGgBwd / kRejectEpExit 按 append-only 契约
//     保留作文档（不再触发；对应钩子恒 0 —— 对外钩子面不缩，工具引用不破）。
//     裁决依据全文见 docs/reports/surface/SA-0146.md §EP。
//
// ── SamplerForward = hybrid（本地实算 + 官方 getter 读 desc = 正常面非 EP）────
//
// 本地路径**不需要读 stDesc**（探针钉死其 fwd 调用时死亡）：
//   * 输出形状 = yDesc/dyDesc 空间维（ydesc6x7_st4x5 探针：stDesc 空间维无关，
//     mismatch=0；fwd 无 stDesc 验证门）；
//   * grid/x/y dtype = 张量 desc dtype（stFLOAT_xDOUBLE / stDOUBLE_xFLOAT 两个
//     不匹配组合都按张量 dtype 走且值级全对 → stDesc.dataType 不被消费）；
//   * samplerType = 单枚举值（Set 只收 CUDNN_SAMPLER_BILINEAR=0，其余 2000 ——
//     setval 探针；成功 Set 的 desc 必为 BILINEAR）；
//   * stDesc rank 无关（st rank3 + 张量 rank4 → rc=0 值级全对；张量 rank ≠ 4 →
//     官方 3000）；
//   * 张量 desc 状态经官方 getter cudnnGetTensorNdDescriptor（ResolveAs →
//     改名副本）读 —— **hybrid 正常面**（任务书：desc getter 读取 = hybrid
//     正常面非 EP）。
//
// ── SamplerBackward = 诚实出口 → W（stDesc 验证门不可验证）────────────────────
//
//   官方 bwd 要求 **stDesc 空间维 == dyDesc 空间维**（否则 2000 —— probe3
//   c1–c6：st[4,5]+dy[3,6]→2000；st[3,6]+dy[3,6]→0；dx==dy 不能替代）。
//   stDesc 无 getter → 该门不可验证 → 本地路径无法保证「st≠dy 时官方 2000
//   透传」（会伪造成功 —— §5.3）→ **维持 W typed 弱桩**。计算语义已钉死
//   （sb/sb2/sb_numleg：dx 散射 + dgrid 解析梯度 + 官方 bwd = 官方 fwd 精确
//   伴随，bit-exact）并记录于 SA-0146.md §bwd-出口。kSymSfBwd 钩子恒 0。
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
//   * 外部工具用 opencuda_cudnn_stf_<sym>_admit_reject_count(int) 按数值取计数，
//     用 opencuda_cudnn_stf_admit_reject_summary(int sym) 拿「名字=数值」摘要。
//
// ── 枚举顺序 = 实现文件里准入检查的先后顺序（首个拒绝即计数）───────────────────

#ifndef OPENCUDA_LIBCUDART_CUDNN_CUDNN_STF_ADMIT_STATS_H_
#define OPENCUDA_LIBCUDART_CUDNN_CUDNN_STF_ADMIT_STATS_H_

namespace opencuda {
namespace cudnn {
namespace stf {

// ── 准入拒绝原因（跨符号共享；语义逐符号见各实现文件）──────────────────────────
enum RejectReason {
  //    ⚠️ SA-0146 探针实证（同族不同命判例再+1）：
  //    4 符号的 NULL handle 官方一律 **2000**（不崩溃）；NULL stDesc 官方
  //    **段错误**（4 符号全部 —— 严禁进测试，§9.2.1 第 3 条）；
  //    sf_fwd 的 alpha/beta/xDesc/yDesc NULL 官方**段错误**，x/grid/y NULL
  //    官方 2000，alpha 给设备指针官方**段错误**（→ 标量 host 侧读，纪律⑮）；
  //    sf_bwd 的 xDesc/dxDesc NULL 官方**段错误**，alpha/beta/alphaDgrid/
  //    betaDgrid/dyDesc/x/dx/dy/grid/dgrid NULL 官方 2000（与 sf_fwd 不同命！
  //    dyDesc NULL → 2000 而 sf_fwd 的 yDesc NULL → 段错误）；
  //    gg_fwd/gg_bwd 的 theta/grid/dgrid/dtheta NULL 官方 2000；
  //    stDesc 未 Set：gg 官方 3000，sf 官方 **0**（未定义行为区 —— 文档化）。
  //    → 我们的准入面要求全指针非空 → 段错误路径天然走转发（忠实）。
  kRejectNullHandle = 0,  // handle == nullptr（官方 2000 —— 可测面）
  kRejectNullPointer,     // 描述符 / 数据指针 / 标量指针任一为 nullptr
                          //   （EP 符号除外 —— 它们不进准入，直接 kRejectEpExit）

  // ── 描述符读取（desc 状态住在官方不透明对象 → 经官方 getter 读；读不到不猜）──
  kRejectDescGetter,      // 官方 getter 解析不到 / 返回错误 / desc 不可读
                          //   （cudnnGetTensorNdDescriptor 读 xDesc/yDesc/
                          //    dxDesc/dyDesc 快照）

  // ── 准入面（本地路径只支持已探针钉死的组合）────────────────────────────────
  //    ⚠️ 顺序纪律（C2a 路由测试判例）：**结构判据先于标量判据**。
  kRejectDataType,        // dtype ≠ FLOAT（v1 只 fp32 内核；DOUBLE/HALF 官方
                          //   值级全对 —— sf_dtype 探针 —— 但转发；x/y/dx/dy
                          //   四快照 dtype 必须全 FLOAT 且一致）
  kRejectRank,            // 任一参与张量 desc rank ≠ 4（官方调用时 rank ≠ 4 →
                          //   3000 —— rank3_all / rank5_all / x_rank3_st_rank4
                          //   探针；stDesc rank 无关不检）
  kRejectNonContiguous,   // 任一参与张量非连续（官方对非连续的行为未逐探针 →
                          //   我们内核按连续写 → 转发）
  kRejectShape,           // 形状/尺寸判据：dims ≤ 0 / total > int32 /
                          //   空间维 < 2（H=1/W=1/OH=1/OW=1 未探针 → 转发）/
                          //   bwd：dxDesc 形 ≠ xDesc 形 / dyDesc 的 N,C ≠
                          //   xDesc 的 N,C
  kRejectInPlace,         // fwd：x==y；bwd：dx==x / dx==dy / dgrid==dy /
                          //   dgrid==grid（dx/dgrid 自身 in/out 是官方契约
                          //   —— 不算别名；与其它张量别名 → 官方原地语义未
                          //   探针 → 保守转发）
  kRejectEpExit,          // **EP 出口**（GridGenerator×2 —— ⚠️ 不再被任何代码
                          //   路径触发：EP = 维持 W 弱桩（C2b 裁决 #3 判例），
                          //   W 桩不经过准入计数。本条目按 append-only 契约
                          //   保留作文档。证据链：本文件头 + SA-0146.md §EP）
  kRejectLaunchNoContext,  // 当前无 CUDA 上下文
  kRejectLaunchFail,       // 启动/清零失败（随后仍转发；本族官方全写 ——
                           //   sentinels 钉死 → 转发安全）

  kRejectReasonCount
};

// ── 符号 id（钩子按符号取计数）────────────────────────────────────────────────
// ⚠️ append-only：kSymGgFwd / kSymGgBwd / kSymSfBwd **保留**（删除会移位后续
// 符号的计数值）。三者无代码路径触发：
//   * kSymGgFwd / kSymGgBwd = EP → W 弱桩（stDesc 无 getter，grid 形状/dtype/
//     rank 唯一来源是 stDesc → 本地路径不可行）；
//   * kSymSfBwd = 诚实出口 → W 弱桩（官方 bwd 有 stDesc 验证门：stDesc 空间维
//     == dyDesc 空间维否则 2000 —— probe3 c1–c6；stDesc 无 getter → 门不可
//     验证 → 无法保证错误透传 → 维持 W。计算语义已钉死并记录于
//     SA-0146.md §bwd-出口）。
// 对应钩子保留但恒 0（对外钩子面不缩，工具引用不破）。
enum SymbolId {
  kSymGgFwd = 0,  // EP → W（保留不触发）
  kSymGgBwd,      // EP → W（保留不触发）
  kSymSfFwd,
  kSymSfBwd,  // 诚实出口 → W（保留不触发）
  kSymCount
};

// 符号名 / 拒绝原因名（钩子摘要用；只读静态表）。
const char* StfSymbolName(int sym);
const char* StfRejectReasonName(int reason);

// ── 计数入口（实现文件调用；纯观测，零行为影响）───────────────────────────────
void StfNoteLocal(int sym);     // 准入通过 + 启动成功 + 完成（= RecordCall false）
void StfNoteForwarded(int sym); // 转发放行（准入拒绝或启动失败）
void StfNoteFail(int sym);      // 本地启动/执行失败（随后仍转发；归因用）
void StfNoteReject(int sym, int reason);  // 准入拒绝（reason 越界则丢弃）

}  // namespace stf
}  // namespace cudnn
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUDNN_CUDNN_STF_ADMIT_STATS_H_
