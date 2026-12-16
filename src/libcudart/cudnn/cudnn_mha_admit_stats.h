// OpenCuda · cuDNN · legacy MHA（多头注意力）族的准入（admission）拒绝
// per-reason 计数（纯观测；SA-0147 · T-cudnn-v1-mha）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0147 给 3 个 legacy cuDNN MHA 符号定分类（W→T）：
//   cudnnMultiHeadAttnForward / cudnnMultiHeadAttnBackwardData /
//   cudnnMultiHeadAttnBackwardWeights = **hybrid**（准入面本地实算；
//   attnDesc/SeqDataDesc 经官方 getter 读 + 权重布局经官方
//   cudnnGetMultiHeadAttnWeights 查询 = 正常面非 EP；余量全转发）。
//   「自研计算为什么没被走到」只能推断为准入转发、无法定位是哪条判据拒的 →
//   **每条判据一个计数器**（与 C2a/C2b/B1/STF 同款动机）。
//
// ── 语义 grounding（SA-0147 探针全表见 docs/reports/surface/SA-0147.md）──────
//
//   本地路径消费的状态全部经官方公开 getter 读：
//     * cudnnGetAttnDescriptor（19 字段；dropout desc 回显钉死 —— dom 探针）；
//     * cudnnGetSeqDataDescriptor（dtype/dims/axes/seqLengthArray）；
//     * cudnnGetMultiHeadAttnWeights（8 wKind 的打包偏移 + dims/strides ——
//       官方文档明言「用本函数取每个权重张量的起始地址与形状」= 公开契约）。
//   读不到不猜 → 准入拒绝（kRejectDescGetter / kRejectWeightLayout）→ 转发。
//
// ── v1 准入域（保守；域外一律转发 —— 官方行为原样）──────────────────────────
//
//   dtype 全 FLOAT；computePrec=FLOAT；mathType=DEFAULT；dropout desc 全 NULL
//   （官方 RNG 不可复刻 —— C2b 判例）；beam=1；currIdx=-1（fwd）；恒等布局
//   axes={T,B,Bm,V}；nQ ≤ 256；Tk ≤ 4096；P/vDim/O/S ≤ 256；bwd 另要求
//   全窗 + 全长 + reserve magic 配对；work ≤ 2^26（性能护栏）。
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
//   * 外部工具用 opencuda_cudnn_mha_<sym>_admit_reject_count(int) 按数值取计数，
//     用 opencuda_cudnn_mha_admit_reject_summary(int sym) 拿「名字=数值」摘要。
//
// ── 枚举顺序 = 实现文件里准入检查的先后顺序（首个拒绝即计数）───────────────────

#ifndef OPENCUDA_LIBCUDART_CUDNN_CUDNN_MHA_ADMIT_STATS_H_
#define OPENCUDA_LIBCUDART_CUDNN_CUDNN_MHA_ADMIT_STATS_H_

namespace opencuda {
namespace cudnn {
namespace mha {

// ── 准入拒绝原因（跨符号共享；语义逐符号见各实现文件）──────────────────────────
enum RejectReason {
  //    ⚠️ SA-0147 探针实证（同族不同命判例）：
  //    官方 fwd/bwd 对 NULL 指针的行为未逐符号钉死（部分路径段错误风险）→
  //    准入面要求全指针非空 → 段错误路径天然走转发（忠实，§9.2.1 第 3 条）。
  //    官方 bwdData 推理 reserve（NULL/0）→ 2000（dom 探针）；无 fwd 直接
  //    bwdData → rc=0（官方不校验 reserve —— 读垃圾）。
  kRejectNullHandle = 0,  // handle == nullptr
  kRejectNullPointer,     // 描述符 / 数据指针 / 设备长度数组任一为 nullptr
                          //   （fwd 的 residual 可空 —— 不算）

  // ── 描述符读取（状态住在官方不透明对象 → 经官方 getter 读；读不到不猜）──
  kRejectDescGetter,      // 官方 getter 解析不到 / 返回错误 / desc 不可读
                          //   （cudnnGetAttnDescriptor / cudnnGetSeqDataDescriptor）

  // ── 准入面（本地路径只支持已探针钉死的组合）────────────────────────────────
  //    ⚠️ 顺序纪律（C2a 路由测试判例）：**结构判据先于标量判据**。
  kRejectDataType,        // 任一 dtype ≠ FLOAT（attnDesc.dataType 或 4 序列
                          //   desc dtype；v1 只 fp32 内核；DOUBLE/HALF 官方
                          //   值级全对 —— P2 sweep —— 但转发）
  kRejectComputeType,     // computePrec ≠ FLOAT 或 mathType ≠ DEFAULT
                          //   （TENSOR_OP* 转发 —— P2 sweep 值级对但路径不同）
  kRejectDropout,         // attnDropout/postDropout desc 非 NULL（官方 RNG
                          //   不可复刻 —— C2b 判例；dom 探针：非 NULL 时推理
                          //   fwd 官方 2000，训练态走 RNG → 一律转发）
  kRejectBeam,            // beam ≠ 1（beam>1 官方 2000 —— dom 探针；语义未钉死）
  kRejectCurrIdx,         // fwd currIdx ≠ -1（单步模式官方 2000 —— dom 探针）
  kRejectShape,           // dims ≤ 0 / 超 max / oDesc VECT 不匹配 / kProj ≠
                          //   qProj / P·vDim·O·S > 256 / Tk > 4096 / nQ > 256 /
                          //   total > int32
  kRejectLayout,          // 序列布局 axes ≠ 恒等 {T,B,Bm,V}（其余 5 种置换
                          //   未探针 → 转发）
  kRejectWindow,          // lo/hi 越界（lo < 0 / hi > nK / lo > hi）；bwd 另
                          //   要求全窗（lo=0 且 hi ≥ nK —— 反向窗口路径未对
                          //   官方探针）
  kRejectSeqLen,          // lenQO/lenKV ∉ [1, dim]；bwd 另要求全长（= dim）
  kRejectWeightLayout,    // GetMultiHeadAttnWeights 失败 / dims 约定不符
                          //   （期望 [nHeads, out, in]；bias [nHeads, out, 1] /
                          //   O-bias [1, out, 1]）
  kRejectWorkBudget,      // work > 2^26（性能护栏；dw 逐元素重算 —— 域外转发）
  kRejectReserve,         // bwd：reserve NULL/0 或 < 16B 头，或头 magic/指纹
                          //   不匹配（官方 fwd 写的 reserve 无法解析 → 转发，
                          //   官方面对自己的 reserve）
  kRejectLaunchNoContext,  // 当前无 CUDA 上下文
  kRejectLaunchFail,       // 启动/清零失败（随后仍转发）

  kRejectReasonCount
};

// ── 符号 id（钩子按符号取计数）────────────────────────────────────────────────
enum SymbolId {
  kSymMhaFwd = 0,  // cudnnMultiHeadAttnForward
  kSymMhaBwdData,  // cudnnMultiHeadAttnBackwardData
  kSymMhaBwdWeights,  // cudnnMultiHeadAttnBackwardWeights
  kSymCount
};

// 符号名 / 拒绝原因名（钩子摘要用；只读静态表）。
const char* MhaSymbolName(int sym);
const char* MhaRejectReasonName(int reason);

// ── 计数入口（实现文件调用；纯观测，零行为影响）───────────────────────────────
void MhaNoteLocal(int sym);     // 准入通过 + 启动成功 + 完成（= RecordCall false）
void MhaNoteForwarded(int sym); // 转发放行（准入拒绝或启动失败）
void MhaNoteFail(int sym);      // 本地启动/执行失败（随后仍转发；归因用）
void MhaNoteReject(int sym, int reason);  // 准入拒绝（reason 越界则丢弃）

}  // namespace mha
}  // namespace cudnn
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUDNN_CUDNN_MHA_ADMIT_STATS_H_
