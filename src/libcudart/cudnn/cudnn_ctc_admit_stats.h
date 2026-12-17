// OpenCuda · cuDNN · legacy CTC 损失族的准入（admission）拒绝 per-reason 计数
//（纯观测；SA-0148 · T-cudnn-v1-xl-ctc）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0148 给 2 个 legacy cuDNN CTC 符号定分类（W→T）：
//   cudnnCTCLoss / cudnnCTCLoss_v8 = **hybrid**（准入面本地实算；CTCLossDesc/
//   TensorDesc 经官方 getter 读 + workspace 需求经官方 WsSize 查询 = 正常面非
//   EP；余量全转发）。沿 MHA（SA-0147）判例。
//   「自研计算为什么没被走到」只能推断为准入转发、无法定位是哪条判据拒的 →
//   **每条判据一个计数器**（与 C2a/C2b/B1/STF/MHA 同款动机）。
//
// ── 语义 grounding（SA-0148 探针全表见 docs/reports/surface/SA-0148.md）──────
//
//   本地路径消费的状态全部经官方公开 getter 读：
//     * cudnnGetCTCLossDescriptor_v9（compType/normMode/ctcGradMode/maxLabelLength
//       —— P1 探针钉死四档 getter 全回显 → hybrid 准入）；
//     * cudnnGetTensorNdDescriptor（dtype/dims/strides —— b1 同款）；
//     * cudnnGetCTCLossWorkspaceSize{,_v8}（官方 ws 需求 —— 引擎内部启发式，
//       full_surface 注记已钉「不可本地复现」→ 查询官方值作准入上界）。
//   读不到不猜 → 准入拒绝（kRejectDescGetter）→ 转发。
//
// ── v1 准入域（保守；域外一律转发 —— 官方行为原样）──────────────────────────
//
//   dtype 全 FLOAT；rank 恒 3；连续布局 [N·A, A, 1]；compType=FLOAT；
//   normMode ∈ {NONE, SOFTMAX}；algo ∈ {0,1}；标签 ∈ [1, A-1]（blank=0 →
//   标签含 0 = 无效输入 —— n1b 探针官方行为钉不死 → 拒绝转发）；U ≥ 1（fx8
//   规则破坏）；L ∈ [1,T] 且 L ≥ minLen(y)（OOB/L=0 拒绝 —— fx6/fx7/fx9）；
//   workspace ≥ max(官方报告值, 本地需求)；N ≤ 64 / A ≤ 256 / U ≤ 255 /
//   T ≤ 4096 / N·Umax ≤ 4096 / alpha ≤ 64MB。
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
//   * 外部工具用 opencuda_cudnn_ctc_<sym>_admit_reject_count(int) 按数值取计数，
//     用 opencuda_cudnn_ctc_admit_reject_summary(int sym) 拿「名字=数值」摘要。
//
// ── 枚举顺序 = 实现文件里准入检查的先后顺序（首个拒绝即计数）───────────────────

#ifndef OPENCUDA_LIBCUDART_CUDNN_CUDNN_CTC_ADMIT_STATS_H_
#define OPENCUDA_LIBCUDART_CUDNN_CUDNN_CTC_ADMIT_STATS_H_

namespace opencuda {
namespace cudnn {
namespace ctc {

// ── 准入拒绝原因（跨符号共享；语义逐符号见各实现文件）──────────────────────────
enum RejectReason {
  //    ⚠️ SA-0148 探针实证（同族不同命判例）：官方对 NULL handle/probsDesc/
  //    ctcLossDesc → 段错误；NULL probs/costs → rc=0 + CUDA 上下文损坏；
  //    gDesc=NULL+gradients≠NULL → 段错误 → 准入面要求全指针非空 + 配对合法
  //    → 崩溃路径天然走转发（忠实，§9.2.1 第 3 条；红线 D：不进共享套件）。
  kRejectNullHandle = 0,  // handle == nullptr
  kRejectNullPointer,     // desc / probs / costs / 长度数组任一为 nullptr
                          //   （gradients 可空 = cost-only —— 配对另检）

  // ── 描述符读取（状态住在官方不透明对象 → 经官方 getter 读；读不到不猜）──
  kRejectDescGetter,      // 官方 getter 解析不到 / 返回错误 / desc 不可读
                          //   （cudnnGetCTCLossDescriptor_v9 / GetTensorNd）

  // ── 准入面（本地路径只支持已探针钉死的组合）────────────────────────────────
  //    ⚠️ 顺序纪律（C2a 路由测试判例）：**结构判据先于标量判据**。
  kRejectDataType,        // probsDesc/gradientsDesc dtype ≠ FLOAT（DOUBLE/HALF
                          //   官方 2000 —— dt 探针；转发忠实）
  kRejectRank,            // nbDims ≠ 3（官方 2000 —— rank 探针）
  kRejectLayout,          // 非连续布局（strides ≠ [N·A, A, 1]；strided desc 官方
                          //   尊重 strides 但 v1 只收连续）
  kRejectCompType,        // CTCLossDesc compType ≠ FLOAT（只探过 FLOAT）
  kRejectNormMode,        // normMode ∉ {NONE, SOFTMAX}
  kRejectAlgo,            // algo ∉ {0, 1}（algo=7 官方 3000 —— fail5 探针）
  kRejectShape,           // T/N/A/Umax 超上限 / L ∉ [1,T] / U = 0（fx8 规则破坏）
  kRejectLabels,          // 标签 ∉ [1, A-1]（blank=0 → 标签含 0 = 无效输入 ——
                          //   n1b 探针官方行为钉不死；label ≥ A 官方不校验 ——
                          //   fail13 探针 → 一律拒绝转发）
  kRejectOob,             // L < minLen(y) = U + 相邻重复对数（OOB —— fx6/fx7
                          //   官方 cost=0/grads 零或跳过；本地 v1 不处理 → 转发）
  kRejectGradPair,        // gradientsDesc 与 gradients 的 NULL 配对非法
                          //   （只探过「双 NULL = cost-only」与「双非 NULL」）
  kRejectWorkspace,       // workspace NULL / 不足（< max(官方报告值, 本地需求)
                          //   —— 官方校验 ws：wssmall 探针 2000）
  kRejectLaunchNoContext,  // 当前无 CUDA 上下文
  kRejectLaunchFail,       // 启动/拷贝失败（随后仍转发）

  kRejectReasonCount
};

// ── 符号 id（钩子按符号取计数）────────────────────────────────────────────────
enum SymbolId {
  kSymCtcLoss = 0,  // cudnnCTCLoss
  kSymCtcLossV8,    // cudnnCTCLoss_v8
  kSymCount
};

// 符号名 / 拒绝原因名（钩子摘要用；只读静态表）。
const char* CtcSymbolName(int sym);
const char* CtcRejectReasonName(int reason);

// ── 计数入口（实现文件调用；纯观测，零行为影响）───────────────────────────────
void CtcNoteLocal(int sym);     // 准入通过 + 启动成功 + 完成（= RecordCall false）
void CtcNoteForwarded(int sym); // 转发放行（准入拒绝或启动失败）
void CtcNoteFail(int sym);      // 本地启动/执行失败（随后仍转发；归因用）
void CtcNoteReject(int sym, int reason);  // 准入拒绝（reason 越界则丢弃）

}  // namespace ctc
}  // namespace cudnn
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUDNN_CUDNN_CTC_ADMIT_STATS_H_