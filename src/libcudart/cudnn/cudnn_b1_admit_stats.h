// OpenCuda · cuDNN · 批 B1 小算子的准入（admission）拒绝 per-reason 计数（纯观测）
//
// 任务：T-cudnn-v1-b1-smallops · SA-0139
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0139 给 8 个 legacy 符号加强定义（W→T）：softmax fwd/bwd ·
//   activation fwd/bwd · optensor · reducetensor · addtensor · scaletensor。
//   每个符号「自研计算为什么没被走到」只能推断为准入转发、无法定位是哪条判据
//   拒的 → **每条判据一个计数器**（与 SA-0102 cudnn_observed_ops_admit_stats.h
//   / SA-0092 cublasLt 同款动机）。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响**准入判定、转发行为与返回值；
//   * 每条判据一个计数器：**拒绝即对应计数 +1，放行不计**（准入通过单独计入
//     local 作分母；启动器报「无上下文」单独计入 launch_no_context）。
//
// ── 枚举的稳定性（对外契约，只追加不改动）──────────────────────────────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 *RejectReasonCount 之前；
//   * 外部工具用 opencuda_cudnn_b1_<sym>_admit_reject_count(int) 按数值取计数，
//     用 opencuda_cudnn_b1_admit_reject_summary(int sym) 拿「名字=数值」摘要。
//
// ── 枚举顺序 = 实现文件里准入检查的先后顺序（首个拒绝即计数）───────────────────

#ifndef OPENCUDA_LIBCUDART_CUDNN_CUDNN_B1_ADMIT_STATS_H_
#define OPENCUDA_LIBCUDART_CUDNN_CUDNN_B1_ADMIT_STATS_H_

namespace opencuda {
namespace cudnn {
namespace b1 {

// ── 准入拒绝原因（跨符号共享；语义逐符号见各实现文件）──────────────────────────
constexpr int kRejectNone = -1;

enum RejectReason {
  // ── 空指针类（交给官方：NULL 一律转发，官方自己面对 —— 错误码透传）─────────
  kRejectNullHandle = 0,  // handle == nullptr（官方多数回 2000；optensor/
                          //   reducetensor 的 NULL **desc** 官方段错误 → 转发）
  kRejectNullPointer,     // 描述符 / 数据指针 / alpha / beta 任一为 nullptr

  // ── 描述符读取（desc 状态住在官方不透明对象 → 经官方 getter 读；读不到不猜）──
  kRejectDescGetter,      // 官方 getter 解析不到 / 返回错误 / desc 不可读

  // ── 准入面（本地路径只支持已探针钉死的组合）────────────────────────────────
  kRejectDataType,        // dtype ∉ 该符号准入集（如 INT8/INT32/UINT8/BF16-reduce）
  kRejectRank,            // rank ∉ 该符号准入集（softmax/act/reduce 3..5；
                          //   optensor/add/scale 4..5；rank-1 张量 desc 官方 Set 拒）
  kRejectNonContiguous,   // 步长非连续（官方一律 2000 → 我们也不自算）
  kRejectAliasing,        // 输入指针别名输出（in-place 语义未逐符号钉死 → 转发）
  kRejectAlphaBeta,       // alpha/beta 不在准入值（多数符号只放 α=1∧β=0；
                          //   scaletensor 放任意 α）
  kRejectEnumValue,       // 非法枚举（softmax algo/mode、activation mode、
                          //   optensor op、reducetensor op/compType/indices）
  kRejectShape,           // 形状判据（x/y 或 A/B/C 不同形、reducetensor 轴规则）
  kRejectBroadcast,       // addtensor 广播规则不满足（逐维须 a==1 或 a==c）
  kRejectWorkspace,       // reducetensor workspace 不足（官方校验尺寸 → 2000）
  kRejectIndices,         // reducetensor FLATTENED_INDICES（indices 计算未钉死 → 转发）

  // ── 启动器（不是准入拒绝，但同为「没走本地路径」的静默分支）──────────────────
  kRejectLaunchNoContext,  // 当前无 CUDA 上下文
  kRejectLaunchFail,       // 启动/同步失败（随后仍转发）

  kRejectReasonCount
};

// ── 符号 id（钩子按符号取计数）────────────────────────────────────────────────
enum SymbolId {
  kSymSoftmaxForward = 0,
  kSymSoftmaxBackward,
  kSymActivationForward,
  kSymActivationBackward,
  kSymOpTensor,
  kSymReduceTensor,
  kSymAddTensor,
  kSymScaleTensor,
  kSymCount
};

// 符号名 / 拒绝原因名（钩子摘要用；只读静态表）。
const char* B1SymbolName(int sym);
const char* B1RejectReasonName(int reason);

// ── 计数入口（实现文件调用；纯观测，零行为影响）───────────────────────────────
void B1NoteLocal(int sym);     // 准入通过 + 启动成功 + 完成（= RecordCall false）
void B1NoteForwarded(int sym); // 转发放行（准入拒绝或启动失败）
void B1NoteFail(int sym);      // 本地启动/同步失败（随后仍转发；归因用）
void B1NoteReject(int sym, int reason);  // 准入拒绝（reason 越界则丢弃）

}  // namespace b1
}  // namespace cudnn
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUDNN_CUDNN_B1_ADMIT_STATS_H_
