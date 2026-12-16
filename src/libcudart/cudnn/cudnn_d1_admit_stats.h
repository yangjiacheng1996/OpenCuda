// OpenCuda · cuDNN · 批 D1 CausalConv1d 族的准入（admission）拒绝 per-reason
// 计数（纯观测；SA-0142 · T-cudnn-v1-d1-causalconv1d）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0142 给 6 个 subquadratic（causal depthwise 1D conv）符号加强定义
//   （W→T）：cudnnCausalConv1dForward · cudnnCausalConv1dBackward ·
//   cudnnCausalConv1dNwhForward · cudnnCausalConv1dNwhBackward ·
//   cudnnB2BCausalConv1dForward · cudnnB2BCausalConv1dBackward。每个符号
//   「自研计算为什么没被走到」只能推断为准入转发、无法定位是哪条判据拒的 →
//   **每条判据一个计数器**（与 cudnn_c1_admit_stats.h / cudnn_b1_admit_stats.h
//   同款动机）。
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
//   * 外部工具用 opencuda_cudnn_d1_<sym>_admit_reject_count(int) 按数值取计数，
//     用 opencuda_cudnn_d1_admit_reject_summary(int sym) 拿「名字=数值」摘要。
//
// ── 枚举顺序 = 实现文件里准入检查的先后顺序（首个拒绝即计数）───────────────────
//
// ── D1 族特殊性（与 C1 的区别）──────────────────────────────────────────────────
//
//   本族 6 符号**无 handle / 无 desc / 无 algo**（官方头 cudnn_subquadratic_ops.h
//   钉死：裸指针 + 值参数 + cudaStream_t）→ 没有 kRejectNullHandle /
//   kRejectDescGetter / kRejectAlgo / kRejectConvMode / kRejectGroupCount /
//   kRejectMathType / kRejectComputeType / kRejectFilterFormat / kRejectRank /
//   kRejectNonContiguous / kRejectShape / kRejectDilation / kRejectBeta /
//   kRejectAlphaBeta / kRejectActMode / kRejectExecFail 这些 C1 判据。

#ifndef OPENCUDA_LIBCUDART_CUDNN_CUDNN_D1_ADMIT_STATS_H_
#define OPENCUDA_LIBCUDART_CUDNN_CUDNN_D1_ADMIT_STATS_H_

namespace opencuda {
namespace cudnn {
namespace d1 {

// ── 准入拒绝原因（跨符号共享；语义逐符号见各实现文件）──────────────────────────
constexpr int kRejectNone = -1;

enum RejectReason {
  // ── 空指针类（交给官方：NULL 一律转发，官方自己面对 —— 错误码透传）─────────
  //    ⚠️ 本族 NULL 行为的官方 rc 形态由 SA-0142 探针逐符号钉死（见报告）。
  kRejectNullPointer = 0,  // x / weight / bias / y / dy / dx / dweight / dbias
                           //   等任一数据指针为 nullptr

  // ── 准入面（本地路径只支持已探针钉死的组合）────────────────────────────────
  kRejectDims,             // batch / dim / seqLen / kernelSize ≤ 0 或超出 int
                           //   安全范围
  kRejectKernelSize,       // kernelSize ∉ 该符号的探针钉死接受域（NCHW 与 Nwh
                           //   变体的接受域不同 —— 头文件宣称即不一致，逐符号
                           //   以探针为准）
  kRejectDataType,         // dataType ∉ {FLOAT(0), HALF(2), BFLOAT16(9)}
  kRejectDwDataType,       // backward：dwDataType ≠ FLOAT(0)（头文件宣称仅
                           //   FLOAT；探针钉死）
  kRejectActivation,       // activation ∉ {IDENTITY(0), SILU(1)}
  kRejectB2BKsizes,        // B2B：kernelSizeProj / kernelSizeMixer ∉ 接受域
  kRejectOverflow,         // 元素总数 / 索引乘积溢出防御界（> 2^62 或 > int32
                           //   网格上限）

  // ── 启动类 ──────────────────────────────────────────────────────────────────
  kRejectLaunchNoContext,  // 当前无 CUDA 上下文（哨兵放行转发）
  kRejectLaunchFail,       // 启动失败（随后仍转发）

  kRejectReasonCount
};

// ── 符号 id（钩子按符号取计数）────────────────────────────────────────────────
enum SymbolId {
  kSymCausalFwd = 0,
  kSymCausalBwd,
  kSymCausalNwhFwd,
  kSymCausalNwhBwd,
  kSymB2BCausalFwd,
  kSymB2BCausalBwd,
  kSymCount
};

// 符号名 / 拒绝原因名（钩子摘要用；只读静态表）。
const char* D1SymbolName(int sym);
const char* D1RejectReasonName(int reason);

// ── 计数入口（实现文件调用；纯观测，零行为影响）───────────────────────────────
void D1NoteLocal(int sym);     // 准入通过 + 启动成功（= RecordCall false）
void D1NoteForwarded(int sym); // 转发放行（准入拒绝或启动失败）
void D1NoteFail(int sym);      // 本地启动失败（随后仍转发；归因用）
void D1NoteReject(int sym, int reason);  // 准入拒绝（reason 越界则丢弃）

}  // namespace d1
}  // namespace cudnn
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUDNN_CUDNN_D1_ADMIT_STATS_H_
