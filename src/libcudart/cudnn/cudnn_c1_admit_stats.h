// OpenCuda · cuDNN · 批 C1 conv legacy 族的准入（admission）拒绝 per-reason
// 计数（纯观测；SA-0141 · T-cudnn-v1-c1-convlegacy）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0141 给 5 个 legacy conv 符号加强定义（W→T）：cudnnConvolutionForward ·
//   cudnnConvolutionBiasActivationForward · cudnnConvolutionBackwardBias ·
//   cudnnConvolutionBackwardData · cudnnConvolutionBackwardFilter。每个符号
//   「自研计算为什么没被走到」只能推断为准入转发、无法定位是哪条判据拒的 →
//   **每条判据一个计数器**（与 cudnn_b1_admit_stats.h / cudnn_b2_admit_stats.h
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
//   * 外部工具用 opencuda_cudnn_c1_<sym>_admit_reject_count(int) 按数值取计数，
//     用 opencuda_cudnn_c1_admit_reject_summary(int sym) 拿「名字=数值」摘要。
//
// ── 枚举顺序 = 实现文件里准入检查的先后顺序（首个拒绝即计数）───────────────────

#ifndef OPENCUDA_LIBCUDART_CUDNN_CUDNN_C1_ADMIT_STATS_H_
#define OPENCUDA_LIBCUDART_CUDNN_CUDNN_C1_ADMIT_STATS_H_

namespace opencuda {
namespace cudnn {
namespace c1 {

// ── 准入拒绝原因（跨符号共享；语义逐符号见各实现文件）──────────────────────────
constexpr int kRejectNone = -1;

enum RejectReason {
  // ── 空指针类（交给官方：NULL 一律转发，官方自己面对 —— 错误码透传）─────────
  //    ⚠️ SA-0141 探针实证：5 符号的 NULL 参数官方**全部 2000 无段错误**
  //    （唯一例外：bfilter 的 NULL wDesc 官方 rc=0 —— 怪癖，转发即忠实）。
  kRejectNullHandle = 0,  // handle == nullptr
  kRejectNullPointer,     // 描述符 / 数据指针 / alpha / beta 任一为 nullptr

  // ── 描述符读取（desc 状态住在官方不透明对象 → 经官方 getter 读；读不到不猜）──
  kRejectDescGetter,      // 官方 getter 解析不到 / 返回错误 / desc 不可读
                          //   （⚠️ conv Nd getter 的 req 必须等于空间秩：
                          //    req=8 恒 3000 —— SA-0141 探针钉死，见 c1_common.h）

  // ── 准入面（本地路径只支持已探针钉死的组合）────────────────────────────────
  kRejectAlgo,            // algo ∉ 该符号准入集（fwd 只收 IMPLICIT_GEMM=0；
                          //   dgrad 只收 {0,1}；wgrad 只收 {0,1,3} —— 均
                          //   workspace-free 且与 CPU 参照逐位一致的子集）
  kRejectConvMode,        // conv mode ≠ CROSS_CORRELATION(1)（own-conv 的
                          //   im2col 公式是交叉相关；CONVOLUTION(0) 要核翻转
                          //   → 不准入。⚠️ 枚举直觉相反：CONVOLUTION=0）
  kRejectGroupCount,      // group ≠ 1（官方收 group=2 —— 探针 rc=0；我们
                          //   own-conv/归约内核都按 group=1 写 → 转发）
  kRejectMathType,        // mathType ∉ {DEFAULT(0), FMA(3)}（TENSOR_OP_* 显式
                          //   请求 tensor core math → 保守转发。探针实证锁定
                          //   组合上 0/1/3 结果逐位一致 —— 见报告）
  kRejectComputeType,     // convDesc computeType 与 dtype 配对不符
                          //   （期望：fp32/fp16/bf16 张量 → FLOAT；fp64 → DOUBLE）
  kRejectDataType,        // dtype ∉ 该符号准入集
  kRejectFilterFormat,    // filter format ≠ NCHW(0)（NHWC filter 官方 3000）
  kRejectRank,            // 张量 rank ∉ 该符号准入集（fwd/dgrad/wgrad/fused
                          //   只收 rank-4 2D；BackwardBias 只收 rank-4；
                          //   3D/1D → 转发）
  kRejectNonContiguous,   // 任一参与张量非连续（NCHW 打包步长）
  kRejectShape,           // 形状判据（输出维 ≠ 公式推出值 / 通道不匹配 /
                          //   溢出防御 / dims ≤ 0）
  kRejectDilation,        // dilation ≠ 1（fwd v1：im2col 路径只在 dil=1 上
                          //   有 SA-0029/0138 差分证据；dgrad/wgrad 的 gather
                          //   公式不受此限 —— 逐符号见实现文件）
  kRejectBeta,            // beta ≠ 0（部分失败回退污染纪律 —— MakeConvPlan
                          //   同款理由：我们算一半失败再转发，官方会在我们的
                          //   半写上再叠 beta·Y_old → 污染不可察觉）
  kRejectAlphaBeta,       // alpha/beta 读取失败（空指针已在前；此处 = 类型规则）
  kRejectActMode,         // fused：act mode ∉ {RELU(1), IDENTITY(5)}（探针：
                          //   其余 mode 官方 3000）或 nanopt ≠ 0（v1 只钉死
                          //   NOT_PROPAGATE_NAN）
  kRejectLaunchNoContext,  // 当前无 CUDA 上下文
  kRejectLaunchFail,       // 启动/同步失败（随后仍转发）
  kRejectExecFail,         // ExecuteOwnConv 返回 false（随后仍转发；beta=0
                           //   下官方全量覆写 → 部分入队安全）

  kRejectReasonCount
};

// ── 符号 id（钩子按符号取计数）────────────────────────────────────────────────
enum SymbolId {
  kSymConvForward = 0,
  kSymBiasActivationForward,
  kSymBackwardBias,
  kSymBackwardData,
  kSymBackwardFilter,
  kSymCount
};

// 符号名 / 拒绝原因名（钩子摘要用；只读静态表）。
const char* C1SymbolName(int sym);
const char* C1RejectReasonName(int reason);

// ── 计数入口（实现文件调用；纯观测，零行为影响）───────────────────────────────
void C1NoteLocal(int sym);     // 准入通过 + 启动成功 + 完成（= RecordCall false）
void C1NoteForwarded(int sym); // 转发放行（准入拒绝或启动失败）
void C1NoteFail(int sym);      // 本地启动/执行失败（随后仍转发；归因用）
void C1NoteReject(int sym, int reason);  // 准入拒绝（reason 越界则丢弃）

}  // namespace c1
}  // namespace cudnn
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUDNN_CUDNN_C1_ADMIT_STATS_H_
