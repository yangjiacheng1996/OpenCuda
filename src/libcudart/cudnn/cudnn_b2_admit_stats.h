// OpenCuda · cuDNN · 批 B2 transform 族的准入（admission）拒绝 per-reason 计数
//（纯观测；SA-0140 · T-cudnn-v1-b2-transform）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0140 给 3 个 legacy 符号加强定义（W→T）：cudnnIm2Col ·
//   cudnnTransformTensor · cudnnTransformTensorEx。每个符号「自研计算为什么
//   没被走到」只能推断为准入转发、无法定位是哪条判据拒的 → **每条判据一个
//   计数器**（与 cudnn_b1_admit_stats.h / SA-0102 同款动机）。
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
//   * 外部工具用 opencuda_cudnn_b2_<sym>_admit_reject_count(int) 按数值取计数，
//     用 opencuda_cudnn_b2_admit_reject_summary(int sym) 拿「名字=数值」摘要。
//
// ── 枚举顺序 = 实现文件里准入检查的先后顺序（首个拒绝即计数）───────────────────

#ifndef OPENCUDA_LIBCUDART_CUDNN_CUDNN_B2_ADMIT_STATS_H_
#define OPENCUDA_LIBCUDART_CUDNN_CUDNN_B2_ADMIT_STATS_H_

namespace opencuda {
namespace cudnn {
namespace b2 {

// ── 准入拒绝原因（跨符号共享；语义逐符号见各实现文件）──────────────────────────
constexpr int kRejectNone = -1;

enum RejectReason {
  // ── 空指针类（交给官方：NULL 一律转发，官方自己面对 —— 错误码透传）─────────
  //    ⚠️ cudnnIm2Col 的 NULL handle / NULL xDesc / NULL wDesc / NULL convDesc
  //    官方**段错误**（SA-0140 探针实证 exit=139）→ 转发后行为与纯 W 桩一致；
  //    这些路径**不进共享测试套件**（§9.2.1 第 3 条）。
  kRejectNullHandle = 0,  // handle == nullptr
  kRejectNullPointer,     // 描述符 / 数据指针 / alpha / beta 任一为 nullptr

  // ── 描述符读取（desc 状态住在官方不透明对象 → 经官方 getter 读；读不到不猜）──
  kRejectDescGetter,      // 官方 getter 解析不到 / 返回错误 / desc 不可读

  // ── 准入面（本地路径只支持已探针钉死的组合）────────────────────────────────
  kRejectDataType,        // dtype ∉ 该符号准入集（im2col/transform：
                          //   FLOAT/DOUBLE/HALF/BFLOAT16；INT8/UINT8 官方 3000，
                          //   INT8 舍入=round-half-even 但饱和未钉死 → 转发）
  kRejectRank,            // rank ∉ 该符号准入集（transform/Ex 2..8；im2col 4；
                          //   im2col filter 4；Ex NHWC 仅 4）
  kRejectNonContiguous,   // x 非连续（im2col）/ x/y 步长不同（transform）/
                          //   src 非连续（Ex）
  kRejectAliasing,        // 输入指针别名输出（in-place 语义未逐符号钉死 → 转发）
  kRejectAlphaBeta,       // alpha/beta 读取失败（空指针已在前；此处 = 类型规则）
  kRejectEnumValue,       // 非法枚举（im2col conv mode ≠ CROSS_CORRELATION /
                          //   filter format ≠ NCHW；Ex destFormat ∉ {NCHW,NHWC}）
  kRejectShape,           // 形状判据（x/y 不同形或步长不匹配 destFormat 打包；
                          //   im2col 输出维 ≤ 0；Ex dest 几何 ≠ src）
  kRejectTransDesc,       // Ex：transDesc 非恒等 fold / pad 非零（getter 读得
                          //   但超出钉死面 → 转发）
  kRejectLaunchNoContext,  // 当前无 CUDA 上下文
  kRejectLaunchFail,       // 启动/同步失败（随后仍转发）

  kRejectReasonCount
};

// ── 符号 id（钩子按符号取计数）────────────────────────────────────────────────
enum SymbolId {
  kSymIm2Col = 0,
  kSymTransformTensor,
  kSymTransformTensorEx,
  kSymCount
};

// 符号名 / 拒绝原因名（钩子摘要用；只读静态表）。
const char* B2SymbolName(int sym);
const char* B2RejectReasonName(int reason);

// ── 计数入口（实现文件调用；纯观测，零行为影响）───────────────────────────────
void B2NoteLocal(int sym);     // 准入通过 + 启动成功 + 完成（= RecordCall false）
void B2NoteForwarded(int sym); // 转发放行（准入拒绝或启动失败）
void B2NoteFail(int sym);      // 本地启动/同步失败（随后仍转发；归因用）
void B2NoteReject(int sym, int reason);  // 准入拒绝（reason 越界则丢弃）

}  // namespace b2
}  // namespace cudnn
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUDNN_CUDNN_B2_ADMIT_STATS_H_