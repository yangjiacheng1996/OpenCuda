// OpenCuda · cuBLASLt · cublasLtMatrixTransform 准入拒绝的 per-reason 计数
//（纯观测）
//
// 任务：T-cublaslt-matrixtransform · SA-0153
//
// ── 为什么是新文件而不是扩 cublaslt_admit_stats.h ──────────────────────────
//
//   cublaslt_admit_stats.h 的枚举/计数**专属 cublasLtMatmul**：计数本体
//   （AdmitStats 结构 + NoteAdmitReject + opencuda_cublaslt_admit_* 钩子）在
//   cublaslt_matmul_execute.cc 的**匿名命名空间**里 —— 本批白名单不允许改那个
//   既有文件（只读参照）。把 transform 的 reason 追加进那个枚举会产生
//   「一个枚举、两套计数存储、旧钩子只看得见 matmul 那份」的混乱。
//   → 沿 **cudnn_rnn_stats.{h,cc} 判例**（SA-0151/0152：RNN 家族自建 stats，
//     不混 conv 的）：transform 家族自带一份 reason 枚举 + 计数 + 钩子，
//     钩子名 opencuda_cublaslt_transform_*（申报见 SA-0153 报告 §3）。
//
// ── 红线（与 cublaslt_admit_stats.h 同款）──────────────────────────────────
//
//   * 计数**绝不影响** cublasLtMatrixTransform 的准入判定、转发行为与返回值；
//   * 每条判据一个计数器：**拒绝即对应计数 +1，放行不计**（准入通过另计
//     local 作分母；转发另计 forward —— 拒绝与转发一一对应，但「无上下文
//     转发放行」不是准入拒绝，单独计 launch_no_context，归因才完整）；
//   * 数值**只追加不改动**（新判据的新原因加在 kTransformRejectReasonCount
//     之前）；摘要自带名字 → 枚举扩充后旧工具不会读错行。
//
// ── 与 TryBuildLocalTransform 检查顺序的对应（首个拒绝即计数）──────────────
//
//   枚举顺序 = cublaslt_matrix_transform.cc 里准入检查的先后顺序。
//   一次调用最多记**一个**拒绝原因（短路语义与判定本身一致）。

#ifndef OPENCUDA_LIBCUDART_CUBLASLT_CUBLASLT_MATRIX_TRANSFORM_STATS_H_
#define OPENCUDA_LIBCUDART_CUBLASLT_CUBLASLT_MATRIX_TRANSFORM_STATS_H_

namespace opencuda {
namespace cublaslt {

// 哨兵：「还没记下任何原因」（准入通过或外部传错）。
constexpr int kTransformRejectNone = -1;

// 准入拒绝原因（顺序 = 检查顺序；只追加不改动 —— 见文件头）。
enum TransformRejectReason {
  // ── 空指针/别名类（交给官方：官方对 NULL handle 回 NOT_INITIALIZED(1)；
  //    对 NULL transformDesc/Adesc/Bdesc/alpha/beta **段错误**（SA-0153 探针
  //    e_null_tdesc/e_null_adesc/e_null_bdesc/e_null_alpha/e_null_beta 实测）；
  //    对 NULL A/B 回 0 但**设备侧异步故障中毒上下文**（e_null_a/e_null_b）；
  //    对 NULL Cdesc/C 回 INVALID_VALUE(7)。→ 这些形态**必须**原样转发，
  //    官方自己面对那些输入。A==B 官方回 7（e_ab_same 实测）；C 与 A/B 别名：
  //    同映射官方回 0（e_inplace_ca）、异映射回 15（e_inplace_diff）——
  //    我们不校验映射等价 → 一律转发。──────────────────────────────────────
  kTransformRejectNullHandle = 0,  // lightHandle == nullptr
  kTransformRejectNullDesc,        // transformDesc / Adesc / Bdesc / Cdesc 任一为 NULL
  kTransformRejectNullPointer,     // alpha / beta / A / B / C 任一指针为 NULL
  kTransformRejectAliasedInput,    // A == B（官方 INVALID_VALUE(7) 实测）
  kTransformRejectAliasedOutput,   // C == A 或 C == B（映射等价性不校验 → 转发）

  // ── 描述符属性（读不到 → 不猜 → 转发，§11.4）─────────────────────────────
  kTransformRejectDescReadFailed,  // transformDesc 四个属性任一读失败

  // ── 描述符属性值（本地路径只支持这一档）───────────────────────────────────
  kTransformRejectScaleType,       // SCALE_TYPE != CUDA_R_32F（官方 fp64 需
                                   //   scale=64F、fp16/bf16 需 scale=32F ——
                                   //   dtype.log 钉死；v1 只收 fp32+fp32）
  kTransformRejectPointerMode,     // POINTER_MODE != HOST（DEVICE 官方支持
                                   //   （alpha.log 钉死）但 v1 不收；
                                   //   DEVICE_VECTOR 等 2/3/4 官方回 0 语义
                                   //   未钉死 → 一律转发）
  kTransformRejectTransA,          // TRANSA 不在 {CUBLAS_OP_N, CUBLAS_OP_T}
                                   //   （OP_C → 官方 7；OP_CONJG(3) → 官方 0
                                   //   但实数共轭=恒等，v1 不收）
  kTransformRejectTransB,          // TRANSB 同上

  // ── 布局（读不到 / 不支持 → 转发）─────────────────────────────────────────
  kTransformRejectLayoutReadFailed,  // 三个布局的属性任一读失败
  kTransformRejectLayoutType,        // TYPE != CUDA_R_32F（A/B/C 任一；
                                     //   官方支持 16F/16BF/64F（dtype.log），
                                     //   v1 只收 fp32）
  kTransformRejectLayoutOrder,       // ORDER 不在 {COL, ROW}（COL32 → 官方 15）
  kTransformRejectBatchCount,        // BATCH_COUNT != 1（strided batch 官方
                                     //   支持且精确（batch.log），v1 不收）
  kTransformRejectBatchMode,         // BATCH_MODE != STRIDED（POINTER_ARRAY
                                     //   未探针 → 不收）
  kTransformRejectPlaneOffset,       // PLANE_OFFSET != 0（planar-complex 面：
                                     //   官方 bug 自曝（头文件 L1164）且本探针
                                     //   实测回 15（bug.log）→ 转发）
  kTransformRejectLeadingDim,        // LD 为负或小于该布局存储矩阵的行/列数
                                     //   （官方对 ld<required 回 0 但 GIGO
                                     //   （e_ld_small）→ 保守转发）
  kTransformRejectShape,             // op(A)/op(B) 形状与 C 对不上，或
                                     //   rows/cols <= 0（官方 rows=0→7、
                                     //   cols=0→0 no-op —— 形态不一致，转发）
  kTransformRejectDimTooLarge,       // rows / cols / LD 超过 INT32_MAX

  // ── 准入**通过之后**的静默转发分支（不是准入拒绝，列进来归因才完整）──────
  kTransformRejectLaunchNoContext,  // 启动器报「无当前上下文」→ 转发

  // 哨兵 = 原因总数（新原因加在这一行**之前**，数值只追加不改动）。
  kTransformRejectReasonCount,
};

// 原因名（与枚举同序；索引 = 枚举值）。越界返回 "unknown"。
inline const char* TransformRejectReasonName(int reason) {
  static const char* const kNames[] = {
      "null_handle",
      "null_desc",
      "null_pointer",
      "aliased_input",
      "aliased_output",
      "desc_read_failed",
      "scale_type",
      "pointer_mode",
      "trans_a",
      "trans_b",
      "layout_read_failed",
      "layout_type",
      "layout_order",
      "batch_count",
      "batch_mode",
      "plane_offset",
      "leading_dim",
      "shape",
      "dim_too_large",
      "launch_no_context",
  };
  if (reason < 0 || reason >= kTransformRejectReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

}  // namespace cublaslt
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLASLT_CUBLASLT_MATRIX_TRANSFORM_STATS_H_
