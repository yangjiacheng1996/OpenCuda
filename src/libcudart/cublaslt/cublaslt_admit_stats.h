// OpenCuda · cuBLASLt · 准入（admission）拒绝的 per-reason 计数（纯观测）
//
// 任务：T-observability-admission · SA-0092
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0089 观察-4：「自研 GEMM 为什么没被旗舰模型走到」只能推断为准入转发，
//   无法定位是**哪条判据**拒的（准入失败分支没有 per-reason 计数）。
//   本头文件定义拒绝原因的枚举与名字表；计数器本体与导出钩子在
//   cublaslt_matmul_execute.cc（堆上单例 + 互斥量，与 cudnn 的 ConvStats 同款）。
//
// ── 红线（本批只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响** cublasLtMatmul 的准入判定、转发行为与返回值；
//   * 判据本身一条都没改（判据扩展是下一批 SA-0093 候选的事）；
//   * 每条判据一个计数器：**拒绝即对应计数 +1，放行不计**（准入通过单独计入
//     local_count 作分母；启动器报「无上下文」单独计入 launch_no_context ——
//     它不是准入拒绝，但同为「没走本地路径」的静默分支，列进来归因才完整）。
//
// ── 枚举的稳定性（对外契约）──────────────────────────────────────────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 kAdmitRejectReasonCount 之前；
//   * 外部工具用 opencuda_cublaslt_admit_reject_count(int) 按数值取计数，
//     用 opencuda_cublaslt_admit_reject_summary() 拿「名字=数值」的一行摘要
//     （摘要自带名字 → 即使枚举将来扩充，旧工具也不会读错行）。
//
// ── 与 TryBuildLocalProblem 检查顺序的对应（首个拒绝即计数）───────────────────
//
//   枚举顺序 = cublaslt_matmul_execute.cc 里准入检查的先后顺序。
//   一次调用最多记**一个**拒绝原因（短路语义与判定本身一致）。

#ifndef OPENCUDA_LIBCUDART_CUBLASLT_CUBLASLT_ADMIT_STATS_H_
#define OPENCUDA_LIBCUDART_CUBLASLT_CUBLASLT_ADMIT_STATS_H_

namespace opencuda {
namespace cublaslt {

// 哨兵：「还没记下任何原因」（准入通过或外部传错）。
constexpr int kAdmitRejectNone = -1;

// 准入拒绝原因（顺序 = 检查顺序；只追加不改动 —— 见文件头）。
enum AdmitRejectReason {
  // ── 空指针类（交给官方：官方对 NULL handle 回 NOT_INITIALIZED；对 NULL
  //    描述符会段错误 → 这三类**必须**转发，官方自己面对那些输入）──────────
  kAdmitRejectNullHandle = 0,  // lightHandle == nullptr
  kAdmitRejectNullDesc,        // computeDesc / A-Desc 五个描述符任一为 NULL
  kAdmitRejectNullPointer,     // alpha / beta / A / B / C / D 任一指针为 NULL

  // ── 描述符属性（读不到 → 不猜 → 转发，§11.4）─────────────────────────────
  kAdmitRejectDescReadFailed,  // 七个描述符属性任一读失败

  // ── 描述符属性值（本地路径只支持这一档）───────────────────────────────────
  kAdmitRejectComputeType,     // COMPUTE_TYPE != CUBLAS_COMPUTE_32F
  kAdmitRejectScaleType,       // SCALE_TYPE != CUDA_R_32F
  kAdmitRejectPointerMode,     // POINTER_MODE != CUBLASLT_POINTER_MODE_HOST
  kAdmitRejectEpilogue,        // EPILOGUE != CUBLASLT_EPILOGUE_DEFAULT
  kAdmitRejectTransA,          // TRANSA 不在 {CUBLAS_OP_N, CUBLAS_OP_T}
  kAdmitRejectTransB,          // TRANSB 不在 {CUBLAS_OP_N, CUBLAS_OP_T}
  kAdmitRejectTransC,          // TRANSC != CUBLAS_OP_N

  // ── 布局（读不到 / 不支持 → 转发）─────────────────────────────────────────
  kAdmitRejectLayoutReadFailed,  // 四个布局属性任一读失败
  kAdmitRejectLayoutType,        // TYPE != CUDA_R_32F（A-D 任一）
  kAdmitRejectLayoutOrder,       // ORDER 不在 {CUBLASLT_ORDER_COL, ROW}
  kAdmitRejectBatchCount,        // BATCH_COUNT != 1
  kAdmitRejectLeadingDim,        // LD 为负或小于该布局的行/列数

  // ── 形状（layout 描述的是存储矩阵；对不上 → 转发）─────────────────────────
  kAdmitRejectShapeMN,           // m <= 0 或 n <= 0
  kAdmitRejectShapeA,            // A 的存储形状与 m / k 对不上
  kAdmitRejectShapeK,            // k <= 0
  kAdmitRejectShapeB,            // B 的存储形状对不上
  kAdmitRejectShapeC,            // C 的存储形状与 m × n 对不上

  // ── 尺寸上限（内核参数是 int32）───────────────────────────────────────────
  kAdmitRejectDimTooLarge,       // m / n / k 超过 INT32_MAX
  kAdmitRejectLdTooLarge,        // LD 超过 INT32_MAX

  // ── 准入**通过之后**的静默转发分支（不是准入拒绝，列进来归因才完整）──────
  kAdmitRejectLaunchNoContext,   // LaunchGemmFp32 报「无当前上下文」→ 转发

  // ── 半精度 BIAS 路径专属判据（SA-0095 · T-admission-integration-llm）────────
  //
  // 仅当 EPILOGUE == CUBLASLT_EPILOGUE_BIAS 时检查（半精度路径）；全部排在
  // 既有 23 条检查**之后**执行 —— 枚举顺序 = 检查顺序、数值只追加（契约不破）。
  // 每条的「已验证」边界证据：SA-0094 报告 §4/§5/§9 + 本批 Phase 0 探针
  // （~/sa0095/official_probe_results.jsonl）。没验证过的一律转发。
  kAdmitRejectLayoutTypeHalf,     // 半精度路径：A/B/C/D 非同一半精度类型
                                  //   （R_16F/R_16BF；混合或 fp32+BIAS → 转发）
  kAdmitRejectLayoutOrderHalf,    // 半精度路径：任一布局非 COL —— ROW+BIAS 官方
                                  //   NOT_SUPPORTED（实测 heuristic rc=15），放行
                                  //   = 我们「算成功」而官方报错 → 静默分歧
  kAdmitRejectTransHalf,          // 半精度路径：TRANSA/TRANSB != N（差分只验证
                                  //   过 N；T 组合只有单测覆盖 → 保守转发）
  kAdmitRejectAlphaBetaHalf,      // 半精度路径：alpha != 1.0f 或 beta != 0.0f
                                  //   （差分只验证过这一对取值）
  kAdmitRejectBiasDescReadFailed, // 半精度路径：BIAS_POINTER / BIAS_DATA_TYPE
                                  //   属性读失败（读不到不猜 → 转发）
  kAdmitRejectBiasPointerNull,    // 半精度路径：BIAS epilogue 但 bias 指针为空
                                  //   （官方 matmul 回 INVALID_VALUE(7) 实测）
  kAdmitRejectBiasDataType,       // 半精度路径：BIAS_DATA_TYPE 既不等于 D 的
                                  //   类型、也不是默认 -1（未设置；头文件文档
                                  //   默认 = D 类型，实测未设置与显式同类型
                                  //   逐位一致）

  // 哨兵 = 原因总数（新原因加在这一行**之前**，数值只追加不改动）。
  kAdmitRejectReasonCount,
};

// 原因名（与枚举同序；索引 = 枚举值）。越界返回 "unknown"。
inline const char* AdmitRejectReasonName(int reason) {
  static const char* const kNames[] = {
      "null_handle",
      "null_desc",
      "null_pointer",
      "desc_read_failed",
      "compute_type",
      "scale_type",
      "pointer_mode",
      "epilogue",
      "trans_a",
      "trans_b",
      "trans_c",
      "layout_read_failed",
      "layout_type",
      "layout_order",
      "batch_count",
      "leading_dim",
      "shape_mn",
      "shape_a",
      "shape_k",
      "shape_b",
      "shape_c",
      "dim_too_large",
      "ld_too_large",
      "launch_no_context",
      // SA-0095 · 半精度 BIAS 路径专属（与枚举同序追加）。
      "layout_type_half",
      "layout_order_half",
      "trans_half",
      "alpha_beta_half",
      "bias_desc_read_failed",
      "bias_pointer_null",
      "bias_data_type",
  };
  if (reason < 0 || reason >= kAdmitRejectReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

}  // namespace cublaslt
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLASLT_CUBLASLT_ADMIT_STATS_H_
