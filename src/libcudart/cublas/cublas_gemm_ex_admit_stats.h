// OpenCuda · cuBLAS · 经典 GEMM 家族准入（admission）拒绝的 per-reason 计数（纯观测）
//
// 任务：T-cublas-gemmex-half-admit · SA-0097（本体）
//       T-cublas-gemm-batched-family · SA-0105（追加 4 个家族原因 + 计数体上移到头文件）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0097 给 cublasGemmEx 加强定义：把 torch 实际派发（无 bias 的 fp16/bf16
//   GEMM，o_proj / MLP gate·up·down / lm_head —— LLM 的 FLOPs 大头）且 SA-0094
//   已数值验证 + 本批 GemmEx 直探已实证档位内的组合，准入到现有
//   LaunchGemmHalf/Bf16（bias=nullptr 路径）；其余一律转发官方。
//   与 SA-0092（cublasLt 准入计数）同款动机：「自研 GEMM 为什么没被走到」只能
//   推断为准入转发、无法定位是哪条判据拒的 → 每条判据一个计数器。
//
// ── 红线（本批只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响** cublasGemmEx 的准入判定、转发行为与返回值；
//   * 每条判据一个计数器：**拒绝即对应计数 +1，放行不计**（准入通过单独计入
//     local_count 作分母；启动器报「无上下文」单独计入 launch_no_context ——
//     它不是准入拒绝，但同为「没走本地路径」的静默分支，列进来归因才完整）。
//
// ── 枚举的稳定性（对外契约，与 cublaslt_admit_stats.h 同款）───────────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 kGemmExRejectReasonCount 之前；
//   * 外部工具用 opencuda_cublas_gemmex_admit_reject_count(int) 按数值取计数，
//     用 opencuda_cublas_gemmex_admit_reject_summary() 拿「名字=数值」的一行摘要。
//
// ── 与 TryBuildLocalProblem 检查顺序的对应（首个拒绝即计数）───────────────────
//
//   枚举顺序 = cublas_gemm_ex.cc / cublas_gemm_batched_family.cc 里准入检查的
//   先后顺序。一次调用最多记**一个**拒绝原因（短路语义与判定本身一致）。
//
// ── SA-0105 的扩展（只追加，数值不改）────────────────────────────────────────
//
//   本头文件从 SA-0105 起承担两个角色：
//   1. 枚举 + 原因名（与 SA-0097 完全相同的契约：只追加不改动）；
//   2. **计数体**（GemmExAdmitStats 及其 Note*/Ref* 内联函数）—— 原先住在
//      cublas_gemm_ex.cc 的匿名命名空间里，只有 cublasGemmEx 一个符号能用；
//      SA-0105 的 13 个批量/泛型符号要把拒绝计数记进**同一套**计数器
//      （任务书：「准入拒绝计数进 SA-0097 的 stats 体系（只追加枚举）」），
//      → 计数体上移到头文件（inline + 函数内 static 堆单例 → 全产物唯一一份，
//        与 SA-0097 原版语义逐字一致；cublas_gemm_ex.cc 改为调用这里版本）。
//
//   新增 4 个原因（kGemmFamReject* 前缀 = 批量/泛型家族特有；通用原因
//   —— null_handle/type/compute_type/… —— 与 cublasGemmEx 共用，不新增）：
//     batch_count   batchCount / group_count ≤ 0（零批次语义由官方定义）
//     stride        stride < 0 / 批次偏移（含 ×元素大小）溢出 int64
//     device_array  设备指针数组读不回（无上下文 / 流捕获中 / DtoH 失败 /
//                   数组本身或条目指针为空）—— 本地路径要把指针数组读回主机
//                   才能逐条目启动；读不回 → 转发（官方自己在设备上读）
//     group_shape   Grouped 某组的 m/n/k/group_size/ld/trans 不合法
//                   （逐组检查，首个不合法的组即计数）
//
// ── 准入面（trace 观测 ∩ SA-0094 已验证 ∩ 本批 GemmEx 直探实证 ∩ PM 批准）──────
//
//   放行（全部满足才本地，任一不满足 → 转发 + 对应 reason 计数）：
//     Atype==Btype==Ctype ∈ {CUDA_R_16F, CUDA_R_16BF}（三类型一致；混合/fp32 转发）
//     computeType == CUBLAS_COMPUTE_32F
//     algo ∈ {CUBLAS_GEMM_DEFAULT(-1), CUBLAS_GEMM_DEFAULT_TENSOR_OP(99)}
//            —— 两者同为「库自选」哨兵（PM 2026-12-07 批准选项 A）；
//               钉死算法（ALGO0..23 / ALGO0..15_TENSOR_OP / AUTOTUNE）转发。
//     pointer mode == HOST（alpha/beta 可读；DEVICE 或 getter 失败 → 转发）
//     alpha==1.0f && beta==0.0f（HOST 确认后解引用；非 1/0 → 转发）
//     transa/transb ∈ {CUBLAS_OP_N, CUBLAS_OP_T}
//     m>0 && n>0 && k>0
//     lda/ldb/ldc 够用（列主序：transa=T→lda≥k，N→lda≥m；transb=N→ldb≥k，T→ldb≥n；ldc≥m）
//     尺寸 ≤ int32（内核参数是 int32）
//   证据锚点：trace（~/sa0097/trace/trace_table.md，28024 次全 (T,N)/R_16F/
//   COMPUTE_32F/ algo=99 / HOST / 紧 COL）+ SA-0094（内核 vs 官方 60 形状档位内）
//   + 本批 GemmEx 直探（官方 cublasGemmEx(99) vs 我们内核，40 形状 × {fp16,bf16}
//   = 80/80 档位内、74/80 逐位、trace-count 加权 100%）。

#ifndef OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_GEMM_EX_ADMIT_STATS_H_
#define OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_GEMM_EX_ADMIT_STATS_H_

#include <mutex>
#include <string>

namespace opencuda {
namespace cublas {

// 哨兵：「还没记下任何原因」（准入通过或外部传错）。
constexpr int kGemmExRejectNone = -1;

// 准入拒绝原因（顺序 = 检查顺序；只追加不改动 —— 见文件头）。
enum GemmExRejectReason {
  // ── 空指针类（交给官方：官方对 NULL handle 回 NOT_INITIALIZED 且不崩；对
  //    NULL 数据指针的行为由官方定义 → 这两类必须转发，官方自己面对那些输入）──
  kGemmExRejectNullHandle = 0,  // handle == nullptr
  kGemmExRejectNullPointer,     // alpha / beta / A / B / C 任一为 nullptr

  // ── 类型 / 计算 / 算法（本地路径只支持这一档；GemmEx 特有判据）──────────────
  kGemmExRejectType,            // Atype/Btype/Ctype 非「三者一致且 ∈ {R_16F,R_16BF}」
  kGemmExRejectComputeType,     // computeType != CUBLAS_COMPUTE_32F
  kGemmExRejectAlgo,            // algo ∉ {CUBLAS_GEMM_DEFAULT(-1), DEFAULT_TENSOR_OP(99)}
                                //   （钉死算法 0..23 / 100..115 / AUTOTUNE(999) 转发）

  // ── 转置 / 形状（本地内核只支持 N/T；零维度语义由官方定义 → 转发）───────────
  kGemmExRejectTransA,          // transa ∉ {CUBLAS_OP_N, CUBLAS_OP_T}
  kGemmExRejectTransB,          // transb ∉ {CUBLAS_OP_N, CUBLAS_OP_T}
  kGemmExRejectShapeMnk,        // m <= 0 或 n <= 0 或 k <= 0

  // ── pointer mode / alpha/beta（读不到 / 非 HOST / 非 1·0 → 不猜 → 转发）─────
  kGemmExRejectPointerMode,     // pointer mode != HOST，或公开 getter 读失败
  kGemmExRejectAlphaBeta,       // alpha != 1.0f 或 beta != 0.0f（HOST 确认后解引用）

  // ── 前导维 / 尺寸上限（列主序 ld 下限 + 内核参数是 int32）───────────────────
  kGemmExRejectLeadingDim,      // lda/ldb/ldc 小于该布局的行/列数
  kGemmExRejectDimTooLarge,     // m/n/k/lda/ldb/ldc 超过 INT32_MAX

  // ── 准入**通过之后**的静默转发分支（不是准入拒绝，列进来归因才完整）──────────
  kGemmExRejectLaunchNoContext,  // LaunchGemmHalf/Bf16 报「无当前上下文」→ 转发

  // ── SA-0105：批量/泛型家族特有的拒绝原因（只追加；顺序 = 家族内的检查顺序）──
  //    通用的原因（null_handle / null_pointer / type / compute_type / algo /
  //    trans_a / trans_b / shape_mnk / pointer_mode / alpha_beta / leading_dim /
  //    dim_too_large / launch_no_context）家族符号直接复用上面那批，不重复建。
  kGemmFamRejectBatchCount,     // batchCount / group_count ≤ 0
  kGemmFamRejectStride,         // stride < 0，或批次偏移（含 ×元素大小）溢出
  kGemmFamRejectDeviceArray,    // 设备指针数组读不回 / 条目指针为空 / 流捕获中
  kGemmFamRejectGroupShape,     // Grouped 某组的 m/n/k/group_size/ld/trans 不合法

  // 哨兵 = 原因总数（新原因加在这一行**之前**，数值只追加不改动）。
  kGemmExRejectReasonCount,
};

// 原因名（与枚举同序；索引 = 枚举值）。越界返回 "unknown"。
inline const char* GemmExRejectReasonName(int reason) {
  static const char* const kNames[] = {
      "null_handle",
      "null_pointer",
      "type",
      "compute_type",
      "algo",
      "trans_a",
      "trans_b",
      "shape_mnk",
      "pointer_mode",
      "alpha_beta",
      "leading_dim",
      "dim_too_large",
      "launch_no_context",
      // SA-0105 追加（只追加不改动 —— 与枚举同序）。
      "batch_count",
      "stride",
      "device_array",
      "group_shape",
  };
  if (reason < 0 || reason >= kGemmExRejectReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

// ── 共享计数体（SA-0105 从 cublas_gemm_ex.cc 的匿名命名空间上移 —— 语义不变）──
//
// 形态与 SA-0097 原版逐字一致：堆上单例（避免静态析构顺序问题）+ 互斥量
// （多线程框架下不撕裂计数）。inline + 函数内 static → 整个产物唯一一份，
// cublasGemmEx 与 13 个家族符号记进**同一套**计数器。

struct GemmExAdmitStats {
  std::mutex mutex;
  unsigned long long reject[kGemmExRejectReasonCount] = {};
  unsigned long long local = 0;  // 准入通过、进入本地启动路径的次数
  std::string summary;           // 「name=count;...;local=N」一行摘要（缓存）
};

inline GemmExAdmitStats& GemmExAdmitStatsRef() {
  static GemmExAdmitStats* stats = new GemmExAdmitStats();
  return *stats;
}

// 重建摘要（调用方必须持锁）。
inline void RebuildGemmExSummaryLocked(GemmExAdmitStats* stats) {
  std::string out;
  for (int reason = 0; reason < kGemmExRejectReasonCount; ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += GemmExRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[reason]);
  }
  out += ";local=";
  out += std::to_string(stats->local);
  stats->summary = std::move(out);
}

// 记一次准入拒绝（reason 越界则丢弃 —— 防御，正常路径不会越界）。
// 任何异常都不许影响 GEMM 入口的行为。
inline void NoteGemmExAdmitReject(int reason) {
  if (reason < 0 || reason >= kGemmExRejectReasonCount) {
    return;
  }
  try {
    GemmExAdmitStats& stats = GemmExAdmitStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[reason];
    RebuildGemmExSummaryLocked(&stats);
  } catch (...) {
  }
}

// 记一次准入通过（进入本地启动路径；之后启动成不成就绪由 gemm launch 计数与
// launch_no_context 计数回答）。任何异常都不许影响行为。
inline void NoteGemmExAdmitLocal() {
  try {
    GemmExAdmitStats& stats = GemmExAdmitStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local;
    RebuildGemmExSummaryLocked(&stats);
  } catch (...) {
  }
}

}  // namespace cublas
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_GEMM_EX_ADMIT_STATS_H_