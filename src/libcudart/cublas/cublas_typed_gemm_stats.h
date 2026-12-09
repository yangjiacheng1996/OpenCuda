// OpenCuda · cuBLAS · typed GEMM 族（S/D/C/Z × base/v2/_64/Batched/Strided/Grouped/Ex/3m）
// 准入（admission）拒绝的 per-reason 计数（纯观测 · SA-0115）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0115 给 typed GEMM 全家族 44 符号加强定义（cublas_typed_gemm_*.cc）：
//   本地路径 = 既有 fp32 内核（LaunchGemmFp32）+ 新 fp64 内核（LaunchGemmFp64）
//   + 新复数内核（LaunchGemmCplx32 / LaunchGemmZcplx64）+ 3m 编排
//   （deinterleave + 3 实数 GEMM + combine）；其余转发官方。与 SA-0097/0105/
//   0111/0112/0113 同款动机：「自研路径为什么没被走到」只能推断为准入转发、
//   无法定位是哪条判据拒的 → 每条判据一个计数器。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响** typed GEMM 族的准入判定、转发行为与返回值；
//   * 每条判据一个计数器：拒绝即对应计数 +1，放行不计（准入通过单独计入 local；
//     S/D/C/Z 四型各一个 local 计数 + 3m 两个子计数 —— 单测的路由证明）。
//
// ── 枚举的稳定性（对外契约，与 cublas_rot_stats.h 同款）─────────────────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 kTypedGemmRejectReasonCount 之前；
//   * 外部工具用 opencuda_cublas_typedgemm_reject_count(int) 按数值取计数，
//     用 opencuda_cublas_typedgemm_reject_summary() 拿「名字=数值」的一行摘要。
//
// ── 枚举顺序 = 检查顺序（首个拒绝即计数，短路语义）──────────────────────────────
//
//   null_handle → null_pointer → type → compute_type → trans_a → trans_b →
//   shape_mnk → pointer_mode → leading_dim → dim_too_large → batch_count →
//   stride → device_array → group_shape → v1_base_ep → launch_no_context →
//   driver_launch
//
//   ⚠ launch_no_context / driver_launch 不是「准入拒绝」而是「本地路径的静默分支 /
//   执行失败」：driver_launch 可能已部分入队 → 绝不转发。列进同一套计数器只为
//   归因完整（与 cublas_rot_stats.h 同款论证）。
//
// ── 官方行为锚点（2026-12-09/10 实测，~/sa0115/probe/）─────────────────────────
//
//   * SgemmEx/CgemmEx **无** computeType/algo 参数（比 GemmEx 少两个）；准入面 =
//     Atype==Btype==Ctype ∈ {R_32F}（S）/ {C_32F}（C）。⚠ SgemmEx 对 R_16F/R_16BF
//     回 rc=0 但**输出是垃圾**（ex 探针实证：rc=0 ≠ 支持，SA-0114 坑#8 同款）→
//     非准入类型一律转发（官方自己面对）。
//   * Cgemm_v2/Cgemm3m/Zgemm_v2/Zgemm3m 的 alpha/beta 是**复数**指针
//     （cuComplex*/cuDoubleComplex* —— CUDA 13 cublas_api.h 实证 + 值级实证：
//     虚部非零标量下输出随虚部变化）。
//   * cublasSgemm（V1 base，fp32）官方**不是标准 GEMM**（base_v1 探针：5×4×6
//     与参考差 17.3；1×1×1 与 alpha/beta 语义正确；'t' 语义异常；确定性成立）
//     → **EP 转发**（v1_base_ep 计数），官方自己面对。D/C/Z 的 V1 base 实测正确
//     （NN + 't' 逐位/容差钉死）→ 本地路径（trans 字符集 {'n','N','t','T'}）。
//   * batchCount=0 / m=0 / group_size=0：官方 rc=0 no-op（健康）→ 转发（语义由官方定义）。
//   * Batched Aarray=NULL：官方 rc=7 INVALID_VALUE（安全）；条目 NULL：rc=0（奇特性）
//     → 都转发。Grouped Aarray=NULL：rc=0（奇特性）→ 转发。
//   * 负 stride：官方 rc=0 且按 base+i*stride 正确计算（逐 op 实证）—— 但沿
//     SA-0021/0105 先例**转发**（与已 T 的 SgemmStridedBatched 行为一致；
//     本地支持留待后续批次，不在本批扩面）。
//   * Cgemm3mEx 的 8 个 computeType（68/74/75/77/64/70/69/78）对 C_32F 输入
//     **全部**与 Cgemm3m 逐位一致（ex 探针）—— 但沿 GemmEx 先例只准入
//     COMPUTE_32F，其余转发（保守；忠实性不受影响）。

#ifndef OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_TYPED_GEMM_STATS_H_
#define OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_TYPED_GEMM_STATS_H_

#include <mutex>
#include <string>

namespace opencuda {
namespace cublas {

// 哨兵：「还没记下任何原因」（准入通过或外部传错）。
constexpr int kTypedGemmRejectNone = -1;

// 准入拒绝原因（顺序 = 检查顺序；只追加不改动 —— 见文件头）。
enum TypedGemmRejectReason {
  // ── 空指针类（交给官方：官方对 NULL handle 回 NOT_INITIALIZED、对 NULL 数据
  //    指针/数组的行为由官方定义（实测 rc=7 或 rc=0 奇特性）→ 必须转发）──────────
  kTypedGemmRejectNullHandle = 0,  // handle == nullptr（V2/_64/Batched/... 有 handle）
  kTypedGemmRejectNullPointer,     // alpha / beta / A / B / C / 指针数组 任一为 nullptr

  // ── 类型 / 计算（Ex / 3mEx 特有判据；typed 符号无类型参数）────────────────────
  kTypedGemmRejectType,            // Atype/Btype/Ctype 非「一致且 ∈ 准入集」
  kTypedGemmRejectComputeType,     // 3mEx computeType != CUBLAS_COMPUTE_32F

  // ── 转置 / 形状（本地内核只支持 N/T；零维度语义由官方定义 → 转发）─────────────
  kTypedGemmRejectTransA,          // transa ∉ {N,T}（V2）/ {'n','N','t','T'}（V1）
  kTypedGemmRejectTransB,          // transb 同上
  kTypedGemmRejectShapeMnk,        // m <= 0 或 n <= 0 或 k <= 0

  // ── pointer mode / ld / 尺寸上限 ───────────────────────────────────────────────
  kTypedGemmRejectPointerMode,     // pointer mode != HOST，或公开 getter 读失败
  kTypedGemmRejectLeadingDim,      // lda/ldb/ldc 小于该布局的行/列数
  kTypedGemmRejectDimTooLarge,     // m/n/k/lda/ldb/ldc 超过 INT32_MAX（_64 范围检查）

  // ── 批量 / 步长 / 设备数组 / 分组（批量家族判据，与 SA-0105 同款语义）──────────
  kTypedGemmRejectBatchCount,      // batchCount / group_count <= 0 或 > INT32_MAX
  kTypedGemmRejectStride,          // stride < 0，或批次偏移（含 ×元素大小）溢出
  kTypedGemmRejectDeviceArray,     // 设备指针数组读不回 / 条目空 / 流捕获中 /
                                   //   3m 临时缓冲分配失败（本地路径需要主机侧设备
                                   //   协作而拿不到 → 转发，官方自己在设备上处理）
  kTypedGemmRejectGroupShape,      // Grouped 某组的 trans/维度/ld/group_size 不合法

  // ── V1 base 的 EP 出口（cublasSgemm：官方行为非标准 GEMM，探针钉不死 → 转发）──
  kTypedGemmRejectV1BaseEp,        // cublasSgemm（V1 fp32）一律转发（EP）

  // ── 准入**通过之后**的静默分支 / 执行失败（不是准入拒绝，列进来归因才完整）──────
  kTypedGemmRejectLaunchNoContext,  // 启动器报「无当前上下文」→ 转发（一批都没启动）
  kTypedGemmRejectDriverLaunch,     // 内核启动失败（可能已部分入队 → 绝不转发）

  // ── 3m 变体的 EP 出口（SA-0115 层 ③ 的第一阶段裁决）────────────────────────────
  //   Cgemm3m{,_64} / Cgemm3mBatched{,_64} / Cgemm3mStridedBatched{,_64} /
  //   Cgemm3mEx{,_64} / Zgemm3m{,_64}（共 10 个）：**强定义存在但一律转发官方**。
  //   理由：3m = 3-multiply Karatsuba 编排（deinterleave + 3 实数 GEMM + combine +
  //   9 块临时设备缓冲的分配/释放/流定序）—— 数学结构公开、可自研，但执行面大、
  //   bug 面大（本批已在 4m 内核发现并修复一处 tile 装载 bug）；任务书 §六 预先声明
  //   「③ 超出能力 → 报告，PM 裁决 EP 或拆分，不硬做、不猜、不伪 T」。→ 本阶段 EP
  //   转发（忠实：官方行为是唯一真相）， Karatsuba 本地化留待 PM 派单的专注后续批次。
  //   ⚠ 这不是「钉不死」（dot/nrm2 那种官方内部序黑盒）—— 3m 数学已知；是「执行预算
  //   与风险」的主动裁决。报告见 docs/reports/surface/SA-0115.md。
  kTypedGemmReject3mEp,

  // ── SA-0116 追加（只追加不改动 —— 与枚举同序）───────────────────────────────
  //   3m 本地化的**缓冲分配失败**出口（红线 F）：9 块临时设备缓冲（cuMemAllocAsync）
  //   任一失败 / 尺寸溢出 → 释放已分配的（同 stream）→ **转发放行**（此时一个内核都
  //   还没启动，转发安全；官方自己在设备上处理）。⚠ 与 kTypedGemmRejectDeviceArray
  //   的注释（SA-0115 预留给「3m 缓冲分配失败」）相比，SA-0116 起 3m 的缓冲失败
  //   单独计这个原因（归因更清楚）；device_array 仍只计「设备指针数组读不回」等。
  kTypedGemmReject3mBufFail,

  // 哨兵 = 原因总数（新原因加在这一行**之前**，数值只追加不改动）。
  kTypedGemmRejectReasonCount,
};

// 原因名（与枚举同序；索引 = 枚举值）。越界返回 "unknown"。
inline const char* TypedGemmRejectReasonName(int reason) {
  static const char* const kNames[] = {
      "null_handle",
      "null_pointer",
      "type",
      "compute_type",
      "trans_a",
      "trans_b",
      "shape_mnk",
      "pointer_mode",
      "leading_dim",
      "dim_too_large",
      "batch_count",
      "stride",
      "device_array",
      "group_shape",
      "v1_base_ep",
      "launch_no_context",
      "driver_launch",
      // SA-0115 层 ③ 追加（只追加不改动 —— 与枚举同序）。
      "3m_ep",
      // SA-0116 追加（只追加不改动 —— 与枚举同序）。
      "3m_buf_fail",
  };
  if (reason < 0 || reason >= kTypedGemmRejectReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

// ── 共享计数体（形态与 cublas_rot_stats.h 逐字同款）──────────────────────────────

struct TypedGemmStats {
  std::mutex mutex;
  unsigned long long reject[kTypedGemmRejectReasonCount] = {};
  unsigned long long local = 0;      // 准入通过、进入本地路径的总次数
  unsigned long long s_local = 0;    // 其中 S 族（fp32，含 SgemmEx）
  unsigned long long d_local = 0;    // 其中 D 族（fp64）
  unsigned long long c_local = 0;    // 其中 C 族（复数 fp32，含 CgemmEx）
  unsigned long long z_local = 0;    // 其中 Z 族（复数 fp64）
  unsigned long long c3m_local = 0;  // 其中 C 族 3m 变体（c_local 的子集）
  unsigned long long z3m_local = 0;  // 其中 Z 族 3m 变体（z_local 的子集）
  std::string summary;               // 「name=count;...;local=N」一行摘要（缓存）
};

inline TypedGemmStats& TypedGemmStatsRef() {
  static TypedGemmStats* stats = new TypedGemmStats();
  return *stats;
}

// 重建摘要（调用方必须持锁）。
inline void RebuildTypedGemmSummaryLocked(TypedGemmStats* stats) {
  std::string out;
  for (int reason = 0; reason < kTypedGemmRejectReasonCount; ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += TypedGemmRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[reason]);
  }
  out += ";local=";
  out += std::to_string(stats->local);
  stats->summary = std::move(out);
}

// 记一次准入拒绝（reason 越界则丢弃 —— 防御，正常路径不会越界）。
// 任何异常都不许影响 typed GEMM 入口的行为。
inline void NoteTypedGemmReject(int reason) {
  if (reason < 0 || reason >= kTypedGemmRejectReasonCount) {
    return;
  }
  try {
    TypedGemmStats& stats = TypedGemmStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[reason];
    RebuildTypedGemmSummaryLocked(&stats);
  } catch (...) {
  }
}

// 族标识（local 计数分族）。
enum TypedGemmFamily {
  kTypedGemmFamS = 0,
  kTypedGemmFamD,
  kTypedGemmFamC,
  kTypedGemmFamZ,
  kTypedGemmFamC3m,  // C 族 3m（同时计入 c_local 与 c3m_local）
  kTypedGemmFamZ3m,  // Z 族 3m（同时计入 z_local 与 z3m_local）
};

// 记一次准入通过（family 分族；local = 各族之和）。任何异常都不许影响行为。
inline void NoteTypedGemmLocal(int family) {
  try {
    TypedGemmStats& stats = TypedGemmStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local;
    switch (family) {
      case kTypedGemmFamS: ++stats.s_local; break;
      case kTypedGemmFamD: ++stats.d_local; break;
      case kTypedGemmFamC: ++stats.c_local; break;
      case kTypedGemmFamZ: ++stats.z_local; break;
      case kTypedGemmFamC3m:
        ++stats.c_local;
        ++stats.c3m_local;
        break;
      case kTypedGemmFamZ3m:
        ++stats.z_local;
        ++stats.z3m_local;
        break;
      default: break;
    }
    RebuildTypedGemmSummaryLocked(&stats);
  } catch (...) {
  }
}

}  // namespace cublas
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_TYPED_GEMM_STATS_H_