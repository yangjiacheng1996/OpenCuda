// OpenCuda · cuBLAS · host↔device 拷贝助手家族（16 符号）的准入/执行计数（纯观测）
//
// 任务：T-cublas-hostcopy-family · SA-0110
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0110 给 16 个 legacy host↔device 拷贝助手（cublasGet/SetMatrix{,_Async,
//   _Async_64,_64} 与 cublasGet/SetVector 同 4 变体）加强定义：本地路径 =
//   组合官方拷贝引擎（cudaMemcpy2D / cudaMemcpy2DAsync，经转发层解析到官方
//   改名副本）实现 strided/2D 语义；准入不通过或本地拷贝失败 → 转发官方 +
//   原因计数。与 SA-0097（GemmEx 准入计数）同款动机：「为什么没走本地路径」
//   只能推断为准入转发、无法定位是哪条判据拒的 → 每条判据一个计数器。
//
//   ⚠️ 与 SA-0097/0105 的 cublas_gemm_ex_admit_stats.h **故意分开**：
//   SA-0111 在并行批里可能追加那个头文件（只追加契约），本批不碰共享文件、
//   自带计数体 → 两批互不干扰（任务书红线 B「新文件承载」）。
//
// ── 红线（本批只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响** 16 个符号的准入判定、转发行为与返回值；
//   * 每条判据一个计数器：**拒绝即对应计数 +1，放行不计**（准入通过单独计入
//     local_count 作分母）；本地拷贝失败（copy_failed）是「准入通过之后的
//     静默转发分支」—— 它不是准入拒绝，但同为「没走成本地结果」的分支，
//     列进来归因才完整（与 SA-0097 的 launch_no_context 同性质）。
//
// ── 枚举的稳定性（对外契约，与 cublas_gemm_ex_admit_stats.h 同款）──────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 kHostCopyRejectReasonCount 之前；
//   * 外部工具用 opencuda_cublas_hostcopy_reject_count(int) 按数值取计数，
//     用 opencuda_cublas_hostcopy_reject_summary() 拿「名字=数值」的一行摘要。
//
// ── 枚举顺序 = 检查顺序（首个拒绝即计数，短路语义）────────────────────────────
//
//   向量族（Get/SetVector{,_Async,_Async_64,_64}）的检查顺序：
//     null_pointer → negative_shape → elem_size → inc → overflow
//   矩阵族（Get/SetMatrix 同 4 变体）的检查顺序：
//     null_pointer → negative_shape → elem_size → leading_dim → overflow
//   两族共用前三条与 overflow；inc 是向量族特有、leading_dim 是矩阵族特有
//   （枚举里 inc 排在 leading_dim 前 = 文件里向量族先出现）。
//   零维度（n==0 / rows==0 / cols==0）**不是拒绝** —— 是本地空操作（直接
//   SUCCESS，不碰官方；官方对零维度同样返回 SUCCESS 已由独立进程探针实证，
//   见 docs/reports/surface/SA-0110.md §探针）。
//   copy_failed 发生在准入**之后**（本地 cudaMemcpy2D(Async) 返回错误 →
//   计数 + 转发放行），永远排在最后。

#ifndef OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_HOST_COPY_STATS_H_
#define OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_HOST_COPY_STATS_H_

#include <mutex>
#include <string>

namespace opencuda {
namespace cublas {

// 哨兵：「还没记下任何原因」（准入通过或外部传错）。
constexpr int kHostCopyRejectNone = -1;

// 准入/执行计数原因（顺序 = 检查顺序；只追加不改动 —— 见文件头）。
enum HostCopyRejectReason {
  // ── 空指针类（交给官方：官方对 NULL 数据指针的行为由官方定义，可能报错
  //    也可能段错误 → 必须转发，官方自己面对那些输入）─────────────────────────
  kHostCopyRejectNullPointer = 0,  // src / dst 任一为 nullptr

  // ── 形状（负维度：官方语义无公开文档依据 → 转发，不猜）──────────────────────
  kHostCopyRejectNegativeShape,    // n < 0（向量）或 rows < 0 / cols < 0（矩阵）

  // ── 元素尺寸（elemSize < 1：0 字节元素是病态输入，官方行为未文档化 → 转发）──
  kHostCopyRejectElemSize,         // elemSize < 1

  // ── 步长 / 前导维（本地组合原语表达不了或官方要求不满足 → 转发）─────────────
  kHostCopyRejectInc,              // （向量）incx < 1 或 incy < 1
                                   //   （cudaMemcpy2D 的 pitch ≥ width 约束要求
                                   //     inc ≥ 1；inc ≤ 0 的官方语义未文档化 → 不猜）
  kHostCopyRejectLeadingDim,       // （矩阵）lda < rows 或 ldb < rows
                                   //   （列主序紧排要求 ld ≥ rows；cudaMemcpy2D
                                   //     同样要求 pitch ≥ width）

  // ── 算术溢出（pitch/width/span 的 int64 乘法/加法溢出 → 转发）───────────────
  kHostCopyRejectOverflow,         // 任一中间量溢出 int64（_64 变体的大维度）

  // ── 准入**通过之后**的静默转发分支（不是准入拒绝，列进来归因才完整）──────────
  kHostCopyRejectCopyFailed,       // 本地 cudaMemcpy2D(Async) 返回错误 → 计数 +
                                   //   转发（纯拷贝幂等：官方重做同一拷贝逐位安全；
                                   //   官方对同一错误的返回码原样透传，不伪造映射）

  // 哨兵 = 原因总数（新原因加在这一行**之前**，数值只追加不改动）。
  kHostCopyRejectReasonCount,
};

// 原因名（与枚举同序；索引 = 枚举值）。越界返回 "unknown"。
inline const char* HostCopyRejectReasonName(int reason) {
  static const char* const kNames[] = {
      "null_pointer",
      "negative_shape",
      "elem_size",
      "inc",
      "leading_dim",
      "overflow",
      "copy_failed",
  };
  if (reason < 0 || reason >= kHostCopyRejectReasonCount) {
    return "unknown";
  }
  return kNames[reason];
}

// ── 计数体（SA-0097 同款形态：堆上单例 + 互斥量）──────────────────────────────
//
// 堆上单例避免静态析构顺序问题；互斥量保证多线程框架下计数不撕裂。
// inline + 函数内 static → 整个产物唯一一份。

struct HostCopyStats {
  std::mutex mutex;
  unsigned long long reject[kHostCopyRejectReasonCount] = {};
  unsigned long long local = 0;  // 准入通过（含零维度空操作）的次数
  std::string summary;           // 「name=count;...;local=N」一行摘要（缓存）
};

inline HostCopyStats& HostCopyStatsRef() {
  static HostCopyStats* stats = new HostCopyStats();
  return *stats;
}

// 重建摘要（调用方必须持锁）。
inline void RebuildHostCopySummaryLocked(HostCopyStats* stats) {
  std::string out;
  for (int reason = 0; reason < kHostCopyRejectReasonCount; ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += HostCopyRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[reason]);
  }
  out += ";local=";
  out += std::to_string(stats->local);
  stats->summary = std::move(out);
}

// 记一次拒绝（reason 越界则丢弃 —— 防御，正常路径不会越界）。
// 任何异常都不许影响拷贝入口的行为。
inline void NoteHostCopyReject(int reason) {
  if (reason < 0 || reason >= kHostCopyRejectReasonCount) {
    return;
  }
  try {
    HostCopyStats& stats = HostCopyStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[reason];
    RebuildHostCopySummaryLocked(&stats);
  } catch (...) {
  }
}

// 记一次准入通过（进入本地路径：真拷贝或零维度空操作）。任何异常都不许影响行为。
inline void NoteHostCopyLocal() {
  try {
    HostCopyStats& stats = HostCopyStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local;
    RebuildHostCopySummaryLocked(&stats);
  } catch (...) {
  }
}

}  // namespace cublas
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_HOST_COPY_STATS_H_
