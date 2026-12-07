// OpenCuda · cuBLAS · 经典 GEMM 的**混合精度**入口（自研半精度内核优先，不支持则原样转发）
//
// 任务：T-cublas-gemmex-half-admit · SA-0097
//
// ── 本文件负责的符号 ────────────────────────────────────────────────────────
//
//   cublasGemmEx —— 经典 cuBLAS 的混合精度 GEMM（A/B/C 各自指定 cudaDataType，
//                  computeType 指定累加类型）。本批只接管 **fp16/bf16 三类型一致
//                  + COMPUTE_32F + 库自选 algo 哨兵 + HOST + alpha=1/beta=0 +
//                  (N/T) 转置 + 列主序紧 ld** 的组合（= torch 无 bias GEMM 的
//                  真实派发面），路由到 SA-0094 的 LaunchGemmHalf/Bf16
//                  （bias=nullptr 无 bias 路径）。其余一律**原样转发**官方。
//
// ── 为什么是这个面（trace 先行 + 直探实证，证据锚点）─────────────────────────
//
//   * trace（~/sa0097/trace/trace_table.md）：Qwen2.5-1.5B fp16 实跑 10 prompt，
//     无 bias GEMM **100% 走 cublasGemmEx**（28024 次），且全部是同一组合
//     (T,N) / R_16F×3 / COMPUTE_32F / **algo=CUBLAS_GEMM_DEFAULT_TENSOR_OP(99)** /
//     HOST / lda==k,ldb==k,ldc==m / C==D。GemmEx_64 / StridedBatchedEx /
//     BatchedEx / Sgemm_v2 均 **0 次**（attention 走 SDPA 原生，不经 cublas 批量）。
//   * SA-0094：我们的 WMMA 内核（fp32 累加）vs 官方 fp16 GEMM 在 60 形状面
//     既有档位内（290/320；30 跑超档已归因 = 官方 split-K vs 我们顺序 K 的
//     累加阶差 × 输出量化边界，三方对照两侧都正确）。
//   * 本批 GemmEx 直探（~/sa0097/probe/）：官方 cublasGemmEx(**99**) vs 我们内核，
//     trace 全部 40 个 distinct (m,n,k) × {fp16,bf16} = **80/80 既有档位内、
//     74/80 逐位一致、trace-count 加权 100%** → 把 SA-0094 的「LtMatmul 入口已验证」
//     补成「GemmEx(99) 入口也实证档位内」。
//   * PM 2026-12-07 批准选项 A：algo 准入面 = {-1, 99}（两「库自选」哨兵同类；
//     钉死算法 0..23 / 100..115 / AUTOTUNE(999) 仍转发）。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D，pip 落位 nvidia/cu13/lib）：libcublas.so.13 导出 cublasGemmEx
// （T，版本节点 @@libcublas.so.13）；libcublasLt.so.13 **不**导出它。
// → 库标识必须是 "cublas"（转发层按库标识找官方 soname）。
//
// ── 列主序约定（与 cublasSgemm_v2 逐字一致）──────────────────────────────────
//
// 经典 API 恒定列主序：C = alpha·op(A)·op(B) + beta·C，
//   A: transa==N → m×k (lda≥m)；transa==T → k×m (lda≥k)
//   B: transb==N → k×n (ldb≥k)；transb==T → n×k (ldb≥n)
//   C: m×n (ldc≥m)；列主序线性下标 = 行 + 列*ld。
// → 我们给内核的 row_major_a/b/c/d **全部为 false**；C 与 D 同指针（in-place）。
//
// ── handle 怎么用（红线：绝不解引用官方的不透明结构体）──────────────────────
//
// 只用公开 getter：当前 stream ← cublasGetStream_v2；pointer mode ←
// cublasGetPointerMode_v2（经转发层解析，落到同一份官方改名副本）。
// pointer mode != HOST → alpha/beta 指向设备内存 → 解引用非法 → 转发。
//
// ── 签名陷阱（cublas_api.h 的 5 个 static inline 重载）───────────────────────
//
// cublas_api.h 里 cublasGemmEx 既有 extern "C" 声明（cublasComputeType_t
// computeType，.so 导出的就是它），又有 5 个同名 static inline 重载
// （cudaDataType computeType 旧原型，C++ 专用）→ decltype(&::cublasGemmEx)
// **二义** → 编译失败（gen_forwarders.py §277–385 实测记录）。
// → 兜底转发用**显式 typedef**（GemmExFn，照抄生成的弱桩同款写法），
//   **不用** OPENCUDA_FORWARD_LIBRARY 宏（它展开成 decltype(&::sym)）。
// → 强定义签名以 extern "C" 声明为准、**写在一行里**（gen_forwarders.py 的
//   自动扫描要认出它是「已实现的强定义」→ 弱桩自动剔除该符号）。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// gen_forwarders.py 用正则按「行首完整定义形态」扫 src/libcudart/** 的强定义，
// 块注释里独占一行的完整签名会被误判 → 所以本文件**只用 // 行注释**，且
// **不在注释里写出任何符号的完整定义形态**（尤其别写 GemmEx_64 / StridedBatchedEx
// 等**本批不实现**的符号 —— 误判会让它们的弱桩被剔除 → 产物缺符号 → 框架起不来）。

#include <cublas_api.h>
#include <cuda.h>   // 只取 CUresult 枚举（不调用任何驱动函数）

#include <cstdint>
#include <mutex>
#include <string>

#include "forward/forward_dispatch.h"
#include "kernels/gemm_half_launcher.h"
#include "libcudart/cublas/cublas_gemm_ex_admit_stats.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

// ── 兜底转发的函数指针类型（**显式 typedef**，避开 decltype(&::cublasGemmEx)
//    的二义 —— 见文件头「签名陷阱」。逐字对齐官方 extern "C" 声明。）──────────
using GemmExFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                    cublasOperation_t, int, int, int,
                                    const void*, const void*, cudaDataType, int,
                                    const void*, cudaDataType, int, const void*,
                                    void*, cudaDataType, int,
                                    cublasComputeType_t, cublasGemmAlgo_t);

// ── 官方的两个公开 getter（不解引用官方的不透明结构体 —— §7.2 红线）──────────
using GetStreamFn = decltype(&::cublasGetStream_v2);
using GetPointerModeFn = decltype(&::cublasGetPointerMode_v2);

GetStreamFn ResolveGetStream() {
  return opencuda::forward::ResolveAs<GetStreamFn>("cublasGetStream_v2", "cublas");
}

GetPointerModeFn ResolveGetPointerMode() {
  return opencuda::forward::ResolveAs<GetPointerModeFn>("cublasGetPointerMode_v2",
                                                        "cublas");
}

// 驱动错误码 → cublasStatus_t（固定映射，不伪造成功）。与 cublas_sgemm_v2.cc /
// cublaslt_matmul_execute.cc 的同名映射逐条一致（ADR-003 §2.4）。
cublasStatus_t MapDriverErrorToCublasStatus(int driver_error) {
  switch (driver_error) {
    case CUDA_ERROR_INVALID_CONTEXT:
    case CUDA_ERROR_NOT_INITIALIZED:
    case CUDA_ERROR_DEINITIALIZED:
    case CUDA_ERROR_NO_DEVICE:
    case CUDA_ERROR_INVALID_DEVICE:
      return CUBLAS_STATUS_NOT_INITIALIZED;
    default:
      return CUBLAS_STATUS_EXECUTION_FAILED;
  }
}

// ── 准入拒绝的 per-reason 计数（SA-0092/0095 同款；纯观测，零行为变化）────────
//
// 形态与 cudnn 的 ConvStats / cublasLt 的 AdmitStats 一致：堆上单例 + 互斥量
// （避免静态析构顺序问题；多线程框架下不撕裂计数）。摘要字符串每次计数后重建。
struct GemmExAdmitStats {
  std::mutex mutex;
  unsigned long long reject[opencuda::cublas::kGemmExRejectReasonCount] = {};
  unsigned long long local = 0;  // 准入通过、进入本地启动路径的次数
  std::string summary;           // 「name=count;...;local=N」一行摘要（缓存）
};

GemmExAdmitStats& GemmExAdmitStatsRef() {
  static GemmExAdmitStats* stats = new GemmExAdmitStats();
  return *stats;
}

// 重建摘要（调用方必须持锁）。
void RebuildGemmExSummaryLocked(GemmExAdmitStats* stats) {
  std::string out;
  for (int reason = 0; reason < opencuda::cublas::kGemmExRejectReasonCount;
       ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += opencuda::cublas::GemmExRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[reason]);
  }
  out += ";local=";
  out += std::to_string(stats->local);
  stats->summary = std::move(out);
}

// 记一次准入拒绝（reason 越界则丢弃 —— 防御，正常路径不会越界）。
// 任何异常都不许影响 cublasGemmEx 的行为。
void NoteAdmitReject(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kGemmExRejectReasonCount) {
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
void NoteAdmitLocal() {
  try {
    GemmExAdmitStats& stats = GemmExAdmitStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local;
    RebuildGemmExSummaryLocked(&stats);
  } catch (...) {
  }
}

// 准入判断 + 组装本地半精度 GEMM 描述。
//
// 返回 false → 转发放行（官方自己处理那些输入）；每个拒绝点记对应 reason 计数
// （首个拒绝即计数 —— 短路语义，枚举顺序 = 检查顺序）。
bool TryBuildLocalProblem(cublasHandle_t handle, cublasOperation_t transa,
                          cublasOperation_t transb, int m, int n, int k,
                          const void* alpha, const void* a_ptr,
                          cudaDataType a_type, int lda, const void* b_ptr,
                          cudaDataType b_type, int ldb, const void* beta,
                          void* c_ptr, cudaDataType c_type, int ldc,
                          cublasComputeType_t compute_type,
                          cublasGemmAlgo_t algo,
                          opencuda::kernels::GemmHalfProblem* problem) {
  // ① handle 非空：官方对 NULL handle 返回 NOT_INITIALIZED 且不崩 → 交给官方。
  if (handle == nullptr) {
    NoteAdmitReject(opencuda::cublas::kGemmExRejectNullHandle);
    return false;
  }
  // ② 指针非空：官方自己面对那些输入（可能报错，也可能段错误）。
  if (alpha == nullptr || beta == nullptr || a_ptr == nullptr ||
      b_ptr == nullptr || c_ptr == nullptr) {
    NoteAdmitReject(opencuda::cublas::kGemmExRejectNullPointer);
    return false;
  }
  // ③ 类型：Atype==Btype==Ctype 且 ∈ {R_16F, R_16BF}（三类型一致；混合/fp32 转发
  //    —— 内核输出类型 = 输入类型，SA-0094 §9 只覆盖 fp16→fp16 / bf16→bf16）。
  if (!(a_type == b_type && b_type == c_type &&
        (a_type == CUDA_R_16F || a_type == CUDA_R_16BF))) {
    NoteAdmitReject(opencuda::cublas::kGemmExRejectType);
    return false;
  }
  // ④ computeType == COMPUTE_32F（fp32 累加 —— 红线 A；torch 就是这么发的）。
  if (compute_type != CUBLAS_COMPUTE_32F) {
    NoteAdmitReject(opencuda::cublas::kGemmExRejectComputeType);
    return false;
  }
  // ⑤ algo ∈ {DEFAULT(-1), DEFAULT_TENSOR_OP(99)}（两「库自选」哨兵，PM 批准）；
  //    钉死算法（0..23 / 100..115 / AUTOTUNE 999）有特定数值行为 → 转发。
  if (algo != CUBLAS_GEMM_DEFAULT && algo != CUBLAS_GEMM_DEFAULT_TENSOR_OP) {
    NoteAdmitReject(opencuda::cublas::kGemmExRejectAlgo);
    return false;
  }
  // ⑥⑦ 转置：只支持 N 与 T（CUBLAS_OP_C / CUBLAS_OP_CONJG 官方语义不同）。
  if (transa != CUBLAS_OP_N && transa != CUBLAS_OP_T) {
    NoteAdmitReject(opencuda::cublas::kGemmExRejectTransA);
    return false;
  }
  if (transb != CUBLAS_OP_N && transb != CUBLAS_OP_T) {
    NoteAdmitReject(opencuda::cublas::kGemmExRejectTransB);
    return false;
  }
  // ⑧ 维度必须为正（零维度的语义由官方定义 → 转发）。
  if (m <= 0 || n <= 0 || k <= 0) {
    NoteAdmitReject(opencuda::cublas::kGemmExRejectShapeMnk);
    return false;
  }
  // ⑨ pointer mode 必须是 HOST（否则 alpha/beta 指向设备内存，不能解引用）。
  GetPointerModeFn get_pointer_mode = ResolveGetPointerMode();
  if (get_pointer_mode == nullptr) {
    NoteAdmitReject(opencuda::cublas::kGemmExRejectPointerMode);
    return false;
  }
  cublasPointerMode_t pointer_mode = CUBLAS_POINTER_MODE_DEVICE;
  if (get_pointer_mode(handle, &pointer_mode) != CUBLAS_STATUS_SUCCESS) {
    NoteAdmitReject(opencuda::cublas::kGemmExRejectPointerMode);
    return false;
  }
  if (pointer_mode != CUBLAS_POINTER_MODE_HOST) {
    NoteAdmitReject(opencuda::cublas::kGemmExRejectPointerMode);
    return false;
  }
  // ⑩ alpha==1.0 && beta==0.0（HOST 已确认 → 解引用安全；computeType=32F →
  //    alpha/beta 是 host float*。torch mm 语义；非 1/0 → 转发）。
  const float alpha_val = *static_cast<const float*>(alpha);
  const float beta_val = *static_cast<const float*>(beta);
  if (alpha_val != 1.0f || beta_val != 0.0f) {
    NoteAdmitReject(opencuda::cublas::kGemmExRejectAlphaBeta);
    return false;
  }
  // ⑪ leading dimension 是否够用（存储矩阵的行数，经典 API 列主序）。
  const int a_rows = (transa == CUBLAS_OP_N) ? m : k;
  const int b_rows = (transb == CUBLAS_OP_N) ? k : n;
  if (lda < a_rows || ldb < b_rows || ldc < m) {
    NoteAdmitReject(opencuda::cublas::kGemmExRejectLeadingDim);
    return false;
  }
  // ⑫ 尺寸上限：内核参数是 int32（用 int64 中转，避免 -Wtype-limits 把恒假当告警；
  //    把「内核参数是 int32」这条前提钉在代码里 —— 将来签名换 int64 会立刻拦住）。
  constexpr int64_t kMaxDimension = 2147483647;
  const int64_t m64 = static_cast<int64_t>(m);
  const int64_t n64 = static_cast<int64_t>(n);
  const int64_t k64 = static_cast<int64_t>(k);
  const int64_t lda64 = static_cast<int64_t>(lda);
  const int64_t ldb64 = static_cast<int64_t>(ldb);
  const int64_t ldc64 = static_cast<int64_t>(ldc);
  if (m64 > kMaxDimension || n64 > kMaxDimension || k64 > kMaxDimension ||
      lda64 > kMaxDimension || ldb64 > kMaxDimension ||
      ldc64 > kMaxDimension) {
    NoteAdmitReject(opencuda::cublas::kGemmExRejectDimTooLarge);
    return false;
  }

  // ── 组装（列主序：row_major_* 全部 false；无 bias；C==D in-place）────────────
  problem->a = a_ptr;
  problem->b = b_ptr;
  problem->c = c_ptr;
  problem->d = c_ptr;   // 经典 GemmEx 是 in-place（C 既是输入也是输出；beta=0 → 不读）
  problem->m = m;
  problem->n = n;
  problem->k = k;
  problem->lda = lda;
  problem->ldb = ldb;
  problem->ldc = ldc;
  problem->ldd = ldc;   // C 与 D 同指针 → ldd 必须与 ldc 相同
  problem->trans_a = (transa == CUBLAS_OP_T);
  problem->trans_b = (transb == CUBLAS_OP_T);
  problem->row_major_a = false;
  problem->row_major_b = false;
  problem->row_major_c = false;
  problem->row_major_d = false;
  problem->alpha = alpha_val;
  problem->beta = beta_val;
  problem->bias = nullptr;   // 无 bias（经典 GemmEx 无 bias epilogue；本批的面）
  return true;
}

}  // namespace

// 执行一次混合精度 GEMM：C = alpha·op(A)·op(B) + beta·C（列主序）。
//
// 分派顺序：
//   1. 准入判断（handle/指针/类型/compute/algo/转置/维度/pointer mode/alpha·beta/
//      ld/尺寸）→ 不满足就转发（每个拒绝点记对应 reason 计数）；
//   2. 满足 → 调自研半精度内核启动器（fp16→LaunchGemmHalf，bf16→LaunchGemmBf16；
//      stream 取自官方的公开 getter）；
//   3. 启动器返回 0 → SUCCESS；返回驱动错误 → 映射成真实的 cublasStatus_t；
//      返回「无当前上下文」→ 记 launch_no_context 并转发放行。
//
// ⚠️ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cublasStatus_t cublasGemmEx(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const void* alpha, const void* A, cudaDataType Atype, int lda, const void* B, cudaDataType Btype, int ldb, const void* beta, void* C, cudaDataType Ctype, int ldc, cublasComputeType_t computeType, cublasGemmAlgo_t algo) {
  opencuda::kernels::GemmHalfProblem problem;
  if (TryBuildLocalProblem(handle, transa, transb, m, n, k, alpha, A, Atype, lda,
                           B, Btype, ldb, beta, C, Ctype, ldc, computeType, algo,
                           &problem)) {
    NoteAdmitLocal();   // 准入通过（之后启动成不成就绪由 launch 计数 / launch_no_context 回答）
    // 当前 stream：走公开 getter，不解引用 handle（§7.2 红线）。读不到 → 转发放行。
    GetStreamFn get_stream = ResolveGetStream();
    if (get_stream != nullptr) {
      cudaStream_t stream = nullptr;
      if (get_stream(handle, &stream) == CUBLAS_STATUS_SUCCESS) {
        problem.stream = reinterpret_cast<void*>(stream);
        // 三类型一致（TryBuildLocalProblem 已保证 Atype∈{R_16F,R_16BF}）→ 分核。
        const int rc = (Atype == CUDA_R_16BF)
                           ? opencuda::kernels::LaunchGemmBf16(problem)
                           : opencuda::kernels::LaunchGemmHalf(problem);
        if (rc == 0) {
          // 本地路径要手动打点（转发层即探针，§6.2）。
          opencuda::forward::RecordCall("cublas", "cublasGemmEx", /*forwarded=*/false);
          return CUBLAS_STATUS_SUCCESS;
        }
        if (rc != opencuda::kernels::kGemmNoContext) {
          // 驱动错误绝不吞掉：映射成真实的 cublasStatus_t，不伪造成功。
          opencuda::forward::RecordCall("cublas", "cublasGemmEx", /*forwarded=*/false);
          return MapDriverErrorToCublasStatus(rc);
        }
        // 没有当前上下文 → 记归因 + 转发放行。
        NoteAdmitReject(opencuda::cublas::kGemmExRejectLaunchNoContext);
      }
    }
  }
  // 转发放行（参数与返回值原样透传，§5.3「不要伪造成功」）。
  // ⚠️ 用显式 typedef（GemmExFn），不用 OPENCUDA_FORWARD_LIBRARY 宏 —— 后者展开成
  //    decltype(&::cublasGemmEx)，对 cublasGemmEx 二义（见文件头「签名陷阱」）。
  return opencuda::forward::ForwardCallInLibrary<GemmExFn>(
      "cublas", "cublasGemmEx", handle, transa, transb, m, n, k, alpha, A, Atype,
      lda, B, Btype, ldb, beta, C, Ctype, ldc, computeType, algo);
}

// ── 对外观测钩子（SA-0092/0095 同款；opencuda_cublas_* → 被版本脚本导出；
//    零行为变化：只读计数，绝不影响准入判定、转发行为与返回值）──────────────────

// 某个准入拒绝原因的累计次数。reason 取 cublas_gemm_ex_admit_stats.h 的枚举值；
// 越界（负数或 >= kGemmExRejectReasonCount）返回 0。
extern "C" unsigned long long opencuda_cublas_gemmex_admit_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kGemmExRejectReasonCount) {
    return 0;
  }
  GemmExAdmitStats& stats = GemmExAdmitStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}

// 准入通过（进入本地启动路径）的累计次数 —— 拒绝计数的分母。
extern "C" unsigned long long opencuda_cublas_gemmex_admit_local_count(void) {
  GemmExAdmitStats& stats = GemmExAdmitStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local;
}

// 一行摘要（「name=count;...;name=count;local=N」，全部原因按枚举顺序）。
// 返回内部缓冲的指针：调用方不得保存，也不得跨线程使用（下一次计数会覆盖它）。
extern "C" const char* opencuda_cublas_gemmex_admit_reject_summary(void) {
  GemmExAdmitStats& stats = GemmExAdmitStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}

// 清空全部准入计数与摘要（单测/差分每个用例开始前调用，保证互不干扰）。
extern "C" void opencuda_cublas_gemmex_admit_reset_stats(void) {
  GemmExAdmitStats& stats = GemmExAdmitStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kGemmExRejectReasonCount;
       ++reason) {
    stats.reject[reason] = 0;
  }
  stats.local = 0;
  stats.summary.clear();
}