// OpenCuda · cuBLAS · 经典 **GEMV** 入口（自研内核优先，不支持则原样转发）
//
// 任务：T-m2-classic-gemm-more · SA-0021
//
// ── 本文件负责的符号 ────────────────────────────────────────────────────────
//
//   cublasSgemv_v2 —— 经典 cuBLAS 的单精度 GEMV（fp32 · **列主序**）
//
// ── 为什么这个符号重要 ─────────────────────────────────────────────────────
//
// LLM 自回归解码的**每一步**都要算一次「瘦矩阵 × 向量」（权重矩阵 × 当前 token
// 的隐状态）—— 那是 m 很大、k 很大、n = 1 的 GEMM。
// 经典 API 里它的名字就是 GEMV（BLAS 的 level-2 家族）。
//
// ⚠️ **必须用带 _v2 的那个**：与 cublasSgemm 一样，.so 里那个无后缀的
//    cublasSgemv 是**旧原型**（SA-0015 实测的同款陷阱）→ 本项目只实现 _v2。
//
// ── 语义（**官方实测**，不是照抄文档 —— 见下面「实测出来的反直觉行为」）────
//
//   y = alpha * op(A) * x + beta * y
//
//   **A 在两种 trans 下都是 m×n 的列主序矩阵（lda ≥ m）**，
//   区别只在「谁是归约维、谁是输出维」：
//
//     trans == N → y[i] = alpha * sum_{j<n} A(i,j) * x[j] + beta * y[i]
//                    i ∈ [0, m)   （x 长度 n，y 长度 m）
//     trans == T → y[j] = alpha * sum_{i<m} A(i,j) * x[i] + beta * y[j]
//                    j ∈ [0, n)   （x 长度 m，y 长度 n）
//
// ── ⚠️ 实测出来的反直觉行为（CUDA 13.0 · RTX 4070 Laptop · 官方改名副本）──
//
// **trans == T 时，m 与 n 的角色是「互换」的** —— 这一点与直觉相反，
// 而且**不能**靠猜，必须实测（AGENTS.md §11.4 第 3 级）。
//
// 实测方法：把整块缓冲填满（buf[q] = q+1）、x 也填满（x[p] = p+1），
// 再把两种可能的解释的预测值算出来对比。实测结果：
//
//   m=5 n=3 lda=7 trans=T → y = [55, 160, 265, 0, 0]
//       ├ 「归约 m 项、输出 n 项」 → 预测 [55, 160, 265, 370, 475] ✓ 命中
//       └ 「归约 n 项、输出 m 项」 → 预测 [14, 56, 98, 140, 182]  ✗
//   m=3 n=5 lda=7 trans=T → y = [14, 56, 98, 140, 182]
//       └ 「归约 m=3 项、输出 n=5 项」 ✓ 命中（y 写了 **5** 个元素 → y 长度 = n）
//
// **lda 的下限也是 m，不是 n**（两种 trans 都一样）：
//
//   m=4 n=3 lda=3 trans=T → CUBLAS_STATUS_INVALID_VALUE(7)（若按 n=3 应当合法）
//   m=3 n=4 lda=3 trans=T → SUCCESS（若按 n=4 应当非法）
//
// → 所以 **A 在两种 trans 下都是 m×n、lda ≥ m**；trans 只决定「转不转」。
//
// ⚠️ **这直接影响调用方**：trans == T 时官方写的是 **n** 个 y、读的是 **m** 个 x。
//    若调用方按「y 长度 m」分配，官方会少写几个；按「y 长度 n」分配才是对的。
//
// ── 实现方式：当成「n = 1 的 GEMM」 ────────────────────────────────────────
//
//   trans == N → m_gemm = m、k_gemm = n、trans_a = false
//   trans == T → m_gemm = n、k_gemm = m、trans_a = true
//   两种情况都是：n_gemm = 1、trans_b = false
//                 A_gemm = A（lda 不变）、B_gemm = x（ldb = 1）
//                 C_gemm = D_gemm = y（ldc = ldd = 1）
//
// 为什么这个映射是对的（逐字推导，别凭直觉）：
//
//   * B_gemm 是 k_gemm × n_gemm = k×1 的列主序矩阵，ld = 1
//     → 元素 (p, 0) 的线性下标 = 0 * 1 + p = p → B_gemm[p] = x[p]
//       （归约长度 = k_gemm = x 的长度 ✓）；
//   * C_gemm / D_gemm 是 m_gemm×1 的列主序矩阵，ld = 1
//     → 元素 (i, 0) 的线性下标 = 0 * 1 + i = i → 就是 y[i]（长度 = m_gemm ✓）；
//   * A_gemm：trans == N 时 trans_a = false → A 存成 m_gemm×k_gemm = m×n（lda ≥ m ✓）；
//     trans == T 时 trans_a = true  → A 存成 k_gemm×m_gemm = m×n（lda ≥ k_gemm = m ✓）
//     → **两种情况的 lda 下限都是 m**，与官方实测一致 ✓。
//
// ⚠️ **incx / incy 只支持 == 1**：带步长的向量（incx = 2）要另一个内核，
//    **不要**用「每隔 incx 个取一个」的方式硬凑 —— 那会让 ldx 这类参数
//    语义走偏。incx / incy ≠ 1 → **转发放行**。
//
// ⚠️ **性能不是本轮的目标**：我们的 GEMM 内核是 128×128 的分块，
//    n = 1 时只有 1/64 的线程有用（正确，但浪费）。
//    性能是 M6 的独立议题（§7.1「不以性能超越官方为目标」）。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D，CUDA 13.0 的 libcublas.so.13）：
//
//   libcublas.so.13    导出 cublasSgemv_v2
//   libcublasLt.so.13  【不】导出它
//
// → 库标识是 "cublas"。
//
// ── handle、准入、错误处理 —— 与 SA-0020 **完全一致** ─────────────────────
//
//  * 只用**公开 getter**：cublasGetStream_v2（取流）、
//    cublasGetPointerMode_v2（pointer mode ≠ HOST → 转发放行）；
//  * 准入不满足 → **原样转发**（官方对 NULL handle 返回 NOT_INITIALIZED(1)、
//    NULL 矩阵返回 INVALID_VALUE(7)，都不崩）；
//  * 驱动错误 → 环境类 → CUBLAS_STATUS_NOT_INITIALIZED(1)，
//    其余 → CUBLAS_STATUS_EXECUTION_FAILED(13)；**绝不**返回 SUCCESS 冒充成功；
//  * 计数：本地路径手动打点（库标识 "cublas"），转发路径由转发层自动打点。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 用正则扫 src/libcudart/** 下的强定义，
// 以便跳过为这些符号生成弱符号兜底桩。该正则按「行首的完整定义形态」匹配，
// 因此**块注释里独占一行的签名会被误判**成已实现 → 该符号不再生成兜底桩
// → 产物里缺这个符号 → 框架链接期起不来。
//
// 所以本文件**只用 // 行注释**，并且不在注释里写出完整形态的签名。

#include <cublas_api.h>
#include <cuda.h>   // 只取 CUresult 枚举（不调用任何驱动函数）

#include <cstdint>

#include "forward/forward_dispatch.h"
#include "kernels/gemm_launcher.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

// ── 官方的两个公开 getter（**不解引用**官方的不透明结构体 —— §7.2 红线）───
using GetStreamFn = decltype(&::cublasGetStream_v2);
using GetPointerModeFn = decltype(&::cublasGetPointerMode_v2);

GetStreamFn ResolveGetStream() {
  return opencuda::forward::ResolveAs<GetStreamFn>("cublasGetStream_v2", "cublas");
}

GetPointerModeFn ResolveGetPointerMode() {
  return opencuda::forward::ResolveAs<GetPointerModeFn>("cublasGetPointerMode_v2", "cublas");
}

// 驱动错误码 → cublasStatus_t（**固定**映射，不伪造成功）。
//
// 与 src/libcudart/cublas/cublas_sgemm_v2.cc 的同名映射**逐条一致**（ADR-003 §2.4）。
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

// 准入判断 + 组装「n = 1 的 GEMM」描述。
//
// 返回 false → **转发放行**（官方自己处理那些输入）。
bool TryBuildLocalGenvProblem(cublasHandle_t handle, cublasOperation_t trans, int m,
                               int n, const float* alpha, const float* a_ptr, int lda,
                               const float* x_ptr, int incx, const float* beta,
                               float* y_ptr, int incy,
                               opencuda::kernels::GemmProblem* problem) {
  // ① handle 非空：官方对 NULL handle 返回 NOT_INITIALIZED 且不崩 → 交给官方。
  if (handle == nullptr) {
    return false;
  }
  // ② 指针非空：官方自己面对那些输入（可能报错，也可能段错误）。
  if (alpha == nullptr || beta == nullptr || a_ptr == nullptr || x_ptr == nullptr ||
      y_ptr == nullptr) {
    return false;
  }
  // ③ 转置方式：只支持 N 与 T（CUBLAS_OP_C / CUBLAS_OP_CONJG 官方语义不同）。
  if (trans != CUBLAS_OP_N && trans != CUBLAS_OP_T) {
    return false;
  }
  // ④ 维度必须为正（零维度的语义由官方定义 → 转发）。
  if (m <= 0 || n <= 0) {
    return false;
  }
  // ⑤ **incx / incy 只支持 1**（带步长的向量要另一个内核 → 转发）。
  if (incx != 1 || incy != 1) {
    return false;
  }

  // ⑥ pointer mode 必须是 HOST（否则 alpha / beta 指向设备内存，不能解引用）。
  GetPointerModeFn get_pointer_mode = ResolveGetPointerMode();
  if (get_pointer_mode == nullptr) {
    return false;
  }
  cublasPointerMode_t pointer_mode = CUBLAS_POINTER_MODE_DEVICE;
  if (get_pointer_mode(handle, &pointer_mode) != CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  if (pointer_mode != CUBLAS_POINTER_MODE_HOST) {
    return false;
  }

  // ⑦ leading dimension 是否够用：**lda ≥ m**（两种 trans 都一样）。
  //
  //    ⚠️ **别按「trans == T → lda ≥ n」来判** —— 官方实测是 lda ≥ m：
  //      m=4,n=3,lda=3,trans=T → INVALID_VALUE(7)
  //      m=3,n=4,lda=3,trans=T → SUCCESS
  //    （见文件头「实测出来的反直觉行为」一节。）
  if (lda < m) {
    return false;
  }

  // ⑧ 尺寸上限：内核参数是 int32。
  constexpr int64_t kMaxDimension = 2147483647;
  const int64_t m64 = static_cast<int64_t>(m);
  const int64_t n64 = static_cast<int64_t>(n);
  const int64_t lda64 = static_cast<int64_t>(lda);
  if (m64 > kMaxDimension || n64 > kMaxDimension || lda64 > kMaxDimension) {
    return false;
  }

  // ── 组装（列主序：row_major_* 全部为 false）───────────────────────────────
  //
  // 逻辑维度按官方实测来（见文件头）：
  //   trans == N → 输出 m 项、归约 n 项、A 是 m×n（trans_a = false）
  //   trans == T → 输出 n 项、归约 m 项、A 是 m×n（trans_a = true）
  const bool trans_a = (trans == CUBLAS_OP_T);
  problem->a = a_ptr;
  problem->b = x_ptr;    // B 是 k×1 的列主序矩阵，ld = 1
  problem->c = y_ptr;
  problem->d = y_ptr;    // 经典 API 是 in-place（y 既是输入也是输出）
  problem->m = trans_a ? n : m;   // 输出长度
  problem->n = 1;
  problem->k = trans_a ? m : n;   // 归约长度 = x 的长度
  problem->lda = lda;
  problem->ldb = 1;
  problem->ldc = 1;      // C / D 是 m_gemm×1 的列主序向量，ld = 1
  problem->ldd = 1;
  problem->trans_a = trans_a;
  problem->trans_b = false;
  problem->row_major_a = false;
  problem->row_major_b = false;
  problem->row_major_c = false;
  problem->row_major_d = false;
  problem->alpha = *alpha;
  problem->beta = *beta;
  return true;
}

}  // namespace

// 执行一次经典 GEMV：y = alpha * op(A) * x + beta * y（**列主序**）。
//
// 分派顺序与 cublasSgemm_v2 一致：
//   1. 准入判断 → 不满足就**转发**；
//   2. 满足 → 调自研内核启动器（n = 1 的 GEMM；stream 取自官方的公开 getter）；
//   3. 启动器返回 0 → SUCCESS；返回驱动错误 → 映射成真实的 cublasStatus_t；
//      返回「无当前上下文」→ 转发放行。
//
// ⚠️ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cublasStatus_t cublasSgemv_v2(cublasHandle_t handle, cublasOperation_t trans, int m, int n, const float* alpha, const float* A, int lda, const float* x, int incx, const float* beta, float* y, int incy) {
  opencuda::kernels::GemmProblem problem;
  if (TryBuildLocalGenvProblem(handle, trans, m, n, alpha, A, lda, x, incx, beta, y, incy,
                               &problem)) {
    // 当前 stream：走**公开 getter**，不解引用 handle（§7.2 红线）。
    GetStreamFn get_stream = ResolveGetStream();
    if (get_stream != nullptr) {
      cudaStream_t stream = nullptr;
      if (get_stream(handle, &stream) == CUBLAS_STATUS_SUCCESS) {
        problem.stream = reinterpret_cast<void*>(stream);
        const int rc = opencuda::kernels::LaunchGemmFp32(problem);
        if (rc == 0) {
          // 本地路径要**手动打点**（转发层即探针，§6.2）。
          opencuda::forward::RecordCall("cublas", "cublasSgemv_v2", /*forwarded=*/false);
          return CUBLAS_STATUS_SUCCESS;
        }
        if (rc != opencuda::kernels::kGemmNoContext) {
          // 驱动错误**绝不吞掉**：映射成真实的 cublasStatus_t，不伪造成功。
          opencuda::forward::RecordCall("cublas", "cublasSgemv_v2", /*forwarded=*/false);
          return MapDriverErrorToCublasStatus(rc);
        }
        // 没有当前上下文 → 转发放行。
      }
    }
  }
  return OPENCUDA_FORWARD_LIBRARY("cublas", cublasSgemv_v2, handle, trans, m, n, alpha, A, lda, x, incx, beta, y, incy);
}
