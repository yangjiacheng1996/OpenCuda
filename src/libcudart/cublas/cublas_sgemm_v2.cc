// OpenCuda · cuBLAS · **经典** GEMM 入口（自研内核优先，不支持则原样转发）
//
// 任务：T-m2-classic-gemm · SA-0020
//
// ── 本文件负责的符号 ────────────────────────────────────────────────────────
//
//   cublasSgemm_v2 —— 经典 cuBLAS GEMM（fp32 · **列主序**）
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D，pip 落位 nvidia/cu13/lib）：
//
//   libcublas.so.13    导出 cublasSgemm_v2
//   libcublasLt.so.13  【不】导出 cublasSgemm_v2
//
// → 库标识必须是 "cublas"（不是 "cublasLt"）：转发层按库标识找官方 soname
//   （libcublas.so.13），用错就解析不到（§5.3 的归属自检会拒绝）。
//
// ⚠️ **本符号与无后缀的 cublasSgemm 不是一回事**（SA-0015 实测）：
//    官方头文件只声明带 _v2 的那个，.so 里那个无后缀的是**旧原型** ——
//    调用它会打印 "illegal value" 然后**返回 SUCCESS 但结果全 0**
//    （静默错误，比崩溃更危险）。
//    → 本项目**只**实现带 _v2 的这个；无后缀的那个**不转发、不实现**
//      （转发它等于制造一个静默错误的入口）。
//
// ── 与 cuBLASLt 版本最大的差别：**列主序** ──────────────────────────────────
//
// 经典 API 约定（公开文档 cuBLAS 的 "BLAS-like extension" 一节 +
// 差分用例 tests/differential/lib/probe_cublas.py 的 _case_cublas_sgemm）：
//
//   C = alpha * op(A) * op(B) + beta * C
//
//   矩阵     存储形状（**列主序**）             ld 的下限
//   ───────  ──────────────────────────────────   ─────────
//   A        transa == N → m×k                   lda ≥ m
//            transa == T → k×m                   lda ≥ k
//   B        transb == N → k×n                   ldb ≥ k
//            transb == T → n×k                   ldb ≥ n
//   C        m×n                                ldc ≥ m
//
// 列主序的线性下标 = 行 + 列 * ld。
//
// ⚠️ **不要与 cuBLASLt 的布局描述混起来**：cuBLASLt 的 ORDER 属性描述的是
//    「存储矩阵」的主序，而经典 API **恒定是列主序** → 我们给内核的
//    row_major_a / row_major_b / row_major_c / row_major_d **全部为 false**。
//    内核里的下标公式（src/kernels/gemm_kernel.cu 的文件头）与
//    tests/unit/kernels/gemm_reference.h 的 StoredIndex() 逐字一致：
//      COL major:  idx = 列 * ld + 行
//
// ── handle 怎么用（**红线**：绝不解引用官方的结构体）──────────────────────
//
// cublasHandle_t 是官方的**不透明结构体** → 解引用它就是逆向（§7.2 红线）。
// 我们只用**公开 getter**：
//
//   当前 stream   ← cublasGetStream_v2
//   pointer mode  ← cublasGetPointerMode_v2
//
// 两个 getter 官方都已导出（nm -D 实测），我们产物里也有弱转发桩 →
// 直接经转发层解析调用即可（会落到同一份官方改名副本）。
//
// ⚠️ **pointer mode 必须查**：pointer mode == DEVICE 时，alpha / beta 指向
//    **设备内存** → 直接 `*alpha` 解引用会读到非法地址。
//    不是 HOST → **转发放行**，让官方自己处理。
//
// ── 准入条件（任一不满足 → **原样转发**给官方）─────────────────────────────
//
//  1. handle 非空（官方对 NULL handle 返回 NOT_INITIALIZED 且不崩 → 交给官方）
//  2. alpha / beta / A / B / C 全部非空
//  3. transa / transb ∈ {CUBLAS_OP_N, CUBLAS_OP_T}
//  4. m > 0 且 n > 0 且 k > 0（零维度的语义由官方定义 → 转发）
//  5. pointer mode == CUBLAS_POINTER_MODE_HOST
//  6. lda 够用（见上表）
//  7. ldb 够用（见上表）
//  8. ldc ≥ m
//  9. 尺寸不超过 int32（内核参数是 int32）
//
// 「不满足就转发」而不是「自己报错」的理由见 ADR-003 §2.2：
// 官方的行为是**唯一真相**，框架按 cublasStatus_t 的**具体值**分支；
// 我们改写错误码会让它走错恢复路径。
//
// ── 转发路径 ────────────────────────────────────────────────────────────────
//
// 参数与返回值**原样透传**（§5.3「不要伪造成功」）。
// 不加任何参数校验 —— 校验是官方的语义，我们不重复实现它的规则。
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
//
// 走转发层解析（绝对路径 dlopen 改名副本 + 归属自检 + 缓存），
// 与转发层自己的兜底桩落到同一份官方实现上。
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
// 与 src/libcudart/cublaslt/cublaslt_matmul_execute.cc 的同名映射**逐条一致**
// （ADR-003 §2.4）：
//   「环境类」错误（没有上下文 / 未初始化 / 设备没了）→ NOT_INITIALIZED(1)
//     —— 与官方对 NULL handle 的返回值同族，框架的恢复路径能对上；
//   其余（非法地址 / 启动失败 / 内存不足 / 模块加载失败 …）→ EXECUTION_FAILED(13)
//     —— 官方在 GEMM 执行失败时也落在这个档。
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

// 准入判断 + 组装本地 GEMM 描述。
//
// 返回 false → **转发放行**（官方自己处理那些输入）。
bool TryBuildLocalProblem(cublasHandle_t handle, cublasOperation_t transa,
                          cublasOperation_t transb, int m, int n, int k,
                          const float* alpha, const float* a_ptr, int lda,
                          const float* b_ptr, int ldb, const float* beta,
                          float* c_ptr, int ldc,
                          opencuda::kernels::GemmProblem* problem) {
  // ① handle 非空：官方对 NULL handle 返回 NOT_INITIALIZED 且不崩 → 交给官方。
  if (handle == nullptr) {
    return false;
  }
  // ② 指针非空：官方自己面对那些输入（可能报错，也可能段错误）。
  if (alpha == nullptr || beta == nullptr || a_ptr == nullptr || b_ptr == nullptr ||
      c_ptr == nullptr) {
    return false;
  }
  // ③ 转置方式：只支持 N 与 T（CUBLAS_OP_C / CUBLAS_OP_CONJG 官方语义不同）。
  if (transa != CUBLAS_OP_N && transa != CUBLAS_OP_T) {
    return false;
  }
  if (transb != CUBLAS_OP_N && transb != CUBLAS_OP_T) {
    return false;
  }
  // ④ 维度必须为正（零维度的语义由官方定义 → 转发）。
  if (m <= 0 || n <= 0 || k <= 0) {
    return false;
  }

  // ⑤ pointer mode 必须是 HOST（否则 alpha / beta 指向设备内存，不能解引用）。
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

  // ⑥⑦⑧ leading dimension 是否够用（**存储矩阵**的行数，经典 API 是列主序）。
  const int a_rows = (transa == CUBLAS_OP_N) ? m : k;
  const int b_rows = (transb == CUBLAS_OP_N) ? k : n;
  if (lda < a_rows || ldb < b_rows || ldc < m) {
    return false;
  }

  // ⑨ 尺寸上限：内核参数是 int32。
  //
  // ⚠️ 本 API 的尺寸参数本身就是 int（官方签名如此）→ 值域天然落在 int32 内。
  //    这里仍显式查一遍（用 int64 中转，避免 -Wtype-limits 把「恒假」当告警），
  //    目的是把「内核参数是 int32」这条前提**钉在代码里** ——
  //    将来若有人把签名换成 int64，这里会立刻拦住。
  constexpr int64_t kMaxDimension = 2147483647;
  const int64_t m64 = static_cast<int64_t>(m);
  const int64_t n64 = static_cast<int64_t>(n);
  const int64_t k64 = static_cast<int64_t>(k);
  const int64_t lda64 = static_cast<int64_t>(lda);
  const int64_t ldb64 = static_cast<int64_t>(ldb);
  const int64_t ldc64 = static_cast<int64_t>(ldc);
  if (m64 > kMaxDimension || n64 > kMaxDimension || k64 > kMaxDimension ||
      lda64 > kMaxDimension || ldb64 > kMaxDimension || ldc64 > kMaxDimension) {
    return false;
  }

  // ── 组装（列主序：row_major_* 全部为 false）───────────────────────────────
  problem->a = a_ptr;
  problem->b = b_ptr;
  problem->c = c_ptr;
  problem->d = c_ptr;   // 经典 API 是 **in-place**（C 既是输入也是输出）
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
  problem->alpha = *alpha;
  problem->beta = *beta;
  return true;
}

}  // namespace

// 执行一次经典 GEMM：C = alpha * op(A) * op(B) + beta * C（**列主序**）。
//
// 分派顺序：
//   1. 准入判断（handle / 指针 / 转置 / 维度 / pointer mode / ld）→ 不满足就**转发**；
//   2. 满足 → 调自研内核启动器（stream 取自官方的公开 getter）；
//   3. 启动器返回 0 → SUCCESS；返回驱动错误 → 映射成真实的 cublasStatus_t；
//      返回「无当前上下文」→ 转发放行。
//
// ⚠️ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cublasStatus_t cublasSgemm_v2(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const float* alpha, const float* A, int lda, const float* B, int ldb, const float* beta, float* C, int ldc) {
  opencuda::kernels::GemmProblem problem;
  if (TryBuildLocalProblem(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb,
                            beta, C, ldc, &problem)) {
    // 当前 stream：走**公开 getter**，不解引用 handle（§7.2 红线）。
    // 读不到 → 不走本地路径（转发放行）。
    GetStreamFn get_stream = ResolveGetStream();
    if (get_stream != nullptr) {
      cudaStream_t stream = nullptr;
      if (get_stream(handle, &stream) == CUBLAS_STATUS_SUCCESS) {
        problem.stream = reinterpret_cast<void*>(stream);
        const int rc = opencuda::kernels::LaunchGemmFp32(problem);
        if (rc == 0) {
          // 本地路径要**手动打点**（转发层即探针，§6.2）。
          opencuda::forward::RecordCall("cublas", "cublasSgemm_v2", /*forwarded=*/false);
          return CUBLAS_STATUS_SUCCESS;
        }
        if (rc != opencuda::kernels::kGemmNoContext) {
          // 驱动错误**绝不吞掉**：映射成真实的 cublasStatus_t，不伪造成功。
          opencuda::forward::RecordCall("cublas", "cublasSgemm_v2", /*forwarded=*/false);
          return MapDriverErrorToCublasStatus(rc);
        }
        // 没有当前上下文 → 转发放行。
      }
    }
  }
  return OPENCUDA_FORWARD_LIBRARY("cublas", cublasSgemm_v2, handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
