// OpenCuda · cuBLAS · 3m（Karatsuba）本地化编排接口（SA-0116 · EP→real 质量批）
//
// 任务：T-cublas-gemm3m-localization · SA-0116
//
// ── 这个头文件解决什么问题 ──────────────────────────────────────────────────────
//
//   10 个 3m 符号的本地路径编排函数（实现在 cublas_typed_gemm_3m.cc）。
//   接线前：测试钩子（opencuda_cublas_typedgemm_3m_*）经这些函数验证本地路径；
//   接线后（PM 裁决应用 SA-0116.md §7 的 diff）：cublas_typed_gemm_c.cc /
//   _z.cc 的 10 个符号体 include 本头并调用对应函数（*done == true → 返回
//   status；false → 走原有 ForwardCallInLibrary 兜底）。
//
//   ⚠ 语义约定（与 SA-0115 的 typedgemm 编排函数逐条一致）：
//     * 调用前 *done / *status 无需初始化；
//     * *done == false → 准入拒绝 / 无上下文 / 缓冲失败（reason 已在内部计数）
//       → 调用方必须转发官方（此时一个内核都没启动，转发安全）；
//     * *done == true  → 本地路径已接管：*status == SUCCESS（结果已写入 C/D）
//       或映射后的错误（可能已部分入队 → 调用方**不得**再转发）；
//     * alpha/beta 是主机指针（准入链确认 pointer mode == HOST 后才解引用）；
//     * C 与 D 同指针（in-place；beta=0 → 不读 C）。
//
// ── 注释风格 ─────────────────────────────────────────────────────────────────
//   本文件在 src/libcudart/** → gen_forwarders.py 扫描面。只用 // 行注释；
//   不写任何官方符号的完整定义形态。

#ifndef OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_TYPED_GEMM_3M_H_
#define OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_TYPED_GEMM_3M_H_

#include <cublas_api.h>
#include <cuComplex.h>

#include <cstdint>

namespace opencuda {
namespace cublas {
namespace typedgemm3m {

// C 族 V2 单次（cublasCgemm3m / cublasCgemm3m_64 共用；维度 int64）。
void RunCgemm3mV2(cublasHandle_t handle, cublasOperation_t transa,
                  cublasOperation_t transb, int64_t m, int64_t n, int64_t k,
                  const cuComplex* alpha, const cuComplex* A, int64_t lda,
                  const cuComplex* B, int64_t ldb, const cuComplex* beta,
                  cuComplex* C, int64_t ldc, const char* symbol_name, bool* done,
                  cublasStatus_t* status);

// Z 族 V2 单次（cublasZgemm3m / cublasZgemm3m_64 共用；维度 int64）。
void RunZgemm3mV2(cublasHandle_t handle, cublasOperation_t transa,
                  cublasOperation_t transb, int64_t m, int64_t n, int64_t k,
                  const cuDoubleComplex* alpha, const cuDoubleComplex* A,
                  int64_t lda, const cuDoubleComplex* B, int64_t ldb,
                  const cuDoubleComplex* beta, cuDoubleComplex* C, int64_t ldc,
                  const char* symbol_name, bool* done, cublasStatus_t* status);

// C 族 Batched（cublasCgemm3mBatched / _64；Aarray/Barray/Carray 是设备指针
// 数组基址 —— const void* 承载，与 SA-0115 的批量编排同形态）。
void RunCgemm3mBatchedImpl(cublasHandle_t handle, cublasOperation_t transa,
                           cublasOperation_t transb, int64_t m, int64_t n,
                           int64_t k, const cuComplex* alpha, const void* Aarray,
                           int64_t lda, const void* Barray, int64_t ldb,
                           const cuComplex* beta, const void* Carray, int64_t ldc,
                           int64_t batch_count, const char* symbol_name,
                           bool* done, cublasStatus_t* status);

// C 族 StridedBatched（cublasCgemm3mStridedBatched / _64）。
void RunCgemm3mStridedImpl(cublasHandle_t handle, cublasOperation_t transa,
                           cublasOperation_t transb, int64_t m, int64_t n,
                           int64_t k, const cuComplex* alpha, const cuComplex* A,
                           int64_t lda, long long stride_a, const cuComplex* B,
                           int64_t ldb, long long stride_b, const cuComplex* beta,
                           cuComplex* C, int64_t ldc, long long stride_c,
                           int64_t batch_count, const char* symbol_name,
                           bool* done, cublasStatus_t* status);

// C 族 Ex（cublasCgemm3mEx / _64；准入 Atype==Btype==Ctype==CUDA_C_32F）。
void RunCgemm3mExImpl(cublasHandle_t handle, cublasOperation_t transa,
                      cublasOperation_t transb, int64_t m, int64_t n, int64_t k,
                      const cuComplex* alpha, const void* A, cudaDataType Atype,
                      int64_t lda, const void* B, cudaDataType Btype, int64_t ldb,
                      const cuComplex* beta, void* C, cudaDataType Ctype,
                      int64_t ldc, const char* symbol_name, bool* done,
                      cublasStatus_t* status);

}  // namespace typedgemm3m
}  // namespace cublas
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_TYPED_GEMM_3M_H_
