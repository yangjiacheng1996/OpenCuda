// OpenCuda · cuBLAS · **Z 族** typed GEMM（复数 fp64；4m = 新 LaunchGemmZcplx64，
// 3m = EP 转发 —— 见下「3m 的 EP 裁决」）
//
// 任务：T-cublas-typed-gemm-family · SA-0115（层 ③：复数 C/Z 新内核）
//
// ── 本文件负责的符号（9 个；full_surface 实核，官方 libcublas.so.13 全部导出）──
//
//   4m（7，本地 = 新内核 gemm_zgemm_fp64cplx 经 LaunchGemmZcplx64）：
//     cublasZgemm（V1 base，本地）· cublasZgemm_v2 · cublasZgemm_v2_64 ·
//     cublasZgemmBatched{,_64} · cublasZgemmStridedBatched{,_64}
//   3m（2，**EP 转发** —— 强定义存在但一律转发官方，3m_ep 计数）：
//     cublasZgemm3m{,_64}
//
// ── alpha/beta 是**复数**（CUDA 13 cublas_api.h 实证 + 值级实证）──────────────────
//
//   Zgemm_v2 的 alpha/beta 是 const cuDoubleComplex*（不是实数 double*）。V1 base
//   （cublasZgemm）的 alpha/beta 是 cuDoubleComplex **传值**。
//
// ── 3m 的 EP 裁决（任务书 §六 分层授权）────────────────────────────────────────
//
//   同 C 族：3m Karatsuba 编排执行面大、bug 面大 → 本阶段 EP 转发（忠实），
//   本地化留待 PM 派单的专注后续批次。详见 docs/reports/surface/SA-0115.md。
//
// ── 口径（任务书红线 A）：gemm = 容差 ─────────────────────────────────────────
//
//   4m 本地内核朴素 fp64 复数累加；探针实测官方 Zgemm 对 fp64 参考误差 ≤9.9e-14
//   相对（128³）→ 单测容差 rtol=1e-10/atol=1e-11。跨运行自洽保留。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D）：9 个符号全部由 libcublas.so.13 导出；libcublasLt 不导出 →
// 库标识 = "cublas"。
//
// ── 签名陷阱与注释风格（SA-0097/0105/0113 同款纪律）───────────────────────────
//
//   * 兜底转发一律**显式 typedef**（9 个 Fn 手写，逐字对齐 cublas_api.h / cublas.h）；
//   * gen_forwarders.py 按「行首完整定义形态」扫强定义 → 强定义**写在一行里**，
//     且本文件只用 // 行注释、注释里不写任何符号的完整定义形态；
//   * v1 base 名（cublasZgemm）在 cublas_v2.h 有 #define → _v2 兼容宏，但本文件
//     **不含** cublas_v2.h（只含 cublas_api.h —— 不声明 base 名、无宏）→ 定义不被改写。

#include <cublas_api.h>
#include <cuda.h>
#include <cuComplex.h>

#include <cstdint>
#include <vector>

#include "forward/forward_dispatch.h"
#include "libcudart/cublas/cublas_typed_gemm_3m.h"
#include "libcudart/cublas/cublas_typed_gemm_common.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

using opencuda::cublas::typedgemm::AdmitTypedGemmCore;
using opencuda::cublas::typedgemm::CheckBatchCount;
using opencuda::cublas::typedgemm::CheckDimRange;
using opencuda::cublas::typedgemm::CheckLeadingDim;
using opencuda::cublas::typedgemm::CheckShapeMnk;
using opencuda::cublas::typedgemm::CheckStrides;
using opencuda::cublas::typedgemm::ElemSizeOfKind;
using opencuda::cublas::typedgemm::FinishLocalLaunch;
using opencuda::cublas::typedgemm::Kind;
using opencuda::cublas::typedgemm::ReadDevicePtrArray;
using opencuda::cublas::typedgemm::RunEntryBatches;
using opencuda::cublas::typedgemm::RunStridedBatches;
using opencuda::cublas::typedgemm::TypedGemmDesc;
using opencuda::cublas::NoteTypedGemmLocal;
using opencuda::cublas::NoteTypedGemmReject;
using opencuda::cublas::kTypedGemmFamZ;
using opencuda::cublas::typedgemm::kRDeviceArray;
using opencuda::cublas::typedgemm::kRNullPointer;
using opencuda::cublas::typedgemm::kRShapeMnk;
using opencuda::cublas::typedgemm::kRStride;
using opencuda::cublas::typedgemm::kRTransA;
using opencuda::cublas::typedgemm::kRTransB;

// ── 9 个官方签名的显式 typedef（逐字对齐 cublas_api.h / cublas.h）───────────────

// V1 base（cublas.h）：void 返回 · 无 handle · char trans · alpha/beta 复数传值。
using ZgemmV1Fn = void (*)(char, char, int, int, int, cuDoubleComplex,
                           const cuDoubleComplex*, int, const cuDoubleComplex*, int,
                           cuDoubleComplex, cuDoubleComplex*, int);
// V2（int / int64 维度）。
using ZgemmV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                                     int, int, int, const cuDoubleComplex*,
                                     const cuDoubleComplex*, int, const cuDoubleComplex*,
                                     int, const cuDoubleComplex*, cuDoubleComplex*, int);
using Zgemm64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                                     int64_t, int64_t, int64_t, const cuDoubleComplex*,
                                     const cuDoubleComplex*, int64_t,
                                     const cuDoubleComplex*, int64_t,
                                     const cuDoubleComplex*, cuDoubleComplex*, int64_t);
// Batched（32 / 64）。
using ZgemmBatchedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                          cublasOperation_t, int, int, int,
                                          const cuDoubleComplex*,
                                          const cuDoubleComplex* const*, int,
                                          const cuDoubleComplex* const*, int,
                                          const cuDoubleComplex*, cuDoubleComplex* const*,
                                          int, int);
using ZgemmBatched64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                            cublasOperation_t, int64_t, int64_t, int64_t,
                                            const cuDoubleComplex*,
                                            const cuDoubleComplex* const*, int64_t,
                                            const cuDoubleComplex* const*, int64_t,
                                            const cuDoubleComplex*,
                                            cuDoubleComplex* const*, int64_t, int64_t);
// StridedBatched（32 / 64）。
using ZgemmStridedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                          cublasOperation_t, int, int, int,
                                          const cuDoubleComplex*, const cuDoubleComplex*,
                                          int, long long, const cuDoubleComplex*, int,
                                          long long, const cuDoubleComplex*,
                                          cuDoubleComplex*, int, long long, int);
using ZgemmStrided64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                            cublasOperation_t, int64_t, int64_t, int64_t,
                                            const cuDoubleComplex*, const cuDoubleComplex*,
                                            int64_t, long long, const cuDoubleComplex*,
                                            int64_t, long long, const cuDoubleComplex*,
                                            cuDoubleComplex*, int64_t, long long,
                                            int64_t);
// 3m（2 个；EP 转发的兜底 typedef）。
using Zgemm3mFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                                     int, int, int, const cuDoubleComplex*,
                                     const cuDoubleComplex*, int, const cuDoubleComplex*,
                                     int, const cuDoubleComplex*, cuDoubleComplex*, int);
using Zgemm3m64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                       cublasOperation_t, int64_t, int64_t, int64_t,
                                       const cuDoubleComplex*, const cuDoubleComplex*,
                                       int64_t, const cuDoubleComplex*, int64_t,
                                       const cuDoubleComplex*, cuDoubleComplex*, int64_t);

// ── V1 base 的准入（无 handle · 无 pointer mode · char trans）──────────────────
bool AdmitZgemmV1(char transa, char transb, int64_t m, int64_t n, int64_t k,
                  const void* A, int64_t lda, const void* B, int64_t ldb,
                  const void* C, int64_t ldc) {
  if (A == nullptr || B == nullptr || C == nullptr) {
    NoteTypedGemmReject(kRNullPointer);
    return false;
  }
  const bool ta_n = (transa == 'n' || transa == 'N');
  const bool ta_t = (transa == 't' || transa == 'T');
  const bool tb_n = (transb == 'n' || transb == 'N');
  const bool tb_t = (transb == 't' || transb == 'T');
  if (!ta_n && !ta_t) {
    NoteTypedGemmReject(kRTransA);
    return false;
  }
  if (!tb_n && !tb_t) {
    NoteTypedGemmReject(kRTransB);
    return false;
  }
  if (!CheckShapeMnk(m, n, k)) {
    return false;
  }
  if (!CheckLeadingDim(ta_n ? CUBLAS_OP_N : CUBLAS_OP_T,
                       tb_n ? CUBLAS_OP_N : CUBLAS_OP_T, m, k, n, lda, ldb, ldc)) {
    return false;
  }
  if (!CheckDimRange(m, n, k, lda, ldb, ldc)) {
    return false;
  }
  return true;
}

// ── V2 _64 的本地启动 ─────────────────────────────────────────────────────────
void LaunchZgemm64(cublasOperation_t transa, cublasOperation_t transb, int64_t m,
                   int64_t n, int64_t k, const cuDoubleComplex* alpha,
                   const cuDoubleComplex* A, int64_t lda, const cuDoubleComplex* B,
                   int64_t ldb, const cuDoubleComplex* beta, cuDoubleComplex* C,
                   int64_t ldc, CUstream stream, const char* symbol_name, bool* done,
                   cublasStatus_t* status) {
  NoteTypedGemmLocal(kTypedGemmFamZ);
  TypedGemmDesc g;
  g.a = A;
  g.b = B;
  g.c = C;
  g.m = static_cast<int>(m);
  g.n = static_cast<int>(n);
  g.k = static_cast<int>(k);
  g.lda = static_cast<int>(lda);
  g.ldb = static_cast<int>(ldb);
  g.ldc = static_cast<int>(ldc);
  g.trans_a = (transa == CUBLAS_OP_T);
  g.trans_b = (transb == CUBLAS_OP_T);
  g.alpha = alpha;
  g.beta = beta;
  g.stream = stream;
  FinishLocalLaunch(opencuda::cublas::typedgemm::LaunchTypedGemm(Kind::kZcplx64, g),
                    symbol_name, done, status);
}

// ── Batched 的共用体（32/64）──────────────────────────────────────────────────
void RunZgemmBatchedImpl(cublasHandle_t handle, cublasOperation_t transa,
                         cublasOperation_t transb, int64_t m, int64_t n, int64_t k,
                         const cuDoubleComplex* alpha, const void* Aarray, int64_t lda,
                         const void* Barray, int64_t ldb, const cuDoubleComplex* beta,
                         const void* Carray, int64_t ldc, int64_t batch_count,
                         const char* symbol_name, bool* done, cublasStatus_t* status) {
  *done = false;
  CUstream stream = nullptr;
  if (!AdmitTypedGemmCore(handle, transa, transb, m, n, k, alpha, Aarray, lda, Barray,
                          ldb, beta, Carray, ldc, &stream)) {
    return;
  }
  if (!CheckBatchCount(batch_count)) {
    return;
  }
  std::vector<void*> a_entries;
  std::vector<void*> b_entries;
  std::vector<void*> c_entries;
  if (!ReadDevicePtrArray(Aarray, batch_count, &a_entries, stream) ||
      !ReadDevicePtrArray(Barray, batch_count, &b_entries, stream) ||
      !ReadDevicePtrArray(Carray, batch_count, &c_entries, stream)) {
    NoteTypedGemmReject(kRDeviceArray);
    return;
  }
  NoteTypedGemmLocal(kTypedGemmFamZ);
  TypedGemmDesc g;
  g.m = static_cast<int>(m);
  g.n = static_cast<int>(n);
  g.k = static_cast<int>(k);
  g.lda = static_cast<int>(lda);
  g.ldb = static_cast<int>(ldb);
  g.ldc = static_cast<int>(ldc);
  g.trans_a = (transa == CUBLAS_OP_T);
  g.trans_b = (transb == CUBLAS_OP_T);
  g.alpha = alpha;
  g.beta = beta;
  FinishLocalLaunch(RunEntryBatches(Kind::kZcplx64, a_entries.data(), b_entries.data(),
                                    c_entries.data(), batch_count, g, stream),
                    symbol_name, done, status);
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 4m（7 个，本地）
// ════════════════════════════════════════════════════════════════════════════

// 1/9 · cublasZgemm —— V1 base（本地：trans 字符 {'n','N','t','T'}）。
extern "C" void cublasZgemm(char transa, char transb, int m, int n, int k, cuDoubleComplex alpha, const cuDoubleComplex* A, int lda, const cuDoubleComplex* B, int ldb, cuDoubleComplex beta, cuDoubleComplex* C, int ldc) {
  if (AdmitZgemmV1(transa, transb, m, n, k, A, lda, B, ldb, C, ldc)) {
    NoteTypedGemmLocal(kTypedGemmFamZ);
    TypedGemmDesc g;
    g.a = A;
    g.b = B;
    g.c = C;
    g.m = m;
    g.n = n;
    g.k = k;
    g.lda = lda;
    g.ldb = ldb;
    g.ldc = ldc;
    g.trans_a = (transa == 't' || transa == 'T');
    g.trans_b = (transb == 't' || transb == 'T');
    g.alpha = &alpha;  // 栈上传值参数（作用域内有效）
    g.beta = &beta;
    g.stream = nullptr;  // V1 无 handle → legacy 默认流
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    bool done = false;
    FinishLocalLaunch(opencuda::cublas::typedgemm::LaunchTypedGemm(Kind::kZcplx64, g),
                      "cublasZgemm", &done, &status);
    if (done) {
      return;
    }
  }
  opencuda::forward::ForwardCallInLibrary<ZgemmV1Fn>(
      "cublas", "cublasZgemm", transa, transb, m, n, k, alpha, A, lda, B, ldb, beta,
      C, ldc);
}

// 2/9 · cublasZgemm_v2。
extern "C" cublasStatus_t cublasZgemm_v2(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int lda, const cuDoubleComplex* B, int ldb, const cuDoubleComplex* beta, cuDoubleComplex* C, int ldc) {
  CUstream stream = nullptr;
  if (AdmitTypedGemmCore(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta,
                         C, ldc, &stream)) {
    bool done = false;
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    LaunchZgemm64(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                  stream, "cublasZgemm_v2", &done, &status);
    if (done) {
      return status;
    }
  }
  return opencuda::forward::ForwardCallInLibrary<ZgemmV2Fn>(
      "cublas", "cublasZgemm_v2", handle, transa, transb, m, n, k, alpha, A, lda, B,
      ldb, beta, C, ldc);
}

// 3/9 · cublasZgemm_v2_64。
extern "C" cublasStatus_t cublasZgemm_v2_64(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int64_t m, int64_t n, int64_t k, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int64_t lda, const cuDoubleComplex* B, int64_t ldb, const cuDoubleComplex* beta, cuDoubleComplex* C, int64_t ldc) {
  CUstream stream = nullptr;
  if (AdmitTypedGemmCore(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta,
                         C, ldc, &stream)) {
    bool done = false;
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    LaunchZgemm64(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                  stream, "cublasZgemm_v2_64", &done, &status);
    if (done) {
      return status;
    }
  }
  return opencuda::forward::ForwardCallInLibrary<Zgemm64Fn>(
      "cublas", "cublasZgemm_v2_64", handle, transa, transb, m, n, k, alpha, A, lda,
      B, ldb, beta, C, ldc);
}

// 4/9 + 5/9 · cublasZgemmBatched / cublasZgemmBatched_64。
extern "C" cublasStatus_t cublasZgemmBatched(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const cuDoubleComplex* alpha, const cuDoubleComplex* const Aarray[], int lda, const cuDoubleComplex* const Barray[], int ldb, const cuDoubleComplex* beta, cuDoubleComplex* const Carray[], int ldc, int batchCount) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RunZgemmBatchedImpl(handle, transa, transb, m, n, k, alpha,
                      reinterpret_cast<const void*>(Aarray), lda,
                      reinterpret_cast<const void*>(Barray), ldb, beta,
                      reinterpret_cast<const void*>(Carray), ldc, batchCount,
                      "cublasZgemmBatched", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZgemmBatchedFn>(
      "cublas", "cublasZgemmBatched", handle, transa, transb, m, n, k, alpha, Aarray,
      lda, Barray, ldb, beta, Carray, ldc, batchCount);
}

extern "C" cublasStatus_t cublasZgemmBatched_64(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int64_t m, int64_t n, int64_t k, const cuDoubleComplex* alpha, const cuDoubleComplex* const Aarray[], int64_t lda, const cuDoubleComplex* const Barray[], int64_t ldb, const cuDoubleComplex* beta, cuDoubleComplex* const Carray[], int64_t ldc, int64_t batchCount) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RunZgemmBatchedImpl(handle, transa, transb, m, n, k, alpha,
                      reinterpret_cast<const void*>(Aarray), lda,
                      reinterpret_cast<const void*>(Barray), ldb, beta,
                      reinterpret_cast<const void*>(Carray), ldc, batchCount,
                      "cublasZgemmBatched_64", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZgemmBatched64Fn>(
      "cublas", "cublasZgemmBatched_64", handle, transa, transb, m, n, k, alpha,
      Aarray, lda, Barray, ldb, beta, Carray, ldc, batchCount);
}

// 6/9 + 7/9 · cublasZgemmStridedBatched / cublasZgemmStridedBatched_64。
extern "C" cublasStatus_t cublasZgemmStridedBatched(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int lda, long long strideA, const cuDoubleComplex* B, int ldb, long long strideB, const cuDoubleComplex* beta, cuDoubleComplex* C, int ldc, long long strideC, int batchCount) {
  CUstream stream = nullptr;
  if (AdmitTypedGemmCore(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta,
                         C, ldc, &stream)) {
    if (CheckBatchCount(batchCount)) {
      if (CheckStrides(batchCount, strideA, strideB, strideC,
                       ElemSizeOfKind(Kind::kZcplx64))) {
        NoteTypedGemmLocal(kTypedGemmFamZ);
        TypedGemmDesc g;
        g.m = static_cast<int>(m);
        g.n = static_cast<int>(n);
        g.k = static_cast<int>(k);
        g.lda = static_cast<int>(lda);
        g.ldb = static_cast<int>(ldb);
        g.ldc = static_cast<int>(ldc);
        g.trans_a = (transa == CUBLAS_OP_T);
        g.trans_b = (transb == CUBLAS_OP_T);
        g.alpha = alpha;
        g.beta = beta;
        bool done = false;
        cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
        FinishLocalLaunch(RunStridedBatches(Kind::kZcplx64, A, strideA, B, strideB, C,
                                            strideC, batchCount, g, stream),
                          "cublasZgemmStridedBatched", &done, &status);
        if (done) {
          return status;
        }
      }
    }
  }
  return opencuda::forward::ForwardCallInLibrary<ZgemmStridedFn>(
      "cublas", "cublasZgemmStridedBatched", handle, transa, transb, m, n, k, alpha,
      A, lda, strideA, B, ldb, strideB, beta, C, ldc, strideC, batchCount);
}

extern "C" cublasStatus_t cublasZgemmStridedBatched_64(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int64_t m, int64_t n, int64_t k, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int64_t lda, long long strideA, const cuDoubleComplex* B, int64_t ldb, long long strideB, const cuDoubleComplex* beta, cuDoubleComplex* C, int64_t ldc, long long strideC, int64_t batchCount) {
  CUstream stream = nullptr;
  if (AdmitTypedGemmCore(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta,
                         C, ldc, &stream)) {
    if (CheckBatchCount(batchCount)) {
      if (CheckStrides(batchCount, strideA, strideB, strideC,
                       ElemSizeOfKind(Kind::kZcplx64))) {
        NoteTypedGemmLocal(kTypedGemmFamZ);
        TypedGemmDesc g;
        g.m = static_cast<int>(m);
        g.n = static_cast<int>(n);
        g.k = static_cast<int>(k);
        g.lda = static_cast<int>(lda);
        g.ldb = static_cast<int>(ldb);
        g.ldc = static_cast<int>(ldc);
        g.trans_a = (transa == CUBLAS_OP_T);
        g.trans_b = (transb == CUBLAS_OP_T);
        g.alpha = alpha;
        g.beta = beta;
        bool done = false;
        cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
        FinishLocalLaunch(RunStridedBatches(Kind::kZcplx64, A, strideA, B, strideB, C,
                                            strideC, batchCount, g, stream),
                          "cublasZgemmStridedBatched_64", &done, &status);
        if (done) {
          return status;
        }
      }
    }
  }
  return opencuda::forward::ForwardCallInLibrary<ZgemmStrided64Fn>(
      "cublas", "cublasZgemmStridedBatched_64", handle, transa, transb, m, n, k,
      alpha, A, lda, strideA, B, ldb, strideB, beta, C, ldc, strideC, batchCount);
}

// ════════════════════════════════════════════════════════════════════════════
// 3m（2 个，EP 转发 —— 见文件头「3m 的 EP 裁决」）
// ════════════════════════════════════════════════════════════════════════════

// 8/9 · cublasZgemm3m。
extern "C" cublasStatus_t cublasZgemm3m(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int lda, const cuDoubleComplex* B, int ldb, const cuDoubleComplex* beta, cuDoubleComplex* C, int ldc) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  opencuda::cublas::typedgemm3m::RunZgemm3mV2(
      handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
      "cublasZgemm3m", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zgemm3mFn>(
      "cublas", "cublasZgemm3m", handle, transa, transb, m, n, k, alpha, A, lda, B,
      ldb, beta, C, ldc);
}

// 9/9 · cublasZgemm3m_64。
extern "C" cublasStatus_t cublasZgemm3m_64(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int64_t m, int64_t n, int64_t k, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int64_t lda, const cuDoubleComplex* B, int64_t ldb, const cuDoubleComplex* beta, cuDoubleComplex* C, int64_t ldc) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  opencuda::cublas::typedgemm3m::RunZgemm3mV2(
      handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
      "cublasZgemm3m_64", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zgemm3m64Fn>(
      "cublas", "cublasZgemm3m_64", handle, transa, transb, m, n, k, alpha, A, lda,
      B, ldb, beta, C, ldc);
}