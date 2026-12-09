// OpenCuda · cuBLAS · **C 族** typed GEMM（复数 fp32；4m = 新 LaunchGemmCplx32，
// 3m = EP 转发 —— 见下「3m 的 EP 裁决」）
//
// 任务：T-cublas-typed-gemm-family · SA-0115（层 ③：复数 C/Z 新内核）
//
// ── 本文件负责的符号（17 个；full_surface 实核，官方 libcublas.so.13 全部导出）──
//
//   4m（9，本地 = 新内核 gemm_cgemm_fp32cplx 经 LaunchGemmCplx32）：
//     cublasCgemm（V1 base，本地）· cublasCgemm_v2 · cublasCgemm_v2_64 ·
//     cublasCgemmBatched{,_64} · cublasCgemmStridedBatched{,_64} ·
//     cublasCgemmEx{,_64}（准入 C_32F）
//   3m（8，**EP 转发** —— 强定义存在但一律转发官方，3m_ep 计数）：
//     cublasCgemm3m{,_64} · cublasCgemm3mBatched{,_64} ·
//     cublasCgemm3mStridedBatched{,_64} · cublasCgemm3mEx{,_64}
//
// ── alpha/beta 是**复数**（CUDA 13 cublas_api.h 实证 + 值级实证）──────────────────
//
//   Cgemm_v2 / CgemmEx / Cgemm3m* 的 alpha/beta 都是 const cuComplex*（不是实数
//   float*）。V1 base（cublasCgemm）的 alpha/beta 是 cuComplex **传值**。
//   2026-12-09/10 探针（probe_3m.cc / probe_tol.cc）实证：虚部非零标量下输出随
//   虚部变化 → 官方真用复数 alpha/beta。
//
// ── 3m 的 EP 裁决（任务书 §六 分层授权）────────────────────────────────────────
//
//   3m = 3-multiply Karatsuba（deinterleave + 3 实数 GEMM + combine + 9 块临时
//   设备缓冲的分配/释放/流定序）。数学结构公开、可自研，但执行面大、bug 面大
//   （本批已在 4m 内核发现并修复一处 tile 装载 bug：B 块 else 分支 j = linear/TILE_K
//   误写 TILE_N）。→ 本阶段 3m 一律 **EP 转发**（忠实：官方行为是唯一真相），
//   Karatsuba 本地化留待 PM 派单的专注后续批次。详见 docs/reports/surface/SA-0115.md。
//   ⚠ 这不是「钉不死」—— 3m 数学已知；是执行预算与风险的主动裁决（不硬做、不猜、不伪 T）。
//
// ── 口径（任务书红线 A）：gemm = 容差 ─────────────────────────────────────────
//
//   4m 本地内核朴素 fp32 复数累加；探针实测官方 Cgemm 对 fp64 参考误差 ≤2.03e-5
//   相对（128³）→ 单测容差 rtol=1e-3/atol=1e-3（25× 裕量）。跨运行自洽保留。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D）：17 个符号全部由 libcublas.so.13 导出；libcublasLt 不导出 →
// 库标识 = "cublas"。
//
// ── 签名陷阱与注释风格（SA-0097/0105/0113 同款纪律）───────────────────────────
//
//   * 兜底转发一律**显式 typedef**（17 个 Fn 手写，逐字对齐 cublas_api.h / cublas.h）；
//   * gen_forwarders.py 按「行首完整定义形态」扫强定义 → 强定义**写在一行里**，
//     且本文件只用 // 行注释、注释里不写任何符号的完整定义形态；
//   * v1 base 名（cublasCgemm）在 cublas_v2.h 有 #define → _v2 兼容宏，但本文件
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
using opencuda::cublas::kTypedGemmFamC;
using opencuda::cublas::typedgemm::kRDeviceArray;
using opencuda::cublas::typedgemm::kRNullPointer;
using opencuda::cublas::typedgemm::kRShapeMnk;
using opencuda::cublas::typedgemm::kRStride;
using opencuda::cublas::typedgemm::kRTransA;
using opencuda::cublas::typedgemm::kRTransB;
using opencuda::cublas::typedgemm::kRType;

// ── 17 个官方签名的显式 typedef（逐字对齐 cublas_api.h / cublas.h）──────────────

// V1 base（cublas.h）：void 返回 · 无 handle · char trans · alpha/beta 复数传值。
using CgemmV1Fn = void (*)(char, char, int, int, int, cuComplex, const cuComplex*,
                           int, const cuComplex*, int, cuComplex, cuComplex*, int);
// V2（int / int64 维度）。
using CgemmV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                                     int, int, int, const cuComplex*, const cuComplex*,
                                     int, const cuComplex*, int, const cuComplex*,
                                     cuComplex*, int);
using Cgemm64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                                     int64_t, int64_t, int64_t, const cuComplex*,
                                     const cuComplex*, int64_t, const cuComplex*,
                                     int64_t, const cuComplex*, cuComplex*, int64_t);
// Ex（32 / 64；⚠ 无 computeType/algo 参数；alpha/beta 复数）。
using CgemmExFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                                     int, int, int, const cuComplex*, const void*,
                                     cudaDataType, int, const void*, cudaDataType, int,
                                     const cuComplex*, void*, cudaDataType, int);
using CgemmEx64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                                       int64_t, int64_t, int64_t, const cuComplex*,
                                       const void*, cudaDataType, int64_t, const void*,
                                       cudaDataType, int64_t, const cuComplex*, void*,
                                       cudaDataType, int64_t);
// Batched（32 / 64）。
using CgemmBatchedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                          cublasOperation_t, int, int, int,
                                          const cuComplex*, const cuComplex* const*,
                                          int, const cuComplex* const*, int,
                                          const cuComplex*, cuComplex* const*, int,
                                          int);
using CgemmBatched64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                            cublasOperation_t, int64_t, int64_t, int64_t,
                                            const cuComplex*, const cuComplex* const*,
                                            int64_t, const cuComplex* const*, int64_t,
                                            const cuComplex*, cuComplex* const*, int64_t,
                                            int64_t);
// StridedBatched（32 / 64）。
using CgemmStridedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                          cublasOperation_t, int, int, int,
                                          const cuComplex*, const cuComplex*, int,
                                          long long, const cuComplex*, int, long long,
                                          const cuComplex*, cuComplex*, int, long long,
                                          int);
using CgemmStrided64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                            cublasOperation_t, int64_t, int64_t, int64_t,
                                            const cuComplex*, const cuComplex*, int64_t,
                                            long long, const cuComplex*, int64_t,
                                            long long, const cuComplex*, cuComplex*,
                                            int64_t, long long, int64_t);
// 3m（8 个；EP 转发的兜底 typedef）。
using Cgemm3mFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                                     int, int, int, const cuComplex*, const cuComplex*,
                                     int, const cuComplex*, int, const cuComplex*,
                                     cuComplex*, int);
using Cgemm3m64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                                       int64_t, int64_t, int64_t, const cuComplex*,
                                       const cuComplex*, int64_t, const cuComplex*,
                                       int64_t, const cuComplex*, cuComplex*, int64_t);
using Cgemm3mExFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                                       int, int, int, const cuComplex*, const void*,
                                       cudaDataType, int, const void*, cudaDataType, int,
                                       const cuComplex*, void*, cudaDataType, int);
using Cgemm3mEx64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                         cublasOperation_t, int64_t, int64_t, int64_t,
                                         const cuComplex*, const void*, cudaDataType,
                                         int64_t, const void*, cudaDataType, int64_t,
                                         const cuComplex*, void*, cudaDataType, int64_t);
using Cgemm3mBatchedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                            cublasOperation_t, int, int, int,
                                            const cuComplex*, const cuComplex* const*,
                                            int, const cuComplex* const*, int,
                                            const cuComplex*, cuComplex* const*, int,
                                            int);
using Cgemm3mBatched64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                              cublasOperation_t, int64_t, int64_t,
                                              int64_t, const cuComplex*,
                                              const cuComplex* const*, int64_t,
                                              const cuComplex* const*, int64_t,
                                              const cuComplex*, cuComplex* const*,
                                              int64_t, int64_t);
using Cgemm3mStridedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                            cublasOperation_t, int, int, int,
                                            const cuComplex*, const cuComplex*, int,
                                            long long, const cuComplex*, int, long long,
                                            const cuComplex*, cuComplex*, int, long long,
                                            int);
using Cgemm3mStrided64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                              cublasOperation_t, int64_t, int64_t,
                                              int64_t, const cuComplex*, const cuComplex*,
                                              int64_t, long long, const cuComplex*,
                                              int64_t, long long, const cuComplex*,
                                              cuComplex*, int64_t, long long, int64_t);

// ── V1 base 的准入（无 handle · 无 pointer mode · char trans）──────────────────
bool AdmitCgemmV1(char transa, char transb, int64_t m, int64_t n, int64_t k,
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
void LaunchCgemm64(cublasOperation_t transa, cublasOperation_t transb, int64_t m,
                   int64_t n, int64_t k, const cuComplex* alpha, const cuComplex* A,
                   int64_t lda, const cuComplex* B, int64_t ldb, const cuComplex* beta,
                   cuComplex* C, int64_t ldc, CUstream stream, const char* symbol_name,
                   bool* done, cublasStatus_t* status) {
  NoteTypedGemmLocal(kTypedGemmFamC);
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
  FinishLocalLaunch(opencuda::cublas::typedgemm::LaunchTypedGemm(Kind::kCplx32, g),
                    symbol_name, done, status);
}

// ── Batched 的共用体（32/64）──────────────────────────────────────────────────
void RunCgemmBatchedImpl(cublasHandle_t handle, cublasOperation_t transa,
                         cublasOperation_t transb, int64_t m, int64_t n, int64_t k,
                         const cuComplex* alpha, const void* Aarray, int64_t lda,
                         const void* Barray, int64_t ldb, const cuComplex* beta,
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
  NoteTypedGemmLocal(kTypedGemmFamC);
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
  FinishLocalLaunch(RunEntryBatches(Kind::kCplx32, a_entries.data(), b_entries.data(),
                                    c_entries.data(), batch_count, g, stream),
                    symbol_name, done, status);
}

// ── Ex 的共用体（32/64；准入 C_32F）───────────────────────────────────────────
void RunCgemmExImpl(cublasHandle_t handle, cublasOperation_t transa,
                    cublasOperation_t transb, int64_t m, int64_t n, int64_t k,
                    const cuComplex* alpha, const void* A, cudaDataType Atype,
                    int64_t lda, const void* B, cudaDataType Btype, int64_t ldb,
                    const cuComplex* beta, void* C, cudaDataType Ctype, int64_t ldc,
                    const char* symbol_name, bool* done, cublasStatus_t* status) {
  *done = false;
  CUstream stream = nullptr;
  if (!AdmitTypedGemmCore(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb,
                          beta, C, ldc, &stream)) {
    return;
  }
  // 类型准入：三者一致且 == C_32F（ex 探针：与 Cgemm_v2 逐位一致）。
  if (!(Atype == Btype && Btype == Ctype && Atype == CUDA_C_32F)) {
    NoteTypedGemmReject(kRType);
    return;
  }
  NoteTypedGemmLocal(kTypedGemmFamC);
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
  FinishLocalLaunch(opencuda::cublas::typedgemm::LaunchTypedGemm(Kind::kCplx32, g),
                    symbol_name, done, status);
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 4m（9 个，本地）
// ════════════════════════════════════════════════════════════════════════════

// 1/17 · cublasCgemm —— V1 base（本地：trans 字符 {'n','N','t','T'}）。
extern "C" void cublasCgemm(char transa, char transb, int m, int n, int k, cuComplex alpha, const cuComplex* A, int lda, const cuComplex* B, int ldb, cuComplex beta, cuComplex* C, int ldc) {
  if (AdmitCgemmV1(transa, transb, m, n, k, A, lda, B, ldb, C, ldc)) {
    NoteTypedGemmLocal(kTypedGemmFamC);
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
    FinishLocalLaunch(opencuda::cublas::typedgemm::LaunchTypedGemm(Kind::kCplx32, g),
                      "cublasCgemm", &done, &status);
    if (done) {
      return;
    }
  }
  opencuda::forward::ForwardCallInLibrary<CgemmV1Fn>(
      "cublas", "cublasCgemm", transa, transb, m, n, k, alpha, A, lda, B, ldb, beta,
      C, ldc);
}

// 2/17 · cublasCgemm_v2。
extern "C" cublasStatus_t cublasCgemm_v2(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const cuComplex* alpha, const cuComplex* A, int lda, const cuComplex* B, int ldb, const cuComplex* beta, cuComplex* C, int ldc) {
  CUstream stream = nullptr;
  if (AdmitTypedGemmCore(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta,
                         C, ldc, &stream)) {
    bool done = false;
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    LaunchCgemm64(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                  stream, "cublasCgemm_v2", &done, &status);
    if (done) {
      return status;
    }
  }
  return opencuda::forward::ForwardCallInLibrary<CgemmV2Fn>(
      "cublas", "cublasCgemm_v2", handle, transa, transb, m, n, k, alpha, A, lda, B,
      ldb, beta, C, ldc);
}

// 3/17 · cublasCgemm_v2_64。
extern "C" cublasStatus_t cublasCgemm_v2_64(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int64_t m, int64_t n, int64_t k, const cuComplex* alpha, const cuComplex* A, int64_t lda, const cuComplex* B, int64_t ldb, const cuComplex* beta, cuComplex* C, int64_t ldc) {
  CUstream stream = nullptr;
  if (AdmitTypedGemmCore(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta,
                         C, ldc, &stream)) {
    bool done = false;
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    LaunchCgemm64(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                  stream, "cublasCgemm_v2_64", &done, &status);
    if (done) {
      return status;
    }
  }
  return opencuda::forward::ForwardCallInLibrary<Cgemm64Fn>(
      "cublas", "cublasCgemm_v2_64", handle, transa, transb, m, n, k, alpha, A, lda,
      B, ldb, beta, C, ldc);
}

// 4/17 + 5/17 · cublasCgemmBatched / cublasCgemmBatched_64。
extern "C" cublasStatus_t cublasCgemmBatched(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const cuComplex* alpha, const cuComplex* const Aarray[], int lda, const cuComplex* const Barray[], int ldb, const cuComplex* beta, cuComplex* const Carray[], int ldc, int batchCount) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RunCgemmBatchedImpl(handle, transa, transb, m, n, k, alpha,
                      reinterpret_cast<const void*>(Aarray), lda,
                      reinterpret_cast<const void*>(Barray), ldb, beta,
                      reinterpret_cast<const void*>(Carray), ldc, batchCount,
                      "cublasCgemmBatched", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CgemmBatchedFn>(
      "cublas", "cublasCgemmBatched", handle, transa, transb, m, n, k, alpha, Aarray,
      lda, Barray, ldb, beta, Carray, ldc, batchCount);
}

extern "C" cublasStatus_t cublasCgemmBatched_64(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int64_t m, int64_t n, int64_t k, const cuComplex* alpha, const cuComplex* const Aarray[], int64_t lda, const cuComplex* const Barray[], int64_t ldb, const cuComplex* beta, cuComplex* const Carray[], int64_t ldc, int64_t batchCount) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RunCgemmBatchedImpl(handle, transa, transb, m, n, k, alpha,
                      reinterpret_cast<const void*>(Aarray), lda,
                      reinterpret_cast<const void*>(Barray), ldb, beta,
                      reinterpret_cast<const void*>(Carray), ldc, batchCount,
                      "cublasCgemmBatched_64", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CgemmBatched64Fn>(
      "cublas", "cublasCgemmBatched_64", handle, transa, transb, m, n, k, alpha,
      Aarray, lda, Barray, ldb, beta, Carray, ldc, batchCount);
}

// 6/17 + 7/17 · cublasCgemmStridedBatched / cublasCgemmStridedBatched_64。
extern "C" cublasStatus_t cublasCgemmStridedBatched(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const cuComplex* alpha, const cuComplex* A, int lda, long long strideA, const cuComplex* B, int ldb, long long strideB, const cuComplex* beta, cuComplex* C, int ldc, long long strideC, int batchCount) {
  CUstream stream = nullptr;
  if (AdmitTypedGemmCore(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta,
                         C, ldc, &stream)) {
    if (CheckBatchCount(batchCount)) {
      if (CheckStrides(batchCount, strideA, strideB, strideC,
                       ElemSizeOfKind(Kind::kCplx32))) {
        NoteTypedGemmLocal(kTypedGemmFamC);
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
        FinishLocalLaunch(RunStridedBatches(Kind::kCplx32, A, strideA, B, strideB, C,
                                            strideC, batchCount, g, stream),
                          "cublasCgemmStridedBatched", &done, &status);
        if (done) {
          return status;
        }
      }
    }
  }
  return opencuda::forward::ForwardCallInLibrary<CgemmStridedFn>(
      "cublas", "cublasCgemmStridedBatched", handle, transa, transb, m, n, k, alpha,
      A, lda, strideA, B, ldb, strideB, beta, C, ldc, strideC, batchCount);
}

extern "C" cublasStatus_t cublasCgemmStridedBatched_64(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int64_t m, int64_t n, int64_t k, const cuComplex* alpha, const cuComplex* A, int64_t lda, long long strideA, const cuComplex* B, int64_t ldb, long long strideB, const cuComplex* beta, cuComplex* C, int64_t ldc, long long strideC, int64_t batchCount) {
  CUstream stream = nullptr;
  if (AdmitTypedGemmCore(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta,
                         C, ldc, &stream)) {
    if (CheckBatchCount(batchCount)) {
      if (CheckStrides(batchCount, strideA, strideB, strideC,
                       ElemSizeOfKind(Kind::kCplx32))) {
        NoteTypedGemmLocal(kTypedGemmFamC);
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
        FinishLocalLaunch(RunStridedBatches(Kind::kCplx32, A, strideA, B, strideB, C,
                                            strideC, batchCount, g, stream),
                          "cublasCgemmStridedBatched_64", &done, &status);
        if (done) {
          return status;
        }
      }
    }
  }
  return opencuda::forward::ForwardCallInLibrary<CgemmStrided64Fn>(
      "cublas", "cublasCgemmStridedBatched_64", handle, transa, transb, m, n, k,
      alpha, A, lda, strideA, B, ldb, strideB, beta, C, ldc, strideC, batchCount);
}

// 8/17 + 9/17 · cublasCgemmEx / cublasCgemmEx_64（准入 C_32F）。
extern "C" cublasStatus_t cublasCgemmEx(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const cuComplex* alpha, const void* A, cudaDataType Atype, int lda, const void* B, cudaDataType Btype, int ldb, const cuComplex* beta, void* C, cudaDataType Ctype, int ldc) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RunCgemmExImpl(handle, transa, transb, m, n, k, alpha, A, Atype, lda, B, Btype, ldb,
                 beta, C, Ctype, ldc, "cublasCgemmEx", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CgemmExFn>(
      "cublas", "cublasCgemmEx", handle, transa, transb, m, n, k, alpha, A, Atype,
      lda, B, Btype, ldb, beta, C, Ctype, ldc);
}

extern "C" cublasStatus_t cublasCgemmEx_64(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int64_t m, int64_t n, int64_t k, const cuComplex* alpha, const void* A, cudaDataType Atype, int64_t lda, const void* B, cudaDataType Btype, int64_t ldb, const cuComplex* beta, void* C, cudaDataType Ctype, int64_t ldc) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RunCgemmExImpl(handle, transa, transb, m, n, k, alpha, A, Atype, lda, B, Btype, ldb,
                 beta, C, Ctype, ldc, "cublasCgemmEx_64", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CgemmEx64Fn>(
      "cublas", "cublasCgemmEx_64", handle, transa, transb, m, n, k, alpha, A, Atype,
      lda, B, Btype, ldb, beta, C, Ctype, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// 3m（8 个，EP 转发 —— 见文件头「3m 的 EP 裁决」）
// ════════════════════════════════════════════════════════════════════════════

// 10/17 · cublasCgemm3m。
extern "C" cublasStatus_t cublasCgemm3m(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const cuComplex* alpha, const cuComplex* A, int lda, const cuComplex* B, int ldb, const cuComplex* beta, cuComplex* C, int ldc) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  opencuda::cublas::typedgemm3m::RunCgemm3mV2(
      handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
      "cublasCgemm3m", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Cgemm3mFn>(
      "cublas", "cublasCgemm3m", handle, transa, transb, m, n, k, alpha, A, lda, B,
      ldb, beta, C, ldc);
}

// 11/17 · cublasCgemm3m_64。
extern "C" cublasStatus_t cublasCgemm3m_64(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int64_t m, int64_t n, int64_t k, const cuComplex* alpha, const cuComplex* A, int64_t lda, const cuComplex* B, int64_t ldb, const cuComplex* beta, cuComplex* C, int64_t ldc) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  opencuda::cublas::typedgemm3m::RunCgemm3mV2(
      handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
      "cublasCgemm3m_64", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Cgemm3m64Fn>(
      "cublas", "cublasCgemm3m_64", handle, transa, transb, m, n, k, alpha, A, lda,
      B, ldb, beta, C, ldc);
}

// 12/17 + 13/17 · cublasCgemm3mBatched / cublasCgemm3mBatched_64。
extern "C" cublasStatus_t cublasCgemm3mBatched(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const cuComplex* alpha, const cuComplex* const Aarray[], int lda, const cuComplex* const Barray[], int ldb, const cuComplex* beta, cuComplex* const Carray[], int ldc, int batchCount) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  opencuda::cublas::typedgemm3m::RunCgemm3mBatchedImpl(
      handle, transa, transb, m, n, k, alpha,
      reinterpret_cast<const void*>(Aarray), lda,
      reinterpret_cast<const void*>(Barray), ldb, beta,
      reinterpret_cast<const void*>(Carray), ldc, batchCount,
      "cublasCgemm3mBatched", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Cgemm3mBatchedFn>(
      "cublas", "cublasCgemm3mBatched", handle, transa, transb, m, n, k, alpha, Aarray,
      lda, Barray, ldb, beta, Carray, ldc, batchCount);
}

extern "C" cublasStatus_t cublasCgemm3mBatched_64(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int64_t m, int64_t n, int64_t k, const cuComplex* alpha, const cuComplex* const Aarray[], int64_t lda, const cuComplex* const Barray[], int64_t ldb, const cuComplex* beta, cuComplex* const Carray[], int64_t ldc, int64_t batchCount) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  opencuda::cublas::typedgemm3m::RunCgemm3mBatchedImpl(
      handle, transa, transb, m, n, k, alpha,
      reinterpret_cast<const void*>(Aarray), lda,
      reinterpret_cast<const void*>(Barray), ldb, beta,
      reinterpret_cast<const void*>(Carray), ldc, batchCount,
      "cublasCgemm3mBatched_64", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Cgemm3mBatched64Fn>(
      "cublas", "cublasCgemm3mBatched_64", handle, transa, transb, m, n, k, alpha,
      Aarray, lda, Barray, ldb, beta, Carray, ldc, batchCount);
}

// 14/17 + 15/17 · cublasCgemm3mStridedBatched / cublasCgemm3mStridedBatched_64。
extern "C" cublasStatus_t cublasCgemm3mStridedBatched(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const cuComplex* alpha, const cuComplex* A, int lda, long long strideA, const cuComplex* B, int ldb, long long strideB, const cuComplex* beta, cuComplex* C, int ldc, long long strideC, int batchCount) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  opencuda::cublas::typedgemm3m::RunCgemm3mStridedImpl(
      handle, transa, transb, m, n, k, alpha, A, lda, strideA, B, ldb, strideB,
      beta, C, ldc, strideC, batchCount, "cublasCgemm3mStridedBatched", &done,
      &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Cgemm3mStridedFn>(
      "cublas", "cublasCgemm3mStridedBatched", handle, transa, transb, m, n, k, alpha,
      A, lda, strideA, B, ldb, strideB, beta, C, ldc, strideC, batchCount);
}

extern "C" cublasStatus_t cublasCgemm3mStridedBatched_64(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int64_t m, int64_t n, int64_t k, const cuComplex* alpha, const cuComplex* A, int64_t lda, long long strideA, const cuComplex* B, int64_t ldb, long long strideB, const cuComplex* beta, cuComplex* C, int64_t ldc, long long strideC, int64_t batchCount) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  opencuda::cublas::typedgemm3m::RunCgemm3mStridedImpl(
      handle, transa, transb, m, n, k, alpha, A, lda, strideA, B, ldb, strideB,
      beta, C, ldc, strideC, batchCount, "cublasCgemm3mStridedBatched_64", &done,
      &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Cgemm3mStrided64Fn>(
      "cublas", "cublasCgemm3mStridedBatched_64", handle, transa, transb, m, n, k,
      alpha, A, lda, strideA, B, ldb, strideB, beta, C, ldc, strideC, batchCount);
}

// 16/17 + 17/17 · cublasCgemm3mEx / cublasCgemm3mEx_64。
extern "C" cublasStatus_t cublasCgemm3mEx(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const cuComplex* alpha, const void* A, cudaDataType Atype, int lda, const void* B, cudaDataType Btype, int ldb, const cuComplex* beta, void* C, cudaDataType Ctype, int ldc) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  opencuda::cublas::typedgemm3m::RunCgemm3mExImpl(
      handle, transa, transb, m, n, k, alpha, A, Atype, lda, B, Btype, ldb, beta,
      C, Ctype, ldc, "cublasCgemm3mEx", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Cgemm3mExFn>(
      "cublas", "cublasCgemm3mEx", handle, transa, transb, m, n, k, alpha, A, Atype,
      lda, B, Btype, ldb, beta, C, Ctype, ldc);
}

extern "C" cublasStatus_t cublasCgemm3mEx_64(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int64_t m, int64_t n, int64_t k, const cuComplex* alpha, const void* A, cudaDataType Atype, int64_t lda, const void* B, cudaDataType Btype, int64_t ldb, const cuComplex* beta, void* C, cudaDataType Ctype, int64_t ldc) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  opencuda::cublas::typedgemm3m::RunCgemm3mExImpl(
      handle, transa, transb, m, n, k, alpha, A, Atype, lda, B, Btype, ldb, beta,
      C, Ctype, ldc, "cublasCgemm3mEx_64", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Cgemm3mEx64Fn>(
      "cublas", "cublasCgemm3mEx_64", handle, transa, transb, m, n, k, alpha, A,
      Atype, lda, B, Btype, ldb, beta, C, Ctype, ldc);
}