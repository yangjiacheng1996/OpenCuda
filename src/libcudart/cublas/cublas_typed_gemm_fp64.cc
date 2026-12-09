// OpenCuda · cuBLAS · **D 族** typed GEMM（fp64；本地路径 = 新 LaunchGemmFp64）
//
// 任务：T-cublas-typed-gemm-family · SA-0115（层 ②：fp64 Dgemm 新内核）
//
// ── 本文件负责的符号（9 个；full_surface 实核，官方 libcublas.so.13 全部导出）──
//
//   cublasDgemm                    V1 base —— **本地**（trans 字符 {'n','N','t','T'}）
//   cublasDgemm_v2                 V2（int 维度）
//   cublasDgemm_v2_64              V2 的 64 位索引变体
//   cublasDgemmBatched             设备指针数组批量
//   cublasDgemmBatched_64          同上（int64 维度）
//   cublasDgemmStridedBatched      strided 批量
//   cublasDgemmStridedBatched_64   同上（int64 维度）
//   cublasDgemmGroupedBatched      分组批量
//   cublasDgemmGroupedBatched_64   同上（int64）
//
// ── 层 ②（fp64 新内核）──────────────────────────────────────────────────────
//
//   路由目标 = 新内核 gemm_fp64_kernel.cu（gemm_kernel.cu 同构 tiling 的 double
//   实例化，朴素 fp64 FFMA 累加）经新启动器 LaunchGemmFp64 公共 API 启动。
//   **既有 gemm_kernel.cu / gemm_launcher.* 零改动**（任务书红线 B）。
//   批量语义 = 同 stream 循环启动（SA-0105 同款）。
//
// ── V1 base（cublasDgemm）为什么是本地而非 EP ─────────────────────────────────
//
//   与 cublasSgemm（V1 fp32，EP 转发 —— 官方行为非标准 GEMM）不同：D 的 V1 base
//   2026-12-09/10 探针钉死**正确**（~/sa0115/probe/probe_base_v1.cc）：
//     * NN：与 _v2 逐位一致（max|v1-v2|=0），与 fp64 参考差 1.8e-15；
//     * 't'：A^T 存储下与参考差 1.8e-15（'t' 语义正确）。
//   → V1 语义 = V2 语义（无 handle · double 传值 · 列主序 · N/T），本地路径。
//   trans 字符集 {'n','N','t','T'} → 本地；{'c','C'/其他} → 转发（共轭语义未探针）。
//
// ── 口径（任务书红线 A）──────────────────────────────────────────────────────
//
//   gemm = 容差（先例 SA-0095）：本内核朴素 fp64 累加，官方 fp64 GEMM 内部用
//   分块/split-K（累加序不可净室复刻）→ 与官方**不逐位**；探针实测官方 Dgemm
//   对 fp64 参考误差 ≤1.4e-12 相对（128³ / k=1024），本内核同量级 → 单测容差
//   rtol=1e-10/atol=1e-11（>70× 裕量）。跨运行自洽保留（同内核同输入 → 逐位）。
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
//   * v1 base 名（cublasDgemm）在 cublas_v2.h 有 #define → _v2 兼容宏，但本文件
//     **不含** cublas_v2.h（只含 cublas_api.h —— 不声明 base 名、无宏）→ 定义不被改写。

#include <cublas_api.h>
#include <cuda.h>  // CUresult / CUstream / CUdeviceptr（不调用任何驱动的头文件函数）

#include <cstdint>
#include <vector>

#include "forward/forward_dispatch.h"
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
using opencuda::cublas::typedgemm::RunTypedGemmGroupedImpl;
using opencuda::cublas::typedgemm::TypedGemmDesc;
using opencuda::cublas::NoteTypedGemmLocal;
using opencuda::cublas::NoteTypedGemmReject;
using opencuda::cublas::kTypedGemmFamD;
using opencuda::cublas::typedgemm::kRDeviceArray;
using opencuda::cublas::typedgemm::kRNullHandle;
using opencuda::cublas::typedgemm::kRNullPointer;
using opencuda::cublas::typedgemm::kRShapeMnk;
using opencuda::cublas::typedgemm::kRStride;
using opencuda::cublas::typedgemm::kRTransA;
using opencuda::cublas::typedgemm::kRTransB;

// ── 9 个官方签名的显式 typedef（逐字对齐 cublas_api.h / cublas.h）───────────────

// V1 base（cublas.h）：void 返回 · 无 handle · char trans · alpha/beta 传值。
using DgemmV1Fn = void (*)(char, char, int, int, int, double, const double*, int,
                           const double*, int, double, double*, int);
// V2（int 维度）。
using DgemmV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                                     int, int, int, const double*, const double*, int,
                                     const double*, int, const double*, double*, int);
// V2 _64。
using Dgemm64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                                     int64_t, int64_t, int64_t, const double*,
                                     const double*, int64_t, const double*, int64_t,
                                     const double*, double*, int64_t);
// Batched（32 / 64）。
using DgemmBatchedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                          cublasOperation_t, int, int, int,
                                          const double*, const double* const*, int,
                                          const double* const*, int, const double*,
                                          double* const*, int, int);
using DgemmBatched64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                            cublasOperation_t, int64_t, int64_t, int64_t,
                                            const double*, const double* const*, int64_t,
                                            const double* const*, int64_t, const double*,
                                            double* const*, int64_t, int64_t);
// StridedBatched（32 / 64）。
using DgemmStridedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                          cublasOperation_t, int, int, int,
                                          const double*, const double*, int, long long,
                                          const double*, int, long long, const double*,
                                          double*, int, long long, int);
using DgemmStrided64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                            cublasOperation_t, int64_t, int64_t, int64_t,
                                            const double*, const double*, int64_t,
                                            long long, const double*, int64_t, long long,
                                            const double*, double*, int64_t, long long,
                                            int64_t);
// GroupedBatched（32 / 64）。
using DgemmGroupedFn = cublasStatus_t (*)(cublasHandle_t, const cublasOperation_t*,
                                          const cublasOperation_t*, const int*,
                                          const int*, const int*, const double*,
                                          const double* const*, const int*,
                                          const double* const*, const int*, const double*,
                                          double* const*, const int*, int, const int*);
using DgemmGrouped64Fn = cublasStatus_t (*)(cublasHandle_t, const cublasOperation_t*,
                                            const cublasOperation_t*, const int64_t*,
                                            const int64_t*, const int64_t*, const double*,
                                            const double* const*, const int64_t*,
                                            const double* const*, const int64_t*,
                                            const double*, double* const*, const int64_t*,
                                            int64_t, const int64_t*);

// ── V1 base 的准入（无 handle · 无 pointer mode · char trans）──────────────────
//
// trans 字符集 {'n','N','t','T'} → 本地；其余（{'c','C'/其他}）→ 转发。
// 返回 true → 准入通过；false → 调用方转发。
bool AdmitDgemmV1(char transa, char transb, int64_t m, int64_t n, int64_t k,
                  const void* A, int64_t lda, const void* B, int64_t ldb,
                  const void* C, int64_t ldc) {
  // ② 指针非空（官方对 NULL 的行为由官方定义 → 转发）。
  if (A == nullptr || B == nullptr || C == nullptr) {
    NoteTypedGemmReject(kRNullPointer);
    return false;
  }
  // ③ trans 字符：'n'/'N' → N；'t'/'T' → T；其余 → 转发（共轭语义未探针）。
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
  // ④ 维度必须为正。
  if (!CheckShapeMnk(m, n, k)) {
    return false;
  }
  // ⑥ leading dimension（列主序；CheckLeadingDim 内部按 trans 算 a_rows/b_rows）。
  if (!CheckLeadingDim(ta_n ? CUBLAS_OP_N : CUBLAS_OP_T,
                       tb_n ? CUBLAS_OP_N : CUBLAS_OP_T, m, k, n, lda, ldb, ldc)) {
    return false;
  }
  // ⑦ 尺寸上限。
  if (!CheckDimRange(m, n, k, lda, ldb, ldc)) {
    return false;
  }
  return true;
}

// ── V2 _64 的本地启动 ─────────────────────────────────────────────────────────
void LaunchDgemm64(cublasOperation_t transa, cublasOperation_t transb, int64_t m,
                   int64_t n, int64_t k, const double* alpha, const double* A,
                   int64_t lda, const double* B, int64_t ldb, const double* beta,
                   double* C, int64_t ldc, CUstream stream, const char* symbol_name,
                   bool* done, cublasStatus_t* status) {
  NoteTypedGemmLocal(kTypedGemmFamD);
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
  FinishLocalLaunch(opencuda::cublas::typedgemm::LaunchTypedGemm(Kind::kFp64, g),
                    symbol_name, done, status);
}

// ── Batched 的共用体（32/64；设备指针数组读回 + 循环启动）──────────────────────
void RunDgemmBatchedImpl(cublasHandle_t handle, cublasOperation_t transa,
                         cublasOperation_t transb, int64_t m, int64_t n, int64_t k,
                         const double* alpha, const void* Aarray, int64_t lda,
                         const void* Barray, int64_t ldb, const double* beta,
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
  NoteTypedGemmLocal(kTypedGemmFamD);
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
  FinishLocalLaunch(RunEntryBatches(Kind::kFp64, a_entries.data(), b_entries.data(),
                                    c_entries.data(), batch_count, g, stream),
                    symbol_name, done, status);
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1/9 · cublasDgemm —— V1 base（本地：trans 字符 {'n','N','t','T'}）
// ════════════════════════════════════════════════════════════════════════════

// ⚠ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" void cublasDgemm(char transa, char transb, int m, int n, int k, double alpha, const double* A, int lda, const double* B, int ldb, double beta, double* C, int ldc) {
  if (AdmitDgemmV1(transa, transb, m, n, k, A, lda, B, ldb, C, ldc)) {
    NoteTypedGemmLocal(kTypedGemmFamD);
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
    // V1 无 handle → legacy 默认流（nullptr；与 SA-0113 rot V1 同款）。
    g.trans_a = (transa == 't' || transa == 'T');
    g.trans_b = (transb == 't' || transb == 'T');
    g.alpha = &alpha;  // 栈上传值参数（作用域内有效）
    g.beta = &beta;
    g.stream = nullptr;
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    bool done = false;
    FinishLocalLaunch(opencuda::cublas::typedgemm::LaunchTypedGemm(Kind::kFp64, g),
                      "cublasDgemm", &done, &status);
    if (done) {
      return;  // V1 返回 void：本地路径成功/驱动错误都已打点，直接返回。
    }
    // 无上下文（一批都没启动）→ 转发放行。
  }
  opencuda::forward::ForwardCallInLibrary<DgemmV1Fn>(
      "cublas", "cublasDgemm", transa, transb, m, n, k, alpha, A, lda, B, ldb, beta,
      C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// 2/9 · cublasDgemm_v2 —— V2（int 维度）
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasDgemm_v2(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const double* alpha, const double* A, int lda, const double* B, int ldb, const double* beta, double* C, int ldc) {
  CUstream stream = nullptr;
  if (AdmitTypedGemmCore(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta,
                         C, ldc, &stream)) {
    bool done = false;
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    LaunchDgemm64(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                  stream, "cublasDgemm_v2", &done, &status);
    if (done) {
      return status;
    }
  }
  return opencuda::forward::ForwardCallInLibrary<DgemmV2Fn>(
      "cublas", "cublasDgemm_v2", handle, transa, transb, m, n, k, alpha, A, lda, B,
      ldb, beta, C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// 3/9 · cublasDgemm_v2_64 —— V2 的 64 位索引变体
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasDgemm_v2_64(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int64_t m, int64_t n, int64_t k, const double* alpha, const double* A, int64_t lda, const double* B, int64_t ldb, const double* beta, double* C, int64_t ldc) {
  CUstream stream = nullptr;
  if (AdmitTypedGemmCore(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta,
                         C, ldc, &stream)) {
    bool done = false;
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    LaunchDgemm64(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                  stream, "cublasDgemm_v2_64", &done, &status);
    if (done) {
      return status;
    }
  }
  return opencuda::forward::ForwardCallInLibrary<Dgemm64Fn>(
      "cublas", "cublasDgemm_v2_64", handle, transa, transb, m, n, k, alpha, A, lda,
      B, ldb, beta, C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// 4/9 + 5/9 · cublasDgemmBatched / cublasDgemmBatched_64
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasDgemmBatched(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const double* alpha, const double* const Aarray[], int lda, const double* const Barray[], int ldb, const double* beta, double* const Carray[], int ldc, int batchCount) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RunDgemmBatchedImpl(handle, transa, transb, m, n, k, alpha,
                      reinterpret_cast<const void*>(Aarray), lda,
                      reinterpret_cast<const void*>(Barray), ldb, beta,
                      reinterpret_cast<const void*>(Carray), ldc, batchCount,
                      "cublasDgemmBatched", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DgemmBatchedFn>(
      "cublas", "cublasDgemmBatched", handle, transa, transb, m, n, k, alpha, Aarray,
      lda, Barray, ldb, beta, Carray, ldc, batchCount);
}

extern "C" cublasStatus_t cublasDgemmBatched_64(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int64_t m, int64_t n, int64_t k, const double* alpha, const double* const Aarray[], int64_t lda, const double* const Barray[], int64_t ldb, const double* beta, double* const Carray[], int64_t ldc, int64_t batchCount) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RunDgemmBatchedImpl(handle, transa, transb, m, n, k, alpha,
                      reinterpret_cast<const void*>(Aarray), lda,
                      reinterpret_cast<const void*>(Barray), ldb, beta,
                      reinterpret_cast<const void*>(Carray), ldc, batchCount,
                      "cublasDgemmBatched_64", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DgemmBatched64Fn>(
      "cublas", "cublasDgemmBatched_64", handle, transa, transb, m, n, k, alpha,
      Aarray, lda, Barray, ldb, beta, Carray, ldc, batchCount);
}

// ════════════════════════════════════════════════════════════════════════════
// 6/9 + 7/9 · cublasDgemmStridedBatched / cublasDgemmStridedBatched_64
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasDgemmStridedBatched(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const double* alpha, const double* A, int lda, long long strideA, const double* B, int ldb, long long strideB, const double* beta, double* C, int ldc, long long strideC, int batchCount) {
  CUstream stream = nullptr;
  if (AdmitTypedGemmCore(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta,
                         C, ldc, &stream)) {
    if (CheckBatchCount(batchCount)) {
      // 负 stride → 转发（沿 SA-0021/0105 先例；探针实证官方支持 base+i*stride，
      // 本地支持留待后续批次扩面）。
      if (CheckStrides(batchCount, strideA, strideB, strideC,
                       ElemSizeOfKind(Kind::kFp64))) {
        NoteTypedGemmLocal(kTypedGemmFamD);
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
        FinishLocalLaunch(RunStridedBatches(Kind::kFp64, A, strideA, B, strideB, C,
                                            strideC, batchCount, g, stream),
                          "cublasDgemmStridedBatched", &done, &status);
        if (done) {
          return status;
        }
      }
    }
  }
  return opencuda::forward::ForwardCallInLibrary<DgemmStridedFn>(
      "cublas", "cublasDgemmStridedBatched", handle, transa, transb, m, n, k, alpha,
      A, lda, strideA, B, ldb, strideB, beta, C, ldc, strideC, batchCount);
}

extern "C" cublasStatus_t cublasDgemmStridedBatched_64(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int64_t m, int64_t n, int64_t k, const double* alpha, const double* A, int64_t lda, long long strideA, const double* B, int64_t ldb, long long strideB, const double* beta, double* C, int64_t ldc, long long strideC, int64_t batchCount) {
  CUstream stream = nullptr;
  if (AdmitTypedGemmCore(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta,
                         C, ldc, &stream)) {
    if (CheckBatchCount(batchCount)) {
      if (CheckStrides(batchCount, strideA, strideB, strideC,
                       ElemSizeOfKind(Kind::kFp64))) {
        NoteTypedGemmLocal(kTypedGemmFamD);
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
        FinishLocalLaunch(RunStridedBatches(Kind::kFp64, A, strideA, B, strideB, C,
                                            strideC, batchCount, g, stream),
                          "cublasDgemmStridedBatched_64", &done, &status);
        if (done) {
          return status;
        }
      }
    }
  }
  return opencuda::forward::ForwardCallInLibrary<DgemmStrided64Fn>(
      "cublas", "cublasDgemmStridedBatched_64", handle, transa, transb, m, n, k,
      alpha, A, lda, strideA, B, ldb, strideB, beta, C, ldc, strideC, batchCount);
}

// ════════════════════════════════════════════════════════════════════════════
// 8/9 + 9/9 · cublasDgemmGroupedBatched / cublasDgemmGroupedBatched_64
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasDgemmGroupedBatched(cublasHandle_t handle, const cublasOperation_t transa_array[], const cublasOperation_t transb_array[], const int m_array[], const int n_array[], const int k_array[], const double alpha_array[], const double* const Aarray[], const int lda_array[], const double* const Barray[], const int ldb_array[], const double beta_array[], double* const Carray[], const int ldc_array[], int group_count, const int group_size[]) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RunTypedGemmGroupedImpl<int, double>(
      Kind::kFp64, kTypedGemmFamD, handle, transa_array, transb_array, m_array,
      n_array, k_array, alpha_array, reinterpret_cast<const void*>(Aarray),
      lda_array, reinterpret_cast<const void*>(Barray), ldb_array, beta_array,
      reinterpret_cast<const void*>(Carray), ldc_array, group_count, group_size,
      "cublasDgemmGroupedBatched", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DgemmGroupedFn>(
      "cublas", "cublasDgemmGroupedBatched", handle, transa_array, transb_array,
      m_array, n_array, k_array, alpha_array, Aarray, lda_array, Barray, ldb_array,
      beta_array, Carray, ldc_array, group_count, group_size);
}

extern "C" cublasStatus_t cublasDgemmGroupedBatched_64(cublasHandle_t handle, const cublasOperation_t transa_array[], const cublasOperation_t transb_array[], const int64_t m_array[], const int64_t n_array[], const int64_t k_array[], const double alpha_array[], const double* const Aarray[], const int64_t lda_array[], const double* const Barray[], const int64_t ldb_array[], const double beta_array[], double* const Carray[], const int64_t ldc_array[], int64_t group_count, const int64_t group_size[]) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RunTypedGemmGroupedImpl<int64_t, double>(
      Kind::kFp64, kTypedGemmFamD, handle, transa_array, transb_array, m_array,
      n_array, k_array, alpha_array, reinterpret_cast<const void*>(Aarray),
      lda_array, reinterpret_cast<const void*>(Barray), ldb_array, beta_array,
      reinterpret_cast<const void*>(Carray), ldc_array, group_count, group_size,
      "cublasDgemmGroupedBatched_64", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DgemmGrouped64Fn>(
      "cublas", "cublasDgemmGroupedBatched_64", handle, transa_array, transb_array,
      m_array, n_array, k_array, alpha_array, Aarray, lda_array, Barray, ldb_array,
      beta_array, Carray, ldc_array, group_count, group_size);
}