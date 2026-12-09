// OpenCuda · cuBLAS · **S 族** typed GEMM（fp32；本地路径 = 既有 LaunchGemmFp32）
//
// 任务：T-cublas-typed-gemm-family · SA-0115（类 (iii) 爬坡第六 batch · 层 ①）
//
// ── 本文件负责的符号（9 个；full_surface 实核，官方 libcublas.so.13 全部导出）──
//
//   cublasSgemm               V1 base —— **EP 转发**（官方行为非标准 GEMM，见下）
//   cublasSgemm_v2_64         V2 的 64 位索引变体
//   cublasSgemmBatched        设备指针数组批量
//   cublasSgemmBatched_64     同上（int64 维度）
//   cublasSgemmEx             泛型入口（Atype 参数；准入 R_32F）
//   cublasSgemmEx_64          同上（int64 维度）
//   cublasSgemmGroupedBatched    分组批量（主机维度数组 + 设备指针数组）
//   cublasSgemmGroupedBatched_64 同上（int64）
//   cublasSgemmStridedBatched_64 strided 批量（int64 维度 + long long stride）
//
//   （cublasSgemm_v2 / cublasSgemmStridedBatched 已是 T —— SA-0020/0021，本批不动。）
//
// ── 层 ①（复用层）：零新内核 ──────────────────────────────────────────────────
//
//   路由目标 = SA-0019/0020/0021 已验证、SA-0105 已接线的既有 fp32 内核
//   （gemm_kernel.cu 的 gemm_sgemm_fp32，Kahan 补偿累加）经 LaunchGemmFp32
//   公共 API 启动。批量语义 = **同 stream 循环启动**（SA-0105 同款；单次启动的
//   strided/grouped 内核是后续优化批，本文件诚实标注）。
//
// ── cublasSgemm（V1 base）为什么是 EP 转发（2026-12-09/10 探针钉死）─────────────
//
//   SA-0015 实测：以 _v2 原型误调 base 符号 → 「illegal value + SUCCESS + 全 0」。
//   本批用**正确 V1 ABI**（cublas.h：void 返回 · 无 handle · char transa/transb ·
//   alpha/beta 传值）重探（~/sa0115/probe/probe_base_v1.cc）：
//     * 1×1×1 + alpha/beta 语义**正确**（T1/T2/T3 全 match）；
//     * 5×4×6 与 fp64 参考差 **17.3**（非标准 GEMM）；行优先解读/行优先打包两个
//       假设均不成立（84.1 / 69.1）；'t' 语义异常（A^T 存储下结果 ≠ NN）；
//     * 确定性成立（同输入两遍逐位）。
//   → 官方 V1 fp32 GEMM 的行为**不是标准 GEMM 且钉不死** → EP 出口：强定义存在、
//     一律转发官方（v1_base_ep 计数），官方自己面对。D/C/Z 的 V1 base 实测正确
//     （NN + 't' 钉死）→ 本地路径（见 cublas_typed_gemm_fp64.cc / _c.cc / _z.cc）。
//
// ── SgemmEx 的准入面（ex 探针实证；rc=0 ≠ 支持）────────────────────────────────
//
//   cublasSgemmEx **无** computeType/algo 参数（比 GemmEx 少两个）→ 类型即准入：
//   Atype==Btype==Ctype==CUDA_R_32F → 本地（与 Sgemm_v2 逐位一致，ex 探针实证）；
//   ⚠ R_16F/R_16BF：官方回 **rc=0 但输出是垃圾**（max|diff| 1.5e34 / 4.2e30）
//     → 非准入类型一律转发（SA-0114 坑#8 同款）；R_64F/C_*/混合/fp8：rc=15。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D）：9 个符号全部由 libcublas.so.13 导出；libcublasLt 不导出 →
// 库标识 = "cublas"。钩子 opencuda_cublas_typedgemm_* 只出现在本产物（carriers
// hook_patterns = opencuda_cublas_*）。
//
// ── 签名陷阱与注释风格（SA-0097/0105/0113 同款纪律）───────────────────────────
//
//   * 兜底转发一律**显式 typedef**（9 个 Fn 手写，逐字对齐 cublas_api.h / cublas.h）；
//   * gen_forwarders.py 按「行首完整定义形态」扫强定义 → 强定义**写在一行里**，
//     且本文件只用 // 行注释、注释里不写任何符号的完整定义形态；
//   * v1 base 名（cublasSgemm）在 cublas_v2.h 有 #define → _v2 兼容宏，但本文件
//     **不含** cublas_v2.h（只含 cublas_api.h —— 不声明 base 名、无宏）→ 定义不被改写。

#include <cublas_api.h>
#include <cuda.h>  // CUresult / CUstream / CUdeviceptr（不调用任何驱动的头文件函数）

#include <cstdint>
#include <vector>

#include "forward/forward_dispatch.h"
#include "libcudart/cublas/cublas_typed_gemm_common.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

using opencuda::cublas::typedgemm::CheckBatchCount;
using opencuda::cublas::typedgemm::CheckDimRange;
using opencuda::cublas::typedgemm::CheckLeadingDim;
using opencuda::cublas::typedgemm::CheckPointerModeHost;
using opencuda::cublas::typedgemm::CheckShapeMnk;
using opencuda::cublas::typedgemm::CheckStrides;
using opencuda::cublas::typedgemm::CheckTrans;
using opencuda::cublas::typedgemm::ComputeBatchOffsetBytes;
using opencuda::cublas::typedgemm::DriverSubsetRef;
using opencuda::cublas::typedgemm::ElemSizeOfKind;
using opencuda::cublas::typedgemm::FinishLocalLaunch;
using opencuda::cublas::typedgemm::Kind;
using opencuda::cublas::typedgemm::ReadDevicePtrArray;
using opencuda::cublas::typedgemm::ResolveStream;
using opencuda::cublas::typedgemm::RunEntryBatches;
using opencuda::cublas::typedgemm::RunStridedBatches;
using opencuda::cublas::typedgemm::TypedGemmDesc;
using opencuda::cublas::NoteTypedGemmLocal;
using opencuda::cublas::NoteTypedGemmReject;
using opencuda::cublas::typedgemm::kRBatchCount;
using opencuda::cublas::typedgemm::kRDeviceArray;
using opencuda::cublas::typedgemm::kRDimTooLarge;
using opencuda::cublas::typedgemm::kRGroupShape;
using opencuda::cublas::typedgemm::kRLeadingDim;
using opencuda::cublas::typedgemm::kRNullHandle;
using opencuda::cublas::typedgemm::kRNullPointer;
using opencuda::cublas::typedgemm::kRPointerMode;
using opencuda::cublas::typedgemm::kRShapeMnk;
using opencuda::cublas::typedgemm::kRStride;
using opencuda::cublas::typedgemm::kRTransA;
using opencuda::cublas::typedgemm::kRTransB;
using opencuda::cublas::typedgemm::kRType;
using opencuda::cublas::typedgemm::kRV1BaseEp;

// ── 9 个官方签名的显式 typedef（逐字对齐 cublas_api.h / cublas.h）───────────────

// V1 base（cublas.h）：void 返回 · 无 handle · char trans · alpha/beta 传值。
using SgemmV1Fn = void (*)(char, char, int, int, int, float, const float*, int,
                           const float*, int, float, float*, int);
// V2 _64。
using Sgemm64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                                     int64_t, int64_t, int64_t, const float*,
                                     const float*, int64_t, const float*, int64_t,
                                     const float*, float*, int64_t);
// Batched（32 / 64）。
using SgemmBatchedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                          cublasOperation_t, int, int, int,
                                          const float*, const float* const*, int,
                                          const float* const*, int, const float*,
                                          float* const*, int, int);
using SgemmBatched64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                            cublasOperation_t, int64_t, int64_t, int64_t,
                                            const float*, const float* const*, int64_t,
                                            const float* const*, int64_t, const float*,
                                            float* const*, int64_t, int64_t);
// Ex（32 / 64；⚠ 无 computeType/algo 参数）。
using SgemmExFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                                     int, int, int, const float*, const void*,
                                     cudaDataType, int, const void*, cudaDataType, int,
                                     const float*, void*, cudaDataType, int);
using SgemmEx64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                                       int64_t, int64_t, int64_t, const float*,
                                       const void*, cudaDataType, int64_t, const void*,
                                       cudaDataType, int64_t, const float*, void*,
                                       cudaDataType, int64_t);
// GroupedBatched（32 / 64）。
using SgemmGroupedFn = cublasStatus_t (*)(cublasHandle_t, const cublasOperation_t*,
                                          const cublasOperation_t*, const int*,
                                          const int*, const int*, const float*,
                                          const float* const*, const int*,
                                          const float* const*, const int*, const float*,
                                          float* const*, const int*, int, const int*);
using SgemmGrouped64Fn = cublasStatus_t (*)(cublasHandle_t, const cublasOperation_t*,
                                            const cublasOperation_t*, const int64_t*,
                                            const int64_t*, const int64_t*, const float*,
                                            const float* const*, const int64_t*,
                                            const float* const*, const int64_t*,
                                            const float*, float* const*, const int64_t*,
                                            int64_t, const int64_t*);
// StridedBatched_64。
using SgemmStrided64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                            cublasOperation_t, int64_t, int64_t, int64_t,
                                            const float*, const float*, int64_t,
                                            long long, const float*, int64_t, long long,
                                            const float*, float*, int64_t, long long,
                                            int64_t);

// ── V2 _64 的共用体（准入 → 本地启动）──────────────────────────────────────────

// 准入检查链：**复用共享核心**（cublas_typed_gemm_common.h 的 AdmitTypedGemmCore，
// ①–⑧ scalar-agnostic）—— S/D/C/Z 四族共用同一条链。本包装只为调用点命名简洁。
inline bool AdmitSgemmCore(cublasHandle_t handle, cublasOperation_t transa,
                           cublasOperation_t transb, int64_t m, int64_t n, int64_t k,
                           const void* alpha, const void* A, int64_t lda, const void* B,
                           int64_t ldb, const void* beta, const void* C, int64_t ldc,
                           CUstream* stream) {
  return opencuda::cublas::typedgemm::AdmitTypedGemmCore(
      handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, stream);
}

// V2 _64 的本地启动（准入通过后）。
void LaunchSgemm64(cublasOperation_t transa, cublasOperation_t transb, int64_t m,
                   int64_t n, int64_t k, const float* alpha, const float* A,
                   int64_t lda, const float* B, int64_t ldb, const float* beta,
                   float* C, int64_t ldc, CUstream stream, const char* symbol_name,
                   bool* done, cublasStatus_t* status) {
  NoteTypedGemmLocal(opencuda::cublas::kTypedGemmFamS);
  TypedGemmDesc g;
  g.a = A;
  g.b = B;
  g.c = C;
  g.m = static_cast<int>(m);  // ⑦ 已保证 ≤ INT32_MAX 且 > 0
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
  FinishLocalLaunch(opencuda::cublas::typedgemm::LaunchTypedGemm(Kind::kFp32, g),
                    symbol_name, done, status);
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1/9 · cublasSgemm —— V1 base（EP 转发：官方行为非标准 GEMM，探针钉不死）
// ════════════════════════════════════════════════════════════════════════════

// ⚠ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" void cublasSgemm(char transa, char transb, int m, int n, int k, float alpha, const float* A, int lda, const float* B, int ldb, float beta, float* C, int ldc) {
  // EP 出口：一律转发官方（v1_base_ep 计数归因）。理由见文件头「cublasSgemm
  // 为什么是 EP 转发」—— 官方 V1 fp32 GEMM 的行为不是标准 GEMM（5×4×6 与参考
  // 差 17.3；'t' 语义异常），本地「修正版」会与官方不一致（红线 A：官方行为是
  // 唯一真相）→ 转发，官方自己面对。
  NoteTypedGemmReject(kRV1BaseEp);
  opencuda::forward::ForwardCallInLibrary<SgemmV1Fn>(
      "cublas", "cublasSgemm", transa, transb, m, n, k, alpha, A, lda, B, ldb,
      beta, C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// 2/9 · cublasSgemm_v2_64 —— V2 的 64 位索引变体（范围检查后复用 fp32 路径）
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSgemm_v2_64(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int64_t m, int64_t n, int64_t k, const float* alpha, const float* A, int64_t lda, const float* B, int64_t ldb, const float* beta, float* C, int64_t ldc) {
  CUstream stream = nullptr;
  if (AdmitSgemmCore(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta,
                     C, ldc, &stream)) {
    bool done = false;
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    LaunchSgemm64(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                  stream, "cublasSgemm_v2_64", &done, &status);
    if (done) {
      return status;
    }
  }
  return opencuda::forward::ForwardCallInLibrary<Sgemm64Fn>(
      "cublas", "cublasSgemm_v2_64", handle, transa, transb, m, n, k, alpha, A, lda,
      B, ldb, beta, C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// 3/9 + 4/9 · cublasSgemmBatched / cublasSgemmBatched_64 —— 设备指针数组批量
// ════════════════════════════════════════════════════════════════════════════

namespace {

// 32/64 共用体（维度 int64 → 32 位符号在调用点加宽）。
// 批量语义 = 设备指针数组读回主机 + 同 stream 循环启动（SA-0105 同款；
// 每次调用一次主机同步停顿 —— 性能限制，诚实标注；观测面 = 0 调用）。
// ⚠ Aarray/Barray/Carray 是**设备指针数组的基址** —— 这里以 opaque void* 承载
//   （ReadDevicePtrArray 按原始字节读回，元素类型无关）；调用点在 extern "C"
//   边界做 reinterpret_cast（typed 指针数组 → void*，只做空检查与读基址，
//   从不解引用为 float*）。
void RunSgemmBatchedImpl(cublasHandle_t handle, cublasOperation_t transa,
                         cublasOperation_t transb, int64_t m, int64_t n, int64_t k,
                         const float* alpha, const void* Aarray, int64_t lda,
                         const void* Barray, int64_t ldb, const float* beta,
                         const void* Carray, int64_t ldc, int64_t batch_count,
                         const char* symbol_name, bool* done, cublasStatus_t* status) {
  *done = false;
  CUstream stream = nullptr;
  if (!AdmitSgemmCore(handle, transa, transb, m, n, k, alpha, Aarray, lda, Barray,
                      ldb, beta, Carray, ldc, &stream)) {
    return;
  }
  if (!CheckBatchCount(batch_count)) {
    return;
  }
  // 设备指针数组读回（Aarray/Barray/Carray 各 batch_count 条目；读不回 /
  // 条目空 / 捕获中 → device_array + 转发；此时一个内核都没启动，整体转发安全）。
  std::vector<void*> a_entries;
  std::vector<void*> b_entries;
  std::vector<void*> c_entries;
  if (!ReadDevicePtrArray(Aarray, batch_count, &a_entries, stream) ||
      !ReadDevicePtrArray(Barray, batch_count, &b_entries, stream) ||
      !ReadDevicePtrArray(Carray, batch_count, &c_entries, stream)) {
    NoteTypedGemmReject(kRDeviceArray);
    return;
  }
  NoteTypedGemmLocal(opencuda::cublas::kTypedGemmFamS);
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
  FinishLocalLaunch(RunEntryBatches(Kind::kFp32, a_entries.data(), b_entries.data(),
                                    c_entries.data(), batch_count, g, stream),
                    symbol_name, done, status);
}

}  // namespace

extern "C" cublasStatus_t cublasSgemmBatched(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const float* alpha, const float* const Aarray[], int lda, const float* const Barray[], int ldb, const float* beta, float* const Carray[], int ldc, int batchCount) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RunSgemmBatchedImpl(handle, transa, transb, m, n, k, alpha,
                      reinterpret_cast<const void*>(Aarray), lda,
                      reinterpret_cast<const void*>(Barray), ldb, beta,
                      reinterpret_cast<const void*>(Carray), ldc, batchCount,
                      "cublasSgemmBatched", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SgemmBatchedFn>(
      "cublas", "cublasSgemmBatched", handle, transa, transb, m, n, k, alpha, Aarray,
      lda, Barray, ldb, beta, Carray, ldc, batchCount);
}

extern "C" cublasStatus_t cublasSgemmBatched_64(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int64_t m, int64_t n, int64_t k, const float* alpha, const float* const Aarray[], int64_t lda, const float* const Barray[], int64_t ldb, const float* beta, float* const Carray[], int64_t ldc, int64_t batchCount) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RunSgemmBatchedImpl(handle, transa, transb, m, n, k, alpha,
                      reinterpret_cast<const void*>(Aarray), lda,
                      reinterpret_cast<const void*>(Barray), ldb, beta,
                      reinterpret_cast<const void*>(Carray), ldc, batchCount,
                      "cublasSgemmBatched_64", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SgemmBatched64Fn>(
      "cublas", "cublasSgemmBatched_64", handle, transa, transb, m, n, k, alpha, Aarray,
      lda, Barray, ldb, beta, Carray, ldc, batchCount);
}

// ════════════════════════════════════════════════════════════════════════════
// 5/9 + 6/9 · cublasSgemmEx / cublasSgemmEx_64 —— 泛型入口（准入 R_32F）
// ════════════════════════════════════════════════════════════════════════════

namespace {

// 32/64 共用体。⚠ SgemmEx 无 computeType/algo 参数 → 类型即准入：
// Atype==Btype==Ctype==CUDA_R_32F 才本地（ex 探针：与 Sgemm_v2 逐位一致）；
// 其余类型转发（⚠ R_16F/R_16BF 官方回 rc=0 但输出垃圾 —— rc=0 ≠ 支持）。
void RunSgemmExImpl(cublasHandle_t handle, cublasOperation_t transa,
                    cublasOperation_t transb, int64_t m, int64_t n, int64_t k,
                    const float* alpha, const void* A, cudaDataType Atype, int64_t lda,
                    const void* B, cudaDataType Btype, int64_t ldb, const float* beta,
                    void* C, cudaDataType Ctype, int64_t ldc, const char* symbol_name,
                    bool* done, cublasStatus_t* status) {
  *done = false;
  CUstream stream = nullptr;
  if (!AdmitSgemmCore(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta,
                      C, ldc, &stream)) {
    return;
  }
  // 类型准入：三者一致且 == R_32F。
  if (!(Atype == Btype && Btype == Ctype && Atype == CUDA_R_32F)) {
    NoteTypedGemmReject(kRType);
    return;
  }
  NoteTypedGemmLocal(opencuda::cublas::kTypedGemmFamS);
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
  FinishLocalLaunch(opencuda::cublas::typedgemm::LaunchTypedGemm(Kind::kFp32, g),
                    symbol_name, done, status);
}

}  // namespace

extern "C" cublasStatus_t cublasSgemmEx(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const float* alpha, const void* A, cudaDataType Atype, int lda, const void* B, cudaDataType Btype, int ldb, const float* beta, void* C, cudaDataType Ctype, int ldc) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RunSgemmExImpl(handle, transa, transb, m, n, k, alpha, A, Atype, lda, B, Btype, ldb,
                 beta, C, Ctype, ldc, "cublasSgemmEx", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SgemmExFn>(
      "cublas", "cublasSgemmEx", handle, transa, transb, m, n, k, alpha, A, Atype, lda,
      B, Btype, ldb, beta, C, Ctype, ldc);
}

extern "C" cublasStatus_t cublasSgemmEx_64(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int64_t m, int64_t n, int64_t k, const float* alpha, const void* A, cudaDataType Atype, int64_t lda, const void* B, cudaDataType Btype, int64_t ldb, const float* beta, void* C, cudaDataType Ctype, int64_t ldc) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RunSgemmExImpl(handle, transa, transb, m, n, k, alpha, A, Atype, lda, B, Btype, ldb,
                 beta, C, Ctype, ldc, "cublasSgemmEx_64", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SgemmEx64Fn>(
      "cublas", "cublasSgemmEx_64", handle, transa, transb, m, n, k, alpha, A, Atype,
      lda, B, Btype, ldb, beta, C, Ctype, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// 7/9 + 8/9 · cublasSgemmGroupedBatched / _64 —— 分组批量
// ════════════════════════════════════════════════════════════════════════════

namespace {

// 32/64 共用体（DimT = int / int64_t 模板）。Grouped 语义（SA-0105 同款）：
// m/n/k/lda/ldb/ldc/trans/alpha/beta 数组在**主机**（长度 group_count）；
// A/B/C 指针数组在**设备**（长度 problem_count = Σ group_size）→ 读回后
// 逐组逐条目启动。每组内所有矩阵同维度/ld/转置/alpha/beta。
template <typename DimT>
void RunSgemmGroupedImpl(cublasHandle_t handle, const cublasOperation_t* transa_array,
                         const cublasOperation_t* transb_array, const DimT* m_array,
                         const DimT* n_array, const DimT* k_array,
                         const float* alpha_array, const void* Aarray,
                         const DimT* lda_array, const void* Barray,
                         const DimT* ldb_array, const float* beta_array,
                         const void* Carray, const DimT* ldc_array,
                         int64_t group_count, const DimT* group_size,
                         const char* symbol_name, bool* done, cublasStatus_t* status) {
  *done = false;
  // ① handle / ② 主机数组与指针数组非空。
  if (handle == nullptr) {
    NoteTypedGemmReject(kRNullHandle);
    return;
  }
  if (transa_array == nullptr || transb_array == nullptr || m_array == nullptr ||
      n_array == nullptr || k_array == nullptr || alpha_array == nullptr ||
      Aarray == nullptr || lda_array == nullptr || Barray == nullptr ||
      ldb_array == nullptr || beta_array == nullptr || Carray == nullptr ||
      ldc_array == nullptr || group_size == nullptr) {
    NoteTypedGemmReject(kRNullPointer);
    return;
  }
  // ⑧ group_count 合法性。
  if (!CheckBatchCount(group_count)) {
    return;
  }
  // ⑨ pointer mode == HOST（SA-0105 同款：官方文档 DEVICE → NOT_SUPPORTED；
  //    我们保守转发。alpha/beta 数组本身恒主机，但指针模式仍查 —— 与已验收的
  //    GemmGroupedBatchedEx 行为一致）。
  if (!CheckPointerModeHost(handle)) {
    return;
  }
  CUstream stream = nullptr;
  if (!ResolveStream(handle, &stream)) {
    return;
  }
  // 逐组检查 + problem_count 累加（SA-0105 同款：trans → shape → group_size →
  // ld → dim 上限；首个不合法即计数；DimT 可能是 int → 全部先转 int64 再比较）。
  int64_t problem_count = 0;
  for (int64_t i = 0; i < group_count; ++i) {
    const int64_t gs = static_cast<int64_t>(group_size[i]);
    const int64_t mi = static_cast<int64_t>(m_array[i]);
    const int64_t ni = static_cast<int64_t>(n_array[i]);
    const int64_t ki = static_cast<int64_t>(k_array[i]);
    const int64_t lda_i = static_cast<int64_t>(lda_array[i]);
    const int64_t ldb_i = static_cast<int64_t>(ldb_array[i]);
    const int64_t ldc_i = static_cast<int64_t>(ldc_array[i]);
    const cublasOperation_t ta = transa_array[i];
    const cublasOperation_t tb = transb_array[i];
    if (ta != CUBLAS_OP_N && ta != CUBLAS_OP_T) {
      NoteTypedGemmReject(kRTransA);
      return;
    }
    if (tb != CUBLAS_OP_N && tb != CUBLAS_OP_T) {
      NoteTypedGemmReject(kRTransB);
      return;
    }
    if (mi <= 0 || ni <= 0 || ki <= 0) {
      NoteTypedGemmReject(kRShapeMnk);
      return;
    }
    if (gs <= 0) {
      NoteTypedGemmReject(kRGroupShape);
      return;
    }
    const int64_t a_rows = (ta == CUBLAS_OP_N) ? mi : ki;
    const int64_t b_rows = (tb == CUBLAS_OP_N) ? ki : ni;
    if (lda_i < a_rows || ldb_i < b_rows || ldc_i < mi) {
      NoteTypedGemmReject(kRLeadingDim);
      return;
    }
    constexpr int64_t kMaxDimension = 2147483647;
    if (mi > kMaxDimension || ni > kMaxDimension || ki > kMaxDimension ||
        lda_i > kMaxDimension || ldb_i > kMaxDimension || ldc_i > kMaxDimension) {
      NoteTypedGemmReject(kRDimTooLarge);
      return;
    }
    // problem_count 上限（逐组累加，溢出即拒 —— group_shape）。
    if (gs > kMaxDimension || problem_count > kMaxDimension - gs) {
      NoteTypedGemmReject(kRGroupShape);
      return;
    }
    problem_count += gs;
  }
  // 设备指针数组读回（A/B/C 各 problem_count 条目）。
  std::vector<void*> a_entries;
  std::vector<void*> b_entries;
  std::vector<void*> c_entries;
  if (!ReadDevicePtrArray(Aarray, problem_count, &a_entries, stream) ||
      !ReadDevicePtrArray(Barray, problem_count, &b_entries, stream) ||
      !ReadDevicePtrArray(Carray, problem_count, &c_entries, stream)) {
    NoteTypedGemmReject(kRDeviceArray);
    return;
  }
  NoteTypedGemmLocal(opencuda::cublas::kTypedGemmFamS);
  // 逐组逐条目启动。
  int64_t idx = 0;
  for (int64_t i = 0; i < group_count; ++i) {
    const int64_t gs = static_cast<int64_t>(group_size[i]);
    TypedGemmDesc g;
    g.m = static_cast<int>(m_array[i]);
    g.n = static_cast<int>(n_array[i]);
    g.k = static_cast<int>(k_array[i]);
    g.lda = static_cast<int>(lda_array[i]);
    g.ldb = static_cast<int>(ldb_array[i]);
    g.ldc = static_cast<int>(ldc_array[i]);
    g.trans_a = (transa_array[i] == CUBLAS_OP_T);
    g.trans_b = (transb_array[i] == CUBLAS_OP_T);
    g.alpha = &alpha_array[i];
    g.beta = &beta_array[i];
    const int rc = RunEntryBatches(Kind::kFp32, a_entries.data() + idx,
                                   b_entries.data() + idx, c_entries.data() + idx, gs,
                                   g, stream);
    if (rc != 0) {
      FinishLocalLaunch(rc, symbol_name, done, status);
      return;
    }
    idx += gs;
  }
  FinishLocalLaunch(0, symbol_name, done, status);
}

}  // namespace

extern "C" cublasStatus_t cublasSgemmGroupedBatched(cublasHandle_t handle, const cublasOperation_t transa_array[], const cublasOperation_t transb_array[], const int m_array[], const int n_array[], const int k_array[], const float alpha_array[], const float* const Aarray[], const int lda_array[], const float* const Barray[], const int ldb_array[], const float beta_array[], float* const Carray[], const int ldc_array[], int group_count, const int group_size[]) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RunSgemmGroupedImpl(handle, transa_array, transb_array, m_array, n_array, k_array,
                      alpha_array, reinterpret_cast<const void*>(Aarray), lda_array,
                      reinterpret_cast<const void*>(Barray), ldb_array, beta_array,
                      reinterpret_cast<const void*>(Carray), ldc_array, group_count,
                      group_size, "cublasSgemmGroupedBatched", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SgemmGroupedFn>(
      "cublas", "cublasSgemmGroupedBatched", handle, transa_array, transb_array,
      m_array, n_array, k_array, alpha_array, Aarray, lda_array, Barray, ldb_array,
      beta_array, Carray, ldc_array, group_count, group_size);
}

extern "C" cublasStatus_t cublasSgemmGroupedBatched_64(cublasHandle_t handle, const cublasOperation_t transa_array[], const cublasOperation_t transb_array[], const int64_t m_array[], const int64_t n_array[], const int64_t k_array[], const float alpha_array[], const float* const Aarray[], const int64_t lda_array[], const float* const Barray[], const int64_t ldb_array[], const float beta_array[], float* const Carray[], const int64_t ldc_array[], int64_t group_count, const int64_t group_size[]) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RunSgemmGroupedImpl(handle, transa_array, transb_array, m_array, n_array, k_array,
                      alpha_array, reinterpret_cast<const void*>(Aarray), lda_array,
                      reinterpret_cast<const void*>(Barray), ldb_array, beta_array,
                      reinterpret_cast<const void*>(Carray), ldc_array, group_count,
                      group_size, "cublasSgemmGroupedBatched_64", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SgemmGrouped64Fn>(
      "cublas", "cublasSgemmGroupedBatched_64", handle, transa_array, transb_array,
      m_array, n_array, k_array, alpha_array, Aarray, lda_array, Barray, ldb_array,
      beta_array, Carray, ldc_array, group_count, group_size);
}

// ════════════════════════════════════════════════════════════════════════════
// 9/9 · cublasSgemmStridedBatched_64 —— strided 批量（int64 维度）
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSgemmStridedBatched_64(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int64_t m, int64_t n, int64_t k, const float* alpha, const float* A, int64_t lda, long long strideA, const float* B, int64_t ldb, long long strideB, const float* beta, float* C, int64_t ldc, long long strideC, int64_t batchCount) {
  CUstream stream = nullptr;
  if (AdmitSgemmCore(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta,
                     C, ldc, &stream)) {
    if (CheckBatchCount(batchCount)) {
      // stride ≥ 0 且末批偏移不溢出（负 stride → 转发；沿 SA-0021/0105 先例 ——
      // 探针实证官方支持 base+i*stride 语义，但本地支持留待后续批次扩面）。
      if (CheckStrides(batchCount, strideA, strideB, strideC,
                       ElemSizeOfKind(Kind::kFp32))) {
        NoteTypedGemmLocal(opencuda::cublas::kTypedGemmFamS);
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
        FinishLocalLaunch(RunStridedBatches(Kind::kFp32, A, strideA, B, strideB, C,
                                            strideC, batchCount, g, stream),
                          "cublasSgemmStridedBatched_64", &done, &status);
        if (done) {
          return status;
        }
      }
    }
  }
  return opencuda::forward::ForwardCallInLibrary<SgemmStrided64Fn>(
      "cublas", "cublasSgemmStridedBatched_64", handle, transa, transb, m, n, k, alpha,
      A, lda, strideA, B, ldb, strideB, beta, C, ldc, strideC, batchCount);
}