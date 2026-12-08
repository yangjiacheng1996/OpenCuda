// OpenCuda · cuBLAS · 经典 GEMM 的**批量/泛型家族**入口（自研内核优先，不支持则原样转发）
//
// 任务：T-cublas-gemm-batched-family · SA-0105
//
// ── 本文件负责的符号（13 个；full_surface 实核，官方 libcublas.so.13 全部导出）──
//
//   GEMM Ex 泛型（7）：
//     cublasGemmBatchedEx · cublasGemmBatchedEx_64 · cublasGemmEx_64 ·
//     cublasGemmGroupedBatchedEx · cublasGemmGroupedBatchedEx_64 ·
//     cublasGemmStridedBatchedEx · cublasGemmStridedBatchedEx_64
//   Hgemm 家族（6，fp16，alpha/beta 是 __half*）：
//     cublasHgemm · cublasHgemm_64 · cublasHgemmBatched · cublasHgemmBatched_64 ·
//     cublasHgemmStridedBatched · cublasHgemmStridedBatched_64
//
// ── 类 (ii)：入口适配到现有内核，零新内核（分诊表 §3.2：两族都是 (ii)）──────────
//
//   路由目标 = SA-0094/0096 已验证、SA-0095/0097 已接线的三颗现有内核：
//     CUDA_R_16F  → LaunchGemmHalf（WMMA / GEMV 由 SelectTarget 分派）
//     CUDA_R_16BF → LaunchGemmBf16
//     CUDA_R_32F  → LaunchGemmFp32（SA-0019/0021 已在 Sgemm/SgemmStridedBatched 接线）
//   批量语义 = **同 stream 循环启动现有单 GEMM**（语义正确、性能次优 ——
//   单次启动的 strided/grouped 内核是后续优化批，本文件诚实标注）。
//
// ── 各入口的批量形态（官方公开文档 + cublas_api.h 声明）───────────────────────
//
//   Strided（StridedBatched 族）：单指针 + stride（**元素个数**，long long；
//     与 SA-0021 的 cublasSgemmStridedBatched 同语义）→ 主机侧算字节偏移后
//     逐批启动。stride < 0 / 偏移溢出 → 转发（官方语义无公开文档依据，不猜）。
//   Batched（Batched 族）：A/B/C 是**设备指针数组**（每条目一个矩阵指针）→
//     本地路径必须把指针数组读回主机才能逐条目启动：
//       cuMemcpyDtoHAsync_v2(cublas stream) + cuStreamSynchronize(stream)
//       —— 与官方同为「在 cublas stream 上读」，流内定序正确；
//     ⚠ 代价 = **每次调用一次主机同步停顿**（官方在设备上读，不停顿）——
//       性能限制，报告诚实标注；本批符号观测面 = 0 调用，无框架影响。
//     ⚠ 流捕获中（cuStreamIsCapturing ≠ NONE）→ 转发：官方支持捕获，
//       本地路径的主机同步读在捕获里非法（不能把捕获弄坏）。
//   Grouped（GroupedBatchedEx 族）：m/n/k/lda/ldb/ldc/trans/alpha/beta 数组
//     都是**主机**数组（长度 group_count，官方文档参数表逐字确认）；
//     A/B/C 指针数组在**设备**（长度 problem_count = Σ group_size）→
//     同 Batched 的设备读；逐组逐条目启动。每组内所有矩阵同维度/ld/转置。
//   _64 变体：int64 维度/ld/batchCount → 准入第⑫步范围检查（≤ INT32_MAX）
//     通过后**复用同一条本地路径**（准入体本身按 int64 写，32/64 共用）；
//     超范围 → dim_too_large 计数 + 转发。
//
// ── 准入面（照 SA-0097 模式：保守缺省，没验证过的一律转发 + 原因计数）──────────
//
//   Ex 族（GemmEx_64 / BatchedEx / StridedBatchedEx / GroupedBatchedEx，含 _64）：
//     handle 非空 · alpha/beta/数据指针非空 · Atype==Btype==Ctype ∈ {R_16F,
//     R_16BF, R_32F}（⚠ 与 cublasGemmEx 的 {16F,16BF} 不同 —— 本批任务书明确
//     fp32 也接，路由 LaunchGemmFp32；cublasGemmEx 自己的准入面**一字未动**）·
//     computeType == COMPUTE_32F（Grouped 无 algo 参数，其余同）·
//     algo ∈ {DEFAULT(-1), DEFAULT_TENSOR_OP(99)}（Grouped 无此检查）·
//     trans ∈ {N,T} · m,n,k > 0 · pointer mode == HOST · alpha==1.0f &&
//     beta==0.0f（HOST 确认后解引用）· lda/ldb/ldc 够用（列主序）·
//     维度/ld ≤ INT32_MAX · batchCount/group_count > 0 且 ≤ INT32_MAX ·
//     stride ≥ 0 且末批偏移（含 ×元素大小）不溢出 int64 ·
//     设备指针数组读得回且条目非空（Batched/Grouped）·
//     Grouped 逐组：trans/维度/ld/group_size 合法（首个不合法的组即计数）。
//   Hgemm 族（无 computeType/algo 参数，alpha/beta 是 __half*）：
//     同上，但类型恒 fp16（无类型检查）、alpha/beta 按 __half 判 1.0/0.0。
//
//   拒绝计数进 SA-0097 的 stats 体系（cublas_gemm_ex_admit_stats.h，只追加：
//   batch_count / stride / device_array / group_shape 四个新原因；通用原因复用）。
//   一次调用最多记一个原因（短路；枚举顺序 = 本文件的检查顺序）。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D，/usr/local/cuda-13.0/lib64/libcublas.so.13）：13 个符号
// 全部由 libcublas.so.13 导出（T，@@libcublas.so.13）；libcublasLt 不导出 →
// 库标识 = "cublas"。
//
// ── 列主序约定（与 cublas_gemm_ex.cc / cublas_sgemm_strided_batched.cc 一致）──
//
// C = alpha·op(A)·op(B) + beta·C；A: N→m×k(lda≥m) / T→k×m(lda≥k)；
// B: N→k×n(ldb≥k) / T→n×k(ldb≥n)；C: m×n(ldc≥m)。row_major_* 全 false；
// C 与 D 同指针（in-place；beta=0 → 不读 C）。
//
// ── handle 怎么用（红线：绝不解引用官方的不透明结构体）──────────────────────
//
// 只用公开 getter：stream ← cublasGetStream_v2；pointer mode ←
// cublasGetPointerMode_v2（经转发层解析，落到同一份官方改名副本）。
//
// ── 签名陷阱（与 cublas_gemm_ex.cc 文件头同款）───────────────────────────────
//
// cublasGemmBatchedEx / cublasGemmStridedBatchedEx 在 cublas_api.h 里除
// extern "C" 声明外还有 static inline 重载（cudaDataType computeType 旧原型）
// → decltype(&::sym) 二义 → 兜底转发一律用**显式 typedef**（本文件 13 个
// Fn 类型全部手写，逐字对齐官方 extern "C" 声明）。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// gen_forwarders.py 用正则按「行首完整定义形态」扫 src/libcudart/** 的强定义，
// 块注释里独占一行的完整签名会被误判 → 本文件**只用 // 行注释**，且不在注释
// 里写任何符号的完整定义形态。

#include <cublas_api.h>
#include <cuda.h>   // CUresult / CUstream / CUdeviceptr / 捕获状态枚举
#include <cuda_fp16.h>  // __half（Hgemm 族的 alpha/beta 与数据指针）

#include <cstdint>
#include <dlfcn.h>
#include <vector>

#include "forward/forward_dispatch.h"
#include "kernels/gemm_half_launcher.h"
#include "kernels/gemm_launcher.h"
#include "libcudart/cublas/cublas_gemm_ex_admit_stats.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

using opencuda::cublas::NoteGemmExAdmitLocal;
using opencuda::cublas::NoteGemmExAdmitReject;

// 拒绝原因的短名（枚举定义在 cublas_gemm_ex_admit_stats.h；顺序 = 检查顺序）。
constexpr int kRNullHandle = opencuda::cublas::kGemmExRejectNullHandle;
constexpr int kRNullPointer = opencuda::cublas::kGemmExRejectNullPointer;
constexpr int kRType = opencuda::cublas::kGemmExRejectType;
constexpr int kRComputeType = opencuda::cublas::kGemmExRejectComputeType;
constexpr int kRAlgo = opencuda::cublas::kGemmExRejectAlgo;
constexpr int kRTransA = opencuda::cublas::kGemmExRejectTransA;
constexpr int kRTransB = opencuda::cublas::kGemmExRejectTransB;
constexpr int kRShapeMnk = opencuda::cublas::kGemmExRejectShapeMnk;
constexpr int kRPointerMode = opencuda::cublas::kGemmExRejectPointerMode;
constexpr int kRAlphaBeta = opencuda::cublas::kGemmExRejectAlphaBeta;
constexpr int kRLeadingDim = opencuda::cublas::kGemmExRejectLeadingDim;
constexpr int kRDimTooLarge = opencuda::cublas::kGemmExRejectDimTooLarge;
constexpr int kRLaunchNoContext = opencuda::cublas::kGemmExRejectLaunchNoContext;
constexpr int kRFamBatchCount = opencuda::cublas::kGemmFamRejectBatchCount;
constexpr int kRFamStride = opencuda::cublas::kGemmFamRejectStride;
constexpr int kRFamDeviceArray = opencuda::cublas::kGemmFamRejectDeviceArray;
constexpr int kRFamGroupShape = opencuda::cublas::kGemmFamRejectGroupShape;

// ── 13 个官方 extern "C" 签名的显式 typedef（逐字对齐 cublas_api.h）──────────
// ⚠ 不用 decltype(&::sym)：GemmBatchedEx / GemmStridedBatchedEx 有 static
//   inline 重载 → 二义（见文件头「签名陷阱」）。其余符号也统一手写，风格一致。

using HgemmFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                   cublasOperation_t, int, int, int,
                                   const __half*, const __half*, int,
                                   const __half*, int, const __half*, __half*,
                                   int);
using Hgemm64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                     cublasOperation_t, int64_t, int64_t,
                                     int64_t, const __half*, const __half*,
                                     int64_t, const __half*, int64_t,
                                     const __half*, __half*, int64_t);
using HgemmBatchedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                          cublasOperation_t, int, int, int,
                                          const __half*, const __half* const*,
                                          int, const __half* const*, int,
                                          const __half*, __half* const*, int,
                                          int);
using HgemmBatched64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                            cublasOperation_t, int64_t, int64_t,
                                            int64_t, const __half*,
                                            const __half* const*, int64_t,
                                            const __half* const*, int64_t,
                                            const __half*, __half* const*,
                                            int64_t, int64_t);
using HgemmStridedBatchedFn =
    cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t, int,
                       int, int, const __half*, const __half*, int, long long,
                       const __half*, int, long long, const __half*, __half*,
                       int, long long, int);
using HgemmStridedBatched64Fn =
    cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                       int64_t, int64_t, int64_t, const __half*, const __half*,
                       int64_t, long long, const __half*, int64_t, long long,
                       const __half*, __half*, int64_t, long long, int64_t);
using GemmEx64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                      cublasOperation_t, int64_t, int64_t,
                                      int64_t, const void*, const void*,
                                      cudaDataType, int64_t, const void*,
                                      cudaDataType, int64_t, const void*,
                                      void*, cudaDataType, int64_t,
                                      cublasComputeType_t, cublasGemmAlgo_t);
using GemmBatchedExFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                           cublasOperation_t, int, int, int,
                                           const void*, const void* const*,
                                           cudaDataType, int,
                                           const void* const*, cudaDataType,
                                           int, const void*, void* const*,
                                           cudaDataType, int, int,
                                           cublasComputeType_t,
                                           cublasGemmAlgo_t);
using GemmBatchedEx64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                             cublasOperation_t, int64_t,
                                             int64_t, int64_t, const void*,
                                             const void* const*, cudaDataType,
                                             int64_t, const void* const*,
                                             cudaDataType, int64_t, const void*,
                                             void* const*, cudaDataType,
                                             int64_t, int64_t,
                                             cublasComputeType_t,
                                             cublasGemmAlgo_t);
using GemmStridedBatchedExFn =
    cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t, int,
                       int, int, const void*, const void*, cudaDataType, int,
                       long long, const void*, cudaDataType, int, long long,
                       const void*, void*, cudaDataType, int, long long, int,
                       cublasComputeType_t, cublasGemmAlgo_t);
using GemmStridedBatchedEx64Fn =
    cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                       int64_t, int64_t, int64_t, const void*, const void*,
                       cudaDataType, int64_t, long long, const void*,
                       cudaDataType, int64_t, long long, const void*, void*,
                       cudaDataType, int64_t, long long, int64_t,
                       cublasComputeType_t, cublasGemmAlgo_t);
using GemmGroupedBatchedExFn =
    cublasStatus_t (*)(cublasHandle_t, const cublasOperation_t*,
                       const cublasOperation_t*, const int*, const int*,
                       const int*, const void*, const void* const*,
                       cudaDataType_t, const int*, const void* const*,
                       cudaDataType_t, const int*, const void*, void* const*,
                       cudaDataType_t, const int*, int, const int*,
                       cublasComputeType_t);
using GemmGroupedBatchedEx64Fn =
    cublasStatus_t (*)(cublasHandle_t, const cublasOperation_t*,
                       const cublasOperation_t*, const int64_t*, const int64_t*,
                       const int64_t*, const void*, const void* const*,
                       cudaDataType_t, const int64_t*, const void* const*,
                       cudaDataType_t, const int64_t*, const void*,
                       void* const*, cudaDataType_t, const int64_t*, int64_t,
                       const int64_t*, cublasComputeType_t);

// ── 官方的两个公开 getter（不解引用官方的不透明结构体 —— §7.2 红线）──────────
// 与 cublas_gemm_ex.cc / cublas_sgemm_strided_batched.cc 同款（匿名命名空间，
// 各翻译单元一份，无 ODR 问题）。
using GetStreamFn = decltype(&::cublasGetStream_v2);
using GetPointerModeFn = decltype(&::cublasGetPointerMode_v2);

GetStreamFn ResolveGetStream() {
  return opencuda::forward::ResolveAs<GetStreamFn>("cublasGetStream_v2", "cublas");
}

GetPointerModeFn ResolveGetPointerMode() {
  return opencuda::forward::ResolveAs<GetPointerModeFn>(
      "cublasGetPointerMode_v2", "cublas");
}

// 驱动错误码 → cublasStatus_t（固定映射，不伪造成功）。与 cublas_gemm_ex.cc /
// cublas_sgemm_strided_batched.cc 的同名映射逐条一致（ADR-003 §2.4）。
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

// ── 准入元素的公共判断 ────────────────────────────────────────────────────────

// 本批接受的元素类型大小（字节）；不接受的类型返回 0。
size_t ElemSizeOf(cudaDataType t) {
  switch (t) {
    case CUDA_R_16F:
    case CUDA_R_16BF:
      return 2;
    case CUDA_R_32F:
      return 4;
    default:
      return 0;
  }
}

// Ex 族准入的核心段（③–⑫；①handle / ②空指针由调用方先查 —— 各符号的
// 指针形态不同）。维度/ld 一律 int64（32 位符号传 int 自动加宽；_64 符号
// 原样传入）→ 32/64 变体共用同一段代码（任务书：_64 = 范围检查后复用）。
//
// 检查顺序与 cublas_gemm_ex.cc 的 TryBuildLocalProblem ③–⑫ 逐条一致
// （首个拒绝即计数；短路语义）。返回 true 时 *alpha_out/*beta_out 已确认为
// 1.0f/0.0f（⑩ 校验过才解引用）。
bool TryAdmitExCore(cublasHandle_t handle, cublasOperation_t transa,
                    cublasOperation_t transb, int64_t m, int64_t n, int64_t k,
                    cudaDataType a_type, int64_t lda, cudaDataType b_type,
                    int64_t ldb, cudaDataType c_type, int64_t ldc,
                    cublasComputeType_t compute_type, cublasGemmAlgo_t algo,
                    const void* alpha, const void* beta, float* alpha_out,
                    float* beta_out) {
  // ③ 类型：Atype==Btype==Ctype 且 ∈ {R_16F, R_16BF, R_32F}（三类型一致；
  //    fp32 路由 LaunchGemmFp32 —— 与 cublasGemmEx 的 {16F,16BF} 面不同，
  //    见文件头「准入面」）。
  if (!(a_type == b_type && b_type == c_type && ElemSizeOf(a_type) != 0)) {
    NoteGemmExAdmitReject(kRType);
    return false;
  }
  // ④ computeType == COMPUTE_32F（fp32 累加 —— 红线 A）。
  if (compute_type != CUBLAS_COMPUTE_32F) {
    NoteGemmExAdmitReject(kRComputeType);
    return false;
  }
  // ⑤ algo ∈ {DEFAULT(-1), DEFAULT_TENSOR_OP(99)}（两「库自选」哨兵，
  //    PM 2026-12-07 批准）；钉死算法转发。
  if (algo != CUBLAS_GEMM_DEFAULT && algo != CUBLAS_GEMM_DEFAULT_TENSOR_OP) {
    NoteGemmExAdmitReject(kRAlgo);
    return false;
  }
  // ⑥⑦ 转置：只支持 N 与 T（CUBLAS_OP_C / CUBLAS_OP_CONJG 官方语义不同）。
  if (transa != CUBLAS_OP_N && transa != CUBLAS_OP_T) {
    NoteGemmExAdmitReject(kRTransA);
    return false;
  }
  if (transb != CUBLAS_OP_N && transb != CUBLAS_OP_T) {
    NoteGemmExAdmitReject(kRTransB);
    return false;
  }
  // ⑧ 维度必须为正（零维度语义由官方定义 → 转发）。
  if (m <= 0 || n <= 0 || k <= 0) {
    NoteGemmExAdmitReject(kRShapeMnk);
    return false;
  }
  // ⑨ pointer mode 必须是 HOST（否则 alpha/beta 指向设备内存，不能解引用）。
  GetPointerModeFn get_pointer_mode = ResolveGetPointerMode();
  if (get_pointer_mode == nullptr) {
    NoteGemmExAdmitReject(kRPointerMode);
    return false;
  }
  cublasPointerMode_t pointer_mode = CUBLAS_POINTER_MODE_DEVICE;
  if (get_pointer_mode(handle, &pointer_mode) != CUBLAS_STATUS_SUCCESS) {
    NoteGemmExAdmitReject(kRPointerMode);
    return false;
  }
  if (pointer_mode != CUBLAS_POINTER_MODE_HOST) {
    NoteGemmExAdmitReject(kRPointerMode);
    return false;
  }
  // ⑩ alpha==1.0 && beta==0.0（HOST 已确认 → 解引用安全；computeType=32F →
  //    alpha/beta 是 host float*）。
  const float alpha_val = *static_cast<const float*>(alpha);
  const float beta_val = *static_cast<const float*>(beta);
  if (alpha_val != 1.0f || beta_val != 0.0f) {
    NoteGemmExAdmitReject(kRAlphaBeta);
    return false;
  }
  // ⑪ leading dimension 是否够用（存储矩阵的行数，经典 API 列主序）。
  const int64_t a_rows = (transa == CUBLAS_OP_N) ? m : k;
  const int64_t b_rows = (transb == CUBLAS_OP_N) ? k : n;
  if (lda < a_rows || ldb < b_rows || ldc < m) {
    NoteGemmExAdmitReject(kRLeadingDim);
    return false;
  }
  // ⑫ 尺寸上限：内核参数是 int32 → 全部 ≤ INT32_MAX（_64 变体的范围检查
  //    就在这一步；用 int64 比较，避免 -Wtype-limits）。
  constexpr int64_t kMaxDimension = 2147483647;
  if (m > kMaxDimension || n > kMaxDimension || k > kMaxDimension ||
      lda > kMaxDimension || ldb > kMaxDimension || ldc > kMaxDimension) {
    NoteGemmExAdmitReject(kRDimTooLarge);
    return false;
  }
  *alpha_out = alpha_val;
  *beta_out = beta_val;
  return true;
}

// Hgemm 族准入的核心段（无 computeType/algo/类型参数 —— 恒 fp16；
// alpha/beta 是 __half*）。①handle / ②空指针由调用方先查。
// 检查顺序 = Ex 族同序跳过不适用项（trans → shape → pointer mode →
// alpha/beta → ld → range）。
bool TryAdmitHgemmCore(cublasHandle_t handle, cublasOperation_t transa,
                       cublasOperation_t transb, int64_t m, int64_t n,
                       int64_t k, int64_t lda, int64_t ldb, int64_t ldc,
                       const __half* alpha, const __half* beta,
                       float* alpha_out, float* beta_out) {
  // ⑥⑦ 转置。
  if (transa != CUBLAS_OP_N && transa != CUBLAS_OP_T) {
    NoteGemmExAdmitReject(kRTransA);
    return false;
  }
  if (transb != CUBLAS_OP_N && transb != CUBLAS_OP_T) {
    NoteGemmExAdmitReject(kRTransB);
    return false;
  }
  // ⑧ 维度为正。
  if (m <= 0 || n <= 0 || k <= 0) {
    NoteGemmExAdmitReject(kRShapeMnk);
    return false;
  }
  // ⑨ pointer mode == HOST。
  GetPointerModeFn get_pointer_mode = ResolveGetPointerMode();
  if (get_pointer_mode == nullptr) {
    NoteGemmExAdmitReject(kRPointerMode);
    return false;
  }
  cublasPointerMode_t pointer_mode = CUBLAS_POINTER_MODE_DEVICE;
  if (get_pointer_mode(handle, &pointer_mode) != CUBLAS_STATUS_SUCCESS) {
    NoteGemmExAdmitReject(kRPointerMode);
    return false;
  }
  if (pointer_mode != CUBLAS_POINTER_MODE_HOST) {
    NoteGemmExAdmitReject(kRPointerMode);
    return false;
  }
  // ⑩ alpha==1.0h && beta==0.0h（HOST 已确认 → 解引用安全；__half 判等用
  //    转 float 比较 —— 1.0h/0.0h 是精确值，无舍入歧义）。
  const float alpha_val = __half2float(*alpha);
  const float beta_val = __half2float(*beta);
  if (alpha_val != 1.0f || beta_val != 0.0f) {
    NoteGemmExAdmitReject(kRAlphaBeta);
    return false;
  }
  // ⑪ leading dimension（列主序）。
  const int64_t a_rows = (transa == CUBLAS_OP_N) ? m : k;
  const int64_t b_rows = (transb == CUBLAS_OP_N) ? k : n;
  if (lda < a_rows || ldb < b_rows || ldc < m) {
    NoteGemmExAdmitReject(kRLeadingDim);
    return false;
  }
  // ⑫ 尺寸上限（内核参数是 int32）。
  constexpr int64_t kMaxDimension = 2147483647;
  if (m > kMaxDimension || n > kMaxDimension || k > kMaxDimension ||
      lda > kMaxDimension || ldb > kMaxDimension || ldc > kMaxDimension) {
    NoteGemmExAdmitReject(kRDimTooLarge);
    return false;
  }
  *alpha_out = alpha_val;
  *beta_out = beta_val;
  return true;
}

// batchCount / group_count 合法性：> 0 且 ≤ INT32_MAX（本地循环下标是 int32；
// 超界的批次量级本地路径也不现实 → 转发）。
bool CheckBatchCount(int64_t batch_count) {
  constexpr int64_t kMaxBatch = 2147483647;
  if (batch_count <= 0 || batch_count > kMaxBatch) {
    NoteGemmExAdmitReject(kRFamBatchCount);
    return false;
  }
  return true;
}

// 第 index 批相对基址的**字节**偏移。stride 是元素个数（官方公开文档；
// 与 SA-0021 同语义）→ ×元素大小后仍须放得下 int64。
// 返回 false → stride < 0 / 乘法溢出 / 字节偏移溢出 → 调用方计数 + 转发。
bool ComputeBatchOffsetBytes(int64_t index, int64_t stride, size_t elem_size,
                             int64_t* out_bytes) {
  if (stride < 0) {
    return false;
  }
  if (stride == 0) {
    // 多批共享同一块矩阵 —— 循环天然支持（偏移恒为 0；与 SA-0021 同判定）。
    *out_bytes = 0;
    return true;
  }
  if (index > 0 && stride > INT64_MAX / index) {
    return false;
  }
  const int64_t elements = index * stride;
  if (elem_size != 0 && elements > INT64_MAX / static_cast<int64_t>(elem_size)) {
    return false;
  }
  *out_bytes = elements * static_cast<int64_t>(elem_size);
  return true;
}

// Strided 族的 stride 三件套检查（只查**最后一批**：偏移随批次下标单调递增，
// stride ≥ 0 时最后一批最大 —— 与 SA-0021 同论证）。
bool CheckStrides(int64_t batch_count, int64_t stride_a, int64_t stride_b,
                  int64_t stride_c, size_t elem_size) {
  const int64_t last = batch_count - 1;
  int64_t bytes = 0;
  if (!ComputeBatchOffsetBytes(last, stride_a, elem_size, &bytes) ||
      !ComputeBatchOffsetBytes(last, stride_b, elem_size, &bytes) ||
      !ComputeBatchOffsetBytes(last, stride_c, elem_size, &bytes)) {
    NoteGemmExAdmitReject(kRFamStride);
    return false;
  }
  return true;
}

// ── 设备指针数组读回（Batched / Grouped 族专用）──────────────────────────────
//
// 官方在**设备上**读指针数组（内核内解引用）；本地路径要逐条目启动 → 必须
// 先读回主机。定序 = 在 cublas stream 上 DtoHAsync + StreamSynchronize：
// 与该 stream 上的先前写入（填数组的 kernel/memcpy）严格定序 —— 与官方
// 「在 cublas stream 上读」的可见性语义一致。
//
// ⚠ 代价 = 每次调用一次主机同步停顿（性能限制，报告诚实标注）。
// ⚠ 流捕获中 → 拒绝（主机同步读在捕获里非法；官方支持捕获 → 转发）。
struct DriverSubset {
  CUresult (*ctx_get_current)(CUcontext*) = nullptr;
  CUresult (*memcpy_dtoh_async)(void*, CUdeviceptr, size_t, CUstream) = nullptr;
  CUresult (*stream_synchronize)(CUstream) = nullptr;
  CUresult (*stream_is_capturing)(CUstream, CUstreamCaptureStatus*) = nullptr;
  bool ok = false;
};

DriverSubset& DriverSubsetRef() {
  static DriverSubset* api = [] {
    DriverSubset* a = new DriverSubset();
    // dlopen 用**库名**（与 src/common/driver_init.h 同款；绝不产生
    // NEEDED libcuda.so.1 —— ADR-002）。
    void* handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
      return a;
    }
    a->ctx_get_current = reinterpret_cast< decltype(a->ctx_get_current)>(
        dlsym(handle, "cuCtxGetCurrent"));
    a->memcpy_dtoh_async = reinterpret_cast<decltype(a->memcpy_dtoh_async)>(
        dlsym(handle, "cuMemcpyDtoHAsync_v2"));
    a->stream_synchronize = reinterpret_cast<decltype(a->stream_synchronize)>(
        dlsym(handle, "cuStreamSynchronize"));
    a->stream_is_capturing = reinterpret_cast<decltype(a->stream_is_capturing)>(
        dlsym(handle, "cuStreamIsCapturing"));
    a->ok = a->ctx_get_current != nullptr && a->memcpy_dtoh_async != nullptr &&
            a->stream_synchronize != nullptr && a->stream_is_capturing != nullptr;
    return a;
  }();
  return *api;
}

// 把一个设备指针数组（count 个条目）读回 host_ptr_array（调用方提供的
// storage 承接；count == 0 时直接成功）。
// 返回 false 的各种情形（无上下文 / 捕获中 / DtoH 失败 / 同步失败 / 条目
// 空指针）→ 调用方统一记 device_array + 转发（此时**一个内核都还没启动**，
// 整体转发是安全的）。
bool ReadDevicePtrArray(const void* dev_array, int64_t count,
                        std::vector<void*>* storage, CUstream stream) {
  if (count == 0) {
    return true;  // 防御：准入已保证 count > 0；空数组无物可读。
  }
  if (dev_array == nullptr) {
    return false;
  }
  DriverSubset& api = DriverSubsetRef();
  if (!api.ok) {
    return false;
  }
  // 无当前上下文 → 转发（与内核启动器的 kGemmNoContext 同一判断口径；
  // 不替官方建上下文 —— 保守）。
  CUcontext ctx = nullptr;
  if (api.ctx_get_current(&ctx) != CUDA_SUCCESS || ctx == nullptr) {
    return false;
  }
  // 流捕获中 → 转发（官方支持捕获；本地路径的主机同步读不能进捕获）。
  // nullptr stream = legacy 默认流 → 显式用 CU_STREAM_LEGACY 查询
  // （捕获相关查询对 legacy 流的文档口径）。
  const CUstream query_stream =
      (stream == nullptr) ? static_cast<CUstream>(CU_STREAM_LEGACY) : stream;
  CUstreamCaptureStatus capture = CU_STREAM_CAPTURE_STATUS_ACTIVE;
  if (api.stream_is_capturing(query_stream, &capture) != CUDA_SUCCESS ||
      capture != CU_STREAM_CAPTURE_STATUS_NONE) {
    return false;
  }
  storage->assign(static_cast<size_t>(count), nullptr);
  // DtoH 在 cublas stream 上排队 + 同步等待（定序依据见上）。
  if (api.memcpy_dtoh_async(storage->data(),
                            reinterpret_cast<CUdeviceptr>(dev_array),
                            static_cast<size_t>(count) * sizeof(void*),
                            stream) != CUDA_SUCCESS) {
    return false;
  }
  if (api.stream_synchronize(stream) != CUDA_SUCCESS) {
    return false;
  }
  // 条目空指针 → 转发（官方对空条目指针的语义由官方定义，不猜）。
  for (const void* entry : *storage) {
    if (entry == nullptr) {
      return false;
    }
  }
  return true;
}

// ── 本地启动 ──────────────────────────────────────────────────────────────────

// 一次单矩阵 GEMM 的本地描述（列主序；C 与 D 同指针 in-place；alpha=1/beta=0
// —— 准入已钉死；无 bias）。
struct LocalGemm {
  const void* a = nullptr;
  const void* b = nullptr;
  void* c = nullptr;
  int m = 0;
  int n = 0;
  int k = 0;
  int lda = 0;
  int ldb = 0;
  int ldc = 0;
  bool trans_a = false;
  bool trans_b = false;
  void* stream = nullptr;
};

// 按元素类型分核启动（三颗现有内核；返回值语义与启动器一致：
// 0 = 成功；kGemmNoContext = 无上下文；其他 = CUresult 原样）。
int LaunchLocalByType(const LocalGemm& g, cudaDataType t) {
  if (t == CUDA_R_32F) {
    opencuda::kernels::GemmProblem p;
    p.a = g.a;
    p.b = g.b;
    p.c = g.c;
    p.d = g.c;  // in-place（经典 API；beta=0 → 不读 C）
    p.m = g.m;
    p.n = g.n;
    p.k = g.k;
    p.lda = g.lda;
    p.ldb = g.ldb;
    p.ldc = g.ldc;
    p.ldd = g.ldc;  // C 与 D 同指针 → ldd 必须与 ldc 相同
    p.trans_a = g.trans_a;
    p.trans_b = g.trans_b;
    p.row_major_a = false;
    p.row_major_b = false;
    p.row_major_c = false;
    p.row_major_d = false;
    p.alpha = 1.0f;
    p.beta = 0.0f;
    p.stream = g.stream;
    return opencuda::kernels::LaunchGemmFp32(p);
  }
  opencuda::kernels::GemmHalfProblem p;
  p.a = g.a;
  p.b = g.b;
  p.c = g.c;
  p.d = g.c;
  p.m = g.m;
  p.n = g.n;
  p.k = g.k;
  p.lda = g.lda;
  p.ldb = g.ldb;
  p.ldc = g.ldc;
  p.ldd = g.ldc;
  p.trans_a = g.trans_a;
  p.trans_b = g.trans_b;
  p.row_major_a = false;
  p.row_major_b = false;
  p.row_major_c = false;
  p.row_major_d = false;
  p.alpha = 1.0f;
  p.beta = 0.0f;
  p.bias = nullptr;  // 无 bias（经典 API 无 bias epilogue）
  p.stream = g.stream;
  return (t == CUDA_R_16BF) ? opencuda::kernels::LaunchGemmBf16(p)
                            : opencuda::kernels::LaunchGemmHalf(p);
}

// Strided 循环启动：第 i 批基址 = 基址 + i*stride*elem_size（字节）。
// 偏移在准入阶段已验过不溢出，这里逐批重算（与 SA-0021 同款）。
// 返回：0 = 全部入队；kGemmNoContext = 无上下文（只可能第 0 批出现 →
// 一批都没算 → 上层转发放行安全）；其他 = CUresult。
int RunStridedBatches(cudaDataType t, const void* a_base, int64_t stride_a,
                      const void* b_base, int64_t stride_b, void* c_base,
                      int64_t stride_c, int64_t batch_count,
                      const LocalGemm& proto, CUstream stream) {
  const size_t es = ElemSizeOf(t);
  for (int64_t i = 0; i < batch_count; ++i) {
    int64_t off_a = 0;
    int64_t off_b = 0;
    int64_t off_c = 0;
    ComputeBatchOffsetBytes(i, stride_a, es, &off_a);
    ComputeBatchOffsetBytes(i, stride_b, es, &off_b);
    ComputeBatchOffsetBytes(i, stride_c, es, &off_c);
    LocalGemm g = proto;
    g.a = static_cast<const char*>(a_base) + off_a;
    g.b = static_cast<const char*>(b_base) + off_b;
    g.c = static_cast<char*>(c_base) + off_c;
    g.stream = stream;
    const int rc = LaunchLocalByType(g, t);
    if (rc != 0) {
      return rc;
    }
  }
  return 0;
}

// Batched/Grouped 循环启动：条目指针由调用方给定（已读回主机）。
// proto 提供维度/ld/转置（Grouped 每组不同 → 调用方逐组改 proto 再调）。
int RunEntryBatches(cudaDataType t, const void* const* a_entries,
                    const void* const* b_entries, void* const* c_entries,
                    int64_t count, const LocalGemm& proto, CUstream stream) {
  for (int64_t i = 0; i < count; ++i) {
    LocalGemm g = proto;
    g.a = a_entries[i];
    g.b = b_entries[i];
    g.c = c_entries[i];
    g.stream = stream;
    const int rc = LaunchLocalByType(g, t);
    if (rc != 0) {
      return rc;
    }
  }
  return 0;
}

// 本地路径的收尾分派（三个循环启动器共用）：
//   rc == 0            → *done = true, SUCCESS
//   rc == kGemmNoContext → *done = false（一批都没启动 → 上层转发放行）
//   其他               → *done = true, 映射后的错误（绝不吞驱动错误）
// 成功/驱动错误都打点 RecordCall(forwarded=false)。
void FinishLocalLaunch(int rc, const char* symbol_name, bool* done,
                       cublasStatus_t* status) {
  if (rc == 0) {
    opencuda::forward::RecordCall("cublas", symbol_name, /*forwarded=*/false);
    *status = CUBLAS_STATUS_SUCCESS;
    *done = true;
    return;
  }
  if (rc == opencuda::kernels::kGemmNoContext) {
    NoteGemmExAdmitReject(kRLaunchNoContext);
    *done = false;
    return;
  }
  opencuda::forward::RecordCall("cublas", symbol_name, /*forwarded=*/false);
  *status = MapDriverErrorToCublasStatus(rc);
  *done = true;
}

// 取 handle 的当前 stream（公开 getter；读不到 → *done=false 转发放行）。
bool ResolveStream(cublasHandle_t handle, CUstream* stream) {
  GetStreamFn get_stream = ResolveGetStream();
  if (get_stream == nullptr) {
    return false;
  }
  cudaStream_t raw = nullptr;
  if (get_stream(handle, &raw) != CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  *stream = reinterpret_cast<CUstream>(raw);
  return true;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1/13 · cublasGemmEx_64 —— GemmEx 的 64 位索引变体（范围检查后复用同一路径）
// ════════════════════════════════════════════════════════════════════════════

// ⚠ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cublasStatus_t cublasGemmEx_64(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int64_t m, int64_t n, int64_t k, const void* alpha, const void* A, cudaDataType Atype, int64_t lda, const void* B, cudaDataType Btype, int64_t ldb, const void* beta, void* C, cudaDataType Ctype, int64_t ldc, cublasComputeType_t computeType, cublasGemmAlgo_t algo) {
  if (handle != nullptr && alpha != nullptr && beta != nullptr && A != nullptr &&
      B != nullptr && C != nullptr) {
    float alpha_val = 0.0f;
    float beta_val = 0.0f;
    if (TryAdmitExCore(handle, transa, transb, m, n, k, Atype, lda, Btype, ldb,
                       Ctype, ldc, computeType, algo, alpha, beta, &alpha_val,
                       &beta_val)) {
      CUstream stream = nullptr;
      if (ResolveStream(handle, &stream)) {
        NoteGemmExAdmitLocal();
        LocalGemm g;
        g.a = A;
        g.b = B;
        g.c = C;
        g.m = static_cast<int>(m);  // ⑫ 已保证 ≤ INT32_MAX 且 > 0
        g.n = static_cast<int>(n);
        g.k = static_cast<int>(k);
        g.lda = static_cast<int>(lda);
        g.ldb = static_cast<int>(ldb);
        g.ldc = static_cast<int>(ldc);
        g.trans_a = (transa == CUBLAS_OP_T);
        g.trans_b = (transb == CUBLAS_OP_T);
        bool done = false;
        cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
        FinishLocalLaunch(LaunchLocalByType(g, Atype), "cublasGemmEx_64", &done,
                          &status);
        if (done) {
          return status;
        }
      }
    }
  } else if (handle == nullptr) {
    NoteGemmExAdmitReject(kRNullHandle);
  } else {
    NoteGemmExAdmitReject(kRNullPointer);
  }
  // 转发放行（参数与返回值原样透传；显式 typedef —— 见文件头「签名陷阱」）。
  return opencuda::forward::ForwardCallInLibrary<GemmEx64Fn>(
      "cublas", "cublasGemmEx_64", handle, transa, transb, m, n, k, alpha, A,
      Atype, lda, B, Btype, ldb, beta, C, Ctype, ldc, computeType, algo);
}

// ════════════════════════════════════════════════════════════════════════════
// 2/13 · cublasHgemm —— fp16 经典 GEMM（alpha/beta 是 __half*；无 compute/algo）
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasHgemm(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const __half* alpha, const __half* A, int lda, const __half* B, int ldb, const __half* beta, __half* C, int ldc) {
  if (handle != nullptr && alpha != nullptr && beta != nullptr && A != nullptr &&
      B != nullptr && C != nullptr) {
    float alpha_val = 0.0f;
    float beta_val = 0.0f;
    if (TryAdmitHgemmCore(handle, transa, transb, m, n, k, lda, ldb, ldc, alpha,
                          beta, &alpha_val, &beta_val)) {
      CUstream stream = nullptr;
      if (ResolveStream(handle, &stream)) {
        NoteGemmExAdmitLocal();
        LocalGemm g;
        g.a = A;
        g.b = B;
        g.c = C;
        g.m = m;
        g.n = n;
        g.k = k;
        g.lda = lda;
        g.ldb = ldb;
        g.ldc = ldc;
        g.trans_a = (transa == CUBLAS_OP_T);
        g.trans_b = (transb == CUBLAS_OP_T);
        bool done = false;
        cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
        FinishLocalLaunch(LaunchLocalByType(g, CUDA_R_16F), "cublasHgemm", &done,
                          &status);
        if (done) {
          return status;
        }
      }
    }
  } else if (handle == nullptr) {
    NoteGemmExAdmitReject(kRNullHandle);
  } else {
    NoteGemmExAdmitReject(kRNullPointer);
  }
  return opencuda::forward::ForwardCallInLibrary<HgemmFn>(
      "cublas", "cublasHgemm", handle, transa, transb, m, n, k, alpha, A, lda,
      B, ldb, beta, C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// 3/13 · cublasHgemm_64 —— Hgemm 的 64 位索引变体
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasHgemm_64(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int64_t m, int64_t n, int64_t k, const __half* alpha, const __half* A, int64_t lda, const __half* B, int64_t ldb, const __half* beta, __half* C, int64_t ldc) {
  if (handle != nullptr && alpha != nullptr && beta != nullptr && A != nullptr &&
      B != nullptr && C != nullptr) {
    float alpha_val = 0.0f;
    float beta_val = 0.0f;
    if (TryAdmitHgemmCore(handle, transa, transb, m, n, k, lda, ldb, ldc, alpha,
                          beta, &alpha_val, &beta_val)) {
      CUstream stream = nullptr;
      if (ResolveStream(handle, &stream)) {
        NoteGemmExAdmitLocal();
        LocalGemm g;
        g.a = A;
        g.b = B;
        g.c = C;
        g.m = static_cast<int>(m);  // ⑫ 已保证范围
        g.n = static_cast<int>(n);
        g.k = static_cast<int>(k);
        g.lda = static_cast<int>(lda);
        g.ldb = static_cast<int>(ldb);
        g.ldc = static_cast<int>(ldc);
        g.trans_a = (transa == CUBLAS_OP_T);
        g.trans_b = (transb == CUBLAS_OP_T);
        bool done = false;
        cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
        FinishLocalLaunch(LaunchLocalByType(g, CUDA_R_16F), "cublasHgemm_64",
                          &done, &status);
        if (done) {
          return status;
        }
      }
    }
  } else if (handle == nullptr) {
    NoteGemmExAdmitReject(kRNullHandle);
  } else {
    NoteGemmExAdmitReject(kRNullPointer);
  }
  return opencuda::forward::ForwardCallInLibrary<Hgemm64Fn>(
      "cublas", "cublasHgemm_64", handle, transa, transb, m, n, k, alpha, A,
      lda, B, ldb, beta, C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// 4/13 · cublasGemmStridedBatchedEx —— 单指针 + stride 的混合精度批量 GEMM
// ════════════════════════════════════════════════════════════════════════════

// 共用体（32/64 变体共用；维度 int64 → 准入⑫范围检查后 downcast）。
// *done = true 时 *status 是最终返回值；false → 调用方转发放行。
namespace {

void RunStridedBatchedExImpl(cublasHandle_t handle, cublasOperation_t transa,
                             cublasOperation_t transb, int64_t m, int64_t n,
                             int64_t k, const void* alpha, const void* A,
                             cudaDataType Atype, int64_t lda, long long stride_a,
                             const void* B, cudaDataType Btype, int64_t ldb,
                             long long stride_b, const void* beta, void* C,
                             cudaDataType Ctype, int64_t ldc, long long stride_c,
                             int64_t batch_count,
                             cublasComputeType_t compute_type,
                             cublasGemmAlgo_t algo, const char* symbol_name,
                             bool* done, cublasStatus_t* status) {
  *done = false;
  if (handle == nullptr) {
    NoteGemmExAdmitReject(kRNullHandle);
    return;
  }
  if (alpha == nullptr || beta == nullptr || A == nullptr || B == nullptr ||
      C == nullptr) {
    NoteGemmExAdmitReject(kRNullPointer);
    return;
  }
  float alpha_val = 0.0f;
  float beta_val = 0.0f;
  if (!TryAdmitExCore(handle, transa, transb, m, n, k, Atype, lda, Btype, ldb,
                      Ctype, ldc, compute_type, algo, alpha, beta, &alpha_val,
                      &beta_val)) {
    return;
  }
  if (!CheckBatchCount(batch_count)) {
    return;
  }
  const size_t es = ElemSizeOf(Atype);
  if (!CheckStrides(batch_count, stride_a, stride_b, stride_c, es)) {
    return;
  }
  CUstream stream = nullptr;
  if (!ResolveStream(handle, &stream)) {
    return;
  }
  NoteGemmExAdmitLocal();
  LocalGemm g;
  g.m = static_cast<int>(m);
  g.n = static_cast<int>(n);
  g.k = static_cast<int>(k);
  g.lda = static_cast<int>(lda);
  g.ldb = static_cast<int>(ldb);
  g.ldc = static_cast<int>(ldc);
  g.trans_a = (transa == CUBLAS_OP_T);
  g.trans_b = (transb == CUBLAS_OP_T);
  FinishLocalLaunch(RunStridedBatches(Atype, A, stride_a, B, stride_b, C,
                                      stride_c, batch_count, g, stream),
                    symbol_name, done, status);
}

}  // namespace

extern "C" cublasStatus_t cublasGemmStridedBatchedEx(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const void* alpha, const void* A, cudaDataType Atype, int lda, long long strideA, const void* B, cudaDataType Btype, int ldb, long long strideB, const void* beta, void* C, cudaDataType Ctype, int ldc, long long strideC, int batchCount, cublasComputeType_t computeType, cublasGemmAlgo_t algo) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RunStridedBatchedExImpl(handle, transa, transb, m, n, k, alpha, A, Atype, lda,
                          strideA, B, Btype, ldb, strideB, beta, C, Ctype, ldc,
                          strideC, batchCount, computeType, algo,
                          "cublasGemmStridedBatchedEx", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<GemmStridedBatchedExFn>(
      "cublas", "cublasGemmStridedBatchedEx", handle, transa, transb, m, n, k,
      alpha, A, Atype, lda, strideA, B, Btype, ldb, strideB, beta, C, Ctype,
      ldc, strideC, batchCount, computeType, algo);
}

// ════════════════════════════════════════════════════════════════════════════
// 5/13 · cublasGemmStridedBatchedEx_64 —— 64 位索引变体（同一共用体）
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasGemmStridedBatchedEx_64(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int64_t m, int64_t n, int64_t k, const void* alpha, const void* A, cudaDataType Atype, int64_t lda, long long strideA, const void* B, cudaDataType Btype, int64_t ldb, long long strideB, const void* beta, void* C, cudaDataType Ctype, int64_t ldc, long long strideC, int64_t batchCount, cublasComputeType_t computeType, cublasGemmAlgo_t algo) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RunStridedBatchedExImpl(handle, transa, transb, m, n, k, alpha, A, Atype, lda,
                          strideA, B, Btype, ldb, strideB, beta, C, Ctype, ldc,
                          strideC, batchCount, computeType, algo,
                          "cublasGemmStridedBatchedEx_64", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<GemmStridedBatchedEx64Fn>(
      "cublas", "cublasGemmStridedBatchedEx_64", handle, transa, transb, m, n,
      k, alpha, A, Atype, lda, strideA, B, Btype, ldb, strideB, beta, C, Ctype,
      ldc, strideC, batchCount, computeType, algo);
}

// ════════════════════════════════════════════════════════════════════════════
// 6/13 · cublasHgemmStridedBatched —— fp16 strided 批量（alpha/beta 是 __half*）
// ════════════════════════════════════════════════════════════════════════════

namespace {

void RunHgemmStridedBatchedImpl(cublasHandle_t handle, cublasOperation_t transa,
                                cublasOperation_t transb, int64_t m, int64_t n,
                                int64_t k, const __half* alpha, const __half* A,
                                int64_t lda, long long stride_a,
                                const __half* B, int64_t ldb, long long stride_b,
                                const __half* beta, __half* C, int64_t ldc,
                                long long stride_c, int64_t batch_count,
                                const char* symbol_name, bool* done,
                                cublasStatus_t* status) {
  *done = false;
  if (handle == nullptr) {
    NoteGemmExAdmitReject(kRNullHandle);
    return;
  }
  if (alpha == nullptr || beta == nullptr || A == nullptr || B == nullptr ||
      C == nullptr) {
    NoteGemmExAdmitReject(kRNullPointer);
    return;
  }
  float alpha_val = 0.0f;
  float beta_val = 0.0f;
  if (!TryAdmitHgemmCore(handle, transa, transb, m, n, k, lda, ldb, ldc, alpha,
                         beta, &alpha_val, &beta_val)) {
    return;
  }
  if (!CheckBatchCount(batch_count)) {
    return;
  }
  // fp16 → 元素大小恒 2。
  if (!CheckStrides(batch_count, stride_a, stride_b, stride_c, 2)) {
    return;
  }
  CUstream stream = nullptr;
  if (!ResolveStream(handle, &stream)) {
    return;
  }
  NoteGemmExAdmitLocal();
  LocalGemm g;
  g.m = static_cast<int>(m);
  g.n = static_cast<int>(n);
  g.k = static_cast<int>(k);
  g.lda = static_cast<int>(lda);
  g.ldb = static_cast<int>(ldb);
  g.ldc = static_cast<int>(ldc);
  g.trans_a = (transa == CUBLAS_OP_T);
  g.trans_b = (transb == CUBLAS_OP_T);
  FinishLocalLaunch(RunStridedBatches(CUDA_R_16F, A, stride_a, B, stride_b, C,
                                      stride_c, batch_count, g, stream),
                    symbol_name, done, status);
}

}  // namespace

extern "C" cublasStatus_t cublasHgemmStridedBatched(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const __half* alpha, const __half* A, int lda, long long strideA, const __half* B, int ldb, long long strideB, const __half* beta, __half* C, int ldc, long long strideC, int batchCount) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RunHgemmStridedBatchedImpl(handle, transa, transb, m, n, k, alpha, A, lda,
                             strideA, B, ldb, strideB, beta, C, ldc, strideC,
                             batchCount, "cublasHgemmStridedBatched", &done,
                             &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<HgemmStridedBatchedFn>(
      "cublas", "cublasHgemmStridedBatched", handle, transa, transb, m, n, k,
      alpha, A, lda, strideA, B, ldb, strideB, beta, C, ldc, strideC,
      batchCount);
}

// ════════════════════════════════════════════════════════════════════════════
// 7/13 · cublasHgemmStridedBatched_64 —— 64 位索引变体（同一共用体）
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasHgemmStridedBatched_64(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int64_t m, int64_t n, int64_t k, const __half* alpha, const __half* A, int64_t lda, long long strideA, const __half* B, int64_t ldb, long long strideB, const __half* beta, __half* C, int64_t ldc, long long strideC, int64_t batchCount) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RunHgemmStridedBatchedImpl(handle, transa, transb, m, n, k, alpha, A, lda,
                             strideA, B, ldb, strideB, beta, C, ldc, strideC,
                             batchCount, "cublasHgemmStridedBatched_64", &done,
                             &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<HgemmStridedBatched64Fn>(
      "cublas", "cublasHgemmStridedBatched_64", handle, transa, transb, m, n,
      k, alpha, A, lda, strideA, B, ldb, strideB, beta, C, ldc, strideC,
      batchCount);
}

// ════════════════════════════════════════════════════════════════════════════
// 8/13 · cublasGemmBatchedEx —— 设备指针数组的混合精度批量 GEMM
// ════════════════════════════════════════════════════════════════════════════

namespace {

void RunBatchedExImpl(cublasHandle_t handle, cublasOperation_t transa,
                      cublasOperation_t transb, int64_t m, int64_t n, int64_t k,
                      const void* alpha, const void* const* A_array,
                      cudaDataType Atype, int64_t lda,
                      const void* const* B_array, cudaDataType Btype, int64_t ldb,
                      const void* beta, void* const* C_array, cudaDataType Ctype,
                      int64_t ldc, int64_t batch_count,
                      cublasComputeType_t compute_type,
                      cublasGemmAlgo_t algo, const char* symbol_name, bool* done,
                      cublasStatus_t* status) {
  *done = false;
  if (handle == nullptr) {
    NoteGemmExAdmitReject(kRNullHandle);
    return;
  }
  if (alpha == nullptr || beta == nullptr || A_array == nullptr ||
      B_array == nullptr || C_array == nullptr) {
    NoteGemmExAdmitReject(kRNullPointer);
    return;
  }
  float alpha_val = 0.0f;
  float beta_val = 0.0f;
  if (!TryAdmitExCore(handle, transa, transb, m, n, k, Atype, lda, Btype, ldb,
                      Ctype, ldc, compute_type, algo, alpha, beta, &alpha_val,
                      &beta_val)) {
    return;
  }
  if (!CheckBatchCount(batch_count)) {
    return;
  }
  CUstream stream = nullptr;
  if (!ResolveStream(handle, &stream)) {
    return;
  }
  // 设备指针数组读回主机（三个数组；任何一个读不回 → device_array + 转发。
  // 此时一个内核都还没启动 → 整体转发安全）。
  std::vector<void*> a_entries;
  std::vector<void*> b_entries;
  std::vector<void*> c_entries;
  if (!ReadDevicePtrArray(A_array, batch_count, &a_entries, stream) ||
      !ReadDevicePtrArray(B_array, batch_count, &b_entries, stream) ||
      !ReadDevicePtrArray(C_array, batch_count, &c_entries, stream)) {
    NoteGemmExAdmitReject(kRFamDeviceArray);
    return;
  }
  NoteGemmExAdmitLocal();
  LocalGemm g;
  g.m = static_cast<int>(m);
  g.n = static_cast<int>(n);
  g.k = static_cast<int>(k);
  g.lda = static_cast<int>(lda);
  g.ldb = static_cast<int>(ldb);
  g.ldc = static_cast<int>(ldc);
  g.trans_a = (transa == CUBLAS_OP_T);
  g.trans_b = (transb == CUBLAS_OP_T);
  FinishLocalLaunch(RunEntryBatches(Atype, a_entries.data(), b_entries.data(),
                                    c_entries.data(), batch_count, g, stream),
                    symbol_name, done, status);
}

}  // namespace

extern "C" cublasStatus_t cublasGemmBatchedEx(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const void* alpha, const void* const Aarray[], cudaDataType Atype, int lda, const void* const Barray[], cudaDataType Btype, int ldb, const void* beta, void* const Carray[], cudaDataType Ctype, int ldc, int batchCount, cublasComputeType_t computeType, cublasGemmAlgo_t algo) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RunBatchedExImpl(handle, transa, transb, m, n, k, alpha, Aarray, Atype, lda,
                   Barray, Btype, ldb, beta, Carray, Ctype, ldc, batchCount,
                   computeType, algo, "cublasGemmBatchedEx", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<GemmBatchedExFn>(
      "cublas", "cublasGemmBatchedEx", handle, transa, transb, m, n, k, alpha,
      Aarray, Atype, lda, Barray, Btype, ldb, beta, Carray, Ctype, ldc,
      batchCount, computeType, algo);
}

// ════════════════════════════════════════════════════════════════════════════
// 9/13 · cublasGemmBatchedEx_64 —— 64 位索引变体（同一共用体）
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasGemmBatchedEx_64(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int64_t m, int64_t n, int64_t k, const void* alpha, const void* const Aarray[], cudaDataType Atype, int64_t lda, const void* const Barray[], cudaDataType Btype, int64_t ldb, const void* beta, void* const Carray[], cudaDataType Ctype, int64_t ldc, int64_t batchCount, cublasComputeType_t computeType, cublasGemmAlgo_t algo) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RunBatchedExImpl(handle, transa, transb, m, n, k, alpha, Aarray, Atype, lda,
                   Barray, Btype, ldb, beta, Carray, Ctype, ldc, batchCount,
                   computeType, algo, "cublasGemmBatchedEx_64", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<GemmBatchedEx64Fn>(
      "cublas", "cublasGemmBatchedEx_64", handle, transa, transb, m, n, k,
      alpha, Aarray, Atype, lda, Barray, Btype, ldb, beta, Carray, Ctype, ldc,
      batchCount, computeType, algo);
}

// ════════════════════════════════════════════════════════════════════════════
// 10/13 · cublasHgemmBatched —— fp16 设备指针数组批量（alpha/beta 是 __half*）
// ════════════════════════════════════════════════════════════════════════════

namespace {

void RunHgemmBatchedImpl(cublasHandle_t handle, cublasOperation_t transa,
                         cublasOperation_t transb, int64_t m, int64_t n,
                         int64_t k, const __half* alpha,
                         const __half* const* A_array, int64_t lda,
                         const __half* const* B_array, int64_t ldb,
                         const __half* beta, __half* const* C_array, int64_t ldc,
                         int64_t batch_count, const char* symbol_name, bool* done,
                         cublasStatus_t* status) {
  *done = false;
  if (handle == nullptr) {
    NoteGemmExAdmitReject(kRNullHandle);
    return;
  }
  if (alpha == nullptr || beta == nullptr || A_array == nullptr ||
      B_array == nullptr || C_array == nullptr) {
    NoteGemmExAdmitReject(kRNullPointer);
    return;
  }
  float alpha_val = 0.0f;
  float beta_val = 0.0f;
  if (!TryAdmitHgemmCore(handle, transa, transb, m, n, k, lda, ldb, ldc, alpha,
                         beta, &alpha_val, &beta_val)) {
    return;
  }
  if (!CheckBatchCount(batch_count)) {
    return;
  }
  CUstream stream = nullptr;
  if (!ResolveStream(handle, &stream)) {
    return;
  }
  std::vector<void*> a_entries;
  std::vector<void*> b_entries;
  std::vector<void*> c_entries;
  if (!ReadDevicePtrArray(A_array, batch_count, &a_entries, stream) ||
      !ReadDevicePtrArray(B_array, batch_count, &b_entries, stream) ||
      !ReadDevicePtrArray(C_array, batch_count, &c_entries, stream)) {
    NoteGemmExAdmitReject(kRFamDeviceArray);
    return;
  }
  NoteGemmExAdmitLocal();
  LocalGemm g;
  g.m = static_cast<int>(m);
  g.n = static_cast<int>(n);
  g.k = static_cast<int>(k);
  g.lda = static_cast<int>(lda);
  g.ldb = static_cast<int>(ldb);
  g.ldc = static_cast<int>(ldc);
  g.trans_a = (transa == CUBLAS_OP_T);
  g.trans_b = (transb == CUBLAS_OP_T);
  FinishLocalLaunch(RunEntryBatches(CUDA_R_16F, a_entries.data(),
                                    b_entries.data(), c_entries.data(),
                                    batch_count, g, stream),
                    symbol_name, done, status);
}

}  // namespace

extern "C" cublasStatus_t cublasHgemmBatched(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const __half* alpha, const __half* const Aarray[], int lda, const __half* const Barray[], int ldb, const __half* beta, __half* const Carray[], int ldc, int batchCount) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RunHgemmBatchedImpl(handle, transa, transb, m, n, k, alpha, Aarray, lda,
                      Barray, ldb, beta, Carray, ldc, batchCount,
                      "cublasHgemmBatched", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<HgemmBatchedFn>(
      "cublas", "cublasHgemmBatched", handle, transa, transb, m, n, k, alpha,
      Aarray, lda, Barray, ldb, beta, Carray, ldc, batchCount);
}

// ════════════════════════════════════════════════════════════════════════════
// 11/13 · cublasHgemmBatched_64 —— 64 位索引变体（同一共用体）
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasHgemmBatched_64(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int64_t m, int64_t n, int64_t k, const __half* alpha, const __half* const Aarray[], int64_t lda, const __half* const Barray[], int64_t ldb, const __half* beta, __half* const Carray[], int64_t ldc, int64_t batchCount) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RunHgemmBatchedImpl(handle, transa, transb, m, n, k, alpha, Aarray, lda,
                      Barray, ldb, beta, Carray, ldc, batchCount,
                      "cublasHgemmBatched_64", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<HgemmBatched64Fn>(
      "cublas", "cublasHgemmBatched_64", handle, transa, transb, m, n, k,
      alpha, Aarray, lda, Barray, ldb, beta, Carray, ldc, batchCount);
}

// ════════════════════════════════════════════════════════════════════════════
// 12/13 · cublasGemmGroupedBatchedEx —— 每组维度可变的批量 GEMM
//        （元数据数组在主机；A/B/C 指针数组在设备 —— 官方文档参数表）
// ════════════════════════════════════════════════════════════════════════════

namespace {

// Grouped 准入 + 本地循环。检查顺序（首个拒绝即计数）：
//   ① handle → ② 全部数组空指针 → ③ computeType → ④ 类型一致 →
//   ⑤ group_count → ⑥ pointer mode → ⑦ 逐组（trans_a/trans_b/shape_mnk/
//   group_size→group_shape/leading_dim/dim_too_large/problem_count 上限
//   →group_shape；组间按下标序）→ ⑧ alpha/beta（逐组，HOST float）→
//   ⑨ 设备指针数组读回 → device_array → ⑩ 本地计数 + 逐组逐条目启动。
//
// ⚠ Grouped 无 algo 参数（官方签名如此）→ 无 algo 检查。
// ⚠ 模板参数 DimT：32 位符号的元数据数组是 int*，_64 变体是 int64_t*
//   （const int* **不能**隐式转 const int64_t* → 必须模板化，不能写死一种）。
template <typename DimT>
void RunGroupedBatchedExImpl(
    cublasHandle_t handle, const cublasOperation_t* transa_array,
    const cublasOperation_t* transb_array, const DimT* m_array,
    const DimT* n_array, const DimT* k_array, const void* alpha_array,
    const void* const* A_array, cudaDataType Atype, const DimT* lda_array,
    const void* const* B_array, cudaDataType Btype, const DimT* ldb_array,
    const void* beta_array, void* const* C_array, cudaDataType Ctype,
    const DimT* ldc_array, int64_t group_count, const DimT* group_size,
    cublasComputeType_t compute_type, const char* symbol_name, bool* done,
    cublasStatus_t* status) {
  *done = false;
  // ① handle。
  if (handle == nullptr) {
    NoteGemmExAdmitReject(kRNullHandle);
    return;
  }
  // ② 全部数组非空（官方对 NULL 数组回 INVALID_VALUE —— 我们转发给官方处理）。
  if (transa_array == nullptr || transb_array == nullptr ||
      m_array == nullptr || n_array == nullptr || k_array == nullptr ||
      alpha_array == nullptr || A_array == nullptr || lda_array == nullptr ||
      B_array == nullptr || ldb_array == nullptr || beta_array == nullptr ||
      C_array == nullptr || ldc_array == nullptr || group_size == nullptr) {
    NoteGemmExAdmitReject(kRNullPointer);
    return;
  }
  // ③ computeType == COMPUTE_32F。
  if (compute_type != CUBLAS_COMPUTE_32F) {
    NoteGemmExAdmitReject(kRComputeType);
    return;
  }
  // ④ 类型一致 ∈ {16F, 16BF, 32F}。
  if (!(Atype == Btype && Btype == Ctype && ElemSizeOf(Atype) != 0)) {
    NoteGemmExAdmitReject(kRType);
    return;
  }
  // ⑤ group_count > 0 且 ≤ INT32_MAX。
  if (!CheckBatchCount(group_count)) {
    return;
  }
  // ⑥ pointer mode == HOST（官方文档：DEVICE → NOT_SUPPORTED；我们保守转发）。
  GetPointerModeFn get_pointer_mode = ResolveGetPointerMode();
  if (get_pointer_mode == nullptr) {
    NoteGemmExAdmitReject(kRPointerMode);
    return;
  }
  cublasPointerMode_t pointer_mode = CUBLAS_POINTER_MODE_DEVICE;
  if (get_pointer_mode(handle, &pointer_mode) != CUBLAS_STATUS_SUCCESS ||
      pointer_mode != CUBLAS_POINTER_MODE_HOST) {
    NoteGemmExAdmitReject(kRPointerMode);
    return;
  }
  // ⑦ 逐组检查（组间按下标序；组内顺序固定，见函数头）。
  // ⚠ DimT 可能是 int（32 位符号）→ 全部先转 int64 再比较（避免
  //   -Wtype-limits 把「恒假」当告警 —— 与 cublas_gemm_ex.cc ⑫ 同款纪律）。
  constexpr int64_t kMaxDimension = 2147483647;
  int64_t problem_count = 0;
  for (int64_t i = 0; i < group_count; ++i) {
    const int64_t m_i = static_cast<int64_t>(m_array[i]);
    const int64_t n_i = static_cast<int64_t>(n_array[i]);
    const int64_t k_i = static_cast<int64_t>(k_array[i]);
    const int64_t lda_i = static_cast<int64_t>(lda_array[i]);
    const int64_t ldb_i = static_cast<int64_t>(ldb_array[i]);
    const int64_t ldc_i = static_cast<int64_t>(ldc_array[i]);
    const int64_t gs_i = static_cast<int64_t>(group_size[i]);
    if (transa_array[i] != CUBLAS_OP_N && transa_array[i] != CUBLAS_OP_T) {
      NoteGemmExAdmitReject(kRTransA);
      return;
    }
    if (transb_array[i] != CUBLAS_OP_N && transb_array[i] != CUBLAS_OP_T) {
      NoteGemmExAdmitReject(kRTransB);
      return;
    }
    if (m_i <= 0 || n_i <= 0 || k_i <= 0) {
      NoteGemmExAdmitReject(kRShapeMnk);
      return;
    }
    if (gs_i <= 0) {
      NoteGemmExAdmitReject(kRFamGroupShape);
      return;
    }
    const int64_t a_rows =
        (transa_array[i] == CUBLAS_OP_N) ? m_i : k_i;
    const int64_t b_rows =
        (transb_array[i] == CUBLAS_OP_N) ? k_i : n_i;
    if (lda_i < a_rows || ldb_i < b_rows || ldc_i < m_i) {
      NoteGemmExAdmitReject(kRLeadingDim);
      return;
    }
    if (m_i > kMaxDimension || n_i > kMaxDimension || k_i > kMaxDimension ||
        lda_i > kMaxDimension || ldb_i > kMaxDimension ||
        ldc_i > kMaxDimension) {
      NoteGemmExAdmitReject(kRDimTooLarge);
      return;
    }
    // problem_count 上限（⑦ 的一部分：逐组累加，溢出即拒 —— group_shape）。
    if (gs_i > kMaxDimension || problem_count > kMaxDimension - gs_i) {
      NoteGemmExAdmitReject(kRFamGroupShape);
      return;
    }
    problem_count += gs_i;
  }
  // ⑧ alpha/beta：逐组（HOST float，scale type = CUDA_R_32F —— compute 32F
  //    时官方文档的 Scale Type；全部 == 1.0/0.0 才放行）。
  const float* alpha_values = static_cast<const float*>(alpha_array);
  const float* beta_values = static_cast<const float*>(beta_array);
  for (int64_t i = 0; i < group_count; ++i) {
    if (alpha_values[i] != 1.0f || beta_values[i] != 0.0f) {
      NoteGemmExAdmitReject(kRAlphaBeta);
      return;
    }
  }
  CUstream stream = nullptr;
  if (!ResolveStream(handle, &stream)) {
    return;
  }
  // ⑩ 设备指针数组读回（长度 problem_count；读不回 → device_array + 转发）。
  std::vector<void*> a_entries;
  std::vector<void*> b_entries;
  std::vector<void*> c_entries;
  if (!ReadDevicePtrArray(A_array, problem_count, &a_entries, stream) ||
      !ReadDevicePtrArray(B_array, problem_count, &b_entries, stream) ||
      !ReadDevicePtrArray(C_array, problem_count, &c_entries, stream)) {
    NoteGemmExAdmitReject(kRFamDeviceArray);
    return;
  }
  // ⑪ 本地计数 + 逐组逐条目启动（组内所有矩阵同维度/ld/转置）。
  NoteGemmExAdmitLocal();
  int64_t idx = 0;
  for (int64_t i = 0; i < group_count; ++i) {
    LocalGemm g;
    g.m = static_cast<int>(m_array[i]);
    g.n = static_cast<int>(n_array[i]);
    g.k = static_cast<int>(k_array[i]);
    g.lda = static_cast<int>(lda_array[i]);
    g.ldb = static_cast<int>(ldb_array[i]);
    g.ldc = static_cast<int>(ldc_array[i]);
    g.trans_a = (transa_array[i] == CUBLAS_OP_T);
    g.trans_b = (transb_array[i] == CUBLAS_OP_T);
    const int rc = RunEntryBatches(Atype, a_entries.data() + idx,
                                   b_entries.data() + idx,
                                   c_entries.data() + idx, group_size[i], g,
                                   stream);
    if (rc != 0) {
      FinishLocalLaunch(rc, symbol_name, done, status);
      return;
    }
    idx += group_size[i];
  }
  FinishLocalLaunch(0, symbol_name, done, status);
}

}  // namespace

extern "C" cublasStatus_t cublasGemmGroupedBatchedEx(cublasHandle_t handle, const cublasOperation_t transa_array[], const cublasOperation_t transb_array[], const int m_array[], const int n_array[], const int k_array[], const void* alpha_array, const void* const Aarray[], cudaDataType_t Atype, const int lda_array[], const void* const Barray[], cudaDataType_t Btype, const int ldb_array[], const void* beta_array, void* const Carray[], cudaDataType_t Ctype, const int ldc_array[], int group_count, const int group_size[], cublasComputeType_t computeType) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RunGroupedBatchedExImpl(
      handle, transa_array, transb_array, m_array, n_array, k_array,
      alpha_array, Aarray, Atype, lda_array, Barray, Btype, ldb_array,
      beta_array, Carray, Ctype, ldc_array, group_count, group_size,
      computeType, "cublasGemmGroupedBatchedEx", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<GemmGroupedBatchedExFn>(
      "cublas", "cublasGemmGroupedBatchedEx", handle, transa_array,
      transb_array, m_array, n_array, k_array, alpha_array, Aarray, Atype,
      lda_array, Barray, Btype, ldb_array, beta_array, Carray, Ctype,
      ldc_array, group_count, group_size, computeType);
}

// ════════════════════════════════════════════════════════════════════════════
// 13/13 · cublasGemmGroupedBatchedEx_64 —— 64 位索引变体（同一共用体）
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasGemmGroupedBatchedEx_64(cublasHandle_t handle, const cublasOperation_t transa_array[], const cublasOperation_t transb_array[], const int64_t m_array[], const int64_t n_array[], const int64_t k_array[], const void* alpha_array, const void* const Aarray[], cudaDataType_t Atype, const int64_t lda_array[], const void* const Barray[], cudaDataType_t Btype, const int64_t ldb_array[], const void* beta_array, void* const Carray[], cudaDataType_t Ctype, const int64_t ldc_array[], int64_t group_count, const int64_t group_size[], cublasComputeType_t computeType) {
  bool done = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  RunGroupedBatchedExImpl(
      handle, transa_array, transb_array, m_array, n_array, k_array,
      alpha_array, Aarray, Atype, lda_array, Barray, Btype, ldb_array,
      beta_array, Carray, Ctype, ldc_array, group_count, group_size,
      computeType, "cublasGemmGroupedBatchedEx_64", &done, &status);
  if (done) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<GemmGroupedBatchedEx64Fn>(
      "cublas", "cublasGemmGroupedBatchedEx_64", handle, transa_array,
      transb_array, m_array, n_array, k_array, alpha_array, Aarray, Atype,
      lda_array, Barray, Btype, ldb_array, beta_array, Carray, Ctype,
      ldc_array, group_count, group_size, computeType);
}