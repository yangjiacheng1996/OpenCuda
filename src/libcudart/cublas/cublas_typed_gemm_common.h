// OpenCuda · cuBLAS · typed GEMM 族的**共享核心**（准入元素 / 设备数组读回 /
// 循环启动 / 分核派发 —— SA-0115）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   typed GEMM 全家族 44 符号（S/D/C/Z × base/v2/_64/Batched/StridedBatched/
//   GroupedBatched/Ex/3m）的本地路径共享同一套结构：准入检查 → （批量族的）
//   设备指针数组读回 / stride 偏移 → 逐条/逐批启动内核。型别差异（标量类型 /
//   内核选择）收敛到 Kind 枚举 + LaunchTypedGemm 一个派发点。
//
//   本头文件只含 **scalar-agnostic** 的部分（int64 维度 / 指针 / 流 / 计数）；
//   alpha/beta 的解引用按 Kind 在 LaunchTypedGemm 内做（准入已确认 HOST 模式）。
//
// ── 分层（任务书 §二）─────────────────────────────────────────────────────────
//
//   ① 复用层：Kind::kFp32 → 既有 LaunchGemmFp32（gemm_kernel.cu，Kahan 补偿）
//      —— S 族 9 符号（Sgemm base 是 EP 转发，见 stats 头）+ SgemmEx{,_64}。
//   ② fp64 层：Kind::kFp64 → 新 LaunchGemmFp64（gemm_fp64_kernel.cu）—— D 族 9。
//   ③ 复数层：Kind::kCplx32 / kZcplx64 → 新 LaunchGemmCplx32 / LaunchGemmZcplx64
//      + 3m 编排（LaunchTypedGemm3m）—— C 族 17 + Z 族 9。
//
//   每层独立可交付：本头文件随层扩展（② 加 kFp64 分支，③ 加复数分支与 3m）。
//
// ── 结构模板（只读参照，禁改）──────────────────────────────────────────────────
//
//   设备指针数组读回 / 捕获守卫 / stride 偏移溢出检查 / FinishLocalLaunch 的
//   「无上下文 → 转发放行；驱动错误 → 映射、绝不转发」语义，与
//   cublas_gemm_batched_family.cc（SA-0105）逐条一致 —— 那是已验收的同款先例。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）──────────────────────────────────────
//
//   gen_forwarders.py 用正则按「行首完整定义形态」扫 src/libcudart/** 的强定义，
//   块注释里独占一行的完整签名会被误判 → 本文件**只用 // 行注释**，且不在注释
//   里写任何符号的完整定义形态。

#ifndef OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_TYPED_GEMM_COMMON_H_
#define OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_TYPED_GEMM_COMMON_H_

#include <cublas_api.h>
#include <cuda.h>  // CUresult / CUstream / CUdeviceptr / 捕获状态枚举

#include <cstdint>
#include <dlfcn.h>
#include <vector>

#include "forward/forward_dispatch.h"
#include "kernels/gemm_complex_launcher.h"
#include "kernels/gemm_fp64_launcher.h"
#include "kernels/gemm_launcher.h"
#include "libcudart/cublas/cublas_typed_gemm_stats.h"

namespace opencuda {
namespace cublas {
namespace typedgemm {

using opencuda::cublas::NoteTypedGemmLocal;
using opencuda::cublas::NoteTypedGemmReject;

// 拒绝原因短名（枚举在 cublas_typed_gemm_stats.h；顺序 = 检查顺序）。
constexpr int kRNullHandle = opencuda::cublas::kTypedGemmRejectNullHandle;
constexpr int kRNullPointer = opencuda::cublas::kTypedGemmRejectNullPointer;
constexpr int kRType = opencuda::cublas::kTypedGemmRejectType;
constexpr int kRComputeType = opencuda::cublas::kTypedGemmRejectComputeType;
constexpr int kRTransA = opencuda::cublas::kTypedGemmRejectTransA;
constexpr int kRTransB = opencuda::cublas::kTypedGemmRejectTransB;
constexpr int kRShapeMnk = opencuda::cublas::kTypedGemmRejectShapeMnk;
constexpr int kRPointerMode = opencuda::cublas::kTypedGemmRejectPointerMode;
constexpr int kRLeadingDim = opencuda::cublas::kTypedGemmRejectLeadingDim;
constexpr int kRDimTooLarge = opencuda::cublas::kTypedGemmRejectDimTooLarge;
constexpr int kRBatchCount = opencuda::cublas::kTypedGemmRejectBatchCount;
constexpr int kRStride = opencuda::cublas::kTypedGemmRejectStride;
constexpr int kRDeviceArray = opencuda::cublas::kTypedGemmRejectDeviceArray;
constexpr int kRGroupShape = opencuda::cublas::kTypedGemmRejectGroupShape;
constexpr int kRV1BaseEp = opencuda::cublas::kTypedGemmRejectV1BaseEp;
constexpr int kR3mEp = opencuda::cublas::kTypedGemmReject3mEp;
constexpr int kRLaunchNoContext = opencuda::cublas::kTypedGemmRejectLaunchNoContext;
constexpr int kRDriverLaunch = opencuda::cublas::kTypedGemmRejectDriverLaunch;

// ── 内核路由 ──────────────────────────────────────────────────────────────────

// 本地路径的内核选择（任务书 §二 的三层）。
enum class Kind {
  kFp32 = 0,    // ① S 族：既有 LaunchGemmFp32（Kahan）
  kFp64,        // ② D 族：新 LaunchGemmFp64（gemm_fp64_kernel.cu）
  kCplx32,      // ③ C 族 4m：新 LaunchGemmCplx32（cuComplex 分量，Kahan）
  kZcplx64,     // ③ Z 族 4m：新 LaunchGemmZcplx64（cuDoubleComplex 分量）
};

// 一次 GEMM 的本地描述（列主序；C 与 D 同指针 in-place）。
// alpha/beta 是**指针**（类型随 Kind：float / double / cuComplex /
// cuDoubleComplex）—— 解引用在 LaunchTypedGemm 内按 Kind 做（准入已确认
// pointer mode == HOST 或 V1 传值场景，解引用安全）。
struct TypedGemmDesc {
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
  const void* alpha = nullptr;
  const void* beta = nullptr;
  void* stream = nullptr;
};

// 元素大小（字节）随 Kind：fp32=4 / fp64=8 / cuComplex=8 / cuDoubleComplex=16。
// stride 偏移的「×元素大小」用（批量族的偏移溢出检查）。
inline size_t ElemSizeOfKind(Kind kind) {
  switch (kind) {
    case Kind::kFp32: return 4;
    case Kind::kFp64: return 8;
    case Kind::kCplx32: return 8;
    case Kind::kZcplx64: return 16;
    default: return 0;
  }
}

// ── 官方公开 getter（不解引用官方的不透明结构体 —— §7.2 红线）──────────────────

using GetStreamFn = decltype(&::cublasGetStream_v2);
using GetPointerModeFn = decltype(&::cublasGetPointerMode_v2);

inline GetStreamFn ResolveGetStream() {
  return opencuda::forward::ResolveAs<GetStreamFn>("cublasGetStream_v2", "cublas");
}

inline GetPointerModeFn ResolveGetPointerMode() {
  return opencuda::forward::ResolveAs<GetPointerModeFn>(
      "cublasGetPointerMode_v2", "cublas");
}

// 驱动错误码 → cublasStatus_t（与 cublas_sgemm_v2.cc / cublas_gemm_batched_family.cc
// 的同名映射逐条一致 —— ADR-003 §2.4）。
inline cublasStatus_t MapDriverErrorToCublasStatus(int driver_error) {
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

// 取 handle 的当前 stream（公开 getter；读不到 → false → 调用方转发放行）。
inline bool ResolveStream(cublasHandle_t handle, CUstream* stream) {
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

// ── 准入元素（scalar-agnostic；顺序 = stats 头枚举顺序，首个拒绝即计数）─────────

// 转置检查（V2/_64/Batched/... 的 cublasOperation_t）：只支持 N 与 T。
inline bool CheckTrans(cublasOperation_t transa, cublasOperation_t transb) {
  if (transa != CUBLAS_OP_N && transa != CUBLAS_OP_T) {
    NoteTypedGemmReject(kRTransA);
    return false;
  }
  if (transb != CUBLAS_OP_N && transb != CUBLAS_OP_T) {
    NoteTypedGemmReject(kRTransB);
    return false;
  }
  return true;
}

// 维度检查：m/n/k > 0。
inline bool CheckShapeMnk(int64_t m, int64_t n, int64_t k) {
  if (m <= 0 || n <= 0 || k <= 0) {
    NoteTypedGemmReject(kRShapeMnk);
    return false;
  }
  return true;
}

// pointer mode 检查：必须 HOST（否则 alpha/beta 指向设备内存，不能解引用）。
inline bool CheckPointerModeHost(cublasHandle_t handle) {
  GetPointerModeFn get_pointer_mode = ResolveGetPointerMode();
  if (get_pointer_mode == nullptr) {
    NoteTypedGemmReject(kRPointerMode);
    return false;
  }
  cublasPointerMode_t pointer_mode = CUBLAS_POINTER_MODE_DEVICE;
  if (get_pointer_mode(handle, &pointer_mode) != CUBLAS_STATUS_SUCCESS) {
    NoteTypedGemmReject(kRPointerMode);
    return false;
  }
  if (pointer_mode != CUBLAS_POINTER_MODE_HOST) {
    NoteTypedGemmReject(kRPointerMode);
    return false;
  }
  return true;
}

// leading dimension 检查（列主序：transa=T→lda≥k，N→lda≥m；transb 同理；ldc≥m）。
inline bool CheckLeadingDim(cublasOperation_t transa, cublasOperation_t transb,
                            int64_t m, int64_t k, int64_t n, int64_t lda,
                            int64_t ldb, int64_t ldc) {
  const int64_t a_rows = (transa == CUBLAS_OP_N) ? m : k;
  const int64_t b_rows = (transb == CUBLAS_OP_N) ? k : n;
  if (lda < a_rows || ldb < b_rows || ldc < m) {
    NoteTypedGemmReject(kRLeadingDim);
    return false;
  }
  return true;
}

// 尺寸上限：内核参数是 int32 → 全部 ≤ INT32_MAX（_64 变体的范围检查就在这一步；
// 用 int64 比较，避免 -Wtype-limits）。
inline bool CheckDimRange(int64_t m, int64_t n, int64_t k, int64_t lda, int64_t ldb,
                          int64_t ldc) {
  constexpr int64_t kMaxDimension = 2147483647;
  if (m > kMaxDimension || n > kMaxDimension || k > kMaxDimension ||
      lda > kMaxDimension || ldb > kMaxDimension || ldc > kMaxDimension) {
    NoteTypedGemmReject(kRDimTooLarge);
    return false;
  }
  return true;
}

// batchCount / group_count 合法性：> 0 且 ≤ INT32_MAX。
inline bool CheckBatchCount(int64_t batch_count) {
  constexpr int64_t kMaxBatch = 2147483647;
  if (batch_count <= 0 || batch_count > kMaxBatch) {
    NoteTypedGemmReject(kRBatchCount);
    return false;
  }
  return true;
}

// 第 index 批相对基址的**字节**偏移。stride 是元素个数（官方公开文档；
// 与 SA-0021/0105 同语义）→ ×元素大小后仍须放得下 int64。
// 返回 false → stride < 0 / 乘法溢出 / 字节偏移溢出 → 调用方计数 + 转发。
inline bool ComputeBatchOffsetBytes(int64_t index, int64_t stride, size_t elem_size,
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
// stride ≥ 0 时最后一批最大 —— 与 SA-0021/0105 同论证）。
inline bool CheckStrides(int64_t batch_count, int64_t stride_a, int64_t stride_b,
                         int64_t stride_c, size_t elem_size) {
  const int64_t last = batch_count - 1;
  int64_t bytes = 0;
  if (!ComputeBatchOffsetBytes(last, stride_a, elem_size, &bytes) ||
      !ComputeBatchOffsetBytes(last, stride_b, elem_size, &bytes) ||
      !ComputeBatchOffsetBytes(last, stride_c, elem_size, &bytes)) {
    NoteTypedGemmReject(kRStride);
    return false;
  }
  return true;
}

// ── 设备指针数组读回（Batched / Grouped 族专用；SA-0105 同款）───────────────────
//
// 官方在**设备上**读指针数组（内核内解引用）；本地路径要逐条目启动 → 必须
// 先读回主机。定序 = 在 cublas stream 上 DtoHAsync + StreamSynchronize：
// 与该 stream 上的先前写入（填数组的 kernel/memcpy）严格定序 —— 与官方
// 「在 cublas stream 上读」的可见性语义一致。
//
// ⚠ 代价 = 每次调用一次主机同步停顿（性能限制，报告诚实标注；本批符号观测面
//   = 0 调用，无框架影响）。
// ⚠ 流捕获中 → 拒绝（主机同步读在捕获里非法；官方支持捕获 → 转发）。
struct DriverSubset {
  CUresult (*ctx_get_current)(CUcontext*) = nullptr;
  CUresult (*memcpy_dtoh_async)(void*, CUdeviceptr, size_t, CUstream) = nullptr;
  CUresult (*stream_synchronize)(CUstream) = nullptr;
  CUresult (*stream_is_capturing)(CUstream, CUstreamCaptureStatus*) = nullptr;
  bool ok = false;
};

inline DriverSubset& DriverSubsetRef() {
  static DriverSubset* api = [] {
    DriverSubset* a = new DriverSubset();
    // dlopen 用**库名**（与 src/common/driver_init.h 同款；绝不产生
    // NEEDED libcuda.so.1 —— ADR-002）。
    void* handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
      return a;
    }
    a->ctx_get_current = reinterpret_cast<decltype(a->ctx_get_current)>(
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

// 把一个设备指针数组（count 个条目）读回 storage（调用方提供的承接）。
// 返回 false 的各种情形（无上下文 / 捕获中 / DtoH 失败 / 同步失败 / 条目
// 空指针）→ 调用方统一记 device_array + 转发（此时**一个内核都还没启动**，
// 整体转发是安全的）。
inline bool ReadDevicePtrArray(const void* dev_array, int64_t count,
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
  const CUstream query_stream =
      (stream == nullptr) ? static_cast<CUstream>(CU_STREAM_LEGACY) : stream;
  CUstreamCaptureStatus capture = CU_STREAM_CAPTURE_STATUS_ACTIVE;
  if (api.stream_is_capturing(query_stream, &capture) != CUDA_SUCCESS ||
      capture != CU_STREAM_CAPTURE_STATUS_NONE) {
    return false;
  }
  storage->assign(static_cast<size_t>(count), nullptr);
  if (api.memcpy_dtoh_async(storage->data(),
                            reinterpret_cast<CUdeviceptr>(dev_array),
                            static_cast<size_t>(count) * sizeof(void*),
                            stream) != CUDA_SUCCESS) {
    return false;
  }
  if (api.stream_synchronize(stream) != CUDA_SUCCESS) {
    return false;
  }
  // 条目空指针 → 转发（官方对空条目指针的行为由官方定义 —— 实测 rc=0 奇特性，
  // 不猜；SA-0115 探针 sb 系列实证）。
  for (const void* entry : *storage) {
    if (entry == nullptr) {
      return false;
    }
  }
  return true;
}

// ── 本地启动 ──────────────────────────────────────────────────────────────────

// 按 Kind 分核启动一次 GEMM。返回值语义与启动器一致：
// 0 = 成功；kGemmNoContext = 无上下文；其他 = CUresult 原样。
//
// ⚠ alpha/beta 解引用安全前提：准入已确认 pointer mode == HOST（V2 族）或
//   V1 传值场景（栈上变量地址）—— 调用方保证。
inline int LaunchTypedGemm(Kind kind, const TypedGemmDesc& g) {
  switch (kind) {
    case Kind::kFp32: {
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
      p.alpha = *static_cast<const float*>(g.alpha);
      p.beta = *static_cast<const float*>(g.beta);
      p.stream = g.stream;
      return opencuda::kernels::LaunchGemmFp32(p);
    }
    case Kind::kFp64: {
      opencuda::kernels::GemmFp64Problem p;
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
      p.alpha = *static_cast<const double*>(g.alpha);
      p.beta = *static_cast<const double*>(g.beta);
      p.stream = g.stream;
      return opencuda::kernels::LaunchGemmFp64(p);
    }
    case Kind::kCplx32: {
      opencuda::kernels::GemmCplx32Problem p;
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
      p.ldd = g.ldc;
      p.trans_a = g.trans_a;
      p.trans_b = g.trans_b;
      p.row_major_a = false;
      p.row_major_b = false;
      p.row_major_c = false;
      p.row_major_d = false;
      p.alpha = *static_cast<const cuComplex*>(g.alpha);
      p.beta = *static_cast<const cuComplex*>(g.beta);
      p.stream = g.stream;
      return opencuda::kernels::LaunchGemmCplx32(p);
    }
    case Kind::kZcplx64: {
      opencuda::kernels::GemmZcplx64Problem p;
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
      p.alpha = *static_cast<const cuDoubleComplex*>(g.alpha);
      p.beta = *static_cast<const cuDoubleComplex*>(g.beta);
      p.stream = g.stream;
      return opencuda::kernels::LaunchGemmZcplx64(p);
    }
    default:
      // ② / ③ 层的分支在对应层加入（本层只交付 ①）。未实现的 Kind → 报
      // 「未初始化」（调用方映射成 cublasStatus_t；绝不伪造成功）。
      return CUDA_ERROR_NOT_INITIALIZED;
  }
}

// 本地路径的收尾分派（循环启动器共用）：
//   rc == 0            → *done = true, SUCCESS
//   rc == kGemmNoContext → *done = false（一批都没启动 → 上层转发放行）
//   其他               → *done = true, 映射后的错误（绝不吞驱动错误）
// 成功/驱动错误都打点 RecordCall(forwarded=false)。
inline void FinishLocalLaunch(int rc, const char* symbol_name, bool* done,
                              cublasStatus_t* status) {
  if (rc == 0) {
    opencuda::forward::RecordCall("cublas", symbol_name, /*forwarded=*/false);
    *status = CUBLAS_STATUS_SUCCESS;
    *done = true;
    return;
  }
  if (rc == opencuda::kernels::kGemmNoContext) {
    NoteTypedGemmReject(kRLaunchNoContext);
    *done = false;
    return;
  }
  NoteTypedGemmReject(kRDriverLaunch);
  opencuda::forward::RecordCall("cublas", symbol_name, /*forwarded=*/false);
  *status = MapDriverErrorToCublasStatus(rc);
  *done = true;
}

// Strided 循环启动：第 i 批基址 = 基址 + i*stride*elem_size（字节）。
// 偏移在准入阶段已验过不溢出，这里逐批重算（与 SA-0021/0105 同款）。
inline int RunStridedBatches(Kind kind, const void* a_base, int64_t stride_a,
                             const void* b_base, int64_t stride_b, void* c_base,
                             int64_t stride_c, int64_t batch_count,
                             const TypedGemmDesc& proto, CUstream stream) {
  const size_t es = ElemSizeOfKind(kind);
  for (int64_t i = 0; i < batch_count; ++i) {
    int64_t off_a = 0;
    int64_t off_b = 0;
    int64_t off_c = 0;
    ComputeBatchOffsetBytes(i, stride_a, es, &off_a);
    ComputeBatchOffsetBytes(i, stride_b, es, &off_b);
    ComputeBatchOffsetBytes(i, stride_c, es, &off_c);
    TypedGemmDesc g = proto;
    g.a = static_cast<const char*>(a_base) + off_a;
    g.b = static_cast<const char*>(b_base) + off_b;
    g.c = static_cast<char*>(c_base) + off_c;
    g.stream = stream;
    const int rc = LaunchTypedGemm(kind, g);
    if (rc != 0) {
      return rc;
    }
  }
  return 0;
}

// Batched/Grouped 循环启动：条目指针由调用方给定（已读回主机）。
// proto 提供维度/ld/转置（Grouped 每组不同 → 调用方逐组改 proto 再调）。
inline int RunEntryBatches(Kind kind, const void* const* a_entries,
                           const void* const* b_entries, void* const* c_entries,
                           int64_t count, const TypedGemmDesc& proto, CUstream stream) {
  for (int64_t i = 0; i < count; ++i) {
    TypedGemmDesc g = proto;
    g.a = a_entries[i];
    g.b = b_entries[i];
    g.c = c_entries[i];
    g.stream = stream;
    const int rc = LaunchTypedGemm(kind, g);
    if (rc != 0) {
      return rc;
    }
  }
  return 0;
}

// ── V2/_64/Batched/Strided/Grouped/Ex 的共用准入链（scalar-agnostic）───────────
//
// 顺序 = stats 头枚举顺序（①–⑦ + stream），首个拒绝即计数。alpha/beta/A/B/C
// 只做**空检查**（不解引用 —— 解引用在 LaunchTypedGemm 内按 Kind 做，且本函数
// 已确认 pointer mode == HOST）。批量族传「设备指针数组基址」当 A/B/C（const
// void* 承载）—— 空检查语义一致。
//
// 返回 true → 准入通过（*stream 已解析）；false → 调用方转发放行。
inline bool AdmitTypedGemmCore(cublasHandle_t handle, cublasOperation_t transa,
                               cublasOperation_t transb, int64_t m, int64_t n,
                               int64_t k, const void* alpha, const void* A,
                               int64_t lda, const void* B, int64_t ldb,
                               const void* beta, const void* C, int64_t ldc,
                               CUstream* stream) {
  // ① handle 非空（官方对 NULL handle 回 NOT_INITIALIZED 且不崩 → 交给官方）。
  if (handle == nullptr) {
    NoteTypedGemmReject(kRNullHandle);
    return false;
  }
  // ② 指针非空（官方自己面对那些输入 —— 实测 NULL 矩阵回 INVALID_VALUE 不崩）。
  if (alpha == nullptr || beta == nullptr || A == nullptr || B == nullptr ||
      C == nullptr) {
    NoteTypedGemmReject(kRNullPointer);
    return false;
  }
  // ③ 转置：只支持 N 与 T（CUBLAS_OP_C / CUBLAS_OP_CONJG 官方语义不同）。
  if (!CheckTrans(transa, transb)) {
    return false;
  }
  // ④ 维度必须为正（零维度语义由官方定义 —— 实测 rc=0 no-op → 转发）。
  if (!CheckShapeMnk(m, n, k)) {
    return false;
  }
  // ⑤ pointer mode 必须 HOST（否则 alpha/beta 指向设备内存，不能解引用）。
  if (!CheckPointerModeHost(handle)) {
    return false;
  }
  // ⑥ leading dimension 是否够用（列主序）。
  if (!CheckLeadingDim(transa, transb, m, k, n, lda, ldb, ldc)) {
    return false;
  }
  // ⑦ 尺寸上限（内核参数是 int32；_64 变体的范围检查就在这一步）。
  if (!CheckDimRange(m, n, k, lda, ldb, ldc)) {
    return false;
  }
  // ⑧ stream（公开 getter；读不到 → 无法定序 → 转发，与 SA-0105 同款不计原因）。
  if (!ResolveStream(handle, stream)) {
    return false;
  }
  return true;
}

// ── Grouped 族的共用实现（DimT = int/int64_t；Scalar = float/double/cuComplex/
//    cuDoubleComplex —— 四族共用）。S 族的 RunSgemmGroupedImpl（fp32.cc 内）是
//    本模板的 S 特化；D/C/Z 族直接用本模板。逻辑与 SA-0105 的
//    RunGroupedBatchedExImpl 逐条一致（检查顺序 / 设备数组读回 / 逐组逐条目启动）。
//
// family 参数 → NoteTypedGemmLocal 的分族计数（kTypedGemmFamD/C/Z/C3m/Z3m）。
template <typename DimT, typename Scalar>
inline void RunTypedGemmGroupedImpl(
    Kind kind, int family, cublasHandle_t handle,
    const cublasOperation_t* transa_array, const cublasOperation_t* transb_array,
    const DimT* m_array, const DimT* n_array, const DimT* k_array,
    const Scalar* alpha_array, const void* Aarray, const DimT* lda_array,
    const void* Barray, const DimT* ldb_array, const Scalar* beta_array,
    const void* Carray, const DimT* ldc_array, int64_t group_count,
    const DimT* group_size, const char* symbol_name, bool* done,
    cublasStatus_t* status) {
  *done = false;
  // ① handle。
  if (handle == nullptr) {
    NoteTypedGemmReject(kRNullHandle);
    return;
  }
  // ② 全部主机数组与指针数组非空（官方对 NULL 数组的行为由官方定义 → 转发）。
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
  //    alpha/beta 数组本身恒主机，但指针模式仍查 —— 与已验收先例一致）。
  if (!CheckPointerModeHost(handle)) {
    return;
  }
  CUstream stream = nullptr;
  if (!ResolveStream(handle, &stream)) {
    return;
  }
  // 逐组检查 + problem_count 累加（DimT 可能是 int → 全部先转 int64 再比较）。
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
    if (gs > kMaxDimension || problem_count > kMaxDimension - gs) {
      NoteTypedGemmReject(kRGroupShape);
      return;
    }
    problem_count += gs;
  }
  // 设备指针数组读回（A/B/C 各 problem_count 条目；读不回 → device_array + 转发）。
  std::vector<void*> a_entries;
  std::vector<void*> b_entries;
  std::vector<void*> c_entries;
  if (!ReadDevicePtrArray(Aarray, problem_count, &a_entries, stream) ||
      !ReadDevicePtrArray(Barray, problem_count, &b_entries, stream) ||
      !ReadDevicePtrArray(Carray, problem_count, &c_entries, stream)) {
    NoteTypedGemmReject(kRDeviceArray);
    return;
  }
  NoteTypedGemmLocal(family);
  // 逐组逐条目启动（组内共享维度/ld/转置/alpha/beta；条目指针累计偏移）。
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
    const int rc = RunEntryBatches(kind, a_entries.data() + idx,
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

}  // namespace typedgemm
}  // namespace cublas
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUBLAS_CUBLAS_TYPED_GEMM_COMMON_H_