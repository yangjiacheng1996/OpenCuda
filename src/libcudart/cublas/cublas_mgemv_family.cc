// OpenCuda · cuBLAS · **混合精度 GEMV 族**（{HSH,HSS,TSS,TST}gemv × {Batched,
// Batched_64, StridedBatched, StridedBatched_64} —— 16 个强定义）
//
// 任务：T-cublas-mixed-gemv-family · SA-0119（类 (iii) 爬坡第十 batch · 混合精度族 opening）
//
// ── 本文件负责的符号（full_surface W 行实核 16 个；observed=0）──────────────────
//
//   命名 = 三字母 (A, x, y) 类型：H=fp16 / S=fp32 / T=bf16；alpha/beta 恒 fp32：
//     HSH = half/half/half   HSS = half/half/float
//     TSS = bf16/bf16/float  TST = bf16/bf16/bf16
//   变体：Batched（设备指针数组）/ Batched_64（int64 维度）/ StridedBatched（基址+
//   stride 元素数）/ StridedBatched_64。**仅 C++ 可用**（cublas_api.h 的
//   `#if defined(__cplusplus)` 块；__half/__nv_bfloat16 形参）。
//
// ── 语义与实现方式（全部探针钉死，2026-12-10，~/sa0119/probe/，129 case）──────────
//
//   y := alpha·op(A)·x + beta·y（列主序；A 是 m×n，lda ≥ m **两种 trans 都一样**）：
//     trans N → y[i] = alpha·Σ_p A[i + p*lda]·x[p] + beta·y[i]，i∈[0,m)（y 长 m，x 长 n）
//     trans T → y[j] = alpha·Σ_p A[j*lda + p]·x[p] + beta·y[j]，j∈[0,n)（y 长 n，x 长 m）
//     trans C（=2）→ 官方 rc=0（实数按 T）；trans 非法（=7）→ 官方 **rc=7**（混合 gemv
//       **校验** trans，与 SA-0118 gemv「不校验按 T」不同！）→ 本地只做 N/T，余转发。
//
//   **本地路径 = 新内核 gemv_mixed_kernel.cu**（fp32 累加 + gemv 状态机）。复用复核
//   （任务书 §二「你判」）：gemm_half_kernel.cu 的 gemv_row/col 入口 C/D **必须同类型
//   T**（half/bf16）—— 服务 HSH/TST 可行，但 **HSS/TSS 的 y 是 fp32，gemm_half 表达
//   不了**（LaunchGemmHalf/Bf16 的 C/D 元素类型钉死为 T）→ HSS/TSS 强制新内核 →
//   四模式统一用一个新内核（GemvMixedKind：A/x ∈ {fp16,bf16} × y ∈ {fp16,bf16,fp32}
//   解耦；单一准入/发射路径、状态机自持、单一测试面）。
//
//   **累加 = fp32**（探针三参考对照：官方输出最接近 double/fp32 累加参考、远离
//   half-acc 模拟 —— HSH relerr(got,refD)=2.4e-4=half 输出量化地板 / HSS=6.7e-8 /
//   TSS=5e-8 / TST=1.5e-3=bf16 输出量化地板）。
//   **alpha/beta 短状态机 = gemv 约定**（探针 sm_* 全矩阵 4 模式 × strided + batched
//   交叉验证钉死，**与 SA-0118 gemv 相同、与 hpmv 不同**）：alpha==0 → 不读 A/x；
//   beta==0 → 不读 y；alpha==0∧beta==0 → y:=0（无 NaN 传播）。新内核同约定。
//
//   **容差口径**（matvec = BLAS-2 惯例，沿 SA-0118 gemv）：官方 4 模式跨进程逐位
//   稳定（det 探针 5/5，无 SA-0118 C 族抖动）→ 本地固定序与官方**容差**对照。
//   裕量分档（探针 tol_* 实测）：fp32 输出（HSS/TSS）rtol=1e-5（裕量 ≤1e-7）；
//   half 输出（HSH）rtol=1e-2、bf16 输出（TST）rtol=4e-2 —— 后两者地板是**输出类型
//   量化**（half ulp ~5e-4 / bf16 ulp ~4e-3），非累加噪声（任务书「fp32 累加
//   rtol=1e-5」未覆盖输出量化 → 分档放宽，报 PM 裁决）。
//
//   **batched/strided**：Batched = 设备指针数组（Aarray/xarray/yarray 各 batchCount
//   条目）→ typedgemm::ReadDevicePtrArray 读回（DtoH + 流同步 + 捕获守卫 + 空条目
//   拒绝 —— 官方对空条目 rc=0 但毒化后续 create，bat_null_entry 探针实证）→ 逐批发射；
//   Strided = 基址 + stride（**元素数**；A/x 2 字节、y 2|4 字节 —— 逐操作数 elem
//   size；stride=0 → 共享矩阵，健康）→ 偏移逐批发射（int64 溢出检查）。
//
// ── 准入（拒绝即计数 + 转发；原因枚举见 cublas_mgemv_stats.h）───────────────────
//
//   ① handle 非空（官方 NULL handle **段错误** —— deg_null_handle exit=139，混合
//     精度 gemv 不做空检查，与 SA-0118 gemv 的 rc=1 不同！→ 转发「交给官方」，
//     不进共享套件）
//   ② alpha/beta/A(x)/x(y)/y 数组（或 strided 三指针）非空（官方 NULL A → rc=7）
//   ③ trans ∈ {N, T}（C/非法枚举 → 转发；官方 C→rc=0 / 7→rc=7）
//   ④ m > 0 且 n > 0（官方 m=0/n=0 → rc=0 no-op）
//   ⑤ incx == 1 且 incy == 1（本地内核不表达步长；官方支持任意步长 rc=0 → 转发，
//     沿 SA-0118 先例不钉官方 inc quirk）
//   ⑥ lda ≥ m（官方 rc=7）
//   ⑦ m/n/lda ≤ INT32_MAX 且 A 跨度 (n-1)*lda+m ≤ INT32_MAX（内核参数 int32；
//     _64 变体超位 → 转发）
//   ⑧ batchCount > 0 且 ≤ INT32_MAX（官方 0 → rc=0 no-op；负 + NULL → rc=7；
//     负 + 有效数组 → rc=13 反常 —— SA-0118 坑#6 复核成立）
//   ⑨ stride ≥ 0 且偏移不溢出（Strided；负 stride 官方越界读 UB → 转发）
//   ⑩ 指针模式 == HOST（DEVICE → 转发，d3 政策；官方 DEVICE 工作正确 rc=0）
//   ⑪ stream 可解析（公开 getter）
//   ⑫ 设备数组读回成功（Batched；无上下文/捕获中/DtoH 失败/空条目 → 转发 ——
//     此时**一个内核都还没启动**，整体转发安全）
//   无当前上下文（启动器 kGemmNoContext）→ 转发放行、**不计原因**（沿 SA-0117/0118
//   先例）；**批量循环中途失败 → 绝不转发**（已部分入队）。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（full_surface 实核）：16 个符号全部由 libcublas.so.13 导出；libcublasLt
// 不导出 → 库标识 = "cublas"。钩子 opencuda_cublas_mgemv_* 只出现在本产物
// （carriers hook_patterns ["opencuda_cublas_*"] 覆盖）。
//
// ── 签名陷阱与注释风格（SA-0097/0105/0111~0118 同款纪律）──────────────────────────
//
//   * 兜底转发一律**显式 typedef**（16 个 Fn 手写，逐字对齐 cublas_api.h）；
//   * gen_forwarders.py 按「行首完整定义形态」扫强定义 → 强定义**写在一行里**，
//     且本文件只用 // 行注释、注释里不写任何符号的完整定义形态；
//   * BLAS 向量永远设备缓冲（SA-0117 坑#4）；本文件只传指针（内核在设备算）。

#include <cublas_api.h>
#include <cuda.h>  // CUresult / CUstream / CUdeviceptr（不调用任何驱动的头文件函数）

#include <cstdint>
#include <vector>

#include "forward/forward_dispatch.h"
#include "kernels/gemv_mixed_launcher.h"
#include "kernels/gemm_launcher.h"  // kGemmNoContext
#include "libcudart/cublas/cublas_mgemv_stats.h"
#include "libcudart/cublas/cublas_typed_gemm_common.h"

namespace {

using opencuda::cublas::NoteMgemvLocal;
using opencuda::cublas::NoteMgemvReject;
using opencuda::cublas::typedgemm::ComputeBatchOffsetBytes;
using opencuda::cublas::typedgemm::ReadDevicePtrArray;
using opencuda::cublas::typedgemm::ResolveStream;
using opencuda::kernels::GemvMixedKind;
using opencuda::kernels::GemvMixedProblem;
using opencuda::kernels::LaunchGemvMixed;

// 拒绝原因短名（枚举在 cublas_mgemv_stats.h；顺序 = 检查顺序）。
constexpr int kRNullHandle = opencuda::cublas::kMgemvRejectNullHandle;
constexpr int kRNullPointer = opencuda::cublas::kMgemvRejectNullPointer;
constexpr int kRTransUnsupported = opencuda::cublas::kMgemvRejectTransUnsupported;
constexpr int kRShapeNonPositive = opencuda::cublas::kMgemvRejectShapeNonPositive;
constexpr int kRIncNotOne = opencuda::cublas::kMgemvRejectIncNotOne;
constexpr int kRLeadingDim = opencuda::cublas::kMgemvRejectLeadingDim;
constexpr int kRDimTooLarge = opencuda::cublas::kMgemvRejectDimTooLarge;
constexpr int kRBatchCount = opencuda::cublas::kMgemvRejectBatchCount;
constexpr int kRStride = opencuda::cublas::kMgemvRejectStride;
constexpr int kRDeviceMode = opencuda::cublas::kMgemvRejectDeviceMode;
constexpr int kRStream = opencuda::cublas::kMgemvRejectStream;
constexpr int kRDeviceArray = opencuda::cublas::kMgemvRejectDeviceArray;
constexpr int kRDriverLaunch = opencuda::cublas::kMgemvRejectDriverLaunch;

using opencuda::cublas::typedgemm::MapDriverErrorToCublasStatus;

// ── 16 个官方签名的显式 typedef（逐字对齐 cublas_api.h）──────────────────────────
// Batched（int 维度；Aarray/xarray/yarray = 设备指针数组）。
using HSHgemvBatchedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, const float*, const __half* const*, int, const __half* const*, int, const float*, __half* const*, int, int);
using HSSgemvBatchedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, const float*, const __half* const*, int, const __half* const*, int, const float*, float* const*, int, int);
using TSSgemvBatchedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, const float*, const __nv_bfloat16* const*, int, const __nv_bfloat16* const*, int, const float*, float* const*, int, int);
using TSTgemvBatchedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, const float*, const __nv_bfloat16* const*, int, const __nv_bfloat16* const*, int, const float*, __nv_bfloat16* const*, int, int);
// Batched_64（int64 维度）。
using HSHgemvBatched64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int64_t, int64_t, const float*, const __half* const*, int64_t, const __half* const*, int64_t, const float*, __half* const*, int64_t, int64_t);
using HSSgemvBatched64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int64_t, int64_t, const float*, const __half* const*, int64_t, const __half* const*, int64_t, const float*, float* const*, int64_t, int64_t);
using TSSgemvBatched64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int64_t, int64_t, const float*, const __nv_bfloat16* const*, int64_t, const __nv_bfloat16* const*, int64_t, const float*, float* const*, int64_t, int64_t);
using TSTgemvBatched64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int64_t, int64_t, const float*, const __nv_bfloat16* const*, int64_t, const __nv_bfloat16* const*, int64_t, const float*, __nv_bfloat16* const*, int64_t, int64_t);
// StridedBatched（int 维度；stride = long long 元素数）。
using HSHgemvStridedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, const float*, const __half*, int, long long, const __half*, int, long long, const float*, __half*, int, long long, int);
using HSSgemvStridedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, const float*, const __half*, int, long long, const __half*, int, long long, const float*, float*, int, long long, int);
using TSSgemvStridedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, const float*, const __nv_bfloat16*, int, long long, const __nv_bfloat16*, int, long long, const float*, float*, int, long long, int);
using TSTgemvStridedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, const float*, const __nv_bfloat16*, int, long long, const __nv_bfloat16*, int, long long, const float*, __nv_bfloat16*, int, long long, int);
// StridedBatched_64（int64 维度 + int64 batchCount；stride 仍 long long）。
using HSHgemvStrided64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int64_t, int64_t, const float*, const __half*, int64_t, long long, const __half*, int64_t, long long, const float*, __half*, int64_t, long long, int64_t);
using HSSgemvStrided64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int64_t, int64_t, const float*, const __half*, int64_t, long long, const __half*, int64_t, long long, const float*, float*, int64_t, long long, int64_t);
using TSSgemvStrided64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int64_t, int64_t, const float*, const __nv_bfloat16*, int64_t, long long, const __nv_bfloat16*, int64_t, long long, const float*, float*, int64_t, long long, int64_t);
using TSTgemvStrided64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int64_t, int64_t, const float*, const __nv_bfloat16*, int64_t, long long, const __nv_bfloat16*, int64_t, long long, const float*, __nv_bfloat16*, int64_t, long long, int64_t);

// ── trans 归一化 ──────────────────────────────────────────────────────────────
// 0 = N，1 = T；其他（C / 非法枚举）→ -1（转发 —— 见文件头）。
inline int NormalizeTrans(cublasOperation_t trans) {
  if (trans == CUBLAS_OP_N) return 0;
  if (trans == CUBLAS_OP_T) return 1;
  return -1;
}

// ── 共用准入元素 ──────────────────────────────────────────────────────────────

// 指针模式必须 HOST（DEVICE → 转发，d3 政策）。getter 缺失 → stream 计数
// （沿 SA-0117/0118：环境/句柄基础设施问题归 stream）。
inline bool CheckMgemvPointerModeHost(cublasHandle_t handle) {
  using GetPointerModeFn = decltype(&::cublasGetPointerMode_v2);
  GetPointerModeFn get_pointer_mode =
      opencuda::forward::ResolveAs<GetPointerModeFn>("cublasGetPointerMode_v2", "cublas");
  if (get_pointer_mode == nullptr) {
    NoteMgemvReject(kRStream);
    return false;
  }
  cublasPointerMode_t pointer_mode = CUBLAS_POINTER_MODE_DEVICE;
  if (get_pointer_mode(handle, &pointer_mode) != CUBLAS_STATUS_SUCCESS) {
    NoteMgemvReject(kRStream);
    return false;
  }
  if (pointer_mode != CUBLAS_POINTER_MODE_HOST) {
    NoteMgemvReject(kRDeviceMode);
    return false;
  }
  return true;
}

// 维度上限：m/n/lda ≤ INT32_MAX 且 A 跨度 (n-1)*lda + m ≤ INT32_MAX（内核参数
// int32；跨度检查让「每参数都合法但乘积超 int32」的组合也转发 —— 内核 int 索引
// UB 防线）。n/lda ≤ 2^31 → 乘积 ≤ 2^62，int64 无溢出。
constexpr int64_t kMaxDimension = 2147483647LL;
inline bool CheckMgemvDims(int64_t m, int64_t n, int64_t lda) {
  if (m > kMaxDimension || n > kMaxDimension || lda > kMaxDimension) {
    NoteMgemvReject(kRDimTooLarge);
    return false;
  }
  const int64_t span = (n - 1) * lda + m;
  if (span > kMaxDimension) {
    NoteMgemvReject(kRDimTooLarge);
    return false;
  }
  return true;
}

// y 元素大小（字节）：fp32 输出（HSS/TSS）= 4；half/bf16 输出（HSH/TST）= 2。
inline size_t MgemvYElemSize(GemvMixedKind kind) {
  switch (kind) {
    case GemvMixedKind::kF16F32:
    case GemvMixedKind::kBf16F32:
      return 4;
    default:
      return 2;  // kF16F16 / kBf16Bf16
  }
}
constexpr size_t kMgemvAElemSize = 2;  // A/x 恒 half/bf16 = 2 字节。

// 组装单批的 GemvMixedProblem（维度/转置/标量/流/lda；a/x/y 由调用方按批填）。
inline GemvMixedProblem MakeMgemvProto(int trans, int64_t m, int64_t n, int64_t lda,
                                       const float* alpha, const float* beta, CUstream stream) {
  GemvMixedProblem p;
  p.len = (trans == 1) ? static_cast<int>(n) : static_cast<int>(m);
  p.k = (trans == 1) ? static_cast<int>(m) : static_cast<int>(n);
  p.lda = static_cast<int>(lda);
  p.trans = (trans == 1);
  p.alpha = *alpha;  // HOST 模式（准入保证）→ 解引用安全。
  p.beta = *beta;
  p.stream = stream;
  return p;
}

// ── Batched 本地核心（设备指针数组读回 + 逐批发射）────────────────────────────
bool TryLocalMgemvBatched(cublasHandle_t handle, int trans, int64_t m, int64_t n,
                          const float* alpha, const void* Aarray, int64_t lda, const void* xarray,
                          int64_t incx, const float* beta, const void* yarray, int64_t incy,
                          int64_t batch_count, GemvMixedKind kind, int family, const char* symbol,
                          cublasStatus_t* status) {
  // ① handle 非空（官方 NULL handle 段错误 → 交给官方）。
  if (handle == nullptr) {
    NoteMgemvReject(kRNullHandle);
    return false;
  }
  // ② 指针非空（数组基址当 A/x/y 做非空检查；官方 NULL → rc=7）。
  if (alpha == nullptr || beta == nullptr || Aarray == nullptr || xarray == nullptr ||
      yarray == nullptr) {
    NoteMgemvReject(kRNullPointer);
    return false;
  }
  // ③ trans ∈ {N, T}。
  if (trans < 0) {
    NoteMgemvReject(kRTransUnsupported);
    return false;
  }
  // ④ 维度为正（m=0/n=0 官方 rc=0 no-op → 转发）。
  if (m <= 0 || n <= 0) {
    NoteMgemvReject(kRShapeNonPositive);
    return false;
  }
  // ⑤ incx/incy == 1（本地内核不表达步长 → 转发）。
  if (incx != 1 || incy != 1) {
    NoteMgemvReject(kRIncNotOne);
    return false;
  }
  // ⑥ lda ≥ m（两种 trans 都一样）。
  if (lda < m) {
    NoteMgemvReject(kRLeadingDim);
    return false;
  }
  // ⑦ 维度上限 + A 跨度。
  if (!CheckMgemvDims(m, n, lda)) {
    return false;
  }
  // ⑧ batchCount（0 → 官方 rc=0 no-op；负 → rc=7 或 13 —— 都转发）。
  if (batch_count <= 0 || batch_count > kMaxDimension) {
    NoteMgemvReject(kRBatchCount);
    return false;
  }
  // ⑩⑪ 指针模式 + stream。
  if (!CheckMgemvPointerModeHost(handle)) {
    return false;
  }
  CUstream stream = nullptr;
  if (!ResolveStream(handle, &stream)) {
    NoteMgemvReject(kRStream);
    return false;
  }
  // ⑫ 设备指针数组读回（DtoH + 流同步 + 捕获守卫 + 空条目拒绝 —— 官方对空条目
  //    rc=0 但毒化后续 create → 读回阶段拒绝，启动前转发安全）。
  std::vector<void*> a_entries;
  std::vector<void*> x_entries;
  std::vector<void*> y_entries;
  if (!ReadDevicePtrArray(Aarray, batch_count, &a_entries, stream) ||
      !ReadDevicePtrArray(xarray, batch_count, &x_entries, stream) ||
      !ReadDevicePtrArray(yarray, batch_count, &y_entries, stream)) {
    NoteMgemvReject(kRDeviceArray);
    return false;
  }

  // ── 逐批发射（proto 维度/标量；每批换 a/x/y 指针）─────────────────────────────
  GemvMixedProblem proto = MakeMgemvProto(trans, m, n, lda, alpha, beta, stream);
  NoteMgemvLocal(family);
  for (int64_t i = 0; i < batch_count; ++i) {
    GemvMixedProblem p = proto;
    p.a = a_entries[static_cast<size_t>(i)];
    p.x = x_entries[static_cast<size_t>(i)];
    p.y = y_entries[static_cast<size_t>(i)];
    const int lrc = LaunchGemvMixed(kind, p);
    if (lrc != 0) {
      // 中途失败：可能已部分入队 → **绝不转发**。读回已证上下文存在，循环中途的
      // NoContext 只可能是环境异常 → 按驱动失败处理（不伪造成功）。
      NoteMgemvReject(kRDriverLaunch);
      opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
      *status = (lrc == opencuda::kernels::kGemmNoContext)
                    ? CUBLAS_STATUS_NOT_INITIALIZED
                    : MapDriverErrorToCublasStatus(lrc);
      return true;
    }
  }
  opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
  *status = CUBLAS_STATUS_SUCCESS;
  return true;
}

// ── Strided 本地核心（基址 + stride 偏移逐批发射）─────────────────────────────
bool TryLocalMgemvStrided(cublasHandle_t handle, int trans, int64_t m, int64_t n,
                          const float* alpha, const void* A, int64_t lda, int64_t stride_a,
                          const void* x, int64_t incx, int64_t stride_x, const float* beta,
                          void* y, int64_t incy, int64_t stride_y, int64_t batch_count,
                          GemvMixedKind kind, int family, const char* symbol,
                          cublasStatus_t* status) {
  // ①–⑦ 同 Batched。
  if (handle == nullptr) {
    NoteMgemvReject(kRNullHandle);
    return false;
  }
  if (alpha == nullptr || beta == nullptr || A == nullptr || x == nullptr || y == nullptr) {
    NoteMgemvReject(kRNullPointer);
    return false;
  }
  if (trans < 0) {
    NoteMgemvReject(kRTransUnsupported);
    return false;
  }
  if (m <= 0 || n <= 0) {
    NoteMgemvReject(kRShapeNonPositive);
    return false;
  }
  if (incx != 1 || incy != 1) {
    NoteMgemvReject(kRIncNotOne);
    return false;
  }
  if (lda < m) {
    NoteMgemvReject(kRLeadingDim);
    return false;
  }
  if (!CheckMgemvDims(m, n, lda)) {
    return false;
  }
  // ⑧ batchCount。
  if (batch_count <= 0 || batch_count > kMaxDimension) {
    NoteMgemvReject(kRBatchCount);
    return false;
  }
  // ⑨ stride：≥ 0（负 → 官方越界读 UB → 转发）+ 最后一批偏移不溢出（偏移随批次
  //    单调增 → 只查最后一批；**逐操作数 elem size**：A/x = 2，y = 2|4）。
  const size_t ye = MgemvYElemSize(kind);
  {
    const int64_t last = batch_count - 1;
    int64_t bytes = 0;
    if (stride_a < 0 || stride_x < 0 || stride_y < 0 ||
        !ComputeBatchOffsetBytes(last, stride_a, kMgemvAElemSize, &bytes) ||
        !ComputeBatchOffsetBytes(last, stride_x, kMgemvAElemSize, &bytes) ||
        !ComputeBatchOffsetBytes(last, stride_y, ye, &bytes)) {
      NoteMgemvReject(kRStride);
      return false;
    }
  }
  // ⑩⑪ 指针模式 + stream。
  if (!CheckMgemvPointerModeHost(handle)) {
    return false;
  }
  CUstream stream = nullptr;
  if (!ResolveStream(handle, &stream)) {
    NoteMgemvReject(kRStream);
    return false;
  }

  // ── 逐批发射（第 i 批基址 = 基址 + i*stride*elem_size 字节）──────────────────
  GemvMixedProblem proto = MakeMgemvProto(trans, m, n, lda, alpha, beta, stream);
  NoteMgemvLocal(family);
  for (int64_t i = 0; i < batch_count; ++i) {
    int64_t off_a = 0;
    int64_t off_x = 0;
    int64_t off_y = 0;
    ComputeBatchOffsetBytes(i, stride_a, kMgemvAElemSize, &off_a);
    ComputeBatchOffsetBytes(i, stride_x, kMgemvAElemSize, &off_x);
    ComputeBatchOffsetBytes(i, stride_y, ye, &off_y);
    GemvMixedProblem p = proto;
    p.a = static_cast<const char*>(A) + off_a;
    p.x = static_cast<const char*>(x) + off_x;
    p.y = static_cast<char*>(y) + off_y;
    const int lrc = LaunchGemvMixed(kind, p);
    if (lrc != 0) {
      // 中途失败 → 绝不转发（同 Batched）。
      NoteMgemvReject(kRDriverLaunch);
      opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
      *status = (lrc == opencuda::kernels::kGemmNoContext)
                    ? CUBLAS_STATUS_NOT_INITIALIZED
                    : MapDriverErrorToCublasStatus(lrc);
      return true;
    }
  }
  opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
  *status = CUBLAS_STATUS_SUCCESS;
  return true;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// Batched（4 个；设备指针数组 → 读回 + 逐批发射）。强定义写在一行
// （gen_forwarders 自动剔除弱桩）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasHSHgemvBatched(cublasHandle_t handle, cublasOperation_t trans, int m, int n, const float* alpha, const __half* const Aarray[], int lda, const __half* const xarray[], int incx, const float* beta, __half* const yarray[], int incy, int batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalMgemvBatched(handle, NormalizeTrans(trans), m, n, alpha,
                           reinterpret_cast<const void*>(Aarray), lda,
                           reinterpret_cast<const void*>(xarray), incx, beta,
                           reinterpret_cast<const void*>(yarray), incy, batchCount,
                           GemvMixedKind::kF16F16, opencuda::cublas::kMgemvFamHSH,
                           "cublasHSHgemvBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<HSHgemvBatchedFn>("cublas", "cublasHSHgemvBatched", handle, trans, m, n, alpha, Aarray, lda, xarray, incx, beta, yarray, incy, batchCount);
}

extern "C" cublasStatus_t cublasHSSgemvBatched(cublasHandle_t handle, cublasOperation_t trans, int m, int n, const float* alpha, const __half* const Aarray[], int lda, const __half* const xarray[], int incx, const float* beta, float* const yarray[], int incy, int batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalMgemvBatched(handle, NormalizeTrans(trans), m, n, alpha,
                           reinterpret_cast<const void*>(Aarray), lda,
                           reinterpret_cast<const void*>(xarray), incx, beta,
                           reinterpret_cast<const void*>(yarray), incy, batchCount,
                           GemvMixedKind::kF16F32, opencuda::cublas::kMgemvFamHSS,
                           "cublasHSSgemvBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<HSSgemvBatchedFn>("cublas", "cublasHSSgemvBatched", handle, trans, m, n, alpha, Aarray, lda, xarray, incx, beta, yarray, incy, batchCount);
}

extern "C" cublasStatus_t cublasTSSgemvBatched(cublasHandle_t handle, cublasOperation_t trans, int m, int n, const float* alpha, const __nv_bfloat16* const Aarray[], int lda, const __nv_bfloat16* const xarray[], int incx, const float* beta, float* const yarray[], int incy, int batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalMgemvBatched(handle, NormalizeTrans(trans), m, n, alpha,
                           reinterpret_cast<const void*>(Aarray), lda,
                           reinterpret_cast<const void*>(xarray), incx, beta,
                           reinterpret_cast<const void*>(yarray), incy, batchCount,
                           GemvMixedKind::kBf16F32, opencuda::cublas::kMgemvFamTSS,
                           "cublasTSSgemvBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<TSSgemvBatchedFn>("cublas", "cublasTSSgemvBatched", handle, trans, m, n, alpha, Aarray, lda, xarray, incx, beta, yarray, incy, batchCount);
}

extern "C" cublasStatus_t cublasTSTgemvBatched(cublasHandle_t handle, cublasOperation_t trans, int m, int n, const float* alpha, const __nv_bfloat16* const Aarray[], int lda, const __nv_bfloat16* const xarray[], int incx, const float* beta, __nv_bfloat16* const yarray[], int incy, int batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalMgemvBatched(handle, NormalizeTrans(trans), m, n, alpha,
                           reinterpret_cast<const void*>(Aarray), lda,
                           reinterpret_cast<const void*>(xarray), incx, beta,
                           reinterpret_cast<const void*>(yarray), incy, batchCount,
                           GemvMixedKind::kBf16Bf16, opencuda::cublas::kMgemvFamTST,
                           "cublasTSTgemvBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<TSTgemvBatchedFn>("cublas", "cublasTSTgemvBatched", handle, trans, m, n, alpha, Aarray, lda, xarray, incx, beta, yarray, incy, batchCount);
}

// ════════════════════════════════════════════════════════════════════════════
// Batched_64（4 个；int64 维度 → ⑦ 范围检查）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasHSHgemvBatched_64(cublasHandle_t handle, cublasOperation_t trans, int64_t m, int64_t n, const float* alpha, const __half* const Aarray[], int64_t lda, const __half* const xarray[], int64_t incx, const float* beta, __half* const yarray[], int64_t incy, int64_t batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalMgemvBatched(handle, NormalizeTrans(trans), m, n, alpha,
                           reinterpret_cast<const void*>(Aarray), lda,
                           reinterpret_cast<const void*>(xarray), incx, beta,
                           reinterpret_cast<const void*>(yarray), incy, batchCount,
                           GemvMixedKind::kF16F16, opencuda::cublas::kMgemvFamHSH,
                           "cublasHSHgemvBatched_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<HSHgemvBatched64Fn>("cublas", "cublasHSHgemvBatched_64", handle, trans, m, n, alpha, Aarray, lda, xarray, incx, beta, yarray, incy, batchCount);
}

extern "C" cublasStatus_t cublasHSSgemvBatched_64(cublasHandle_t handle, cublasOperation_t trans, int64_t m, int64_t n, const float* alpha, const __half* const Aarray[], int64_t lda, const __half* const xarray[], int64_t incx, const float* beta, float* const yarray[], int64_t incy, int64_t batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalMgemvBatched(handle, NormalizeTrans(trans), m, n, alpha,
                           reinterpret_cast<const void*>(Aarray), lda,
                           reinterpret_cast<const void*>(xarray), incx, beta,
                           reinterpret_cast<const void*>(yarray), incy, batchCount,
                           GemvMixedKind::kF16F32, opencuda::cublas::kMgemvFamHSS,
                           "cublasHSSgemvBatched_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<HSSgemvBatched64Fn>("cublas", "cublasHSSgemvBatched_64", handle, trans, m, n, alpha, Aarray, lda, xarray, incx, beta, yarray, incy, batchCount);
}

extern "C" cublasStatus_t cublasTSSgemvBatched_64(cublasHandle_t handle, cublasOperation_t trans, int64_t m, int64_t n, const float* alpha, const __nv_bfloat16* const Aarray[], int64_t lda, const __nv_bfloat16* const xarray[], int64_t incx, const float* beta, float* const yarray[], int64_t incy, int64_t batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalMgemvBatched(handle, NormalizeTrans(trans), m, n, alpha,
                           reinterpret_cast<const void*>(Aarray), lda,
                           reinterpret_cast<const void*>(xarray), incx, beta,
                           reinterpret_cast<const void*>(yarray), incy, batchCount,
                           GemvMixedKind::kBf16F32, opencuda::cublas::kMgemvFamTSS,
                           "cublasTSSgemvBatched_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<TSSgemvBatched64Fn>("cublas", "cublasTSSgemvBatched_64", handle, trans, m, n, alpha, Aarray, lda, xarray, incx, beta, yarray, incy, batchCount);
}

extern "C" cublasStatus_t cublasTSTgemvBatched_64(cublasHandle_t handle, cublasOperation_t trans, int64_t m, int64_t n, const float* alpha, const __nv_bfloat16* const Aarray[], int64_t lda, const __nv_bfloat16* const xarray[], int64_t incx, const float* beta, __nv_bfloat16* const yarray[], int64_t incy, int64_t batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalMgemvBatched(handle, NormalizeTrans(trans), m, n, alpha,
                           reinterpret_cast<const void*>(Aarray), lda,
                           reinterpret_cast<const void*>(xarray), incx, beta,
                           reinterpret_cast<const void*>(yarray), incy, batchCount,
                           GemvMixedKind::kBf16Bf16, opencuda::cublas::kMgemvFamTST,
                           "cublasTSTgemvBatched_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<TSTgemvBatched64Fn>("cublas", "cublasTSTgemvBatched_64", handle, trans, m, n, alpha, Aarray, lda, xarray, incx, beta, yarray, incy, batchCount);
}

// ════════════════════════════════════════════════════════════════════════════
// StridedBatched（4 个；stride = 元素数）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasHSHgemvStridedBatched(cublasHandle_t handle, cublasOperation_t trans, int m, int n, const float* alpha, const __half* A, int lda, long long strideA, const __half* x, int incx, long long stridex, const float* beta, __half* y, int incy, long long stridey, int batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalMgemvStrided(handle, NormalizeTrans(trans), m, n, alpha, A, lda, strideA, x, incx,
                           stridex, beta, y, incy, stridey, batchCount, GemvMixedKind::kF16F16,
                           opencuda::cublas::kMgemvFamHSH, "cublasHSHgemvStridedBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<HSHgemvStridedFn>("cublas", "cublasHSHgemvStridedBatched", handle, trans, m, n, alpha, A, lda, strideA, x, incx, stridex, beta, y, incy, stridey, batchCount);
}

extern "C" cublasStatus_t cublasHSSgemvStridedBatched(cublasHandle_t handle, cublasOperation_t trans, int m, int n, const float* alpha, const __half* A, int lda, long long strideA, const __half* x, int incx, long long stridex, const float* beta, float* y, int incy, long long stridey, int batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalMgemvStrided(handle, NormalizeTrans(trans), m, n, alpha, A, lda, strideA, x, incx,
                           stridex, beta, y, incy, stridey, batchCount, GemvMixedKind::kF16F32,
                           opencuda::cublas::kMgemvFamHSS, "cublasHSSgemvStridedBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<HSSgemvStridedFn>("cublas", "cublasHSSgemvStridedBatched", handle, trans, m, n, alpha, A, lda, strideA, x, incx, stridex, beta, y, incy, stridey, batchCount);
}

extern "C" cublasStatus_t cublasTSSgemvStridedBatched(cublasHandle_t handle, cublasOperation_t trans, int m, int n, const float* alpha, const __nv_bfloat16* A, int lda, long long strideA, const __nv_bfloat16* x, int incx, long long stridex, const float* beta, float* y, int incy, long long stridey, int batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalMgemvStrided(handle, NormalizeTrans(trans), m, n, alpha, A, lda, strideA, x, incx,
                           stridex, beta, y, incy, stridey, batchCount, GemvMixedKind::kBf16F32,
                           opencuda::cublas::kMgemvFamTSS, "cublasTSSgemvStridedBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<TSSgemvStridedFn>("cublas", "cublasTSSgemvStridedBatched", handle, trans, m, n, alpha, A, lda, strideA, x, incx, stridex, beta, y, incy, stridey, batchCount);
}

extern "C" cublasStatus_t cublasTSTgemvStridedBatched(cublasHandle_t handle, cublasOperation_t trans, int m, int n, const float* alpha, const __nv_bfloat16* A, int lda, long long strideA, const __nv_bfloat16* x, int incx, long long stridex, const float* beta, __nv_bfloat16* y, int incy, long long stridey, int batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalMgemvStrided(handle, NormalizeTrans(trans), m, n, alpha, A, lda, strideA, x, incx,
                           stridex, beta, y, incy, stridey, batchCount, GemvMixedKind::kBf16Bf16,
                           opencuda::cublas::kMgemvFamTST, "cublasTSTgemvStridedBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<TSTgemvStridedFn>("cublas", "cublasTSTgemvStridedBatched", handle, trans, m, n, alpha, A, lda, strideA, x, incx, stridex, beta, y, incy, stridey, batchCount);
}

// ════════════════════════════════════════════════════════════════════════════
// StridedBatched_64（4 个；int64 维度 + int64 batchCount）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasHSHgemvStridedBatched_64(cublasHandle_t handle, cublasOperation_t trans, int64_t m, int64_t n, const float* alpha, const __half* A, int64_t lda, long long strideA, const __half* x, int64_t incx, long long stridex, const float* beta, __half* y, int64_t incy, long long stridey, int64_t batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalMgemvStrided(handle, NormalizeTrans(trans), m, n, alpha, A, lda, strideA, x, incx,
                           stridex, beta, y, incy, stridey, batchCount, GemvMixedKind::kF16F16,
                           opencuda::cublas::kMgemvFamHSH, "cublasHSHgemvStridedBatched_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<HSHgemvStrided64Fn>("cublas", "cublasHSHgemvStridedBatched_64", handle, trans, m, n, alpha, A, lda, strideA, x, incx, stridex, beta, y, incy, stridey, batchCount);
}

extern "C" cublasStatus_t cublasHSSgemvStridedBatched_64(cublasHandle_t handle, cublasOperation_t trans, int64_t m, int64_t n, const float* alpha, const __half* A, int64_t lda, long long strideA, const __half* x, int64_t incx, long long stridex, const float* beta, float* y, int64_t incy, long long stridey, int64_t batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalMgemvStrided(handle, NormalizeTrans(trans), m, n, alpha, A, lda, strideA, x, incx,
                           stridex, beta, y, incy, stridey, batchCount, GemvMixedKind::kF16F32,
                           opencuda::cublas::kMgemvFamHSS, "cublasHSSgemvStridedBatched_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<HSSgemvStrided64Fn>("cublas", "cublasHSSgemvStridedBatched_64", handle, trans, m, n, alpha, A, lda, strideA, x, incx, stridex, beta, y, incy, stridey, batchCount);
}

extern "C" cublasStatus_t cublasTSSgemvStridedBatched_64(cublasHandle_t handle, cublasOperation_t trans, int64_t m, int64_t n, const float* alpha, const __nv_bfloat16* A, int64_t lda, long long strideA, const __nv_bfloat16* x, int64_t incx, long long stridex, const float* beta, float* y, int64_t incy, long long stridey, int64_t batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalMgemvStrided(handle, NormalizeTrans(trans), m, n, alpha, A, lda, strideA, x, incx,
                           stridex, beta, y, incy, stridey, batchCount, GemvMixedKind::kBf16F32,
                           opencuda::cublas::kMgemvFamTSS, "cublasTSSgemvStridedBatched_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<TSSgemvStrided64Fn>("cublas", "cublasTSSgemvStridedBatched_64", handle, trans, m, n, alpha, A, lda, strideA, x, incx, stridex, beta, y, incy, stridey, batchCount);
}

extern "C" cublasStatus_t cublasTSTgemvStridedBatched_64(cublasHandle_t handle, cublasOperation_t trans, int64_t m, int64_t n, const float* alpha, const __nv_bfloat16* A, int64_t lda, long long strideA, const __nv_bfloat16* x, int64_t incx, long long stridex, const float* beta, __nv_bfloat16* y, int64_t incy, long long stridey, int64_t batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalMgemvStrided(handle, NormalizeTrans(trans), m, n, alpha, A, lda, strideA, x, incx,
                           stridex, beta, y, incy, stridey, batchCount, GemvMixedKind::kBf16Bf16,
                           opencuda::cublas::kMgemvFamTST, "cublasTSTgemvStridedBatched_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<TSTgemvStrided64Fn>("cublas", "cublasTSTgemvStridedBatched_64", handle, trans, m, n, alpha, A, lda, strideA, x, incx, stridex, beta, y, incy, stridey, batchCount);
}

// ── 对外观测钩子（opencuda_cublas_mgemv_* → 被 cublas 产物 hook_patterns 导出；
//    零行为变化）──────────────────────────────────────────────────────────────

// 混合精度 gemv 族本地路径累计次数（四族之和）。
extern "C" unsigned long long opencuda_cublas_mgemv_local_count(void) {
  opencuda::cublas::MgemvStats& stats = opencuda::cublas::MgemvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local;
}
// HSH 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_mgemv_hsh_local_count(void) {
  opencuda::cublas::MgemvStats& stats = opencuda::cublas::MgemvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.hsh_local;
}
// HSS 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_mgemv_hss_local_count(void) {
  opencuda::cublas::MgemvStats& stats = opencuda::cublas::MgemvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.hss_local;
}
// TSS 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_mgemv_tss_local_count(void) {
  opencuda::cublas::MgemvStats& stats = opencuda::cublas::MgemvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.tss_local;
}
// TST 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_mgemv_tst_local_count(void) {
  opencuda::cublas::MgemvStats& stats = opencuda::cublas::MgemvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.tst_local;
}
// 某个准入拒绝原因的累计次数。reason 越界返回 0。
extern "C" unsigned long long opencuda_cublas_mgemv_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kMgemvRejectReasonCount) {
    return 0;
  }
  opencuda::cublas::MgemvStats& stats = opencuda::cublas::MgemvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}
// 一行摘要（「name=count;...;local=N」）。返回内部缓冲指针（调用方不得保存/跨线程）。
extern "C" const char* opencuda_cublas_mgemv_reject_summary(void) {
  opencuda::cublas::MgemvStats& stats = opencuda::cublas::MgemvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}
// 清空全部准入计数与摘要（单测/差分每个用例开始前调用）。
extern "C" void opencuda_cublas_mgemv_admit_reset_stats(void) {
  opencuda::cublas::MgemvStats& stats = opencuda::cublas::MgemvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kMgemvRejectReasonCount; ++reason) {
    stats.reject[reason] = 0;
  }
  stats.local = 0;
  stats.hsh_local = 0;
  stats.hss_local = 0;
  stats.tss_local = 0;
  stats.tst_local = 0;
  stats.summary.clear();
}