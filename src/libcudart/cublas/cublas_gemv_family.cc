// OpenCuda · cuBLAS · 经典 **GEMV 族**（(S|D|C|Z)gemv × {v1 base, _v2, _v2_64,
// Batched, Batched_64, StridedBatched, StridedBatched_64} —— 27 个强定义）
//
// 任务：T-cublas-v1-l2-gemv-family · SA-0118（类 (iii) 爬坡第九 batch · V1 L2 第一面）
//
// ── 本文件负责的符号（full_surface W 行实核 27 个；cublasSgemv_v2 已是 T ——
//    SA-0021，**不在本批**，本文件不定义它）────────────────────────────────────
//
//   S 族 6：cublasSgemv / cublasSgemvBatched{,_64} / cublasSgemvStridedBatched{,_64}
//           / cublasSgemv_v2_64
//   D 族 7：cublasDgemv / …Batched{,_64} / …StridedBatched{,_64} / _v2 / _v2_64
//   C 族 7：同上（cuComplex）
//   Z 族 7：同上（cuDoubleComplex）
//
// ── 语义与实现方式（全部探针钉死，2026-12-10，~/sa0118/probe/）──────────────────
//
//   y := alpha·op(A)·x + beta·y（列主序；A 是 m×n，lda ≥ m **两种 trans 都一样**
//   —— sem_s_n/t + sem_d_n/t + lda_bad_s/d 探针；SA-0021 S 先例在 D 延续成立）：
//     trans N → y[i] = alpha·Σ_j A(i,j)·x[j] + beta·y[i]，i∈[0,m)（y 长 m，x 长 n）
//     trans T → y[j] = alpha·Σ_i A(i,j)·x[i] + beta·y[j]，j∈[0,n)（y 长 n，x 长 m）
//     trans C（复数）→ **共轭转置**（sem_c_c 手算核对：got == conj 解释；T = 纯
//       转置 —— sem_c_t）。复数 GEMM 内核无共轭 → **C 表达不了 → 转发**（typed
//       GEMM OP_C 先例同款）；实数 C（官方按 T 处理 —— deg_trans_c_real）与非法
//       枚举（官方不校验按 T —— deg_trans_bad）也转发（SA-0021 先例：本地只做 N/T）。
//
//   **本地路径 = 复用 n=1 GEMM 映射**（SA-0021 Sgemv_v2 先例 —— 本批独立探针复核
//   后沿用；任务书「复用 gemm_half gemv 入口 or 新内核（你判）」→ 判定：gemm_half
//   的 gemv 入口是半精度（f16/bf16，服务 HS/TS 混合族），与本族类型不符 → 正确的
//   复用面是 fp32/fp64/复数 GEMM 启动器）：
//     trans N → m_gemm=m / k_gemm=n / trans_a=false；trans T → m_gemm=n /
//     k_gemm=m / trans_a=true（复数内核 trans_a=true = 纯转置 —— 源码核对）；
//     B=x（k×1 列主序，ld=1 → 元素 (p,0) 线性下标 = p ✓ 归约长度 = x 长度）；
//     C=D=y（in-place，ld=1；GEMM 内核「先读 C 再写 D」→ in-place 安全）；
//     发射 = typedgemm::LaunchTypedGemm（fp32 Kahan / fp64 / 复数 4m 四内核）。
//
//   **alpha/beta 短状态机**（SA-0117 坑#1 纪律：2×2={0,非0}² 逐组合 × 毒化 {A,x,y}
//   全矩阵探针，S+C 共 32 case）：官方 gemv = alpha==0 → 不读 A/B；beta==0 → 不读
//   C；**alpha==0∧beta==0 → y:=0（无 NaN 传播 —— 与 hpmv 的 beta==0 恒读 A/x 不同！）**。
//   我方 4 个 GEMM 内核同约定（源码核对 alpha_nonzero/beta_nonzero 短路）→
//   observable 行为一致（单测逐组合断言）。
//
//   **容差口径**（gemm/hpmv 先例：matvec = BLAS-2 矩阵运算惯例）：官方 S/D/Z 跨
//   进程逐位稳定（det 探针 5/5）但 **C 族有跨进程 1-ulp 抖动**（det 探针双峰
//   3/5 vs 2/5，进程内稳定 —— 地址/对齐相关）→ 本地固定序与官方**容差**对照：
//   探针实测裕量 S 8.7e-8 / D 1.5e-16 / C 1.2e-7 / Z 1.9e-16 → 单测容差 fp32
//   rtol=1e-5（≥100× 裕量）/ fp64 rtol=1e-10；**复数对照必须容差**（官方 C 自身
//   跨进程都不逐位）；跨运行自洽 = 本地固定序逐位一致（单测断言）。
//
//   **batched/strided**：Batched = 设备指针数组（Aarray/xarray/yarray 各
//   batchCount 条目）→ typedgemm::ReadDevicePtrArray 读回（DtoH + 流同步 + 捕获
//   守卫 + 空条目拒绝 —— 官方对空条目 rc=0 但毒化后续 create，batched_null_entry
//   探针实证）→ 逐批发射；Strided = 基址 + stride（**元素数** —— strided_norm
//   探针对 CPU 参考核对；stride=0 → 共享矩阵，strided_zero 探针健康）→ 偏移逐批
//   发射（int64 溢出检查 —— ComputeBatchOffsetBytes）。
//
//   **v1 base**（cublas.h 签名：char trans、alpha/beta **传值**、无 handle、void
//   返回）：'n'/'N' → N、't'/'T' → T（v1_sn/st/sN/sT 探针 —— 大小写都工作）；
//   复数 'c' = 共轭转置（v1_cc）→ 表达不了 → 转发；其余 char → 转发。无指针模式、
//   默认流（nullptr）、alpha/beta 取栈局部地址（v1 传值 → 恒 HOST 语义）。本地
//   路径 = 内核异步（v1 非主机同步 —— SA-0111 v1sync2 先例）。官方 v1 毒化共享
//   堆（SA-0111~0117 纪律）→ 单测不调官方 v1，用 CPU 参照。
//
// ── 准入（拒绝即计数 + 转发；原因枚举见 cublas_gemv_stats.h）───────────────────
//
//   ① handle 非空（仅 v2；官方 NULL handle rc=1 不崩 —— deg_null_handle）
//   ② alpha/beta/A/x/y（batched：三数组）非空（官方 NULL 指针 rc=7 —— deg_null_x；
//     沿 SA-0117 纪律不进共享测试）
//   ③ trans ∈ {N, T}（C/非法枚举 → 转发，见上）
//   ④ m > 0 且 n > 0（m=0/n=0 官方 rc=0 no-op —— deg_m0/n0 → 转发）
//   ⑤ incx == 1 且 incy == 1（n=1 GEMM 映射表达不了步长：B 是 k×1 单列矩阵，ld
//     不影响单列下标 → incx≠1 无法表达。官方支持任意步长：inc=2 正确（deg_inc2）、
//     inc=0 步长 0 广播（deg_incx0 —— 与 hpmv 的 XERBLA 不同）、负步长**越界
//     UB**（deg_incxneg/incy_neg —— 转发，不进共享套件））
//   ⑥ lda ≥ m（官方 rc=7 —— lda_bad_s/d → 转发）
//   ⑦ m/n/lda ≤ INT32_MAX 且 A 跨度 (n-1)*lda+m ≤ INT32_MAX（内核参数 int32；
//     _64 变体超位 → 转发。官方对 m=2^31 的行为不透明 —— deg_v64_bigdim rc=0 无
//     写入 → 转发，不进共享套件）
//   ⑧ batchCount > 0 且 ≤ INT32_MAX（Batched/Strided；0 → rc=0 no-op、负 → rc=7
//     —— deg_batch0/batch_neg → 转发）
//   ⑨ stride ≥ 0 且偏移不溢出（Strided；负 stride 官方越界读 UB —— strided_neg
//     → 转发，不进共享套件）
//   ⑩ 指针模式 == HOST（DEVICE → 转发，d3 政策；官方 DEVICE 工作正确 —— devmode
//     探针（设备标量缓冲，SA-0117 坑#2））
//   ⑪ stream 可解析（v2 公开 getter；v1 = 默认流）
//   ⑫ 设备数组读回成功（Batched；无上下文/捕获中/DtoH 失败/空条目 → 转发 ——
//     此时**一个内核都还没启动**，整体转发安全）
//   无当前上下文（启动器 kGemmNoContext，仅单批路径可达）→ 转发放行、**不计原因**
//   （沿 SA-0117 hpmv 先例）；**批量循环中途失败 → 绝不转发**（已部分入队）。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D）：27 个符号全部由 libcublas.so.13 导出（full_surface 实核）；
// libcublasLt 不导出 → 库标识 = "cublas"。钩子 opencuda_cublas_gemv_* 只出现在
// 本产物（carriers hook_patterns ["opencuda_cublas_*"] 覆盖）。
//
// ── 签名陷阱与注释风格（SA-0097/0105/0111/0112/0113/0114/0117 同款纪律）──────────
//
//   * 兜底转发一律**显式 typedef**（31 个 Fn 手写，逐字对齐 cublas_api.h /
//     cublas.h）；
//   * gen_forwarders.py 按「行首完整定义形态」扫强定义 → 强定义**写在一行里**，
//     且本文件只用 // 行注释、注释里不写任何符号的完整定义形态；
//   * v1 base 名在 cublas_v2.h 有 #define → _v2 兼容宏，但本文件**不含**
//     cublas_v2.h（只含 cublas_api.h —— 不声明 base 名、无宏）→ 定义不被改写；
//   * v1 的 alpha/beta 是**传值**（cublas.h 实证），v2 是指针 —— 两种形态都钉死。

#include <cublas_api.h>
#include <cuda.h>  // CUresult / CUstream / CUdeviceptr（不调用任何驱动的头文件函数）

#include <cstdint>
#include <vector>

#include "forward/forward_dispatch.h"
#include "kernels/gemm_launcher.h"  // kGemmNoContext
#include "libcudart/cublas/cublas_gemv_stats.h"
#include "libcudart/cublas/cublas_typed_gemm_common.h"

namespace {

using opencuda::cublas::NoteGemvLocal;
using opencuda::cublas::NoteGemvReject;
using opencuda::cublas::typedgemm::ComputeBatchOffsetBytes;
using opencuda::cublas::typedgemm::ElemSizeOfKind;
using opencuda::cublas::typedgemm::Kind;
using opencuda::cublas::typedgemm::LaunchTypedGemm;
using opencuda::cublas::typedgemm::ReadDevicePtrArray;
using opencuda::cublas::typedgemm::ResolveStream;
using opencuda::cublas::typedgemm::TypedGemmDesc;

// 拒绝原因短名（枚举在 cublas_gemv_stats.h；顺序 = 检查顺序）。
constexpr int kRNullHandle = opencuda::cublas::kGemvRejectNullHandle;
constexpr int kRNullPointer = opencuda::cublas::kGemvRejectNullPointer;
constexpr int kRTransUnsupported = opencuda::cublas::kGemvRejectTransUnsupported;
constexpr int kRShapeNonPositive = opencuda::cublas::kGemvRejectShapeNonPositive;
constexpr int kRIncNotOne = opencuda::cublas::kGemvRejectIncNotOne;
constexpr int kRLeadingDim = opencuda::cublas::kGemvRejectLeadingDim;
constexpr int kRDimTooLarge = opencuda::cublas::kGemvRejectDimTooLarge;
constexpr int kRBatchCount = opencuda::cublas::kGemvRejectBatchCount;
constexpr int kRStride = opencuda::cublas::kGemvRejectStride;
constexpr int kRDeviceMode = opencuda::cublas::kGemvRejectDeviceMode;
constexpr int kRStream = opencuda::cublas::kGemvRejectStream;
constexpr int kRDeviceArray = opencuda::cublas::kGemvRejectDeviceArray;
constexpr int kRDriverLaunch = opencuda::cublas::kGemvRejectDriverLaunch;

using opencuda::cublas::typedgemm::MapDriverErrorToCublasStatus;

// ── 27 个官方签名的显式 typedef（逐字对齐 cublas_api.h / cublas.h）──────────────
// v2（3：S 族已是 T —— SA-0021，不在本批）。
using DgemvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, const double*, const double*, int, const double*, int, const double*, double*, int);
using CgemvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, const cuComplex*, const cuComplex*, int, const cuComplex*, int, const cuComplex*, cuComplex*, int);
using ZgemvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, const cuDoubleComplex*, const cuDoubleComplex*, int, const cuDoubleComplex*, int, const cuDoubleComplex*, cuDoubleComplex*, int);
// _v2_64（4）。
using Sgemv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int64_t, int64_t, const float*, const float*, int64_t, const float*, int64_t, const float*, float*, int64_t);
using Dgemv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int64_t, int64_t, const double*, const double*, int64_t, const double*, int64_t, const double*, double*, int64_t);
using Cgemv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int64_t, int64_t, const cuComplex*, const cuComplex*, int64_t, const cuComplex*, int64_t, const cuComplex*, cuComplex*, int64_t);
using Zgemv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int64_t, int64_t, const cuDoubleComplex*, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, cuDoubleComplex*, int64_t);
// Batched（4；Aarray/xarray/yarray = 设备指针数组）。
using SgemvBatchedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, const float*, const float* const*, int, const float* const*, int, const float*, float* const*, int, int);
using DgemvBatchedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, const double*, const double* const*, int, const double* const*, int, const double*, double* const*, int, int);
using CgemvBatchedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, const cuComplex*, const cuComplex* const*, int, const cuComplex* const*, int, const cuComplex*, cuComplex* const*, int, int);
using ZgemvBatchedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, const cuDoubleComplex*, const cuDoubleComplex* const*, int, const cuDoubleComplex* const*, int, const cuDoubleComplex*, cuDoubleComplex* const*, int, int);
// Batched_64（4）。
using SgemvBatched64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int64_t, int64_t, const float*, const float* const*, int64_t, const float* const*, int64_t, const float*, float* const*, int64_t, int64_t);
using DgemvBatched64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int64_t, int64_t, const double*, const double* const*, int64_t, const double* const*, int64_t, const double*, double* const*, int64_t, int64_t);
using CgemvBatched64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int64_t, int64_t, const cuComplex*, const cuComplex* const*, int64_t, const cuComplex* const*, int64_t, const cuComplex*, cuComplex* const*, int64_t, int64_t);
using ZgemvBatched64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int64_t, int64_t, const cuDoubleComplex*, const cuDoubleComplex* const*, int64_t, const cuDoubleComplex* const*, int64_t, const cuDoubleComplex*, cuDoubleComplex* const*, int64_t, int64_t);
// StridedBatched（4；stride = long long 元素数）。
using SgemvStridedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, const float*, const float*, int, long long, const float*, int, long long, const float*, float*, int, long long, int);
using DgemvStridedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, const double*, const double*, int, long long, const double*, int, long long, const double*, double*, int, long long, int);
using CgemvStridedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, const cuComplex*, const cuComplex*, int, long long, const cuComplex*, int, long long, const cuComplex*, cuComplex*, int, long long, int);
using ZgemvStridedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, const cuDoubleComplex*, const cuDoubleComplex*, int, long long, const cuDoubleComplex*, int, long long, const cuDoubleComplex*, cuDoubleComplex*, int, long long, int);
// StridedBatched_64（4）。
using SgemvStrided64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int64_t, int64_t, const float*, const float*, int64_t, long long, const float*, int64_t, long long, const float*, float*, int64_t, long long, int64_t);
using DgemvStrided64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int64_t, int64_t, const double*, const double*, int64_t, long long, const double*, int64_t, long long, const double*, double*, int64_t, long long, int64_t);
using CgemvStrided64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int64_t, int64_t, const cuComplex*, const cuComplex*, int64_t, long long, const cuComplex*, int64_t, long long, const cuComplex*, cuComplex*, int64_t, long long, int64_t);
using ZgemvStrided64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int64_t, int64_t, const cuDoubleComplex*, const cuDoubleComplex*, int64_t, long long, const cuDoubleComplex*, int64_t, long long, const cuDoubleComplex*, cuDoubleComplex*, int64_t, long long, int64_t);
// v1 base（4；cublas.h：char trans、alpha/beta 传值、void 返回）。
using SgemvV1Fn = void (*)(char, int, int, float, const float*, int, const float*, int, float, float*, int);
using DgemvV1Fn = void (*)(char, int, int, double, const double*, int, const double*, int, double, double*, int);
using CgemvV1Fn = void (*)(char, int, int, cuComplex, const cuComplex*, int, const cuComplex*, int, cuComplex, cuComplex*, int);
using ZgemvV1Fn = void (*)(char, int, int, cuDoubleComplex, const cuDoubleComplex*, int, const cuDoubleComplex*, int, cuDoubleComplex, cuDoubleComplex*, int);

// ── trans 归一化 ──────────────────────────────────────────────────────────────
// 0 = N，1 = T；其他（含复数 C / 非法枚举）→ -1（转发 —— 见文件头）。
inline int NormalizeTrans(cublasOperation_t trans) {
  if (trans == CUBLAS_OP_N) return 0;
  if (trans == CUBLAS_OP_T) return 1;
  return -1;
}
// v1 char：'n'/'N' → 0；'t'/'T' → 1（v1_sn/st/sN/sT 探针都工作）；其他 → -1
// （复数 'c' = 共轭转置表达不了；'C'/其余未探 → 转发不赌 —— SA-0117 hpmv v1 同款）。
inline int NormalizeTransChar(char trans) {
  if (trans == 'n' || trans == 'N') return 0;
  if (trans == 't' || trans == 'T') return 1;
  return -1;
}

// ── 共用准入元素 ──────────────────────────────────────────────────────────────

// 指针模式必须 HOST（v2；DEVICE → 转发，d3 政策）。getter 缺失 → stream 计数
// （沿 SA-0117 hpmv：环境/句柄基础设施问题归 stream）。
inline bool CheckGemvPointerModeHost(cublasHandle_t handle) {
  using GetPointerModeFn = decltype(&::cublasGetPointerMode_v2);
  GetPointerModeFn get_pointer_mode =
      opencuda::forward::ResolveAs<GetPointerModeFn>("cublasGetPointerMode_v2", "cublas");
  if (get_pointer_mode == nullptr) {
    NoteGemvReject(kRStream);
    return false;
  }
  cublasPointerMode_t pointer_mode = CUBLAS_POINTER_MODE_DEVICE;
  if (get_pointer_mode(handle, &pointer_mode) != CUBLAS_STATUS_SUCCESS) {
    NoteGemvReject(kRStream);
    return false;
  }
  if (pointer_mode != CUBLAS_POINTER_MODE_HOST) {
    NoteGemvReject(kRDeviceMode);
    return false;
  }
  return true;
}

// 维度上限：m/n/lda ≤ INT32_MAX 且 A 跨度 (n-1)*lda + m ≤ INT32_MAX（内核参数
// int32；跨度检查让「每参数都合法但乘积超 int32」的组合也转发 —— 内核 int 索引
// UB 防线）。n/lda ≤ 2^31 → 乘积 ≤ 2^62，int64 无溢出。
constexpr int64_t kMaxDimension = 2147483647LL;
inline bool CheckGemvDims(int64_t m, int64_t n, int64_t lda) {
  if (m > kMaxDimension || n > kMaxDimension || lda > kMaxDimension) {
    NoteGemvReject(kRDimTooLarge);
    return false;
  }
  const int64_t span = (n - 1) * lda + m;
  if (span > kMaxDimension) {
    NoteGemvReject(kRDimTooLarge);
    return false;
  }
  return true;
}

// ── 单批本地核心（base / _v2 / _v2_64 共用）───────────────────────────────────
// 准入 ①–⑦ + ⑩⑪（is_v2=false 时跳过 ①⑩⑪ —— v1 无 handle/指针模式/默认流）→
// n=1 GEMM 映射发射。返回 true → 本地路径完结（*status = 最终值，**绝不**再
// 转发）；false → 调用方转发（拒绝已计数；或无上下文 —— 未启动，转发安全）。
bool TryLocalGemvSimple(cublasHandle_t handle, bool is_v2, int trans, int64_t m, int64_t n,
                        const void* alpha, const void* A, int64_t lda, const void* x,
                        int64_t incx, const void* beta, void* y, int64_t incy, Kind kind,
                        int family, const char* symbol, cublasStatus_t* status) {
  // ① handle 非空（仅 v2；官方对 NULL handle 回 rc=1 不崩 → 交给官方）。
  if (is_v2 && handle == nullptr) {
    NoteGemvReject(kRNullHandle);
    return false;
  }
  // ② 指针非空（官方对 NULL 数据指针回 rc=7 不崩 → 交给官方）。
  if (alpha == nullptr || beta == nullptr || A == nullptr || x == nullptr || y == nullptr) {
    NoteGemvReject(kRNullPointer);
    return false;
  }
  // ③ trans ∈ {N, T}（复数 C = 共轭转置 / 实数 C / 非法枚举 → 转发）。
  if (trans < 0) {
    NoteGemvReject(kRTransUnsupported);
    return false;
  }
  // ④ 维度为正（m=0/n=0 官方 rc=0 no-op → 转发）。
  if (m <= 0 || n <= 0) {
    NoteGemvReject(kRShapeNonPositive);
    return false;
  }
  // ⑤ incx/incy == 1（n=1 GEMM 映射表达不了步长 → 转发；官方支持任意步长）。
  if (incx != 1 || incy != 1) {
    NoteGemvReject(kRIncNotOne);
    return false;
  }
  // ⑥ lda ≥ m（两种 trans 都一样 —— 官方实测）。
  if (lda < m) {
    NoteGemvReject(kRLeadingDim);
    return false;
  }
  // ⑦ 维度上限 + A 跨度。
  if (!CheckGemvDims(m, n, lda)) {
    return false;
  }
  // ⑩⑪ 指针模式 HOST + stream（仅 v2；v1 = 默认流）。
  CUstream stream = nullptr;
  if (is_v2) {
    if (!CheckGemvPointerModeHost(handle)) {
      return false;
    }
    if (!ResolveStream(handle, &stream)) {
      NoteGemvReject(kRStream);
      return false;
    }
  }

  // ── n=1 GEMM 映射（SA-0021 先例；推导见 gemm_launcher.h 与文件头）──────────
  TypedGemmDesc g;
  g.a = A;
  g.b = x;     // B 是 k×1 列主序（ld=1）→ 元素 (p,0) = x[p]
  g.c = y;     // C = D = y（in-place；GEMM 内核先读 C 再写 D → 安全）
  g.m = (trans == 1) ? static_cast<int>(n) : static_cast<int>(m);   // 输出长度
  g.n = 1;
  g.k = (trans == 1) ? static_cast<int>(m) : static_cast<int>(n);   // 归约长度 = x 长度
  g.lda = static_cast<int>(lda);
  g.ldb = 1;
  g.ldc = 1;
  g.trans_a = (trans == 1);
  g.trans_b = false;
  g.alpha = alpha;  // HOST 模式（准入保证）/ v1 栈局部 → 解引用安全
  g.beta = beta;
  g.stream = stream;
  const int lrc = LaunchTypedGemm(kind, g);
  if (lrc == opencuda::kernels::kGemmNoContext) {
    // 无当前上下文 → 什么都没启动 → 转发放行安全（不计原因 —— hpmv 先例）。
    return false;
  }
  NoteGemvLocal(family);
  if (lrc == 0) {
    opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
    *status = CUBLAS_STATUS_SUCCESS;
    return true;
  }
  // 启动失败（**绝不**转发）：计数归因 + 映射（ADR-003 §2.4 固定映射）。
  NoteGemvReject(kRDriverLaunch);
  opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
  *status = MapDriverErrorToCublasStatus(lrc);
  return true;
}

// ── Batched 本地核心（设备指针数组读回 + 逐批发射）────────────────────────────
bool TryLocalGemvBatched(cublasHandle_t handle, int trans, int64_t m, int64_t n,
                         const void* alpha, const void* Aarray, int64_t lda,
                         const void* xarray, int64_t incx, const void* beta,
                         const void* yarray, int64_t incy, int64_t batch_count, Kind kind,
                         int family, const char* symbol, cublasStatus_t* status) {
  // ①–⑦ 同单批（数组基址当 A 做非空检查；维度/ld/inc 同）。
  if (handle == nullptr) {
    NoteGemvReject(kRNullHandle);
    return false;
  }
  if (alpha == nullptr || beta == nullptr || Aarray == nullptr || xarray == nullptr ||
      yarray == nullptr) {
    NoteGemvReject(kRNullPointer);
    return false;
  }
  if (trans < 0) {
    NoteGemvReject(kRTransUnsupported);
    return false;
  }
  if (m <= 0 || n <= 0) {
    NoteGemvReject(kRShapeNonPositive);
    return false;
  }
  if (incx != 1 || incy != 1) {
    NoteGemvReject(kRIncNotOne);
    return false;
  }
  if (lda < m) {
    NoteGemvReject(kRLeadingDim);
    return false;
  }
  if (!CheckGemvDims(m, n, lda)) {
    return false;
  }
  // ⑧ batchCount（0 → 官方 rc=0 no-op；负 → rc=7 —— 都转发）。
  if (batch_count <= 0 || batch_count > kMaxDimension) {
    NoteGemvReject(kRBatchCount);
    return false;
  }
  // ⑩⑪ 指针模式 + stream。
  if (!CheckGemvPointerModeHost(handle)) {
    return false;
  }
  CUstream stream = nullptr;
  if (!ResolveStream(handle, &stream)) {
    NoteGemvReject(kRStream);
    return false;
  }
  // ⑫ 设备指针数组读回（DtoH + 流同步 + 捕获守卫 + 空条目拒绝 —— SA-0105/0115
  //    同款；空条目官方 rc=0 但毒化后续 create → 读回阶段拒绝，启动前转发安全）。
  std::vector<void*> a_entries;
  std::vector<void*> x_entries;
  std::vector<void*> y_entries;
  if (!ReadDevicePtrArray(Aarray, batch_count, &a_entries, stream) ||
      !ReadDevicePtrArray(xarray, batch_count, &x_entries, stream) ||
      !ReadDevicePtrArray(yarray, batch_count, &y_entries, stream)) {
    NoteGemvReject(kRDeviceArray);
    return false;
  }

  // ── 逐批发射（proto = n=1 GEMM 映射；每批换 a/b/c 指针）─────────────────────
  TypedGemmDesc proto;
  proto.a = nullptr;
  proto.b = nullptr;
  proto.c = nullptr;
  proto.m = (trans == 1) ? static_cast<int>(n) : static_cast<int>(m);
  proto.n = 1;
  proto.k = (trans == 1) ? static_cast<int>(m) : static_cast<int>(n);
  proto.lda = static_cast<int>(lda);
  proto.ldb = 1;
  proto.ldc = 1;
  proto.trans_a = (trans == 1);
  proto.trans_b = false;
  proto.alpha = alpha;
  proto.beta = beta;
  NoteGemvLocal(family);
  for (int64_t i = 0; i < batch_count; ++i) {
    TypedGemmDesc g = proto;
    g.a = a_entries[static_cast<size_t>(i)];
    g.b = x_entries[static_cast<size_t>(i)];
    g.c = y_entries[static_cast<size_t>(i)];
    g.stream = stream;
    const int lrc = LaunchTypedGemm(kind, g);
    if (lrc != 0) {
      // 中途失败：可能已部分入队 → **绝不转发**。读回已证上下文存在，循环中途
      // 的 NoContext 只可能是环境异常 → 按驱动失败处理（不伪造成功）。
      NoteGemvReject(kRDriverLaunch);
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
bool TryLocalGemvStrided(cublasHandle_t handle, int trans, int64_t m, int64_t n,
                         const void* alpha, const void* A, int64_t lda, int64_t stride_a,
                         const void* x, int64_t incx, int64_t stride_x, const void* beta,
                         void* y, int64_t incy, int64_t stride_y, int64_t batch_count, Kind kind,
                         int family, const char* symbol, cublasStatus_t* status) {
  // ①–⑦ 同单批。
  if (handle == nullptr) {
    NoteGemvReject(kRNullHandle);
    return false;
  }
  if (alpha == nullptr || beta == nullptr || A == nullptr || x == nullptr || y == nullptr) {
    NoteGemvReject(kRNullPointer);
    return false;
  }
  if (trans < 0) {
    NoteGemvReject(kRTransUnsupported);
    return false;
  }
  if (m <= 0 || n <= 0) {
    NoteGemvReject(kRShapeNonPositive);
    return false;
  }
  if (incx != 1 || incy != 1) {
    NoteGemvReject(kRIncNotOne);
    return false;
  }
  if (lda < m) {
    NoteGemvReject(kRLeadingDim);
    return false;
  }
  if (!CheckGemvDims(m, n, lda)) {
    return false;
  }
  // ⑧ batchCount。
  if (batch_count <= 0 || batch_count > kMaxDimension) {
    NoteGemvReject(kRBatchCount);
    return false;
  }
  // ⑨ stride：≥ 0（负 → 官方越界读 UB → 转发）+ 最后一批偏移不溢出
  //    （偏移随批次单调增 → 只查最后一批；stride=0 → 共享矩阵，偏移恒 0 ——
  //    strided_zero 探针健康）。
  const size_t es = ElemSizeOfKind(kind);
  {
    const int64_t last = batch_count - 1;
    int64_t bytes = 0;
    if (stride_a < 0 || stride_x < 0 || stride_y < 0 ||
        !ComputeBatchOffsetBytes(last, stride_a, es, &bytes) ||
        !ComputeBatchOffsetBytes(last, stride_x, es, &bytes) ||
        !ComputeBatchOffsetBytes(last, stride_y, es, &bytes)) {
      NoteGemvReject(kRStride);
      return false;
    }
  }
  // ⑩⑪ 指针模式 + stream。
  if (!CheckGemvPointerModeHost(handle)) {
    return false;
  }
  CUstream stream = nullptr;
  if (!ResolveStream(handle, &stream)) {
    NoteGemvReject(kRStream);
    return false;
  }

  // ── 逐批发射（第 i 批基址 = 基址 + i*stride*elem_size 字节）──────────────────
  TypedGemmDesc proto;
  proto.a = nullptr;
  proto.b = nullptr;
  proto.c = nullptr;
  proto.m = (trans == 1) ? static_cast<int>(n) : static_cast<int>(m);
  proto.n = 1;
  proto.k = (trans == 1) ? static_cast<int>(m) : static_cast<int>(n);
  proto.lda = static_cast<int>(lda);
  proto.ldb = 1;
  proto.ldc = 1;
  proto.trans_a = (trans == 1);
  proto.trans_b = false;
  proto.alpha = alpha;
  proto.beta = beta;
  NoteGemvLocal(family);
  for (int64_t i = 0; i < batch_count; ++i) {
    int64_t off_a = 0;
    int64_t off_x = 0;
    int64_t off_y = 0;
    ComputeBatchOffsetBytes(i, stride_a, es, &off_a);
    ComputeBatchOffsetBytes(i, stride_x, es, &off_x);
    ComputeBatchOffsetBytes(i, stride_y, es, &off_y);
    TypedGemmDesc g = proto;
    g.a = static_cast<const char*>(A) + off_a;
    g.b = static_cast<const char*>(x) + off_x;
    g.c = static_cast<char*>(y) + off_y;
    g.stream = stream;
    const int lrc = LaunchTypedGemm(kind, g);
    if (lrc != 0) {
      // 中途失败 → 绝不转发（同 Batched）。
      NoteGemvReject(kRDriverLaunch);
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

// ── v1 本地核心（char trans、alpha/beta 传值已解出、无 handle、默认流）──────────
// 返回 true → 本地路径完结（v1 无返回值；成功或启动失败都不再转发）；
// false → 转发官方 v1（官方自己面对；官方 v1 毒化共享堆 → 单测不调官方 v1）。
bool TryLocalGemvV1(int trans, int m, int n, const void* alpha, const void* A, int lda,
                    const void* x, int incx, const void* beta, void* y, int incy, Kind kind,
                    int family, const char* symbol) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  return TryLocalGemvSimple(nullptr, false, trans, m, n, alpha, A, lda, x, incx, beta, y, incy,
                            kind, family, symbol, &status);
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// _v2（3 个；S 族 = SA-0021 已实现，不在此）—— 强定义写在一行
// （gen_forwarders 自动剔除弱桩）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasDgemv_v2(cublasHandle_t handle, cublasOperation_t trans, int m, int n, const double* alpha, const double* A, int lda, const double* x, int incx, const double* beta, double* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGemvSimple(handle, true, NormalizeTrans(trans), m, n, alpha, A, lda, x, incx, beta, y, incy,
                         Kind::kFp64, opencuda::cublas::kGemvFamD, "cublasDgemv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DgemvV2Fn>("cublas", "cublasDgemv_v2", handle, trans, m, n, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" cublasStatus_t cublasCgemv_v2(cublasHandle_t handle, cublasOperation_t trans, int m, int n, const cuComplex* alpha, const cuComplex* A, int lda, const cuComplex* x, int incx, const cuComplex* beta, cuComplex* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGemvSimple(handle, true, NormalizeTrans(trans), m, n, alpha, A, lda, x, incx, beta, y, incy,
                         Kind::kCplx32, opencuda::cublas::kGemvFamC, "cublasCgemv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CgemvV2Fn>("cublas", "cublasCgemv_v2", handle, trans, m, n, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" cublasStatus_t cublasZgemv_v2(cublasHandle_t handle, cublasOperation_t trans, int m, int n, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int lda, const cuDoubleComplex* x, int incx, const cuDoubleComplex* beta, cuDoubleComplex* y, int incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGemvSimple(handle, true, NormalizeTrans(trans), m, n, alpha, A, lda, x, incx, beta, y, incy,
                         Kind::kZcplx64, opencuda::cublas::kGemvFamZ, "cublasZgemv_v2", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZgemvV2Fn>("cublas", "cublasZgemv_v2", handle, trans, m, n, alpha, A, lda, x, incx, beta, y, incy);
}

// ════════════════════════════════════════════════════════════════════════════
// _v2_64（4 个；int64 维度 → ⑦ 范围检查）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSgemv_v2_64(cublasHandle_t handle, cublasOperation_t trans, int64_t m, int64_t n, const float* alpha, const float* A, int64_t lda, const float* x, int64_t incx, const float* beta, float* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGemvSimple(handle, true, NormalizeTrans(trans), m, n, alpha, A, lda, x, incx, beta, y, incy,
                         Kind::kFp32, opencuda::cublas::kGemvFamS, "cublasSgemv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Sgemv64Fn>("cublas", "cublasSgemv_v2_64", handle, trans, m, n, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" cublasStatus_t cublasDgemv_v2_64(cublasHandle_t handle, cublasOperation_t trans, int64_t m, int64_t n, const double* alpha, const double* A, int64_t lda, const double* x, int64_t incx, const double* beta, double* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGemvSimple(handle, true, NormalizeTrans(trans), m, n, alpha, A, lda, x, incx, beta, y, incy,
                         Kind::kFp64, opencuda::cublas::kGemvFamD, "cublasDgemv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Dgemv64Fn>("cublas", "cublasDgemv_v2_64", handle, trans, m, n, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" cublasStatus_t cublasCgemv_v2_64(cublasHandle_t handle, cublasOperation_t trans, int64_t m, int64_t n, const cuComplex* alpha, const cuComplex* A, int64_t lda, const cuComplex* x, int64_t incx, const cuComplex* beta, cuComplex* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGemvSimple(handle, true, NormalizeTrans(trans), m, n, alpha, A, lda, x, incx, beta, y, incy,
                         Kind::kCplx32, opencuda::cublas::kGemvFamC, "cublasCgemv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Cgemv64Fn>("cublas", "cublasCgemv_v2_64", handle, trans, m, n, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" cublasStatus_t cublasZgemv_v2_64(cublasHandle_t handle, cublasOperation_t trans, int64_t m, int64_t n, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int64_t lda, const cuDoubleComplex* x, int64_t incx, const cuDoubleComplex* beta, cuDoubleComplex* y, int64_t incy) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGemvSimple(handle, true, NormalizeTrans(trans), m, n, alpha, A, lda, x, incx, beta, y, incy,
                         Kind::kZcplx64, opencuda::cublas::kGemvFamZ, "cublasZgemv_v2_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zgemv64Fn>("cublas", "cublasZgemv_v2_64", handle, trans, m, n, alpha, A, lda, x, incx, beta, y, incy);
}

// ════════════════════════════════════════════════════════════════════════════
// Batched（4 个；设备指针数组 → 读回 + 逐批发射）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSgemvBatched(cublasHandle_t handle, cublasOperation_t trans, int m, int n, const float* alpha, const float* const Aarray[], int lda, const float* const xarray[], int incx, const float* beta, float* const yarray[], int incy, int batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGemvBatched(handle, NormalizeTrans(trans), m, n, alpha,
                          reinterpret_cast<const void*>(Aarray), lda,
                          reinterpret_cast<const void*>(xarray), incx, beta,
                          reinterpret_cast<const void*>(yarray), incy, batchCount,
                          Kind::kFp32, opencuda::cublas::kGemvFamS, "cublasSgemvBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SgemvBatchedFn>("cublas", "cublasSgemvBatched", handle, trans, m, n, alpha, Aarray, lda, xarray, incx, beta, yarray, incy, batchCount);
}

extern "C" cublasStatus_t cublasDgemvBatched(cublasHandle_t handle, cublasOperation_t trans, int m, int n, const double* alpha, const double* const Aarray[], int lda, const double* const xarray[], int incx, const double* beta, double* const yarray[], int incy, int batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGemvBatched(handle, NormalizeTrans(trans), m, n, alpha,
                          reinterpret_cast<const void*>(Aarray), lda,
                          reinterpret_cast<const void*>(xarray), incx, beta,
                          reinterpret_cast<const void*>(yarray), incy, batchCount,
                          Kind::kFp64, opencuda::cublas::kGemvFamD, "cublasDgemvBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DgemvBatchedFn>("cublas", "cublasDgemvBatched", handle, trans, m, n, alpha, Aarray, lda, xarray, incx, beta, yarray, incy, batchCount);
}

extern "C" cublasStatus_t cublasCgemvBatched(cublasHandle_t handle, cublasOperation_t trans, int m, int n, const cuComplex* alpha, const cuComplex* const Aarray[], int lda, const cuComplex* const xarray[], int incx, const cuComplex* beta, cuComplex* const yarray[], int incy, int batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGemvBatched(handle, NormalizeTrans(trans), m, n, alpha,
                          reinterpret_cast<const void*>(Aarray), lda,
                          reinterpret_cast<const void*>(xarray), incx, beta,
                          reinterpret_cast<const void*>(yarray), incy, batchCount,
                          Kind::kCplx32, opencuda::cublas::kGemvFamC, "cublasCgemvBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CgemvBatchedFn>("cublas", "cublasCgemvBatched", handle, trans, m, n, alpha, Aarray, lda, xarray, incx, beta, yarray, incy, batchCount);
}

extern "C" cublasStatus_t cublasZgemvBatched(cublasHandle_t handle, cublasOperation_t trans, int m, int n, const cuDoubleComplex* alpha, const cuDoubleComplex* const Aarray[], int lda, const cuDoubleComplex* const xarray[], int incx, const cuDoubleComplex* beta, cuDoubleComplex* const yarray[], int incy, int batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGemvBatched(handle, NormalizeTrans(trans), m, n, alpha,
                          reinterpret_cast<const void*>(Aarray), lda,
                          reinterpret_cast<const void*>(xarray), incx, beta,
                          reinterpret_cast<const void*>(yarray), incy, batchCount,
                          Kind::kZcplx64, opencuda::cublas::kGemvFamZ, "cublasZgemvBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZgemvBatchedFn>("cublas", "cublasZgemvBatched", handle, trans, m, n, alpha, Aarray, lda, xarray, incx, beta, yarray, incy, batchCount);
}

// ════════════════════════════════════════════════════════════════════════════
// Batched_64（4 个）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSgemvBatched_64(cublasHandle_t handle, cublasOperation_t trans, int64_t m, int64_t n, const float* alpha, const float* const Aarray[], int64_t lda, const float* const xarray[], int64_t incx, const float* beta, float* const yarray[], int64_t incy, int64_t batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGemvBatched(handle, NormalizeTrans(trans), m, n, alpha,
                          reinterpret_cast<const void*>(Aarray), lda,
                          reinterpret_cast<const void*>(xarray), incx, beta,
                          reinterpret_cast<const void*>(yarray), incy, batchCount,
                          Kind::kFp32, opencuda::cublas::kGemvFamS, "cublasSgemvBatched_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SgemvBatched64Fn>("cublas", "cublasSgemvBatched_64", handle, trans, m, n, alpha, Aarray, lda, xarray, incx, beta, yarray, incy, batchCount);
}

extern "C" cublasStatus_t cublasDgemvBatched_64(cublasHandle_t handle, cublasOperation_t trans, int64_t m, int64_t n, const double* alpha, const double* const Aarray[], int64_t lda, const double* const xarray[], int64_t incx, const double* beta, double* const yarray[], int64_t incy, int64_t batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGemvBatched(handle, NormalizeTrans(trans), m, n, alpha,
                          reinterpret_cast<const void*>(Aarray), lda,
                          reinterpret_cast<const void*>(xarray), incx, beta,
                          reinterpret_cast<const void*>(yarray), incy, batchCount,
                          Kind::kFp64, opencuda::cublas::kGemvFamD, "cublasDgemvBatched_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DgemvBatched64Fn>("cublas", "cublasDgemvBatched_64", handle, trans, m, n, alpha, Aarray, lda, xarray, incx, beta, yarray, incy, batchCount);
}

extern "C" cublasStatus_t cublasCgemvBatched_64(cublasHandle_t handle, cublasOperation_t trans, int64_t m, int64_t n, const cuComplex* alpha, const cuComplex* const Aarray[], int64_t lda, const cuComplex* const xarray[], int64_t incx, const cuComplex* beta, cuComplex* const yarray[], int64_t incy, int64_t batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGemvBatched(handle, NormalizeTrans(trans), m, n, alpha,
                          reinterpret_cast<const void*>(Aarray), lda,
                          reinterpret_cast<const void*>(xarray), incx, beta,
                          reinterpret_cast<const void*>(yarray), incy, batchCount,
                          Kind::kCplx32, opencuda::cublas::kGemvFamC, "cublasCgemvBatched_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CgemvBatched64Fn>("cublas", "cublasCgemvBatched_64", handle, trans, m, n, alpha, Aarray, lda, xarray, incx, beta, yarray, incy, batchCount);
}

extern "C" cublasStatus_t cublasZgemvBatched_64(cublasHandle_t handle, cublasOperation_t trans, int64_t m, int64_t n, const cuDoubleComplex* alpha, const cuDoubleComplex* const Aarray[], int64_t lda, const cuDoubleComplex* const xarray[], int64_t incx, const cuDoubleComplex* beta, cuDoubleComplex* const yarray[], int64_t incy, int64_t batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGemvBatched(handle, NormalizeTrans(trans), m, n, alpha,
                          reinterpret_cast<const void*>(Aarray), lda,
                          reinterpret_cast<const void*>(xarray), incx, beta,
                          reinterpret_cast<const void*>(yarray), incy, batchCount,
                          Kind::kZcplx64, opencuda::cublas::kGemvFamZ, "cublasZgemvBatched_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZgemvBatched64Fn>("cublas", "cublasZgemvBatched_64", handle, trans, m, n, alpha, Aarray, lda, xarray, incx, beta, yarray, incy, batchCount);
}

// ════════════════════════════════════════════════════════════════════════════
// StridedBatched（4 个；stride = 元素数）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSgemvStridedBatched(cublasHandle_t handle, cublasOperation_t trans, int m, int n, const float* alpha, const float* A, int lda, long long strideA, const float* x, int incx, long long stridex, const float* beta, float* y, int incy, long long stridey, int batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGemvStrided(handle, NormalizeTrans(trans), m, n, alpha, A, lda, strideA, x, incx,
                          stridex, beta, y, incy, stridey, batchCount, Kind::kFp32,
                          opencuda::cublas::kGemvFamS, "cublasSgemvStridedBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SgemvStridedFn>("cublas", "cublasSgemvStridedBatched", handle, trans, m, n, alpha, A, lda, strideA, x, incx, stridex, beta, y, incy, stridey, batchCount);
}

extern "C" cublasStatus_t cublasDgemvStridedBatched(cublasHandle_t handle, cublasOperation_t trans, int m, int n, const double* alpha, const double* A, int lda, long long strideA, const double* x, int incx, long long stridex, const double* beta, double* y, int incy, long long stridey, int batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGemvStrided(handle, NormalizeTrans(trans), m, n, alpha, A, lda, strideA, x, incx,
                          stridex, beta, y, incy, stridey, batchCount, Kind::kFp64,
                          opencuda::cublas::kGemvFamD, "cublasDgemvStridedBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DgemvStridedFn>("cublas", "cublasDgemvStridedBatched", handle, trans, m, n, alpha, A, lda, strideA, x, incx, stridex, beta, y, incy, stridey, batchCount);
}

extern "C" cublasStatus_t cublasCgemvStridedBatched(cublasHandle_t handle, cublasOperation_t trans, int m, int n, const cuComplex* alpha, const cuComplex* A, int lda, long long strideA, const cuComplex* x, int incx, long long stridex, const cuComplex* beta, cuComplex* y, int incy, long long stridey, int batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGemvStrided(handle, NormalizeTrans(trans), m, n, alpha, A, lda, strideA, x, incx,
                          stridex, beta, y, incy, stridey, batchCount, Kind::kCplx32,
                          opencuda::cublas::kGemvFamC, "cublasCgemvStridedBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CgemvStridedFn>("cublas", "cublasCgemvStridedBatched", handle, trans, m, n, alpha, A, lda, strideA, x, incx, stridex, beta, y, incy, stridey, batchCount);
}

extern "C" cublasStatus_t cublasZgemvStridedBatched(cublasHandle_t handle, cublasOperation_t trans, int m, int n, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int lda, long long strideA, const cuDoubleComplex* x, int incx, long long stridex, const cuDoubleComplex* beta, cuDoubleComplex* y, int incy, long long stridey, int batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGemvStrided(handle, NormalizeTrans(trans), m, n, alpha, A, lda, strideA, x, incx,
                          stridex, beta, y, incy, stridey, batchCount, Kind::kZcplx64,
                          opencuda::cublas::kGemvFamZ, "cublasZgemvStridedBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZgemvStridedFn>("cublas", "cublasZgemvStridedBatched", handle, trans, m, n, alpha, A, lda, strideA, x, incx, stridex, beta, y, incy, stridey, batchCount);
}

// ════════════════════════════════════════════════════════════════════════════
// StridedBatched_64（4 个）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSgemvStridedBatched_64(cublasHandle_t handle, cublasOperation_t trans, int64_t m, int64_t n, const float* alpha, const float* A, int64_t lda, long long strideA, const float* x, int64_t incx, long long stridex, const float* beta, float* y, int64_t incy, long long stridey, int64_t batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGemvStrided(handle, NormalizeTrans(trans), m, n, alpha, A, lda, strideA, x, incx,
                          stridex, beta, y, incy, stridey, batchCount, Kind::kFp32,
                          opencuda::cublas::kGemvFamS, "cublasSgemvStridedBatched_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SgemvStrided64Fn>("cublas", "cublasSgemvStridedBatched_64", handle, trans, m, n, alpha, A, lda, strideA, x, incx, stridex, beta, y, incy, stridey, batchCount);
}

extern "C" cublasStatus_t cublasDgemvStridedBatched_64(cublasHandle_t handle, cublasOperation_t trans, int64_t m, int64_t n, const double* alpha, const double* A, int64_t lda, long long strideA, const double* x, int64_t incx, long long stridex, const double* beta, double* y, int64_t incy, long long stridey, int64_t batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGemvStrided(handle, NormalizeTrans(trans), m, n, alpha, A, lda, strideA, x, incx,
                          stridex, beta, y, incy, stridey, batchCount, Kind::kFp64,
                          opencuda::cublas::kGemvFamD, "cublasDgemvStridedBatched_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DgemvStrided64Fn>("cublas", "cublasDgemvStridedBatched_64", handle, trans, m, n, alpha, A, lda, strideA, x, incx, stridex, beta, y, incy, stridey, batchCount);
}

extern "C" cublasStatus_t cublasCgemvStridedBatched_64(cublasHandle_t handle, cublasOperation_t trans, int64_t m, int64_t n, const cuComplex* alpha, const cuComplex* A, int64_t lda, long long strideA, const cuComplex* x, int64_t incx, long long stridex, const cuComplex* beta, cuComplex* y, int64_t incy, long long stridey, int64_t batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGemvStrided(handle, NormalizeTrans(trans), m, n, alpha, A, lda, strideA, x, incx,
                          stridex, beta, y, incy, stridey, batchCount, Kind::kCplx32,
                          opencuda::cublas::kGemvFamC, "cublasCgemvStridedBatched_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CgemvStrided64Fn>("cublas", "cublasCgemvStridedBatched_64", handle, trans, m, n, alpha, A, lda, strideA, x, incx, stridex, beta, y, incy, stridey, batchCount);
}

extern "C" cublasStatus_t cublasZgemvStridedBatched_64(cublasHandle_t handle, cublasOperation_t trans, int64_t m, int64_t n, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int64_t lda, long long strideA, const cuDoubleComplex* x, int64_t incx, long long stridex, const cuDoubleComplex* beta, cuDoubleComplex* y, int64_t incy, long long stridey, int64_t batchCount) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGemvStrided(handle, NormalizeTrans(trans), m, n, alpha, A, lda, strideA, x, incx,
                          stridex, beta, y, incy, stridey, batchCount, Kind::kZcplx64,
                          opencuda::cublas::kGemvFamZ, "cublasZgemvStridedBatched_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZgemvStrided64Fn>("cublas", "cublasZgemvStridedBatched_64", handle, trans, m, n, alpha, A, lda, strideA, x, incx, stridex, beta, y, incy, stridey, batchCount);
}

// ════════════════════════════════════════════════════════════════════════════
// v1 legacy（4 个）—— 无 handle、char trans、alpha/beta 传值、默认流、void 返回。
// 准入失败 → 转发官方 v1（官方自己面对；官方 v1 毒化共享堆 → 单测不调官方 v1）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" void cublasSgemv(char trans, int m, int n, float alpha, const float* A, int lda, const float* x, int incx, float beta, float* y, int incy) {
  if (TryLocalGemvV1(NormalizeTransChar(trans), m, n, &alpha, A, lda, x, incx, &beta, y, incy,
                     Kind::kFp32, opencuda::cublas::kGemvFamS, "cublasSgemv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<SgemvV1Fn>("cublas", "cublasSgemv", trans, m, n, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" void cublasDgemv(char trans, int m, int n, double alpha, const double* A, int lda, const double* x, int incx, double beta, double* y, int incy) {
  if (TryLocalGemvV1(NormalizeTransChar(trans), m, n, &alpha, A, lda, x, incx, &beta, y, incy,
                     Kind::kFp64, opencuda::cublas::kGemvFamD, "cublasDgemv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<DgemvV1Fn>("cublas", "cublasDgemv", trans, m, n, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" void cublasCgemv(char trans, int m, int n, cuComplex alpha, const cuComplex* A, int lda, const cuComplex* x, int incx, cuComplex beta, cuComplex* y, int incy) {
  if (TryLocalGemvV1(NormalizeTransChar(trans), m, n, &alpha, A, lda, x, incx, &beta, y, incy,
                     Kind::kCplx32, opencuda::cublas::kGemvFamC, "cublasCgemv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<CgemvV1Fn>("cublas", "cublasCgemv", trans, m, n, alpha, A, lda, x, incx, beta, y, incy);
}

extern "C" void cublasZgemv(char trans, int m, int n, cuDoubleComplex alpha, const cuDoubleComplex* A, int lda, const cuDoubleComplex* x, int incx, cuDoubleComplex beta, cuDoubleComplex* y, int incy) {
  if (TryLocalGemvV1(NormalizeTransChar(trans), m, n, &alpha, A, lda, x, incx, &beta, y, incy,
                     Kind::kZcplx64, opencuda::cublas::kGemvFamZ, "cublasZgemv")) {
    return;
  }
  opencuda::forward::ForwardCallInLibrary<ZgemvV1Fn>("cublas", "cublasZgemv", trans, m, n, alpha, A, lda, x, incx, beta, y, incy);
}

// ── 对外观测钩子（opencuda_cublas_gemv_* → 被 cublas 产物 hook_patterns 导出；
//    零行为变化）──────────────────────────────────────────────────────────────

// gemv 族本地路径累计次数（四族之和）。
extern "C" unsigned long long opencuda_cublas_gemv_local_count(void) {
  opencuda::cublas::GemvStats& stats = opencuda::cublas::GemvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local;
}
// S 族本地路径累计次数（v1/v2/_64/Batched/Strided）。
extern "C" unsigned long long opencuda_cublas_gemv_s_local_count(void) {
  opencuda::cublas::GemvStats& stats = opencuda::cublas::GemvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.s_local;
}
// D 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_gemv_d_local_count(void) {
  opencuda::cublas::GemvStats& stats = opencuda::cublas::GemvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.d_local;
}
// C 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_gemv_c_local_count(void) {
  opencuda::cublas::GemvStats& stats = opencuda::cublas::GemvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.c_local;
}
// Z 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_gemv_z_local_count(void) {
  opencuda::cublas::GemvStats& stats = opencuda::cublas::GemvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.z_local;
}
// 某个准入拒绝原因的累计次数。reason 越界返回 0。
extern "C" unsigned long long opencuda_cublas_gemv_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kGemvRejectReasonCount) {
    return 0;
  }
  opencuda::cublas::GemvStats& stats = opencuda::cublas::GemvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}
// 一行摘要（「name=count;...;local=N」）。返回内部缓冲指针（调用方不得保存/跨线程）。
extern "C" const char* opencuda_cublas_gemv_reject_summary(void) {
  opencuda::cublas::GemvStats& stats = opencuda::cublas::GemvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}
// 清空全部准入计数与摘要（单测/差分每个用例开始前调用）。
extern "C" void opencuda_cublas_gemv_admit_reset_stats(void) {
  opencuda::cublas::GemvStats& stats = opencuda::cublas::GemvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kGemvRejectReasonCount; ++reason) {
    stats.reject[reason] = 0;
  }
  stats.local = 0;
  stats.s_local = 0;
  stats.d_local = 0;
  stats.c_local = 0;
  stats.z_local = 0;
  stats.summary.clear();
}