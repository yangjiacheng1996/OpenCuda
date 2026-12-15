// OpenCuda · cuBLAS · **tpttr/trttp 三角 packed↔full 转换族**
// （{S,D,C,Z}tpttr + {S,D,C,Z}trttp —— 8 个强定义）
//
// 任务：T-cublas-v1-l3-smallconv · SA-0136（阶段 3 批 12：tpttr/trttp 8 符号 W→T）
//
// ── 本文件负责的符号（full_surface W 行实核 8 个）──────────────────────────────
//
//   {S,D,C,Z}tpttr（4）+ {S,D,C,Z}trttp（4）。**无 v1 base、无 _v2/_v2_64 变体、
//   无 Xt、无 Batched**（full_surface 实核：只有这 8 个 base 名）。
//   转换族**无 alpha/beta**（纯搬运）→ pointer mode 面不存在（tpsv/dgmm 先例）。
//
// ── 语义与实现方式（全部 SA-0136 探针钉死，2026-12-15，~/sa0136/probe/）────────
//
//   **本地路径 = 新内核 tpttr_trttp_kernel.cu**（grid-stride 一元素一线程；
//   H0 packed 布局 —— SA-0134/0135 同款，本批 layout/roundtrip 探针独立重验）。
//   **packed 布局 H0**：L = 列主序下三角（列 j = rows j..n-1，
//   slot = i + j(2n-j-1)/2）；U = 列主序上三角（列 j = rows 0..j，
//   slot = j(j+1)/2 + i）。证据：layout 探针 4 类型 × 2 uplo × n{1,2,5} ×
//   lda{n,n+2}：H0 bad=0；竞争映射 H1（行主序）bad=10、swap（三角互换）bad=13。
//   **tpttr**：只写 uplo 三角；非 uplo 三角与 lda padding **原样保留**（sentinel
//   探针 other_same=全部 / padwrite=0）。**trttp**：只读 uplo 三角。
//   **逐位**：纯搬运无算术 → 产物 vs 官方逐位（SA-0135 标杆水位线）。
//   **round-trip**：trttp(tpttr(A)) uplo 三角 ≡ A；tpttr(trttp(p)) ≡ p
//   （8 组合 tri_diff=0 / p_same=1）。
//   **in-place**：官方支持 A==AP（inplace 探针 4 类型 bad=0）；本内核不表达混叠
//   → overlap 判据拒绝转发（忠实保持官方 in-place 行为；hybrid 正常面）。
//
//   **NULL**：handle → rc=1 不崩不毒化；AP/A 数据指针 → rc=0 但**毒化 create**
//   （null_* 探针 reclean=1）→ 绝不本地、绝不进共享套件；全部转发忠实。
//   **退化**：n=0 → rc=0 no-op；n<0 → rc=7（p2）；uplo=FULL/非法 → rc=7（p1）；
//   lda<n → rc=7（tpttr p5 / trttp p4 —— XERBLA param 逐族实证，不互推）。
//
// ── 准入（拒绝即计数 + 转发；原因枚举见 cublas_tpttr_trttp_stats.h）────────────
//
//   ① handle 非空（官方 NULL handle rc=1 不崩 —— null_handle 探针）
//   ② 指针非空（AP/A；官方 NULL 数据指针 rc=0 但毒化 create —— 转发忠实）
//   ③ uplo ∈ {L, U}（含 FULL=2/非法 → 官方 rc=7 XERBLA p1）
//   ④ 维度为正（n>0；n=0 官方 rc=0 no-op；n<0 官方 rc=7 p2）
//   ⑤ lda >= n（官方 rc=7：tpttr p5 / trttp p4）
//   ⑥ 维度 ≤ INT32_MAX 且 full 跨度 n·lda 与 packed 跨度 n(n+1)/2 ≤ INT32_MAX
//      （内核 int 索引 UB 防线）
//   ⑦ **无混叠**（AP 与 A 地址区间不重叠；重叠 → 转发保持官方 in-place 行为）
//   ⑧ stream 可解析（公开 getter）
//   **无指针模式检查**（无标量 → 指针模式无关；tpsv/dgmm 先例）。
//   无当前上下文（启动器 kGemmNoContext）→ 转发放行、**不计原因**（沿先例）；
//   **启动中途失败 → 绝不转发**（driver_launch 计数）。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D）：8 个符号全部由 libcublas.so.13 导出（full_surface 实核）；
// libcublasLt 不导出 → 库标识 = "cublas"。钩子 opencuda_cublas_{tpttr,trttp}_*
// 只出现在本产物（carriers hook_patterns ["opencuda_cublas_*"] 覆盖）。
//
// ── bdmm 四符号（同任务书 12 符号中的另外 4 个）────────────────────────────────
//
//   **不在本文件**：{S,D,C,Z}bdmm 无公开声明（cublas_api.h/cublas.h/cublas_v2.h
//   全头文件 grep 0 命中）、无公开文档、SA-0080 §3.6 已定性「无法证实」；本批
//   libffi 候选签名探针（gemm/band/nobeta/64 位等 7 形态 × 参数扫描）全部
//   XERBLA illegal / 段错误，**无一致解释** → 钉不死 → **EP 出口**：维持现有
//   名称级弱蹦床转发（forward_namestub.h，ABI 干净的唯一无签名方案），证据链
//   见 docs/reports/surface/SA-0136.md，交 PM 裁决。

#include <cublas_api.h>
#include <cuda.h>  // CUresult / CUstream / CUdeviceptr（不调用任何驱动的头文件函数）

#include <cstdint>

#include "forward/forward_dispatch.h"
#include "kernels/gemm_launcher.h"  // kGemmNoContext
#include "kernels/tpttr_trttp_launcher.h"
#include "libcudart/cublas/cublas_tpttr_trttp_stats.h"
#include "libcudart/cublas/cublas_typed_gemm_common.h"  // ResolveStream / MapDriverErrorToCublasStatus（只 include 不改）

namespace {

using opencuda::cublas::NoteTpttrTrttpLocal;
using opencuda::cublas::NoteTpttrTrttpReject;
using opencuda::kernels::TpttrProblem;
using opencuda::kernels::TrttpProblem;
using opencuda::kernels::TpttrTrttpType;

// 拒绝原因短名（枚举在 cublas_tpttr_trttp_stats.h；顺序 = 检查顺序）。
constexpr int kRNullHandle = opencuda::cublas::kTpttrTrttpRejectNullHandle;
constexpr int kRNullPointer = opencuda::cublas::kTpttrTrttpRejectNullPointer;
constexpr int kRUploInvalid = opencuda::cublas::kTpttrTrttpRejectUploInvalid;
constexpr int kRShapeNonPositive = opencuda::cublas::kTpttrTrttpRejectShapeNonPositive;
constexpr int kRLeadingDim = opencuda::cublas::kTpttrTrttpRejectLeadingDim;
constexpr int kRDimTooLarge = opencuda::cublas::kTpttrTrttpRejectDimTooLarge;
constexpr int kROverlap = opencuda::cublas::kTpttrTrttpRejectOverlap;
constexpr int kRStream = opencuda::cublas::kTpttrTrttpRejectStream;
constexpr int kRDriverLaunch = opencuda::cublas::kTpttrTrttpRejectDriverLaunch;

using opencuda::cublas::typedgemm::MapDriverErrorToCublasStatus;
using opencuda::cublas::typedgemm::ResolveStream;

// ── 8 个官方签名的显式 typedef（逐字对齐 cublas_api.h L5525-5551）──────────────
using StpttrFn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const float*, float*, int);
using DtpttrFn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const double*, double*, int);
using CtpttrFn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const cuComplex*, cuComplex*, int);
using ZtpttrFn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const cuDoubleComplex*, cuDoubleComplex*, int);
using StrttpFn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const float*, int, float*);
using DtrttpFn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const double*, int, double*);
using CtrttpFn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const cuComplex*, int, cuComplex*);
using ZtrttpFn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const cuDoubleComplex*, int, cuDoubleComplex*);

// ── 归一化（枚举 → 内核整数；-1 = 转发）────────────────────────────────────────
inline int NormalizeUplo(cublasFillMode_t uplo) {
  if (uplo == CUBLAS_FILL_MODE_LOWER) return 0;
  if (uplo == CUBLAS_FILL_MODE_UPPER) return 1;
  return -1;  // FULL=2 / 非法 → 官方 rc=7 XERBLA p1（uplo_full 探针）
}

// 维度上限：每参数 ≤ INT32_MAX 且跨度 ≤ INT32_MAX（内核 int 索引；跨度检查
// 让「每参数都合法但乘积超 int32」的组合也转发）。
constexpr int64_t kMaxDimension = 2147483647LL;

// 元素字节数（overlap 字节计算用）。
inline int64_t ElemSize(TpttrTrttpType t) {
  switch (t) {
    case TpttrTrttpType::kF32: return 4;
    case TpttrTrttpType::kF64: return 8;
    case TpttrTrttpType::kC32: return 8;
    case TpttrTrttpType::kZ64: return 16;
  }
  return 0;
}

// 本地启动收尾（tpsv/spmv 同款）：
//   kGemmNoContext → false（一批都没启动 → 上层转发放行，不计原因）；
//   0 / 其他       → true（计数 local；成功 SUCCESS / 失败映射、绝不转发）。
bool FinishTpttrTrttpLocal(int lrc, int op_fam, int type_fam, const char* symbol,
                           cublasStatus_t* status) {
  if (lrc == opencuda::kernels::kGemmNoContext) {
    return false;
  }
  NoteTpttrTrttpLocal(op_fam, type_fam);
  opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
  if (lrc == 0) {
    *status = CUBLAS_STATUS_SUCCESS;
    return true;
  }
  NoteTpttrTrttpReject(kRDriverLaunch);
  *status = MapDriverErrorToCublasStatus(lrc);
  return true;
}

// ── tpttr/trttp 本地核心（两操作共用准入链）────────────────────────────────────
// tpttr=true → AP packed → A full；false → A full → AP packed。
bool TryLocalTpttrTrttp(bool tpttr, cublasHandle_t handle, int uplo, int64_t n, int64_t lda,
                        const void* AP, void* A, TpttrTrttpType type, int op_fam, int type_fam,
                        const char* symbol, cublasStatus_t* status) {
  // ① handle 非空（官方 NULL handle rc=1 不崩 → 交给官方）。
  if (handle == nullptr) {
    NoteTpttrTrttpReject(kRNullHandle);
    return false;
  }
  // ② 指针非空（官方 NULL 数据指针 rc=0 但毒化 create → 交给官方，绝不本地）。
  if (AP == nullptr || A == nullptr) {
    NoteTpttrTrttpReject(kRNullPointer);
    return false;
  }
  // ③ uplo ∈ {L, U}（FULL/非法 → 官方 rc=7 XERBLA p1）。
  if (uplo < 0) {
    NoteTpttrTrttpReject(kRUploInvalid);
    return false;
  }
  // ④ 维度为正（n=0 官方 rc=0 no-op；n<0 官方 rc=7 p2 → 转发）。
  if (n <= 0) {
    NoteTpttrTrttpReject(kRShapeNonPositive);
    return false;
  }
  // ⑤ lda >= n（官方 rc=7：tpttr p5 / trttp p4 —— 逐族探针实证）。
  if (lda < n) {
    NoteTpttrTrttpReject(kRLeadingDim);
    return false;
  }
  // ⑥ 维度上限 + 跨度（内核 int 索引 UB 防线）。
  if (n > kMaxDimension || lda > kMaxDimension) {
    NoteTpttrTrttpReject(kRDimTooLarge);
    return false;
  }
  const int64_t full_elems = n * lda;     // n,lda ≤ INT32_MAX → ≤ 2^62，int64 安全
  const int64_t packed_elems = n * (n + 1) / 2;
  if (full_elems > kMaxDimension || packed_elems > kMaxDimension) {
    NoteTpttrTrttpReject(kRDimTooLarge);
    return false;
  }
  // ⑦ 混叠：AP 与 A 地址区间重叠 → 转发（官方支持 in-place —— 本内核不表达
  //    混叠；转发精确保持官方行为）。半开区间 [base, base+bytes)。
  {
    const int64_t es = ElemSize(type);
    const int64_t ap_bytes = packed_elems * es;  // ≤ 2^31 · 16 = 2^35，int64 安全
    const int64_t a_bytes = full_elems * es;
    const uintptr_t ap_addr = reinterpret_cast<uintptr_t>(AP);
    const uintptr_t a_addr = reinterpret_cast<uintptr_t>(A);
    const bool overlap = (ap_addr < a_addr + (uintptr_t)a_bytes) &&
                         (a_addr < ap_addr + (uintptr_t)ap_bytes);
    if (overlap) {
      NoteTpttrTrttpReject(kROverlap);
      return false;
    }
  }
  // ⑧ stream。⚠ 无指针模式检查（无标量 → 指针模式无关）。
  CUstream stream = nullptr;
  if (!ResolveStream(handle, &stream)) {
    NoteTpttrTrttpReject(kRStream);
    return false;
  }

  if (tpttr) {
    TpttrProblem p;
    p.ap = AP;
    p.a = A;
    p.n = static_cast<int>(n);
    p.lda = static_cast<int>(lda);
    p.uplo = uplo;
    p.stream = stream;
    const int lrc = opencuda::kernels::LaunchTpttr(type, p);
    return FinishTpttrTrttpLocal(lrc, op_fam, type_fam, symbol, status);
  }
  TrttpProblem p;
  p.a = A;
  p.ap = const_cast<void*>(AP);
  p.n = static_cast<int>(n);
  p.lda = static_cast<int>(lda);
  p.uplo = uplo;
  p.stream = stream;
  const int lrc = opencuda::kernels::LaunchTrttp(type, p);
  return FinishTpttrTrttpLocal(lrc, op_fam, type_fam, symbol, status);
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// tpttr（4 个）—— 强定义写在一行（gen_forwarders 自动剔除弱桩）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasStpttr(cublasHandle_t handle, cublasFillMode_t uplo, int n, const float* AP, float* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTpttrTrttp(true, handle, NormalizeUplo(uplo), n, lda, AP, A, TpttrTrttpType::kF32, opencuda::cublas::kTpttrTrttpOpTpttr, opencuda::cublas::kTpttrTrttpTS, "cublasStpttr", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<StpttrFn>("cublas", "cublasStpttr", handle, uplo, n, AP, A, lda);
}

extern "C" cublasStatus_t cublasDtpttr(cublasHandle_t handle, cublasFillMode_t uplo, int n, const double* AP, double* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTpttrTrttp(true, handle, NormalizeUplo(uplo), n, lda, AP, A, TpttrTrttpType::kF64, opencuda::cublas::kTpttrTrttpOpTpttr, opencuda::cublas::kTpttrTrttpTD, "cublasDtpttr", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DtpttrFn>("cublas", "cublasDtpttr", handle, uplo, n, AP, A, lda);
}

extern "C" cublasStatus_t cublasCtpttr(cublasHandle_t handle, cublasFillMode_t uplo, int n, const cuComplex* AP, cuComplex* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTpttrTrttp(true, handle, NormalizeUplo(uplo), n, lda, AP, A, TpttrTrttpType::kC32, opencuda::cublas::kTpttrTrttpOpTpttr, opencuda::cublas::kTpttrTrttpTC, "cublasCtpttr", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CtpttrFn>("cublas", "cublasCtpttr", handle, uplo, n, AP, A, lda);
}

extern "C" cublasStatus_t cublasZtpttr(cublasHandle_t handle, cublasFillMode_t uplo, int n, const cuDoubleComplex* AP, cuDoubleComplex* A, int lda) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTpttrTrttp(true, handle, NormalizeUplo(uplo), n, lda, AP, A, TpttrTrttpType::kZ64, opencuda::cublas::kTpttrTrttpOpTpttr, opencuda::cublas::kTpttrTrttpTZ, "cublasZtpttr", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZtpttrFn>("cublas", "cublasZtpttr", handle, uplo, n, AP, A, lda);
}

// ════════════════════════════════════════════════════════════════════════════
// trttp（4 个）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasStrttp(cublasHandle_t handle, cublasFillMode_t uplo, int n, const float* A, int lda, float* AP) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTpttrTrttp(false, handle, NormalizeUplo(uplo), n, lda, AP, const_cast<float*>(A), TpttrTrttpType::kF32, opencuda::cublas::kTpttrTrttpOpTrttp, opencuda::cublas::kTpttrTrttpTS, "cublasStrttp", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<StrttpFn>("cublas", "cublasStrttp", handle, uplo, n, A, lda, AP);
}

extern "C" cublasStatus_t cublasDtrttp(cublasHandle_t handle, cublasFillMode_t uplo, int n, const double* A, int lda, double* AP) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTpttrTrttp(false, handle, NormalizeUplo(uplo), n, lda, AP, const_cast<double*>(A), TpttrTrttpType::kF64, opencuda::cublas::kTpttrTrttpOpTrttp, opencuda::cublas::kTpttrTrttpTD, "cublasDtrttp", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DtrttpFn>("cublas", "cublasDtrttp", handle, uplo, n, A, lda, AP);
}

extern "C" cublasStatus_t cublasCtrttp(cublasHandle_t handle, cublasFillMode_t uplo, int n, const cuComplex* A, int lda, cuComplex* AP) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTpttrTrttp(false, handle, NormalizeUplo(uplo), n, lda, AP, const_cast<cuComplex*>(A), TpttrTrttpType::kC32, opencuda::cublas::kTpttrTrttpOpTrttp, opencuda::cublas::kTpttrTrttpTC, "cublasCtrttp", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CtrttpFn>("cublas", "cublasCtrttp", handle, uplo, n, A, lda, AP);
}

extern "C" cublasStatus_t cublasZtrttp(cublasHandle_t handle, cublasFillMode_t uplo, int n, const cuDoubleComplex* A, int lda, cuDoubleComplex* AP) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalTpttrTrttp(false, handle, NormalizeUplo(uplo), n, lda, AP, const_cast<cuDoubleComplex*>(A), TpttrTrttpType::kZ64, opencuda::cublas::kTpttrTrttpOpTrttp, opencuda::cublas::kTpttrTrttpTZ, "cublasZtrttp", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZtrttpFn>("cublas", "cublasZtrttp", handle, uplo, n, A, lda, AP);
}

// ── 对外观测钩子（opencuda_cublas_{tpttr,trttp}_* → 被 cublas 产物
//    hook_patterns 导出；零行为变化）。**惯例申报：两操作各自一套**，
//    共享 cublas_tpttr_trttp_stats.h 的同一计数体（reset 一次清两套）。──

// tpttr 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_tpttr_local_count(void) {
  opencuda::cublas::TpttrTrttpStats& stats = opencuda::cublas::TpttrTrttpStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.tpttr_local;
}
// tpttr S 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_tpttr_s_local_count(void) {
  opencuda::cublas::TpttrTrttpStats& stats = opencuda::cublas::TpttrTrttpStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.tpttr_s_local;
}
// tpttr D 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_tpttr_d_local_count(void) {
  opencuda::cublas::TpttrTrttpStats& stats = opencuda::cublas::TpttrTrttpStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.tpttr_d_local;
}
// tpttr C 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_tpttr_c_local_count(void) {
  opencuda::cublas::TpttrTrttpStats& stats = opencuda::cublas::TpttrTrttpStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.tpttr_c_local;
}
// tpttr Z 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_tpttr_z_local_count(void) {
  opencuda::cublas::TpttrTrttpStats& stats = opencuda::cublas::TpttrTrttpStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.tpttr_z_local;
}
// trttp 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_trttp_local_count(void) {
  opencuda::cublas::TpttrTrttpStats& stats = opencuda::cublas::TpttrTrttpStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.trttp_local;
}
// trttp S 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_trttp_s_local_count(void) {
  opencuda::cublas::TpttrTrttpStats& stats = opencuda::cublas::TpttrTrttpStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.trttp_s_local;
}
// trttp D 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_trttp_d_local_count(void) {
  opencuda::cublas::TpttrTrttpStats& stats = opencuda::cublas::TpttrTrttpStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.trttp_d_local;
}
// trttp C 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_trttp_c_local_count(void) {
  opencuda::cublas::TpttrTrttpStats& stats = opencuda::cublas::TpttrTrttpStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.trttp_c_local;
}
// trttp Z 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_trttp_z_local_count(void) {
  opencuda::cublas::TpttrTrttpStats& stats = opencuda::cublas::TpttrTrttpStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.trttp_z_local;
}
// 某个准入拒绝原因的累计次数（两操作共享枚举）。reason 越界返回 0。
extern "C" unsigned long long opencuda_cublas_tpttr_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kTpttrTrttpRejectReasonCount) {
    return 0;
  }
  opencuda::cublas::TpttrTrttpStats& stats = opencuda::cublas::TpttrTrttpStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}
// trttp 同款（共享同一计数体 —— 两钩子读数恒等，申报见 stats 头）。
extern "C" unsigned long long opencuda_cublas_trttp_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kTpttrTrttpRejectReasonCount) {
    return 0;
  }
  opencuda::cublas::TpttrTrttpStats& stats = opencuda::cublas::TpttrTrttpStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}
// 一行摘要（「name=count;...;tpttr_local=N;trttp_local=M」）。返回内部缓冲指针
// （调用方不得保存/跨线程）。
extern "C" const char* opencuda_cublas_tpttr_reject_summary(void) {
  opencuda::cublas::TpttrTrttpStats& stats = opencuda::cublas::TpttrTrttpStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}
// trttp 同款（共享同一摘要缓冲）。
extern "C" const char* opencuda_cublas_trttp_reject_summary(void) {
  opencuda::cublas::TpttrTrttpStats& stats = opencuda::cublas::TpttrTrttpStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}
// 清空全部准入计数与摘要（两操作一次清；单测/差分每个用例开始前调用）。
extern "C" void opencuda_cublas_tpttr_admit_reset_stats(void) {
  opencuda::cublas::TpttrTrttpStats& stats = opencuda::cublas::TpttrTrttpStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kTpttrTrttpRejectReasonCount; ++reason) {
    stats.reject[static_cast<size_t>(reason)] = 0;
  }
  stats.tpttr_local = 0;
  stats.tpttr_s_local = 0;
  stats.tpttr_d_local = 0;
  stats.tpttr_c_local = 0;
  stats.tpttr_z_local = 0;
  stats.trttp_local = 0;
  stats.trttp_s_local = 0;
  stats.trttp_d_local = 0;
  stats.trttp_c_local = 0;
  stats.trttp_z_local = 0;
  opencuda::cublas::RebuildTpttrTrttpSummaryLocked(&stats);
}
// trttp 同款（共享计数体 —— 任一套钩子 reset 都清两套；申报见 stats 头）。
extern "C" void opencuda_cublas_trttp_admit_reset_stats(void) {
  opencuda::cublas::TpttrTrttpStats& stats = opencuda::cublas::TpttrTrttpStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kTpttrTrttpRejectReasonCount; ++reason) {
    stats.reject[static_cast<size_t>(reason)] = 0;
  }
  stats.tpttr_local = 0;
  stats.tpttr_s_local = 0;
  stats.tpttr_d_local = 0;
  stats.tpttr_c_local = 0;
  stats.tpttr_z_local = 0;
  stats.trttp_local = 0;
  stats.trttp_s_local = 0;
  stats.trttp_d_local = 0;
  stats.trttp_c_local = 0;
  stats.trttp_z_local = 0;
  opencuda::cublas::RebuildTpttrTrttpSummaryLocked(&stats);
}
