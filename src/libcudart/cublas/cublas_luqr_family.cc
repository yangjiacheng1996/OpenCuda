// OpenCuda · cuBLAS · **LU/QR batched 族**（(S|D|C|Z){getrf,getri,getrs}Batched —— 12 个强定义）
//
// 任务：T-cublas-v1-lu-qr-batched · SA-0125（阶段 3 攻坚难尾第二批：LU/QR batched 12 符号 W→T）
//
// ── 本文件负责的符号（full_surface W 行实核 12 个）──────────────────────────────
//
//   (S|D|C|Z)getrfBatched（4）+ (S|D|C|Z)getriBatched（4）+ (S|D|C|Z)getrsBatched（4）。
//   **无 _v2/_v2_64 变体**（全 Surface 仅 Batched 名；cublas.h 无 v1 → 无 v1 毒化面）。
//   **batched 数组面**：Aarray/P/info/Carray/Barray/devIpiv 全设备指针/数组（文档实核）。
//
// ── 语义与实现方式（全部 SA-0125 探针钉死，2026-12-11，~/sa0125/probe/ + out/）──
//
//   **本地路径 = 新内核 lu_batched_kernel.cu**（12 入口；一矩阵一线程 grid-stride；
//   矩阵内串行递推 —— SA-0124 坑#6）。LU 格式 = LAPACK 原地（A 改写为 L\U；L 对角下
//   倍乘子 / U 对角上含对角）；P 1-based **总写**；pivot = **第一最大 |a|**（复数按模，
//   判别探针 min_pivot 钉死非实部/非 L1）；lda 只读写 n×n 块（padding 不动）。
//
//   **info 逐操作不一致（本批核心难点，文档 cuBLAS 13.4/12.9/11.3/9.2 + 实证双确认）**：
//     - getrf/getri：info = **设备** int 数组[batchSize]，逐矩阵（0 成功 / k 奇异 1-based）；
//       **内核写**（设备数组）。
//     - getrs：info = **host** int **标量**（只 info[0]；0 成功 / -j 第 j 参数非法）；
//       **本文件 host 写 *info=0**（内核不碰 info）。**device info → 官方段错误**
//       （min_getrs CONFIG=0/1/2 崩、CONFIG=4 host info 正确）—— 传设备 info 即调用方违文档。
//
//   **奇异**（准入**不**拒 —— 合法输入，官方也 rc=0）：getrf 停（部分 LU）+info=k；
//   getri rc=0+info=k+C=inf/nan；getrs rc=0+info=0+B=inf/nan（内核朴素除零 IEEE 复刻）。
//
//   **getri C==A 混叠**：官方支持（in-place 求逆，getri_alias relerr 同非混叠）；本地
//   Method B（逐列解 A·x=e_j）**非混叠安全**（混叠会覆写 A 的 LU → 后续列读坏）→
//   **混叠转发**（读回 Aarray+Carray 比对；窄准入，非 EP）。
//
//   **getrs trans**：N（A·X=B）/ T（A^T·X=B）/ C（A^H·X=B 共轭转置；实数 C=T）—— 内核
//   镜像已验证参照 RefSolveFromLu。B 原地（in/out）；A 只读。
//
//   **容差口径**（沿 SA-0124 trsv）：探针实测裕量（良态）fp32（S/C）getrf≤3.9e-7 /
//   getri≤1.4e-7 / getrs≤1.1e-7 → 单测容差 rtol=1e-5（≥25×）；fp64（D/Z）≤6e-16 →
//   rtol=1e-10（»1e5×）。复数对照必须容差（SA-0118 坑#2）；跨运行自洽 = 本地固定序
//   逐位一致（det 探针 5 进程逐位一致）。
//
// ── 准入（拒绝即计数 + 转发；原因枚举见 cublas_luqr_stats.h）────────────────────
//
//   ① handle 非空（官方 NULL handle rc=1 不崩）
//   ② n > 0（n=0 官方 rc=0 no-op；n<0 官方 rc=7）
//   ③ 前导维够（getrf/getri/getrs：lda≥n；getri 另 ldc≥n；getrs 另 ldb≥n；官方 rc=7）
//   ④ batchSize > 0（getrf/getri batchSize=0 官方 rc=0；getrs batchSize=0 官方 rc=13；
//      batchSize<0 官方 rc=7）
//   ⑤ 指针非空（Aarray/P/info；getri 另 Carray；getrs 另 devIpiv/Barray/info —— info 是
//      host 标量，仅判非空）
//   ⑥ getrs trans ∈ {N, T, C}（官方 rc=7 info=-1）
//   ⑦ getrs nrhs > 0（官方 nrhs=0 rc=0 no-op）
//   ⑧ stream 可解析（公开 getter）
//   ⑨ 设备指针数组读回校验（Aarray；getri 另 Carray；getrs 另 Barray）—— 无上下文 /
//      捕获中 / DtoH 失败 / 条目空指针 → 转发（沿 gemm_batched ReadDevicePtrArray 先例）
//   ⑩ getri 混叠检测（Carray[b]==Aarray[b] → 转发）
//   **无指针模式检查**（无标量 → 指针模式无关；沿 trmv/trsv 先例）。
//   无当前上下文（启动器 kGemmNoContext）→ 转发放行、**不计原因**（沿 SA-0117~0124 先例）；
//   **启动中途失败 → 绝不转发**（driver_launch 计数）。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D）：12 个符号全部由 libcublas.so.13 导出（full_surface 实核）；
// libcublasLt 不导出 → 库标识 = "cublas"。钩子 opencuda_cublas_luqr_* 只出现在
// 本产物（carriers hook_patterns ["opencuda_cublas_*"] 覆盖）。
//
// ── 签名陷阱与注释风格（SA-0097/0105/0111~0124 同款纪律）──────────────────────
//
//   * 兜底转发一律**显式 typedef**（12 个 Fn 手写，逐字对齐 cublas_api.h）；
//   * gen_forwarders.py 按「行首完整定义形态」扫强定义 → 强定义**签名写在一行里**，
//     且本文件只用 // 行注释、注释里不写任何符号的完整定义形态；
//   * 本族无 v1 base（cublas.h 无 getrf/getri/getrs）→ 无 _v2 兼容宏问题。

#include <cublas_api.h>
#include <cuda.h>  // CUresult / CUstream / CUdeviceptr（不调用任何驱动的头文件函数）

#include <cstdint>
#include <vector>

#include "forward/forward_dispatch.h"
#include "kernels/gemm_launcher.h"  // kGemmNoContext
#include "kernels/lu_batched_launcher.h"
#include "libcudart/cublas/cublas_luqr_stats.h"
#include "libcudart/cublas/cublas_typed_gemm_common.h"  // ResolveStream / MapDriverErrorToCublasStatus / ReadDevicePtrArray（只 include 不改）

namespace {

using opencuda::cublas::NoteLuqrLocal;
using opencuda::cublas::NoteLuqrReject;
using opencuda::kernels::LuGetrfProblem;
using opencuda::kernels::LuGetriProblem;
using opencuda::kernels::LuGetrsProblem;
using opencuda::kernels::LuqrType;

// 拒绝原因短名（枚举在 cublas_luqr_stats.h；顺序 = 检查顺序）。
constexpr int kRNullHandle = opencuda::cublas::kLuqrRejectNullHandle;
constexpr int kRShapeNonPositive = opencuda::cublas::kLuqrRejectShapeNonPositive;
constexpr int kRLeadingDim = opencuda::cublas::kLuqrRejectLeadingDim;
constexpr int kRBatchNonPositive = opencuda::cublas::kLuqrRejectBatchNonPositive;
constexpr int kRNullPointer = opencuda::cublas::kLuqrRejectNullPointer;
constexpr int kRTransInvalid = opencuda::cublas::kLuqrRejectTransInvalid;
constexpr int kRNrhsNonPositive = opencuda::cublas::kLuqrRejectNrhsNonPositive;
constexpr int kRStream = opencuda::cublas::kLuqrRejectStream;
constexpr int kRDeviceArray = opencuda::cublas::kLuqrRejectDeviceArray;
constexpr int kRAliasing = opencuda::cublas::kLuqrRejectAliasing;
constexpr int kRDriverLaunch = opencuda::cublas::kLuqrRejectDriverLaunch;

using opencuda::cublas::typedgemm::MapDriverErrorToCublasStatus;
using opencuda::cublas::typedgemm::ReadDevicePtrArray;
using opencuda::cublas::typedgemm::ResolveStream;

// ── 12 个官方签名的显式 typedef（逐字对齐 cublas_api.h）──────────────────────────
// getrf（4）：(handle, n, A[], lda, P, info, batchSize)。A[] = float* const*（原地可写）。
using SgetrfBatchedFn = cublasStatus_t (*)(cublasHandle_t, int, float* const*, int, int*, int*, int);
using DgetrfBatchedFn = cublasStatus_t (*)(cublasHandle_t, int, double* const*, int, int*, int*, int);
using CgetrfBatchedFn = cublasStatus_t (*)(cublasHandle_t, int, cuComplex* const*, int, int*, int*, int);
using ZgetrfBatchedFn = cublasStatus_t (*)(cublasHandle_t, int, cuDoubleComplex* const*, int, int*, int*, int);
// getri（4）：(handle, n, A[], lda, P, C[], ldc, info, batchSize)。A[] const（只读）；C[] 可写。
using SgetriBatchedFn = cublasStatus_t (*)(cublasHandle_t, int, const float* const*, int, const int*, float* const*, int, int*, int);
using DgetriBatchedFn = cublasStatus_t (*)(cublasHandle_t, int, const double* const*, int, const int*, double* const*, int, int*, int);
using CgetriBatchedFn = cublasStatus_t (*)(cublasHandle_t, int, const cuComplex* const*, int, const int*, cuComplex* const*, int, int*, int);
using ZgetriBatchedFn = cublasStatus_t (*)(cublasHandle_t, int, const cuDoubleComplex* const*, int, const int*, cuDoubleComplex* const*, int, int*, int);
// getrs（4）：(handle, trans, n, nrhs, Aarray[], lda, devIpiv, Barray[], ldb, info, batchSize)。
using SgetrsBatchedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, const float* const*, int, const int*, float* const*, int, int*, int);
using DgetrsBatchedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, const double* const*, int, const int*, double* const*, int, int*, int);
using CgetrsBatchedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, const cuComplex* const*, int, const int*, cuComplex* const*, int, int*, int);
using ZgetrsBatchedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, const cuDoubleComplex* const*, int, const int*, cuDoubleComplex* const*, int, int*, int);

// trans 归一化（枚举 → 内核整数；-1 = 转发）。
inline int NormalizeTrans(cublasOperation_t trans) {
  if (trans == CUBLAS_OP_N) return 0;
  if (trans == CUBLAS_OP_T) return 1;
  if (trans == CUBLAS_OP_C) return 2;  // 共轭转置 —— 本地支持（内核表达共轭）。
  return -1;
}

// 本地启动收尾（getrf/getri）：
//   kGemmNoContext → false（一批都没启动 → 上层转发放行，不计原因）；
//   0 / 其他       → true（计数 local；成功 SUCCESS / 失败映射、绝不转发）。
bool FinishLuqrLocal(int lrc, int type_fam, const char* symbol, cublasStatus_t* status) {
  if (lrc == opencuda::kernels::kGemmNoContext) {
    return false;
  }
  NoteLuqrLocal(type_fam);
  opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
  if (lrc == 0) {
    *status = CUBLAS_STATUS_SUCCESS;
    return true;
  }
  NoteLuqrReject(kRDriverLaunch);
  *status = MapDriverErrorToCublasStatus(lrc);
  return true;
}

// ── getrf 本地核心 ─────────────────────────────────────────────────────────────
// 准入 ①②③(lda)④⑤(Aarray/P/info)⑧⑨(读回 Aarray) → 启动。info 设备数组（内核写）。
bool TryLocalGetrf(cublasHandle_t handle, int n, const void* Aarray, int lda, void* Parray,
                   void* infoArray, int batchSize, LuqrType type, int type_fam,
                   const char* symbol, cublasStatus_t* status) {
  if (handle == nullptr) { NoteLuqrReject(kRNullHandle); return false; }
  if (n <= 0) { NoteLuqrReject(kRShapeNonPositive); return false; }
  if (lda < n) { NoteLuqrReject(kRLeadingDim); return false; }
  if (batchSize <= 0) { NoteLuqrReject(kRBatchNonPositive); return false; }
  if (Aarray == nullptr || Parray == nullptr || infoArray == nullptr) {
    NoteLuqrReject(kRNullPointer);
    return false;
  }
  CUstream stream = nullptr;
  if (!ResolveStream(handle, &stream)) { NoteLuqrReject(kRStream); return false; }
  // 读回 Aarray 校验（条目非空；无上下文/捕获/DtoH 失败 → 转发）。
  std::vector<void*> a_entries;
  if (!ReadDevicePtrArray(Aarray, batchSize, &a_entries, stream)) {
    NoteLuqrReject(kRDeviceArray);
    return false;
  }
  LuGetrfProblem p;
  p.a_array = Aarray;
  p.p_array = Parray;
  p.info_array = infoArray;
  p.n = n;
  p.lda = lda;
  p.batch_size = batchSize;
  p.stream = stream;
  const int lrc = opencuda::kernels::LaunchLuGetrf(type, p);
  return FinishLuqrLocal(lrc, type_fam, symbol, status);
}

// ── getri 本地核心 ─────────────────────────────────────────────────────────────
// 准入 ①②③(lda,ldc)④⑤(Aarray/P/Carray/info)⑧⑨(读回 Aarray+Carray)⑩(混叠) → 启动。
bool TryLocalGetri(cublasHandle_t handle, int n, const void* Aarray, int lda, const void* Parray,
                   const void* Carray, int ldc, void* infoArray, int batchSize, LuqrType type,
                   int type_fam, const char* symbol, cublasStatus_t* status) {
  if (handle == nullptr) { NoteLuqrReject(kRNullHandle); return false; }
  if (n <= 0) { NoteLuqrReject(kRShapeNonPositive); return false; }
  if (lda < n || ldc < n) { NoteLuqrReject(kRLeadingDim); return false; }
  if (batchSize <= 0) { NoteLuqrReject(kRBatchNonPositive); return false; }
  if (Aarray == nullptr || Parray == nullptr || Carray == nullptr || infoArray == nullptr) {
    NoteLuqrReject(kRNullPointer);
    return false;
  }
  CUstream stream = nullptr;
  if (!ResolveStream(handle, &stream)) { NoteLuqrReject(kRStream); return false; }
  std::vector<void*> a_entries, c_entries;
  if (!ReadDevicePtrArray(Aarray, batchSize, &a_entries, stream) ||
      !ReadDevicePtrArray(Carray, batchSize, &c_entries, stream)) {
    NoteLuqrReject(kRDeviceArray);
    return false;
  }
  // 混叠检测：任一 Carray[b]==Aarray[b] → 转发（官方支持 in-place；本地 Method B 非混叠安全）。
  for (int b = 0; b < batchSize; ++b) {
    if (a_entries[static_cast<size_t>(b)] == c_entries[static_cast<size_t>(b)]) {
      NoteLuqrReject(kRAliasing);
      return false;
    }
  }
  LuGetriProblem p;
  p.a_array = Aarray;
  p.p_array = Parray;
  p.c_array = Carray;
  p.info_array = infoArray;
  p.n = n;
  p.lda = lda;
  p.ldc = ldc;
  p.batch_size = batchSize;
  p.stream = stream;
  const int lrc = opencuda::kernels::LaunchLuGetri(type, p);
  return FinishLuqrLocal(lrc, type_fam, symbol, status);
}

// ── getrs 本地核心 ─────────────────────────────────────────────────────────────
// 准入 ①②③(lda,ldb)④⑤(Aarray/devIpiv/Barray/info)⑥(trans)⑦(nrhs)⑧⑨(读回 Aarray+Barray)
// → 启动 → **host 写 *info=0**（getrs info = host 标量；内核不碰）。
bool TryLocalGetrs(cublasHandle_t handle, int trans, int n, int nrhs, const void* Aarray, int lda,
                   const void* devIpiv, const void* Barray, int ldb, int* info, int batchSize,
                   LuqrType type, int type_fam, const char* symbol, cublasStatus_t* status) {
  if (handle == nullptr) { NoteLuqrReject(kRNullHandle); return false; }
  if (n <= 0) { NoteLuqrReject(kRShapeNonPositive); return false; }
  if (lda < n || ldb < n) { NoteLuqrReject(kRLeadingDim); return false; }
  if (batchSize <= 0) { NoteLuqrReject(kRBatchNonPositive); return false; }
  if (Aarray == nullptr || devIpiv == nullptr || Barray == nullptr || info == nullptr) {
    NoteLuqrReject(kRNullPointer);
    return false;
  }
  if (trans < 0) { NoteLuqrReject(kRTransInvalid); return false; }
  if (nrhs <= 0) { NoteLuqrReject(kRNrhsNonPositive); return false; }
  CUstream stream = nullptr;
  if (!ResolveStream(handle, &stream)) { NoteLuqrReject(kRStream); return false; }
  std::vector<void*> a_entries, b_entries;
  if (!ReadDevicePtrArray(Aarray, batchSize, &a_entries, stream) ||
      !ReadDevicePtrArray(Barray, batchSize, &b_entries, stream)) {
    NoteLuqrReject(kRDeviceArray);
    return false;
  }
  LuGetrsProblem p;
  p.a_array = Aarray;
  p.p_array = devIpiv;
  p.b_array = Barray;
  p.trans = trans;
  p.n = n;
  p.nrhs = nrhs;
  p.lda = lda;
  p.ldb = ldb;
  p.batch_size = batchSize;
  p.stream = stream;
  const int lrc = opencuda::kernels::LaunchLuGetrs(type, p);
  const bool done = FinishLuqrLocal(lrc, type_fam, symbol, status);
  // getrs info = host 标量：本地成功 → host 写 *info=0（内核不碰 info）。
  if (done && *status == CUBLAS_STATUS_SUCCESS) {
    *info = 0;
  }
  return done;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// getrfBatched（4 个）—— 强定义签名写在一行（gen_forwarders 自动剔除弱桩）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSgetrfBatched(cublasHandle_t handle, int n, float* const Aarray[], int lda, int* Parray, int* infoArray, int batchSize) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGetrf(handle, n, reinterpret_cast<const void*>(Aarray), lda, Parray, infoArray, batchSize, LuqrType::kF32, opencuda::cublas::kLuqrTS, "cublasSgetrfBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SgetrfBatchedFn>("cublas", "cublasSgetrfBatched", handle, n, Aarray, lda, Parray, infoArray, batchSize);
}

extern "C" cublasStatus_t cublasDgetrfBatched(cublasHandle_t handle, int n, double* const Aarray[], int lda, int* Parray, int* infoArray, int batchSize) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGetrf(handle, n, reinterpret_cast<const void*>(Aarray), lda, Parray, infoArray, batchSize, LuqrType::kF64, opencuda::cublas::kLuqrTD, "cublasDgetrfBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DgetrfBatchedFn>("cublas", "cublasDgetrfBatched", handle, n, Aarray, lda, Parray, infoArray, batchSize);
}

extern "C" cublasStatus_t cublasCgetrfBatched(cublasHandle_t handle, int n, cuComplex* const Aarray[], int lda, int* Parray, int* infoArray, int batchSize) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGetrf(handle, n, reinterpret_cast<const void*>(Aarray), lda, Parray, infoArray, batchSize, LuqrType::kC32, opencuda::cublas::kLuqrTC, "cublasCgetrfBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CgetrfBatchedFn>("cublas", "cublasCgetrfBatched", handle, n, Aarray, lda, Parray, infoArray, batchSize);
}

extern "C" cublasStatus_t cublasZgetrfBatched(cublasHandle_t handle, int n, cuDoubleComplex* const Aarray[], int lda, int* Parray, int* infoArray, int batchSize) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGetrf(handle, n, reinterpret_cast<const void*>(Aarray), lda, Parray, infoArray, batchSize, LuqrType::kZ64, opencuda::cublas::kLuqrTZ, "cublasZgetrfBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZgetrfBatchedFn>("cublas", "cublasZgetrfBatched", handle, n, Aarray, lda, Parray, infoArray, batchSize);
}

// ════════════════════════════════════════════════════════════════════════════
// getriBatched（4 个）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSgetriBatched(cublasHandle_t handle, int n, const float* const Aarray[], int lda, const int* Parray, float* const Carray[], int ldc, int* infoArray, int batchSize) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGetri(handle, n, reinterpret_cast<const void*>(Aarray), lda, reinterpret_cast<const void*>(Parray), reinterpret_cast<const void*>(Carray), ldc, infoArray, batchSize, LuqrType::kF32, opencuda::cublas::kLuqrTS, "cublasSgetriBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SgetriBatchedFn>("cublas", "cublasSgetriBatched", handle, n, Aarray, lda, Parray, Carray, ldc, infoArray, batchSize);
}

extern "C" cublasStatus_t cublasDgetriBatched(cublasHandle_t handle, int n, const double* const Aarray[], int lda, const int* Parray, double* const Carray[], int ldc, int* infoArray, int batchSize) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGetri(handle, n, reinterpret_cast<const void*>(Aarray), lda, reinterpret_cast<const void*>(Parray), reinterpret_cast<const void*>(Carray), ldc, infoArray, batchSize, LuqrType::kF64, opencuda::cublas::kLuqrTD, "cublasDgetriBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DgetriBatchedFn>("cublas", "cublasDgetriBatched", handle, n, Aarray, lda, Parray, Carray, ldc, infoArray, batchSize);
}

extern "C" cublasStatus_t cublasCgetriBatched(cublasHandle_t handle, int n, const cuComplex* const Aarray[], int lda, const int* Parray, cuComplex* const Carray[], int ldc, int* infoArray, int batchSize) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGetri(handle, n, reinterpret_cast<const void*>(Aarray), lda, reinterpret_cast<const void*>(Parray), reinterpret_cast<const void*>(Carray), ldc, infoArray, batchSize, LuqrType::kC32, opencuda::cublas::kLuqrTC, "cublasCgetriBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CgetriBatchedFn>("cublas", "cublasCgetriBatched", handle, n, Aarray, lda, Parray, Carray, ldc, infoArray, batchSize);
}

extern "C" cublasStatus_t cublasZgetriBatched(cublasHandle_t handle, int n, const cuDoubleComplex* const Aarray[], int lda, const int* Parray, cuDoubleComplex* const Carray[], int ldc, int* infoArray, int batchSize) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGetri(handle, n, reinterpret_cast<const void*>(Aarray), lda, reinterpret_cast<const void*>(Parray), reinterpret_cast<const void*>(Carray), ldc, infoArray, batchSize, LuqrType::kZ64, opencuda::cublas::kLuqrTZ, "cublasZgetriBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZgetriBatchedFn>("cublas", "cublasZgetriBatched", handle, n, Aarray, lda, Parray, Carray, ldc, infoArray, batchSize);
}

// ════════════════════════════════════════════════════════════════════════════
// getrsBatched（4 个）—— info 是 host 标量（本地成功 host 写 *info=0）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSgetrsBatched(cublasHandle_t handle, cublasOperation_t trans, int n, int nrhs, const float* const Aarray[], int lda, const int* devIpiv, float* const Barray[], int ldb, int* info, int batchSize) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGetrs(handle, NormalizeTrans(trans), n, nrhs, reinterpret_cast<const void*>(Aarray), lda, reinterpret_cast<const void*>(devIpiv), reinterpret_cast<const void*>(Barray), ldb, info, batchSize, LuqrType::kF32, opencuda::cublas::kLuqrTS, "cublasSgetrsBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SgetrsBatchedFn>("cublas", "cublasSgetrsBatched", handle, trans, n, nrhs, Aarray, lda, devIpiv, Barray, ldb, info, batchSize);
}

extern "C" cublasStatus_t cublasDgetrsBatched(cublasHandle_t handle, cublasOperation_t trans, int n, int nrhs, const double* const Aarray[], int lda, const int* devIpiv, double* const Barray[], int ldb, int* info, int batchSize) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGetrs(handle, NormalizeTrans(trans), n, nrhs, reinterpret_cast<const void*>(Aarray), lda, reinterpret_cast<const void*>(devIpiv), reinterpret_cast<const void*>(Barray), ldb, info, batchSize, LuqrType::kF64, opencuda::cublas::kLuqrTD, "cublasDgetrsBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DgetrsBatchedFn>("cublas", "cublasDgetrsBatched", handle, trans, n, nrhs, Aarray, lda, devIpiv, Barray, ldb, info, batchSize);
}

extern "C" cublasStatus_t cublasCgetrsBatched(cublasHandle_t handle, cublasOperation_t trans, int n, int nrhs, const cuComplex* const Aarray[], int lda, const int* devIpiv, cuComplex* const Barray[], int ldb, int* info, int batchSize) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGetrs(handle, NormalizeTrans(trans), n, nrhs, reinterpret_cast<const void*>(Aarray), lda, reinterpret_cast<const void*>(devIpiv), reinterpret_cast<const void*>(Barray), ldb, info, batchSize, LuqrType::kC32, opencuda::cublas::kLuqrTC, "cublasCgetrsBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CgetrsBatchedFn>("cublas", "cublasCgetrsBatched", handle, trans, n, nrhs, Aarray, lda, devIpiv, Barray, ldb, info, batchSize);
}

extern "C" cublasStatus_t cublasZgetrsBatched(cublasHandle_t handle, cublasOperation_t trans, int n, int nrhs, const cuDoubleComplex* const Aarray[], int lda, const int* devIpiv, cuDoubleComplex* const Barray[], int ldb, int* info, int batchSize) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGetrs(handle, NormalizeTrans(trans), n, nrhs, reinterpret_cast<const void*>(Aarray), lda, reinterpret_cast<const void*>(devIpiv), reinterpret_cast<const void*>(Barray), ldb, info, batchSize, LuqrType::kZ64, opencuda::cublas::kLuqrTZ, "cublasZgetrsBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZgetrsBatchedFn>("cublas", "cublasZgetrsBatched", handle, trans, n, nrhs, Aarray, lda, devIpiv, Barray, ldb, info, batchSize);
}

// ── 对外观测钩子（opencuda_cublas_luqr_* → 被 cublas 产物 hook_patterns
//    导出；零行为变化）──────────────────────────────────────────────────────────

// LU/QR batched 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_luqr_local_count(void) {
  opencuda::cublas::LuqrStats& stats = opencuda::cublas::LuqrStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local;
}
// S 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_luqr_s_local_count(void) {
  opencuda::cublas::LuqrStats& stats = opencuda::cublas::LuqrStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.s_local;
}
// D 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_luqr_d_local_count(void) {
  opencuda::cublas::LuqrStats& stats = opencuda::cublas::LuqrStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.d_local;
}
// C 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_luqr_c_local_count(void) {
  opencuda::cublas::LuqrStats& stats = opencuda::cublas::LuqrStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.c_local;
}
// Z 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_luqr_z_local_count(void) {
  opencuda::cublas::LuqrStats& stats = opencuda::cublas::LuqrStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.z_local;
}
// 某个准入拒绝原因的累计次数。reason 越界返回 0。
extern "C" unsigned long long opencuda_cublas_luqr_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kLuqrRejectReasonCount) {
    return 0;
  }
  opencuda::cublas::LuqrStats& stats = opencuda::cublas::LuqrStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}
// 一行摘要（「name=count;...;local=N」）。返回内部缓冲指针（调用方不得保存/跨线程）。
extern "C" const char* opencuda_cublas_luqr_reject_summary(void) {
  opencuda::cublas::LuqrStats& stats = opencuda::cublas::LuqrStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}
// 清空全部准入计数与摘要（单测/差分每个用例开始前调用）。
extern "C" void opencuda_cublas_luqr_admit_reset_stats(void) {
  opencuda::cublas::LuqrStats& stats = opencuda::cublas::LuqrStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kLuqrRejectReasonCount; ++reason) {
    stats.reject[static_cast<size_t>(reason)] = 0;
  }
  stats.local = 0;
  stats.s_local = 0;
  stats.d_local = 0;
  stats.c_local = 0;
  stats.z_local = 0;
  stats.summary.clear();
}