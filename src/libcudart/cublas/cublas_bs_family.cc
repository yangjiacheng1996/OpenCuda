// OpenCuda · cuBLAS · **batched solvers 族**（(S|D|C|Z){gels,geqrf,matinv}Batched —— 10 T + 2 EP）
//
// 任务：T-cublas-v1-l3-batched-solvers · SA-0133（阶段 3 批 9：12 符号）
//
// ── 本文件负责的符号（full_surface W 行实核 12 个；逐符号分类）──────────────────
//
//   **本地（T，10 个强定义）**：
//     (S|D)geqrfBatched（2）+ (S|D|C|Z)gelsBatched（4）+ (S|D|C|Z)matinvBatched（4）。
//   **EP（转发 + 证据注记，2 个 —— 无强定义，弱桩保留）**：
//     (C|Z)geqrfBatched —— 复数 Householder 约定未完全钉死：官方 step0 = kRealSignBeta
//     （beta=-sign(Re alpha)·r 实数 beta；cplx_22 beta/tau/v 三要素逐位匹配）但 step≥1
//     与 kPhaseBeta/kRealSignBeta 两种候选参照都分歧（cplx_33 dRS 1e-3..O(1)），且跳步
//     tau 行为 2×2（tau≠0 而 A 不动）/3×3（beta 翻号写入）不一致 —— 值级无法忠实复现，
//     也无法宣称「我们更正确」可进差分（~/sa0133/out/ + micro3 实证，2026-12-15）。
//
// ── 语义与实现方式（全部 SA-0133 探针钉死，~/sa0133/probe/ + out/）──────────────
//
//   **本地路径 = 新内核 bs_batched_kernel.cu**（10 入口；一矩阵一线程 grid-stride；
//   矩阵内串行递推 —— SA-0124 坑#6）。
//
//   **geqrf（S/D）**：Householder QR 原地（A → R 上三角 + v 下三角）+ tau 设备向量输出
//   （长度 k=min(m,n)，逐元素含跳过 0）。约定 = LAPACK：beta=-sign(alpha)·r（sign(0)=+1）；
//   xnorm2==0 → 跳过（tau=0、列不动、不翻号）。**info = host 标量**（内核不碰，本文件
//   host 写 *info=0；device info → 官方段错误 —— ishape_geqrf_dev，SA-0125 getrs 同款）。
//   实证：htol_S 2.4e-7 / htol_D 4.4e-16 / d42_exact（tall 真 batch=2）2.2e-16 /
//   pad_exact（lda>m）0.0 + NaN padding 逐位保留 / zerocol（零列 tau=0 列不动）。
//   **m<n（wide）官方堆损坏崩溃**（geqrf_S_24 abort）→ 准入转发（忠实）。
//
//   **gels（全 4 类型）**：min‖C−A·X‖（m≥n；trans 只 N）。A 原地 QR；C 原地 in/out
//   （前 n 行 = 解；尾行 n..m-1 = Q^H·B 对应行 —— 官方尾行被改写非原样非清零实证）；
//   devInfo 设备 int[batchSize]（R(i,i)==0 精确零 → i+1 否则 0；**可选**，NULL 合法）。
//   **info = host 标量**（本文件写 *info=0）。解 = 真最小二乘（官方 sol_err 全 fp 档：
//   S 5.1e-8 / D 5.6e-17 / C 1.4e-7 / Z 8.3e-17；一致系统精确解）—— 满秩最小二乘解唯一
//   → **复数解也匹配官方（与 QR 约定无关）**；**复数 A_after 与官方约定分歧**（step≥1，
//   同 geqrf C/Z EP 原因）→ 申报差异面（解是主输出）。
//   **nrhs=0 官方段错误**（gels_nrhs0）→ 准入转发（忠实）。**m<n / trans≠N 官方 rc=15**
//   → 准入转发。**NULL Aarray/条目 官方 rc=14**（≠ geqrf/matinv 的 rc=0 —— 逐操作
//   不一致再证）→ 准入转发。**devInfoArray=host 指针 官方 rc=14 + C 清零** → 转发。
//
//   **matinv（全 4 类型）**：求逆。≟ getri∘getrf 值级判别：数学相等（maxdiff 1.1e-16
//   fp64 / 非逐位 —— minv_chain）→ 本地 = 部分主元 LU（第一最大 |a|，平手取第一，镜像
//   getrf）+ Method-B 逐列求逆。**A 只读**（官方 A_survives=1）→ 内核栈 LU 副本
//   （n≤32 准入保证）。**info = 设备数组**[batchSize]（内核写；getrf 风格：第一零主元列
//   k → k+1 停止分解）—— **与 geqrf/gels 的 host 标量不同**（逐操作不一致病灶第三证）。
//   **n>32 官方 rc=7**（minv_n33；文档「doesn't work if n>32」）→ 准入转发。
//   **奇异 Ainv 值 = 文档未指定面**（官方有限值 ≠ getri 的 inf/nan；我们 = 朴素除零）→
//   申报：奇异只比 rc+info。**Ainv==A 混叠文档 UB** → 准入转发（窄准入）。
//
//   **容差口径**（探针标定，逐操作）：geqrf fp32 ≤2.4e-7 / fp64 ≤4.4e-16；gels（解）
//   fp32 ≤1.4e-7 / fp64 ≤8.3e-17；matinv fp32 ≤7.0e-8 / fp64 ≤1.2e-16 → 单测
//   rtol=1e-5（fp32，≥41×）/ 1e-10（fp64，»1e5×）。不追求 bitwise（§7.3）；
//   复数对照必须容差（SA-0118 坑#2）；跨运行自洽 = 本地固定序逐位一致（geqrf_det）。
//
// ── 准入（拒绝即计数 + 转发；原因枚举见 cublas_bs_stats.h）──────────────────────
//
//   ① handle 非空（官方 NULL handle rc=1 不崩）
//   ② m/n/nrhs > 0（geqrf m=0/n=0 官方 rc=0 no-op；负值 rc=7；gels nrhs=0 官方崩）
//   ③ 前导维够（geqrf/gels：lda≥max(1,m)、gels 另 ldc≥max(1,m)；matinv：lda≥n、
//      lda_inv≥n；官方 rc=7）
//   ④ batchSize > 0（三操作均官方 rc=0 no-op；负值 rc=7）
//   ⑤ 指针非空（geqrf：Aarray/TauArray/info；gels：Aarray/Carray/info —— devInfoArray
//      **可选**；matinv：Aarray/AinvArray/info。官方：geqrf/matinv NULL rc=0；gels
//      NULL rc=14 —— 逐操作不一致，全转发）
//   ⑥ gels trans == CUBLAS_OP_N（官方 rc=15）
//   ⑦ 形态支持（gels m≥n —— 官方 rc=15；matinv n≤32 —— 官方 rc=7；geqrf m≥n ——
//      官方 wide 堆损坏崩溃 → 忠实转发）
//   ⑧ stream 可解析（公开 getter）
//   ⑨ 设备指针数组读回校验（Aarray + TauArray/Carray/AinvArray；devInfoArray 非空时）
//      —— 无上下文 / 捕获中 / DtoH 失败 / 条目空指针 → 转发（沿 gemm_batched 先例）
//   ⑩ 混叠检测（gels Aarray[b]==Carray[b]；matinv Aarray[b]==AinvArray[b] —— 文档 UB
//      → 转发，窄准入非 EP）
//   **无指针模式检查**（无数值标量 → 指针模式无关；沿 trmv/trsv/luqr 先例）。
//   无当前上下文（启动器 kGemmNoContext）→ 转发放行、**不计原因**（沿 SA-0117~0132 先例）；
//   **启动中途失败 → 绝不转发**（driver_launch 计数）。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D）：12 个符号全部由 libcublas.so.13 导出（full_surface 实核）；
// libcublasLt 不导出 → 库标识 = "cublas"。钩子 opencuda_cublas_bs_* 只出现在
// 本产物（carriers hook_patterns ["opencuda_cublas_*"] 覆盖）。
//
// ── 签名陷阱与注释风格（SA-0097/0105/0111~0132 同款纪律）──────────────────────
//
//   * 兜底转发一律**显式 typedef**（10 个 Fn 手写，逐字对齐 cublas_api.h）；
//   * gen_forwarders.py 按「行首完整定义形态」扫强定义 → 强定义**签名写在一行里**，
//     且本文件只用 // 行注释、注释里不写任何符号的完整定义形态；
//   * 本族无 v1 base（cublas.h 无 gels/geqrf/matinv）→ 无 _v2 兼容宏问题。

#include <cublas_api.h>
#include <cuda.h>  // CUresult / CUstream / CUdeviceptr（不调用任何驱动的头文件函数）

#include <cstdint>
#include <vector>

#include "forward/forward_dispatch.h"
#include "kernels/bs_batched_launcher.h"
#include "kernels/gemm_launcher.h"  // kGemmNoContext
#include "libcudart/cublas/cublas_bs_stats.h"
#include "libcudart/cublas/cublas_typed_gemm_common.h"  // ResolveStream / MapDriverErrorToCublasStatus / ReadDevicePtrArray（只 include 不改）

namespace {

using opencuda::cublas::NoteBsLocal;
using opencuda::cublas::NoteBsReject;
using opencuda::kernels::BsGeqrfProblem;
using opencuda::kernels::BsGelsProblem;
using opencuda::kernels::BsMatinvProblem;
using opencuda::kernels::BsType;

// 拒绝原因短名（枚举在 cublas_bs_stats.h；顺序 = 检查顺序）。
constexpr int kRNullHandle = opencuda::cublas::kBsRejectNullHandle;
constexpr int kRShapeNonPositive = opencuda::cublas::kBsRejectShapeNonPositive;
constexpr int kRLeadingDim = opencuda::cublas::kBsRejectLeadingDim;
constexpr int kRBatchNonPositive = opencuda::cublas::kBsRejectBatchNonPositive;
constexpr int kRNullPointer = opencuda::cublas::kBsRejectNullPointer;
constexpr int kRTransUnsupported = opencuda::cublas::kBsRejectTransUnsupported;
constexpr int kRShapeUnsupported = opencuda::cublas::kBsRejectShapeUnsupported;
constexpr int kRStream = opencuda::cublas::kBsRejectStream;
constexpr int kRDeviceArray = opencuda::cublas::kBsRejectDeviceArray;
constexpr int kRAliasing = opencuda::cublas::kBsRejectAliasing;
constexpr int kRDriverLaunch = opencuda::cublas::kBsRejectDriverLaunch;

using opencuda::cublas::typedgemm::MapDriverErrorToCublasStatus;
using opencuda::cublas::typedgemm::ReadDevicePtrArray;
using opencuda::cublas::typedgemm::ResolveStream;

// ── 10 个官方签名的显式 typedef（逐字对齐 cublas_api.h）──────────────────────────
// geqrf（S/D —— C/Z = EP 无转发需求，弱桩自转发）：(handle, m, n, A[], lda, Tau[], info, batch)。
using SgeqrfBatchedFn = cublasStatus_t (*)(cublasHandle_t, int, int, float* const*, int, float* const*, int*, int);
using DgeqrfBatchedFn = cublasStatus_t (*)(cublasHandle_t, int, int, double* const*, int, double* const*, int*, int);
// gels（4）：(handle, trans, m, n, nrhs, A[], lda, C[], ldc, info, devInfo, batch)。
using SgelsBatchedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, int, float* const*, int, float* const*, int, int*, int*, int);
using DgelsBatchedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, int, double* const*, int, double* const*, int, int*, int*, int);
using CgelsBatchedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, int, cuComplex* const*, int, cuComplex* const*, int, int*, int*, int);
using ZgelsBatchedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, int, cuDoubleComplex* const*, int, cuDoubleComplex* const*, int, int*, int*, int);
// matinv（4）：(handle, n, A[], lda, Ainv[], lda_inv, info, batch)。A const（只读）。
using SmatinvBatchedFn = cublasStatus_t (*)(cublasHandle_t, int, const float* const*, int, float* const*, int, int*, int);
using DmatinvBatchedFn = cublasStatus_t (*)(cublasHandle_t, int, const double* const*, int, double* const*, int, int*, int);
using CmatinvBatchedFn = cublasStatus_t (*)(cublasHandle_t, int, const cuComplex* const*, int, cuComplex* const*, int, int*, int);
using ZmatinvBatchedFn = cublasStatus_t (*)(cublasHandle_t, int, const cuDoubleComplex* const*, int, cuDoubleComplex* const*, int, int*, int);

// 本地启动收尾：
//   kGemmNoContext → false（一批都没启动 → 上层转发放行，不计原因）；
//   0 / 其他       → true（计数 local；成功 SUCCESS / 失败映射、绝不转发）。
bool FinishBsLocal(int lrc, int type_fam, int op_fam, const char* symbol, cublasStatus_t* status) {
  if (lrc == opencuda::kernels::kGemmNoContext) {
    return false;
  }
  NoteBsLocal(type_fam, op_fam);
  opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
  if (lrc == 0) {
    *status = CUBLAS_STATUS_SUCCESS;
    return true;
  }
  NoteBsReject(kRDriverLaunch);
  *status = MapDriverErrorToCublasStatus(lrc);
  return true;
}

// ── geqrf 本地核心（仅 S/D）─────────────────────────────────────────────────────
// 准入 ①②③(lda)④⑤(Aarray/TauArray/info)⑦(m≥n)⑧⑨(读回 Aarray+TauArray) → 启动
// → **host 写 *info=0**（geqrf info = host 标量；内核不碰）。
bool TryLocalGeqrf(cublasHandle_t handle, int m, int n, const void* Aarray, int lda,
                   const void* TauArray, int* info, int batchSize, BsType type, int type_fam,
                   const char* symbol, cublasStatus_t* status) {
  if (handle == nullptr) { NoteBsReject(kRNullHandle); return false; }
  if (m <= 0 || n <= 0) { NoteBsReject(kRShapeNonPositive); return false; }
  if (lda < m) { NoteBsReject(kRLeadingDim); return false; }  // m>0 → max(1,m)=m
  if (batchSize <= 0) { NoteBsReject(kRBatchNonPositive); return false; }
  if (Aarray == nullptr || TauArray == nullptr || info == nullptr) {
    NoteBsReject(kRNullPointer);
    return false;
  }
  if (m < n) { NoteBsReject(kRShapeUnsupported); return false; }  // wide → 官方堆损坏崩溃 → 忠实转发
  CUstream stream = nullptr;
  if (!ResolveStream(handle, &stream)) { NoteBsReject(kRStream); return false; }
  std::vector<void*> a_entries, tau_entries;
  if (!ReadDevicePtrArray(Aarray, batchSize, &a_entries, stream) ||
      !ReadDevicePtrArray(TauArray, batchSize, &tau_entries, stream)) {
    NoteBsReject(kRDeviceArray);
    return false;
  }
  BsGeqrfProblem p;
  p.a_array = Aarray;
  p.tau_array = const_cast<void*>(TauArray);  // host 只传地址；设备写 tau
  p.m = m;
  p.n = n;
  p.lda = lda;
  p.batch_size = batchSize;
  p.stream = stream;
  const int lrc = opencuda::kernels::LaunchBsGeqrf(type, p);
  const bool done = FinishBsLocal(lrc, type_fam, opencuda::cublas::kBsOpGeqrf, symbol, status);
  // geqrf info = host 标量：本地成功 → host 写 *info=0（内核不碰 info）。
  if (done && *status == CUBLAS_STATUS_SUCCESS) {
    *info = 0;
  }
  return done;
}

// ── gels 本地核心（全 4 类型）────────────────────────────────────────────────────
// 准入 ①②③(lda,ldc)④⑤(Aarray/Carray/info)⑥(trans==N)⑦(m≥n)⑧⑨(读回 Aarray+Carray
// [+devInfoArray 非空时])⑩(混叠 A==C) → 启动 → **host 写 *info=0**。
bool TryLocalGels(cublasHandle_t handle, cublasOperation_t trans, int m, int n, int nrhs,
                  const void* Aarray, int lda, const void* Carray, int ldc, int* info,
                  void* devInfoArray, int batchSize, BsType type, int type_fam,
                  const char* symbol, cublasStatus_t* status) {
  if (handle == nullptr) { NoteBsReject(kRNullHandle); return false; }
  if (m <= 0 || n <= 0 || nrhs <= 0) { NoteBsReject(kRShapeNonPositive); return false; }
  if (lda < m || ldc < m) { NoteBsReject(kRLeadingDim); return false; }
  if (batchSize <= 0) { NoteBsReject(kRBatchNonPositive); return false; }
  if (Aarray == nullptr || Carray == nullptr || info == nullptr) {
    NoteBsReject(kRNullPointer);
    return false;
  }
  if (trans != CUBLAS_OP_N) { NoteBsReject(kRTransUnsupported); return false; }
  if (m < n) { NoteBsReject(kRShapeUnsupported); return false; }
  CUstream stream = nullptr;
  if (!ResolveStream(handle, &stream)) { NoteBsReject(kRStream); return false; }
  std::vector<void*> a_entries, c_entries;
  if (!ReadDevicePtrArray(Aarray, batchSize, &a_entries, stream) ||
      !ReadDevicePtrArray(Carray, batchSize, &c_entries, stream)) {
    NoteBsReject(kRDeviceArray);
    return false;
  }
  // 混叠检测：任一 Carray[b]==Aarray[b] → 转发（文档 UB；本地原地 QR+解非混叠安全）。
  for (int b = 0; b < batchSize; ++b) {
    if (a_entries[static_cast<size_t>(b)] == c_entries[static_cast<size_t>(b)]) {
      NoteBsReject(kRAliasing);
      return false;
    }
  }
  BsGelsProblem p;
  p.a_array = Aarray;
  p.c_array = const_cast<void*>(Carray);  // host 只传地址；设备写 C（原地解）
  p.dev_info = devInfoArray;  // 可 nullptr（官方可选）
  p.m = m;
  p.n = n;
  p.nrhs = nrhs;
  p.lda = lda;
  p.ldc = ldc;
  p.batch_size = batchSize;
  p.stream = stream;
  const int lrc = opencuda::kernels::LaunchBsGels(type, p);
  const bool done = FinishBsLocal(lrc, type_fam, opencuda::cublas::kBsOpGels, symbol, status);
  // gels info = host 标量：本地成功 → host 写 *info=0（内核不碰 info）。
  if (done && *status == CUBLAS_STATUS_SUCCESS) {
    *info = 0;
  }
  return done;
}

// ── matinv 本地核心（全 4 类型）──────────────────────────────────────────────────
// 准入 ①②(n>0)③(lda,lda_inv≥n)④⑤(Aarray/AinvArray/info)⑦(n≤32)⑧⑨(读回
// Aarray+AinvArray)⑩(混叠 A==Ainv) → 启动（info = 设备数组，内核写）。
bool TryLocalMatinv(cublasHandle_t handle, int n, const void* Aarray, int lda,
                    const void* AinvArray, int lda_inv, int* info, int batchSize, BsType type,
                    int type_fam, const char* symbol, cublasStatus_t* status) {
  if (handle == nullptr) { NoteBsReject(kRNullHandle); return false; }
  if (n <= 0) { NoteBsReject(kRShapeNonPositive); return false; }
  if (lda < n || lda_inv < n) { NoteBsReject(kRLeadingDim); return false; }
  if (batchSize <= 0) { NoteBsReject(kRBatchNonPositive); return false; }
  if (Aarray == nullptr || AinvArray == nullptr || info == nullptr) {
    NoteBsReject(kRNullPointer);
    return false;
  }
  if (n > 32) { NoteBsReject(kRShapeUnsupported); return false; }  // 官方 rc=7
  CUstream stream = nullptr;
  if (!ResolveStream(handle, &stream)) { NoteBsReject(kRStream); return false; }
  std::vector<void*> a_entries, inv_entries;
  if (!ReadDevicePtrArray(Aarray, batchSize, &a_entries, stream) ||
      !ReadDevicePtrArray(AinvArray, batchSize, &inv_entries, stream)) {
    NoteBsReject(kRDeviceArray);
    return false;
  }
  // 混叠检测：任一 AinvArray[b]==Aarray[b] → 转发（文档 UB；内核栈 LU 副本天然安全，
  // 但 A 只读 + Ainv 写 —— 混叠时官方行为 UB，转发保守）。
  for (int b = 0; b < batchSize; ++b) {
    if (a_entries[static_cast<size_t>(b)] == inv_entries[static_cast<size_t>(b)]) {
      NoteBsReject(kRAliasing);
      return false;
    }
  }
  BsMatinvProblem p;
  p.a_array = Aarray;
  p.ainv_array = const_cast<void*>(AinvArray);  // host 只传地址；设备写 Ainv
  p.info_array = info;  // 设备 int[batchSize]（内核写）
  p.n = n;
  p.lda = lda;
  p.lda_inv = lda_inv;
  p.batch_size = batchSize;
  p.stream = stream;
  const int lrc = opencuda::kernels::LaunchBsMatinv(type, p);
  return FinishBsLocal(lrc, type_fam, opencuda::cublas::kBsOpMatinv, symbol, status);
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// geqrfBatched（S/D 2 个强定义；C/Z = EP 无强定义）—— 签名写在一行
// （gen_forwarders 自动剔除弱桩）。info = host 标量（本地成功 host 写 *info=0）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSgeqrfBatched(cublasHandle_t handle, int m, int n, float* const Aarray[], int lda, float* const TauArray[], int* info, int batchSize) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGeqrf(handle, m, n, reinterpret_cast<const void*>(Aarray), lda, TauArray, info, batchSize, BsType::kF32, opencuda::cublas::kBsTS, "cublasSgeqrfBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SgeqrfBatchedFn>("cublas", "cublasSgeqrfBatched", handle, m, n, Aarray, lda, TauArray, info, batchSize);
}

extern "C" cublasStatus_t cublasDgeqrfBatched(cublasHandle_t handle, int m, int n, double* const Aarray[], int lda, double* const TauArray[], int* info, int batchSize) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGeqrf(handle, m, n, reinterpret_cast<const void*>(Aarray), lda, TauArray, info, batchSize, BsType::kF64, opencuda::cublas::kBsTD, "cublasDgeqrfBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DgeqrfBatchedFn>("cublas", "cublasDgeqrfBatched", handle, m, n, Aarray, lda, TauArray, info, batchSize);
}

// ════════════════════════════════════════════════════════════════════════════
// gelsBatched（4 个）。info = host 标量；devInfoArray = 设备数组（可 nullptr）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSgelsBatched(cublasHandle_t handle, cublasOperation_t trans, int m, int n, int nrhs, float* const Aarray[], int lda, float* const Carray[], int ldc, int* info, int* devInfoArray, int batchSize) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGels(handle, trans, m, n, nrhs, reinterpret_cast<const void*>(Aarray), lda, reinterpret_cast<const void*>(Carray), ldc, info, devInfoArray, batchSize, BsType::kF32, opencuda::cublas::kBsTS, "cublasSgelsBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SgelsBatchedFn>("cublas", "cublasSgelsBatched", handle, trans, m, n, nrhs, Aarray, lda, Carray, ldc, info, devInfoArray, batchSize);
}

extern "C" cublasStatus_t cublasDgelsBatched(cublasHandle_t handle, cublasOperation_t trans, int m, int n, int nrhs, double* const Aarray[], int lda, double* const Carray[], int ldc, int* info, int* devInfoArray, int batchSize) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGels(handle, trans, m, n, nrhs, reinterpret_cast<const void*>(Aarray), lda, reinterpret_cast<const void*>(Carray), ldc, info, devInfoArray, batchSize, BsType::kF64, opencuda::cublas::kBsTD, "cublasDgelsBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DgelsBatchedFn>("cublas", "cublasDgelsBatched", handle, trans, m, n, nrhs, Aarray, lda, Carray, ldc, info, devInfoArray, batchSize);
}

extern "C" cublasStatus_t cublasCgelsBatched(cublasHandle_t handle, cublasOperation_t trans, int m, int n, int nrhs, cuComplex* const Aarray[], int lda, cuComplex* const Carray[], int ldc, int* info, int* devInfoArray, int batchSize) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGels(handle, trans, m, n, nrhs, reinterpret_cast<const void*>(Aarray), lda, reinterpret_cast<const void*>(Carray), ldc, info, devInfoArray, batchSize, BsType::kC32, opencuda::cublas::kBsTC, "cublasCgelsBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CgelsBatchedFn>("cublas", "cublasCgelsBatched", handle, trans, m, n, nrhs, Aarray, lda, Carray, ldc, info, devInfoArray, batchSize);
}

extern "C" cublasStatus_t cublasZgelsBatched(cublasHandle_t handle, cublasOperation_t trans, int m, int n, int nrhs, cuDoubleComplex* const Aarray[], int lda, cuDoubleComplex* const Carray[], int ldc, int* info, int* devInfoArray, int batchSize) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGels(handle, trans, m, n, nrhs, reinterpret_cast<const void*>(Aarray), lda, reinterpret_cast<const void*>(Carray), ldc, info, devInfoArray, batchSize, BsType::kZ64, opencuda::cublas::kBsTZ, "cublasZgelsBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZgelsBatchedFn>("cublas", "cublasZgelsBatched", handle, trans, m, n, nrhs, Aarray, lda, Carray, ldc, info, devInfoArray, batchSize);
}

// ════════════════════════════════════════════════════════════════════════════
// matinvBatched（4 个）。info = **设备数组**[batchSize]（内核写；与 geqrf/gels 的
// host 标量不同 —— 逐操作不一致病灶第三证）。A 只读；n≤32。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSmatinvBatched(cublasHandle_t handle, int n, const float* const A[], int lda, float* const Ainv[], int lda_inv, int* info, int batchSize) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalMatinv(handle, n, reinterpret_cast<const void*>(A), lda, reinterpret_cast<const void*>(Ainv), lda_inv, info, batchSize, BsType::kF32, opencuda::cublas::kBsTS, "cublasSmatinvBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SmatinvBatchedFn>("cublas", "cublasSmatinvBatched", handle, n, A, lda, Ainv, lda_inv, info, batchSize);
}

extern "C" cublasStatus_t cublasDmatinvBatched(cublasHandle_t handle, int n, const double* const A[], int lda, double* const Ainv[], int lda_inv, int* info, int batchSize) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalMatinv(handle, n, reinterpret_cast<const void*>(A), lda, reinterpret_cast<const void*>(Ainv), lda_inv, info, batchSize, BsType::kF64, opencuda::cublas::kBsTD, "cublasDmatinvBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DmatinvBatchedFn>("cublas", "cublasDmatinvBatched", handle, n, A, lda, Ainv, lda_inv, info, batchSize);
}

extern "C" cublasStatus_t cublasCmatinvBatched(cublasHandle_t handle, int n, const cuComplex* const A[], int lda, cuComplex* const Ainv[], int lda_inv, int* info, int batchSize) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalMatinv(handle, n, reinterpret_cast<const void*>(A), lda, reinterpret_cast<const void*>(Ainv), lda_inv, info, batchSize, BsType::kC32, opencuda::cublas::kBsTC, "cublasCmatinvBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CmatinvBatchedFn>("cublas", "cublasCmatinvBatched", handle, n, A, lda, Ainv, lda_inv, info, batchSize);
}

extern "C" cublasStatus_t cublasZmatinvBatched(cublasHandle_t handle, int n, const cuDoubleComplex* const A[], int lda, cuDoubleComplex* const Ainv[], int lda_inv, int* info, int batchSize) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalMatinv(handle, n, reinterpret_cast<const void*>(A), lda, reinterpret_cast<const void*>(Ainv), lda_inv, info, batchSize, BsType::kZ64, opencuda::cublas::kBsTZ, "cublasZmatinvBatched", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZmatinvBatchedFn>("cublas", "cublasZmatinvBatched", handle, n, A, lda, Ainv, lda_inv, info, batchSize);
}

// ── 对外观测钩子（opencuda_cublas_bs_* → 被 cublas 产物 hook_patterns
//    导出；零行为变化）──────────────────────────────────────────────────────────

// batched solvers 族本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_bs_local_count(void) {
  opencuda::cublas::BsStats& stats = opencuda::cublas::BsStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local;
}
// S 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_bs_s_local_count(void) {
  opencuda::cublas::BsStats& stats = opencuda::cublas::BsStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.s_local;
}
// D 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_bs_d_local_count(void) {
  opencuda::cublas::BsStats& stats = opencuda::cublas::BsStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.d_local;
}
// C 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_bs_c_local_count(void) {
  opencuda::cublas::BsStats& stats = opencuda::cublas::BsStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.c_local;
}
// Z 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_bs_z_local_count(void) {
  opencuda::cublas::BsStats& stats = opencuda::cublas::BsStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.z_local;
}
// geqrf 操作本地路径累计次数（仅 S/D —— C/Z = EP 永不计）。
extern "C" unsigned long long opencuda_cublas_bs_geqrf_local_count(void) {
  opencuda::cublas::BsStats& stats = opencuda::cublas::BsStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.geqrf_local;
}
// gels 操作本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_bs_gels_local_count(void) {
  opencuda::cublas::BsStats& stats = opencuda::cublas::BsStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.gels_local;
}
// matinv 操作本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_bs_matinv_local_count(void) {
  opencuda::cublas::BsStats& stats = opencuda::cublas::BsStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.matinv_local;
}
// 某个准入拒绝原因的累计次数。reason 越界返回 0。
extern "C" unsigned long long opencuda_cublas_bs_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kBsRejectReasonCount) {
    return 0;
  }
  opencuda::cublas::BsStats& stats = opencuda::cublas::BsStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}
// 一行摘要（「name=count;...;local=N」）。返回内部缓冲指针（调用方不得保存/跨线程）。
extern "C" const char* opencuda_cublas_bs_reject_summary(void) {
  opencuda::cublas::BsStats& stats = opencuda::cublas::BsStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}
// 清空全部准入计数与摘要（单测/差分每个用例开始前调用）。
extern "C" void opencuda_cublas_bs_admit_reset_stats(void) {
  opencuda::cublas::BsStats& stats = opencuda::cublas::BsStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kBsRejectReasonCount; ++reason) {
    stats.reject[static_cast<size_t>(reason)] = 0;
  }
  stats.local = 0;
  stats.s_local = 0;
  stats.d_local = 0;
  stats.c_local = 0;
  stats.z_local = 0;
  stats.geqrf_local = 0;
  stats.gels_local = 0;
  stats.matinv_local = 0;
  stats.summary.clear();
}
