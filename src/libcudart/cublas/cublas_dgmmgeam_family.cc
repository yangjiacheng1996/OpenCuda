// OpenCuda · cuBLAS · **dgmm/geam 族**（(S|D|C|Z)dgmm{,_64} + (S|D|C|Z)geam{,_64}
// —— 16 个强定义）
//
// 任务：T-cublas-v1-l3-dgmmgeam · SA-0131（阶段 3 批 7：dgmm 8 + geam 8 = 16 符号 W→T）
//
// ── 本文件负责的符号（full_surface W 行实核 16 个 + nm 官方实核）──────────────────
//
//   (S|D|C|Z)dgmm（4）+ (S|D|C|Z)dgmm_64（4）+ (S|D|C|Z)geam（4）+
//   (S|D|C|Z)geam_64（4）= 16。**零 Xt 零 Batched 零 v1**：cublas.h 无 dgmm/geam
//   legacy 声明（实核）；nm 官方实核恰 16 个符号（~/sa0131/out/nm_dgmmgeam.txt）。
//   签名（cublas_api.h L5078-5183 / L5306-5394 实核）：
//     dgmm：(handle, mode, m, n, A, lda, x, incx, C, ldc) —— **无 alpha**！
//       mode=0（SIDE_LEFT）：C(i,j)=A(i,j)·x[i·incx]（逐行乘）；
//       mode=1（SIDE_RIGHT）：C(i,j)=A(i,j)·x[j·incx]（逐列乘）。
//     geam：(handle, transa, transb, m, n, alpha, A, lda, beta, B, ldb, C, ldc)
//       —— C := α·op(A) + β·op(B)；op(X)(i,j)：N→X(i,j)；T/C→X(j,i)；
//       **trans=C → 取出值共轭**（gsem 探针钉死 —— 与 trmm 同 camp A^H，≠ syrk）。
//     _64 变体：m/n/lda/ldb/ldc/incx = int64_t（其余同 base）。
//   全部 observed=0 → 无框架调用（full_surface 实核）。
//
// ── 语义与实现方式（全部 SA-0131 探针钉死，2026-12-14，~/sa0131/probe/ + out/）──
//
//   **本地路径 = 新内核 dgmmgeam_kernel.cu**（8 入口；一元素一线程 grid-stride；
//   逐元素族零依赖无竞态；固定计算序 → 跨运行逐位自洽）。
//
//   **dgmm mode L/R**（dsem 探针 4T×2 钉死）：mode=0 逐行 x[i·incx]（x 长 m）；
//   mode=1 逐列 x[j·incx]（x 长 n）。incx≥1 标准公式（dinc 2/3 钉死）；
//   **incx≤0 转发**（incx=0 官方 x[0] 重复；负 incx 官方读取模式 = ptr[(m-1-i)·|incx|]
//   非朴素公式 —— dincx0/dnegincx 钉死，转发忠实）。**无 alpha → pointer mode 无关**
//   （dptr 探针 dev_same_as_host=1 ×4T → dgmm 不检查 pointer mode）。
//
//   **geam α/β 状态机**（gAB 探针 15 variant × 4T 钉死 —— 本批核心）：
//     α==0（IEEE ==；-0.0 同零；复数 = 实部虚部都零 —— a0im5nan round3 钉死）
//       → **A 不读**（a0_anan：A=NaN 输出仍 = β·B）；
//     β==0 → **B 不读**（b0bnan）；
//     **α0∧β0 → C := +0 写**（a0b0sent 7→0；a0b0cnan NaN→0；a0b0anan A/B=NaN 也→0
//     —— 完全短路；**≠ trmm α0（计算结果非短路）——「加」族独立钉死**）；
//     NaN/±inf（非零判定外）→ 纯自然 IEEE（anan/bnan/ainf/binf）。
//     **NULL alpha/beta（HOST）→ 官方当 0 短路**（gnull2：C=β·B/α·A rc=0 干净 ×4T）
//     → 转发忠实。**DEVICE 指针模式 → 转发 = hybrid 正常面（非 EP）**（gptr 探针
//     dev_eq_host=1 ×4T —— 转发语义安全；沿 trmm/trsm/symmhemm 先例）。
//
//   **trans C 共轭**（gsem 探针 errConj≈0 全 9 组合 × C/Z 钉死）：op(X)(i,j) =
//   conj(X(j,i))（trans=C）；实数 T≡C。**≠ syrk 族无共轭 —— 逐族独立探针**。
//
//   **lda/ldb/ldc**：geam trans 相关最小（N→m；T/C→n —— gbad ldat 探针：ta=1
//   lda=4<n=5 → rc=7「param 7」）；dgmm lda≥m / ldc≥m。违规官方 rc=7 XERBLA
//   （dgmm param 1/2/3/5/9；geam param 1/2/3/4/7/10/12 —— dbad/gbad 探针；
//   **XERBLA 编号 = handle 不计的 1 起位置号**）。padding 不读不写（dpad/gpad ×4T）。
//
//   **m/n=0 → 官方 rc=0 no-op；m/n<0 → rc=7**（dbad/gbad 探针）→ 转发。
//
//   **失败模式（dnull/gnull 探针逐参数 × 逐类型钉死）**：
//     NULL handle → rc=1 不崩（全类型，dgmm/geam 一致 —— **≠ trmm 的 dtype 分叉**）；
//     NULL A/B/C/x → **rc=0 + 异步 fault 700**（全类型一致 —— 毒化！dgmm/geam 均然；
//     **≠ trmm 的 S/C rc=7 同步 / D/Z 段错误分叉**）；
//     NULL alpha/beta（geam）→ **rc=0 当 0 短路计算**（gnull2 干净 ×4T）。
//     准入 null_pointer → 转发（忠实官方；**NULL A/B/C/x 不进共享套件** —— 异步
//     700 污染上下文；由代码评审 + 隔离探针 dnull_*/gnull_* 覆盖）。
//
//   **混叠/原地（dalias/galias 探针钉死）**：
//     dgmm C==A：官方 S/D 有效块正确但**写 A 的 padding**；**C/Z 官方堆损坏崩溃**
//       （core dump —— 毒化！）→ **C==A / C==x 转发**（忠实；C==x 官方正确计算但
//       本内核跨线程读 x 写 C 竞态不可安全表达 —— daliascx）。
//     geam C==A/B ∧ 对应 trans≠N：**官方 rc=7 静默拒**（catt/ca2/cbt 全 4T 无
//       XERBLA 输出）→ 转发忠实（复刻 rc=7）；C==A/B ∧ N/N：官方正确计算
//       （can/cb/cab correct=1）→ **本地**（同元素读写同线程内 —— 安全且一致）。
//     部分重叠/偏移混叠不检测（沿先例同款限制，诚实标注）。
//
//   **_64 ≡ base 逐位**（dvar64/gvar64 bitwise_same=1 ×4T）。
//   **v1 毒化面**：N/A —— dgmm/geam **无 v1 形态**（cublas.h 实核无声明）。
//
//   **容差口径**（dtol/gtol 标定）：dgmm 单乘法 S/C ≤5e-8 / D/Z ≤1e-16（D 逐位
//   精确）；geam S ≤3.5e-8 / D 0 / C ≤4.4e-8 / Z ≤7.2e-17 → 单测容差 fp32 族
//   （S/C）rtol=1e-5（»100×）/ fp64 族（D/Z）rtol=1e-10（»1e6×）；复数对照必须
//   容差（SA-0118 坑#2）；跨运行自洽 = 本地固定序逐位一致。
//
// ── gemm/trsm 内核复用复核（任务书 §首 ⚠ 第 10 次纠正记录）────────────────────────
//
//   PM 预判「dgmm/geam = 逐元素族，gemm/trsm 族不适用，简单逐元素新内核即可」。
//   **复核结论 = 预判成立，独立实现**（dgmmgeam_kernel.cu 文件头 §复用复核：
//   无矩阵乘累加 → 累加型内核不同构；geam α/β 短路状态机在累加 flag 面不可表达；
//   既有内核/启动器/实现文件零改动）。
//
// ── 准入（拒绝即计数 + 转发；原因枚举见 cublas_dgmmgeam_stats.h）──────────────────
//
//   dgmm：① handle 非空（官方 NULL handle rc=1 —— dnull 探针）
//         ② A/x/C 非空（官方 NULL → 异步 700 毒化 —— 转发忠实）
//         ③ mode ∈ {L, R}（官方 rc=7「param 1」）
//         ④ incx ≥ 1（≤0 转发 —— 官方行为非常规，dincx0/dnegincx 钉死）
//         ⑤ m/n > 0（=0 官方 no-op；<0 rc=7「param 2/3」）
//         ⑥ lda≥m / ldc≥m（rc=7「param 5/9」）
//         ⑦ 维度 ≤ INT32_MAX 且 A/C/x 跨度 ≤ INT32_MAX（内核 int 形参 UB 防线）
//         ⑧ stream 可解析（**无 pointer mode 检查** —— dgmm 无 alpha/beta，dptr 钉死）
//         ⑨ C==A / C==x → 转发（官方 padding 写/崩溃/竞态 —— dalias/daliascx）
//   geam：① handle ② alpha/beta/A/B/C 非空（NULL alpha/beta 官方 0 短路 —— gnull2；
//         NULL A/B/C 异步 700 —— gnull；转发忠实）
//         ③ ta/tb ∈ {N, T, C}（rc=7「param 1/2」；**C=共轭本地支持**）
//         ④ m/n > 0 ⑤ lda≥(ta?n:m) / ldb≥(tb?n:m) / ldc≥m（rc=7「param 7/10/12」）
//         ⑥ 维度/跨度 ⑦ **pointer mode == HOST**（DEVICE → 转发 = hybrid）
//         ⑧ stream ⑨ (C==A || C==B) ∧ (ta≠N ∨ tb≠N) → 转发（官方 rc=7 静默拒 ——
//         galias 钉死）；C==A/B ∧ N/N → 本地（同元素安全）。
//   无当前上下文（启动器 kGemmNoContext）→ 转发放行、**不计原因**（沿 SA-0117~0130
//   先例）；**启动中途失败 → 绝不转发**（driver_launch 计数）。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D ~/sa0131/out/nm_dgmmgeam.txt）：16 个符号全部由 libcublas.so.13
// 导出（full_surface 实核）；libcublasLt 不导出 → 库标识 = "cublas"。钩子
// opencuda_cublas_dgmmgeam_* 只出现在本产物（carriers hook_patterns
// ["opencuda_cublas_*"] 覆盖）。
//
// ── 签名陷阱与注释风格（SA-0097/0105/0111~0130 同款纪律）──────────────────────
//
//   * 兜底转发一律**显式 typedef**（16 个 Fn 手写，逐字对齐 cublas_api.h）；
//   * gen_forwarders.py 按「行首完整定义形态」扫强定义 → 强定义**写在一行里**，
//     且本文件只用 // 行注释、注释里不写任何符号的完整定义形态；
//   * 本文件只含 cublas_api.h（dgmm/geam 无 v1/v2 宏 —— cublas_v2.h/cublas.h 不含
//     这 16 个名字的 #define，实核）→ 定义不被改写、无声明冲突。

#include <cublas_api.h>
#include <cuda.h>  // CUresult / CUstream / CUdeviceptr（不调用任何驱动的头文件函数）

#include <cstdint>

#include "forward/forward_dispatch.h"
#include "kernels/dgmmgeam_launcher.h"
#include "kernels/gemm_launcher.h"  // kGemmNoContext
#include "libcudart/cublas/cublas_dgmmgeam_stats.h"
#include "libcudart/cublas/cublas_typed_gemm_common.h"  // ResolveStream / ResolveGetPointerMode / MapDriverErrorToCublasStatus（只 include 不改）

namespace {

using opencuda::cublas::NoteDgmmGeamLocal;
using opencuda::cublas::NoteDgmmGeamReject;
using opencuda::kernels::DgmmGeamType;

// 拒绝原因短名（枚举在 cublas_dgmmgeam_stats.h；顺序 = 检查顺序）。
constexpr int kRNullHandle = opencuda::cublas::kDgmmGeamRejectNullHandle;
constexpr int kRNullPointer = opencuda::cublas::kDgmmGeamRejectNullPointer;
constexpr int kRModeInvalid = opencuda::cublas::kDgmmGeamRejectModeInvalid;
constexpr int kRTransInvalid = opencuda::cublas::kDgmmGeamRejectTransInvalid;
constexpr int kRIncxInvalid = opencuda::cublas::kDgmmGeamRejectIncxInvalid;
constexpr int kRShapeNonPositive = opencuda::cublas::kDgmmGeamRejectShapeNonPositive;
constexpr int kRLeadingDim = opencuda::cublas::kDgmmGeamRejectLeadingDim;
constexpr int kRDimTooLarge = opencuda::cublas::kDgmmGeamRejectDimTooLarge;
constexpr int kRPointerMode = opencuda::cublas::kDgmmGeamRejectPointerMode;
constexpr int kRStream = opencuda::cublas::kDgmmGeamRejectStream;
constexpr int kRAliasing = opencuda::cublas::kDgmmGeamRejectAliasing;
constexpr int kRDriverLaunch = opencuda::cublas::kDgmmGeamRejectDriverLaunch;

using opencuda::cublas::typedgemm::MapDriverErrorToCublasStatus;
using opencuda::cublas::typedgemm::ResolveGetPointerMode;
using opencuda::cublas::typedgemm::ResolveStream;

// ── 16 个官方签名的显式 typedef（逐字对齐 cublas_api.h）──────────────────────────
// dgmm base（4；int 维度；**无 alpha**）。
using SdgmmFn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, int, int, const float*, int, const float*, int, float*, int);
using DdgmmFn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, int, int, const double*, int, const double*, int, double*, int);
using CdgmmFn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, int, int, const cuComplex*, int, const cuComplex*, int, cuComplex*, int);
using ZdgmmFn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, int, int, const cuDoubleComplex*, int, const cuDoubleComplex*, int, cuDoubleComplex*, int);
// dgmm _64（4；int64 维度）。
using Sdgmm64Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, int64_t, int64_t, const float*, int64_t, const float*, int64_t, float*, int64_t);
using Ddgmm64Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, int64_t, int64_t, const double*, int64_t, const double*, int64_t, double*, int64_t);
using Cdgmm64Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, int64_t, int64_t, const cuComplex*, int64_t, const cuComplex*, int64_t, cuComplex*, int64_t);
using Zdgmm64Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, int64_t, int64_t, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, int64_t, cuDoubleComplex*, int64_t);
// geam base（4；int 维度；alpha/beta 指针）。
using SgeamFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, const float*, const float*, int, const float*, const float*, int, float*, int);
using DgeamFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, const double*, const double*, int, const double*, const double*, int, double*, int);
using CgeamFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, const cuComplex*, const cuComplex*, int, const cuComplex*, const cuComplex*, int, cuComplex*, int);
using ZgeamFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, const cuDoubleComplex*, const cuDoubleComplex*, int, const cuDoubleComplex*, const cuDoubleComplex*, int, cuDoubleComplex*, int);
// geam _64（4；int64 维度）。
using Sgeam64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t, int64_t, int64_t, const float*, const float*, int64_t, const float*, const float*, int64_t, float*, int64_t);
using Dgeam64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t, int64_t, int64_t, const double*, const double*, int64_t, const double*, const double*, int64_t, double*, int64_t);
using Cgeam64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t, int64_t, int64_t, const cuComplex*, const cuComplex*, int64_t, const cuComplex*, const cuComplex*, int64_t, cuComplex*, int64_t);
using Zgeam64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t, int64_t, int64_t, const cuDoubleComplex*, const cuDoubleComplex*, int64_t, const cuDoubleComplex*, const cuDoubleComplex*, int64_t, cuDoubleComplex*, int64_t);

// ── 归一化（枚举 → 内核整数；-1 = 转发）──────────────────────────────────────────
inline int NormalizeMode(cublasSideMode_t mode) {
  if (mode == CUBLAS_SIDE_LEFT) return 0;   // 逐行乘 x[i·incx]（dsem 钉死）。
  if (mode == CUBLAS_SIDE_RIGHT) return 1;  // 逐列乘 x[j·incx]。
  return -1;  // 其余（含 2/7/-1）→ 官方 rc=7 XERBLA「param 1」（dbad 探针）。
}
inline int NormalizeTrans(cublasOperation_t trans) {
  if (trans == CUBLAS_OP_N) return 0;
  if (trans == CUBLAS_OP_T) return 1;
  if (trans == CUBLAS_OP_C) return 2;  // 共轭转置 A^H —— **本地支持**（gsem 钉死共轭）。
  return -1;  // OP_CONJG=3 / 7 / 非法 → 官方 rc=7「param 1/2」（gbad 探针）。
}

// 维度上限：每参数 ≤ INT32_MAX 且矩阵/向量跨度 ≤ INT32_MAX（内核 int 形参；跨度检查
// 让「每参数都合法但乘积超 int32」的组合也转发 —— 内核 int 索引 UB 防线）。
constexpr int64_t kMaxDimension = 2147483647LL;

// pointer mode 检查（geam 专用；必须 HOST —— DEVICE → 转发 = hybrid 正常面，非 EP）。
// ⚠ 不复用 typedgemm::CheckPointerModeHost（它计 typedgemm 的计数器 —— 会污染
// 别族观测）；用同一公开 getter + 本族计数器（trmm 同款）。
bool CheckPointerModeHostGeam(cublasHandle_t handle) {
  opencuda::cublas::typedgemm::GetPointerModeFn get = ResolveGetPointerMode();
  if (get == nullptr) {
    NoteDgmmGeamReject(kRPointerMode);
    return false;
  }
  cublasPointerMode_t mode = CUBLAS_POINTER_MODE_DEVICE;
  if (get(handle, &mode) != CUBLAS_STATUS_SUCCESS) {
    NoteDgmmGeamReject(kRPointerMode);
    return false;
  }
  if (mode != CUBLAS_POINTER_MODE_HOST) {
    NoteDgmmGeamReject(kRPointerMode);
    return false;
  }
  return true;
}

// 本地启动收尾：
//   kGemmNoContext → false（一批都没启动 → 上层转发放行，不计原因）；
//   0 / 其他       → true（计数 local；成功 SUCCESS / 失败映射、绝不转发）。
bool FinishDgmmGeamLocal(int lrc, int op, int type_fam, const char* symbol,
                         cublasStatus_t* status) {
  if (lrc == opencuda::kernels::kGemmNoContext) {
    return false;
  }
  NoteDgmmGeamLocal(op, type_fam);
  opencuda::forward::RecordCall("cublas", symbol, /*forwarded=*/false);
  if (lrc == 0) {
    *status = CUBLAS_STATUS_SUCCESS;
    return true;
  }
  NoteDgmmGeamReject(kRDriverLaunch);
  *status = MapDriverErrorToCublasStatus(lrc);
  return true;
}

// ── dgmm 本地核心（base / _64 共用；维度 int64 统一）──────────────────────────────
bool TryLocalDgmm(cublasHandle_t handle, int mode, int64_t m, int64_t n, const void* A,
                  int64_t lda, const void* x, int64_t incx, void* C, int64_t ldc, DgmmGeamType type,
                  int type_fam, const char* symbol, cublasStatus_t* status) {
  // ① handle 非空（官方 NULL handle rc=1 不崩 —— dnull 探针全类型 → 交给官方）。
  if (handle == nullptr) {
    NoteDgmmGeamReject(kRNullHandle);
    return false;
  }
  // ② 指针非空（官方 NULL A/x/C → rc=0 + 异步 fault 700 毒化上下文 —— dnull 探针；
  //    转发忠实；**不进共享套件** —— 隔离探针覆盖 + 代码评审）。
  if (A == nullptr || x == nullptr || C == nullptr) {
    NoteDgmmGeamReject(kRNullPointer);
    return false;
  }
  // ③ mode ∈ {L, R}（官方 rc=7 XERBLA「param 1」—— dbad 探针）。
  if (mode < 0) {
    NoteDgmmGeamReject(kRModeInvalid);
    return false;
  }
  // ④ incx ≥ 1（incx≤0 → 转发：incx=0 官方 x[0] 重复可用但无框架价值；负 incx
  //    官方读取模式 = ptr[(m-1-i)·|incx|] 非朴素公式 —— dincx0/dnegincx 钉死）。
  if (incx < 1) {
    NoteDgmmGeamReject(kRIncxInvalid);
    return false;
  }
  // ⑤ 维度为正（m/n=0 官方 rc=0 no-op；<0 官方 rc=7「param 2/3」→ 转发）。
  if (m <= 0 || n <= 0) {
    NoteDgmmGeamReject(kRShapeNonPositive);
    return false;
  }
  // ⑥ 前导维够（lda≥m；ldc≥m；官方 rc=7「param 5/9」—— dbad 探针）。
  if (lda < m || ldc < m) {
    NoteDgmmGeamReject(kRLeadingDim);
    return false;
  }
  // ⑦ 维度上限 + A/C/x 跨度 ≤ INT32_MAX。
  if (m > kMaxDimension || n > kMaxDimension || lda > kMaxDimension ||
      ldc > kMaxDimension || incx > kMaxDimension) {
    NoteDgmmGeamReject(kRDimTooLarge);
    return false;
  }
  if ((n - 1) * lda + m > kMaxDimension) {  // A 跨度。
    NoteDgmmGeamReject(kRDimTooLarge);
    return false;
  }
  if ((n - 1) * ldc + m > kMaxDimension) {  // C 跨度。
    NoteDgmmGeamReject(kRDimTooLarge);
    return false;
  }
  const int64_t xmax = (m > n) ? m : n;
  if ((xmax - 1) * incx + 1 > kMaxDimension) {  // x 跨度（mode=0 消费 m / mode=1 消费 n）。
    NoteDgmmGeamReject(kRDimTooLarge);
    return false;
  }
  // ⑧ stream（**无 pointer mode 检查** —— dgmm 无 alpha/beta，dptr 探针钉死无关）。
  CUstream stream = nullptr;
  if (!ResolveStream(handle, &stream)) {
    NoteDgmmGeamReject(kRStream);
    return false;
  }
  // ⑨ 混叠（C==A：官方 S/D 写 padding + C/Z 堆损坏崩溃 —— dalias 探针；C==x：
  //    官方正确但本内核跨线程读 x 写 C 竞态 —— daliascx → 转发忠实）。
  if (C == A || C == x) {
    NoteDgmmGeamReject(kRAliasing);
    return false;
  }

  opencuda::kernels::DgmmProblem p;
  p.a = A;
  p.x = x;
  p.c = C;
  p.m = static_cast<int>(m);
  p.n = static_cast<int>(n);
  p.lda = static_cast<int>(lda);
  p.ldc = static_cast<int>(ldc);
  p.incx = static_cast<int>(incx);
  p.mode = mode;
  p.stream = stream;
  const int lrc = opencuda::kernels::LaunchDgmm(type, p);
  return FinishDgmmGeamLocal(lrc, opencuda::cublas::kDgmmGeamOpDgmm, type_fam, symbol, status);
}

// ── geam 本地核心（base / _64 共用；维度 int64 统一）──────────────────────────────
bool TryLocalGeam(cublasHandle_t handle, int ta, int tb, int64_t m, int64_t n,
                  const void* alpha, const void* A, int64_t lda, const void* beta, const void* B,
                  int64_t ldb, void* C, int64_t ldc, DgmmGeamType type, int type_fam,
                  const char* symbol, cublasStatus_t* status) {
  // ① handle 非空（官方 NULL handle rc=1 —— gnull 探针全类型）。
  if (handle == nullptr) {
    NoteDgmmGeamReject(kRNullHandle);
    return false;
  }
  // ② 指针非空（NULL alpha/beta：官方当 0 短路 rc=0 干净 —— gnull2 探针 ×4T；
  //    NULL A/B/C：rc=0 + 异步 700 毒化 —— gnull 探针；→ 转发忠实；
  //    **NULL A/B/C 不进共享套件** —— 隔离探针覆盖 + 代码评审）。
  if (alpha == nullptr || beta == nullptr || A == nullptr || B == nullptr || C == nullptr) {
    NoteDgmmGeamReject(kRNullPointer);
    return false;
  }
  // ③ ta/tb ∈ {N, T, C}（官方 rc=7「param 1/2」—— gbad 探针；C=共轭本地支持）。
  if (ta < 0 || tb < 0) {
    NoteDgmmGeamReject(kRTransInvalid);
    return false;
  }
  // ④ 维度为正（m/n=0 官方 rc=0 no-op；<0 rc=7「param 3/4」→ 转发）。
  if (m <= 0 || n <= 0) {
    NoteDgmmGeamReject(kRShapeNonPositive);
    return false;
  }
  // ⑤ 前导维够（**trans 相关最小**：N→m；T/C→n —— gbad ldat 探针：ta=1 lda=4<n=5
  //    → rc=7「param 7」；ldb 同；ldc≥m「param 12」）。
  const int64_t lda_min = (ta == 0) ? m : n;
  const int64_t ldb_min = (tb == 0) ? m : n;
  if (lda < lda_min || ldb < ldb_min || ldc < m) {
    NoteDgmmGeamReject(kRLeadingDim);
    return false;
  }
  // ⑥ 维度上限 + A/B/C 跨度 ≤ INT32_MAX（跨度按 trans 的存储取向）。
  if (m > kMaxDimension || n > kMaxDimension || lda > kMaxDimension ||
      ldb > kMaxDimension || ldc > kMaxDimension) {
    NoteDgmmGeamReject(kRDimTooLarge);
    return false;
  }
  const int64_t a_span = (ta == 0) ? (n - 1) * lda + m : (m - 1) * lda + n;
  const int64_t b_span = (tb == 0) ? (n - 1) * ldb + m : (m - 1) * ldb + n;
  if (a_span > kMaxDimension || b_span > kMaxDimension ||
      (n - 1) * ldc + m > kMaxDimension) {
    NoteDgmmGeamReject(kRDimTooLarge);
    return false;
  }
  // ⑦ pointer mode == HOST（DEVICE → 转发 = hybrid 正常面；gptr 探针官方 DEVICE
  //    模式正确计算 → 转发语义安全）。
  if (!CheckPointerModeHostGeam(handle)) {
    return false;
  }
  // ⑧ stream。
  CUstream stream = nullptr;
  if (!ResolveStream(handle, &stream)) {
    NoteDgmmGeamReject(kRStream);
    return false;
  }
  // ⑨ 混叠（C==A/B ∧ 对应 trans≠N：官方 rc=7 静默拒 —— galias catt/ca2/cbt 全 4T
  //    钉死 → 转发忠实复刻 rc=7；C==A/B ∧ N/N：官方正确计算（can/cb/cab）+ 本内核
  //    同元素读写同线程内安全 → 本地）。部分重叠不检测（沿先例，诚实标注）。
  if ((C == A || C == B) && (ta != 0 || tb != 0)) {
    NoteDgmmGeamReject(kRAliasing);
    return false;
  }

  opencuda::kernels::GeamProblem p;
  p.a = A;
  p.b = B;
  p.c = C;
  p.alpha = alpha;  // host 指针（pointer mode HOST 已确认；启动器按类型解引用按值传）。
  p.beta = beta;
  p.m = static_cast<int>(m);
  p.n = static_cast<int>(n);
  p.lda = static_cast<int>(lda);
  p.ldb = static_cast<int>(ldb);
  p.ldc = static_cast<int>(ldc);
  p.ta = ta;
  p.tb = tb;
  p.stream = stream;
  const int lrc = opencuda::kernels::LaunchGeam(type, p);
  return FinishDgmmGeamLocal(lrc, opencuda::cublas::kDgmmGeamOpGeam, type_fam, symbol, status);
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// dgmm base（4 个）—— 强定义写在一行（gen_forwarders 自动剔除弱桩）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSdgmm(cublasHandle_t handle, cublasSideMode_t mode, int m, int n, const float* A, int lda, const float* x, int incx, float* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalDgmm(handle, NormalizeMode(mode), m, n, A, lda, x, incx, C, ldc, DgmmGeamType::kF32, opencuda::cublas::kDgmmGeamTS, "cublasSdgmm", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SdgmmFn>("cublas", "cublasSdgmm", handle, mode, m, n, A, lda, x, incx, C, ldc);
}

extern "C" cublasStatus_t cublasDdgmm(cublasHandle_t handle, cublasSideMode_t mode, int m, int n, const double* A, int lda, const double* x, int incx, double* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalDgmm(handle, NormalizeMode(mode), m, n, A, lda, x, incx, C, ldc, DgmmGeamType::kF64, opencuda::cublas::kDgmmGeamTD, "cublasDdgmm", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DdgmmFn>("cublas", "cublasDdgmm", handle, mode, m, n, A, lda, x, incx, C, ldc);
}

extern "C" cublasStatus_t cublasCdgmm(cublasHandle_t handle, cublasSideMode_t mode, int m, int n, const cuComplex* A, int lda, const cuComplex* x, int incx, cuComplex* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalDgmm(handle, NormalizeMode(mode), m, n, A, lda, x, incx, C, ldc, DgmmGeamType::kC32, opencuda::cublas::kDgmmGeamTC, "cublasCdgmm", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CdgmmFn>("cublas", "cublasCdgmm", handle, mode, m, n, A, lda, x, incx, C, ldc);
}

extern "C" cublasStatus_t cublasZdgmm(cublasHandle_t handle, cublasSideMode_t mode, int m, int n, const cuDoubleComplex* A, int lda, const cuDoubleComplex* x, int incx, cuDoubleComplex* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalDgmm(handle, NormalizeMode(mode), m, n, A, lda, x, incx, C, ldc, DgmmGeamType::kZ64, opencuda::cublas::kDgmmGeamTZ, "cublasZdgmm", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZdgmmFn>("cublas", "cublasZdgmm", handle, mode, m, n, A, lda, x, incx, C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// dgmm _64（4 个；int64 维度 → ⑦ 范围检查）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSdgmm_64(cublasHandle_t handle, cublasSideMode_t mode, int64_t m, int64_t n, const float* A, int64_t lda, const float* x, int64_t incx, float* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalDgmm(handle, NormalizeMode(mode), m, n, A, lda, x, incx, C, ldc, DgmmGeamType::kF32, opencuda::cublas::kDgmmGeamTS, "cublasSdgmm_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Sdgmm64Fn>("cublas", "cublasSdgmm_64", handle, mode, m, n, A, lda, x, incx, C, ldc);
}

extern "C" cublasStatus_t cublasDdgmm_64(cublasHandle_t handle, cublasSideMode_t mode, int64_t m, int64_t n, const double* A, int64_t lda, const double* x, int64_t incx, double* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalDgmm(handle, NormalizeMode(mode), m, n, A, lda, x, incx, C, ldc, DgmmGeamType::kF64, opencuda::cublas::kDgmmGeamTD, "cublasDdgmm_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Ddgmm64Fn>("cublas", "cublasDdgmm_64", handle, mode, m, n, A, lda, x, incx, C, ldc);
}

extern "C" cublasStatus_t cublasCdgmm_64(cublasHandle_t handle, cublasSideMode_t mode, int64_t m, int64_t n, const cuComplex* A, int64_t lda, const cuComplex* x, int64_t incx, cuComplex* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalDgmm(handle, NormalizeMode(mode), m, n, A, lda, x, incx, C, ldc, DgmmGeamType::kC32, opencuda::cublas::kDgmmGeamTC, "cublasCdgmm_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Cdgmm64Fn>("cublas", "cublasCdgmm_64", handle, mode, m, n, A, lda, x, incx, C, ldc);
}

extern "C" cublasStatus_t cublasZdgmm_64(cublasHandle_t handle, cublasSideMode_t mode, int64_t m, int64_t n, const cuDoubleComplex* A, int64_t lda, const cuDoubleComplex* x, int64_t incx, cuDoubleComplex* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalDgmm(handle, NormalizeMode(mode), m, n, A, lda, x, incx, C, ldc, DgmmGeamType::kZ64, opencuda::cublas::kDgmmGeamTZ, "cublasZdgmm_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zdgmm64Fn>("cublas", "cublasZdgmm_64", handle, mode, m, n, A, lda, x, incx, C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// geam base（4 个）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSgeam(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, const float* alpha, const float* A, int lda, const float* beta, const float* B, int ldb, float* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGeam(handle, NormalizeTrans(transa), NormalizeTrans(transb), m, n, alpha, A, lda, beta, B, ldb, C, ldc, DgmmGeamType::kF32, opencuda::cublas::kDgmmGeamTS, "cublasSgeam", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<SgeamFn>("cublas", "cublasSgeam", handle, transa, transb, m, n, alpha, A, lda, beta, B, ldb, C, ldc);
}

extern "C" cublasStatus_t cublasDgeam(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, const double* alpha, const double* A, int lda, const double* beta, const double* B, int ldb, double* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGeam(handle, NormalizeTrans(transa), NormalizeTrans(transb), m, n, alpha, A, lda, beta, B, ldb, C, ldc, DgmmGeamType::kF64, opencuda::cublas::kDgmmGeamTD, "cublasDgeam", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<DgeamFn>("cublas", "cublasDgeam", handle, transa, transb, m, n, alpha, A, lda, beta, B, ldb, C, ldc);
}

extern "C" cublasStatus_t cublasCgeam(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, const cuComplex* alpha, const cuComplex* A, int lda, const cuComplex* beta, const cuComplex* B, int ldb, cuComplex* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGeam(handle, NormalizeTrans(transa), NormalizeTrans(transb), m, n, alpha, A, lda, beta, B, ldb, C, ldc, DgmmGeamType::kC32, opencuda::cublas::kDgmmGeamTC, "cublasCgeam", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<CgeamFn>("cublas", "cublasCgeam", handle, transa, transb, m, n, alpha, A, lda, beta, B, ldb, C, ldc);
}

extern "C" cublasStatus_t cublasZgeam(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int lda, const cuDoubleComplex* beta, const cuDoubleComplex* B, int ldb, cuDoubleComplex* C, int ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGeam(handle, NormalizeTrans(transa), NormalizeTrans(transb), m, n, alpha, A, lda, beta, B, ldb, C, ldc, DgmmGeamType::kZ64, opencuda::cublas::kDgmmGeamTZ, "cublasZgeam", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<ZgeamFn>("cublas", "cublasZgeam", handle, transa, transb, m, n, alpha, A, lda, beta, B, ldb, C, ldc);
}

// ════════════════════════════════════════════════════════════════════════════
// geam _64（4 个；int64 维度 → ⑥ 范围检查）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSgeam_64(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int64_t m, int64_t n, const float* alpha, const float* A, int64_t lda, const float* beta, const float* B, int64_t ldb, float* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGeam(handle, NormalizeTrans(transa), NormalizeTrans(transb), m, n, alpha, A, lda, beta, B, ldb, C, ldc, DgmmGeamType::kF32, opencuda::cublas::kDgmmGeamTS, "cublasSgeam_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Sgeam64Fn>("cublas", "cublasSgeam_64", handle, transa, transb, m, n, alpha, A, lda, beta, B, ldb, C, ldc);
}

extern "C" cublasStatus_t cublasDgeam_64(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int64_t m, int64_t n, const double* alpha, const double* A, int64_t lda, const double* beta, const double* B, int64_t ldb, double* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGeam(handle, NormalizeTrans(transa), NormalizeTrans(transb), m, n, alpha, A, lda, beta, B, ldb, C, ldc, DgmmGeamType::kF64, opencuda::cublas::kDgmmGeamTD, "cublasDgeam_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Dgeam64Fn>("cublas", "cublasDgeam_64", handle, transa, transb, m, n, alpha, A, lda, beta, B, ldb, C, ldc);
}

extern "C" cublasStatus_t cublasCgeam_64(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int64_t m, int64_t n, const cuComplex* alpha, const cuComplex* A, int64_t lda, const cuComplex* beta, const cuComplex* B, int64_t ldb, cuComplex* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGeam(handle, NormalizeTrans(transa), NormalizeTrans(transb), m, n, alpha, A, lda, beta, B, ldb, C, ldc, DgmmGeamType::kC32, opencuda::cublas::kDgmmGeamTC, "cublasCgeam_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Cgeam64Fn>("cublas", "cublasCgeam_64", handle, transa, transb, m, n, alpha, A, lda, beta, B, ldb, C, ldc);
}

extern "C" cublasStatus_t cublasZgeam_64(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int64_t m, int64_t n, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int64_t lda, const cuDoubleComplex* beta, const cuDoubleComplex* B, int64_t ldb, cuDoubleComplex* C, int64_t ldc) {
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (TryLocalGeam(handle, NormalizeTrans(transa), NormalizeTrans(transb), m, n, alpha, A, lda, beta, B, ldb, C, ldc, DgmmGeamType::kZ64, opencuda::cublas::kDgmmGeamTZ, "cublasZgeam_64", &status)) {
    return status;
  }
  return opencuda::forward::ForwardCallInLibrary<Zgeam64Fn>("cublas", "cublasZgeam_64", handle, transa, transb, m, n, alpha, A, lda, beta, B, ldb, C, ldc);
}

// ── 对外观测钩子（opencuda_cublas_dgmmgeam_* → 被 cublas 产物 hook_patterns
//    导出；零行为变化）──────────────────────────────────────────────────────────

// dgmm/geam 族本地路径累计次数（总）。
extern "C" unsigned long long opencuda_cublas_dgmmgeam_local_count(void) {
  opencuda::cublas::DgmmGeamStats& stats = opencuda::cublas::DgmmGeamStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local;
}
// dgmm 操作本地路径累计次数（分操作计数 —— 任务书要求）。
extern "C" unsigned long long opencuda_cublas_dgmmgeam_dgmm_local_count(void) {
  opencuda::cublas::DgmmGeamStats& stats = opencuda::cublas::DgmmGeamStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.dgmm_local;
}
// geam 操作本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_dgmmgeam_geam_local_count(void) {
  opencuda::cublas::DgmmGeamStats& stats = opencuda::cublas::DgmmGeamStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.geam_local;
}
// S 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_dgmmgeam_s_local_count(void) {
  opencuda::cublas::DgmmGeamStats& stats = opencuda::cublas::DgmmGeamStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.s_local;
}
// D 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_dgmmgeam_d_local_count(void) {
  opencuda::cublas::DgmmGeamStats& stats = opencuda::cublas::DgmmGeamStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.d_local;
}
// C 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_dgmmgeam_c_local_count(void) {
  opencuda::cublas::DgmmGeamStats& stats = opencuda::cublas::DgmmGeamStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.c_local;
}
// Z 类型本地路径累计次数。
extern "C" unsigned long long opencuda_cublas_dgmmgeam_z_local_count(void) {
  opencuda::cublas::DgmmGeamStats& stats = opencuda::cublas::DgmmGeamStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.z_local;
}
// 某个准入拒绝原因的累计次数。reason 越界返回 0。
extern "C" unsigned long long opencuda_cublas_dgmmgeam_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kDgmmGeamRejectReasonCount) {
    return 0;
  }
  opencuda::cublas::DgmmGeamStats& stats = opencuda::cublas::DgmmGeamStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}
// 一行摘要（「name=count;...;local=N;dgmm_local=..;geam_local=..」）。返回内部缓冲指针（调用方不得保存/跨线程）。
extern "C" const char* opencuda_cublas_dgmmgeam_reject_summary(void) {
  opencuda::cublas::DgmmGeamStats& stats = opencuda::cublas::DgmmGeamStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}
// 清空全部准入计数与摘要（单测/差分每个用例开始前调用）。
extern "C" void opencuda_cublas_dgmmgeam_admit_reset_stats(void) {
  opencuda::cublas::DgmmGeamStats& stats = opencuda::cublas::DgmmGeamStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kDgmmGeamRejectReasonCount; ++reason) {
    stats.reject[static_cast<size_t>(reason)] = 0;
  }
  stats.local = 0;
  stats.s_local = 0;
  stats.d_local = 0;
  stats.c_local = 0;
  stats.z_local = 0;
  stats.dgmm_local = 0;
  stats.geam_local = 0;
  stats.summary.clear();
}
