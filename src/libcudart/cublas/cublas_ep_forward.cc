// OpenCuda · cuBLAS · **EP 出口**（按设计转发）：typed asum 12 + Ex untyped
// reduce 8（AsumEx/DotEx/DotcEx/Nrm2Ex × {,_64}）—— 20 个强定义
//
// 任务：T-cublas-v1-l1-ex-family · SA-0117（类 (iii) 爬坡第八 batch）
//
// ── 为什么是 EP（证据链，2026-12-10 ~/sa0117/probe/ + SA-0114 先例）──────────────
//
//   * **asum 累加序净室不可复刻**：asum = sum|x| 的官方累加序经判别输入（全尾数
//     熵）+ 候选空间（顺序/树/条带 k∈{2..256}/分块/wide/vec4）扫描 —— **所有 n 上
//     无一候选全命中**（best stripe128 = 46/48 n；结构按 n 变化 = SA-0114 dot/nrm2
//     同款签名「序固定（det 探针 4 op × 3 trial 逐位确定）≠ 序可复刻」）→
//     不硬做、不猜、不伪 T（任务书 §六 PM 预声明裁决）。
//   * **复数判据已钉死 = L1（|re|+|im|）**（cplxjudge 探针 x0=(3,4)→7，非
//     hypot=5；与 amax 的 hypot **不同**）—— 记录在案供未来复刻批，但累加结构
//     不透明 → 本批 EP。
//   * **Ex 同构组合与 typed 逐位一致**（exfam 探针 bitwise=1：asumex32/64 +
//     dotex32/64 + dotcex32/64 + nrm2ex32/64）→ typed EP 结论（SA-0114 dot/nrm2
//     30 个 + 本批 asum 12 个）**自动传导**到 Ex 8 个。
//   * AsumEx 复数（C_32F/C_64F）官方 rc=15（typed 支持但 Ex 不支持 —— 准入面
//     逐符号钉死）；DotEx/Nrm2Ex/AsumEx R_16F rc=15（与 IamaxEx half rc=0 不同）；
//     未知 xType rc=7/15 —— 全部转发（EP 不做准入分派，官方自己面对）。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D）：20 个符号全部由 libcublas.so.13 导出；libcublasLt 不导出 →
// 库标识 = "cublas"。钩子 opencuda_cublas_ep_* 只出现在本产物（carriers hook）。
//
// ── 签名陷阱与注释风格（SA-0097/0105/0111/0112/0113/0114 同款纪律）──────────────────
//
//   * 兜底转发一律**显式 typedef**（20 个 Fn 手写，逐字对齐 cublas_api.h / cublas.h）；
//   * gen_forwarders.py 按「行首完整定义形态」扫强定义 → 强定义**写在一行里**，
//     且本文件只用 // 行注释、注释里不写任何符号的完整定义形态；
//   * v1 base 名在 cublas_v2.h 有 #define → _v2 兼容宏，但本文件**不含** cublas_v2.h
//     → 定义不被改写。

#include <cublas_api.h>
#include <cuda.h>  // CUresult / CUstream（不调用任何驱动的头文件函数）

#include <cstdint>
#include <dlfcn.h>
#include <mutex>

#include "forward/forward_dispatch.h"
#include "libcudart/cublas/cublas_ep_forward_stats.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

using opencuda::cublas::NoteEpForward;

// ── 20 个官方签名的显式 typedef（逐字对齐 cublas_api.h / cublas.h）─────────────
// asum v2（4）。
using SasumV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const float*, int, float*);
using DasumV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const double*, int, double*);
using ScasumV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const cuComplex*, int, float*);
using DzasumV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const cuDoubleComplex*, int, double*);
// asum v2_64（4）。
using Sasum64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const float*, int64_t, float*);
using Dasum64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const double*, int64_t, double*);
using Scasum64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const cuComplex*, int64_t, float*);
using Dzasum64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const cuDoubleComplex*, int64_t, double*);
// asum v1（4）：返回值传值。
using SasumV1Fn = float (*)(int, const float*, int);
using DasumV1Fn = double (*)(int, const double*, int);
using ScasumV1Fn = float (*)(int, const cuComplex*, int);
using DzasumV1Fn = double (*)(int, const cuDoubleComplex*, int);
// Ex（8）：AsumEx（2）+ DotEx（2）+ DotcEx（2）+ Nrm2Ex（2）。
using AsumExFn = cublasStatus_t (*)(cublasHandle_t, int, const void*, cudaDataType, int, void*, cudaDataType, cudaDataType);
using AsumEx64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const void*, cudaDataType, int64_t, void*, cudaDataType, cudaDataType);
using DotExFn = cublasStatus_t (*)(cublasHandle_t, int, const void*, cudaDataType, int, const void*, cudaDataType, int, void*, cudaDataType, cudaDataType);
using DotEx64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const void*, cudaDataType, int64_t, const void*, cudaDataType, int64_t, void*, cudaDataType, cudaDataType);
using DotcExFn = cublasStatus_t (*)(cublasHandle_t, int, const void*, cudaDataType, int, const void*, cudaDataType, int, void*, cudaDataType, cudaDataType);
using DotcEx64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const void*, cudaDataType, int64_t, const void*, cudaDataType, int64_t, void*, cudaDataType, cudaDataType);
using Nrm2ExFn = cublasStatus_t (*)(cublasHandle_t, int, const void*, cudaDataType, int, void*, cudaDataType, cudaDataType);
using Nrm2Ex64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const void*, cudaDataType, int64_t, void*, cudaDataType, cudaDataType);

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// typed asum · v2（4 个）—— EP：强定义存在但一律转发（asum_ep 计数）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSasum_v2(cublasHandle_t handle, int n, const float* x, int incx, float* result) {
  NoteEpForward(opencuda::cublas::kEpForwardAsum);
  return opencuda::forward::ForwardCallInLibrary<SasumV2Fn>("cublas", "cublasSasum_v2", handle, n, x, incx, result);
}

extern "C" cublasStatus_t cublasDasum_v2(cublasHandle_t handle, int n, const double* x, int incx, double* result) {
  NoteEpForward(opencuda::cublas::kEpForwardAsum);
  return opencuda::forward::ForwardCallInLibrary<DasumV2Fn>("cublas", "cublasDasum_v2", handle, n, x, incx, result);
}

extern "C" cublasStatus_t cublasScasum_v2(cublasHandle_t handle, int n, const cuComplex* x, int incx, float* result) {
  NoteEpForward(opencuda::cublas::kEpForwardAsum);
  return opencuda::forward::ForwardCallInLibrary<ScasumV2Fn>("cublas", "cublasScasum_v2", handle, n, x, incx, result);
}

extern "C" cublasStatus_t cublasDzasum_v2(cublasHandle_t handle, int n, const cuDoubleComplex* x, int incx, double* result) {
  NoteEpForward(opencuda::cublas::kEpForwardAsum);
  return opencuda::forward::ForwardCallInLibrary<DzasumV2Fn>("cublas", "cublasDzasum_v2", handle, n, x, incx, result);
}

// ════════════════════════════════════════════════════════════════════════════
// typed asum · v2_64（4 个）—— EP（同上）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasSasum_v2_64(cublasHandle_t handle, int64_t n, const float* x, int64_t incx, float* result) {
  NoteEpForward(opencuda::cublas::kEpForwardAsum);
  return opencuda::forward::ForwardCallInLibrary<Sasum64Fn>("cublas", "cublasSasum_v2_64", handle, n, x, incx, result);
}

extern "C" cublasStatus_t cublasDasum_v2_64(cublasHandle_t handle, int64_t n, const double* x, int64_t incx, double* result) {
  NoteEpForward(opencuda::cublas::kEpForwardAsum);
  return opencuda::forward::ForwardCallInLibrary<Dasum64Fn>("cublas", "cublasDasum_v2_64", handle, n, x, incx, result);
}

extern "C" cublasStatus_t cublasScasum_v2_64(cublasHandle_t handle, int64_t n, const cuComplex* x, int64_t incx, float* result) {
  NoteEpForward(opencuda::cublas::kEpForwardAsum);
  return opencuda::forward::ForwardCallInLibrary<Scasum64Fn>("cublas", "cublasScasum_v2_64", handle, n, x, incx, result);
}

extern "C" cublasStatus_t cublasDzasum_v2_64(cublasHandle_t handle, int64_t n, const cuDoubleComplex* x, int64_t incx, double* result) {
  NoteEpForward(opencuda::cublas::kEpForwardAsum);
  return opencuda::forward::ForwardCallInLibrary<Dzasum64Fn>("cublas", "cublasDzasum_v2_64", handle, n, x, incx, result);
}

// ════════════════════════════════════════════════════════════════════════════
// typed asum · v1 legacy（4 个）—— EP（同上；v1 毒化共享堆 → 单测不调官方 v1）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" float cublasSasum(int n, const float* x, int incx) {
  NoteEpForward(opencuda::cublas::kEpForwardAsum);
  return opencuda::forward::ForwardCallInLibrary<SasumV1Fn>("cublas", "cublasSasum", n, x, incx);
}

extern "C" double cublasDasum(int n, const double* x, int incx) {
  NoteEpForward(opencuda::cublas::kEpForwardAsum);
  return opencuda::forward::ForwardCallInLibrary<DasumV1Fn>("cublas", "cublasDasum", n, x, incx);
}

extern "C" float cublasScasum(int n, const cuComplex* x, int incx) {
  NoteEpForward(opencuda::cublas::kEpForwardAsum);
  return opencuda::forward::ForwardCallInLibrary<ScasumV1Fn>("cublas", "cublasScasum", n, x, incx);
}

extern "C" double cublasDzasum(int n, const cuDoubleComplex* x, int incx) {
  NoteEpForward(opencuda::cublas::kEpForwardAsum);
  return opencuda::forward::ForwardCallInLibrary<DzasumV1Fn>("cublas", "cublasDzasum", n, x, incx);
}

// ════════════════════════════════════════════════════════════════════════════
// Ex untyped · asum/dot/dotc/nrm2（8 个）—— EP：同构组合与 typed 逐位一致
// （exfam 探针 bitwise=1）→ typed EP 结论传导（asum_ep / dot_ep / nrm2_ep 计数）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t cublasAsumEx(cublasHandle_t handle, int n, const void* x, cudaDataType xType, int incx, void* result, cudaDataType resultType, cudaDataType executiontype) {
  NoteEpForward(opencuda::cublas::kEpForwardAsum);
  return opencuda::forward::ForwardCallInLibrary<AsumExFn>("cublas", "cublasAsumEx", handle, n, x, xType, incx, result, resultType, executiontype);
}

extern "C" cublasStatus_t cublasAsumEx_64(cublasHandle_t handle, int64_t n, const void* x, cudaDataType xType, int64_t incx, void* result, cudaDataType resultType, cudaDataType executiontype) {
  NoteEpForward(opencuda::cublas::kEpForwardAsum);
  return opencuda::forward::ForwardCallInLibrary<AsumEx64Fn>("cublas", "cublasAsumEx_64", handle, n, x, xType, incx, result, resultType, executiontype);
}

extern "C" cublasStatus_t cublasDotEx(cublasHandle_t handle, int n, const void* x, cudaDataType xType, int incx, const void* y, cudaDataType yType, int incy, void* result, cudaDataType resultType, cudaDataType executionType) {
  NoteEpForward(opencuda::cublas::kEpForwardDot);
  return opencuda::forward::ForwardCallInLibrary<DotExFn>("cublas", "cublasDotEx", handle, n, x, xType, incx, y, yType, incy, result, resultType, executionType);
}

extern "C" cublasStatus_t cublasDotEx_64(cublasHandle_t handle, int64_t n, const void* x, cudaDataType xType, int64_t incx, const void* y, cudaDataType yType, int64_t incy, void* result, cudaDataType resultType, cudaDataType executionType) {
  NoteEpForward(opencuda::cublas::kEpForwardDot);
  return opencuda::forward::ForwardCallInLibrary<DotEx64Fn>("cublas", "cublasDotEx_64", handle, n, x, xType, incx, y, yType, incy, result, resultType, executionType);
}

extern "C" cublasStatus_t cublasDotcEx(cublasHandle_t handle, int n, const void* x, cudaDataType xType, int incx, const void* y, cudaDataType yType, int incy, void* result, cudaDataType resultType, cudaDataType executionType) {
  NoteEpForward(opencuda::cublas::kEpForwardDot);
  return opencuda::forward::ForwardCallInLibrary<DotcExFn>("cublas", "cublasDotcEx", handle, n, x, xType, incx, y, yType, incy, result, resultType, executionType);
}

extern "C" cublasStatus_t cublasDotcEx_64(cublasHandle_t handle, int64_t n, const void* x, cudaDataType xType, int64_t incx, const void* y, cudaDataType yType, int64_t incy, void* result, cudaDataType resultType, cudaDataType executionType) {
  NoteEpForward(opencuda::cublas::kEpForwardDot);
  return opencuda::forward::ForwardCallInLibrary<DotcEx64Fn>("cublas", "cublasDotcEx_64", handle, n, x, xType, incx, y, yType, incy, result, resultType, executionType);
}

extern "C" cublasStatus_t cublasNrm2Ex(cublasHandle_t handle, int n, const void* x, cudaDataType xType, int incx, void* result, cudaDataType resultType, cudaDataType executionType) {
  NoteEpForward(opencuda::cublas::kEpForwardNrm2);
  return opencuda::forward::ForwardCallInLibrary<Nrm2ExFn>("cublas", "cublasNrm2Ex", handle, n, x, xType, incx, result, resultType, executionType);
}

extern "C" cublasStatus_t cublasNrm2Ex_64(cublasHandle_t handle, int64_t n, const void* x, cudaDataType xType, int64_t incx, void* result, cudaDataType resultType, cudaDataType executionType) {
  NoteEpForward(opencuda::cublas::kEpForwardNrm2);
  return opencuda::forward::ForwardCallInLibrary<Nrm2Ex64Fn>("cublas", "cublasNrm2Ex_64", handle, n, x, xType, incx, result, resultType, executionType);
}

// ── 对外观测钩子（opencuda_cublas_ep_* → 被 cublas 产物 hook_patterns 导出；零行为变化）──

// 某个 EP 族的转发累计次数。reason 越界返回 0。
extern "C" unsigned long long opencuda_cublas_ep_forward_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kEpForwardReasonCount) {
    return 0;
  }
  opencuda::cublas::EpForwardStats& stats = opencuda::cublas::EpForwardStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.count[reason];
}
// EP 转发总次数（三族之和）。
extern "C" unsigned long long opencuda_cublas_ep_forward_total(void) {
  opencuda::cublas::EpForwardStats& stats = opencuda::cublas::EpForwardStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.total;
}
// 一行摘要（「name=count;...;total=N」）。返回内部缓冲指针（调用方不得保存/跨线程）。
extern "C" const char* opencuda_cublas_ep_forward_summary(void) {
  opencuda::cublas::EpForwardStats& stats = opencuda::cublas::EpForwardStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}
// 清空全部 EP 计数与摘要（单测/差分每个用例开始前调用）。
extern "C" void opencuda_cublas_ep_admit_reset_stats(void) {
  opencuda::cublas::EpForwardStats& stats = opencuda::cublas::EpForwardStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kEpForwardReasonCount; ++reason) {
    stats.count[reason] = 0;
  }
  stats.total = 0;
  stats.summary.clear();
}
