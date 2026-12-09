// OpenCuda · cuBLAS · typed GEMM 族的**对外观测钩子**（opencuda_cublas_typedgemm_*）
//
// 任务：T-cublas-typed-gemm-family · SA-0115
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   单元测试要**证明**「走的是本地路径」而不是「走的是转发路径」—— 光看返回值
//   与数值区分不了（本地路径必须与官方一致才有意义）。钩子 = 转发层即探针
//   （AGENTS.md §6.2）：本地路径 +1，转发路径不变。
//
//   计数体在 cublas_typed_gemm_stats.h（inline + 函数内 static → 全产物唯一一份；
//   S/D/C/Z 四族的实现文件共享同一套计数器）。
//
// ── 归属与导出 ──────────────────────────────────────────────────────────────
//
//   本文件在 src/libcudart/cublas/ → 只进 libcublas.so.13 产物；
//   钩子名匹配 carriers.toml 的 hook_patterns = ["opencuda_cublas_*"] → 被导出。
//   ⚠ 不与其它产物的钩子重名（libcublasLt 的 opencuda_* / libcudnn 的
//   opencuda_cudnn_* 前缀都不同 —— 产物体检「导出符号集两两交集」判据）。
//
// ── 分层 ────────────────────────────────────────────────────────────────────
//
//   层 ①（本批第一交付）：stats 钩子（local / reject / summary / reset）。
//   层 ②/③ 追加：fp64 / 复数 / 3m 的内核启动计数钩子（路由证明的「实际启动」
//   维度；fp32 的启动计数沿用既有 opencuda_cublas_gemm_fp32_launch_count）。

#include <cuda.h>

#include <mutex>

#include "kernels/gemm_complex_launcher.h"
#include "kernels/gemm_fp64_launcher.h"
#include "libcudart/cublas/cublas_typed_gemm_stats.h"

// ── stats 钩子 ──────────────────────────────────────────────────────────────

// typed GEMM 族本地路径累计次数（四族之和）。
extern "C" unsigned long long opencuda_cublas_typedgemm_local_count(void) {
  opencuda::cublas::TypedGemmStats& stats = opencuda::cublas::TypedGemmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local;
}
// S 族本地路径累计次数（fp32，含 SgemmEx；Sgemm base 是 EP 转发不计）。
extern "C" unsigned long long opencuda_cublas_typedgemm_s_local_count(void) {
  opencuda::cublas::TypedGemmStats& stats = opencuda::cublas::TypedGemmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.s_local;
}
// D 族本地路径累计次数（fp64）。
extern "C" unsigned long long opencuda_cublas_typedgemm_d_local_count(void) {
  opencuda::cublas::TypedGemmStats& stats = opencuda::cublas::TypedGemmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.d_local;
}
// C 族本地路径累计次数（复数 fp32，含 CgemmEx 与 C 族 3m）。
extern "C" unsigned long long opencuda_cublas_typedgemm_c_local_count(void) {
  opencuda::cublas::TypedGemmStats& stats = opencuda::cublas::TypedGemmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.c_local;
}
// Z 族本地路径累计次数（复数 fp64，含 Z 族 3m）。
extern "C" unsigned long long opencuda_cublas_typedgemm_z_local_count(void) {
  opencuda::cublas::TypedGemmStats& stats = opencuda::cublas::TypedGemmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.z_local;
}
// C 族 3m 变体本地路径累计次数（c_local 的子集；路由证明用）。
extern "C" unsigned long long opencuda_cublas_typedgemm_c3m_local_count(void) {
  opencuda::cublas::TypedGemmStats& stats = opencuda::cublas::TypedGemmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.c3m_local;
}
// Z 族 3m 变体本地路径累计次数（z_local 的子集；路由证明用）。
extern "C" unsigned long long opencuda_cublas_typedgemm_z3m_local_count(void) {
  opencuda::cublas::TypedGemmStats& stats = opencuda::cublas::TypedGemmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.z3m_local;
}
// 某个准入拒绝原因的累计次数。reason 越界返回 0。
extern "C" unsigned long long opencuda_cublas_typedgemm_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cublas::kTypedGemmRejectReasonCount) {
    return 0;
  }
  opencuda::cublas::TypedGemmStats& stats = opencuda::cublas::TypedGemmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}
// 一行摘要（「name=count;...;local=N」）。返回内部缓冲指针（调用方不得保存/跨线程）。
extern "C" const char* opencuda_cublas_typedgemm_reject_summary(void) {
  opencuda::cublas::TypedGemmStats& stats = opencuda::cublas::TypedGemmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}
// 清空全部准入计数与摘要（单测/差分每个用例开始前调用）。
extern "C" void opencuda_cublas_typedgemm_admit_reset_stats(void) {
  opencuda::cublas::TypedGemmStats& stats = opencuda::cublas::TypedGemmStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cublas::kTypedGemmRejectReasonCount; ++reason) {
    stats.reject[reason] = 0;
  }
  stats.local = 0;
  stats.s_local = 0;
  stats.d_local = 0;
  stats.c_local = 0;
  stats.z_local = 0;
  stats.c3m_local = 0;
  stats.z3m_local = 0;
  stats.summary.clear();
}

// ── 内核启动计数钩子（层 ②/③ 追加；区分「准入通过」与「实际启动」）──────────────
// fp64 内核启动成功总次数（D 族路由证明的「实际启动」维度）。
extern "C" unsigned long long opencuda_cublas_typedgemm_fp64_launch_count(void) {
  return opencuda::kernels::GemmFp64LaunchCount();
}
// C 族 4m 复数内核启动成功总次数。
extern "C" unsigned long long opencuda_cublas_typedgemm_cplx32_launch_count(void) {
  return opencuda::kernels::GemmCplx32LaunchCount();
}
// Z 族 4m 复数内核启动成功总次数。
extern "C" unsigned long long opencuda_cublas_typedgemm_zcplx64_launch_count(void) {
  return opencuda::kernels::GemmZcplx64LaunchCount();
}