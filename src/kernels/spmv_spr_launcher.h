// OpenCuda · 自写内核 · spmv/spr/spr2 对称 packed 族的主机侧启动器接口（SA-0135）
//
// 任务：T-cublas-v1-l3-spmvsprs · SA-0135（阶段 3 批 11：18 符号）。
//
// ── 与 tpsv_tbsv_launcher.h / symmhemm_launcher.h 的关系 ────────────────────────
//
// 机制**完全同款**（驱动 API + 运行时 dlopen + 按上下文缓存模块），差异：
//
//   1. **三个启动函数**（LaunchSpmv / LaunchSpr / LaunchSpr2）—— spmv 是 matvec
//      （grid-stride 一输出元素一线程），spr/spr2 是 packed 更新（column-per-block）。
//   2. **仅 2 类型**（kF32 / kF64）—— 本族仅实数（复数无 spmv/spr/spr2 ——
//      fact-base 实核 + cublas_api.h 实核）。
//   3. **alpha/beta host 指针按值解引用传内核**（symmhemm 同款）：family 层准入
//      已确认 pointer mode == HOST（v2）/ v1 传值栈地址；DEVICE 指针模式 → family
//      层转发（hybrid 正常面 —— pm_* 探针：官方 DEVICE 与 HOST 逐位一致）。
//   4. spr/spr2 **无 beta**（签名头文件实核）。
//
// 调用方：cublas spmv/spr/spr2 族（cublas_spmv_spr_family.cc）+ 单元测试。

#ifndef OPENCUDA_KERNELS_SPMV_SPR_LAUNCHER_H_
#define OPENCUDA_KERNELS_SPMV_SPR_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

// 类型（与 spmv_spr_kernel.cu 的 extern "C" 入口后缀对应；仅实数）。
enum class SpmvSprType {
  kF32 = 0,  // S 族：float
  kF64,      // D 族：double
};

// 一次 spmv 的完整描述（y := α·A·x + β·y；AP = packed 对称三角，长度 n(n+1)/2，
// 布局 H0 见内核头注释；镜像读取）。
struct SpmvProblem {
  const void* ap = nullptr;   // AP（packed 只读；元素类型随 type）
  const void* x = nullptr;    // x（长 n；只读）
  void* y = nullptr;          // y（长 n；既读（β·y 分支）既写）
  int n = 0;                  // 维度（> 0；准入保证）
  int uplo = 0;               // 0 = LOWER；1 = UPPER
  const void* alpha = nullptr;  // host 指针（准入已确认 HOST 模式 / v1 栈地址）
  const void* beta = nullptr;   // 同上
  void* stream = nullptr;       // cudaStream_t（不透明）；nullptr = 默认流
};

// 一次 spr 的完整描述（AP := α·x·xᵀ + AP；**in-place 读改写**；无 beta）。
struct SprProblem {
  void* ap = nullptr;         // AP（packed；既读（β·A 项——α≠0 时朴素读）既写）
  const void* x = nullptr;    // x（长 n；只读）
  int n = 0;                  // 维度（> 0；准入保证）
  int uplo = 0;               // 0 = LOWER；1 = UPPER
  const void* alpha = nullptr;  // host 指针
  void* stream = nullptr;
};

// 一次 spr2 的完整描述（AP := α·(x·yᵀ + y·xᵀ) + AP；**in-place**；无 beta）。
struct Spr2Problem {
  void* ap = nullptr;         // AP（packed；in-place）
  const void* x = nullptr;    // x（长 n；只读）
  const void* y = nullptr;    // y（长 n；只读）
  int n = 0;                  // 维度（> 0；准入保证）
  int uplo = 0;               // 0 = LOWER；1 = UPPER
  const void* alpha = nullptr;  // host 指针
  void* stream = nullptr;
};

// 启动（返回值语义与 LaunchTpsv / LaunchSymmHemm 一致：0 = 成功；
// kGemmNoContext = 无当前上下文（上层应转发放行）；其他 = CUresult 原样透传）。
int LaunchSpmv(SpmvSprType type, const SpmvProblem& problem);
int LaunchSpr(SpmvSprType type, const SprProblem& problem);
int LaunchSpr2(SpmvSprType type, const Spr2Problem& problem);

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_SPMV_SPR_LAUNCHER_H_
