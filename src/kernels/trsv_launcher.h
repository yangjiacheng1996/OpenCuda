// OpenCuda · 自写内核 · trsv 三角求解族的主机侧启动器接口（SA-0124）
//
// 任务：T-cublas-v1-l2-trsv · SA-0124（阶段 3 攻坚难尾首批）。
//
// ── 与 matvec_std_launcher.h 的关系 ───────────────────────────────────────────
//
// 机制**完全同款**（驱动 API + 运行时 dlopen + 按上下文缓存模块），差异：
//
//   1. 一个启动函数（LaunchTrsv）—— trsv 是单操作族（4 类型入口）。
//   2. **单线程顺序替换**（grid=1, block=1）—— 三角求解是串行递推（x[i] 依赖
//      x[0..i-1] 或 x[i+1..n-1]），block-per-output 会竞态；in-place 天然安全
//      （先读 x[i]=b[i] 后写）→ **无 scratch**（异于 trmv 两阶段）。
//   3. **无 alpha/beta**（trsv 无标量）→ 启动器不解引用标量、不查指针模式。
//
// 调用方：cublas trsv 族（cublas_trsv_family.cc）+ 单元测试。

#ifndef OPENCUDA_KERNELS_TRSV_LAUNCHER_H_
#define OPENCUDA_KERNELS_TRSV_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

// 类型（与 trsv_kernel.cu 的 extern "C" 入口后缀对应）。
enum class TrsvType {
  kF32 = 0,  // S 族：float
  kF64,      // D 族：double
  kC32,      // C 族：cuComplex
  kZ64,      // Z 族：cuDoubleComplex
};

// 一次 trsv 的完整描述（解 op(A)·x = b；**x 既读（b）既写（解）** —— in-place）。
struct TrsvProblem {
  const void* a = nullptr;  // A（n×n 列主序，lda ≥ n；元素类型随 type）
  void* x = nullptr;        // x（长 n；既读既写 —— 入参 b，出参解）
  int n = 0;                // 维度（> 0；准入保证）
  int lda = 0;              // A leading dimension（≥ n）
  int uplo = 0;             // 0 = LOWER；1 = UPPER
  int trans = 0;            // 0 = N；1 = T；2 = C（共轭转置 —— 内核表达共轭）
  int diag = 0;             // 0 = NON_UNIT；1 = UNIT
  void* stream = nullptr;   // cudaStream_t（不透明）；nullptr = 默认流
};

// 启动（返回值语义与 LaunchMatvecTrmv 一致：0 = 成功；kGemmNoContext = 无当前
// 上下文（上层应转发放行）；其他 = CUresult 原样透传）。
int LaunchTrsv(TrsvType type, const TrsvProblem& problem);

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_TRSV_LAUNCHER_H_
