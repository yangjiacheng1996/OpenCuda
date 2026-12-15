// OpenCuda · 自写内核 · tpttr/trttp 三角 packed↔full 转换族的主机侧启动器接口
// （SA-0136）
//
// 任务：T-cublas-v1-l3-smallconv · SA-0136（阶段 3 批 12：tpttr/trttp 8 符号）。
//
// ── 与 tpsv_tbsv_launcher.h / spmv_spr_launcher.h 的关系 ────────────────────────
//
// 机制**完全同款**（驱动 API + 运行时 dlopen + 按上下文缓存模块），差异：
//
//   1. **两个启动函数**（LaunchTpttr / LaunchTrttp）—— 同一转换主体的两个方向
//      （packed→full / full→packed），内核入口分开（PTX C 名）。
//   2. **4 类型**（kF32/kF64/kC32/kZ64）—— 本族全 dtype（复数纯搬运，无共轭）。
//   3. **无 alpha/beta**（转换族无标量 → pointer mode 面不存在；tpsv/dgmm 先例）
//      → 启动器不解引用标量、不查指针模式。
//   4. **grid-stride 一元素一线程**（total = n*lda，block=256；spmv 同款
//      GridConfig）—— 纯搬运无递推依赖。
//
// 调用方：cublas tpttr/trttp 族（cublas_tpttr_trttp_family.cc）+ 单元测试。

#ifndef OPENCUDA_KERNELS_TPTTR_TRTTP_LAUNCHER_H_
#define OPENCUDA_KERNELS_TPTTR_TRTTP_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

// 类型（与 tpttr_trttp_kernel.cu 的 extern "C" 入口后缀对应）。
enum class TpttrTrttpType {
  kF32 = 0,  // S 族：float
  kF64,      // D 族：double
  kC32,      // C 族：cuComplex
  kZ64,      // Z 族：cuDoubleComplex
};

// 一次 tpttr 的完整描述（AP packed → A full；**只写 uplo 三角**，非三角/padding
// 原样保留 —— 探针钉死）。
struct TpttrProblem {
  const void* ap = nullptr;  // AP（packed 只读；元素类型随 type）
  void* a = nullptr;         // A（full n 列 × lda 行；只写 uplo 三角）
  int n = 0;                 // 维度（> 0；准入保证）
  int lda = 0;               // A leading dimension（>= n；准入保证）
  int uplo = 0;              // 0 = LOWER；1 = UPPER
  void* stream = nullptr;    // cudaStream_t（不透明）；nullptr = 默认流
};

// 一次 trttp 的完整描述（A full → AP packed；**只读 uplo 三角**）。
struct TrttpProblem {
  const void* a = nullptr;   // A（full n 列 × lda 行；只读 uplo 三角）
  void* ap = nullptr;        // AP（packed 长 n(n+1)/2；全写）
  int n = 0;
  int lda = 0;
  int uplo = 0;
  void* stream = nullptr;
};

// 启动（返回值语义与 LaunchTpsv / LaunchSpmv 一致：0 = 成功；
// kGemmNoContext = 无当前上下文（上层应转发放行）；其他 = CUresult 原样透传）。
int LaunchTpttr(TpttrTrttpType type, const TpttrProblem& problem);
int LaunchTrttp(TpttrTrttpType type, const TrttpProblem& problem);

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_TPTTR_TRTTP_LAUNCHER_H_
