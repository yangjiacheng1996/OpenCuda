// OpenCuda · 自写内核 · tpsv packed + tbsv band 三角求解族的主机侧启动器接口（SA-0134）
//
// 任务：T-cublas-v1-l3-tpsvtbsv · SA-0134（阶段 3 批 10：tpsv/tbsv 24 符号）。
//
// ── 与 trsv_launcher.h 的关系 ─────────────────────────────────────────────────
//
// 机制**完全同款**（驱动 API + 运行时 dlopen + 按上下文缓存模块），差异：
//
//   1. **两个启动函数**（LaunchTpsv / LaunchTbsv）—— packed 与 band 是两套存储
//      寻址（见 tpsv_tbsv_kernel.cu 头注释：第 5 扩展点复核结论 —— 独立内核）。
//   2. **单线程顺序替换**（grid=1, block=1）—— 与 trsv 同款串行递推；in-place
//      天然安全（先读 x[i]=b[i] 后写）→ 无 scratch。
//   3. **无 alpha/beta**（tpsv/tbsv 无标量 → pointer mode 面不存在 —— ptrmode_S
//      探针钉死：DEVICE 模式与 HOST 逐位一致）→ 启动器不解引用标量、不查指针模式。
//   4. tpsv 无 lda（packed 长度 n(n+1)/2 由 n 决定）；tbsv 有 k + lda。
//
// 调用方：cublas tpsv/tbsv 族（cublas_tpsv_tbsv_family.cc）+ 单元测试。

#ifndef OPENCUDA_KERNELS_TPSV_TBSV_LAUNCHER_H_
#define OPENCUDA_KERNELS_TPSV_TBSV_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

// 类型（与 tpsv_tbsv_kernel.cu 的 extern "C" 入口后缀对应）。
enum class TpsvTbsvType {
  kF32 = 0,  // S 族：float
  kF64,      // D 族：double
  kC32,      // C 族：cuComplex
  kZ64,      // Z 族：cuDoubleComplex
};

// 一次 tpsv 的完整描述（解 op(A)·x = b；**x 既读（b）既写（解）** —— in-place；
// AP = packed 三角，长度 n(n+1)/2，布局见内核头注释）。
struct TpsvProblem {
  const void* ap = nullptr;  // AP（packed；元素类型随 type）
  void* x = nullptr;         // x（长 n；既读既写 —— 入参 b，出参解）
  int n = 0;                 // 维度（> 0；准入保证）
  int uplo = 0;              // 0 = LOWER；1 = UPPER
  int trans = 0;             // 0 = N；1 = T；2 = C（共轭转置 —— 内核表达共轭）
  int diag = 0;              // 0 = NON_UNIT；1 = UNIT
  void* stream = nullptr;    // cudaStream_t（不透明）；nullptr = 默认流
};

// 一次 tbsv 的完整描述（A = n 列 × lda 行带存储，lda >= k+1；k = 带宽度，
// k=0 合法（纯对角）；k > n-1 合法（带被矩阵尺寸截断 —— micro_kn5 探针钉死））。
struct TbsvProblem {
  const void* a = nullptr;  // A（band；元素类型随 type）
  void* x = nullptr;        // x（长 n；既读既写）
  int n = 0;                // 维度（> 0；准入保证）
  int k = 0;                // 带宽度（>= 0；准入保证）
  int lda = 0;              // A leading dimension（>= k+1；准入保证）
  int uplo = 0;             // 0 = LOWER；1 = UPPER
  int trans = 0;            // 0 = N；1 = T；2 = C
  int diag = 0;             // 0 = NON_UNIT；1 = UNIT
  void* stream = nullptr;   // cudaStream_t（不透明）；nullptr = 默认流
};

// 启动（返回值语义与 LaunchTrsv 一致：0 = 成功；kGemmNoContext = 无当前
// 上下文（上层应转发放行）；其他 = CUresult 原样透传）。
int LaunchTpsv(TpsvTbsvType type, const TpsvProblem& problem);
int LaunchTbsv(TpsvTbsvType type, const TbsvProblem& problem);

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_TPSV_TBSV_LAUNCHER_H_
