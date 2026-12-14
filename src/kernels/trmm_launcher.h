// OpenCuda · 自写内核 · trmm 三角矩阵乘族的主机侧启动器接口（SA-0130）
//
// 任务：T-cublas-v1-l3-trmm · SA-0130（阶段 3 批 6：(S|D|C|Z)trmm{,_v2,_v2_64} 12 符号）。
//
// ── 与 trsm_launcher.h / symmhemm_launcher.h 的关系 ─────────────────────────────
//
// 机制**完全同款**（驱动 API + 运行时 dlopen + 按上下文缓存模块），差异：
//
//   1. **一个启动函数**：LaunchTrmm（本族**无 Batched 变体**，清单实核）。
//   2. **alpha 单标量**（trmm 签名含 alpha 指针、**无 beta**）：problem.alpha 是
//      **host 指针**（family 层准入已确认 pointer mode == HOST）；启动器按类型
//      解引用后**按值**传给内核（trsm/symmhemm 同款）。DEVICE 指针模式 → family
//      层转发（hybrid，不进启动器）。
//   3. **双矩阵面**：v2/_v2_64 → b = B（只读）、c = C（独立输出）；v1 → b = c = B
//      （**原地 in/out** —— 内核扫描方向保证 in-place 安全，见 trmm_kernel.cu 文件头）。
//      A 只读。
//   4. **trans/diag 双枚举**（≠ symmhemm 的 herm）：trans 0=N/1=T/2=C（共轭 A^H）；
//      diag 0=NON_UNIT/1=UNIT（对角 1 不读存储）。
//   5. **一向量（列/行）一线程 grid-stride**（≠ symmhemm 的逐元素 —— trmm 的 v1 原地
//      需要向量粒度的扫描方向安全；向量间独立无竞态；固定序 → 跨运行逐位自洽）。

#ifndef OPENCUDA_KERNELS_TRMM_LAUNCHER_H_
#define OPENCUDA_KERNELS_TRMM_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

// 类型（与 trmm_kernel.cu 的 extern "C" 入口后缀对应；沿 TrsmType 同构）。
enum class TrmmType {
  kF32 = 0,  // S 族：float
  kF64,      // D 族：double
  kC32,      // C 族：cuComplex
  kZ64,      // Z 族：cuDoubleComplex
};

// 一次 trmm 的完整描述（C := α·op(A)·B / C := α·B·op(A)；v1 原地 b==c）。
struct TrmmProblem {
  const void* a = nullptr;  // A（k×k 列主序，lda ≥ k；k = side=L?m:n；元素类型随 type）
  const void* b = nullptr;  // B（m×n 列主序，ldb ≥ m；只读；v1 原地时与 c 同指针）
  void* c = nullptr;        // C（m×n 列主序，ldc ≥ m；输出；v1 原地时 = b）
  const void* alpha = nullptr;  // **host 指针**（准入已确认 pointer mode == HOST；
                                // 启动器按类型解引用后按值传内核）
  int m = 0;                // C 行数（> 0；准入保证）
  int n = 0;                // C 列数（> 0；准入保证）
  int lda = 0;              // A leading dimension（≥ k = side=L?m:n）
  int ldb = 0;              // B leading dimension（≥ m）
  int ldc = 0;              // C leading dimension（≥ m）
  int side = 0;             // 0 = LEFT（C := α·op(A)·B）；1 = RIGHT（C := α·B·op(A)）
  int uplo = 0;             // 0 = LOWER；1 = UPPER（存储 A 的三角；三角外按 0）
  int trans = 0;            // 0 = N；1 = T；2 = C（共轭转置 A^H —— 内核表达共轭）
  int diag = 0;             // 0 = NON_UNIT；1 = UNIT（对角 1，不读存储）
  void* stream = nullptr;   // cudaStream_t（不透明）；nullptr = 默认流
};

// 启动（返回值语义与 LaunchTrsm 一致：0 = 成功；kGemmNoContext = 无当前上下文
// （上层应转发放行）；其他 = CUresult 原样透传）。
int LaunchTrmm(TrmmType type, const TrmmProblem& problem);

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_TRMM_LAUNCHER_H_
