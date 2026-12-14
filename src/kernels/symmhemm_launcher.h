// OpenCuda · 自写内核 · symm/hemm 对称/Hermitian 矩阵乘族的主机侧启动器接口（SA-0128）
//
// 任务：T-cublas-v1-l3-symmhemm · SA-0128（阶段 3 批 4：symm 12 + hemm 6 = 18 符号）。
//
// ── 与 trsm_launcher.h / trsv_launcher.h 的关系 ─────────────────────────────────
//
// 机制**完全同款**（驱动 API + 运行时 dlopen + 按上下文缓存模块），差异：
//
//   1. **一个启动函数**：LaunchSymmHemm（symm 与 hemm 共用同一内核入口 —— herm
//      运行时分派；本族**无 Batched 变体**，清单实核）。
//   2. **alpha + beta 双标量**（symm/hemm 签名含两个指针）：problem.alpha/beta 是
//      **host 指针**（family 层准入已确认 pointer mode == HOST）；启动器按类型
//      解引用后**按值**传给内核（trsm_launcher 同款）。DEVICE 指针模式 → family
//      层转发（hybrid，不进启动器）。
//   3. **C 既读（βC）既写（输出）in/out**；A/B 只读。一输出元素一线程 grid-stride
//      （元素间独立无竞态；固定序 → 跨运行逐位自洽）。
//   4. **herm 标志**：0 = symm（镜像读取）；1 = hemm（共轭镜像 + 对角虚部忽略 ——
//      SA-0128 tri/sem 探针钉死）。
//
// 调用方：cublas symm/hemm 族（cublas_symmhemm_family.cc）+ 单元测试。

#ifndef OPENCUDA_KERNELS_SYMMHEMM_LAUNCHER_H_
#define OPENCUDA_KERNELS_SYMMHEMM_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

// 类型（与 symmhemm_kernel.cu 的 extern "C" 入口后缀对应；沿 TrsmType 同构）。
enum class SymmHemmType {
  kF32 = 0,  // S 族：float
  kF64,      // D 族：double
  kC32,      // C 族：cuComplex
  kZ64,      // Z 族：cuDoubleComplex
};

// 一次 symm/hemm 的完整描述（C := α·A·B + βC / C := α·B·A + βC；**C 既读既写**）。
struct SymmHemmProblem {
  const void* a = nullptr;  // A（k×k 列主序，lda ≥ k；k = side=L?m:n；元素类型随 type）
  const void* b = nullptr;  // B（m×n 列主序，ldb ≥ m；只读）
  void* c = nullptr;        // C（m×n 列主序，ldc ≥ m；既读（βC）既写（输出））
  const void* alpha = nullptr;  // **host 指针**（准入已确认 pointer mode == HOST；
                                // 启动器按类型解引用后按值传内核）
  const void* beta = nullptr;   // **host 指针**（同上）
  int m = 0;                // C 行数（> 0；准入保证）
  int n = 0;                // C 列数（> 0；准入保证）
  int lda = 0;              // A leading dimension（≥ k = side=L?m:n）
  int ldb = 0;              // B leading dimension（≥ m）
  int ldc = 0;              // C leading dimension（≥ m）
  int side = 0;             // 0 = LEFT（C := αAB+βC）；1 = RIGHT（C := αBA+βC）
  int uplo = 0;             // 0 = LOWER；1 = UPPER（被引用三角；另一三角镜像/共轭镜像）
  int herm = 0;             // 0 = symm（镜像）；1 = hemm（共轭镜像 + 对角虚部忽略）
  void* stream = nullptr;   // cudaStream_t（不透明）；nullptr = 默认流
};

// 启动（返回值语义与 LaunchTrsm 一致：0 = 成功；kGemmNoContext = 无当前上下文
// （上层应转发放行）；其他 = CUresult 原样透传）。
int LaunchSymmHemm(SymmHemmType type, const SymmHemmProblem& problem);

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_SYMMHEMM_LAUNCHER_H_
