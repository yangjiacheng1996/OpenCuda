// OpenCuda · 自写内核 · trsm 三角求解（矩阵右端）族的主机侧启动器接口（SA-0126）
//
// 任务：T-cublas-v1-l2-trsm · SA-0126（阶段 3 批 3：trsm 20 符号）。
//
// ── 与 trsv_launcher.h / lu_batched_launcher.h 的关系 ─────────────────────────
//
// 机制**完全同款**（驱动 API + 运行时 dlopen + 按上下文缓存模块），差异：
//
//   1. **两个启动函数**：LaunchTrsm（base，A/B 直接指针）+ LaunchTrsmBatched
//      （batched，Aarray/Barray 设备指针数组 —— 内核设备上解引用，启动器只透传；
//      读回校验在 family 层，沿 luqr/gemm_batched 先例）。
//   2. **有 alpha**（trsm 签名含 alpha 指针）：problem.alpha 是 **host 指针**
//      （family 层准入已确认 pointer mode == HOST 并解引用安全）；启动器按类型
//      解引用后**按值**传给内核（gemm_complex_launcher 同款 —— 复数 alpha 按值
//      传内核已有先例）。DEVICE 指针模式 → family 层转发（hybrid，不进启动器）。
//   3. **side=L/R 双取向**：side=L 解 op(A)X=αB（逐列，列间并行）；side=R 解
//      X·op(A)=αB（逐行 = 对 op(A)ᵀ 的向量求解，行间并行）。base 内核
//      **一向量一线程 grid-stride**（向量间独立无竞态）；batched 内核
//      **一矩阵一线程 grid-stride**（矩阵内全向量串行 —— LU/QR 模式）。
//   4. **B 既读（右端）既写（解）**—— in/out（官方原地覆写）；A 只读。
//
// 调用方：cublas trsm 族（cublas_trsm_family.cc）+ 单元测试。

#ifndef OPENCUDA_KERNELS_TRSM_LAUNCHER_H_
#define OPENCUDA_KERNELS_TRSM_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

// 类型（与 trsm_kernel.cu 的 extern "C" 入口后缀对应；沿 TrsvType 同构）。
enum class TrsmType {
  kF32 = 0,  // S 族：float
  kF64,      // D 族：double
  kC32,      // C 族：cuComplex
  kZ64,      // Z 族：cuDoubleComplex
};

// 一次 base trsm 的完整描述（解 op(A)X = αB / X·op(A) = αB；**B 既读既写**）。
struct TrsmProblem {
  const void* a = nullptr;  // A（k×k 列主序，lda ≥ k；k = side=L?m:n；元素类型随 type）
  void* b = nullptr;        // B（m×n 列主序，ldb ≥ m；既读（右端）既写（解））
  const void* alpha = nullptr;  // **host 指针**（准入已确认 pointer mode == HOST；
                                // 启动器按类型解引用后按值传内核）
  int m = 0;                // B 行数（> 0；准入保证）
  int n = 0;                // B 列数（> 0；准入保证）
  int lda = 0;              // A leading dimension（≥ k = side=L?m:n）
  int ldb = 0;              // B leading dimension（≥ m）
  int side = 0;             // 0 = LEFT（op(A) m×m）；1 = RIGHT（op(A) n×n）
  int uplo = 0;             // 0 = LOWER；1 = UPPER（存储 A 的三角）
  int trans = 0;            // 0 = N；1 = T；2 = C（共轭转置 —— 内核表达共轭）
  int diag = 0;             // 0 = NON_UNIT；1 = UNIT（对角 1，不读存储）
  void* stream = nullptr;   // cudaStream_t（不透明）；nullptr = 默认流
};

// 一次 batched trsm 的完整描述（Aarray/Barray 是**设备指针数组**；内核设备上解引用）。
// ⚠ b_array 字段 const void*：宿主只读数组地址（内核经条目原地写 B；沿 luqr 同款）。
struct TrsmBatchedProblem {
  const void* a_array = nullptr;  // 设备指针数组（batch_size 个设备指针 → k×k，lda）
  const void* b_array = nullptr;  // 设备指针数组（batch_size 个设备指针 → m×n，原地解，ldb）
  const void* alpha = nullptr;    // host 指针（同 TrsmProblem）
  int m = 0;
  int n = 0;
  int lda = 0;
  int ldb = 0;
  int side = 0;
  int uplo = 0;
  int trans = 0;
  int diag = 0;
  int batch_size = 0;      // 批大小（> 0；准入保证）
  void* stream = nullptr;
};

// 启动（返回值语义与 LaunchTrsv 一致：0 = 成功；kGemmNoContext = 无当前上下文
// （上层应转发放行）；其他 = CUresult 原样透传）。
int LaunchTrsm(TrsmType type, const TrsmProblem& problem);
int LaunchTrsmBatched(TrsmType type, const TrsmBatchedProblem& problem);

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_TRSM_LAUNCHER_H_
