// OpenCuda · 自写内核 · batched solvers 族的主机侧启动器接口（SA-0133）
//
// 任务：T-cublas-v1-l3-batched-solvers · SA-0133（阶段 3 批 9：10 T + 2 EP）。
//
// ── 与 lu_batched_launcher.h 的关系 ─────────────────────────────────────────────
//
// 机制**完全同款**（驱动 API + 运行时 dlopen + 按上下文缓存模块），差异：
//
//   1. **三个操作**（geqrf/gels/matinv）× 类型 = 10 个内核入口：
//      geqrf 仅 f32/f64（**C/Z = EP 转发，无内核入口** —— 复数 Householder 约定未钉死）；
//      gels/matinv 全 4 类型。
//   2. **batched 数组面**：Aarray/TauArray/Carray/AinvArray/devInfo/info 是设备指针/数组；
//      内核在设备上解引用（一矩阵一线程，grid-stride）—— 启动器只透传设备指针，
//      不做主机读回（读回校验在 family 层）。
//   3. **geqrf 的 info 是 host 标量**（内核不碰；family 层 host 写 *info=0）——
//      geqrf 内核无 info 形参。gels 的 info 同为 host 标量（devInfo 才是设备数组）。
//      matinv 的 info 是**设备数组**[batchSize]（内核写；getrf 风格）。
//   4. **matinv 的 A 只读**（官方 A_survives=1）→ 内核栈上 LU 副本（n≤32 准入保证）。
//
// 调用方：cublas batched solvers 族（cublas_bs_family.cc）+ 单元测试。

#ifndef OPENCUDA_KERNELS_BS_BATCHED_LAUNCHER_H_
#define OPENCUDA_KERNELS_BS_BATCHED_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

// 类型（与 bs_batched_kernel.cu 的 extern "C" 入口后缀对应；沿 LuqrType 同构）。
enum class BsType {
  kF32 = 0,  // S 族：float
  kF64,      // D 族：double
  kC32,      // C 族：cuComplex
  kZ64,      // Z 族：cuDoubleComplex
};

// geqrf：Householder QR 原地分解（Aarray[b] 改写为 R+v；TauArray[b] 输出 tau 向量
// 长度 k=min(m,n)，逐元素含跳过 0）。**info 是 host 标量 —— 内核不碰**（family 写）。
// ⚠ 仅 kF32/kF64（C/Z = EP，family 不会调用；调用返回 CUDA_ERROR_INVALID_VALUE）。
struct BsGeqrfProblem {
  const void* a_array = nullptr;   // 设备指针数组（batchSize 个 → m×n，lda≥max(1,m)；原地可写）
  void* tau_array = nullptr;       // 设备指针数组（batchSize 个 → tau 向量[k]，元素类型 T）
  int m = 0;                       // 行数（>0；准入保证；m≥n —— wide 转发）
  int n = 0;                       // 列数（>0）
  int lda = 0;                     // A leading dimension（≥max(1,m)）
  int batch_size = 0;              // 批大小（>0；准入保证）
  void* stream = nullptr;          // cudaStream_t（不透明）；nullptr = 默认流
};

// gels：最小二乘 min‖C−A·X‖（m≥n；A 原地 QR；C 原地 in/out：前 n 行 = 解，
// 尾行 n..m-1 = Q^H·B 对应行；devInfo 设备 int[batchSize]：R(i,i)==0 → i+1 否则 0）。
// **info 是 host 标量 —— 内核不碰**（family 写）；devInfoArray 可为 nullptr（官方可选）。
struct BsGelsProblem {
  const void* a_array = nullptr;   // 设备指针数组（batchSize 个 → m×n，lda；原地 QR）
  void* c_array = nullptr;         // 设备指针数组（batchSize 个 → m×nrhs，ldc；原地解）
  void* dev_info = nullptr;        // 设备 int[batchSize]（可 nullptr）
  int m = 0;
  int n = 0;
  int nrhs = 0;                    // C 列数（>0；准入保证；nrhs=0 官方崩 → 转发）
  int lda = 0;                     // ≥max(1,m)
  int ldc = 0;                     // ≥max(1,m)
  int batch_size = 0;
  void* stream = nullptr;
};

// matinv：求逆（Aarray 只读；AinvArray 输出逆；infoArray 设备 int[batchSize]，
// getrf 风格：第一零主元列 k → k+1 停止分解，否则 0）。**n≤32 由 family 准入保证**。
struct BsMatinvProblem {
  const void* a_array = nullptr;   // 设备指针数组（batchSize 个 → n×n，lda≥n；只读）
  void* ainv_array = nullptr;      // 设备指针数组（batchSize 个 → n×n，lda_inv≥n；输出）
  void* info_array = nullptr;      // 设备 int[batchSize]（内核写）
  int n = 0;                       // 1..32（准入保证）
  int lda = 0;                     // ≥n
  int lda_inv = 0;                 // ≥n
  int batch_size = 0;
  void* stream = nullptr;
};

// 启动（返回值语义与 LaunchLuGetrf 一致：0 = 成功；kGemmNoContext = 无当前上下文
// （上层应转发放行）；其他 = CUresult 原样透传）。
int LaunchBsGeqrf(BsType type, const BsGeqrfProblem& problem);
int LaunchBsGels(BsType type, const BsGelsProblem& problem);
int LaunchBsMatinv(BsType type, const BsMatinvProblem& problem);

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_BS_BATCHED_LAUNCHER_H_
