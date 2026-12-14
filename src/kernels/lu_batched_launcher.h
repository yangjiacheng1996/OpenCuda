// OpenCuda · 自写内核 · LU/QR batched 族的主机侧启动器接口（SA-0125）
//
// 任务：T-cublas-v1-lu-qr-batched · SA-0125（阶段 3 攻坚难尾第二批）。
//
// ── 与 trsv_launcher.h 的关系 ─────────────────────────────────────────────────
//
// 机制**完全同款**（驱动 API + 运行时 dlopen + 按上下文缓存模块），差异：
//
//   1. **三个操作**（getrf/getri/getrs）× 4 类型 = 12 个内核入口（trsv 是 1 操作 × 4）。
//   2. **batched 数组面**：Aarray/P/info/Carray/Barray/devIpiv 是**设备指针/数组**；
//      内核在**设备上**解引用指针数组（一矩阵一线程，grid-stride）—— 启动器只把
//      设备数组指针透传给内核，**不做主机读回**（读回校验在 family 层，见
//      cublas_luqr_family.cc 的 ReadDevicePtrArray，沿 gemm_batched 先例）。
//   3. **并行粒度 = batch 维**（矩阵间独立；矩阵内串行递推 —— SA-0124 坑#6）。
//   4. **getrs 的 info 是 host 标量**（内核不碰 info；family 层 host 写 *info=0）。
//      getrf/getri 的 info 是设备数组（内核写）。
//
// 调用方：cublas LU/QR batched 族（cublas_luqr_family.cc）+ 单元测试。

#ifndef OPENCUDA_KERNELS_LU_BATCHED_LAUNCHER_H_
#define OPENCUDA_KERNELS_LU_BATCHED_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

// 类型（与 lu_batched_kernel.cu 的 extern "C" 入口后缀对应；沿 TrsvType 同构）。
enum class LuqrType {
  kF32 = 0,  // S 族：float
  kF64,      // D 族：double
  kC32,      // C 族：cuComplex
  kZ64,      // Z 族：cuDoubleComplex
};

// getrf：部分主元 LU 分解（原地覆写 Aarray[b] 为 L\U；Parray 输出 1-based pivot；
// infoArray 输出逐矩阵 info：0 成功 / k 奇异 1-based）。
struct LuGetrfProblem {
  const void* a_array = nullptr;  // 设备指针数组（batchSize 个设备指针 → n×n，lda）
  void* p_array = nullptr;        // 设备 int[batchSize*n]（输出 pivot，1-based，总写）
  void* info_array = nullptr;     // 设备 int[batchSize]（输出逐矩阵 info）
  int n = 0;                      // 维度（>0；准入保证）
  int lda = 0;                    // A leading dimension（≥n）
  int batch_size = 0;             // 批大小（>0；准入保证）
  void* stream = nullptr;         // cudaStream_t（不透明）；nullptr = 默认流
};

// getri：由 LU+pivot 求逆（Aarray 只读；Carray 输出逆；infoArray 输出逐矩阵 info）。
// ⚠ C≠A（混叠由 family 层准入转发；内核假设 C 与 A 不重叠）。
struct LuGetriProblem {
  const void* a_array = nullptr;  // 设备指针数组（LU，只读）
  const void* p_array = nullptr;  // 设备 int[batchSize*n]（pivot，1-based，getrf 输出）
  const void* c_array = nullptr;  // 设备指针数组（batchSize 个 → n×n 逆输出，ldc）；
                                  // ⚠ const void*：宿主只读数组地址（内核经条目写矩阵，
                                  //   host 端 const 不影响设备写入；沿 a_array 同款）
  void* info_array = nullptr;     // 设备 int[batchSize]（输出逐矩阵 info）
  int n = 0;
  int lda = 0;                    // LU 的 leading dimension
  int ldc = 0;                    // C 的 leading dimension（≥n）
  int batch_size = 0;
  void* stream = nullptr;
};

// getrs：由 LU+pivot 求解（Aarray 只读；Barray 原地 in/out；trans 0=N/1=T/2=C）。
// ⚠ info 是 host 标量 —— **内核不碰**（family 层 host 写 *info=0）；故无 info 字段。
struct LuGetrsProblem {
  const void* a_array = nullptr;  // 设备指针数组（LU，只读）
  const void* p_array = nullptr;  // 设备 int[batchSize*n]（pivot，1-based）
  const void* b_array = nullptr;  // 设备指针数组（batchSize 个 → n×nrhs，原地解，ldb）；
                                  // ⚠ const void*：宿主只读数组地址（内核经条目原地写 B）
  int trans = 0;                  // 0=N（A·X=B）；1=T（A^T·X=B）；2=C（A^H·X=B）
  int n = 0;
  int nrhs = 0;                   // 右端列数（>0；准入保证）
  int lda = 0;                    // LU 的 leading dimension
  int ldb = 0;                    // B 的 leading dimension（≥n）
  int batch_size = 0;
  void* stream = nullptr;
};

// 启动（返回值语义与 LaunchTrsv 一致：0 = 成功；kGemmNoContext = 无当前上下文
// （上层应转发放行）；其他 = CUresult 原样透传）。
int LaunchLuGetrf(LuqrType type, const LuGetrfProblem& problem);
int LaunchLuGetri(LuqrType type, const LuGetriProblem& problem);
int LaunchLuGetrs(LuqrType type, const LuGetrsProblem& problem);

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_LU_BATCHED_LAUNCHER_H_