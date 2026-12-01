// OpenCuda · 自写内核 · fp32 GEMM 的**主机侧启动器**接口
//
// 任务：T-m2-gemm-fp32 · SA-0019
//
// ── 为什么启动器在主机侧、用驱动 API ───────────────────────────────────────
//
// 内核（src/kernels/gemm_kernel.cu）被编译成 PTX，运行时由 **CUDA 驱动**
// （libcuda.so.1）用 cuModuleLoadData 加载。启动器负责：
//
//   1. **运行时 dlopen("libcuda.so.1")** + dlsym 取全部驱动函数
//      —— 构建期**不链接**驱动（§2.1 的硬约束：产物不能新增 NEEDED 依赖）；
//   2. 用**当前上下文**（cuCtxGetCurrent）—— 框架（PyTorch）与差分探针
//      都已经把 primary context 设成当前了；
//   3. **按上下文缓存**已加载的模块（模块与上下文绑定），用互斥量保护；
//   4. cuLaunchKernel 启动内核，**错误绝不吞掉**（原样返回给上层）。
//
// ⚠️ **不用 cuda.h 里的函数声明直接调用** —— 那会在链接期产生对 libcuda 的
//    未定义引用。全部走 dlsym。
//
// ── 与任务书建议接口的差异（PM 要求在交付说明里写明）──────────────────────
//
// 任务书给的 GemmProblem 里没有 **C 矩阵**（c / ldc / row_major_c）。
// 但公式 D = alpha * op(A) * op(B) + beta * C **必须**知道 C 的形状与主序
// （C 与 D 可以是同一个指针 → in-place；C 也可能与 D 主序不同）。
// 所以这里补上 c / ldc / row_major_c 三个字段；其余字段与任务书一致。

#ifndef OPENCUDA_KERNELS_GEMM_LAUNCHER_H_
#define OPENCUDA_KERNELS_GEMM_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

// ── 内核的「标志位」布局 ───────────────────────────────────────────────────
//
// ⚠️ 内核（.cu）与启动器（.cc）是**两个翻译单元**，标志位的值必须逐字一致，
//    否则「启动器按 A 的语义发参数、内核按 B 的语义解释」→ 结果全错且极难查。
//    所以这里放**唯一**一份定义，两边都 include 它。
enum GemmFlag {
  kGemmFlagTransA = 1 << 0,      // A 存成 k×m（op(A) = Aᵀ）
  kGemmFlagTransB = 1 << 1,      // B 存成 n×k（op(B) = Bᵀ）
  kGemmFlagRowMajorA = 1 << 2,   // A 是行主序
  kGemmFlagRowMajorB = 1 << 3,   // B 是行主序
  kGemmFlagRowMajorC = 1 << 4,   // C 是行主序
  kGemmFlagRowMajorD = 1 << 5,   // D 是行主序
};

// 「当前没有 CUDA 上下文」的哨兵值。
//
// 上层（src/libcudart/cublaslt/cublaslt_matmul_execute.cc）遇到它时
// **转发放行**，而不是报失败 —— 官方路径可能有别的办法拿到上下文。
//
// 为什么不用负的 CUresult：CUresult 全部 ≥ 0（公开枚举，最大 999），
// 所以负数不会有歧义。
constexpr int kGemmNoContext = -1;

// 一个 fp32 GEMM 问题的完整描述。
//
// 约定（与 tests/differential/lib/probe_cublas.py 的 resolve_layout() 一致）：
//   * op(A) 是 m×k，op(B) 是 k×n，C 与 D 都是 m×n；
//   * trans_a == false → A 存成 m×k；trans_a == true → A 存成 k×m；
//   * trans_b == false → B 存成 k×n；trans_b == true → B 存成 n×k；
//   * lda / ldb / ldc / ldd 都是**存储矩阵**的 leading dimension（元素数）；
//   * ROW 主序 → 下标 = 行 * ld + 列；COL 主序 → 下标 = 列 * ld + 行。
struct GemmProblem {
  const void* a = nullptr;
  const void* b = nullptr;
  const void* c = nullptr;
  void* d = nullptr;
  int m = 0;
  int n = 0;
  int k = 0;
  int lda = 0;
  int ldb = 0;
  int ldc = 0;
  int ldd = 0;
  bool trans_a = false;
  bool trans_b = false;
  bool row_major_a = false;
  bool row_major_b = false;
  bool row_major_c = false;
  bool row_major_d = false;
  float alpha = 1.0f;
  float beta = 0.0f;
  void* stream = nullptr;   // cudaStream_t（不透明指针）；nullptr = 默认流
};

// 启动一次 fp32 GEMM。
//
// 返回值：
//   0              → 成功（内核已入队；**没有**同步 —— 与官方同为异步）；
//   kGemmNoContext → 当前没有 CUDA 上下文（上层应转发放行）；
//   其他非 0       → CUresult（驱动错误码，原样透传给上层，绝不吞掉）。
int LaunchGemmFp32(const GemmProblem& problem);

// 本进程内「本地路径实际启动过多少次内核」的计数。
//
// 这是**观测钩子**：转发层即探针（AGENTS.md §6.2），自写内核也应当能被观测
// —— 否则单元测试无法区分「走的是本地路径」与「走的是转发路径」。
uint64_t GemmFp32LaunchCount();

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_GEMM_LAUNCHER_H_
