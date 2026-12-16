// OpenCuda · 自写内核 · im2col 的**主机侧启动器**接口
//
// 任务：T-m3-cudnn-conv-own · SA-0029
//
// ── 为什么启动器在主机侧、用驱动 API ───────────────────────────────────────
//
// 与 gemm_launcher.cc **完全同一套套路**（那里是模板，这里照抄）：
//
//   1. **运行时 dlopen("libcuda.so.1")** + dlsym 取全部驱动函数
//      —— 构建期**不链接**驱动（§2.1 的硬约束：产物不能新增 NEEDED 依赖，
//      且不能让进程里出现两份 cudart 实例）；
//   2. 用**当前上下文**（cuCtxGetCurrent）—— 框架（PyTorch）与差分探针
//      都已经把 primary context 设成当前了；
//   3. **按上下文缓存**已加载的模块（模块与上下文绑定），用互斥量保护；
//   4. cuLaunchKernel 启动内核，**错误绝不吞掉**（原样返回给上层）。
//
// ⚠️ **不用 cuda.h 里的函数声明直接调用** —— 那会在链接期产生对 libcuda 的
//    未定义引用。全部走 dlsym。

#ifndef OPENCUDA_KERNELS_IM2COL_LAUNCHER_H_
#define OPENCUDA_KERNELS_IM2COL_LAUNCHER_H_

#include <cstddef>
#include <cstdint>

namespace opencuda {
namespace kernels {

// 「当前没有 CUDA 上下文」的哨兵值。
//
// 与 gemm_launcher.h 的 kGemmNoContext **同一个数值与同一语义**（-1）：
// CUresult 全部 ≥ 0（公开枚举，最大 999），所以负数不会有歧义。
// 上层遇到它时应当**转发放行**，而不是报失败。
constexpr int kIm2ColNoContext = -1;

// 一次 im2col 的完整描述。
//
// 几何量的含义与 cudnn_conv_plan.h 的 ConvPlan **逐字一致**：
//   X: [batch][c_count][h_size][w_size]（NCHW，连续）
//   col: [c_count*r_size*s_size][p_size*q_size]（行主序）
//   输出几何：p_size = P、q_size = Q
struct Im2ColProblem {
  const float* x = nullptr;   // 输入张量（设备地址）
  float* col = nullptr;       // 输出矩阵（设备地址，由 AcquireIm2ColBuffer 给）
  int c_count = 0;            // C（输入通道）
  int h_size = 0;             // H（输入高）
  int w_size = 0;             // W（输入宽）
  int r_size = 0;             // R（卷积核高）
  int s_size = 0;             // S（卷积核宽）
  int p_size = 0;             // P（输出高）
  int q_size = 0;             // Q（输出宽）
  int stride_h = 1;           // 步长（高）
  int stride_w = 1;           // 步长（宽）
  int pad_h = 0;              // 前置填充（高）
  int pad_w = 0;              // 前置填充（宽）
  int dilation_h = 1;         // 膨胀（高）
  int dilation_w = 1;         // 膨胀（宽）
  int batch_index = 0;        // 处理第几个 batch（每个 batch 一份 col）
};

// 启动一次 im2col 内核。
//
// 返回值：
//   0              → 成功（内核已入队；**没有**同步 —— 与官方同为异步）；
//   kIm2ColNoContext → 当前没有 CUDA 上下文（上层应转发放行）；
//   其他非 0       → CUresult（驱动错误码，原样透传给上层，绝不吞掉）。
//
// ⚠️ stream 是 **cudaStream_t 的不透明指针**（不透明指针，不是类型）。
//   nullptr = 默认流。
int LaunchIm2Col(const Im2ColProblem& problem, void* stream);

// ── SA-0138 · N 维 im2col（2D/3D × fp32/fp16/bf16）──────────────────────────
//
// 与 LaunchIm2Col 的关系：同一套机制（驱动 API + 按上下文缓存模块 + 错误原样
// 返回），**同一个 PTX 模块**里的第二个内核入口（im2col_nd_kernel）。
// ⚠️ 既有 fp32+2D 生产路径仍走 LaunchIm2Col（零行为改变）；本接口只服务
//    新准入面（fp32+3D / fp16+2D / fp16+3D / bf16+2D / bf16+3D）。
struct Im2ColNdProblem {
  const void* x = nullptr;  // 输入张量（设备地址；元素类型由 element_size 定）
  void* col = nullptr;      // 输出矩阵（设备地址，由 AcquireIm2ColBuffer 给）
  int spatial_dims = 2;     // 2 或 3
  int element_size = 4;     // 2（fp16/bf16）或 4（fp32）
  int c_count = 0;          // C（输入通道）
  int d_size = 1;           // D（输入深度；2D 传 1 占位，内核不读）
  int h_size = 0;           // H
  int w_size = 0;           // W
  int t_size = 1;           // T（kernel 深度；2D 传 1 占位）
  int r_size = 0;           // R
  int s_size = 0;           // S
  int pd_size = 1;          // PD（输出深度；2D 传 1 占位）
  int p_size = 0;           // P（输出高）
  int q_size = 0;           // Q（输出宽）
  int stride_d = 1;
  int stride_h = 1;
  int stride_w = 1;
  int pad_d = 0;
  int pad_h = 0;
  int pad_w = 0;
  int dilation_d = 1;
  int dilation_h = 1;
  int dilation_w = 1;
  int batch_index = 0;      // 处理第几个 batch（每个 batch 一份 col）
};

// 启动一次 N 维 im2col 内核。返回值语义与 LaunchIm2Col 完全一致。
// 参数校验（spatial_dims ∈ {2,3}、element_size ∈ {2,4}、维度 > 0）不满足 →
// CUDA_ERROR_INVALID_VALUE（与 LaunchIm2Col 同款）。
int LaunchIm2ColNd(const Im2ColNdProblem& problem, void* stream);

// 观测：N 维内核实际启动过多少次（与 LaunchIm2Col 的计数**分开** ——
// 两者服务不同准入面，混在一起就分不清各自走了多少）。
uint64_t Im2ColNdLaunchCount();

// ── 设备缓冲区（col 的落脚点）──────────────────────────────────────────────
//
// **为什么自己分配、而不是用框架给的 workspace**：
// 变体包的 WORKSPACE(1003) 的大小由框架决定，**我们不知道它有多大**
// （实测 PyTorch 传的是 NULL）→ 绝不拿它当自己的缓冲区。
//
// **为什么缓存**：cuMemFree 会**隐式同步整个上下文** → 每次「分配 + 释放」
// 会把异步语义变成同步。所以缓冲区**按上下文缓存、只增不减**：
// 容量够就复用；不够才换一块更大的（换的时候才付一次同步的代价）。
//
// **为什么有借用计数**：换块时要 cuMemFree 旧块，而旧块可能**正被另一个线程
// 的内核使用**（cuMemFree 会等设备空闲，但另一个线程随后还会拿旧指针再启动
// 内核 → use-after-free）。所以每个块有引用计数：
//   * Acquire 递增；Release 递减；
//   * 只有「已退休（被换掉）且引用计数归零」的块才会被真正释放。
//
// Acquire 返回 0 = 成功；kIm2ColNoContext = 没有当前上下文；其他 = CUresult。
int AcquireIm2ColBuffer(size_t bytes, void** out_ptr);

// 归还缓冲区（与 Acquire 配对）。必须在**内核已入队**之后调用
// （不是等它跑完 —— cuMemFree 自己会同步）。
void ReleaseIm2ColBuffer(void* ptr);

// 同步一条流（兜底用）：stream == nullptr → 同步**默认流**。
//
// 什么时候用：拿不到官方 handle 的流时，我们在默认流上算 → 返回前必须同步，
// 否则框架可能在别的流上读还没算完的结果（竞态）。
// 返回 0 = 成功；其他 = CUresult。
int SynchronizeStream(void* stream);

// 本进程内「im2col 内核实际启动过多少次」的计数（观测钩子）。
uint64_t Im2ColLaunchCount();

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_IM2COL_LAUNCHER_H_
