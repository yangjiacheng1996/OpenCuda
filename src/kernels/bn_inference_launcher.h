// OpenCuda · 自写内核 · BN 推理的主机侧启动器接口
//
// 任务：T-cudnn-observed-ops · SA-0102
//
// 与 im2col_launcher.h **完全同一套套路**（那里是模板，这里照抄）：
//
//   1. 运行时 dlopen("libcuda.so.1") + dlsym 取全部驱动函数
//      —— 构建期不链接驱动（产物不得新增 NEEDED 依赖）；
//   2. 用当前上下文（cuCtxGetCurrent）—— 框架与差分探针已把 primary
//      context 设成当前；没有当前上下文 → 返回 kBNInferNoContext，
//      由上层转发放行；
//   3. 模块按上下文缓存（模块与上下文绑定），互斥量保护；
//   4. cuLaunchKernel 启动，错误绝不吞掉（原样返回给上层）。
//
// ⚠️ 不用 cuda.h 的函数声明直接调用（会在链接期产生对 libcuda 的未定义
//    引用）—— 全部走 dlsym。

#ifndef OPENCUDA_KERNELS_BN_INFERENCE_LAUNCHER_H_
#define OPENCUDA_KERNELS_BN_INFERENCE_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

// 「当前没有 CUDA 上下文」的哨兵值。与 im2col/gemm 的同款哨兵同一数值
// （-1；CUresult 全部 ≥ 0，负数无歧义）。上层遇到它应**转发放行**。
constexpr int kBNInferNoContext = -1;

// 一次 BN 推理的完整描述（fp32；NCHW 连续 —— 准入面核对）。
//
// 语义（官方公开头公式 + SA-0102 探针实测；alpha=1/beta=0 已由准入面钉死）：
//   y[i] = scale[k]*(x[i]-mean[k])/sqrt(var[k]+eps) + bias[k]
//   k：spatial → c；per_activation → c*H*W + h*W + w（stats 对 N 广播）。
struct BnInferenceProblem {
  const float* x = nullptr;     // 输入（设备地址）
  float* y = nullptr;           // 输出（设备地址；可与 x 别名 —— in-place）
  const float* scale = nullptr; // bnScale（gamma；spatial：C 个；per-act：C*H*W 个）
  const float* bias = nullptr;  // bnBias（beta 偏置；同 scale 布局）
  const float* mean = nullptr;  // estimatedMean（同 scale 布局）
  const float* var = nullptr;   // estimatedVariance（同 scale 布局）
  int n_count = 0;              // N
  int c_count = 0;              // C
  int h_size = 0;               // H
  int w_size = 0;               // W
  int per_activation = 0;       // 1 = PER_ACTIVATION；0 = SPATIAL
  float epsilon = 0.0f;         // eps（官方入参是 double；准入面已确认 ≥ 0）
};

// 启动一次 BN 推理内核。
//
// 返回值：
//   0                 → 成功（内核已入队；**没有**同步 —— 与官方同为异步）；
//   kBNInferNoContext → 当前没有 CUDA 上下文（上层应转发放行）；
//   其他非 0          → CUresult（驱动错误码，原样透传，绝不吞掉）。
//
// ⚠️ stream 是 cudaStream_t 的不透明指针；nullptr = 默认流。
int LaunchBnInference(const BnInferenceProblem& problem, void* stream);

// 本进程内「BN 推理内核实际启动过多少次」的计数（观测钩子）。
uint64_t BnInferenceLaunchCount();

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_BN_INFERENCE_LAUNCHER_H_