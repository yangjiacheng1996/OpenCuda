// OpenCuda · 自写内核 · Nd pooling 的主机侧启动器接口
//
// 任务：T-cudnn-observed-ops · SA-0102
//
// 与 bn_inference_launcher.h / im2col_launcher.h **完全同一套套路**
// （驱动 API dlopen / 当前上下文 / 模块按上下文缓存 / 错误原样透传）。

#ifndef OPENCUDA_KERNELS_POOLING_ND_LAUNCHER_H_
#define OPENCUDA_KERNELS_POOLING_ND_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

// 空间维数上限（与 pooling_nd_kernel.cu / 准入面三处同一事实）。
constexpr int kPoolMaxSpatialDims = 5;

// 「当前没有 CUDA 上下文」的哨兵值（与 im2col/gemm/BN 同款，-1）。
constexpr int kPoolingNdNoContext = -1;

// 池化模式（与 cudnnPoolingMode_t 官方枚举值逐字一致）。
enum PoolingNdMode {
  kPoolNdMax = 0,
  kPoolNdAvgCountIncludePadding = 1,
  kPoolNdAvgCountExcludePadding = 2,
  kPoolNdMaxDeterministic = 3,
};

// 一次 Nd pooling 前向的完整描述（fp32；NCH...D 连续 —— 准入面核对）。
//
// 语义（官方公开头文档 + SA-0102 探针实测；alpha=1/beta=0 已由准入面钉死）：
//   max：窗口内最大值（padding 不参与；NaN 按 nan_opt 忽略/传播）；
//   avg inc：Σ(在界内) / Π(window)；avg exc：Σ(在界内) / count(在界内)。
struct PoolingNdProblem {
  const float* x = nullptr;  // 输入（设备地址）
  float* y = nullptr;        // 输出（设备地址）
  int n_count = 0;           // N
  int c_count = 0;           // C
  int nd = 0;                // 空间维数（1..kPoolMaxSpatialDims）
  // 以下数组的有效长度 = nd（启动器拷贝进内核参数；主机侧栈上即可 ——
  // cuLaunchKernel 在调用时同步拷贝参数）。
  int x_dims[2 + kPoolMaxSpatialDims] = {};    // [N, C, d0, ...]
  int window[kPoolMaxSpatialDims] = {};
  int padding[kPoolMaxSpatialDims] = {};
  int stride[kPoolMaxSpatialDims] = {};
  int mode = kPoolNdMax;
  int nan_opt = 0;  // 0 = NOT_PROPAGATE；1 = PROPAGATE（仅 max 有意义）
};

// 启动一次 Nd pooling 内核。
//
// 返回值：
//   0                  → 成功（内核已入队；**没有**同步）；
//   kPoolingNdNoContext → 当前没有 CUDA 上下文（上层应转发放行）；
//   其他非 0           → CUresult（原样透传，绝不吞掉）。
//
// ⚠️ stream 是 cudaStream_t 的不透明指针；nullptr = 默认流。
int LaunchPoolingNd(const PoolingNdProblem& problem, void* stream);

// 本进程内「pooling 内核实际启动过多少次」的计数（观测钩子）。
uint64_t PoolingNdLaunchCount();

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_POOLING_ND_LAUNCHER_H_