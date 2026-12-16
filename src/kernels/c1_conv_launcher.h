// OpenCuda · 自写内核 · cuDNN conv legacy 族 C1 —— 主机侧启动器接口（SA-0141）
//
// 与 bn_inference_launcher.h / b1_smallops_launcher.h **完全同一套套路**：
//   1. 运行时 dlopen("libcuda.so.1") + dlsym 取全部驱动函数
//      （构建期不链接驱动 —— 产物不得新增 NEEDED 依赖）；
//   2. 用当前上下文（cuCtxGetCurrent）—— 没有当前上下文 → 返回哨兵，
//      由上层转发放行；
//   3. 模块按上下文缓存（模块与上下文绑定），互斥量保护；
//   4. cuLaunchKernel 启动，错误绝不吞掉（原样返回给上层）。
//
// 4 个内核共用一个 PTX 模块（c1_conv_kernel.cu）：biasgrad / dgrad / wgrad /
// fused_epilogue —— 与 b1_smallops 同款「一文件多内核」。

#ifndef OPENCUDA_KERNELS_C1_CONV_LAUNCHER_H_
#define OPENCUDA_KERNELS_C1_CONV_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

// 「当前没有 CUDA 上下文」的哨兵值（与 b1/bn 同款；CUresult 全部 ≥ 0，
// 负数无歧义）。上层遇到它应**转发放行**。
constexpr int kC1NoContext = -1;

// ── 各 op 的问题描述（设备指针；dtype 标签 = cudnnDataType_t 数值）────────────

// cudnnConvolutionBackwardBias：db[c] = α·Σ_{n,t} dy[n,c,t] + β·db[c]。
// dy/db 均 NCHW 连续（db 为 [1,C,1,1] = C 个连续元素）；dtype ∈ {0,1}。
struct C1BiasGradProblem {
  const void* dy = nullptr;
  void* db = nullptr;
  int dtype = 0;
  int n_count = 0;
  int c_count = 0;
  long long spatial = 0;  // H*W（rank-4 dy 的空间维乘积）
  double alpha = 1.0;
  double beta = 0.0;
};

// cudnnConvolutionBackwardData（dgrad，gather 形式）：
// dx[n,c,h,w] = α·Σ_{k,r,s} dy[n,k,p,q]·w[k,c,r,s]（整除且 ∈ 界才累加）。
// w=[K,C,R,S] · dy=[N,K,P,Q] · dx=[N,C,H,W]，全 NCHW 连续；beta=0 准入
// （内核不读 dx 旧值）。dtype ∈ {0,1,2,9}。
struct C1DgradProblem {
  const void* w = nullptr;
  const void* dy = nullptr;
  void* dx = nullptr;
  int dtype = 0;
  int n_count = 0;
  int c_count = 0;
  int h_size = 0;
  int w_size = 0;
  int k_count = 0;
  int r_size = 0;
  int s_size = 0;
  int p_size = 0;
  int q_size = 0;
  int pad_h = 0;
  int pad_w = 0;
  int stride_h = 1;
  int stride_w = 1;
  int dil_h = 1;
  int dil_w = 1;
  double alpha = 1.0;
};

// cudnnConvolutionBackwardFilter（wgrad，外积累加）：
// dw[k,c,r,s] = α·Σ_{n,p,q} x[n,c,p·sh+r·dh−ph, q·sw+s·dw−pw]·dy[n,k,p,q]。
// x=[N,C,H,W] · dy=[N,K,P,Q] · dw=[K,C,R,S]，全 NCHW 连续；beta=0 准入。
struct C1WgradProblem {
  const void* x = nullptr;
  const void* dy = nullptr;
  void* dw = nullptr;
  int dtype = 0;
  int n_count = 0;
  int c_count = 0;
  int h_size = 0;
  int w_size = 0;
  int k_count = 0;
  int p_size = 0;
  int q_size = 0;
  int r_size = 0;
  int s_size = 0;
  int pad_h = 0;
  int pad_w = 0;
  int stride_h = 1;
  int stride_w = 1;
  int dil_h = 1;
  int dil_w = 1;
  double alpha = 1.0;
};

// cudnnConvolutionBiasActivationForward 第二段（fp32）：
// y = Act(y + alpha2·z + bias[c])；mode ∈ {1=RELU, 5=IDENTITY}（nanopt=0）。
// y/z 同形 [N,K,P,Q] 连续；bias = K 个连续元素；pq_size = P·Q；
// total_elements = y 元素总数（N·K·P·Q，调用方按 dims 乘出并防溢出）。
struct C1FusedEpilogueProblem {
  void* y = nullptr;
  const void* z = nullptr;
  const void* bias = nullptr;
  int mode = 1;
  float alpha2 = 0.0f;
  int pq_size = 0;
  int k_count = 0;
  long long total_elements = 0;
};

// ── 启动函数（返回 0 = 成功入队；kC1NoContext = 无上下文应转发；
//    其他 = CUresult 原样）────────────────────────────────────────────────────
int LaunchC1BiasGrad(const C1BiasGradProblem& p, void* stream);
int LaunchC1Dgrad(const C1DgradProblem& p, void* stream);
int LaunchC1Wgrad(const C1WgradProblem& p, void* stream);
int LaunchC1FusedEpilogue(const C1FusedEpilogueProblem& p, void* stream);

// 本进程内「C1 内核实际启动过多少次」的计数（观测）。
uint64_t C1ConvLaunchCount();

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_C1_CONV_LAUNCHER_H_
