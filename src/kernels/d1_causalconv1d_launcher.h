// OpenCuda · 自写内核 · cuDNN CausalConv1d 族 D1 —— 主机侧启动器接口（SA-0142）
//
// 与 c1_conv_launcher.h / bn_inference_launcher.h / b1_smallops_launcher.h
// **完全同一套套路**：
//   1. 运行时 dlopen("libcuda.so.1") + dlsym 取全部驱动函数
//      （构建期不链接驱动 —— 产物不得新增 NEEDED 依赖）；
//   2. 用当前上下文（cuCtxGetCurrent）—— 没有当前上下文 → 返回哨兵，
//      由上层转发放行；
//   3. 模块按上下文缓存（模块与上下文绑定），互斥量保护；
//   4. cuLaunchKernel 启动，错误绝不吞掉（原样返回给上层）。
//
// 9 个内核共用一个 PTX 模块（d1_causalconv1d_kernel.cu）：
//   基础族 fwd / bwd_dx / bwd_dw / bwd_db + B2B fwd + B2B bwd dx/dwp/dwm/dsb。
// 本启动器**没有**缓冲区缓存 —— 全部输入/输出由框架给（无中间量）。
//
// ⚠️ 部分入队安全（与 C1 的差异，申报）：基础族反向 = dx（全量覆写）+
//   dweight/dbias（**累加**到已有值）。若 dw 启动成功而后续启动失败再转发，
//   官方会在我们的 Σ 上再加一次 Σ → 双重累加。防线：启动器对**全部**内核的
//   grid/参数做完整预检（任一不可行 → 一个都不启动 → 转发安全）；预检全过
//   后的 cuLaunchKernel 失败只剩上下文丢失/GPU 故障（进程级，转发同样失败）
//   —— 残余风险记录在报告。

#ifndef OPENCUDA_KERNELS_D1_CAUSALCONV1D_LAUNCHER_H_
#define OPENCUDA_KERNELS_D1_CAUSALCONV1D_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

// 「当前没有 CUDA 上下文」的哨兵值（与 c1/b1/bn 同款；CUresult 全部 ≥ 0，
// 负数无歧义）。上层遇到它应**转发放行**。
constexpr int kD1NoContext = -1;

// ── 各 op 的问题描述（设备指针；dtype 标签 = cudnnDataType_t 数值）────────────

// 基础族前向（cudnnCausalConv1dForward / NwhForward）：
//   y = Act(conv_causal(x, w) + bias)，因果左 pad K-1，depthwise。
// layout：0 = NCL（x[n][c][t]）；1 = NWL（x[n][t][c]）。
// weight_major：0 = 权重 C-major（mem[c·K+k]，NCHW 变体）；
//               1 = 权重 K-major（mem[k·dim+c]，**Nwh 变体官方实测行为** ——
//               与头文件宣称矛盾，bug-compatible 实现，见报告 §1.6）。
struct D1CausalFwdProblem {
  const void* x = nullptr;
  const void* w = nullptr;
  const void* bias = nullptr;
  void* y = nullptr;
  int dtype = 0;
  int act = 0;
  int layout = 0;
  int weight_major = 0;
  int batch = 0;
  int dim = 0;
  int seq_len = 0;
  int kernel_size = 0;
};

// 基础族反向（cudnnCausalConv1dBackward / NwhBackward）：
//   dx（全量覆写）+ dweight/dbias（累加到已有值；输出 dtype = FLOAT）。
//   dconv = dy·Act'(z)（z 从 x 重算 —— API 收 x 的原因）。
struct D1CausalBwdProblem {
  const void* x = nullptr;
  const void* w = nullptr;
  const void* bias = nullptr;
  const void* dy = nullptr;
  void* dx = nullptr;
  void* dweight = nullptr;  // FLOAT（dwDataType 只收 FLOAT）
  void* dbias = nullptr;    // FLOAT
  int dtype = 0;
  int act = 0;
  int layout = 0;
  int weight_major = 0;
  int batch = 0;
  int dim = 0;
  int seq_len = 0;
  int kernel_size = 0;
};

// B2B 前向（cudnnB2BCausalConv1dForward；语义钉死见 kernel 文件头⑤）：
//   x (b, d, 3, L) · wp (d, 3, Kp) · wm (d, Km) · sb (d,)
//   → y (b, d, L) + yGated (b, d, L)。
struct D1B2BFwdProblem {
  const void* x = nullptr;
  const void* wp = nullptr;
  const void* wm = nullptr;
  const void* sb = nullptr;
  void* y = nullptr;
  void* ygated = nullptr;
  int dtype = 0;
  int batch = 0;
  int dim = 0;
  int seq_len = 0;
  int kp = 0;
  int km = 0;
};

// B2B 反向（cudnnB2BCausalConv1dBackward；链式法则见 kernel 文件头⑥）：
//   dy = dL/dyGated；y = 前向保存值；dx 全量覆写；dwp/dwm/dsb 累加（FLOAT）。
struct D1B2BBwdProblem {
  const void* x = nullptr;
  const void* wp = nullptr;
  const void* wm = nullptr;
  const void* sb = nullptr;
  const void* y = nullptr;
  const void* dy = nullptr;
  void* dx = nullptr;
  void* dwp = nullptr;  // FLOAT
  void* dwm = nullptr;  // FLOAT
  void* dsb = nullptr;  // FLOAT
  int dtype = 0;
  int batch = 0;
  int dim = 0;
  int seq_len = 0;
  int kp = 0;
  int km = 0;
};

// ── 启动函数（返回 0 = 成功入队；kD1NoContext = 无上下文应转发；
//    其他 = CUresult 原样）────────────────────────────────────────────────────
int LaunchD1CausalFwd(const D1CausalFwdProblem& p, void* stream);
int LaunchD1CausalBwd(const D1CausalBwdProblem& p, void* stream);
int LaunchD1B2BFwd(const D1B2BFwdProblem& p, void* stream);
int LaunchD1B2BBwd(const D1B2BBwdProblem& p, void* stream);

// 本进程内「D1 内核实际启动过多少次」的计数（观测）。
uint64_t D1CausalConvLaunchCount();

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_D1_CAUSALCONV1D_LAUNCHER_H_
