// OpenCuda · 自写内核 · cuDNN 批 B1 小算子 —— 主机侧启动器接口（SA-0139）
//
// 与 bn_inference_launcher.h **完全同一套套路**：
//   1. 运行时 dlopen("libcuda.so.1") + dlsym 取全部驱动函数
//      （构建期不链接驱动 —— 产物不得新增 NEEDED 依赖）；
//   2. 用当前上下文（cuCtxGetCurrent）—— 没有当前上下文 → 返回哨兵，
//      由上层转发放行；
//   3. 模块按上下文缓存（模块与上下文绑定），互斥量保护；
//   4. cuLaunchKernel 启动，错误绝不吞掉（原样返回给上层）。
//
// ⚠️ 不用 cuda.h 的函数声明直接调用（会在链接期产生对 libcuda 的未定义引用）
//    —— 全部走 dlsym。

#ifndef OPENCUDA_KERNELS_B1_SMALLOPS_LAUNCHER_H_
#define OPENCUDA_KERNELS_B1_SMALLOPS_LAUNCHER_H_

#include <cstdint>

#include "kernels/b1_smallops_geom.h"

namespace opencuda {
namespace kernels {

// 「当前没有 CUDA 上下文」的哨兵值（与 bn_inference/im2col/gemm 同款 -1；
// CUresult 全部 ≥ 0，负数无歧义）。上层遇到它应**转发放行**。
constexpr int kSB1NoContext = -1;

// ── 各 op 的问题描述（设备指针；dtype 标签 = cudnnDataType_t）─────────────────

// softmax 前向 / 反向共用分组参数（N/C/HW/mode/algo/num_groups）。
struct B1SoftmaxProblem {
  const void* x = nullptr;   // fwd：输入；bwd：不用（见 dy）
  const void* y = nullptr;   // bwd：前向输出（概率或 log 概率）
  const void* dy = nullptr;  // bwd：输出梯度
  void* out = nullptr;       // fwd：y 输出；bwd：dx 输出
  int dtype = 0;
  int N = 0;
  int C = 0;
  long long HW = 1;  // 空间维乘积（rank-2 之后所有维之积）
  int mode = 0;      // 0=INSTANCE 1=CHANNEL
  int algo = 1;      // 0=FAST 1=ACCURATE 2=LOG
  int num_groups = 0;
};

struct B1ActFwdProblem {
  const void* x = nullptr;
  void* y = nullptr;
  int dtype = 0;
  int mode = 0;
  int nanopt = 0;
  double coef = 1.0;    // 官方类型 double；f32 内核内 cast float
  double sbeta = 1.0;   // swish beta（官方默认 1）
  long long total = 0;
};

struct B1ActBwdProblem {
  const void* dy = nullptr;
  const void* x = nullptr;
  void* dx = nullptr;
  int dtype = 0;
  int mode = 0;
  double coef = 1.0;
  double sbeta = 1.0;
  long long total = 0;
};

struct B1OpTensorProblem {
  const void* A = nullptr;
  const void* B = nullptr;
  void* C = nullptr;
  int dtype = 0;
  int op = 0;
  int nanopt = 0;
  long long total = 0;
};

struct B1ReduceProblem {
  const void* A = nullptr;
  void* C = nullptr;
  int dtype = 0;
  int op = 0;
  int nanopt = 0;
  b1::B1ReduceGeom geom;
  long long total_out = 0;
};

struct B1AddProblem {
  const void* A = nullptr;
  void* C = nullptr;
  int dtype = 0;
  b1::B1AddGeom geom;
  long long total_out = 0;
};

struct B1ScaleProblem {
  void* y = nullptr;  // in-place
  int dtype = 0;
  double alpha = 1.0;  // 官方标量；f32 内核内 cast float，f64 直传
  long long total = 0;
};

// ── 启动函数（返回 0 = 成功入队；kSB1NoContext = 无上下文应转发；
//    其他 = CUresult 原样）────────────────────────────────────────────────────
int LaunchB1SoftmaxForward(const B1SoftmaxProblem& p, void* stream);
int LaunchB1SoftmaxBackward(const B1SoftmaxProblem& p, void* stream);
int LaunchB1ActivationForward(const B1ActFwdProblem& p, void* stream);
int LaunchB1ActivationBackward(const B1ActBwdProblem& p, void* stream);
int LaunchB1OpTensor(const B1OpTensorProblem& p, void* stream);
int LaunchB1ReduceTensor(const B1ReduceProblem& p, void* stream);
int LaunchB1AddTensor(const B1AddProblem& p, void* stream);
int LaunchB1ScaleTensor(const B1ScaleProblem& p, void* stream);

// 本进程内「B1 内核实际启动过多少次」的计数（观测钩子）。
uint64_t B1SmallopsLaunchCount();

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_B1_SMALLOPS_LAUNCHER_H_
