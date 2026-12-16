// OpenCuda · 自写内核 · 批 C2b 归一化族的主机侧启动器接口（SA-0144）
//
// 与 bn_training_launcher.h 同一套套路（驱动 API 运行时 dlopen / 当前上下文 /
// 模块按上下文缓存 / 错误绝不吞掉），逐条理由见那边文件头。
//
// ── 失败窗口语义（本族全部单内核全写）───────────────────────────────────────
//
//   LRN fwd/bwd 与 DivNorm fwd 都是**单内核、全量覆写**（sentinels 探针：
//   预填 777 → 0 残留）→ 内核入队失败后转发安全：官方重算全量覆写输出。
//   无 scratch、无多段 —— 比 BN 训练族的三段式简单（没有 in/out 状态）。
//
// ── in-place（x==y）不准入 ───────────────────────────────────────────────────
//
//   官方 LRN 支持原地（lrn_inplace 探针：x==y 值级全对），但我们的内核是
//   「读窗口 → 写自身」单趟 —— 原地时写与邻通道读有竞态 → 准入面要求
//   x != y（原地 → 转发，官方行为原样）。DivNorm fwd 同理。

#ifndef OPENCUDA_KERNELS_C2B_NORM_LAUNCHER_H_
#define OPENCUDA_KERNELS_C2B_NORM_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

// 「当前没有 CUDA 上下文」哨兵（与 bn_training/im2col 同款数值 -1）。
constexpr int kC2bNormNoContext = -1;

// ── LRN 前向问题（fp32；连续；a_eff = α_d/lrnN 已在准入面折算）──────────────
struct C2bLrnForwardProblem {
  const float* x = nullptr;
  float* y = nullptr;
  int n_count = 0;
  int c_count = 0;
  long long hw = 0;  // 空间元素总数（Π dims[2..]）
  int lrn_n = 0;
  float a_eff = 0.0f;
  float beta = 0.0f;
  float k = 0.0f;
  float alpha_o = 0.0f;
  float beta_o = 0.0f;
};

// ── LRN 反向问题（y 不被消费 —— 内核签名里根本没有 y）────────────────────────
struct C2bLrnBackwardProblem {
  const float* x = nullptr;
  const float* dy = nullptr;
  float* dx = nullptr;
  int n_count = 0;
  int c_count = 0;
  long long hw = 0;
  int lrn_n = 0;
  float a_eff = 0.0f;
  float beta = 0.0f;
  float k = 0.0f;
  float alpha_o = 0.0f;
  float beta_o = 0.0f;
};

// ── DivNorm 前向问题（means=NULL 准入面；空间窗 nd ∈ {2,3}）──────────────────
//
//   d0/d1/d2 的约定（行优先、最后一维变化最快）：
//   nd=2（rank-4 NCHW）：d0 = H（dim[2]），d1 = W（dim[3]）；
//   nd=3（rank-5 NCDHW）：d2 = D（dim[2]），d0 = H（dim[3]），d1 = W（dim[4]）。
struct C2bDivNormForwardProblem {
  const float* x = nullptr;
  float* y = nullptr;
  int n_count = 0;
  int c_count = 0;
  long long spatial = 0;  // Π 空间维
  int nd = 0;             // 2 或 3
  int d0 = 0;
  int d1 = 0;
  int d2 = 0;
  int lrn_n = 0;
  float a_eff = 0.0f;  // = α_d / lrnN^nd（准入面折算）
  float beta = 0.0f;
  float k = 0.0f;
  float alpha_o = 0.0f;
  float beta_o = 0.0f;
};

int LaunchC2bLrnForward(const C2bLrnForwardProblem& problem, void* stream);
int LaunchC2bLrnBackward(const C2bLrnBackwardProblem& problem, void* stream);
int LaunchC2bDivNormForward(const C2bDivNormForwardProblem& problem,
                            void* stream);

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_C2B_NORM_LAUNCHER_H_
