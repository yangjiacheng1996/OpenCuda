// OpenCuda · 自写内核 · SpatialTf 采样族的主机侧启动器接口（SA-0146）
//
// 与 c2b_norm_launcher.h 同一套套路（驱动 API 运行时 dlopen / 当前上下文 /
// 模块按上下文缓存 / 错误绝不吞掉），逐条理由见那边文件头。
//
// ── 失败窗口语义（官方全写 → 转发安全）───────────────────────────────────────
//
//   Sampler 前向：单内核全写 y（sentinels 探针：预填 → 残留 0 —— 官方全量
//   覆写）→ 内核入队失败后转发安全。
//
// ── SamplerBackward 不在这里（诚实出口 → W 弱桩）─────────────────────────────
//
//   官方 bwd 有 stDesc 验证门（stDesc 空间维 == dyDesc 空间维，否则 2000 ——
//   probe3 c1–c6），stDesc 无 getter → 本地路径无法验证 → 无法保证错误透传
//   → 维持 W。计算语义已钉死并记录于 docs/reports/surface/SA-0146.md。
//
// ── 别名（in-place）不准入 ───────────────────────────────────────────────────
//
//   y 自身 in/out（β blend 读 y_old —— 官方契约，同址一读一写安全）；但
//   x==y 别名 → 准入面拒绝（转发，官方行为原样；我们内核的读写次序未对
//   别名场景探针）。

#ifndef OPENCUDA_KERNELS_STF_SAMPLER_LAUNCHER_H_
#define OPENCUDA_KERNELS_STF_SAMPLER_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

// 「当前没有 CUDA 上下文」哨兵（与 c2b/im2col 同款数值 -1）。
constexpr int kStfNoContext = -1;

// ── Sampler 前向问题（fp32；连续；align_corners=true 逆变换 + 零填充 +
//    floor —— 全部 SA-0146 探针钉死；α/β 为 host float（FLOAT 张量规则））──
struct StfSfForwardProblem {
  const float* x = nullptr;     // [N,C,H,W] 连续
  const float* grid = nullptr;  // [N,OH,OW,2] 连续，通道序 (x,y)
  float* y = nullptr;           // [N,C,OH,OW] 连续；in/out（β blend 读 y_old）
  int n_count = 0;
  int c_count = 0;
  int h_in = 0;   // x 的空间高（≥2，准入面核对）
  int w_in = 0;   // x 的空间宽（≥2）
  int oh_out = 0;  // 输出高（= yDesc dims[2]，≥2）
  int ow_out = 0;  // 输出宽（= yDesc dims[3]，≥2）
  float alpha = 0.0f;
  float beta = 0.0f;
};

int LaunchStfSfForward(const StfSfForwardProblem& problem, void* stream);

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_STF_SAMPLER_LAUNCHER_H_
