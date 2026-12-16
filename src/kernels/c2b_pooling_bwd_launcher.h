// OpenCuda · 自写内核 · 批 C2b PoolingBackward 启动器接口（SA-0144）
//
// 与 c2b_norm_launcher.h 同一套套路。**两段式**：cuMemsetD8Async 清零 dx →
// 原子累加内核（重叠窗安全）。失败窗口语义：
//   * memset 成功 + 内核入队失败 → dx 被我们清零过 → 转发后官方全量覆写
//     （sentinels 探针钉死全写）→ 安全；
//   * memset 失败 → dx 未被碰 → 转发安全。
// 只准入 nd=2（2D 空间）/ dtype FLOAT / mode ∈ {0,1,2,3} / nan_opt ∈ {0,1}
// （准入面在 cudnn_c2b_common.h；判别依据见 c2b_pooling_bwd_kernel.cu 头）。

#ifndef OPENCUDA_KERNELS_C2B_POOLING_BWD_LAUNCHER_H_
#define OPENCUDA_KERNELS_C2B_POOLING_BWD_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

constexpr int kC2bPoolBwdNoContext = -1;

struct C2bPoolBwdProblem {
  const float* x = nullptr;   // y 不被消费（探针钉死）—— 结构体里没有 y。
  const float* dy = nullptr;
  float* dx = nullptr;        // out（先清零再原子累加 = 全写）。
  int n_count = 0;
  int c_count = 0;
  int xh = 0;  // x 空间维（2D）
  int xw = 0;
  int yh = 0;  // y（=dy）空间维
  int yw = 0;
  int win_h = 0;
  int win_w = 0;
  int pad_h = 0;
  int pad_w = 0;
  int str_h = 0;
  int str_w = 0;
  int mode = 0;    // 0 MAX / 1 AVG_INC / 2 AVG_EXC / 3 MAX_DET
  int nan_opt = 0;  // 0 NOT_PROPAGATE / 1 PROPAGATE
};

int LaunchC2bPoolBwd(const C2bPoolBwdProblem& problem, void* stream);

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_C2B_POOLING_BWD_LAUNCHER_H_
