// OpenCuda · 自写内核 · 批 C2b DropoutBackward 启动器接口（SA-0144）
//
// 单内核逐元素全写（无原子、无 scratch）→ 失败后转发安全（官方全量覆写，
// sentinels 探针钉死）。掩码格式与语义 grounding 见 c2b_dropout_kernel.cu 头。

#ifndef OPENCUDA_KERNELS_C2B_DROPOUT_LAUNCHER_H_
#define OPENCUDA_KERNELS_C2B_DROPOUT_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

constexpr int kC2bDropBwdNoContext = -1;

struct C2bDropBwdProblem {
  const float* dy = nullptr;
  float* dx = nullptr;                    // out（全写）。
  const unsigned char* reserve = nullptr;  // H1 位掩码（1 bit/元素，LSB first）。
  float scale = 0.0f;                      // = 1/(1−p)（准入面从官方 getter 读 p）。
  long long total = 0;                     // 元素总数（rank 无关）。
};

int LaunchC2bDropBwd(const C2bDropBwdProblem& problem, void* stream);

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_C2B_DROPOUT_LAUNCHER_H_
