// OpenCuda · 自写内核 · cuDNN 批 B2 transform 族 —— 主机侧启动器接口
//（SA-0140 · T-cudnn-v1-b2-transform）
//
// 与 b1_smallops_launcher.h 同一套约定：驱动 API（dlopen libcuda / 当前上下文 /
// 模块按上下文缓存 / cuLaunchKernel / 错误原样返回）。本启动器**没有**缓冲区
// 缓存 —— B2 三个算子的输入/输出全部由调用方（框架）给定。

#ifndef OPENCUDA_KERNELS_B2_TRANSFORM_LAUNCHER_H_
#define OPENCUDA_KERNELS_B2_TRANSFORM_LAUNCHER_H_

#include <cstddef>
#include <cstdint>

namespace opencuda {
namespace kernels {

// 「当前没有 CUDA 上下文」的哨兵值（与 kSB1NoContext / kIm2ColNoContext 同款：
// CUresult 全部 ≥ 0，负数无歧义）。上层遇到它应**转发放行**。
constexpr int kB2NoContext = -1;

// ── cudnnIm2Col（legacy 布局：col [J=C·R·S][N·P·Q]，batch 在列内）────────────
//
// 几何含义与 SA-0138 Im2ColProblem 一致（NCHW 连续输入）；差异只在输出布局
// （见 b2_transform_kernel.cu 文件头的第 17 次预警复核）。
struct B2Im2ColProblem {
  const void* x = nullptr;   // 输入张量（设备地址；元素类型由 element_size 定）
  void* col = nullptr;       // 输出 colBuffer（设备地址，调用方给定）
  int element_size = 4;      // 2（HALF/BF16）/ 4（FLOAT）/ 8（DOUBLE）
  int c_count = 0;           // C（输入通道）
  int h_size = 0;            // H
  int w_size = 0;            // W
  int r_size = 0;            // R（卷积核高）
  int s_size = 0;            // S（卷积核宽）
  int p_size = 0;            // P（输出高）
  int q_size = 0;            // Q（输出宽）
  int stride_h = 1;
  int stride_w = 1;
  int pad_h = 0;
  int pad_w = 0;
  int dilation_h = 1;
  int dilation_w = 1;
  long long npq = 0;         // N·P·Q（col 的列数）
};

// 启动一次 legacy im2col 内核。返回值：0 = 成功（异步）；kB2NoContext = 无上下文；
// 其他 = CUresult（原样透传）。参数校验不满足 → CUDA_ERROR_INVALID_VALUE。
int LaunchB2Im2ColLegacy(const B2Im2ColProblem& problem, void* stream);

// ── cudnnTransformTensor / cudnnTransformTensorEx(NCHW) · elementwise ────────
//
// y = α·x + β·y（x/y 同形同步长 → 同偏移；x≠y —— 准入面保证）。
// dtype：0=FLOAT 1=DOUBLE 2=HALF 9=BFLOAT16。
// α/β 双份传参（float/double）：内核按 dtype 选用 —— 与 host 侧读取规则一致
//（DOUBLE 张量 → double，其余 → float；SA-0140 探针复核）。
struct B2TransformElemProblem {
  const void* x = nullptr;
  void* y = nullptr;
  int dtype = 0;
  float alpha_f = 0.0f;
  double alpha_d = 0.0;
  float beta_f = 0.0f;
  double beta_d = 0.0;
  long long total = 0;  // 元素总数
};

int LaunchB2TransformElem(const B2TransformElemProblem& problem, void* stream);

// ── cudnnTransformTensorEx(NHWC, rank-4) · NCHW→NHWC 布局转换 ────────────────
//
// src 连续 NCHW [n][c][h][w]；dest NHWC 打包 ((n·H+h)·W+w)·C+c。
// y = α·x + β·y（同式）。
struct B2TransformNhwcProblem {
  const void* x = nullptr;  // 连续 NCHW（设备地址）
  void* y = nullptr;        // NHWC 打包（设备地址）
  int dtype = 0;
  float alpha_f = 0.0f;
  double alpha_d = 0.0;
  float beta_f = 0.0f;
  double beta_d = 0.0;
  int n_count = 0;
  int c_count = 0;
  int h_size = 0;
  int w_size = 0;
  long long total = 0;  // = n·c·h·w
};

int LaunchB2TransformNhwc(const B2TransformNhwcProblem& problem, void* stream);

// 观测：B2 内核实际启动过多少次（三个内核合计；与 B1 的计数分开）。
uint64_t B2TransformLaunchCount();

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_B2_TRANSFORM_LAUNCHER_H_