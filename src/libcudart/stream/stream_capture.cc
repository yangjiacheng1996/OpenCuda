// OpenCuda · libcudart · stream · 流捕获状态查询
//
// M1 阶段：**只做转发**（AGENTS.md §3.1、任务书 §2）。
//
// cudaStreamIsCapturing 是**调用频次最高的 P1 符号**（coverage.csv：339 次调用，
// 一次 ResNet-50 推理）。它带一个**出参** pCaptureStatus —— 官方往里写
// 捕获状态枚举（None / Active / Invalidated）。
//
// 出参处理：指针**原样透传**，不解引用、不预填、不改写。
// 转发层不做任何「出参兜底」：官方没写就让它没写 —— 我们替它填一个默认值
// 反而会掩盖官方的行为差异（差分测试就看不出问题在哪了）。
//
// 签名取自官方公开头文件 cuda_runtime_api.h 的声明；
// 用 decltype 取引用而非手抄，保证 ABI 零变更（§5.3）。

#include <cuda_runtime_api.h>

#include "opencuda/opencuda_forward_template.h"

// 查询流当前是否处于图捕获状态。状态经 pCaptureStatus 写回调用方。
extern "C" cudaError_t cudaStreamIsCapturing(cudaStream_t stream,
                                             enum cudaStreamCaptureStatus* pCaptureStatus) {
  return OPENCUDA_FORWARD_CUDA(cudaStreamIsCapturing, stream, pCaptureStatus);
}
