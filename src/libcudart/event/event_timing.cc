// OpenCuda · libcudart · event · 事件计时
//
// M1 阶段：**只做转发**（AGENTS.md §3.1、任务书 §2）。
//
// cudaEventElapsedTime 的第一个参数 ms 是**出参**（float*）：官方往里写两个事件
// 之间经过的毫秒数。
//
// 出参处理：指针**原样透传** —— 不解引用、不预填 0、不改写。
//
// 数值语义（单位、精度、两个事件必须都在同一设备上等）由官方定义，
// 我们的差分测试用容差比对（§9.2），本层不复制官方的取值规则（净室，§7.2）。

#include <cuda_runtime_api.h>

#include "opencuda/opencuda_forward_template.h"

// 计算两个事件之间的耗时（毫秒）。耗时经 ms 写回调用方。
extern "C" cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end) {
  return OPENCUDA_FORWARD_CUDA(cudaEventElapsedTime, ms, start, end);
}
