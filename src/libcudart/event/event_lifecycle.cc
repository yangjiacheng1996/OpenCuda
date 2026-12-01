// OpenCuda · libcudart · event · 事件的创建与销毁
//
// M1 阶段：**只做转发，不做本地重实现**（AGENTS.md §3.1、任务书 §2）。
//
// cudaEventCreate 的 event 是**出参**：官方负责往里写事件句柄。
// 转发必须**原样透传指针** —— 不解引用、不预填默认值、不改写。
//
// 为什么不做本地参数校验：见 stream_lifecycle.cc 的同名说明 ——
// 纯转发的语义是「官方怎么判、我们怎么搬」，任何本地校验都是**预设**官方行为，
// 既违反净室要求（§7.2），也可能与官方实际行为不一致。

#include <cuda_runtime_api.h>

#include "opencuda/opencuda_forward_template.h"

// 创建一个事件。句柄经 event 写回调用方。
extern "C" cudaError_t cudaEventCreate(cudaEvent_t* event) {
  return OPENCUDA_FORWARD_CUDA(cudaEventCreate, event);
}

// 销毁一个事件。句柄由调用方持有，销毁后不得再使用。
extern "C" cudaError_t cudaEventDestroy(cudaEvent_t event) {
  return OPENCUDA_FORWARD_CUDA(cudaEventDestroy, event);
}
