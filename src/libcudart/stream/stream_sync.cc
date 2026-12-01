// OpenCuda · libcudart · stream · 流的同步与状态查询
//
// M1 阶段：**只做转发**（AGENTS.md §3.1、任务书 §2）。
// 三个符号都是「进一个句柄、出一个状态码」的形态，没有出参，
// 因此转发只需要原样透传句柄与返回值。
//
// cudaStreamSynchronize 是**关键路径**符号（coverage.csv：P0，实测 321 次调用，
// 一次 ResNet-50 推理），它的返回值语义（cudaSuccess / cudaErrorNotReady / …）
// 被框架按具体值分支 —— 所以**绝不能**改写错误码（§6.2「错误码必须透传」）。

#include <cuda_runtime_api.h>

#include "opencuda/opencuda_forward_template.h"

// 阻塞直到流上的所有工作完成。
extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
  return OPENCUDA_FORWARD_CUDA(cudaStreamSynchronize, stream);
}

// 查询流是否已完成。不阻塞。
extern "C" cudaError_t cudaStreamQuery(cudaStream_t stream) {
  return OPENCUDA_FORWARD_CUDA(cudaStreamQuery, stream);
}

// 读出流的标志位。flags 是出参，由官方写入。
extern "C" cudaError_t cudaStreamGetFlags(cudaStream_t hStream, unsigned int* flags) {
  return OPENCUDA_FORWARD_CUDA(cudaStreamGetFlags, hStream, flags);
}
