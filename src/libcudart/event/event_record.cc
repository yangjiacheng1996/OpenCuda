// OpenCuda · libcudart · event · 事件的记录、同步与查询
//
// M1 阶段：**只做转发**（AGENTS.md §3.1、任务书 §2）。
//
// 三个符号的形态一致：进一个句柄（+ 可选的流句柄）、出一个状态码。
// 没有出参，转发只需原样透传句柄与返回值。
//
// cudaEventRecord 的第二个参数在官方头文件里带默认值（stream 缺省为 0，即默认流）。
// 我们**不**在转发层里补这个默认值 —— 宏把「调用方实际传了什么」原样传下去，
// 语义与官方一致（默认值是官方头文件层面的东西，不是运行期行为）。

#include <cuda_runtime_api.h>

#include "opencuda/opencuda_forward_template.h"

// 在指定流上记录事件。
extern "C" cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
  return OPENCUDA_FORWARD_CUDA(cudaEventRecord, event, stream);
}

// 阻塞直到事件被记录且已完成。
extern "C" cudaError_t cudaEventSynchronize(cudaEvent_t event) {
  return OPENCUDA_FORWARD_CUDA(cudaEventSynchronize, event);
}

// 查询事件是否已完成。不阻塞。
extern "C" cudaError_t cudaEventQuery(cudaEvent_t event) {
  return OPENCUDA_FORWARD_CUDA(cudaEventQuery, event);
}
