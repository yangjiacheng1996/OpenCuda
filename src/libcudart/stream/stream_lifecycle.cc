// OpenCuda · libcudart · stream · 流的创建与销毁
//
// M1 阶段：**只做转发，不做本地重实现**（AGENTS.md §3.1「未实现的函数转发给官方库」，
// 任务书 §2「M1 只做转发」）。本地重实现是后续里程碑的事。
//
// ── 为什么这里一行校验都不做 ────────────────────────────────────────────────
//
// AGENTS.md §8.2 的通用模板是「参数校验 → 状态检查 → 分派 → 错误映射 → 计数上报」。
// 但那一套适用于**我们自己实现**的分支：本地实现时我们得自己决定非法参数返回什么。
//
// 本文件是**纯转发**：官方怎么判、返回什么错误码，我们原样照抄。
// 如果我们在这里加一层「pStream == nullptr 就返回 cudaErrorInvalidValue」，
// 就等于**预设**了官方的校验顺序与错误码 —— 那既违反净室要求（§7.2），
// 也可能与官方实际行为不一致（官方是「先判空还是先判 context」我们并不知道）。
//
// §5.3 的硬要求是「转发调用失败时，**必须**透传官方错误码，不要伪造成功」。
// 纯转发是满足这条要求的最短路径：**我们连错误码都不生成**，只搬过去。
//
// ── 出参的处理 ──────────────────────────────────────────────────────────────
//
// cudaStreamCreate 的 pStream 是**出参**：官方负责往里写句柄。
// 转发必须**原样透传指针** —— 不能解引用、不能改写、不能先填一个默认值。
// 模板宏 OPENCUDA_FORWARD_CUDA 展开后就是把指针原样传下去，天然满足。
//
// ── 签名怎么保证不抄错 ──────────────────────────────────────────────────────
//
// 用 decltype(&::官方符号) 取类型，而不是手抄签名（§5.3「ABI 零变更」）。
// 这样函数指针类型与官方实现**逐字节一致**，参数个数/顺序/类型都不可能错。

#include <cuda_runtime_api.h>

#include "opencuda/opencuda_forward_template.h"

// 创建一条新流。句柄经 pStream 写回调用方。
extern "C" cudaError_t cudaStreamCreate(cudaStream_t* pStream) {
  return OPENCUDA_FORWARD_CUDA(cudaStreamCreate, pStream);
}

// 销毁一条流。句柄由调用方持有，销毁后不得再使用。
extern "C" cudaError_t cudaStreamDestroy(cudaStream_t stream) {
  return OPENCUDA_FORWARD_CUDA(cudaStreamDestroy, stream);
}
