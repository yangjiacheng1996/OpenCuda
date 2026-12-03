// OpenCuda · cuDNN · 「自己算卷积」的执行侧（im2col + Kahan GEMM）
//
// 任务：T-m3-cudnn-conv-own · SA-0029
//
// ── 这个文件负责什么 ────────────────────────────────────────────────────────
//
//   * 拿到**当前流**（优先用官方 `cudnnGetStream`）；
//   * 为每个 batch 跑一次 im2col（自写内核）+ 一次 fp32 GEMM（已有 Kahan 内核）；
//   * **任何一步失败都返回 false** —— 调用方（cudnn_backend_execute.cc）
//     必须据此**回退转发官方**并**原样返回官方状态码**。
//
// ⚠️ **失败绝不自造错误码**（AGENTS.md §5.3「不要伪造成功」）：
//    本文件只回答「算成了没有」，不回答「官方该返回什么」。
//    错误码由转发路径原样透传。

#ifndef OPENCUDA_LIBCUDART_CUDNN_CUDNN_CONV_EXEC_H_
#define OPENCUDA_LIBCUDART_CUDNN_CUDNN_CONV_EXEC_H_

#include <cudnn.h>

#include <string>

#include "libcudart/cudnn/cudnn_conv_plan.h"

namespace opencuda {
namespace cudnn {

// 自己算一次卷积，把结果写进 plan.y。
//
// 返回 true  = 成功（结果**已入队**，与官方同为异步 —— 调用方**不需要**同步）。
// 返回 false = 失败（`why` 会被填成一句可读的原因）：
//               **调用方必须回退转发官方，并原样返回官方状态码**。
//
// ⚠️ 前提：`plan` 必须是由 MakeConvPlan() 生成的（受支持子集已全部检查过）。
bool ExecuteOwnConv(cudnnHandle_t handle, const ConvPlan& plan, std::string* why);

// 观测：走「**真的拿不到流** → 默认流 + 返回前同步」兜底路径的次数（累计）。
//
// ⚠️ **只数真兜底**（`cudnnGetStream` 符号解析不到 / 返回错误）。
//    「拿到的是 legacy 默认流」由 ConvStreamDefaultCount() 单独数
//    —— 两者**语义不同**，混在一起 PM 就无法判断流处理对不对。
//
// 为什么单独计数：那条路径**必须在返回前同步**（否则会在错误的流上算），
// 代价是异步语义变成同步 —— 需要能被观测到。
unsigned long long ConvStreamFallbackCount();

// 观测：拿到的是 **legacy 默认流**（`cudnnGetStream` 返回 nullptr）的次数。
//
// 正常情况下这个数 = 卷积次数，而 ConvStreamFallbackCount() 应当是 **0**。
unsigned long long ConvStreamDefaultCount();

}  // namespace cudnn
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUDNN_CUDNN_CONV_EXEC_H_
