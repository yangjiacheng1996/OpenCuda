// OpenCuda · cuDNN · 「用哪条流、要不要同步」的**纯逻辑**判据
//
// 任务：T-m3-cudnn-conv-own · SA-0029（PM 验收修正 1）
//
// ── 为什么这个文件单独存在 ────────────────────────────────────────────────────
//
// 「流」这件事有三个分支，**每一个都会改变框架能不能读对结果**，
// 所以它必须能被**逐条单测** —— 而单测目标**不链** `src/libcudart/cudnn/*.cc`
// → 判据必须是**纯函数**（header-only、inline、不依赖 cuDNN 头）。
//
// 执行侧（cudnn_conv_exec.cc）只负责「问官方要流」，然后把结果交给本文件
// 的判据决定「用哪条流 / 要不要同步」。
//
// ── 三态判据（PM 2026-12-03 给定）────────────────────────────────────────────
//
// | `cudnnGetStream` 的结果                     | 语义                          | 动作                  |
// | ------------------------------------------- | ----------------------------- | --------------------- |
// | SUCCESS 且返回**非空**流                     | handle 绑定了**具体流**        | 用该流，**不**同步     |
// | SUCCESS 且返回**空**（nullptr）               | handle 绑的是 **legacy 默认流** | 用默认流，**不**同步   |
// | 解析不到符号 / 返回错误                       | **真的拿不到**                 | 用默认流 + **返回前同步** |
//
// ── 为什么「nullptr = legacy 默认流」**不**要同步 ─────────────────────────────
//
// 1. **legacy 默认流（stream 0）与其它 blocking 流之间有隐式同步语义** ——
//    框架在这个场景下用的就是默认流（PyTorch 的 `current_stream`）→
//    我们在默认流上排队天然有序。
// 2. **官方 Execute 在同一个 handle 上也是异步的** → 我们不同步才与官方语义
//    **一致**；同步反而会把异步管线打断（每次卷积都等一次）。
// 3. 「拿不到」与「拿到的是默认流」是**两件事**，观测钩子也必须分开
//    （`opencuda_cudnn_conv_stream_default_count` vs
//     `opencuda_cudnn_conv_stream_fallback_count`）—— 否则 PM 无法判断
//    我们的流处理对不对。
//
// ⚠️ **只有第三种（真兜底）才需要在返回前同步**：那种情况下我们不知道框架
//    用的是哪条流 → 框架可能在别的流上读还没算完的结果（竞态）。

#ifndef OPENCUDA_LIBCUDART_CUDNN_CUDNN_CONV_STREAM_H_
#define OPENCUDA_LIBCUDART_CUDNN_CUDNN_CONV_STREAM_H_

namespace opencuda {
namespace cudnn {

// 流的三种处置方式。
enum class StreamDecision {
  // handle 绑定了**具体流**（PyTorch 的 side stream 场景）→ 用它，不同步。
  kUseSpecificStream,
  // handle 绑的是 **legacy 默认流**（`cudnnGetStream` 返回 nullptr）
  // → 用默认流，**不**同步。
  kUseDefaultStream,
  // **真的拿不到**流（符号解析不到 / getter 返回错误）
  // → 用默认流，且**必须在返回前同步**。
  kFallbackAndSync,
};

// 判据的结果。
struct StreamChoice {
  StreamDecision decision = StreamDecision::kFallbackAndSync;
  // 传给 GEMM 的流（不透明指针）；nullptr = 默认流。
  void* stream = nullptr;
  // 返回前是否必须同步（**只有** kFallbackAndSync 为 true）。
  bool need_sync = false;
};

// 纯函数：把「问官方要流的结果」映射成「用哪条流 + 要不要同步」。
//
// getter_ok     —— `cudnnGetStream` 是否**成功返回**（符号解析到了且返回 SUCCESS）
// handle_stream —— 它返回的流（nullptr = legacy 默认流）
//
// ⚠️ **只有 getter_ok == false 才是「真兜底」**；返回 nullptr **不是**拿不到。
inline StreamChoice DecideStream(bool getter_ok, void* handle_stream) {
  StreamChoice choice;
  if (!getter_ok) {
    choice.decision = StreamDecision::kFallbackAndSync;
    choice.stream = nullptr;
    choice.need_sync = true;
    return choice;
  }
  if (handle_stream != nullptr) {
    choice.decision = StreamDecision::kUseSpecificStream;
    choice.stream = handle_stream;
    choice.need_sync = false;
    return choice;
  }
  choice.decision = StreamDecision::kUseDefaultStream;
  choice.stream = nullptr;
  choice.need_sync = false;
  return choice;
}

}  // namespace cudnn
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUDNN_CUDNN_CONV_STREAM_H_
