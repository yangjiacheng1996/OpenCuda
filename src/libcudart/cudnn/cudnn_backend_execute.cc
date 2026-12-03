// OpenCuda · cuDNN · cudnnBackendExecute 的「图重建 + 原样转发」
//
// 任务：T-m3-cudnn-graph-rebuild · SA-0027
//
// ── 本文件负责的符号 ────────────────────────────────────────────────────────
//
//   cudnnBackendExecute —— cuDNN backend API 的执行入口
//                          （coverage.csv：P0，框架每次卷积都会调用）
//
// ── 本阶段（S1）做什么、不做什么 ────────────────────────────────────────────
//
// 做什么：
//   * 在**官方** plan 描述符上读 `CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION`
//     （405，公开 getter，since 9.0.0），把卷积参数重建成我们自己的结构体
//     （逻辑全在 cudnn_graph_rebuild.h，纯函数、可单测）；
//   * 把重建结果记进 `opencuda_` 前缀的观测钩子（计数器 + 最近一次摘要）；
//   * **始终**把调用原样转发给官方 cuDNN，并原样透传它的返回值。
//
// 不做什么：
//   * 不算卷积（S2）；
//   * 不改描述符层的行为（描述符层**仍然全部转发官方**，见 docs/adr/ADR-005）。
//     唯一的例外是 SA-0028 引入的**只读记录**（ADR-005 §3.0「修订 R1」）：
//     SetAttribute / DestroyDescriptor 会顺手抄一份变体包的指针表，
//     但转发、返回值、官方对象内容**一个比特都不变**。
//
// 为什么「始终转发」是硬要求：本阶段的价值是**观测与验证**，不是替换。
// 一旦自己算，输出就不再逐位一致，差分基线会失去参照。
//
// ── 为什么读 JSON，而不是顺着描述符链往下走 ─────────────────────────────────
//
// 实测（cuDNN 9.24 / RTX 4070 Laptop，详见 docs/cudnn-profile.md §7）：
// 所有「指向另一个描述符」的属性（OP→CONV_DESC/X/W/Y、GRAPH→OPS）
// 与所有指针数组（VARIANT_PACK 的 UNIQUE_IDS / DATA_POINTERS）在已 finalize
// 的官方描述符上**都读不回来**（NOT_SUPPORTED 3000 / NOT_INITIALIZED 1001）。
// 只有 405（JSON 表示）与少量标量属性可读。所以重建走 JSON。
//
// 指针表因此改由「只读记录」提供（SA-0028）：见 cudnn_pointer_table.h。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 的 discover_implemented() 用正则扫
// src/libcudart/** 下的**强定义**，据此跳过为这些符号生成弱符号兜底桩。
// 该正则按「行首的完整定义形态」匹配 → **块注释里独占一行的签名会被误判**。
// 所以本文件只用 // 行注释，且不在注释里写出完整形态的签名。
// 真正的定义写在**一行**里（与 cublasLtMatmul 的写法一致）。

#include <cudnn.h>

#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <utility>

#include "forward/forward_dispatch.h"
#include "libcudart/cudnn/cudnn_graph_rebuild.h"
#include "libcudart/cudnn/cudnn_pointer_table.h"

namespace {

// 官方 getter（**只读**，不解引用官方不透明结构体 —— §7.2 红线）。
//
// 走转发层解析（绝对路径 dlopen 改名副本 + 归属自检 + 缓存），与兜底桩
// 落到同一份官方实现上。**不用** ::cudnnBackendGetAttribute 直接调，原因有两条：
//   1. 那会走我们自己的弱桩 → 额外记一次该符号的调用计数，污染 coverage 的 calls；
//   2. 归属自检在这里是保护（防止解析到我们自己）。
using GetAttributeFn = decltype(&::cudnnBackendGetAttribute);

GetAttributeFn ResolveGetAttribute() {
  return opencuda::forward::ResolveAs<GetAttributeFn>("cudnnBackendGetAttribute", "cudnn");
}

// 读 plan 的 JSON 表示（405）。两段式：先问条数，再按条数取。
//
// 官方约定（cudnn_graph.h 的 CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION）：
//   类型 CUDNN_TYPE_CHAR；count 为字符数。
// 任何一步失败都返回 false（→ 调用方只转发，不重建）。
bool ReadPlanJsonAttribute(void* plan, std::string* out) {
  if (plan == nullptr || out == nullptr) {
    return false;
  }
  GetAttributeFn get = ResolveGetAttribute();
  if (get == nullptr) {
    return false;
  }
  cudnnBackendDescriptor_t descriptor = reinterpret_cast<cudnnBackendDescriptor_t>(plan);

  int64_t count = 0;
  cudnnStatus_t status =
      get(descriptor, CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION, CUDNN_TYPE_CHAR, 0,
          &count, nullptr);
  if (status != CUDNN_STATUS_SUCCESS || count <= 0) {
    return false;
  }

  // 多留一个字节并清零：即使官方不写结尾 NUL，下面的裁剪也不会越界。
  std::string buffer(static_cast<size_t>(count) + 1, '\0');
  int64_t got = 0;
  status = get(descriptor, CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION, CUDNN_TYPE_CHAR,
               count, &got, &buffer[0]);
  if (status != CUDNN_STATUS_SUCCESS || got <= 0) {
    return false;
  }
  // got 可能包含结尾 NUL；裁到实际内容为止（两个上界都要防）。
  size_t length = static_cast<size_t>(got);
  if (length > buffer.size()) {
    length = buffer.size();
  }
  while (length > 0 && buffer[length - 1] == '\0') {
    --length;
  }
  if (length == 0) {
    return false;
  }
  buffer.resize(length);
  *out = std::move(buffer);
  return true;
}

// PlanJsonSource 的生产实现：走官方 getter。
class OfficialPlanJsonSource : public opencuda::cudnn::PlanJsonSource {
 public:
  bool ReadPlanJson(void* plan, std::string* out) override {
    return ReadPlanJsonAttribute(plan, out);
  }
};

// 转发回调：把三个不透明指针原样交给官方 cuDNN。
//
// 用 ForwardCallInLibrary 而不是手写 dlsym：它一次做完「解析 → 归属自检 →
// 计数 → 透传」（§5.3 / §6.2）。计数也在这里发生，所以本文件**不要**再
// 额外 RecordCall 一次 cudnnBackendExecute（会翻倍）。
int ForwardToOfficial(void* handle, void* plan, void* variant_pack) {
  using ExecuteFn = decltype(&::cudnnBackendExecute);
  return static_cast<int>(opencuda::forward::ForwardCallInLibrary<ExecuteFn>(
      "cudnn", "cudnnBackendExecute", reinterpret_cast<cudnnHandle_t>(handle),
      reinterpret_cast<cudnnBackendDescriptor_t>(plan),
      reinterpret_cast<cudnnBackendDescriptor_t>(variant_pack)));
}

// ── 观测钩子（opencuda_ 前缀 → 被版本脚本导出；不改变任何行为）─────────────
//
// 用堆上的单例 + 互斥量：避免静态析构顺序问题，也避免多线程框架下撕裂计数。
struct RebuildStats {
  std::mutex mutex;
  unsigned long long ok = 0;
  unsigned long long fail = 0;
  std::string last_summary;
};

RebuildStats& Stats() {
  static RebuildStats* stats = new RebuildStats();
  return *stats;
}

}  // namespace

// ── 对外观测钩子 ────────────────────────────────────────────────────────────
//
// 用途：单元测试与差分测试核对「重建出来的参数是否正确」。
// 契约：只读、只记，**绝不**影响 cudnnBackendExecute 的返回值。

extern "C" unsigned long long opencuda_cudnn_rebuild_ok_count(void) {
  RebuildStats& stats = Stats();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.ok;
}

extern "C" unsigned long long opencuda_cudnn_rebuild_fail_count(void) {
  RebuildStats& stats = Stats();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.fail;
}

// 最近一次重建的一行摘要（重建失败时是 "ok=0 reason=..."）。
// 返回内部缓冲的指针：调用方**不得**保存，也**不得**跨线程使用 ——
// 它是观测用途，下一次 Execute 会覆盖它。
extern "C" const char* opencuda_cudnn_last_rebuild_summary(void) {
  RebuildStats& stats = Stats();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.last_summary.c_str();
}

// 清空计数与摘要（单测/差分每个用例开始前调用，保证互不干扰）。
extern "C" void opencuda_cudnn_reset_rebuild_stats(void) {
  RebuildStats& stats = Stats();
  std::lock_guard<std::mutex> lock(stats.mutex);
  stats.ok = 0;
  stats.fail = 0;
  stats.last_summary.clear();
}

// 执行一个已 finalize 的 plan。
//
// 分派链（全部在头文件里，可被单测用假数据源/假转发函数覆盖）：
//   读 plan JSON → 重建 → **无条件**转发官方 → 原样返回官方状态码。
//
// ⚠️ 签名写在**一行**里：gen_forwarders.py 的自动扫描要认出它是强定义，
//    否则会为它生成弱桩（产物里多一份兜底实现，排查时容易误判）。
extern "C" cudnnStatus_t cudnnBackendExecute(cudnnHandle_t handle, cudnnBackendDescriptor_t plan, cudnnBackendDescriptor_t variant_pack) {
  OfficialPlanJsonSource source;

  // ExecuteWithRebuild 内部保证「重建出任何问题都不影响转发」，
  // 这里再兜一层 catch：观测代码绝不能让框架崩掉（S1 的硬要求）。
  opencuda::cudnn::ExecuteOutcome outcome;
  try {
    outcome = opencuda::cudnn::ExecuteWithRebuild(handle, plan, variant_pack, &source,
                                                  &ForwardToOfficial);
  } catch (...) {
    // 极端情况（内存不足等）：重建放弃，仍然转发，行为与官方一致。
    return static_cast<cudnnStatus_t>(ForwardToOfficial(handle, plan, variant_pack));
  }

  // 记录观测（失败也不能影响返回值）。
  try {
    // 指针表：重建成功后才填（重建失败时 graph 里没有 conv_ops，填了也没意义）。
    // 查表失败就是 available == false —— 这是**显式状态**，S2 据此转发。
    // ⚠️ 查表也在 try 里：它只是观测，任何异常都不许改变已拿到的官方返回值。
    if (outcome.rebuild.ok) {
      opencuda::cudnn::PointerTable pointers;
      if (opencuda::cudnn::GlobalPointerTableStore().Lookup(variant_pack, &pointers)) {
        outcome.graph.pointers = std::move(pointers);
      }
    }

    const std::string summary =
        opencuda::cudnn::SummarizeRebuild(outcome.rebuild, outcome.graph);
    RebuildStats& stats = Stats();
    std::lock_guard<std::mutex> lock(stats.mutex);
    if (outcome.rebuild.ok) {
      ++stats.ok;
    } else {
      ++stats.fail;
    }
    stats.last_summary = summary;
  } catch (...) {
    // 摘要构造失败（内存不足）：丢弃本次观测，不影响已拿到的官方返回值。
  }

  return static_cast<cudnnStatus_t>(outcome.status);
}
