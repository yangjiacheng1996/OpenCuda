// OpenCuda · cuDNN · cudnnBackendExecute 的「图重建 + 自己算卷积 + 原样转发」
//
// 任务：T-m3-cudnn-conv-own · SA-0029（S1 的图重建由 SA-0027 交付）
//
// ── 本文件负责的符号 ────────────────────────────────────────────────────────
//
//   cudnnBackendExecute —— cuDNN backend API 的执行入口
//                          （coverage.csv：P0，框架每次卷积都会调用）
//
// ── 本阶段（S2）做什么、不做什么 ────────────────────────────────────────────
//
// 做什么：
//   * 在**官方** plan 描述符上读 `CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION`
//     （405，公开 getter，since 9.0.0），把卷积参数重建成我们自己的结构体
//     （逻辑全在 cudnn_graph_rebuild.h，纯函数、可单测）—— S1 已交付；
//   * 从旁路表取 X/W/Y 的设备地址（S1.5 的只读记录）；
//   * **判据全过时**：用 **im2col + 现有 Kahan GEMM** 自己把卷积算出来，
//     写进 Y，然后返回 `CUDNN_STATUS_SUCCESS`（**不转发**）；
//   * **任何不满足判据 / 自己算失败**：**原样转发官方**，并原样透传它的返回值。
//
// 不做什么：
//   * 不改描述符层的行为（描述符层**仍然全部转发官方**，见 docs/adr/ADR-005）。
//     唯一的例外是 SA-0028 引入的**只读记录**（ADR-005 §3.0「修订 R1」）：
//     SetAttribute / DestroyDescriptor 会顺手抄一份变体包的指针表，
//     但转发、返回值、官方对象内容**一个比特都不变**。
//   * 不做融合算子（`other_ops` 非空就转发）—— 那是 S3 的事。
//
// ── 「宁可转发，不要差不多对」 ───────────────────────────────────────────────
//
// 官方转发是**正确**的结果，自己算错是**错误**的结果（AGENTS.md §5.3）。
// 所以受支持子集的**每一条**判据都要显式检查（判据在 cudnn_conv_plan.h），
// 检查不过就转发；自己算的过程中**任何**一步失败，也回退转发，
// 并且**原样返回官方状态码**（绝不自造错误码）。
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
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <utility>

#include "forward/forward_dispatch.h"
#include "libcudart/cudnn/cudnn_conv_exec.h"
#include "libcudart/cudnn/cudnn_conv_plan.h"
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

// 环境变量 OPENCUDA_CUDNN_CONV=forward → **一律转发**（PM 用它做 A/B 对照）。
//
// 只认 "forward"（大小写不敏感）；其它值 = 默认（自己算）。
bool ConvForwardOnlyByEnv() {
  const char* value = std::getenv("OPENCUDA_CUDNN_CONV");
  if (value == nullptr || value[0] == '\0') {
    return false;
  }
  static const char kForward[] = "forward";
  size_t i = 0;
  for (; kForward[i] != '\0'; ++i) {
    const char a = value[i];
    if (a == '\0') {
      return false;
    }
    const char lower = (a >= 'A' && a <= 'Z') ? static_cast<char>(a - 'A' + 'a') : a;
    if (lower != kForward[i]) {
      return false;
    }
  }
  return true;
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

// S2 的自算统计。
//
//   own     —— 自己算成功并返回 SUCCESS 的次数；
//   forward —— **转发了官方**的次数（= 没有自己算成的次数，含失败回退）；
//   fail    —— 尝试自己算但失败（因而回退转发）的次数（是 forward 的子集）。
struct ConvStats {
  std::mutex mutex;
  unsigned long long own = 0;
  unsigned long long forward = 0;
  unsigned long long fail = 0;
  std::string last_reason;
  std::string last_shape;
};

RebuildStats& Stats() {
  static RebuildStats* stats = new RebuildStats();
  return *stats;
}

ConvStats& ConvStatsRef() {
  static ConvStats* stats = new ConvStats();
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

// ── S2 的自算观测钩子 ───────────────────────────────────────────────────────
//
// 契约与 S1 的钩子一致：**只读计数，绝不改变任何返回值**；计数是进程内累计值。

// 自己算成功的次数。
extern "C" unsigned long long opencuda_cudnn_conv_own_count(void) {
  ConvStats& stats = ConvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.own;
}

// 转发官方的次数（= 没有自己算成的次数）。
extern "C" unsigned long long opencuda_cudnn_conv_forward_count(void) {
  ConvStats& stats = ConvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.forward;
}

// 自己算失败后退回转发的次数。
extern "C" unsigned long long opencuda_cudnn_conv_fail_count(void) {
  ConvStats& stats = ConvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.fail;
}

// 最近一次「**不自己算**」的原因（const char*；每个转发分支都有可读的原因）。
// 返回内部缓冲的指针：调用方**不得**保存 —— 下一次 Execute 会覆盖它。
extern "C" const char* opencuda_cudnn_conv_last_reason(void) {
  ConvStats& stats = ConvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.last_reason.c_str();
}

// 最近一次**自己算**的形状摘要（const char*；一行、字段顺序固定）。
extern "C" const char* opencuda_cudnn_conv_last_shape(void) {
  ConvStats& stats = ConvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.last_shape.c_str();
}

// 走「**真的拿不到流** → 默认流 + 返回前同步」兜底路径的次数。
//
// ⚠️ **只数真兜底**（`cudnnGetStream` 符号解析不到 / 返回错误）。
//    「拿到的是 legacy 默认流」是**另一件事**，见下一个钩子 ——
//    两者混在一起 PM 就无法判断我们的流处理对不对。
//    正常情况下这个数应当是 **0**。
//
// ⚠️ **不随 opencuda_cudnn_conv_reset_stats 清零**（进程级累计值；
//    单用例读数用前后差值 —— 见 reset 钩子处的覆盖范围说明，SA-0092）。
extern "C" unsigned long long opencuda_cudnn_conv_stream_fallback_count(void) {
  return opencuda::cudnn::ConvStreamFallbackCount();
}

// 拿到的是 **legacy 默认流**（`cudnnGetStream` 返回 nullptr）的次数。
//
// 正常情况下这个数 = 卷积次数（handle 就在默认流上）→ **不**同步，
// 与官方 Execute 的异步语义一致。
//
// ⚠️ **不随 opencuda_cudnn_conv_reset_stats 清零**（进程级累计值；
//    单用例读数用前后差值 —— 见 reset 钩子处的覆盖范围说明，SA-0092）。
extern "C" unsigned long long opencuda_cudnn_conv_stream_default_count(void) {
  return opencuda::cudnn::ConvStreamDefaultCount();
}

// 清空自算统计（单测/差分每个用例开始前调用，保证互不干扰）。
//
// ⚠️ **覆盖范围是精确的，不是「全部计数器」**（SA-0092 定死，防误读 ——
//    SA-0089 观察-2 的教训：reset 后直读不在覆盖内的计数器，会把进程级
//    累计值误读成单用例计数）：
//
//    本钩子**清零**（ConvStats 一族，随每次 Execute 更新）：
//      own / forward / fail / last_reason / last_shape
//
//    本钩子**刻意不清**（各有自己的归属，进程内累计值）：
//      * stream_default / stream_fallback —— 流处理的健康度信号
//        （fallback 正常应为 0，是**进程级**不变量；按用例清零会丢掉
//        「整个进程有没有走过兜底」这个答案）。没有 reset 钩子，
//        读法 = 前后差值（SA-0089 §6.1 注¹ 同款）。
//      * pointer_captured / pointer_refused / table_size —— 指针表族的
//        抄表记账（cudnnBackendSetAttribute 更新）；表清空另有
//        opencuda_cudnn_pointer_table_clear（它也只清表条目、不清计数）。
//      * rebuild_ok / rebuild_fail / last_summary —— 重建统计，
//        由**另一个钩子** opencuda_cudnn_reset_rebuild_stats 负责。
//
//    为什么不扩成「全量清零」（任务书的 A 选项）：① 本批红线是「只加观测、
//    行为零变化」，改既有钩子的语义就是改行为；② docs/cudnn-profile.md H.4
//    已把本钩子契约写成「清零上面这些计数与摘要」（= 上面五个）；
//    ③ 既有读取方（SA-0089 的集成协议）依赖「stream/pointer 是进程级累计、
//    用差值派生每推理速率」的语义。详见 docs/reports/surface/SA-0092.md。
extern "C" void opencuda_cudnn_conv_reset_stats(void) {
  ConvStats& stats = ConvStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  stats.own = 0;
  stats.forward = 0;
  stats.fail = 0;
  stats.last_reason.clear();
  stats.last_shape.clear();
}

// 执行一个已 finalize 的 plan。
//
// 分派链：
//   读 plan JSON → 重建 → 查指针表 → 判「受支持子集」
//     ├── 全过 → im2col + Kahan GEMM → 成功则返回 SUCCESS（**不转发**）
//     └── 任一不过 / 自己算失败 → **原样转发官方**，原样返回官方状态码
//
// ⚠️ 签名写在一行里：gen_forwarders.py 的自动扫描要认出它是强定义，
//    否则会为它生成弱桩（产物里多一份兜底实现，排查时容易误判）。
extern "C" cudnnStatus_t cudnnBackendExecute(cudnnHandle_t handle, cudnnBackendDescriptor_t plan, cudnnBackendDescriptor_t variant_pack) {
  OfficialPlanJsonSource source;

  // ── ① 读 plan 的 JSON 表示 → 重建卷积参数 ────────────────────────────────
  //
  // 重建是**纯观测 + 自算的输入**：它失败只会导致「转发官方」，绝不会让
  // 框架的行为改变。异常也在 try 里（bad_alloc 之类）。
  opencuda::cudnn::RebuildResult rebuild;
  opencuda::cudnn::RebuiltGraph graph;
  rebuild = opencuda::cudnn::RebuildGraphFromPlan(plan, &source, &graph);

  // ── ② 查指针表（S1.5 的只读记录）────────────────────────────────────────
  //
  // 重建成功后才填（重建失败时 graph 里没有 conv_ops，填了也没意义）。
  // 查表失败就是 available == false —— 这是**显式状态**，据此转发。
  if (rebuild.ok) {
    try {
      opencuda::cudnn::PointerTable pointers;
      if (opencuda::cudnn::GlobalPointerTableStore().Lookup(variant_pack, &pointers)) {
        graph.pointers = std::move(pointers);
      }
    } catch (...) {
      // 查表异常 → 指针表保持 available == false → 转发。
    }
  }

  // ── ③ S1 的重建观测（行为不变）──────────────────────────────────────────
  try {
    const std::string summary = opencuda::cudnn::SummarizeRebuild(rebuild, graph);
    RebuildStats& stats = Stats();
    std::lock_guard<std::mutex> lock(stats.mutex);
    if (rebuild.ok) {
      ++stats.ok;
    } else {
      ++stats.fail;
    }
    stats.last_summary = summary;
  } catch (...) {
    // 摘要构造失败（内存不足）：丢弃本次观测，不影响行为。
  }

  // ── ④ 判「受支持子集」───────────────────────────────────────────────────
  //
  // ⚠️ **任何异常都不许**从本函数逃出去（框架会崩）→ 每一步都包在 try 里。
  std::string reason;
  bool supported = false;
  opencuda::cudnn::ConvPlan conv_plan;
  if (ConvForwardOnlyByEnv()) {
    reason = "env=forward";
  } else if (!rebuild.ok) {
    reason = "rebuild_failed";
  } else {
    // 不满足时 reason 会被填成一句可读的原因（判据见 cudnn_conv_plan.h）。
    try {
      supported = opencuda::cudnn::MakeConvPlan(graph, &conv_plan, &reason);
    } catch (...) {
      // 判据本身不该抛（纯逻辑）；真抛了也只是「不自己算」。
      supported = false;
    }
  }

  if (supported) {
    // ── ⑤ 自己算 ─────────────────────────────────────────────────────────
    std::string exec_reason;
    bool computed = false;
    try {
      computed = opencuda::cudnn::ExecuteOwnConv(handle, conv_plan, &exec_reason);
    } catch (...) {
      // 极端情况（内存不足等）：放弃自己算 → 回退转发。
      computed = false;
    }
    if (computed) {
      // 成功：**不转发**，返回 SUCCESS。
      // 本地路径要**手动打点**（转发层即探针，§6.2）。
      opencuda::forward::RecordCall("cudnn", "cudnnBackendExecute", /*forwarded=*/false);
      // 摘要与计数：**任何异常都不许**影响返回值。
      std::string shape_summary;
      try {
        shape_summary = opencuda::cudnn::SummarizeConvPlan(conv_plan);
      } catch (...) {
      }
      try {
        ConvStats& stats = ConvStatsRef();
        std::lock_guard<std::mutex> lock(stats.mutex);
        ++stats.own;
        stats.last_shape = shape_summary;
      } catch (...) {
      }
      return CUDNN_STATUS_SUCCESS;
    }
    // 失败 → 记一次 fail，然后回退转发（官方状态码原样透传）。
    try {
      reason = "exec_failed:" + exec_reason;
    } catch (...) {
    }
    try {
      ConvStats& stats = ConvStatsRef();
      std::lock_guard<std::mutex> lock(stats.mutex);
      ++stats.fail;
    } catch (...) {
    }
  }

  // ── ⑥ 转发官方（**原样**返回官方状态码）────────────────────────────────
  const int status = ForwardToOfficial(handle, plan, variant_pack);
  try {
    ConvStats& stats = ConvStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.forward;
    stats.last_reason = reason;
  } catch (...) {
    // 观测失败不影响已拿到的官方返回值。
  }
  return static_cast<cudnnStatus_t>(status);
}
