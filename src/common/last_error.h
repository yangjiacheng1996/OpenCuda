// OpenCuda · 公共设施 · 每线程 last-error 状态（合并语义的核心）
//
// 任务：T-fix-issue-0005a-last-error-semantics · SA-0054（0054a：语义子批）
// 依据：docs/reports/surface/SA-0053.md（九问实测）+ 任务书 §一 的 PM 拍板。
//
// ════════════════════════════════════════════════════════════════════════════
// 一、为什么需要它（ISSUE-0005，P1）
// ════════════════════════════════════════════════════════════════════════════
//
// 官方 runtime 对**一切同步失败**（含纯参数校验失败）都会写一个**每线程**的
// last-error 状态（SA-0053 Q1/Q3 实测）；框架靠 `cudaGetLastError()` 判错。
// 我们的自研（驱动直通/本地逻辑）符号失败时只返回错误码、**不写**这个状态
// → 靠 last-error 判错的调用方漏检（SA-0053 Q5 实测复现，4 个代表符号）。
//
// 修复 = 两侧状态 + 合并读（PM 拍板的方案 A，拆 0054a/0054b 两子批）：
//
//   * **我们侧**：本文件维护的线程局部状态（`ThreadLastRef`）；
//     写侧 setter 由实现批的 ~501 个错误返回点调用（0054b 机械插桩；
//     其中 13 个 `ToCudaError` 漏斗改本体、483 处裸校验换 `OC_RETURN_ERR`）。
//   * **官方侧**：转发/弱桩符号的失败经官方 runtime 记账，状态活在
//     **改名副本**里 —— 经转发层解析副本的 peek/get 读到的就是同一份
//     （SA-0053 Q8 实测：同一实例、get 清 peek 不清、无需逆向）。
//   * **合并读**：`cudaGetLastError` / `cudaPeekAtLastError` 的自研体
//     （src/libcudart/error/error_state.cc）返回「我们侧 + 官方侧」的合并结果。
//
// ════════════════════════════════════════════════════════════════════════════
// 二、语义规格（SA-0053 §4 的 S1–S7；本文件只负责读侧与状态容器）
// ════════════════════════════════════════════════════════════════════════════
//
//   S1  状态是 per-thread 的            → thread_local（粒度 = 线程，与官方一致）
//   S2  一切同步失败都写                → setter 由错误返回点调用（0054b）
//   S3  成功调用不写也不清              → SetThreadLastError(cudaSuccess) 是 no-op
//   S4  get 取走即清；peek 不清         → GetMerged / PeekMerged 复刻
//   S5  异步错误由同步点报告并写入      → 与今天一样：launch/sync 目前是转发，
//                                           官方记账；将来自研时它们的错误路径
//                                           必须同样调 setter（后续批次的固定约束）
//   S6  同步类 launch 错误走 S2         → 同 S5
//
// ════════════════════════════════════════════════════════════════════════════
// 三、合并读的两条策略（PM 拍板 ②③；SA-0053 Q9 实证选型）
// ════════════════════════════════════════════════════════════════════════════
//
// 1. **打点**（决策②）：「读官方」一律经转发层（`ForwardCudart`）→
//    `cudaGetLastError` / `cudaPeekAtLastError` 的 calls 计数能被覆盖率探针
//    观测到（转发层即覆盖率探针，AGENTS.md §6.2）。我们侧命中时**短路**、
//    不打点（没到转发层，计数诚实）。
//
// 2. **报谁清谁**（决策③，Q9-seq2 实证）：
//      * 我们侧非零 → 报我们侧并**只清我们侧**，官方 pending 保留给下一次读；
//      * 我们侧为零且官方非零 → 报官方侧（经官方 get 取走即清官方）；
//      * 两侧皆空 → 回 cudaSuccess。
//    **禁止** naive「每次 get 都先 drain 官方」：我们侧有未读错误时会
//    **静默丢弃官方错误**（SA-0053 Q9-seq2-G3 实测 reads=(7,0)、官方状态归零；
//    单测 test_cudart_last_error.cc 里用反例复现了这个丢失）。
//
// 3. **优先级 ours 优先 + 文档化**（决策③）：官方状态无时间戳可读，合并不了
//    真实时间序。代价：我们侧的**旧**错误可能压过官方侧的**新**错误一轮
//    （Q9-seq2：先报 7 后报 1）。两侧报出的都是错误（框架都会走错误路径），
//    混序场景罕见 → 选 ours 优先（确定性、易测试）。official 优先是镜像缺陷。
//    被否决的替代：给所有转发调用包时间戳 —— 改动面爆炸且官方内部行为
//    （async surfacing）包不到，收益不成比例。
//
// 双侧都失败时框架要**读两次**才能看全（比官方单槽语义「多报」）—— 这是
// 「不丢错误」的代价，SA-0053 R3 已评估：框架单次检查仍见错误 → 走错误路径，
// 不受损；循环读到净也正常。
//
// ════════════════════════════════════════════════════════════════════════════
// 四、转发层不可用时的退化（SA-0053 R4）
// ════════════════════════════════════════════════════════════════════════════
//
// `RealPeekAtLastError` / `RealGetLastError` 走 `ForwardCudart`：解析失败时
// 返回 `cudaErrorSymbolNotFound(500)`（`ForwardFailure` 的既有语义），
// **绝不伪造 cudaSuccess**（那等于宣称「官方侧干净」）。我们侧非零时照常
// 报我们侧（不依赖转发层）。行为与今天纯转发版本一致 —— 不引入新的退化面。
//
// ════════════════════════════════════════════════════════════════════════════
// 五、为什么定义放在头文件里（inline）而不是 .cc
// ════════════════════════════════════════════════════════════════════════════
//
// 与 src/common/driver_init.h §五 完全同一理由：`CMakeLists.txt` 的
// `opencuda_core` 目标是**显式源文件清单**（不是 GLOB），而本任务的白名单
// **不含** `CMakeLists.txt` → 新建 `src/common/last_error.cc` 不会被任何目标
// 编译（死代码），实现文件 include 本头文件时会**链接期 undefined reference**。
// → 定义以 `inline` 放本头文件：零 CMake 改动即可被
//   ① 产物侧（src/libcudart/error/error_state.cc，GLOB 自动收）与
//   ② 单测侧（tests/unit/**，直接链接 opencuda_core 对象）使用。
// → `thread_local` 变量在 inline 函数内：同一链接单元（产物 .so / 单测可执行
//   文件）里**只有一份**；产物带 `-Bsymbolic` 且版本脚本把非导出符号设为
//   local → 产物与宿主进程之间**不会**互相串状态（各用各的实例，这正是
//   我们要的：每份 runtime 实例一套 per-thread 状态）。
//
// ⚠️ 单测里「直接调 setter + 直接调 GetMerged/PeekMerged」验的是**单测可执行
// 文件自己这份实例**的语义；产物 .so 里那份实例由产物级用例（dlsym 产物的
// cudaGetLastError/cudaPeekAtLastError）验「合并读官方」一侧。0054a 阶段
// 产物内没有任何写侧调用点 → 产物侧我们状态恒 0，合并读 == 官方读。
//
// ════════════════════════════════════════════════════════════════════════════
// 六、注释风格
// ════════════════════════════════════════════════════════════════════════════
//
// 本文件在 src/common/（tools/forward/gen_forwarders.py 只扫 src/libcudart/），
// 不受「独占一行的完整签名」扫描约束；但为与 error_state.cc 保持一致，
// 仍只用 // 行注释。

#ifndef OPENCUDA_COMMON_LAST_ERROR_H_
#define OPENCUDA_COMMON_LAST_ERROR_H_

#include <cuda_runtime_api.h>

#include "forward/forward_dispatch.h"

namespace opencuda {
namespace error {

// ── 我们侧的线程局部状态（S1/Q3）────────────────────────────────────────────
//
// 只存「最后一个未被取走的本地错误」。暴露引用是为了让单测能**直接观察 /
// 构造**我们侧状态（0054a 的写侧插桩在 0054b，单测用 setter 代替）；
// 实现批**不要**绕过 SetThreadLastError 直接改它（会漏掉 S3 的 no-op 语义）。
inline cudaError_t& ThreadLastRef() {
  static thread_local cudaError_t v = cudaSuccess;
  return v;
}

// ── setter：失败才写（S3/Q6：成功是 no-op，既不清也不写）────────────────────
//
// 由 0054b 的 ~501 个错误返回点调用：
//   ① 13 个文件的 ToCudaError 漏斗本体（m == cudaSuccess 时自动 no-op）；
//   ② 483 处裸校验返回 → 换 OC_RETURN_ERR 宏（见文件底部）。
inline void SetThreadLastError(cudaError_t e) {
  if (e != cudaSuccess) {
    ThreadLastRef() = e;
  }
}

// ── 官方一侧：经转发层读改名副本的 peek / get（决策②：打点）────────────────
//
// 解析的是**改名副本**里的官方实现（SA-0053 Q8 实测：与转发符号写状态的
// 是同一实例；归属自检防自递归）。解析失败 → ForwardFailure 给 500，
// 绝不伪造 0（§四）。
inline cudaError_t RealPeekAtLastError() {
  return ::opencuda::forward::ForwardCudart<decltype(&::cudaPeekAtLastError)>(
      "cudaPeekAtLastError");
}

inline cudaError_t RealGetLastError() {
  return ::opencuda::forward::ForwardCudart<decltype(&::cudaGetLastError)>(
      "cudaGetLastError");
}

// ── 合并 peek：两侧都不清（S4/Q9-seq3），ours 优先 ──────────────────────────
//
// 我们侧非零 → 直接报（短路，不打点）；否则经转发层读官方 peek（打点）。
inline cudaError_t PeekMerged() {
  const cudaError_t ours = ThreadLastRef();
  if (ours != cudaSuccess) {
    return ours;
  }
  return RealPeekAtLastError();
}

// ── 合并 get：策略「报谁清谁」（§三.2），ours 优先 ──────────────────────────
//
// 与 SA-0053 §6.1.1 伪代码的唯一差异：它先 RealPeek 再 RealGet 两步，
// 这里**直接 RealGet 一步** —— 同一线程内 peek 与 get 之间没有任何可改变
// 官方状态的执行点，两步与一步观测等价，少一跳转发（也少一次打点）。
inline cudaError_t GetMerged() {
  cudaError_t ours = ThreadLastRef();
  if (ours != cudaSuccess) {
    // 报我们侧：只清我们侧，**不碰官方**（否则就是被禁止的 naive drain，
    // 会静默丢官方错误 —— Q9-seq2-G3 反例）。
    ThreadLastRef() = cudaSuccess;
    return ours;
  }
  // 我们侧空 → 报官方侧：官方 get 取走即清官方（S4）。两侧皆空 → 0。
  return RealGetLastError();
}

}  // namespace error
}  // namespace opencuda

// ── 裸校验返回的插桩宏（0054b 使用；本批只定义不插桩）──────────────────────
//
//   return cudaErrorInvalidValue;      →      OC_RETURN_ERR(cudaErrorInvalidValue);
//
// 与「直接调 SetThreadLastError 再 return」等价；用宏是为了 483 处机械替换
// 不出错（一处写错就是漏写状态）。漏斗（ToCudaError 本体）不用这个宏，
// 直接加一行 SetThreadLastError（见 SA-0053 §6.1.1 ①）。
#define OC_RETURN_ERR(expr)                                                  \
  do {                                                                       \
    cudaError_t oc_return_err_value_ = (expr);                               \
    ::opencuda::error::SetThreadLastError(oc_return_err_value_);             \
    return oc_return_err_value_;                                             \
  } while (0)

#endif  // OPENCUDA_COMMON_LAST_ERROR_H_
