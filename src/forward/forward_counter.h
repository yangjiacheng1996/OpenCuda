// OpenCuda · 转发层 · 调用计数
//
// AGENTS.md §5.3：「可观测：转发层统计每个符号的调用次数，直接喂给覆盖率矩阵的
// calls 字段 —— **转发层同时就是覆盖率探针**」。
//
// 为什么这件事值得单独一个文件：
//   * coverage.csv 的 calls 列**只能**来自实测（§4.2 / docs/callgraph/README.md）。
//     转发层是唯一「每次都必然经过」的位置 —— 无论该符号是本项目实现的、
//     还是转发给官方的，计数都在这里打点。
//   * 导出格式必须能被现成工具链消费：
//     tools/callgraph/build_coverage_csv.py 与 tools/coverage/gen_coverage.py
//     读的是 E3 采集器的 JSON（schema "opencuda.callgraph/1"）。
//     我们导出同构的 schema（"opencuda.forward.counts/1"），
//     这样 PM 可以直接把它喂进同一套报告工具，而不必写第二套解析。
//
// 并发：计数在多线程下会被并发更新（框架的 CUDA 调用天然多线程），
// 所以用 atomic。
//
// 对外契约在 include/opencuda/opencuda_forward.h。

#ifndef OPENCUDA_FORWARD_COUNTER_H_
#define OPENCUDA_FORWARD_COUNTER_H_

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace opencuda {
namespace forward {

// 单个符号的计数器（内部用；对外快照是 opencuda_forward.h 里的 SymbolCount）。
struct SymbolCounter {
  std::string library;
  std::string symbol;
  std::atomic<uint64_t> calls{0};      // 总调用次数
  std::atomic<uint64_t> forwarded{0};  // 其中转发给官方的次数
};

// 计数表：symbol → 计数器。
//
// 用 shared_ptr 持有点，让读路径（Snapshot）不必持锁拷贝整个 map。
struct CounterTable {
  std::mutex mutex;
  std::unordered_map<std::string, std::shared_ptr<SymbolCounter>> entries;
};

// 取（或创建）某符号的计数器。
std::shared_ptr<SymbolCounter> CounterFor(const std::string& library,
                                           const std::string& symbol);

}  // namespace forward
}  // namespace opencuda

#endif  // OPENCUDA_FORWARD_COUNTER_H_
