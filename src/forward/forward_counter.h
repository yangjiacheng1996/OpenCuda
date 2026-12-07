// OpenCuda · 转发层 · 调用计数（interned 表；SA-0099 · O2 重构）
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
// ── SA-0099 · O2：为什么从「unordered_map + mutex」换成「interned 开放寻址表」──
//
// 旧路径每次 RecordCall：2×std::string 构造（符号名 >15 字符走堆）→ mutex →
// unordered_map 查找（再 hash 一次）→ atomic。SA-0098 §4.4 FT 仪表化实测
// 0.22–0.36µs/次 × ~386k 次/prompt = 转发层回退的主体成分之一。
//
// 新路径（红线 A：计数语义**逐位保持**）：
//   * 符号名首次出现时 **intern**（FNV-1a hash → 开放寻址槽，linear probing）；
//   * 热路径 = hash + 探测 + strcmp 验名 + 原子加 —— **零 string 构造、零锁**；
//   * 新符号插入与表扩容都在 mutex 下（每符号一辈子一次，冷路径）；
//   * 槽指针用 atomic store(release)/load(acquire) 发布：InternedCounter 构造
//     完成（含两个 std::string）之后才发布指针 → 读路径无数据竞争。
//
// 与旧表逐位一致的语义（单测 tests/unit/test_forward_recordcall.cc 钉死）：
//   * key 只有符号名（旧 CounterFor 也只按 symbol 查；library 首建时记录，
//     之后同名不同 library 的记录**不改** library —— 首写者胜）；
//   * 快照按符号名升序；ExportCountsJson schema 不变；
//   * ResetCounts 原地清零（条目**留在**表里，快照仍可见、计数为 0）。
//
// 并发模型：计数用 atomic（relaxed，与旧表同）；表结构写入用 mutex；
// 扩容时旧表**不释放不修改**（有界泄漏：每次扩容只多 ~capacity×8B，扩容
// 次数对数级）→ 读路径永远不需要关心 rehash，拿着旧表指针也一定能找到
// 旧表里的全部条目（新表是旧表的超集）。
//
// 对外契约在 include/opencuda/opencuda_forward.h。

#ifndef OPENCUDA_FORWARD_COUNTER_H_
#define OPENCUDA_FORWARD_COUNTER_H_

#include <atomic>
#include <cstdint>
#include <string>

namespace opencuda {
namespace forward {

// 单个符号的计数器（interned 表的条目；进程生命周期，不释放）。
//
// 构造后 library / symbol / name **只读**（发布前写完）；calls / forwarded
// 是热路径上唯一的可变状态（原子）。
struct InternedCounter {
  std::string library;   // 归属库（coverage.csv 的 library 列；首建时写定）
  std::string symbol;    // 符号名（coverage.csv 的 symbol 列；首建时写定）
  const char* name;      // = symbol.c_str() 的缓存（探测时省一次成员调用；
                         // symbol 写定后不再变 → 指针稳定）
  std::atomic<uint64_t> calls{0};      // 总调用次数
  std::atomic<uint64_t> forwarded{0};  // 其中转发给官方的次数
};

}  // namespace forward
}  // namespace opencuda

#endif  // OPENCUDA_FORWARD_COUNTER_H_
