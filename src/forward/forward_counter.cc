#include "forward/forward_counter.h"

#include <cstdio>
#include <sstream>
#include <vector>

#include "opencuda/opencuda_forward.h"

namespace opencuda {
namespace forward {
namespace {

CounterTable& Table() {
  static CounterTable* table = new CounterTable();
  return *table;
}

// JSON 字符串转义（够用即可：覆盖引号、反斜杠、控制字符）。
std::string JsonEscape(const std::string& in) {
  std::string out;
  out.reserve(in.size() + 8);
  for (char c : in) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
          out += buf;
        } else {
          out += c;
        }
    }
  }
  return out;
}

}  // namespace

std::shared_ptr<SymbolCounter> CounterFor(const std::string& library,
                                           const std::string& symbol) {
  CounterTable& table = Table();
  {
    std::lock_guard<std::mutex> guard(table.mutex);
    const auto it = table.entries.find(symbol);
    if (it != table.entries.end()) {
      return it->second;
    }
  }
  // 双重检查：先在锁外查一次（快路径），没有再进锁创建。
  std::lock_guard<std::mutex> guard(table.mutex);
  const auto it = table.entries.find(symbol);
  if (it != table.entries.end()) {
    return it->second;
  }
  auto counter = std::make_shared<SymbolCounter>();
  counter->library = library;
  counter->symbol = symbol;
  table.entries[symbol] = counter;
  return counter;
}

void RecordCall(const std::string& library, const std::string& symbol, bool forwarded) {
  if (symbol.empty()) {
    return;
  }
  std::shared_ptr<SymbolCounter> counter = CounterFor(library, symbol);
  counter->calls.fetch_add(1, std::memory_order_relaxed);
  if (forwarded) {
    counter->forwarded.fetch_add(1, std::memory_order_relaxed);
  }
}

uint64_t CallCount(const std::string& symbol) {
  CounterTable& table = Table();
  std::lock_guard<std::mutex> guard(table.mutex);
  const auto it = table.entries.find(symbol);
  if (it == table.entries.end()) {
    return 0;
  }
  return it->second->calls.load(std::memory_order_relaxed);
}

std::vector<SymbolCount> SnapshotCounts() {
  CounterTable& table = Table();
  std::vector<std::shared_ptr<SymbolCounter>> counters;
  {
    std::lock_guard<std::mutex> guard(table.mutex);
    counters.reserve(table.entries.size());
    for (const auto& entry : table.entries) {
      counters.push_back(entry.second);
    }
  }

  std::vector<SymbolCount> out;
  out.reserve(counters.size());
  for (const auto& counter : counters) {
    SymbolCount item;
    item.library = counter->library;
    item.symbol = counter->symbol;
    item.calls = counter->calls.load(std::memory_order_relaxed);
    item.forwarded = counter->forwarded.load(std::memory_order_relaxed);
    out.push_back(item);
  }
  // 按符号名排序：导出结果要稳定，否则 diff 每次都不一样（E3 踩过这个坑，
  // 见 registry SA-0004 的 pitfalls：JSON 字节哈希每次都不同）。
  for (size_t i = 1; i < out.size(); ++i) {
    for (size_t j = i; j > 0 && out[j].symbol < out[j - 1].symbol; --j) {
      std::swap(out[j], out[j - 1]);
    }
  }
  return out;
}

void ResetCounts() {
  CounterTable& table = Table();
  std::lock_guard<std::mutex> guard(table.mutex);
  for (auto& entry : table.entries) {
    entry.second->calls.store(0, std::memory_order_relaxed);
    entry.second->forwarded.store(0, std::memory_order_relaxed);
  }
}

std::string ExportCountsJson() {
  const std::vector<SymbolCount> counts = SnapshotCounts();

  std::ostringstream out;
  out << "{\n";
  out << "  \"schema\": \"opencuda.forward.counts/1\",\n";
  out << "  \"source\": \"opencuda-forward-layer\",\n";
  out << "  \"symbols\": [\n";
  for (size_t i = 0; i < counts.size(); ++i) {
    const SymbolCount& item = counts[i];
    out << "    {\"library\": \"" << JsonEscape(item.library) << "\", ";
    out << "\"symbol\": \"" << JsonEscape(item.symbol) << "\", ";
    out << "\"calls\": " << item.calls << ", ";
    out << "\"forwarded\": " << item.forwarded << "}";
    if (i + 1 < counts.size()) {
      out << ",";
    }
    out << "\n";
  }
  out << "  ]\n";
  out << "}\n";
  return out.str();
}

}  // namespace forward
}  // namespace opencuda
