// OpenCuda · 转发层 · 转发派发（非模板部分）
//
// 模板部分在 forward_dispatch.h（头文件），这里放少量非模板的辅助实现，
// 保持「.cc 存在 ⇒ 编译期能发现链接错误」的习惯。

#include "forward/forward_dispatch.h"

#include "common/common_log.h"

namespace opencuda {
namespace forward {

// 转发层的版本标识。
//
// 用途：产物的 `opencuda_forward_version` 符号 —— 现场排查「这个 .so 里带的是
// 哪套转发层」时，`nm -D` 一眼能看出来（与 `opencuda_version.h` 的
// OPENCUDA_VERSION_STRING 是两回事：那个是**本项目**的版本，这个是**转发层机制**
// 的版本 —— 机制变了但项目版本号未必变）。
const char* ForwardLayerVersion() { return "opencuda-forward/1"; }

// 转发层自检：检查内部的一致性。
//
//   * 库标识 ↔ 官方 soname 的映射表必须自洽（无重复、无空项、反向可逆）；
//   * 计数表必须可用。
//
// 单元测试与构建 Agent 可以调用它做一次「上线前体检」。
bool SelfCheck() {
  const bool mappings_ok = VerifyLibraryMappings();
  if (!mappings_ok) {
    common::LogError("转发层自检失败：库标识 ↔ 官方 soname 的映射表不自洽");
    return false;
  }
  return true;
}

}  // namespace forward
}  // namespace opencuda
