// OpenCuda · 转发层 · 官方库加载
//
// 这是 §5.3 六条机制里最关键的一条：**绝对路径加载**。
//
// 为什么必须是绝对路径（而不是 RTLD_NEXT，也不是裸名）：
//
//   1. **RTLD_NEXT 语义陷阱**（AGENTS.md §5.3 / §11.3）：
//      PyTorch 的 libtorch_global_deps.so 只把 libcudart.so.13 拉进**全局**作用域；
//      cuBLAS / cuDNN 只是 libtorch_cuda.so 的**局部**依赖。
//      dlsym(RTLD_NEXT, "cudnnCreate") 在全局作用域里找不到 → 返回 NULL →
//      拦截器伪装成「成功但没干活」→ cuDNN handle 没建起来 →
//      框架抛一个**错误串为空**的 cuDNN error。
//      实测记录见 docs/agents/registry.jsonl 的 SA-0004 pitfalls。
//
//   2. **裸名 dlopen 会撞 soname 去重**：
//      glibc 的 dlopen 按 DT_SONAME 去重。若进程里已经有一个 soname 为
//      libcudart.so.13 的对象，再 dlopen 另一个路径下、soname 相同的文件，
//      glibc 会**直接返回第一个对象**。后果是「被测」那一段其实又跑了一遍
//      「基线」→ 差分测试永远「通过」= 假阴性（SA-0005 pitfalls 记录了同类陷阱）。
//
//   3. **绝对路径 + 改名副本**同时解决两者：
//      改名副本的 DT_SONAME 已被改成唯一名（如 libcuRT.so.13），
//      绝不会与官方那份撞名；按绝对路径 dlopen 又不会走搜索路径解析。
//
// 详见 docs/adr/ADR-001-转发层机制.md。
//
// 本文件是 `ForwardLibrary` 的实现细节头；对外契约在
// include/opencuda/opencuda_forward.h。

#ifndef OPENCUDA_FORWARD_LIBRARY_H_
#define OPENCUDA_FORWARD_LIBRARY_H_

#include <dlfcn.h>
#include <sys/stat.h>

#include <cstring>

#include "common/common_log.h"
#include "common/common_path.h"
#include "forward/forward_manifest.h"
#include "opencuda/opencuda_forward.h"

namespace opencuda {
namespace forward {
namespace detail {

// dladdr 反查：地址属于哪个共享对象文件。
//
// 这是「加载的确实是官方那份、不是我们自己的」这条验收点的实现基础
// （AGENTS.md §5.3 的 soname 陷阱就是靠它被发现的）。
inline bool QueryOwnerPath(const void* address, std::string* out_path) {
  if (address == nullptr) {
    return false;
  }
  Dl_info info;
  std::memset(&info, 0, sizeof(info));
  if (dladdr(address, &info) == 0) {
    return false;
  }
  if (info.dli_fname == nullptr) {
    return false;
  }
  if (out_path != nullptr) {
    *out_path = std::string(info.dli_fname);
  }
  return true;
}

// 两个路径是否指向同一个文件。
//
// 用 (dev, inode) 比而不是字符串比：改名副本可能被做成软链接，
// 路径字符串不同但其实是同一个文件。dev/ino 才是「同一个文件」的判据。
inline bool SameFile(const std::string& a, const std::string& b) {
  if (a.empty() || b.empty()) {
    return false;
  }
  struct stat sa;
  struct stat sb;
  if (::stat(a.c_str(), &sa) != 0 || ::stat(b.c_str(), &sb) != 0) {
    // stat 不了就退化成字符串比较（总比直接判不等好）。
    return a == b;
  }
  return sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino;
}

}  // namespace detail
}  // namespace forward
}  // namespace opencuda

#endif  // OPENCUDA_FORWARD_LIBRARY_H_
