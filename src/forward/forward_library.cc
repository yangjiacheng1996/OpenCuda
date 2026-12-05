#include "forward/forward_library.h"

#include <sys/stat.h>

#include <map>
#include <memory>

namespace opencuda {
namespace forward {
namespace {

// 进程级 loader 表。用函数内 static 保证初始化顺序安全。
std::map<std::string, std::unique_ptr<ForwardLibrary>>& LoaderTable() {
  static std::map<std::string, std::unique_ptr<ForwardLibrary>>* table =
      new std::map<std::string, std::unique_ptr<ForwardLibrary>>();
  return *table;
}

std::mutex& LoaderTableMutex() {
  static std::mutex* m = new std::mutex();
  return *m;
}

}  // namespace

const char* ForwardStatusString(ForwardStatus status) {
  switch (status) {
    case ForwardStatus::kOk:
      return "ok";
    case ForwardStatus::kLibraryNotFound:
      return "library-not-found";
    case ForwardStatus::kLibraryLoadFailed:
      return "library-load-failed";
    case ForwardStatus::kSymbolNotFound:
      return "symbol-not-found";
    case ForwardStatus::kInvalidArgument:
      return "invalid-argument";
  }
  return "unknown";
}

ForwardLibrary::ForwardLibrary(const std::string& soname) : soname_(soname) {}

ForwardLibrary::~ForwardLibrary() {
  // 不 dlclose：官方 runtime 的析构顺序敏感（卸载后仍有静态析构函数引用它会崩）。
  // 进程退出时由内核回收，这是 dlopen 场景下的常规做法。
  handle_ = nullptr;
}

bool ForwardLibrary::EnsureLoaded() {
  std::lock_guard<std::mutex> guard(mutex_);
  return EnsureLoadedLocked();
}

bool ForwardLibrary::EnsureLoadedLocked() {
  if (handle_ != nullptr) {
    return true;
  }

  const std::string real_path = FindRealLibraryPath(soname_);
  if (real_path.empty()) {
    last_status_ = ForwardStatus::kLibraryNotFound;
    last_error_ = "找不到官方库 '" + soname_ + "' 的改名副本（改名区=" +
                  common::RealLibDir() +
                  "）。请先运行 tools/forward/prepare_real_libs.py。";
    common::LogError(last_error_);
    return false;
  }
  if (!common::FileExists(real_path)) {
    last_status_ = ForwardStatus::kLibraryNotFound;
    last_error_ = "改名副本不存在: " + real_path;
    common::LogError(last_error_);
    return false;
  }

  // 绝对路径 + RTLD_NOW | RTLD_LOCAL：
  //   * RTLD_NOW   —— 缺依赖要**立刻**失败，而不是在第一次调用时崩在半路；
  //   * RTLD_LOCAL —— 不把符号塞进全局作用域，避免污染其他库的符号解析
  //     （我们要的是「按句柄精确取」，不是「让 dlsym(RTLD_DEFAULT) 能找到」）。
  void* handle = dlopen(real_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    const char* err = dlerror();
    last_status_ = ForwardStatus::kLibraryLoadFailed;
    last_error_ = "dlopen 失败: " + real_path + " (" + (err ? err : "未知错误") + ")";
    common::LogError(last_error_);
    return false;
  }

  handle_ = handle;
  loaded_path_ = real_path;
  last_status_ = ForwardStatus::kOk;

  // 来源标注（SA-0078）：FindRealLibraryPath 的优先级是
  //   ① <改名区>/<soname>.real（dir）  ② manifest 条目（manifest）。
  // 这里用「结果是否等于目录候选路径」反推来源：① 优先级最高且候选存在时
  // 必然返回候选本身，所以相等 ⇒ 来自目录；不等 ⇒ 只能来自 manifest。
  // 判据就是命名约定本身（与 forward_manifest.cc 的 ① 一致），不需要改
  // forward_manifest.h 的接口。「从哪加载的」必须永远可日志追溯。
  const std::string dir_candidate =
      common::JoinPath(common::RealLibDir(), soname_ + ".real");
  const char* source = (real_path == dir_candidate) ? "dir" : "manifest";
  common::LogInfo("已加载官方库改名副本: " + soname_ + " [来源:" + source +
                  "] -> " + real_path);
  return true;
}

void* ForwardLibrary::Resolve(const char* symbol_name) {
  if (symbol_name == nullptr) {
    last_status_ = ForwardStatus::kInvalidArgument;
    return nullptr;
  }

  std::lock_guard<std::mutex> guard(mutex_);

  // 缓存命中路径：**不重复 dlsym**（AGENTS.md §5.3「懒加载 + 缓存」）。
  const auto cached = symbols_.find(symbol_name);
  if (cached != symbols_.end()) {
    return cached->second;
  }

  if (!EnsureLoadedLocked()) {
    return nullptr;
  }

  dlerror();  // 清掉上一次的错误
  void* address = dlsym(handle_, symbol_name);
  const char* err = dlerror();
  if (address == nullptr) {
    last_status_ = ForwardStatus::kSymbolNotFound;
    if (err != nullptr) {
      last_error_ = std::string("dlsym 失败: ") + symbol_name + " (" + err + ")";
    } else {
      last_error_ = std::string("符号不存在: ") + symbol_name;
    }
    common::LogWarn(last_error_);
    // 负缓存：找不到的符号也记一笔，避免每次调用都 dlsym 一次
    // （dlsym 失败也是一次符号表遍历，在热路径上很贵）。
    symbols_[symbol_name] = nullptr;
    return nullptr;
  }

  // 归属自检：拿到的地址必须属于**改名副本**。
  //
  // 为什么必须查：我们这个产物自己就导出了同名符号（cudaMalloc 等）。
  // 万一某处用了 dlsym(RTLD_DEFAULT) 之类的写法，就会拿到**自己**的符号，
  // 于是「转发」变成「自己调自己」= 无限递归。这里把住最后一道闸。
  std::string owner;
  if (!detail::QueryOwnerPath(address, &owner)) {
    last_status_ = ForwardStatus::kSymbolNotFound;
    last_error_ = std::string("无法反查符号归属: ") + symbol_name;
    common::LogError(last_error_);
    symbols_[symbol_name] = nullptr;
    return nullptr;
  }
  if (!detail::SameFile(owner, loaded_path_)) {
    last_status_ = ForwardStatus::kSymbolNotFound;
    last_error_ = std::string("符号 ") + symbol_name + " 解析到了 " + owner +
                  "，而不是改名副本 " + loaded_path_ + " —— 拒绝使用";
    common::LogError(last_error_);
    symbols_[symbol_name] = nullptr;
    return nullptr;
  }

  last_status_ = ForwardStatus::kOk;
  symbols_[symbol_name] = address;
  return address;
}

bool ForwardLibrary::OwnerPathOf(const void* address, std::string* out_path) const {
  return detail::QueryOwnerPath(address, out_path);
}

size_t ForwardLibrary::CachedSymbolCount() const {
  std::lock_guard<std::mutex> guard(mutex_);
  return symbols_.size();
}

bool ForwardLibrary::IsCached(const char* symbol_name) const {
  if (symbol_name == nullptr) {
    return false;
  }
  std::lock_guard<std::mutex> guard(mutex_);
  return symbols_.find(symbol_name) != symbols_.end();
}

ForwardLibrary* GetLibrary(const std::string& soname) {
  std::lock_guard<std::mutex> guard(LoaderTableMutex());
  auto& table = LoaderTable();
  const auto it = table.find(soname);
  if (it != table.end()) {
    return it->second.get();
  }
  auto& slot = table[soname];
  slot = std::unique_ptr<ForwardLibrary>(new ForwardLibrary(soname));
  return slot.get();
}

}  // namespace forward
}  // namespace opencuda
