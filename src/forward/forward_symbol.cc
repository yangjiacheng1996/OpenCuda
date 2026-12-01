// OpenCuda · 转发层 · 符号解析
//
// 「库标识 → 官方 soname → 加载器 → 符号」这条链的实现。
//
// 实现在 .cc 里（不在头文件里）：这三个函数在**每次转发**时都会被调用一次，
// 但真正的开销在 Resolve() 里的 dlsym 缓存查找与加锁上 ——
// 映射表查找只是 11 项的线性比较，不值得为它牺牲头文件的自包含性。

#include "forward/forward_symbol.h"

namespace opencuda {
namespace forward {

const char* OfficialSonameForLibrary(const char* library) {
  if (library == nullptr) {
    return "";
  }
  for (size_t i = 0; i < detail::kMappingCount; ++i) {
    if (std::strcmp(detail::kMappings[i].library, library) == 0) {
      return detail::kMappings[i].soname;
    }
  }
  return "";
}

std::string LibraryForOfficialSoname(const std::string& soname) {
  for (size_t i = 0; i < detail::kMappingCount; ++i) {
    if (soname == detail::kMappings[i].soname) {
      return std::string(detail::kMappings[i].library);
    }
  }
  // 未知 soname：原样返回（返回**值**，不返回指针 —— 入参可能是临时对象）。
  return soname;
}

void* ResolveSymbolInLibrary(const char* library, const char* symbol_name) {
  const char* soname = OfficialSonameForLibrary(library);
  if (soname == nullptr || *soname == '\0') {
    common::LogError(std::string("未知库标识: ") + (library ? library : "(null)"));
    return nullptr;
  }
  ForwardLibrary* lib = GetLibrary(soname);
  if (lib == nullptr) {
    return nullptr;
  }
  return lib->Resolve(symbol_name);
}

// 映射表的自检：库标识与官方 soname 必须成对存在，且 soname 非空。
//
// 这是一条**运行期**的冗余检查 —— 编译期 static_assert 只能检查字面量，
// 检查不了「表里有没有漏项 / 有没有拼错」。
bool VerifyLibraryMappings() {
  for (size_t i = 0; i < detail::kMappingCount; ++i) {
    if (detail::kMappings[i].library == nullptr || detail::kMappings[i].soname == nullptr) {
      return false;
    }
    if (detail::kMappings[i].soname[0] == '\0') {
      return false;
    }
    // 反向映射必须能回来（否则表里有重复项或拼写不一致）。
    if (LibraryForOfficialSoname(detail::kMappings[i].soname) !=
        std::string(detail::kMappings[i].library)) {
      return false;
    }
  }
  return true;
}

}  // namespace forward
}  // namespace opencuda
