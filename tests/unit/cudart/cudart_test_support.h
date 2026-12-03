// OpenCuda · 单元测试 · cudart「导出面补齐」这一批的公共测试设施
//
// 任务：T-m3-runtime-missing-8 · SA-0030
//
// ── 这个头文件提供什么 ──────────────────────────────────────────────────────
//
// 1. **定位两方**：
//      * 「官方那侧」= 转发层的**改名副本**（DT_SONAME 已改，dlopen 绝对路径）；
//      * 「我们那侧」= 本项目构建出来的产物 libcudart.so.13。
// 2. 从两边各取一个符号（dlsym），在**同一个进程**里并排调用 → 逐位比对。
//
// ── 为什么必须用「改名副本」而不是官方原件 ───────────────────────────────────
//
// AGENTS.md §5.3：转发层按**绝对路径** dlopen 改名副本。
// 直接 dlopen 官方原件会有两个问题：
//   * **soname 去重**：glibc 的 dlopen 按 DT_SONAME 去重 → 「被测」其实又跑了一遍
//     官方 → 差分永远全绿（假绿，见 registry SA-0005）；
//   * **两份实现同进程**：官方原件的 soname 是 libcudart.so.13，正是「替换面」本体。
//
// 所以测试也必须走改名副本，与转发层保持一致。
//
// ⚠️ **为什么不能直接复用 tests/unit/cublaslt/cublas_test_support.h 的
//    OfficialSymbol()** —— 那个 helper 的 `OpenRenamedCopy()` 只认
//    cublas / cublasLt 两个 soname（它内部有两个 static 句柄），传
//    "libcudart.so.13" 会返回 nullptr。而那个头文件**不在本任务的白名单内**
//    （白名单是 tests/unit/cudart/**），我们也不能改它 → 自己写一份。
//    （它的 `QueryDynamicSymbol` / `SymbolBinding` 是**通用**的 ELF 解析工具，
//    与库无关 → 那部分直接复用。）
//
// ── 前置条件不满足就「跳过」而不是「失败」────────────────────────────────────
//
// 改名副本没准备好是**部署状态**，不是代码缺陷（AGENTS.md §1.9）：
// 跑 tools/forward/prepare_real_libs.py 之前，改名副本不存在。
// 此时 SKIP（跳过）并打印原因，不判 FAIL。

#ifndef OPENCUDA_TESTS_UNIT_CUDART_CUDART_TEST_SUPPORT_H_
#define OPENCUDA_TESTS_UNIT_CUDART_CUDART_TEST_SUPPORT_H_

#include <dlfcn.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#include "common/common_path.h"
#include "forward/forward_manifest.h"
#include "opencuda/opencuda_forward.h"

namespace opencuda {
namespace cudart_test {

// 本组涉及的官方库（转发层的库标识 → 官方 soname）。
constexpr char kCudartSoname[] = "libcudart.so.13";
constexpr char kProductFileName[] = "libcudart.so.13";

// ── 官方那侧：改名副本 ───────────────────────────────────────────────────────

// 改名副本的绝对路径（空串 = 没准备好）。
inline std::string OfficialCopyPath() {
  const std::string path = opencuda::forward::FindRealLibraryPath(kCudartSoname);
  if (path.empty() || !opencuda::common::FileExists(path)) {
    return std::string();
  }
  return path;
}

// 载入改名副本（进程内只载一次）。
//
// 绝对路径 + RTLD_LOCAL（与转发层同一套加载方式：forward_library.cc）。
inline void* OpenOfficialCopy() {
  static void* handle = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    const std::string path = OfficialCopyPath();
    if (!path.empty()) {
      handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    }
  }
  return handle;
}

// 从改名副本里取一个符号（官方那份的**裸函数指针**）。
template <typename Fn>
Fn OfficialSymbol(const char* symbol) {
  void* handle = OpenOfficialCopy();
  if (handle == nullptr) {
    return nullptr;
  }
  dlerror();
  void* address = dlsym(handle, symbol);
  if (address == nullptr) {
    return nullptr;
  }
  return reinterpret_cast<Fn>(address);
}

// ── 我们那侧：本项目的产物 ─────────────────────────────────────────────────

// 测试可执行文件所在目录（产物与它同目录 —— CMake 的默认输出目录）。
inline std::string ExecutableDir() {
  char buffer[4096];
  const ssize_t n = ::readlink("/proc/self/exe", buffer, sizeof(buffer) - 1);
  if (n <= 0) {
    return std::string();
  }
  buffer[n] = '\0';
  const std::string path(buffer);
  const size_t slash = path.find_last_of('/');
  if (slash == std::string::npos) {
    return std::string();
  }
  return path.substr(0, slash);
}

// 产物的绝对路径（空串 = 没找到）。
inline std::string ProductPath() {
  const std::string dir = ExecutableDir();
  if (dir.empty()) {
    return std::string();
  }
  const std::string path = dir + "/" + kProductFileName;
  if (!opencuda::common::FileExists(path)) {
    return std::string();
  }
  return path;
}

// 载入产物（进程内只载一次）。
inline void* OpenProduct() {
  static void* handle = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    const std::string path = ProductPath();
    if (!path.empty()) {
      handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    }
  }
  return handle;
}

// 从产物里取一个符号（我们那份的**裸函数指针**）。
template <typename Fn>
Fn ProductSymbol(const char* symbol) {
  void* handle = OpenProduct();
  if (handle == nullptr) {
    return nullptr;
  }
  dlerror();
  void* address = dlsym(handle, symbol);
  if (address == nullptr) {
    return nullptr;
  }
  return reinterpret_cast<Fn>(address);
}

// 归属反查（dladdr）—— 证明取到的是哪一份。
inline std::string OwnerPathOf(const void* address) {
  Dl_info info;
  std::memset(&info, 0, sizeof(info));
  if (dladdr(address, &info) == 0 || info.dli_fname == nullptr) {
    return std::string();
  }
  return std::string(info.dli_fname);
}

}  // namespace cudart_test
}  // namespace opencuda

#endif  // OPENCUDA_TESTS_UNIT_CUDART_CUDART_TEST_SUPPORT_H_
