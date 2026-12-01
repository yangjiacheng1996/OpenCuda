// OpenCuda · 单元测试 · module 子系统的**产物级**验证
//
// ── 这个文件补上单元测试的另一层 ────────────────────────────────────────────
//
// tests/unit/cudart_module/test_cudart_module.cc 验证的是
// **转发层链路**的行为（解析 → 归属自检 → 计数 → 透传）。
// 但那 6 个符号在 src/libcudart/module/ 里的**强实现**本身
// 是否真的进了产物、是否真的被导出（而不是被 gen_forwarders.py 生成的
// 弱符号兜底桩顶掉），只能**对着产物**验证。
//
// 做法：直接 dlopen 本项目构建出来的 libcudart.so.13，
// 用 dlsym 取符号、用 dladdr 反查归属。
//
// 判据：
//   * 6 个符号**全部**能从产物里 dlsym 到（缺一个 → 框架链接期就会挂）；
//   * dlsym 到的地址归属是**我们自己的产物**，而不是改名副本 ——
//     这证明产物里的是**我们的实现**，转发目标才是官方那份；
//   * 从产物里调用这 6 个符号，出参与返回值与**官方那份直接调用**完全一致
//     —— 这证明交付出去的那份代码真的在转发。
//
// 前置条件：产物与本测试可执行文件在同一个目录（CMake 的输出目录）。
// 找不到就跳过（不是失败）—— 部署状态问题，不是代码缺陷（§1.9）。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义。块注释里独占一行的签名会被误判成已实现。
// 本文件**只用 // 行注释**。

#include <dlfcn.h>
#include <link.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include <cuda_runtime_api.h>

#include "common/common_path.h"
#include "forward/forward_manifest.h"
#include "opencuda/opencuda_forward.h"
#include "test_framework.h"

namespace {

constexpr char kCudartSoname[] = "libcudart.so.13";
constexpr char kProductFileName[] = "libcudart.so.13";

// 本组 6 个符号。
const char* const kGroupSymbols[] = {
    "cudaFuncSetCacheConfig", "cudaFuncSetSharedMemConfig", "cudaFuncGetName",
    "cudaFuncGetParamInfo",    "cudaGetFuncBySymbol",         "cudaLibraryGetUnifiedFunction",
};

// 出参哨兵：用来判断「官方到底写没写这个出参」。
constexpr uintptr_t kOutSentinel = 0xABCDABCDABCDABCDULL;

// 本测试可执行文件所在目录。
std::string ExecutableDir() {
  char buffer[4096];
  const ssize_t n = ::readlink("/proc/self/exe", buffer, sizeof(buffer) - 1);
  if (n <= 0) {
    return std::string();
  }
  buffer[n] = '\0';
  std::string path(buffer);
  const size_t slash = path.find_last_of('/');
  if (slash == std::string::npos) {
    return std::string();
  }
  return path.substr(0, slash);
}

// 产物（我们自己的 libcudart.so.13）的绝对路径。
std::string ProductPath() {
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
void* ProductHandle() {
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

// 从产物里取一个符号（**我们的实现**）。
template <typename Fn>
Fn ProductSymbol(void* handle, const char* name) {
  if (handle == nullptr) {
    return nullptr;
  }
  dlerror();
  void* address = dlsym(handle, name);
  if (address == nullptr) {
    return nullptr;
  }
  return reinterpret_cast<Fn>(address);
}

std::string OwnerPathOf(const void* address) {
  Dl_info info;
  std::memset(&info, 0, sizeof(info));
  if (dladdr(address, &info) == 0 || info.dli_fname == nullptr) {
    return std::string();
  }
  return std::string(info.dli_fname);
}

bool SameFile(const std::string& a, const std::string& b) {
  struct stat st_a;
  struct stat st_b;
  if (::stat(a.c_str(), &st_a) != 0 || ::stat(b.c_str(), &st_b) != 0) {
    return false;
  }
  return st_a.st_dev == st_b.st_dev && st_a.st_ino == st_b.st_ino;
}

// 官方改名副本（官方那份）的绝对路径（不在则空串）。
std::string OfficialCopyPath() {
  const std::string path = opencuda::forward::FindRealLibraryPath(kCudartSoname);
  if (path.empty() || !opencuda::common::FileExists(path)) {
    return std::string();
  }
  return path;
}

// 改名副本是否就绪 —— 转发链路要能跑通才需要它。
bool OfficialCopyReady() {
  return !OfficialCopyPath().empty();
}

// 官方改名副本的 dlopen 句柄（进程内只开一次）。
void* OfficialHandle() {
  static void* handle = nullptr;
  if (handle == nullptr) {
    const std::string path = OfficialCopyPath();
    if (path.empty()) {
      return nullptr;
    }
    handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  }
  return handle;
}

// 从官方改名副本里取一个符号（**绕过**我们自己的实现）。
template <typename Fn>
Fn OfficialSymbol(const char* name) {
  void* handle = OfficialHandle();
  if (handle == nullptr) {
    return nullptr;
  }
  dlerror();
  void* address = dlsym(handle, name);
  if (address == nullptr) {
    return nullptr;
  }
  return reinterpret_cast<Fn>(address);
}

}  // namespace

// ── 产物必须导出本组的 6 个符号 ────────────────────────────────────────────
//
// 「缺一个符号 = 框架在动态链接阶段就起不来」（§3.1「框架不被单个缺失符号阻塞」）。
TEST(CudartModuleProduct, ProductExportsAllGroupSymbols) {
  void* handle = ProductHandle();
  if (handle == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13（与测试可执行文件同目录）");
  }

  for (const char* symbol : kGroupSymbols) {
    dlerror();
    void* address = dlsym(handle, symbol);
    EXPECT_TRUE(address != nullptr);
  }
}

// ── 产物里的符号归属是「我们自己」，转发目标才是官方那份 ────────────────────
//
// 这条区分了两件事：
//   * dlsym(产物) → 我们的实现（src/libcudart/module/）；
//   * 我们的实现内部再解析一次 → 改名副本（官方那份）。
// 若归属搞反了，说明产物里根本没有我们的实现（只剩弱桩），M1 的交付就不成立。
//
// ⚠️ 这一条同时是「产物级归属自检」：归属路径必须指向**产物**，
//    而不是 `libcuRT.so.13` 那个改名副本（§5.3 的 soname 冲突陷阱）。
TEST(CudartModuleProduct, ProductSymbolBelongsToUsNotToOfficialCopy) {
  void* handle = ProductHandle();
  if (handle == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  const std::string product_path = ProductPath();
  const std::string official_path = OfficialCopyPath();

  for (const char* symbol : kGroupSymbols) {
    dlerror();
    void* address = dlsym(handle, symbol);
    ASSERT_TRUE(address != nullptr);

    const std::string owner = OwnerPathOf(address);
    ASSERT_TRUE(!owner.empty());

    // 归属 = 我们的产物。
    EXPECT_TRUE(SameFile(owner, product_path));
    // 且**不是**官方那份。
    if (!official_path.empty()) {
      EXPECT_TRUE(!SameFile(owner, official_path));
    }
    // 归属也不能是本测试二进制自己。
    EXPECT_TRUE(owner != OwnerPathOf(reinterpret_cast<const void*>(&OwnerPathOf)));
  }
}

// ── 产物里的转发行为与官方那份**完全一致** ───────────────────────────────────
//
// 这一条把「产物里的强实现」与「转发层」与「官方那份」串起来跑一遍：
//   产物.cudaFuncGetName → 转发层 → 改名副本 → 官方 → 回到调用方。
//
// 判据：**返回值逐个相等**；出参型符号还要**出参逐字节相等**
// （官方在错误路径上不写出参 → 我们也绝不能多写）。
// 不写死任何官方错误码的数值（§7.2）。
TEST(CudartModuleProduct, ProductForwardsToOfficialWithIdenticalResults) {
  void* handle = ProductHandle();
  if (handle == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (!OfficialCopyReady()) {
    SKIP_TEST("改名副本未准备（转发链路跑不起来）");
  }

  // ── cudaFuncSetCacheConfig ─────────────────────────────────────────────
  {
    using Fn = decltype(&::cudaFuncSetCacheConfig);
    Fn product = ProductSymbol<Fn>(handle, "cudaFuncSetCacheConfig");
    Fn official = OfficialSymbol<Fn>("cudaFuncSetCacheConfig");
    ASSERT_TRUE(product != nullptr);
    ASSERT_TRUE(official != nullptr);

    const cudaError_t official_rc = official(nullptr, cudaFuncCachePreferNone);
    const cudaError_t product_rc = product(nullptr, cudaFuncCachePreferNone);
    EXPECT_EQ(static_cast<int>(product_rc), static_cast<int>(official_rc));
    EXPECT_NE(static_cast<int>(product_rc), static_cast<int>(cudaSuccess));
  }

  // ── cudaFuncSetSharedMemConfig（官方 deprecated）────────────────────────
  {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    using Fn = decltype(&::cudaFuncSetSharedMemConfig);
    Fn product = ProductSymbol<Fn>(handle, "cudaFuncSetSharedMemConfig");
    Fn official = OfficialSymbol<Fn>("cudaFuncSetSharedMemConfig");
#pragma GCC diagnostic pop
    ASSERT_TRUE(product != nullptr);
    ASSERT_TRUE(official != nullptr);

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    const cudaError_t official_rc = official(nullptr, cudaSharedMemBankSizeDefault);
    const cudaError_t product_rc = product(nullptr, cudaSharedMemBankSizeDefault);
#pragma GCC diagnostic pop
    EXPECT_EQ(static_cast<int>(product_rc), static_cast<int>(official_rc));
    EXPECT_NE(static_cast<int>(product_rc), static_cast<int>(cudaSuccess));
  }

  // ── cudaFuncGetName（出参型）──────────────────────────────────────────
  {
    using Fn = decltype(&::cudaFuncGetName);
    Fn product = ProductSymbol<Fn>(handle, "cudaFuncGetName");
    Fn official = OfficialSymbol<Fn>("cudaFuncGetName");
    ASSERT_TRUE(product != nullptr);
    ASSERT_TRUE(official != nullptr);

    // 出参为 NULL 的错误路径：官方不写出参，我们也不写。
    const cudaError_t official_rc = official(nullptr, nullptr);
    const cudaError_t product_rc = product(nullptr, nullptr);
    EXPECT_EQ(static_cast<int>(product_rc), static_cast<int>(official_rc));
    EXPECT_NE(static_cast<int>(product_rc), static_cast<int>(cudaSuccess));

    // func 为 NULL 的错误路径：出参必须保持哨兵。
    const char* official_name = reinterpret_cast<const char*>(kOutSentinel);
    const cudaError_t official_bad_rc = official(&official_name, nullptr);
    const char* product_name = reinterpret_cast<const char*>(kOutSentinel);
    const cudaError_t product_bad_rc = product(&product_name, nullptr);

    EXPECT_EQ(static_cast<int>(product_bad_rc), static_cast<int>(official_bad_rc));
    EXPECT_NE(static_cast<int>(product_bad_rc), static_cast<int>(cudaSuccess));
    EXPECT_TRUE(reinterpret_cast<uintptr_t>(official_name) == kOutSentinel);
    EXPECT_TRUE(reinterpret_cast<uintptr_t>(product_name) == kOutSentinel);
  }

  // ── cudaFuncGetParamInfo（出参型 × 2）─────────────────────────────────
  {
    using Fn = decltype(&::cudaFuncGetParamInfo);
    Fn product = ProductSymbol<Fn>(handle, "cudaFuncGetParamInfo");
    Fn official = OfficialSymbol<Fn>("cudaFuncGetParamInfo");
    ASSERT_TRUE(product != nullptr);
    ASSERT_TRUE(official != nullptr);

    size_t official_offset = static_cast<size_t>(kOutSentinel);
    size_t official_size = static_cast<size_t>(kOutSentinel);
    const cudaError_t official_rc = official(nullptr, 0, &official_offset, &official_size);

    size_t product_offset = static_cast<size_t>(kOutSentinel);
    size_t product_size = static_cast<size_t>(kOutSentinel);
    const cudaError_t product_rc = product(nullptr, 0, &product_offset, &product_size);

    EXPECT_EQ(static_cast<int>(product_rc), static_cast<int>(official_rc));
    EXPECT_NE(static_cast<int>(product_rc), static_cast<int>(cudaSuccess));
    EXPECT_TRUE(official_offset == static_cast<size_t>(kOutSentinel));
    EXPECT_TRUE(official_size == static_cast<size_t>(kOutSentinel));
    EXPECT_TRUE(product_offset == static_cast<size_t>(kOutSentinel));
    EXPECT_TRUE(product_size == static_cast<size_t>(kOutSentinel));
  }

  // ── cudaGetFuncBySymbol（出参型）──────────────────────────────────────
  {
    using Fn = decltype(&::cudaGetFuncBySymbol);
    Fn product = ProductSymbol<Fn>(handle, "cudaGetFuncBySymbol");
    Fn official = OfficialSymbol<Fn>("cudaGetFuncBySymbol");
    ASSERT_TRUE(product != nullptr);
    ASSERT_TRUE(official != nullptr);

    const cudaError_t official_rc = official(nullptr, nullptr);
    const cudaError_t product_rc = product(nullptr, nullptr);
    EXPECT_EQ(static_cast<int>(product_rc), static_cast<int>(official_rc));
    EXPECT_NE(static_cast<int>(product_rc), static_cast<int>(cudaSuccess));

    cudaFunction_t official_fn = reinterpret_cast<cudaFunction_t>(kOutSentinel);
    const cudaError_t official_bad_rc = official(&official_fn, nullptr);
    cudaFunction_t product_fn = reinterpret_cast<cudaFunction_t>(kOutSentinel);
    const cudaError_t product_bad_rc = product(&product_fn, nullptr);

    EXPECT_EQ(static_cast<int>(product_bad_rc), static_cast<int>(official_bad_rc));
    EXPECT_NE(static_cast<int>(product_bad_rc), static_cast<int>(cudaSuccess));
    EXPECT_TRUE(reinterpret_cast<uintptr_t>(official_fn) == kOutSentinel);
    EXPECT_TRUE(reinterpret_cast<uintptr_t>(product_fn) == kOutSentinel);
  }

  // ── cudaLibraryGetUnifiedFunction（出参型）────────────────────────────
  {
    using Fn = decltype(&::cudaLibraryGetUnifiedFunction);
    Fn product = ProductSymbol<Fn>(handle, "cudaLibraryGetUnifiedFunction");
    Fn official = OfficialSymbol<Fn>("cudaLibraryGetUnifiedFunction");
    ASSERT_TRUE(product != nullptr);
    ASSERT_TRUE(official != nullptr);

    const cudaError_t official_rc = official(nullptr, nullptr, nullptr);
    const cudaError_t product_rc = product(nullptr, nullptr, nullptr);
    EXPECT_EQ(static_cast<int>(product_rc), static_cast<int>(official_rc));
    EXPECT_NE(static_cast<int>(product_rc), static_cast<int>(cudaSuccess));

    void* official_fptr = reinterpret_cast<void*>(kOutSentinel);
    const cudaError_t official_bad_rc = official(&official_fptr, nullptr, "opencuda_module_probe");
    void* product_fptr = reinterpret_cast<void*>(kOutSentinel);
    const cudaError_t product_bad_rc = product(&product_fptr, nullptr, "opencuda_module_probe");

    EXPECT_EQ(static_cast<int>(product_bad_rc), static_cast<int>(official_bad_rc));
    EXPECT_NE(static_cast<int>(product_bad_rc), static_cast<int>(cudaSuccess));
    EXPECT_TRUE(reinterpret_cast<uintptr_t>(official_fptr) == kOutSentinel);
    EXPECT_TRUE(reinterpret_cast<uintptr_t>(product_fptr) == kOutSentinel);
  }
}

// ── 产物里的符号解析失败时**不伪造成功** ─────────────────────────────────────
//
// 判据：产物里的转发目标（官方改名副本）不可用时，产物里的入口必须给
// **官方的错误码** 500（cudaErrorSymbolNotFound），绝不返回 cudaSuccess
// （§5.3「不要伪造成功」）。
//
// 这个用例在**两种上下文**里都成立：
//
//   * 父进程（官方改名副本就绪）→ 产物转发到官方，官方返回它自己的错误码；
//   * 子进程（改名副本**不可用**，见下一个用例）→ 产物里的转发层解析失败，
//     必须给**官方的错误码** 500，绝不是 cudaSuccess。
//
// ⚠️ 「改名副本不可用」这个上下文**必须**在子进程里构造：转发层的官方库
//    句柄是**进程级单例**（GetLibrary），一旦在本进程里加载成功，
//    就没法再让它「找不到」。
//    做法：fork + exec **本测试二进制自己**，把改名区指到一个**不存在**的目录。
TEST(CudartModuleProduct, ProductForwardYieldsErrorCodeWhenLibraryMissing) {
  void* handle = ProductHandle();
  if (handle == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  using Fn = decltype(&::cudaFuncGetName);
  Fn product = ProductSymbol<Fn>(handle, "cudaFuncGetName");
  ASSERT_TRUE(product != nullptr);

  // 改名副本是否就绪（子进程里不可用）。
  const bool have_library = !OfficialCopyPath().empty();

  const cudaError_t rc = product(nullptr, nullptr);
  EXPECT_NE(static_cast<int>(rc), static_cast<int>(cudaSuccess));

  if (!have_library) {
    // 转发目标不可用 → 转发层解析失败 → 给官方错误码 500（cudaErrorSymbolNotFound）。
    EXPECT_EQ(static_cast<int>(rc), 500);
  }
}

// ── 上一个用例的「改名副本不可用」上下文：起一个子进程来构造它 ──────────────
//
// 父进程断言子进程**退出码为 0**（即子进程里的断言全部成立）。
//
// ⚠️ 子进程用的是**另一个**用例名，不会递归。
TEST(CudartModuleProduct, ProductMissingRealLibraryIsReportedAsErrorNotSuccess) {
  fflush(stdout);
  fflush(stderr);

  const pid_t pid = fork();
  if (pid == 0) {
    // 子进程：把改名区指到不存在的目录，并只跑目标用例。
    setenv("OPENCUDA_REAL_LIB_DIR", "/nonexistent-opencuda-module-product-test", 1);
    setenv("OPENCUDA_REAL_LIB_MANIFEST",
           "/nonexistent-opencuda-module-product-test/real_libs.manifest", 1);
    setenv("OPENCUDA_TEST_FILTER",
           "CudartModuleProduct.ProductForwardYieldsErrorCodeWhenLibraryMissing", 1);
    execl("/proc/self/exe", "opencuda_unit_tests", static_cast<char*>(nullptr));
    _exit(127);  // exec 失败
  }

  ASSERT_TRUE(pid > 0);

  int status = 0;
  ASSERT_EQ(waitpid(pid, &status, 0), pid);

  EXPECT_TRUE(WIFEXITED(status));
  if (!WIFEXITED(status)) {
    // 子进程被信号打死（段错误等）→ 产物在「转发目标不可用」时崩了。
    // 上面那条 EXPECT_TRUE 已经记了失败，这里直接收尾。
    return;
  }
  EXPECT_EQ(WEXITSTATUS(status), 0);
}
