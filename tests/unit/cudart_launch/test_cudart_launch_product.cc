// OpenCuda · 单元测试 · launch 子系统的**产物级**验证
//
// ── 这个文件补上单元测试的另一层 ────────────────────────────────────────────
//
// tests/unit/cudart_launch/test_cudart_launch.cc 验证的是
// **转发层链路**的行为（解析 → 归属自检 → 计数 → 透传）。
// 但那 7 个符号在 src/libcudart/launch/ 里的**强实现**本身
// 是否真的进了产物、是否真的被导出（而不是被 gen_forwarders.py 生成的
// 弱符号兜底桩顶掉），只能**对着产物**验证。
//
// 做法：直接 dlopen 本项目构建出来的 libcudart.so.13，
// 用 dlsym 取符号、用 dladdr 反查归属。
//
// 判据：
//   * 7 个符号**全部**能从产物里 dlsym 到（缺一个 → 框架链接期就会挂）；
//   * dlsym 到的地址归属是**我们自己的产物**，而不是改名副本 ——
//     这证明产物里的是**我们的实现**，转发目标才是官方那份；
//   * 从产物里调用这 7 个符号，行为与**官方那份直接调用**完全一致
//     （返回值与出参逐项比对）—— 这证明交付出去的那份代码真的在转发。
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
#include "opencuda/cuda_runtime_internal.h"
#include "opencuda/opencuda_forward.h"
#include "test_framework.h"

namespace {

constexpr char kCudartSoname[] = "libcudart.so.13";
constexpr char kProductFileName[] = "libcudart.so.13";

// 本组 7 个符号。
const char* const kGroupSymbols[] = {
    "__cudaLaunchKernel", "__cudaLaunchKernel_ptsz", "cudaLaunchKernel",
    "cudaLaunchKernelExC", "cudaFuncSetAttribute",    "cudaFuncGetAttributes",
    "cudaOccupancyMaxActiveBlocksPerMultiprocessor",
};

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

// 改名副本（官方那份）是否就绪 —— 转发链路要能跑通才需要它。
bool OfficialCopyReady() {
  const std::string path = opencuda::forward::FindRealLibraryPath(kCudartSoname);
  return !path.empty() && opencuda::common::FileExists(path);
}

// 官方改名副本的绝对路径（不在则空串）。
std::string OfficialCopyPath() {
  const std::string path = opencuda::forward::FindRealLibraryPath(kCudartSoname);
  if (path.empty() || !opencuda::common::FileExists(path)) {
    return std::string();
  }
  return path;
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

// 一个「非空但非法」的 launch config —— cudaLaunchKernelExC 需要一个**有效**
// 的 config 指针（官方会解引用它；传 nullptr 直接段错误，实测）。
cudaLaunchConfig_t MakeLaunchConfig() {
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(1, 1, 1);
  config.blockDim = dim3(1, 1, 1);
  config.dynamicSmemBytes = 0;
  config.stream = 0;
  config.attrs = nullptr;
  config.numAttrs = 0;
  return config;
}

}  // namespace

// ── 产物必须导出本组的 7 个符号 ────────────────────────────────────────────
//
// 「缺一个符号 = 框架在动态链接阶段就起不来」（§3.1「框架不被单个缺失符号阻塞」）。
TEST(CudartLaunchProduct, ProductExportsAllGroupSymbols) {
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
//   * dlsym(产物) → 我们的实现（src/libcudart/launch/）；
//   * 我们的实现内部再解析一次 → 改名副本（官方那份）。
// 若归属搞反了，说明产物里根本没有我们的实现（只剩弱桩），M1 的交付就不成立。
//
// ⚠️ 这一条同时是「产物级归属自检」：归属路径必须指向**产物**，
//    而不是 `libcuRT.so.13` 那个改名副本（§5.3 的 soname 冲突陷阱）。
TEST(CudartLaunchProduct, ProductSymbolBelongsToUsNotToOfficialCopy) {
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
//   产物.cudaFuncSetAttribute → 转发层 → 改名副本 → 官方 → 回到调用方。
//
// 判据：**返回值逐个相等**；出参型符号还要**出参逐字节相等**。
// 不写死任何官方错误码的数值（§7.2）。
TEST(CudartLaunchProduct, ProductForwardsToOfficialWithIdenticalResults) {
  void* handle = ProductHandle();
  if (handle == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (!OfficialCopyReady()) {
    SKIP_TEST("改名副本未准备（转发链路跑不起来）");
  }

  // ── cudaFuncSetAttribute ────────────────────────────────────────────────
  {
    using Fn = decltype(&::cudaFuncSetAttribute);
    Fn product = ProductSymbol<Fn>(handle, "cudaFuncSetAttribute");
    Fn official = OfficialSymbol<Fn>("cudaFuncSetAttribute");
    ASSERT_TRUE(product != nullptr);
    ASSERT_TRUE(official != nullptr);

    const cudaError_t official_valid =
        official(nullptr, cudaFuncAttributeMaxDynamicSharedMemorySize, 1024);
    const cudaError_t product_valid =
        product(nullptr, cudaFuncAttributeMaxDynamicSharedMemorySize, 1024);
    EXPECT_EQ(static_cast<int>(product_valid), static_cast<int>(official_valid));
    EXPECT_NE(static_cast<int>(product_valid), static_cast<int>(cudaSuccess));

    const cudaError_t official_bogus = official(nullptr, static_cast<cudaFuncAttribute>(99), 1024);
    const cudaError_t product_bogus = product(nullptr, static_cast<cudaFuncAttribute>(99), 1024);
    EXPECT_EQ(static_cast<int>(product_bogus), static_cast<int>(official_bogus));
  }

  // ── cudaFuncGetAttributes（出参型：输出结构体逐字节比对）─────────────────
  {
    using Fn = decltype(&::cudaFuncGetAttributes);
    Fn product = ProductSymbol<Fn>(handle, "cudaFuncGetAttributes");
    Fn official = OfficialSymbol<Fn>("cudaFuncGetAttributes");
    ASSERT_TRUE(product != nullptr);
    ASSERT_TRUE(official != nullptr);

    cudaFuncAttributes official_attrs;
    std::memset(&official_attrs, 0x5A, sizeof(official_attrs));
    cudaFuncAttributes product_attrs;
    std::memset(&product_attrs, 0x5A, sizeof(product_attrs));

    const cudaError_t official_rc = official(&official_attrs, nullptr);
    const cudaError_t product_rc = product(&product_attrs, nullptr);
    EXPECT_EQ(static_cast<int>(product_rc), static_cast<int>(official_rc));
    EXPECT_EQ(std::memcmp(&official_attrs, &product_attrs, sizeof(cudaFuncAttributes)), 0);
  }

  // ── cudaOccupancyMaxActiveBlocksPerMultiprocessor（出参型：整型出参）──────
  {
    using Fn = decltype(&::cudaOccupancyMaxActiveBlocksPerMultiprocessor);
    Fn product = ProductSymbol<Fn>(handle, "cudaOccupancyMaxActiveBlocksPerMultiprocessor");
    Fn official = OfficialSymbol<Fn>("cudaOccupancyMaxActiveBlocksPerMultiprocessor");
    ASSERT_TRUE(product != nullptr);
    ASSERT_TRUE(official != nullptr);

    int official_blocks = -1;
    int product_blocks = -1;
    const cudaError_t official_rc = official(&official_blocks, nullptr, 128, 0);
    const cudaError_t product_rc = product(&product_blocks, nullptr, 128, 0);
    EXPECT_EQ(static_cast<int>(product_rc), static_cast<int>(official_rc));
    EXPECT_EQ(product_blocks, official_blocks);
  }

  // ── 四个发射入口 ────────────────────────────────────────────────────────
  {
    using InternalFn = decltype(&::__cudaLaunchKernel);
    using InternalPtszFn = decltype(&::__cudaLaunchKernel_ptsz);
    using PublicFn = decltype(&::cudaLaunchKernel);
    using PublicExFn = decltype(&::cudaLaunchKernelExC);

    InternalFn product_internal = ProductSymbol<InternalFn>(handle, "__cudaLaunchKernel");
    InternalPtszFn product_internal_ptsz =
        ProductSymbol<InternalPtszFn>(handle, "__cudaLaunchKernel_ptsz");
    PublicFn product_public = ProductSymbol<PublicFn>(handle, "cudaLaunchKernel");
    PublicExFn product_public_ex = ProductSymbol<PublicExFn>(handle, "cudaLaunchKernelExC");

    InternalFn official_internal = OfficialSymbol<InternalFn>("__cudaLaunchKernel");
    InternalPtszFn official_internal_ptsz =
        OfficialSymbol<InternalPtszFn>("__cudaLaunchKernel_ptsz");
    PublicFn official_public = OfficialSymbol<PublicFn>("cudaLaunchKernel");
    PublicExFn official_public_ex = OfficialSymbol<PublicExFn>("cudaLaunchKernelExC");

    ASSERT_TRUE(product_internal != nullptr);
    ASSERT_TRUE(product_internal_ptsz != nullptr);
    ASSERT_TRUE(product_public != nullptr);
    ASSERT_TRUE(product_public_ex != nullptr);
    ASSERT_TRUE(official_internal != nullptr);
    ASSERT_TRUE(official_internal_ptsz != nullptr);
    ASSERT_TRUE(official_public != nullptr);
    ASSERT_TRUE(official_public_ex != nullptr);

    const cudaError_t official_internal_rc =
        official_internal(nullptr, dim3(1, 1, 1), dim3(1, 1, 1), nullptr, 0, 0);
    const cudaError_t product_internal_rc =
        product_internal(nullptr, dim3(1, 1, 1), dim3(1, 1, 1), nullptr, 0, 0);
    EXPECT_EQ(static_cast<int>(product_internal_rc), static_cast<int>(official_internal_rc));
    EXPECT_NE(static_cast<int>(product_internal_rc), static_cast<int>(cudaSuccess));

    const cudaError_t official_ptsz_rc =
        official_internal_ptsz(nullptr, dim3(1, 1, 1), dim3(1, 1, 1), nullptr, 0, 0);
    const cudaError_t product_ptsz_rc =
        product_internal_ptsz(nullptr, dim3(1, 1, 1), dim3(1, 1, 1), nullptr, 0, 0);
    EXPECT_EQ(static_cast<int>(product_ptsz_rc), static_cast<int>(official_ptsz_rc));
    EXPECT_NE(static_cast<int>(product_ptsz_rc), static_cast<int>(cudaSuccess));

    const cudaError_t official_public_rc =
        official_public(nullptr, dim3(1, 1, 1), dim3(1, 1, 1), nullptr, 0, 0);
    const cudaError_t product_public_rc =
        product_public(nullptr, dim3(1, 1, 1), dim3(1, 1, 1), nullptr, 0, 0);
    EXPECT_EQ(static_cast<int>(product_public_rc), static_cast<int>(official_public_rc));
    EXPECT_NE(static_cast<int>(product_public_rc), static_cast<int>(cudaSuccess));

    cudaLaunchConfig_t official_config = MakeLaunchConfig();
    cudaLaunchConfig_t product_config = MakeLaunchConfig();
    const cudaError_t official_ex_rc = official_public_ex(&official_config, nullptr, nullptr);
    const cudaError_t product_ex_rc = product_public_ex(&product_config, nullptr, nullptr);
    EXPECT_EQ(static_cast<int>(product_ex_rc), static_cast<int>(official_ex_rc));
    EXPECT_NE(static_cast<int>(product_ex_rc), static_cast<int>(cudaSuccess));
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
TEST(CudartLaunchProduct, ProductForwardYieldsErrorCodeWhenLibraryMissing) {
  void* handle = ProductHandle();
  if (handle == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  using Fn = decltype(&::cudaFuncSetAttribute);
  Fn product = ProductSymbol<Fn>(handle, "cudaFuncSetAttribute");
  ASSERT_TRUE(product != nullptr);

  // 改名副本是否就绪（子进程里不可用）。
  const bool have_library = !OfficialCopyPath().empty();

  const cudaError_t rc =
      product(nullptr, cudaFuncAttributeMaxDynamicSharedMemorySize, 1024);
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
TEST(CudartLaunchProduct, ProductMissingRealLibraryIsReportedAsErrorNotSuccess) {
  fflush(stdout);
  fflush(stderr);

  const pid_t pid = fork();
  if (pid == 0) {
    // 子进程：把改名区指到不存在的目录，并只跑目标用例。
    setenv("OPENCUDA_REAL_LIB_DIR", "/nonexistent-opencuda-launch-product-test", 1);
    setenv("OPENCUDA_REAL_LIB_MANIFEST",
           "/nonexistent-opencuda-launch-product-test/real_libs.manifest", 1);
    setenv("OPENCUDA_TEST_FILTER",
           "CudartLaunchProduct.ProductForwardYieldsErrorCodeWhenLibraryMissing", 1);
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
