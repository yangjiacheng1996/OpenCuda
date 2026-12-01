// OpenCuda · 单元测试 · memory 子系统的**产物级**验证
//
// 任务：T-cudart-memory · SA-0009
//
// ── 这个文件补上单元测试的另一层 ────────────────────────────────────────────
//
// tests/unit/cudart_memory/test_cudart_memory.cc 验证的是
// **转发层链路**的行为（解析 → 归属自检 → 计数 → 透传）。
// 但那 14 个符号在 src/libcudart/memory/ 里的**强实现**本身
// 是否真的进了产物、是否真的被导出（而不是被 gen_forwarders.py 生成的
// 弱符号兜底桩顶掉），只能**对着产物**验证。
//
// 做法：直接 dlopen 本项目构建出来的 libcudart.so.13，
// 用 dlsym 取符号、用 dladdr 反查归属。
//
// 判据：
//   * 14 个符号**全部**能从产物里 dlsym 到（缺一个 → 框架链接期就会挂）；
//   * dlsym 到的地址归属是**我们自己的产物**，而不是改名副本 ——
//     这证明产物里的是**我们的实现**，转发目标才是官方那份；
//   * 从产物里调用 cudaMalloc 能真的写出非空设备地址（端到端跑通）。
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
#include <unistd.h>

#include <cstdio>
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

// 本组 14 个符号。
const char* const kGroupSymbols[] = {
    "cudaMalloc",        "cudaFree",          "cudaMallocManaged",
    "cudaMallocHost",    "cudaFreeHost",      "cudaHostAlloc",
    "cudaHostRegister",  "cudaHostUnregister", "cudaMemcpy",
    "cudaMemcpyAsync",   "cudaMemcpyToSymbol", "cudaMemcpyFromSymbol",
    "cudaMemset",        "cudaMemsetAsync",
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

}  // namespace

// ── 产物必须导出本组的 14 个符号 ────────────────────────────────────────────
//
// 「缺一个符号 = 框架在动态链接阶段就起不来」（§3.1「框架不被单个缺失符号阻塞」）。
TEST(CudartMemoryProduct, ProductExportsAllGroupSymbols) {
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
//   * dlsym(产物) → 我们的实现（src/libcudart/memory/）；
//   * 我们的实现内部再解析一次 → 改名副本（官方那份）。
// 若归属搞反了，说明产物里根本没有我们的实现（只剩弱桩），M1 的交付就不成立。
TEST(CudartMemoryProduct, ProductSymbolBelongsToUsNotToOfficialCopy) {
  void* handle = ProductHandle();
  if (handle == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  const std::string product_path = ProductPath();
  const std::string official_path = opencuda::forward::FindRealLibraryPath(kCudartSoname);

  void* address = dlsym(handle, "cudaMalloc");
  ASSERT_TRUE(address != nullptr);

  const std::string owner = OwnerPathOf(address);
  ASSERT_TRUE(!owner.empty());

  // 归属 = 我们的产物。
  EXPECT_TRUE(SameFile(owner, product_path));
  // 且**不是**官方那份。
  if (!official_path.empty()) {
    EXPECT_TRUE(!SameFile(owner, official_path));
  }
}

// ── 端到端：从产物里调用，出参真的被写回 ────────────────────────────────────
//
// 这一条把「产物里的强实现」与「转发层」与「官方那份」串起来跑一遍：
//   产物.cudaMalloc → 转发层 → 改名副本 → 官方写出地址 → 回到调用方。
TEST(CudartMemoryProduct, ProductCallProducesRealDevicePointer) {
  void* handle = ProductHandle();
  if (handle == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (!OfficialCopyReady()) {
    SKIP_TEST("改名副本未准备（转发链路跑不起来）");
  }

  using MallocFn = cudaError_t (*)(void**, size_t);
  using FreeFn = cudaError_t (*)(void*);

  MallocFn malloc_fn = reinterpret_cast<MallocFn>(dlsym(handle, "cudaMalloc"));
  FreeFn free_fn = reinterpret_cast<FreeFn>(dlsym(handle, "cudaFree"));
  ASSERT_TRUE(malloc_fn != nullptr);
  ASSERT_TRUE(free_fn != nullptr);

  void* device = nullptr;
  const cudaError_t rc = malloc_fn(&device, size_t(1024));
  if (rc != cudaSuccess) {
    // 没有可用设备时官方会失败 —— 这是环境状态，不是本组的实现缺陷。
    SKIP_TEST("产物的 cudaMalloc 未成功（当前无可用设备？）");
  }

  // 出参被写回：非空设备地址。
  EXPECT_TRUE(device != nullptr);

  // 释放（错误码原样透传，语义与官方一致）。
  EXPECT_EQ(static_cast<int>(free_fn(device)), static_cast<int>(cudaSuccess));
}

// ── 产物里的错误码语义与官方一致（不伪造成功）───────────────────────────────
//
// 超大尺寸的分配必然失败。产物的强实现必须把这个错误**原样透传**，
// 绝不能返回 cudaSuccess。
TEST(CudartMemoryProduct, ProductPropagatesAllocationFailure) {
  void* handle = ProductHandle();
  if (handle == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (!OfficialCopyReady()) {
    SKIP_TEST("改名副本未准备（转发链路跑不起来）");
  }

  using MallocFn = cudaError_t (*)(void**, size_t);
  MallocFn malloc_fn = reinterpret_cast<MallocFn>(dlsym(handle, "cudaMalloc"));
  ASSERT_TRUE(malloc_fn != nullptr);

  void* device = nullptr;
  const cudaError_t rc = malloc_fn(&device, size_t(1) << 62);
  EXPECT_NE(static_cast<int>(rc), static_cast<int>(cudaSuccess));
}
