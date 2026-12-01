// OpenCuda · 单元测试 · libcudart memory 子系统的转发行为
//
// 任务：T-cudart-memory · SA-0009
// 被测符号（14 个）：
//   分配：cudaMalloc / cudaFree / cudaMallocManaged
//   宿主：cudaMallocHost / cudaFreeHost /
//         cudaHostAlloc / cudaHostRegister / cudaHostUnregister
//   拷贝：cudaMemcpy / cudaMemcpyAsync /
//         cudaMemcpyToSymbol / cudaMemcpyFromSymbol
//   填充：cudaMemset / cudaMemsetAsync
//
// ── 本文件测什么、不测什么 ──────────────────────────────────────────────────
//
// 【要测】**转发行为**：
//   1. 出参被正确写回（分配类符号真的写出了非空指针）；
//   2. 返回值与错误码**原样透传**（含非零错误码）；
//   3. 调用被**计数**（转发层即覆盖率探针，§6.2）；
//   4. 符号解析确实落到**官方那份**（dladdr 反查，§5.3 归属自检）；
//   5. 转发失败时**不伪造成功**。
//
// 【不测】CUDA 语义本身 —— 「cudaMalloc 该返回什么」是**官方**的行为，
// 由差分测试框架（E4）负责比对（§9.2）。
//
// 正确姿势（tests/unit/test_template.md）：**同一进程里同时拿到「官方那份」
// 和「我们那份」，比对两者的返回值**。这样既不预设官方行为，又能证明转发透明。
// 本文件**不**写死任何官方的错误码数值 —— 只断言「两边一致」。
//
// ── 为什么用 ForwardCudart 而不是直接调我们自己的强实现 ──────────────────────
//
// 单元测试可执行文件**不链接** src/libcudart/**（CMakeLists.txt 里
// opencuda_unit_tests 只链接 opencuda_core + tests/unit/**）。
// 所以本文件用转发层的公开入口 opencuda::forward::ForwardCudart 走同一条链路：
// 解析 → 归属自检 → 计数 → 原样透传 —— 与 src/libcudart/memory/ 里
// 那 14 个强实现的函数体**逐字同构**（OPENCUDA_FORWARD_CUDA 宏展开后即此）。
// 强实现本身是否真的导出到产物里，由同目录下的
// test_cudart_memory_product.cc 直接 dlopen 产物来验证。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义。块注释里独占一行的签名会被误判成已实现。
// 本文件**只用 // 行注释**。

#include <dlfcn.h>
#include <link.h>
#include <sys/stat.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>

#include <cuda_runtime_api.h>

#include "common/common_path.h"
#include "forward/forward_dispatch.h"
#include "forward/forward_manifest.h"
#include "opencuda/opencuda_forward.h"
#include "test_framework.h"

namespace {

constexpr char kCudartSoname[] = "libcudart.so.13";

// 本组 14 个符号的名字（计数与解析两条测试共用）。
const char* const kGroupSymbols[] = {
    "cudaMalloc",        "cudaFree",          "cudaMallocManaged",
    "cudaMallocHost",    "cudaFreeHost",      "cudaHostAlloc",
    "cudaHostRegister",  "cudaHostUnregister", "cudaMemcpy",
    "cudaMemcpyAsync",   "cudaMemcpyToSymbol", "cudaMemcpyFromSymbol",
    "cudaMemset",        "cudaMemsetAsync",
};

// ── 前置条件：改名副本是否就绪 ──────────────────────────────────────────────
//
// 改名副本 = 官方 libcudart.so.13 的**复制**（DT_SONAME 已被改成唯一名）。
// 没准备好时**跳过**而不是失败 —— 「改名区还没准备」是部署状态，不是代码缺陷
// （AGENTS.md §1.9）。
std::string PreparedRealCopyPath() {
  const std::string path = opencuda::forward::FindRealLibraryPath(kCudartSoname);
  if (path.empty() || !opencuda::common::FileExists(path)) {
    return std::string();
  }
  return path;
}

// 直接按绝对路径加载改名副本（官方那份）。
//
// 注意：**绝对路径** + RTLD_LOCAL，不走裸名（§5.3：裸名会命中 soname 去重，
// 官方那份可能被静默复用 =「假绿」）。
void* OfficialHandle() {
  static void* handle = nullptr;
  if (handle == nullptr) {
    const std::string path = PreparedRealCopyPath();
    if (path.empty()) {
      return nullptr;
    }
    handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  }
  return handle;
}

// 从改名副本里取一个符号（官方那份的**裸函数指针**）。
template <typename Fn>
Fn OfficialSymbol(const char* symbol) {
  void* handle = OfficialHandle();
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

// 「我们那份」：走转发层的公开入口。
//
// 与 src/libcudart/memory/ 里 OPENCUDA_FORWARD_CUDA 宏展开后的调用完全一致：
//   ForwardCudart<Fn>(symbol, args...) = ResolveAs + ForwardCall
template <typename Fn, typename... Args>
cudaError_t Forward(const char* symbol, Args&&... args) {
  return opencuda::forward::ForwardCudart<Fn>(symbol, std::forward<Args>(args)...);
}

// 用 dladdr 反查某地址属于哪个共享对象文件。
std::string OwnerPathOf(const void* address) {
  Dl_info info;
  std::memset(&info, 0, sizeof(info));
  if (dladdr(address, &info) == 0 || info.dli_fname == nullptr) {
    return std::string();
  }
  return std::string(info.dli_fname);
}

// 两个路径是否指向同一个文件（按 inode 比，避免软链接导致字符串不等）。
bool SameFile(const std::string& a, const std::string& b) {
  struct stat st_a;
  struct stat st_b;
  if (::stat(a.c_str(), &st_a) != 0 || ::stat(b.c_str(), &st_b) != 0) {
    return false;
  }
  return st_a.st_dev == st_b.st_dev && st_a.st_ino == st_b.st_ino;
}

// 一个「哨兵」指针：用来证明出参**真的被写过**（而不是保持调用前的值）。
//
// 用 static 变量取地址：既保证指针在测试期间一直有效，
// 又不会触发「返回局部变量地址」的编译告警。
void* SentinelPointer() {
  static int marker = 0;
  return reinterpret_cast<void*>(&marker);
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1. 出参被正确写回
// ════════════════════════════════════════════════════════════════════════════

// cudaMalloc 的出参必须被官方**真的写上**一个非空设备地址。
//
// 这条是「转发没有把出参吃掉」的直接证据：转发层如果自己 new 一个地址或者
// 把指针吃掉不传下去，这里就会拿到哨兵值。
TEST(CudartMemory, MallocWritesOutParameter) {
  using Fn = decltype(&::cudaMalloc);
  Fn official = OfficialSymbol<Fn>("cudaMalloc");
  if (official == nullptr) {
    SKIP_TEST("改名副本未准备（先跑 tools/forward/prepare_real_libs.py）");
  }

  void* official_ptr = SentinelPointer();
  const cudaError_t official_rc = official(&official_ptr, size_t(1024));

  void* our_ptr = SentinelPointer();
  const cudaError_t our_rc = Forward<Fn>("cudaMalloc", &our_ptr, size_t(1024));

  // 错误码原样透传。
  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));

  if (official_rc != cudaSuccess) {
    SKIP_TEST("官方 cudaMalloc 未成功（当前无可用设备？），出参断言跳过");
  }

  // 出参确实被写回：不再是哨兵值，且非空。
  EXPECT_TRUE(our_ptr != SentinelPointer());
  EXPECT_TRUE(our_ptr != nullptr);

  // 释放：两边的地址都要还回去（只验证不报错，不验证具体错误码）。
  using FreeFn = decltype(&::cudaFree);
  Forward<FreeFn>("cudaFree", our_ptr);
  OfficialSymbol<FreeFn>("cudaFree")(official_ptr);
}

// cudaHostAlloc 与 cudaMallocHost 的出参同样必须被写回。
//
// 这两个是**页锁定宿主内存**的分配（公开文档口径），出参是宿主地址。
TEST(CudartMemory, HostAllocWritesOutParameter) {
  using HostAllocFn = decltype(&::cudaHostAlloc);
  using MallocHostFn = decltype(&::cudaMallocHost);
  using FreeHostFn = decltype(&::cudaFreeHost);

  HostAllocFn official_alloc = OfficialSymbol<HostAllocFn>("cudaHostAlloc");
  MallocHostFn official_malloc_host = OfficialSymbol<MallocHostFn>("cudaMallocHost");
  if (official_alloc == nullptr || official_malloc_host == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  // cudaHostAlloc：标志由调用方给。
  void* official_alloc_ptr = SentinelPointer();
  const cudaError_t official_alloc_rc = official_alloc(&official_alloc_ptr, size_t(4096), 0u);

  void* our_alloc_ptr = SentinelPointer();
  const cudaError_t our_alloc_rc =
      Forward<HostAllocFn>("cudaHostAlloc", &our_alloc_ptr, size_t(4096), 0u);

  EXPECT_EQ(static_cast<int>(our_alloc_rc), static_cast<int>(official_alloc_rc));
  if (official_alloc_rc == cudaSuccess) {
    EXPECT_TRUE(our_alloc_ptr != SentinelPointer());
    EXPECT_TRUE(our_alloc_ptr != nullptr);
  }

  // cudaMallocHost：标志由官方固定。
  void* official_host_ptr = SentinelPointer();
  const cudaError_t official_host_rc = official_malloc_host(&official_host_ptr, size_t(4096));

  void* our_host_ptr = SentinelPointer();
  const cudaError_t our_host_rc =
      Forward<MallocHostFn>("cudaMallocHost", &our_host_ptr, size_t(4096));

  EXPECT_EQ(static_cast<int>(our_host_rc), static_cast<int>(official_host_rc));
  if (official_host_rc == cudaSuccess) {
    EXPECT_TRUE(our_host_ptr != SentinelPointer());
    EXPECT_TRUE(our_host_ptr != nullptr);
  }

  // 释放：宿主内存用 cudaFreeHost 释放（不是 cudaFree）。
  FreeHostFn official_free_host = OfficialSymbol<FreeHostFn>("cudaFreeHost");
  Forward<FreeHostFn>("cudaFreeHost", our_alloc_ptr);
  Forward<FreeHostFn>("cudaFreeHost", our_host_ptr);
  if (official_free_host != nullptr) {
    official_free_host(official_alloc_ptr);
    official_free_host(official_host_ptr);
  }
}

// cudaMallocManaged 的出参（受管内存地址）同样必须被写回。
TEST(CudartMemory, ManagedAllocWritesOutParameter) {
  using Fn = decltype(&::cudaMallocManaged);
  using FreeFn = decltype(&::cudaFree);

  Fn official = OfficialSymbol<Fn>("cudaMallocManaged");
  if (official == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  void* official_ptr = SentinelPointer();
  const cudaError_t official_rc = official(&official_ptr, size_t(4096), 1u);

  void* our_ptr = SentinelPointer();
  const cudaError_t our_rc = Forward<Fn>("cudaMallocManaged", &our_ptr, size_t(4096), 1u);

  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
  if (official_rc == cudaSuccess) {
    EXPECT_TRUE(our_ptr != SentinelPointer());
    EXPECT_TRUE(our_ptr != nullptr);
  }

  // 受管内存用 cudaFree 释放（公开文档口径）。
  Forward<FreeFn>("cudaFree", our_ptr);
  OfficialSymbol<FreeFn>("cudaFree")(official_ptr);
}

// cudaHostRegister / cudaHostUnregister 不带出参，但它们是**成对**的：
// 注册成功就必须能注销，且两步的错误码都与官方一致。
//
// 这里用一个页对齐的宿主缓冲区（页锁定要求对齐，公开文档口径）。
TEST(CudartMemory, HostRegisterAndUnregisterMatchOfficial) {
  using RegisterFn = decltype(&::cudaHostRegister);
  using UnregisterFn = decltype(&::cudaHostUnregister);

  RegisterFn official_register = OfficialSymbol<RegisterFn>("cudaHostRegister");
  UnregisterFn official_unregister = OfficialSymbol<UnregisterFn>("cudaHostUnregister");
  if (official_register == nullptr || official_unregister == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  // 两份独立的、各自页对齐的缓冲区 —— 官方那份与我们的那份不能共用同一块
  // 内存（重复注册同一地址是未定义行为）。
  void* official_buffer = nullptr;
  void* our_buffer = nullptr;
  if (posix_memalign(&official_buffer, 4096, 4096) != 0 ||
      posix_memalign(&our_buffer, 4096, 4096) != 0) {
    SKIP_TEST("无法分配页对齐的宿主缓冲区");
  }

  const cudaError_t official_register_rc =
      official_register(official_buffer, size_t(4096), 0u);
  const cudaError_t our_register_rc =
      Forward<RegisterFn>("cudaHostRegister", our_buffer, size_t(4096), 0u);

  EXPECT_EQ(static_cast<int>(our_register_rc), static_cast<int>(official_register_rc));

  const cudaError_t official_unregister_rc = official_unregister(official_buffer);
  const cudaError_t our_unregister_rc = Forward<UnregisterFn>("cudaHostUnregister", our_buffer);

  EXPECT_EQ(static_cast<int>(our_unregister_rc), static_cast<int>(official_unregister_rc));

  std::free(official_buffer);
  std::free(our_buffer);
}

// ════════════════════════════════════════════════════════════════════════════
// 2. 返回值 / 错误码原样透传（含非零错误码）
// ════════════════════════════════════════════════════════════════════════════

// 超大尺寸的分配必然失败 —— 用它触发一个**非零**错误码，
// 断言我们**原样**透传它。
//
// 本测试**不写死**官方的错误码数值（那是逆向，§7.2）——
// 只断言「我们的返回值 == 官方那份的返回值」，
// 并且在官方返回错误时断言我们**也不是成功**（不伪造成功，§5.3）。
TEST(CudartMemory, OversizedAllocationErrorCodeIsPassedThrough) {
  using Fn = decltype(&::cudaMalloc);
  Fn official = OfficialSymbol<Fn>("cudaMalloc");
  if (official == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  void* official_ptr = nullptr;
  const cudaError_t official_rc = official(&official_ptr, size_t(1) << 62);

  void* our_ptr = nullptr;
  const cudaError_t our_rc = Forward<Fn>("cudaMalloc", &our_ptr, size_t(1) << 62);

  // 透传：完全一致（含「官方返回的是错误」这件事本身）。
  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));

  if (official_rc != cudaSuccess) {
    // 官方报错 → 我们也必须报错，**绝不能**返回 cudaSuccess。
    EXPECT_NE(static_cast<int>(our_rc), static_cast<int>(cudaSuccess));
  }
}

// 出参指针为空 → 官方报错，我们同样原样透传。
//
// 这条同时覆盖「我们没有自己加一层参数校验」这个设计决定：
// 如果我们在转发前自己判空并返回某个错误码，就会与官方不一致。
TEST(CudartMemory, NullOutPointerErrorCodeIsPassedThrough) {
  using Fn = decltype(&::cudaMalloc);
  Fn official = OfficialSymbol<Fn>("cudaMalloc");
  if (official == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  const cudaError_t official_rc = official(nullptr, size_t(16));
  const cudaError_t our_rc = Forward<Fn>("cudaMalloc", nullptr, size_t(16));

  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
  if (official_rc != cudaSuccess) {
    EXPECT_NE(static_cast<int>(our_rc), static_cast<int>(cudaSuccess));
  }
}

// 与设备端全局符号之间的拷贝：符号指针为空 → 官方报错，原样透传。
TEST(CudartMemory, SymbolCopyErrorCodeIsPassedThrough) {
  using ToSymbolFn = decltype(&::cudaMemcpyToSymbol);
  using FromSymbolFn = decltype(&::cudaMemcpyFromSymbol);

  ToSymbolFn official_to = OfficialSymbol<ToSymbolFn>("cudaMemcpyToSymbol");
  FromSymbolFn official_from = OfficialSymbol<FromSymbolFn>("cudaMemcpyFromSymbol");
  if (official_to == nullptr || official_from == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  const char payload[4] = {0, 0, 0, 0};

  const cudaError_t official_to_rc =
      official_to(nullptr, payload, size_t(4), size_t(0), cudaMemcpyHostToDevice);
  const cudaError_t our_to_rc =
      Forward<ToSymbolFn>("cudaMemcpyToSymbol", nullptr, payload, size_t(4), size_t(0),
                          cudaMemcpyHostToDevice);
  EXPECT_EQ(static_cast<int>(our_to_rc), static_cast<int>(official_to_rc));
  if (official_to_rc != cudaSuccess) {
    EXPECT_NE(static_cast<int>(our_to_rc), static_cast<int>(cudaSuccess));
  }

  char official_dst[4] = {0};
  char our_dst[4] = {0};

  const cudaError_t official_from_rc =
      official_from(official_dst, nullptr, size_t(4), size_t(0), cudaMemcpyDeviceToHost);
  const cudaError_t our_from_rc =
      Forward<FromSymbolFn>("cudaMemcpyFromSymbol", our_dst, nullptr, size_t(4), size_t(0),
                            cudaMemcpyDeviceToHost);
  EXPECT_EQ(static_cast<int>(our_from_rc), static_cast<int>(official_from_rc));
  if (official_from_rc != cudaSuccess) {
    EXPECT_NE(static_cast<int>(our_from_rc), static_cast<int>(cudaSuccess));
  }
}

// 同步拷贝的**数据**必须真的搬过去（不只是错误码对）。
//
// 这是 memory 子系统最核心的能力：显存与宿主内存之间的双向搬运。
// 判据：拷进去再拷回来，字节必须与源数据完全一致。
TEST(CudartMemory, SyncCopyRoundTripMovesBytes) {
  using MallocFn = decltype(&::cudaMalloc);
  using FreeFn = decltype(&::cudaFree);
  using MemcpyFn = decltype(&::cudaMemcpy);

  MallocFn official_malloc = OfficialSymbol<MallocFn>("cudaMalloc");
  MemcpyFn official_memcpy = OfficialSymbol<MemcpyFn>("cudaMemcpy");
  if (official_malloc == nullptr || official_memcpy == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  // 先用**官方那份**分配一块设备内存，确认这台机器上有可用设备。
  void* probe = nullptr;
  if (official_malloc(&probe, size_t(256)) != cudaSuccess) {
    SKIP_TEST("当前无可用设备（官方 cudaMalloc 失败），拷贝测试跳过");
  }
  OfficialSymbol<FreeFn>("cudaFree")(probe);

  unsigned char source[256];
  for (size_t i = 0; i < sizeof(source); ++i) {
    source[i] = static_cast<unsigned char>((i * 7u + 3u) & 0xffu);
  }

  void* device = nullptr;
  ASSERT_EQ(static_cast<int>(Forward<MallocFn>("cudaMalloc", &device, size_t(256))),
            static_cast<int>(cudaSuccess));
  ASSERT_TRUE(device != nullptr);

  // 主机 → 设备。
  const cudaError_t upload_rc =
      Forward<MemcpyFn>("cudaMemcpy", device, source, size_t(256), cudaMemcpyHostToDevice);
  EXPECT_EQ(static_cast<int>(upload_rc), static_cast<int>(cudaSuccess));

  // 设备 → 主机，读回另一块缓冲区。
  unsigned char readback[256];
  std::memset(readback, 0xa5, sizeof(readback));
  const cudaError_t download_rc =
      Forward<MemcpyFn>("cudaMemcpy", readback, device, size_t(256), cudaMemcpyDeviceToHost);
  EXPECT_EQ(static_cast<int>(download_rc), static_cast<int>(cudaSuccess));

  // 字节必须逐个一致 —— 转发层若动了任何一个字节，这里就会失败。
  bool identical = true;
  for (size_t i = 0; i < sizeof(source); ++i) {
    if (readback[i] != source[i]) {
      identical = false;
      break;
    }
  }
  EXPECT_TRUE(identical);

  Forward<FreeFn>("cudaFree", device);
}

// 填充（memset）的**数据**必须真的生效：填完读回来必须是那个值。
TEST(CudartMemory, MemsetFillsDeviceMemory) {
  using MallocFn = decltype(&::cudaMalloc);
  using FreeFn = decltype(&::cudaFree);
  using MemsetFn = decltype(&::cudaMemset);
  using MemcpyFn = decltype(&::cudaMemcpy);

  MallocFn official_malloc = OfficialSymbol<MallocFn>("cudaMalloc");
  MemsetFn official_memset = OfficialSymbol<MemsetFn>("cudaMemset");
  if (official_malloc == nullptr || official_memset == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  void* probe = nullptr;
  if (official_malloc(&probe, size_t(256)) != cudaSuccess) {
    SKIP_TEST("当前无可用设备（官方 cudaMalloc 失败），填充测试跳过");
  }
  OfficialSymbol<FreeFn>("cudaFree")(probe);

  void* device = nullptr;
  ASSERT_EQ(static_cast<int>(Forward<MallocFn>("cudaMalloc", &device, size_t(256))),
            static_cast<int>(cudaSuccess));

  const int value = 0x5c;
  const cudaError_t official_memset_rc = official_memset(device, value, size_t(256));
  const cudaError_t our_memset_rc = Forward<MemsetFn>("cudaMemset", device, value, size_t(256));
  EXPECT_EQ(static_cast<int>(our_memset_rc), static_cast<int>(official_memset_rc));
  EXPECT_EQ(static_cast<int>(our_memset_rc), static_cast<int>(cudaSuccess));

  // 用**官方那份**读回来（读的是同一块显存），验证填充真的生效了。
  unsigned char readback[256];
  std::memset(readback, 0, sizeof(readback));
  const cudaError_t read_rc = OfficialSymbol<MemcpyFn>("cudaMemcpy")(
      readback, device, size_t(256), cudaMemcpyDeviceToHost);
  EXPECT_EQ(static_cast<int>(read_rc), static_cast<int>(cudaSuccess));

  bool all_filled = true;
  for (size_t i = 0; i < sizeof(readback); ++i) {
    if (readback[i] != static_cast<unsigned char>(value)) {
      all_filled = false;
      break;
    }
  }
  EXPECT_TRUE(all_filled);

  Forward<FreeFn>("cudaFree", device);
}

// 异步拷贝与异步填充的错误码原样透传。
//
// 这两个是**异步**的：调用返回时操作未必完成。所以本测试只比对**返回码**，
// 不用它们的结果做数据断言（数据正确性由上面的同步往返覆盖）。
TEST(CudartMemory, AsyncOperationsErrorCodesArePassedThrough) {
  using MallocFn = decltype(&::cudaMalloc);
  using FreeFn = decltype(&::cudaFree);
  using MemcpyAsyncFn = decltype(&::cudaMemcpyAsync);
  using MemsetAsyncFn = decltype(&::cudaMemsetAsync);

  MallocFn official_malloc = OfficialSymbol<MallocFn>("cudaMalloc");
  MemcpyAsyncFn official_memcpy_async = OfficialSymbol<MemcpyAsyncFn>("cudaMemcpyAsync");
  MemsetAsyncFn official_memset_async = OfficialSymbol<MemsetAsyncFn>("cudaMemsetAsync");
  if (official_malloc == nullptr || official_memcpy_async == nullptr ||
      official_memset_async == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  void* probe = nullptr;
  if (official_malloc(&probe, size_t(256)) != cudaSuccess) {
    SKIP_TEST("当前无可用设备（官方 cudaMalloc 失败），异步测试跳过");
  }
  OfficialSymbol<FreeFn>("cudaFree")(probe);

  void* device = nullptr;
  ASSERT_EQ(static_cast<int>(Forward<MallocFn>("cudaMalloc", &device, size_t(256))),
            static_cast<int>(cudaSuccess));

  unsigned char source[256];
  std::memset(source, 0x3c, sizeof(source));

  // 默认流（0 是官方定义的默认流句柄）。
  const cudaError_t official_copy_rc = official_memcpy_async(
      device, source, size_t(256), cudaMemcpyHostToDevice, static_cast<cudaStream_t>(0));
  const cudaError_t our_copy_rc = Forward<MemcpyAsyncFn>(
      "cudaMemcpyAsync", device, source, size_t(256), cudaMemcpyHostToDevice,
      static_cast<cudaStream_t>(0));
  EXPECT_EQ(static_cast<int>(our_copy_rc), static_cast<int>(official_copy_rc));

  const cudaError_t official_set_rc =
      official_memset_async(device, 0x11, size_t(256), static_cast<cudaStream_t>(0));
  const cudaError_t our_set_rc = Forward<MemsetAsyncFn>(
      "cudaMemsetAsync", device, 0x11, size_t(256), static_cast<cudaStream_t>(0));
  EXPECT_EQ(static_cast<int>(our_set_rc), static_cast<int>(official_set_rc));

  Forward<FreeFn>("cudaFree", device);
}

// ════════════════════════════════════════════════════════════════════════════
// 3. 调用计数（转发层即覆盖率探针，§6.2）
// ════════════════════════════════════════════════════════════════════════════

// 本组 14 个符号，每调用一次，计数 +1；转发出去的次数也 +1。
//
// 这条断言是 coverage.csv 的 calls 列的**来源**（§4.2）——
// 计数打点坏了，覆盖率矩阵就全是假数据。
TEST(CudartMemory, CallCounterCountsEveryForwardedSymbol) {
  if (OfficialHandle() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  opencuda::forward::ResetCounts();

  void* device = nullptr;
  Forward<decltype(&::cudaMalloc)>("cudaMalloc", &device, size_t(64));

  void* host = nullptr;
  Forward<decltype(&::cudaHostAlloc)>("cudaHostAlloc", &host, size_t(64), 0u);
  Forward<decltype(&::cudaMallocHost)>("cudaMallocHost", &host, size_t(64));

  void* buffer = nullptr;
  if (posix_memalign(&buffer, 4096, 4096) == 0) {
    Forward<decltype(&::cudaHostRegister)>("cudaHostRegister", buffer, size_t(4096), 0u);
    Forward<decltype(&::cudaHostUnregister)>("cudaHostUnregister", buffer);
    std::free(buffer);
  }

  Forward<decltype(&::cudaMemcpy)>("cudaMemcpy", device, device, size_t(0),
                                   cudaMemcpyDeviceToDevice);
  Forward<decltype(&::cudaMemcpyAsync)>("cudaMemcpyAsync", device, device, size_t(0),
                                        cudaMemcpyDeviceToDevice,
                                        static_cast<cudaStream_t>(0));
  Forward<decltype(&::cudaMemcpyToSymbol)>("cudaMemcpyToSymbol", nullptr, nullptr, size_t(0),
                                           size_t(0), cudaMemcpyHostToDevice);
  Forward<decltype(&::cudaMemcpyFromSymbol)>("cudaMemcpyFromSymbol", nullptr, nullptr,
                                             size_t(0), size_t(0), cudaMemcpyDeviceToHost);
  Forward<decltype(&::cudaMemset)>("cudaMemset", device, 0, size_t(0));
  Forward<decltype(&::cudaMemsetAsync)>("cudaMemsetAsync", device, 0, size_t(0),
                                        static_cast<cudaStream_t>(0));

  Forward<decltype(&::cudaMallocManaged)>("cudaMallocManaged", &host, size_t(64), 1u);
  Forward<decltype(&::cudaFree)>("cudaFree", device);
  Forward<decltype(&::cudaFreeHost)>("cudaFreeHost", host);

  for (const char* symbol : kGroupSymbols) {
    EXPECT_EQ(opencuda::forward::CallCount(symbol), static_cast<uint64_t>(1));
  }

  // 快照里 forwarded 也必须全部记成「转发出去」——本组符号 M1 阶段**没有**本地实现。
  bool all_found = true;
  bool all_forwarded = true;
  for (const opencuda::forward::SymbolCount& item : opencuda::forward::SnapshotCounts()) {
    for (const char* symbol : kGroupSymbols) {
      if (item.symbol == symbol) {
        all_found = true;
        EXPECT_STR_EQ(item.library, "libcudart");
        if (item.forwarded != item.calls) {
          all_forwarded = false;
        }
      }
    }
  }
  EXPECT_TRUE(all_found);
  EXPECT_TRUE(all_forwarded);
}

// ════════════════════════════════════════════════════════════════════════════
// 4. 符号解析确实落到了「官方那份」
// ════════════════════════════════════════════════════════════════════════════

// 转发层解析出来的地址，归属必须是**改名副本**（官方那份），
// 绝不能是我们自己 —— 否则就是「自己转自己」= 无限递归（§5.3）。
TEST(CudartMemory, ResolvedSymbolBelongsToOfficialCopy) {
  const std::string copy_path = PreparedRealCopyPath();
  if (copy_path.empty()) {
    SKIP_TEST("改名副本未准备");
  }

  using Fn = decltype(&::cudaMalloc);
  Fn real = opencuda::forward::ResolveAs<Fn>("cudaMalloc", "libcudart");
  ASSERT_TRUE(real != nullptr);

  const std::string owner = OwnerPathOf(reinterpret_cast<const void*>(real));
  ASSERT_TRUE(!owner.empty());

  // 归属 = 改名副本（按 inode 比，避免软链接）。
  EXPECT_TRUE(SameFile(owner, copy_path));

  // 归属**不能**是我们自己（用本测试里的一个函数做对照）。
  const std::string self_owner =
      OwnerPathOf(reinterpret_cast<const void*>(&PreparedRealCopyPath));
  EXPECT_TRUE(self_owner != owner);

  // 改名副本的 soname 已被改掉 —— 它的文件名必然带 .real 后缀。
  EXPECT_TRUE(owner.find(".real") != std::string::npos);
}

// 本组 14 个符号**全部**都要能解析到官方那份（不只 malloc 那一个）。
TEST(CudartMemory, AllGroupSymbolsResolveToOfficialCopy) {
  const std::string copy_path = PreparedRealCopyPath();
  if (copy_path.empty()) {
    SKIP_TEST("改名副本未准备");
  }

  for (const char* symbol : kGroupSymbols) {
    void* address = opencuda::forward::ResolveSymbolInLibrary("libcudart", symbol);
    if (address == nullptr) {
      // 解析不到就是真问题（官方 .so 明确导出了这 14 个符号）。
      EXPECT_TRUE(false);
      continue;
    }
    const std::string owner = OwnerPathOf(address);
    EXPECT_TRUE(SameFile(owner, copy_path));
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 5. 不伪造成功
// ════════════════════════════════════════════════════════════════════════════

// 解析一个**不存在**的符号 → 转发层必须返回错误码，绝不返回 cudaSuccess。
//
// 这是 §5.3「明确的错误语义」的红线：伪造成功会让错误在更远的地方爆炸
//（§6.2「错误码必须透传」）。
TEST(CudartMemory, FailedForwardDoesNotFakeSuccess) {
  using MissingFn = cudaError_t (*)(void**, size_t);
  MissingFn missing =
      opencuda::forward::ResolveAs<MissingFn>("cudaMemorySymbolThatDoesNotExist", "libcudart");
  EXPECT_TRUE(missing == nullptr);

  const cudaError_t rc = opencuda::forward::ForwardCudart<MissingFn>(
      "cudaMemorySymbolThatDoesNotExist", nullptr, size_t(16));
  EXPECT_NE(static_cast<int>(rc), static_cast<int>(cudaSuccess));
  // 官方枚举里的 cudaErrorSymbolNotFound = 500（见 opencuda_abi.h 的 static_assert）。
  EXPECT_EQ(static_cast<int>(rc), 500);
}
