// OpenCuda · 单元测试 · 「异步 `_ptsz` 收口 + 设备全局符号拷贝 + peer 拷贝」
//
// 任务：T-m7-async-ptsz-peer-closure · SA-0043（SA-0050 续派）
//
// ── 这一批在验证什么 ─────────────────────────────────────────────────────────
//
// 13 个去重符号（任务书按 15 条计；两个 `_ptsz` 同属 A/B 组）：
//   A 组（9 个 `_ptsz`）：翻译默认流 → 调我们的基名；
//   B 组（2 个基名）    ：显式转发官方（设备全局符号的注册表是 runtime 内部
//                          记账，不能自研 —— 理由见 async_ptsz_peer.cc §四）；
//   C 组（2 个 peer）   ：驱动 API 直通（cuMemcpyPeer / cuMemcpyPeerAsync）。
//
// 判据分四层：
//   ① 产物级：13 个符号各是一条强定义（T），归属我们；生成的兜底桩里各 0 次。
//   ② 计数钩子：opencuda_cudart_async_ptsz_local_count 在调用后增长 →
//      证明走的是**我们的本地路径**，不是「转发官方的同名符号」
//      （两条路径返回值与数据完全一样，光看结果无法区分）。
//   ③ 行为级：同一进程里，从产物与改名副本各取一份符号，用完全相同的输入
//      并排调用 → 返回值**完全相等** + 落盘数据**逐字节一致**。
//   ④ 落点级（确定性，不依赖耗时门槛）：
//      - memset2D/3D：大操作（128 MB）后 cudaStreamQuery(per-thread)：
//        `_ptsz`(0) 的操作落在 per-thread（600），基名(0) 的**不**在（0）。
//      - mempool 三件套 / to/fromArray / 符号拷贝：**没有**排队判据测试 ——
//        它们是异步入队操作，调用本身不等流上的活（SA-0034 的排队判据前提是
//        「调用会等流」，对它们不适用）。早先探针把 mempool 首次分配的
//        ~12~28 ms 池初始化误读成「被 legacy 自旋拖住」，本批用判别探针推翻
//        （详见文件尾注释与 docs/reports/surface/SA-0043.md §二）。
//        它们的 `_ptsz` 翻译由「计数钩子 + 与官方逐项同码 + 与 memset2D/3D
//        共享同一 TranslateDefaultStream 机制」覆盖。
//
// ── 实测依据（2026-12-05 · CUDA 13.0 · RTX 4070 Laptop sm_89 · 独立进程）──
//
// 完整实测表见 docs/reports/surface/SA-0043.md。这里只列判据用到的常量：
//   1  = cudaErrorInvalidValue          13 = cudaErrorInvalidSymbol
//   2  = cudaErrorMemoryAllocation      101 = cudaErrorInvalidDevice
//   400 = cudaErrorInvalidResourceHandle（NULL cudaArray）
//   600 = cudaErrorNotReady（cudaStreamQuery）
//
// ⚠ 已销毁的流：官方 cudaMemcpyPeerAsync 与驱动 cuMemcpyPeerAsync 都**段错误**
//   （实测 exit=139，两侧一致）→ 按 AGENTS.md §9.2.1 第 3 条，这条路径
//   **不进单测**（探针已验证，记录在 SA-0043.md）。
// ⚠ 伪造指针出参（如 (void**)0x10）：官方 cudaMallocFromPoolAsync 会段错误
//   （实测 exit=139）→ 同样不进单测（§9.2.1 第 4 条）。

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <sys/wait.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

#include "cublaslt/cublas_test_support.h"  // QueryDynamicSymbol / SymbolBinding（通用 ELF 解析）
#include "cudart/cudart_test_support.h"
#include "test_framework.h"

namespace {

using opencuda::cudart_test::OfficialSymbol;
using opencuda::cudart_test::OwnerPathOf;
using opencuda::cudart_test::ProductSymbol;

// ── 本批 13 个符号的函数指针类型（显式写，与官方声明逐字一致）──────────────
using MallocAsyncFn = cudaError_t (*)(void**, size_t, cudaStream_t);
using FreeAsyncFn = cudaError_t (*)(void*, cudaStream_t);
using MallocFromPoolAsyncFn = cudaError_t (*)(void**, size_t, cudaMemPool_t, cudaStream_t);
using Memset2DAsyncFn = cudaError_t (*)(void*, size_t, int, size_t, size_t, cudaStream_t);
using Memset3DAsyncFn = cudaError_t (*)(cudaPitchedPtr, int, cudaExtent, cudaStream_t);
using MemcpyToArrayAsyncFn = cudaError_t (*)(cudaArray_t, size_t, size_t, const void*, size_t,
                                             cudaMemcpyKind, cudaStream_t);
using MemcpyFromArrayAsyncFn = cudaError_t (*)(void*, cudaArray_const_t, size_t, size_t, size_t,
                                               cudaMemcpyKind, cudaStream_t);
using MemcpyToSymbolAsyncFn = cudaError_t (*)(const void*, const void*, size_t, size_t,
                                              cudaMemcpyKind, cudaStream_t);
using MemcpyFromSymbolAsyncFn = cudaError_t (*)(void*, const void*, size_t, size_t,
                                                cudaMemcpyKind, cudaStream_t);
using MemcpyPeerFn = cudaError_t (*)(void*, int, const void*, int, size_t);
using MemcpyPeerAsyncFn = cudaError_t (*)(void*, int, const void*, int, size_t, cudaStream_t);
using LocalCountFn = unsigned long long (*)(void);

// 这 13 个符号（产物级检查用；任务书按 15 条计，两个 `_ptsz` 同属 A/B）。
const char* const kThirteenSymbols[] = {
    "cudaMallocAsync_ptsz",
    "cudaFreeAsync_ptsz",
    "cudaMallocFromPoolAsync_ptsz",
    "cudaMemset2DAsync_ptsz",
    "cudaMemset3DAsync_ptsz",
    "cudaMemcpyToArrayAsync_ptsz",
    "cudaMemcpyFromArrayAsync_ptsz",
    "cudaMemcpyToSymbolAsync_ptsz",
    "cudaMemcpyFromSymbolAsync_ptsz",
    "cudaMemcpyToSymbolAsync",
    "cudaMemcpyFromSymbolAsync",
    "cudaMemcpyPeer",
    "cudaMemcpyPeerAsync",
};

// 官方实测（2026-12-05，CUDA 13.0）的行为常量。
constexpr int kInvalidValue = 1;            // cudaErrorInvalidValue
constexpr int kMemoryAllocation = 2;        // cudaErrorMemoryAllocation
constexpr int kInvalidSymbol = 13;          // cudaErrorInvalidSymbol
constexpr int kInvalidDevice = 101;         // cudaErrorInvalidDevice
constexpr int kInvalidResourceHandle = 400; // cudaErrorInvalidResourceHandle
constexpr int kNotReady = 600;              // cudaErrorNotReady

// ── 官方侧辅助（都从改名副本取；与 SA-0034 测试同一套）─────────────────────
using MallocFn = cudaError_t (*)(void**, size_t);
using FreeFn = cudaError_t (*)(void*);
using MemcpyFn = cudaError_t (*)(void*, const void*, size_t, cudaMemcpyKind);
using MemsetFn = cudaError_t (*)(void*, int, size_t);
using StreamCreateFn = cudaError_t (*)(cudaStream_t*);
using StreamDestroyFn = cudaError_t (*)(cudaStream_t);
using StreamSyncFn = cudaError_t (*)(cudaStream_t);
using StreamQueryFn = cudaError_t (*)(cudaStream_t);
using SetDeviceFn = cudaError_t (*)(int);
using MallocArrayFn = cudaError_t (*)(cudaArray_t*, const cudaChannelFormatDesc*, size_t, size_t,
                                      unsigned int);
using FreeArrayFn = cudaError_t (*)(cudaArray_t);
using Memcpy2DToArrayFn = cudaError_t (*)(cudaArray_t, size_t, size_t, const void*, size_t,
                                          size_t, size_t, cudaMemcpyKind);
using Memcpy2DFromArrayFn = cudaError_t (*)(void*, size_t, cudaArray_const_t, size_t, size_t,
                                            size_t, size_t, cudaMemcpyKind);
using DevGetDefaultMemPoolFn = cudaError_t (*)(cudaMemPool_t*, int);

struct OfficialHelpers {
  MallocFn malloc_fn = nullptr;
  FreeFn free_fn = nullptr;
  MemcpyFn memcpy_fn = nullptr;
  MemsetFn memset_fn = nullptr;
  StreamCreateFn stream_create_fn = nullptr;
  StreamDestroyFn stream_destroy_fn = nullptr;
  StreamSyncFn stream_sync_fn = nullptr;
  StreamQueryFn stream_query_fn = nullptr;
  SetDeviceFn set_device_fn = nullptr;
  MallocArrayFn malloc_array_fn = nullptr;
  FreeArrayFn free_array_fn = nullptr;
  Memcpy2DToArrayFn to_array_fn = nullptr;
  Memcpy2DFromArrayFn from_array_fn = nullptr;
  DevGetDefaultMemPoolFn get_default_mem_pool_fn = nullptr;
  bool ok = false;
};

const OfficialHelpers& Official() {
  static OfficialHelpers helpers;
  static bool tried = false;
  if (!tried) {
    tried = true;
    helpers.malloc_fn = OfficialSymbol<MallocFn>("cudaMalloc");
    helpers.free_fn = OfficialSymbol<FreeFn>("cudaFree");
    helpers.memcpy_fn = OfficialSymbol<MemcpyFn>("cudaMemcpy");
    helpers.memset_fn = OfficialSymbol<MemsetFn>("cudaMemset");
    helpers.stream_create_fn = OfficialSymbol<StreamCreateFn>("cudaStreamCreate");
    helpers.stream_destroy_fn = OfficialSymbol<StreamDestroyFn>("cudaStreamDestroy");
    helpers.stream_sync_fn = OfficialSymbol<StreamSyncFn>("cudaStreamSynchronize");
    helpers.stream_query_fn = OfficialSymbol<StreamQueryFn>("cudaStreamQuery");
    helpers.set_device_fn = OfficialSymbol<SetDeviceFn>("cudaSetDevice");
    helpers.malloc_array_fn = OfficialSymbol<MallocArrayFn>("cudaMallocArray");
    helpers.free_array_fn = OfficialSymbol<FreeArrayFn>("cudaFreeArray");
    helpers.to_array_fn = OfficialSymbol<Memcpy2DToArrayFn>("cudaMemcpy2DToArray");
    helpers.from_array_fn = OfficialSymbol<Memcpy2DFromArrayFn>("cudaMemcpy2DFromArray");
    helpers.get_default_mem_pool_fn =
        OfficialSymbol<DevGetDefaultMemPoolFn>("cudaDeviceGetDefaultMemPool");
    helpers.ok = helpers.malloc_fn != nullptr && helpers.free_fn != nullptr &&
                 helpers.memcpy_fn != nullptr && helpers.memset_fn != nullptr &&
                 helpers.stream_create_fn != nullptr && helpers.stream_destroy_fn != nullptr &&
                 helpers.stream_sync_fn != nullptr && helpers.stream_query_fn != nullptr &&
                 helpers.set_device_fn != nullptr && helpers.malloc_array_fn != nullptr &&
                 helpers.free_array_fn != nullptr && helpers.to_array_fn != nullptr &&
                 helpers.from_array_fn != nullptr && helpers.get_default_mem_pool_fn != nullptr;
  }
  return helpers;
}

// 官方 runtime 必须先初始化（建 primary context）→ 驱动 API 才能用。
bool EnsureRuntimeReady() {
  const OfficialHelpers& helpers = Official();
  if (!helpers.ok) {
    return false;
  }
  if (helpers.set_device_fn(0) != cudaSuccess) {
    return false;
  }
  void* probe = nullptr;
  if (helpers.malloc_fn(&probe, 16) != cudaSuccess) {
    return false;
  }
  helpers.free_fn(probe);
  return true;
}

// 可辨识 pattern（每个字节都不同）。
void FillPattern(unsigned char* buffer, size_t count, unsigned seed) {
  for (size_t i = 0; i < count; ++i) {
    buffer[i] = static_cast<unsigned char>(i * 31 + 7 + seed);
  }
}

void* DevAlloc(size_t count) {
  const OfficialHelpers& helpers = Official();
  void* pointer = nullptr;
  if (helpers.malloc_fn(&pointer, count) != cudaSuccess) {
    return nullptr;
  }
  return pointer;
}

void DevWrite(void* device, const void* host, size_t count) {
  const OfficialHelpers& helpers = Official();
  helpers.memcpy_fn(device, host, count, cudaMemcpyHostToDevice);
}

void DevRead(void* host, const void* device, size_t count) {
  const OfficialHelpers& helpers = Official();
  helpers.memcpy_fn(host, device, count, cudaMemcpyDeviceToHost);
}

// 逐字节比对两块设备缓冲区。返回不同的字节数（0 = 完全一致）。
//
// ⚠ 只应比较【确定被写过】的字节。对「带 padding 的 pitched 缓冲 + 只写部分行」
// 的场景，用下面的 CompareDeviceBuffersWrittenRows（SA-0084）。
size_t CompareDeviceBuffers(const void* first, const void* second, size_t count) {
  std::vector<unsigned char> a(count, 0);
  std::vector<unsigned char> b(count, 0);
  DevRead(a.data(), first, count);
  DevRead(b.data(), second, count);
  size_t differences = 0;
  for (size_t i = 0; i < count; ++i) {
    if (a[i] != b[i]) {
      ++differences;
    }
  }
  return differences;
}

// 只比较每行【写入区】（行首 width 字节）、掩掉 pitch padding 的逐字节比对。
// 返回不同的字节数（0 = 完全一致）。
//
// 为什么必须掩 padding（SA-0084 · SA-0082 报告 §5 的既有潜伏缺陷）：
//   cudaMemset2D 每行只写 width 字节，行尾 (pitch - width) 字节**任何 API 都不写**。
//   裸 cudaMalloc 不保证清零 → padding 的残留垃圾依赖全进程分配历史。旧版用
//   CompareDeviceBuffers 全量比较 pitch×height（含 padding）→ 断言结果依赖无关
//   测试批：实测在「cublas 历史 + 同尺寸污染释放」的分配历史下，64 字节
//   （= 4 行 × 16 字节 padding）**全部**失配，而写入区三方逐字节一致。
//   掩掉 padding → 比较判据只覆盖 API 真正写入的字节 → 确定性。
size_t CompareDeviceBuffersWrittenRows(const void* first, const void* second, size_t width,
                                       size_t pitch, size_t height) {
  std::vector<unsigned char> a(width, 0);
  std::vector<unsigned char> b(width, 0);
  size_t differences = 0;
  for (size_t row = 0; row < height; ++row) {
    DevRead(a.data(), static_cast<const unsigned char*>(first) + row * pitch, width);
    DevRead(b.data(), static_cast<const unsigned char*>(second) + row * pitch, width);
    for (size_t i = 0; i < width; ++i) {
      if (a[i] != b[i]) {
        ++differences;
      }
    }
  }
  return differences;
}

void SyncStream(cudaStream_t stream) {
  const OfficialHelpers& helpers = Official();
  helpers.stream_sync_fn(stream);
}

int QueryStream(cudaStream_t stream) {
  const OfficialHelpers& helpers = Official();
  return static_cast<int>(helpers.stream_query_fn(stream));
}

// ── cudaPitchedPtr / cudaExtent 的构造（手填，不拉内部头）───────────────────
cudaPitchedPtr MakePitched(void* ptr, size_t pitch, size_t xsize, size_t ysize) {
  cudaPitchedPtr pitched = {};
  pitched.ptr = ptr;
  pitched.pitch = pitch;
  pitched.xsize = xsize;
  pitched.ysize = ysize;
  return pitched;
}

cudaExtent MakeExtent(size_t width, size_t height, size_t depth) {
  cudaExtent extent = {};
  extent.width = width;
  extent.height = height;
  extent.depth = depth;
  return extent;
}

// 建一个 8 位单通道的 cudaArray。
cudaArray_t MakeByteArray(size_t width, size_t height) {
  const OfficialHelpers& helpers = Official();
  cudaChannelFormatDesc desc = {};
  desc.f = cudaChannelFormatKindSigned;
  desc.x = 8;
  desc.y = 0;
  desc.z = 0;
  desc.w = 0;
  cudaArray_t array = nullptr;
  if (helpers.malloc_array_fn(&array, &desc, width, height, 0) != cudaSuccess) {
    return nullptr;
  }
  return array;
}

// 释放 array 之前**把它清零**（与 SA-0034 测试同一理由：驱动复用内存，
// 不清零会污染后面用例的「未写区域」比对）。
void FreeArrayZeroed(cudaArray_t array, size_t width, size_t height) {
  const OfficialHelpers& helpers = Official();
  if (array == nullptr) {
    return;
  }
  std::vector<unsigned char> zeros(width * height, 0);
  helpers.to_array_fn(array, 0, 0, zeros.data(), width, width, height, cudaMemcpyHostToDevice);
  helpers.free_array_fn(array);
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 产物级：13 个符号必须是【强定义】（T），且归属我们
// ════════════════════════════════════════════════════════════════════════════

TEST(AsyncPtszPeer, ProductExportsThirteenStrongDefinitions) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  for (const char* symbol : kThirteenSymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == opencuda::cublas_test::SymbolBinding::kGlobal);
  }
}

TEST(AsyncPtszPeer, ProductSymbolsBelongToUsNotToOfficialCopy) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  using opencuda::cudart_test::ProductPath;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  const std::string product = ProductPath();
  for (const char* symbol : kThirteenSymbols) {
    void* address = dlsym(OpenProduct(), symbol);
    ASSERT_TRUE(address != nullptr);
    const std::string owner = OwnerPathOf(address);
    EXPECT_TRUE(owner.find("libcudart.so.13") != std::string::npos);
    EXPECT_TRUE(owner.find(product) != std::string::npos);
  }
}

// 计数钩子：9 个 `_ptsz` + 2 个 peer 走本地路径 → 计数增长。
// B 组两个基名是纯转发（转发层自己打 forwarded 计数）→ **不**计入本钩子。
TEST(AsyncPtszPeer, LocalCounterProvesSelfImplementedPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  LocalCountFn counter =
      ProductSymbol<LocalCountFn>("opencuda_cudart_async_ptsz_local_count");
  ASSERT_TRUE(counter != nullptr);

  MallocAsyncFn malloc_ptsz = ProductSymbol<MallocAsyncFn>("cudaMallocAsync_ptsz");
  FreeAsyncFn free_ptsz = ProductSymbol<FreeAsyncFn>("cudaFreeAsync_ptsz");
  MallocFromPoolAsyncFn from_pool_ptsz =
      ProductSymbol<MallocFromPoolAsyncFn>("cudaMallocFromPoolAsync_ptsz");
  Memset2DAsyncFn memset2d_ptsz = ProductSymbol<Memset2DAsyncFn>("cudaMemset2DAsync_ptsz");
  Memset3DAsyncFn memset3d_ptsz = ProductSymbol<Memset3DAsyncFn>("cudaMemset3DAsync_ptsz");
  MemcpyToSymbolAsyncFn to_symbol_ptsz =
      ProductSymbol<MemcpyToSymbolAsyncFn>("cudaMemcpyToSymbolAsync_ptsz");
  MemcpyFromSymbolAsyncFn from_symbol_ptsz =
      ProductSymbol<MemcpyFromSymbolAsyncFn>("cudaMemcpyFromSymbolAsync_ptsz");
  MemcpyPeerFn peer = ProductSymbol<MemcpyPeerFn>("cudaMemcpyPeer");
  MemcpyPeerAsyncFn peer_async = ProductSymbol<MemcpyPeerAsyncFn>("cudaMemcpyPeerAsync");
  ASSERT_TRUE(malloc_ptsz != nullptr && free_ptsz != nullptr && from_pool_ptsz != nullptr &&
              memset2d_ptsz != nullptr && memset3d_ptsz != nullptr &&
              to_symbol_ptsz != nullptr && from_symbol_ptsz != nullptr && peer != nullptr &&
              peer_async != nullptr);

  const OfficialHelpers& helpers = Official();
  cudaMemPool_t pool = nullptr;
  if (helpers.get_default_mem_pool_fn(&pool, 0) != cudaSuccess) SKIP_TEST("取默认池失败");
  void* device = DevAlloc(256);
  if (device == nullptr) SKIP_TEST("cudaMalloc 失败");
  std::vector<unsigned char> host(64, 0xA5);
  const void* fake_symbol = reinterpret_cast<const void*>(0x1234);

  const unsigned long long before = counter();
  // 9 个 `_ptsz`（用安全的错误路径输入 —— 计数在翻译/分派时已 +1）。
  void* allocated = nullptr;
  malloc_ptsz(&allocated, 0, 0);  // size=0 → 0（出参写 NULL）
  free_ptsz(nullptr, 0);          // → 0
  from_pool_ptsz(nullptr, 64, pool, 0);  // NULL 出参 → 1
  memset2d_ptsz(nullptr, 64, 0x5A, 16, 2, 0);  // NULL → 1
  memset3d_ptsz(MakePitched(device, 64, 16, 0), 0x5A, MakeExtent(16, 0, 1), 0);  // → 0
  to_symbol_ptsz(fake_symbol, host.data(), 64, 0, cudaMemcpyHostToDevice, 0);  // → 13
  from_symbol_ptsz(host.data(), fake_symbol, 64, 0, cudaMemcpyDeviceToHost, 0);  // → 13
  // to/fromArray 的 `_ptsz` 也要计（用 NULL array → 400）。
  MemcpyToArrayAsyncFn to_array_ptsz =
      ProductSymbol<MemcpyToArrayAsyncFn>("cudaMemcpyToArrayAsync_ptsz");
  MemcpyFromArrayAsyncFn from_array_ptsz =
      ProductSymbol<MemcpyFromArrayAsyncFn>("cudaMemcpyFromArrayAsync_ptsz");
  ASSERT_TRUE(to_array_ptsz != nullptr && from_array_ptsz != nullptr);
  to_array_ptsz(nullptr, 0, 0, host.data(), 64, cudaMemcpyHostToDevice, 0);  // → 400
  from_array_ptsz(host.data(), nullptr, 0, 0, 64, cudaMemcpyDeviceToHost, 0);  // → 400
  // 2 个 peer（count=0 → 0，本地短路路径也计数）。
  peer(device, 0, device, 0, 0);
  peer_async(device, 0, device, 0, 0, 0);

  const unsigned long long after = counter();
  EXPECT_EQ(after - before, 11ULL);

  SyncStream(cudaStreamLegacy);
  SyncStream(cudaStreamPerThread);
  helpers.free_fn(device);
}

// ════════════════════════════════════════════════════════════════════════════
// A 组 · mempool 三件套：正常路径 + 错误路径 + 与官方逐项同码
// ════════════════════════════════════════════════════════════════════════════

TEST(AsyncPtszPeer, MallocAsyncPtszNormalPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  MallocAsyncFn ours = ProductSymbol<MallocAsyncFn>("cudaMallocAsync_ptsz");
  MallocAsyncFn official = OfficialSymbol<MallocAsyncFn>("cudaMallocAsync_ptsz");
  FreeAsyncFn free_ours = ProductSymbol<FreeAsyncFn>("cudaFreeAsync_ptsz");
  ASSERT_TRUE(ours != nullptr && official != nullptr && free_ours != nullptr);

  void *p_ours = nullptr, *p_official = nullptr;
  const int rc_ours = static_cast<int>(ours(&p_ours, 256, 0));
  const int rc_official = static_cast<int>(official(&p_official, 256, 0));
  EXPECT_EQ(rc_ours, rc_official);
  EXPECT_EQ(rc_ours, 0);
  EXPECT_TRUE(p_ours != nullptr);
  EXPECT_TRUE(p_official != nullptr);
  // 用我们的 `_ptsz` 释放（同一 per-thread 流上排序）。
  EXPECT_EQ(static_cast<int>(free_ours(p_ours, 0)), 0);
  EXPECT_EQ(static_cast<int>(free_ours(p_official, 0)), 0);
  SyncStream(cudaStreamPerThread);
  SyncStream(cudaStreamLegacy);
}

TEST(AsyncPtszPeer, MallocAsyncPtszErrorPathsMatchOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  MallocAsyncFn ours = ProductSymbol<MallocAsyncFn>("cudaMallocAsync_ptsz");
  MallocAsyncFn official = OfficialSymbol<MallocAsyncFn>("cudaMallocAsync_ptsz");
  ASSERT_TRUE(ours != nullptr && official != nullptr);

  // ① NULL 出参 → 1（官方实测；出参先于 size 校验）。
  EXPECT_EQ(static_cast<int>(ours(nullptr, 64, 0)), static_cast<int>(official(nullptr, 64, 0)));
  EXPECT_EQ(static_cast<int>(ours(nullptr, 64, 0)), kInvalidValue);
  // ② size=0 → 0 且出参写 NULL（短路，与基名一致 —— §八.1.2 的复核点）。
  void *p_ours = reinterpret_cast<void*>(0x1), *p_official = reinterpret_cast<void*>(0x1);
  EXPECT_EQ(static_cast<int>(ours(&p_ours, 0, 0)), static_cast<int>(official(&p_official, 0, 0)));
  EXPECT_EQ(static_cast<int>(ours(&p_ours, 0, 0)), 0);
  EXPECT_TRUE(p_ours == nullptr);
  EXPECT_TRUE(p_official == nullptr);
  // ③ SIZE_MAX → 2（cudaErrorMemoryAllocation）。
  void *q_ours = nullptr, *q_official = nullptr;
  EXPECT_EQ(static_cast<int>(ours(&q_ours, SIZE_MAX, 0)),
            static_cast<int>(official(&q_official, SIZE_MAX, 0)));
  EXPECT_EQ(static_cast<int>(ours(&q_ours, SIZE_MAX, 0)), kMemoryAllocation);
  // ④ NULL + size=0 同时非法 → 1（出参先于 size）。
  EXPECT_EQ(static_cast<int>(ours(nullptr, 0, 0)), static_cast<int>(official(nullptr, 0, 0)));
  EXPECT_EQ(static_cast<int>(ours(nullptr, 0, 0)), kInvalidValue);
}

TEST(AsyncPtszPeer, FreeAsyncPtszMatchesOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  FreeAsyncFn ours = ProductSymbol<FreeAsyncFn>("cudaFreeAsync_ptsz");
  FreeAsyncFn official = OfficialSymbol<FreeAsyncFn>("cudaFreeAsync_ptsz");
  MallocAsyncFn malloc_ours = ProductSymbol<MallocAsyncFn>("cudaMallocAsync_ptsz");
  ASSERT_TRUE(ours != nullptr && official != nullptr && malloc_ours != nullptr);

  // ① NULL → 0（合法 no-op）。
  EXPECT_EQ(static_cast<int>(ours(nullptr, 0)), static_cast<int>(official(nullptr, 0)));
  EXPECT_EQ(static_cast<int>(ours(nullptr, 0)), 0);
  // ② 主机指针 → 1。
  int host = 0;
  EXPECT_EQ(static_cast<int>(ours(&host, 0)), static_cast<int>(official(&host, 0)));
  EXPECT_EQ(static_cast<int>(ours(&host, 0)), kInvalidValue);
  // ③ 正常：分配（我们的 `_ptsz`）→ 释放（我们的 `_ptsz`）→ 0。
  void* pointer = nullptr;
  ASSERT_EQ(static_cast<int>(malloc_ours(&pointer, 256, 0)), 0);
  EXPECT_EQ(static_cast<int>(ours(pointer, 0)), 0);
  SyncStream(cudaStreamPerThread);
  SyncStream(cudaStreamLegacy);
}

TEST(AsyncPtszPeer, MallocFromPoolAsyncPtszMatchesOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  MallocFromPoolAsyncFn ours = ProductSymbol<MallocFromPoolAsyncFn>("cudaMallocFromPoolAsync_ptsz");
  MallocFromPoolAsyncFn official =
      OfficialSymbol<MallocFromPoolAsyncFn>("cudaMallocFromPoolAsync_ptsz");
  FreeAsyncFn free_ours = ProductSymbol<FreeAsyncFn>("cudaFreeAsync_ptsz");
  ASSERT_TRUE(ours != nullptr && official != nullptr && free_ours != nullptr);

  const OfficialHelpers& helpers = Official();
  cudaMemPool_t pool = nullptr;
  if (helpers.get_default_mem_pool_fn(&pool, 0) != cudaSuccess) SKIP_TEST("取默认池失败");

  // ① NULL 出参 → 1。
  EXPECT_EQ(static_cast<int>(ours(nullptr, 64, pool, 0)),
            static_cast<int>(official(nullptr, 64, pool, 0)));
  EXPECT_EQ(static_cast<int>(ours(nullptr, 64, pool, 0)), kInvalidValue);
  // ② NULL 池 → 1。
  void* out = nullptr;
  EXPECT_EQ(static_cast<int>(ours(&out, 64, nullptr, 0)),
            static_cast<int>(official(&out, 64, nullptr, 0)));
  EXPECT_EQ(static_cast<int>(ours(&out, 64, nullptr, 0)), kInvalidValue);
  // ③ 正常 → 0（两侧各自分配，再各自释放）。
  void *p_ours = nullptr, *p_official = nullptr;
  EXPECT_EQ(static_cast<int>(ours(&p_ours, 256, pool, 0)),
            static_cast<int>(official(&p_official, 256, pool, 0)));
  EXPECT_EQ(static_cast<int>(ours(&p_ours, 256, pool, 0)), 0);
  EXPECT_TRUE(p_ours != nullptr);
  EXPECT_EQ(static_cast<int>(free_ours(p_ours, 0)), 0);
  SyncStream(cudaStreamPerThread);
  SyncStream(cudaStreamLegacy);
}

// ════════════════════════════════════════════════════════════════════════════
// A 组 · memset2D / memset3D：正常路径（数据逐字节）+ 错误路径
// ════════════════════════════════════════════════════════════════════════════

TEST(AsyncPtszPeer, Memset2DAsyncPtszDataMatchesBaseName) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  Memset2DAsyncFn ptsz = ProductSymbol<Memset2DAsyncFn>("cudaMemset2DAsync_ptsz");
  Memset2DAsyncFn base = ProductSymbol<Memset2DAsyncFn>("cudaMemset2DAsync");
  Memset2DAsyncFn official_ptsz = OfficialSymbol<Memset2DAsyncFn>("cudaMemset2DAsync_ptsz");
  ASSERT_TRUE(ptsz != nullptr && base != nullptr && official_ptsz != nullptr);

  const size_t width = 64;
  const size_t height = 4;
  const size_t pitch = width + 16;
  const size_t total = pitch * height;
  void *base_buf = DevAlloc(total), *ptsz_buf = DevAlloc(total), *official_buf = DevAlloc(total);
  if (base_buf == nullptr || ptsz_buf == nullptr || official_buf == nullptr) {
    SKIP_TEST("cudaMalloc 失败");
  }

  const int rc_base = static_cast<int>(base(base_buf, pitch, 0x5A, width, height, 0));
  const int rc_ptsz = static_cast<int>(ptsz(ptsz_buf, pitch, 0x5A, width, height, 0));
  const int rc_official = static_cast<int>(
      official_ptsz(official_buf, pitch, 0x5A, width, height, 0));
  EXPECT_EQ(rc_base, rc_ptsz);
  EXPECT_EQ(rc_ptsz, rc_official);
  EXPECT_EQ(rc_base, 0);
  // 基名(0) 在 legacy 上，`_ptsz`(0) 在 per-thread 上 → 两条流都要等。
  SyncStream(cudaStreamLegacy);
  SyncStream(cudaStreamPerThread);
  // 落盘数据逐字节一致（§九.1 的「数据一致」判据）。
  // ⚠ 只比写入区（每行 width 字节）、掩掉 pitch padding —— padding 从不被
  //   memset2D 写入，比较它 = 比较未初始化内存 → 结果依赖全进程分配历史
  //   （SA-0084 修复，详见 CompareDeviceBuffersWrittenRows 注释）。
  EXPECT_EQ(CompareDeviceBuffersWrittenRows(base_buf, ptsz_buf, width, pitch, height),
            static_cast<size_t>(0));
  EXPECT_EQ(CompareDeviceBuffersWrittenRows(base_buf, official_buf, width, pitch, height),
            static_cast<size_t>(0));
  const OfficialHelpers& helpers = Official();
  helpers.free_fn(base_buf);
  helpers.free_fn(ptsz_buf);
  helpers.free_fn(official_buf);
}

TEST(AsyncPtszPeer, Memset2DAsyncPtszErrorPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  Memset2DAsyncFn ours = ProductSymbol<Memset2DAsyncFn>("cudaMemset2DAsync_ptsz");
  Memset2DAsyncFn official = OfficialSymbol<Memset2DAsyncFn>("cudaMemset2DAsync_ptsz");
  ASSERT_TRUE(ours != nullptr && official != nullptr);

  EXPECT_EQ(static_cast<int>(ours(nullptr, 64, 0x5A, 16, 2, 0)),
            static_cast<int>(official(nullptr, 64, 0x5A, 16, 2, 0)));
  EXPECT_EQ(static_cast<int>(ours(nullptr, 64, 0x5A, 16, 2, 0)), kInvalidValue);
}

TEST(AsyncPtszPeer, Memset3DAsyncPtszDataMatchesBaseName) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  Memset3DAsyncFn ptsz = ProductSymbol<Memset3DAsyncFn>("cudaMemset3DAsync_ptsz");
  Memset3DAsyncFn base = ProductSymbol<Memset3DAsyncFn>("cudaMemset3DAsync");
  ASSERT_TRUE(ptsz != nullptr && base != nullptr);

  const size_t width = 32;
  const size_t height = 2;
  const size_t depth = 2;
  const size_t total = width * height * depth;
  void *base_buf = DevAlloc(total), *ptsz_buf = DevAlloc(total);
  if (base_buf == nullptr || ptsz_buf == nullptr) SKIP_TEST("cudaMalloc 失败");

  const cudaPitchedPtr base_pp = MakePitched(base_buf, width, width, height);
  const cudaPitchedPtr ptsz_pp = MakePitched(ptsz_buf, width, width, height);
  const cudaExtent extent = MakeExtent(width, height, depth);
  const int rc_base = static_cast<int>(base(base_pp, 0x5A, extent, 0));
  const int rc_ptsz = static_cast<int>(ptsz(ptsz_pp, 0x5A, extent, 0));
  EXPECT_EQ(rc_base, rc_ptsz);
  EXPECT_EQ(rc_base, 0);
  SyncStream(cudaStreamLegacy);
  SyncStream(cudaStreamPerThread);
  EXPECT_EQ(CompareDeviceBuffers(base_buf, ptsz_buf, total), static_cast<size_t>(0));
  const OfficialHelpers& helpers = Official();
  helpers.free_fn(base_buf);
  helpers.free_fn(ptsz_buf);
}

TEST(AsyncPtszPeer, Memset3DAsyncPtszZeroExtentMatchesOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  Memset3DAsyncFn ours = ProductSymbol<Memset3DAsyncFn>("cudaMemset3DAsync_ptsz");
  Memset3DAsyncFn official = OfficialSymbol<Memset3DAsyncFn>("cudaMemset3DAsync_ptsz");
  ASSERT_TRUE(ours != nullptr && official != nullptr);

  // ysize=0 / height=0 → 0（零 extent 短路，与基名一致 —— 实测）。
  const cudaPitchedPtr pp = MakePitched(nullptr, 64, 16, 0);
  const cudaExtent extent = MakeExtent(16, 0, 1);
  EXPECT_EQ(static_cast<int>(ours(pp, 0x5A, extent, 0)),
            static_cast<int>(official(pp, 0x5A, extent, 0)));
  EXPECT_EQ(static_cast<int>(ours(pp, 0x5A, extent, 0)), 0);
}

// ════════════════════════════════════════════════════════════════════════════
// A 组 · array 拷贝：正常路径（数据逐字节）+ 错误路径（NULL array → 400）
// ════════════════════════════════════════════════════════════════════════════

TEST(AsyncPtszPeer, MemcpyToArrayAsyncPtszDataAndErrorPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  MemcpyToArrayAsyncFn ours = ProductSymbol<MemcpyToArrayAsyncFn>("cudaMemcpyToArrayAsync_ptsz");
  MemcpyToArrayAsyncFn official = OfficialSymbol<MemcpyToArrayAsyncFn>("cudaMemcpyToArrayAsync_ptsz");
  ASSERT_TRUE(ours != nullptr && official != nullptr);

  const size_t width = 64;
  const size_t height = 4;
  cudaArray_t array = MakeByteArray(width, height);
  if (array == nullptr) SKIP_TEST("cudaMallocArray 失败");
  std::vector<unsigned char> pattern(width * height, 0);
  FillPattern(pattern.data(), pattern.size(), 17);

  // 正常路径：我们的 `_ptsz` 写 array → 官方 FromArray 读回比对。
  const int rc_ours = static_cast<int>(
      ours(array, 0, 0, pattern.data(), width * height, cudaMemcpyHostToDevice, 0));
  EXPECT_EQ(rc_ours, 0);
  SyncStream(cudaStreamPerThread);
  std::vector<unsigned char> readback(width * height, 0);
  const OfficialHelpers& helpers = Official();
  const int rc_read = static_cast<int>(
      helpers.from_array_fn(readback.data(), width, array, 0, 0, width, height,
                            cudaMemcpyDeviceToHost));
  EXPECT_EQ(rc_read, 0);
  EXPECT_EQ(readback == pattern, true);

  // 错误路径：NULL array → 400（与官方同码）。
  EXPECT_EQ(static_cast<int>(ours(nullptr, 0, 0, pattern.data(), 64, cudaMemcpyHostToDevice, 0)),
            static_cast<int>(official(nullptr, 0, 0, pattern.data(), 64, cudaMemcpyHostToDevice, 0)));
  EXPECT_EQ(static_cast<int>(ours(nullptr, 0, 0, pattern.data(), 64, cudaMemcpyHostToDevice, 0)),
            kInvalidResourceHandle);
  FreeArrayZeroed(array, width, height);
}

TEST(AsyncPtszPeer, MemcpyFromArrayAsyncPtszDataAndErrorPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  MemcpyFromArrayAsyncFn ours =
      ProductSymbol<MemcpyFromArrayAsyncFn>("cudaMemcpyFromArrayAsync_ptsz");
  MemcpyFromArrayAsyncFn official =
      OfficialSymbol<MemcpyFromArrayAsyncFn>("cudaMemcpyFromArrayAsync_ptsz");
  ASSERT_TRUE(ours != nullptr && official != nullptr);

  const size_t width = 64;
  const size_t height = 4;
  cudaArray_t array = MakeByteArray(width, height);
  if (array == nullptr) SKIP_TEST("cudaMallocArray 失败");
  const OfficialHelpers& helpers = Official();
  std::vector<unsigned char> pattern(width * height, 0);
  FillPattern(pattern.data(), pattern.size(), 23);
  // 用官方的同步 ToArray 填 array。
  ASSERT_EQ(static_cast<int>(helpers.to_array_fn(array, 0, 0, pattern.data(), width, width,
                                                 height, cudaMemcpyHostToDevice)),
            0);

  // 正常路径：我们的 `_ptsz` 读 array → 与 pattern 逐字节一致。
  std::vector<unsigned char> readback(width * height, 0);
  const int rc_ours = static_cast<int>(
      ours(readback.data(), array, 0, 0, width * height, cudaMemcpyDeviceToHost, 0));
  EXPECT_EQ(rc_ours, 0);
  SyncStream(cudaStreamPerThread);
  EXPECT_EQ(readback == pattern, true);

  // 错误路径：NULL array → 400（与官方同码）。
  EXPECT_EQ(static_cast<int>(ours(readback.data(), nullptr, 0, 0, 64, cudaMemcpyDeviceToHost, 0)),
            static_cast<int>(official(readback.data(), nullptr, 0, 0, 64, cudaMemcpyDeviceToHost, 0)));
  EXPECT_EQ(static_cast<int>(ours(readback.data(), nullptr, 0, 0, 64, cudaMemcpyDeviceToHost, 0)),
            kInvalidResourceHandle);
  FreeArrayZeroed(array, width, height);
}

// ════════════════════════════════════════════════════════════════════════════
// B 组 · 设备全局符号拷贝：基名（显式转发）与 `_ptsz`（翻译默认流）
//
// ⚠ 纯 g++ 测试环境**造不出合法的 device-global 符号**（注册表是 runtime 内部
//   记账）→ 这里只能测错误路径 + 与官方同码。数据路径由「基名 = 纯转发」
//   保证逐位一致（我们原样透传参数与返回值）。
// ⚠ symbol 用 0x1234（**不是**伪造句柄解引用 —— 官方对它回 13，实测不崩）。
// ════════════════════════════════════════════════════════════════════════════

TEST(AsyncPtszPeer, ToSymbolAsyncBaseMatchesOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  MemcpyToSymbolAsyncFn ours = ProductSymbol<MemcpyToSymbolAsyncFn>("cudaMemcpyToSymbolAsync");
  MemcpyToSymbolAsyncFn official = OfficialSymbol<MemcpyToSymbolAsyncFn>("cudaMemcpyToSymbolAsync");
  ASSERT_TRUE(ours != nullptr && official != nullptr);

  std::vector<unsigned char> host(64, 0xA5);
  const void* fake = reinterpret_cast<const void*>(0x1234);
  // symbol=NULL → 13；symbol=0x1234 → 13；offset=SIZE_MAX → 13；kind=99 → 13；
  // count=0 → 0（实测：count=0 短路，连符号都不查）。
  EXPECT_EQ(static_cast<int>(ours(nullptr, host.data(), 64, 0, cudaMemcpyHostToDevice, 0)),
            static_cast<int>(official(nullptr, host.data(), 64, 0, cudaMemcpyHostToDevice, 0)));
  EXPECT_EQ(static_cast<int>(ours(nullptr, host.data(), 64, 0, cudaMemcpyHostToDevice, 0)),
            kInvalidSymbol);
  EXPECT_EQ(static_cast<int>(ours(fake, host.data(), 64, 0, cudaMemcpyHostToDevice, 0)),
            static_cast<int>(official(fake, host.data(), 64, 0, cudaMemcpyHostToDevice, 0)));
  EXPECT_EQ(static_cast<int>(ours(fake, host.data(), 64, 0, cudaMemcpyHostToDevice, 0)),
            kInvalidSymbol);
  EXPECT_EQ(static_cast<int>(ours(fake, host.data(), 64, SIZE_MAX, cudaMemcpyHostToDevice, 0)),
            static_cast<int>(official(fake, host.data(), 64, SIZE_MAX, cudaMemcpyHostToDevice, 0)));
  EXPECT_EQ(static_cast<int>(ours(fake, host.data(), 64, SIZE_MAX, cudaMemcpyHostToDevice, 0)),
            kInvalidSymbol);
  EXPECT_EQ(static_cast<int>(ours(fake, host.data(), 64, 0,
                                  static_cast<cudaMemcpyKind>(99), 0)),
            static_cast<int>(official(fake, host.data(), 64, 0,
                                      static_cast<cudaMemcpyKind>(99), 0)));
  EXPECT_EQ(static_cast<int>(ours(fake, host.data(), 64, 0,
                                  static_cast<cudaMemcpyKind>(99), 0)),
            kInvalidSymbol);
  EXPECT_EQ(static_cast<int>(ours(fake, host.data(), 0, 0, cudaMemcpyHostToDevice, 0)),
            static_cast<int>(official(fake, host.data(), 0, 0, cudaMemcpyHostToDevice, 0)));
  EXPECT_EQ(static_cast<int>(ours(fake, host.data(), 0, 0, cudaMemcpyHostToDevice, 0)), 0);
  // src=NULL → 13（与 symbol 非法同码 —— 实测）。
  EXPECT_EQ(static_cast<int>(ours(fake, nullptr, 64, 0, cudaMemcpyHostToDevice, 0)),
            static_cast<int>(official(fake, nullptr, 64, 0, cudaMemcpyHostToDevice, 0)));
  EXPECT_EQ(static_cast<int>(ours(fake, nullptr, 64, 0, cudaMemcpyHostToDevice, 0)),
            kInvalidSymbol);
}

TEST(AsyncPtszPeer, FromSymbolAsyncBaseMatchesOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  MemcpyFromSymbolAsyncFn ours =
      ProductSymbol<MemcpyFromSymbolAsyncFn>("cudaMemcpyFromSymbolAsync");
  MemcpyFromSymbolAsyncFn official =
      OfficialSymbol<MemcpyFromSymbolAsyncFn>("cudaMemcpyFromSymbolAsync");
  ASSERT_TRUE(ours != nullptr && official != nullptr);

  std::vector<unsigned char> host(64, 0);
  const void* fake = reinterpret_cast<const void*>(0x1234);
  EXPECT_EQ(static_cast<int>(ours(nullptr, fake, 64, 0, cudaMemcpyDeviceToHost, 0)),
            static_cast<int>(official(nullptr, fake, 64, 0, cudaMemcpyDeviceToHost, 0)));
  EXPECT_EQ(static_cast<int>(ours(nullptr, fake, 64, 0, cudaMemcpyDeviceToHost, 0)),
            kInvalidSymbol);
  EXPECT_EQ(static_cast<int>(ours(host.data(), nullptr, 64, 0, cudaMemcpyDeviceToHost, 0)),
            static_cast<int>(official(host.data(), nullptr, 64, 0, cudaMemcpyDeviceToHost, 0)));
  EXPECT_EQ(static_cast<int>(ours(host.data(), nullptr, 64, 0, cudaMemcpyDeviceToHost, 0)),
            kInvalidSymbol);
  EXPECT_EQ(static_cast<int>(ours(host.data(), fake, 64, SIZE_MAX, cudaMemcpyDeviceToHost, 0)),
            static_cast<int>(official(host.data(), fake, 64, SIZE_MAX, cudaMemcpyDeviceToHost, 0)));
  EXPECT_EQ(static_cast<int>(ours(host.data(), fake, 64, SIZE_MAX, cudaMemcpyDeviceToHost, 0)),
            kInvalidSymbol);
  EXPECT_EQ(static_cast<int>(ours(host.data(), fake, 64, 0,
                                  static_cast<cudaMemcpyKind>(99), 0)),
            static_cast<int>(official(host.data(), fake, 64, 0,
                                      static_cast<cudaMemcpyKind>(99), 0)));
  EXPECT_EQ(static_cast<int>(ours(host.data(), fake, 64, 0,
                                  static_cast<cudaMemcpyKind>(99), 0)),
            kInvalidSymbol);
  EXPECT_EQ(static_cast<int>(ours(host.data(), fake, 0, 0, cudaMemcpyDeviceToHost, 0)),
            static_cast<int>(official(host.data(), fake, 0, 0, cudaMemcpyDeviceToHost, 0)));
  EXPECT_EQ(static_cast<int>(ours(host.data(), fake, 0, 0, cudaMemcpyDeviceToHost, 0)), 0);
}

TEST(AsyncPtszPeer, ToSymbolAsyncPtszMatchesOfficialAllStreams) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  MemcpyToSymbolAsyncFn ours =
      ProductSymbol<MemcpyToSymbolAsyncFn>("cudaMemcpyToSymbolAsync_ptsz");
  MemcpyToSymbolAsyncFn official =
      OfficialSymbol<MemcpyToSymbolAsyncFn>("cudaMemcpyToSymbolAsync_ptsz");
  ASSERT_TRUE(ours != nullptr && official != nullptr);

  std::vector<unsigned char> host(64, 0xA5);
  const void* fake = reinterpret_cast<const void*>(0x1234);
  // §八.1 的例外检查：官方 `_ptsz`(stream=0) 与基名(stream=0) 同码（实测 13/13）
  // → 我们的「翻译 0 → per-thread」不与官方分道扬镳。
  // 各种流形态下错误码都一致（符号查找先于流的使用 → 都与流无关）。
  const cudaStream_t streams[] = {0, cudaStreamLegacy, cudaStreamPerThread};
  for (cudaStream_t stream : streams) {
    EXPECT_EQ(static_cast<int>(ours(fake, host.data(), 64, 0, cudaMemcpyHostToDevice, stream)),
              static_cast<int>(official(fake, host.data(), 64, 0, cudaMemcpyHostToDevice, stream)));
    EXPECT_EQ(static_cast<int>(ours(fake, host.data(), 64, 0, cudaMemcpyHostToDevice, stream)),
              kInvalidSymbol);
  }
}

TEST(AsyncPtszPeer, FromSymbolAsyncPtszMatchesOfficialAllStreams) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  MemcpyFromSymbolAsyncFn ours =
      ProductSymbol<MemcpyFromSymbolAsyncFn>("cudaMemcpyFromSymbolAsync_ptsz");
  MemcpyFromSymbolAsyncFn official =
      OfficialSymbol<MemcpyFromSymbolAsyncFn>("cudaMemcpyFromSymbolAsync_ptsz");
  ASSERT_TRUE(ours != nullptr && official != nullptr);

  std::vector<unsigned char> host(64, 0);
  const void* fake = reinterpret_cast<const void*>(0x1234);
  const cudaStream_t streams[] = {0, cudaStreamLegacy, cudaStreamPerThread};
  for (cudaStream_t stream : streams) {
    EXPECT_EQ(static_cast<int>(ours(host.data(), fake, 64, 0, cudaMemcpyDeviceToHost, stream)),
              static_cast<int>(official(host.data(), fake, 64, 0, cudaMemcpyDeviceToHost, stream)));
    EXPECT_EQ(static_cast<int>(ours(host.data(), fake, 64, 0, cudaMemcpyDeviceToHost, stream)),
              kInvalidSymbol);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// C 组 · peer 拷贝：正常路径（数据逐字节）+ 完整错误表（与官方同码）
// ════════════════════════════════════════════════════════════════════════════

TEST(AsyncPtszPeer, MemcpyPeerNormalPathMatchesOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  MemcpyPeerFn ours = ProductSymbol<MemcpyPeerFn>("cudaMemcpyPeer");
  MemcpyPeerFn official = OfficialSymbol<MemcpyPeerFn>("cudaMemcpyPeer");
  ASSERT_TRUE(ours != nullptr && official != nullptr);

  const size_t count = 256;
  void *src = DevAlloc(count), *dst_ours = DevAlloc(count), *dst_official = DevAlloc(count);
  if (src == nullptr || dst_ours == nullptr || dst_official == nullptr) {
    SKIP_TEST("cudaMalloc 失败");
  }
  std::vector<unsigned char> pattern(count, 0);
  FillPattern(pattern.data(), count, 3);
  DevWrite(src, pattern.data(), count);

  const int rc_ours = static_cast<int>(ours(dst_ours, 0, src, 0, count));
  const int rc_official = static_cast<int>(official(dst_official, 0, src, 0, count));
  EXPECT_EQ(rc_ours, rc_official);
  EXPECT_EQ(rc_ours, 0);  // 复验：1D cudaMemcpyPeer 同设备返回 0（SA-0032 的记录）。
  // 两侧落盘数据都等于源，且逐字节一致。
  EXPECT_EQ(CompareDeviceBuffers(dst_ours, dst_official, count), static_cast<size_t>(0));
  std::vector<unsigned char> readback(count, 0);
  DevRead(readback.data(), dst_ours, count);
  EXPECT_EQ(readback == pattern, true);
  const OfficialHelpers& helpers = Official();
  helpers.free_fn(src);
  helpers.free_fn(dst_ours);
  helpers.free_fn(dst_official);
}

TEST(AsyncPtszPeer, MemcpyPeerErrorTableMatchesOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  MemcpyPeerFn ours = ProductSymbol<MemcpyPeerFn>("cudaMemcpyPeer");
  MemcpyPeerFn official = OfficialSymbol<MemcpyPeerFn>("cudaMemcpyPeer");
  ASSERT_TRUE(ours != nullptr && official != nullptr);

  const size_t count = 256;
  void *src = DevAlloc(count), *dst = DevAlloc(count);
  if (src == nullptr || dst == nullptr) SKIP_TEST("cudaMalloc 失败");
  std::vector<unsigned char> pattern(count, 0);
  FillPattern(pattern.data(), count, 5);
  DevWrite(src, pattern.data(), count);

  // ① 设备号非法（任一侧 / 两侧）→ 101。
  EXPECT_EQ(static_cast<int>(ours(dst, 1, src, 0, count)),
            static_cast<int>(official(dst, 1, src, 0, count)));
  EXPECT_EQ(static_cast<int>(ours(dst, 1, src, 0, count)), kInvalidDevice);
  EXPECT_EQ(static_cast<int>(ours(dst, -1, src, 0, count)),
            static_cast<int>(official(dst, -1, src, 0, count)));
  EXPECT_EQ(static_cast<int>(ours(dst, -1, src, 0, count)), kInvalidDevice);
  EXPECT_EQ(static_cast<int>(ours(dst, 99, src, 0, count)),
            static_cast<int>(official(dst, 99, src, 0, count)));
  EXPECT_EQ(static_cast<int>(ours(dst, 99, src, 0, count)), kInvalidDevice);
  EXPECT_EQ(static_cast<int>(ours(dst, 0, src, 1, count)),
            static_cast<int>(official(dst, 0, src, 1, count)));
  EXPECT_EQ(static_cast<int>(ours(dst, 0, src, 1, count)), kInvalidDevice);
  EXPECT_EQ(static_cast<int>(ours(dst, 99, src, 99, count)),
            static_cast<int>(official(dst, 99, src, 99, count)));
  EXPECT_EQ(static_cast<int>(ours(dst, 99, src, 99, count)), kInvalidDevice);
  // ② count=0 → 0 且**不写任何字节**（先于设备校验 —— 校验顺序判据）。
  std::vector<unsigned char> dst_pattern(count, 0x22);
  DevWrite(dst, dst_pattern.data(), count);
  EXPECT_EQ(static_cast<int>(ours(dst, 0, src, 0, 0)),
            static_cast<int>(official(dst, 0, src, 0, 0)));
  EXPECT_EQ(static_cast<int>(ours(dst, 0, src, 0, 0)), 0);
  std::vector<unsigned char> readback(count, 0);
  DevRead(readback.data(), dst, count);
  EXPECT_EQ(readback == dst_pattern, true);  // dst 未被改动。
  // ③ 设备非法 + count=0 → 0（count 先于设备 —— 官方实测的顺序）。
  EXPECT_EQ(static_cast<int>(ours(dst, 99, src, 0, 0)),
            static_cast<int>(official(dst, 99, src, 0, 0)));
  EXPECT_EQ(static_cast<int>(ours(dst, 99, src, 0, 0)), 0);
  // ④ NULL src / NULL dst → 1。
  EXPECT_EQ(static_cast<int>(ours(dst, 0, nullptr, 0, count)),
            static_cast<int>(official(dst, 0, nullptr, 0, count)));
  EXPECT_EQ(static_cast<int>(ours(dst, 0, nullptr, 0, count)), kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours(nullptr, 0, src, 0, count)),
            static_cast<int>(official(nullptr, 0, src, 0, count)));
  EXPECT_EQ(static_cast<int>(ours(nullptr, 0, src, 0, count)), kInvalidValue);
  // ⑤ 主机指针当 src / dst → 1（驱动也回 1 → 直通即可）。
  std::vector<unsigned char> host(count, 0);
  FillPattern(host.data(), count, 7);
  EXPECT_EQ(static_cast<int>(ours(dst, 0, host.data(), 0, count)),
            static_cast<int>(official(dst, 0, host.data(), 0, count)));
  EXPECT_EQ(static_cast<int>(ours(dst, 0, host.data(), 0, count)), kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours(host.data(), 0, src, 0, count)),
            static_cast<int>(official(host.data(), 0, src, 0, count)));
  EXPECT_EQ(static_cast<int>(ours(host.data(), 0, src, 0, count)), kInvalidValue);
  // ⑥ SIZE_MAX → 1。
  EXPECT_EQ(static_cast<int>(ours(dst, 0, src, 0, SIZE_MAX)),
            static_cast<int>(official(dst, 0, src, 0, SIZE_MAX)));
  EXPECT_EQ(static_cast<int>(ours(dst, 0, src, 0, SIZE_MAX)), kInvalidValue);
  // ⑦ 自拷贝（dst == src）→ 0。
  EXPECT_EQ(static_cast<int>(ours(src, 0, src, 0, count)),
            static_cast<int>(official(src, 0, src, 0, count)));
  EXPECT_EQ(static_cast<int>(ours(src, 0, src, 0, count)), 0);

  const OfficialHelpers& helpers = Official();
  helpers.free_fn(src);
  helpers.free_fn(dst);
}

TEST(AsyncPtszPeer, MemcpyPeerAsyncNormalPathMatchesOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  MemcpyPeerAsyncFn ours = ProductSymbol<MemcpyPeerAsyncFn>("cudaMemcpyPeerAsync");
  MemcpyPeerAsyncFn official = OfficialSymbol<MemcpyPeerAsyncFn>("cudaMemcpyPeerAsync");
  ASSERT_TRUE(ours != nullptr && official != nullptr);

  const size_t count = 256;
  void *src = DevAlloc(count), *dst_ours = DevAlloc(count), *dst_official = DevAlloc(count);
  if (src == nullptr || dst_ours == nullptr || dst_official == nullptr) {
    SKIP_TEST("cudaMalloc 失败");
  }
  std::vector<unsigned char> pattern(count, 0);
  FillPattern(pattern.data(), count, 9);
  DevWrite(src, pattern.data(), count);

  // ① 默认流（0 → legacy）。
  EXPECT_EQ(static_cast<int>(ours(dst_ours, 0, src, 0, count, 0)),
            static_cast<int>(official(dst_official, 0, src, 0, count, 0)));
  EXPECT_EQ(static_cast<int>(ours(dst_ours, 0, src, 0, count, 0)), 0);
  SyncStream(cudaStreamLegacy);
  // ② 显式 legacy。
  EXPECT_EQ(static_cast<int>(ours(dst_ours, 0, src, 0, count, cudaStreamLegacy)),
            static_cast<int>(official(dst_official, 0, src, 0, count, cudaStreamLegacy)));
  EXPECT_EQ(static_cast<int>(ours(dst_ours, 0, src, 0, count, cudaStreamLegacy)), 0);
  SyncStream(cudaStreamLegacy);
  // ③ 显式 per-thread。
  EXPECT_EQ(static_cast<int>(ours(dst_ours, 0, src, 0, count, cudaStreamPerThread)),
            static_cast<int>(official(dst_official, 0, src, 0, count, cudaStreamPerThread)));
  EXPECT_EQ(static_cast<int>(ours(dst_ours, 0, src, 0, count, cudaStreamPerThread)), 0);
  SyncStream(cudaStreamPerThread);
  // 数据逐字节一致。
  EXPECT_EQ(CompareDeviceBuffers(dst_ours, dst_official, count), static_cast<size_t>(0));
  std::vector<unsigned char> readback(count, 0);
  DevRead(readback.data(), dst_ours, count);
  EXPECT_EQ(readback == pattern, true);
  const OfficialHelpers& helpers = Official();
  helpers.free_fn(src);
  helpers.free_fn(dst_ours);
  helpers.free_fn(dst_official);
}

TEST(AsyncPtszPeer, MemcpyPeerAsyncErrorTableMatchesOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  MemcpyPeerAsyncFn ours = ProductSymbol<MemcpyPeerAsyncFn>("cudaMemcpyPeerAsync");
  MemcpyPeerAsyncFn official = OfficialSymbol<MemcpyPeerAsyncFn>("cudaMemcpyPeerAsync");
  ASSERT_TRUE(ours != nullptr && official != nullptr);

  const size_t count = 256;
  void *src = DevAlloc(count), *dst = DevAlloc(count);
  if (src == nullptr || dst == nullptr) SKIP_TEST("cudaMalloc 失败");

  // 设备非法 → 101（两侧分别 / 同时）。
  EXPECT_EQ(static_cast<int>(ours(dst, 99, src, 0, count, 0)),
            static_cast<int>(official(dst, 99, src, 0, count, 0)));
  EXPECT_EQ(static_cast<int>(ours(dst, 99, src, 0, count, 0)), kInvalidDevice);
  EXPECT_EQ(static_cast<int>(ours(dst, 99, src, 99, count, 0)),
            static_cast<int>(official(dst, 99, src, 99, count, 0)));
  EXPECT_EQ(static_cast<int>(ours(dst, 99, src, 99, count, 0)), kInvalidDevice);
  // count=0 + 设备非法 → 0（与同步版同一顺序：count 先于设备）。
  EXPECT_EQ(static_cast<int>(ours(dst, 99, src, 0, 0, 0)),
            static_cast<int>(official(dst, 99, src, 0, 0, 0)));
  EXPECT_EQ(static_cast<int>(ours(dst, 99, src, 0, 0, 0)), 0);

  const OfficialHelpers& helpers = Official();
  helpers.free_fn(src);
  helpers.free_fn(dst);
}

// ════════════════════════════════════════════════════════════════════════════
// 排队 / 落点判据（SA-0034 的判据在新符号上的重做）
// ════════════════════════════════════════════════════════════════════════════

// memset2D / memset3D 的**落点判据**（确定性，不依赖耗时门槛）：
//   大操作（128 MB）后立刻 cudaStreamQuery(per-thread)：
//     `_ptsz`(0) 的操作落在 per-thread → 600（操作还排在后面，没做完）；
//     基名(0) 的操作落在 legacy → per-thread 上没有它 → 0。
//   （cudaStreamQuery 对 per-thread 是**流局部**的 —— 实测 legacy 上的活
//     不影响 per-thread 的查询结果；对 legacy 是上下文全局的 —— 所以这里
//     只查 per-thread，不拿 legacy 的查询当反证。）
TEST(AsyncPtszPeer, Memset2DAsyncPtszLandsOnPerThreadNotLegacy) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  Memset2DAsyncFn ptsz = ProductSymbol<Memset2DAsyncFn>("cudaMemset2DAsync_ptsz");
  Memset2DAsyncFn base = ProductSymbol<Memset2DAsyncFn>("cudaMemset2DAsync");
  ASSERT_TRUE(ptsz != nullptr && base != nullptr);

  const size_t width = 16384;
  const size_t height = 8192;  // 128 MB —— 毫秒级操作，查询时必然还没做完。
  void* buffer = DevAlloc(width * height);
  if (buffer == nullptr) SKIP_TEST("cudaMalloc 128MB 失败");

  // 清场：两条流都排空。
  SyncStream(cudaStreamLegacy);
  SyncStream(cudaStreamPerThread);

  // ① `_ptsz`(0) → 操作落在 per-thread → 查询 per-thread = 600。
  EXPECT_EQ(static_cast<int>(ptsz(buffer, width, 0x5A, width, height, 0)), 0);
  EXPECT_EQ(QueryStream(cudaStreamPerThread), kNotReady);
  SyncStream(cudaStreamPerThread);

  // ② 基名(0) → 操作落在 legacy → per-thread 上没有它 → 查询 = 0。
  SyncStream(cudaStreamLegacy);
  SyncStream(cudaStreamPerThread);
  EXPECT_EQ(static_cast<int>(base(buffer, width, 0x5A, width, height, 0)), 0);
  EXPECT_EQ(QueryStream(cudaStreamPerThread), 0);
  SyncStream(cudaStreamLegacy);

  const OfficialHelpers& helpers = Official();
  helpers.free_fn(buffer);
}

TEST(AsyncPtszPeer, Memset3DAsyncPtszLandsOnPerThreadNotLegacy) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  Memset3DAsyncFn ptsz = ProductSymbol<Memset3DAsyncFn>("cudaMemset3DAsync_ptsz");
  Memset3DAsyncFn base = ProductSymbol<Memset3DAsyncFn>("cudaMemset3DAsync");
  ASSERT_TRUE(ptsz != nullptr && base != nullptr);

  const size_t width = 16384;
  const size_t height = 8;
  const size_t depth = 1024;  // 128 MB
  void* buffer = DevAlloc(width * height * depth);
  if (buffer == nullptr) SKIP_TEST("cudaMalloc 128MB 失败");

  SyncStream(cudaStreamLegacy);
  SyncStream(cudaStreamPerThread);

  const cudaPitchedPtr pp = MakePitched(buffer, width, width, height);
  const cudaExtent extent = MakeExtent(width, height, depth);
  EXPECT_EQ(static_cast<int>(ptsz(pp, 0x5A, extent, 0)), 0);
  EXPECT_EQ(QueryStream(cudaStreamPerThread), kNotReady);
  SyncStream(cudaStreamPerThread);

  SyncStream(cudaStreamLegacy);
  SyncStream(cudaStreamPerThread);
  EXPECT_EQ(static_cast<int>(base(pp, 0x5A, extent, 0)), 0);
  EXPECT_EQ(QueryStream(cudaStreamPerThread), 0);
  SyncStream(cudaStreamLegacy);

  const OfficialHelpers& helpers = Official();
  helpers.free_fn(buffer);
}

// ── 为什么 mempool 三件套**没有**排队判据测试（重要结论，如实记录）──────────
//
// SA-0034 的排队判据是「legacy 流上有慢活时，基名被阻塞、`_ptsz` 不被阻塞」。
// 它的前提是**被测调用本身会等流上的活**（SA-0034 测的是同步的 cudaMemcpy）。
// 但 cudaMallocAsync / cudaFreeAsync / cudaMallocFromPoolAsync 是**异步入队**
// 操作：调用把操作排进流就立即返回，**本身不等**流上已有的活。
//
// 早先探针（独立进程）看到「基名 14~26 ms、`_ptsz` 0.6 ms」曾误读成
// 「基名被 legacy 自旋拖住」。本批用判别探针（sa0050_probe5，全新进程）推翻
// 了这个读法：
//     模式                官方        我们
//     首次分配·无自旋     22.13 ms    15.18 ms
//     首次分配·有自旋     13.77 ms    28.88 ms
//     预热后·有自旋       0.31 ms     0.43 ms
//   → 那 ~12~28 ms 是**首次分配的池/VA 初始化**（一次性成本），**与自旋无关**
//     （有无自旋都差不多；预热后带自旋只要 0.3 ms）。自旋**不阻塞**任何一侧。
//   → 「基名被阻塞、`_ptsz` 不被阻塞」对这三个异步符号**不成立**（两侧都不阻塞）。
//
// 那 mempool `_ptsz` 的翻译靠什么保证？三条，都是确定性的：
//   ① 计数钩子（LocalCounterProvesSelfImplementedPath 调了三个 `_ptsz`）→
//      走的是我们的本地路径；
//   ② 与官方逐项同码（MallocAsyncPtszErrorPathsMatchOfficial /
//      FreeAsyncPtszMatchesOfficial / MallocFromPoolAsyncPtszMatchesOfficial，
//      含 size=0 短路、NULL 出参、NULL 池等全部错误路径）；
//   ③ 翻译是**同一个** `TranslateDefaultStream` + `DispatchPtsz`（与 memset2D/3D
//      逐字相同），而 memset2D/3D 的「落在 per-thread」已由确定性的**落点判据**
//      （大操作后 cudaStreamQuery(per-thread)）证明 → mempool `_ptsz` 的翻译
//      由共享机制 + ①② 覆盖。
//
// ⚠ to/fromArray 的排队判据同样**不可测**：可分页主机内存 → 官方先做一次内部
//   流同步（SA-0034 §【3】同一现象）→ 基名与 `_ptsz` 都被拖住、耗时相同 →
//   无区分度。翻译路径与 memset2D 逐字相同，落点已由 memset2D/3D 覆盖。
// ⚠ 符号拷贝的排队判据**无对象**：纯 g++ 造不出合法 device symbol → 调用立刻
//   回错误码，根本不排进流。翻译由计数钩子 + 全流形态同码覆盖。

