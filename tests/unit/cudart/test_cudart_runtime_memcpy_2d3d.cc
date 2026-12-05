// OpenCuda · 单元测试 · libcudart「2D/3D 拷贝」这一族（12 个符号）
//
// 任务：T-m7-runtime-memcpy-2d3d · SA-0032
//
// ── 这一批在验证什么 ─────────────────────────────────────────────────────────
//
// 这一族**只搬字节**，没有数值误差 → 验收判据是**字节级相等（含 padding）**。
//
// ── 验证策略：「同一进程、官方那侧 / 我们那侧、并排比对」 ────────────────────
//
// 对每一个符号：
//   * 从**产物**（我们那份）dlsym 取一份；
//   * 从**改名副本**（官方那份）dlsym 取一份；
//   * 在**同一个进程**里对**两块独立的缓冲区**各做一次 → 比对：
//       - 返回值（必须**完全相等**）；
//       - 目标缓冲区的**每一个字节**（含行间 padding）。
//
// ⚠ **为什么要用「可辨识 pattern」**：如果只拷了首行、或没拷 padding，
//   用全 0 的缓冲区就看不出差别 → 必须用 `buf[i] = (unsigned char)(i*31+7)`
//   这种每个字节都不同的 pattern。
//
// ⚠ **为什么要两块独立缓冲区**：两块缓冲区在拷贝前被填成**完全相同**的内容
//   （含 padding 处的哨兵字节）→ 拷贝后逐字节比对，任何「少拷 / 多拷 /
//   位置错位」都会被抓出来。
//
// ── 前置条件 ────────────────────────────────────────────────────────────────
//
// 改名副本没准备好 → SKIP（不是失败）；理由同 cudart_test_support.h。

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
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

// ── 这 12 个符号的函数指针类型（**显式**写，不用 decltype） ─────────────────
using Memcpy2DFn = cudaError_t (*)(void*, size_t, const void*, size_t, size_t, size_t,
                                   cudaMemcpyKind);
using Memcpy2DAsyncFn = cudaError_t (*)(void*, size_t, const void*, size_t, size_t, size_t,
                                        cudaMemcpyKind, cudaStream_t);
using Memcpy2DFromArrayFn = cudaError_t (*)(void*, size_t, cudaArray_const_t, size_t, size_t,
                                            size_t, size_t, cudaMemcpyKind);
using Memcpy2DFromArrayAsyncFn = cudaError_t (*)(void*, size_t, cudaArray_const_t, size_t,
                                                 size_t, size_t, size_t, cudaMemcpyKind,
                                                 cudaStream_t);
using Memcpy2DToArrayFn = cudaError_t (*)(cudaArray_t, size_t, size_t, const void*, size_t,
                                          size_t, size_t, cudaMemcpyKind);
using Memcpy2DToArrayAsyncFn = cudaError_t (*)(cudaArray_t, size_t, size_t, const void*,
                                                size_t, size_t, size_t, cudaMemcpyKind,
                                                cudaStream_t);
using Memcpy2DArrayToArrayFn = cudaError_t (*)(cudaArray_t, size_t, size_t, cudaArray_const_t,
                                                size_t, size_t, size_t, size_t, cudaMemcpyKind);
using Memcpy3DFn = cudaError_t (*)(const cudaMemcpy3DParms*);
using Memcpy3DAsyncFn = cudaError_t (*)(const cudaMemcpy3DParms*, cudaStream_t);
using Memcpy3DBatchAsyncFn = cudaError_t (*)(size_t, cudaMemcpy3DBatchOp*, unsigned long long,
                                             cudaStream_t);
using Memcpy3DPeerFn = cudaError_t (*)(const cudaMemcpy3DPeerParms*);
using Memcpy3DPeerAsyncFn = cudaError_t (*)(const cudaMemcpy3DPeerParms*, cudaStream_t);
using LocalCountFn = unsigned long long (*)(void);

// 官方侧的常用辅助（从改名副本取）。
using MallocFn = cudaError_t (*)(void**, size_t);
using MallocPitchFn = cudaError_t (*)(void**, size_t*, size_t, size_t);
using MemsetFn = cudaError_t (*)(void*, int, size_t);
using MemcpyFn = cudaError_t (*)(void*, const void*, size_t, cudaMemcpyKind);
using FreeFn = cudaError_t (*)(void*);
using Malloc3DFn = cudaError_t (*)(cudaPitchedPtr*, cudaExtent);
using MallocArrayFn = cudaError_t (*)(cudaArray_t*, const cudaChannelFormatDesc*, size_t,
                                      size_t, unsigned int);
using FreeArrayFn = cudaError_t (*)(cudaArray_t);
using StreamCreateFn = cudaError_t (*)(cudaStream_t*);
using StreamDestroyFn = cudaError_t (*)(cudaStream_t);
using StreamSyncFn = cudaError_t (*)(cudaStream_t);
using ArrayGetInfoFn = cudaError_t (*)(cudaChannelFormatDesc*, cudaExtent*, unsigned int*,
                                       cudaArray_t);
using SetDeviceFn = cudaError_t (*)(int);
using GetLastErrorFn = cudaError_t (*)(void);
using MemcpyEventCreateFn = cudaError_t (*)(cudaEvent_t*);
using MemcpyEventDestroyFn = cudaError_t (*)(cudaEvent_t);

// 这 12 个符号（产物级检查用）。
const char* const kTwelveSymbols[] = {
    "cudaMemcpy2D",
    "cudaMemcpy2DAsync",
    "cudaMemcpy2DFromArray",
    "cudaMemcpy2DFromArrayAsync",
    "cudaMemcpy2DToArray",
    "cudaMemcpy2DToArrayAsync",
    "cudaMemcpy2DArrayToArray",
    "cudaMemcpy3D",
    "cudaMemcpy3DAsync",
    "cudaMemcpy3DBatchAsync",
    "cudaMemcpy3DPeer",
    "cudaMemcpy3DPeerAsync",
};

// 官方实测（2026-12-03，CUDA 13.0）的行为常量。
constexpr int kInvalidValue = 1;             // cudaErrorInvalidValue
constexpr int kInvalidPitchValue = 12;        // cudaErrorInvalidPitchValue
constexpr int kInvalidMemcpyDirection = 21;   // cudaErrorInvalidMemcpyDirection
constexpr int kInvalidResourceHandle = 400;   // cudaErrorInvalidResourceHandle
constexpr int kInvalidDevice = 101;           // cudaErrorInvalidDevice

// ── 官方侧的辅助函数（都从改名副本取） ────────────────────────────────────
struct OfficialHelpers {
  MallocFn malloc_fn = nullptr;
  MallocPitchFn malloc_pitch_fn = nullptr;
  MemsetFn memset_fn = nullptr;
  MemcpyFn memcpy_fn = nullptr;
  FreeFn free_fn = nullptr;
  Malloc3DFn malloc3d_fn = nullptr;
  MallocArrayFn malloc_array_fn = nullptr;
  FreeArrayFn free_array_fn = nullptr;
  StreamCreateFn stream_create_fn = nullptr;
  StreamDestroyFn stream_destroy_fn = nullptr;
  StreamSyncFn stream_sync_fn = nullptr;
  ArrayGetInfoFn array_get_info_fn = nullptr;
  SetDeviceFn set_device_fn = nullptr;
  GetLastErrorFn get_last_error_fn = nullptr;
  bool ok = false;
};

const OfficialHelpers& Official() {
  static OfficialHelpers helpers;
  static bool tried = false;
  if (!tried) {
    tried = true;
    helpers.malloc_fn = OfficialSymbol<MallocFn>("cudaMalloc");
    helpers.malloc_pitch_fn = OfficialSymbol<MallocPitchFn>("cudaMallocPitch");
    helpers.memset_fn = OfficialSymbol<MemsetFn>("cudaMemset");
    helpers.memcpy_fn = OfficialSymbol<MemcpyFn>("cudaMemcpy");
    helpers.free_fn = OfficialSymbol<FreeFn>("cudaFree");
    helpers.malloc3d_fn = OfficialSymbol<Malloc3DFn>("cudaMalloc3D");
    helpers.malloc_array_fn = OfficialSymbol<MallocArrayFn>("cudaMallocArray");
    helpers.free_array_fn = OfficialSymbol<FreeArrayFn>("cudaFreeArray");
    helpers.stream_create_fn = OfficialSymbol<StreamCreateFn>("cudaStreamCreate");
    helpers.stream_destroy_fn = OfficialSymbol<StreamDestroyFn>("cudaStreamDestroy");
    helpers.stream_sync_fn = OfficialSymbol<StreamSyncFn>("cudaStreamSynchronize");
    helpers.array_get_info_fn = OfficialSymbol<ArrayGetInfoFn>("cudaArrayGetInfo");
    helpers.set_device_fn = OfficialSymbol<SetDeviceFn>("cudaSetDevice");
    helpers.get_last_error_fn = OfficialSymbol<GetLastErrorFn>("cudaGetLastError");
    helpers.ok = helpers.malloc_fn != nullptr && helpers.malloc_pitch_fn != nullptr &&
                 helpers.memset_fn != nullptr && helpers.memcpy_fn != nullptr &&
                 helpers.free_fn != nullptr && helpers.malloc3d_fn != nullptr &&
                 helpers.malloc_array_fn != nullptr && helpers.free_array_fn != nullptr &&
                 helpers.stream_create_fn != nullptr && helpers.stream_destroy_fn != nullptr &&
                 helpers.stream_sync_fn != nullptr && helpers.array_get_info_fn != nullptr &&
                 helpers.set_device_fn != nullptr && helpers.get_last_error_fn != nullptr;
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

// 把两块设备缓冲区填成**完全相同**的内容（padding 处也填）。
bool FillDevicePair(void* first, void* second, size_t count, unsigned char seed) {
  const OfficialHelpers& helpers = Official();
  if (helpers.memset_fn(first, 0xCD, count) != cudaSuccess) {
    return false;
  }
  if (helpers.memset_fn(second, 0xCD, count) != cudaSuccess) {
    return false;
  }
  std::vector<unsigned char> pattern(count, 0);
  FillPattern(pattern.data(), count, seed);
  if (helpers.memcpy_fn(first, pattern.data(), count, cudaMemcpyHostToDevice) != cudaSuccess) {
    return false;
  }
  if (helpers.memcpy_fn(second, pattern.data(), count, cudaMemcpyHostToDevice) != cudaSuccess) {
    return false;
  }
  return true;
}

// 把设备缓冲区读回宿主内存。
bool ReadBack(const void* device, void* host, size_t count) {
  const OfficialHelpers& helpers = Official();
  return helpers.memcpy_fn(host, device, count, cudaMemcpyDeviceToHost) == cudaSuccess;
}

// 逐字节比对两块设备缓冲区（**含 padding**）。
// 返回不同的字节数（0 = 完全一致）。
size_t CompareDeviceBuffers(const void* first, const void* second, size_t count) {
  std::vector<unsigned char> a(count, 0);
  std::vector<unsigned char> b(count, 0);
  if (!ReadBack(first, a.data(), count) || !ReadBack(second, b.data(), count)) {
    return static_cast<size_t>(-1);
  }
  size_t differences = 0;
  for (size_t i = 0; i < count; ++i) {
    if (a[i] != b[i]) {
      ++differences;
    }
  }
  return differences;
}

// 逐字节比对两块 array（通过 FromArray 读回；**含 padding 语义**）。
size_t CompareArrays(cudaArray_t first, cudaArray_t second, size_t row_bytes, size_t rows,
                     size_t columns) {
  std::vector<unsigned char> a(row_bytes * rows, 0);
  std::vector<unsigned char> b(row_bytes * rows, 0);
  const OfficialHelpers& helpers = Official();
  Memcpy2DFromArrayFn from_array =
      OfficialSymbol<Memcpy2DFromArrayFn>("cudaMemcpy2DFromArray");
  if (from_array == nullptr) {
    return static_cast<size_t>(-1);
  }
  if (from_array(a.data(), row_bytes, first, 0, 0, columns, rows, cudaMemcpyDeviceToHost) !=
      cudaSuccess) {
    return static_cast<size_t>(-1);
  }
  if (from_array(b.data(), row_bytes, second, 0, 0, columns, rows, cudaMemcpyDeviceToHost) !=
      cudaSuccess) {
    return static_cast<size_t>(-1);
  }
  (void)helpers;
  size_t differences = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] != b[i]) {
      ++differences;
    }
  }
  return differences;
}

// array 的元素大小（字节）—— 用于验证「extent 以数组元素为单位」这条规则。
size_t ArrayElementSize(cudaArray_t array) {
  const OfficialHelpers& helpers = Official();
  cudaChannelFormatDesc desc = {};
  cudaExtent extent = {};
  unsigned int flags = 0;
  if (helpers.array_get_info_fn(&desc, &extent, &flags, array) != cudaSuccess) {
    return 0;
  }
  const unsigned long long bits = static_cast<unsigned long long>(desc.x == 0 ? 1 : desc.x) *
                                 static_cast<unsigned long long>(desc.y == 0 ? 1 : desc.y) *
                                 static_cast<unsigned long long>(desc.z == 0 ? 1 : desc.z) *
                                 static_cast<unsigned long long>(desc.w == 0 ? 1 : desc.w);
  return static_cast<size_t>(bits / 8);
}

// ── array 的清零与读回（ISSUE-0006 / SA-0057）───────────────────────────────
//
// ⚠️ **不能用 cudaMemset 给 array 清零**：array 句柄不是线性设备指针，官方
//   cudaMemset 对它返回 1（cudaErrorInvalidValue；SA-0051 探针 Z.debug.memsetarray
//   实测：官方=1 我们=1）→ 忽略返回值时「清零」**静默失效**，后续断言在
//   未初始化的 array 内存上跑（ISSUE-0006 的原始缺陷）。
// → array 的清零/填充一律用**官方 cudaMemcpy2DToArray 全幅写 0**（拷贝 API），
//   与本文件 ZeroDimension 用例的 FillArray、Memcpy3D float 用例的填 0、
//   SA-0040 的 1D 填 0 同一手法；返回值**必须检查**（原缺陷正是「调了不查」）。
bool ClearArray(cudaArray_t array, size_t row_bytes, size_t rows) {
  Memcpy2DToArrayFn to_array = OfficialSymbol<Memcpy2DToArrayFn>("cudaMemcpy2DToArray");
  if (to_array == nullptr) {
    return false;
  }
  std::vector<unsigned char> zeros(row_bytes * rows, 0);
  return to_array(array, 0, 0, zeros.data(), row_bytes, row_bytes, rows,
                  cudaMemcpyHostToDevice) == cudaSuccess;
}

// 把整个 array 读回并数非零字节（**读回证明**清零真的生效）。
// 读回用官方 cudaMemcpy2DFromArray —— 验的是「array 的内容本身」，
// 不是我们自己的读回路径。返回 = 非零字节数；-1 = 读回失败。
long CountNonZeroBytes(cudaArray_t array, size_t row_bytes, size_t rows) {
  Memcpy2DFromArrayFn from_array = OfficialSymbol<Memcpy2DFromArrayFn>("cudaMemcpy2DFromArray");
  if (from_array == nullptr) {
    return -1;
  }
  std::vector<unsigned char> back(row_bytes * rows, 0xFF);
  if (from_array(back.data(), row_bytes, array, 0, 0, row_bytes, rows,
                  cudaMemcpyDeviceToHost) != cudaSuccess) {
    return -1;
  }
  long nonzero = 0;
  for (unsigned char byte : back) {
    if (byte != 0) {
      ++nonzero;
    }
  }
  return nonzero;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 产物级：这 12 个符号必须是【强定义】（T），不是弱桩（W）
// ════════════════════════════════════════════════════════════════════════════

TEST(RuntimeMemcpy2D3D, ProductExportsTwelveStrongDefinitions) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  for (const char* symbol : kTwelveSymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == opencuda::cublas_test::SymbolBinding::kGlobal);
  }
}

// ── 产物**不得**在链接期引用驱动 API ───────────────────────────────────────
//
// 判据：产物的 .dynsym 里**不能**出现任何 cuMemcpy* 的 UND（未定义）条目。
TEST(RuntimeMemcpy2D3D, ProductHasNoLinkTimeDriverDependency) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  const char* const driver_symbols[] = {
      "cuMemcpy2D",       "cuMemcpy2D_v2",     "cuMemcpy2DAsync",    "cuMemcpy2DAsync_v2",
      "cuMemcpy3D",       "cuMemcpy3D_v2",     "cuMemcpy3DAsync",    "cuMemcpy3DAsync_v2",
      "cuMemcpy3DPeer",   "cuMemcpy3DPeerAsync",
      "cuMemcpy3DBatchAsync", "cuMemcpy3DBatchAsync_v2",
      "cuPointerGetAttribute", "cuDevicePrimaryCtxRetain",
  };
  for (const char* symbol : driver_symbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_FALSE(info.defined);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// cudaMemcpy2D：字节级相等 + 错误码完全一致
// ════════════════════════════════════════════════════════════════════════════

// ── 正常路径：多组 (w / h / pitch / kind) 的字节级比对 ─────────────────────
//
// 判据：目标缓冲区**逐字节相等**（含行间 padding）。
TEST(RuntimeMemcpy2D3D, Memcpy2DBytesMatchOfficialExactly) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备（转发链路跑不起来）");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  Memcpy2DFn ours = ProductSymbol<Memcpy2DFn>("cudaMemcpy2D");
  Memcpy2DFn official = OfficialSymbol<Memcpy2DFn>("cudaMemcpy2D");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();

  struct Case {
    size_t width;
    size_t height;
    size_t pitch_padding;
    cudaMemcpyKind kind;
  };
  const Case cases[] = {
      {64, 4, 0, cudaMemcpyHostToDevice},
      {64, 4, 32, cudaMemcpyHostToDevice},
      {64, 4, 32, cudaMemcpyDeviceToHost},
      {64, 4, 32, cudaMemcpyDeviceToDevice},
      {64, 4, 32, cudaMemcpyHostToHost},
      {64, 4, 32, cudaMemcpyDefault},
      {1, 1, 0, cudaMemcpyHostToDevice},
      {255, 7, 17, cudaMemcpyHostToDevice},
      {64, 4, 32, cudaMemcpyDeviceToHost},
  };

  for (const Case& c : cases) {
    const size_t pitch = c.width + c.pitch_padding;
    const size_t total = pitch * c.height;

    // 源：宿主缓冲区（pattern）。
    std::vector<unsigned char> host_src(total, 0);
    FillPattern(host_src.data(), total, 11);
    // device→host 的源：设备缓冲区。
    void* device_src = nullptr;
    if (helpers.malloc_fn(&device_src, total) != cudaSuccess) {
      SKIP_TEST("cudaMalloc 失败");
    }
    std::vector<unsigned char> pattern(total, 0);
    FillPattern(pattern.data(), total, 23);
    helpers.memcpy_fn(device_src, pattern.data(), total, cudaMemcpyHostToDevice);

    // 两个目标缓冲区：拷贝前内容完全相同。
    void* our_dst = nullptr;
    void* official_dst = nullptr;
    if (helpers.malloc_fn(&our_dst, total) != cudaSuccess ||
        helpers.malloc_fn(&official_dst, total) != cudaSuccess) {
      SKIP_TEST("cudaMalloc 失败");
    }
    if (!FillDevicePair(our_dst, official_dst, total, 5)) {
      SKIP_TEST("填充目标缓冲区失败");
    }

    const void* src = (c.kind == cudaMemcpyDeviceToHost || c.kind == cudaMemcpyDeviceToDevice)
                          ? device_src
                          : host_src.data();
    void* our_target = (c.kind == cudaMemcpyDeviceToHost) ? our_dst : our_dst;
    void* official_target = (c.kind == cudaMemcpyDeviceToHost) ? official_dst : official_dst;

    const cudaError_t our_rc =
        ours(our_target, pitch, src, pitch, c.width, c.height, c.kind);
    const cudaError_t official_rc =
        official(official_target, pitch, src, pitch, c.width, c.height, c.kind);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), 0);

    const size_t differences = CompareDeviceBuffers(our_dst, official_dst, total);
    EXPECT_EQ(differences, static_cast<size_t>(0));

    helpers.free_fn(our_dst);
    helpers.free_fn(official_dst);
    helpers.free_fn(device_src);
  }
}

// ── 错误路径：错误码必须与官方**完全一致** ─────────────────────────────────
TEST(RuntimeMemcpy2D3D, Memcpy2DErrorPathsMatchOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  Memcpy2DFn ours = ProductSymbol<Memcpy2DFn>("cudaMemcpy2D");
  Memcpy2DFn official = OfficialSymbol<Memcpy2DFn>("cudaMemcpy2D");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  const size_t width = 64;
  const size_t height = 4;
  const size_t pitch = 96;
  const size_t total = pitch * height;

  void* device = nullptr;
  if (helpers.malloc_fn(&device, total) != cudaSuccess) {
    SKIP_TEST("cudaMalloc 失败");
  }
  std::vector<unsigned char> host(total, 0);
  FillPattern(host.data(), total, 7);

  struct Case {
    const char* tag;
    void* dst;
    size_t dpitch;
    const void* src;
    size_t spitch;
    size_t width;
    size_t height;
    cudaMemcpyKind kind;
  };
  const Case cases[] = {
      {"dst=NULL", nullptr, pitch, host.data(), pitch, width, height, cudaMemcpyHostToDevice},
      {"src=NULL", device, pitch, nullptr, pitch, width, height, cudaMemcpyHostToDevice},
      {"dpitch<width", device, 8, host.data(), pitch, width, height, cudaMemcpyHostToDevice},
      {"spitch<width", device, pitch, host.data(), 8, width, height, cudaMemcpyHostToDevice},
      {"width=0", device, pitch, host.data(), pitch, 0, height, cudaMemcpyHostToDevice},
      {"height=0", device, pitch, host.data(), pitch, width, 0, cudaMemcpyHostToDevice},
      {"width=0,height=0", device, pitch, host.data(), pitch, 0, 0, cudaMemcpyHostToDevice},
      {"kind=5", device, pitch, host.data(), pitch, width, height, static_cast<cudaMemcpyKind>(5)},
      {"kind=99", device, pitch, host.data(), pitch, width, height,
       static_cast<cudaMemcpyKind>(99)},
      {"kind=-1", device, pitch, host.data(), pitch, width, height,
       static_cast<cudaMemcpyKind>(-1)},
      {"kind=D2H 但源是宿主内存", device, pitch, host.data(), pitch, width, height,
       cudaMemcpyDeviceToHost},
      {"kind=H2D 但目的是宿主内存", host.data(), pitch, device, pitch, width, height,
       cudaMemcpyHostToDevice},
  };

  for (const Case& c : cases) {
    const cudaError_t our_rc = ours(c.dst, c.dpitch, c.src, c.spitch, c.width, c.height, c.kind);
    const cudaError_t official_rc =
        official(c.dst, c.dpitch, c.src, c.spitch, c.width, c.height, c.kind);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
  }
  // 至少有一条要命中「kind 越界 → 21」，证明用例真的走到了那条分支。
  {
    const cudaError_t rc =
        ours(device, pitch, host.data(), pitch, width, height, static_cast<cudaMemcpyKind>(99));
    EXPECT_EQ(static_cast<int>(rc), kInvalidMemcpyDirection);
  }
  helpers.free_fn(device);
}

// ── cudaMemcpy2DAsync：字节级相等（用真实流） ─────────────────────────────
TEST(RuntimeMemcpy2D3D, Memcpy2DAsyncBytesMatchOfficialExactly) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  Memcpy2DAsyncFn ours = ProductSymbol<Memcpy2DAsyncFn>("cudaMemcpy2DAsync");
  Memcpy2DAsyncFn official = OfficialSymbol<Memcpy2DAsyncFn>("cudaMemcpy2DAsync");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  cudaStream_t stream = nullptr;
  if (helpers.stream_create_fn(&stream) != cudaSuccess) {
    SKIP_TEST("cudaStreamCreate 失败");
  }

  const size_t width = 64;
  const size_t height = 4;
  const size_t pitch = 96;
  const size_t total = pitch * height;
  std::vector<unsigned char> host(total, 0);
  FillPattern(host.data(), total, 17);

  void* our_dst = nullptr;
  void* official_dst = nullptr;
  if (helpers.malloc_fn(&our_dst, total) != cudaSuccess ||
      helpers.malloc_fn(&official_dst, total) != cudaSuccess) {
    SKIP_TEST("cudaMalloc 失败");
  }
  if (!FillDevicePair(our_dst, official_dst, total, 3)) {
    SKIP_TEST("填充目标缓冲区失败");
  }

  const cudaError_t our_rc = ours(our_dst, pitch, host.data(), pitch, width, height,
                                   cudaMemcpyHostToDevice, stream);
  const cudaError_t official_rc = official(official_dst, pitch, host.data(), pitch, width,
                                           height, cudaMemcpyHostToDevice, stream);
  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
  EXPECT_EQ(static_cast<int>(our_rc), 0);
  helpers.stream_sync_fn(stream);

  EXPECT_EQ(CompareDeviceBuffers(our_dst, official_dst, total), static_cast<size_t>(0));

  helpers.free_fn(our_dst);
  helpers.free_fn(official_dst);
  helpers.stream_destroy_fn(stream);
}

// ════════════════════════════════════════════════════════════════════════════
// array 变体
// ════════════════════════════════════════════════════════════════════════════

// ── cudaMemcpy2DToArray / FromArray / ArrayToArray：字节级相等 ──────────────
//
// ⚠ width / wOffset 的单位是**字节**（官方文档 "columns in bytes"），
//   hOffset / height 的单位是**行**。
TEST(RuntimeMemcpy2D3D, Memcpy2DArrayVariantsMatchOfficialExactly) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  Memcpy2DToArrayFn our_to = ProductSymbol<Memcpy2DToArrayFn>("cudaMemcpy2DToArray");
  Memcpy2DToArrayFn official_to = OfficialSymbol<Memcpy2DToArrayFn>("cudaMemcpy2DToArray");
  Memcpy2DFromArrayFn our_from =
      ProductSymbol<Memcpy2DFromArrayFn>("cudaMemcpy2DFromArray");
  Memcpy2DFromArrayFn official_from =
      OfficialSymbol<Memcpy2DFromArrayFn>("cudaMemcpy2DFromArray");
  Memcpy2DArrayToArrayFn our_a2a =
      ProductSymbol<Memcpy2DArrayToArrayFn>("cudaMemcpy2DArrayToArray");
  Memcpy2DArrayToArrayFn official_a2a =
      OfficialSymbol<Memcpy2DArrayToArrayFn>("cudaMemcpy2DArrayToArray");
  ASSERT_TRUE(our_to != nullptr);
  ASSERT_TRUE(official_to != nullptr);
  ASSERT_TRUE(our_from != nullptr);
  ASSERT_TRUE(official_from != nullptr);
  ASSERT_TRUE(our_a2a != nullptr);
  ASSERT_TRUE(official_a2a != nullptr);

  const OfficialHelpers& helpers = Official();

  cudaChannelFormatDesc desc = {};
  desc.x = 8;
  desc.f = cudaChannelFormatKindSigned;
  cudaArray_t our_array = nullptr;
  cudaArray_t official_array = nullptr;
  cudaArray_t our_array2 = nullptr;
  cudaArray_t official_array2 = nullptr;
  if (helpers.malloc_array_fn(&our_array, &desc, 64, 16, 0) != cudaSuccess ||
      helpers.malloc_array_fn(&official_array, &desc, 64, 16, 0) != cudaSuccess ||
      helpers.malloc_array_fn(&our_array2, &desc, 64, 16, 0) != cudaSuccess ||
      helpers.malloc_array_fn(&official_array2, &desc, 64, 16, 0) != cudaSuccess) {
    SKIP_TEST("cudaMallocArray 失败");
  }

  const size_t row_bytes = 64;  // 1 字节元素 → 64 元素 = 64 字节
  const size_t rows = 16;
  std::vector<unsigned char> host(row_bytes * rows, 0);
  FillPattern(host.data(), host.size(), 29);

  // ⚠️ **array 的内存不保证是零，而且驱动会复用已释放的 array**（SA-0034 实测踩到）：
  //    别的用例往 array 写过 pattern 再释放 → 驱动把那块内存复用给我们 →
  //    我们与官方拿到的是**两份内容不同**的旧数据 → 比对整个 array 时失败（实测差 669 字节）。
  // → 分配后**立刻清零**（让「没被拷贝覆盖」的区域两边都是 0），
  //   释放前**再清零**（不给后来者留脏数据）。
  // ⚠️ ISSUE-0006（SA-0057）：清零必须用**官方 ToArray 全幅写 0**（ClearArray）——
  //   原来这里用 `cudaMemset(array, 0, n)`，它对 array 句柄返回 1（不是线性设备
  //   指针）且返回值被忽略 → 清零从未生效，本用例的断言一直在脏数据上跑。
  //   现在清零后**逐个读回验证全 0**（CountNonZeroBytes == 0）：手段再失效用例会直接红。
  for (cudaArray_t a : {our_array, official_array, our_array2, official_array2}) {
    ASSERT_TRUE(ClearArray(a, row_bytes, rows));
    EXPECT_EQ(CountNonZeroBytes(a, row_bytes, rows), 0L);
  }

  // ① ToArray：宿主 → array
  {
    const size_t width = 16;   // 字节
    const size_t height = 8;   // 行
    const size_t w_offset = 4; // 字节
    const size_t h_offset = 2; // 行
    const cudaError_t our_rc = our_to(our_array, w_offset, h_offset, host.data(), row_bytes,
                                      width, height, cudaMemcpyHostToDevice);
    const cudaError_t official_rc = official_to(official_array, w_offset, h_offset,
                                                host.data(), row_bytes, width, height,
                                                cudaMemcpyHostToDevice);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), 0);
    EXPECT_EQ(CompareArrays(our_array, official_array, row_bytes, rows, row_bytes),
              static_cast<size_t>(0));
  }
  // ② FromArray：array → 宿主
  {
    const size_t width = 16;
    const size_t height = 8;
    const size_t w_offset = 8;
    const size_t h_offset = 1;
    std::vector<unsigned char> our_out(row_bytes * rows, 0);
    std::vector<unsigned char> official_out(row_bytes * rows, 0);
    const cudaError_t our_rc = our_from(our_out.data(), row_bytes, our_array, w_offset,
                                        h_offset, width, height, cudaMemcpyDeviceToHost);
    const cudaError_t official_rc = official_from(official_out.data(), row_bytes, official_array,
                                                 w_offset, h_offset, width, height,
                                                 cudaMemcpyDeviceToHost);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), 0);
    bool same = true;
    for (size_t i = 0; i < our_out.size(); ++i) {
      if (our_out[i] != official_out[i]) {
        same = false;
      }
    }
    EXPECT_TRUE(same);
  }
  // ③ ArrayToArray：array → array
  {
    const size_t width = 32;
    const size_t height = 4;
    const cudaError_t our_rc = our_a2a(our_array2, 0, 0, our_array, 0, 0, width, height,
                                       cudaMemcpyDeviceToDevice);
    const cudaError_t official_rc = official_a2a(official_array2, 0, 0, official_array, 0, 0,
                                                 width, height, cudaMemcpyDeviceToDevice);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), 0);
    EXPECT_EQ(CompareArrays(our_array2, official_array2, row_bytes, rows, row_bytes),
              static_cast<size_t>(0));
  }

  // 释放前清零（不给后来者留脏数据；上面注释承诺了这一步，原代码缺失，SA-0057 补上）。
  for (cudaArray_t a : {our_array, official_array, our_array2, official_array2}) {
    ASSERT_TRUE(ClearArray(a, row_bytes, rows));
  }
  helpers.free_array_fn(our_array);
  helpers.free_array_fn(official_array);
  helpers.free_array_fn(our_array2);
  helpers.free_array_fn(official_array2);
}

// ── array 变体的错误路径 ───────────────────────────────────────────────────
TEST(RuntimeMemcpy2D3D, Memcpy2DArrayErrorPathsMatchOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  Memcpy2DToArrayFn our_to = ProductSymbol<Memcpy2DToArrayFn>("cudaMemcpy2DToArray");
  Memcpy2DToArrayFn official_to = OfficialSymbol<Memcpy2DToArrayFn>("cudaMemcpy2DToArray");
  Memcpy2DFromArrayFn our_from =
      ProductSymbol<Memcpy2DFromArrayFn>("cudaMemcpy2DFromArray");
  Memcpy2DFromArrayFn official_from =
      OfficialSymbol<Memcpy2DFromArrayFn>("cudaMemcpy2DFromArray");
  Memcpy2DArrayToArrayFn our_a2a =
      ProductSymbol<Memcpy2DArrayToArrayFn>("cudaMemcpy2DArrayToArray");
  Memcpy2DArrayToArrayFn official_a2a =
      OfficialSymbol<Memcpy2DArrayToArrayFn>("cudaMemcpy2DArrayToArray");
  ASSERT_TRUE(our_to != nullptr);
  ASSERT_TRUE(official_to != nullptr);
  ASSERT_TRUE(our_from != nullptr);
  ASSERT_TRUE(official_from != nullptr);
  ASSERT_TRUE(our_a2a != nullptr);
  ASSERT_TRUE(official_a2a != nullptr);

  const OfficialHelpers& helpers = Official();
  cudaChannelFormatDesc desc = {};
  desc.x = 8;
  desc.f = cudaChannelFormatKindSigned;
  cudaArray_t array = nullptr;
  cudaArray_t array2 = nullptr;
  if (helpers.malloc_array_fn(&array, &desc, 64, 16, 0) != cudaSuccess ||
      helpers.malloc_array_fn(&array2, &desc, 64, 16, 0) != cudaSuccess) {
    SKIP_TEST("cudaMallocArray 失败");
  }
  std::vector<unsigned char> host(64 * 16, 0);
  FillPattern(host.data(), host.size(), 31);

  // ToArray：kind 不合法
  {
    const cudaMemcpyKind kinds[] = {cudaMemcpyHostToHost, cudaMemcpyDeviceToHost,
                                    static_cast<cudaMemcpyKind>(99)};
    for (cudaMemcpyKind kind : kinds) {
      const cudaError_t our_rc = our_to(array, 0, 0, host.data(), 64, 16, 4, kind);
      const cudaError_t official_rc = official_to(array, 0, 0, host.data(), 64, 16, 4, kind);
      EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    }
    const cudaError_t rc = our_to(array, 0, 0, host.data(), 64, 16, 4, cudaMemcpyHostToHost);
    EXPECT_EQ(static_cast<int>(rc), kInvalidMemcpyDirection);
  }
  // FromArray：kind 不合法 / 数组句柄为 NULL
  {
    const cudaError_t our_rc =
        our_from(host.data(), 64, array, 0, 0, 16, 4, cudaMemcpyHostToDevice);
    const cudaError_t official_rc =
        official_from(host.data(), 64, array, 0, 0, 16, 4, cudaMemcpyHostToDevice);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    const cudaError_t our_null = our_from(host.data(), 64, nullptr, 0, 0, 16, 4,
                                          cudaMemcpyDeviceToHost);
    const cudaError_t official_null = official_from(host.data(), 64, nullptr, 0, 0, 16, 4,
                                                    cudaMemcpyDeviceToHost);
    EXPECT_EQ(static_cast<int>(our_null), static_cast<int>(official_null));
  }
  // ArrayToArray：kind 不合法
  {
    const cudaError_t our_rc = our_a2a(array2, 0, 0, array, 0, 0, 16, 4, cudaMemcpyHostToHost);
    const cudaError_t official_rc =
        official_a2a(array2, 0, 0, array, 0, 0, 16, 4, cudaMemcpyHostToHost);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
  }
  // 偏移越界
  {
    const cudaError_t our_rc =
        our_from(host.data(), 64, array, 100, 0, 16, 4, cudaMemcpyDeviceToHost);
    const cudaError_t official_rc =
        official_from(host.data(), 64, array, 100, 0, 16, 4, cudaMemcpyDeviceToHost);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
  }

  helpers.free_array_fn(array);
  helpers.free_array_fn(array2);
}

// ════════════════════════════════════════════════════════════════════════════
// 校验顺序：两个参数同时非法时，返回码必须与官方一致（ISSUE-0002 / SA-0044）
// ════════════════════════════════════════════════════════════════════════════

// ── 背景 ─────────────────────────────────────────────────────────────────────
//
// SA-0032 的实现**先**判 array==NULL（400），官方**先**判 kind（21）→
// 「array 为 NULL 且 kind 不合法」时官方 21、我们 400（ISSUE-0002）。
//
// SA-0044 用独立探针（每场景一个进程）实测出官方的完整顺序
// （明细表：docs/reports/surface/SA-0044.md）：
//
//   ToArray / FromArray（含 Async）：**pitch → kind → array 句柄(400)**
//   ArrayToArray（无 pitch）：       **kind → src 句柄(400) → dst 句柄(1)**
//
//   * pitch 非法 + kind 非法 + array NULL → **12**（pitch 最先）；
//   * kind 非法 + array NULL（pitch 合法）→ **21**（kind 在 NULL 之前）；
//   * kind 合法 + array NULL → **400**（A2A 的 dst=NULL 单独非法时是 **1**，不对称）；
//   * ArrayToArray 两侧都 NULL + kind 合法 → **400**（src 在 dst 之前）。
//
// ⚠ 期望值全部是官方在**本用例同一输入**下的实测值（AGENTS.md §9.2.1 第 1 条），
//   不是照抄任何记录表。
// ⚠ 已销毁的流 + 合法拷贝会让**官方与我们一起段错误**（SA-0044 实测，
//   探针 G.to.deadvalid1 / G.from.deadvalid2）→ 按 §9.2.1 第 3 条**不进单测**。
// ⚠ width==0 / height==0 时官方直接 0（静默 no-op，连 kind/NULL 都不查）——
//   SA-0051 已补这条早退（ISSUE-0004）→ 零维度格由下方专门的
//   Memcpy2DArrayZeroDimension* 三个用例覆盖；本用例仍只测「非零维度」的顺序格。
TEST(RuntimeMemcpy2D3D, Memcpy2DArrayValidationOrderMatchOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  Memcpy2DToArrayFn our_to = ProductSymbol<Memcpy2DToArrayFn>("cudaMemcpy2DToArray");
  Memcpy2DToArrayFn official_to = OfficialSymbol<Memcpy2DToArrayFn>("cudaMemcpy2DToArray");
  Memcpy2DToArrayAsyncFn our_to_async =
      ProductSymbol<Memcpy2DToArrayAsyncFn>("cudaMemcpy2DToArrayAsync");
  Memcpy2DToArrayAsyncFn official_to_async =
      OfficialSymbol<Memcpy2DToArrayAsyncFn>("cudaMemcpy2DToArrayAsync");
  Memcpy2DFromArrayFn our_from =
      ProductSymbol<Memcpy2DFromArrayFn>("cudaMemcpy2DFromArray");
  Memcpy2DFromArrayFn official_from =
      OfficialSymbol<Memcpy2DFromArrayFn>("cudaMemcpy2DFromArray");
  Memcpy2DFromArrayAsyncFn our_from_async =
      ProductSymbol<Memcpy2DFromArrayAsyncFn>("cudaMemcpy2DFromArrayAsync");
  Memcpy2DFromArrayAsyncFn official_from_async =
      OfficialSymbol<Memcpy2DFromArrayAsyncFn>("cudaMemcpy2DFromArrayAsync");
  Memcpy2DArrayToArrayFn our_a2a =
      ProductSymbol<Memcpy2DArrayToArrayFn>("cudaMemcpy2DArrayToArray");
  Memcpy2DArrayToArrayFn official_a2a =
      OfficialSymbol<Memcpy2DArrayToArrayFn>("cudaMemcpy2DArrayToArray");
  ASSERT_TRUE(our_to != nullptr);
  ASSERT_TRUE(official_to != nullptr);
  ASSERT_TRUE(our_to_async != nullptr);
  ASSERT_TRUE(official_to_async != nullptr);
  ASSERT_TRUE(our_from != nullptr);
  ASSERT_TRUE(official_from != nullptr);
  ASSERT_TRUE(our_from_async != nullptr);
  ASSERT_TRUE(official_from_async != nullptr);
  ASSERT_TRUE(our_a2a != nullptr);
  ASSERT_TRUE(official_a2a != nullptr);

  const OfficialHelpers& helpers = Official();
  cudaChannelFormatDesc desc = {};
  desc.x = 8;
  desc.f = cudaChannelFormatKindSigned;
  cudaArray_t array = nullptr;
  if (helpers.malloc_array_fn(&array, &desc, 64, 16, 0) != cudaSuccess) {
    SKIP_TEST("cudaMallocArray 失败");
  }
  std::vector<unsigned char> host(64 * 16, 0);
  FillPattern(host.data(), host.size(), 97);

  const size_t width = 16;  // 字节（数组变体的 width 单位是字节）
  const size_t height = 4;  // 行
  const cudaMemcpyKind kind99 = static_cast<cudaMemcpyKind>(99);

  // ── cudaMemcpy2DToArray：pitch → kind → array 句柄 ────────────────────────
  {
    struct Case {
      const char* tag;
      cudaArray_t dst;
      size_t spitch;
      cudaMemcpyKind kind;
      int expected;  // 官方实测值（SA-0044 探针 A/D 组）
    };
    const Case cases[] = {
        // 两个参数同时非法 → kind 先于 array 句柄（ISSUE-0002 原始格子）：
        {"NULL+kind99", nullptr, 64, kind99, kInvalidMemcpyDirection},
        {"NULL+kindH2H", nullptr, 64, cudaMemcpyHostToHost, kInvalidMemcpyDirection},
        // 回归格：单个非法（kind 合法）→ 仍是 400：
        {"NULL+kindH2D", nullptr, 64, cudaMemcpyHostToDevice, kInvalidResourceHandle},
        // pitch 先于 kind / 先于 array 句柄：
        {"valid+spitch8+kind99", array, 8, kind99, kInvalidPitchValue},
        {"NULL+spitch8+kindH2D", nullptr, 8, cudaMemcpyHostToDevice, kInvalidPitchValue},
        {"valid+spitch8+kindH2D", array, 8, cudaMemcpyHostToDevice, kInvalidPitchValue},
    };
    for (const Case& c : cases) {
      const cudaError_t our_rc =
          our_to(c.dst, 0, 0, host.data(), c.spitch, width, height, c.kind);
      const cudaError_t official_rc =
          official_to(c.dst, 0, 0, host.data(), c.spitch, width, height, c.kind);
      EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
      EXPECT_EQ(static_cast<int>(our_rc), c.expected);
    }
  }

  // ── cudaMemcpy2DToArrayAsync：同一顺序（stream=0；错误路径不入队） ────────
  {
    struct Case {
      const char* tag;
      cudaArray_t dst;
      cudaMemcpyKind kind;
      int expected;  // 官方实测值（SA-0044 探针 H 组）
    };
    const Case cases[] = {
        {"NULL+kind99", nullptr, kind99, kInvalidMemcpyDirection},
        {"NULL+kindH2H", nullptr, cudaMemcpyHostToHost, kInvalidMemcpyDirection},
        {"NULL+kindH2D", nullptr, cudaMemcpyHostToDevice, kInvalidResourceHandle},
    };
    for (const Case& c : cases) {
      const cudaError_t our_rc = our_to_async(
          c.dst, 0, 0, host.data(), 64, width, height, c.kind, nullptr);
      const cudaError_t official_rc = official_to_async(
          c.dst, 0, 0, host.data(), 64, width, height, c.kind, nullptr);
      EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
      EXPECT_EQ(static_cast<int>(our_rc), c.expected);
    }
  }

  // ── cudaMemcpy2DFromArray：pitch → kind → array 句柄 ──────────────────────
  {
    struct Case {
      const char* tag;
      cudaArray_const_t src;
      size_t dpitch;
      cudaMemcpyKind kind;
      int expected;
    };
    const Case cases[] = {
        // FromArray 要求「源是 device」→ H2D 对它也是非法 kind：
        {"NULL+kind99", nullptr, 64, kind99, kInvalidMemcpyDirection},
        {"NULL+kindH2D", nullptr, 64, cudaMemcpyHostToDevice, kInvalidMemcpyDirection},
        {"NULL+kindD2H", nullptr, 64, cudaMemcpyDeviceToHost, kInvalidResourceHandle},
        {"valid+dpitch8+kind99", array, 8, kind99, kInvalidPitchValue},
        {"NULL+dpitch8+kindD2H", nullptr, 8, cudaMemcpyDeviceToHost, kInvalidPitchValue},
        {"valid+dpitch8+kindD2H", array, 8, cudaMemcpyDeviceToHost, kInvalidPitchValue},
    };
    for (const Case& c : cases) {
      const cudaError_t our_rc =
          our_from(host.data(), c.dpitch, c.src, 0, 0, width, height, c.kind);
      const cudaError_t official_rc =
          official_from(host.data(), c.dpitch, c.src, 0, 0, width, height, c.kind);
      EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
      EXPECT_EQ(static_cast<int>(our_rc), c.expected);
    }
  }

  // ── cudaMemcpy2DFromArrayAsync：同一顺序（stream=0） ──────────────────────
  {
    struct Case {
      const char* tag;
      cudaMemcpyKind kind;
      int expected;  // 官方实测值（SA-0044 探针 H 组）
    };
    const Case cases[] = {
        {"NULL+kind99", kind99, kInvalidMemcpyDirection},
        {"NULL+kindH2D", cudaMemcpyHostToDevice, kInvalidMemcpyDirection},
        {"NULL+kindD2H", cudaMemcpyDeviceToHost, kInvalidResourceHandle},
    };
    for (const Case& c : cases) {
      const cudaError_t our_rc = our_from_async(
          host.data(), 64, nullptr, 0, 0, width, height, c.kind, nullptr);
      const cudaError_t official_rc = official_from_async(
          host.data(), 64, nullptr, 0, 0, width, height, c.kind, nullptr);
      EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
      EXPECT_EQ(static_cast<int>(our_rc), c.expected);
    }
  }

  // ── cudaMemcpy2DArrayToArray：kind → src(400) → dst(1) ────────────────────
  {
    struct Case {
      const char* tag;
      cudaArray_t dst;
      cudaArray_const_t src;
      cudaMemcpyKind kind;
      int expected;  // 官方实测值（SA-0044 探针 A/E 组）
    };
    const Case cases[] = {
        // 两个（三个）参数同时非法 → kind 最先：
        {"bothNULL+kind99", nullptr, nullptr, kind99, kInvalidMemcpyDirection},
        {"bothNULL+kindH2H", nullptr, nullptr, cudaMemcpyHostToHost,
         kInvalidMemcpyDirection},
        {"srcNULL+kindH2H", array, nullptr, cudaMemcpyHostToHost,
         kInvalidMemcpyDirection},
        {"dstNULL+kind99", nullptr, array, kind99, kInvalidMemcpyDirection},
        // kind 合法 + 两侧都 NULL → src 先于 dst → 400：
        {"bothNULL+kindD2D", nullptr, nullptr, cudaMemcpyDeviceToDevice,
         kInvalidResourceHandle},
        // 回归格：单个非法 → src 400 / dst 1（不对称，实测）：
        {"srcNULL+kindD2D", array, nullptr, cudaMemcpyDeviceToDevice,
         kInvalidResourceHandle},
        {"dstNULL+kindD2D", nullptr, array, cudaMemcpyDeviceToDevice, kInvalidValue},
    };
    for (const Case& c : cases) {
      const cudaError_t our_rc =
          our_a2a(c.dst, 0, 0, c.src, 0, 0, width, height, c.kind);
      const cudaError_t official_rc =
          official_a2a(c.dst, 0, 0, c.src, 0, 0, width, height, c.kind);
      EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
      EXPECT_EQ(static_cast<int>(our_rc), c.expected);
    }
  }

  helpers.free_array_fn(array);
}

// ════════════════════════════════════════════════════════════════════════════
// 零维度静默 no-op（ISSUE-0004 / SA-0051）：width==0 || height==0 → 0
// ════════════════════════════════════════════════════════════════════════════

// ── 背景 ─────────────────────────────────────────────────────────────────────
//
// SA-0044 的探测定出：官方「width==0 或 height==0 → 直接 0（静默 no-op），
// 连 pitch / kind / array 句柄都不查」（SA-0044.md §3.5）。SA-0032 的实现缺
// 这条早退 → 「零维度 + 非法 kind/NULL/pitch」的格子返回 21/400（官方 0）→
// ISSUE-0004。SA-0051 补上早退：EnsureDriverInitialized 之后、一切校验之前
// 判 width == 0 || height == 0 → cudaSuccess（与 1D 族 count==0 早退同构，
// SA-0040 的先例）。
//
// SA-0051 用独立探针重新实测（每场景一个进程；全表见
// docs/reports/surface/SA-0051.md；原始数据 ~/sa0051/probe_results_{pre,
// pre_supp,post}.txt）：
//   * 官方对**所有**零维度格返回 0 —— 包括「width=SIZE_MAX + height=0 +
//     pitch 非法 + kind=99 + array=NULL」（零维度压过一切检查，哪怕另一维
//     巨大）；
//   * 零维度**不写目的区**（调用前后逐字节不变，wOffset 越界时亦然）；
//   * 零维度**不动 cudaGetLastError**：先置错误（400）→ 零维度后仍 400
//     （不清 pending）；干净状态 → 零维度后仍 0（不写新错误）；
//   * 这 5 个符号**没有出参**（全部参数是输入）→ §9.2.1 第 5 条「出参原样
//     透传」不适用；「不动内存」的要求由下面的数据用例承担。
//
// ⚠ 期望值全部是官方在**本用例同一输入**下的实测值（AGENTS.md §9.2.1 第 1
//   条），不是照抄任何记录表。
// ⚠ 两类格子**不进单测**（只用探针验证，见 SA-0051.md §6）：
//   * 「已销毁的流 + 零维度」：官方=0、我们改前段错误（SA-0051 归因实测：
//     官方不碰流；改前我们把 Width=0 交给驱动在死流入队 → 崩）。改后我们也
//     早退 → 0。不进单测是为了避免「若回归删掉早退，整个测试进程段错误、
//     丢掉后面所有用例的结果」（§9.2.1 第 3 条的同一理由）；
//   * 「SIZE_MAX 巨大维度」：可能段错误（任务书 §八 明示「不进单测」）。

// ── 返回码格：零维度 → 0（无论其他参数合法与否）─────────────────────────────
TEST(RuntimeMemcpy2D3D, Memcpy2DArrayZeroDimensionNoopMatchesOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  Memcpy2DToArrayFn our_to = ProductSymbol<Memcpy2DToArrayFn>("cudaMemcpy2DToArray");
  Memcpy2DToArrayFn official_to = OfficialSymbol<Memcpy2DToArrayFn>("cudaMemcpy2DToArray");
  Memcpy2DToArrayAsyncFn our_to_async =
      ProductSymbol<Memcpy2DToArrayAsyncFn>("cudaMemcpy2DToArrayAsync");
  Memcpy2DToArrayAsyncFn official_to_async =
      OfficialSymbol<Memcpy2DToArrayAsyncFn>("cudaMemcpy2DToArrayAsync");
  Memcpy2DFromArrayFn our_from =
      ProductSymbol<Memcpy2DFromArrayFn>("cudaMemcpy2DFromArray");
  Memcpy2DFromArrayFn official_from =
      OfficialSymbol<Memcpy2DFromArrayFn>("cudaMemcpy2DFromArray");
  Memcpy2DFromArrayAsyncFn our_from_async =
      ProductSymbol<Memcpy2DFromArrayAsyncFn>("cudaMemcpy2DFromArrayAsync");
  Memcpy2DFromArrayAsyncFn official_from_async =
      OfficialSymbol<Memcpy2DFromArrayAsyncFn>("cudaMemcpy2DFromArrayAsync");
  Memcpy2DArrayToArrayFn our_a2a =
      ProductSymbol<Memcpy2DArrayToArrayFn>("cudaMemcpy2DArrayToArray");
  Memcpy2DArrayToArrayFn official_a2a =
      OfficialSymbol<Memcpy2DArrayToArrayFn>("cudaMemcpy2DArrayToArray");
  ASSERT_TRUE(our_to != nullptr);
  ASSERT_TRUE(official_to != nullptr);
  ASSERT_TRUE(our_to_async != nullptr);
  ASSERT_TRUE(official_to_async != nullptr);
  ASSERT_TRUE(our_from != nullptr);
  ASSERT_TRUE(official_from != nullptr);
  ASSERT_TRUE(our_from_async != nullptr);
  ASSERT_TRUE(official_from_async != nullptr);
  ASSERT_TRUE(our_a2a != nullptr);
  ASSERT_TRUE(official_a2a != nullptr);

  const OfficialHelpers& helpers = Official();
  cudaChannelFormatDesc desc = {};
  desc.x = 8;
  desc.f = cudaChannelFormatKindSigned;
  cudaArray_t array = nullptr;
  cudaArray_t official_array = nullptr;
  cudaArray_t array2 = nullptr;
  cudaArray_t official_array2 = nullptr;
  if (helpers.malloc_array_fn(&array, &desc, 64, 16, 0) != cudaSuccess ||
      helpers.malloc_array_fn(&official_array, &desc, 64, 16, 0) != cudaSuccess ||
      helpers.malloc_array_fn(&array2, &desc, 64, 16, 0) != cudaSuccess ||
      helpers.malloc_array_fn(&official_array2, &desc, 64, 16, 0) != cudaSuccess) {
    SKIP_TEST("cudaMallocArray 失败");
  }
  std::vector<unsigned char> host(64 * 16, 0);
  std::vector<unsigned char> official_host(64 * 16, 0);
  FillPattern(host.data(), host.size(), 97);
  official_host = host;

  const size_t width = 16;  // 字节（数组变体的 width 单位是字节）
  const size_t height = 4;  // 行
  const cudaMemcpyKind kind99 = static_cast<cudaMemcpyKind>(99);

  // ── cudaMemcpy2DToArray：8 格 ──────────────────────────────────────────────
  {
    struct Case {
      const char* tag;
      cudaArray_t dst_our;
      cudaArray_t dst_official;
      size_t woff;
      size_t spitch;
      size_t w;
      size_t h;
      cudaMemcpyKind kind;
    };
    const Case cases[] = {
        // 任务书 §七.3 的四格：
        {"w0+全合法", array, official_array, 0, 64, 0, height, cudaMemcpyHostToDevice},
        {"h0+全合法", array, official_array, 0, 64, width, 0, cudaMemcpyHostToDevice},
        {"w0h0+全合法", array, official_array, 0, 64, 0, 0, cudaMemcpyHostToDevice},
        // 零维度 + 多项同时非法（官方仍 0 → 早退压过一切检查）：
        {"w0+kind99+NULL", nullptr, nullptr, 0, 64, 0, height, kind99},
        {"w0+kind99+NULL+pitch1", nullptr, nullptr, 0, 1, 0, height, kind99},
        {"h0+kind99+NULL+pitch非法", nullptr, nullptr, 0, 1, width, 0, kind99},
        {"w0h0+全非法", nullptr, nullptr, 0, 1, 0, 0, kind99},
        // 零维度 + wOffset 越界（偏移检查也不触发；探针 Z.*.w0oob 官方=0）：
        {"w0+wOffset越界", array, official_array, 100, 64, 0, height, cudaMemcpyHostToDevice},
    };
    for (const Case& c : cases) {
      const cudaError_t our_rc =
          our_to(c.dst_our, c.woff, 0, host.data(), c.spitch, c.w, c.h, c.kind);
      const cudaError_t official_rc = official_to(
          c.dst_official, c.woff, 0, official_host.data(), c.spitch, c.w, c.h, c.kind);
      EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
      EXPECT_EQ(static_cast<int>(our_rc), 0);  // SA-0051 实测：官方零维度格全 0
    }
  }

  // ── cudaMemcpy2DToArrayAsync：同 8 格（stream=0；零维度不入队）────────────
  {
    struct Case {
      const char* tag;
      cudaArray_t dst_our;
      cudaArray_t dst_official;
      size_t woff;
      size_t spitch;
      size_t w;
      size_t h;
      cudaMemcpyKind kind;
    };
    const Case cases[] = {
        {"w0+全合法", array, official_array, 0, 64, 0, height, cudaMemcpyHostToDevice},
        {"h0+全合法", array, official_array, 0, 64, width, 0, cudaMemcpyHostToDevice},
        {"w0h0+全合法", array, official_array, 0, 64, 0, 0, cudaMemcpyHostToDevice},
        {"w0+kind99+NULL", nullptr, nullptr, 0, 64, 0, height, kind99},
        {"w0+kind99+NULL+pitch1", nullptr, nullptr, 0, 1, 0, height, kind99},
        {"h0+kind99+NULL+pitch非法", nullptr, nullptr, 0, 1, width, 0, kind99},
        {"w0h0+全非法", nullptr, nullptr, 0, 1, 0, 0, kind99},
        {"w0+wOffset越界", array, official_array, 100, 64, 0, height, cudaMemcpyHostToDevice},
    };
    for (const Case& c : cases) {
      const cudaError_t our_rc = our_to_async(
          c.dst_our, c.woff, 0, host.data(), c.spitch, c.w, c.h, c.kind, nullptr);
      const cudaError_t official_rc = official_to_async(
          c.dst_official, c.woff, 0, official_host.data(), c.spitch, c.w, c.h, c.kind, nullptr);
      EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
      EXPECT_EQ(static_cast<int>(our_rc), 0);
    }
  }

  // ── cudaMemcpy2DFromArray：8 格 ────────────────────────────────────────────
  {
    struct Case {
      const char* tag;
      cudaArray_const_t src_our;
      cudaArray_const_t src_official;
      size_t woff;
      size_t dpitch;
      size_t w;
      size_t h;
      cudaMemcpyKind kind;
    };
    const Case cases[] = {
        {"w0+全合法", array, official_array, 0, 64, 0, height, cudaMemcpyDeviceToHost},
        {"h0+全合法", array, official_array, 0, 64, width, 0, cudaMemcpyDeviceToHost},
        {"w0h0+全合法", array, official_array, 0, 64, 0, 0, cudaMemcpyDeviceToHost},
        {"w0+kind99+NULL", nullptr, nullptr, 0, 64, 0, height, kind99},
        {"w0+kind99+NULL+pitch1", nullptr, nullptr, 0, 1, 0, height, kind99},
        {"h0+kind99+NULL+pitch非法", nullptr, nullptr, 0, 1, width, 0, kind99},
        {"w0h0+全非法", nullptr, nullptr, 0, 1, 0, 0, kind99},
        {"w0+wOffset越界", array, official_array, 100, 64, 0, height, cudaMemcpyDeviceToHost},
    };
    for (const Case& c : cases) {
      const cudaError_t our_rc =
          our_from(host.data(), c.dpitch, c.src_our, c.woff, 0, c.w, c.h, c.kind);
      const cudaError_t official_rc = official_from(
          official_host.data(), c.dpitch, c.src_official, c.woff, 0, c.w, c.h, c.kind);
      EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
      EXPECT_EQ(static_cast<int>(our_rc), 0);
    }
  }

  // ── cudaMemcpy2DFromArrayAsync：同 8 格（stream=0）────────────────────────
  {
    struct Case {
      const char* tag;
      cudaArray_const_t src_our;
      cudaArray_const_t src_official;
      size_t woff;
      size_t dpitch;
      size_t w;
      size_t h;
      cudaMemcpyKind kind;
    };
    const Case cases[] = {
        {"w0+全合法", array, official_array, 0, 64, 0, height, cudaMemcpyDeviceToHost},
        {"h0+全合法", array, official_array, 0, 64, width, 0, cudaMemcpyDeviceToHost},
        {"w0h0+全合法", array, official_array, 0, 64, 0, 0, cudaMemcpyDeviceToHost},
        {"w0+kind99+NULL", nullptr, nullptr, 0, 64, 0, height, kind99},
        {"w0+kind99+NULL+pitch1", nullptr, nullptr, 0, 1, 0, height, kind99},
        {"h0+kind99+NULL+pitch非法", nullptr, nullptr, 0, 1, width, 0, kind99},
        {"w0h0+全非法", nullptr, nullptr, 0, 1, 0, 0, kind99},
        {"w0+wOffset越界", array, official_array, 100, 64, 0, height, cudaMemcpyDeviceToHost},
    };
    for (const Case& c : cases) {
      const cudaError_t our_rc = our_from_async(
          host.data(), c.dpitch, c.src_our, c.woff, 0, c.w, c.h, c.kind, nullptr);
      const cudaError_t official_rc = official_from_async(
          official_host.data(), c.dpitch, c.src_official, c.woff, 0, c.w, c.h, c.kind, nullptr);
      EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
      EXPECT_EQ(static_cast<int>(our_rc), 0);
    }
  }

  // ── cudaMemcpy2DArrayToArray：6 格（无 pitch 参数 → 「pitch 非法」格不适用；
  //    等价的「全同时非法」是 w0h0+kind99+两侧NULL）─────────────────────────
  {
    struct Case {
      const char* tag;
      cudaArray_t dst_our;
      cudaArray_t dst_official;
      cudaArray_const_t src_our;
      cudaArray_const_t src_official;
      size_t woff;
      size_t w;
      size_t h;
      cudaMemcpyKind kind;
    };
    const Case cases[] = {
        {"w0+全合法", array2, official_array2, array, official_array, 0, 0, height,
         cudaMemcpyDeviceToDevice},
        {"h0+全合法", array2, official_array2, array, official_array, 0, width, 0,
         cudaMemcpyDeviceToDevice},
        {"w0h0+全合法", array2, official_array2, array, official_array, 0, 0, 0,
         cudaMemcpyDeviceToDevice},
        {"w0+kind99+两侧NULL", nullptr, nullptr, nullptr, nullptr, 0, 0, height, kind99},
        {"w0h0+kind99+两侧NULL", nullptr, nullptr, nullptr, nullptr, 0, 0, 0, kind99},
        {"w0+wOffset越界", array2, official_array2, array, official_array, 100, 0, height,
         cudaMemcpyDeviceToDevice},
    };
    for (const Case& c : cases) {
      const cudaError_t our_rc =
          our_a2a(c.dst_our, c.woff, 0, c.src_our, c.woff, 0, c.w, c.h, c.kind);
      const cudaError_t official_rc = official_a2a(
          c.dst_official, c.woff, 0, c.src_official, c.woff, 0, c.w, c.h, c.kind);
      EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
      EXPECT_EQ(static_cast<int>(our_rc), 0);
    }
  }

  helpers.free_array_fn(array);
  helpers.free_array_fn(official_array);
  helpers.free_array_fn(array2);
  helpers.free_array_fn(official_array2);
}

// ── 数据格：零维度调用前后，目的区逐字节不变 ────────────────────────────────
//
// 官方零维度 = 静默 no-op（不写任何字节）→ 我们也不能写（任务书 §七.4）。
// 两侧各自验证：填充 pattern → 快照 → 零维度调用 → 读回 → 逐字节比对。
TEST(RuntimeMemcpy2D3D, Memcpy2DArrayZeroDimensionDoesNotWriteDestination) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  Memcpy2DToArrayFn our_to = ProductSymbol<Memcpy2DToArrayFn>("cudaMemcpy2DToArray");
  Memcpy2DToArrayFn official_to = OfficialSymbol<Memcpy2DToArrayFn>("cudaMemcpy2DToArray");
  Memcpy2DToArrayAsyncFn our_to_async =
      ProductSymbol<Memcpy2DToArrayAsyncFn>("cudaMemcpy2DToArrayAsync");
  Memcpy2DToArrayAsyncFn official_to_async =
      OfficialSymbol<Memcpy2DToArrayAsyncFn>("cudaMemcpy2DToArrayAsync");
  Memcpy2DFromArrayFn our_from =
      ProductSymbol<Memcpy2DFromArrayFn>("cudaMemcpy2DFromArray");
  Memcpy2DFromArrayFn official_from =
      OfficialSymbol<Memcpy2DFromArrayFn>("cudaMemcpy2DFromArray");
  Memcpy2DFromArrayAsyncFn our_from_async =
      ProductSymbol<Memcpy2DFromArrayAsyncFn>("cudaMemcpy2DFromArrayAsync");
  Memcpy2DFromArrayAsyncFn official_from_async =
      OfficialSymbol<Memcpy2DFromArrayAsyncFn>("cudaMemcpy2DFromArrayAsync");
  Memcpy2DArrayToArrayFn our_a2a =
      ProductSymbol<Memcpy2DArrayToArrayFn>("cudaMemcpy2DArrayToArray");
  Memcpy2DArrayToArrayFn official_a2a =
      OfficialSymbol<Memcpy2DArrayToArrayFn>("cudaMemcpy2DArrayToArray");
  ASSERT_TRUE(our_to != nullptr);
  ASSERT_TRUE(official_to != nullptr);
  ASSERT_TRUE(our_to_async != nullptr);
  ASSERT_TRUE(official_to_async != nullptr);
  ASSERT_TRUE(our_from != nullptr);
  ASSERT_TRUE(official_from != nullptr);
  ASSERT_TRUE(our_from_async != nullptr);
  ASSERT_TRUE(official_from_async != nullptr);
  ASSERT_TRUE(our_a2a != nullptr);
  ASSERT_TRUE(official_a2a != nullptr);

  using DeviceSyncFn = cudaError_t (*)(void);
  DeviceSyncFn device_sync = OfficialSymbol<DeviceSyncFn>("cudaDeviceSynchronize");
  ASSERT_TRUE(device_sync != nullptr);

  const OfficialHelpers& helpers = Official();
  cudaChannelFormatDesc desc = {};
  desc.x = 8;
  desc.f = cudaChannelFormatKindSigned;
  cudaArray_t array = nullptr;
  cudaArray_t official_array = nullptr;
  cudaArray_t array2 = nullptr;
  cudaArray_t official_array2 = nullptr;
  if (helpers.malloc_array_fn(&array, &desc, 64, 16, 0) != cudaSuccess ||
      helpers.malloc_array_fn(&official_array, &desc, 64, 16, 0) != cudaSuccess ||
      helpers.malloc_array_fn(&array2, &desc, 64, 16, 0) != cudaSuccess ||
      helpers.malloc_array_fn(&official_array2, &desc, 64, 16, 0) != cudaSuccess) {
    SKIP_TEST("cudaMallocArray 失败");
  }
  std::vector<unsigned char> host(64 * 16, 0);
  std::vector<unsigned char> official_host(64 * 16, 0);
  FillPattern(host.data(), host.size(), 101);
  official_host = host;

  // 把整个 array 读回（经官方 FromArray；快照 / 比对用）。
  auto Snapshot = [&](cudaArray_t arr, std::vector<unsigned char>* out) -> bool {
    out->assign(64 * 16, 0);
    return official_from(out->data(), 64, arr, 0, 0, 64, 16, cudaMemcpyDeviceToHost) ==
           cudaSuccess;
  };
  auto Diff = [](const std::vector<unsigned char>& a, const std::vector<unsigned char>& b) {
    size_t diff = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
      if (a[i] != b[i]) {
        ++diff;
      }
    }
    return diff;
  };
  // ⚠ array 的填充/清零一律用官方 ToArray 全幅写 —— **不能用 cudaMemset**：
  //   实测官方 cudaMemset 对 array 句柄返回 1（SA-0051 探针 Z.debug.memsetarray；
  //   array 句柄不是线性设备指针）。既有 3D 用例的「填 0」也是这个做法。
  auto FillArray = [&](cudaArray_t arr, const std::vector<unsigned char>& pattern) -> bool {
    return official_to(arr, 0, 0, pattern.data(), 64, 64, 16, cudaMemcpyHostToDevice) ==
           cudaSuccess;
  };

  const size_t width = 16;
  const size_t height = 4;

  // ── cudaMemcpy2DToArray / Async：dst = array（4 格 × 同步/异步）──────────
  {
    struct Case {
      const char* tag;
      bool async;
      size_t woff;
      size_t w;
      size_t h;
    };
    const Case cases[] = {
        {"w0", false, 0, 0, height},
        {"h0", false, 0, width, 0},
        {"w0h0", false, 0, 0, 0},
        {"w0+wOffset越界", false, 100, 0, height},
        {"w0(async)", true, 0, 0, height},
        {"h0(async)", true, 0, width, 0},
        {"w0h0(async)", true, 0, 0, 0},
        {"w0+wOffset越界(async)", true, 100, 0, height},
    };
    for (const Case& c : cases) {
      ASSERT_TRUE(FillArray(array, host));
      ASSERT_TRUE(FillArray(official_array, official_host));
      std::vector<unsigned char> snap_our, snap_official;
      ASSERT_TRUE(Snapshot(array, &snap_our));
      ASSERT_TRUE(Snapshot(official_array, &snap_official));
      cudaError_t our_rc = cudaSuccess;
      cudaError_t official_rc = cudaSuccess;
      if (c.async) {
        our_rc = our_to_async(array, c.woff, 0, host.data(), 64, c.w, c.h,
                              cudaMemcpyHostToDevice, nullptr);
        official_rc = official_to_async(official_array, c.woff, 0, official_host.data(), 64,
                                        c.w, c.h, cudaMemcpyHostToDevice, nullptr);
      } else {
        our_rc = our_to(array, c.woff, 0, host.data(), 64, c.w, c.h, cudaMemcpyHostToDevice);
        official_rc =
            official_to(official_array, c.woff, 0, official_host.data(), 64, c.w, c.h,
                        cudaMemcpyHostToDevice);
      }
      EXPECT_EQ(static_cast<int>(our_rc), 0);
      EXPECT_EQ(static_cast<int>(official_rc), 0);
      if (c.async) {
        device_sync();  // async 语义：等（假想的）入队完成再读回，比对才可靠
      }
      std::vector<unsigned char> after_our, after_official;
      ASSERT_TRUE(Snapshot(array, &after_our));
      ASSERT_TRUE(Snapshot(official_array, &after_official));
      EXPECT_EQ(Diff(snap_our, after_our), static_cast<size_t>(0));
      EXPECT_EQ(Diff(snap_official, after_official), static_cast<size_t>(0));
    }
  }

  // ── cudaMemcpy2DFromArray / Async：dst = host（4 格 × 同步/异步）──────────
  {
    struct Case {
      const char* tag;
      bool async;
      size_t woff;
      size_t dpitch;
      size_t w;
      size_t h;
    };
    const Case cases[] = {
        {"w0", false, 0, 64, 0, height},
        {"h0", false, 0, 64, width, 0},
        {"w0h0", false, 0, 64, 0, 0},
        {"w0+wOffset越界", false, 100, 64, 0, height},
        {"w0(async)", true, 0, 64, 0, height},
        {"h0(async)", true, 0, 64, width, 0},
        {"w0h0(async)", true, 0, 64, 0, 0},
        {"w0+wOffset越界(async)", true, 100, 64, 0, height},
    };
    for (const Case& c : cases) {
      std::vector<unsigned char> saved_our = host;
      std::vector<unsigned char> saved_official = official_host;
      cudaError_t our_rc = cudaSuccess;
      cudaError_t official_rc = cudaSuccess;
      if (c.async) {
        our_rc = our_from_async(host.data(), c.dpitch, array, c.woff, 0, c.w, c.h,
                                cudaMemcpyDeviceToHost, nullptr);
        official_rc = official_from_async(official_host.data(), c.dpitch, official_array,
                                          c.woff, 0, c.w, c.h, cudaMemcpyDeviceToHost, nullptr);
      } else {
        our_rc = our_from(host.data(), c.dpitch, array, c.woff, 0, c.w, c.h,
                          cudaMemcpyDeviceToHost);
        official_rc = official_from(official_host.data(), c.dpitch, official_array, c.woff, 0,
                                    c.w, c.h, cudaMemcpyDeviceToHost);
      }
      EXPECT_EQ(static_cast<int>(our_rc), 0);
      EXPECT_EQ(static_cast<int>(official_rc), 0);
      if (c.async) {
        device_sync();
      }
      EXPECT_EQ(Diff(saved_our, host), static_cast<size_t>(0));
      EXPECT_EQ(Diff(saved_official, official_host), static_cast<size_t>(0));
    }
  }

  // ── cudaMemcpy2DArrayToArray：dst = array（4 格，同步）────────────────────
  {
    struct Case {
      const char* tag;
      size_t woff;
      size_t w;
      size_t h;
    };
    const Case cases[] = {
        {"w0", 0, 0, height},
        {"h0", 0, width, 0},
        {"w0h0", 0, 0, 0},
        {"w0+wOffset越界", 100, 0, height},
    };
    for (const Case& c : cases) {
      ASSERT_TRUE(FillArray(array2, host));
      ASSERT_TRUE(FillArray(official_array2, official_host));
      std::vector<unsigned char> snap_our, snap_official;
      ASSERT_TRUE(Snapshot(array2, &snap_our));
      ASSERT_TRUE(Snapshot(official_array2, &snap_official));
      const cudaError_t our_rc =
          our_a2a(array2, c.woff, 0, array, c.woff, 0, c.w, c.h, cudaMemcpyDeviceToDevice);
      const cudaError_t official_rc = official_a2a(official_array2, c.woff, 0, official_array,
                                                   c.woff, 0, c.w, c.h, cudaMemcpyDeviceToDevice);
      EXPECT_EQ(static_cast<int>(our_rc), 0);
      EXPECT_EQ(static_cast<int>(official_rc), 0);
      std::vector<unsigned char> after_our, after_official;
      ASSERT_TRUE(Snapshot(array2, &after_our));
      ASSERT_TRUE(Snapshot(official_array2, &after_official));
      EXPECT_EQ(Diff(snap_our, after_our), static_cast<size_t>(0));
      EXPECT_EQ(Diff(snap_official, after_official), static_cast<size_t>(0));
    }
  }

  // ⚠ 给后来者留干净的块：释放前把 4 个 array 全部清零（官方 ToArray 全幅写
  //   0）。驱动会复用已释放 array 的内存（SA-0034 实测）→ 不留 pattern 脏数据。
  {
    std::vector<unsigned char> zeros(64 * 16, 0);
    for (cudaArray_t a : {array, official_array, array2, official_array2}) {
      ASSERT_TRUE(FillArray(a, zeros));
    }
  }
  helpers.free_array_fn(array);
  helpers.free_array_fn(official_array);
  helpers.free_array_fn(array2);
  helpers.free_array_fn(official_array2);
}

// ── cudaGetLastError 格：零维度不清 pending、不写新错误 ─────────────────────
//
// SA-0051 探针 Z.le.* 实测（5 个符号全一致）：
//   * 先置错误（NULL 句柄 + 合法 kind → 400）→ 零维度调用（0）→ 官方
//     get_last_error 仍 **400**（零维度的成功**不清** pending；官方自己的
//     零维度也不清）；
//   * 干净状态 → 零维度调用 → get_last_error 仍 **0**（不写新错误）。
// 我们的早退不触碰任何状态 → 与官方一致。
//
// ⚠ 只断言**官方那侧**的 get_last_error：我们的 cudaGetLastError 是转发到
//   官方副本的（error_state.cc），而转发层副本的解析路径不完全由本用例控制
//   （SA-0044 §7.4 观察到：不一定是 OPENCUDA_REAL_LIB_DIR 指的那份）→
//   「pending 由官方调用置、由官方调用读、我们的零维度调用不经过任何状态」
//   才是稳健判据。
// ⚠ 已知的既有差距（**不属本批**，见 SA-0051.md §7）：我们自研实现的错误
//   返回**不写** last-error 状态（探针 setup_m=400 但 le_m=0）→ 本用例不用
//   我们的错误调用置 pending，改用官方调用。
TEST(RuntimeMemcpy2D3D, Memcpy2DArrayZeroDimensionDoesNotTouchLastError) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  Memcpy2DToArrayFn our_to = ProductSymbol<Memcpy2DToArrayFn>("cudaMemcpy2DToArray");
  Memcpy2DToArrayFn official_to = OfficialSymbol<Memcpy2DToArrayFn>("cudaMemcpy2DToArray");
  Memcpy2DToArrayAsyncFn our_to_async =
      ProductSymbol<Memcpy2DToArrayAsyncFn>("cudaMemcpy2DToArrayAsync");
  Memcpy2DToArrayAsyncFn official_to_async =
      OfficialSymbol<Memcpy2DToArrayAsyncFn>("cudaMemcpy2DToArrayAsync");
  Memcpy2DFromArrayFn our_from =
      ProductSymbol<Memcpy2DFromArrayFn>("cudaMemcpy2DFromArray");
  Memcpy2DFromArrayFn official_from =
      OfficialSymbol<Memcpy2DFromArrayFn>("cudaMemcpy2DFromArray");
  Memcpy2DFromArrayAsyncFn our_from_async =
      ProductSymbol<Memcpy2DFromArrayAsyncFn>("cudaMemcpy2DFromArrayAsync");
  Memcpy2DFromArrayAsyncFn official_from_async =
      OfficialSymbol<Memcpy2DFromArrayAsyncFn>("cudaMemcpy2DFromArrayAsync");
  Memcpy2DArrayToArrayFn our_a2a =
      ProductSymbol<Memcpy2DArrayToArrayFn>("cudaMemcpy2DArrayToArray");
  Memcpy2DArrayToArrayFn official_a2a =
      OfficialSymbol<Memcpy2DArrayToArrayFn>("cudaMemcpy2DArrayToArray");
  ASSERT_TRUE(our_to != nullptr);
  ASSERT_TRUE(official_to != nullptr);
  ASSERT_TRUE(our_to_async != nullptr);
  ASSERT_TRUE(official_to_async != nullptr);
  ASSERT_TRUE(our_from != nullptr);
  ASSERT_TRUE(official_from != nullptr);
  ASSERT_TRUE(our_from_async != nullptr);
  ASSERT_TRUE(official_from_async != nullptr);
  ASSERT_TRUE(our_a2a != nullptr);
  ASSERT_TRUE(official_a2a != nullptr);

  const OfficialHelpers& helpers = Official();
  std::vector<unsigned char> host(64 * 16, 0);
  FillPattern(host.data(), host.size(), 103);
  const size_t width = 16;
  const size_t height = 4;
  const cudaMemcpyKind kind99 = static_cast<cudaMemcpyKind>(99);

  // ── cudaMemcpy2DToArray ────────────────────────────────────────────────────
  {
    helpers.get_last_error_fn();  // ① 清掉前面用例可能遗留的 pending
    const cudaError_t setup_rc =
        official_to(nullptr, 0, 0, host.data(), 64, width, height, cudaMemcpyHostToDevice);
    EXPECT_EQ(static_cast<int>(setup_rc), kInvalidResourceHandle);  // ① 置 400
    const cudaError_t our_rc = our_to(nullptr, 0, 0, host.data(), 64, 0, height, kind99);
    EXPECT_EQ(static_cast<int>(our_rc), 0);  // ② 我们的零维度 → 0
    // ③ 我们的零维度没清掉官方的 pending：
    EXPECT_EQ(static_cast<int>(helpers.get_last_error_fn()), kInvalidResourceHandle);
    helpers.get_last_error_fn();  // ④ 清
    our_to(nullptr, 0, 0, host.data(), 64, 0, height, kind99);
    // ④ 零维度也不写新错误：
    EXPECT_EQ(static_cast<int>(helpers.get_last_error_fn()), 0);
  }

  // ── cudaMemcpy2DToArrayAsync（stream=0）───────────────────────────────────
  {
    helpers.get_last_error_fn();
    const cudaError_t setup_rc = official_to_async(nullptr, 0, 0, host.data(), 64, width, height,
                                                   cudaMemcpyHostToDevice, nullptr);
    EXPECT_EQ(static_cast<int>(setup_rc), kInvalidResourceHandle);
    const cudaError_t our_rc = our_to_async(nullptr, 0, 0, host.data(), 64, 0, height, kind99,
                                            nullptr);
    EXPECT_EQ(static_cast<int>(our_rc), 0);
    EXPECT_EQ(static_cast<int>(helpers.get_last_error_fn()), kInvalidResourceHandle);
    helpers.get_last_error_fn();
    our_to_async(nullptr, 0, 0, host.data(), 64, 0, height, kind99, nullptr);
    EXPECT_EQ(static_cast<int>(helpers.get_last_error_fn()), 0);
  }

  // ── cudaMemcpy2DFromArray ──────────────────────────────────────────────────
  {
    helpers.get_last_error_fn();
    const cudaError_t setup_rc =
        official_from(host.data(), 64, nullptr, 0, 0, width, height, cudaMemcpyDeviceToHost);
    EXPECT_EQ(static_cast<int>(setup_rc), kInvalidResourceHandle);
    const cudaError_t our_rc = our_from(host.data(), 64, nullptr, 0, 0, 0, height, kind99);
    EXPECT_EQ(static_cast<int>(our_rc), 0);
    EXPECT_EQ(static_cast<int>(helpers.get_last_error_fn()), kInvalidResourceHandle);
    helpers.get_last_error_fn();
    our_from(host.data(), 64, nullptr, 0, 0, 0, height, kind99);
    EXPECT_EQ(static_cast<int>(helpers.get_last_error_fn()), 0);
  }

  // ── cudaMemcpy2DFromArrayAsync（stream=0）─────────────────────────────────
  {
    helpers.get_last_error_fn();
    const cudaError_t setup_rc = official_from_async(host.data(), 64, nullptr, 0, 0, width,
                                                     height, cudaMemcpyDeviceToHost, nullptr);
    EXPECT_EQ(static_cast<int>(setup_rc), kInvalidResourceHandle);
    const cudaError_t our_rc =
        our_from_async(host.data(), 64, nullptr, 0, 0, 0, height, kind99, nullptr);
    EXPECT_EQ(static_cast<int>(our_rc), 0);
    EXPECT_EQ(static_cast<int>(helpers.get_last_error_fn()), kInvalidResourceHandle);
    helpers.get_last_error_fn();
    our_from_async(host.data(), 64, nullptr, 0, 0, 0, height, kind99, nullptr);
    EXPECT_EQ(static_cast<int>(helpers.get_last_error_fn()), 0);
  }

  // ── cudaMemcpy2DArrayToArray ───────────────────────────────────────────────
  {
    helpers.get_last_error_fn();
    const cudaError_t setup_rc =
        official_a2a(nullptr, 0, 0, nullptr, 0, 0, width, height, cudaMemcpyDeviceToDevice);
    EXPECT_EQ(static_cast<int>(setup_rc), kInvalidResourceHandle);
    const cudaError_t our_rc = our_a2a(nullptr, 0, 0, nullptr, 0, 0, 0, height, kind99);
    EXPECT_EQ(static_cast<int>(our_rc), 0);
    EXPECT_EQ(static_cast<int>(helpers.get_last_error_fn()), kInvalidResourceHandle);
    helpers.get_last_error_fn();
    our_a2a(nullptr, 0, 0, nullptr, 0, 0, 0, height, kind99);
    EXPECT_EQ(static_cast<int>(helpers.get_last_error_fn()), 0);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// cudaMemcpy3D
// ════════════════════════════════════════════════════════════════════════════

// ── 正常路径：指针侧的 3D 拷贝，字节级相等 ─────────────────────────────────
TEST(RuntimeMemcpy2D3D, Memcpy3DBytesMatchOfficialExactly) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  Memcpy3DFn ours = ProductSymbol<Memcpy3DFn>("cudaMemcpy3D");
  Memcpy3DFn official = OfficialSymbol<Memcpy3DFn>("cudaMemcpy3D");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();

  const size_t width = 64;
  const size_t height = 4;
  const size_t depth = 2;
  const size_t pitch = 96;

  cudaPitchedPtr our_dst = {};
  cudaPitchedPtr official_dst = {};
  if (helpers.malloc3d_fn(&our_dst, cudaExtent{width, height, depth}) != cudaSuccess ||
      helpers.malloc3d_fn(&official_dst, cudaExtent{width, height, depth}) != cudaSuccess) {
    SKIP_TEST("cudaMalloc3D 失败");
  }
  const size_t total = our_dst.pitch * height * depth;
  if (!FillDevicePair(our_dst.ptr, official_dst.ptr, total, 13)) {
    SKIP_TEST("填充目标缓冲区失败");
  }

  std::vector<unsigned char> host(total, 0);
  FillPattern(host.data(), total, 19);

  cudaMemcpy3DParms params = {};
  params.srcPtr.ptr = host.data();
  params.srcPtr.pitch = pitch;
  params.srcPtr.xsize = width;
  params.srcPtr.ysize = height;
  params.dstPtr.ptr = our_dst.ptr;
  params.dstPtr.pitch = our_dst.pitch;
  params.dstPtr.xsize = width;
  params.dstPtr.ysize = height;
  params.extent = cudaExtent{width, height, depth};
  params.kind = cudaMemcpyHostToDevice;

  cudaMemcpy3DParms official_params = params;
  official_params.dstPtr.ptr = official_dst.ptr;
  official_params.dstPtr.pitch = official_dst.pitch;

  const cudaError_t our_rc = ours(&params);
  const cudaError_t official_rc = official(&official_params);
  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
  EXPECT_EQ(static_cast<int>(our_rc), 0);
  EXPECT_EQ(CompareDeviceBuffers(our_dst.ptr, official_dst.ptr, total),
            static_cast<size_t>(0));

  helpers.free_fn(our_dst.ptr);
  helpers.free_fn(official_dst.ptr);
}

// ── 3D 的错误路径：错误码必须与官方完全一致 ───────────────────────────────
TEST(RuntimeMemcpy2D3D, Memcpy3DErrorPathsMatchOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  Memcpy3DFn ours = ProductSymbol<Memcpy3DFn>("cudaMemcpy3D");
  Memcpy3DFn official = OfficialSymbol<Memcpy3DFn>("cudaMemcpy3D");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  const size_t width = 64;
  const size_t height = 4;
  const size_t depth = 2;
  const size_t pitch = 96;

  std::vector<unsigned char> host(pitch * height * depth, 0);
  FillPattern(host.data(), host.size(), 37);
  (void)helpers;

  auto base = [&](void* dst) {
    cudaMemcpy3DParms p = {};
    p.srcPtr.ptr = host.data();
    p.srcPtr.pitch = pitch;
    p.srcPtr.xsize = width;
    p.srcPtr.ysize = height;
    p.dstPtr.ptr = dst;
    p.dstPtr.pitch = pitch;
    p.dstPtr.xsize = width;
    p.dstPtr.ysize = height;
    p.extent = cudaExtent{width, height, depth};
    p.kind = cudaMemcpyHostToDevice;
    return p;
  };

  // 参数为 NULL
  {
    const cudaError_t our_rc = ours(nullptr);
    const cudaError_t official_rc = official(nullptr);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), kInvalidValue);
  }
  // kind 越界
  {
    cudaMemcpy3DParms p = base(host.data());
    p.kind = static_cast<cudaMemcpyKind>(99);
    const cudaError_t our_rc = ours(&p);
    const cudaError_t official_rc = official(&p);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), kInvalidMemcpyDirection);
  }
  // srcPtr 与 srcArray 同时为空 / 同时非空
  {
    cudaMemcpy3DParms p = base(host.data());
    p.srcPtr.ptr = nullptr;
    const cudaError_t our_rc = ours(&p);
    const cudaError_t official_rc = official(&p);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), kInvalidValue);
  }
  // ysize = 0 且 depth > 1 → 12
  {
    cudaMemcpy3DParms p = base(host.data());
    p.srcPtr.ysize = 0;
    p.dstPtr.ysize = 0;
    const cudaError_t our_rc = ours(&p);
    const cudaError_t official_rc = official(&p);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), kInvalidPitchValue);
  }
  // ysize < height → 12
  {
    cudaMemcpy3DParms p = base(host.data());
    p.srcPtr.ysize = 2;
    p.dstPtr.ysize = 2;
    const cudaError_t our_rc = ours(&p);
    const cudaError_t official_rc = official(&p);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), kInvalidPitchValue);
  }
  // ysize = 0 且 depth == 1 → 合法
  {
    cudaMemcpy3DParms p = base(host.data());
    p.srcPtr.ysize = 0;
    p.dstPtr.ysize = 0;
    p.extent = cudaExtent{width, height, 1};
    const cudaError_t our_rc = ours(&p);
    const cudaError_t official_rc = official(&p);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
  }
  // 指针侧的 srcPos.x / srcPos.y 非零 → 1（驱动拒绝非零的 X/Y 偏移）
  {
    cudaMemcpy3DParms p = base(host.data());
    p.srcPos = cudaPos{8, 0, 0};
    const cudaError_t our_rc = ours(&p);
    const cudaError_t official_rc = official(&p);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
  }
  {
    cudaMemcpy3DParms p = base(host.data());
    p.srcPos = cudaPos{0, 1, 0};
    const cudaError_t our_rc = ours(&p);
    const cudaError_t official_rc = official(&p);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
  }
}

// ── 3D 里的 array 操作数：字节级相等 ──────────────────────────────────────
TEST(RuntimeMemcpy2D3D, Memcpy3DWithArrayOperandMatchesOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  Memcpy3DFn ours = ProductSymbol<Memcpy3DFn>("cudaMemcpy3D");
  Memcpy3DFn official = OfficialSymbol<Memcpy3DFn>("cudaMemcpy3D");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  cudaChannelFormatDesc desc = {};
  desc.x = 8;
  desc.f = cudaChannelFormatKindSigned;
  cudaArray_t our_array = nullptr;
  cudaArray_t official_array = nullptr;
  if (helpers.malloc_array_fn(&our_array, &desc, 64, 16, 0) != cudaSuccess ||
      helpers.malloc_array_fn(&official_array, &desc, 64, 16, 0) != cudaSuccess) {
    SKIP_TEST("cudaMallocArray 失败");
  }
  // ⚠️ 比对前先清零（ISSUE-0006 / SA-0057；与下面 float 用例同理由）：
  //   cudaMallocArray 不清零、驱动又复用已释放内存 → 「3D 拷贝没写到的区域」
  //   是两边各自的脏数据 → 下面整幅 64×16 的逐字节比对不成立（只有 16×4 被写）。
  //   清零用官方 ToArray（cudaMemset 对 array 句柄返回 1，见 ClearArray）；
  //   清零后**读回验证全 0**。
  ASSERT_TRUE(ClearArray(our_array, 64, 16));
  ASSERT_TRUE(ClearArray(official_array, 64, 16));
  EXPECT_EQ(CountNonZeroBytes(our_array, 64, 16), 0L);
  EXPECT_EQ(CountNonZeroBytes(official_array, 64, 16), 0L);

  const size_t width = 16;   // array 元素（1 字节）
  const size_t height = 4;
  const size_t depth = 1;
  std::vector<unsigned char> host(64 * 16, 0);
  FillPattern(host.data(), host.size(), 41);

  cudaMemcpy3DParms params = {};
  params.srcPtr.ptr = host.data();
  params.srcPtr.pitch = 64;
  params.srcPtr.ysize = height;
  params.dstArray = our_array;
  params.extent = cudaExtent{width, height, depth};
  params.kind = cudaMemcpyHostToDevice;

  cudaMemcpy3DParms official_params = params;
  official_params.dstArray = official_array;

  const cudaError_t our_rc = ours(&params);
  const cudaError_t official_rc = official(&official_params);
  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
  EXPECT_EQ(static_cast<int>(our_rc), 0);
  EXPECT_EQ(CompareArrays(our_array, official_array, 64, 16, 64), static_cast<size_t>(0));

  // ② **float 数组**（元素大小 4 字节）→ 验证「extent 以数组元素为单位」
  //    extent.width = 16（元素）→ 应该写 16 个 float（= 64 字节）。
  {
    cudaChannelFormatDesc desc32 = {};
    desc32.x = 32;
    desc32.f = cudaChannelFormatKindFloat;
    cudaArray_t our_f = nullptr;
    cudaArray_t official_f = nullptr;
    if (helpers.malloc_array_fn(&our_f, &desc32, 64, 16, 0) != cudaSuccess ||
        helpers.malloc_array_fn(&official_f, &desc32, 64, 16, 0) != cudaSuccess) {
      SKIP_TEST("cudaMallocArray(float) 失败");
    }
    EXPECT_EQ(ArrayElementSize(our_f), static_cast<size_t>(4));

    // ⚠ cudaMallocArray **不清零** → 先把两个 array 都填成 0，
    //    否则「没写到的部分」是随机值 → 数不清写了多少个元素。
    //    （SA-0057：改走 ClearArray —— 同为官方 ToArray 全幅写 0，但**检查返回值**；
    //     原来的内联调用忽略返回值，属 ISSUE-0006 同类隐患。）
    ASSERT_TRUE(ClearArray(our_f, 64 * 4, 16));
    ASSERT_TRUE(ClearArray(official_f, 64 * 4, 16));

    // 源：非零的 float（i+1）→ 写进去的元素一眼能认出来
    std::vector<float> source(64 * 16, 0.0f);
    for (size_t i = 0; i < source.size(); ++i) {
      source[i] = static_cast<float>(i + 1);
    }
    cudaMemcpy3DParms p = {};
    p.srcPtr.ptr = source.data();
    p.srcPtr.pitch = 64 * 4;
    p.srcPtr.ysize = 4;
    p.dstArray = our_f;
    p.extent = cudaExtent{16, 4, 1};
    p.kind = cudaMemcpyHostToDevice;
    cudaMemcpy3DParms q = p;
    q.dstArray = official_f;
    const cudaError_t our_rc = ours(&p);
    const cudaError_t official_rc = official(&q);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), 0);

    // 读回：数第 0 行写了几个非零 float（期望 16 = 按「元素」解释；若按字节则只有 4）
    std::vector<float> back(64 * 16, -1.0f);
    Memcpy2DFromArrayFn from_array = OfficialSymbol<Memcpy2DFromArrayFn>("cudaMemcpy2DFromArray");
    ASSERT_TRUE(from_array != nullptr);
    from_array(back.data(), 64 * 4, our_f, 0, 0, 64 * 4, 16, cudaMemcpyDeviceToHost);
    int written = 0;
    for (int i = 0; i < 64; ++i) {
      if (back[i] != 0.0f) {
        ++written;
      }
    }
    EXPECT_EQ(written, 16);
    // 第 16 个元素必须还是 0（证明只写了 16 个元素，没有多写）
    EXPECT_EQ(back[16] == 0.0f, true);
    // 释放前清零（不给后来者留脏数据；与本文件 ZeroDimension 用例同一规矩，SA-0057 补上）。
    ASSERT_TRUE(ClearArray(our_f, 64 * 4, 16));
    ASSERT_TRUE(ClearArray(official_f, 64 * 4, 16));
    helpers.free_array_fn(our_f);
    helpers.free_array_fn(official_f);
  }

  // 释放前清零（不给后来者留脏数据；同上）。
  ASSERT_TRUE(ClearArray(our_array, 64, 16));
  ASSERT_TRUE(ClearArray(official_array, 64, 16));
  helpers.free_array_fn(our_array);
  helpers.free_array_fn(official_array);
}

// ── cudaMemcpy3DAsync：字节级相等 ──────────────────────────────────────────
TEST(RuntimeMemcpy2D3D, Memcpy3DAsyncMatchesOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  Memcpy3DAsyncFn ours = ProductSymbol<Memcpy3DAsyncFn>("cudaMemcpy3DAsync");
  Memcpy3DAsyncFn official = OfficialSymbol<Memcpy3DAsyncFn>("cudaMemcpy3DAsync");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  cudaStream_t stream = nullptr;
  if (helpers.stream_create_fn(&stream) != cudaSuccess) {
    SKIP_TEST("cudaStreamCreate 失败");
  }

  const size_t width = 64;
  const size_t height = 4;
  const size_t depth = 2;
  const size_t pitch = 96;
  const size_t total = pitch * height * depth;

  void* our_dst = nullptr;
  void* official_dst = nullptr;
  if (helpers.malloc_fn(&our_dst, total) != cudaSuccess ||
      helpers.malloc_fn(&official_dst, total) != cudaSuccess) {
    SKIP_TEST("cudaMalloc 失败");
  }
  if (!FillDevicePair(our_dst, official_dst, total, 43)) {
    SKIP_TEST("填充目标缓冲区失败");
  }
  std::vector<unsigned char> host(total, 0);
  FillPattern(host.data(), total, 47);

  cudaMemcpy3DParms params = {};
  params.srcPtr.ptr = host.data();
  params.srcPtr.pitch = pitch;
  params.srcPtr.ysize = height;
  params.dstPtr.ptr = our_dst;
  params.dstPtr.pitch = pitch;
  params.dstPtr.ysize = height;
  params.extent = cudaExtent{width, height, depth};
  params.kind = cudaMemcpyHostToDevice;

  cudaMemcpy3DParms official_params = params;
  official_params.dstPtr.ptr = official_dst;

  const cudaError_t our_rc = ours(&params, stream);
  const cudaError_t official_rc = official(&official_params, stream);
  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
  EXPECT_EQ(static_cast<int>(our_rc), 0);
  helpers.stream_sync_fn(stream);
  EXPECT_EQ(CompareDeviceBuffers(our_dst, official_dst, total), static_cast<size_t>(0));

  helpers.free_fn(our_dst);
  helpers.free_fn(official_dst);
  helpers.stream_destroy_fn(stream);
}

// ════════════════════════════════════════════════════════════════════════════
// cudaMemcpy3DBatchAsync
// ════════════════════════════════════════════════════════════════════════════

// ── 批量拷贝：字节级相等 + 三条硬约束的错误码 ─────────────────────────────
TEST(RuntimeMemcpy2D3D, Memcpy3DBatchAsyncMatchesOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  Memcpy3DBatchAsyncFn ours = ProductSymbol<Memcpy3DBatchAsyncFn>("cudaMemcpy3DBatchAsync");
  Memcpy3DBatchAsyncFn official =
      OfficialSymbol<Memcpy3DBatchAsyncFn>("cudaMemcpy3DBatchAsync");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  cudaStream_t stream = nullptr;
  if (helpers.stream_create_fn(&stream) != cudaSuccess) {
    SKIP_TEST("cudaStreamCreate 失败");
  }

  const size_t total = 1 << 20;
  void* our_dst = nullptr;
  void* official_dst = nullptr;
  void* our_dst2 = nullptr;
  void* official_dst2 = nullptr;
  if (helpers.malloc_fn(&our_dst, total) != cudaSuccess ||
      helpers.malloc_fn(&official_dst, total) != cudaSuccess ||
      helpers.malloc_fn(&our_dst2, total) != cudaSuccess ||
      helpers.malloc_fn(&official_dst2, total) != cudaSuccess) {
    SKIP_TEST("cudaMalloc 失败");
  }
  if (!FillDevicePair(our_dst, official_dst, total, 53) ||
      !FillDevicePair(our_dst2, official_dst2, total, 59)) {
    SKIP_TEST("填充目标缓冲区失败");
  }
  std::vector<unsigned char> host(total, 0);
  FillPattern(host.data(), total, 61);

  auto make_op = [](void* src, void* dst) {
    cudaMemcpy3DBatchOp op = {};
    op.src.type = cudaMemcpyOperandTypePointer;
    op.src.op.ptr.ptr = src;
    op.src.op.ptr.rowLength = 256;
    op.src.op.ptr.layerHeight = 4;
    op.dst.type = cudaMemcpyOperandTypePointer;
    op.dst.op.ptr.ptr = dst;
    op.dst.op.ptr.rowLength = 256;
    op.dst.op.ptr.layerHeight = 4;
    op.extent = cudaExtent{256, 4, 2};
    op.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    op.flags = 0;
    return op;
  };

  // ① 正常路径（真实流）
  {
    cudaMemcpy3DBatchOp our_op = make_op(host.data(), our_dst);
    cudaMemcpy3DBatchOp official_op = make_op(host.data(), official_dst);
    const cudaError_t our_rc = ours(1, &our_op, 0, stream);
    const cudaError_t official_rc = official(1, &official_op, 0, stream);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), 0);
    helpers.stream_sync_fn(stream);
    EXPECT_EQ(CompareDeviceBuffers(our_dst, official_dst, total), static_cast<size_t>(0));
  }
  // ② 两个 op
  {
    cudaMemcpy3DBatchOp our_ops[2] = {make_op(host.data(), our_dst), make_op(host.data(), our_dst2)};
    cudaMemcpy3DBatchOp official_ops[2] = {make_op(host.data(), official_dst),
                                           make_op(host.data(), official_dst2)};
    const cudaError_t our_rc = ours(2, our_ops, 0, stream);
    const cudaError_t official_rc = official(2, official_ops, 0, stream);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), 0);
    helpers.stream_sync_fn(stream);
    EXPECT_EQ(CompareDeviceBuffers(our_dst2, official_dst2, total), static_cast<size_t>(0));
  }
  // ③ 默认流 → 1；legacy 流 → 1；numOps=0 → 1；flags != 0 → 1；opList=NULL → 1
  {
    cudaMemcpy3DBatchOp op = make_op(host.data(), our_dst);
    EXPECT_EQ(static_cast<int>(ours(1, &op, 0, nullptr)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(ours(1, &op, 0, cudaStreamLegacy)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(ours(0, &op, 0, stream)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(ours(1, &op, 0xFFULL, stream)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(ours(1, nullptr, 0, stream)), kInvalidValue);
    // 与官方对照
    const cudaError_t official_default_stream = official(1, &op, 0, nullptr);
    EXPECT_EQ(static_cast<int>(official_default_stream), kInvalidValue);
  }

  helpers.free_fn(our_dst);
  helpers.free_fn(official_dst);
  helpers.free_fn(our_dst2);
  helpers.free_fn(official_dst2);
  helpers.stream_destroy_fn(stream);
}

// ════════════════════════════════════════════════════════════════════════════
// cudaMemcpy3DPeer / cudaMemcpy3DPeerAsync
// ════════════════════════════════════════════════════════════════════════════

// ── peer 拷贝：错误路径必须与官方完全一致 ─────────────────────────────────
//
// ⚠ 本机只有 1 张卡（RTX 4070 Laptop）→ **无法开 peer access** →
//   peer 拷贝的**成功路径无法在本机验证**（已列入交付说明的请求项）。
//   本用例只验证「错误路径两侧一致」+「device 不存在时的错误码」。
TEST(RuntimeMemcpy2D3D, Memcpy3DPeerErrorPathsMatchOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  Memcpy3DPeerFn ours = ProductSymbol<Memcpy3DPeerFn>("cudaMemcpy3DPeer");
  Memcpy3DPeerFn official = OfficialSymbol<Memcpy3DPeerFn>("cudaMemcpy3DPeer");
  Memcpy3DPeerAsyncFn our_async =
      ProductSymbol<Memcpy3DPeerAsyncFn>("cudaMemcpy3DPeerAsync");
  Memcpy3DPeerAsyncFn official_async =
      OfficialSymbol<Memcpy3DPeerAsyncFn>("cudaMemcpy3DPeerAsync");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);
  ASSERT_TRUE(our_async != nullptr);
  ASSERT_TRUE(official_async != nullptr);

  const OfficialHelpers& helpers = Official();
  const size_t width = 64;
  const size_t height = 4;
  const size_t depth = 2;
  const size_t pitch = 96;

  std::vector<unsigned char> host(pitch * height * depth, 0);
  FillPattern(host.data(), host.size(), 67);

  cudaPitchedPtr device = {};
  if (helpers.malloc3d_fn(&device, cudaExtent{width, height, depth}) != cudaSuccess) {
    SKIP_TEST("cudaMalloc3D 失败");
  }

  auto make_params = [&](int src_device, int dst_device) {
    cudaMemcpy3DPeerParms p = {};
    p.srcPtr.ptr = host.data();
    p.srcPtr.pitch = pitch;
    p.srcPtr.xsize = width;
    p.srcPtr.ysize = height;
    p.dstPtr = device;
    p.extent = cudaExtent{width, height, depth};
    p.srcDevice = src_device;
    p.dstDevice = dst_device;
    return p;
  };

  // 参数为 NULL
  {
    EXPECT_EQ(static_cast<int>(ours(nullptr)), static_cast<int>(official(nullptr)));
    EXPECT_EQ(static_cast<int>(ours(nullptr)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(our_async(nullptr, nullptr)),
              static_cast<int>(official_async(nullptr, nullptr)));
  }
  // 目的设备不存在
  {
    cudaMemcpy3DPeerParms p = make_params(0, 7);
    const cudaError_t our_rc = ours(&p);
    const cudaError_t official_rc = official(&p);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), kInvalidDevice);
  }
  // 同一张卡（无法开 peer access）→ 两侧必须一致
  {
    cudaMemcpy3DPeerParms p = make_params(0, 0);
    const cudaError_t our_rc = ours(&p);
    const cudaError_t official_rc = official(&p);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    // 官方实测：源是**宿主**指针 → 1（peer 路径要求指针是设备内存）
    EXPECT_EQ(static_cast<int>(official_rc), kInvalidValue);
  }
  // 源与目的**都是设备**指针 → 官方实测 0（成功），两侧必须一致
  {
    cudaMemcpy3DPeerParms p = {};
    p.srcPtr = device;
    p.dstPtr = device;
    p.extent = cudaExtent{width, height, depth};
    p.srcDevice = 0;
    p.dstDevice = 0;
    const cudaError_t our_rc = ours(&p);
    const cudaError_t official_rc = official(&p);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(official_rc), 0);
  }

  helpers.free_fn(device.ptr);
}

// ════════════════════════════════════════════════════════════════════════════
// 观测钩子：证明走的是本地路径（驱动 API）而不是转发
// ════════════════════════════════════════════════════════════════════════════

TEST(RuntimeMemcpy2D3D, LocalImplementationIsUsed) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  LocalCountFn count = ProductSymbol<LocalCountFn>("opencuda_cudart_memcpy_local_count");
  ASSERT_TRUE(count != nullptr);

  Memcpy2DFn ours = ProductSymbol<Memcpy2DFn>("cudaMemcpy2D");
  Memcpy2DFn official = OfficialSymbol<Memcpy2DFn>("cudaMemcpy2D");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  const size_t total = 64 * 4;
  void* device = nullptr;
  if (helpers.malloc_fn(&device, total) != cudaSuccess) {
    SKIP_TEST("cudaMalloc 失败");
  }
  std::vector<unsigned char> host(total, 0);

  const unsigned long long before = count();
  ours(device, 64, host.data(), 64, 64, 4, cudaMemcpyHostToDevice);
  const unsigned long long after = count();
  EXPECT_EQ(after, before + 1);

  // 官方那侧**不会**增加我们的计数（它走的是转发层）。
  official(device, 64, host.data(), 64, 64, 4, cudaMemcpyHostToDevice);
  EXPECT_EQ(count(), after);

  helpers.free_fn(device);
}

// ── 默认流的语义：必须是 **legacy**（实测结论，见 docs/runtime-surface.md）───
//
// 这是本批**最容易做错**的一点：runtime 的 stream == 0（cudaStreamDefault）
// 在**非 _ptsz 入口**里指的是 **legacy 默认流**（不是 per-thread）。
// 映射错了 → 框架的「默认流上排队」语义整个变样（可能死锁或假同步）。
//
// 判据：在一个**阻塞流**上跑一个长时间占用的内核，然后
//   ① 用 stream == 0 做 async 拷贝 + 在默认流上记事件 + 同步事件
//      → **必须被阻塞**（legacy 默认流与所有阻塞流串行）→ 耗时长；
//   ② 用 cudaStreamPerThread 做同样的事
//      → **不被阻塞**（per-thread 默认流与其它阻塞流互不串行）→ 耗时长。
//
// ⚠ **自旋内核必须有可观察的副作用**（写全局内存）：纯计数循环会被驱动的
//   JIT **优化掉**（实测：3e8 次与 2e10 次的耗时都是 ~1 ms → 循环根本没跑）。
//
// ⚠ 用**驱动 API** 装载手写的 PTX：单元测试是纯 g++ 编译的（CMakeLists
//   刻意不 enable_language(CUDA)），没有 .cu 通道；PTX 是公开可写的中间表示。
TEST(RuntimeMemcpy2D3D, DefaultStreamIsLegacyNotPerThread) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  // ── 装载自旋内核（驱动 API，全部 dlsym） ────────────────────────────────
  using DriverModuleLoadDataFn = CUresult (*)(CUmodule*, const void*);
  using DriverModuleGetFunctionFn = CUresult (*)(CUfunction*, CUmodule, const char*);
  using DriverLaunchKernelFn = CUresult (*)(CUfunction, unsigned, unsigned, unsigned,
                                             unsigned, unsigned, unsigned, unsigned,
                                             CUstream, void**, void**);
  static DriverModuleLoadDataFn module_load_data = nullptr;
  static DriverModuleGetFunctionFn module_get_function = nullptr;
  static DriverLaunchKernelFn launch_kernel = nullptr;
  static bool driver_tried = false;
  if (!driver_tried) {
    driver_tried = true;
    void* handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (handle != nullptr) {
      module_load_data = reinterpret_cast<DriverModuleLoadDataFn>(
          dlsym(handle, "cuModuleLoadData"));
      module_get_function = reinterpret_cast<DriverModuleGetFunctionFn>(
          dlsym(handle, "cuModuleGetFunction"));
      launch_kernel = reinterpret_cast<DriverLaunchKernelFn>(dlsym(handle, "cuLaunchKernel"));
    }
  }
  if (module_load_data == nullptr || module_get_function == nullptr ||
      launch_kernel == nullptr) {
    SKIP_TEST("驱动 API 不可用");
  }

  const char kSpinPtx[] =
      ".version 7.0\n"
      ".target sm_52\n"
      ".address_size 64\n"
      "\n"
      ".visible .entry opencuda_memcpy_spin_kernel(.param .u64 spin_ptr)\n"
      "{\n"
      "\t.reg .b64  %ptr;\n"
      "\t.reg .b64  %r0;\n"
      "\t.reg .b64  %r1;\n"
      "\t.reg .pred %p;\n"
      "\tld.param.u64 %ptr, [spin_ptr];\n"
      "\tmov.u64 %r1, 50000000;\n"
      "\tmov.u64 %r0, 0;\n"
      "L:\n"
      "\tadd.u64 %r0, %r0, 1;\n"
      "\tst.global.u64 [%ptr], %r0;\n"
      "\tsetp.lt.u64 %p, %r0, %r1;\n"
      "\t@%p bra L;\n"
      "\tret;\n"
      "}\n";

  CUmodule module = nullptr;
  if (module_load_data(&module, kSpinPtx) != CUDA_SUCCESS) {
    SKIP_TEST("cuModuleLoadData 失败");
  }
  CUfunction spin = nullptr;
  if (module_get_function(&spin, module, "opencuda_memcpy_spin_kernel") != CUDA_SUCCESS) {
    SKIP_TEST("cuModuleGetFunction 失败");
  }

  const OfficialHelpers& helpers = Official();
  cudaStream_t blocking = nullptr;
  if (helpers.stream_create_fn(&blocking) != cudaSuccess) {
    SKIP_TEST("cudaStreamCreate 失败");
  }
  cudaEvent_t event = nullptr;
  MemcpyEventCreateFn event_create = OfficialSymbol<MemcpyEventCreateFn>("cudaEventCreate");
  MemcpyEventDestroyFn event_destroy = OfficialSymbol<MemcpyEventDestroyFn>("cudaEventDestroy");
  if (event_create == nullptr || event_destroy == nullptr) {
    SKIP_TEST("cudaEventCreate 不可用");
  }
  if (event_create(&event) != cudaSuccess) {
    SKIP_TEST("cudaEventCreate 失败");
  }

  void* spin_cell = nullptr;
  if (helpers.malloc_fn(&spin_cell, 8) != cudaSuccess) {
    SKIP_TEST("cudaMalloc 失败");
  }
  void* device = nullptr;
  const size_t total = 64 * 4;
  if (helpers.malloc_fn(&device, total) != cudaSuccess) {
    SKIP_TEST("cudaMalloc 失败");
  }
  std::vector<unsigned char> host(total, 0);

  Memcpy2DAsyncFn ours = ProductSymbol<Memcpy2DAsyncFn>("cudaMemcpy2DAsync");
  ASSERT_TRUE(ours != nullptr);

  void* args[] = {&spin_cell};
  auto now_ms = []() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
  };

  // ① 默认流（stream == 0）→ 必须被阻塞流拖住
  double legacy_ms = 0.0;
  {
    launch_kernel(spin, 1, 1, 1, 1, 1, 1, 0, reinterpret_cast<CUstream>(blocking), args, nullptr);
    const double start = now_ms();
    ours(device, 64, host.data(), 64, 64, 4, cudaMemcpyHostToDevice, 0);
    helpers.stream_sync_fn(0);
    legacy_ms = now_ms() - start;
    helpers.stream_sync_fn(blocking);
  }
  // ② per-thread 默认流 → 不被阻塞
  double per_thread_ms = 0.0;
  {
    launch_kernel(spin, 1, 1, 1, 1, 1, 1, 0, reinterpret_cast<CUstream>(blocking), args, nullptr);
    const double start = now_ms();
    ours(device, 64, host.data(), 64, 64, 4, cudaMemcpyHostToDevice, cudaStreamPerThread);
    helpers.stream_sync_fn(cudaStreamPerThread);
    per_thread_ms = now_ms() - start;
    helpers.stream_sync_fn(blocking);
  }

  // 判据：默认流被阻塞（耗时长），per-thread 不被阻塞（耗时短）。
  // 门槛取 50 ms：自旋内核单独约 200 ms，噪声约 1 ms → 区分度足够。
  EXPECT_TRUE(legacy_ms > 50.0);
  EXPECT_TRUE(per_thread_ms < 50.0);
  EXPECT_TRUE(legacy_ms > per_thread_ms);

  helpers.free_fn(device);
  helpers.free_fn(spin_cell);
  event_destroy(event);
  helpers.stream_destroy_fn(blocking);
}

// ── 符号归属：产物里这 12 个符号属于**我们**，不是官方那一份 ───────────────
TEST(RuntimeMemcpy2D3D, ProductSymbolBelongsToUsNotToOfficialCopy) {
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
  for (const char* symbol : kTwelveSymbols) {
    void* address = dlsym(OpenProduct(), symbol);
    ASSERT_TRUE(address != nullptr);
    const std::string owner = OwnerPathOf(address);
    EXPECT_STR_EQ(owner, product);
  }
}
