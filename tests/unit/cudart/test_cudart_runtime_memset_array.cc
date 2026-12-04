// OpenCuda · 单元测试 · libcudart「2D/3D memset + array 1D 拷贝」这一族（9 个符号）
//
// 任务：T-m7-runtime-memset-array-copy · SA-0040
//
// ── 这一批在验证什么 ─────────────────────────────────────────────────────────
//
// 这一族**只搬字节 / 只置位字节**，没有数值误差 → 验收判据是**字节级相等**
// （含 pitch 的 padding 区域、array 未被覆盖的区域）。
//
// ── 验证策略：「同一进程、官方那侧 / 我们那侧、并排比对」 ────────────────────
//
// 对每一个符号：
//   * 从**产物**（我们那份）dlsym 取一份；
//   * 从**改名副本**（官方那份）dlsym 取一份；
//   * 在**同一个进程**里对**两块独立的缓冲区 / 两个独立的 array** 各做一次 → 比对：
//       - 返回值（必须**完全相等**）；
//       - 目标缓冲区 / array 的**每一个字节**（含 padding 与未覆盖区域）。
//
// ⚠️ **为什么要用「可辨识 pattern」**：如果只置了首行、或漏了某一段，
//   用全 0 的缓冲区就看不出差别 → 必须用 `buf[i] = (unsigned char)(i+1)`
//   这种每个字节都不同的 pattern，且缓冲区**先填成 0xCD 哨兵**。
//
// ⚠️ **为什么要两块独立缓冲区**：两块在操作前被填成**完全相同**的内容
//   → 操作后逐字节比对，任何「少拷 / 多拷 / 位置错位」都会被抓出来。
//
// ⚠️ **array 必须先清零**（SA-0034 实测踩到）：array 的内存不保证是零，
//   而且驱动会复用已释放的 array → 两个 array 拿到的是**两份内容不同**的
//   旧数据 → 比对整个 array 时失败。→ 分配后立刻清零，释放前再清零。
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
#include <string>
#include <vector>

#include "cublaslt/cublas_test_support.h"  // QueryDynamicSymbol / SymbolBinding（通用 ELF 解析）
#include "cudart/cudart_test_support.h"
#include "test_framework.h"

namespace {

using opencuda::cudart_test::OfficialSymbol;
using opencuda::cudart_test::ProductSymbol;

// ── 这 9 个符号的函数指针类型（**显式**写，不用 decltype）─────────────────
using Memset2DFn = cudaError_t (*)(void*, size_t, int, size_t, size_t);
using Memset2DAsyncFn = cudaError_t (*)(void*, size_t, int, size_t, size_t, cudaStream_t);
using Memset3DFn = cudaError_t (*)(cudaPitchedPtr, int, cudaExtent);
using Memset3DAsyncFn = cudaError_t (*)(cudaPitchedPtr, int, cudaExtent, cudaStream_t);
using ToArrayFn = cudaError_t (*)(cudaArray_t, size_t, size_t, const void*, size_t,
                                  cudaMemcpyKind);
using FromArrayFn = cudaError_t (*)(void*, cudaArray_const_t, size_t, size_t, size_t,
                                    cudaMemcpyKind);
using ToArrayAsyncFn = cudaError_t (*)(cudaArray_t, size_t, size_t, const void*, size_t,
                                       cudaMemcpyKind, cudaStream_t);
using FromArrayAsyncFn = cudaError_t (*)(void*, cudaArray_const_t, size_t, size_t, size_t,
                                         cudaMemcpyKind, cudaStream_t);
using A2AFn = cudaError_t (*)(cudaArray_t, size_t, size_t, cudaArray_const_t, size_t, size_t,
                              size_t, cudaMemcpyKind);
using LocalCountFn = unsigned long long (*)(void);

// 官方侧的常用辅助（都从改名副本取）—— **只用于准备与读回**，不参与被测调用。
using MallocFn = cudaError_t (*)(void**, size_t);
using FreeFn = cudaError_t (*)(void*);
using MemsetFn = cudaError_t (*)(void*, int, size_t);
using MemcpyFn = cudaError_t (*)(void*, const void*, size_t, cudaMemcpyKind);
using Malloc3DFn = cudaError_t (*)(cudaPitchedPtr*, cudaExtent);
using MallocArrayFn = cudaError_t (*)(cudaArray_t*, const cudaChannelFormatDesc*, size_t, size_t,
                                      unsigned int);
using Malloc3DArrayFn = cudaError_t (*)(cudaArray_t*, const cudaChannelFormatDesc*, cudaExtent,
                                        unsigned int);
using FreeArrayFn = cudaError_t (*)(cudaArray_t);
using StreamCreateFn = cudaError_t (*)(cudaStream_t*);
using StreamDestroyFn = cudaError_t (*)(cudaStream_t);
using StreamSyncFn = cudaError_t (*)(cudaStream_t);
using DeviceSyncFn = cudaError_t (*)(void);
using SetDeviceFn = cudaError_t (*)(int);
using ToArray2DFn = cudaError_t (*)(cudaArray_t, size_t, size_t, const void*, size_t, size_t,
                                    size_t, cudaMemcpyKind);
using FromArray2DFn = cudaError_t (*)(void*, size_t, cudaArray_const_t, size_t, size_t, size_t,
                                      size_t, cudaMemcpyKind);

// 这 9 个符号（产物级检查用）。
const char* const kNineSymbols[] = {
    "cudaMemset2D",           "cudaMemset2DAsync",      "cudaMemset3D",
    "cudaMemset3DAsync",      "cudaMemcpyToArray",      "cudaMemcpyFromArray",
    "cudaMemcpyToArrayAsync", "cudaMemcpyFromArrayAsync", "cudaMemcpyArrayToArray",
};

// 官方实测（2026-12-04，CUDA 13.0）的行为常量。
constexpr int kInvalidValue = 1;            // cudaErrorInvalidValue
constexpr int kInvalidMemcpyDirection = 21; // cudaErrorInvalidMemcpyDirection
constexpr int kInvalidResourceHandle = 400; // cudaErrorInvalidResourceHandle

// ── 官方侧的辅助函数（都从改名副本取）────────────────────────────────────
struct OfficialHelpers {
  MallocFn malloc_fn = nullptr;
  FreeFn free_fn = nullptr;
  MemsetFn memset_fn = nullptr;
  MemcpyFn memcpy_fn = nullptr;
  Malloc3DFn malloc3d_fn = nullptr;
  MallocArrayFn malloc_array_fn = nullptr;
  Malloc3DArrayFn malloc3d_array_fn = nullptr;
  FreeArrayFn free_array_fn = nullptr;
  StreamCreateFn stream_create_fn = nullptr;
  StreamDestroyFn stream_destroy_fn = nullptr;
  StreamSyncFn stream_sync_fn = nullptr;
  DeviceSyncFn device_sync_fn = nullptr;
  SetDeviceFn set_device_fn = nullptr;
  ToArray2DFn to_array2d_fn = nullptr;
  FromArray2DFn from_array2d_fn = nullptr;
  bool ok = false;
};

const OfficialHelpers& Official() {
  static OfficialHelpers helpers;
  static bool tried = false;
  if (!tried) {
    tried = true;
    helpers.malloc_fn = OfficialSymbol<MallocFn>("cudaMalloc");
    helpers.free_fn = OfficialSymbol<FreeFn>("cudaFree");
    helpers.memset_fn = OfficialSymbol<MemsetFn>("cudaMemset");
    helpers.memcpy_fn = OfficialSymbol<MemcpyFn>("cudaMemcpy");
    helpers.malloc3d_fn = OfficialSymbol<Malloc3DFn>("cudaMalloc3D");
    helpers.malloc_array_fn = OfficialSymbol<MallocArrayFn>("cudaMallocArray");
    helpers.malloc3d_array_fn = OfficialSymbol<Malloc3DArrayFn>("cudaMalloc3DArray");
    helpers.free_array_fn = OfficialSymbol<FreeArrayFn>("cudaFreeArray");
    helpers.stream_create_fn = OfficialSymbol<StreamCreateFn>("cudaStreamCreate");
    helpers.stream_destroy_fn = OfficialSymbol<StreamDestroyFn>("cudaStreamDestroy");
    helpers.stream_sync_fn = OfficialSymbol<StreamSyncFn>("cudaStreamSynchronize");
    helpers.device_sync_fn = OfficialSymbol<DeviceSyncFn>("cudaDeviceSynchronize");
    helpers.set_device_fn = OfficialSymbol<SetDeviceFn>("cudaSetDevice");
    helpers.to_array2d_fn = OfficialSymbol<ToArray2DFn>("cudaMemcpy2DToArray");
    helpers.from_array2d_fn = OfficialSymbol<FromArray2DFn>("cudaMemcpy2DFromArray");
    helpers.ok = helpers.malloc_fn != nullptr && helpers.free_fn != nullptr &&
                 helpers.memset_fn != nullptr && helpers.memcpy_fn != nullptr &&
                 helpers.malloc3d_fn != nullptr && helpers.malloc_array_fn != nullptr &&
                 helpers.malloc3d_array_fn != nullptr && helpers.free_array_fn != nullptr &&
                 helpers.stream_create_fn != nullptr && helpers.stream_destroy_fn != nullptr &&
                 helpers.stream_sync_fn != nullptr && helpers.device_sync_fn != nullptr &&
                 helpers.set_device_fn != nullptr && helpers.to_array2d_fn != nullptr &&
                 helpers.from_array2d_fn != nullptr;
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

// 统一的前置检查：产物 + 改名副本 + 官方 runtime。
bool Ready() {
  if (opencuda::cudart_test::OpenProduct() == nullptr) {
    return false;
  }
  if (opencuda::cudart_test::OpenOfficialCopy() == nullptr) {
    return false;
  }
  return EnsureRuntimeReady();
}

// 可辨识 pattern（每个字节都不同）。
std::vector<unsigned char> Pattern(size_t count) {
  std::vector<unsigned char> buffer(count, 0);
  for (size_t i = 0; i < count; ++i) {
    buffer[i] = static_cast<unsigned char>(i + 1);
  }
  return buffer;
}

// 把两块设备缓冲区填成**完全相同**的内容（哨兵 0xCD）。
bool FillDevicePair(void* first, void* second, size_t count) {
  const OfficialHelpers& helpers = Official();
  return helpers.memset_fn(first, 0xCD, count) == cudaSuccess &&
         helpers.memset_fn(second, 0xCD, count) == cudaSuccess;
}

// 逐字节比对两块设备缓冲区（**含 padding**）。返回不同的字节数。
size_t CompareDeviceBuffers(const void* first, const void* second, size_t count) {
  const OfficialHelpers& helpers = Official();
  std::vector<unsigned char> a(count, 0);
  std::vector<unsigned char> b(count, 0);
  if (helpers.memcpy_fn(a.data(), first, count, cudaMemcpyDeviceToHost) != cudaSuccess ||
      helpers.memcpy_fn(b.data(), second, count, cudaMemcpyDeviceToHost) != cudaSuccess) {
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

// ── array 工具 ─────────────────────────────────────────────────────────────
//
// ⚠️ 读回与清零都用**官方**的 cudaMemcpy2DToArray / cudaMemcpy2DFromArray，
//   这样比对的是「被测符号本身」而不是我们自己的读回路径。
constexpr size_t kArrayWidth = 64;   // 元素
constexpr size_t kArrayHeight = 16;  // 行
constexpr size_t kRowBytes = 64;     // 1 字节元素 → 64 字节/行
constexpr size_t kArrayBytes = kRowBytes * kArrayHeight;

// ⚠️ 返回**引用**（函数内 static）—— 调用点要写 `&Int8Desc()`，
//   返回值的话就是「取右值的地址」→ 编译错误（实测）。
const cudaChannelFormatDesc& Int8Desc() {
  static const cudaChannelFormatDesc desc = [] {
    cudaChannelFormatDesc d = {};
    d.x = 8;
    d.f = cudaChannelFormatKindSigned;
    return d;
  }();
  return desc;
}

const cudaChannelFormatDesc& FloatDesc() {
  static const cudaChannelFormatDesc desc = [] {
    cudaChannelFormatDesc d = {};
    d.x = 32;
    d.f = cudaChannelFormatKindFloat;
    return d;
  }();
  return desc;
}

// 分配一个 array 并**立刻清零**（array 内存不保证是零，驱动还会复用）。
cudaArray_t NewClearedArray(const cudaChannelFormatDesc& desc, size_t width, size_t height,
                            size_t row_bytes) {  const OfficialHelpers& helpers = Official();
  cudaArray_t array = nullptr;
  if (helpers.malloc_array_fn(&array, &desc, width, height, 0) != cudaSuccess) {
    return nullptr;
  }
  std::vector<unsigned char> zeros(row_bytes * height, 0);
  if (helpers.to_array2d_fn(array, 0, 0, zeros.data(), row_bytes, row_bytes, height,
                            cudaMemcpyHostToDevice) != cudaSuccess) {
    helpers.free_array_fn(array);
    return nullptr;
  }
  return array;
}

// 释放前再清零（不给后来者留脏数据）。
void ReleaseArray(cudaArray_t array, size_t row_bytes, size_t height) {
  const OfficialHelpers& helpers = Official();
  if (array == nullptr) {
    return;
  }
  std::vector<unsigned char> zeros(row_bytes * height, 0);
  helpers.to_array2d_fn(array, 0, 0, zeros.data(), row_bytes, row_bytes, height,
                        cudaMemcpyHostToDevice);
  helpers.free_array_fn(array);
}

// 用官方 2D 读回整个 array。
std::vector<unsigned char> ReadWholeArray(cudaArray_t array, size_t row_bytes, size_t height) {
  const OfficialHelpers& helpers = Official();
  std::vector<unsigned char> out(row_bytes * height, 0);
  helpers.from_array2d_fn(out.data(), row_bytes, array, 0, 0, row_bytes, height,
                          cudaMemcpyDeviceToHost);
  return out;
}

// 逐字节比对两个 array（**含未覆盖区域**）。返回不同的字节数。
size_t CompareArrays(cudaArray_t first, cudaArray_t second, size_t row_bytes, size_t height) {
  const std::vector<unsigned char> a = ReadWholeArray(first, row_bytes, height);
  const std::vector<unsigned char> b = ReadWholeArray(second, row_bytes, height);
  size_t differences = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] != b[i]) {
      ++differences;
    }
  }
  return differences;
}

// 逐字节比对两个宿主缓冲区。返回不同的字节数。
size_t CompareHost(const std::vector<unsigned char>& a, const std::vector<unsigned char>& b) {
  if (a.size() != b.size()) {
    return static_cast<size_t>(-1);
  }
  size_t differences = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] != b[i]) {
      ++differences;
    }
  }
  return differences;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 产物级：这 9 个符号必须是【强定义】（T），不是弱桩（W）
// ════════════════════════════════════════════════════════════════════════════

TEST(RuntimeMemsetArray, ProductExportsNineStrongDefinitions) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  for (const char* symbol : kNineSymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == opencuda::cublas_test::SymbolBinding::kGlobal);
  }
}

// ── 产物**不得**在链接期引用驱动 API ───────────────────────────────────────
//
// 判据：产物的 .dynsym 里**不能**出现任何 cuMemset* / cuMemcpy* 的 UND 条目。
TEST(RuntimeMemsetArray, ProductHasNoLinkTimeDriverDependency) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  const char* const driver_symbols[] = {
      "cuMemsetD2D8",     "cuMemsetD2D8_v2",   "cuMemsetD2D8Async",
      "cuMemsetD8",       "cuMemsetD8_v2",     "cuMemsetD8Async",
      "cuMemcpy2D",       "cuMemcpy2D_v2",     "cuMemcpy2DAsync",
      "cuMemcpy2DAsync_v2", "cuMemcpyHtoA_v2", "cuMemcpyAtoH_v2",
      "cuMemcpyAtoA_v2",  "cuMemcpyDtoA_v2",   "cuMemcpyAtoD_v2",
      "cuMemcpyHtoAAsync_v2", "cuMemcpyAtoHAsync_v2",
      "cuPointerGetAttribute", "cuInit",
  };
  for (const char* symbol : driver_symbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_FALSE(info.defined);
  }
}

// ── 本地路径计数（证明走的是驱动直通，不是转发）────────────────────────────
TEST(RuntimeMemsetArray, LocalPathIsUsedNotForwarded) {
  if (!Ready()) {
    SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  }
  LocalCountFn counter = ProductSymbol<LocalCountFn>("opencuda_cudart_memset_array_local_count");
  ASSERT_TRUE(counter != nullptr);
  Memset2DFn ours = ProductSymbol<Memset2DFn>("cudaMemset2D");
  ASSERT_TRUE(ours != nullptr);

  const OfficialHelpers& helpers = Official();
  void* device = nullptr;
  if (helpers.malloc_fn(&device, 96 * 4) != cudaSuccess) {
    SKIP_TEST("cudaMalloc 失败");
  }
  const unsigned long long before = counter();
  EXPECT_EQ(static_cast<int>(ours(device, 96, 0x5A, 64, 4)), 0);
  const unsigned long long after = counter();
  EXPECT_TRUE(after == before + 1);
  helpers.device_sync_fn();
  helpers.free_fn(device);
}

// ════════════════════════════════════════════════════════════════════════════
// cudaMemset2D
// ════════════════════════════════════════════════════════════════════════════

// ── 正常路径：字节级相等（**含 pitch 的 padding 区域**）────────────────────
//
// ⚠️ 实测：官方**不置** padding（padding 保持哨兵 0xCD）→ 比对整块缓冲区
//   就能同时验证「行内被置位」与「padding 未被碰」。
TEST(RuntimeMemsetArray, Memset2DBytesMatchOfficialExactly) {
  if (!Ready()) {
    SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  }
  Memset2DFn ours = ProductSymbol<Memset2DFn>("cudaMemset2D");
  Memset2DFn official = OfficialSymbol<Memset2DFn>("cudaMemset2D");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();

  struct Case {
    size_t width;
    size_t height;
    size_t pitch_padding;
    int value;
  };
  const Case cases[] = {
      {64, 4, 32, 0xAB},  // padding 存在
      {64, 4, 0, 0xAB},   // pitch == width
      {1, 1, 0, 0x7F},
      {255, 7, 17, 0x01},
      {64, 1, 32, 0xAB},  // height == 1 → pitch 被忽略
      {64, 4, 32, 0x1234},  // value 截断到低 8 位
      {64, 4, 32, -1},      // 0xFF
      {64, 4, 32, 256},     // 0x00
      {64, 4, 32, 0},       // 0x00
  };

  for (const Case& c : cases) {
    const size_t pitch = c.width + c.pitch_padding;
    const size_t alloc_pitch = pitch < 96 ? 96 : pitch;
    const size_t alloc_height = c.height < 4 ? 4 : c.height;
    const size_t total = alloc_pitch * alloc_height;

    void* our_dst = nullptr;
    void* official_dst = nullptr;
    if (helpers.malloc_fn(&our_dst, total) != cudaSuccess ||
        helpers.malloc_fn(&official_dst, total) != cudaSuccess) {
      SKIP_TEST("cudaMalloc 失败");
    }
    if (!FillDevicePair(our_dst, official_dst, total)) {
      SKIP_TEST("填充目标缓冲区失败");
    }

    const cudaError_t our_rc = ours(our_dst, pitch, c.value, c.width, c.height);
    const cudaError_t official_rc = official(official_dst, pitch, c.value, c.width, c.height);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), 0);
    helpers.device_sync_fn();

    EXPECT_EQ(CompareDeviceBuffers(our_dst, official_dst, total), static_cast<size_t>(0));

    helpers.free_fn(our_dst);
    helpers.free_fn(official_dst);
  }
}

// ── value 的截断语义（§九.3）────────────────────────────────────────────────
//
// 实测：官方把 `int value` **截断到低 8 位**（0x1234 → 0x34；-1 → 0xFF；
// 256 → 0x00），不报错。
TEST(RuntimeMemsetArray, Memset2DValueIsTruncatedToLowEightBits) {
  if (!Ready()) {
    SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  }
  Memset2DFn ours = ProductSymbol<Memset2DFn>("cudaMemset2D");
  ASSERT_TRUE(ours != nullptr);

  const OfficialHelpers& helpers = Official();
  struct Case {
    int value;
    unsigned char expected;
  };
  const Case cases[] = {
      {0x1234, 0x34}, {-1, 0xFF}, {256, 0x00}, {0x1FF, 0xFF}, {0xAB, 0xAB}, {0, 0x00},
  };
  for (const Case& c : cases) {
    const size_t total = 96 * 4;
    void* device = nullptr;
    if (helpers.malloc_fn(&device, total) != cudaSuccess) {
      SKIP_TEST("cudaMalloc 失败");
    }
    helpers.memset_fn(device, 0xCD, total);
    EXPECT_EQ(static_cast<int>(ours(device, 96, c.value, 64, 4)), 0);
    helpers.device_sync_fn();
    std::vector<unsigned char> back(total, 0);
    helpers.memcpy_fn(back.data(), device, total, cudaMemcpyDeviceToHost);
    // 行内全部等于期望值
    bool row_ok = true;
    for (size_t r = 0; r < 4; ++r) {
      for (size_t x = 0; x < 64; ++x) {
        if (back[r * 96 + x] != c.expected) {
          row_ok = false;
        }
      }
    }
    EXPECT_TRUE(row_ok);
    // padding 保持哨兵（官方不置 padding）
    bool pad_ok = true;
    for (size_t r = 0; r < 4; ++r) {
      for (size_t x = 64; x < 96; ++x) {
        if (back[r * 96 + x] != 0xCD) {
          pad_ok = false;
        }
      }
    }
    EXPECT_TRUE(pad_ok);
    helpers.free_fn(device);
  }
}

// ── 错误路径 + 校验顺序（每个符号都测了「两个参数同时非法」）────────────────
TEST(RuntimeMemsetArray, Memset2DErrorPathsAndValidationOrder) {
  if (!Ready()) {
    SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  }
  Memset2DFn ours = ProductSymbol<Memset2DFn>("cudaMemset2D");
  Memset2DFn official = OfficialSymbol<Memset2DFn>("cudaMemset2D");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  const size_t total = 96 * 4;
  void* device = nullptr;
  if (helpers.malloc_fn(&device, total) != cudaSuccess) {
    SKIP_TEST("cudaMalloc 失败");
  }
  std::vector<unsigned char> host(total, 0xCD);

  struct Case {
    const char* tag;
    void* dev_ptr;
    size_t pitch;
    size_t width;
    size_t height;
    int expected;  // -1 = 只要求与官方一致
  };
  const Case cases[] = {
      // ── 单个参数非法 ──
      {"devPtr=NULL", nullptr, 96, 64, 4, kInvalidValue},
      {"pitch<width", device, 8, 64, 4, kInvalidValue},
      {"pitch=0", device, 0, 64, 4, kInvalidValue},
      {"devPtr=宿主指针", host.data(), 96, 64, 4, kInvalidValue},
      {"width=0", device, 96, 0, 4, 0},
      {"height=0", device, 96, 64, 0, 0},
      {"width=0,height=0", device, 96, 0, 0, 0},
      {"height=1,pitch<width", device, 8, 64, 1, 0},
      {"height=1,pitch=0", device, 0, 64, 1, 0},
      // ── 两个参数同时非法（校验顺序）──
      {"NULL + pitch<width", nullptr, 8, 64, 4, kInvalidValue},
      {"NULL + pitch=0", nullptr, 0, 64, 4, kInvalidValue},
      {"NULL + width=0", nullptr, 96, 0, 4, 0},
      {"NULL + height=0", nullptr, 96, 64, 0, 0},
      {"pitch<width + width=0", device, 8, 0, 4, 0},
      {"NULL + pitch<width + height=1", nullptr, 8, 64, 1, kInvalidValue},
  };

  for (const Case& c : cases) {
    const cudaError_t our_rc = ours(c.dev_ptr, c.pitch, 0xAB, c.width, c.height);
    const cudaError_t official_rc = official(c.dev_ptr, c.pitch, 0xAB, c.width, c.height);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    if (c.expected >= 0) {
      EXPECT_EQ(static_cast<int>(our_rc), c.expected);
    }
  }
  helpers.free_fn(device);
}

// ── cudaMemset2DAsync：字节级相等 + 四种流 ────────────────────────────────
TEST(RuntimeMemsetArray, Memset2DAsyncMatchesOfficial) {
  if (!Ready()) {
    SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  }
  Memset2DAsyncFn ours = ProductSymbol<Memset2DAsyncFn>("cudaMemset2DAsync");
  Memset2DAsyncFn official = OfficialSymbol<Memset2DAsyncFn>("cudaMemset2DAsync");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  cudaStream_t stream = nullptr;
  if (helpers.stream_create_fn(&stream) != cudaSuccess) {
    SKIP_TEST("cudaStreamCreate 失败");
  }
  cudaStream_t legacy = reinterpret_cast<cudaStream_t>(0x1);
  cudaStream_t per_thread = reinterpret_cast<cudaStream_t>(0x2);
  const cudaStream_t streams[] = {stream, nullptr, legacy, per_thread};

  const size_t total = 96 * 4;
  for (cudaStream_t s : streams) {
    void* our_dst = nullptr;
    void* official_dst = nullptr;
    if (helpers.malloc_fn(&our_dst, total) != cudaSuccess ||
        helpers.malloc_fn(&official_dst, total) != cudaSuccess) {
      SKIP_TEST("cudaMalloc 失败");
    }
    if (!FillDevicePair(our_dst, official_dst, total)) {
      SKIP_TEST("填充目标缓冲区失败");
    }
    const cudaError_t our_rc = ours(our_dst, 96, 0xAB, 64, 4, s);
    const cudaError_t official_rc = official(official_dst, 96, 0xAB, 64, 4, s);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), 0);
    helpers.device_sync_fn();
    EXPECT_EQ(CompareDeviceBuffers(our_dst, official_dst, total), static_cast<size_t>(0));
    helpers.free_fn(our_dst);
    helpers.free_fn(official_dst);
  }

  // 错误路径与同步版一致
  struct Case {
    void* dev_ptr;
    size_t pitch;
    size_t width;
    size_t height;
    int expected;
  };
  const Case cases[] = {
      {nullptr, 96, 64, 4, kInvalidValue}, {nullptr, 8, 64, 4, kInvalidValue},
      {nullptr, 96, 0, 4, 0},               {nullptr, 96, 64, 0, 0},
  };
  void* device = nullptr;
  if (helpers.malloc_fn(&device, total) == cudaSuccess) {
    for (const Case& c : cases) {
      const cudaError_t our_rc = ours(c.dev_ptr, c.pitch, 0xAB, c.width, c.height, stream);
      const cudaError_t official_rc = official(c.dev_ptr, c.pitch, 0xAB, c.width, c.height, stream);
      EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
      EXPECT_EQ(static_cast<int>(our_rc), c.expected);
    }
    helpers.free_fn(device);
  }
  helpers.stream_destroy_fn(stream);
}

// ════════════════════════════════════════════════════════════════════════════
// cudaMemset3D（**自己拼**：逐层 2D memset）
// ════════════════════════════════════════════════════════════════════════════

// ── 正常路径：字节级相等（**含 padding、层间空隙**）────────────────────────
TEST(RuntimeMemsetArray, Memset3DBytesMatchOfficialExactly) {
  if (!Ready()) {
    SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  }
  Memset3DFn ours = ProductSymbol<Memset3DFn>("cudaMemset3D");
  Memset3DFn official = OfficialSymbol<Memset3DFn>("cudaMemset3D");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();

  struct Case {
    size_t width;
    size_t height;
    size_t depth;
    int value;
  };
  const Case cases[] = {
      {64, 4, 2, 0xAB},   {64, 4, 1, 0xAB},   {64, 4, 3, 0xAB},  {32, 2, 2, 0x5A},
      {64, 4, 2, 0x1234},  // value 截断
      {64, 4, 2, -1},      // 0xFF
      {128, 4, 2, 0xAB},   // width > xsize（官方不校验）
  };

  for (const Case& c : cases) {
    cudaPitchedPtr our_dst = {};
    cudaPitchedPtr official_dst = {};
    if (helpers.malloc3d_fn(&our_dst, cudaExtent{64, 4, 3}) != cudaSuccess ||
        helpers.malloc3d_fn(&official_dst, cudaExtent{64, 4, 3}) != cudaSuccess) {
      SKIP_TEST("cudaMalloc3D 失败");
    }
    const size_t total = our_dst.pitch * our_dst.ysize * 3;
    if (!FillDevicePair(our_dst.ptr, official_dst.ptr, total)) {
      SKIP_TEST("填充目标缓冲区失败");
    }

    const cudaError_t our_rc =
        ours(our_dst, c.value, cudaExtent{c.width, c.height, c.depth});
    const cudaError_t official_rc =
        official(official_dst, c.value, cudaExtent{c.width, c.height, c.depth});
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), 0);
    helpers.device_sync_fn();

    EXPECT_EQ(CompareDeviceBuffers(our_dst.ptr, official_dst.ptr, total),
              static_cast<size_t>(0));

    helpers.free_fn(our_dst.ptr);
    helpers.free_fn(official_dst.ptr);
  }
}

// ── 层步进 = pitch × ysize（**不是** pitch × height）───────────────────────
TEST(RuntimeMemsetArray, Memset3DLayerStrideUsesYsize) {
  if (!Ready()) {
    SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  }
  Memset3DFn ours = ProductSymbol<Memset3DFn>("cudaMemset3D");
  Memset3DFn official = OfficialSymbol<Memset3DFn>("cudaMemset3D");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  // 分配 ysize=8 的缓冲区，但 extent.height 只有 4 → 层步进必须是 pitch×8。
  cudaPitchedPtr our_dst = {};
  cudaPitchedPtr official_dst = {};
  if (helpers.malloc3d_fn(&our_dst, cudaExtent{64, 8, 2}) != cudaSuccess ||
      helpers.malloc3d_fn(&official_dst, cudaExtent{64, 8, 2}) != cudaSuccess) {
    SKIP_TEST("cudaMalloc3D 失败");
  }
  const size_t total = our_dst.pitch * our_dst.ysize * 2;
  if (!FillDevicePair(our_dst.ptr, official_dst.ptr, total)) {
    SKIP_TEST("填充目标缓冲区失败");
  }

  const cudaError_t our_rc = ours(our_dst, 0xAB, cudaExtent{64, 4, 2});
  const cudaError_t official_rc = official(official_dst, 0xAB, cudaExtent{64, 4, 2});
  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
  EXPECT_EQ(static_cast<int>(our_rc), 0);
  helpers.device_sync_fn();
  EXPECT_EQ(CompareDeviceBuffers(our_dst.ptr, official_dst.ptr, total), static_cast<size_t>(0));

  // 第 1 层必须落在 pitch×ysize（而不是 pitch×height）
  std::vector<unsigned char> back(total, 0);
  helpers.memcpy_fn(back.data(), our_dst.ptr, total, cudaMemcpyDeviceToHost);
  const size_t layer_by_ysize = our_dst.pitch * our_dst.ysize;
  const size_t layer_by_height = our_dst.pitch * 4;
  if (layer_by_ysize < total) {
    EXPECT_EQ(static_cast<int>(back[layer_by_ysize]), 0xAB);
  }
  if (layer_by_height < total && layer_by_height != layer_by_ysize) {
    // 按 height 步进的那个位置**不应该**是第 1 层的起点（它落在第 0 层的 padding）
    EXPECT_EQ(static_cast<int>(back[layer_by_height]), 0xCD);
  }

  helpers.free_fn(our_dst.ptr);
  helpers.free_fn(official_dst.ptr);
}

// ── 错误路径 + 校验顺序 ────────────────────────────────────────────────────
TEST(RuntimeMemsetArray, Memset3DErrorPathsAndValidationOrder) {
  if (!Ready()) {
    SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  }
  Memset3DFn ours = ProductSymbol<Memset3DFn>("cudaMemset3D");
  Memset3DFn official = OfficialSymbol<Memset3DFn>("cudaMemset3D");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  cudaPitchedPtr base = {};
  if (helpers.malloc3d_fn(&base, cudaExtent{64, 4, 2}) != cudaSuccess) {
    SKIP_TEST("cudaMalloc3D 失败");
  }
  std::vector<unsigned char> host(base.pitch * base.ysize * 2, 0xCD);

  // ⚠️ **哨兵必须是「非 0」的值** —— pitch / ysize / xsize 的 0 本身就是要测的
  //   非法输入（`pitch == 0` / `ysize == 0`），用 0 当「沿用 base」会把这些
  //   用例悄悄变成「正常调用」（实测踩到：5 条断言失败）。
  constexpr size_t kUseBase = static_cast<size_t>(-1);

  struct Case {
    const char* tag;
    bool null_ptr;
    bool host_ptr;
    size_t pitch;   // kUseBase = 用 base.pitch
    size_t ysize;   // kUseBase = 用 base.ysize
    size_t xsize;   // kUseBase = 用 base.xsize
    size_t width;
    size_t height;
    size_t depth;
    int expected;
  };
  const Case cases[] = {
      // ── 单个参数非法 ──
      {"ptr=NULL", true, false, kUseBase, kUseBase, kUseBase, 64, 4, 2, kInvalidValue},
      {"ptr=宿主指针", false, true, kUseBase, kUseBase, kUseBase, 64, 4, 2, kInvalidValue},
      {"pitch<width", false, false, 8, kUseBase, kUseBase, 64, 4, 2, kInvalidValue},
      {"pitch=0", false, false, 0, kUseBase, kUseBase, 64, 4, 2, kInvalidValue},
      {"ysize=0", false, false, kUseBase, 0, kUseBase, 64, 4, 2, kInvalidValue},
      {"ysize<height", false, false, kUseBase, 2, kUseBase, 64, 4, 2, kInvalidValue},
      {"extent 全 0", false, false, kUseBase, kUseBase, kUseBase, 0, 0, 0, 0},
      {"width=0", false, false, kUseBase, kUseBase, kUseBase, 0, 4, 2, 0},
      {"height=0", false, false, kUseBase, kUseBase, kUseBase, 64, 0, 2, 0},
      {"depth=0", false, false, kUseBase, kUseBase, kUseBase, 64, 4, 0, 0},
      {"xsize=0（被忽略）", false, false, kUseBase, kUseBase, 0, 64, 4, 2, 0},
      {"ysize=0 且 depth=1", false, false, kUseBase, 0, kUseBase, 64, 4, 1, kInvalidValue},
      {"ysize=0 且 h=1,d=1", false, false, kUseBase, 0, kUseBase, 64, 1, 1, kInvalidValue},
      {"ysize=0 且 height=0", false, false, kUseBase, 0, kUseBase, 64, 0, 2, 0},
      {"pitch=0 且 h=1,d=2", false, false, 0, kUseBase, kUseBase, 64, 1, 2, kInvalidValue},
      {"pitch=0 且 h=1,d=1（忽略）", false, false, 0, kUseBase, kUseBase, 64, 1, 1, 0},
      {"pitch<width 且 h=1,d=1（忽略）", false, false, 8, kUseBase, kUseBase, 64, 1, 1, 0},
      {"pitch==width", false, false, 64, kUseBase, kUseBase, 64, 4, 2, 0},
      {"pitch>=width 但 < xsize", false, false, 64, kUseBase, 128, 64, 4, 2, 0},
      {"pitch>=width，xsize 更大", false, false, 32, kUseBase, 128, 16, 4, 2, 0},
      {"width > xsize（不校验）", false, false, kUseBase, kUseBase, kUseBase, 128, 4, 2, 0},
      // ── 两个参数同时非法（校验顺序）──
      {"NULL + extent 全 0", true, false, kUseBase, kUseBase, kUseBase, 0, 0, 0, 0},
      {"NULL + pitch<width", true, false, 8, kUseBase, kUseBase, 64, 4, 2, kInvalidValue},
      {"NULL + ysize=0", true, false, kUseBase, 0, kUseBase, 64, 4, 2, kInvalidValue},
      {"pitch<width + extent 全 0", false, false, 8, kUseBase, kUseBase, 0, 0, 0, 0},
      {"width=0 + ysize=0", false, false, kUseBase, 0, kUseBase, 0, 4, 2, 0},
      {"width=0 + pitch=0", false, false, 0, kUseBase, kUseBase, 0, 4, 2, 0},
  };

  for (const Case& c : cases) {
    cudaPitchedPtr arg = base;
    if (c.null_ptr) {
      arg.ptr = nullptr;
    } else if (c.host_ptr) {
      arg.ptr = host.data();
    }
    if (c.pitch != kUseBase) {
      arg.pitch = c.pitch;
    }
    if (c.ysize != kUseBase) {
      arg.ysize = c.ysize;
    }
    if (c.xsize != kUseBase) {
      arg.xsize = c.xsize;
    }
    const cudaExtent ext{c.width, c.height, c.depth};
    const cudaError_t our_rc = ours(arg, 0xAB, ext);
    const cudaError_t official_rc = official(arg, 0xAB, ext);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    if (c.expected >= 0) {
      EXPECT_EQ(static_cast<int>(our_rc), c.expected);
    }
  }
  helpers.free_fn(base.ptr);
}

// ── cudaMemset3DAsync：字节级相等 + 流 ────────────────────────────────────
TEST(RuntimeMemsetArray, Memset3DAsyncMatchesOfficial) {
  if (!Ready()) {
    SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  }
  Memset3DAsyncFn ours = ProductSymbol<Memset3DAsyncFn>("cudaMemset3DAsync");
  Memset3DAsyncFn official = OfficialSymbol<Memset3DAsyncFn>("cudaMemset3DAsync");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  cudaStream_t stream = nullptr;
  if (helpers.stream_create_fn(&stream) != cudaSuccess) {
    SKIP_TEST("cudaStreamCreate 失败");
  }
  const cudaStream_t streams[] = {stream, nullptr, reinterpret_cast<cudaStream_t>(0x1),
                                  reinterpret_cast<cudaStream_t>(0x2)};
  for (cudaStream_t s : streams) {
    cudaPitchedPtr our_dst = {};
    cudaPitchedPtr official_dst = {};
    if (helpers.malloc3d_fn(&our_dst, cudaExtent{64, 4, 2}) != cudaSuccess ||
        helpers.malloc3d_fn(&official_dst, cudaExtent{64, 4, 2}) != cudaSuccess) {
      SKIP_TEST("cudaMalloc3D 失败");
    }
    const size_t total = our_dst.pitch * our_dst.ysize * 2;
    if (!FillDevicePair(our_dst.ptr, official_dst.ptr, total)) {
      SKIP_TEST("填充目标缓冲区失败");
    }
    const cudaError_t our_rc = ours(our_dst, 0xAB, cudaExtent{64, 4, 2}, s);
    const cudaError_t official_rc = official(official_dst, 0xAB, cudaExtent{64, 4, 2}, s);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), 0);
    helpers.device_sync_fn();
    EXPECT_EQ(CompareDeviceBuffers(our_dst.ptr, official_dst.ptr, total), static_cast<size_t>(0));
    helpers.free_fn(our_dst.ptr);
    helpers.free_fn(official_dst.ptr);
  }

  // 错误路径
  cudaPitchedPtr base = {};
  if (helpers.malloc3d_fn(&base, cudaExtent{64, 4, 2}) == cudaSuccess) {
    cudaPitchedPtr null_arg = base;
    null_arg.ptr = nullptr;
    EXPECT_EQ(static_cast<int>(ours(null_arg, 0xAB, cudaExtent{64, 4, 2}, stream)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(official(null_arg, 0xAB, cudaExtent{64, 4, 2}, stream)),
              kInvalidValue);
    cudaPitchedPtr bad_ysize = base;
    bad_ysize.ysize = 0;
    EXPECT_EQ(static_cast<int>(ours(bad_ysize, 0xAB, cudaExtent{64, 4, 2}, stream)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(official(bad_ysize, 0xAB, cudaExtent{64, 4, 2}, stream)),
              kInvalidValue);
    // width == 0 短路在 ysize 检查之前
    EXPECT_EQ(static_cast<int>(ours(bad_ysize, 0xAB, cudaExtent{0, 4, 2}, stream)), 0);
    EXPECT_EQ(static_cast<int>(official(bad_ysize, 0xAB, cudaExtent{0, 4, 2}, stream)), 0);
    helpers.free_fn(base.ptr);
  }
  helpers.stream_destroy_fn(stream);
}

// ════════════════════════════════════════════════════════════════════════════
// array 的 1D 拷贝（5 个符号）
// ════════════════════════════════════════════════════════════════════════════

// ── cudaMemcpyToArray：字节级相等（**含跨行线性语义**与未覆盖区域）───────
TEST(RuntimeMemsetArray, MemcpyToArrayBytesMatchOfficialExactly) {
  if (!Ready()) {
    SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  }
  ToArrayFn ours = ProductSymbol<ToArrayFn>("cudaMemcpyToArray");
  ToArrayFn official = OfficialSymbol<ToArrayFn>("cudaMemcpyToArray");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  const std::vector<unsigned char> source = Pattern(kArrayBytes);

  struct Case {
    const char* tag;
    size_t w_offset;
    size_t h_offset;
    size_t count;
  };
  const Case cases[] = {
      {"整行", 0, 0, kRowBytes},
      {"跨行（60+16 > 64）", 60, 1, 16},   // 线性 124..139
      {"行内偏移", 8, 3, 16},              // 线性 200..215
      {"跨两行", 60, 0, 68},               // 线性 60..127
      {"wOffset == rowBytes", 64, 0, 16},  // 线性 64..79（== 允许）
      {"wOffset == rowBytes, h=1", 64, 1, 16},
      {"wOffset == rowBytes-1", 63, 0, 2},  // 线性 63..64（跨行）
      {"最后一行", 0, 15, 64},
      {"最后一个字节", 63, 15, 1},
      {"整块", 0, 0, kArrayBytes},
      {"从中间到末尾", 32, 0, kArrayBytes - 32},
      {"count=1", 5, 7, 1},
  };

  for (const Case& c : cases) {
    cudaArray_t our_array = NewClearedArray(Int8Desc(), kArrayWidth, kArrayHeight, kRowBytes);
    cudaArray_t official_array =
        NewClearedArray(Int8Desc(), kArrayWidth, kArrayHeight, kRowBytes);
    if (our_array == nullptr || official_array == nullptr) {
      SKIP_TEST("cudaMallocArray 失败");
    }
    const cudaError_t our_rc =
        ours(our_array, c.w_offset, c.h_offset, source.data(), c.count, cudaMemcpyHostToDevice);
    const cudaError_t official_rc = official(official_array, c.w_offset, c.h_offset,
                                             source.data(), c.count, cudaMemcpyHostToDevice);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), 0);
    helpers.device_sync_fn();

    EXPECT_EQ(CompareArrays(our_array, official_array, kRowBytes, kArrayHeight),
              static_cast<size_t>(0));

    ReleaseArray(our_array, kRowBytes, kArrayHeight);
    ReleaseArray(official_array, kRowBytes, kArrayHeight);
  }
}

// ── float array（rowBytes = Width × 元素大小）+ 边界 ──────────────────────
TEST(RuntimeMemsetArray, MemcpyToArrayFloatAndBoundaries) {
  if (!Ready()) {
    SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  }
  ToArrayFn ours = ProductSymbol<ToArrayFn>("cudaMemcpyToArray");
  ToArrayFn official = OfficialSymbol<ToArrayFn>("cudaMemcpyToArray");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  const size_t row_bytes = kArrayWidth * 4;  // 256
  const size_t total = row_bytes * kArrayHeight;
  const std::vector<unsigned char> source = Pattern(total);

  struct Case {
    const char* tag;
    size_t w_offset;
    size_t h_offset;
    size_t count;
    int expected;  // -1 = 只要求与官方一致
  };
  const Case cases[] = {
      {"行内偏移", 4, 1, 8, 0},              // 线性 260..267
      {"跨行", 252, 1, 8, 0},                // 线性 508..515
      {"wOffset == rowBytes", 256, 0, 8, 0}, // 线性 256..263
      {"wOffset == rowBytes+1", 257, 0, 8, kInvalidValue},
      {"wOffset 远超 rowBytes", 300, 0, 8, kInvalidValue},
      {"hOffset == height", 0, 16, 8, kInvalidValue},
      {"hOffset 远超 height", 0, 100, 8, kInvalidValue},
      {"整块", 0, 0, total, 0},
      {"count 超出一字节", 0, 0, total + 1, kInvalidValue},
      {"最后一个字节", row_bytes - 1, kArrayHeight - 1, 1, 0},
      {"末尾再要一字节", row_bytes - 1, kArrayHeight - 1, 2, kInvalidValue},
  };

  for (const Case& c : cases) {
    cudaArray_t our_array = NewClearedArray(FloatDesc(), kArrayWidth, kArrayHeight, row_bytes);
    cudaArray_t official_array =
        NewClearedArray(FloatDesc(), kArrayWidth, kArrayHeight, row_bytes);
    if (our_array == nullptr || official_array == nullptr) {
      SKIP_TEST("cudaMallocArray(float) 失败");
    }
    const cudaError_t our_rc =
        ours(our_array, c.w_offset, c.h_offset, source.data(), c.count, cudaMemcpyHostToDevice);
    const cudaError_t official_rc = official(official_array, c.w_offset, c.h_offset,
                                             source.data(), c.count, cudaMemcpyHostToDevice);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    if (c.expected >= 0) {
      EXPECT_EQ(static_cast<int>(our_rc), c.expected);
    }
    helpers.device_sync_fn();
    if (our_rc == cudaSuccess && official_rc == cudaSuccess) {
      EXPECT_EQ(CompareArrays(our_array, official_array, row_bytes, kArrayHeight),
                static_cast<size_t>(0));
    }
    ReleaseArray(our_array, row_bytes, kArrayHeight);
    ReleaseArray(official_array, row_bytes, kArrayHeight);
  }
}

// ── 1D array（Height == 0）与 3D array（Depth 被忽略）────────────────────
TEST(RuntimeMemsetArray, MemcpyToArray1DAnd3DArrays) {
  if (!Ready()) {
    SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  }
  ToArrayFn ours = ProductSymbol<ToArrayFn>("cudaMemcpyToArray");
  ToArrayFn official = OfficialSymbol<ToArrayFn>("cudaMemcpyToArray");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();

  // ① 1D array：Height == 0 → rowBytes = Width × elem，rows = 1
  {
    const size_t width = 1024;
    const std::vector<unsigned char> source = Pattern(width);
    cudaArray_t our_array = nullptr;
    cudaArray_t official_array = nullptr;
    if (helpers.malloc_array_fn(&our_array, &Int8Desc(), width, 0, 0) != cudaSuccess ||
        helpers.malloc_array_fn(&official_array, &Int8Desc(), width, 0, 0) != cudaSuccess) {
      SKIP_TEST("cudaMallocArray(1D) 失败");
    }
    std::vector<unsigned char> zeros(width, 0);
    helpers.to_array2d_fn(our_array, 0, 0, zeros.data(), width, width, 1, cudaMemcpyHostToDevice);
    helpers.to_array2d_fn(official_array, 0, 0, zeros.data(), width, width, 1,
                          cudaMemcpyHostToDevice);

    struct Case {
      size_t w_offset;
      size_t h_offset;
      size_t count;
      int expected;
    };
    const Case cases[] = {
        {0, 0, 16, 0}, {100, 0, 16, 0}, {0, 1, 16, kInvalidValue}, {0, 0, width, 0},
        {0, 0, width + 1, kInvalidValue},
    };
    for (const Case& c : cases) {
      const cudaError_t our_rc =
          ours(our_array, c.w_offset, c.h_offset, source.data(), c.count, cudaMemcpyHostToDevice);
      const cudaError_t official_rc = official(official_array, c.w_offset, c.h_offset,
                                               source.data(), c.count, cudaMemcpyHostToDevice);
      EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
      EXPECT_EQ(static_cast<int>(our_rc), c.expected);
      helpers.device_sync_fn();
      if (our_rc == cudaSuccess) {
        EXPECT_EQ(CompareArrays(our_array, official_array, width, 1), static_cast<size_t>(0));
      }
    }
    ReleaseArray(our_array, width, 1);
    ReleaseArray(official_array, width, 1);
  }

  // ② 3D array：depth 被完全忽略 → 只有第 0 层可寻址
  {
    cudaArray_t our_array = nullptr;
    cudaArray_t official_array = nullptr;
    if (helpers.malloc3d_array_fn(&our_array, &Int8Desc(),
                                  cudaExtent{kArrayWidth, kArrayHeight, 2}, 0) != cudaSuccess ||
        helpers.malloc3d_array_fn(&official_array, &Int8Desc(),
                                  cudaExtent{kArrayWidth, kArrayHeight, 2}, 0) != cudaSuccess) {
      SKIP_TEST("cudaMalloc3DArray 失败");
    }
    std::vector<unsigned char> zeros(kArrayBytes, 0);
    for (size_t z = 0; z < 2; ++z) {
      helpers.to_array2d_fn(our_array, 0, z, zeros.data(), kRowBytes, kRowBytes, kArrayHeight,
                            cudaMemcpyHostToDevice);
      helpers.to_array2d_fn(official_array, 0, z, zeros.data(), kRowBytes, kRowBytes,
                            kArrayHeight, cudaMemcpyHostToDevice);
    }
    const std::vector<unsigned char> source = Pattern(kArrayBytes);
    struct Case {
      size_t w_offset;
      size_t h_offset;
      size_t count;
      int expected;
    };
    const Case cases[] = {
        {0, 0, 16, 0},
        {0, 1, 16, 0},
        {8, 3, 16, 0},
        {0, 0, kArrayBytes, 0},          // 第 0 层整层
        {0, 0, kArrayBytes * 2, kInvalidValue},  // 整块 3D → 1（depth 被忽略）
    };
    for (const Case& c : cases) {
      const cudaError_t our_rc =
          ours(our_array, c.w_offset, c.h_offset, source.data(), c.count, cudaMemcpyHostToDevice);
      const cudaError_t official_rc = official(official_array, c.w_offset, c.h_offset,
                                               source.data(), c.count, cudaMemcpyHostToDevice);
      EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
      EXPECT_EQ(static_cast<int>(our_rc), c.expected);
      helpers.device_sync_fn();
      if (our_rc == cudaSuccess) {
        EXPECT_EQ(CompareArrays(our_array, official_array, kRowBytes, kArrayHeight),
                  static_cast<size_t>(0));
      }
    }
    ReleaseArray(our_array, kRowBytes, kArrayHeight);
    ReleaseArray(official_array, kRowBytes, kArrayHeight);
  }
}

// ── cudaMemcpyToArray：kind 矩阵 + 校验顺序 ───────────────────────────────
TEST(RuntimeMemsetArray, MemcpyToArrayKindMatrixAndValidationOrder) {
  if (!Ready()) {
    SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  }
  ToArrayFn ours = ProductSymbol<ToArrayFn>("cudaMemcpyToArray");
  ToArrayFn official = OfficialSymbol<ToArrayFn>("cudaMemcpyToArray");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  cudaArray_t array = NewClearedArray(Int8Desc(), kArrayWidth, kArrayHeight, kRowBytes);
  if (array == nullptr) {
    SKIP_TEST("cudaMallocArray 失败");
  }
  const std::vector<unsigned char> host = Pattern(kArrayBytes);
  void* device_src = nullptr;
  if (helpers.malloc_fn(&device_src, kArrayBytes) != cudaSuccess) {
    SKIP_TEST("cudaMalloc 失败");
  }
  helpers.memcpy_fn(device_src, host.data(), kArrayBytes, cudaMemcpyHostToDevice);

  // ── kind 矩阵 ──
  struct KindCase {
    const char* tag;
    cudaMemcpyKind kind;
    bool device_src;
    int expected;
  };
  const KindCase kind_cases[] = {
      {"H2D + 宿主源", cudaMemcpyHostToDevice, false, 0},
      {"H2D + 设备源（官方 0）", cudaMemcpyHostToDevice, true, 0},
      {"D2D + 设备源", cudaMemcpyDeviceToDevice, true, 0},
      {"D2D + 宿主源（官方 1）", cudaMemcpyDeviceToDevice, false, kInvalidValue},
      {"Default + 宿主源", cudaMemcpyDefault, false, 0},
      {"Default + 设备源", cudaMemcpyDefault, true, 0},
      {"H2H（21）", cudaMemcpyHostToHost, false, kInvalidMemcpyDirection},
      {"D2H（21）", cudaMemcpyDeviceToHost, false, kInvalidMemcpyDirection},
      {"kind=5（0，什么都不做）", static_cast<cudaMemcpyKind>(5), false, 0},
      {"kind=6（0）", static_cast<cudaMemcpyKind>(6), false, 0},
      {"kind=7（0）", static_cast<cudaMemcpyKind>(7), false, 0},
      {"kind=99（0）", static_cast<cudaMemcpyKind>(99), false, 0},
      {"kind=-1（0）", static_cast<cudaMemcpyKind>(-1), false, 0},
  };
  for (const KindCase& c : kind_cases) {
    const void* src = c.device_src ? device_src : host.data();
    const cudaError_t our_rc = ours(array, 0, 0, src, 16, c.kind);
    const cudaError_t official_rc = official(array, 0, 0, src, 16, c.kind);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), c.expected);
    helpers.device_sync_fn();
  }

  // ── 单个参数非法 + 两个同时非法（校验顺序）──
  struct Case {
    const char* tag;
    cudaArray_t dst;
    const void* src;
    size_t w_offset;
    size_t h_offset;
    size_t count;
    cudaMemcpyKind kind;
    int expected;
  };
  const Case cases[] = {
      {"dst=NULL", nullptr, host.data(), 0, 0, 16, cudaMemcpyHostToDevice,
       kInvalidResourceHandle},
      {"src=NULL", array, nullptr, 0, 0, 16, cudaMemcpyHostToDevice, kInvalidValue},
      {"count=0", array, host.data(), 0, 0, 0, cudaMemcpyHostToDevice, 0},
      {"wOffset 越界", array, host.data(), 100, 0, 16, cudaMemcpyHostToDevice, kInvalidValue},
      {"hOffset 越界", array, host.data(), 0, 100, 16, cudaMemcpyHostToDevice, kInvalidValue},
      {"count 超界", array, host.data(), 0, 0, 2000, cudaMemcpyHostToDevice, kInvalidValue},
      // 两个同时非法
      {"dst=NULL + src=NULL", nullptr, nullptr, 0, 0, 16, cudaMemcpyHostToDevice,
       kInvalidResourceHandle},
      {"dst=NULL + kind=H2H", nullptr, host.data(), 0, 0, 16, cudaMemcpyHostToHost,
       kInvalidMemcpyDirection},
      {"dst=NULL + kind=D2D", nullptr, host.data(), 0, 0, 16, cudaMemcpyDeviceToDevice,
       kInvalidResourceHandle},
      {"dst=NULL + kind=99", nullptr, host.data(), 0, 0, 16, static_cast<cudaMemcpyKind>(99), 0},
      {"dst=NULL + count=0", nullptr, host.data(), 0, 0, 0, cudaMemcpyHostToDevice, 0},
      {"src=NULL + kind=99", array, nullptr, 0, 0, 16, static_cast<cudaMemcpyKind>(99), 0},
      {"src=NULL + kind=D2D", array, nullptr, 0, 0, 16, cudaMemcpyDeviceToDevice, kInvalidValue},
      {"src=NULL + wOffset 越界", array, nullptr, 100, 0, 16, cudaMemcpyHostToDevice,
       kInvalidValue},
      {"dst=NULL + wOffset 越界", nullptr, host.data(), 100, 0, 16, cudaMemcpyHostToDevice,
       kInvalidResourceHandle},
      {"count=0 + kind=H2H", array, host.data(), 0, 0, 0, cudaMemcpyHostToHost, 0},
      {"count=0 + kind=99", array, host.data(), 0, 0, 0, static_cast<cudaMemcpyKind>(99), 0},
  };
  for (const Case& c : cases) {
    const cudaError_t our_rc = ours(c.dst, c.w_offset, c.h_offset, c.src, c.count, c.kind);
    const cudaError_t official_rc =
        official(c.dst, c.w_offset, c.h_offset, c.src, c.count, c.kind);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), c.expected);
  }

  helpers.free_fn(device_src);
  ReleaseArray(array, kRowBytes, kArrayHeight);
}

// ── cudaMemcpyFromArray：字节级相等 + kind 矩阵 + 校验顺序 ───────────────
TEST(RuntimeMemsetArray, MemcpyFromArrayMatchesOfficial) {
  if (!Ready()) {
    SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  }
  FromArrayFn ours = ProductSymbol<FromArrayFn>("cudaMemcpyFromArray");
  FromArrayFn official = OfficialSymbol<FromArrayFn>("cudaMemcpyFromArray");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  cudaArray_t array = nullptr;
  if (helpers.malloc_array_fn(&array, &Int8Desc(), kArrayWidth, kArrayHeight, 0) != cudaSuccess) {
    SKIP_TEST("cudaMallocArray 失败");
  }
  const std::vector<unsigned char> seed = Pattern(kArrayBytes);
  helpers.to_array2d_fn(array, 0, 0, seed.data(), kRowBytes, kRowBytes, kArrayHeight,
                        cudaMemcpyHostToDevice);
  void* device_dst = nullptr;
  if (helpers.malloc_fn(&device_dst, kArrayBytes) != cudaSuccess) {
    SKIP_TEST("cudaMalloc 失败");
  }

  // ── 字节级相等（含跨行）──
  struct CopyCase {
    size_t w_offset;
    size_t h_offset;
    size_t count;
  };
  const CopyCase copy_cases[] = {
      {0, 0, kRowBytes}, {60, 1, 16}, {8, 3, 16}, {60, 0, 68}, {64, 0, 16},
      {63, 15, 1},       {0, 0, kArrayBytes}, {32, 0, kArrayBytes - 32},
  };
  for (const CopyCase& c : copy_cases) {
    std::vector<unsigned char> our_out(kArrayBytes, 0xCD);
    std::vector<unsigned char> official_out(kArrayBytes, 0xCD);
    const cudaError_t our_rc =
        ours(our_out.data(), array, c.w_offset, c.h_offset, c.count, cudaMemcpyDeviceToHost);
    const cudaError_t official_rc = official(official_out.data(), array, c.w_offset, c.h_offset,
                                             c.count, cudaMemcpyDeviceToHost);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), 0);
    EXPECT_EQ(CompareHost(our_out, official_out), static_cast<size_t>(0));
  }

  // ── kind 矩阵 ──
  struct KindCase {
    cudaMemcpyKind kind;
    bool device_dst;
    int expected;
  };
  const KindCase kind_cases[] = {
      {cudaMemcpyDeviceToHost, false, 0},
      {cudaMemcpyDeviceToHost, true, 0},  // 官方 0（驱动接受 UVA 指针）
      {cudaMemcpyDeviceToDevice, true, 0},
      {cudaMemcpyDeviceToDevice, false, kInvalidValue},
      {cudaMemcpyDefault, false, 0},
      {cudaMemcpyDefault, true, 0},
      {cudaMemcpyHostToHost, false, kInvalidMemcpyDirection},
      {cudaMemcpyHostToDevice, false, kInvalidMemcpyDirection},
      {static_cast<cudaMemcpyKind>(5), false, 0},
      {static_cast<cudaMemcpyKind>(99), false, 0},
      {static_cast<cudaMemcpyKind>(-1), false, 0},
  };
  for (const KindCase& c : kind_cases) {
    std::vector<unsigned char> our_out(kArrayBytes, 0xCD);
    std::vector<unsigned char> official_out(kArrayBytes, 0xCD);
    void* our_target = c.device_dst ? device_dst : our_out.data();
    void* official_target = c.device_dst ? device_dst : official_out.data();
    const cudaError_t our_rc = ours(our_target, array, 0, 0, 16, c.kind);
    const cudaError_t official_rc = official(official_target, array, 0, 0, 16, c.kind);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), c.expected);
    helpers.device_sync_fn();
    if (!c.device_dst && our_rc == cudaSuccess) {
      EXPECT_EQ(CompareHost(our_out, official_out), static_cast<size_t>(0));
    }
  }

  // ── 校验顺序 ──
  struct Case {
    void* dst;
    cudaArray_t src;
    size_t w_offset;
    size_t h_offset;
    size_t count;
    cudaMemcpyKind kind;
    int expected;
  };
  std::vector<unsigned char> scratch(kArrayBytes, 0xCD);
  const Case cases[] = {
      {scratch.data(), nullptr, 0, 0, 16, cudaMemcpyDeviceToHost, kInvalidResourceHandle},
      {nullptr, array, 0, 0, 16, cudaMemcpyDeviceToHost, kInvalidValue},
      {scratch.data(), array, 0, 0, 0, cudaMemcpyDeviceToHost, 0},
      {scratch.data(), array, 100, 0, 16, cudaMemcpyDeviceToHost, kInvalidValue},
      {scratch.data(), array, 0, 100, 16, cudaMemcpyDeviceToHost, kInvalidValue},
      {scratch.data(), array, 0, 0, 2000, cudaMemcpyDeviceToHost, kInvalidValue},
      // 两个同时非法
      {nullptr, nullptr, 0, 0, 16, cudaMemcpyDeviceToHost, kInvalidResourceHandle},
      {scratch.data(), nullptr, 0, 0, 16, cudaMemcpyHostToHost, kInvalidMemcpyDirection},
      {scratch.data(), nullptr, 0, 0, 16, cudaMemcpyDeviceToHost, kInvalidResourceHandle},
      {scratch.data(), nullptr, 0, 0, 0, cudaMemcpyDeviceToHost, 0},
      {nullptr, array, 0, 0, 16, static_cast<cudaMemcpyKind>(99), 0},
      {nullptr, array, 100, 0, 16, cudaMemcpyDeviceToHost, kInvalidValue},
      {scratch.data(), nullptr, 100, 0, 16, cudaMemcpyDeviceToHost, kInvalidResourceHandle},
      {scratch.data(), array, 0, 0, 0, cudaMemcpyHostToHost, 0},
  };
  for (const Case& c : cases) {
    const cudaError_t our_rc = ours(c.dst, c.src, c.w_offset, c.h_offset, c.count, c.kind);
    const cudaError_t official_rc =
        official(c.dst, c.src, c.w_offset, c.h_offset, c.count, c.kind);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), c.expected);
  }

  helpers.free_fn(device_dst);
  ReleaseArray(array, kRowBytes, kArrayHeight);
}

// ── cudaMemcpyArrayToArray：两侧独立线性偏移 + 校验顺序 ───────────────────
TEST(RuntimeMemsetArray, MemcpyArrayToArrayMatchesOfficial) {
  if (!Ready()) {
    SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  }
  A2AFn ours = ProductSymbol<A2AFn>("cudaMemcpyArrayToArray");
  A2AFn official = OfficialSymbol<A2AFn>("cudaMemcpyArrayToArray");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  const std::vector<unsigned char> seed = Pattern(kArrayBytes);

  // 准备一对「源 array = pattern / 目的 array = 0」的组合。
  struct Pair {
    cudaArray_t dst;
    cudaArray_t src;
  };
  auto make_pair = [&]() -> Pair {
    Pair p = {NewClearedArray(Int8Desc(), kArrayWidth, kArrayHeight, kRowBytes), nullptr};
    if (p.dst == nullptr) {
      return p;
    }
    if (helpers.malloc_array_fn(&p.src, &Int8Desc(), kArrayWidth, kArrayHeight, 0) != cudaSuccess) {
      ReleaseArray(p.dst, kRowBytes, kArrayHeight);
      p.dst = nullptr;
      return p;
    }
    helpers.to_array2d_fn(p.src, 0, 0, seed.data(), kRowBytes, kRowBytes, kArrayHeight,
                          cudaMemcpyHostToDevice);
    return p;
  };
  auto release_pair = [&](Pair p) {
    ReleaseArray(p.dst, kRowBytes, kArrayHeight);
    ReleaseArray(p.src, kRowBytes, kArrayHeight);
  };

  struct CopyCase {
    const char* tag;
    size_t dw;
    size_t dh;
    size_t sw;
    size_t sh;
    size_t count;
  };
  const CopyCase copy_cases[] = {
      {"整行", 0, 0, 0, 0, kRowBytes},
      {"两侧都跨行", 60, 1, 60, 1, 16},
      {"dst 行内 / src 跨行", 0, 0, 60, 1, 64},
      {"dst 跨行 / src 行内", 60, 1, 0, 0, 64},
      {"两侧都跨行且不同", 60, 1, 30, 2, 64},
      {"dst=(0,0) src=(32,0)", 0, 0, 32, 0, 64},
      {"wOffset == rowBytes（两侧）", 64, 0, 64, 0, 16},
      {"整块", 0, 0, 0, 0, kArrayBytes},
      {"末尾一字节", 63, 15, 0, 0, 1},
  };
  for (const CopyCase& c : copy_cases) {
    Pair our_pair = make_pair();
    Pair official_pair = make_pair();
    if (our_pair.dst == nullptr || official_pair.dst == nullptr) {
      SKIP_TEST("cudaMallocArray 失败");
    }
    const cudaError_t our_rc = ours(our_pair.dst, c.dw, c.dh, our_pair.src, c.sw, c.sh, c.count,
                                    cudaMemcpyDeviceToDevice);
    const cudaError_t official_rc = official(official_pair.dst, c.dw, c.dh, official_pair.src,
                                             c.sw, c.sh, c.count, cudaMemcpyDeviceToDevice);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), 0);
    helpers.device_sync_fn();
    EXPECT_EQ(CompareArrays(our_pair.dst, official_pair.dst, kRowBytes, kArrayHeight),
              static_cast<size_t>(0));
    release_pair(our_pair);
    release_pair(official_pair);
  }

  // ── 同一个 array（dst == src）：重叠拷贝 ──
  {
    cudaArray_t our_array = nullptr;
    cudaArray_t official_array = nullptr;
    if (helpers.malloc_array_fn(&our_array, &Int8Desc(), kArrayWidth, kArrayHeight, 0) !=
            cudaSuccess ||
        helpers.malloc_array_fn(&official_array, &Int8Desc(), kArrayWidth, kArrayHeight, 0) !=
            cudaSuccess) {
      SKIP_TEST("cudaMallocArray 失败");
    }
    helpers.to_array2d_fn(our_array, 0, 0, seed.data(), kRowBytes, kRowBytes, kArrayHeight,
                          cudaMemcpyHostToDevice);
    helpers.to_array2d_fn(official_array, 0, 0, seed.data(), kRowBytes, kRowBytes, kArrayHeight,
                          cudaMemcpyHostToDevice);
    // dst=(0,0) ← src=(32,0)：重叠
    const cudaError_t our_rc =
        ours(our_array, 0, 0, our_array, 32, 0, 64, cudaMemcpyDeviceToDevice);
    const cudaError_t official_rc =
        official(official_array, 0, 0, official_array, 32, 0, 64, cudaMemcpyDeviceToDevice);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), 0);
    helpers.device_sync_fn();
    EXPECT_EQ(CompareArrays(our_array, official_array, kRowBytes, kArrayHeight),
              static_cast<size_t>(0));
    // 同偏移（identity）
    const cudaError_t our_rc2 =
        ours(our_array, 0, 0, our_array, 0, 0, 64, cudaMemcpyDeviceToDevice);
    const cudaError_t official_rc2 =
        official(official_array, 0, 0, official_array, 0, 0, 64, cudaMemcpyDeviceToDevice);
    EXPECT_EQ(static_cast<int>(our_rc2), static_cast<int>(official_rc2));
    EXPECT_EQ(static_cast<int>(our_rc2), 0);
    helpers.device_sync_fn();
    EXPECT_EQ(CompareArrays(our_array, official_array, kRowBytes, kArrayHeight),
              static_cast<size_t>(0));
    ReleaseArray(our_array, kRowBytes, kArrayHeight);
    ReleaseArray(official_array, kRowBytes, kArrayHeight);
  }

  // ── 两个 array 宽度不同 ──
  {
    cudaArray_t our_dst = nullptr;
    cudaArray_t our_src = nullptr;
    cudaArray_t official_dst = nullptr;
    cudaArray_t official_src = nullptr;
    const size_t src_width = 128;
    const size_t src_row_bytes = 128;
    if (helpers.malloc_array_fn(&our_dst, &Int8Desc(), kArrayWidth, kArrayHeight, 0) !=
            cudaSuccess ||
        helpers.malloc_array_fn(&official_dst, &Int8Desc(), kArrayWidth, kArrayHeight, 0) !=
            cudaSuccess ||
        helpers.malloc_array_fn(&our_src, &Int8Desc(), src_width, kArrayHeight, 0) != cudaSuccess ||
        helpers.malloc_array_fn(&official_src, &Int8Desc(), src_width, kArrayHeight, 0) !=
            cudaSuccess) {
      SKIP_TEST("cudaMallocArray（不同宽度）失败");
    }
    std::vector<unsigned char> zeros(kRowBytes * kArrayHeight, 0);
    std::vector<unsigned char> wide_seed = Pattern(src_row_bytes * kArrayHeight);
    helpers.to_array2d_fn(our_dst, 0, 0, zeros.data(), kRowBytes, kRowBytes, kArrayHeight,
                          cudaMemcpyHostToDevice);
    helpers.to_array2d_fn(official_dst, 0, 0, zeros.data(), kRowBytes, kRowBytes, kArrayHeight,
                          cudaMemcpyHostToDevice);
    helpers.to_array2d_fn(our_src, 0, 0, wide_seed.data(), src_row_bytes, src_row_bytes,
                          kArrayHeight, cudaMemcpyHostToDevice);
    helpers.to_array2d_fn(official_src, 0, 0, wide_seed.data(), src_row_bytes, src_row_bytes,
                          kArrayHeight, cudaMemcpyHostToDevice);
    const cudaError_t our_rc =
        ours(our_dst, 0, 0, our_src, 0, 0, 64, cudaMemcpyDeviceToDevice);
    const cudaError_t official_rc =
        official(official_dst, 0, 0, official_src, 0, 0, 64, cudaMemcpyDeviceToDevice);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), 0);
    helpers.device_sync_fn();
    EXPECT_EQ(CompareArrays(our_dst, official_dst, kRowBytes, kArrayHeight),
              static_cast<size_t>(0));
    ReleaseArray(our_dst, kRowBytes, kArrayHeight);
    ReleaseArray(official_dst, kRowBytes, kArrayHeight);
    ReleaseArray(our_src, src_row_bytes, kArrayHeight);
    ReleaseArray(official_src, src_row_bytes, kArrayHeight);
  }

  // ── kind 矩阵 + 校验顺序 ──
  {
    Pair pair = make_pair();
    if (pair.dst == nullptr) {
      SKIP_TEST("cudaMallocArray 失败");
    }
    struct KindCase {
      cudaMemcpyKind kind;
      int expected;
    };
    const KindCase kind_cases[] = {
        {cudaMemcpyDeviceToDevice, 0},
        {cudaMemcpyDefault, 0},
        {cudaMemcpyHostToHost, kInvalidMemcpyDirection},
        {cudaMemcpyHostToDevice, kInvalidMemcpyDirection},
        {cudaMemcpyDeviceToHost, kInvalidMemcpyDirection},
        {static_cast<cudaMemcpyKind>(6), kInvalidMemcpyDirection},
        {static_cast<cudaMemcpyKind>(99), kInvalidMemcpyDirection},
        {static_cast<cudaMemcpyKind>(-1), kInvalidMemcpyDirection},
    };
    for (const KindCase& c : kind_cases) {
      const cudaError_t our_rc = ours(pair.dst, 0, 0, pair.src, 0, 0, 16, c.kind);
      const cudaError_t official_rc = official(pair.dst, 0, 0, pair.src, 0, 0, 16, c.kind);
      EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
      EXPECT_EQ(static_cast<int>(our_rc), c.expected);
    }

    struct Case {
      cudaArray_t dst;
      cudaArray_t src;
      size_t dw;
      size_t dh;
      size_t sw;
      size_t sh;
      size_t count;
      cudaMemcpyKind kind;
      int expected;
    };
    const Case cases[] = {
        {nullptr, pair.src, 0, 0, 0, 0, 16, cudaMemcpyDeviceToDevice, kInvalidResourceHandle},
        {pair.dst, nullptr, 0, 0, 0, 0, 16, cudaMemcpyDeviceToDevice, kInvalidResourceHandle},
        {nullptr, nullptr, 0, 0, 0, 0, 16, cudaMemcpyDeviceToDevice, kInvalidResourceHandle},
        {pair.dst, pair.src, 0, 0, 0, 0, 0, cudaMemcpyDeviceToDevice, 0},
        {pair.dst, pair.src, 100, 0, 0, 0, 16, cudaMemcpyDeviceToDevice, kInvalidValue},
        {pair.dst, pair.src, 0, 0, 100, 0, 16, cudaMemcpyDeviceToDevice, kInvalidValue},
        {pair.dst, pair.src, 0, 16, 0, 0, 16, cudaMemcpyDeviceToDevice, kInvalidValue},
        {pair.dst, pair.src, 0, 0, 0, 16, 16, cudaMemcpyDeviceToDevice, kInvalidValue},
        {pair.dst, pair.src, 0, 0, 0, 0, 2000, cudaMemcpyDeviceToDevice, kInvalidValue},
        {pair.dst, pair.src, 64, 0, 0, 0, 16, cudaMemcpyDeviceToDevice, 0},
        {pair.dst, pair.src, 0, 0, 64, 0, 16, cudaMemcpyDeviceToDevice, 0},
        {pair.dst, pair.src, 65, 0, 0, 0, 16, cudaMemcpyDeviceToDevice, kInvalidValue},
        // 两个同时非法
        {nullptr, pair.src, 0, 0, 0, 0, 16, static_cast<cudaMemcpyKind>(99),
         kInvalidMemcpyDirection},
        {nullptr, pair.src, 0, 0, 0, 0, 16, cudaMemcpyDeviceToDevice, kInvalidResourceHandle},
        {pair.dst, nullptr, 0, 0, 0, 0, 16, static_cast<cudaMemcpyKind>(99),
         kInvalidMemcpyDirection},
        {pair.dst, nullptr, 100, 0, 0, 0, 16, cudaMemcpyDeviceToDevice, kInvalidResourceHandle},
        {nullptr, pair.src, 0, 0, 0, 0, 0, cudaMemcpyDeviceToDevice, 0},
        {pair.dst, pair.src, 0, 0, 0, 0, 0, cudaMemcpyHostToHost, 0},
        {pair.dst, pair.src, 0, 0, 0, 0, 0, static_cast<cudaMemcpyKind>(99), 0},
    };
    for (const Case& c : cases) {
      const cudaError_t our_rc = ours(c.dst, c.dw, c.dh, c.src, c.sw, c.sh, c.count, c.kind);
      const cudaError_t official_rc =
          official(c.dst, c.dw, c.dh, c.src, c.sw, c.sh, c.count, c.kind);
      EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
      EXPECT_EQ(static_cast<int>(our_rc), c.expected);
    }
    release_pair(pair);
  }
}

// ── cudaMemcpyToArrayAsync / cudaMemcpyFromArrayAsync ─────────────────────
TEST(RuntimeMemsetArray, MemcpyArrayAsyncVariantsMatchOfficial) {
  if (!Ready()) {
    SKIP_TEST("产物 / 改名副本 / 官方 runtime 未就绪");
  }
  ToArrayAsyncFn our_to = ProductSymbol<ToArrayAsyncFn>("cudaMemcpyToArrayAsync");
  ToArrayAsyncFn official_to = OfficialSymbol<ToArrayAsyncFn>("cudaMemcpyToArrayAsync");
  FromArrayAsyncFn our_from = ProductSymbol<FromArrayAsyncFn>("cudaMemcpyFromArrayAsync");
  FromArrayAsyncFn official_from = OfficialSymbol<FromArrayAsyncFn>("cudaMemcpyFromArrayAsync");
  ASSERT_TRUE(our_to != nullptr);
  ASSERT_TRUE(official_to != nullptr);
  ASSERT_TRUE(our_from != nullptr);
  ASSERT_TRUE(official_from != nullptr);

  const OfficialHelpers& helpers = Official();
  cudaStream_t stream = nullptr;
  if (helpers.stream_create_fn(&stream) != cudaSuccess) {
    SKIP_TEST("cudaStreamCreate 失败");
  }
  const cudaStream_t streams[] = {stream, nullptr, reinterpret_cast<cudaStream_t>(0x1),
                                  reinterpret_cast<cudaStream_t>(0x2)};
  const std::vector<unsigned char> source = Pattern(kArrayBytes);
  void* device_src = nullptr;
  if (helpers.malloc_fn(&device_src, kArrayBytes) != cudaSuccess) {
    SKIP_TEST("cudaMalloc 失败");
  }
  helpers.memcpy_fn(device_src, source.data(), kArrayBytes, cudaMemcpyHostToDevice);

  struct CopyCase {
    size_t w_offset;
    size_t h_offset;
    size_t count;
  };
  const CopyCase copy_cases[] = {
      {0, 0, kRowBytes}, {60, 1, 16}, {8, 3, 16}, {60, 0, 68}, {64, 0, 16}, {0, 0, kArrayBytes},
  };

  for (cudaStream_t s : streams) {
    // ① ToArrayAsync：宿主源 / 设备源
    for (const CopyCase& c : copy_cases) {
      for (int device = 0; device < 2; ++device) {
        cudaArray_t our_array = NewClearedArray(Int8Desc(), kArrayWidth, kArrayHeight, kRowBytes);
        cudaArray_t official_array =
            NewClearedArray(Int8Desc(), kArrayWidth, kArrayHeight, kRowBytes);
        if (our_array == nullptr || official_array == nullptr) {
          SKIP_TEST("cudaMallocArray 失败");
        }
        const void* src = device ? device_src : source.data();
        const cudaMemcpyKind kind = device ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
        const cudaError_t our_rc =
            our_to(our_array, c.w_offset, c.h_offset, src, c.count, kind, s);
        const cudaError_t official_rc =
            official_to(official_array, c.w_offset, c.h_offset, src, c.count, kind, s);
        EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
        EXPECT_EQ(static_cast<int>(our_rc), 0);
        helpers.device_sync_fn();
        EXPECT_EQ(CompareArrays(our_array, official_array, kRowBytes, kArrayHeight),
                  static_cast<size_t>(0));
        ReleaseArray(our_array, kRowBytes, kArrayHeight);
        ReleaseArray(official_array, kRowBytes, kArrayHeight);
      }
    }

    // ② FromArrayAsync
    cudaArray_t array = nullptr;
    if (helpers.malloc_array_fn(&array, &Int8Desc(), kArrayWidth, kArrayHeight, 0) != cudaSuccess) {
      SKIP_TEST("cudaMallocArray 失败");
    }
    helpers.to_array2d_fn(array, 0, 0, source.data(), kRowBytes, kRowBytes, kArrayHeight,
                          cudaMemcpyHostToDevice);
    for (const CopyCase& c : copy_cases) {
      std::vector<unsigned char> our_out(kArrayBytes, 0xCD);
      std::vector<unsigned char> official_out(kArrayBytes, 0xCD);
      const cudaError_t our_rc =
          our_from(our_out.data(), array, c.w_offset, c.h_offset, c.count, cudaMemcpyDeviceToHost, s);
      const cudaError_t official_rc = official_from(official_out.data(), array, c.w_offset,
                                                    c.h_offset, c.count, cudaMemcpyDeviceToHost, s);
      EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
      EXPECT_EQ(static_cast<int>(our_rc), 0);
      helpers.device_sync_fn();
      EXPECT_EQ(CompareHost(our_out, official_out), static_cast<size_t>(0));
    }
    ReleaseArray(array, kRowBytes, kArrayHeight);
  }

  // ③ 错误路径与 kind 矩阵（与同步版一致）
  cudaArray_t array = NewClearedArray(Int8Desc(), kArrayWidth, kArrayHeight, kRowBytes);
  if (array == nullptr) {
    SKIP_TEST("cudaMallocArray 失败");
  }
  std::vector<unsigned char> scratch(kArrayBytes, 0xCD);
  struct Case {
    cudaArray_t dst;
    const void* src;
    size_t w_offset;
    size_t h_offset;
    size_t count;
    cudaMemcpyKind kind;
    int expected;
  };
  const Case to_cases[] = {
      {nullptr, source.data(), 0, 0, 16, cudaMemcpyHostToDevice, kInvalidResourceHandle},
      {array, nullptr, 0, 0, 16, cudaMemcpyHostToDevice, kInvalidValue},
      {array, source.data(), 0, 0, 0, cudaMemcpyHostToDevice, 0},
      {array, source.data(), 100, 0, 16, cudaMemcpyHostToDevice, kInvalidValue},
      {array, source.data(), 0, 0, 16, cudaMemcpyHostToHost, kInvalidMemcpyDirection},
      {array, source.data(), 0, 0, 16, cudaMemcpyDeviceToHost, kInvalidMemcpyDirection},
      {array, source.data(), 0, 0, 16, static_cast<cudaMemcpyKind>(99), 0},
      {array, source.data(), 0, 0, 16, cudaMemcpyDeviceToDevice, kInvalidValue},
      {nullptr, source.data(), 0, 0, 16, cudaMemcpyHostToHost, kInvalidMemcpyDirection},
      {nullptr, source.data(), 0, 0, 0, cudaMemcpyHostToDevice, 0},
  };
  for (const Case& c : to_cases) {
    const cudaError_t our_rc = our_to(c.dst, c.w_offset, c.h_offset, c.src, c.count, c.kind, stream);
    const cudaError_t official_rc =
        official_to(c.dst, c.w_offset, c.h_offset, c.src, c.count, c.kind, stream);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), c.expected);
  }

  struct FromCase {
    void* dst;
    cudaArray_t src;
    size_t w_offset;
    size_t h_offset;
    size_t count;
    cudaMemcpyKind kind;
    int expected;
  };
  const FromCase from_cases[] = {
      {scratch.data(), nullptr, 0, 0, 16, cudaMemcpyDeviceToHost, kInvalidResourceHandle},
      {nullptr, array, 0, 0, 16, cudaMemcpyDeviceToHost, kInvalidValue},
      {scratch.data(), array, 0, 0, 0, cudaMemcpyDeviceToHost, 0},
      {scratch.data(), array, 100, 0, 16, cudaMemcpyDeviceToHost, kInvalidValue},
      {scratch.data(), array, 0, 0, 16, cudaMemcpyHostToHost, kInvalidMemcpyDirection},
      {scratch.data(), array, 0, 0, 16, cudaMemcpyHostToDevice, kInvalidMemcpyDirection},
      {scratch.data(), array, 0, 0, 16, static_cast<cudaMemcpyKind>(99), 0},
      {scratch.data(), array, 0, 0, 16, cudaMemcpyDeviceToDevice, kInvalidValue},
      {scratch.data(), nullptr, 0, 0, 16, cudaMemcpyHostToHost, kInvalidMemcpyDirection},
      {scratch.data(), nullptr, 0, 0, 0, cudaMemcpyDeviceToHost, 0},
  };
  for (const FromCase& c : from_cases) {
    const cudaError_t our_rc =
        our_from(c.dst, c.src, c.w_offset, c.h_offset, c.count, c.kind, stream);
    const cudaError_t official_rc =
        official_from(c.dst, c.src, c.w_offset, c.h_offset, c.count, c.kind, stream);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), c.expected);
  }

  helpers.free_fn(device_src);
  ReleaseArray(array, kRowBytes, kArrayHeight);
  helpers.stream_destroy_fn(stream);
}
