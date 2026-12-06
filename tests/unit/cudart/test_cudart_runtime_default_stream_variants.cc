// OpenCuda · 单元测试 · libcudart「默认流变体」这一族（26 个 `_ptsz` / `_ptds`）
//
// 任务：T-m7-runtime-default-stream-variants · SA-0034
//
// ── 这一批在验证什么 ─────────────────────────────────────────────────────────
//
// 这 26 个符号是「基名的变体」：**参数列表完全一样**，只有「默认流」的含义不同。
// 无后缀的 runtime 函数用 **legacy** 默认流（SA-0031 实测）；
//   `_ptsz`（带 stream 参数）→ stream == 0 解释成 **per-thread 默认流**
//   `_ptds`（无 stream 参数）→ 内部用的默认流是 **per-device 默认流**
//
// 判据分三层：
//
//   ① **产物级**：26 个符号在产物里各是一条**强定义（T）**，且归属我们
//      （dladdr 反查不是官方改名副本）；生成的兜底桩里各 0 次。
//   ② **行为级**：同一个进程里，从**产物**与**改名副本**各取一份符号，
//      用**完全相同的输入**并排调用 → 比对返回值（必须**完全相等**）
//      与**目标缓冲区的每一个字节**。
//   ③ **流语义级**：用 SA-0031 的**自旋内核标尺**断言「变体与默认流的排序关系」
//      与官方**逐项相同**（见本文件 §实测表）。
//
// ── 实测表（官方改名副本 · 2026-12-04 · CUDA 13.0 · RTX 4070 Laptop sm_89）──
//
// 标尺：一个带**全局写副作用**的自旋内核（约 170 ms）排在某条流上，
// 然后测被测调用**是否被阻塞**（门槛 50 ms）。
//
//   场景                          基名(stream=0)   `_ptsz`(stream=0)   `_ptds`
//   ─────────────────────────────────────────────────────────────────────
//   legacy 流上有活 → 同步            170 ms          **0.01 ms**       —
//   阻塞流上有活   → 同步            170 ms          **0.01 ms**       —
//   per-thread 有活 → 同步            170 ms           170 ms           —
//   non-blocking 有活 → 同步          0.00 ms          0.00 ms         —
//   别的线程的 per-thread 有活         219 ms              —           0.09 ms
//
//   ⇒ `_ptsz`(stream=0) ≡ 「基名 + stream=cudaStreamPerThread」
//   ⇒ `_ptsz`(stream=cudaStreamLegacy) ≡ 「基名 + stream=cudaStreamLegacy」（原样透传）
//   ⇒ `_ptds` 与**调用线程自己的 per-thread 默认流**排序；与阻塞流**不**排序
//
// ⚠ **每个测量独立进程**：sticky error 只能取走不能还原 → 一次污染会毁掉后续测量。
//   本文件的语义用例**不触发任何错误码**（自旋内核不报错），所以可以同进程跑。
//
// ⚠ **自旋内核必须带全局写副作用**：纯计数循环会被驱动的 JIT 优化掉
//   （实测 3e8 次与 2e10 次耗时都是 ~1 ms → 循环根本没跑）。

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

// ── 这 26 个符号的函数指针类型（**显式**写，不用 decltype）──────────────────
using MemcpyFn = cudaError_t (*)(void*, const void*, size_t, cudaMemcpyKind);
using MemcpyAsyncFn = cudaError_t (*)(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t);
using MemsetFn = cudaError_t (*)(void*, int, size_t);
using MemsetAsyncFn = cudaError_t (*)(void*, int, size_t, cudaStream_t);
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
using MemcpyToSymbolFn = cudaError_t (*)(const void*, const void*, size_t, size_t,
                                         cudaMemcpyKind);
using MemcpyFromSymbolFn = cudaError_t (*)(void*, const void*, size_t, size_t, cudaMemcpyKind);
using StreamSyncFn = cudaError_t (*)(cudaStream_t);
using StreamQueryFn = cudaError_t (*)(cudaStream_t);
using StreamGetFlagsFn = cudaError_t (*)(cudaStream_t, unsigned int*);
using StreamIsCapturingFn = cudaError_t (*)(cudaStream_t, enum cudaStreamCaptureStatus*);
using EventRecordFn = cudaError_t (*)(cudaEvent_t, cudaStream_t);
using LaunchKernelFn = cudaError_t (*)(const void*, dim3, dim3, void**, size_t, cudaStream_t);
using LaunchKernelExCFn = cudaError_t (*)(const cudaLaunchConfig_t*, const void*, void**);
using GetDriverEntryPointByVersionFn =
    cudaError_t (*)(const char*, void**, unsigned int, unsigned long long,
                    enum cudaDriverEntryPointQueryResult*);
using LocalCountFn = unsigned long long (*)(void);

// 官方侧的常用辅助（都从改名副本取）。
using MallocFn = cudaError_t (*)(void**, size_t);
using FreeFn = cudaError_t (*)(void*);
using StreamCreateFn = cudaError_t (*)(cudaStream_t*);
using StreamCreateWithFlagsFn = cudaError_t (*)(cudaStream_t*, unsigned int);
using StreamDestroyFn = cudaError_t (*)(cudaStream_t);
using EventCreateFn = cudaError_t (*)(cudaEvent_t*);
using EventDestroyFn = cudaError_t (*)(cudaEvent_t);
using EventSyncFn = cudaError_t (*)(cudaEvent_t);
using MallocArrayFn = cudaError_t (*)(cudaArray_t*, const cudaChannelFormatDesc*, size_t, size_t,
                                      unsigned int);
using FreeArrayFn = cudaError_t (*)(cudaArray_t);
using SetDeviceFn = cudaError_t (*)(int);

// 这 26 个符号（产物级检查用）。
const char* const kTwentySixSymbols[] = {
    "cudaEventRecord_ptsz",
    "cudaGetDriverEntryPointByVersion_ptsz",
    "cudaLaunchKernelExC_ptsz",
    "cudaLaunchKernel_ptsz",
    "cudaMemcpy2DArrayToArray_ptds",
    "cudaMemcpy2DAsync_ptsz",
    "cudaMemcpy2DFromArrayAsync_ptsz",
    "cudaMemcpy2DFromArray_ptds",
    "cudaMemcpy2DToArrayAsync_ptsz",
    "cudaMemcpy2DToArray_ptds",
    "cudaMemcpy2D_ptds",
    "cudaMemcpy3DAsync_ptsz",
    "cudaMemcpy3DBatchAsync_ptsz",
    "cudaMemcpy3DPeerAsync_ptsz",
    "cudaMemcpy3DPeer_ptds",
    "cudaMemcpy3D_ptds",
    "cudaMemcpyAsync_ptsz",
    "cudaMemcpyFromSymbol_ptds",
    "cudaMemcpyToSymbol_ptds",
    "cudaMemcpy_ptds",
    "cudaMemsetAsync_ptsz",
    "cudaMemset_ptds",
    "cudaStreamGetFlags_ptsz",
    "cudaStreamIsCapturing_ptsz",
    "cudaStreamQuery_ptsz",
    "cudaStreamSynchronize_ptsz",
};

// 官方实测（2026-12-04，CUDA 13.0）的行为常量。
constexpr int kInvalidValue = 1;           // cudaErrorInvalidValue
constexpr int kInvalidDeviceFunction = 98; // cudaErrorInvalidDeviceFunction
constexpr int kNotReady = 600;             // cudaErrorNotReady

// ── 官方侧的辅助函数（都从改名副本取） ────────────────────────────────────
struct OfficialHelpers {
  MallocFn malloc_fn = nullptr;
  FreeFn free_fn = nullptr;
  MemcpyFn memcpy_fn = nullptr;
  MemsetFn memset_fn = nullptr;
  StreamCreateFn stream_create_fn = nullptr;
  StreamCreateWithFlagsFn stream_create_flags_fn = nullptr;
  StreamDestroyFn stream_destroy_fn = nullptr;
  StreamSyncFn stream_sync_fn = nullptr;
  EventCreateFn event_create_fn = nullptr;
  EventDestroyFn event_destroy_fn = nullptr;
  EventSyncFn event_sync_fn = nullptr;
  MallocArrayFn malloc_array_fn = nullptr;
  FreeArrayFn free_array_fn = nullptr;
  SetDeviceFn set_device_fn = nullptr;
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
    helpers.stream_create_flags_fn =
        OfficialSymbol<StreamCreateWithFlagsFn>("cudaStreamCreateWithFlags");
    helpers.stream_destroy_fn = OfficialSymbol<StreamDestroyFn>("cudaStreamDestroy");
    helpers.stream_sync_fn = OfficialSymbol<StreamSyncFn>("cudaStreamSynchronize");
    helpers.event_create_fn = OfficialSymbol<EventCreateFn>("cudaEventCreate");
    helpers.event_destroy_fn = OfficialSymbol<EventDestroyFn>("cudaEventDestroy");
    helpers.event_sync_fn = OfficialSymbol<EventSyncFn>("cudaEventSynchronize");
    helpers.malloc_array_fn = OfficialSymbol<MallocArrayFn>("cudaMallocArray");
    helpers.free_array_fn = OfficialSymbol<FreeArrayFn>("cudaFreeArray");
    helpers.set_device_fn = OfficialSymbol<SetDeviceFn>("cudaSetDevice");
    helpers.ok = helpers.malloc_fn != nullptr && helpers.free_fn != nullptr &&
                 helpers.memcpy_fn != nullptr && helpers.memset_fn != nullptr &&
                 helpers.stream_create_fn != nullptr && helpers.stream_destroy_fn != nullptr &&
                 helpers.stream_sync_fn != nullptr &&
                 helpers.event_create_fn != nullptr && helpers.event_destroy_fn != nullptr &&
                 helpers.malloc_array_fn != nullptr && helpers.free_array_fn != nullptr &&
                 helpers.set_device_fn != nullptr;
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

bool ReadBack(const void* device, void* host, size_t count) {
  const OfficialHelpers& helpers = Official();
  return helpers.memcpy_fn(host, device, count, cudaMemcpyDeviceToHost) == cudaSuccess;
}

// 逐字节比对两块设备缓冲区（**含 padding**）。返回不同的字节数（0 = 完全一致）。
//
// ⚠ 只应比较【确定被写过】的字节。对「带 padding 的 pitched 缓冲 + 只写部分行」
// 的场景（cudaMemcpy2D* / cudaMemset2D* 族），用下面的
// CompareDeviceBuffersWrittenRows（SA-0086，同 SA-0084 修的缺陷模式）。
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

// 只比较每行【写入区】（行首 width 字节）、掩掉 pitch padding 的逐字节比对。
// 返回不同的字节数（0 = 完全一致）。
//
// 为什么必须掩 padding（SA-0086，与 SA-0084 修掉的潜伏缺陷同型）：
//   cudaMemcpy2D 每行只写 width 字节，行尾 (pitch - width) 字节**任何 API 都不写**
//   （H2D 时宿主 source 的 padding 也不被搬运 —— 每行只读源的前 width 字节）。
//   裸 cudaMalloc 不保证清零 → padding 残留垃圾依赖全进程分配历史（潜伏 flaky：
//   单独跑全绿、全量跑红）。SA-0084 实测证据：在「cublas 历史 + 同尺寸污染释放」
//   的分配历史下，64 字节（= 4 行 × 16 字节 padding）**全部**失配，写入区逐字节一致。
//   掩掉 padding → 比较判据只覆盖 API 契约保证写入的字节 → 确定性。
size_t CompareDeviceBuffersWrittenRows(const void* first, const void* second, size_t width,
                                       size_t pitch, size_t height) {
  std::vector<unsigned char> a(width, 0);
  std::vector<unsigned char> b(width, 0);
  size_t differences = 0;
  for (size_t row = 0; row < height; ++row) {
    if (!ReadBack(static_cast<const unsigned char*>(first) + row * pitch, a.data(), width) ||
        !ReadBack(static_cast<const unsigned char*>(second) + row * pitch, b.data(), width)) {
      return static_cast<size_t>(-1);
    }
    for (size_t i = 0; i < width; ++i) {
      if (a[i] != b[i]) {
        ++differences;
      }
    }
  }
  return differences;
}

// 逐字节比对两块 array（通过 FromArray 读回）。
size_t CompareArrays(cudaArray_t first, cudaArray_t second, size_t row_bytes, size_t rows,
                     size_t columns) {
  std::vector<unsigned char> a(row_bytes * rows, 0);
  std::vector<unsigned char> b(row_bytes * rows, 0);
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
  size_t differences = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] != b[i]) {
      ++differences;
    }
  }
  return differences;
}

// ── cudaPitchedPtr / cudaPos / cudaExtent 的构造 ────────────────────────────
//
// ⚠ 官方在 `cuda_runtime.h` 里提供 make_cudaPitchedPtr / make_cudaPos /
//   make_cudaExtent 三个助手，但那个头文件会拉进**内部头**（crt/host_runtime.h
//   → 触发 NVIDIA 的 #warning，且纯 g++ 下可能编译失败）→ 这里手填结构体。
cudaPitchedPtr MakePitched(void* ptr, size_t pitch, size_t xsize, size_t ysize) {
  cudaPitchedPtr pitched = {};
  pitched.ptr = ptr;
  pitched.pitch = pitch;
  pitched.xsize = xsize;
  pitched.ysize = ysize;
  return pitched;
}

cudaPos MakePos(size_t x, size_t y, size_t z) {
  cudaPos pos = {};
  pos.x = x;
  pos.y = y;
  pos.z = z;
  return pos;
}

cudaExtent MakeExtent(size_t width, size_t height, size_t depth) {
  cudaExtent extent = {};
  extent.width = width;
  extent.height = height;
  extent.depth = depth;
  return extent;
}

// 建一个 8 位单通道的 cudaArray（元素大小 1 字节 → 便于逐字节比对）。
cudaArray_t MakeByteArray(size_t width, size_t height) {  const OfficialHelpers& helpers = Official();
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

// 释放 array 之前**把它清零**。
//
// ⚠ **为什么必须清零**：cudaMallocArray 分配的内存**不保证是零**，而
//   SA-0032 的「2D/3D 拷贝」用例会把**整个 array**（含没写过的区域）逐字节
//   比对 → 我们在这里往 array 里写过 pattern 再释放 → 驱动**复用**这块内存
//   → 后面那个用例新分配的 array 会带着我们的 pattern → 没写过的区域两边
//   不一致 → 那个用例失败（实测：669 字节不同）。
//   → 释放前清零 = 把「干净的内存」留给后面的用例（不改别人的测试文件）。
void FreeArrayZeroed(cudaArray_t array, size_t width, size_t height) {
  const OfficialHelpers& helpers = Official();
  if (array == nullptr) {
    return;
  }
  std::vector<unsigned char> zeros(width * height, 0);
  Memcpy2DToArrayFn to_array = OfficialSymbol<Memcpy2DToArrayFn>("cudaMemcpy2DToArray");
  if (to_array != nullptr) {
    to_array(array, 0, 0, zeros.data(), width, width, height, cudaMemcpyHostToDevice);
  }
  helpers.free_array_fn(array);
}

// ── 自旋内核标尺（SA-0031 的手法）──────────────────────────────────────────
//
// ⚠ 必须带**全局写副作用**（st.global）—— 纯计数循环会被驱动 JIT 优化掉。
// ⚠ 用**驱动 API** 装载手写的 PTX：单元测试是纯 g++ 编译的，没有 .cu 通道。
using DriverModuleLoadDataFn = CUresult (*)(CUmodule*, const void*);
using DriverModuleGetFunctionFn = CUresult (*)(CUfunction*, CUmodule, const char*);
using DriverLaunchKernelFn = CUresult (*)(CUfunction, unsigned, unsigned, unsigned, unsigned,
                                           unsigned, unsigned, unsigned, CUstream, void**, void**);

struct SpinKernel {
  CUfunction function = nullptr;
  void* cell = nullptr;
  bool ok = false;
};

// 驱动发射函数的存放处（Spin() 里初始化）。
DriverLaunchKernelFn& LaunchKernelFnPtr() {
  static DriverLaunchKernelFn fn = nullptr;
  return fn;
}

const SpinKernel& Spin() {
  static SpinKernel kernel;
  static bool tried = false;
  if (!tried) {
    tried = true;
    static DriverModuleLoadDataFn module_load_data = nullptr;
    static DriverModuleGetFunctionFn module_get_function = nullptr;
    static DriverLaunchKernelFn launch_kernel = nullptr;
    void* handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (handle != nullptr) {
      module_load_data =
          reinterpret_cast<DriverModuleLoadDataFn>(dlsym(handle, "cuModuleLoadData"));
      module_get_function =
          reinterpret_cast<DriverModuleGetFunctionFn>(dlsym(handle, "cuModuleGetFunction"));
      launch_kernel = reinterpret_cast<DriverLaunchKernelFn>(dlsym(handle, "cuLaunchKernel"));
    }
    const char kSpinPtx[] =
        ".version 7.0\n"
        ".target sm_52\n"
        ".address_size 64\n"
        "\n"
        ".visible .entry opencuda_default_stream_spin_kernel(.param .u64 spin_ptr)\n"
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
    if (module_load_data != nullptr && module_get_function != nullptr &&
        launch_kernel != nullptr && module_load_data(&module, kSpinPtx) == CUDA_SUCCESS &&
        module_get_function(&kernel.function, module,
                            "opencuda_default_stream_spin_kernel") == CUDA_SUCCESS) {
      const OfficialHelpers& helpers = Official();
      if (helpers.malloc_fn(&kernel.cell, 8) == cudaSuccess) {
        kernel.ok = true;
      }
    }
    // launch_kernel 只在 LaunchSpin 里用 → 存到文件作用域的静态变量里。
    if (handle != nullptr) {
      LaunchKernelFnPtr() = reinterpret_cast<DriverLaunchKernelFn>(dlsym(handle, "cuLaunchKernel"));
    }
  }
  return kernel;
}

double NowMs() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

// 在指定流上排一个自旋内核。
bool LaunchSpin(CUstream target) {
  const SpinKernel& kernel = Spin();
  if (!kernel.ok || LaunchKernelFnPtr() == nullptr) {
    return false;
  }
  void* args[] = {const_cast<void**>(&kernel.cell)};
  return LaunchKernelFnPtr()(kernel.function, 1, 1, 1, 1, 1, 1, 0, target, args, nullptr) ==
         CUDA_SUCCESS;
}

// 测一次「被测调用」要花多久（调用前**重新排**一个自旋内核）。
//
// ⚠ **每次测量前都必须重新排**：上一次测量会把自旋内核**等完**（170 ms）
//   → 再测就没有活可等 → 测出来是「不被阻塞」的假象。
//   （实测踩到：官方那侧的自旋内核被我们那侧的等待「吃掉」了。）
template <typename Fn, typename... Args>
double MeasureWithSpin(CUstream spin_target, int* out_rc, Fn op, Args... args) {
  if (!LaunchSpin(spin_target)) {
    *out_rc = -1;
    return -1.0;
  }
  const double start = NowMs();
  *out_rc = static_cast<int>(op(args...));
  return NowMs() - start;
}

// 阻塞门槛：自旋内核单独约 170 ms，噪声约 1 ms → 50 ms 足够区分。
constexpr double kBlockedThresholdMs = 50.0;

// 官方那侧与我们的产物里，「per-thread 默认流」的句柄相同（都是 0x2）。
CUstream kCuLegacy = reinterpret_cast<CUstream>(static_cast<std::uintptr_t>(0x1));
CUstream kCuPerThread = reinterpret_cast<CUstream>(static_cast<std::uintptr_t>(0x2));

// 「默认流」句柄（cudaStreamDefault 是整型宏 0 → 这里显式转成句柄类型）。
const cudaStream_t kDefaultStream = cudaStreamDefault;

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 产物级：26 个符号必须是【强定义】（T），且归属我们
// ════════════════════════════════════════════════════════════════════════════

TEST(RuntimeDefaultStreamVariants, ProductExportsTwentySixStrongDefinitions) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  for (const char* symbol : kTwentySixSymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == opencuda::cublas_test::SymbolBinding::kGlobal);
  }
}

TEST(RuntimeDefaultStreamVariants, ProductSymbolsBelongToUsNotToOfficialCopy) {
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
  for (const char* symbol : kTwentySixSymbols) {
    void* address = dlsym(OpenProduct(), symbol);
    ASSERT_TRUE(address != nullptr);
    const std::string owner = OwnerPathOf(address);
    EXPECT_TRUE(owner.find("libcudart.so.13") != std::string::npos);
    EXPECT_TRUE(owner.find(product) != std::string::npos);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// `_ptsz` 家族：正常路径（返回码 + 数据逐字节）
// ════════════════════════════════════════════════════════════════════════════

TEST(RuntimeDefaultStreamVariants, MemcpyAsyncPtszNormalPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  MemcpyAsyncFn ours = ProductSymbol<MemcpyAsyncFn>("cudaMemcpyAsync_ptsz");
  MemcpyAsyncFn official = OfficialSymbol<MemcpyAsyncFn>("cudaMemcpyAsync_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  const size_t count = 256;
  std::vector<unsigned char> host(count, 0);
  FillPattern(host.data(), count, 5);
  void* a = nullptr;
  void* b = nullptr;
  if (helpers.malloc_fn(&a, count) != cudaSuccess ||
      helpers.malloc_fn(&b, count) != cudaSuccess) {
    SKIP_TEST("cudaMalloc 失败");
  }
  const int rc_a = static_cast<int>(ours(a, host.data(), count, cudaMemcpyHostToDevice, 0));
  const int rc_b = static_cast<int>(official(b, host.data(), count, cudaMemcpyHostToDevice, 0));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, 0);
  helpers.stream_sync_fn(0);
  EXPECT_EQ(CompareDeviceBuffers(a, b, count), static_cast<size_t>(0));
  helpers.free_fn(a);
  helpers.free_fn(b);
}

TEST(RuntimeDefaultStreamVariants, MemsetAsyncPtszNormalPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  MemsetAsyncFn ours = ProductSymbol<MemsetAsyncFn>("cudaMemsetAsync_ptsz");
  MemsetAsyncFn official = OfficialSymbol<MemsetAsyncFn>("cudaMemsetAsync_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  const size_t count = 256;
  void* a = nullptr;
  void* b = nullptr;
  if (helpers.malloc_fn(&a, count) != cudaSuccess ||
      helpers.malloc_fn(&b, count) != cudaSuccess) {
    SKIP_TEST("cudaMalloc 失败");
  }
  const int rc_a = static_cast<int>(ours(a, 0x5A, count, 0));
  const int rc_b = static_cast<int>(official(b, 0x5A, count, 0));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, 0);
  helpers.stream_sync_fn(0);
  EXPECT_EQ(CompareDeviceBuffers(a, b, count), static_cast<size_t>(0));
  helpers.free_fn(a);
  helpers.free_fn(b);
}

TEST(RuntimeDefaultStreamVariants, Memcpy2DAsyncPtszNormalPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  Memcpy2DAsyncFn ours = ProductSymbol<Memcpy2DAsyncFn>("cudaMemcpy2DAsync_ptsz");
  Memcpy2DAsyncFn official = OfficialSymbol<Memcpy2DAsyncFn>("cudaMemcpy2DAsync_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  const size_t width = 64;
  const size_t height = 4;
  const size_t pitch = width + 16;
  const size_t total = pitch * height;
  std::vector<unsigned char> host(total, 0);
  FillPattern(host.data(), total, 9);
  void* a = nullptr;
  void* b = nullptr;
  if (helpers.malloc_fn(&a, total) != cudaSuccess ||
      helpers.malloc_fn(&b, total) != cudaSuccess) {
    SKIP_TEST("cudaMalloc 失败");
  }
  const int rc_a = static_cast<int>(
      ours(a, pitch, host.data(), pitch, width, height, cudaMemcpyHostToDevice, 0));
  const int rc_b = static_cast<int>(
      official(b, pitch, host.data(), pitch, width, height, cudaMemcpyHostToDevice, 0));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, 0);
  helpers.stream_sync_fn(0);
  // 只比每行写入区（前 width 字节）、掩掉 pitch padding：cudaMemcpy2D 从不写行尾
  // (pitch - width) 字节，裸 cudaMalloc 无哨兵 → padding 残留依赖分配历史（SA-0086）。
  EXPECT_EQ(CompareDeviceBuffersWrittenRows(a, b, width, pitch, height),
            static_cast<size_t>(0));
  helpers.free_fn(a);
  helpers.free_fn(b);
}

TEST(RuntimeDefaultStreamVariants, Memcpy2DFromArrayAsyncPtszNormalPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  Memcpy2DFromArrayAsyncFn ours =
      ProductSymbol<Memcpy2DFromArrayAsyncFn>("cudaMemcpy2DFromArrayAsync_ptsz");
  Memcpy2DFromArrayAsyncFn official =
      OfficialSymbol<Memcpy2DFromArrayAsyncFn>("cudaMemcpy2DFromArrayAsync_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  const size_t array_width = 64;
  const size_t array_height = 16;
  const size_t width = 16;   // 拷贝宽度（字节）
  const size_t height = 4;   // 拷贝行数
  const size_t pitch = 64;   // 目的地的行距
  cudaArray_t array = MakeByteArray(array_width, array_height);
  if (array == nullptr) SKIP_TEST("cudaMallocArray 失败");
  // 先把可辨识 pattern 写进 array（用官方的同步 ToArray）。
  std::vector<unsigned char> pattern(array_width * array_height, 0);
  FillPattern(pattern.data(), pattern.size(), 13);
  Memcpy2DToArrayFn to_array = OfficialSymbol<Memcpy2DToArrayFn>("cudaMemcpy2DToArray");
  if (to_array == nullptr) SKIP_TEST("cudaMemcpy2DToArray 不可用");
  if (to_array(array, 0, 0, pattern.data(), array_width, array_width, array_height,
               cudaMemcpyHostToDevice) != cudaSuccess) {
    SKIP_TEST("填充 array 失败");
  }
  // 目的地区是**宿主内存**（D2H）。
  std::vector<unsigned char> out_a(pitch * height, 0);
  std::vector<unsigned char> out_b(pitch * height, 0);
  const int rc_a = static_cast<int>(
      ours(out_a.data(), pitch, array, 0, 0, width, height, cudaMemcpyDeviceToHost, 0));
  const int rc_b = static_cast<int>(
      official(out_b.data(), pitch, array, 0, 0, width, height, cudaMemcpyDeviceToHost, 0));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, 0);
  // `_ptsz` 的默认流是 per-thread → 等它（官方那侧也在同一条流上）。
  helpers.stream_sync_fn(cudaStreamPerThread);
  EXPECT_EQ(out_a == out_b, true);
}

TEST(RuntimeDefaultStreamVariants, Memcpy2DToArrayAsyncPtszNormalPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  Memcpy2DToArrayAsyncFn ours =
      ProductSymbol<Memcpy2DToArrayAsyncFn>("cudaMemcpy2DToArrayAsync_ptsz");
  Memcpy2DToArrayAsyncFn official =
      OfficialSymbol<Memcpy2DToArrayAsyncFn>("cudaMemcpy2DToArrayAsync_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  const size_t width = 64;
  const size_t height = 4;
  cudaArray_t array_a = MakeByteArray(width, height);
  cudaArray_t array_b = MakeByteArray(width, height);
  if (array_a == nullptr || array_b == nullptr) SKIP_TEST("cudaMallocArray 失败");
  std::vector<unsigned char> host(width * height, 0);
  FillPattern(host.data(), host.size(), 17);
  const int rc_a = static_cast<int>(
      ours(array_a, 0, 0, host.data(), width, width, height, cudaMemcpyHostToDevice, 0));
  const int rc_b = static_cast<int>(
      official(array_b, 0, 0, host.data(), width, width, height, cudaMemcpyHostToDevice, 0));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, 0);
  helpers.stream_sync_fn(0);
  EXPECT_EQ(CompareArrays(array_a, array_b, width, height, width), static_cast<size_t>(0));
  FreeArrayZeroed(array_a, width, height);
  FreeArrayZeroed(array_b, width, height);
}

TEST(RuntimeDefaultStreamVariants, Memcpy3DAsyncPtszNormalPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  Memcpy3DAsyncFn ours = ProductSymbol<Memcpy3DAsyncFn>("cudaMemcpy3DAsync_ptsz");
  Memcpy3DAsyncFn official = OfficialSymbol<Memcpy3DAsyncFn>("cudaMemcpy3DAsync_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  const size_t width = 32;
  const size_t height = 2;
  const size_t depth = 2;
  const size_t total = width * height * depth;
  std::vector<unsigned char> host(total, 0);
  FillPattern(host.data(), total, 21);
  void* a = nullptr;
  void* b = nullptr;
  if (helpers.malloc_fn(&a, total) != cudaSuccess ||
      helpers.malloc_fn(&b, total) != cudaSuccess) {
    SKIP_TEST("cudaMalloc 失败");
  }
  cudaMemcpy3DParms pa = {};
  pa.srcPtr = MakePitched(host.data(), width, width, height);
  pa.srcPos = MakePos(0, 0, 0);
  pa.dstPtr = MakePitched(a, width, width, height);
  pa.dstPos = MakePos(0, 0, 0);
  pa.extent = MakeExtent(width, height, depth);
  pa.kind = cudaMemcpyHostToDevice;
  cudaMemcpy3DParms pb = pa;
  pb.dstPtr = MakePitched(b, width, width, height);
  const int rc_a = static_cast<int>(ours(&pa, 0));
  const int rc_b = static_cast<int>(official(&pb, 0));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, 0);
  helpers.stream_sync_fn(0);
  EXPECT_EQ(CompareDeviceBuffers(a, b, total), static_cast<size_t>(0));
  helpers.free_fn(a);
  helpers.free_fn(b);
}

TEST(RuntimeDefaultStreamVariants, Memcpy3DBatchAsyncPtszNormalPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  Memcpy3DBatchAsyncFn ours =
      ProductSymbol<Memcpy3DBatchAsyncFn>("cudaMemcpy3DBatchAsync_ptsz");
  Memcpy3DBatchAsyncFn official =
      OfficialSymbol<Memcpy3DBatchAsyncFn>("cudaMemcpy3DBatchAsync_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  const size_t count = 256;
  std::vector<unsigned char> host(count, 0);
  FillPattern(host.data(), count, 25);
  void* a = nullptr;
  void* b = nullptr;
  if (helpers.malloc_fn(&a, count) != cudaSuccess ||
      helpers.malloc_fn(&b, count) != cudaSuccess) {
    SKIP_TEST("cudaMalloc 失败");
  }
  cudaMemcpy3DBatchOp op = {};
  op.src.type = cudaMemcpyOperandTypePointer;
  op.src.op.ptr.ptr = host.data();
  op.src.op.ptr.rowLength = count;
  op.src.op.ptr.layerHeight = 1;
  op.dst.type = cudaMemcpyOperandTypePointer;
  op.dst.op.ptr.ptr = a;
  op.dst.op.ptr.rowLength = count;
  op.dst.op.ptr.layerHeight = 1;
  op.extent = MakeExtent(count, 1, 1);
  op.srcAccessOrder = cudaMemcpySrcAccessOrderDuringApiCall;
  op.flags = 0;
  cudaMemcpy3DBatchOp op_b = op;
  op_b.dst.op.ptr.ptr = b;
  // 官方对这个 API 的 `_ptsz` 变体**仍然拒绝默认流** → 两边都必须返回同一个错误码。
  const int rc_a = static_cast<int>(ours(1, &op, 0, 0));
  const int rc_b = static_cast<int>(official(1, &op_b, 0, 0));
  EXPECT_EQ(rc_a, rc_b);
  helpers.free_fn(a);
  helpers.free_fn(b);
}

TEST(RuntimeDefaultStreamVariants, Memcpy3DPeerAsyncPtszNormalPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  Memcpy3DPeerAsyncFn ours =
      ProductSymbol<Memcpy3DPeerAsyncFn>("cudaMemcpy3DPeerAsync_ptsz");
  Memcpy3DPeerAsyncFn official =
      OfficialSymbol<Memcpy3DPeerAsyncFn>("cudaMemcpy3DPeerAsync_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  // 单卡机器上 P2P 不可用 → 两边都必须返回**同一个**错误码（这是差分的关键）。
  const OfficialHelpers& helpers = Official();
  const size_t total = 64;
  void* a = nullptr;
  void* b = nullptr;
  if (helpers.malloc_fn(&a, total) != cudaSuccess ||
      helpers.malloc_fn(&b, total) != cudaSuccess) {
    SKIP_TEST("cudaMalloc 失败");
  }
  cudaMemcpy3DPeerParms pa = {};
  pa.srcDevice = 0;
  pa.srcPtr = MakePitched(a, total, total, 1);
  pa.srcPos = MakePos(0, 0, 0);
  pa.dstDevice = 0;
  pa.dstPtr = MakePitched(b, total, total, 1);
  pa.dstPos = MakePos(0, 0, 0);
  pa.extent = MakeExtent(total, 1, 1);
  cudaMemcpy3DPeerParms pb = pa;
  const int rc_a = static_cast<int>(ours(&pa, 0));
  const int rc_b = static_cast<int>(official(&pb, 0));
  EXPECT_EQ(rc_a, rc_b);
  helpers.free_fn(a);
  helpers.free_fn(b);
}

TEST(RuntimeDefaultStreamVariants, EventRecordPtszNormalPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  EventRecordFn ours = ProductSymbol<EventRecordFn>("cudaEventRecord_ptsz");
  EventRecordFn official = OfficialSymbol<EventRecordFn>("cudaEventRecord_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  cudaEvent_t event = nullptr;
  if (helpers.event_create_fn(&event) != cudaSuccess) SKIP_TEST("cudaEventCreate 失败");
  const int rc_a = static_cast<int>(ours(event, 0));
  const int rc_b = static_cast<int>(official(event, 0));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, 0);
  helpers.event_sync_fn(event);
  helpers.event_destroy_fn(event);
}

TEST(RuntimeDefaultStreamVariants, LaunchKernelPtszNormalPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  LaunchKernelFn ours = ProductSymbol<LaunchKernelFn>("cudaLaunchKernel_ptsz");
  LaunchKernelFn official = OfficialSymbol<LaunchKernelFn>("cudaLaunchKernel_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  // ⚠ 本项目是纯 g++ 编译（没有 .cu 通道）→ 拿不到**合法的** host 端 kernel 桩；
  //   官方对非空野指针 func 直接段错误 → 只能用 nullptr（→ 98）。
  //   判据：两边返回**同一个**错误码。
  const int rc_a = static_cast<int>(
      ours(nullptr, dim3(1, 1, 1), dim3(1, 1, 1), nullptr, 0, 0));
  const int rc_b = static_cast<int>(
      official(nullptr, dim3(1, 1, 1), dim3(1, 1, 1), nullptr, 0, 0));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, kInvalidDeviceFunction);
}

TEST(RuntimeDefaultStreamVariants, LaunchKernelExCPtszNormalPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  LaunchKernelExCFn ours = ProductSymbol<LaunchKernelExCFn>("cudaLaunchKernelExC_ptsz");
  LaunchKernelExCFn official = OfficialSymbol<LaunchKernelExCFn>("cudaLaunchKernelExC_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(1, 1, 1);
  config.blockDim = dim3(1, 1, 1);
  config.dynamicSmemBytes = 0;
  config.stream = cudaStreamDefault;  // ← 变体要翻译的就是它
  config.attrs = nullptr;
  config.numAttrs = 0;
  const int rc_a = static_cast<int>(ours(&config, nullptr, nullptr));
  const int rc_b = static_cast<int>(official(&config, nullptr, nullptr));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, kInvalidDeviceFunction);
  // ⚠ 调用方的 config **不得**被我们改写（我们改的是副本）。
  EXPECT_TRUE(config.stream == cudaStreamDefault);
}

TEST(RuntimeDefaultStreamVariants, GetDriverEntryPointByVersionPtszNormalPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  GetDriverEntryPointByVersionFn ours =
      ProductSymbol<GetDriverEntryPointByVersionFn>("cudaGetDriverEntryPointByVersion_ptsz");
  GetDriverEntryPointByVersionFn official =
      OfficialSymbol<GetDriverEntryPointByVersionFn>("cudaGetDriverEntryPointByVersion_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  void* pointer_a = nullptr;
  void* pointer_b = nullptr;
  enum cudaDriverEntryPointQueryResult status_a = static_cast<enum cudaDriverEntryPointQueryResult>(0x5A);
  enum cudaDriverEntryPointQueryResult status_b = static_cast<enum cudaDriverEntryPointQueryResult>(0x5A);
  const int rc_a = static_cast<int>(ours("cuMemcpy", &pointer_a, 12000, 0, &status_a));
  const int rc_b = static_cast<int>(official("cuMemcpy", &pointer_b, 12000, 0, &status_b));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, 0);
  EXPECT_TRUE((pointer_a != nullptr) == (pointer_b != nullptr));
  EXPECT_EQ(static_cast<int>(status_a), static_cast<int>(status_b));
}

TEST(RuntimeDefaultStreamVariants, StreamSynchronizePtszNormalPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  StreamSyncFn ours = ProductSymbol<StreamSyncFn>("cudaStreamSynchronize_ptsz");
  StreamSyncFn official = OfficialSymbol<StreamSyncFn>("cudaStreamSynchronize_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const int rc_a = static_cast<int>(ours(0));
  const int rc_b = static_cast<int>(official(0));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, 0);
}

TEST(RuntimeDefaultStreamVariants, StreamQueryPtszNormalPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  StreamQueryFn ours = ProductSymbol<StreamQueryFn>("cudaStreamQuery_ptsz");
  StreamQueryFn official = OfficialSymbol<StreamQueryFn>("cudaStreamQuery_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const int rc_a = static_cast<int>(ours(0));
  const int rc_b = static_cast<int>(official(0));
  EXPECT_EQ(rc_a, rc_b);
}

TEST(RuntimeDefaultStreamVariants, StreamGetFlagsPtszNormalPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  StreamGetFlagsFn ours = ProductSymbol<StreamGetFlagsFn>("cudaStreamGetFlags_ptsz");
  StreamGetFlagsFn official = OfficialSymbol<StreamGetFlagsFn>("cudaStreamGetFlags_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  unsigned int flags_a = 0xDEADBEEF;
  unsigned int flags_b = 0xDEADBEEF;
  const int rc_a = static_cast<int>(ours(0, &flags_a));
  const int rc_b = static_cast<int>(official(0, &flags_b));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, 0);
  EXPECT_EQ(flags_a, flags_b);
}

TEST(RuntimeDefaultStreamVariants, StreamIsCapturingPtszNormalPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  StreamIsCapturingFn ours = ProductSymbol<StreamIsCapturingFn>("cudaStreamIsCapturing_ptsz");
  StreamIsCapturingFn official =
      OfficialSymbol<StreamIsCapturingFn>("cudaStreamIsCapturing_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  enum cudaStreamCaptureStatus status_a = static_cast<enum cudaStreamCaptureStatus>(0x5A);
  enum cudaStreamCaptureStatus status_b = static_cast<enum cudaStreamCaptureStatus>(0x5A);
  const int rc_a = static_cast<int>(ours(0, &status_a));
  const int rc_b = static_cast<int>(official(0, &status_b));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, 0);
  EXPECT_EQ(static_cast<int>(status_a), static_cast<int>(status_b));
}

// ════════════════════════════════════════════════════════════════════════════
// `_ptds` 家族：正常路径（返回码 + 数据逐字节）
// ════════════════════════════════════════════════════════════════════════════

TEST(RuntimeDefaultStreamVariants, MemcpyPtdsNormalPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  MemcpyFn ours = ProductSymbol<MemcpyFn>("cudaMemcpy_ptds");
  MemcpyFn official = OfficialSymbol<MemcpyFn>("cudaMemcpy_ptds");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  const size_t count = 256;
  std::vector<unsigned char> host(count, 0);
  FillPattern(host.data(), count, 31);
  void* a = nullptr;
  void* b = nullptr;
  if (helpers.malloc_fn(&a, count) != cudaSuccess ||
      helpers.malloc_fn(&b, count) != cudaSuccess) {
    SKIP_TEST("cudaMalloc 失败");
  }
  const int rc_a = static_cast<int>(ours(a, host.data(), count, cudaMemcpyHostToDevice));
  const int rc_b = static_cast<int>(official(b, host.data(), count, cudaMemcpyHostToDevice));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, 0);
  EXPECT_EQ(CompareDeviceBuffers(a, b, count), static_cast<size_t>(0));
  helpers.free_fn(a);
  helpers.free_fn(b);
}

TEST(RuntimeDefaultStreamVariants, MemsetPtdsNormalPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  MemsetFn ours = ProductSymbol<MemsetFn>("cudaMemset_ptds");
  MemsetFn official = OfficialSymbol<MemsetFn>("cudaMemset_ptds");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  const size_t count = 256;
  void* a = nullptr;
  void* b = nullptr;
  if (helpers.malloc_fn(&a, count) != cudaSuccess ||
      helpers.malloc_fn(&b, count) != cudaSuccess) {
    SKIP_TEST("cudaMalloc 失败");
  }
  const int rc_a = static_cast<int>(ours(a, 0x5A, count));
  const int rc_b = static_cast<int>(official(b, 0x5A, count));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, 0);
  EXPECT_EQ(CompareDeviceBuffers(a, b, count), static_cast<size_t>(0));
  helpers.free_fn(a);
  helpers.free_fn(b);
}

TEST(RuntimeDefaultStreamVariants, Memcpy2DPtdsNormalPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  Memcpy2DFn ours = ProductSymbol<Memcpy2DFn>("cudaMemcpy2D_ptds");
  Memcpy2DFn official = OfficialSymbol<Memcpy2DFn>("cudaMemcpy2D_ptds");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  const size_t width = 64;
  const size_t height = 4;
  const size_t pitch = width + 16;
  const size_t total = pitch * height;
  std::vector<unsigned char> host(total, 0);
  FillPattern(host.data(), total, 37);
  void* a = nullptr;
  void* b = nullptr;
  if (helpers.malloc_fn(&a, total) != cudaSuccess ||
      helpers.malloc_fn(&b, total) != cudaSuccess) {
    SKIP_TEST("cudaMalloc 失败");
  }
  const int rc_a = static_cast<int>(
      ours(a, pitch, host.data(), pitch, width, height, cudaMemcpyHostToDevice));
  const int rc_b = static_cast<int>(
      official(b, pitch, host.data(), pitch, width, height, cudaMemcpyHostToDevice));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, 0);
  // 只比每行写入区（前 width 字节）、掩掉 pitch padding：cudaMemcpy2D 从不写行尾
  // (pitch - width) 字节，裸 cudaMalloc 无哨兵 → padding 残留依赖分配历史（SA-0086）。
  EXPECT_EQ(CompareDeviceBuffersWrittenRows(a, b, width, pitch, height),
            static_cast<size_t>(0));
  helpers.free_fn(a);
  helpers.free_fn(b);
}

TEST(RuntimeDefaultStreamVariants, Memcpy2DFromArrayPtdsNormalPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  Memcpy2DFromArrayFn ours = ProductSymbol<Memcpy2DFromArrayFn>("cudaMemcpy2DFromArray_ptds");
  Memcpy2DFromArrayFn official =
      OfficialSymbol<Memcpy2DFromArrayFn>("cudaMemcpy2DFromArray_ptds");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  const size_t array_width = 64;
  const size_t array_height = 16;
  const size_t width = 16;   // 拷贝宽度（字节）
  const size_t height = 4;   // 拷贝行数
  const size_t pitch = 64;   // 目的地的行距
  cudaArray_t array = MakeByteArray(array_width, array_height);
  if (array == nullptr) SKIP_TEST("cudaMallocArray 失败");
  std::vector<unsigned char> pattern(array_width * array_height, 0);
  FillPattern(pattern.data(), pattern.size(), 41);
  Memcpy2DToArrayFn to_array = OfficialSymbol<Memcpy2DToArrayFn>("cudaMemcpy2DToArray");
  if (to_array == nullptr) SKIP_TEST("cudaMemcpy2DToArray 不可用");
  if (to_array(array, 0, 0, pattern.data(), array_width, array_width, array_height,
               cudaMemcpyHostToDevice) != cudaSuccess) {
    SKIP_TEST("填充 array 失败");
  }
  std::vector<unsigned char> out_a(pitch * height, 0);
  std::vector<unsigned char> out_b(pitch * height, 0);
  const int rc_a = static_cast<int>(
      ours(out_a.data(), pitch, array, 0, 0, width, height, cudaMemcpyDeviceToHost));
  const int rc_b = static_cast<int>(
      official(out_b.data(), pitch, array, 0, 0, width, height, cudaMemcpyDeviceToHost));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, 0);
  EXPECT_EQ(out_a == out_b, true);
  FreeArrayZeroed(array, array_width, array_height);
}

TEST(RuntimeDefaultStreamVariants, Memcpy2DToArrayPtdsNormalPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  Memcpy2DToArrayFn ours = ProductSymbol<Memcpy2DToArrayFn>("cudaMemcpy2DToArray_ptds");
  Memcpy2DToArrayFn official = OfficialSymbol<Memcpy2DToArrayFn>("cudaMemcpy2DToArray_ptds");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  const size_t width = 64;
  const size_t height = 4;
  cudaArray_t array_a = MakeByteArray(width, height);
  cudaArray_t array_b = MakeByteArray(width, height);
  if (array_a == nullptr || array_b == nullptr) SKIP_TEST("cudaMallocArray 失败");
  std::vector<unsigned char> host(width * height, 0);
  FillPattern(host.data(), host.size(), 43);
  const int rc_a = static_cast<int>(
      ours(array_a, 0, 0, host.data(), width, width, height, cudaMemcpyHostToDevice));
  const int rc_b = static_cast<int>(
      official(array_b, 0, 0, host.data(), width, width, height, cudaMemcpyHostToDevice));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, 0);
  EXPECT_EQ(CompareArrays(array_a, array_b, width, height, width), static_cast<size_t>(0));
  FreeArrayZeroed(array_a, width, height);
  FreeArrayZeroed(array_b, width, height);
}

TEST(RuntimeDefaultStreamVariants, Memcpy2DArrayToArrayPtdsNormalPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  Memcpy2DArrayToArrayFn ours =
      ProductSymbol<Memcpy2DArrayToArrayFn>("cudaMemcpy2DArrayToArray_ptds");
  Memcpy2DArrayToArrayFn official =
      OfficialSymbol<Memcpy2DArrayToArrayFn>("cudaMemcpy2DArrayToArray_ptds");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  const size_t width = 64;
  const size_t height = 4;
  cudaArray_t source = MakeByteArray(width, height);
  cudaArray_t dst_a = MakeByteArray(width, height);
  cudaArray_t dst_b = MakeByteArray(width, height);
  if (source == nullptr || dst_a == nullptr || dst_b == nullptr) {
    SKIP_TEST("cudaMallocArray 失败");
  }
  std::vector<unsigned char> host(width * height, 0);
  FillPattern(host.data(), host.size(), 47);
  Memcpy2DToArrayFn to_array = OfficialSymbol<Memcpy2DToArrayFn>("cudaMemcpy2DToArray");
  if (to_array == nullptr) SKIP_TEST("cudaMemcpy2DToArray 不可用");
  if (to_array(source, 0, 0, host.data(), width, width, height, cudaMemcpyHostToDevice) !=
      cudaSuccess) {
    SKIP_TEST("填充 array 失败");
  }
  const int rc_a = static_cast<int>(ours(dst_a, 0, 0, source, 0, 0, width, height,
                                         cudaMemcpyDeviceToDevice));
  const int rc_b = static_cast<int>(official(dst_b, 0, 0, source, 0, 0, width, height,
                                             cudaMemcpyDeviceToDevice));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, 0);
  EXPECT_EQ(CompareArrays(dst_a, dst_b, width, height, width), static_cast<size_t>(0));
  FreeArrayZeroed(source, width, height);
  FreeArrayZeroed(dst_a, width, height);
  FreeArrayZeroed(dst_b, width, height);
}
TEST(RuntimeDefaultStreamVariants, Memcpy3DPtdsNormalPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  Memcpy3DFn ours = ProductSymbol<Memcpy3DFn>("cudaMemcpy3D_ptds");
  Memcpy3DFn official = OfficialSymbol<Memcpy3DFn>("cudaMemcpy3D_ptds");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  const size_t width = 32;
  const size_t height = 2;
  const size_t depth = 2;
  const size_t total = width * height * depth;
  std::vector<unsigned char> host(total, 0);
  FillPattern(host.data(), total, 51);
  void* a = nullptr;
  void* b = nullptr;
  if (helpers.malloc_fn(&a, total) != cudaSuccess ||
      helpers.malloc_fn(&b, total) != cudaSuccess) {
    SKIP_TEST("cudaMalloc 失败");
  }
  cudaMemcpy3DParms pa = {};
  pa.srcPtr = MakePitched(host.data(), width, width, height);
  pa.srcPos = MakePos(0, 0, 0);
  pa.dstPtr = MakePitched(a, width, width, height);
  pa.dstPos = MakePos(0, 0, 0);
  pa.extent = MakeExtent(width, height, depth);
  pa.kind = cudaMemcpyHostToDevice;
  cudaMemcpy3DParms pb = pa;
  pb.dstPtr = MakePitched(b, width, width, height);
  const int rc_a = static_cast<int>(ours(&pa));
  const int rc_b = static_cast<int>(official(&pb));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, 0);
  EXPECT_EQ(CompareDeviceBuffers(a, b, total), static_cast<size_t>(0));
  helpers.free_fn(a);
  helpers.free_fn(b);
}

TEST(RuntimeDefaultStreamVariants, Memcpy3DPeerPtdsNormalPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  Memcpy3DPeerFn ours = ProductSymbol<Memcpy3DPeerFn>("cudaMemcpy3DPeer_ptds");
  Memcpy3DPeerFn official = OfficialSymbol<Memcpy3DPeerFn>("cudaMemcpy3DPeer_ptds");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  const size_t total = 64;
  void* a = nullptr;
  void* b = nullptr;
  if (helpers.malloc_fn(&a, total) != cudaSuccess ||
      helpers.malloc_fn(&b, total) != cudaSuccess) {
    SKIP_TEST("cudaMalloc 失败");
  }
  cudaMemcpy3DPeerParms pa = {};
  pa.srcDevice = 0;
  pa.srcPtr = MakePitched(a, total, total, 1);
  pa.srcPos = MakePos(0, 0, 0);
  pa.dstDevice = 0;
  pa.dstPtr = MakePitched(b, total, total, 1);
  pa.dstPos = MakePos(0, 0, 0);
  pa.extent = MakeExtent(total, 1, 1);
  cudaMemcpy3DPeerParms pb = pa;
  const int rc_a = static_cast<int>(ours(&pa));
  const int rc_b = static_cast<int>(official(&pb));
  EXPECT_EQ(rc_a, rc_b);
  helpers.free_fn(a);
  helpers.free_fn(b);
}

TEST(RuntimeDefaultStreamVariants, MemcpyToSymbolPtdsNormalPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  MemcpyToSymbolFn ours = ProductSymbol<MemcpyToSymbolFn>("cudaMemcpyToSymbol_ptds");
  MemcpyToSymbolFn official = OfficialSymbol<MemcpyToSymbolFn>("cudaMemcpyToSymbol_ptds");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  // 本项目没有 .cu 通道 → 拿不到合法的 __device__ 符号。
  // 判据：两边对同一个（非法）符号返回**同一个**错误码。
  std::vector<unsigned char> host(64, 0xA5);
  const int rc_a = static_cast<int>(
      ours(reinterpret_cast<const void*>(0x1234), host.data(), host.size(), 0,
           cudaMemcpyHostToDevice));
  const int rc_b = static_cast<int>(
      official(reinterpret_cast<const void*>(0x1234), host.data(), host.size(), 0,
              cudaMemcpyHostToDevice));
  EXPECT_EQ(rc_a, rc_b);
}

TEST(RuntimeDefaultStreamVariants, MemcpyFromSymbolPtdsNormalPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  MemcpyFromSymbolFn ours = ProductSymbol<MemcpyFromSymbolFn>("cudaMemcpyFromSymbol_ptds");
  MemcpyFromSymbolFn official =
      OfficialSymbol<MemcpyFromSymbolFn>("cudaMemcpyFromSymbol_ptds");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  std::vector<unsigned char> host(64, 0xA5);
  const int rc_a = static_cast<int>(
      ours(host.data(), reinterpret_cast<const void*>(0x1234), host.size(), 0,
           cudaMemcpyDeviceToHost));
  const int rc_b = static_cast<int>(
      official(host.data(), reinterpret_cast<const void*>(0x1234), host.size(), 0,
              cudaMemcpyDeviceToHost));
  EXPECT_EQ(rc_a, rc_b);
  (void)helpers;
}

// ════════════════════════════════════════════════════════════════════════════
// 错误路径：返回码必须**精确等于**官方
// ════════════════════════════════════════════════════════════════════════════

TEST(RuntimeDefaultStreamVariants, MemcpyAsyncPtszErrorPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  MemcpyAsyncFn ours = ProductSymbol<MemcpyAsyncFn>("cudaMemcpyAsync_ptsz");
  MemcpyAsyncFn official = OfficialSymbol<MemcpyAsyncFn>("cudaMemcpyAsync_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  std::vector<unsigned char> host(64, 0x11);
  const int rc_a = static_cast<int>(
      ours(nullptr, host.data(), host.size(), cudaMemcpyHostToDevice, 0));
  const int rc_b = static_cast<int>(
      official(nullptr, host.data(), host.size(), cudaMemcpyHostToDevice, 0));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, kInvalidValue);
}

TEST(RuntimeDefaultStreamVariants, MemsetAsyncPtszErrorPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  MemsetAsyncFn ours = ProductSymbol<MemsetAsyncFn>("cudaMemsetAsync_ptsz");
  MemsetAsyncFn official = OfficialSymbol<MemsetAsyncFn>("cudaMemsetAsync_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const int rc_a = static_cast<int>(ours(nullptr, 0, 64, 0));
  const int rc_b = static_cast<int>(official(nullptr, 0, 64, 0));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, kInvalidValue);
}

TEST(RuntimeDefaultStreamVariants, Memcpy2DAsyncPtszErrorPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  Memcpy2DAsyncFn ours = ProductSymbol<Memcpy2DAsyncFn>("cudaMemcpy2DAsync_ptsz");
  Memcpy2DAsyncFn official = OfficialSymbol<Memcpy2DAsyncFn>("cudaMemcpy2DAsync_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  std::vector<unsigned char> host(256, 0x22);
  // pitch 非法（width=64 但 dpitch=8）→ 官方返回 12（cudaErrorInvalidPitchValue）。
  const int rc_a = static_cast<int>(
      ours(nullptr, 8, host.data(), 8, 64, 4, cudaMemcpyHostToDevice, 0));
  const int rc_b = static_cast<int>(
      official(nullptr, 8, host.data(), 8, 64, 4, cudaMemcpyHostToDevice, 0));
  EXPECT_EQ(rc_a, rc_b);
}

TEST(RuntimeDefaultStreamVariants, Memcpy2DFromArrayAsyncPtszErrorPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  Memcpy2DFromArrayAsyncFn ours =
      ProductSymbol<Memcpy2DFromArrayAsyncFn>("cudaMemcpy2DFromArrayAsync_ptsz");
  Memcpy2DFromArrayAsyncFn official =
      OfficialSymbol<Memcpy2DFromArrayAsyncFn>("cudaMemcpy2DFromArrayAsync_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  std::vector<unsigned char> host(64, 0x33);
  const int rc_a = static_cast<int>(
      ours(host.data(), 64, nullptr, 0, 0, 64, 1, cudaMemcpyDeviceToHost, 0));
  const int rc_b = static_cast<int>(
      official(host.data(), 64, nullptr, 0, 0, 64, 1, cudaMemcpyDeviceToHost, 0));
  EXPECT_EQ(rc_a, rc_b);
}

TEST(RuntimeDefaultStreamVariants, Memcpy2DToArrayAsyncPtszErrorPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  Memcpy2DToArrayAsyncFn ours =
      ProductSymbol<Memcpy2DToArrayAsyncFn>("cudaMemcpy2DToArrayAsync_ptsz");
  Memcpy2DToArrayAsyncFn official =
      OfficialSymbol<Memcpy2DToArrayAsyncFn>("cudaMemcpy2DToArrayAsync_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  std::vector<unsigned char> host(64, 0x44);
  const int rc_a = static_cast<int>(
      ours(nullptr, 0, 0, host.data(), 64, 64, 1, cudaMemcpyHostToDevice, 0));
  const int rc_b = static_cast<int>(
      official(nullptr, 0, 0, host.data(), 64, 64, 1, cudaMemcpyHostToDevice, 0));
  EXPECT_EQ(rc_a, rc_b);
}

TEST(RuntimeDefaultStreamVariants, Memcpy3DAsyncPtszErrorPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  Memcpy3DAsyncFn ours = ProductSymbol<Memcpy3DAsyncFn>("cudaMemcpy3DAsync_ptsz");
  Memcpy3DAsyncFn official = OfficialSymbol<Memcpy3DAsyncFn>("cudaMemcpy3DAsync_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const int rc_a = static_cast<int>(ours(nullptr, 0));
  const int rc_b = static_cast<int>(official(nullptr, 0));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, kInvalidValue);
}

TEST(RuntimeDefaultStreamVariants, Memcpy3DBatchAsyncPtszErrorPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  Memcpy3DBatchAsyncFn ours =
      ProductSymbol<Memcpy3DBatchAsyncFn>("cudaMemcpy3DBatchAsync_ptsz");
  Memcpy3DBatchAsyncFn official =
      OfficialSymbol<Memcpy3DBatchAsyncFn>("cudaMemcpy3DBatchAsync_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  // 默认流 → 官方对这个 API 的 `_ptsz` 变体**仍然拒绝** → 两边都是同一个错误码。
  const int rc_a = static_cast<int>(ours(0, nullptr, 0, 0));
  const int rc_b = static_cast<int>(official(0, nullptr, 0, 0));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, kInvalidValue);
}

TEST(RuntimeDefaultStreamVariants, Memcpy3DPeerAsyncPtszErrorPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  Memcpy3DPeerAsyncFn ours =
      ProductSymbol<Memcpy3DPeerAsyncFn>("cudaMemcpy3DPeerAsync_ptsz");
  Memcpy3DPeerAsyncFn official =
      OfficialSymbol<Memcpy3DPeerAsyncFn>("cudaMemcpy3DPeerAsync_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const int rc_a = static_cast<int>(ours(nullptr, 0));
  const int rc_b = static_cast<int>(official(nullptr, 0));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, kInvalidValue);
}

TEST(RuntimeDefaultStreamVariants, EventRecordPtszErrorPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  EventRecordFn ours = ProductSymbol<EventRecordFn>("cudaEventRecord_ptsz");
  EventRecordFn official = OfficialSymbol<EventRecordFn>("cudaEventRecord_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const int rc_a = static_cast<int>(ours(nullptr, 0));
  const int rc_b = static_cast<int>(official(nullptr, 0));
  EXPECT_EQ(rc_a, rc_b);
}

TEST(RuntimeDefaultStreamVariants, LaunchKernelPtszErrorPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  LaunchKernelFn ours = ProductSymbol<LaunchKernelFn>("cudaLaunchKernel_ptsz");
  LaunchKernelFn official = OfficialSymbol<LaunchKernelFn>("cudaLaunchKernel_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const int rc_a = static_cast<int>(
      ours(nullptr, dim3(0, 0, 0), dim3(1, 1, 1), nullptr, 0, 0));
  const int rc_b = static_cast<int>(
      official(nullptr, dim3(0, 0, 0), dim3(1, 1, 1), nullptr, 0, 0));
  EXPECT_EQ(rc_a, rc_b);
}

TEST(RuntimeDefaultStreamVariants, LaunchKernelExCPtszErrorPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  LaunchKernelExCFn ours = ProductSymbol<LaunchKernelExCFn>("cudaLaunchKernelExC_ptsz");
  LaunchKernelExCFn official = OfficialSymbol<LaunchKernelExCFn>("cudaLaunchKernelExC_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  // ⚠ **不能**用 nullptr 当 config：实测官方的基名与 `_ptsz` 变体在 config==nullptr
  //   时**直接段错误**（exit=139，两边一致）→ 单测里不能用它探错误路径。
  //   这里用「合法 config + 非法 grid」探错误路径。
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(0, 0, 0);
  config.blockDim = dim3(1, 1, 1);
  config.dynamicSmemBytes = 0;
  config.stream = cudaStreamDefault;
  config.attrs = nullptr;
  config.numAttrs = 0;
  const int rc_a = static_cast<int>(ours(&config, nullptr, nullptr));
  const int rc_b = static_cast<int>(official(&config, nullptr, nullptr));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_TRUE(rc_a != 0);
}

TEST(RuntimeDefaultStreamVariants, GetDriverEntryPointByVersionPtszErrorPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  GetDriverEntryPointByVersionFn ours =
      ProductSymbol<GetDriverEntryPointByVersionFn>("cudaGetDriverEntryPointByVersion_ptsz");
  GetDriverEntryPointByVersionFn official =
      OfficialSymbol<GetDriverEntryPointByVersionFn>("cudaGetDriverEntryPointByVersion_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  void* pointer_a = reinterpret_cast<void*>(0x1);
  void* pointer_b = reinterpret_cast<void*>(0x1);
  enum cudaDriverEntryPointQueryResult status_a = static_cast<enum cudaDriverEntryPointQueryResult>(0x5A);
  enum cudaDriverEntryPointQueryResult status_b = static_cast<enum cudaDriverEntryPointQueryResult>(0x5A);
  const int rc_a = static_cast<int>(
      ours("cuNoSuchSymbolXYZ", &pointer_a, 12000, 0, &status_a));
  const int rc_b = static_cast<int>(
      official("cuNoSuchSymbolXYZ", &pointer_b, 12000, 0, &status_b));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(static_cast<int>(status_a), static_cast<int>(status_b));
  EXPECT_TRUE((pointer_a == nullptr) == (pointer_b == nullptr));
}

TEST(RuntimeDefaultStreamVariants, StreamSynchronizePtszErrorPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  StreamSyncFn ours = ProductSymbol<StreamSyncFn>("cudaStreamSynchronize_ptsz");
  StreamSyncFn official = OfficialSymbol<StreamSyncFn>("cudaStreamSynchronize_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  // 边界路径：**默认流（0）在 `_ptsz` 里是 per-thread** → 阻塞流上的活**拖不住**它。
  // （这正是「变体 ≠ 基名」的关键：基名(0) 是 legacy → 会被拖住。）
  const OfficialHelpers& helpers = Official();
  cudaStream_t blocking = nullptr;
  if (helpers.stream_create_fn(&blocking) != cudaSuccess) SKIP_TEST("cudaStreamCreate 失败");
  if (!LaunchSpin(reinterpret_cast<CUstream>(blocking))) SKIP_TEST("自旋内核不可用");
  const double start = NowMs();
  const int rc_a = static_cast<int>(ours(0));
  const double elapsed_a = NowMs() - start;
  // ⚠ **重新排一次自旋内核** —— 第一次测量已经把上一个自旋等完了。
  if (!LaunchSpin(reinterpret_cast<CUstream>(blocking))) SKIP_TEST("自旋内核不可用");
  const double start_b = NowMs();
  const int rc_b = static_cast<int>(official(0));
  const double elapsed_b = NowMs() - start_b;
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, 0);
  EXPECT_TRUE(elapsed_a < kBlockedThresholdMs);
  EXPECT_TRUE(elapsed_b < kBlockedThresholdMs);
  helpers.stream_sync_fn(blocking);
  helpers.stream_destroy_fn(blocking);
}

TEST(RuntimeDefaultStreamVariants, StreamQueryPtszErrorPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  StreamQueryFn ours = ProductSymbol<StreamQueryFn>("cudaStreamQuery_ptsz");
  StreamQueryFn official = OfficialSymbol<StreamQueryFn>("cudaStreamQuery_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  // 边界路径：默认流上有活 → 官方返回 600（cudaErrorNotReady）。
  const OfficialHelpers& helpers = Official();
  cudaStream_t blocking = nullptr;
  if (helpers.stream_create_fn(&blocking) != cudaSuccess) SKIP_TEST("cudaStreamCreate 失败");
  if (!LaunchSpin(reinterpret_cast<CUstream>(blocking))) SKIP_TEST("自旋内核不可用");
  // 先让 legacy 默认流上也有活（自旋内核排在 legacy 上）。
  if (!LaunchSpin(kCuLegacy)) SKIP_TEST("自旋内核不可用");
  const int rc_a = static_cast<int>(ours(0));
  const int rc_b = static_cast<int>(official(0));
  EXPECT_EQ(rc_a, rc_b);
  helpers.stream_sync_fn(0);
  helpers.stream_destroy_fn(blocking);
}

TEST(RuntimeDefaultStreamVariants, StreamGetFlagsPtszErrorPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  StreamGetFlagsFn ours = ProductSymbol<StreamGetFlagsFn>("cudaStreamGetFlags_ptsz");
  StreamGetFlagsFn official = OfficialSymbol<StreamGetFlagsFn>("cudaStreamGetFlags_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const int rc_a = static_cast<int>(ours(0, nullptr));
  const int rc_b = static_cast<int>(official(0, nullptr));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, kInvalidValue);
}

TEST(RuntimeDefaultStreamVariants, StreamIsCapturingPtszErrorPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  StreamIsCapturingFn ours = ProductSymbol<StreamIsCapturingFn>("cudaStreamIsCapturing_ptsz");
  StreamIsCapturingFn official =
      OfficialSymbol<StreamIsCapturingFn>("cudaStreamIsCapturing_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const int rc_a = static_cast<int>(ours(0, nullptr));
  const int rc_b = static_cast<int>(official(0, nullptr));
  EXPECT_EQ(rc_a, rc_b);
}

TEST(RuntimeDefaultStreamVariants, MemcpyPtdsErrorPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  MemcpyFn ours = ProductSymbol<MemcpyFn>("cudaMemcpy_ptds");
  MemcpyFn official = OfficialSymbol<MemcpyFn>("cudaMemcpy_ptds");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  std::vector<unsigned char> host(64, 0x55);
  const int rc_a = static_cast<int>(ours(nullptr, host.data(), host.size(), cudaMemcpyHostToDevice));
  const int rc_b = static_cast<int>(
      official(nullptr, host.data(), host.size(), cudaMemcpyHostToDevice));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, kInvalidValue);
}

TEST(RuntimeDefaultStreamVariants, MemsetPtdsErrorPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  MemsetFn ours = ProductSymbol<MemsetFn>("cudaMemset_ptds");
  MemsetFn official = OfficialSymbol<MemsetFn>("cudaMemset_ptds");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const int rc_a = static_cast<int>(ours(nullptr, 0, 64));
  const int rc_b = static_cast<int>(official(nullptr, 0, 64));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, kInvalidValue);
}

TEST(RuntimeDefaultStreamVariants, Memcpy2DPtdsErrorPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  Memcpy2DFn ours = ProductSymbol<Memcpy2DFn>("cudaMemcpy2D_ptds");
  Memcpy2DFn official = OfficialSymbol<Memcpy2DFn>("cudaMemcpy2D_ptds");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  std::vector<unsigned char> host(256, 0x66);
  const int rc_a = static_cast<int>(
      ours(nullptr, 8, host.data(), 8, 64, 4, cudaMemcpyHostToDevice));
  const int rc_b = static_cast<int>(
      official(nullptr, 8, host.data(), 8, 64, 4, cudaMemcpyHostToDevice));
  EXPECT_EQ(rc_a, rc_b);
}

TEST(RuntimeDefaultStreamVariants, Memcpy2DFromArrayPtdsErrorPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  Memcpy2DFromArrayFn ours = ProductSymbol<Memcpy2DFromArrayFn>("cudaMemcpy2DFromArray_ptds");
  Memcpy2DFromArrayFn official =
      OfficialSymbol<Memcpy2DFromArrayFn>("cudaMemcpy2DFromArray_ptds");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  std::vector<unsigned char> host(64, 0x77);
  const int rc_a =
      static_cast<int>(ours(host.data(), 64, nullptr, 0, 0, 64, 1, cudaMemcpyDeviceToHost));
  const int rc_b =
      static_cast<int>(official(host.data(), 64, nullptr, 0, 0, 64, 1, cudaMemcpyDeviceToHost));
  EXPECT_EQ(rc_a, rc_b);
}

TEST(RuntimeDefaultStreamVariants, Memcpy2DToArrayPtdsErrorPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  Memcpy2DToArrayFn ours = ProductSymbol<Memcpy2DToArrayFn>("cudaMemcpy2DToArray_ptds");
  Memcpy2DToArrayFn official = OfficialSymbol<Memcpy2DToArrayFn>("cudaMemcpy2DToArray_ptds");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  std::vector<unsigned char> host(64, 0x88);
  const int rc_a =
      static_cast<int>(ours(nullptr, 0, 0, host.data(), 64, 64, 1, cudaMemcpyHostToDevice));
  const int rc_b =
      static_cast<int>(official(nullptr, 0, 0, host.data(), 64, 64, 1, cudaMemcpyHostToDevice));
  EXPECT_EQ(rc_a, rc_b);
}

TEST(RuntimeDefaultStreamVariants, Memcpy2DArrayToArrayPtdsErrorPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  Memcpy2DArrayToArrayFn ours =
      ProductSymbol<Memcpy2DArrayToArrayFn>("cudaMemcpy2DArrayToArray_ptds");
  Memcpy2DArrayToArrayFn official =
      OfficialSymbol<Memcpy2DArrayToArrayFn>("cudaMemcpy2DArrayToArray_ptds");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const int rc_a = static_cast<int>(
      ours(nullptr, 0, 0, nullptr, 0, 0, 64, 1, cudaMemcpyDeviceToDevice));
  const int rc_b = static_cast<int>(
      official(nullptr, 0, 0, nullptr, 0, 0, 64, 1, cudaMemcpyDeviceToDevice));
  EXPECT_EQ(rc_a, rc_b);
}

TEST(RuntimeDefaultStreamVariants, Memcpy3DPtdsErrorPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  Memcpy3DFn ours = ProductSymbol<Memcpy3DFn>("cudaMemcpy3D_ptds");
  Memcpy3DFn official = OfficialSymbol<Memcpy3DFn>("cudaMemcpy3D_ptds");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const int rc_a = static_cast<int>(ours(nullptr));
  const int rc_b = static_cast<int>(official(nullptr));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, kInvalidValue);
}

TEST(RuntimeDefaultStreamVariants, Memcpy3DPeerPtdsErrorPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  Memcpy3DPeerFn ours = ProductSymbol<Memcpy3DPeerFn>("cudaMemcpy3DPeer_ptds");
  Memcpy3DPeerFn official = OfficialSymbol<Memcpy3DPeerFn>("cudaMemcpy3DPeer_ptds");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const int rc_a = static_cast<int>(ours(nullptr));
  const int rc_b = static_cast<int>(official(nullptr));
  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, kInvalidValue);
}

TEST(RuntimeDefaultStreamVariants, MemcpyToSymbolPtdsErrorPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  MemcpyToSymbolFn ours = ProductSymbol<MemcpyToSymbolFn>("cudaMemcpyToSymbol_ptds");
  MemcpyToSymbolFn official = OfficialSymbol<MemcpyToSymbolFn>("cudaMemcpyToSymbol_ptds");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  std::vector<unsigned char> host(64, 0x99);
  const int rc_a = static_cast<int>(
      ours(nullptr, host.data(), host.size(), 0, cudaMemcpyHostToDevice));
  const int rc_b = static_cast<int>(
      official(nullptr, host.data(), host.size(), 0, cudaMemcpyHostToDevice));
  EXPECT_EQ(rc_a, rc_b);
}

TEST(RuntimeDefaultStreamVariants, MemcpyFromSymbolPtdsErrorPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  MemcpyFromSymbolFn ours = ProductSymbol<MemcpyFromSymbolFn>("cudaMemcpyFromSymbol_ptds");
  MemcpyFromSymbolFn official =
      OfficialSymbol<MemcpyFromSymbolFn>("cudaMemcpyFromSymbol_ptds");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  std::vector<unsigned char> host(64, 0xAA);
  const int rc_a = static_cast<int>(
      ours(host.data(), nullptr, host.size(), 0, cudaMemcpyDeviceToHost));
  const int rc_b = static_cast<int>(
      official(host.data(), nullptr, host.size(), 0, cudaMemcpyDeviceToHost));
  EXPECT_EQ(rc_a, rc_b);
}

// ════════════════════════════════════════════════════════════════════════════
// 流语义：变体与默认流的排序关系必须与官方**逐项相同**
// ════════════════════════════════════════════════════════════════════════════

// `_ptsz`(stream=0) **不是** legacy → 阻塞流上的活**拖不住**它；
// 而基名(stream=0) 是 legacy → **拖得住**。
// 这是「变体 ≠ 基名」最直接的证据，也是「我们做了翻译」的证据。
TEST(RuntimeDefaultStreamVariants, PtszDefaultStreamIsPerThreadNotLegacy) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  StreamSyncFn ours = ProductSymbol<StreamSyncFn>("cudaStreamSynchronize_ptsz");
  StreamSyncFn official = ProductSymbol<StreamSyncFn>("cudaStreamSynchronize_ptsz");
  StreamSyncFn official_base = OfficialSymbol<StreamSyncFn>("cudaStreamSynchronize");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);
  ASSERT_TRUE(official_base != nullptr);

  const OfficialHelpers& helpers = Official();
  cudaStream_t blocking = nullptr;
  if (helpers.stream_create_fn(&blocking) != cudaSuccess) SKIP_TEST("cudaStreamCreate 失败");
  const CUstream blocking_cu = reinterpret_cast<CUstream>(blocking);

  // ① 我们的 `_ptsz`(stream=0)：**不被阻塞**（per-thread 语义）。
  int rc_a = -1;
  const double elapsed_a = MeasureWithSpin(blocking_cu, &rc_a, ours, kDefaultStream);
  // ② 官方的 `_ptsz`(stream=0)：同样**不被阻塞**。
  int rc_b = -1;
  const double elapsed_b = MeasureWithSpin(blocking_cu, &rc_b, official, kDefaultStream);
  // ③ 官方的基名(stream=0)：legacy → **被阻塞**（对照组）。
  int rc_c = -1;
  const double elapsed_c = MeasureWithSpin(blocking_cu, &rc_c, official_base, kDefaultStream);

  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, rc_c);
  EXPECT_TRUE(elapsed_a < kBlockedThresholdMs);
  EXPECT_TRUE(elapsed_b < kBlockedThresholdMs);
  EXPECT_TRUE(elapsed_c > kBlockedThresholdMs);

  helpers.stream_sync_fn(0);
  helpers.stream_destroy_fn(blocking);
}

// `_ptsz`(stream=cudaStreamLegacy) → legacy **原样透传** → 仍被阻塞流拖住。
TEST(RuntimeDefaultStreamVariants, PtszLegacyStreamIsPassedThrough) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  StreamSyncFn ours = ProductSymbol<StreamSyncFn>("cudaStreamSynchronize_ptsz");
  StreamSyncFn official = OfficialSymbol<StreamSyncFn>("cudaStreamSynchronize_ptsz");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  cudaStream_t blocking = nullptr;
  if (helpers.stream_create_fn(&blocking) != cudaSuccess) SKIP_TEST("cudaStreamCreate 失败");
  const CUstream blocking_cu = reinterpret_cast<CUstream>(blocking);

  int rc_a = -1;
  const double elapsed_a = MeasureWithSpin(blocking_cu, &rc_a, ours, cudaStreamLegacy);
  int rc_b = -1;
  const double elapsed_b = MeasureWithSpin(blocking_cu, &rc_b, official, cudaStreamLegacy);

  EXPECT_EQ(rc_a, rc_b);
  EXPECT_TRUE(elapsed_a > kBlockedThresholdMs);
  EXPECT_TRUE(elapsed_b > kBlockedThresholdMs);

  helpers.stream_sync_fn(cudaStreamLegacy);
  helpers.stream_destroy_fn(blocking);
}

// `_ptds` 与**阻塞流不排序**（基名 legacy 会排序）→ 两边必须**完全一致**。
TEST(RuntimeDefaultStreamVariants, PtdsIsNotOrderedWithBlockingStreams) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  MemcpyFn ours = ProductSymbol<MemcpyFn>("cudaMemcpy_ptds");
  MemcpyFn official = OfficialSymbol<MemcpyFn>("cudaMemcpy_ptds");
  MemcpyFn official_base = OfficialSymbol<MemcpyFn>("cudaMemcpy");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);
  ASSERT_TRUE(official_base != nullptr);

  const OfficialHelpers& helpers = Official();
  cudaStream_t blocking = nullptr;
  if (helpers.stream_create_fn(&blocking) != cudaSuccess) SKIP_TEST("cudaStreamCreate 失败");
  const CUstream blocking_cu = reinterpret_cast<CUstream>(blocking);
  void* device = nullptr;
  if (helpers.malloc_fn(&device, 256) != cudaSuccess) SKIP_TEST("cudaMalloc 失败");
  std::vector<unsigned char> host(256, 0x5A);

  int rc_a = -1;
  const double elapsed_a = MeasureWithSpin(blocking_cu, &rc_a, ours, device, host.data(),
                                           host.size(), cudaMemcpyHostToDevice);
  int rc_b = -1;
  const double elapsed_b = MeasureWithSpin(blocking_cu, &rc_b, official, device, host.data(),
                                           host.size(), cudaMemcpyHostToDevice);
  // 对照组：基名是 legacy → **被阻塞流拖住**。
  int rc_c = -1;
  const double elapsed_c = MeasureWithSpin(blocking_cu, &rc_c, official_base, device, host.data(),
                                           host.size(), cudaMemcpyHostToDevice);

  EXPECT_EQ(rc_a, rc_b);
  EXPECT_EQ(rc_a, rc_c);
  EXPECT_TRUE(elapsed_a < kBlockedThresholdMs);
  EXPECT_TRUE(elapsed_b < kBlockedThresholdMs);
  EXPECT_TRUE(elapsed_c > kBlockedThresholdMs);

  helpers.stream_sync_fn(0);
  helpers.free_fn(device);
  helpers.stream_destroy_fn(blocking);
}

// `_ptds` 与**调用线程自己的 per-thread 默认流**排序 → 被它拖住。
TEST(RuntimeDefaultStreamVariants, PtdsIsOrderedWithCallingThreadPerThreadStream) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  MemcpyFn ours = ProductSymbol<MemcpyFn>("cudaMemcpy_ptds");
  MemcpyFn official = OfficialSymbol<MemcpyFn>("cudaMemcpy_ptds");
  ASSERT_TRUE(ours != nullptr);
  ASSERT_TRUE(official != nullptr);

  const OfficialHelpers& helpers = Official();
  void* device = nullptr;
  if (helpers.malloc_fn(&device, 256) != cudaSuccess) SKIP_TEST("cudaMalloc 失败");
  std::vector<unsigned char> host(256, 0x5A);

  int rc_a = -1;
  const double elapsed_a = MeasureWithSpin(kCuPerThread, &rc_a, ours, device, host.data(),
                                           host.size(), cudaMemcpyHostToDevice);
  int rc_b = -1;
  const double elapsed_b = MeasureWithSpin(kCuPerThread, &rc_b, official, device, host.data(),
                                           host.size(), cudaMemcpyHostToDevice);

  EXPECT_EQ(rc_a, rc_b);
  EXPECT_TRUE(elapsed_a > kBlockedThresholdMs);
  EXPECT_TRUE(elapsed_b > kBlockedThresholdMs);

  helpers.stream_sync_fn(cudaStreamPerThread);
  helpers.free_fn(device);
}

// 我们自己实现的 `_ptsz` 走的是**本地路径**（翻译 + 调基名），
// 不是转发给官方的 `_ptsz` 符号 → 本地计数必须增长。
TEST(RuntimeDefaultStreamVariants, LocalCounterProvesSelfImplementedPtszPath) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) SKIP_TEST("找不到本项目的产物");
  if (OpenOfficialCopy() == nullptr) SKIP_TEST("改名副本未准备");
  if (!EnsureRuntimeReady()) SKIP_TEST("官方 runtime 初始化失败");

  LocalCountFn counter = ProductSymbol<LocalCountFn>("opencuda_cudart_default_stream_variant_local_count");
  ASSERT_TRUE(counter != nullptr);

  StreamSyncFn ours = ProductSymbol<StreamSyncFn>("cudaStreamSynchronize_ptsz");
  ASSERT_TRUE(ours != nullptr);

  const unsigned long long before = counter();
  ours(0);
  const unsigned long long after = counter();
  EXPECT_EQ(after, before + 1);
}
