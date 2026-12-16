// OpenCuda · 自写内核 · im2col 的**主机侧启动器**（CUDA 驱动 API）
//
// 任务：T-m3-cudnn-conv-own · SA-0029
//
// ── 三条硬约束（与 gemm_launcher.cc 同源，PM 实测过的坑）────────────────────
//
// 1. **走驱动 API，不走运行时 API**：
//    产物**不链接** libcudart —— 官方 libcudnn.so.9 的 NEEDED 里没有任何
//    CUDA 库（它运行时 dlopen 驱动）。若我们走运行时 API，进程里会多出一套
//    cudart 实例，且我们的流与框架的流不是同一套 → 行为不可预期。
//    → 驱动 API 必须**运行时 dlopen("libcuda.so.1")**，构建期不链接。
//
// 2. **用「当前上下文」**（cuCtxGetCurrent）：
//    框架（PyTorch）与差分探针都已经把 primary context 设成当前了。
//    没有当前上下文 → 返回 kIm2ColNoContext，由上层转发放行。
//    ⚠️ **不要用 cuCtxCreate**：CUDA 13 里它是废弃的 v1（两参数版）。
//
// 3. **模块按上下文缓存**：
//    cuModuleLoadData 加载的模块**与上下文绑定** → 同一个上下文只加载一次，
//    用互斥量保护（多线程下两个线程同时加载会得到两个模块 → 泄漏）。
//
// ── 错误语义 ───────────────────────────────────────────────────────────────
//
// **任何驱动错误都原样返回给上层**（AGENTS.md §5.3「不要伪造成功」）。
// 上层（cudnn_conv_exec.cc）遇到任何非 0 都**回退转发官方**。

#include "kernels/im2col_launcher.h"

#include <cuda.h>   // 只取**类型与枚举**；下面一个驱动函数都不直接调用

#include <dlfcn.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "im2col_kernel_ptx.h"   // 由 tools/kernels/ptx_to_header.py 自动生成

namespace opencuda {
namespace kernels {
namespace {

// ── 驱动函数的函数指针类型（自己写，不依赖 cuda.h 的宏）────────────────────
//
// ⚠️ cuda.h 里 cuLaunchKernel 等可能被 __CUDA_API_PTSZ 改名
//    （per-thread default stream 编译开关）。我们自己写类型 + 用字符串 dlsym，
//    就完全不受那个宏影响。
using CtxGetCurrentFn = CUresult (*)(CUcontext* ctx);
using ModuleLoadDataFn = CUresult (*)(CUmodule* module, const void* image);
using ModuleGetFunctionFn = CUresult (*)(CUfunction* function, CUmodule module,
                                          const char* name);
using ModuleUnloadFn = CUresult (*)(CUmodule module);
using LaunchKernelFn = CUresult (*)(CUfunction function, unsigned int grid_x,
                                    unsigned int grid_y, unsigned int grid_z,
                                    unsigned int block_x, unsigned int block_y,
                                    unsigned int block_z,
                                    unsigned int shared_mem_bytes, CUstream stream,
                                    void** kernel_params, void** extra);
using MemAllocFn = CUresult (*)(CUdeviceptr* ptr, size_t bytes);
using MemFreeFn = CUresult (*)(CUdeviceptr ptr);
using StreamSynchronizeFn = CUresult (*)(CUstream stream);

// 驱动 API 的全部入口（全部 dlsym，构建期不链接）。
struct DriverApi {
  CtxGetCurrentFn ctx_get_current = nullptr;
  ModuleLoadDataFn module_load_data = nullptr;
  ModuleGetFunctionFn module_get_function = nullptr;
  ModuleUnloadFn module_unload = nullptr;
  LaunchKernelFn launch_kernel = nullptr;
  MemAllocFn mem_alloc = nullptr;
  MemFreeFn mem_free = nullptr;
  StreamSynchronizeFn stream_synchronize = nullptr;
  bool ok = false;
};

// dlopen libcuda.so.1（进程内只做一次）。
void* DriverHandle() {
  static void* handle = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  }
  return handle;
}

// 取驱动 API（进程内只解析一次）。
const DriverApi& GetDriverApi() {
  static DriverApi api;
  static std::once_flag once;
  std::call_once(once, []() {
    void* handle = DriverHandle();
    if (handle == nullptr) {
      return;
    }
    api.ctx_get_current = reinterpret_cast<CtxGetCurrentFn>(
        dlsym(handle, "cuCtxGetCurrent"));
    api.module_load_data = reinterpret_cast<ModuleLoadDataFn>(
        dlsym(handle, "cuModuleLoadData"));
    api.module_get_function = reinterpret_cast<ModuleGetFunctionFn>(
        dlsym(handle, "cuModuleGetFunction"));
    api.module_unload = reinterpret_cast<ModuleUnloadFn>(
        dlsym(handle, "cuModuleUnload"));
    api.launch_kernel = reinterpret_cast<LaunchKernelFn>(
        dlsym(handle, "cuLaunchKernel"));
    // ⚠️ cuMemAlloc / cuMemFree 在 CUDA 12+ 是宏（→ _v2）。
    //    我们按字符串 dlsym，所以两个名字都试：先 _v2，再退回 v1 名。
    api.mem_alloc = reinterpret_cast<MemAllocFn>(dlsym(handle, "cuMemAlloc_v2"));
    if (api.mem_alloc == nullptr) {
      api.mem_alloc = reinterpret_cast<MemAllocFn>(dlsym(handle, "cuMemAlloc"));
    }
    api.mem_free = reinterpret_cast<MemFreeFn>(dlsym(handle, "cuMemFree_v2"));
    if (api.mem_free == nullptr) {
      api.mem_free = reinterpret_cast<MemFreeFn>(dlsym(handle, "cuMemFree"));
    }
    api.stream_synchronize = reinterpret_cast<StreamSynchronizeFn>(
        dlsym(handle, "cuStreamSynchronize"));
    api.ok = api.ctx_get_current != nullptr &&
             api.module_load_data != nullptr &&
             api.module_get_function != nullptr && api.module_unload != nullptr &&
             api.launch_kernel != nullptr && api.mem_alloc != nullptr &&
             api.mem_free != nullptr && api.stream_synchronize != nullptr;
  });
  return api;
}

// ── 按上下文缓存的模块 ─────────────────────────────────────────────────────
//
// 模块与上下文绑定 → 换上下文必须重新加载。
// SA-0138：同一个 PTX 模块里现在有**两个**内核入口（im2col_kernel = 既有
// fp32-2D；im2col_nd_kernel = 新准入面的 N 维版）→ 一起解析、一起缓存。
struct ModuleEntry {
  CUmodule module = nullptr;
  CUfunction function = nullptr;
  CUfunction nd_function = nullptr;
};

std::mutex& ModuleMutex() {
  static std::mutex mutex;
  return mutex;
}

std::unordered_map<CUcontext, ModuleEntry>& ModuleCache() {
  static std::unordered_map<CUcontext, ModuleEntry>* cache =
      new std::unordered_map<CUcontext, ModuleEntry>();
  return *cache;
}

// im2col 内核实际启动过多少次（观测钩子，见 im2col_launcher.h）。
std::atomic<uint64_t>& LaunchCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

// SA-0138：N 维内核的启动计数（与上面**分开** —— 两者服务不同准入面）。
std::atomic<uint64_t>& NdLaunchCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

// cuLaunchKernel 的 kernelParams 是「**指向各个参数值的指针**数组」。
//
// 参数变量的类型必须与内核形参**逐字一致**（驱动按形参类型读那几个字节），
// 但数组元素类型是 void* → 指向 const 变量的指针不能隐式转成 void*。
// 这个小工具只做「去掉 const」的地址转换，**不改变被指对象的类型与内容**。
template <typename T>
inline void* ParamPtr(T* value) {
  return const_cast<void*>(static_cast<const void*>(value));
}

// 取（并在必要时加载）当前上下文里的内核函数（两个入口一起解析 ——
// 同一模块加载一次；任一取不到都卸载并原样返回错误，绝不吞掉）。
CUresult ResolveKernelFunctions(const DriverApi& api, CUcontext context,
                                 CUfunction* out_function,
                                 CUfunction* out_nd_function) {
  std::lock_guard<std::mutex> guard(ModuleMutex());
  auto& cache = ModuleCache();
  const auto it = cache.find(context);
  if (it != cache.end()) {
    *out_function = it->second.function;
    *out_nd_function = it->second.nd_function;
    return CUDA_SUCCESS;
  }

  ModuleEntry entry;
  CUresult rc = api.module_load_data(&entry.module, kim2col_kernel_ptx);
  if (rc != CUDA_SUCCESS) {
    return rc;
  }
  rc = api.module_get_function(&entry.function, entry.module, "im2col_kernel");
  if (rc != CUDA_SUCCESS) {
    api.module_unload(entry.module);
    return rc;
  }
  // SA-0138：同模块的第二个入口（N 维内核）。
  rc = api.module_get_function(&entry.nd_function, entry.module, "im2col_nd_kernel");
  if (rc != CUDA_SUCCESS) {
    api.module_unload(entry.module);
    return rc;
  }
  cache.emplace(context, entry);
  *out_function = entry.function;
  *out_nd_function = entry.nd_function;
  return CUDA_SUCCESS;
}

// ── 设备缓冲区缓存（按上下文 + 借用计数）──────────────────────────────────
//
// 见 im2col_launcher.h 里那段说明：为什么要引用计数、为什么要「只增不减」。
struct BufferBlock {
  CUdeviceptr ptr = 0;
  size_t capacity = 0;
  int refs = 0;
  bool retired = false;   // 已被更大的块替换；refs 归零后才真正释放
};

// 每个上下文的「当前块」。
struct BufferState {
  CUdeviceptr current = 0;
  size_t capacity = 0;
};

std::mutex& BufferMutex() {
  static std::mutex mutex;
  return mutex;
}

std::unordered_map<CUcontext, BufferState>& BufferCache() {
  static std::unordered_map<CUcontext, BufferState>* cache =
      new std::unordered_map<CUcontext, BufferState>();
  return *cache;
}

// 全部块（按地址索引）—— Release 时要按地址找回它并递减引用计数。
std::unordered_map<void*, BufferBlock>& BufferBlocks() {
  static std::unordered_map<void*, BufferBlock>* blocks =
      new std::unordered_map<void*, BufferBlock>();
  return *blocks;
}

// CUdeviceptr ↔ void*（CUdeviceptr 是无符号整数，不是指针类型）。
inline void* ToHostPointer(CUdeviceptr ptr) {
  return reinterpret_cast<void*>(static_cast<uintptr_t>(ptr));
}

inline CUdeviceptr ToDevicePointer(void* ptr) {
  return static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(ptr));
}

}  // namespace

int AcquireIm2ColBuffer(size_t bytes, void** out_ptr) {
  if (out_ptr == nullptr || bytes == 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    return CUDA_ERROR_NOT_INITIALIZED;
  }
  CUcontext context = nullptr;
  CUresult rc = api.ctx_get_current(&context);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  if (context == nullptr) {
    return kIm2ColNoContext;
  }

  // ── 快路径：当前块容量足够 ───────────────────────────────────────────────
  {
    std::lock_guard<std::mutex> lock(BufferMutex());
    auto& cache = BufferCache();
    const auto it = cache.find(context);
    if (it != cache.end() && it->second.current != 0 && it->second.capacity >= bytes) {
      auto& blocks = BufferBlocks();
      const auto bit = blocks.find(ToHostPointer(it->second.current));
      if (bit != blocks.end()) {
        ++bit->second.refs;
        *out_ptr = ToHostPointer(it->second.current);
        return 0;
      }
    }
  }

  // ── 慢路径：需要更大的块 ─────────────────────────────────────────────────
  //
  // ⚠️ **驱动调用一律在锁外**（AGENTS.md：不许持锁调官方/驱动函数）。
  CUdeviceptr fresh = 0;
  rc = api.mem_alloc(&fresh, bytes);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  std::vector<CUdeviceptr> to_free;
  {
    std::lock_guard<std::mutex> lock(BufferMutex());
    auto& cache = BufferCache();
    auto& blocks = BufferBlocks();
    BufferState& state = cache[context];

    if (state.current != 0 && state.capacity >= bytes) {
      // 另一个线程已经换了一块更大的 → 用它，释放我们刚分配的。
      auto bit = blocks.find(ToHostPointer(state.current));
      if (bit != blocks.end()) {
        ++bit->second.refs;
        *out_ptr = ToHostPointer(state.current);
        to_free.push_back(fresh);
      } else {
        // 理论上不可达（当前块必然在 blocks 里）；保守起见用自己这块。
        blocks.emplace(ToHostPointer(fresh), BufferBlock{fresh, bytes, 1, false});
        state.current = fresh;
        state.capacity = bytes;
        *out_ptr = ToHostPointer(fresh);
      }
    } else {
      // 旧块退休（引用计数归零后才真正释放），新块上位。
      if (state.current != 0) {
        auto bit = blocks.find(ToHostPointer(state.current));
        if (bit != blocks.end()) {
          bit->second.retired = true;
          if (bit->second.refs == 0) {
            to_free.push_back(bit->second.ptr);
            blocks.erase(bit);
          }
        }
      }
      state.current = fresh;
      state.capacity = bytes;
      blocks.emplace(ToHostPointer(fresh), BufferBlock{fresh, bytes, 1, false});
      *out_ptr = ToHostPointer(fresh);
    }
  }

  // 释放在锁外做（cuMemFree 会隐式同步设备，锁内做会拖慢所有等待者）。
  for (CUdeviceptr ptr : to_free) {
    api.mem_free(ptr);
  }
  return 0;
}

void ReleaseIm2ColBuffer(void* ptr) {
  if (ptr == nullptr) {
    return;
  }
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    return;
  }
  CUdeviceptr to_free = 0;
  {
    std::lock_guard<std::mutex> lock(BufferMutex());
    auto& blocks = BufferBlocks();
    const auto it = blocks.find(ptr);
    if (it == blocks.end()) {
      return;
    }
    if (it->second.refs > 0) {
      --it->second.refs;
    }
    if (it->second.retired && it->second.refs == 0) {
      to_free = it->second.ptr;
      blocks.erase(it);
    }
  }
  if (to_free != 0) {
    api.mem_free(to_free);
  }
}

int SynchronizeStream(void* stream) {
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    return CUDA_ERROR_NOT_INITIALIZED;
  }
  CUresult rc = api.stream_synchronize(reinterpret_cast<CUstream>(stream));
  return static_cast<int>(rc);
}

int LaunchIm2Col(const Im2ColProblem& problem, void* stream) {
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    // 驱动不可用（没装 / 加载失败）→ 报「未初始化」，**不伪造成功**。
    return CUDA_ERROR_NOT_INITIALIZED;
  }

  CUcontext context = nullptr;
  CUresult rc = api.ctx_get_current(&context);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  if (context == nullptr) {
    // 没有当前上下文 → 上层转发放行。
    return kIm2ColNoContext;
  }

  CUfunction function = nullptr;
  CUfunction nd_function = nullptr;
  rc = ResolveKernelFunctions(api, context, &function, &nd_function);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  // ── 组装内核参数 ─────────────────────────────────────────────────────────
  //
  // cuLaunchKernel 的 kernelParams 是「**指向各个参数值的指针**数组」，
  // 顺序必须与内核的形参顺序逐字一致。
  if (problem.x == nullptr || problem.col == nullptr) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.c_count <= 0 || problem.h_size <= 0 || problem.w_size <= 0 ||
      problem.r_size <= 0 || problem.s_size <= 0 || problem.p_size <= 0 ||
      problem.q_size <= 0 || problem.stride_h <= 0 || problem.stride_w <= 0 ||
      problem.dilation_h <= 0 || problem.dilation_w <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }

  const float* x_ptr = problem.x;
  float* col_ptr = problem.col;
  int c_count = problem.c_count;
  int h_size = problem.h_size;
  int w_size = problem.w_size;
  int r_size = problem.r_size;
  int s_size = problem.s_size;
  int p_size = problem.p_size;
  int q_size = problem.q_size;
  int stride_h = problem.stride_h;
  int stride_w = problem.stride_w;
  int pad_h = problem.pad_h;
  int pad_w = problem.pad_w;
  int dilation_h = problem.dilation_h;
  int dilation_w = problem.dilation_w;
  int batch_index = problem.batch_index;
  const long long total = static_cast<long long>(problem.c_count) * problem.r_size *
                           problem.s_size * problem.p_size * problem.q_size;

  void* kernel_params[] = {
      ParamPtr(&x_ptr),     ParamPtr(&col_ptr),   ParamPtr(&c_count),
      ParamPtr(&h_size),    ParamPtr(&w_size),    ParamPtr(&r_size),
      ParamPtr(&s_size),    ParamPtr(&p_size),    ParamPtr(&q_size),
      ParamPtr(&stride_h),  ParamPtr(&stride_w),  ParamPtr(&pad_h),
      ParamPtr(&pad_w),     ParamPtr(&dilation_h), ParamPtr(&dilation_w),
      ParamPtr(&batch_index), ParamPtr(&total)};

  constexpr unsigned int kBlockX = 256;
  const unsigned int grid_x =
      static_cast<unsigned int>((total + kBlockX - 1) / kBlockX);

  rc = api.launch_kernel(function, grid_x, 1, 1, kBlockX, 1, 1, 0,
                         reinterpret_cast<CUstream>(stream), kernel_params,
                         nullptr);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  LaunchCounter().fetch_add(1, std::memory_order_relaxed);
  return 0;
}

uint64_t Im2ColLaunchCount() {
  return LaunchCounter().load(std::memory_order_relaxed);
}

// ── SA-0138 · N 维 im2col 启动器（2D/3D × fp32/fp16/bf16）───────────────────
//
// 机制与 LaunchIm2Col 完全同款（同一模块、同一缓冲区缓存、同一错误语义）；
// 差异只有：内核入口 = im2col_nd_kernel、参数表多 spatial_dims/element_size/
// 深度维、total 按 N 维公式算。校验失败 → CUDA_ERROR_INVALID_VALUE（与
// LaunchIm2Col 同款：参数非法是调用方 bug，原样报出不吞掉）。
int LaunchIm2ColNd(const Im2ColNdProblem& problem, void* stream) {
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    return CUDA_ERROR_NOT_INITIALIZED;
  }

  // ── 参数校验（不猜：非法组合一律响亮拒绝）────────────────────────────────
  if (problem.x == nullptr || problem.col == nullptr) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.spatial_dims != 2 && problem.spatial_dims != 3) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.element_size != 2 && problem.element_size != 4) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.c_count <= 0 || problem.h_size <= 0 || problem.w_size <= 0 ||
      problem.r_size <= 0 || problem.s_size <= 0 || problem.p_size <= 0 ||
      problem.q_size <= 0 || problem.stride_h <= 0 || problem.stride_w <= 0 ||
      problem.dilation_h <= 0 || problem.dilation_w <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.spatial_dims == 3 &&
      (problem.d_size <= 0 || problem.t_size <= 0 || problem.pd_size <= 0 ||
       problem.stride_d <= 0 || problem.dilation_d <= 0)) {
    return CUDA_ERROR_INVALID_VALUE;
  }

  CUcontext context = nullptr;
  CUresult rc = api.ctx_get_current(&context);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  if (context == nullptr) {
    return kIm2ColNoContext;
  }

  CUfunction function = nullptr;
  CUfunction nd_function = nullptr;
  rc = ResolveKernelFunctions(api, context, &function, &nd_function);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  // ── total = J * PQ（与内核的分解公式逐字一致；64 位防溢出）───────────────
  const long long j_per_c = problem.spatial_dims == 3
                                ? static_cast<long long>(problem.t_size) * problem.r_size *
                                      problem.s_size
                                : static_cast<long long>(problem.r_size) * problem.s_size;
  const long long pq_per = problem.spatial_dims == 3
                               ? static_cast<long long>(problem.pd_size) * problem.p_size *
                                     problem.q_size
                               : static_cast<long long>(problem.p_size) * problem.q_size;
  const long long total =
      static_cast<long long>(problem.c_count) * j_per_c * pq_per;
  if (total <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }

  // ── 组装内核参数（顺序与 im2col_nd_kernel 形参逐字一致）──────────────────
  const void* x_ptr = problem.x;
  void* col_ptr = problem.col;
  int spatial_dims = problem.spatial_dims;
  int element_size = problem.element_size;
  int c_count = problem.c_count;
  int d_size = problem.d_size;
  int h_size = problem.h_size;
  int w_size = problem.w_size;
  int t_size = problem.t_size;
  int r_size = problem.r_size;
  int s_size = problem.s_size;
  int pd_size = problem.pd_size;
  int p_size = problem.p_size;
  int q_size = problem.q_size;
  int stride_d = problem.stride_d;
  int stride_h = problem.stride_h;
  int stride_w = problem.stride_w;
  int pad_d = problem.pad_d;
  int pad_h = problem.pad_h;
  int pad_w = problem.pad_w;
  int dilation_d = problem.dilation_d;
  int dilation_h = problem.dilation_h;
  int dilation_w = problem.dilation_w;
  int batch_index = problem.batch_index;
  const long long total_param = total;

  void* kernel_params[] = {
      ParamPtr(&x_ptr),       ParamPtr(&col_ptr),     ParamPtr(&spatial_dims),
      ParamPtr(&element_size), ParamPtr(&c_count),    ParamPtr(&d_size),
      ParamPtr(&h_size),      ParamPtr(&w_size),      ParamPtr(&t_size),
      ParamPtr(&r_size),      ParamPtr(&s_size),      ParamPtr(&pd_size),
      ParamPtr(&p_size),      ParamPtr(&q_size),      ParamPtr(&stride_d),
      ParamPtr(&stride_h),    ParamPtr(&stride_w),    ParamPtr(&pad_d),
      ParamPtr(&pad_h),       ParamPtr(&pad_w),       ParamPtr(&dilation_d),
      ParamPtr(&dilation_h),  ParamPtr(&dilation_w),  ParamPtr(&batch_index),
      ParamPtr(&total_param)};

  constexpr unsigned int kBlockX = 256;
  const unsigned int grid_x =
      static_cast<unsigned int>((total_param + kBlockX - 1) / kBlockX);

  rc = api.launch_kernel(nd_function, grid_x, 1, 1, kBlockX, 1, 1, 0,
                         reinterpret_cast<CUstream>(stream), kernel_params,
                         nullptr);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  NdLaunchCounter().fetch_add(1, std::memory_order_relaxed);
  return 0;
}

uint64_t Im2ColNdLaunchCount() {
  return NdLaunchCounter().load(std::memory_order_relaxed);
}

}  // namespace kernels
}  // namespace opencuda
