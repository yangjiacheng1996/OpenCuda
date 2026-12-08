// OpenCuda · 自写内核 · Nd pooling 的主机侧启动器（CUDA 驱动 API）
//
// 任务：T-cudnn-observed-ops · SA-0102
//
// 三条硬约束与 im2col_launcher.cc 同源（驱动 API / 当前上下文 / 模块按上下文
// 缓存），逐条理由见那边的文件头。本启动器没有缓冲区缓存 —— pooling 是
// 纯 in/out elementwise-window 计算，不需要中间缓冲。

#include "kernels/pooling_nd_launcher.h"

#include <cuda.h>  // 只取**类型与枚举**；下面一个驱动函数都不直接调用

#include <dlfcn.h>

#include <atomic>
#include <mutex>
#include <unordered_map>

#include "pooling_nd_kernel_ptx.h"  // 由 tools/kernels/ptx_to_header.py 自动生成

namespace opencuda {
namespace kernels {
namespace {

// ── 驱动函数的函数指针类型（自己写，不依赖 cuda.h 的宏）────────────────────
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

struct DriverApi {
  CtxGetCurrentFn ctx_get_current = nullptr;
  ModuleLoadDataFn module_load_data = nullptr;
  ModuleGetFunctionFn module_get_function = nullptr;
  ModuleUnloadFn module_unload = nullptr;
  LaunchKernelFn launch_kernel = nullptr;
  bool ok = false;
};

void* DriverHandle() {
  static void* handle = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  }
  return handle;
}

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
    api.ok = api.ctx_get_current != nullptr &&
             api.module_load_data != nullptr &&
             api.module_get_function != nullptr && api.module_unload != nullptr &&
             api.launch_kernel != nullptr;
  });
  return api;
}

// ── 按上下文缓存的模块 ─────────────────────────────────────────────────────
struct ModuleEntry {
  CUmodule module = nullptr;
  CUfunction function = nullptr;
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

std::atomic<uint64_t>& LaunchCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

template <typename T>
inline void* ParamPtr(T* value) {
  return const_cast<void*>(static_cast<const void*>(value));
}

CUresult ResolveKernelFunction(const DriverApi& api, CUcontext context,
                               CUfunction* out_function) {
  std::lock_guard<std::mutex> guard(ModuleMutex());
  auto& cache = ModuleCache();
  const auto it = cache.find(context);
  if (it != cache.end()) {
    *out_function = it->second.function;
    return CUDA_SUCCESS;
  }

  ModuleEntry entry;
  CUresult rc = api.module_load_data(&entry.module, kpooling_nd_kernel_ptx);
  if (rc != CUDA_SUCCESS) {
    return rc;
  }
  rc = api.module_get_function(&entry.function, entry.module, "pooling_nd_kernel");
  if (rc != CUDA_SUCCESS) {
    api.module_unload(entry.module);
    return rc;
  }
  cache.emplace(context, entry);
  *out_function = entry.function;
  return CUDA_SUCCESS;
}

}  // namespace

int LaunchPoolingNd(const PoolingNdProblem& problem, void* stream) {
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
    return kPoolingNdNoContext;
  }

  CUfunction function = nullptr;
  rc = ResolveKernelFunction(api, context, &function);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  // ── 参数自检 ──────────────────────────────────────────────────────────────
  if (problem.x == nullptr || problem.y == nullptr) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.nd < 1 || problem.nd > kPoolMaxSpatialDims) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.n_count <= 0 || problem.c_count <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  for (int d = 0; d < problem.nd; ++d) {
    if (problem.x_dims[2 + d] <= 0 || problem.window[d] <= 0 ||
        problem.stride[d] <= 0 || problem.padding[d] < 0) {
      return CUDA_ERROR_INVALID_VALUE;
    }
  }
  constexpr int64_t kMaxDimension = 2147483647;
  long long total = static_cast<long long>(problem.n_count) * problem.c_count;
  for (int d = 0; d < problem.nd; ++d) {
    const long long out_dim =
        (static_cast<long long>(problem.x_dims[2 + d]) +
         2 * problem.padding[d] - problem.window[d]) /
            problem.stride[d] +
        1;
    if (out_dim <= 0 || out_dim > kMaxDimension) {
      return CUDA_ERROR_INVALID_VALUE;
    }
    total *= out_dim;
    if (total > kMaxDimension) {
      return CUDA_ERROR_INVALID_VALUE;
    }
  }

  // ── 组装内核参数 ──────────────────────────────────────────────────────────
  //
  // ⚠️ 内核的第一个参数是 **PoolingNdProblem 按值**（数组不能以主机指针传
  //    进设备内核 —— 见 pooling_nd_kernel.cu 文件头）。cuLaunchKernel 在调用
  //    时同步把参数值拷进内核参数缓冲 → 这里用本地副本即可。
  PoolingNdProblem local = problem;
  long long total_value = total;

  void* kernel_params[] = {ParamPtr(&local), ParamPtr(&total_value)};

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

uint64_t PoolingNdLaunchCount() {
  return LaunchCounter().load(std::memory_order_relaxed);
}

}  // namespace kernels
}  // namespace opencuda