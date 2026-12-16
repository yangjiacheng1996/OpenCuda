// OpenCuda · 自写内核 · 批 C2b 启动器共享件（SA-0144 · 内部头，不进产物导出面）
//
// 三个 C2b 启动器（norm / pooling_bwd / dropout）共用的驱动 API 解析 + 模块
// 按上下文缓存 —— 与 bn_training_launcher.cc 的 DriverApi 同款套路，但收敛到
// 一处（本批新文件；既有启动器零修改）。
//
// 硬约束（与既有启动器同源）：
//   1. 运行时 dlopen("libcuda.so.1") + dlsym —— 构建期不链接驱动
//      （产物不得新增 NEEDED 依赖）；
//   2. 用当前上下文（cuCtxGetCurrent）—— 无上下文 → 上层按 NoContext 转发；
//   3. 模块按上下文缓存（模块与上下文绑定），互斥量保护；
//   4. cuLaunchKernel 错误绝不吞掉（原样返回给上层）。

#ifndef OPENCUDA_KERNELS_C2B_LAUNCHER_COMMON_H_
#define OPENCUDA_KERNELS_C2B_LAUNCHER_COMMON_H_

#include <cuda.h>  // 只取类型与枚举；驱动函数一律 dlsym

#include <dlfcn.h>

#include <mutex>
#include <unordered_map>

namespace opencuda {
namespace kernels {
namespace c2b {

using CtxGetCurrentFn = CUresult (*)(CUcontext*);
using ModuleLoadDataFn = CUresult (*)(CUmodule*, const void*);
using ModuleGetFunctionFn =
    CUresult (*)(CUfunction*, CUmodule, const char*);
using ModuleUnloadFn = CUresult (*)(CUmodule);
using LaunchKernelFn = CUresult (*)(CUfunction, unsigned int, unsigned int,
                                    unsigned int, unsigned int, unsigned int,
                                    unsigned int, unsigned int, CUstream,
                                    void**, void**);
using MemsetD8AsyncFn = CUresult (*)(CUdeviceptr, unsigned char, size_t,
                                     CUstream);

struct DriverApi {
  CtxGetCurrentFn ctx_get_current = nullptr;
  ModuleLoadDataFn module_load_data = nullptr;
  ModuleGetFunctionFn module_get_function = nullptr;
  ModuleUnloadFn module_unload = nullptr;
  LaunchKernelFn launch_kernel = nullptr;
  MemsetD8AsyncFn memset_d8_async = nullptr;
  bool ok = false;
};

inline void* DriverHandle() {
  static void* handle = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  }
  return handle;
}

inline const DriverApi& GetDriverApi() {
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
    api.memset_d8_async = reinterpret_cast<MemsetD8AsyncFn>(
        dlsym(handle, "cuMemsetD8Async"));
    api.ok = api.ctx_get_current != nullptr &&
             api.module_load_data != nullptr &&
             api.module_get_function != nullptr && api.module_unload != nullptr &&
             api.launch_kernel != nullptr;
  });
  return api;
}

// cuLaunchKernel 的 kernelParams 是「指向各个参数值的指针」数组。
template <typename T>
inline void* ParamPtr(T* value) {
  return const_cast<void*>(static_cast<const void*>(value));
}

// ── 模块按上下文缓存 ─────────────────────────────────────────────────────────
struct ModuleCache {
  std::mutex mutex;
  struct Entry {
    CUmodule module = nullptr;
    CUfunction funcs[4] = {};
  };
  std::unordered_map<CUcontext, Entry> map;
};

// 取（或加载）上下文对应的模块并解析函数。n_funcs ≤ 4。
// 返回 CUDA_SUCCESS 时 *module_out / funcs_out[] 有效。
inline CUresult EnsureModule(const DriverApi& api, CUcontext context,
                             ModuleCache* cache, const void* ptx,
                             const char* const* names, int n_funcs,
                             CUmodule* module_out, CUfunction funcs_out[]) {
  if (n_funcs <= 0 || n_funcs > 4) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  std::lock_guard<std::mutex> guard(cache->mutex);
  auto it = cache->map.find(context);
  if (it != cache->map.end()) {
    *module_out = it->second.module;
    for (int i = 0; i < n_funcs; ++i) funcs_out[i] = it->second.funcs[i];
    return CUDA_SUCCESS;
  }
  ModuleCache::Entry fresh;
  CUresult rc = api.module_load_data(&fresh.module, ptx);
  if (rc != CUDA_SUCCESS) {
    return rc;
  }
  for (int i = 0; i < n_funcs; ++i) {
    rc = api.module_get_function(&fresh.funcs[i], fresh.module, names[i]);
    if (rc != CUDA_SUCCESS) {
      api.module_unload(fresh.module);
      return rc;
    }
  }
  cache->map.emplace(context, fresh);
  *module_out = fresh.module;
  for (int i = 0; i < n_funcs; ++i) funcs_out[i] = fresh.funcs[i];
  return CUDA_SUCCESS;
}

}  // namespace c2b
}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_C2B_LAUNCHER_COMMON_H_
