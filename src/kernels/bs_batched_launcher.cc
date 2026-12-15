// OpenCuda · 自写内核 · batched solvers 族的主机侧启动器（CUDA 驱动 API · SA-0133）
//
// 机制与 lu_batched_launcher.cc **完全同款**（三条硬约束、按上下文缓存模块、错误绝不吞掉）。
// 差异：
//
//   * 加载的 PTX 是 bs_batched_kernel.cu（**10 个入口**：bs_geqrf_{f32,f64}、
//     bs_gels_{f32,f64,c32,z64}、bs_matinv_{f32,f64,c32,z64}）—— **geqrf 无 c32/z64**
//     （C/Z = EP 转发，复数 Householder 约定未钉死，见 cublas_bs_family.cc 文件头）。
//   * **batched 数组面**：内核在设备上解引用指针数组（一矩阵一线程，grid-stride）——
//     启动器只透传设备指针，不做主机读回（读回校验在 family 层）。
//   * **geqrf/gels 的 info 是 host 标量**（内核不碰；family 层写）→ 内核无 info 形参。
//     matinv 的 info 是设备数组（内核写）。
//   * **matinv 的 A 只读** → 内核栈 LU 副本（n≤32 准入保证）。

#include "kernels/bs_batched_launcher.h"

#include <cuda.h>  // 只取**类型与枚举**；下面一个驱动函数都不直接调用

#include <dlfcn.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "bs_batched_kernel_ptx.h"  // 由 tools/kernels/ptx_to_header.py 自动生成
#include "kernels/gemm_launcher.h"  // kGemmNoContext

namespace opencuda {
namespace kernels {
namespace {

// ── 驱动函数的函数指针类型（lu_batched_launcher.cc 同款：自己写 + 字符串 dlsym）──
using CtxGetCurrentFn = CUresult (*)(CUcontext* ctx);
using ModuleLoadDataFn = CUresult (*)(CUmodule* module, const void* image);
using ModuleGetFunctionFn = CUresult (*)(CUfunction* function, CUmodule module, const char* name);
using ModuleUnloadFn = CUresult (*)(CUmodule module);
using LaunchKernelFn = CUresult (*)(CUfunction function, unsigned int grid_x, unsigned int grid_y,
                                    unsigned int grid_z, unsigned int block_x, unsigned int block_y,
                                    unsigned int block_z, unsigned int shared_mem_bytes,
                                    CUstream stream, void** kernel_params, void** extra);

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
  std::call_once(once, [] {
    void* handle = DriverHandle();
    if (handle == nullptr) {
      return;
    }
    api.ctx_get_current = reinterpret_cast<CtxGetCurrentFn>(dlsym(handle, "cuCtxGetCurrent"));
    api.module_load_data = reinterpret_cast<ModuleLoadDataFn>(dlsym(handle, "cuModuleLoadData"));
    api.module_get_function =
        reinterpret_cast<ModuleGetFunctionFn>(dlsym(handle, "cuModuleGetFunction"));
    api.module_unload = reinterpret_cast<ModuleUnloadFn>(dlsym(handle, "cuModuleUnload"));
    api.launch_kernel = reinterpret_cast<LaunchKernelFn>(dlsym(handle, "cuLaunchKernel"));
    api.ok = api.ctx_get_current != nullptr && api.module_load_data != nullptr &&
             api.module_get_function != nullptr && api.module_unload != nullptr &&
             api.launch_kernel != nullptr;
  });
  return api;
}

// ── 按上下文缓存的模块（一个模块里放 10 个函数）─────────────────────────────────
struct KernelFunctions {
  CUfunction geqrf[2] = {};  // 仅 f32/f64（C/Z = EP）
  CUfunction gels[4] = {};
  CUfunction matinv[4] = {};
};

struct ModuleEntry {
  CUmodule module = nullptr;
  KernelFunctions functions;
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

// cuLaunchKernel 的 kernelParams 是「指向各个参数值的指针」数组；去 const 地址转换。
template <typename T>
inline void* ParamPtr(T* value) {
  return const_cast<void*>(static_cast<const void*>(value));
}

// 取（并在必要时加载）当前上下文里的模块与全部 10 个内核函数。
CUresult ResolveKernelFunctions(const DriverApi& api, CUcontext context, KernelFunctions* out) {
  std::lock_guard<std::mutex> guard(ModuleMutex());
  auto& cache = ModuleCache();
  const auto it = cache.find(context);
  if (it != cache.end()) {
    *out = it->second.functions;
    return CUDA_SUCCESS;
  }

  ModuleEntry entry;
  CUresult rc = api.module_load_data(&entry.module, kbs_batched_kernel_ptx);
  if (rc != CUDA_SUCCESS) {
    return rc;
  }
  // 10 个入口；任一取不到 → 卸载模块并原样返回。
  static const char* const kGeqrfNames[2] = {
      "bs_geqrf_f32", "bs_geqrf_f64",
  };
  static const char* const kGelsNames[4] = {
      "bs_gels_f32", "bs_gels_f64", "bs_gels_c32", "bs_gels_z64",
  };
  static const char* const kMatinvNames[4] = {
      "bs_matinv_f32", "bs_matinv_f64", "bs_matinv_c32", "bs_matinv_z64",
  };
  for (int i = 0; i < 2; ++i) {
    rc = api.module_get_function(&entry.functions.geqrf[i], entry.module, kGeqrfNames[i]);
    if (rc != CUDA_SUCCESS) {
      api.module_unload(entry.module);
      return rc;
    }
  }
  for (int i = 0; i < 4; ++i) {
    rc = api.module_get_function(&entry.functions.gels[i], entry.module, kGelsNames[i]);
    if (rc != CUDA_SUCCESS) {
      api.module_unload(entry.module);
      return rc;
    }
    rc = api.module_get_function(&entry.functions.matinv[i], entry.module, kMatinvNames[i]);
    if (rc != CUDA_SUCCESS) {
      api.module_unload(entry.module);
      return rc;
    }
  }
  cache.emplace(context, entry);
  *out = entry.functions;
  return CUDA_SUCCESS;
}

// grid-stride 发射配置：blocks = min(ceil(batchSize/256), 65535)，block=256。
void GridConfig(int batch_size, unsigned* grid_x) {
  const int per_block = 256;
  int64_t blocks = (static_cast<int64_t>(batch_size) + per_block - 1) / per_block;
  if (blocks < 1) blocks = 1;
  if (blocks > 65535) blocks = 65535;
  *grid_x = static_cast<unsigned>(blocks);
}

}  // namespace

int LaunchBsGeqrf(BsType type, const BsGeqrfProblem& problem) {
  const int ti = static_cast<int>(type);
  if (ti < 0 || ti > 1) {  // 仅 f32/f64（C/Z = EP，family 不会调用）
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
    return kGemmNoContext;
  }
  KernelFunctions functions;
  rc = ResolveKernelFunctions(api, context, &functions);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  CUfunction function = functions.geqrf[static_cast<size_t>(ti)];

  // ── 组装内核参数（顺序与内核形参逐字一致：Aarray, TauArray, m, n, lda, batchSize）──
  // ⚠ 无 info（geqrf info = host 标量，family 层写；内核不碰）。
  const void* a_array = problem.a_array;
  void* tau_array = problem.tau_array;
  int m = problem.m;
  int n = problem.n;
  int lda = problem.lda;
  int batch_size = problem.batch_size;
  void* kernel_params[] = {ParamPtr(&a_array),  ParamPtr(&tau_array),
                           ParamPtr(&m),         ParamPtr(&n),
                           ParamPtr(&lda),       ParamPtr(&batch_size)};
  unsigned grid_x = 1;
  GridConfig(batch_size, &grid_x);
  return static_cast<int>(api.launch_kernel(function, grid_x, 1u, 1u, 256u, 1u, 1u, 0,
                                            reinterpret_cast<CUstream>(problem.stream),
                                            kernel_params, nullptr));
}

int LaunchBsGels(BsType type, const BsGelsProblem& problem) {
  const int ti = static_cast<int>(type);
  if (ti < 0 || ti > 3) {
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
    return kGemmNoContext;
  }
  KernelFunctions functions;
  rc = ResolveKernelFunctions(api, context, &functions);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  CUfunction function = functions.gels[static_cast<size_t>(ti)];

  // 内核形参顺序：Aarray, Carray, devInfo, m, n, nrhs, lda, ldc, batchSize。
  // ⚠ 无 info（gels info = host 标量，family 层写；内核不碰）。devInfo 可 nullptr。
  const void* a_array = problem.a_array;
  void* c_array = problem.c_array;
  void* dev_info = problem.dev_info;
  int m = problem.m;
  int n = problem.n;
  int nrhs = problem.nrhs;
  int lda = problem.lda;
  int ldc = problem.ldc;
  int batch_size = problem.batch_size;
  void* kernel_params[] = {ParamPtr(&a_array),  ParamPtr(&c_array),
                           ParamPtr(&dev_info), ParamPtr(&m),
                           ParamPtr(&n),         ParamPtr(&nrhs),
                           ParamPtr(&lda),       ParamPtr(&ldc),
                           ParamPtr(&batch_size)};
  unsigned grid_x = 1;
  GridConfig(batch_size, &grid_x);
  return static_cast<int>(api.launch_kernel(function, grid_x, 1u, 1u, 256u, 1u, 1u, 0,
                                            reinterpret_cast<CUstream>(problem.stream),
                                            kernel_params, nullptr));
}

int LaunchBsMatinv(BsType type, const BsMatinvProblem& problem) {
  const int ti = static_cast<int>(type);
  if (ti < 0 || ti > 3) {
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
    return kGemmNoContext;
  }
  KernelFunctions functions;
  rc = ResolveKernelFunctions(api, context, &functions);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  CUfunction function = functions.matinv[static_cast<size_t>(ti)];

  // 内核形参顺序：Aarray, AinvArray, infoArray, n, lda, lda_inv, batchSize。
  const void* a_array = problem.a_array;
  void* ainv_array = problem.ainv_array;
  void* info_array = problem.info_array;
  int n = problem.n;
  int lda = problem.lda;
  int lda_inv = problem.lda_inv;
  int batch_size = problem.batch_size;
  void* kernel_params[] = {ParamPtr(&a_array),  ParamPtr(&ainv_array),
                           ParamPtr(&info_array), ParamPtr(&n),
                           ParamPtr(&lda),         ParamPtr(&lda_inv),
                           ParamPtr(&batch_size)};
  unsigned grid_x = 1;
  GridConfig(batch_size, &grid_x);
  return static_cast<int>(api.launch_kernel(function, grid_x, 1u, 1u, 256u, 1u, 1u, 0,
                                            reinterpret_cast<CUstream>(problem.stream),
                                            kernel_params, nullptr));
}

}  // namespace kernels
}  // namespace opencuda
