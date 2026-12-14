// OpenCuda · 自写内核 · LU/QR batched 族的主机侧启动器（CUDA 驱动 API · SA-0125）
//
// 机制与 trsv_launcher.cc **完全同款**（三条硬约束、按上下文缓存模块、错误绝不吞掉 ——
// 理由见那个文件的头注释，此处不重复）。差异：
//
//   * 加载的 PTX 是 lu_batched_kernel.cu（**12 个入口**：lu_getrf_{f32,f64,c32,z64}、
//     lu_getri_*、lu_getrs_*），一个模块里取全部 12 个函数；
//   * **batched 数组面**：Aarray/P/info/Carray/Barray/devIpiv 是设备指针/数组；内核在
//     设备上解引用（一矩阵一线程，grid-stride）—— 启动器只透传设备指针，**不主机读回**
//     （读回校验在 family 层）；
//   * **grid-stride 发射**：grid=min(ceil(batchSize/256), 65535)，block=256；thread t
//     处理矩阵 t, t+stride, ...（矩阵间并行，矩阵内串行递推 —— SA-0124 坑#6）。
//   * **getrs 的 info 是 host 标量**（内核不碰；family 层 host 写）→ getrs 内核无 info 形参。

#include "kernels/lu_batched_launcher.h"

#include <cuda.h>  // 只取**类型与枚举**；下面一个驱动函数都不直接调用

#include <dlfcn.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "lu_batched_kernel_ptx.h"  // 由 tools/kernels/ptx_to_header.py 自动生成
#include "kernels/gemm_launcher.h"  // kGemmNoContext

namespace opencuda {
namespace kernels {
namespace {

// ── 驱动函数的函数指针类型（trsv_launcher.cc 同款：自己写 + 字符串 dlsym）────────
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

// ── 按上下文缓存的模块（一个模块里放 12 个函数：3 操作 × 4 类型）─────────────────
struct KernelFunctions {
  CUfunction getrf[4] = {};
  CUfunction getri[4] = {};
  CUfunction getrs[4] = {};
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

// 取（并在必要时加载）当前上下文里的模块与全部 12 个内核函数。
CUresult ResolveKernelFunctions(const DriverApi& api, CUcontext context, KernelFunctions* out) {
  std::lock_guard<std::mutex> guard(ModuleMutex());
  auto& cache = ModuleCache();
  const auto it = cache.find(context);
  if (it != cache.end()) {
    *out = it->second.functions;
    return CUDA_SUCCESS;
  }

  ModuleEntry entry;
  CUresult rc = api.module_load_data(&entry.module, klu_batched_kernel_ptx);
  if (rc != CUDA_SUCCESS) {
    return rc;
  }
  // 12 个入口；任一取不到 → 卸载模块并原样返回。
  static const char* const kGetrfNames[4] = {
      "lu_getrf_f32", "lu_getrf_f64", "lu_getrf_c32", "lu_getrf_z64",
  };
  static const char* const kGetriNames[4] = {
      "lu_getri_f32", "lu_getri_f64", "lu_getri_c32", "lu_getri_z64",
  };
  static const char* const kGetrsNames[4] = {
      "lu_getrs_f32", "lu_getrs_f64", "lu_getrs_c32", "lu_getrs_z64",
  };
  for (int i = 0; i < 4; ++i) {
    rc = api.module_get_function(&entry.functions.getrf[i], entry.module, kGetrfNames[i]);
    if (rc != CUDA_SUCCESS) {
      api.module_unload(entry.module);
      return rc;
    }
    rc = api.module_get_function(&entry.functions.getri[i], entry.module, kGetriNames[i]);
    if (rc != CUDA_SUCCESS) {
      api.module_unload(entry.module);
      return rc;
    }
    rc = api.module_get_function(&entry.functions.getrs[i], entry.module, kGetrsNames[i]);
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

int LaunchLuGetrf(LuqrType type, const LuGetrfProblem& problem) {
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
  CUfunction function = functions.getrf[static_cast<size_t>(ti)];

  // ── 组装内核参数（顺序与内核形参逐字一致：Aarray, Parray, infoArray, n, lda,
  //    batchSize）──────────────────────────────────────────────────────────────
  const void* a_array = problem.a_array;
  void* p_array = problem.p_array;
  void* info_array = problem.info_array;
  int n = problem.n;
  int lda = problem.lda;
  int batch_size = problem.batch_size;
  void* kernel_params[] = {ParamPtr(&a_array),  ParamPtr(&p_array),
                           ParamPtr(&info_array), ParamPtr(&n),
                           ParamPtr(&lda),         ParamPtr(&batch_size)};
  unsigned grid_x = 1;
  GridConfig(batch_size, &grid_x);
  return static_cast<int>(api.launch_kernel(function, grid_x, 1u, 1u, 256u, 1u, 1u, 0,
                                            reinterpret_cast<CUstream>(problem.stream),
                                            kernel_params, nullptr));
}

int LaunchLuGetri(LuqrType type, const LuGetriProblem& problem) {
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
  CUfunction function = functions.getri[static_cast<size_t>(ti)];

  // 内核形参顺序：Aarray, Parray, Carray, infoArray, n, lda, ldc, batchSize。
  const void* a_array = problem.a_array;
  const void* p_array = problem.p_array;
  const void* c_array = problem.c_array;
  void* info_array = problem.info_array;
  int n = problem.n;
  int lda = problem.lda;
  int ldc = problem.ldc;
  int batch_size = problem.batch_size;
  void* kernel_params[] = {ParamPtr(&a_array),  ParamPtr(&p_array),
                           ParamPtr(&c_array),  ParamPtr(&info_array),
                           ParamPtr(&n),        ParamPtr(&lda),
                           ParamPtr(&ldc),      ParamPtr(&batch_size)};
  unsigned grid_x = 1;
  GridConfig(batch_size, &grid_x);
  return static_cast<int>(api.launch_kernel(function, grid_x, 1u, 1u, 256u, 1u, 1u, 0,
                                            reinterpret_cast<CUstream>(problem.stream),
                                            kernel_params, nullptr));
}

int LaunchLuGetrs(LuqrType type, const LuGetrsProblem& problem) {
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
  CUfunction function = functions.getrs[static_cast<size_t>(ti)];

  // 内核形参顺序：Aarray, devIpiv, Barray, trans, n, nrhs, lda, ldb, batchSize。
  // ⚠ 无 info（getrs info = host 标量，family 层写；内核不碰）。
  const void* a_array = problem.a_array;
  const void* p_array = problem.p_array;
  const void* b_array = problem.b_array;
  int trans = problem.trans;
  int n = problem.n;
  int nrhs = problem.nrhs;
  int lda = problem.lda;
  int ldb = problem.ldb;
  int batch_size = problem.batch_size;
  void* kernel_params[] = {ParamPtr(&a_array),  ParamPtr(&p_array),
                           ParamPtr(&b_array),  ParamPtr(&trans),
                           ParamPtr(&n),        ParamPtr(&nrhs),
                           ParamPtr(&lda),      ParamPtr(&ldb),
                           ParamPtr(&batch_size)};
  unsigned grid_x = 1;
  GridConfig(batch_size, &grid_x);
  return static_cast<int>(api.launch_kernel(function, grid_x, 1u, 1u, 256u, 1u, 1u, 0,
                                            reinterpret_cast<CUstream>(problem.stream),
                                            kernel_params, nullptr));
}

}  // namespace kernels
}  // namespace opencuda