// OpenCuda · 自写内核 · trsm 三角求解（矩阵右端）族的主机侧启动器（CUDA 驱动 API · SA-0126）
//
// 机制与 lu_batched_launcher.cc **完全同款**（三条硬约束、按上下文缓存模块、错误绝不吞掉 ——
// 理由见 trsv_launcher.cc 的头注释，此处不重复）。差异：
//
//   * 加载的 PTX 是 trsm_kernel.cu（**8 个入口**：trsm_solve_{f32,f64,c32,z64} +
//     trsm_batched_solve_{f32,f64,c32,z64}），一个模块里取全部 8 个函数；
//   * **alpha 按值传内核**：problem.alpha 是 host 指针（family 层准入已确认 pointer
//     mode == HOST）；启动器按类型解引用到局部变量再 ParamPtr（gemm_complex_launcher
//     同款 —— 复数 alpha 按值传内核已有先例）；
//   * **base grid-stride 向量维**：vecs = side=L?n:m（列/行数）；blocks =
//     min(ceil(vecs/256), 65535)，block=256；thread t 处理向量 t, t+stride, ...
//     （向量间独立无竞态；每向量固定序 → 跨运行逐位自洽）；
//   * **batched grid-stride 矩阵维**：一矩阵一线程（矩阵内全向量串行 —— LU/QR 模式，
//     SA-0125 坑#6：并行粒度 = batch 维，矩阵内不强行并行）。

#include "kernels/trsm_launcher.h"

#include <cuda.h>     // 只取**类型与枚举**；下面一个驱动函数都不直接调用
#include <cuComplex.h>  // cuComplex / cuDoubleComplex（模板实例化按值解引用 alpha）

#include <dlfcn.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "trsm_kernel_ptx.h"  // 由 tools/kernels/ptx_to_header.py 自动生成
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

// ── 按上下文缓存的模块（一个模块里放 8 个函数：base 4 + batched 4）───────────────
struct KernelFunctions {
  CUfunction solve[4] = {};
  CUfunction batched[4] = {};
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

// 取（并在必要时加载）当前上下文里的模块与全部 8 个内核函数。
CUresult ResolveKernelFunctions(const DriverApi& api, CUcontext context, KernelFunctions* out) {
  std::lock_guard<std::mutex> guard(ModuleMutex());
  auto& cache = ModuleCache();
  const auto it = cache.find(context);
  if (it != cache.end()) {
    *out = it->second.functions;
    return CUDA_SUCCESS;
  }

  ModuleEntry entry;
  CUresult rc = api.module_load_data(&entry.module, ktrsm_kernel_ptx);
  if (rc != CUDA_SUCCESS) {
    return rc;
  }
  // 8 个入口；任一取不到 → 卸载模块并原样返回。
  static const char* const kSolveNames[4] = {
      "trsm_solve_f32", "trsm_solve_f64", "trsm_solve_c32", "trsm_solve_z64",
  };
  static const char* const kBatchedNames[4] = {
      "trsm_batched_solve_f32", "trsm_batched_solve_f64", "trsm_batched_solve_c32",
      "trsm_batched_solve_z64",
  };
  for (int i = 0; i < 4; ++i) {
    rc = api.module_get_function(&entry.functions.solve[i], entry.module, kSolveNames[i]);
    if (rc != CUDA_SUCCESS) {
      api.module_unload(entry.module);
      return rc;
    }
    rc = api.module_get_function(&entry.functions.batched[i], entry.module, kBatchedNames[i]);
    if (rc != CUDA_SUCCESS) {
      api.module_unload(entry.module);
      return rc;
    }
  }
  cache.emplace(context, entry);
  *out = entry.functions;
  return CUDA_SUCCESS;
}

// grid-stride 发射配置：blocks = min(ceil(count/256), 65535)，block=256。
void GridConfig(int count, unsigned* grid_x) {
  const int per_block = 256;
  int64_t blocks = (static_cast<int64_t>(count > 0 ? count : 1) + per_block - 1) / per_block;
  if (blocks < 1) blocks = 1;
  if (blocks > 65535) blocks = 65535;
  *grid_x = static_cast<unsigned>(blocks);
}

// 发射尾（grid=(grid_x,1,1), block=(256,1,1), shared=0；stream 透传）。
int ApiLaunch(CUfunction function, unsigned grid_x, CUstream stream, void** kernel_params) {
  const DriverApi& api = GetDriverApi();
  return static_cast<int>(api.launch_kernel(function, grid_x, 1u, 1u, 256u, 1u, 1u, 0, stream,
                                            kernel_params, nullptr));
}

// base 启动的公共尾（组装 11 形参 + grid-stride 发射；alpha 已按值解引用到局部）。
template <typename T>
int LaunchTrsmTyped(CUfunction function, const TrsmProblem& problem, CUstream stream) {
  const T alpha = *static_cast<const T*>(problem.alpha);
  const void* a_ptr = problem.a;
  void* b_ptr = problem.b;
  int m = problem.m;
  int n = problem.n;
  int lda = problem.lda;
  int ldb = problem.ldb;
  int side = problem.side;
  int uplo = problem.uplo;
  int trans = problem.trans;
  int diag = problem.diag;
  void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&b_ptr), ParamPtr(&alpha),
                           ParamPtr(&m),     ParamPtr(&n),     ParamPtr(&lda),
                           ParamPtr(&ldb),   ParamPtr(&side),  ParamPtr(&uplo),
                           ParamPtr(&trans), ParamPtr(&diag)};
  // 一向量一线程：vecs = side=L?n（列）:m（行）。
  const int vecs = (side == 0) ? n : m;
  unsigned grid_x = 1;
  GridConfig(vecs, &grid_x);
  return ApiLaunch(function, grid_x, stream, kernel_params);
}

// batched 启动的公共尾（组装 12 形参 + grid-stride 发射；alpha 已按值解引用）。
template <typename T>
int LaunchTrsmBatchedTyped(CUfunction function, const TrsmBatchedProblem& problem, CUstream stream) {
  const T alpha = *static_cast<const T*>(problem.alpha);
  const void* a_array = problem.a_array;
  const void* b_array = problem.b_array;
  int m = problem.m;
  int n = problem.n;
  int lda = problem.lda;
  int ldb = problem.ldb;
  int side = problem.side;
  int uplo = problem.uplo;
  int trans = problem.trans;
  int diag = problem.diag;
  int batch_size = problem.batch_size;
  void* kernel_params[] = {ParamPtr(&a_array),  ParamPtr(&b_array),  ParamPtr(&alpha),
                           ParamPtr(&m),         ParamPtr(&n),         ParamPtr(&lda),
                           ParamPtr(&ldb),       ParamPtr(&side),      ParamPtr(&uplo),
                           ParamPtr(&trans),     ParamPtr(&diag),      ParamPtr(&batch_size)};
  // 一矩阵一线程（矩阵内全向量串行 —— LU/QR 模式）。
  unsigned grid_x = 1;
  GridConfig(batch_size, &grid_x);
  return ApiLaunch(function, grid_x, stream, kernel_params);
}

}  // namespace

int LaunchTrsm(TrsmType type, const TrsmProblem& problem) {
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
  CUfunction function = functions.solve[static_cast<size_t>(ti)];
  CUstream stream = reinterpret_cast<CUstream>(problem.stream);
  switch (ti) {
    case 0: return LaunchTrsmTyped<float>(function, problem, stream);
    case 1: return LaunchTrsmTyped<double>(function, problem, stream);
    case 2: return LaunchTrsmTyped<cuComplex>(function, problem, stream);
    default: return LaunchTrsmTyped<cuDoubleComplex>(function, problem, stream);
  }
}

int LaunchTrsmBatched(TrsmType type, const TrsmBatchedProblem& problem) {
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
  CUfunction function = functions.batched[static_cast<size_t>(ti)];
  CUstream stream = reinterpret_cast<CUstream>(problem.stream);
  switch (ti) {
    case 0: return LaunchTrsmBatchedTyped<float>(function, problem, stream);
    case 1: return LaunchTrsmBatchedTyped<double>(function, problem, stream);
    case 2: return LaunchTrsmBatchedTyped<cuComplex>(function, problem, stream);
    default: return LaunchTrsmBatchedTyped<cuDoubleComplex>(function, problem, stream);
  }
}

}  // namespace kernels
}  // namespace opencuda
