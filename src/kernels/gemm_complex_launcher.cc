// OpenCuda · 自写内核 · 复数 GEMM（4m）的主机侧启动器（CUDA 驱动 API · SA-0115 层 ③）
//
// 任务：T-cublas-typed-gemm-family · SA-0115
//
// 逐字同构于 gemm_fp64_launcher.cc 的复数实例化：三条硬约束（驱动 API 运行时
// dlopen / 当前上下文 / 模块按上下文缓存）、错误语义（原样透传）、kernelParams
// 组装。**差异 = 两颗内核（gemm_cgemm_fp32cplx / gemm_zgemm_fp64cplx，同一个
// PTX 模块 gemm_complex_kernel.cu）+ alpha/beta 是复数（按值传递）**。
//
// ⚠ 不导出任何 opencuda_* 文件作用域钩子（编进三个产物；钩子由实现文件导出）。

#include "kernels/gemm_complex_launcher.h"

#include <cuda.h>  // 只取类型与枚举

#include <dlfcn.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "gemm_complex_kernel_ptx.h"  // 由 tools/kernels/ptx_to_header.py 自动生成

namespace opencuda {
namespace kernels {
namespace {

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

// ── 按上下文缓存的模块（两颗复数内核共享同一个模块）─────────────────────────────
struct ModuleEntry {
  CUmodule module = nullptr;
  CUfunction cplx32 = nullptr;
  CUfunction zcplx64 = nullptr;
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

std::atomic<uint64_t>& Cplx32Counter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}
std::atomic<uint64_t>& Zcplx64Counter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

// 与内核里的分块参数一致（gemm_complex_kernel.cu）。
constexpr unsigned int kTileM = 64;
constexpr unsigned int kTileN = 64;
constexpr unsigned int kBlockX = 16;
constexpr unsigned int kBlockY = 16;

template <typename T>
inline void* ParamPtr(T* value) {
  return const_cast<void*>(static_cast<const void*>(value));
}

// 取（并在必要时加载）当前上下文里的模块 + 两颗内核函数。
CUresult ResolveKernelFunctions(const DriverApi& api, CUcontext context,
                                CUfunction* out_cplx32, CUfunction* out_zcplx64) {
  std::lock_guard<std::mutex> guard(ModuleMutex());
  auto& cache = ModuleCache();
  const auto it = cache.find(context);
  if (it != cache.end()) {
    *out_cplx32 = it->second.cplx32;
    *out_zcplx64 = it->second.zcplx64;
    return CUDA_SUCCESS;
  }

  ModuleEntry entry;
  CUresult rc = api.module_load_data(&entry.module, kgemm_complex_kernel_ptx);
  if (rc != CUDA_SUCCESS) {
    return rc;
  }
  rc = api.module_get_function(&entry.cplx32, entry.module, "gemm_cgemm_fp32cplx");
  if (rc != CUDA_SUCCESS) {
    api.module_unload(entry.module);
    return rc;
  }
  rc = api.module_get_function(&entry.zcplx64, entry.module, "gemm_zgemm_fp64cplx");
  if (rc != CUDA_SUCCESS) {
    api.module_unload(entry.module);
    return rc;
  }
  cache.emplace(context, entry);
  *out_cplx32 = entry.cplx32;
  *out_zcplx64 = entry.zcplx64;
  return CUDA_SUCCESS;
}

// 组装 flags（与 fp32/fp64 启动器同款）。
int BuildFlags(bool trans_a, bool trans_b, bool row_a, bool row_b, bool row_c,
               bool row_d) {
  int flags = 0;
  if (trans_a) flags |= kGemmFlagTransA;
  if (trans_b) flags |= kGemmFlagTransB;
  if (row_a) flags |= kGemmFlagRowMajorA;
  if (row_b) flags |= kGemmFlagRowMajorB;
  if (row_c) flags |= kGemmFlagRowMajorC;
  if (row_d) flags |= kGemmFlagRowMajorD;
  return flags;
}

}  // namespace

int LaunchGemmCplx32(const GemmCplx32Problem& problem) {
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
  CUfunction function = nullptr;
  CUfunction unused = nullptr;
  rc = ResolveKernelFunctions(api, context, &function, &unused);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  const cuComplex* a_ptr = static_cast<const cuComplex*>(problem.a);
  const cuComplex* b_ptr = static_cast<const cuComplex*>(problem.b);
  const cuComplex* c_ptr = static_cast<const cuComplex*>(problem.c);
  cuComplex* d_ptr = static_cast<cuComplex*>(problem.d);
  int m = problem.m;
  int n = problem.n;
  int k = problem.k;
  int lda = problem.lda;
  int ldb = problem.ldb;
  int ldc = problem.ldc;
  int ldd = problem.ldd;
  const int flags = BuildFlags(problem.trans_a, problem.trans_b, problem.row_major_a,
                               problem.row_major_b, problem.row_major_c,
                               problem.row_major_d);
  const cuComplex alpha = problem.alpha;
  const cuComplex beta = problem.beta;

  void* kernel_params[] = {
      ParamPtr(&a_ptr),  ParamPtr(&b_ptr),  ParamPtr(&c_ptr), ParamPtr(&d_ptr),
      ParamPtr(&m),      ParamPtr(&n),      ParamPtr(&k),
      ParamPtr(&lda),    ParamPtr(&ldb),    ParamPtr(&ldc), ParamPtr(&ldd),
      ParamPtr(&flags),  ParamPtr(&alpha),  ParamPtr(&beta)};

  const unsigned int grid_x = (static_cast<unsigned int>(n) + kTileN - 1) / kTileN;
  const unsigned int grid_y = (static_cast<unsigned int>(m) + kTileM - 1) / kTileM;

  rc = api.launch_kernel(function, grid_x, grid_y, 1, kBlockX, kBlockY, 1, 0,
                         reinterpret_cast<CUstream>(problem.stream), kernel_params,
                         nullptr);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  Cplx32Counter().fetch_add(1, std::memory_order_relaxed);
  return 0;
}

uint64_t GemmCplx32LaunchCount() {
  return Cplx32Counter().load(std::memory_order_relaxed);
}

int LaunchGemmZcplx64(const GemmZcplx64Problem& problem) {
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
  CUfunction function = nullptr;
  CUfunction unused = nullptr;
  rc = ResolveKernelFunctions(api, context, &unused, &function);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  const cuDoubleComplex* a_ptr = static_cast<const cuDoubleComplex*>(problem.a);
  const cuDoubleComplex* b_ptr = static_cast<const cuDoubleComplex*>(problem.b);
  const cuDoubleComplex* c_ptr = static_cast<const cuDoubleComplex*>(problem.c);
  cuDoubleComplex* d_ptr = static_cast<cuDoubleComplex*>(problem.d);
  int m = problem.m;
  int n = problem.n;
  int k = problem.k;
  int lda = problem.lda;
  int ldb = problem.ldb;
  int ldc = problem.ldc;
  int ldd = problem.ldd;
  const int flags = BuildFlags(problem.trans_a, problem.trans_b, problem.row_major_a,
                               problem.row_major_b, problem.row_major_c,
                               problem.row_major_d);
  const cuDoubleComplex alpha = problem.alpha;
  const cuDoubleComplex beta = problem.beta;

  void* kernel_params[] = {
      ParamPtr(&a_ptr),  ParamPtr(&b_ptr),  ParamPtr(&c_ptr), ParamPtr(&d_ptr),
      ParamPtr(&m),      ParamPtr(&n),      ParamPtr(&k),
      ParamPtr(&lda),    ParamPtr(&ldb),    ParamPtr(&ldc), ParamPtr(&ldd),
      ParamPtr(&flags),  ParamPtr(&alpha),  ParamPtr(&beta)};

  const unsigned int grid_x = (static_cast<unsigned int>(n) + kTileN - 1) / kTileN;
  const unsigned int grid_y = (static_cast<unsigned int>(m) + kTileM - 1) / kTileM;

  rc = api.launch_kernel(function, grid_x, grid_y, 1, kBlockX, kBlockY, 1, 0,
                         reinterpret_cast<CUstream>(problem.stream), kernel_params,
                         nullptr);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  Zcplx64Counter().fetch_add(1, std::memory_order_relaxed);
  return 0;
}

uint64_t GemmZcplx64LaunchCount() {
  return Zcplx64Counter().load(std::memory_order_relaxed);
}

}  // namespace kernels
}  // namespace opencuda