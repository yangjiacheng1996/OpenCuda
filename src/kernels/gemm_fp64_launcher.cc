// OpenCuda · 自写内核 · fp64 GEMM 的**主机侧启动器**（CUDA 驱动 API · SA-0115 层 ②）
//
// 任务：T-cublas-typed-gemm-family · SA-0115
//
// 逐字同构于 gemm_launcher.cc（fp32）的 double 实例化：三条硬约束（驱动 API
// 运行时 dlopen / 当前上下文 / 模块按上下文缓存）、错误语义（原样透传）、
// kernelParams 组装 —— 全部一致。**唯一差异 = 内核名 / PTX 头 / alpha-beta 类型**。
//
// 内核装载：gemm_fp64_kernel.cu → nvcc -ptx → ptx_to_header.py →
// generated/gemm_fp64_kernel_ptx.h 的 kgemm_fp64_kernel_ptx →
// cuModuleLoadData → cuModuleGetFunction("gemm_dgemm_fp64")。
// ⚠ 内核名必须是 extern "C" 的 C 名（gemm_fp64_kernel.cu 已遵守）。

#include "kernels/gemm_fp64_launcher.h"

#include <cuda.h>  // 只取**类型与枚举**；下面一个驱动函数都不直接调用

#include <dlfcn.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "gemm_fp64_kernel_ptx.h"  // 由 tools/kernels/ptx_to_header.py 自动生成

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

// ── 按上下文缓存的模块（与 gemm_launcher.cc 同款）─────────────────────────────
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

// 与内核里的分块参数一致（gemm_fp64_kernel.cu）。
constexpr unsigned int kTileM = 128;
constexpr unsigned int kTileN = 128;
constexpr unsigned int kBlockX = 16;
constexpr unsigned int kBlockY = 16;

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
  CUresult rc = api.module_load_data(&entry.module, kgemm_fp64_kernel_ptx);
  if (rc != CUDA_SUCCESS) {
    return rc;
  }
  rc = api.module_get_function(&entry.function, entry.module, "gemm_dgemm_fp64");
  if (rc != CUDA_SUCCESS) {
    api.module_unload(entry.module);
    return rc;
  }
  cache.emplace(context, entry);
  *out_function = entry.function;
  return CUDA_SUCCESS;
}

}  // namespace

int LaunchGemmFp64(const GemmFp64Problem& problem) {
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
  rc = ResolveKernelFunction(api, context, &function);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  // ── 组装内核参数（顺序与 gemm_dgemm_fp64 的形参逐字一致）──────────────────
  const double* a_ptr = static_cast<const double*>(problem.a);
  const double* b_ptr = static_cast<const double*>(problem.b);
  const double* c_ptr = static_cast<const double*>(problem.c);
  double* d_ptr = static_cast<double*>(problem.d);
  int m = problem.m;
  int n = problem.n;
  int k = problem.k;
  int lda = problem.lda;
  int ldb = problem.ldb;
  int ldc = problem.ldc;
  int ldd = problem.ldd;
  int flags = 0;
  if (problem.trans_a) {
    flags |= kGemmFlagTransA;
  }
  if (problem.trans_b) {
    flags |= kGemmFlagTransB;
  }
  if (problem.row_major_a) {
    flags |= kGemmFlagRowMajorA;
  }
  if (problem.row_major_b) {
    flags |= kGemmFlagRowMajorB;
  }
  if (problem.row_major_c) {
    flags |= kGemmFlagRowMajorC;
  }
  if (problem.row_major_d) {
    flags |= kGemmFlagRowMajorD;
  }
  const double alpha = problem.alpha;
  const double beta = problem.beta;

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

  LaunchCounter().fetch_add(1, std::memory_order_relaxed);
  return 0;
}

uint64_t GemmFp64LaunchCount() {
  return LaunchCounter().load(std::memory_order_relaxed);
}

}  // namespace kernels
}  // namespace opencuda