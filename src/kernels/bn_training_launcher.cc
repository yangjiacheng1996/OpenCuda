// OpenCuda · 自写内核 · BN 训练族的主机侧启动器（CUDA 驱动 API，SA-0143）
//
// 三条硬约束与 bn_inference_launcher.cc 同源（驱动 API / 当前上下文 / 模块按
// 上下文缓存），逐条理由见那边的文件头。本启动器**额外**带一个 scratch 缓冲
// 缓存（stats 段 → 复用推理段的中转；按上下文缓存、只增不缩、不释放 ——
// 理由见 bn_training_launcher.h 文件头）。
//
// 归一化段（y）**不在这里** —— 复用 bn_inference_launcher 的 LaunchBnInference
// （值级判别：训练 y == 推理 y[batch stats]，SA-0143 reuse 探针钉死；
// 既有文件只读，复用 = 直接调用，零修改）。

#include "kernels/bn_training_launcher.h"

#include <cuda.h>  // 只取**类型与枚举**；下面一个驱动函数都不直接调用

#include <dlfcn.h>

#include <atomic>
#include <mutex>
#include <unordered_map>

#include "bn_training_kernel_ptx.h"  // 由 tools/kernels/ptx_to_header.py 自动生成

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
using MemAllocFn = CUresult (*)(CUdeviceptr* dptr, size_t bytes);
using MemFreeFn = CUresult (*)(CUdeviceptr dptr);

struct DriverApi {
  CtxGetCurrentFn ctx_get_current = nullptr;
  ModuleLoadDataFn module_load_data = nullptr;
  ModuleGetFunctionFn module_get_function = nullptr;
  ModuleUnloadFn module_unload = nullptr;
  LaunchKernelFn launch_kernel = nullptr;
  MemAllocFn mem_alloc = nullptr;
  MemFreeFn mem_free = nullptr;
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
    api.mem_alloc = reinterpret_cast<MemAllocFn>(dlsym(handle, "cuMemAlloc_v2"));
    api.mem_free = reinterpret_cast<MemFreeFn>(dlsym(handle, "cuMemFree_v2"));
    api.ok = api.ctx_get_current != nullptr &&
             api.module_load_data != nullptr &&
             api.module_get_function != nullptr && api.module_unload != nullptr &&
             api.launch_kernel != nullptr && api.mem_alloc != nullptr;
  });
  return api;
}

// ── 按上下文缓存的模块（1 模块 3 内核函数）──────────────────────────────────
struct ModuleEntry {
  CUmodule module = nullptr;
  CUfunction stats = nullptr;
  CUfunction finalize = nullptr;
  CUfunction backward = nullptr;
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

// ── scratch 缓存（按上下文；只增不缩；不释放 —— 理由见 launcher.h）─────────
struct ScratchEntry {
  CUdeviceptr ptr = 0;
  size_t capacity_floats = 0;  // 容量（float 个数；布局 [mean:C][var:C]）
};

std::mutex& ScratchMutex() {
  static std::mutex mutex;
  return mutex;
}

std::unordered_map<CUcontext, ScratchEntry>& ScratchCache() {
  static std::unordered_map<CUcontext, ScratchEntry>* cache =
      new std::unordered_map<CUcontext, ScratchEntry>();
  return *cache;
}

std::atomic<uint64_t>& StatsCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}
std::atomic<uint64_t>& FinalizeCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}
std::atomic<uint64_t>& BackwardCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

// cuLaunchKernel 的 kernelParams 是「指向各个参数值的指针」数组。
template <typename T>
inline void* ParamPtr(T* value) {
  return const_cast<void*>(static_cast<const void*>(value));
}

CUresult ResolveModuleFunctions(const DriverApi& api, CUcontext context,
                                ModuleEntry* entry) {
  std::lock_guard<std::mutex> guard(ModuleMutex());
  auto& cache = ModuleCache();
  const auto it = cache.find(context);
  if (it != cache.end()) {
    *entry = it->second;
    return CUDA_SUCCESS;
  }
  ModuleEntry fresh;
  CUresult rc = api.module_load_data(&fresh.module, kbn_training_kernel_ptx);
  if (rc != CUDA_SUCCESS) {
    return rc;
  }
  rc = api.module_get_function(&fresh.stats, fresh.module,
                               "bn_training_stats_kernel");
  if (rc == CUDA_SUCCESS) {
    rc = api.module_get_function(&fresh.finalize, fresh.module,
                                 "bn_training_finalize_kernel");
  }
  if (rc == CUDA_SUCCESS) {
    rc = api.module_get_function(&fresh.backward, fresh.module,
                                 "bn_backward_kernel");
  }
  if (rc != CUDA_SUCCESS) {
    api.module_unload(fresh.module);
    return rc;
  }
  cache.emplace(context, fresh);
  *entry = fresh;
  return CUDA_SUCCESS;
}

// 公共前置：当前上下文（无 → kBNTrainingNoContext 的语义由调用方处理）。
CUresult CurrentContext(CUcontext* context) {
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    return CUDA_ERROR_NOT_INITIALIZED;
  }
  return api.ctx_get_current(context);
}

constexpr unsigned int kBlockX = 256;

}  // namespace

int EnsureBnTrainingScratch(int c_count, const float** mean_out,
                            const float** var_out) {
  if (mean_out == nullptr || var_out == nullptr || c_count <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  CUcontext context = nullptr;
  const CUresult ctx_rc = CurrentContext(&context);
  if (ctx_rc != CUDA_SUCCESS) {
    return static_cast<int>(ctx_rc);
  }
  if (context == nullptr) {
    return kBNTrainingNoContext;
  }
  const DriverApi& api = GetDriverApi();
  const size_t need = static_cast<size_t>(c_count) * 2;  // mean + var
  std::lock_guard<std::mutex> guard(ScratchMutex());
  auto& cache = ScratchCache();
  ScratchEntry& entry = cache[context];
  if (entry.capacity_floats < need) {
    // 只增不缩：新容量 = max(need, 2×旧容量, 64)。旧缓冲**不释放**（已入队
    // 内核可能仍在引用；cuMemFree 无流序保证）—— 泄漏上界见 launcher.h。
    size_t new_capacity = need;
    if (new_capacity < entry.capacity_floats * 2) {
      new_capacity = entry.capacity_floats * 2;
    }
    if (new_capacity < 64) {
      new_capacity = 64;
    }
    CUdeviceptr fresh = 0;
    const CUresult rc =
        api.mem_alloc(&fresh, new_capacity * sizeof(float));
    if (rc != CUDA_SUCCESS) {
      return static_cast<int>(rc);
    }
    entry.ptr = fresh;
    entry.capacity_floats = new_capacity;
  }
  *mean_out = reinterpret_cast<const float*>(
      static_cast<uintptr_t>(entry.ptr));
  *var_out = *mean_out + c_count;
  return 0;
}

int LaunchBnTrainingStats(const BnTrainingStatsProblem& problem,
                          void* stream) {
  CUcontext context = nullptr;
  const CUresult ctx_rc = CurrentContext(&context);
  if (ctx_rc != CUDA_SUCCESS) {
    return static_cast<int>(ctx_rc);
  }
  if (context == nullptr) {
    return kBNTrainingNoContext;
  }
  const DriverApi& api = GetDriverApi();
  ModuleEntry entry;
  const CUresult mod_rc = ResolveModuleFunctions(api, context, &entry);
  if (mod_rc != CUDA_SUCCESS) {
    return static_cast<int>(mod_rc);
  }
  // ── 参数自检（非法形状在这里拦住，不进内核）────────────────────────────────
  if (problem.x == nullptr || problem.scratch_mean == nullptr ||
      problem.scratch_var == nullptr) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.n_count <= 0 || problem.c_count <= 0 || problem.h_size <= 0 ||
      problem.w_size <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  constexpr int64_t kMaxDimension = 2147483647;
  if (static_cast<int64_t>(problem.c_count) > kMaxDimension) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const long long m = static_cast<long long>(problem.n_count) *
                      problem.h_size * problem.w_size;
  if (m <= 1 || m > kMaxDimension) {
    // m ≤ 1：无偏方差未定义（var_u = var*m/(m-1) 除零）→ 不准入（上层转发）。
    return CUDA_ERROR_INVALID_VALUE;
  }

  const float* x_ptr = problem.x;
  float* scratch_mean = problem.scratch_mean;
  float* scratch_var = problem.scratch_var;
  int n_count = problem.n_count;
  int c_count = problem.c_count;
  int h_size = problem.h_size;
  int w_size = problem.w_size;
  long long m_value = m;
  void* kernel_params[] = {
      ParamPtr(&x_ptr),       ParamPtr(&scratch_mean),
      ParamPtr(&scratch_var), ParamPtr(&n_count),
      ParamPtr(&c_count),     ParamPtr(&h_size),
      ParamPtr(&w_size),      ParamPtr(&m_value)};
  const CUresult rc = api.launch_kernel(
      entry.stats, static_cast<unsigned int>(problem.c_count), 1, 1, kBlockX,
      1, 1, 0, reinterpret_cast<CUstream>(stream), kernel_params, nullptr);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  StatsCounter().fetch_add(1, std::memory_order_relaxed);
  return 0;
}

int LaunchBnTrainingFinalize(const BnTrainingFinalizeProblem& problem,
                             void* stream) {
  CUcontext context = nullptr;
  const CUresult ctx_rc = CurrentContext(&context);
  if (ctx_rc != CUDA_SUCCESS) {
    return static_cast<int>(ctx_rc);
  }
  if (context == nullptr) {
    return kBNTrainingNoContext;
  }
  const DriverApi& api = GetDriverApi();
  ModuleEntry entry;
  const CUresult mod_rc = ResolveModuleFunctions(api, context, &entry);
  if (mod_rc != CUDA_SUCCESS) {
    return static_cast<int>(mod_rc);
  }
  if (problem.scratch_mean == nullptr || problem.scratch_var == nullptr ||
      problem.run_mean == nullptr || problem.run_var == nullptr) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.c_count <= 0 || problem.m <= 1) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.factor < 0.0 || problem.factor > 1.0 || problem.eps < 0.0) {
    return CUDA_ERROR_INVALID_VALUE;
  }

  const float* scratch_mean = problem.scratch_mean;
  const float* scratch_var = problem.scratch_var;
  float* run_mean = problem.run_mean;
  float* run_var = problem.run_var;
  float* save_mean = problem.save_mean;
  float* save_invstd = problem.save_invstd;
  int c_count = problem.c_count;
  double factor = problem.factor;
  double eps = problem.eps;
  int m = problem.m;
  void* kernel_params[] = {
      ParamPtr(&scratch_mean), ParamPtr(&scratch_var), ParamPtr(&run_mean),
      ParamPtr(&run_var),      ParamPtr(&save_mean),
      ParamPtr(&save_invstd),  ParamPtr(&c_count),
      ParamPtr(&factor),       ParamPtr(&eps),
      ParamPtr(&m)};
  const unsigned int grid_x =
      static_cast<unsigned int>((c_count + kBlockX - 1) / kBlockX);
  const CUresult rc = api.launch_kernel(
      entry.finalize, grid_x, 1, 1, kBlockX, 1, 1, 0,
      reinterpret_cast<CUstream>(stream), kernel_params, nullptr);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  FinalizeCounter().fetch_add(1, std::memory_order_relaxed);
  return 0;
}

int LaunchBnTrainingBackward(const BnTrainingBackwardProblem& problem,
                             void* stream) {
  CUcontext context = nullptr;
  const CUresult ctx_rc = CurrentContext(&context);
  if (ctx_rc != CUDA_SUCCESS) {
    return static_cast<int>(ctx_rc);
  }
  if (context == nullptr) {
    return kBNTrainingNoContext;
  }
  const DriverApi& api = GetDriverApi();
  ModuleEntry entry;
  const CUresult mod_rc = ResolveModuleFunctions(api, context, &entry);
  if (mod_rc != CUDA_SUCCESS) {
    return static_cast<int>(mod_rc);
  }
  if (problem.x == nullptr || problem.dy == nullptr || problem.dx == nullptr ||
      problem.scale == nullptr || problem.dscale == nullptr ||
      problem.dbias == nullptr) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  // saved 配对（上层准入面已核；这里防御）：两者同空或同非空。
  if ((problem.saved_mean == nullptr) != (problem.saved_invstd == nullptr)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.n_count <= 0 || problem.c_count <= 0 || problem.h_size <= 0 ||
      problem.w_size <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  constexpr int64_t kMaxDimension = 2147483647;
  if (static_cast<int64_t>(problem.c_count) > kMaxDimension) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const long long m = static_cast<long long>(problem.n_count) *
                      problem.h_size * problem.w_size;
  if (m <= 1 || m > kMaxDimension) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.eps < 0.0f) {
    return CUDA_ERROR_INVALID_VALUE;
  }

  const float* x_ptr = problem.x;
  const float* dy_ptr = problem.dy;
  float* dx_ptr = problem.dx;
  const float* scale_ptr = problem.scale;
  const float* saved_mean = problem.saved_mean;
  const float* saved_invstd = problem.saved_invstd;
  float* dscale_ptr = problem.dscale;
  float* dbias_ptr = problem.dbias;
  int n_count = problem.n_count;
  int c_count = problem.c_count;
  int h_size = problem.h_size;
  int w_size = problem.w_size;
  float epsilon = problem.eps;
  long long m_value = m;
  void* kernel_params[] = {
      ParamPtr(&x_ptr),       ParamPtr(&dy_ptr),
      ParamPtr(&dx_ptr),      ParamPtr(&scale_ptr),
      ParamPtr(&saved_mean),  ParamPtr(&saved_invstd),
      ParamPtr(&dscale_ptr),  ParamPtr(&dbias_ptr),
      ParamPtr(&n_count),     ParamPtr(&c_count),
      ParamPtr(&h_size),      ParamPtr(&w_size),
      ParamPtr(&epsilon),     ParamPtr(&m_value)};
  const CUresult rc = api.launch_kernel(
      entry.backward, static_cast<unsigned int>(problem.c_count), 1, 1,
      kBlockX, 1, 1, 0, reinterpret_cast<CUstream>(stream), kernel_params,
      nullptr);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  BackwardCounter().fetch_add(1, std::memory_order_relaxed);
  return 0;
}

uint64_t BnTrainingStatsLaunchCount() {
  return StatsCounter().load(std::memory_order_relaxed);
}
uint64_t BnTrainingFinalizeLaunchCount() {
  return FinalizeCounter().load(std::memory_order_relaxed);
}
uint64_t BnTrainingBackwardLaunchCount() {
  return BackwardCounter().load(std::memory_order_relaxed);
}

}  // namespace kernels
}  // namespace opencuda
