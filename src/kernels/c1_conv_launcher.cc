// OpenCuda · 自写内核 · cuDNN conv legacy 族 C1 的主机侧启动器（CUDA 驱动 API）
//
// 任务：T-cudnn-v1-c1-convlegacy · SA-0141
//
// 三条硬约束与 bn_inference_launcher.cc / b1_smallops_launcher.cc 同源
// （驱动 API / 当前上下文 / 模块按上下文缓存），逐条理由见那边的文件头。
// 差异：一个 PTX 模块里 **4 个内核**（biasgrad / dgrad / wgrad / fused
// epilogue）→ 模块缓存里同时存 4 个 CUfunction（与 b1_smallops 同款多内核）。
// 本启动器**没有**缓冲区缓存 —— 4 个 op 全是「输入/输出由框架给」或
// 「own-conv 已备好中间量」，不需要中间缓冲。

#include "kernels/c1_conv_launcher.h"

#include <cuda.h>  // 只取**类型与枚举**；下面一个驱动函数都不直接调用

#include <dlfcn.h>

#include <atomic>
#include <mutex>
#include <unordered_map>

#include "c1_conv_kernel_ptx.h"  // 由 tools/kernels/ptx_to_header.py 自动生成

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

// ── 按上下文缓存的模块（4 个函数一起取）─────────────────────────────────────
struct ModuleEntry {
  CUmodule module = nullptr;
  CUfunction biasgrad = nullptr;
  CUfunction dgrad = nullptr;
  CUfunction wgrad = nullptr;
  CUfunction epilogue = nullptr;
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

// cuLaunchKernel 的 kernelParams 是「指向各个参数值的指针」数组。
template <typename T>
inline void* ParamPtr(T* value) {
  return const_cast<void*>(static_cast<const void*>(value));
}

CUresult ResolveModuleFunctions(const DriverApi& api, CUcontext context,
                                ModuleEntry* out) {
  std::lock_guard<std::mutex> guard(ModuleMutex());
  auto& cache = ModuleCache();
  const auto it = cache.find(context);
  if (it != cache.end()) {
    *out = it->second;
    return CUDA_SUCCESS;
  }

  ModuleEntry entry;
  CUresult rc = api.module_load_data(&entry.module, kc1_conv_kernel_ptx);
  if (rc != CUDA_SUCCESS) {
    return rc;
  }
  rc = api.module_get_function(&entry.biasgrad, entry.module,
                               "c1_biasgrad_kernel");
  if (rc == CUDA_SUCCESS) {
    rc = api.module_get_function(&entry.dgrad, entry.module, "c1_dgrad_kernel");
  }
  if (rc == CUDA_SUCCESS) {
    rc = api.module_get_function(&entry.wgrad, entry.module, "c1_wgrad_kernel");
  }
  if (rc == CUDA_SUCCESS) {
    rc = api.module_get_function(&entry.epilogue, entry.module,
                                 "c1_fused_epilogue_kernel");
  }
  if (rc != CUDA_SUCCESS) {
    api.module_unload(entry.module);
    return rc;
  }
  cache.emplace(context, entry);
  *out = entry;
  return CUDA_SUCCESS;
}

constexpr int kBlockX = 256;

// 一线程一元素 op 的 grid 计算 + 溢出防御（total > INT_MAX → 拒启动）。
CUresult GridSize(long long total, unsigned int* grid_x) {
  if (total <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  constexpr long long kMaxGrid = 2147483647LL;
  if (total > kMaxGrid) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *grid_x = static_cast<unsigned int>((total + kBlockX - 1) / kBlockX);
  return CUDA_SUCCESS;
}

}  // namespace

int LaunchC1BiasGrad(const C1BiasGradProblem& problem, void* stream) {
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
    return kC1NoContext;
  }

  ModuleEntry functions;
  rc = ResolveModuleFunctions(api, context, &functions);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  // ── 参数自检（准入面已核过的再防一层；非法形状不进内核）──────────────────
  if (problem.dy == nullptr || problem.db == nullptr) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.n_count <= 0 || problem.c_count <= 0 || problem.spatial <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.dtype != 0 && problem.dtype != 1) {
    return CUDA_ERROR_INVALID_VALUE;  // 只收 FLOAT/DOUBLE（HALF/BF16 转发）
  }
  constexpr long long kMaxDimension = 2147483647LL;
  if (static_cast<long long>(problem.c_count) > kMaxDimension) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const long long terms =
      static_cast<long long>(problem.n_count) * problem.spatial;
  if (terms > kMaxDimension) {
    return CUDA_ERROR_INVALID_VALUE;
  }

  const void* dy_ptr = problem.dy;
  void* db_ptr = problem.db;
  int dtype = problem.dtype;
  int n_count = problem.n_count;
  int c_count = problem.c_count;
  long long spatial = problem.spatial;
  double alpha = problem.alpha;
  double beta = problem.beta;

  void* kernel_params[] = {
      ParamPtr(&dy_ptr),  ParamPtr(&db_ptr),   ParamPtr(&dtype),
      ParamPtr(&n_count), ParamPtr(&c_count),  ParamPtr(&spatial),
      ParamPtr(&alpha),   ParamPtr(&beta)};

  rc = api.launch_kernel(functions.biasgrad,
                         static_cast<unsigned int>(problem.c_count), 1, 1,
                         kBlockX, 1, 1, 0,
                         reinterpret_cast<CUstream>(stream), kernel_params,
                         nullptr);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  LaunchCounter().fetch_add(1, std::memory_order_relaxed);
  return 0;
}

int LaunchC1Dgrad(const C1DgradProblem& problem, void* stream) {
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
    return kC1NoContext;
  }

  ModuleEntry functions;
  rc = ResolveModuleFunctions(api, context, &functions);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  if (problem.w == nullptr || problem.dy == nullptr || problem.dx == nullptr) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.n_count <= 0 || problem.c_count <= 0 || problem.h_size <= 0 ||
      problem.w_size <= 0 || problem.k_count <= 0 || problem.r_size <= 0 ||
      problem.s_size <= 0 || problem.p_size <= 0 || problem.q_size <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.stride_h <= 0 || problem.stride_w <= 0 || problem.dil_h <= 0 ||
      problem.dil_w <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.dtype != 0 && problem.dtype != 1 && problem.dtype != 2 &&
      problem.dtype != 9) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  constexpr long long kMaxDimension = 2147483647LL;
  for (int v : {problem.n_count, problem.c_count, problem.h_size,
                problem.w_size, problem.k_count, problem.r_size,
                problem.s_size, problem.p_size, problem.q_size}) {
    if (static_cast<long long>(v) > kMaxDimension) {
      return CUDA_ERROR_INVALID_VALUE;
    }
  }
  const long long total = static_cast<long long>(problem.n_count) *
                          problem.c_count * problem.h_size * problem.w_size;
  unsigned int grid_x = 0;
  rc = GridSize(total, &grid_x);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  const void* w_ptr = problem.w;
  const void* dy_ptr = problem.dy;
  void* dx_ptr = problem.dx;
  int dtype = problem.dtype;
  int n_count = problem.n_count;
  int c_count = problem.c_count;
  int h_size = problem.h_size;
  int w_size = problem.w_size;
  int k_count = problem.k_count;
  int r_size = problem.r_size;
  int s_size = problem.s_size;
  int p_size = problem.p_size;
  int q_size = problem.q_size;
  int pad_h = problem.pad_h;
  int pad_w = problem.pad_w;
  int stride_h = problem.stride_h;
  int stride_w = problem.stride_w;
  int dil_h = problem.dil_h;
  int dil_w = problem.dil_w;
  double alpha = problem.alpha;
  long long total_value = total;

  void* kernel_params[] = {
      ParamPtr(&w_ptr),
      ParamPtr(&dy_ptr),
      ParamPtr(&dx_ptr),
      ParamPtr(&dtype),
      ParamPtr(&n_count),
      ParamPtr(&c_count),
      ParamPtr(&h_size),
      ParamPtr(&w_size),
      ParamPtr(&k_count),
      ParamPtr(&r_size),
      ParamPtr(&s_size),
      ParamPtr(&p_size),
      ParamPtr(&q_size),
      ParamPtr(&pad_h),
      ParamPtr(&pad_w),
      ParamPtr(&stride_h),
      ParamPtr(&stride_w),
      ParamPtr(&dil_h),
      ParamPtr(&dil_w),
      ParamPtr(&alpha),
      ParamPtr(&total_value)};

  rc = api.launch_kernel(functions.dgrad, grid_x, 1, 1, kBlockX, 1, 1, 0,
                         reinterpret_cast<CUstream>(stream), kernel_params,
                         nullptr);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  LaunchCounter().fetch_add(1, std::memory_order_relaxed);
  return 0;
}

int LaunchC1Wgrad(const C1WgradProblem& problem, void* stream) {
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
    return kC1NoContext;
  }

  ModuleEntry functions;
  rc = ResolveModuleFunctions(api, context, &functions);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  if (problem.x == nullptr || problem.dy == nullptr || problem.dw == nullptr) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.n_count <= 0 || problem.c_count <= 0 || problem.h_size <= 0 ||
      problem.w_size <= 0 || problem.k_count <= 0 || problem.p_size <= 0 ||
      problem.q_size <= 0 || problem.r_size <= 0 || problem.s_size <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.stride_h <= 0 || problem.stride_w <= 0 || problem.dil_h <= 0 ||
      problem.dil_w <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.dtype != 0 && problem.dtype != 1 && problem.dtype != 2 &&
      problem.dtype != 9) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  constexpr long long kMaxDimension = 2147483647LL;
  for (int v : {problem.n_count, problem.c_count, problem.h_size,
                problem.w_size, problem.k_count, problem.p_size,
                problem.q_size, problem.r_size, problem.s_size}) {
    if (static_cast<long long>(v) > kMaxDimension) {
      return CUDA_ERROR_INVALID_VALUE;
    }
  }
  const long long total = static_cast<long long>(problem.k_count) *
                          problem.c_count * problem.r_size * problem.s_size;
  unsigned int grid_x = 0;
  rc = GridSize(total, &grid_x);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  const void* x_ptr = problem.x;
  const void* dy_ptr = problem.dy;
  void* dw_ptr = problem.dw;
  int dtype = problem.dtype;
  int n_count = problem.n_count;
  int c_count = problem.c_count;
  int h_size = problem.h_size;
  int w_size = problem.w_size;
  int k_count = problem.k_count;
  int p_size = problem.p_size;
  int q_size = problem.q_size;
  int r_size = problem.r_size;
  int s_size = problem.s_size;
  int pad_h = problem.pad_h;
  int pad_w = problem.pad_w;
  int stride_h = problem.stride_h;
  int stride_w = problem.stride_w;
  int dil_h = problem.dil_h;
  int dil_w = problem.dil_w;
  double alpha = problem.alpha;
  long long total_value = total;

  void* kernel_params[] = {
      ParamPtr(&x_ptr),
      ParamPtr(&dy_ptr),
      ParamPtr(&dw_ptr),
      ParamPtr(&dtype),
      ParamPtr(&n_count),
      ParamPtr(&c_count),
      ParamPtr(&h_size),
      ParamPtr(&w_size),
      ParamPtr(&k_count),
      ParamPtr(&p_size),
      ParamPtr(&q_size),
      ParamPtr(&r_size),
      ParamPtr(&s_size),
      ParamPtr(&pad_h),
      ParamPtr(&pad_w),
      ParamPtr(&stride_h),
      ParamPtr(&stride_w),
      ParamPtr(&dil_h),
      ParamPtr(&dil_w),
      ParamPtr(&alpha),
      ParamPtr(&total_value)};

  rc = api.launch_kernel(functions.wgrad, grid_x, 1, 1, kBlockX, 1, 1, 0,
                         reinterpret_cast<CUstream>(stream), kernel_params,
                         nullptr);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  LaunchCounter().fetch_add(1, std::memory_order_relaxed);
  return 0;
}

int LaunchC1FusedEpilogue(const C1FusedEpilogueProblem& problem,
                          void* stream) {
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
    return kC1NoContext;
  }

  ModuleEntry functions;
  rc = ResolveModuleFunctions(api, context, &functions);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  if (problem.y == nullptr || problem.z == nullptr ||
      problem.bias == nullptr) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.mode != 1 && problem.mode != 5) {
    return CUDA_ERROR_INVALID_VALUE;  // 只收 RELU/IDENTITY（探针钉死）
  }
  if (problem.pq_size <= 0 || problem.k_count <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }

  // total_elements = N·K·P·Q（调用方按 dims 乘出 —— 禁魔数，B2 教训）。
  const long long epilogue_total = problem.total_elements;
  if (epilogue_total <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  unsigned int grid_x = 0;
  rc = GridSize(epilogue_total, &grid_x);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  void* y_ptr = problem.y;
  const void* z_ptr = problem.z;
  const void* bias_ptr = problem.bias;
  int mode = problem.mode;
  float alpha2 = problem.alpha2;
  int pq_size = problem.pq_size;
  int k_count = problem.k_count;
  long long total_value = epilogue_total;

  void* kernel_params[] = {
      ParamPtr(&y_ptr),
      ParamPtr(&z_ptr),
      ParamPtr(&bias_ptr),
      ParamPtr(&mode),
      ParamPtr(&alpha2),
      ParamPtr(&pq_size),
      ParamPtr(&k_count),
      ParamPtr(&total_value)};

  rc = api.launch_kernel(functions.epilogue, grid_x, 1, 1, kBlockX, 1, 1, 0,
                         reinterpret_cast<CUstream>(stream), kernel_params,
                         nullptr);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  LaunchCounter().fetch_add(1, std::memory_order_relaxed);
  return 0;
}

uint64_t C1ConvLaunchCount() {
  return LaunchCounter().load(std::memory_order_relaxed);
}

}  // namespace kernels
}  // namespace opencuda
