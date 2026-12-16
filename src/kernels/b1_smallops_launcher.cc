// OpenCuda · 自写内核 · cuDNN 批 B1 小算子 —— 主机侧启动器（CUDA 驱动 API）
//
// 任务：T-cudnn-v1-b1-smallops · SA-0139
//
// 三条硬约束与 bn_inference_launcher.cc 同源（驱动 API / 当前上下文 / 模块按
// 上下文缓存），逐条理由见那边的文件头。本启动器**没有**缓冲区缓存 ——
// B1 小算子要么纯 elementwise（输入/输出都由框架给），要么（reducetensor）
// workspace 由调用方提供（准入面已核对尺寸）。

#include "kernels/b1_smallops_launcher.h"

#include <cuda.h>  // 只取**类型与枚举**；下面一个驱动函数都不直接调用

#include <dlfcn.h>

#include <atomic>
#include <mutex>
#include <string>
#include <unordered_map>

#include "b1_smallops_kernel_ptx.h"  // 由 tools/kernels/ptx_to_header.py 自动生成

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

// ── 按上下文缓存的模块（含函数句柄表）───────────────────────────────────────
struct ModuleEntry {
  CUmodule module = nullptr;
  std::unordered_map<std::string, CUfunction> funcs;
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

// 取（并缓存）一个内核函数句柄。
CUresult ResolveFunction(const DriverApi& api, CUcontext context,
                         const char* name, CUfunction* out) {
  std::lock_guard<std::mutex> guard(ModuleMutex());
  auto& cache = ModuleCache();
  auto it = cache.find(context);
  if (it == cache.end()) {
    ModuleEntry entry;
    CUresult rc = api.module_load_data(&entry.module, kb1_smallops_kernel_ptx);
    if (rc != CUDA_SUCCESS) {
      return rc;
    }
    it = cache.emplace(context, std::move(entry)).first;
  }
  ModuleEntry& entry = it->second;
  auto fit = entry.funcs.find(name);
  if (fit != entry.funcs.end()) {
    *out = fit->second;
    return CUDA_SUCCESS;
  }
  CUfunction fn = nullptr;
  CUresult rc = api.module_get_function(&fn, entry.module, name);
  if (rc != CUDA_SUCCESS) {
    return rc;
  }
  entry.funcs.emplace(name, fn);
  *out = fn;
  return CUDA_SUCCESS;
}

// 通用启动：解析函数 → cuLaunchKernel。grid/block 由调用方算好。
int LaunchOne(const char* name, unsigned int grid_x, unsigned int block_x,
              CUcontext context, CUstream stream, void** kernel_params) {
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    return CUDA_ERROR_NOT_INITIALIZED;
  }
  CUfunction fn = nullptr;
  CUresult rc = ResolveFunction(api, context, name, &fn);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  rc = api.launch_kernel(fn, grid_x, 1, 1, block_x, 1, 1, 0, stream,
                         kernel_params, nullptr);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  LaunchCounter().fetch_add(1, std::memory_order_relaxed);
  return 0;
}

// 取当前上下文；无上下文 → kSB1NoContext。
int CurrentContext(CUcontext* ctx) {
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    return CUDA_ERROR_NOT_INITIALIZED;
  }
  CUresult rc = api.ctx_get_current(ctx);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  if (*ctx == nullptr) {
    return kSB1NoContext;
  }
  return 0;
}

constexpr unsigned int kBlockX = 256;

unsigned int GridFor(long long total) {
  if (total <= 0) return 1;
  const long long g = (total + kBlockX - 1) / kBlockX;
  // grid.x 上限 2^31-1；超出则封顶（内核 grid-stride 覆盖剩余）。
  return g > 2147483647LL ? 2147483647u : static_cast<unsigned int>(g);
}

// dtype → 是否走 f64 内核。
inline bool IsDouble(int dtype) { return dtype == 1; }  // CUDNN_DATA_DOUBLE

}  // namespace

// ── softmax 前向 ─────────────────────────────────────────────────────────────
int LaunchB1SoftmaxForward(const B1SoftmaxProblem& p, void* stream) {
  CUcontext ctx = nullptr;
  int rc = CurrentContext(&ctx);
  if (rc != 0) return rc;
  if (p.x == nullptr || p.out == nullptr || p.N <= 0 || p.C <= 0 ||
      p.HW <= 0 || p.num_groups <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const char* name = IsDouble(p.dtype) ? "b1_softmax_forward_f64"
                                       : "b1_softmax_forward_f32";
  void* params[] = {ParamPtr((const void**)&p.x), ParamPtr(&p.out),
                    ParamPtr((int*)&p.dtype), ParamPtr((int*)&p.N),
                    ParamPtr((int*)&p.C), ParamPtr((long long*)&p.HW),
                    ParamPtr((int*)&p.mode), ParamPtr((int*)&p.algo),
                    ParamPtr((int*)&p.num_groups)};
  return LaunchOne(name, static_cast<unsigned int>(p.num_groups), kBlockX, ctx,
                   reinterpret_cast<CUstream>(stream), params);
}

// ── softmax 反向 ─────────────────────────────────────────────────────────────
int LaunchB1SoftmaxBackward(const B1SoftmaxProblem& p, void* stream) {
  CUcontext ctx = nullptr;
  int rc = CurrentContext(&ctx);
  if (rc != 0) return rc;
  if (p.y == nullptr || p.dy == nullptr || p.out == nullptr || p.N <= 0 ||
      p.C <= 0 || p.HW <= 0 || p.num_groups <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const char* name = IsDouble(p.dtype) ? "b1_softmax_backward_f64"
                                       : "b1_softmax_backward_f32";
  void* params[] = {ParamPtr((const void**)&p.y), ParamPtr((const void**)&p.dy),
                    ParamPtr(&p.out), ParamPtr((int*)&p.dtype),
                    ParamPtr((int*)&p.N), ParamPtr((int*)&p.C),
                    ParamPtr((long long*)&p.HW), ParamPtr((int*)&p.mode),
                    ParamPtr((int*)&p.algo), ParamPtr((int*)&p.num_groups)};
  return LaunchOne(name, static_cast<unsigned int>(p.num_groups), kBlockX, ctx,
                   reinterpret_cast<CUstream>(stream), params);
}

// ── activation 前向 ──────────────────────────────────────────────────────────
int LaunchB1ActivationForward(const B1ActFwdProblem& p, void* stream) {
  CUcontext ctx = nullptr;
  int rc = CurrentContext(&ctx);
  if (rc != 0) return rc;
  if (p.x == nullptr || p.y == nullptr || p.total <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const bool dbl = IsDouble(p.dtype);
  const char* name = dbl ? "b1_activation_forward_f64"
                         : "b1_activation_forward_f32";
  const float coef_f = static_cast<float>(p.coef);
  const float sbeta_f = static_cast<float>(p.sbeta);
  void* params[] = {ParamPtr((const void**)&p.x), ParamPtr(&p.y),
                    ParamPtr((int*)&p.dtype), ParamPtr((int*)&p.mode),
                    ParamPtr((int*)&p.nanopt),
                    dbl ? ParamPtr((double*)&p.coef)
                        : ParamPtr((const float*)&coef_f),
                    dbl ? ParamPtr((double*)&p.sbeta)
                        : ParamPtr((const float*)&sbeta_f),
                    ParamPtr((long long*)&p.total)};
  return LaunchOne(name, GridFor(p.total), kBlockX, ctx,
                   reinterpret_cast<CUstream>(stream), params);
}

// ── activation 反向 ──────────────────────────────────────────────────────────
int LaunchB1ActivationBackward(const B1ActBwdProblem& p, void* stream) {
  CUcontext ctx = nullptr;
  int rc = CurrentContext(&ctx);
  if (rc != 0) return rc;
  if (p.dy == nullptr || p.x == nullptr || p.dx == nullptr || p.total <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const bool dbl = IsDouble(p.dtype);
  const char* name = dbl ? "b1_activation_backward_f64"
                         : "b1_activation_backward_f32";
  const float coef_f = static_cast<float>(p.coef);
  const float sbeta_f = static_cast<float>(p.sbeta);
  void* params[] = {ParamPtr((const void**)&p.dy), ParamPtr((const void**)&p.x),
                    ParamPtr(&p.dx), ParamPtr((int*)&p.dtype),
                    ParamPtr((int*)&p.mode),
                    dbl ? ParamPtr((double*)&p.coef)
                        : ParamPtr((const float*)&coef_f),
                    dbl ? ParamPtr((double*)&p.sbeta)
                        : ParamPtr((const float*)&sbeta_f),
                    ParamPtr((long long*)&p.total)};
  return LaunchOne(name, GridFor(p.total), kBlockX, ctx,
                   reinterpret_cast<CUstream>(stream), params);
}

// ── optensor ─────────────────────────────────────────────────────────────────
int LaunchB1OpTensor(const B1OpTensorProblem& p, void* stream) {
  CUcontext ctx = nullptr;
  int rc = CurrentContext(&ctx);
  if (rc != 0) return rc;
  if (p.A == nullptr || p.B == nullptr || p.C == nullptr || p.total <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const char* name = IsDouble(p.dtype) ? "b1_optensor_f64" : "b1_optensor_f32";
  void* params[] = {ParamPtr((const void**)&p.A), ParamPtr((const void**)&p.B),
                    ParamPtr(&p.C), ParamPtr((int*)&p.dtype),
                    ParamPtr((int*)&p.op), ParamPtr((int*)&p.nanopt),
                    ParamPtr((long long*)&p.total)};
  return LaunchOne(name, GridFor(p.total), kBlockX, ctx,
                   reinterpret_cast<CUstream>(stream), params);
}

// ── reducetensor ─────────────────────────────────────────────────────────────
int LaunchB1ReduceTensor(const B1ReduceProblem& p, void* stream) {
  CUcontext ctx = nullptr;
  int rc = CurrentContext(&ctx);
  if (rc != 0) return rc;
  if (p.A == nullptr || p.C == nullptr || p.total_out <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const char* name =
      IsDouble(p.dtype) ? "b1_reducetensor_f64" : "b1_reducetensor_f32";
  void* params[] = {ParamPtr((const void**)&p.A), ParamPtr(&p.C),
                    ParamPtr((int*)&p.dtype), ParamPtr((int*)&p.op),
                    ParamPtr((int*)&p.nanopt), ParamPtr((b1::B1ReduceGeom*)&p.geom),
                    ParamPtr((long long*)&p.total_out)};
  return LaunchOne(name, GridFor(p.total_out), kBlockX, ctx,
                   reinterpret_cast<CUstream>(stream), params);
}

// ── addtensor ────────────────────────────────────────────────────────────────
int LaunchB1AddTensor(const B1AddProblem& p, void* stream) {
  CUcontext ctx = nullptr;
  int rc = CurrentContext(&ctx);
  if (rc != 0) return rc;
  if (p.A == nullptr || p.C == nullptr || p.total_out <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const char* name = IsDouble(p.dtype) ? "b1_addtensor_f64" : "b1_addtensor_f32";
  void* params[] = {ParamPtr((const void**)&p.A), ParamPtr(&p.C),
                    ParamPtr((int*)&p.dtype), ParamPtr((b1::B1AddGeom*)&p.geom),
                    ParamPtr((long long*)&p.total_out)};
  return LaunchOne(name, GridFor(p.total_out), kBlockX, ctx,
                   reinterpret_cast<CUstream>(stream), params);
}

// ── scaletensor ──────────────────────────────────────────────────────────────
int LaunchB1ScaleTensor(const B1ScaleProblem& p, void* stream) {
  CUcontext ctx = nullptr;
  int rc = CurrentContext(&ctx);
  if (rc != 0) return rc;
  if (p.y == nullptr || p.total <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const bool dbl = IsDouble(p.dtype);
  const char* name = dbl ? "b1_scaletensor_f64" : "b1_scaletensor_f32";
  const float alpha_f = static_cast<float>(p.alpha);
  void* params[] = {ParamPtr(&p.y), ParamPtr((int*)&p.dtype),
                    dbl ? ParamPtr((double*)&p.alpha)
                        : ParamPtr((const float*)&alpha_f),
                    ParamPtr((long long*)&p.total)};
  return LaunchOne(name, GridFor(p.total), kBlockX, ctx,
                   reinterpret_cast<CUstream>(stream), params);
}

uint64_t B1SmallopsLaunchCount() {
  return LaunchCounter().load(std::memory_order_relaxed);
}

}  // namespace kernels
}  // namespace opencuda
