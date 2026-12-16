// OpenCuda · 自写内核 · cuDNN 批 B2 transform 族 —— 主机侧启动器（CUDA 驱动 API）
//
// 任务：T-cudnn-v1-b2-transform · SA-0140
//
// 三条硬约束与 b1_smallops_launcher.cc 同源（驱动 API / 当前上下文 / 模块按
// 上下文缓存），逐条理由见那边的文件头。本启动器**没有**缓冲区缓存 ——
// B2 三个算子的输入/输出全部由调用方给定（im2col 的 colBuffer 是官方符号的
// 入参，transform 的 x/y 是框架张量）。

#include "kernels/b2_transform_launcher.h"

#include <cuda.h>  // 只取**类型与枚举**；下面一个驱动函数都不直接调用

#include <dlfcn.h>

#include <atomic>
#include <mutex>
#include <string>
#include <unordered_map>

#include "b2_transform_kernel_ptx.h"  // 由 tools/kernels/ptx_to_header.py 自动生成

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
    CUresult rc = api.module_load_data(&entry.module, kb2_transform_kernel_ptx);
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

// 取当前上下文；无上下文 → kB2NoContext。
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
    return kB2NoContext;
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

}  // namespace

// ── cudnnIm2Col（legacy 布局）────────────────────────────────────────────────
int LaunchB2Im2ColLegacy(const B2Im2ColProblem& p, void* stream) {
  CUcontext ctx = nullptr;
  int rc = CurrentContext(&ctx);
  if (rc != 0) return rc;
  if (p.x == nullptr || p.col == nullptr || p.c_count <= 0 || p.h_size <= 0 ||
      p.w_size <= 0 || p.r_size <= 0 || p.s_size <= 0 || p.p_size <= 0 ||
      p.q_size <= 0 || p.npq <= 0 ||
      (p.element_size != 2 && p.element_size != 4 && p.element_size != 8)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  // total = J·npq（J = C·R·S）—— 64 位（极端形状防御）。
  long long total =
      static_cast<long long>(p.c_count) * p.r_size * p.s_size * p.npq;
  if (total <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  void* params[] = {ParamPtr((const void**)&p.x), ParamPtr(&p.col),
                    ParamPtr((int*)&p.element_size),
                    ParamPtr((int*)&p.c_count), ParamPtr((int*)&p.h_size),
                    ParamPtr((int*)&p.w_size), ParamPtr((int*)&p.r_size),
                    ParamPtr((int*)&p.s_size), ParamPtr((int*)&p.p_size),
                    ParamPtr((int*)&p.q_size), ParamPtr((int*)&p.stride_h),
                    ParamPtr((int*)&p.stride_w), ParamPtr((int*)&p.pad_h),
                    ParamPtr((int*)&p.pad_w),
                    ParamPtr((int*)&p.dilation_h),
                    ParamPtr((int*)&p.dilation_w), ParamPtr((long long*)&p.npq),
                    ParamPtr(&total)};
  return LaunchOne("b2_im2col_legacy_kernel", GridFor(total), kBlockX, ctx,
                   reinterpret_cast<CUstream>(stream), params);
}

// ── cudnnTransformTensor / cudnnTransformTensorEx(NCHW) · elementwise ────────
int LaunchB2TransformElem(const B2TransformElemProblem& p, void* stream) {
  CUcontext ctx = nullptr;
  int rc = CurrentContext(&ctx);
  if (rc != 0) return rc;
  if (p.x == nullptr || p.y == nullptr || p.total <= 0 ||
      (p.dtype != 0 && p.dtype != 1 && p.dtype != 2 && p.dtype != 9)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  void* params[] = {ParamPtr((const void**)&p.x), ParamPtr(&p.y),
                    ParamPtr((int*)&p.dtype), ParamPtr((float*)&p.alpha_f),
                    ParamPtr((double*)&p.alpha_d),
                    ParamPtr((float*)&p.beta_f),
                    ParamPtr((double*)&p.beta_d),
                    ParamPtr((long long*)&p.total)};
  return LaunchOne("b2_transform_elem_kernel", GridFor(p.total), kBlockX, ctx,
                   reinterpret_cast<CUstream>(stream), params);
}

// ── cudnnTransformTensorEx(NHWC, rank-4) · NCHW→NHWC 布局转换 ────────────────
int LaunchB2TransformNhwc(const B2TransformNhwcProblem& p, void* stream) {
  CUcontext ctx = nullptr;
  int rc = CurrentContext(&ctx);
  if (rc != 0) return rc;
  if (p.x == nullptr || p.y == nullptr || p.total <= 0 || p.n_count <= 0 ||
      p.c_count <= 0 || p.h_size <= 0 || p.w_size <= 0 ||
      (p.dtype != 0 && p.dtype != 1 && p.dtype != 2 && p.dtype != 9)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  void* params[] = {ParamPtr((const void**)&p.x), ParamPtr(&p.y),
                    ParamPtr((int*)&p.dtype), ParamPtr((float*)&p.alpha_f),
                    ParamPtr((double*)&p.alpha_d),
                    ParamPtr((float*)&p.beta_f),
                    ParamPtr((double*)&p.beta_d),
                    ParamPtr((int*)&p.n_count), ParamPtr((int*)&p.c_count),
                    ParamPtr((int*)&p.h_size), ParamPtr((int*)&p.w_size),
                    ParamPtr((long long*)&p.total)};
  return LaunchOne("b2_transform_nhwc_kernel", GridFor(p.total), kBlockX, ctx,
                   reinterpret_cast<CUstream>(stream), params);
}

uint64_t B2TransformLaunchCount() {
  return LaunchCounter().load(std::memory_order_relaxed);
}

}  // namespace kernels
}  // namespace opencuda