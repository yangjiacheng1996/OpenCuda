// OpenCuda · 自写内核 · spmv/spr/spr2 对称 packed 族的主机侧启动器
// （CUDA 驱动 API · SA-0135）
//
// 机制与 tpsv_tbsv_launcher.cc **完全同款**（三条硬约束、按上下文缓存模块、错误
// 绝不吞掉 —— 理由见那个文件的头注释，此处不重复）。差异：
//
//   * 加载的 PTX 是 spmv_spr_kernel.cu（**6 个入口**：spmv_{f32,f64} +
//     spr_{f32,f64} + spr2_{f32,f64}），一个模块里取全部 6 个函数；
//   * **仅 2 类型**（kF32/kF64 —— 本族仅实数）；
//   * **alpha/beta host 指针按值解引用传内核**（symmhemm_launcher 同款）：family
//     层准入已确认 pointer mode == HOST / v1 传值栈地址；DEVICE → family 转发；
//   * **grid 配置两套**：spmv = grid-stride 一输出元素一线程（blocks =
//     min(ceil(n/256), 65535)，block=256 —— symmhemm 同款 GridConfig）；
//     spr/spr2 = column-per-block（grid=n，block=256 —— update_rankk 同款）。

#include "kernels/spmv_spr_launcher.h"

#include <cuda.h>  // 只取**类型与枚举**；下面一个驱动函数都不直接调用

#include <dlfcn.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "spmv_spr_kernel_ptx.h"  // 由 tools/kernels/ptx_to_header.py 自动生成
#include "kernels/gemm_launcher.h"  // kGemmNoContext

namespace opencuda {
namespace kernels {
namespace {

// ── 驱动函数的函数指针类型（tpsv_tbsv_launcher.cc 同款：自己写 + 字符串 dlsym）──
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

// ── 按上下文缓存的模块（一个模块里放 6 个函数）──────────────────────────────────
struct KernelFunctions {
  CUfunction spmv[2] = {};
  CUfunction spr[2] = {};
  CUfunction spr2[2] = {};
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

// 取（并在必要时加载）当前上下文里的模块与全部 6 个内核函数。
CUresult ResolveKernelFunctions(const DriverApi& api, CUcontext context, KernelFunctions* out) {
  std::lock_guard<std::mutex> guard(ModuleMutex());
  auto& cache = ModuleCache();
  const auto it = cache.find(context);
  if (it != cache.end()) {
    *out = it->second.functions;
    return CUDA_SUCCESS;
  }

  ModuleEntry entry;
  CUresult rc = api.module_load_data(&entry.module, kspmv_spr_kernel_ptx);
  if (rc != CUDA_SUCCESS) {
    return rc;
  }
  // 6 个入口；任一取不到 → 卸载模块并原样返回。
  static const char* const kNames[6] = {
      "spmv_f32", "spmv_f64", "spr_f32", "spr_f64", "spr2_f32", "spr2_f64",
  };
  CUfunction* const kSlots[6] = {
      &entry.functions.spmv[0],  &entry.functions.spmv[1],
      &entry.functions.spr[0],   &entry.functions.spr[1],
      &entry.functions.spr2[0],  &entry.functions.spr2[1],
  };
  for (int i = 0; i < 6; ++i) {
    rc = api.module_get_function(kSlots[i], entry.module, kNames[i]);
    if (rc != CUDA_SUCCESS) {
      api.module_unload(entry.module);
      return rc;
    }
  }
  cache.emplace(context, entry);
  *out = entry.functions;
  return CUDA_SUCCESS;
}

// grid-stride 发射配置（spmv 用）：blocks = min(ceil(count/256), 65535)，block=256。
void GridConfig(int count, unsigned* grid_x) {
  const int per_block = 256;
  int64_t blocks = (static_cast<int64_t>(count > 0 ? count : 1) + per_block - 1) / per_block;
  if (blocks < 1) blocks = 1;
  if (blocks > 65535) blocks = 65535;
  *grid_x = static_cast<unsigned>(blocks);
}

// 发射尾（stream 透传）。
int ApiLaunch(CUfunction function, unsigned grid_x, unsigned block_x, CUstream stream,
              void** kernel_params) {
  const DriverApi& api = GetDriverApi();
  return static_cast<int>(api.launch_kernel(function, grid_x, 1u, 1u, block_x, 1u, 1u, 0, stream,
                                            kernel_params, nullptr));
}

}  // namespace

int LaunchSpmv(SpmvSprType type, const SpmvProblem& problem) {
  const int ti = static_cast<int>(type);
  if (ti < 0 || ti > 1) {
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
  CUfunction function = functions.spmv[static_cast<size_t>(ti)];
  CUstream stream = reinterpret_cast<CUstream>(problem.stream);

  // ── 组装内核参数（顺序与内核形参逐字一致：ap, x, y, n, uplo, alpha, beta）──
  // alpha/beta：host 指针按值解引用（准入已确认 HOST 模式 / v1 栈地址）。
  if (ti == 0) {
    const float alpha = *static_cast<const float*>(problem.alpha);
    const float beta = *static_cast<const float*>(problem.beta);
    const void* ap_ptr = problem.ap;
    const void* x_ptr = problem.x;
    void* y_ptr = problem.y;
    int n = problem.n;
    int uplo = problem.uplo;
    void* kernel_params[] = {ParamPtr(&ap_ptr), ParamPtr(&x_ptr), ParamPtr(&y_ptr),
                             ParamPtr(&n),      ParamPtr(&uplo),  ParamPtr(&alpha),
                             ParamPtr(&beta)};
    unsigned grid_x = 1;
    GridConfig(n, &grid_x);  // 一输出元素一线程 grid-stride
    return ApiLaunch(function, grid_x, 256u, stream, kernel_params);
  }
  const double alpha = *static_cast<const double*>(problem.alpha);
  const double beta = *static_cast<const double*>(problem.beta);
  const void* ap_ptr = problem.ap;
  const void* x_ptr = problem.x;
  void* y_ptr = problem.y;
  int n = problem.n;
  int uplo = problem.uplo;
  void* kernel_params[] = {ParamPtr(&ap_ptr), ParamPtr(&x_ptr), ParamPtr(&y_ptr),
                           ParamPtr(&n),      ParamPtr(&uplo),  ParamPtr(&alpha),
                           ParamPtr(&beta)};
  unsigned grid_x = 1;
  GridConfig(n, &grid_x);
  return ApiLaunch(function, grid_x, 256u, stream, kernel_params);
}

int LaunchSpr(SpmvSprType type, const SprProblem& problem) {
  const int ti = static_cast<int>(type);
  if (ti < 0 || ti > 1) {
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
  CUfunction function = functions.spr[static_cast<size_t>(ti)];
  CUstream stream = reinterpret_cast<CUstream>(problem.stream);

  // ── 组装内核参数（顺序：ap, x, n, uplo, alpha）—— 无 beta（签名实核）──
  if (ti == 0) {
    const float alpha = *static_cast<const float*>(problem.alpha);
    void* ap_ptr = problem.ap;
    const void* x_ptr = problem.x;
    int n = problem.n;
    int uplo = problem.uplo;
    void* kernel_params[] = {ParamPtr(&ap_ptr), ParamPtr(&x_ptr), ParamPtr(&n),
                             ParamPtr(&uplo),   ParamPtr(&alpha)};
    // column-per-block：grid = n（准入保证 n ≤ INT32_MAX）。
    return ApiLaunch(function, static_cast<unsigned>(n), 256u, stream, kernel_params);
  }
  const double alpha = *static_cast<const double*>(problem.alpha);
  void* ap_ptr = problem.ap;
  const void* x_ptr = problem.x;
  int n = problem.n;
  int uplo = problem.uplo;
  void* kernel_params[] = {ParamPtr(&ap_ptr), ParamPtr(&x_ptr), ParamPtr(&n),
                           ParamPtr(&uplo),   ParamPtr(&alpha)};
  return ApiLaunch(function, static_cast<unsigned>(n), 256u, stream, kernel_params);
}

int LaunchSpr2(SpmvSprType type, const Spr2Problem& problem) {
  const int ti = static_cast<int>(type);
  if (ti < 0 || ti > 1) {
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
  CUfunction function = functions.spr2[static_cast<size_t>(ti)];
  CUstream stream = reinterpret_cast<CUstream>(problem.stream);

  // ── 组装内核参数（顺序：ap, x, y, n, uplo, alpha）──
  if (ti == 0) {
    const float alpha = *static_cast<const float*>(problem.alpha);
    void* ap_ptr = problem.ap;
    const void* x_ptr = problem.x;
    const void* y_ptr = problem.y;
    int n = problem.n;
    int uplo = problem.uplo;
    void* kernel_params[] = {ParamPtr(&ap_ptr), ParamPtr(&x_ptr), ParamPtr(&y_ptr),
                             ParamPtr(&n),      ParamPtr(&uplo),  ParamPtr(&alpha)};
    return ApiLaunch(function, static_cast<unsigned>(n), 256u, stream, kernel_params);
  }
  const double alpha = *static_cast<const double*>(problem.alpha);
  void* ap_ptr = problem.ap;
  const void* x_ptr = problem.x;
  const void* y_ptr = problem.y;
  int n = problem.n;
  int uplo = problem.uplo;
  void* kernel_params[] = {ParamPtr(&ap_ptr), ParamPtr(&x_ptr), ParamPtr(&y_ptr),
                           ParamPtr(&n),      ParamPtr(&uplo),  ParamPtr(&alpha)};
  return ApiLaunch(function, static_cast<unsigned>(n), 256u, stream, kernel_params);
}

}  // namespace kernels
}  // namespace opencuda
