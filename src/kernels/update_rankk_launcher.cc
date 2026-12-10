// OpenCuda · 自写内核 · rank-k update 族的主机侧启动器（CUDA 驱动 API · SA-0121）
//
// 机制与 matvec_std_launcher.cc **完全同款**（三条硬约束、按上下文缓存模块、错误
// 绝不吞掉 —— 理由见那个文件的头注释，此处不重复）。差异：
//
//   * 加载的 PTX 是 update_rankk_kernel.cu（16 个入口：ger ×4 + syr ×4 +
//     syr2 ×4 + hpr ×2 + hpr2 ×2），一个模块里取**全部 16 个**函数；
//   * grid：ger = ceil(m*n/256)（grid-stride）；syr/syr2/hpr/hpr2 = n
//     （column-per-block）；block = 256（与内核一致）；
//   * alpha 是**主机指针**（指针模式 HOST / v1 栈局部 —— 准入保证），启动器内
//     按类型解引用后传值进内核（matvec_std_launcher.cc 同款）。hpr 的 alpha 是
//     **实数**（float*/double*）；hpr2 的是复数。

#include "kernels/update_rankk_launcher.h"

#include <cuda.h>  // 只取**类型与枚举**；下面一个驱动函数都不直接调用
#include <cuComplex.h>  // cuComplex / cuDoubleComplex（alpha 解引用的目标类型）

#include <dlfcn.h>

#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "update_rankk_kernel_ptx.h"  // 由 tools/kernels/ptx_to_header.py 自动生成
#include "kernels/gemm_launcher.h"  // kGemmNoContext

namespace opencuda {
namespace kernels {
namespace {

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

// 按上下文缓存的模块（一个模块里放 16 个函数）
struct KernelFunctions {
  CUfunction ger[4] = {};
  CUfunction syr[4] = {};
  CUfunction syr2[4] = {};
  CUfunction hpr[2] = {};
  CUfunction hpr2[2] = {};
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

constexpr unsigned int kUpdateBlockThreads = 256;

template <typename T>
inline void* ParamPtr(T* value) {
  return const_cast<void*>(static_cast<const void*>(value));
}

CUresult ResolveKernelFunctions(const DriverApi& api, CUcontext context, KernelFunctions* out) {
  std::lock_guard<std::mutex> guard(ModuleMutex());
  auto& cache = ModuleCache();
  const auto it = cache.find(context);
  if (it != cache.end()) {
    *out = it->second.functions;
    return CUDA_SUCCESS;
  }

  ModuleEntry entry;
  CUresult rc = api.module_load_data(&entry.module, kupdate_rankk_kernel_ptx);
  if (rc != CUDA_SUCCESS) {
    return rc;
  }
  static const char* const kNames[16] = {
      "upd_ger_f32", "upd_ger_f64", "upd_ger_c32", "upd_ger_z64",
      "upd_syr_f32", "upd_syr_f64", "upd_syr_c32", "upd_syr_z64",
      "upd_syr2_f32", "upd_syr2_f64", "upd_syr2_c32", "upd_syr2_z64",
      "upd_hpr_c32", "upd_hpr_z64",
      "upd_hpr2_c32", "upd_hpr2_z64",
  };
  CUfunction* const kSlots[16] = {
      &entry.functions.ger[0], &entry.functions.ger[1], &entry.functions.ger[2],
      &entry.functions.ger[3], &entry.functions.syr[0], &entry.functions.syr[1],
      &entry.functions.syr[2], &entry.functions.syr[3], &entry.functions.syr2[0],
      &entry.functions.syr2[1], &entry.functions.syr2[2], &entry.functions.syr2[3],
      &entry.functions.hpr[0], &entry.functions.hpr[1], &entry.functions.hpr2[0],
      &entry.functions.hpr2[1],
  };
  for (int i = 0; i < 16; ++i) {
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

}  // namespace

int LaunchUpdateGer(int type, const UpdateGerProblem& problem) {
  const int ti = type;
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
  CUfunction function = functions.ger[static_cast<size_t>(ti)];

  // 形参顺序与内核逐字一致：a, x, y, m, n, lda, variant, alpha
  void* a_ptr = problem.a;
  const void* x_ptr = problem.x;
  const void* y_ptr = problem.y;
  int m = problem.m;
  int n = problem.n;
  int lda = problem.lda;
  int variant = problem.variant;
  const int total = m * n;
  const unsigned int grid_x =
      (total > 0) ? static_cast<unsigned int>((total + 255) / 256) : 1u;
  switch (type) {
    case 0: {
      float alpha = *static_cast<const float*>(problem.alpha);
      void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&x_ptr), ParamPtr(&y_ptr), ParamPtr(&m),
                               ParamPtr(&n),     ParamPtr(&lda),   ParamPtr(&variant),
                               ParamPtr(&alpha)};
      return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kUpdateBlockThreads, 1, 1,
                                                0, reinterpret_cast<CUstream>(problem.stream),
                                                kernel_params, nullptr));
    }
    case 1: {
      double alpha = *static_cast<const double*>(problem.alpha);
      void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&x_ptr), ParamPtr(&y_ptr), ParamPtr(&m),
                               ParamPtr(&n),     ParamPtr(&lda),   ParamPtr(&variant),
                               ParamPtr(&alpha)};
      return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kUpdateBlockThreads, 1, 1,
                                                0, reinterpret_cast<CUstream>(problem.stream),
                                                kernel_params, nullptr));
    }
    case 2: {
      cuComplex alpha = *static_cast<const cuComplex*>(problem.alpha);
      void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&x_ptr), ParamPtr(&y_ptr), ParamPtr(&m),
                               ParamPtr(&n),     ParamPtr(&lda),   ParamPtr(&variant),
                               ParamPtr(&alpha)};
      return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kUpdateBlockThreads, 1, 1,
                                                0, reinterpret_cast<CUstream>(problem.stream),
                                                kernel_params, nullptr));
    }
    default: {  // 3
      cuDoubleComplex alpha = *static_cast<const cuDoubleComplex*>(problem.alpha);
      void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&x_ptr), ParamPtr(&y_ptr), ParamPtr(&m),
                               ParamPtr(&n),     ParamPtr(&lda),   ParamPtr(&variant),
                               ParamPtr(&alpha)};
      return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kUpdateBlockThreads, 1, 1,
                                                0, reinterpret_cast<CUstream>(problem.stream),
                                                kernel_params, nullptr));
    }
  }
}

int LaunchUpdateSyr(int type, const UpdateSyrProblem& problem) {
  const int ti = type;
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
  CUfunction function = functions.syr[static_cast<size_t>(ti)];

  // 形参：a, x, n, lda, uplo, alpha。grid = n（column-per-block）
  void* a_ptr = problem.a;
  const void* x_ptr = problem.x;
  int n = problem.n;
  int lda = problem.lda;
  int uplo = problem.uplo;
  const unsigned int grid_x = (n > 0) ? static_cast<unsigned int>(n) : 1u;
  switch (type) {
    case 0: {
      float alpha = *static_cast<const float*>(problem.alpha);
      void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&x_ptr), ParamPtr(&n), ParamPtr(&lda),
                               ParamPtr(&uplo),  ParamPtr(&alpha)};
      return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kUpdateBlockThreads, 1, 1,
                                                0, reinterpret_cast<CUstream>(problem.stream),
                                                kernel_params, nullptr));
    }
    case 1: {
      double alpha = *static_cast<const double*>(problem.alpha);
      void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&x_ptr), ParamPtr(&n), ParamPtr(&lda),
                               ParamPtr(&uplo),  ParamPtr(&alpha)};
      return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kUpdateBlockThreads, 1, 1,
                                                0, reinterpret_cast<CUstream>(problem.stream),
                                                kernel_params, nullptr));
    }
    case 2: {
      cuComplex alpha = *static_cast<const cuComplex*>(problem.alpha);
      void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&x_ptr), ParamPtr(&n), ParamPtr(&lda),
                               ParamPtr(&uplo),  ParamPtr(&alpha)};
      return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kUpdateBlockThreads, 1, 1,
                                                0, reinterpret_cast<CUstream>(problem.stream),
                                                kernel_params, nullptr));
    }
    default: {  // 3
      cuDoubleComplex alpha = *static_cast<const cuDoubleComplex*>(problem.alpha);
      void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&x_ptr), ParamPtr(&n), ParamPtr(&lda),
                               ParamPtr(&uplo),  ParamPtr(&alpha)};
      return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kUpdateBlockThreads, 1, 1,
                                                0, reinterpret_cast<CUstream>(problem.stream),
                                                kernel_params, nullptr));
    }
  }
}

int LaunchUpdateSyr2(int type, const UpdateSyr2Problem& problem) {
  const int ti = type;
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
  CUfunction function = functions.syr2[static_cast<size_t>(ti)];

  // 形参：a, x, y, n, lda, uplo, alpha。grid = n
  void* a_ptr = problem.a;
  const void* x_ptr = problem.x;
  const void* y_ptr = problem.y;
  int n = problem.n;
  int lda = problem.lda;
  int uplo = problem.uplo;
  const unsigned int grid_x = (n > 0) ? static_cast<unsigned int>(n) : 1u;
  switch (type) {
    case 0: {
      float alpha = *static_cast<const float*>(problem.alpha);
      void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&x_ptr), ParamPtr(&y_ptr), ParamPtr(&n),
                               ParamPtr(&lda),   ParamPtr(&uplo),   ParamPtr(&alpha)};
      return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kUpdateBlockThreads, 1, 1,
                                                0, reinterpret_cast<CUstream>(problem.stream),
                                                kernel_params, nullptr));
    }
    case 1: {
      double alpha = *static_cast<const double*>(problem.alpha);
      void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&x_ptr), ParamPtr(&y_ptr), ParamPtr(&n),
                               ParamPtr(&lda),   ParamPtr(&uplo),   ParamPtr(&alpha)};
      return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kUpdateBlockThreads, 1, 1,
                                                0, reinterpret_cast<CUstream>(problem.stream),
                                                kernel_params, nullptr));
    }
    case 2: {
      cuComplex alpha = *static_cast<const cuComplex*>(problem.alpha);
      void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&x_ptr), ParamPtr(&y_ptr), ParamPtr(&n),
                               ParamPtr(&lda),   ParamPtr(&uplo),   ParamPtr(&alpha)};
      return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kUpdateBlockThreads, 1, 1,
                                                0, reinterpret_cast<CUstream>(problem.stream),
                                                kernel_params, nullptr));
    }
    default: {  // 3
      cuDoubleComplex alpha = *static_cast<const cuDoubleComplex*>(problem.alpha);
      void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&x_ptr), ParamPtr(&y_ptr), ParamPtr(&n),
                               ParamPtr(&lda),   ParamPtr(&uplo),   ParamPtr(&alpha)};
      return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kUpdateBlockThreads, 1, 1,
                                                0, reinterpret_cast<CUstream>(problem.stream),
                                                kernel_params, nullptr));
    }
  }
}

int LaunchUpdateHpr(int packed_type, const UpdateHprProblem& problem) {
  const int ti = packed_type;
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
  CUfunction function = functions.hpr[static_cast<size_t>(ti)];

  // 形参：ap, x, n, uplo, alpha（实数）。grid = n
  void* ap_ptr = problem.ap;
  const void* x_ptr = problem.x;
  int n = problem.n;
  int uplo = problem.uplo;
  const unsigned int grid_x = (n > 0) ? static_cast<unsigned int>(n) : 1u;
  if (ti == 0) {
    float alpha = *static_cast<const float*>(problem.alpha);
    void* kernel_params[] = {ParamPtr(&ap_ptr), ParamPtr(&x_ptr), ParamPtr(&n), ParamPtr(&uplo),
                             ParamPtr(&alpha)};
    return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kUpdateBlockThreads, 1, 1,
                                              0, reinterpret_cast<CUstream>(problem.stream),
                                              kernel_params, nullptr));
  }
  double alpha = *static_cast<const double*>(problem.alpha);
  void* kernel_params[] = {ParamPtr(&ap_ptr), ParamPtr(&x_ptr), ParamPtr(&n), ParamPtr(&uplo),
                           ParamPtr(&alpha)};
  return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kUpdateBlockThreads, 1, 1,
                                            0, reinterpret_cast<CUstream>(problem.stream),
                                            kernel_params, nullptr));
}

int LaunchUpdateHpr2(int packed_type, const UpdateHpr2Problem& problem) {
  const int ti = packed_type;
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
  CUfunction function = functions.hpr2[static_cast<size_t>(ti)];

  // 形参：ap, x, y, n, uplo, alpha（复数）。grid = n
  void* ap_ptr = problem.ap;
  const void* x_ptr = problem.x;
  const void* y_ptr = problem.y;
  int n = problem.n;
  int uplo = problem.uplo;
  const unsigned int grid_x = (n > 0) ? static_cast<unsigned int>(n) : 1u;
  if (ti == 0) {
    cuComplex alpha = *static_cast<const cuComplex*>(problem.alpha);
    void* kernel_params[] = {ParamPtr(&ap_ptr), ParamPtr(&x_ptr), ParamPtr(&y_ptr), ParamPtr(&n),
                             ParamPtr(&uplo),   ParamPtr(&alpha)};
    return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kUpdateBlockThreads, 1, 1,
                                              0, reinterpret_cast<CUstream>(problem.stream),
                                              kernel_params, nullptr));
  }
  cuDoubleComplex alpha = *static_cast<const cuDoubleComplex*>(problem.alpha);
  void* kernel_params[] = {ParamPtr(&ap_ptr), ParamPtr(&x_ptr), ParamPtr(&y_ptr), ParamPtr(&n),
                           ParamPtr(&uplo),   ParamPtr(&alpha)};
  return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kUpdateBlockThreads, 1, 1,
                                            0, reinterpret_cast<CUstream>(problem.stream),
                                            kernel_params, nullptr));
}

}  // namespace kernels
}  // namespace opencuda