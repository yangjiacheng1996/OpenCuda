// OpenCuda · 自写内核 · matvec packed/banded 族的主机侧启动器（CUDA 驱动 API · SA-0122）
//
// 机制与 matvec_std_launcher.cc **完全同款**（三条硬约束、按上下文缓存模块、错误
// 绝不吞掉 —— 理由见那个文件的头注释，此处不重复）。差异：
//
//   * 加载的 PTX 是 matvec_packed_kernel.cu（18 个入口：copy ×4 + tbmv ×4 +
//     tpmv ×4 + sbmv ×2 + hbmv ×2 + hemv ×2），一个模块里取**全部 18 个**函数；
//   * tbmv/tpmv = 两阶段发射（copy x→scratch + compute 读 scratch 写 x）——
//     in-place 安全（见 matvec_packed_launcher.h 头注释）；
//   * tpmv compute 形参**无 k/lda**（packed 无带宽/步长）—— 与 tbmv 的 8 形参不同；
//   * hemv compute 形参**无 k**（满矩阵 lda≥n）；
//   * grid：copy = ceil(n/256)；其余 = n；block = 256（与内核一致）。

#include "kernels/matvec_packed_launcher.h"

#include <cuda.h>  // 只取**类型与枚举**；下面一个驱动函数都不直接调用
#include <cuComplex.h>  // cuComplex / cuDoubleComplex（alpha/beta 解引用的目标类型）

#include <dlfcn.h>

#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "matvec_packed_kernel_ptx.h"  // 由 tools/kernels/ptx_to_header.py 自动生成
#include "kernels/gemm_launcher.h"  // kGemmNoContext

namespace opencuda {
namespace kernels {
namespace {

// ── 驱动函数的函数指针类型（matvec_std_launcher.cc 同款：自己写 + 字符串
//    dlsym，不受 __CUDA_API_PTSZ 改名宏影响）──────────────────────────────────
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

// ── 按上下文缓存的模块（一个模块里放 18 个函数）────────────────────────────────
struct KernelFunctions {
  CUfunction copy[4] = {};
  CUfunction tbmv[4] = {};
  CUfunction tpmv[4] = {};
  CUfunction sbmv[2] = {};
  CUfunction hbmv[2] = {};
  CUfunction hemv[2] = {};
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

// 与内核里的分块参数一致（matvec_packed_kernel.cu 的 kMatvecPbBlockThreads）。
constexpr unsigned int kMatvecPbBlockThreads = 256;

// cuLaunchKernel 的 kernelParams 是「指向各个参数值的指针」数组；这个小工具只做
// 「去掉 const」的地址转换（matvec_std_launcher.cc 同款）。
template <typename T>
inline void* ParamPtr(T* value) {
  return const_cast<void*>(static_cast<const void*>(value));
}

// 取（并在必要时加载）当前上下文里的模块与全部内核函数。
CUresult ResolveKernelFunctions(const DriverApi& api, CUcontext context, KernelFunctions* out) {
  std::lock_guard<std::mutex> guard(ModuleMutex());
  auto& cache = ModuleCache();
  const auto it = cache.find(context);
  if (it != cache.end()) {
    *out = it->second.functions;
    return CUDA_SUCCESS;
  }

  ModuleEntry entry;
  CUresult rc = api.module_load_data(&entry.module, kmatvec_packed_kernel_ptx);
  if (rc != CUDA_SUCCESS) {
    return rc;
  }
  // 18 个入口；任一取不到 → 卸载模块并原样返回。
  static const char* const kNames[18] = {
      "matvec_pb_copy_f32",  "matvec_pb_copy_f64",  "matvec_pb_copy_c32", "matvec_pb_copy_z64",
      "matvec_pb_tbmv_f32",  "matvec_pb_tbmv_f64",  "matvec_pb_tbmv_c32", "matvec_pb_tbmv_z64",
      "matvec_pb_tpmv_f32",  "matvec_pb_tpmv_f64",  "matvec_pb_tpmv_c32", "matvec_pb_tpmv_z64",
      "matvec_pb_sbmv_f32",  "matvec_pb_sbmv_f64",
      "matvec_pb_hbmv_c32",  "matvec_pb_hbmv_z64",
      "matvec_pb_hemv_c32",  "matvec_pb_hemv_z64",
  };
  CUfunction* const kSlots[18] = {
      &entry.functions.copy[0],   &entry.functions.copy[1],
      &entry.functions.copy[2],   &entry.functions.copy[3],
      &entry.functions.tbmv[0],   &entry.functions.tbmv[1],
      &entry.functions.tbmv[2],   &entry.functions.tbmv[3],
      &entry.functions.tpmv[0],   &entry.functions.tpmv[1],
      &entry.functions.tpmv[2],   &entry.functions.tpmv[3],
      &entry.functions.sbmv[0],   &entry.functions.sbmv[1],
      &entry.functions.hbmv[0],   &entry.functions.hbmv[1],
      &entry.functions.hemv[0],   &entry.functions.hemv[1],
  };
  for (int i = 0; i < 18; ++i) {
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

int LaunchMatvecPbTriCopy(MatvecPbType type, const MatvecPbTriProblem& problem) {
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
  // ── copy：x → scratch（grid-stride；grid = ceil(n/256)）──
  const void* x_ptr = problem.x;
  int n_copy = problem.n;
  CUfunction copy_fn = functions.copy[static_cast<size_t>(ti)];
  void* kernel_params[] = {ParamPtr(&x_ptr), ParamPtr(&n_copy)};
  const unsigned int grid_x =
      (problem.n > 0) ? static_cast<unsigned int>((problem.n + 255) / 256) : 1u;
  return static_cast<int>(api.launch_kernel(copy_fn, grid_x, 1, 1, kMatvecPbBlockThreads, 1, 1, 0,
                                            reinterpret_cast<CUstream>(problem.stream),
                                            kernel_params, nullptr));
}

int LaunchMatvecPbTri(MatvecPbType type, const MatvecPbTriProblem& problem) {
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

  const int n = problem.n;
  const unsigned int grid_x = (n > 0) ? static_cast<unsigned int>(n) : 1u;
  const void* a_ptr = problem.a;
  void* x_ptr = problem.x;  // 既读既写（compute 读 scratch、写 x）
  int n_c = n;
  int uplo = problem.uplo;
  int trans = problem.trans;
  int diag = problem.diag;

  if (problem.packed == 0) {
    // ── tbmv compute（8 形参：a, x, n, k, lda, uplo, trans, diag）──
    CUfunction function = functions.tbmv[static_cast<size_t>(ti)];
    int k = problem.k;
    int lda = problem.lda;
    void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&x_ptr), ParamPtr(&n_c), ParamPtr(&k),
                             ParamPtr(&lda),   ParamPtr(&uplo),   ParamPtr(&trans), ParamPtr(&diag)};
    return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kMatvecPbBlockThreads, 1, 1,
                                              0, reinterpret_cast<CUstream>(problem.stream),
                                              kernel_params, nullptr));
  }
  // ── tpmv compute（6 形参：a, x, n, uplo, trans, diag —— 无 k/lda）──
  CUfunction function = functions.tpmv[static_cast<size_t>(ti)];
  void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&x_ptr), ParamPtr(&n_c),
                           ParamPtr(&uplo),  ParamPtr(&trans), ParamPtr(&diag)};
  return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kMatvecPbBlockThreads, 1, 1,
                                            0, reinterpret_cast<CUstream>(problem.stream),
                                            kernel_params, nullptr));
}

int LaunchMatvecPbSbmv(MatvecPbType type, const MatvecPbBandProblem& problem) {
  const int ti = static_cast<int>(type);
  if (ti < 0 || ti > 1) {  // sbmv 只有 S/D。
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
  CUfunction function = functions.sbmv[static_cast<size_t>(ti)];
  const void* a_ptr = problem.a;
  const void* x_ptr = problem.x;
  void* y_ptr = problem.y;
  int n = problem.n;
  int k = problem.k;
  int lda = problem.lda;
  int uplo = problem.uplo;
  const unsigned int grid_x = (n > 0) ? static_cast<unsigned int>(n) : 1u;
  switch (type) {
    case MatvecPbType::kF32: {
      float alpha = *static_cast<const float*>(problem.alpha);
      float beta = *static_cast<const float*>(problem.beta);
      void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&x_ptr), ParamPtr(&y_ptr), ParamPtr(&n),
                               ParamPtr(&k),     ParamPtr(&lda),   ParamPtr(&uplo),
                               ParamPtr(&alpha), ParamPtr(&beta)};
      return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kMatvecPbBlockThreads, 1, 1,
                                                0, reinterpret_cast<CUstream>(problem.stream),
                                                kernel_params, nullptr));
    }
    default: {  // kF64
      double alpha = *static_cast<const double*>(problem.alpha);
      double beta = *static_cast<const double*>(problem.beta);
      void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&x_ptr), ParamPtr(&y_ptr), ParamPtr(&n),
                               ParamPtr(&k),     ParamPtr(&lda),   ParamPtr(&uplo),
                               ParamPtr(&alpha), ParamPtr(&beta)};
      return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kMatvecPbBlockThreads, 1, 1,
                                                0, reinterpret_cast<CUstream>(problem.stream),
                                                kernel_params, nullptr));
    }
  }
}

int LaunchMatvecPbHbmv(MatvecPbType type, const MatvecPbBandProblem& problem) {
  const int ti = static_cast<int>(type);
  if (ti < 2 || ti > 3) {  // hbmv 只有 C/Z。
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
  CUfunction function = functions.hbmv[static_cast<size_t>(ti - 2)];
  const void* a_ptr = problem.a;
  const void* x_ptr = problem.x;
  void* y_ptr = problem.y;
  int n = problem.n;
  int k = problem.k;
  int lda = problem.lda;
  int uplo = problem.uplo;
  const unsigned int grid_x = (n > 0) ? static_cast<unsigned int>(n) : 1u;
  switch (type) {
    case MatvecPbType::kC32: {
      cuComplex alpha = *static_cast<const cuComplex*>(problem.alpha);
      cuComplex beta = *static_cast<const cuComplex*>(problem.beta);
      void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&x_ptr), ParamPtr(&y_ptr), ParamPtr(&n),
                               ParamPtr(&k),     ParamPtr(&lda),   ParamPtr(&uplo),
                               ParamPtr(&alpha), ParamPtr(&beta)};
      return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kMatvecPbBlockThreads, 1, 1,
                                                0, reinterpret_cast<CUstream>(problem.stream),
                                                kernel_params, nullptr));
    }
    default: {  // kZ64
      cuDoubleComplex alpha = *static_cast<const cuDoubleComplex*>(problem.alpha);
      cuDoubleComplex beta = *static_cast<const cuDoubleComplex*>(problem.beta);
      void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&x_ptr), ParamPtr(&y_ptr), ParamPtr(&n),
                               ParamPtr(&k),     ParamPtr(&lda),   ParamPtr(&uplo),
                               ParamPtr(&alpha), ParamPtr(&beta)};
      return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kMatvecPbBlockThreads, 1, 1,
                                                0, reinterpret_cast<CUstream>(problem.stream),
                                                kernel_params, nullptr));
    }
  }
}

int LaunchMatvecPbHemv(MatvecPbType type, const MatvecPbHemvProblem& problem) {
  const int ti = static_cast<int>(type);
  if (ti < 2 || ti > 3) {  // hemv 只有 C/Z。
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
  CUfunction function = functions.hemv[static_cast<size_t>(ti - 2)];
  const void* a_ptr = problem.a;
  const void* x_ptr = problem.x;
  void* y_ptr = problem.y;
  int n = problem.n;
  int lda = problem.lda;
  int uplo = problem.uplo;
  const unsigned int grid_x = (n > 0) ? static_cast<unsigned int>(n) : 1u;
  switch (type) {
    case MatvecPbType::kC32: {
      cuComplex alpha = *static_cast<const cuComplex*>(problem.alpha);
      cuComplex beta = *static_cast<const cuComplex*>(problem.beta);
      // 8 形参：a, x, y, n, lda, uplo, alpha, beta（无 k —— 满矩阵）。
      void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&x_ptr), ParamPtr(&y_ptr), ParamPtr(&n),
                               ParamPtr(&lda),   ParamPtr(&uplo),  ParamPtr(&alpha),
                               ParamPtr(&beta)};
      return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kMatvecPbBlockThreads, 1, 1,
                                                0, reinterpret_cast<CUstream>(problem.stream),
                                                kernel_params, nullptr));
    }
    default: {  // kZ64
      cuDoubleComplex alpha = *static_cast<const cuDoubleComplex*>(problem.alpha);
      cuDoubleComplex beta = *static_cast<const cuDoubleComplex*>(problem.beta);
      void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&x_ptr), ParamPtr(&y_ptr), ParamPtr(&n),
                               ParamPtr(&lda),   ParamPtr(&uplo),  ParamPtr(&alpha),
                               ParamPtr(&beta)};
      return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kMatvecPbBlockThreads, 1, 1,
                                                0, reinterpret_cast<CUstream>(problem.stream),
                                                kernel_params, nullptr));
    }
  }
}

}  // namespace kernels
}  // namespace opencuda
