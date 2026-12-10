// OpenCuda · 自写内核 · matvec 标准格式族的主机侧启动器（CUDA 驱动 API · SA-0120）
//
// 机制与 gemv_mixed_launcher.cc **完全同款**（三条硬约束、按上下文缓存模块、错误
// 绝不吞掉 —— 理由见那个文件的头注释，此处不重复）。差异：
//
//   * 加载的 PTX 是 matvec_std_kernel.cu（16 个入口：symv ×4 + trmv copy ×4 +
//     trmv compute ×4 + gbmv ×4），一个模块里取**全部 16 个**函数；
//   * trmv = 两阶段发射（copy x→scratch + compute 读 scratch 写 x）—— in-place
//     安全（见 matvec_std_launcher.h 头注释）；
//   * grid：symv/trmv compute = n；trmv copy = ceil(n/256)；gbmv = (N? m : n)；
//     block = 256（与内核一致）。

#include "kernels/matvec_std_launcher.h"

#include <cuda.h>  // 只取**类型与枚举**；下面一个驱动函数都不直接调用
#include <cuComplex.h>  // cuComplex / cuDoubleComplex（alpha/beta 解引用的目标类型）

#include <dlfcn.h>

#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "matvec_std_kernel_ptx.h"  // 由 tools/kernels/ptx_to_header.py 自动生成
#include "kernels/gemm_launcher.h"  // kGemmNoContext

namespace opencuda {
namespace kernels {
namespace {

// ── 驱动函数的函数指针类型（gemv_mixed_launcher.cc 同款：自己写 + 字符串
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

// ── 按上下文缓存的模块（一个模块里放 16 个函数）────────────────────────────────
struct KernelFunctions {
  CUfunction symv[4] = {};
  CUfunction trmv_copy[4] = {};
  CUfunction trmv[4] = {};
  CUfunction gbmv[4] = {};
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

// 与内核里的分块参数一致（matvec_std_kernel.cu 的 kMatvecBlockThreads）。
constexpr unsigned int kMatvecBlockThreads = 256;

// cuLaunchKernel 的 kernelParams 是「指向各个参数值的指针」数组；这个小工具只做
// 「去掉 const」的地址转换（gemv_mixed_launcher.cc 同款）。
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
  CUresult rc = api.module_load_data(&entry.module, kmatvec_std_kernel_ptx);
  if (rc != CUDA_SUCCESS) {
    return rc;
  }
  // 16 个入口（3 族 × 4 类型 + trmv copy ×4）；任一取不到 → 卸载模块并原样返回。
  static const char* const kNames[16] = {
      "matvec_symv_f32",  "matvec_symv_f64",  "matvec_symv_c32",  "matvec_symv_z64",
      "matvec_trmv_copy_f32", "matvec_trmv_copy_f64", "matvec_trmv_copy_c32",
      "matvec_trmv_copy_z64",
      "matvec_trmv_f32",  "matvec_trmv_f64",  "matvec_trmv_c32",  "matvec_trmv_z64",
      "matvec_gbmv_f32",  "matvec_gbmv_f64",  "matvec_gbmv_c32",  "matvec_gbmv_z64",
  };
  CUfunction* const kSlots[16] = {
      &entry.functions.symv[0],      &entry.functions.symv[1],
      &entry.functions.symv[2],      &entry.functions.symv[3],
      &entry.functions.trmv_copy[0], &entry.functions.trmv_copy[1],
      &entry.functions.trmv_copy[2], &entry.functions.trmv_copy[3],
      &entry.functions.trmv[0],      &entry.functions.trmv[1],
      &entry.functions.trmv[2],      &entry.functions.trmv[3],
      &entry.functions.gbmv[0],      &entry.functions.gbmv[1],
      &entry.functions.gbmv[2],      &entry.functions.gbmv[3],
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

int LaunchMatvecSymv(MatvecStdType type, const MatvecSymvProblem& problem) {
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
  CUfunction function = functions.symv[static_cast<size_t>(ti)];

  // ── 组装内核参数（顺序与内核形参逐字一致：a, x, y, n, lda, uplo, alpha, beta）──
  // alpha/beta 按类型解引用（主机指针 —— 准入已确认 HOST / v1 栈）。
  const void* a_ptr = problem.a;
  const void* x_ptr = problem.x;
  void* y_ptr = problem.y;
  int n = problem.n;
  int lda = problem.lda;
  int uplo = problem.uplo;
  switch (type) {
    case MatvecStdType::kF32: {
      float alpha = *static_cast<const float*>(problem.alpha);
      float beta = *static_cast<const float*>(problem.beta);
      void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&x_ptr), ParamPtr(&y_ptr), ParamPtr(&n),
                               ParamPtr(&lda),   ParamPtr(&uplo),   ParamPtr(&alpha), ParamPtr(&beta)};
      const unsigned int grid_x = (n > 0) ? static_cast<unsigned int>(n) : 1u;
      return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kMatvecBlockThreads, 1, 1,
                                                0, reinterpret_cast<CUstream>(problem.stream),
                                                kernel_params, nullptr));
    }
    case MatvecStdType::kF64: {
      double alpha = *static_cast<const double*>(problem.alpha);
      double beta = *static_cast<const double*>(problem.beta);
      void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&x_ptr), ParamPtr(&y_ptr), ParamPtr(&n),
                               ParamPtr(&lda),   ParamPtr(&uplo),   ParamPtr(&alpha), ParamPtr(&beta)};
      const unsigned int grid_x = (n > 0) ? static_cast<unsigned int>(n) : 1u;
      return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kMatvecBlockThreads, 1, 1,
                                                0, reinterpret_cast<CUstream>(problem.stream),
                                                kernel_params, nullptr));
    }
    case MatvecStdType::kC32: {
      cuComplex alpha = *static_cast<const cuComplex*>(problem.alpha);
      cuComplex beta = *static_cast<const cuComplex*>(problem.beta);
      void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&x_ptr), ParamPtr(&y_ptr), ParamPtr(&n),
                               ParamPtr(&lda),   ParamPtr(&uplo),   ParamPtr(&alpha), ParamPtr(&beta)};
      const unsigned int grid_x = (n > 0) ? static_cast<unsigned int>(n) : 1u;
      return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kMatvecBlockThreads, 1, 1,
                                                0, reinterpret_cast<CUstream>(problem.stream),
                                                kernel_params, nullptr));
    }
    default: {  // kZ64
      cuDoubleComplex alpha = *static_cast<const cuDoubleComplex*>(problem.alpha);
      cuDoubleComplex beta = *static_cast<const cuDoubleComplex*>(problem.beta);
      void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&x_ptr), ParamPtr(&y_ptr), ParamPtr(&n),
                               ParamPtr(&lda),   ParamPtr(&uplo),   ParamPtr(&alpha), ParamPtr(&beta)};
      const unsigned int grid_x = (n > 0) ? static_cast<unsigned int>(n) : 1u;
      return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kMatvecBlockThreads, 1, 1,
                                                0, reinterpret_cast<CUstream>(problem.stream),
                                                kernel_params, nullptr));
    }
  }
}

int LaunchMatvecTrmv(MatvecStdType type, const MatvecTrmvProblem& problem) {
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
  // ── 阶段 ①：copy x → scratch（grid-stride；grid = ceil(n/256)）──
  {
    const void* x_ptr = problem.x;
    int n_copy = n;
    CUfunction copy_fn = functions.trmv_copy[static_cast<size_t>(ti)];
    void* kernel_params[] = {ParamPtr(&x_ptr), ParamPtr(&n_copy)};
    const unsigned int grid_x =
        (n > 0) ? static_cast<unsigned int>((n + 255) / 256) : 1u;
    rc = api.launch_kernel(copy_fn, grid_x, 1, 1, kMatvecBlockThreads, 1, 1, 0,
                           reinterpret_cast<CUstream>(problem.stream), kernel_params, nullptr);
    if (rc != CUDA_SUCCESS) {
      return static_cast<int>(rc);
    }
  }
  // ── 阶段 ②：compute（读模块内 scratch、写 x；grid = n）──
  {
    CUfunction function = functions.trmv[static_cast<size_t>(ti)];
    // 形参：a, y(=x), n, lda, uplo, trans, diag。读源 = g_matvec_scratch（内核内
    // 直接引用模块内全局 —— 主机侧不传地址，无 cuModuleGetGlobal 簿记）。
    const void* a_ptr = problem.a;
    void* y_ptr = problem.x;  // x 既读既写（compute 写 x）
    int n_c = n;
    int lda = problem.lda;
    int uplo = problem.uplo;
    int trans = problem.trans;
    int diag = problem.diag;
    void* kernel_params[] = {
        ParamPtr(&a_ptr), ParamPtr(&y_ptr), ParamPtr(&n_c), ParamPtr(&lda),
        ParamPtr(&uplo),  ParamPtr(&trans), ParamPtr(&diag),
    };
    const unsigned int grid_x = (n > 0) ? static_cast<unsigned int>(n) : 1u;
    return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kMatvecBlockThreads, 1, 1,
                                              0, reinterpret_cast<CUstream>(problem.stream),
                                              kernel_params, nullptr));
  }
}

int LaunchMatvecGbmv(MatvecStdType type, const MatvecGbmvProblem& problem) {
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
  CUfunction function = functions.gbmv[static_cast<size_t>(ti)];

  const void* a_ptr = problem.a;
  const void* x_ptr = problem.x;
  void* y_ptr = problem.y;
  int m = problem.m;
  int n = problem.n;
  int kl = problem.kl;
  int ku = problem.ku;
  int lda = problem.lda;
  int trans = problem.trans;
  const int out_len = (trans == 0) ? m : n;
  const unsigned int grid_x = (out_len > 0) ? static_cast<unsigned int>(out_len) : 1u;
  switch (type) {
    case MatvecStdType::kF32: {
      float alpha = *static_cast<const float*>(problem.alpha);
      float beta = *static_cast<const float*>(problem.beta);
      void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&x_ptr), ParamPtr(&y_ptr), ParamPtr(&m),
                               ParamPtr(&n),     ParamPtr(&kl),    ParamPtr(&ku),    ParamPtr(&lda),
                               ParamPtr(&trans), ParamPtr(&alpha), ParamPtr(&beta)};
      return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kMatvecBlockThreads, 1, 1,
                                                0, reinterpret_cast<CUstream>(problem.stream),
                                                kernel_params, nullptr));
    }
    case MatvecStdType::kF64: {
      double alpha = *static_cast<const double*>(problem.alpha);
      double beta = *static_cast<const double*>(problem.beta);
      void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&x_ptr), ParamPtr(&y_ptr), ParamPtr(&m),
                               ParamPtr(&n),     ParamPtr(&kl),    ParamPtr(&ku),    ParamPtr(&lda),
                               ParamPtr(&trans), ParamPtr(&alpha), ParamPtr(&beta)};
      return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kMatvecBlockThreads, 1, 1,
                                                0, reinterpret_cast<CUstream>(problem.stream),
                                                kernel_params, nullptr));
    }
    case MatvecStdType::kC32: {
      cuComplex alpha = *static_cast<const cuComplex*>(problem.alpha);
      cuComplex beta = *static_cast<const cuComplex*>(problem.beta);
      void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&x_ptr), ParamPtr(&y_ptr), ParamPtr(&m),
                               ParamPtr(&n),     ParamPtr(&kl),    ParamPtr(&ku),    ParamPtr(&lda),
                               ParamPtr(&trans), ParamPtr(&alpha), ParamPtr(&beta)};
      return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kMatvecBlockThreads, 1, 1,
                                                0, reinterpret_cast<CUstream>(problem.stream),
                                                kernel_params, nullptr));
    }
    default: {  // kZ64
      cuDoubleComplex alpha = *static_cast<const cuDoubleComplex*>(problem.alpha);
      cuDoubleComplex beta = *static_cast<const cuDoubleComplex*>(problem.beta);
      void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&x_ptr), ParamPtr(&y_ptr), ParamPtr(&m),
                               ParamPtr(&n),     ParamPtr(&kl),    ParamPtr(&ku),    ParamPtr(&lda),
                               ParamPtr(&trans), ParamPtr(&alpha), ParamPtr(&beta)};
      return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kMatvecBlockThreads, 1, 1,
                                                0, reinterpret_cast<CUstream>(problem.stream),
                                                kernel_params, nullptr));
    }
  }
}

}  // namespace kernels
}  // namespace opencuda