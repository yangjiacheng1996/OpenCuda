// OpenCuda · 自写内核 · trsv 三角求解族的主机侧启动器（CUDA 驱动 API · SA-0124）
//
// 机制与 matvec_std_launcher.cc **完全同款**（三条硬约束、按上下文缓存模块、错误
// 绝不吞掉 —— 理由见那个文件的头注释，此处不重复）。差异：
//
//   * 加载的 PTX 是 trsv_kernel.cu（4 个入口：trsv_solve_{f32,f64,c32,z64}），
//     一个模块里取**全部 4 个**函数；
//   * **单线程顺序替换**：grid=(1,1,1), block=(1,1,1) —— 三角求解是串行递推
//     （x[i] 依赖已解的前/后元素），in-place 天然安全（先读 x[i]=b[i] 后写）→
//     无 scratch、无跨 block 竞态（见 trsv_launcher.h 头注释）；
//   * **无 alpha/beta**（trsv 无标量）→ 不解引用标量、不查指针模式。

#include "kernels/trsv_launcher.h"

#include <cuda.h>  // 只取**类型与枚举**；下面一个驱动函数都不直接调用

#include <dlfcn.h>

#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "trsv_kernel_ptx.h"  // 由 tools/kernels/ptx_to_header.py 自动生成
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

// ── 按上下文缓存的模块（一个模块里放 4 个函数）────────────────────────────────
struct KernelFunctions {
  CUfunction solve[4] = {};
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
  CUresult rc = api.module_load_data(&entry.module, ktrsv_kernel_ptx);
  if (rc != CUDA_SUCCESS) {
    return rc;
  }
  // 4 个入口；任一取不到 → 卸载模块并原样返回。
  static const char* const kNames[4] = {
      "trsv_solve_f32", "trsv_solve_f64", "trsv_solve_c32", "trsv_solve_z64",
  };
  CUfunction* const kSlots[4] = {
      &entry.functions.solve[0], &entry.functions.solve[1], &entry.functions.solve[2],
      &entry.functions.solve[3],
  };
  for (int i = 0; i < 4; ++i) {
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

int LaunchTrsv(TrsvType type, const TrsvProblem& problem) {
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
  CUfunction function = functions.solve[static_cast<size_t>(ti)];

  // ── 组装内核参数（顺序与内核形参逐字一致：a, x, n, lda, uplo, trans, diag）──
  // 无 alpha/beta（trsv 无标量）。x 既读既写（in-place：内核先读 x[i]=b[i] 后写）。
  const void* a_ptr = problem.a;
  void* x_ptr = problem.x;
  int n = problem.n;
  int lda = problem.lda;
  int uplo = problem.uplo;
  int trans = problem.trans;
  int diag = problem.diag;
  void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&x_ptr), ParamPtr(&n),
                           ParamPtr(&lda),   ParamPtr(&uplo),  ParamPtr(&trans),
                           ParamPtr(&diag)};
  // 单线程顺序替换：grid=(1,1,1), block=(1,1,1)。
  return static_cast<int>(api.launch_kernel(function, 1u, 1u, 1u, 1u, 1u, 1u, 0,
                                            reinterpret_cast<CUstream>(problem.stream),
                                            kernel_params, nullptr));
}

}  // namespace kernels
}  // namespace opencuda
