// OpenCuda · 自写内核 · dgmm/geam 族的主机侧启动器（CUDA 驱动 API · SA-0131）
//
// 机制与 trmm_launcher.cc / symmhemm_launcher.cc **完全同款**（三条硬约束、按上下文
// 缓存模块、错误绝不吞掉 —— 理由见 trsv_launcher.cc 的头注释，此处不重复）。差异：
//
//   * 加载的 PTX 是 dgmmgeam_kernel.cu（**8 个入口**：dgmm_{f32,f64,c32,z64} +
//     geam_{f32,f64,c32,z64} —— 一个 .cu 覆盖两操作）；
//   * **dgmm 无 alpha**（签名实核）；x 是设备缓冲向量（incx 步长，准入保证 ≥1）；
//   * **geam alpha/beta 双标量按值传内核**：problem.alpha/beta 是 host 指针
//     （family 层准入已确认 pointer mode == HOST）；启动器按类型解引用到局部变量再
//     ParamPtr（trmm 同款）；DEVICE 指针模式 → family 层转发（hybrid）；
//   * **一元素一线程 grid-stride**（≠ trmm 的向量粒度）：两操作都是逐元素族 ——
//     total = m·n（准入保证 ≤ INT32_MAX）；blocks = min(ceil(total/256), 65535)，
//     block=256；元素间零依赖无竞态（混叠安全域由 family 层准入保证）；固定计算序
//     → 跨运行逐位自洽。

#include "kernels/dgmmgeam_launcher.h"

#include <cuda.h>      // 只取**类型与枚举**；下面一个驱动函数都不直接调用
#include <cuComplex.h>  // cuComplex / cuDoubleComplex（模板实例化按值解引用 alpha/beta）

#include <dlfcn.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "dgmmgeam_kernel_ptx.h"  // 由 tools/kernels/ptx_to_header.py 自动生成
#include "kernels/gemm_launcher.h"  // kGemmNoContext

namespace opencuda {
namespace kernels {
namespace {

// ── 驱动函数的函数指针类型（trmm_launcher.cc 同款：自己写 + 字符串 dlsym）──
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

// ── 按上下文缓存的模块（一个模块里放 8 个函数）──────────────────────────────────
struct KernelFunctions {
  CUfunction dgmm[4] = {};
  CUfunction geam[4] = {};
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

// 取（并在必要时加载）当前上下文里的模块与全部 8 个内核函数。
CUresult ResolveKernelFunctions(const DriverApi& api, CUcontext context, KernelFunctions* out) {
  std::lock_guard<std::mutex> guard(ModuleMutex());
  auto& cache = ModuleCache();
  const auto it = cache.find(context);
  if (it != cache.end()) {
    *out = it->second.functions;
    return CUDA_SUCCESS;
  }

  ModuleEntry entry;
  CUresult rc = api.module_load_data(&entry.module, kdgmmgeam_kernel_ptx);
  if (rc != CUDA_SUCCESS) {
    return rc;
  }
  // 8 个入口；任一取不到 → 卸载模块并原样返回。
  static const char* const kDgmmNames[4] = {
      "dgmm_f32", "dgmm_f64", "dgmm_c32", "dgmm_z64",
  };
  static const char* const kGeamNames[4] = {
      "geam_f32", "geam_f64", "geam_c32", "geam_z64",
  };
  for (int i = 0; i < 4; ++i) {
    rc = api.module_get_function(&entry.functions.dgmm[i], entry.module, kDgmmNames[i]);
    if (rc != CUDA_SUCCESS) {
      api.module_unload(entry.module);
      return rc;
    }
    rc = api.module_get_function(&entry.functions.geam[i], entry.module, kGeamNames[i]);
    if (rc != CUDA_SUCCESS) {
      api.module_unload(entry.module);
      return rc;
    }
  }
  cache.emplace(context, entry);
  *out = entry.functions;
  return CUDA_SUCCESS;
}

// grid-stride 发射配置：blocks = min(ceil(count/256), 65535)，block=256。
void GridConfig(int count, unsigned* grid_x) {
  const int per_block = 256;
  int64_t blocks = (static_cast<int64_t>(count > 0 ? count : 1) + per_block - 1) / per_block;
  if (blocks < 1) blocks = 1;
  if (blocks > 65535) blocks = 65535;
  *grid_x = static_cast<unsigned>(blocks);
}

// 发射尾（grid=(grid_x,1,1), block=(256,1,1), shared=0；stream 透传）。
int ApiLaunch(CUfunction function, unsigned grid_x, CUstream stream, void** kernel_params) {
  const DriverApi& api = GetDriverApi();
  return static_cast<int>(api.launch_kernel(function, grid_x, 1u, 1u, 256u, 1u, 1u, 0, stream,
                                            kernel_params, nullptr));
}

// dgmm 启动公共尾（组装 9 形参 + grid-stride 发射）。
// ⚠ dgmm 无 alpha → 形参与类型无关 → 非模板（geam 才需要按类型解引用 alpha/beta）。
int LaunchDgmmCommon(CUfunction function, const DgmmProblem& problem, CUstream stream) {
  const void* a_ptr = problem.a;
  const void* x_ptr = problem.x;
  void* c_ptr = problem.c;
  int m = problem.m;
  int n = problem.n;
  int lda = problem.lda;
  int ldc = problem.ldc;
  int incx = problem.incx;
  int mode = problem.mode;
  void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&x_ptr), ParamPtr(&c_ptr),
                           ParamPtr(&m),     ParamPtr(&n),     ParamPtr(&lda),
                           ParamPtr(&ldc),   ParamPtr(&incx),  ParamPtr(&mode)};
  const int total = m * n;  // ≤ INT32_MAX 由 family 准入保证（C 跨度检查）。
  unsigned grid_x = 1;
  GridConfig(total, &grid_x);
  return ApiLaunch(function, grid_x, stream, kernel_params);
}

// geam 启动公共尾（组装 12 形参 + grid-stride 发射；alpha/beta 已按值解引用到局部）。
template <typename T>
int LaunchGeamTyped(CUfunction function, const GeamProblem& problem, CUstream stream) {
  const T alpha = *static_cast<const T*>(problem.alpha);
  const T beta = *static_cast<const T*>(problem.beta);
  const void* a_ptr = problem.a;
  const void* b_ptr = problem.b;
  void* c_ptr = problem.c;
  int m = problem.m;
  int n = problem.n;
  int lda = problem.lda;
  int ldb = problem.ldb;
  int ldc = problem.ldc;
  int ta = problem.ta;
  int tb = problem.tb;
  void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&b_ptr), ParamPtr(&c_ptr),
                           ParamPtr(&alpha), ParamPtr(&beta),  ParamPtr(&m),
                           ParamPtr(&n),     ParamPtr(&lda),   ParamPtr(&ldb),
                           ParamPtr(&ldc),   ParamPtr(&ta),    ParamPtr(&tb)};
  const int total = m * n;  // ≤ INT32_MAX 由 family 准入保证。
  unsigned grid_x = 1;
  GridConfig(total, &grid_x);
  return ApiLaunch(function, grid_x, stream, kernel_params);
}

}  // namespace

int LaunchDgmm(DgmmGeamType type, const DgmmProblem& problem) {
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
  CUfunction function = functions.dgmm[static_cast<size_t>(ti)];
  CUstream stream = reinterpret_cast<CUstream>(problem.stream);
  return LaunchDgmmCommon(function, problem, stream);  // dgmm 形参与类型无关。
}

int LaunchGeam(DgmmGeamType type, const GeamProblem& problem) {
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
  CUfunction function = functions.geam[static_cast<size_t>(ti)];
  CUstream stream = reinterpret_cast<CUstream>(problem.stream);
  switch (ti) {
    case 0: return LaunchGeamTyped<float>(function, problem, stream);
    case 1: return LaunchGeamTyped<double>(function, problem, stream);
    case 2: return LaunchGeamTyped<cuComplex>(function, problem, stream);
    default: return LaunchGeamTyped<cuDoubleComplex>(function, problem, stream);
  }
}

}  // namespace kernels
}  // namespace opencuda
