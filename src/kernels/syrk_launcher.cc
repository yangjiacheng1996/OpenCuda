// OpenCuda · 自写内核 · syrk/syr2k/syrkx 对称 rank-k/rank-2k update 族的主机侧
// 启动器（CUDA 驱动 API · SA-0129）
//
// 机制与 symmhemm_launcher.cc / trsm_launcher.cc **完全同款**（三条硬约束、按上下文
// 缓存模块、错误绝不吞掉 —— 理由见 trsv_launcher.cc 的头注释，此处不重复）。差异：
//
//   * 加载的 PTX 是 syrk_kernel.cu（**4 个入口**：syrkupd_{f32,f64,c32,z64}
//     —— syrk/syr2k/syrkx 共用，op 运行时分派；Ex/3mEx (C_32F,C_32F) 本地路径
//     走 c32）；
//   * **alpha + beta 双标量按值传内核**：problem.alpha/beta 是 host 指针（family 层
//     准入已确认 pointer mode == HOST / v1 传值栈地址）；启动器按类型解引用到局部
//     变量再 ParamPtr（symmhemm_launcher 同款）；DEVICE 指针模式 → family 层转发
//     （hybrid）；
//   * **一输出元素一线程 grid-stride**：total = n·n（准入保证 ≤ INT32_MAX —— C 跨度
//     检查 + ldc≥n）；blocks = min(ceil(total/256), 65535)，block=256；thread t 处理
//     元素 t, t+stride, ...（元素间独立无竞态；每元素固定序 → 跨运行逐位自洽；
//     **只写 uplo 三角** —— 三角外 continue）。

#include "kernels/syrk_launcher.h"

#include <cuda.h>      // 只取**类型与枚举**；下面一个驱动函数都不直接调用
#include <cuComplex.h>  // cuComplex / cuDoubleComplex（模板实例化按值解引用 alpha/beta）

#include <dlfcn.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "syrk_kernel_ptx.h"  // 由 tools/kernels/ptx_to_header.py 自动生成
#include "kernels/gemm_launcher.h"  // kGemmNoContext

namespace opencuda {
namespace kernels {
namespace {

// ── 驱动函数的函数指针类型（symmhemm_launcher.cc 同款：自己写 + 字符串 dlsym）──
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

// ── 按上下文缓存的模块（一个模块里放 4 个函数：syrkupd_{f32,f64,c32,z64}）───
struct KernelFunctions {
  CUfunction upd[4] = {};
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

// 取（并在必要时加载）当前上下文里的模块与全部 4 个内核函数。
CUresult ResolveKernelFunctions(const DriverApi& api, CUcontext context, KernelFunctions* out) {
  std::lock_guard<std::mutex> guard(ModuleMutex());
  auto& cache = ModuleCache();
  const auto it = cache.find(context);
  if (it != cache.end()) {
    *out = it->second.functions;
    return CUDA_SUCCESS;
  }

  ModuleEntry entry;
  CUresult rc = api.module_load_data(&entry.module, ksyrk_kernel_ptx);
  if (rc != CUDA_SUCCESS) {
    return rc;
  }
  // 4 个入口；任一取不到 → 卸载模块并原样返回。
  static const char* const kUpdNames[4] = {
      "syrkupd_f32", "syrkupd_f64", "syrkupd_c32", "syrkupd_z64",
  };
  for (int i = 0; i < 4; ++i) {
    rc = api.module_get_function(&entry.functions.upd[i], entry.module, kUpdNames[i]);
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

// 启动的公共尾（组装 13 形参 + grid-stride 发射；alpha/beta 已按值解引用到局部）。
template <typename T>
int LaunchSyrkTyped(CUfunction function, const SyrkProblem& problem, CUstream stream) {
  const T alpha = *static_cast<const T*>(problem.alpha);
  const T beta = *static_cast<const T*>(problem.beta);
  const void* a_ptr = problem.a;
  const void* b_ptr = problem.b;
  void* c_ptr = problem.c;
  int n = problem.n;
  int k = problem.k;
  int lda = problem.lda;
  int ldb = problem.ldb;
  int ldc = problem.ldc;
  int trans = problem.trans;
  int uplo = problem.uplo;
  int op = problem.op;
  void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&b_ptr), ParamPtr(&c_ptr),
                           ParamPtr(&alpha), ParamPtr(&beta),  ParamPtr(&n),
                           ParamPtr(&k),     ParamPtr(&lda),   ParamPtr(&ldb),
                           ParamPtr(&ldc),   ParamPtr(&trans), ParamPtr(&uplo),
                           ParamPtr(&op)};
  // 一输出元素一线程：total = n·n（准入保证 ≤ INT32_MAX）。
  const int total = n * n;
  unsigned grid_x = 1;
  GridConfig(total, &grid_x);
  return ApiLaunch(function, grid_x, stream, kernel_params);
}

}  // namespace

int LaunchSyrk(SyrkType type, const SyrkProblem& problem) {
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
  CUfunction function = functions.upd[static_cast<size_t>(ti)];
  CUstream stream = reinterpret_cast<CUstream>(problem.stream);
  switch (ti) {
    case 0: return LaunchSyrkTyped<float>(function, problem, stream);
    case 1: return LaunchSyrkTyped<double>(function, problem, stream);
    case 2: return LaunchSyrkTyped<cuComplex>(function, problem, stream);
    default: return LaunchSyrkTyped<cuDoubleComplex>(function, problem, stream);
  }
}

}  // namespace kernels
}  // namespace opencuda
