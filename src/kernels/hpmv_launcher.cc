// OpenCuda · 自写内核 · hermitian packed matvec 设备内核的**主机侧启动器**（CUDA 驱动 API · SA-0117）
//
// 机制与 amin_launcher.cc（SA-0117）/ reduce_launcher.cc（SA-0114）**完全同款**
// （三条硬约束、按上下文缓存模块、错误绝不吞掉）。差异：
//   * 加载 hpmv_kernel.cu 的 PTX（2 个入口：op_hpmv_c32 / op_hpmv_c64）；
//   * **多块启动**（grid = ceil(n/256)，block=256，每线程一行 —— 内核无共享内存）；
//   * **无同步回抄**（y 是设备缓冲；v1/v2 契约均异步 —— SA-0111 v1sync2 先例）。
//
// ⚠ 本文件**不定义任何 opencuda_* 钩子**（会编进所有 kernels=ON 产物 → 与 cublasLt
// 的导出集撞名）；观测钩子在 src/libcudart/cublas/cublas_hpmv.cc。

#include "kernels/hpmv_launcher.h"

#include <cuda.h>  // 只取类型与枚举；下面一个驱动函数都不直接调用

#include <dlfcn.h>

#include <atomic>
#include <mutex>
#include <unordered_map>

#include "hpmv_kernel_ptx.h"  // 由 tools/kernels/ptx_to_header.py 自动生成

namespace opencuda {
namespace kernels {
namespace {

// ── 驱动函数指针（自写 + 字符串 dlsym，不受改名宏影响；与 amin 启动器同款）──────
using CtxGetCurrentFn = CUresult (*)(CUcontext*);
using ModuleLoadDataFn = CUresult (*)(CUmodule*, const void*);
using ModuleGetFunctionFn = CUresult (*)(CUfunction*, CUmodule, const char*);
using ModuleUnloadFn = CUresult (*)(CUmodule);
using LaunchKernelFn = CUresult (*)(CUfunction, unsigned, unsigned, unsigned, unsigned,
                                    unsigned, unsigned, unsigned, CUstream, void**, void**);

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
    if (handle == nullptr) return;
    api.ctx_get_current = reinterpret_cast<CtxGetCurrentFn>(dlsym(handle, "cuCtxGetCurrent"));
    api.module_load_data = reinterpret_cast<ModuleLoadDataFn>(dlsym(handle, "cuModuleLoadData"));
    api.module_get_function =
        reinterpret_cast<ModuleGetFunctionFn>(dlsym(handle, "cuModuleGetFunction"));
    api.module_unload = reinterpret_cast<ModuleUnloadFn>(dlsym(handle, "cuModuleUnload"));
    api.launch_kernel = reinterpret_cast<LaunchKernelFn>(dlsym(handle, "cuLaunchKernel"));
    api.ok = api.ctx_get_current && api.module_load_data && api.module_get_function &&
             api.module_unload && api.launch_kernel;
  });
  return api;
}

// ── 2 个内核入口名 ─────────────────────────────────────────────────────────────
const char* const kHpmvKernelNames[2] = {
    "op_hpmv_c32",  // Chpmv（float 分量）
    "op_hpmv_c64",  // Zhpmv（double 分量）
};

// 按上下文缓存的模块 + 函数。
struct KernelFunctions {
  CUfunction fn[2] = {};
};
struct ModuleEntry {
  CUmodule module = nullptr;
  KernelFunctions functions;
};

std::mutex& ModuleMutex() {
  static std::mutex m;
  return m;
}
std::unordered_map<CUcontext, ModuleEntry>& ModuleCache() {
  static std::unordered_map<CUcontext, ModuleEntry>* c = new std::unordered_map<CUcontext, ModuleEntry>();
  return *c;
}

std::atomic<uint64_t>& HpmvCounter() {
  static std::atomic<uint64_t>* c = new std::atomic<uint64_t>(0);
  return *c;
}

// blockDim（内核每线程一行；无共享内存 → block 尺寸自由，固定 256 与族内一致）。
constexpr unsigned kHpmvBlockThreads = 256;

// 去掉 const 取地址（cuLaunchKernel 的 kernelParams 是「指向各参数值的指针」数组；
// 与 amin/reduce 启动器同款已验证模式）。
template <typename T>
inline void* ParamPtr(const T& value) {
  return const_cast<void*>(static_cast<const void*>(&value));
}

CUresult ResolveFunctions(const DriverApi& api, CUcontext context, KernelFunctions* out) {
  std::lock_guard<std::mutex> guard(ModuleMutex());
  auto& cache = ModuleCache();
  const auto it = cache.find(context);
  if (it != cache.end()) {
    *out = it->second.functions;
    return CUDA_SUCCESS;
  }
  ModuleEntry entry;
  CUresult rc = api.module_load_data(&entry.module, khpmv_kernel_ptx);
  if (rc != CUDA_SUCCESS) return rc;
  for (int kind = 0; kind < 2; ++kind) {
    rc = api.module_get_function(&entry.functions.fn[kind], entry.module, kHpmvKernelNames[kind]);
    if (rc != CUDA_SUCCESS) {
      api.module_unload(entry.module);
      return rc;  // 任一取不到 → 卸载并原样返回（绝不吞掉）。
    }
  }
  cache.emplace(context, entry);
  *out = entry.functions;
  return CUDA_SUCCESS;
}

}  // namespace

int LaunchHpmv(const HpmvProblem& problem) {
  const DriverApi& api = GetDriverApi();
  if (!api.ok) return CUDA_ERROR_NOT_INITIALIZED;

  CUcontext context = nullptr;
  CUresult rc = api.ctx_get_current(&context);
  if (rc != CUDA_SUCCESS) return static_cast<int>(rc);
  if (context == nullptr) return kHpmvNoContext;  // 无当前上下文 → 上层转发放行。

  if (problem.n <= 0) return CUDA_ERROR_INVALID_VALUE;
  if (problem.uplo != 0 && problem.uplo != 1) return CUDA_ERROR_INVALID_VALUE;

  KernelFunctions functions;
  rc = ResolveFunctions(api, context, &functions);
  if (rc != CUDA_SUCCESS) return static_cast<int>(rc);
  const int kind = problem.is64 ? 1 : 0;
  const CUfunction func = functions.fn[kind];
  if (func == nullptr) return CUDA_ERROR_INVALID_VALUE;

  // 参数局部变量必须在**外层作用域**（kernel_params 指向它们；launch_kernel 在其后
  // 调用，声明在分支内会悬垂）。
  const void* ap = problem.ap;
  const void* x = problem.x;
  void* y = problem.y;
  long long n = problem.n;
  int uplo = problem.uplo;
  long long incx = problem.incx;
  long long incy = problem.incy;
  // alpha/beta 分量按数值域拆分（c32 = float；c64 = double）。
  float a32_re = static_cast<float>(problem.alpha_re), a32_im = static_cast<float>(problem.alpha_im);
  float b32_re = static_cast<float>(problem.beta_re), b32_im = static_cast<float>(problem.beta_im);
  double a64_re = problem.alpha_re, a64_im = problem.alpha_im;
  double b64_re = problem.beta_re, b64_im = problem.beta_im;

  // kernelParams 顺序必须与内核形参顺序逐字一致：
  //   (AP, n, uplo, ar, ai, x, incx, br, bi, y, incy)
  void* params32[11] = {ParamPtr(ap), ParamPtr(n), ParamPtr(uplo), ParamPtr(a32_re),
                        ParamPtr(a32_im), ParamPtr(x), ParamPtr(incx), ParamPtr(b32_re),
                        ParamPtr(b32_im), ParamPtr(y), ParamPtr(incy)};
  void* params64[11] = {ParamPtr(ap), ParamPtr(n), ParamPtr(uplo), ParamPtr(a64_re),
                        ParamPtr(a64_im), ParamPtr(x), ParamPtr(incx), ParamPtr(b64_re),
                        ParamPtr(b64_im), ParamPtr(y), ParamPtr(incy)};
  void** kernel_params = problem.is64 ? params64 : params32;

  const unsigned grid = static_cast<unsigned>((problem.n + kHpmvBlockThreads - 1) /
                                              kHpmvBlockThreads);
  const int launch_rc = static_cast<int>(api.launch_kernel(
      func, grid, 1, 1, kHpmvBlockThreads, 1, 1, 0,
      reinterpret_cast<CUstream>(problem.stream), kernel_params, nullptr));
  if (launch_rc != CUDA_SUCCESS) {
    // 内核未入队 → 释放安全；上层计数归因后**绝不转发**（cublas_hpmv.cc 契约）。
    return launch_rc;
  }
  HpmvCounter().fetch_add(1, std::memory_order_relaxed);
  return 0;
}

uint64_t HpmvLaunchCount() {
  return HpmvCounter().load(std::memory_order_relaxed);
}

}  // namespace kernels
}  // namespace opencuda
