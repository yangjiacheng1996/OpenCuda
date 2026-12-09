// OpenCuda · 自写内核 · 元素级 axpy/scal 的**主机侧启动器**（CUDA 驱动 API · SA-0112）
//
// 机制与 gemm_half_launcher.cc **完全同款**（三条硬约束、按上下文缓存模块、错误绝不
// 吞掉）。差异：加载 axpy_scal_kernel.cu 的 PTX（20 个入口），按 (kind, alpha 投递)
// 选函数并组装 kernelParams。
//
// ⚠️ 本文件**不定义任何 opencuda_* 钩子**（会编进所有 kernels=ON 产物 → 与 cublasLt
// 的导出集撞名）；观测钩子在 src/libcudart/cublas/cublas_axpy_scal.cc。

#include "kernels/axpy_scal_launcher.h"

#include <cuda.h>  // 只取类型与枚举；下面一个驱动函数都不直接调用

#include <dlfcn.h>

#include <atomic>
#include <mutex>
#include <unordered_map>

#include "axpy_scal_kernel_ptx.h"  // 由 tools/kernels/ptx_to_header.py 自动生成

namespace opencuda {
namespace kernels {
namespace {

// ── 驱动函数指针（自写 + 字符串 dlsym，不受改名宏影响；与 gemm 启动器同款）──────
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

// ── 20 个内核入口名（[kind][asrc]；asrc 0=按值 alpha, 1=设备指针 alpha）──────────
const char* const kKernelNames[10][2] = {
    {"op_axpy_f32_va", "op_axpy_f32_da"},        // Saxpy
    {"op_axpy_f64_va", "op_axpy_f64_da"},        // Daxpy
    {"op_axpy_c32_va", "op_axpy_c32_da"},        // Caxpy
    {"op_axpy_c64_va", "op_axpy_c64_da"},        // Zaxpy
    {"op_scal_f32_va", "op_scal_f32_da"},        // Sscal
    {"op_scal_f64_va", "op_scal_f64_da"},        // Dscal
    {"op_scal_c32_va", "op_scal_c32_da"},        // Cscal
    {"op_scal_f32c32_va", "op_scal_f32c32_da"},  // Csscal
    {"op_scal_c64_va", "op_scal_c64_da"},        // Zscal
    {"op_scal_f64c64_va", "op_scal_f64c64_da"},  // Zdscal
};

// 按上下文缓存的模块 + 20 个函数。
struct KernelFunctions {
  CUfunction fn[10][2] = {};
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

std::atomic<uint64_t>& LaunchCounter() {
  static std::atomic<uint64_t>* c = new std::atomic<uint64_t>(0);
  return *c;
}
std::atomic<uint64_t>& AxpyCounter() {
  static std::atomic<uint64_t>* c = new std::atomic<uint64_t>(0);
  return *c;
}
std::atomic<uint64_t>& ScalCounter() {
  static std::atomic<uint64_t>* c = new std::atomic<uint64_t>(0);
  return *c;
}

// blockDim（与内核的 grid-stride 循环配套；内核不依赖具体值）。
constexpr unsigned kBlockThreads = 256;

CUresult ResolveFunctions(const DriverApi& api, CUcontext context, KernelFunctions* out) {
  std::lock_guard<std::mutex> guard(ModuleMutex());
  auto& cache = ModuleCache();
  const auto it = cache.find(context);
  if (it != cache.end()) {
    *out = it->second.functions;
    return CUDA_SUCCESS;
  }
  ModuleEntry entry;
  CUresult rc = api.module_load_data(&entry.module, kaxpy_scal_kernel_ptx);
  if (rc != CUDA_SUCCESS) return rc;
  for (int kind = 0; kind < 10; ++kind) {
    for (int asrc = 0; asrc < 2; ++asrc) {
      rc = api.module_get_function(&entry.functions.fn[kind][asrc], entry.module,
                                   kKernelNames[kind][asrc]);
      if (rc != CUDA_SUCCESS) {
        api.module_unload(entry.module);
        return rc;  // 任一取不到 → 卸载并原样返回（绝不吞掉）。
      }
    }
  }
  cache.emplace(context, entry);
  *out = entry.functions;
  return CUDA_SUCCESS;
}

// 去掉 const 取地址（cuLaunchKernel 的 kernelParams 是「指向各参数值的指针」数组）。
template <typename T>
inline void* ParamPtr(const T& value) {
  return const_cast<void*>(static_cast<const void*>(&value));
}

}  // namespace

int LaunchAxpyScal(const AxpyScalProblem& problem) {
  const DriverApi& api = GetDriverApi();
  if (!api.ok) return CUDA_ERROR_NOT_INITIALIZED;

  CUcontext context = nullptr;
  CUresult rc = api.ctx_get_current(&context);
  if (rc != CUDA_SUCCESS) return static_cast<int>(rc);
  if (context == nullptr) return kAxpyScalNoContext;  // 无当前上下文 → 上层转发放行。

  KernelFunctions functions;
  rc = ResolveFunctions(api, context, &functions);
  if (rc != CUDA_SUCCESS) return static_cast<int>(rc);

  const int kind = static_cast<int>(problem.kind);
  if (kind < 0 || kind >= 10) return CUDA_ERROR_INVALID_VALUE;
  const int asrc = (problem.asrc == kAxpyScalAlphaDevice) ? 1 : 0;
  const CUfunction func = functions.fn[kind][asrc];
  if (func == nullptr) return CUDA_ERROR_INVALID_VALUE;

  // grid：grid-stride 循环 → 封顶即可（n 再大也正确，只是分批）。
  unsigned long long g = static_cast<unsigned long long>(problem.n > 0 ? problem.n : 0);
  g = (g + kBlockThreads - 1) / kBlockThreads;
  if (g == 0) g = 1;
  if (g > 0x100000ULL) g = 0x100000ULL;
  const unsigned grid = static_cast<unsigned>(g);

  // 参数局部变量必须在**外层作用域**（kernel_params 指向它们；launch_kernel 在其后调用，
  // 若声明在分支内会变成悬垂指针）。alpha 参数：设备指针模式传「设备指针变量的地址」，
  // 按值模式传「主机值地址」。
  const bool is_axpy = (kind <= 3);  // 前 4 个 kind 是 axpy
  void* x = const_cast<void*>(problem.x);
  void* y = problem.y;  // scal 不用（kernel_params 不填它）
  long long n = problem.n;
  long long incx = problem.incx;
  long long incy = problem.incy;  // scal 不用
  // dalpha：内核参数是「设备指针（按值）」→ kernelParams[0] 必须指向一个存放该指针的
  //   变量 → 用本地副本的地址（problem 是 const 引用，不能直接取其成员地址再 static_cast）。
  // valpha：kernelParams[0] 直接是主机值地址（problem.alpha_value 本身就指向值）。
  void* alpha_dev_local = const_cast<void*>(problem.alpha_dev);
  void* alpha_param = (asrc == 1) ? static_cast<void*>(&alpha_dev_local)
                                  : const_cast<void*>(problem.alpha_value);
  void* kernel_params[6];
  if (is_axpy) {
    kernel_params[0] = alpha_param;
    kernel_params[1] = ParamPtr(x);
    kernel_params[2] = ParamPtr(y);
    kernel_params[3] = ParamPtr(n);
    kernel_params[4] = ParamPtr(incx);
    kernel_params[5] = ParamPtr(incy);
  } else {
    kernel_params[0] = alpha_param;
    kernel_params[1] = ParamPtr(x);
    kernel_params[2] = ParamPtr(n);
    kernel_params[3] = ParamPtr(incx);
  }

  const int launch_rc = static_cast<int>(api.launch_kernel(
      func, grid, 1, 1, kBlockThreads, 1, 1, 0,
      reinterpret_cast<CUstream>(problem.stream), kernel_params, nullptr));
  if (launch_rc != CUDA_SUCCESS) return launch_rc;

  LaunchCounter().fetch_add(1, std::memory_order_relaxed);
  if (is_axpy) AxpyCounter().fetch_add(1, std::memory_order_relaxed);
  else ScalCounter().fetch_add(1, std::memory_order_relaxed);
  return 0;
}

uint64_t AxpyScalLaunchCount() {
  return LaunchCounter().load(std::memory_order_relaxed);
}
uint64_t AxpyScalAxpyCount() {
  return AxpyCounter().load(std::memory_order_relaxed);
}
uint64_t AxpyScalScalCount() {
  return ScalCounter().load(std::memory_order_relaxed);
}

}  // namespace kernels
}  // namespace opencuda