// OpenCuda · 自写内核 · 元素级 rot + rotg 设备内核的**主机侧启动器**（CUDA 驱动 API · SA-0113）
//
// 机制与 axpy_scal_launcher.cc **完全同款**（三条硬约束、按上下文缓存模块、错误绝不
// 吞掉）。差异：加载 rot_kernel.cu 的 PTX（14 个入口），按 (kind, c/s 投递) 选函数
// 并组装 kernelParams；rotg 设备内核单线程（grid=1, block=1）。
//
// ⚠️ 本文件**不定义任何 opencuda_* 钩子**（会编进所有 kernels=ON 产物 → 与 cublasLt
// 的导出集撞名）；观测钩子在 src/libcudart/cublas/cublas_rot.cc。

#include "kernels/rot_launcher.h"

#include <cuda.h>  // 只取类型与枚举；下面一个驱动函数都不直接调用

#include <dlfcn.h>

#include <atomic>
#include <mutex>
#include <unordered_map>

#include "rot_kernel_ptx.h"  // 由 tools/kernels/ptx_to_header.py 自动生成

namespace opencuda {
namespace kernels {
namespace {

// ── 驱动函数指针（自写 + 字符串 dlsym，不受改名宏影响；与 axpy_scal 启动器同款）──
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

// ── 14 个内核入口名（kind 0-5 = rot × {按值 c/s, 设备指针 c/s}；6-7 = rotg 设备内核）──
const char* const kRotKernelNames[8][2] = {
    {"op_rot_f32_va", "op_rot_f32_da"},    // Srot
    {"op_rot_f64_va", "op_rot_f64_da"},    // Drot
    {"op_rot_c32_va", "op_rot_c32_da"},    // Crot（c=float 实、s=float2 复）
    {"op_rot_cs32_va", "op_rot_cs32_da"},  // Csrot（c/s 皆 float）
    {"op_rot_c64_va", "op_rot_c64_da"},    // Zrot（c=double 实、s=double2 复）
    {"op_rot_cd64_va", "op_rot_cd64_da"},  // Zdrot（c/s 皆 double）
    {"op_rotg_f32", nullptr},              // rotg f32 设备内核
    {"op_rotg_f64", nullptr},              // rotg f64
};

// 按上下文缓存的模块 + 函数。
struct KernelFunctions {
  CUfunction fn[8][2] = {};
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

std::atomic<uint64_t>& RotCounter() {
  static std::atomic<uint64_t>* c = new std::atomic<uint64_t>(0);
  return *c;
}
std::atomic<uint64_t>& RotgCounter() {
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
  CUresult rc = api.module_load_data(&entry.module, krot_kernel_ptx);
  if (rc != CUDA_SUCCESS) return rc;
  for (int kind = 0; kind < 8; ++kind) {
    for (int asrc = 0; asrc < 2; ++asrc) {
      const char* name = kRotKernelNames[kind][asrc];
      if (name == nullptr) continue;  // rotg 无 da 变体
      rc = api.module_get_function(&entry.functions.fn[kind][asrc], entry.module, name);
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

int LaunchRot(const RotProblem& problem) {
  const DriverApi& api = GetDriverApi();
  if (!api.ok) return CUDA_ERROR_NOT_INITIALIZED;

  CUcontext context = nullptr;
  CUresult rc = api.ctx_get_current(&context);
  if (rc != CUDA_SUCCESS) return static_cast<int>(rc);
  if (context == nullptr) return kRotNoContext;  // 无当前上下文 → 上层转发放行。

  KernelFunctions functions;
  rc = ResolveFunctions(api, context, &functions);
  if (rc != CUDA_SUCCESS) return static_cast<int>(rc);

  const int kind = static_cast<int>(problem.kind);
  if (kind < 0 || kind >= 8) return CUDA_ERROR_INVALID_VALUE;

  if (kind < 6) {
    // ── rot（元素级）────────────────────────────────────────────────────────
    const int asrc = (problem.psrc == kRotParamDevice) ? 1 : 0;
    const CUfunction func = functions.fn[kind][asrc];
    if (func == nullptr) return CUDA_ERROR_INVALID_VALUE;

    // grid：grid-stride 循环 → 封顶即可（n 再大也正确，只是分批）。
    unsigned long long g = static_cast<unsigned long long>(problem.n > 0 ? problem.n : 0);
    g = (g + kBlockThreads - 1) / kBlockThreads;
    if (g == 0) g = 1;
    if (g > 0x100000ULL) g = 0x100000ULL;
    const unsigned grid = static_cast<unsigned>(g);

    // 参数局部变量必须在**外层作用域**（kernel_params 指向它们；launch_kernel 在其后
    // 调用，声明在分支内会悬垂）。设备指针模式：kernelParams[0/1] 指向「存放设备指针
    // 的本地副本」；按值模式：c_value/s_value 本身就指向主机参数值，直接用作
    // kernelParams[0/1]（cuLaunchKernel 启动时同步拷走 —— 与 axpy_scal 同款）。
    void* x = problem.x;
    void* y = problem.y;
    long long n = problem.n;
    long long incx = problem.incx;
    long long incy = problem.incy;
    void* c_dev_local = const_cast<void*>(problem.c_dev);
    void* s_dev_local = const_cast<void*>(problem.s_dev);
    void* c_param = (asrc == 1) ? static_cast<void*>(&c_dev_local)
                                : const_cast<void*>(problem.c_value);
    void* s_param = (asrc == 1) ? static_cast<void*>(&s_dev_local)
                                : const_cast<void*>(problem.s_value);
    void* kernel_params[7] = {c_param,     s_param,     ParamPtr(x), ParamPtr(y),
                              ParamPtr(n), ParamPtr(incx), ParamPtr(incy)};

    const int launch_rc = static_cast<int>(api.launch_kernel(
        func, grid, 1, 1, kBlockThreads, 1, 1, 0,
        reinterpret_cast<CUstream>(problem.stream), kernel_params, nullptr));
    if (launch_rc != CUDA_SUCCESS) return launch_rc;
    RotCounter().fetch_add(1, std::memory_order_relaxed);
    return 0;
  }

  // ── rotg 设备内核（单线程；a/b in-out、c/s out，全设备指针）──────────────────
  {
    const CUfunction func = functions.fn[kind][0];
    if (func == nullptr) return CUDA_ERROR_INVALID_VALUE;
    void* a_local = problem.a_dev;
    void* b_local = problem.b_dev;
    void* c_local = problem.c_out_dev;
    void* s_local = problem.s_out_dev;
    void* kernel_params[4] = {ParamPtr(a_local), ParamPtr(b_local), ParamPtr(c_local),
                              ParamPtr(s_local)};
    const int launch_rc = static_cast<int>(api.launch_kernel(
        func, 1, 1, 1, 1, 1, 1, 0, reinterpret_cast<CUstream>(problem.stream), kernel_params,
        nullptr));
    if (launch_rc != CUDA_SUCCESS) return launch_rc;
    RotgCounter().fetch_add(1, std::memory_order_relaxed);
    return 0;
  }
}

uint64_t RotLaunchCount() {
  return RotCounter().load(std::memory_order_relaxed);
}
uint64_t RotRotgLaunchCount() {
  return RotgCounter().load(std::memory_order_relaxed);
}

}  // namespace kernels
}  // namespace opencuda
