// OpenCuda · 自写内核 · fp32 GEMM 的**主机侧启动器**（CUDA 驱动 API）
//
// 任务：T-m2-gemm-fp32 · SA-0019
//
// ── 三条硬约束（PM 实测过的坑）────────────────────────────────────────────
//
// 1. **走驱动 API，不走运行时 API**：
//    产物**不链接** libcudart —— 官方 libcublasLt.so.13 的 NEEDED 里既没有
//    libcudart 也没有 libcuda（它运行时 dlopen 驱动），差分探针
//    （tests/differential/lib/probe_cublas.py）也只用驱动 API。
//    若我们走运行时 API，探针进程里会多出一套 cudart 实例；
//    走 cudart 还会给产物新增 NEEDED libcudart.so.13 → 触发差分隔离检查。
//    → 驱动 API 必须**运行时 dlopen("libcuda.so.1")**，构建期不链接。
//
// 2. **用「当前上下文」**（cuCtxGetCurrent）：
//    框架（PyTorch）与差分探针都已经把 primary context 设成当前了。
//    没有当前上下文 → 返回 kGemmNoContext，由上层转发放行。
//    ⚠️ **不要用 cuCtxCreate**：CUDA 13 里它是废弃的 v1（两参数版），
//    按三参数调用 → flags 是垃圾值 → 下一次调用报
//    CUDA_ERROR_INVALID_CONTEXT(201)（PM 实测）。
//
// 3. **模块按上下文缓存**：
//    cuModuleLoadData 加载的模块**与上下文绑定** → 同一个上下文只加载一次，
//    用互斥量保护（多线程下两个线程同时加载会得到两个模块 → 泄漏）。
//
// ── 内核的装载 ─────────────────────────────────────────────────────────────
//
// gemm_kernel.cu → nvcc -ptx → tools/kernels/ptx_to_header.py →
// generated/gemm_kernel_ptx.h 里的 kgemm_kernel_ptx（字符串字面量）。
// 运行时 cuModuleLoadData(&module, kgemm_kernel_ptx) →
// cuModuleGetFunction(&fn, module, "gemm_sgemm_fp32")。
//
// ⚠️ 内核名必须是 **extern "C"** 的 C 名，否则 PTX 里是 mangled 名，
//    cuModuleGetFunction 按 C 名找不到（PM 实测）。
//
// ── 错误语义 ───────────────────────────────────────────────────────────────
//
// **任何驱动错误都原样返回给上层**（AGENTS.md §5.3「不要伪造成功」）：
// 上层把它映射成 cublasStatus_t。

#include "kernels/gemm_launcher.h"

#include <cuda.h>   // 只取**类型与枚举**；下面一个驱动函数都不直接调用

#include <dlfcn.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "gemm_kernel_ptx.h"   // 由 tools/kernels/ptx_to_header.py 自动生成

namespace opencuda {
namespace kernels {
namespace {

// ── 驱动函数的函数指针类型（自己写，不依赖 cuda.h 的宏）────────────────────
//
// ⚠️ cuda.h 里 cuLaunchKernel 等可能被 __CUDA_API_PTSZ 改名
//    （per-thread default stream 编译开关）。我们自己写类型 + 用字符串 dlsym，
//    就完全不受那个宏影响。
using CtxGetCurrentFn = CUresult (*)(CUcontext* ctx);
using ModuleLoadDataFn = CUresult (*)(CUmodule* module, const void* image);
using ModuleGetFunctionFn = CUresult (*)(CUfunction* function, CUmodule module,
                                          const char* name);
using ModuleUnloadFn = CUresult (*)(CUmodule module);
using LaunchKernelFn = CUresult (*)(CUfunction function, unsigned int grid_x,
                                    unsigned int grid_y, unsigned int grid_z,
                                    unsigned int block_x, unsigned int block_y,
                                    unsigned int block_z,
                                    unsigned int shared_mem_bytes, CUstream stream,
                                    void** kernel_params, void** extra);

// 驱动 API 的全部入口（全部 dlsym，构建期不链接）。
struct DriverApi {
  CtxGetCurrentFn ctx_get_current = nullptr;
  ModuleLoadDataFn module_load_data = nullptr;
  ModuleGetFunctionFn module_get_function = nullptr;
  ModuleUnloadFn module_unload = nullptr;
  LaunchKernelFn launch_kernel = nullptr;
  bool ok = false;
};

// dlopen libcuda.so.1（进程内只做一次）。
void* DriverHandle() {
  static void* handle = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  }
  return handle;
}

// 取驱动 API（进程内只解析一次）。
const DriverApi& GetDriverApi() {
  static DriverApi api;
  static std::once_flag once;
  std::call_once(once, []() {
    void* handle = DriverHandle();
    if (handle == nullptr) {
      return;
    }
    api.ctx_get_current = reinterpret_cast<CtxGetCurrentFn>(
        dlsym(handle, "cuCtxGetCurrent"));
    api.module_load_data = reinterpret_cast<ModuleLoadDataFn>(
        dlsym(handle, "cuModuleLoadData"));
    api.module_get_function = reinterpret_cast<ModuleGetFunctionFn>(
        dlsym(handle, "cuModuleGetFunction"));
    api.module_unload = reinterpret_cast<ModuleUnloadFn>(
        dlsym(handle, "cuModuleUnload"));
    api.launch_kernel = reinterpret_cast<LaunchKernelFn>(
        dlsym(handle, "cuLaunchKernel"));
    api.ok = api.ctx_get_current != nullptr &&
             api.module_load_data != nullptr &&
             api.module_get_function != nullptr && api.module_unload != nullptr &&
             api.launch_kernel != nullptr;
  });
  return api;
}

// ── 按上下文缓存的模块 ─────────────────────────────────────────────────────
//
// 模块与上下文绑定 → 换上下文必须重新加载。
struct ModuleEntry {
  CUmodule module = nullptr;
  CUfunction function = nullptr;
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

// 本地路径实际启动过多少次内核（观测钩子，见 gemm_launcher.h）。
std::atomic<uint64_t>& LaunchCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

// 与内核里的分块参数一致（gemm_kernel.cu）。
// ⚠️ 两边必须一致：启动器算 grid/block，内核按 tile 装载。
constexpr unsigned int kTileM = 128;
constexpr unsigned int kTileN = 128;
constexpr unsigned int kBlockX = 16;
constexpr unsigned int kBlockY = 16;

// cuLaunchKernel 的 kernelParams 是「**指向各个参数值的指针**数组」。
//
// 参数变量的类型必须与内核形参**逐字一致**（驱动按形参类型读那几个字节），
// 但数组元素类型是 void* → 指向 const 变量的指针不能隐式转成 void*。
// 这个小工具只做「去掉 const」的地址转换，**不改变被指对象的类型与内容**。
template <typename T>
inline void* ParamPtr(T* value) {
  return const_cast<void*>(static_cast<const void*>(value));
}

// 取（并在必要时加载）当前上下文里的内核函数。
CUresult ResolveKernelFunction(const DriverApi& api, CUcontext context,
                                CUfunction* out_function) {
  std::lock_guard<std::mutex> guard(ModuleMutex());
  auto& cache = ModuleCache();
  const auto it = cache.find(context);
  if (it != cache.end()) {
    *out_function = it->second.function;
    return CUDA_SUCCESS;
  }

  ModuleEntry entry;
  CUresult rc = api.module_load_data(&entry.module, kgemm_kernel_ptx);
  if (rc != CUDA_SUCCESS) {
    return rc;
  }
  rc = api.module_get_function(&entry.function, entry.module, "gemm_sgemm_fp32");
  if (rc != CUDA_SUCCESS) {
    api.module_unload(entry.module);
    return rc;
  }
  cache.emplace(context, entry);
  *out_function = entry.function;
  return CUDA_SUCCESS;
}

}  // namespace

int LaunchGemmFp32(const GemmProblem& problem) {
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    // 驱动不可用（没装 / 加载失败）→ 报「未初始化」。
    // ⚠️ 上层会把它映射成 cublasStatus_t（不伪造成功）。
    return CUDA_ERROR_NOT_INITIALIZED;
  }

  CUcontext context = nullptr;
  CUresult rc = api.ctx_get_current(&context);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  if (context == nullptr) {
    // 没有当前上下文 → 上层转发放行。
    return kGemmNoContext;
  }

  CUfunction function = nullptr;
  rc = ResolveKernelFunction(api, context, &function);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  // ── 组装内核参数 ─────────────────────────────────────────────────────────
  //
  // cuLaunchKernel 的 kernelParams 是「**指向各个参数值的指针**数组」，
  // 顺序必须与内核的形参顺序逐字一致。
  const float* a_ptr = static_cast<const float*>(problem.a);
  const float* b_ptr = static_cast<const float*>(problem.b);
  const float* c_ptr = static_cast<const float*>(problem.c);
  float* d_ptr = static_cast<float*>(problem.d);
  int m = problem.m;
  int n = problem.n;
  int k = problem.k;
  int lda = problem.lda;
  int ldb = problem.ldb;
  int ldc = problem.ldc;
  int ldd = problem.ldd;
  int flags = 0;
  if (problem.trans_a) {
    flags |= kGemmFlagTransA;
  }
  if (problem.trans_b) {
    flags |= kGemmFlagTransB;
  }
  if (problem.row_major_a) {
    flags |= kGemmFlagRowMajorA;
  }
  if (problem.row_major_b) {
    flags |= kGemmFlagRowMajorB;
  }
  if (problem.row_major_c) {
    flags |= kGemmFlagRowMajorC;
  }
  if (problem.row_major_d) {
    flags |= kGemmFlagRowMajorD;
  }
  const float alpha = problem.alpha;
  const float beta = problem.beta;

  void* kernel_params[] = {
      ParamPtr(&a_ptr),  ParamPtr(&b_ptr),  ParamPtr(&c_ptr), ParamPtr(&d_ptr),
      ParamPtr(&m),      ParamPtr(&n),      ParamPtr(&k),
      ParamPtr(&lda),    ParamPtr(&ldb),    ParamPtr(&ldc), ParamPtr(&ldd),
      ParamPtr(&flags),  ParamPtr(&alpha),  ParamPtr(&beta)};

  const unsigned int grid_x = (static_cast<unsigned int>(n) + kTileN - 1) / kTileN;
  const unsigned int grid_y = (static_cast<unsigned int>(m) + kTileM - 1) / kTileM;

  rc = api.launch_kernel(function, grid_x, grid_y, 1, kBlockX, kBlockY, 1, 0,
                         reinterpret_cast<CUstream>(problem.stream), kernel_params,
                         nullptr);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  LaunchCounter().fetch_add(1, std::memory_order_relaxed);
  return 0;
}

uint64_t GemmFp32LaunchCount() {
  return LaunchCounter().load(std::memory_order_relaxed);
}

}  // namespace kernels
}  // namespace opencuda

// ── 产物侧的观测入口 ───────────────────────────────────────────────────────
//
// 名字带 opencuda_ 前缀 → 会被 libcublasLt.so.13 的版本脚本放行
// （global: cublasLt*; opencuda_*;）→ 单元测试可以 dlopen 产物后直接读它，
// 从而**证明**「走的是本地路径」而不是「走的是转发路径」。
//
// ⚠️ 为什么需要它：转发路径与本地路径的**返回值与数值完全一样**
//    （本地路径必须与官方一致才有意义）→ 光看结果无法区分两者。
extern "C" uint64_t opencuda_gemm_fp32_launch_count(void) {
  return opencuda::kernels::GemmFp32LaunchCount();
}
