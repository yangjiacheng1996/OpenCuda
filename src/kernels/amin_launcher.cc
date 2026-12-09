// OpenCuda · 自写内核 · amin 比较归约设备内核的**主机侧启动器**（CUDA 驱动 API · SA-0117）
//
// 机制与 reduce_launcher.cc（SA-0114）**完全同款**（三条硬约束、按上下文缓存模块、
// 错误绝不吞掉）。差异：加载 amin_kernel.cu 的 PTX（4 个入口），单块启动
// （grid=1, block=256，与内核共享数组尺寸配套）；**带同步回抄**（归约结果是单值，
// v1 / HOST 模式契约要求调用返回后主机可见）：staging 分配 → 启动 → 流同步 →
// DtoH → 释放。
//
// ⚠ 本文件**不定义任何 opencuda_* 钩子**（会编进所有 kernels=ON 产物 → 与 cublasLt
// 的导出集撞名）；观测钩子在 src/libcudart/cublas/cublas_l1_index.cc。

#include "kernels/amin_launcher.h"

#include <cuda.h>  // 只取类型与枚举；下面一个驱动函数都不直接调用

#include <dlfcn.h>

#include <atomic>
#include <mutex>
#include <unordered_map>

#include "amin_kernel_ptx.h"  // 由 tools/kernels/ptx_to_header.py 自动生成

namespace opencuda {
namespace kernels {
namespace {

// ── 驱动函数指针（自写 + 字符串 dlsym，不受改名宏影响；与 reduce 启动器同款）──
using CtxGetCurrentFn = CUresult (*)(CUcontext*);
using ModuleLoadDataFn = CUresult (*)(CUmodule*, const void*);
using ModuleGetFunctionFn = CUresult (*)(CUfunction*, CUmodule, const char*);
using ModuleUnloadFn = CUresult (*)(CUmodule);
using LaunchKernelFn = CUresult (*)(CUfunction, unsigned, unsigned, unsigned, unsigned,
                                    unsigned, unsigned, unsigned, CUstream, void**, void**);
using MemAllocFn = CUresult (*)(CUdeviceptr*, size_t);
using MemFreeFn = CUresult (*)(CUdeviceptr);
using StreamSyncFn = CUresult (*)(CUstream);
using MemcpyDtoHFn = CUresult (*)(void*, CUdeviceptr, size_t);

struct DriverApi {
  CtxGetCurrentFn ctx_get_current = nullptr;
  ModuleLoadDataFn module_load_data = nullptr;
  ModuleGetFunctionFn module_get_function = nullptr;
  ModuleUnloadFn module_unload = nullptr;
  LaunchKernelFn launch_kernel = nullptr;
  MemAllocFn mem_alloc = nullptr;
  MemFreeFn mem_free = nullptr;
  StreamSyncFn stream_sync = nullptr;
  MemcpyDtoHFn memcpy_dtoh = nullptr;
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
    api.mem_alloc = reinterpret_cast<MemAllocFn>(dlsym(handle, "cuMemAlloc_v2"));
    api.mem_free = reinterpret_cast<MemFreeFn>(dlsym(handle, "cuMemFree_v2"));
    api.stream_sync = reinterpret_cast<StreamSyncFn>(dlsym(handle, "cuStreamSynchronize"));
    api.memcpy_dtoh = reinterpret_cast<MemcpyDtoHFn>(dlsym(handle, "cuMemcpyDtoH_v2"));
    api.ok = api.ctx_get_current && api.module_load_data && api.module_get_function &&
             api.module_unload && api.launch_kernel && api.mem_alloc && api.mem_free &&
             api.stream_sync && api.memcpy_dtoh;
  });
  return api;
}

// ── 4 个内核入口名（kind 0-3）──────────────────────────────────────────────────
const char* const kAminKernelNames[4] = {
    "op_amin_f32",  // Isamin
    "op_amin_f64",  // Idamin
    "op_amin_c32",  // Icamin（re/im 分量指针）
    "op_amin_c64",  // Izamin（re/im 分量指针）
};

// 按上下文缓存的模块 + 函数。
struct KernelFunctions {
  CUfunction fn[4] = {};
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

std::atomic<uint64_t>& AminCounter() {
  static std::atomic<uint64_t>* c = new std::atomic<uint64_t>(0);
  return *c;
}

// blockDim（与内核共享数组 [256] 与固定树合并配套；内核不依赖其他值）。
constexpr unsigned kAminBlockThreads = 256;

// 去掉 const 取地址（cuLaunchKernel 的 kernelParams 是「指向各参数值的指针」数组；
// 与 reduce_launcher.cc 同款已验证模式）。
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
  CUresult rc = api.module_load_data(&entry.module, kamin_kernel_ptx);
  if (rc != CUDA_SUCCESS) return rc;
  for (int kind = 0; kind < 4; ++kind) {
    rc = api.module_get_function(&entry.functions.fn[kind], entry.module, kAminKernelNames[kind]);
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

int LaunchAmin(const AminProblem& problem, void* host_result, int result_bytes) {
  const DriverApi& api = GetDriverApi();
  if (!api.ok) return CUDA_ERROR_NOT_INITIALIZED;

  CUcontext context = nullptr;
  CUresult rc = api.ctx_get_current(&context);
  if (rc != CUDA_SUCCESS) return static_cast<int>(rc);
  if (context == nullptr) return kAminNoContext;  // 无当前上下文 → 上层转发放行。

  const int kind = static_cast<int>(problem.kind);
  if (kind < 0 || kind >= 4) return CUDA_ERROR_INVALID_VALUE;
  if (result_bytes != 4 && result_bytes != 8) return CUDA_ERROR_INVALID_VALUE;

  KernelFunctions functions;
  rc = ResolveFunctions(api, context, &functions);
  if (rc != CUDA_SUCCESS) return static_cast<int>(rc);
  const CUfunction func = functions.fn[kind];
  if (func == nullptr) return CUDA_ERROR_INVALID_VALUE;

  // staging（long long 8B；内核写 1-based 索引）。每次调用独立分配 → 并发安全
  // （cuMemFree 隐式同步 → 性能不敏感路径可接受；observed=0 的 DoD 完整性路径）。
  CUdeviceptr staging = 0;
  rc = api.mem_alloc(&staging, 8);
  if (rc != CUDA_SUCCESS) return static_cast<int>(rc);

  // 参数局部变量必须在**外层作用域**（kernel_params 指向它们；launch_kernel 在其后
  // 调用，声明在分支内会悬垂）。内核形参是 const T*（只读输入）——const_cast 去
  // const 仅为适配 ParamPtr（reduce 同款模式）；内核绝不写 x。
  void* x = const_cast<void*>(problem.x);
  long long n = problem.n;
  long long inc = problem.inc;
  CUdeviceptr staging_local = staging;
  void* kernel_params[4] = {ParamPtr(x), ParamPtr(n), ParamPtr(inc), ParamPtr(staging_local)};

  const int launch_rc = static_cast<int>(api.launch_kernel(
      func, 1, 1, 1, kAminBlockThreads, 1, 1, 0,
      reinterpret_cast<CUstream>(problem.stream), kernel_params, nullptr));
  if (launch_rc != CUDA_SUCCESS) {
    api.mem_free(staging);  // 内核未入队 → 释放安全。
    return launch_rc;
  }

  // 同步回抄（host_result 非空时）：流同步 → DtoH（小端取低位 result_bytes 字节）。
  if (host_result != nullptr) {
    rc = api.stream_sync(reinterpret_cast<CUstream>(problem.stream));
    if (rc != CUDA_SUCCESS) {
      api.mem_free(staging);
      return static_cast<int>(rc);
    }
    rc = api.memcpy_dtoh(host_result, staging, static_cast<size_t>(result_bytes));
    if (rc != CUDA_SUCCESS) {
      api.mem_free(staging);
      return static_cast<int>(rc);
    }
  }

  const int free_rc = static_cast<int>(api.mem_free(staging));
  if (free_rc != CUDA_SUCCESS) return free_rc;  // 计算已完成但释放失败 → 原样上报（绝不吞掉）。
  AminCounter().fetch_add(1, std::memory_order_relaxed);
  return 0;
}

uint64_t AminLaunchCount() {
  return AminCounter().load(std::memory_order_relaxed);
}

}  // namespace kernels
}  // namespace opencuda
