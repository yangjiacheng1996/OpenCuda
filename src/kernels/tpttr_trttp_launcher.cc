// OpenCuda · 自写内核 · tpttr/trttp 三角 packed↔full 转换族的主机侧启动器
// （CUDA 驱动 API · SA-0136）
//
// 机制与 spmv_spr_launcher.cc **完全同款**（三条硬约束、按上下文缓存模块、错误
// 绝不吞掉 —— 理由见那个文件的头注释，此处不重复）。差异：
//
//   * 加载的 PTX 是 tpttr_trttp_kernel.cu（**8 个入口**：tpttr_{f32,f64,c32,z64}
//     + trttp_{f32,f64,c32,z64}），一个模块里取全部 8 个函数；
//   * **4 类型**（kF32/kF64/kC32/kZ64 —— 本族全 dtype，复数纯搬运无共轭）；
//   * **无 alpha/beta**（转换族无标量；pointer mode 面不存在 —— tpsv/dgmm 先例）
//     → 不解引用标量、不查指针模式；
//   * **grid-stride 一元素一线程**：blocks = min(ceil(n*lda/256), 65535)，
//     block=256（spmv 同款 GridConfig）。

#include "kernels/tpttr_trttp_launcher.h"

#include <cuda.h>  // 只取**类型与枚举**；下面一个驱动函数都不直接调用

#include <dlfcn.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "tpttr_trttp_kernel_ptx.h"  // 由 tools/kernels/ptx_to_header.py 自动生成
#include "kernels/gemm_launcher.h"    // kGemmNoContext

namespace opencuda {
namespace kernels {
namespace {

// ── 驱动函数的函数指针类型（spmv_spr_launcher.cc 同款：自己写 + 字符串 dlsym）──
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

// ── 按上下文缓存的模块（一个模块里放 8 个函数）────────────────────────────────
struct KernelFunctions {
  CUfunction tpttr[4] = {};
  CUfunction trttp[4] = {};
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
  CUresult rc = api.module_load_data(&entry.module, ktpttr_trttp_kernel_ptx);
  if (rc != CUDA_SUCCESS) {
    return rc;
  }
  // 8 个入口；任一取不到 → 卸载模块并原样返回。
  static const char* const kNames[8] = {
      "tpttr_f32", "tpttr_f64", "tpttr_c32", "tpttr_z64",
      "trttp_f32", "trttp_f64", "trttp_c32", "trttp_z64",
  };
  CUfunction* const kSlots[8] = {
      &entry.functions.tpttr[0], &entry.functions.tpttr[1],
      &entry.functions.tpttr[2], &entry.functions.tpttr[3],
      &entry.functions.trttp[0], &entry.functions.trttp[1],
      &entry.functions.trttp[2], &entry.functions.trttp[3],
  };
  for (int i = 0; i < 8; ++i) {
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

// grid-stride 发射配置（spmv 同款）：blocks = min(ceil(count/256), 65535)。
void GridConfig(int count, unsigned* grid_x) {
  const int per_block = 256;
  int64_t blocks = (static_cast<int64_t>(count > 0 ? count : 1) + per_block - 1) / per_block;
  if (blocks < 1) blocks = 1;
  if (blocks > 65535) blocks = 65535;
  *grid_x = static_cast<unsigned>(blocks);
}

// 发射尾（stream 透传）。
int ApiLaunch(CUfunction function, unsigned grid_x, unsigned block_x, CUstream stream,
              void** kernel_params) {
  const DriverApi& api = GetDriverApi();
  return static_cast<int>(api.launch_kernel(function, grid_x, 1u, 1u, block_x, 1u, 1u, 0, stream,
                                            kernel_params, nullptr));
}

}  // namespace

int LaunchTpttr(TpttrTrttpType type, const TpttrProblem& problem) {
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
  CUfunction function = functions.tpttr[static_cast<size_t>(ti)];

  // ── 组装内核参数（顺序与内核形参逐字一致：ap, a, n, lda, uplo）──
  const void* ap_ptr = problem.ap;
  void* a_ptr = problem.a;
  int n = problem.n;
  int lda = problem.lda;
  int uplo = problem.uplo;
  void* kernel_params[] = {ParamPtr(&ap_ptr), ParamPtr(&a_ptr), ParamPtr(&n),
                           ParamPtr(&lda),    ParamPtr(&uplo)};
  unsigned grid_x = 1;
  GridConfig(n * lda, &grid_x);  // full 侧总元素（含 padding；内核跳过非三角/padding）
  return ApiLaunch(function, grid_x, 256u, reinterpret_cast<CUstream>(problem.stream),
                   kernel_params);
}

int LaunchTrttp(TpttrTrttpType type, const TrttpProblem& problem) {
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
  CUfunction function = functions.trttp[static_cast<size_t>(ti)];

  // ── 组装内核参数（顺序与内核形参逐字一致：a, ap, n, lda, uplo）──
  const void* a_ptr = problem.a;
  void* ap_ptr = problem.ap;
  int n = problem.n;
  int lda = problem.lda;
  int uplo = problem.uplo;
  void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&ap_ptr), ParamPtr(&n),
                           ParamPtr(&lda),   ParamPtr(&uplo)};
  unsigned grid_x = 1;
  GridConfig(n * lda, &grid_x);
  return ApiLaunch(function, grid_x, 256u, reinterpret_cast<CUstream>(problem.stream),
                   kernel_params);
}

}  // namespace kernels
}  // namespace opencuda
