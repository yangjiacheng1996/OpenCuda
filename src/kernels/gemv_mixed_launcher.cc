// OpenCuda · 自写内核 · 混合精度 GEMV 的主机侧启动器（CUDA 驱动 API · SA-0119）
//
// 机制与 gemm_half_launcher.cc **完全同款**（三条硬约束、按上下文缓存模块、错误
// 绝不吞掉 —— 理由见那个文件的头注释，此处不重复）。差异：
//
//   * 加载的 PTX 是 gemv_mixed_kernel.cu（四个入口 gemv_mixed_{f16_f16, f16_f32,
//     bf16_bf16, bf16_f32}），一个模块里取**四个**函数；
//   * A/x 与 y 元素类型解耦（GemvMixedKind）—— gemm_half 的 C/D 同类型限制表达
//     不了 HSS/TSS（y=fp32）；
//   * 无 bias；grid = len（block-per-output）、block = 256（与内核一致）。

#include "kernels/gemv_mixed_launcher.h"

#include <cuda.h>  // 只取**类型与枚举**；下面一个驱动函数都不直接调用

#include <dlfcn.h>

#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "gemv_mixed_kernel_ptx.h"  // 由 tools/kernels/ptx_to_header.py 自动生成
#include "kernels/gemm_launcher.h"  // kGemmNoContext

namespace opencuda {
namespace kernels {
namespace {

// ── 驱动函数的函数指针类型（与 gemm_half_launcher.cc 同款：自己写 + 字符串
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

// ── 按上下文缓存的模块（一个模块里放四个函数）────────────────────────────────
struct KernelFunctions {
  CUfunction f16_f16 = nullptr;
  CUfunction f16_f32 = nullptr;
  CUfunction bf16_bf16 = nullptr;
  CUfunction bf16_f32 = nullptr;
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

// 与内核里的分块参数一致（gemv_mixed_kernel.cu 的 kGemvMixedBlockThreads）。
constexpr unsigned int kGemvMixedBlockThreads = 256;

// cuLaunchKernel 的 kernelParams 是「指向各个参数值的指针」数组；这个小工具只做
// 「去掉 const」的地址转换（与 gemm_half_launcher.cc 同款）。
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
  CUresult rc = api.module_load_data(&entry.module, kgemv_mixed_kernel_ptx);
  if (rc != CUDA_SUCCESS) {
    return rc;
  }
  // 四个入口（AType × YType）；任一取不到 → 卸载模块并原样返回错误（绝不吞掉）。
  struct {
    const char* name;
    CUfunction* slot;
  } lookups[] = {
      {"gemv_mixed_f16_f16", &entry.functions.f16_f16},
      {"gemv_mixed_f16_f32", &entry.functions.f16_f32},
      {"gemv_mixed_bf16_bf16", &entry.functions.bf16_bf16},
      {"gemv_mixed_bf16_f32", &entry.functions.bf16_f32},
  };
  for (const auto& lookup : lookups) {
    rc = api.module_get_function(lookup.slot, entry.module, lookup.name);
    if (rc != CUDA_SUCCESS) {
      api.module_unload(entry.module);
      return rc;
    }
  }
  cache.emplace(context, entry);
  *out = entry.functions;
  return CUDA_SUCCESS;
}

CUfunction SelectFunction(const KernelFunctions& functions, GemvMixedKind kind) {
  switch (kind) {
    case GemvMixedKind::kF16F16: return functions.f16_f16;
    case GemvMixedKind::kF16F32: return functions.f16_f32;
    case GemvMixedKind::kBf16Bf16: return functions.bf16_bf16;
    case GemvMixedKind::kBf16F32: return functions.bf16_f32;
  }
  return nullptr;
}

}  // namespace

int LaunchGemvMixed(GemvMixedKind kind, const GemvMixedProblem& problem) {
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    // 驱动不可用（没装 / 加载失败）→ 报「未初始化」（上层映射，不伪造成功）。
    return CUDA_ERROR_NOT_INITIALIZED;
  }

  CUcontext context = nullptr;
  CUresult rc = api.ctx_get_current(&context);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  if (context == nullptr) {
    return kGemmNoContext;  // 没有当前上下文 → 上层转发放行。
  }

  KernelFunctions functions;
  rc = ResolveKernelFunctions(api, context, &functions);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  CUfunction function = SelectFunction(functions, kind);
  if (function == nullptr) {
    return CUDA_ERROR_INVALID_VALUE;  // 防御：未知 Kind（正常路径不会到）。
  }

  // ── 组装内核参数（顺序与内核形参逐字一致：a, x, y, len, k, lda, trans,
  //    alpha, beta）──────────────────────────────────────────────────────────
  const void* a_ptr = problem.a;
  const void* x_ptr = problem.x;
  void* y_ptr = problem.y;
  int len = problem.len;
  int k = problem.k;
  int lda = problem.lda;
  int trans = problem.trans ? 1 : 0;
  float alpha = problem.alpha;
  float beta = problem.beta;

  void* kernel_params[] = {
      ParamPtr(&a_ptr), ParamPtr(&x_ptr), ParamPtr(&y_ptr), ParamPtr(&len), ParamPtr(&k),
      ParamPtr(&lda),   ParamPtr(&trans), ParamPtr(&alpha), ParamPtr(&beta),
  };

  // grid = len（block-per-output；内核内 i >= len 防御）；block = 256。
  const unsigned int grid_x = (len > 0) ? static_cast<unsigned int>(len) : 1u;
  return static_cast<int>(api.launch_kernel(function, grid_x, 1, 1, kGemvMixedBlockThreads, 1, 1,
                                            0, reinterpret_cast<CUstream>(problem.stream),
                                            kernel_params, nullptr));
}

}  // namespace kernels
}  // namespace opencuda