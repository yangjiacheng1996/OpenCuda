// OpenCuda · 自写内核 · fp16/bf16 GEMM 的**主机侧启动器**（CUDA 驱动 API）
//
// 任务：T-kernel-fp16-bf16-gemm · SA-0094
//
// 机制与 gemm_launcher.cc（fp32）**完全同款**（三条硬约束、按上下文缓存模块、
// 错误绝不吞掉 —— 理由见那个文件的头注释，此处不重复）。差异：
//
//   * 加载的 PTX 是 gemm_half_kernel.cu（内核名 gemm_f16_f32acc /
//     gemm_bf16_f32acc），一个模块里取**两个**函数；
//   * 参数多一个 bias 指针（可为 nullptr）+ 标志位里的 bias 位；
//   * fp16 / bf16 各自的启动计数。
//
// ⚠️ 本批**不接路由**（cublasLtMatmul 的 23 条准入判据一字未动）——
//    调用方只有单元测试与差分探针（接线 = SA-0095）。

#include "kernels/gemm_half_launcher.h"

#include <cuda.h>   // 只取**类型与枚举**；下面一个驱动函数都不直接调用

#include <dlfcn.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "gemm_half_kernel_ptx.h"   // 由 tools/kernels/ptx_to_header.py 自动生成

namespace opencuda {
namespace kernels {
namespace {

// ── 驱动函数的函数指针类型（与 gemm_launcher.cc 同款：自己写 + 字符串 dlsym，
//    不受 __CUDA_API_PTSZ 改名宏影响）───────────────────────────────────────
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

// ── 按上下文缓存的模块（一个模块里放 fp16 / bf16 两个函数）─────────────────
struct ModuleEntry {
  CUmodule module = nullptr;
  CUfunction f16 = nullptr;
  CUfunction bf16 = nullptr;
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

std::atomic<uint64_t>& HalfLaunchCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

std::atomic<uint64_t>& Bf16LaunchCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

// 与内核里的分块参数一致（gemm_half_kernel.cu）。
// ⚠️ 两边必须一致：启动器算 grid/block，内核按 tile 装载。
constexpr unsigned int kTileM = 64;
constexpr unsigned int kTileN = 64;
constexpr unsigned int kBlockThreads = 128;

// cuLaunchKernel 的 kernelParams 是「指向各个参数值的指针」数组；
// 这个小工具只做「去掉 const」的地址转换（与 gemm_launcher.cc 同款）。
template <typename T>
inline void* ParamPtr(T* value) {
  return const_cast<void*>(static_cast<const void*>(value));
}

// 取（并在必要时加载）当前上下文里的模块与两个内核函数。
CUresult ResolveKernelFunctions(const DriverApi& api, CUcontext context,
                                CUfunction* out_f16, CUfunction* out_bf16) {
  std::lock_guard<std::mutex> guard(ModuleMutex());
  auto& cache = ModuleCache();
  const auto it = cache.find(context);
  if (it != cache.end()) {
    *out_f16 = it->second.f16;
    *out_bf16 = it->second.bf16;
    return CUDA_SUCCESS;
  }

  ModuleEntry entry;
  CUresult rc = api.module_load_data(&entry.module, kgemm_half_kernel_ptx);
  if (rc != CUDA_SUCCESS) {
    return rc;
  }
  rc = api.module_get_function(&entry.f16, entry.module, "gemm_f16_f32acc");
  if (rc != CUDA_SUCCESS) {
    api.module_unload(entry.module);
    return rc;
  }
  rc = api.module_get_function(&entry.bf16, entry.module, "gemm_bf16_f32acc");
  if (rc != CUDA_SUCCESS) {
    api.module_unload(entry.module);
    return rc;
  }
  cache.emplace(context, entry);
  *out_f16 = entry.f16;
  *out_bf16 = entry.bf16;
  return CUDA_SUCCESS;
}

// 组装并启动（fp16 / bf16 共用；function 由调用方选好）。
int LaunchImpl(const DriverApi& api, CUfunction function,
               const GemmHalfProblem& problem) {
  // ── 组装内核参数（顺序与内核形参逐字一致）────────────────────────────────
  const void* a_ptr = problem.a;
  const void* b_ptr = problem.b;
  const void* c_ptr = problem.c;
  void* d_ptr = problem.d;
  const void* bias_ptr = problem.bias;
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
  if (problem.bias != nullptr) {
    flags |= kGemmHalfFlagBias;
  }
  const float alpha = problem.alpha;
  const float beta = problem.beta;

  void* kernel_params[] = {
      ParamPtr(&a_ptr),  ParamPtr(&b_ptr),  ParamPtr(&c_ptr), ParamPtr(&d_ptr),
      ParamPtr(&bias_ptr), ParamPtr(&m),    ParamPtr(&n),     ParamPtr(&k),
      ParamPtr(&lda),    ParamPtr(&ldb),    ParamPtr(&ldc),   ParamPtr(&ldd),
      ParamPtr(&flags),  ParamPtr(&alpha),  ParamPtr(&beta)};

  const unsigned int grid_x =
      (static_cast<unsigned int>(n) + kTileN - 1) / kTileN;
  const unsigned int grid_y =
      (static_cast<unsigned int>(m) + kTileM - 1) / kTileM;

  return static_cast<int>(api.launch_kernel(
      function, grid_x, grid_y, 1, kBlockThreads, 1, 1, 0,
      reinterpret_cast<CUstream>(problem.stream), kernel_params, nullptr));
}

}  // namespace

int LaunchGemmHalf(const GemmHalfProblem& problem) {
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
    return kGemmNoContext;   // 没有当前上下文 → 上层转发放行。
  }

  CUfunction f16 = nullptr;
  CUfunction bf16 = nullptr;
  rc = ResolveKernelFunctions(api, context, &f16, &bf16);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  const int launch_rc = LaunchImpl(api, f16, problem);
  if (launch_rc != CUDA_SUCCESS) {
    return launch_rc;
  }

  HalfLaunchCounter().fetch_add(1, std::memory_order_relaxed);
  return 0;
}

int LaunchGemmBf16(const GemmHalfProblem& problem) {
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
    return kGemmNoContext;   // 没有当前上下文 → 上层转发放行。
  }

  CUfunction f16 = nullptr;
  CUfunction bf16 = nullptr;
  rc = ResolveKernelFunctions(api, context, &f16, &bf16);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  const int launch_rc = LaunchImpl(api, bf16, problem);
  if (launch_rc != CUDA_SUCCESS) {
    return launch_rc;
  }

  Bf16LaunchCounter().fetch_add(1, std::memory_order_relaxed);
  return 0;
}

uint64_t GemmHalfLaunchCount() {
  return HalfLaunchCounter().load(std::memory_order_relaxed);
}

uint64_t GemmBf16LaunchCount() {
  return Bf16LaunchCounter().load(std::memory_order_relaxed);
}

}  // namespace kernels
}  // namespace opencuda

// ── 产物侧的观测入口（与 opencuda_gemm_fp32_launch_count 同款契约）──────────
//
// 名字带 opencuda_ 前缀 → 被承载清单的 hook_patterns 放行。
// ⚠️ 用**通用名**（不是 opencuda_cublas_* / opencuda_cudnn_*）：
//    cublas 产物的 hook 前缀收窄为 opencuda_cublas_*、cudnn 为 opencuda_cudnn_*
//    → 这两个钩子只会出现在 libcublasLt.so.13 里（与
//    opencuda_gemm_fp32_launch_count 同一处置，CMakeLists 的导出集互斥体检）。
//
// 用途：单元测试 / 差分探针 / SA-0095 接线后区分「本地路径」与「转发路径」。
extern "C" uint64_t opencuda_gemm_half_launch_count(void) {
  return opencuda::kernels::GemmHalfLaunchCount();
}

extern "C" uint64_t opencuda_gemm_bf16_launch_count(void) {
  return opencuda::kernels::GemmBf16LaunchCount();
}