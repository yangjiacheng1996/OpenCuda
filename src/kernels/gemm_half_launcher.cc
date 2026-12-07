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
//
// SA-0096：同一模块里还有 GEMV 专用路径的四个入口（gemv_row/col × f16/bf16，
// m==1 或 n==1 的 decode 小形状用 —— 见 gemm_half_kernel.cu 头部注释）。
struct KernelFunctions {
  CUfunction wmma_f16 = nullptr;
  CUfunction wmma_bf16 = nullptr;
  CUfunction gemv_row_f16 = nullptr;
  CUfunction gemv_row_bf16 = nullptr;
  CUfunction gemv_col_f16 = nullptr;
  CUfunction gemv_col_bf16 = nullptr;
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

std::atomic<uint64_t>& HalfLaunchCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

std::atomic<uint64_t>& Bf16LaunchCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

// SA-0096：GEMV 专用路径的启动计数（fp16 + bf16 合计 —— 观测「decode 小形状
// 走了专用路径」的次数；分 dtype 的计数仍看上面两个）。
std::atomic<uint64_t>& GemvLaunchCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

// 与内核里的分块参数一致（gemm_half_kernel.cu）。
// ⚠️ 两边必须一致：启动器算 grid/block，内核按 tile 装载。
constexpr unsigned int kTileM = 64;
constexpr unsigned int kTileN = 64;
constexpr unsigned int kBlockThreads = 128;
// GEMV 专用路径：一个 block 一个输出（与内核的 kGemvBlockThreads 一致）。
constexpr unsigned int kGemvBlockThreads = 256;

// cuLaunchKernel 的 kernelParams 是「指向各个参数值的指针」数组；
// 这个小工具只做「去掉 const」的地址转换（与 gemm_launcher.cc 同款）。
template <typename T>
inline void* ParamPtr(T* value) {
  return const_cast<void*>(static_cast<const void*>(value));
}

// 取（并在必要时加载）当前上下文里的模块与全部内核函数。
CUresult ResolveKernelFunctions(const DriverApi& api, CUcontext context,
                                KernelFunctions* out) {
  std::lock_guard<std::mutex> guard(ModuleMutex());
  auto& cache = ModuleCache();
  const auto it = cache.find(context);
  if (it != cache.end()) {
    *out = it->second.functions;
    return CUDA_SUCCESS;
  }

  ModuleEntry entry;
  CUresult rc = api.module_load_data(&entry.module, kgemm_half_kernel_ptx);
  if (rc != CUDA_SUCCESS) {
    return rc;
  }
  // 六个入口：WMMA 两个（gemm_*）+ GEMV 四个（gemv_row/col_*，SA-0096）。
  // 任一取不到 → 卸载模块并原样返回错误（绝不吞掉）。
  struct {
    const char* name;
    CUfunction* slot;
  } lookups[] = {
      {"gemm_f16_f32acc", &entry.functions.wmma_f16},
      {"gemm_bf16_f32acc", &entry.functions.wmma_bf16},
      {"gemv_row_f16_f32acc", &entry.functions.gemv_row_f16},
      {"gemv_row_bf16_f32acc", &entry.functions.gemv_row_bf16},
      {"gemv_col_f16_f32acc", &entry.functions.gemv_col_f16},
      {"gemv_col_bf16_f32acc", &entry.functions.gemv_col_bf16},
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

// 一次启动的目标（函数 + grid/block + 是否 GEMV 路径）。
struct LaunchTarget {
  CUfunction function = nullptr;
  unsigned int grid_x = 1;
  unsigned int grid_y = 1;
  unsigned int block_x = kBlockThreads;
  bool gemv = false;
};

// 按问题形状选内核（SA-0096 的分派点）：
//
//   m == 1        → gemv_col（输出 D(0,j)，j = 0..n-1）；
//   n == 1        → gemv_row（输出 D(i,0)，i = 0..m-1）——
//                   torch 真实 decode 派发的方向（SA-0095 §3.1 官方 trace）；
//   其余（m>1 且 n>1）→ WMMA 原路径（**逐位稳定红线**：grid/tile 一字不动）。
//
// m == 1 且 n == 1 → gemv_col（grid = 1，单输出点积）。
//
// grid 与内核的两种并行模式配套（gemm_half_kernel.cu 的 GEMV 注释块）：
//   流式矩阵 p 维连续（模式 1，block-per-output + 归约）→ grid = 输出数；
//   流式矩阵 p 维跨步（模式 2，thread-per-output + p 循环）→ grid = ceil(输出数/256)。
//   模式判据必须与内核逐字一致（两个翻译单元的同一类坑，GemmFlag 同款）。
LaunchTarget SelectTarget(const KernelFunctions& functions,
                          const GemmHalfProblem& problem, bool is_fp16) {
  LaunchTarget target;
  if (problem.m == 1) {
    target.function = is_fp16 ? functions.gemv_col_f16 : functions.gemv_col_bf16;
    // 内核 GemvColHalfBody：b_contig = (row_b == trans_b)。
    const bool b_contig = (problem.row_major_b == problem.trans_b);
    target.grid_x = b_contig
                        ? static_cast<unsigned int>(problem.n)
                        : (static_cast<unsigned int>(problem.n) +
                           kGemvBlockThreads - 1) / kGemvBlockThreads;
    target.block_x = kGemvBlockThreads;
    target.gemv = true;
  } else if (problem.n == 1) {
    target.function = is_fp16 ? functions.gemv_row_f16 : functions.gemv_row_bf16;
    // 内核 GemvRowHalfBody：a_contig = (row_a != trans_a)。
    const bool a_contig = (problem.row_major_a != problem.trans_a);
    target.grid_x = a_contig
                        ? static_cast<unsigned int>(problem.m)
                        : (static_cast<unsigned int>(problem.m) +
                           kGemvBlockThreads - 1) / kGemvBlockThreads;
    target.block_x = kGemvBlockThreads;
    target.gemv = true;
  } else {
    target.function = is_fp16 ? functions.wmma_f16 : functions.wmma_bf16;
    target.grid_x =
        (static_cast<unsigned int>(problem.n) + kTileN - 1) / kTileN;
    target.grid_y =
        (static_cast<unsigned int>(problem.m) + kTileM - 1) / kTileM;
  }
  return target;
}

// 组装并启动（fp16 / bf16 / WMMA / GEMV 共用；target 由调用方选好）。
int LaunchImpl(const DriverApi& api, const LaunchTarget& target,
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

  return static_cast<int>(api.launch_kernel(
      target.function, target.grid_x, target.grid_y, 1, target.block_x, 1, 1,
      0, reinterpret_cast<CUstream>(problem.stream), kernel_params, nullptr));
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

  KernelFunctions functions;
  rc = ResolveKernelFunctions(api, context, &functions);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  const LaunchTarget target = SelectTarget(functions, problem, /*is_fp16=*/true);
  const int launch_rc = LaunchImpl(api, target, problem);
  if (launch_rc != CUDA_SUCCESS) {
    return launch_rc;
  }

  HalfLaunchCounter().fetch_add(1, std::memory_order_relaxed);
  if (target.gemv) {
    GemvLaunchCounter().fetch_add(1, std::memory_order_relaxed);
  }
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

  KernelFunctions functions;
  rc = ResolveKernelFunctions(api, context, &functions);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  const LaunchTarget target = SelectTarget(functions, problem, /*is_fp16=*/false);
  const int launch_rc = LaunchImpl(api, target, problem);
  if (launch_rc != CUDA_SUCCESS) {
    return launch_rc;
  }

  Bf16LaunchCounter().fetch_add(1, std::memory_order_relaxed);
  if (target.gemv) {
    GemvLaunchCounter().fetch_add(1, std::memory_order_relaxed);
  }
  return 0;
}

uint64_t GemmHalfLaunchCount() {
  return HalfLaunchCounter().load(std::memory_order_relaxed);
}

uint64_t GemmBf16LaunchCount() {
  return Bf16LaunchCounter().load(std::memory_order_relaxed);
}

uint64_t GemmHalfGemvCount() {
  return GemvLaunchCounter().load(std::memory_order_relaxed);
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

// SA-0096：GEMV 专用路径（m==1 或 n==1 的 decode 小形状）的启动计数
// （fp16 + bf16 合计）。用途：端到端复跑时区分「decode 走了专用路径」
// 与「走了 WMMA 路径」（归因数据，见 SA-0096 报告）。
extern "C" uint64_t opencuda_gemm_half_gemv_count(void) {
  return opencuda::kernels::GemmHalfGemvCount();
}