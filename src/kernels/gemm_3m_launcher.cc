// OpenCuda · 自写内核 · 复数 GEMM 3m（Karatsuba）辅助内核的主机侧启动器 +
// 9 块临时缓冲的 stream-ordered 管理（SA-0116）
//
// 任务：T-cublas-gemm3m-localization · SA-0116
//
// 逐字同构于 gemm_complex_launcher.cc 的三条硬约束（驱动 API 运行时 dlopen /
// 当前上下文 / 模块按上下文缓存）、错误语义（原样透传）、kernelParams 组装。
// **差异**：
//   * 四颗内核（split c/z + combine c/z，同一个 PTX 模块 gemm_3m_kernel.cu）；
//   * 新增 Gemm3mScratchSet：cuMemAllocAsync / cuMemFreeAsync（stream-ordered，
//     同一条 stream → 定序由 stream 保证；NULL/legacy 流可用 —— SA-0116 探针
//     probe_3m_buf B1–B5/D1/E1–E2/G1–G2 钉死）；
//   * 失败注入计数（单测的缓冲失败路径；生产恒 0）。
//
// ⚠ 不导出任何 opencuda_* 文件作用域钩子（编进三个产物；钩子由实现文件导出）。

#include "kernels/gemm_3m_launcher.h"

#include <cuda.h>  // 只取类型与枚举

#include <dlfcn.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "gemm_3m_kernel_ptx.h"  // 由 tools/kernels/ptx_to_header.py 自动生成

namespace opencuda {
namespace kernels {
namespace {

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
using MemAllocAsyncFn = CUresult (*)(CUdeviceptr*, size_t, CUstream);
using MemFreeAsyncFn = CUresult (*)(CUdeviceptr, CUstream);

struct DriverApi {
  CtxGetCurrentFn ctx_get_current = nullptr;
  ModuleLoadDataFn module_load_data = nullptr;
  ModuleGetFunctionFn module_get_function = nullptr;
  ModuleUnloadFn module_unload = nullptr;
  LaunchKernelFn launch_kernel = nullptr;
  MemAllocAsyncFn mem_alloc_async = nullptr;
  MemFreeAsyncFn mem_free_async = nullptr;
  bool ok = false;
  bool ok_alloc = false;  // 缓冲管理子集（split/combine 不需要它）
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
    api.mem_alloc_async = reinterpret_cast<MemAllocAsyncFn>(
        dlsym(handle, "cuMemAllocAsync"));
    if (api.mem_alloc_async == nullptr) {
      // CUDA 12+ 的 _v2 后缀变体（探针实测两个名字都解析得到 —— 双保险）。
      api.mem_alloc_async = reinterpret_cast<MemAllocAsyncFn>(
          dlsym(handle, "cuMemAllocAsync_v2"));
    }
    api.mem_free_async = reinterpret_cast<MemFreeAsyncFn>(
        dlsym(handle, "cuMemFreeAsync"));
    if (api.mem_free_async == nullptr) {
      api.mem_free_async = reinterpret_cast<MemFreeAsyncFn>(
          dlsym(handle, "cuMemFreeAsync_v2"));
    }
    api.ok = api.ctx_get_current != nullptr &&
             api.module_load_data != nullptr &&
             api.module_get_function != nullptr && api.module_unload != nullptr &&
             api.launch_kernel != nullptr;
    api.ok_alloc = api.ok && api.mem_alloc_async != nullptr &&
                   api.mem_free_async != nullptr;
  });
  return api;
}

// ── 按上下文缓存的模块（四颗 3m 内核共享）──────────────────────────────────────
struct ModuleEntry {
  CUmodule module = nullptr;
  CUfunction split_c32 = nullptr;
  CUfunction split_z64 = nullptr;
  CUfunction combine_c32 = nullptr;
  CUfunction combine_z64 = nullptr;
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

std::atomic<uint64_t>& SplitCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}
std::atomic<uint64_t>& CombineCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

// 失败注入槽位（单测用；默认 -1 = 关闭）。语义见头文件：Allocate 中槽位
// index 的分配失败；index < 0 → 全部正常。单线程测试使用（原子 load 足够）。
std::atomic<int>& AllocFailInject() {
  static std::atomic<int>* slot = new std::atomic<int>(-1);
  return *slot;
}

int LoadAllocFailInject() {
  return AllocFailInject().load(std::memory_order_relaxed);
}

// 取（并在必要时加载）当前上下文里的模块 + 四颗内核函数。
CUresult ResolveKernelFunctions(const DriverApi& api, CUcontext context,
                                CUfunction* out_split_c32, CUfunction* out_split_z64,
                                CUfunction* out_combine_c32,
                                CUfunction* out_combine_z64) {
  std::lock_guard<std::mutex> guard(ModuleMutex());
  auto& cache = ModuleCache();
  const auto it = cache.find(context);
  if (it != cache.end()) {
    *out_split_c32 = it->second.split_c32;
    *out_split_z64 = it->second.split_z64;
    *out_combine_c32 = it->second.combine_c32;
    *out_combine_z64 = it->second.combine_z64;
    return CUDA_SUCCESS;
  }

  ModuleEntry entry;
  CUresult rc = api.module_load_data(&entry.module, kgemm_3m_kernel_ptx);
  if (rc != CUDA_SUCCESS) {
    return rc;
  }
  rc = api.module_get_function(&entry.split_c32, entry.module, "gemm_3m_split_fp32cplx");
  if (rc != CUDA_SUCCESS) {
    api.module_unload(entry.module);
    return rc;
  }
  rc = api.module_get_function(&entry.split_z64, entry.module, "gemm_3m_split_fp64cplx");
  if (rc != CUDA_SUCCESS) {
    api.module_unload(entry.module);
    return rc;
  }
  rc = api.module_get_function(&entry.combine_c32, entry.module,
                               "gemm_3m_combine_fp32cplx");
  if (rc != CUDA_SUCCESS) {
    api.module_unload(entry.module);
    return rc;
  }
  rc = api.module_get_function(&entry.combine_z64, entry.module,
                               "gemm_3m_combine_fp64cplx");
  if (rc != CUDA_SUCCESS) {
    api.module_unload(entry.module);
    return rc;
  }
  cache.emplace(context, entry);
  *out_split_c32 = entry.split_c32;
  *out_split_z64 = entry.split_z64;
  *out_combine_c32 = entry.combine_c32;
  *out_combine_z64 = entry.combine_z64;
  return CUDA_SUCCESS;
}

// grid-stride 元素级内核的 grid：ceil(total / 256)，封顶 65535（grid-stride
// 循环覆盖余量；total 可达 ~2^62 → 必须封顶）。
unsigned int GridForElementwise(long long total) {
  if (total <= 0) return 1;
  const long long blocks = (total + 255) / 256;
  return static_cast<unsigned int>(blocks > 65535 ? 65535 : blocks);
}

template <typename T>
inline void* ParamPtr(T* value) {
  return const_cast<void*>(static_cast<const void*>(value));
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// split 启动器
// ════════════════════════════════════════════════════════════════════════════

int LaunchGemm3mSplitC32(const Gemm3mSplitC32Problem& problem) {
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
  CUfunction function = nullptr;
  CUfunction unused = nullptr;
  rc = ResolveKernelFunctions(api, context, &function, &unused, &unused, &unused);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  const cuComplex* a_ptr = static_cast<const cuComplex*>(problem.a);
  float* ar_ptr = problem.ar;
  float* ai_ptr = problem.ai;
  float* u_ptr = problem.u;
  int rows = problem.rows;
  int cols = problem.cols;
  int lda_in = problem.lda_in;

  void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&ar_ptr), ParamPtr(&ai_ptr),
                           ParamPtr(&u_ptr), ParamPtr(&rows), ParamPtr(&cols),
                           ParamPtr(&lda_in)};
  const unsigned int grid = GridForElementwise(static_cast<long long>(rows) * cols);
  rc = api.launch_kernel(function, grid, 1, 1, 256, 1, 1, 0,
                         reinterpret_cast<CUstream>(problem.stream), kernel_params,
                         nullptr);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  SplitCounter().fetch_add(1, std::memory_order_relaxed);
  return 0;
}

int LaunchGemm3mSplitZ64(const Gemm3mSplitZ64Problem& problem) {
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
  CUfunction function = nullptr;
  CUfunction unused = nullptr;
  rc = ResolveKernelFunctions(api, context, &unused, &function, &unused, &unused);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  const cuDoubleComplex* a_ptr = static_cast<const cuDoubleComplex*>(problem.a);
  double* ar_ptr = problem.ar;
  double* ai_ptr = problem.ai;
  double* u_ptr = problem.u;
  int rows = problem.rows;
  int cols = problem.cols;
  int lda_in = problem.lda_in;

  void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&ar_ptr), ParamPtr(&ai_ptr),
                           ParamPtr(&u_ptr), ParamPtr(&rows), ParamPtr(&cols),
                           ParamPtr(&lda_in)};
  const unsigned int grid = GridForElementwise(static_cast<long long>(rows) * cols);
  rc = api.launch_kernel(function, grid, 1, 1, 256, 1, 1, 0,
                         reinterpret_cast<CUstream>(problem.stream), kernel_params,
                         nullptr);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  SplitCounter().fetch_add(1, std::memory_order_relaxed);
  return 0;
}

// ════════════════════════════════════════════════════════════════════════════
// combine 启动器
// ════════════════════════════════════════════════════════════════════════════

int LaunchGemm3mCombineC32(const Gemm3mCombineC32Problem& problem) {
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
  CUfunction function = nullptr;
  CUfunction unused = nullptr;
  rc = ResolveKernelFunctions(api, context, &unused, &unused, &function, &unused);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  const float* m1_ptr = problem.m1;
  const float* m2_ptr = problem.m2;
  const float* m3_ptr = problem.m3;
  const cuComplex* c_ptr = problem.c;
  cuComplex* d_ptr = problem.d;
  int m = problem.m;
  int n = problem.n;
  int ldc = problem.ldc;
  const cuComplex alpha = problem.alpha;
  const cuComplex beta = problem.beta;

  void* kernel_params[] = {ParamPtr(&m1_ptr), ParamPtr(&m2_ptr), ParamPtr(&m3_ptr),
                           ParamPtr(&c_ptr),   ParamPtr(&d_ptr),
                           ParamPtr(&m),       ParamPtr(&n),
                           ParamPtr(&ldc),     ParamPtr(&alpha),
                           ParamPtr(&beta)};
  const unsigned int grid = GridForElementwise(static_cast<long long>(m) * n);
  rc = api.launch_kernel(function, grid, 1, 1, 256, 1, 1, 0,
                         reinterpret_cast<CUstream>(problem.stream), kernel_params,
                         nullptr);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  CombineCounter().fetch_add(1, std::memory_order_relaxed);
  return 0;
}

int LaunchGemm3mCombineZ64(const Gemm3mCombineZ64Problem& problem) {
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
  CUfunction function = nullptr;
  CUfunction unused = nullptr;
  rc = ResolveKernelFunctions(api, context, &unused, &unused, &unused, &function);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  const double* m1_ptr = problem.m1;
  const double* m2_ptr = problem.m2;
  const double* m3_ptr = problem.m3;
  const cuDoubleComplex* c_ptr = problem.c;
  cuDoubleComplex* d_ptr = problem.d;
  int m = problem.m;
  int n = problem.n;
  int ldc = problem.ldc;
  const cuDoubleComplex alpha = problem.alpha;
  const cuDoubleComplex beta = problem.beta;

  void* kernel_params[] = {ParamPtr(&m1_ptr), ParamPtr(&m2_ptr), ParamPtr(&m3_ptr),
                           ParamPtr(&c_ptr),   ParamPtr(&d_ptr),
                           ParamPtr(&m),       ParamPtr(&n),
                           ParamPtr(&ldc),     ParamPtr(&alpha),
                           ParamPtr(&beta)};
  const unsigned int grid = GridForElementwise(static_cast<long long>(m) * n);
  rc = api.launch_kernel(function, grid, 1, 1, 256, 1, 1, 0,
                         reinterpret_cast<CUstream>(problem.stream), kernel_params,
                         nullptr);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  CombineCounter().fetch_add(1, std::memory_order_relaxed);
  return 0;
}

uint64_t Gemm3mSplitLaunchCount() {
  return SplitCounter().load(std::memory_order_relaxed);
}

uint64_t Gemm3mCombineLaunchCount() {
  return CombineCounter().load(std::memory_order_relaxed);
}

void SetGemm3mAllocFailInject(int index) {
  AllocFailInject().store(index, std::memory_order_relaxed);
}

// ════════════════════════════════════════════════════════════════════════════
// Gemm3mScratchSet —— 9 块临时缓冲的 stream-ordered 管理（红线 F）
// ════════════════════════════════════════════════════════════════════════════

int Gemm3mScratchSet::Allocate(const size_t* sizes, void* stream) {
  const DriverApi& api = GetDriverApi();
  if (!api.ok_alloc) {
    // 驱动 API 不可用 → 视为缓冲失败（上层转发 —— 官方自己在设备上处理）。
    return kGemm3mBufFail;
  }
  // 上下文检查：cuMemAllocAsync 需要当前上下文；无上下文 → 转发放行
  // （不替官方建上下文 —— 与内核启动器的 kGemmNoContext 同一口径）。
  CUcontext context = nullptr;
  if (api.ctx_get_current(&context) != CUDA_SUCCESS || context == nullptr) {
    return kGemmNoContext;
  }
  const CUstream s = reinterpret_cast<CUstream>(stream);
  const int inject_slot = LoadAllocFailInject();
  for (int i = 0; i < kCount; ++i) {
    ptr[i] = 0;
    bytes[i] = 0;
    if (sizes[i] == 0) {
      continue;  // 防御（准入保证 m/n/k > 0 → 不会发生）。
    }
    if (inject_slot == i) {
      // 注入的失败（单测路径）：与真实 alloc 失败同语义（清理已分配的 → 失败）。
      FreeAll(stream);
      return kGemm3mBufFail;
    }
    CUresult rc = api.mem_alloc_async(reinterpret_cast<CUdeviceptr*>(&ptr[i]),
                                      sizes[i], s);
    if (rc != CUDA_SUCCESS) {
      FreeAll(stream);
      return kGemm3mBufFail;
    }
    bytes[i] = sizes[i];
    ++allocated;
  }
  return 0;
}

void Gemm3mScratchSet::FreeAll(void* stream) {
  const DriverApi& api = GetDriverApi();
  if (!api.ok_alloc) {
    allocated = 0;
    return;
  }
  const CUstream s = reinterpret_cast<CUstream>(stream);
  for (int i = 0; i < allocated; ++i) {
    if (ptr[i] != 0) {
      // stream-ordered 释放：驱动保证在先前 stream 工作（combine 等）完成后
      // 才真正回收 —— 无 use-after-free、无主机停顿（探针 D1/E2 实证）。
      api.mem_free_async(reinterpret_cast<CUdeviceptr>(ptr[i]), s);
    }
    ptr[i] = 0;
    bytes[i] = 0;
  }
  allocated = 0;
}

}  // namespace kernels
}  // namespace opencuda
