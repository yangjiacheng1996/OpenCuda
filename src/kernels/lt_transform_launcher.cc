// OpenCuda · 自写内核 · cublasLtMatrixTransform 布局转换核的主机侧启动器
// （CUDA 驱动 API）
//
// 任务：T-cublaslt-matrixtransform · SA-0153
//
// 三条硬约束与 gemm_launcher.cc 完全相同（那里有完整论证）：
//   1. 驱动 API 运行时 dlopen("libcuda.so.1")，构建期不链接；
//   2. 用「当前上下文」（cuCtxGetCurrent），无上下文 → kLtTransformNoContext；
//   3. 模块按上下文缓存（互斥量保护）。
//
// 内核装载：lt_transform_kernel.cu → nvcc -ptx → ptx_to_header.py →
// generated/lt_transform_kernel_ptx.h 的 klt_transform_kernel_ptx →
// cuModuleLoadData → cuModuleGetFunction("lt_transform_fp32")。

#include "kernels/lt_transform_launcher.h"

#include <cuda.h>  // 只取**类型与枚举**；下面一个驱动函数都不直接调用

#include <dlfcn.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "lt_transform_kernel_ptx.h"  // 由 tools/kernels/ptx_to_header.py 自动生成

namespace opencuda {
namespace kernels {
namespace {

// ── 驱动函数的函数指针类型（自己写，不依赖 cuda.h 的宏）────────────────────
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
    api.module_unload = reinterpret_cast<ModuleUnloadFn>(dlsym(handle, "cuModuleUnload"));
    api.launch_kernel = reinterpret_cast<LaunchKernelFn>(dlsym(handle, "cuLaunchKernel"));
    api.ok = api.ctx_get_current != nullptr && api.module_load_data != nullptr &&
             api.module_get_function != nullptr && api.module_unload != nullptr &&
             api.launch_kernel != nullptr;
  });
  return api;
}

// ── 按上下文缓存的模块 ─────────────────────────────────────────────────────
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

// 本地路径实际启动过多少次内核（观测钩子，见 lt_transform_launcher.h）。
std::atomic<uint64_t>& LaunchCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

// 与内核一致：block = 256 线程 1D；grid-stride 覆盖 rows*cols 个元素。
constexpr unsigned int kBlockX = 256;
// grid.x 上限（grid-stride 内核：块数封顶不影响正确性，只影响并行度）。
constexpr long long kMaxGridX = 1LL << 24;

// cuLaunchKernel 的 kernelParams 是「指向各个参数值的指针」数组。
template <typename T>
inline void* ParamPtr(T* value) {
  return const_cast<void*>(static_cast<const void*>(value));
}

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
  CUresult rc = api.module_load_data(&entry.module, klt_transform_kernel_ptx);
  if (rc != CUDA_SUCCESS) {
    return rc;
  }
  rc = api.module_get_function(&entry.function, entry.module, "lt_transform_fp32");
  if (rc != CUDA_SUCCESS) {
    api.module_unload(entry.module);
    return rc;
  }
  cache.emplace(context, entry);
  *out_function = entry.function;
  return CUDA_SUCCESS;
}

}  // namespace

int LaunchLtTransformFp32(const LtTransformProblem& problem) {
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    // 驱动不可用（没装 / 加载失败）→ 报「未初始化」（上层映射成 cublasStatus_t）。
    return CUDA_ERROR_NOT_INITIALIZED;
  }

  CUcontext context = nullptr;
  CUresult rc = api.ctx_get_current(&context);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  if (context == nullptr) {
    return kLtTransformNoContext;  // 无当前上下文 → 上层转发放行。
  }

  CUfunction function = nullptr;
  rc = ResolveKernelFunction(api, context, &function);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  // ── 组装内核参数（顺序/类型必须与内核形参逐字一致）───────────────────────
  const float* a_ptr = static_cast<const float*>(problem.a);
  const float* b_ptr = static_cast<const float*>(problem.b);
  float* c_ptr = static_cast<float*>(problem.c);
  int rows = problem.rows;
  int cols = problem.cols;
  long long lda = static_cast<long long>(problem.lda);
  long long ldb = static_cast<long long>(problem.ldb);
  long long ldc = static_cast<long long>(problem.ldc);
  int flags = 0;
  if (problem.trans_a) {
    flags |= kLtTransformFlagTransA;
  }
  if (problem.trans_b) {
    flags |= kLtTransformFlagTransB;
  }
  if (problem.row_major_a) {
    flags |= kLtTransformFlagRowA;
  }
  if (problem.row_major_b) {
    flags |= kLtTransformFlagRowB;
  }
  if (problem.row_major_c) {
    flags |= kLtTransformFlagRowC;
  }
  const float alpha = problem.alpha;
  const float beta = problem.beta;

  void* kernel_params[] = {
      ParamPtr(&a_ptr), ParamPtr(&b_ptr),  ParamPtr(&c_ptr), ParamPtr(&rows),
      ParamPtr(&cols),  ParamPtr(&lda),    ParamPtr(&ldb),   ParamPtr(&ldc),
      ParamPtr(&flags), ParamPtr(&alpha),  ParamPtr(&beta)};

  const long long total = (long long)rows * (long long)cols;
  long long grid_x_ll = (total + (long long)kBlockX - 1) / (long long)kBlockX;
  if (grid_x_ll < 1) {
    grid_x_ll = 1;
  }
  if (grid_x_ll > kMaxGridX) {
    grid_x_ll = kMaxGridX;
  }
  const unsigned int grid_x = static_cast<unsigned int>(grid_x_ll);

  rc = api.launch_kernel(function, grid_x, 1, 1, kBlockX, 1, 1, 0,
                         reinterpret_cast<CUstream>(problem.stream), kernel_params,
                         nullptr);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  LaunchCounter().fetch_add(1, std::memory_order_relaxed);
  return 0;
}

uint64_t LtTransformFp32LaunchCount() {
  return LaunchCounter().load(std::memory_order_relaxed);
}

}  // namespace kernels
}  // namespace opencuda

// ── 产物侧的观测入口 ───────────────────────────────────────────────────────
//
// 名字带 opencuda_ 前缀 → 被 libcublasLt.so.13 的版本脚本放行（opencuda_*）；
// libcublas / libcudnn 产物的 hook_patterns 更窄（opencuda_cublas_* /
// opencuda_cudnn_*）→ 本钩子在那些产物里被局部化，不产生跨产物导出集重叠
// （build.sh 的两两交集检查 —— 与 opencuda_gemm_fp32_launch_count 同款处置）。
extern "C" uint64_t opencuda_lt_transform_launch_count(void) {
  return opencuda::kernels::LtTransformFp32LaunchCount();
}
