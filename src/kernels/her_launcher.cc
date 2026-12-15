// OpenCuda · 自写内核 · her 族 Hermitian rank-update 的主机侧启动器（CUDA 驱动
// API · SA-0132）
//
// 机制与 syrk_launcher.cc / symmhemm_launcher.cc **完全同款**（三条硬约束、按上下文
// 缓存模块、错误绝不吞掉 —— 理由见 trsv_launcher.cc 的头注释，此处不重复）。差异：
//
//   * 加载的 PTX 是 her_kernel.cu（**10 个入口**：{her,her2,her2k,herk,herkx}upd_
//     {c32,z64} —— 标量类型异构（real α / complex α / real β）+ 向量输入（her/her2）
//     使单一签名不可行 → 每 (op,type) 一个入口，形参各自最自然）；
//   * **alpha/beta 按 (op,type) 解引用到正确类型的局部变量再 ParamPtr**（her：
//     float/double；her2/her2k/herkx：complex；矩阵 op 的 β：real）；DEVICE 指针
//     模式 → family 层转发（hybrid）；
//   * **一输出元素一线程 grid-stride**：total = n·n（准入保证 ≤ INT32_MAX）；
//     blocks = min(ceil(total/256), 65535)，block=256；**只写 uplo 三角**（三角外
//     continue；对角 im 强制 +0 / α==0 短路语义在内核内 —— her_kernel.cu 头注）。

#include "kernels/her_launcher.h"

#include <cuda.h>      // 只取**类型与枚举**；下面一个驱动函数都不直接调用
#include <cuComplex.h>  // cuComplex / cuDoubleComplex（模板实例化按值解引用 alpha/beta）

#include <dlfcn.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "her_kernel_ptx.h"  // 由 tools/kernels/ptx_to_header.py 自动生成
#include "kernels/gemm_launcher.h"  // kGemmNoContext

namespace opencuda {
namespace kernels {
namespace {

// ── 驱动函数的函数指针类型（syrk_launcher.cc 同款：自己写 + 字符串 dlsym）──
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

// ── 按上下文缓存的模块（一个模块里放 10 个函数）─────────────────────────────────
struct KernelFunctions {
  CUfunction f[10] = {};  // [op*2 + typeIsZ]：op 0..4 × {c32,z64}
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

// 入口名表（与 her_kernel.cu 的 extern "C" 名逐字一致；dlsym/cuModuleGetFunction
// 按 C 名找 —— 名字错 = 静默 NULL → 启动失败计数，绝不转发）。
const char* KernelEntryName(int op, bool isZ) {
  static const char* const kNames[5][2] = {
      {"herupd_c32", "herupd_z64"},
      {"her2upd_c32", "her2upd_z64"},
      {"her2kupd_c32", "her2kupd_z64"},
      {"herkupd_c32", "herkupd_z64"},
      {"herkxupd_c32", "herkxupd_z64"},
  };
  return kNames[op][isZ ? 1 : 0];
}

// 取（并在必要时加载）当前上下文里的模块与全部 10 个内核函数。
CUresult ResolveKernelFunctions(const DriverApi& api, CUcontext context, KernelFunctions* out) {
  std::lock_guard<std::mutex> guard(ModuleMutex());
  auto& cache = ModuleCache();
  const auto it = cache.find(context);
  if (it != cache.end()) {
    *out = it->second.functions;
    return CUDA_SUCCESS;
  }

  ModuleEntry entry;
  CUresult rc = api.module_load_data(&entry.module, kher_kernel_ptx);
  if (rc != CUDA_SUCCESS) {
    return rc;
  }
  // 10 个入口；任一取不到 → 卸载模块并原样返回。
  for (int op = 0; op < 5; ++op) {
    for (int z = 0; z < 2; ++z) {
      rc = api.module_get_function(&entry.functions.f[op * 2 + z], entry.module,
                                   KernelEntryName(op, z != 0));
      if (rc != CUDA_SUCCESS) {
        api.module_unload(entry.module);
        return rc;
      }
    }
  }
  cache.emplace(context, entry);
  *out = entry.functions;
  return CUDA_SUCCESS;
}

// grid-stride 发射配置：blocks = min(ceil(count/256), 65535)，block=256。
void GridConfig(int count, unsigned* grid_x) {
  const int per_block = 256;
  int64_t blocks = (static_cast<int64_t>(count > 0 ? count : 1) + per_block - 1) / per_block;
  if (blocks < 1) blocks = 1;
  if (blocks > 65535) blocks = 65535;
  *grid_x = static_cast<unsigned>(blocks);
}

// 发射尾（grid=(grid_x,1,1), block=(256,1,1), shared=0；stream 透传）。
int ApiLaunch(CUfunction function, unsigned grid_x, CUstream stream, void** kernel_params) {
  const DriverApi& api = GetDriverApi();
  return static_cast<int>(api.launch_kernel(function, grid_x, 1u, 1u, 256u, 1u, 1u, 0, stream,
                                            kernel_params, nullptr));
}

// ── 各 op 的发射（形参顺序与 her_kernel.cu 入口逐字一致）────────────────────────

// her：(x, incx, alpha[real], n, lda, A, uplo)
template <typename T, typename RA>
int LaunchHerTyped(CUfunction function, const HerProblem& problem, CUstream stream) {
  const RA alpha = *static_cast<const RA*>(problem.alpha);
  const void* x_ptr = problem.x;
  int incx = problem.incx;
  int n = problem.n;
  int lda = problem.lda;
  void* a_ptr = problem.c;  // her 原地：c == a
  int uplo = problem.uplo;
  void* kernel_params[] = {ParamPtr(&x_ptr), ParamPtr(&incx), ParamPtr(&alpha),
                           ParamPtr(&n),     ParamPtr(&lda),  ParamPtr(&a_ptr),
                           ParamPtr(&uplo)};
  const int total = n * n;
  unsigned grid_x = 1;
  GridConfig(total, &grid_x);
  return ApiLaunch(function, grid_x, stream, kernel_params);
}

// her2：(x, incx, y, incy, alpha[complex], n, lda, A, uplo)
template <typename T>
int LaunchHer2Typed(CUfunction function, const HerProblem& problem, CUstream stream) {
  const T alpha = *static_cast<const T*>(problem.alpha);
  const void* x_ptr = problem.x;
  int incx = problem.incx;
  const void* y_ptr = problem.y;
  int incy = problem.incy;
  int n = problem.n;
  int lda = problem.lda;
  void* a_ptr = problem.c;
  int uplo = problem.uplo;
  void* kernel_params[] = {ParamPtr(&x_ptr), ParamPtr(&incx), ParamPtr(&y_ptr),
                           ParamPtr(&incy),  ParamPtr(&alpha), ParamPtr(&n),
                           ParamPtr(&lda),   ParamPtr(&a_ptr), ParamPtr(&uplo)};
  const int total = n * n;
  unsigned grid_x = 1;
  GridConfig(total, &grid_x);
  return ApiLaunch(function, grid_x, stream, kernel_params);
}

// her2k：(A, lda, B, ldb, alpha[complex], beta[real], n, k, trans, uplo, C, ldc)
template <typename T, typename RA>
int LaunchHer2kTyped(CUfunction function, const HerProblem& problem, CUstream stream) {
  const T alpha = *static_cast<const T*>(problem.alpha);
  const RA beta = *static_cast<const RA*>(problem.beta);
  const void* a_ptr = problem.a;
  int lda = problem.lda;
  const void* b_ptr = problem.b;
  int ldb = problem.ldb;
  int n = problem.n;
  int k = problem.k;
  int trans = problem.trans;
  int uplo = problem.uplo;
  void* c_ptr = problem.c;
  int ldc = problem.ldc;
  void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&lda), ParamPtr(&b_ptr),
                           ParamPtr(&ldb),   ParamPtr(&alpha), ParamPtr(&beta),
                           ParamPtr(&n),     ParamPtr(&k),     ParamPtr(&trans),
                           ParamPtr(&uplo),  ParamPtr(&c_ptr), ParamPtr(&ldc)};
  const int total = n * n;
  unsigned grid_x = 1;
  GridConfig(total, &grid_x);
  return ApiLaunch(function, grid_x, stream, kernel_params);
}

// herk：(A, lda, alpha[real], beta[real], n, k, trans, uplo, C, ldc)
template <typename T, typename RA>
int LaunchHerkTyped(CUfunction function, const HerProblem& problem, CUstream stream) {
  const RA alpha = *static_cast<const RA*>(problem.alpha);
  const RA beta = *static_cast<const RA*>(problem.beta);
  const void* a_ptr = problem.a;
  int lda = problem.lda;
  int n = problem.n;
  int k = problem.k;
  int trans = problem.trans;
  int uplo = problem.uplo;
  void* c_ptr = problem.c;
  int ldc = problem.ldc;
  void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&lda), ParamPtr(&alpha),
                           ParamPtr(&beta),  ParamPtr(&n),   ParamPtr(&k),
                           ParamPtr(&trans), ParamPtr(&uplo), ParamPtr(&c_ptr),
                           ParamPtr(&ldc)};
  const int total = n * n;
  unsigned grid_x = 1;
  GridConfig(total, &grid_x);
  return ApiLaunch(function, grid_x, stream, kernel_params);
}

// herkx：(A, lda, B, ldb, alpha[complex], beta[real], n, k, trans, uplo, C, ldc)
template <typename T, typename RA>
int LaunchHerkxTyped(CUfunction function, const HerProblem& problem, CUstream stream) {
  const T alpha = *static_cast<const T*>(problem.alpha);
  const RA beta = *static_cast<const RA*>(problem.beta);
  const void* a_ptr = problem.a;
  int lda = problem.lda;
  const void* b_ptr = problem.b;
  int ldb = problem.ldb;
  int n = problem.n;
  int k = problem.k;
  int trans = problem.trans;
  int uplo = problem.uplo;
  void* c_ptr = problem.c;
  int ldc = problem.ldc;
  void* kernel_params[] = {ParamPtr(&a_ptr), ParamPtr(&lda), ParamPtr(&b_ptr),
                           ParamPtr(&ldb),   ParamPtr(&alpha), ParamPtr(&beta),
                           ParamPtr(&n),     ParamPtr(&k),     ParamPtr(&trans),
                           ParamPtr(&uplo),  ParamPtr(&c_ptr), ParamPtr(&ldc)};
  const int total = n * n;
  unsigned grid_x = 1;
  GridConfig(total, &grid_x);
  return ApiLaunch(function, grid_x, stream, kernel_params);
}

}  // namespace

int LaunchHer(HerType type, const HerProblem& problem) {
  const int ti = static_cast<int>(type);
  if (ti < 0 || ti > 1) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const int op = problem.op;
  if (op < 0 || op > 4) {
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
  CUfunction function = functions.f[op * 2 + ti];
  CUstream stream = reinterpret_cast<CUstream>(problem.stream);
  switch (op * 2 + ti) {
    case 0:  // her c32
      return LaunchHerTyped<cuComplex, float>(function, problem, stream);
    case 1:  // her z64
      return LaunchHerTyped<cuDoubleComplex, double>(function, problem, stream);
    case 2:  // her2 c32
      return LaunchHer2Typed<cuComplex>(function, problem, stream);
    case 3:  // her2 z64
      return LaunchHer2Typed<cuDoubleComplex>(function, problem, stream);
    case 4:  // her2k c32
      return LaunchHer2kTyped<cuComplex, float>(function, problem, stream);
    case 5:  // her2k z64
      return LaunchHer2kTyped<cuDoubleComplex, double>(function, problem, stream);
    case 6:  // herk c32
      return LaunchHerkTyped<cuComplex, float>(function, problem, stream);
    case 7:  // herk z64
      return LaunchHerkTyped<cuDoubleComplex, double>(function, problem, stream);
    case 8:  // herkx c32
      return LaunchHerkxTyped<cuComplex, float>(function, problem, stream);
    default:  // herkx z64
      return LaunchHerkxTyped<cuDoubleComplex, double>(function, problem, stream);
  }
}

}  // namespace kernels
}  // namespace opencuda