// OpenCuda · 自写内核 · cuDNN CausalConv1d 族 D1 的主机侧启动器（CUDA 驱动 API）
//
// 任务：T-cudnn-v1-d1-causalconv1d · SA-0142
//
// 三条硬约束与 c1_conv_launcher.cc / bn_inference_launcher.cc 同源
// （驱动 API / 当前上下文 / 模块按上下文缓存），逐条理由见那边的文件头。
// 差异：一个 PTX 模块里 **9 个内核**（基础族 fwd/dx/dw/db + B2B fwd + B2B
// 反向 dx/dwp/dwm/dsb）→ 模块缓存里同时存 9 个 CUfunction。
//
// ⚠️ 部分入队安全（与 C1 的关键差异）：基础族反向 = dx（全量覆写）+
//   dweight/dbias（**累加**）。LaunchD1CausalBwd / LaunchD1B2BBwd 采用
//   「**全预检 → 再启动**」：所有内核的 grid/参数先全部验完，任一不可行 →
//   一个都不启动 → 返回错误 → 上层转发（官方从零算，安全）。预检全过后的
//   cuLaunchKernel 失败只剩上下文丢失/GPU 故障（进程级；转发同样失败）——
//   残余风险申报在报告。

#include "kernels/d1_causalconv1d_launcher.h"

#include <cuda.h>  // 只取**类型与枚举**；下面一个驱动函数都不直接调用

#include <dlfcn.h>

#include <atomic>
#include <mutex>
#include <unordered_map>

#include "d1_causalconv1d_kernel_ptx.h"  // 由 tools/kernels/ptx_to_header.py 自动生成

namespace opencuda {
namespace kernels {
namespace {

// ── 驱动函数的函数指针类型（自己写，不依赖 cuda.h 的宏）────────────────────
using CtxGetCurrentFn = CUresult (*)(CUcontext* ctx);
using ModuleLoadDataFn = CUresult (*)(CUmodule*, const void*);
using ModuleGetFunctionFn = CUresult (*)(CUfunction*, CUmodule, const char*);
using ModuleUnloadFn = CUresult (*)(CUmodule);
using LaunchKernelFn = CUresult (*)(CUfunction, unsigned int, unsigned int,
                                    unsigned int, unsigned int, unsigned int,
                                    unsigned int, unsigned int, CUstream,
                                    void**, void**);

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

// ── 按上下文缓存的模块（9 个函数一起取）──────────────────────────────────────
struct ModuleEntry {
  CUmodule module = nullptr;
  CUfunction causal_fwd = nullptr;
  CUfunction bwd_dx = nullptr;
  CUfunction bwd_dw = nullptr;
  CUfunction bwd_db = nullptr;
  CUfunction b2b_fwd = nullptr;
  CUfunction b2b_bwd_dx = nullptr;
  CUfunction b2b_bwd_dwp = nullptr;
  CUfunction b2b_bwd_dwm = nullptr;
  CUfunction b2b_bwd_dsb = nullptr;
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

std::atomic<uint64_t>& LaunchCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

// cuLaunchKernel 的 kernelParams 是「指向各个参数值的指针」数组。
template <typename T>
inline void* ParamPtr(T* value) {
  return const_cast<void*>(static_cast<const void*>(value));
}

CUresult ResolveModuleFunctions(const DriverApi& api, CUcontext context,
                                ModuleEntry* out) {
  std::lock_guard<std::mutex> guard(ModuleMutex());
  auto& cache = ModuleCache();
  const auto it = cache.find(context);
  if (it != cache.end()) {
    *out = it->second;
    return CUDA_SUCCESS;
  }

  ModuleEntry entry;
  CUresult rc = api.module_load_data(&entry.module, kd1_causalconv1d_kernel_ptx);
  if (rc != CUDA_SUCCESS) {
    return rc;
  }
  struct {
    const char* name;
    CUfunction* slot;
  } fns[] = {
      {"d1_causal_fwd_kernel", &entry.causal_fwd},
      {"d1_causal_bwd_dx_kernel", &entry.bwd_dx},
      {"d1_causal_bwd_dw_kernel", &entry.bwd_dw},
      {"d1_causal_bwd_db_kernel", &entry.bwd_db},
      {"d1_b2b_fwd_kernel", &entry.b2b_fwd},
      {"d1_b2b_bwd_dx_kernel", &entry.b2b_bwd_dx},
      {"d1_b2b_bwd_dwp_kernel", &entry.b2b_bwd_dwp},
      {"d1_b2b_bwd_dwm_kernel", &entry.b2b_bwd_dwm},
      {"d1_b2b_bwd_dsb_kernel", &entry.b2b_bwd_dsb},
  };
  for (const auto& f : fns) {
    rc = api.module_get_function(f.slot, entry.module, f.name);
    if (rc != CUDA_SUCCESS) {
      api.module_unload(entry.module);
      return rc;
    }
  }
  cache.emplace(context, entry);
  *out = entry;
  return CUDA_SUCCESS;
}

constexpr int kBlockX = 256;
constexpr long long kMaxDimension = 2147483647LL;

// 一线程一元素 op 的 grid 计算 + 溢出防御（total > INT_MAX → 拒启动）。
CUresult GridSize(long long total, unsigned int* grid_x) {
  if (total <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (total > kMaxDimension) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *grid_x = static_cast<unsigned int>((total + kBlockX - 1) / kBlockX);
  return CUDA_SUCCESS;
}

// 取当前上下文。返回 0 = 成功；kD1NoContext = 无上下文（哨兵，上层转发）；
// 其他 = CUresult 错误码原样（int 承载）。
int GetContextInt(CUcontext* context) {
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    return CUDA_ERROR_NOT_INITIALIZED;
  }
  const CUresult rc = api.ctx_get_current(context);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  if (*context == nullptr) {
    return kD1NoContext;
  }
  return 0;
}

}  // namespace

int LaunchD1CausalFwd(const D1CausalFwdProblem& problem, void* stream) {
  CUcontext context = nullptr;
  const int ctx_rc = GetContextInt(&context);
  if (ctx_rc != 0) {
    return ctx_rc;
  }
  const DriverApi& api = GetDriverApi();
  ModuleEntry functions;
  CUresult rc = ResolveModuleFunctions(api, context, &functions);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  // ── 全预检（准入面已核过的再防一层；非法形状不进内核）──────────────────────
  if (problem.x == nullptr || problem.w == nullptr ||
      problem.bias == nullptr || problem.y == nullptr) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.batch <= 0 || problem.dim <= 0 || problem.seq_len <= 0 ||
      problem.kernel_size <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.dtype != 0 && problem.dtype != 2 && problem.dtype != 9) {
    return CUDA_ERROR_INVALID_VALUE;  // 只收 FLOAT/HALF/BF16（探针钉死）
  }
  if (problem.act != 0 && problem.act != 1) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.layout != 0 && problem.layout != 1) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (static_cast<long long>(problem.batch) > kMaxDimension ||
      static_cast<long long>(problem.dim) > kMaxDimension ||
      static_cast<long long>(problem.seq_len) > kMaxDimension ||
      static_cast<long long>(problem.kernel_size) > kMaxDimension) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const long long total = static_cast<long long>(problem.batch) *
                          problem.dim * problem.seq_len;
  unsigned int grid_x = 0;
  rc = GridSize(total, &grid_x);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  const void* x_ptr = problem.x;
  const void* w_ptr = problem.w;
  const void* bias_ptr = problem.bias;
  void* y_ptr = problem.y;
  int dtype = problem.dtype;
  int act = problem.act;
  int layout = problem.layout;
  int weight_major = problem.weight_major;
  int n_count = problem.batch;
  int c_count = problem.dim;
  int seq_len = problem.seq_len;
  int k_size = problem.kernel_size;
  long long total_value = total;

  void* kernel_params[] = {
      ParamPtr(&x_ptr),      ParamPtr(&w_ptr),    ParamPtr(&bias_ptr),
      ParamPtr(&y_ptr),      ParamPtr(&dtype),    ParamPtr(&act),
      ParamPtr(&layout),     ParamPtr(&weight_major),
      ParamPtr(&n_count),    ParamPtr(&c_count),  ParamPtr(&seq_len),
      ParamPtr(&k_size),     ParamPtr(&total_value)};

  rc = api.launch_kernel(functions.causal_fwd, grid_x, 1, 1, kBlockX, 1, 1, 0,
                         reinterpret_cast<CUstream>(stream), kernel_params,
                         nullptr);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  LaunchCounter().fetch_add(1, std::memory_order_relaxed);
  return 0;
}

int LaunchD1CausalBwd(const D1CausalBwdProblem& problem, void* stream) {
  CUcontext context = nullptr;
  const int ctx_rc = GetContextInt(&context);
  if (ctx_rc != 0) {
    return ctx_rc;
  }
  const DriverApi& api = GetDriverApi();
  ModuleEntry functions;
  CUresult rc = ResolveModuleFunctions(api, context, &functions);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  // ── 全预检（三个内核的 grid/参数全部先验 —— 部分入队安全防线）──────────────
  if (problem.x == nullptr || problem.w == nullptr ||
      problem.bias == nullptr || problem.dy == nullptr ||
      problem.dx == nullptr || problem.dweight == nullptr ||
      problem.dbias == nullptr) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.batch <= 0 || problem.dim <= 0 || problem.seq_len <= 0 ||
      problem.kernel_size <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.dtype != 0 && problem.dtype != 2 && problem.dtype != 9) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.act != 0 && problem.act != 1) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.layout != 0 && problem.layout != 1) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (static_cast<long long>(problem.batch) > kMaxDimension ||
      static_cast<long long>(problem.dim) > kMaxDimension ||
      static_cast<long long>(problem.seq_len) > kMaxDimension ||
      static_cast<long long>(problem.kernel_size) > kMaxDimension) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const long long total = static_cast<long long>(problem.batch) *
                          problem.dim * problem.seq_len;
  unsigned int grid_dx = 0, grid_dw = 0, grid_db = 0;
  rc = GridSize(total, &grid_dx);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  const long long dw_total =
      static_cast<long long>(problem.dim) * problem.kernel_size;
  rc = GridSize(dw_total, &grid_dw);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  rc = GridSize(problem.dim, &grid_db);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  const void* x_ptr = problem.x;
  const void* w_ptr = problem.w;
  const void* bias_ptr = problem.bias;
  const void* dy_ptr = problem.dy;
  void* dx_ptr = problem.dx;
  void* dw_ptr = problem.dweight;
  void* db_ptr = problem.dbias;
  int dtype = problem.dtype;
  int act = problem.act;
  int layout = problem.layout;
  int weight_major = problem.weight_major;
  int n_count = problem.batch;
  int c_count = problem.dim;
  int seq_len = problem.seq_len;
  int k_size = problem.kernel_size;
  long long total_value = total;

  // ① dx（全量覆写）。
  void* params_dx[] = {
      ParamPtr(&x_ptr),      ParamPtr(&w_ptr),    ParamPtr(&bias_ptr),
      ParamPtr(&dy_ptr),     ParamPtr(&dx_ptr),   ParamPtr(&dtype),
      ParamPtr(&act),        ParamPtr(&layout),   ParamPtr(&weight_major),
      ParamPtr(&n_count),    ParamPtr(&c_count),  ParamPtr(&seq_len),
      ParamPtr(&k_size),     ParamPtr(&total_value)};
  rc = api.launch_kernel(functions.bwd_dx, grid_dx, 1, 1, kBlockX, 1, 1, 0,
                         reinterpret_cast<CUstream>(stream), params_dx, nullptr);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  // ② dweight（累加；grid = dim·K）。
  void* params_dw[] = {
      ParamPtr(&x_ptr),      ParamPtr(&dy_ptr),   ParamPtr(&w_ptr),
      ParamPtr(&bias_ptr),   ParamPtr(&dw_ptr),   ParamPtr(&dtype),
      ParamPtr(&act),        ParamPtr(&layout),   ParamPtr(&weight_major),
      ParamPtr(&n_count),    ParamPtr(&c_count),  ParamPtr(&seq_len),
      ParamPtr(&k_size)};
  rc = api.launch_kernel(functions.bwd_dw, grid_dw, 1, 1, kBlockX, 1, 1, 0,
                         reinterpret_cast<CUstream>(stream), params_dw, nullptr);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  // ③ dbias（累加；grid = dim）。
  void* params_db[] = {
      ParamPtr(&x_ptr),      ParamPtr(&dy_ptr),   ParamPtr(&w_ptr),
      ParamPtr(&bias_ptr),   ParamPtr(&db_ptr),   ParamPtr(&dtype),
      ParamPtr(&act),        ParamPtr(&layout),   ParamPtr(&weight_major),
      ParamPtr(&n_count),    ParamPtr(&c_count),  ParamPtr(&seq_len),
      ParamPtr(&k_size)};
  rc = api.launch_kernel(functions.bwd_db, grid_db, 1, 1, kBlockX, 1, 1, 0,
                         reinterpret_cast<CUstream>(stream), params_db, nullptr);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  LaunchCounter().fetch_add(1, std::memory_order_relaxed);
  return 0;
}

int LaunchD1B2BFwd(const D1B2BFwdProblem& problem, void* stream) {
  CUcontext context = nullptr;
  const int ctx_rc = GetContextInt(&context);
  if (ctx_rc != 0) {
    return ctx_rc;
  }
  const DriverApi& api = GetDriverApi();
  ModuleEntry functions;
  CUresult rc = ResolveModuleFunctions(api, context, &functions);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  if (problem.x == nullptr || problem.wp == nullptr || problem.wm == nullptr ||
      problem.sb == nullptr || problem.y == nullptr ||
      problem.ygated == nullptr) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.batch <= 0 || problem.dim <= 0 || problem.seq_len <= 0 ||
      problem.kp <= 0 || problem.km <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.dtype != 0 && problem.dtype != 2 && problem.dtype != 9) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (static_cast<long long>(problem.batch) > kMaxDimension ||
      static_cast<long long>(problem.dim) > kMaxDimension ||
      static_cast<long long>(problem.seq_len) > kMaxDimension ||
      static_cast<long long>(problem.kp) > kMaxDimension ||
      static_cast<long long>(problem.km) > kMaxDimension) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const long long total =
      static_cast<long long>(problem.batch) * problem.dim * problem.seq_len;
  unsigned int grid_x = 0;
  rc = GridSize(total, &grid_x);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  const void* x_ptr = problem.x;
  const void* wp_ptr = problem.wp;
  const void* wm_ptr = problem.wm;
  const void* sb_ptr = problem.sb;
  void* y_ptr = problem.y;
  void* yg_ptr = problem.ygated;
  int dtype = problem.dtype;
  int b_count = problem.batch;
  int d_count = problem.dim;
  int seq_len = problem.seq_len;
  int kp = problem.kp;
  int km = problem.km;
  long long total_value = total;

  void* kernel_params[] = {
      ParamPtr(&x_ptr),      ParamPtr(&wp_ptr),  ParamPtr(&wm_ptr),
      ParamPtr(&sb_ptr),     ParamPtr(&y_ptr),   ParamPtr(&yg_ptr),
      ParamPtr(&dtype),      ParamPtr(&b_count), ParamPtr(&d_count),
      ParamPtr(&seq_len),    ParamPtr(&kp),      ParamPtr(&km),
      ParamPtr(&total_value)};

  rc = api.launch_kernel(functions.b2b_fwd, grid_x, 1, 1, kBlockX, 1, 1, 0,
                         reinterpret_cast<CUstream>(stream), kernel_params,
                         nullptr);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  LaunchCounter().fetch_add(1, std::memory_order_relaxed);
  return 0;
}

int LaunchD1B2BBwd(const D1B2BBwdProblem& problem, void* stream) {
  CUcontext context = nullptr;
  const int ctx_rc = GetContextInt(&context);
  if (ctx_rc != 0) {
    return ctx_rc;
  }
  const DriverApi& api = GetDriverApi();
  ModuleEntry functions;
  CUresult rc = ResolveModuleFunctions(api, context, &functions);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  // ── 全预检（四个内核全部先验 —— 部分入队安全防线，同 LaunchD1CausalBwd）──
  if (problem.x == nullptr || problem.wp == nullptr || problem.wm == nullptr ||
      problem.sb == nullptr || problem.y == nullptr || problem.dy == nullptr ||
      problem.dx == nullptr || problem.dwp == nullptr ||
      problem.dwm == nullptr || problem.dsb == nullptr) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.batch <= 0 || problem.dim <= 0 || problem.seq_len <= 0 ||
      problem.kp <= 0 || problem.km <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.dtype != 0 && problem.dtype != 2 && problem.dtype != 9) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (static_cast<long long>(problem.batch) > kMaxDimension ||
      static_cast<long long>(problem.dim) > kMaxDimension ||
      static_cast<long long>(problem.seq_len) > kMaxDimension ||
      static_cast<long long>(problem.kp) > kMaxDimension ||
      static_cast<long long>(problem.km) > kMaxDimension) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const long long total_dx = static_cast<long long>(problem.batch) *
                             problem.dim * 3 * problem.seq_len;
  unsigned int grid_dx = 0, grid_dwp = 0, grid_dwm = 0, grid_dsb = 0;
  rc = GridSize(total_dx, &grid_dx);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  const long long dwp_total =
      static_cast<long long>(problem.dim) * 3 * problem.kp;
  rc = GridSize(dwp_total, &grid_dwp);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  const long long dwm_total =
      static_cast<long long>(problem.dim) * problem.km;
  rc = GridSize(dwm_total, &grid_dwm);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  rc = GridSize(problem.dim, &grid_dsb);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }

  const void* x_ptr = problem.x;
  const void* wp_ptr = problem.wp;
  const void* wm_ptr = problem.wm;
  const void* sb_ptr = problem.sb;
  const void* y_ptr = problem.y;
  const void* dy_ptr = problem.dy;
  void* dx_ptr = problem.dx;
  void* dwp_ptr = problem.dwp;
  void* dwm_ptr = problem.dwm;
  void* dsb_ptr = problem.dsb;
  int dtype = problem.dtype;
  int b_count = problem.batch;
  int d_count = problem.dim;
  int seq_len = problem.seq_len;
  int kp = problem.kp;
  int km = problem.km;
  long long total_value = total_dx;

  // ① dx（全量覆写）。
  void* params_dx[] = {
      ParamPtr(&x_ptr),      ParamPtr(&wp_ptr),  ParamPtr(&wm_ptr),
      ParamPtr(&sb_ptr),     ParamPtr(&y_ptr),   ParamPtr(&dy_ptr),
      ParamPtr(&dx_ptr),     ParamPtr(&dtype),   ParamPtr(&b_count),
      ParamPtr(&d_count),    ParamPtr(&seq_len), ParamPtr(&kp),
      ParamPtr(&km),         ParamPtr(&total_value)};
  rc = api.launch_kernel(functions.b2b_bwd_dx, grid_dx, 1, 1, kBlockX, 1, 1, 0,
                         reinterpret_cast<CUstream>(stream), params_dx, nullptr);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  // ② dweightsProj（累加；grid = dim·3·Kp）。
  void* params_dwp[] = {
      ParamPtr(&x_ptr),      ParamPtr(&wp_ptr),  ParamPtr(&wm_ptr),
      ParamPtr(&sb_ptr),     ParamPtr(&y_ptr),   ParamPtr(&dy_ptr),
      ParamPtr(&dwp_ptr),    ParamPtr(&dtype),   ParamPtr(&b_count),
      ParamPtr(&d_count),    ParamPtr(&seq_len), ParamPtr(&kp),
      ParamPtr(&km)};
  rc = api.launch_kernel(functions.b2b_bwd_dwp, grid_dwp, 1, 1, kBlockX, 1, 1,
                         0, reinterpret_cast<CUstream>(stream), params_dwp,
                         nullptr);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  // ③ dweightsMixer（累加；grid = dim·Km）。
  void* params_dwm[] = {
      ParamPtr(&x_ptr),      ParamPtr(&wp_ptr),  ParamPtr(&wm_ptr),
      ParamPtr(&sb_ptr),     ParamPtr(&y_ptr),   ParamPtr(&dy_ptr),
      ParamPtr(&dwm_ptr),    ParamPtr(&dtype),   ParamPtr(&b_count),
      ParamPtr(&d_count),    ParamPtr(&seq_len), ParamPtr(&kp),
      ParamPtr(&km)};
  rc = api.launch_kernel(functions.b2b_bwd_dwm, grid_dwm, 1, 1, kBlockX, 1, 1,
                         0, reinterpret_cast<CUstream>(stream), params_dwm,
                         nullptr);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  // ④ dskipBias（累加；grid = dim）。
  void* params_dsb[] = {
      ParamPtr(&x_ptr),      ParamPtr(&wp_ptr),  ParamPtr(&wm_ptr),
      ParamPtr(&sb_ptr),     ParamPtr(&y_ptr),   ParamPtr(&dy_ptr),
      ParamPtr(&dsb_ptr),    ParamPtr(&dtype),   ParamPtr(&b_count),
      ParamPtr(&d_count),    ParamPtr(&seq_len), ParamPtr(&kp),
      ParamPtr(&km)};
  rc = api.launch_kernel(functions.b2b_bwd_dsb, grid_dsb, 1, 1, kBlockX, 1, 1,
                         0, reinterpret_cast<CUstream>(stream), params_dsb,
                         nullptr);
  if (rc != CUDA_SUCCESS) {
    return static_cast<int>(rc);
  }
  LaunchCounter().fetch_add(1, std::memory_order_relaxed);
  return 0;
}

uint64_t D1CausalConvLaunchCount() {
  return LaunchCounter().load(std::memory_order_relaxed);
}

}  // namespace kernels
}  // namespace opencuda
