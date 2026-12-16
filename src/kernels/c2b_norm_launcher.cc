// OpenCuda · 自写内核 · 批 C2b 归一化族的主机侧启动器（CUDA 驱动 API，SA-0144）
//
// 三条硬约束与 bn_training_launcher.cc 同源（驱动 API / 当前上下文 / 模块按
// 上下文缓存），共享件见 c2b_launcher_common.h。本族全部**单内核全写** ——
// 失败窗口语义见 c2b_norm_launcher.h（入队失败 → 转发安全：官方全量覆写）。

#include "kernels/c2b_norm_launcher.h"

#include <cuda.h>

#include "c2b_norm_kernel_ptx.h"  // 构建期自动生成（nvcc -ptx → ptx_to_header）
#include "kernels/c2b_launcher_common.h"

namespace opencuda {
namespace kernels {
namespace {

using namespace opencuda::kernels::c2b;

constexpr unsigned int kC2bBlockX = 256;
constexpr long long kC2bMaxTotal = 2147483647LL;

CUresult CurrentContext(CUcontext* context) {
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    return CUDA_ERROR_NOT_INITIALIZED;
  }
  return api.ctx_get_current(context);
}

unsigned int GridFor(long long total) {
  return static_cast<unsigned int>((total + kC2bBlockX - 1) / kC2bBlockX);
}

}  // namespace

int LaunchC2bLrnForward(const C2bLrnForwardProblem& problem, void* stream) {
  CUcontext context = nullptr;
  const CUresult ctx_rc = CurrentContext(&context);
  if (ctx_rc != CUDA_SUCCESS) {
    return static_cast<int>(ctx_rc);
  }
  if (context == nullptr) {
    return kC2bNormNoContext;
  }
  const DriverApi& api = GetDriverApi();
  static ModuleCache cache;
  static const char* const kNames[] = {"c2b_lrn_forward_kernel"};
  CUmodule module = nullptr;
  CUfunction funcs[4] = {};
  const CUresult mod_rc =
      EnsureModule(api, context, &cache, kc2b_norm_kernel_ptx, kNames, 1,
                   &module, funcs);
  if (mod_rc != CUDA_SUCCESS) {
    return static_cast<int>(mod_rc);
  }
  // 参数自检（非法形状在这里拦住，不进内核）。
  if (problem.x == nullptr || problem.y == nullptr ||
      problem.x == problem.y) {  // in-place 不准入（launcher.h）。
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.n_count <= 0 || problem.c_count <= 0 || problem.hw <= 0 ||
      problem.lrn_n <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const long long total =
      (long long)problem.n_count * problem.c_count * problem.hw;
  if (total > kC2bMaxTotal) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const float* x = problem.x;
  float* y = problem.y;
  int c_count = problem.c_count;
  long long hw = problem.hw;
  int lrn_n = problem.lrn_n;
  float a_eff = problem.a_eff;
  float beta = problem.beta;
  float k = problem.k;
  float alpha_o = problem.alpha_o;
  float beta_o = problem.beta_o;
  long long total_value = total;
  void* kernel_params[] = {
      ParamPtr(&x),       ParamPtr(&y),
      ParamPtr(&c_count), ParamPtr(&hw),
      ParamPtr(&lrn_n),   ParamPtr(&a_eff),
      ParamPtr(&beta),    ParamPtr(&k),
      ParamPtr(&alpha_o), ParamPtr(&beta_o),
      ParamPtr(&total_value)};
  const CUresult rc = api.launch_kernel(
      funcs[0], GridFor(total), 1, 1, kC2bBlockX, 1, 1, 0,
      reinterpret_cast<CUstream>(stream), kernel_params, nullptr);
  return rc == CUDA_SUCCESS ? 0 : static_cast<int>(rc);
}

int LaunchC2bLrnBackward(const C2bLrnBackwardProblem& problem, void* stream) {
  CUcontext context = nullptr;
  const CUresult ctx_rc = CurrentContext(&context);
  if (ctx_rc != CUDA_SUCCESS) {
    return static_cast<int>(ctx_rc);
  }
  if (context == nullptr) {
    return kC2bNormNoContext;
  }
  const DriverApi& api = GetDriverApi();
  static ModuleCache cache;
  static const char* const kNames[] = {"c2b_lrn_backward_kernel"};
  CUmodule module = nullptr;
  CUfunction funcs[4] = {};
  const CUresult mod_rc =
      EnsureModule(api, context, &cache, kc2b_norm_kernel_ptx, kNames, 1,
                   &module, funcs);
  if (mod_rc != CUDA_SUCCESS) {
    return static_cast<int>(mod_rc);
  }
  if (problem.x == nullptr || problem.dy == nullptr || problem.dx == nullptr ||
      problem.dx == problem.x || problem.dx == problem.dy) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.n_count <= 0 || problem.c_count <= 0 || problem.hw <= 0 ||
      problem.lrn_n <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const long long total =
      (long long)problem.n_count * problem.c_count * problem.hw;
  if (total > kC2bMaxTotal) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const float* x = problem.x;
  const float* dy = problem.dy;
  float* dx = problem.dx;
  int c_count = problem.c_count;
  long long hw = problem.hw;
  int lrn_n = problem.lrn_n;
  float a_eff = problem.a_eff;
  float beta = problem.beta;
  float k = problem.k;
  float alpha_o = problem.alpha_o;
  float beta_o = problem.beta_o;
  long long total_value = total;
  void* kernel_params[] = {
      ParamPtr(&x),        ParamPtr(&dy),
      ParamPtr(&dx),       ParamPtr(&c_count),
      ParamPtr(&hw),       ParamPtr(&lrn_n),
      ParamPtr(&a_eff),    ParamPtr(&beta),
      ParamPtr(&k),        ParamPtr(&alpha_o),
      ParamPtr(&beta_o),   ParamPtr(&total_value)};
  const CUresult rc = api.launch_kernel(
      funcs[0], GridFor(total), 1, 1, kC2bBlockX, 1, 1, 0,
      reinterpret_cast<CUstream>(stream), kernel_params, nullptr);
  return rc == CUDA_SUCCESS ? 0 : static_cast<int>(rc);
}

int LaunchC2bDivNormForward(const C2bDivNormForwardProblem& problem,
                            void* stream) {
  CUcontext context = nullptr;
  const CUresult ctx_rc = CurrentContext(&context);
  if (ctx_rc != CUDA_SUCCESS) {
    return static_cast<int>(ctx_rc);
  }
  if (context == nullptr) {
    return kC2bNormNoContext;
  }
  const DriverApi& api = GetDriverApi();
  static ModuleCache cache;
  static const char* const kNames[] = {"c2b_divnorm_forward_kernel"};
  CUmodule module = nullptr;
  CUfunction funcs[4] = {};
  const CUresult mod_rc =
      EnsureModule(api, context, &cache, kc2b_norm_kernel_ptx, kNames, 1,
                   &module, funcs);
  if (mod_rc != CUDA_SUCCESS) {
    return static_cast<int>(mod_rc);
  }
  if (problem.x == nullptr || problem.y == nullptr ||
      problem.x == problem.y) {  // in-place 不准入。
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.n_count <= 0 || problem.c_count <= 0 || problem.spatial <= 0 ||
      problem.lrn_n <= 0 || (problem.nd != 2 && problem.nd != 3)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.nd == 2 && (problem.d0 <= 0 || problem.d1 <= 0)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.nd == 3 &&
      (problem.d0 <= 0 || problem.d1 <= 0 || problem.d2 <= 0)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const long long total =
      (long long)problem.n_count * problem.c_count * problem.spatial;
  if (total > kC2bMaxTotal) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const float* x = problem.x;
  float* y = problem.y;
  int c_count = problem.c_count;
  long long spatial = problem.spatial;
  int nd = problem.nd;
  int d0 = problem.d0;
  int d1 = problem.d1;
  int d2 = problem.d2;
  int lrn_n = problem.lrn_n;
  float a_eff = problem.a_eff;
  float beta = problem.beta;
  float k = problem.k;
  float alpha_o = problem.alpha_o;
  float beta_o = problem.beta_o;
  long long total_value = total;
  void* kernel_params[] = {
      ParamPtr(&x),        ParamPtr(&y),
      ParamPtr(&c_count),  ParamPtr(&spatial),
      ParamPtr(&nd),       ParamPtr(&d0),
      ParamPtr(&d1),       ParamPtr(&d2),
      ParamPtr(&lrn_n),    ParamPtr(&a_eff),
      ParamPtr(&beta),     ParamPtr(&k),
      ParamPtr(&alpha_o),  ParamPtr(&beta_o),
      ParamPtr(&total_value)};
  const CUresult rc = api.launch_kernel(
      funcs[0], GridFor(total), 1, 1, kC2bBlockX, 1, 1, 0,
      reinterpret_cast<CUstream>(stream), kernel_params, nullptr);
  return rc == CUDA_SUCCESS ? 0 : static_cast<int>(rc);
}

}  // namespace kernels
}  // namespace opencuda
