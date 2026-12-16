// OpenCuda · 自写内核 · SpatialTf 采样族的主机侧启动器（CUDA 驱动 API，SA-0146）
//
// 三条硬约束与 c2b_norm_launcher.cc 同源（驱动 API / 当前上下文 / 模块按
// 上下文缓存），共享件见 c2b_launcher_common.h。失败窗口语义见
// stf_sampler_launcher.h（官方全写 → 失败后转发安全 —— sentinels 探针钉死）。
//
// SamplerBackward 不在这里（诚实出口 → W 弱桩 —— stDesc 验证门不可验证，
// 见 stf_sampler_launcher.h 文件头）。

#include "kernels/stf_sampler_launcher.h"

#include <cuda.h>

#include "c2b_launcher_common.h"  // DriverApi / EnsureModule / ModuleCache / ParamPtr
#include "stf_sampler_kernel_ptx.h"  // 构建期自动生成（nvcc -ptx → ptx_to_header）

namespace opencuda {
namespace kernels {
namespace {

using namespace opencuda::kernels::c2b;

constexpr unsigned int kStfBlockX = 256;
constexpr long long kStfMaxTotal = 2147483647LL;

CUresult CurrentContext(CUcontext* context) {
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    return CUDA_ERROR_NOT_INITIALIZED;
  }
  return api.ctx_get_current(context);
}

unsigned int GridFor(long long total) {
  return static_cast<unsigned int>((total + kStfBlockX - 1) / kStfBlockX);
}

}  // namespace

int LaunchStfSfForward(const StfSfForwardProblem& problem, void* stream) {
  CUcontext context = nullptr;
  const CUresult ctx_rc = CurrentContext(&context);
  if (ctx_rc != CUDA_SUCCESS) {
    return static_cast<int>(ctx_rc);
  }
  if (context == nullptr) {
    return kStfNoContext;
  }
  const DriverApi& api = GetDriverApi();
  static ModuleCache cache;
  static const char* const kNames[] = {"stf_sampler_forward_kernel"};
  CUmodule module = nullptr;
  CUfunction funcs[4] = {};
  const CUresult mod_rc =
      EnsureModule(api, context, &cache, kstf_sampler_kernel_ptx, kNames, 1,
                   &module, funcs);
  if (mod_rc != CUDA_SUCCESS) {
    return static_cast<int>(mod_rc);
  }
  // 参数自检（非法形状在这里拦住，不进内核）。
  if (problem.x == nullptr || problem.grid == nullptr || problem.y == nullptr ||
      problem.x == problem.y) {  // 别名不准入（launcher.h）。
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.n_count <= 0 || problem.c_count <= 0 || problem.h_in < 2 ||
      problem.w_in < 2 || problem.oh_out < 2 || problem.ow_out < 2) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const long long total =
      (long long)problem.n_count * problem.c_count * problem.oh_out *
      problem.ow_out;
  if (total > kStfMaxTotal) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const float* x = problem.x;
  const float* grid = problem.grid;
  const float* y_old = problem.y;
  float* y = problem.y;
  int c_count = problem.c_count;
  int h_in = problem.h_in;
  int w_in = problem.w_in;
  int oh_out = problem.oh_out;
  int ow_out = problem.ow_out;
  float alpha = problem.alpha;
  float beta = problem.beta;
  long long total_value = total;
  void* kernel_params[] = {
      ParamPtr(&x),       ParamPtr(&grid),    ParamPtr(&y_old),
      ParamPtr(&y),       ParamPtr(&c_count), ParamPtr(&h_in),
      ParamPtr(&w_in),    ParamPtr(&oh_out),  ParamPtr(&ow_out),
      ParamPtr(&alpha),   ParamPtr(&beta),    ParamPtr(&total_value)};
  const CUresult rc = api.launch_kernel(
      funcs[0], GridFor(total), 1, 1, kStfBlockX, 1, 1, 0,
      reinterpret_cast<CUstream>(stream), kernel_params, nullptr);
  return rc == CUDA_SUCCESS ? 0 : static_cast<int>(rc);
}

}  // namespace kernels
}  // namespace opencuda
