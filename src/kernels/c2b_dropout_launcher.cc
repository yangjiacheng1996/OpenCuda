// OpenCuda · 自写内核 · 批 C2b DropoutBackward 启动器（CUDA 驱动 API，SA-0144）

#include "kernels/c2b_dropout_launcher.h"

#include <cuda.h>

#include "c2b_dropout_kernel_ptx.h"  // 构建期自动生成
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

}  // namespace

int LaunchC2bDropBwd(const C2bDropBwdProblem& problem, void* stream) {
  CUcontext context = nullptr;
  const CUresult ctx_rc = CurrentContext(&context);
  if (ctx_rc != CUDA_SUCCESS) {
    return static_cast<int>(ctx_rc);
  }
  if (context == nullptr) {
    return kC2bDropBwdNoContext;
  }
  const DriverApi& api = GetDriverApi();
  static ModuleCache cache;
  static const char* const kNames[] = {"c2b_drop_bwd_kernel"};
  CUmodule module = nullptr;
  CUfunction funcs[4] = {};
  const CUresult mod_rc =
      EnsureModule(api, context, &cache, kc2b_dropout_kernel_ptx, kNames, 1,
                   &module, funcs);
  if (mod_rc != CUDA_SUCCESS) {
    return static_cast<int>(mod_rc);
  }
  if (problem.dy == nullptr || problem.dx == nullptr ||
      problem.reserve == nullptr || problem.total <= 0 ||
      problem.total > kC2bMaxTotal) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const float* dy = problem.dy;
  float* dx = problem.dx;
  const unsigned char* reserve = problem.reserve;
  float scale = problem.scale;
  long long total = problem.total;
  void* kernel_params[] = {
      ParamPtr(&dy),    ParamPtr(&dx),
      ParamPtr(&reserve), ParamPtr(&scale),
      ParamPtr(&total)};
  const CUresult rc = api.launch_kernel(
      funcs[0], static_cast<unsigned int>((total + kC2bBlockX - 1) / kC2bBlockX),
      1, 1, kC2bBlockX, 1, 1, 0, reinterpret_cast<CUstream>(stream),
      kernel_params, nullptr);
  return rc == CUDA_SUCCESS ? 0 : static_cast<int>(rc);
}

}  // namespace kernels
}  // namespace opencuda
