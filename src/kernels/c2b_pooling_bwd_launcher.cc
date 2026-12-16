// OpenCuda · 自写内核 · 批 C2b PoolingBackward 启动器（CUDA 驱动 API，SA-0144）
//
// 两段式：cuMemsetD8Async 清零 dx → MAX 或 AVG 内核原子累加（见 .h 与
// c2b_pooling_bwd_kernel.cu 头部的失败窗口/语义 grounding）。

#include "kernels/c2b_pooling_bwd_launcher.h"

#include <cuda.h>

#include "c2b_pooling_bwd_kernel_ptx.h"  // 构建期自动生成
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

int LaunchC2bPoolBwd(const C2bPoolBwdProblem& problem, void* stream) {
  CUcontext context = nullptr;
  const CUresult ctx_rc = CurrentContext(&context);
  if (ctx_rc != CUDA_SUCCESS) {
    return static_cast<int>(ctx_rc);
  }
  if (context == nullptr) {
    return kC2bPoolBwdNoContext;
  }
  const DriverApi& api = GetDriverApi();
  static ModuleCache cache;
  static const char* const kNames[] = {"c2b_pool_bwd_max_kernel",
                                       "c2b_pool_bwd_avg_kernel"};
  CUmodule module = nullptr;
  CUfunction funcs[4] = {};
  const CUresult mod_rc =
      EnsureModule(api, context, &cache, kc2b_pooling_bwd_kernel_ptx, kNames, 2,
                   &module, funcs);
  if (mod_rc != CUDA_SUCCESS) {
    return static_cast<int>(mod_rc);
  }
  if (problem.x == nullptr || problem.dy == nullptr || problem.dx == nullptr ||
      problem.dx == problem.x || problem.dx == problem.dy) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.n_count <= 0 || problem.c_count <= 0 || problem.xh <= 0 ||
      problem.xw <= 0 || problem.yh <= 0 || problem.yw <= 0 ||
      problem.win_h <= 0 || problem.win_w <= 0 || problem.str_h <= 0 ||
      problem.str_w <= 0 || problem.pad_h < 0 || problem.pad_w < 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.mode < 0 || problem.mode > 3 || problem.nan_opt < 0 ||
      problem.nan_opt > 1) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const long long xtotal =
      (long long)problem.n_count * problem.c_count * problem.xh * problem.xw;
  const long long ytotal =
      (long long)problem.n_count * problem.c_count * problem.yh * problem.yw;
  if (xtotal > kC2bMaxTotal || ytotal > kC2bMaxTotal) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  // ① 清零 dx（全写语义的第一段）。
  const CUresult ms_rc = api.memset_d8_async(
      static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(problem.dx)), 0,
      (size_t)xtotal * sizeof(float), reinterpret_cast<CUstream>(stream));
  if (ms_rc != CUDA_SUCCESS) {
    return static_cast<int>(ms_rc);
  }
  // ② MAX 系 / AVG 系分核 —— **两核签名不同**（MAX 读 x 找 argmax：16 参；
  //    AVG 只写 dx：15 参、无 x）→ 各自组参数数组，不得共用。
  const float* x = problem.x;
  const float* dy = problem.dy;
  float* dx = problem.dx;
  int c_count = problem.c_count;
  int xh = problem.xh;
  int xw = problem.xw;
  int yh = problem.yh;
  int yw = problem.yw;
  int win_h = problem.win_h;
  int win_w = problem.win_w;
  int pad_h = problem.pad_h;
  int pad_w = problem.pad_w;
  int str_h = problem.str_h;
  int str_w = problem.str_w;
  int nan_opt = problem.nan_opt;
  int mode = problem.mode;
  long long ytotal_value = ytotal;
  const bool is_max = (mode == 0 || mode == 3);
  void* max_params[] = {
      ParamPtr(&x),        ParamPtr(&dx),
      ParamPtr(&dy),       ParamPtr(&c_count),
      ParamPtr(&xh),       ParamPtr(&xw),
      ParamPtr(&yh),       ParamPtr(&yw),
      ParamPtr(&win_h),    ParamPtr(&win_w),
      ParamPtr(&pad_h),    ParamPtr(&pad_w),
      ParamPtr(&str_h),    ParamPtr(&str_w),
      ParamPtr(&nan_opt),  ParamPtr(&ytotal_value)};
  void* avg_params[] = {
      ParamPtr(&dx),       ParamPtr(&dy),
      ParamPtr(&c_count),  ParamPtr(&xh),
      ParamPtr(&xw),       ParamPtr(&yh),
      ParamPtr(&yw),       ParamPtr(&win_h),
      ParamPtr(&win_w),    ParamPtr(&pad_h),
      ParamPtr(&pad_w),    ParamPtr(&str_h),
      ParamPtr(&str_w),    ParamPtr(&mode),
      ParamPtr(&ytotal_value)};
  const CUresult rc = api.launch_kernel(
      is_max ? funcs[0] : funcs[1],
      static_cast<unsigned int>((ytotal + kC2bBlockX - 1) / kC2bBlockX), 1, 1,
      kC2bBlockX, 1, 1, 0, reinterpret_cast<CUstream>(stream),
      is_max ? max_params : avg_params, nullptr);
  return rc == CUDA_SUCCESS ? 0 : static_cast<int>(rc);
}

}  // namespace kernels
}  // namespace opencuda
