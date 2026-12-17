// OpenCuda · 自写内核 · cuDNN persistent RNN 反向的主机侧启动器（CUDA 驱动
// API，SA-0152 · T-cudnn-v1-rnn-bwd）
//
// 三条硬约束与 rnn_fwd_launcher.cc / ctc_launcher.cc 同源（驱动 API 运行时
// dlopen / 当前上下文 / 模块按上下文缓存 / 错误绝不吞掉），共享件见
// c2b_launcher_common.h。
//
// ── 内核与流 ─────────────────────────────────────────────────────────────────
//
//   1 个模块 2 个内核：rnn_bwd_data_kernel（block = 样本 n；gridDim.x = N）
//   与 rnn_bwd_weights_kernel（gridDim.x = ceil(wsElems/256)）。BwdData 与
//   BwdWeights 之间无强制顺序（dump 由调用方链序保证：BwdData 先跑写 dump，
//   BwdWeights 后跑读 —— 准入层校验 magic；同流则天然有序）。

#include "kernels/rnn_bwd_launcher.h"

#include <cuda.h>

#include "c2b_launcher_common.h"  // DriverApi / EnsureModule / ModuleCache / ParamPtr
#include "rnn_bwd_kernel_ptx.h"   // 构建期自动生成（nvcc -ptx → ptx_to_header）

namespace opencuda {
namespace kernels {
namespace {

using namespace opencuda::kernels::c2b;

constexpr unsigned int kRnnBwdBlock = 256;

CUresult CurrentContext(CUcontext* context) {
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    return CUDA_ERROR_NOT_INITIALIZED;
  }
  return api.ctx_get_current(context);
}

}  // namespace

bool RnnBwdDataSmemBytes(const RnnBwdDataConfig& cfg, size_t* bytes) {
  if (bytes == nullptr) return false;
  if (cfg.N <= 0 || cfg.T <= 0 || cfg.V <= 0 || cfg.H <= 0 || cfg.P <= 0) {
    return false;
  }
  const size_t need =
      (static_cast<size_t>(cfg.P) + 6 * static_cast<size_t>(cfg.H)) *
      sizeof(float);
  *bytes = need;
  return true;
}

int LaunchRnnBwdData(const RnnBwdDataConfig& cfg, void* stream) {
  CUcontext context = nullptr;
  const CUresult ctx_rc = CurrentContext(&context);
  if (ctx_rc != CUDA_SUCCESS) {
    return static_cast<int>(ctx_rc);
  }
  if (context == nullptr) {
    return kRnnFwdNoContext;
  }
  const DriverApi& api = GetDriverApi();
  static ModuleCache cache;
  static const char* const kNames[] = {"rnn_bwd_data_kernel",
                                       "rnn_bwd_weights_kernel"};
  CUmodule module = nullptr;
  CUfunction funcs[2] = {};
  const CUresult mod_rc = EnsureModule(api, context, &cache,
                                       krnn_bwd_kernel_ptx, kNames, 2, &module,
                                       funcs);
  if (mod_rc != CUDA_SUCCESS) {
    return static_cast<int>(mod_rc);
  }
  // 参数自检（准入面之外的最后一道防御）。
  if (cfg.weightSpace == nullptr || cfg.reserve == nullptr ||
      cfg.seqLen == nullptr || cfg.y == nullptr || cfg.dy == nullptr ||
      cfg.dx == nullptr || cfg.N <= 0 || cfg.T <= 0 || cfg.V <= 0 ||
      cfg.H <= 0 || cfg.P <= 0 || cfg.N > kRnnFwdMaxBatch ||
      cfg.T > kRnnFwdMaxT || cfg.V > kRnnFwdMaxVec || cfg.H > kRnnFwdMaxVec ||
      cfg.P > kRnnFwdMaxVec) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  size_t smem = 0;
  if (!RnnBwdDataSmemBytes(cfg, &smem)) {
    return CUDA_ERROR_INVALID_VALUE;
  }

  RnnBwdDataConfig cfgCopy = cfg;  // 按值拷贝（驱动 launch 时入参数空间）
  const int pl = 0;
  void* kernel_params[] = {ParamPtr(&cfgCopy), const_cast<int*>(&pl)};
  const CUresult rc = api.launch_kernel(
      funcs[0], static_cast<unsigned int>(cfg.N), 1, 1, kRnnBwdBlock, 1, 1,
      smem, reinterpret_cast<CUstream>(stream), kernel_params, nullptr);
  return rc == CUDA_SUCCESS ? 0 : static_cast<int>(rc);
}

int LaunchRnnBwdWeights(const RnnBwdWeightsConfig& cfg, void* stream) {
  CUcontext context = nullptr;
  const CUresult ctx_rc = CurrentContext(&context);
  if (ctx_rc != CUDA_SUCCESS) {
    return static_cast<int>(ctx_rc);
  }
  if (context == nullptr) {
    return kRnnFwdNoContext;
  }
  const DriverApi& api = GetDriverApi();
  static ModuleCache cache;
  static const char* const kNames[] = {"rnn_bwd_data_kernel",
                                       "rnn_bwd_weights_kernel"};
  CUmodule module = nullptr;
  CUfunction funcs[2] = {};
  const CUresult mod_rc = EnsureModule(api, context, &cache,
                                       krnn_bwd_kernel_ptx, kNames, 2, &module,
                                       funcs);
  if (mod_rc != CUDA_SUCCESS) {
    return static_cast<int>(mod_rc);
  }
  if (cfg.reserve == nullptr || cfg.seqLen == nullptr || cfg.x == nullptr ||
      cfg.y == nullptr || cfg.dweight == nullptr || cfg.dump == nullptr ||
      cfg.wsElems <= 0 || cfg.N <= 0 || cfg.T <= 0 || cfg.V <= 0 ||
      cfg.H <= 0 || cfg.P <= 0 || cfg.N > kRnnFwdMaxBatch ||
      cfg.T > kRnnFwdMaxT || cfg.V > kRnnFwdMaxVec || cfg.H > kRnnFwdMaxVec ||
      cfg.P > kRnnFwdMaxVec) {
    return CUDA_ERROR_INVALID_VALUE;
  }

  RnnBwdWeightsConfig cfgCopy = cfg;
  const int pl = 0;
  void* kernel_params[] = {ParamPtr(&cfgCopy), const_cast<int*>(&pl)};
  const unsigned int grid =
      static_cast<unsigned int>((static_cast<size_t>(cfg.wsElems) +
                                 kRnnBwdBlock - 1) / kRnnBwdBlock);
  const CUresult rc = api.launch_kernel(
      funcs[1], grid, 1, 1, kRnnBwdBlock, 1, 1, 0,
      reinterpret_cast<CUstream>(stream), kernel_params, nullptr);
  return rc == CUDA_SUCCESS ? 0 : static_cast<int>(rc);
}

}  // namespace kernels
}  // namespace opencuda
