// OpenCuda · 自写内核 · cuDNN legacy MHA 族的主机侧启动器（CUDA 驱动 API，
// SA-0147 · T-cudnn-v1-mha）
//
// 三条硬约束与 stf_sampler_launcher.cc 同源（驱动 API 运行时 dlopen / 当前上下文 /
// 模块按上下文缓存 / 错误绝不吞掉），共享件见 c2b_launcher_common.h。
//
// ── 内核与流 ─────────────────────────────────────────────────────────────────
//
//   4 个内核一个模块：mha_forward_kernel / mha_bwd_dq_kernel /
//   mha_bwd_dkdv_kernel / mha_bwd_dw_kernel。
//   LaunchMhaBwdData 连发 dq + dkdv 两内核（同流顺序 → dkdv 无需等 dq ——
//   两者写不同缓冲，顺序仅为简单）。
//
// ── 动态共享内存（静态 48KB 内；mha_kernel.cu 文件头「并行化」）──────────────
//
//   fwd = (256 + 4096 + 256 + 256 + 256)·4 = 20480 B
//   dq  = (256 + 4096 + 4096 + 256 + 256 + 256 + 256)·4 = 37376 B
//   dkdv= (256 + 4096 + 4096 + 256·6 + 1)·4 = 40900 B
//   dw  = 0（逐线程局部数组）

#include "kernels/mha_launcher.h"

#include <cuda.h>

#include "c2b_launcher_common.h"  // DriverApi / EnsureModule / ModuleCache / ParamPtr
#include "mha_kernel_ptx.h"       // 构建期自动生成（nvcc -ptx → ptx_to_header）

namespace opencuda {
namespace kernels {
namespace {

using namespace opencuda::kernels::c2b;

constexpr unsigned int kMhaBlock = 256;
constexpr int kMhaSmemFwd = (256 + kMhaMaxK + 256 + 256 + 256) * 4;
constexpr int kMhaSmemDq = (256 + kMhaMaxK + kMhaMaxK + 256 + 256 + 256 + 256) * 4;
constexpr int kMhaSmemDkdv =
    (256 + kMhaMaxK + kMhaMaxK + 256 * 6 + 1) * 4;

CUresult CurrentContext(CUcontext* context) {
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    return CUDA_ERROR_NOT_INITIALIZED;
  }
  return api.ctx_get_current(context);
}

unsigned int GridFor(long long total) {
  return static_cast<unsigned int>((total + kMhaBlock - 1) / kMhaBlock);
}

}  // namespace

int LaunchMhaForward(const MhaForwardProblem& problem, void* stream) {
  CUcontext context = nullptr;
  const CUresult ctx_rc = CurrentContext(&context);
  if (ctx_rc != CUDA_SUCCESS) {
    return static_cast<int>(ctx_rc);
  }
  if (context == nullptr) {
    return kMhaNoContext;
  }
  const DriverApi& api = GetDriverApi();
  static ModuleCache cache;
  static const char* const kNames[] = {"mha_forward_kernel", "mha_bwd_dq_kernel",
                                       "mha_bwd_dkdv_kernel", "mha_bwd_dw_kernel"};
  CUmodule module = nullptr;
  CUfunction funcs[4] = {};
  const CUresult mod_rc =
      EnsureModule(api, context, &cache, kmha_kernel_ptx, kNames, 4, &module, funcs);
  if (mod_rc != CUDA_SUCCESS) {
    return static_cast<int>(mod_rc);
  }
  // 参数自检（准入面之外的最后一道防御）。
  const MhaConfig& c = problem.cfg;
  if (problem.q == nullptr || problem.k == nullptr || problem.v == nullptr ||
      problem.out == nullptr || problem.weights == nullptr ||
      problem.devLenQO == nullptr || problem.devLenKV == nullptr ||
      c.nHeads <= 0 || c.nQ <= 0 || c.nK <= 0 || c.B <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (c.useResidual && problem.residual == nullptr) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (problem.writeReserve && problem.reserve == nullptr) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const long long gridFwd = (long long)c.B * c.nQ;
  if (gridFwd > 2147483647LL) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  MhaConfig cfg = c;  // 按值拷贝（驱动 launch 时入参数空间）
  const float* q = problem.q;
  const float* k = problem.k;
  const float* v = problem.v;
  const float* residual = problem.residual;
  float* out = problem.out;
  const float* weights = problem.weights;
  const int* devLenQO = problem.devLenQO;
  const int* devLenKV = problem.devLenKV;
  void* reserve = problem.reserve;
  unsigned long long fingerprint = problem.reserveFingerprint;
  int writeReserve = problem.writeReserve;
  void* kernel_params[] = {
      ParamPtr(&cfg),      ParamPtr(&q),        ParamPtr(&k),
      ParamPtr(&v),        ParamPtr(&residual), ParamPtr(&out),
      ParamPtr(&weights),  ParamPtr(&devLenQO), ParamPtr(&devLenKV),
      ParamPtr(&reserve),  ParamPtr(&fingerprint), ParamPtr(&writeReserve)};
  const CUresult rc = api.launch_kernel(
      funcs[0], (unsigned int)gridFwd, 1, 1, kMhaBlock, 1, 1, kMhaSmemFwd,
      reinterpret_cast<CUstream>(stream), kernel_params, nullptr);
  return rc == CUDA_SUCCESS ? 0 : static_cast<int>(rc);
}

int LaunchMhaBwdData(const MhaBwdDataProblem& problem, void* stream) {
  CUcontext context = nullptr;
  const CUresult ctx_rc = CurrentContext(&context);
  if (ctx_rc != CUDA_SUCCESS) {
    return static_cast<int>(ctx_rc);
  }
  if (context == nullptr) {
    return kMhaNoContext;
  }
  const DriverApi& api = GetDriverApi();
  static ModuleCache cache;
  static const char* const kNames[] = {"mha_forward_kernel", "mha_bwd_dq_kernel",
                                       "mha_bwd_dkdv_kernel", "mha_bwd_dw_kernel"};
  CUmodule module = nullptr;
  CUfunction funcs[4] = {};
  const CUresult mod_rc =
      EnsureModule(api, context, &cache, kmha_kernel_ptx, kNames, 4, &module, funcs);
  if (mod_rc != CUDA_SUCCESS) {
    return static_cast<int>(mod_rc);
  }
  const MhaConfig& c = problem.cfg;
  if (problem.q == nullptr || problem.k == nullptr || problem.v == nullptr ||
      problem.dout == nullptr || problem.dq == nullptr || problem.dk == nullptr ||
      problem.dv == nullptr || problem.weights == nullptr ||
      problem.devLenQO == nullptr || problem.devLenKV == nullptr ||
      c.nHeads <= 0 || c.nQ <= 0 || c.nK <= 0 || c.B <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const long long gridQ = (long long)c.B * c.nQ;
  const long long gridK = (long long)c.B * c.nK;
  if (gridQ > 2147483647LL || gridK > 2147483647LL) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  MhaConfig cfg = c;
  const float* q = problem.q;
  const float* k = problem.k;
  const float* v = problem.v;
  const float* dout = problem.dout;
  float* dq = problem.dq;
  float* dk = problem.dk;
  float* dv = problem.dv;
  const float* weights = problem.weights;
  const int* devLenQO = problem.devLenQO;
  const int* devLenKV = problem.devLenKV;
  // ① dQ（block = (b,t)）
  {
    void* kernel_params[] = {
        ParamPtr(&cfg),      ParamPtr(&q),       ParamPtr(&k),
        ParamPtr(&v),        ParamPtr(&dout),    ParamPtr(&dq),
        ParamPtr(&weights),  ParamPtr(&devLenQO), ParamPtr(&devLenKV)};
    const CUresult rc = api.launch_kernel(
        funcs[1], (unsigned int)gridQ, 1, 1, kMhaBlock, 1, 1, kMhaSmemDq,
        reinterpret_cast<CUstream>(stream), kernel_params, nullptr);
    if (rc != CUDA_SUCCESS) {
      return static_cast<int>(rc);
    }
  }
  // ② dK/dV（block = (b,s)）
  {
    void* kernel_params[] = {
        ParamPtr(&cfg),      ParamPtr(&q),       ParamPtr(&k),
        ParamPtr(&v),        ParamPtr(&dout),    ParamPtr(&dk),
        ParamPtr(&dv),       ParamPtr(&weights), ParamPtr(&devLenQO),
        ParamPtr(&devLenKV)};
    const CUresult rc = api.launch_kernel(
        funcs[2], (unsigned int)gridK, 1, 1, kMhaBlock, 1, 1, kMhaSmemDkdv,
        reinterpret_cast<CUstream>(stream), kernel_params, nullptr);
    if (rc != CUDA_SUCCESS) {
      return static_cast<int>(rc);
    }
  }
  return 0;
}

int LaunchMhaBwdWeights(const MhaBwdWeightsProblem& problem, void* stream) {
  CUcontext context = nullptr;
  const CUresult ctx_rc = CurrentContext(&context);
  if (ctx_rc != CUDA_SUCCESS) {
    return static_cast<int>(ctx_rc);
  }
  if (context == nullptr) {
    return kMhaNoContext;
  }
  const DriverApi& api = GetDriverApi();
  static ModuleCache cache;
  static const char* const kNames[] = {"mha_forward_kernel", "mha_bwd_dq_kernel",
                                       "mha_bwd_dkdv_kernel", "mha_bwd_dw_kernel"};
  CUmodule module = nullptr;
  CUfunction funcs[4] = {};
  const CUresult mod_rc =
      EnsureModule(api, context, &cache, kmha_kernel_ptx, kNames, 4, &module, funcs);
  if (mod_rc != CUDA_SUCCESS) {
    return static_cast<int>(mod_rc);
  }
  const MhaConfig& c = problem.cfg;
  // devLen 可空：bwdWeights 签名无 dev 长度参数 → 全长假设（准入面钉死）。
  if (problem.q == nullptr || problem.k == nullptr || problem.v == nullptr ||
      problem.dout == nullptr || problem.dweights == nullptr ||
      problem.weights == nullptr || c.nHeads <= 0 || c.nQ <= 0 || c.nK <= 0 ||
      c.B <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const long long totalE = (long long)c.nHeads *
                               (c.qProj * c.qSize + c.kProj * c.kSize +
                                c.vDim * c.vSize + c.oProj * c.vDim);
  if (totalE > 2147483647LL) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  MhaConfig cfg = c;
  const float* q = problem.q;
  const float* k = problem.k;
  const float* v = problem.v;
  const float* dout = problem.dout;
  float* dweights = problem.dweights;
  const float* weights = problem.weights;
  int addGrad = problem.addGrad;
  const int* devLenQO = problem.devLenQO;
  const int* devLenKV = problem.devLenKV;
  void* kernel_params[] = {
      ParamPtr(&cfg),       ParamPtr(&q),        ParamPtr(&k),
      ParamPtr(&v),         ParamPtr(&dout),     ParamPtr(&dweights),
      ParamPtr(&weights),   ParamPtr(&addGrad),  ParamPtr(&devLenQO),
      ParamPtr(&devLenKV)};
  const CUresult rc = api.launch_kernel(
      funcs[3], GridFor(totalE), 1, 1, kMhaBlock, 1, 1, 0,
      reinterpret_cast<CUstream>(stream), kernel_params, nullptr);
  return rc == CUDA_SUCCESS ? 0 : static_cast<int>(rc);
}

}  // namespace kernels
}  // namespace opencuda
