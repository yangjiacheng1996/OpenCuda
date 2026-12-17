// OpenCuda · 自写内核 · cuDNN persistent RNN 前向的主机侧启动器（CUDA 驱动
// API，SA-0151 · T-cudnn-v1-rnn-fwd）
//
// 三条硬约束与 ctc_launcher.cc / mha_launcher.cc 同源（驱动 API 运行时 dlopen /
// 当前上下文 / 模块按上下文缓存 / 错误绝不吞掉），共享件见 c2b_launcher_common.h。
//
// ── 为什么本文件自带 memcpy（与 ctc_launcher.cc 同款）────────────────────────
//
//   产物（libcudnn.so.9）**不链接 CUDA runtime** → cudaMemcpyAsync 不可用 →
//   seqLen 校验的 D2H 必须走驱动 API（cuMemcpyDtoH_v2 —— 无版本名是 6 字节
//   thunk，实测经它调用返回 201，SA-0148 诊断实锤）。
//
// ── 内核与流 ─────────────────────────────────────────────────────────────────
//
//   1 个内核一个模块：rnn_fwd_kernel（block = 样本 n；gridDim.x = N）。
//   每伪层一 launch（层间依赖 = 同流顺序保证）；启动器不循环伪层 —— 由上层
//   （cudnn_rnn_common.h 的 RunLocalRnnForward）按 pl 升序逐层调
//   LaunchRnnForward（v1 准入 numPL=1 → 单 launch）。

#include "kernels/rnn_fwd_launcher.h"

#include <cuda.h>

#include <dlfcn.h>

#include "c2b_launcher_common.h"  // DriverApi / EnsureModule / ModuleCache / ParamPtr
#include "rnn_fwd_kernel_ptx.h"   // 构建期自动生成（nvcc -ptx → ptx_to_header）

namespace opencuda {
namespace kernels {
namespace {

using namespace opencuda::kernels::c2b;

constexpr unsigned int kRnnFwdBlock = 256;

// ── 驱动 D2H（自包含 dlopen —— 见文件头）─────────────────────────────────────
using MemcpyDtoHFn = CUresult (*)(void*, CUdeviceptr, size_t);

struct RnnDriverMemcpy {
  MemcpyDtoHFn dtoh = nullptr;
  bool ok = false;
};

const RnnDriverMemcpy& GetRnnDriverMemcpy() {
  static RnnDriverMemcpy api;
  static std::once_flag once;
  std::call_once(once, []() {
    void* handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
      return;
    }
    api.dtoh = reinterpret_cast<MemcpyDtoHFn>(dlsym(handle, "cuMemcpyDtoH_v2"));
    api.ok = api.dtoh != nullptr;
    // handle 故意不 dlclose（dlsym 结果终身有效）。
  });
  return api;
}

CUresult CurrentContext(CUcontext* context) {
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    return CUDA_ERROR_NOT_INITIALIZED;
  }
  return api.ctx_get_current(context);
}

}  // namespace

bool RnnFwdSmemBytes(const RnnFwdConfig& cfg, int pl, size_t* bytes) {
  if (bytes == nullptr) return false;
  if (cfg.N <= 0 || cfg.T <= 0 || cfg.V <= 0 || cfg.H <= 0 || cfg.P <= 0 ||
      cfg.D <= 0 || cfg.D > 2 || pl < 0 || pl >= cfg.numPL ||
      cfg.numPL > kRnnFwdMaxPL) {
    return false;
  }
  const int maxV = cfg.V > cfg.D * cfg.P ? cfg.V : cfg.D * cfg.P;
  const size_t need =
      (static_cast<size_t>(maxV) + 2 * cfg.P + 2 * cfg.H) * sizeof(float);
  *bytes = need;
  return true;
}

int LaunchRnnForward(const RnnFwdConfig& cfg, int pl, void* stream) {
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
  static const char* const kNames[] = {"rnn_fwd_kernel"};
  CUmodule module = nullptr;
  CUfunction funcs[1] = {};
  const CUresult mod_rc = EnsureModule(api, context, &cache,
                                       krnn_fwd_kernel_ptx, kNames, 1, &module,
                                       funcs);
  if (mod_rc != CUDA_SUCCESS) {
    return static_cast<int>(mod_rc);
  }
  // 参数自检（准入面之外的最后一道防御）。
  if (cfg.x == nullptr || cfg.y == nullptr || cfg.weightSpace == nullptr ||
      cfg.seqLen == nullptr || cfg.N <= 0 || cfg.T <= 0 || cfg.V <= 0 ||
      cfg.H <= 0 || cfg.P <= 0 || cfg.D <= 0 || cfg.D > 2 || pl < 0 ||
      pl >= cfg.numPL) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  // SA-0152 出路 (b)：writeReserve → reserve 必须非空（准入层置位时已保证；
  // 此处双保险）。
  if (cfg.writeReserve && cfg.reserve == nullptr) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  size_t smem = 0;
  if (!RnnFwdSmemBytes(cfg, pl, &smem)) {
    return CUDA_ERROR_INVALID_VALUE;
  }

  RnnFwdConfig cfgCopy = cfg;  // 按值拷贝（驱动 launch 时入参数空间）
  void* kernel_params[] = {ParamPtr(&cfgCopy), &pl};
  const CUresult rc = api.launch_kernel(
      funcs[0], static_cast<unsigned int>(cfg.N), 1, 1, kRnnFwdBlock, 1, 1,
      smem, reinterpret_cast<CUstream>(stream), kernel_params, nullptr);
  return rc == CUDA_SUCCESS ? 0 : static_cast<int>(rc);
}

// ── 门控用 D2H（seqLen 校验；同步 —— 失败即拒 → 转发）────────────────────────
int RnnMemcpyDtoH(void* dst, const void* src, size_t bytes) {
  const RnnDriverMemcpy& dm = GetRnnDriverMemcpy();
  if (!dm.ok) {
    return static_cast<int>(CUDA_ERROR_NOT_INITIALIZED);
  }
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    return static_cast<int>(CUDA_ERROR_NOT_INITIALIZED);
  }
  CUcontext ctx = nullptr;
  const CUresult crc = api.ctx_get_current(&ctx);
  if (crc != CUDA_SUCCESS || ctx == nullptr) {
    return static_cast<int>(crc != CUDA_SUCCESS ? crc : CUDA_ERROR_INVALID_CONTEXT);
  }
  const CUresult rc = dm.dtoh(dst, reinterpret_cast<CUdeviceptr>(src), bytes);
  return rc == CUDA_SUCCESS ? 0 : static_cast<int>(rc);
}

}  // namespace kernels
}  // namespace opencuda
