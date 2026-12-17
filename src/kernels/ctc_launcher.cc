// OpenCuda · 自写内核 · cuDNN legacy CTC 损失族的主机侧启动器（CUDA 驱动 API，
// SA-0148 · T-cudnn-v1-xl-ctc）
//
// 三条硬约束与 mha_launcher.cc 同源（驱动 API 运行时 dlopen / 当前上下文 /
// 模块按上下文缓存 / 错误绝不吞掉），共享件见 c2b_launcher_common.h。
//
// ── 为什么本文件自带 memcpy（不动 c2b_launcher_common.h）─────────────────────
//
//   产物（libcudnn.so.9 / libcublasLt.so.13）**不链接 CUDA runtime**（readelf
//   NEEDED 实测无 libcudart）→ cudaMemcpyAsync 不可用 → H2D/D2H 必须走驱动 API。
//   c2b_launcher_common.h 的 DriverApi 没有 memcpy 槽位，而它是**既有文件**
//   （白名单：只增不改）→ 本文件自行 dlopen libcuda.so.1 + dlsym
//   cuMemcpyHtoDAsync / cuMemcpyDtoH（自包含，不碰共享件）。
//
// ── 内核与流 ─────────────────────────────────────────────────────────────────
//
//   1 个内核一个模块：ctc_loss_kernel（block = 样本 n；gridDim.x = N）。
//   legacy 标签暂存：启动器把调用方 host 标签 H2D 拷进 workspace 前缀
//   （stream 有序，无同步 —— 与官方 legacy 语义一致：官方内核同样要在设备侧
//   消费 host 标签，内部必然有等价的暂存拷贝）。v8 标签已在设备 → 内核直读
//   调用方数组（stageBytes = 0）。
//
// ── 动态共享内存（静态 48KB 内；ctc_kernel.cu 文件头「并行化」）──────────────
//
//   smem = (2A + Umax + 4·Smax + 1) · 4 ≤ (512 + 255 + 2044 + 1)·4 ≈ 11.2KB

#include "kernels/ctc_launcher.h"

#include <cuda.h>

#include <dlfcn.h>

#include "c2b_launcher_common.h"  // DriverApi / EnsureModule / ModuleCache / ParamPtr
#include "ctc_kernel_ptx.h"       // 构建期自动生成（nvcc -ptx → ptx_to_header）

namespace opencuda {
namespace kernels {
namespace {

using namespace opencuda::kernels::c2b;

constexpr unsigned int kCtcBlock = 256;

// ── 驱动 memcpy（自包含 dlopen —— 见文件头「为什么本文件自带 memcpy」）───────
using MemcpyHtoDAsyncFn =
    CUresult (*)(CUdeviceptr, const void*, size_t, CUstream);
// ⚠️ cuMemcpyDtoH_v2 的真实签名是 (void* dst, CUdeviceptr src, size_t) ——
// host dst 在前、设备 src 在后（与 HtoD 相反）。首版 typedef 写成
// (CUdeviceptr, void*, size_t) → 调用把设备指针当 host dst → INVALID_VALUE
// （SA-0148 诊断实锤：v8 D2H rc=1）。
using MemcpyDtoHFn = CUresult (*)(void*, CUdeviceptr, size_t);

struct CtcDriverMemcpy {
  MemcpyHtoDAsyncFn htod_async = nullptr;
  MemcpyDtoHFn dtoh = nullptr;
  bool ok = false;
};

const CtcDriverMemcpy& GetCtcDriverMemcpy() {
  static CtcDriverMemcpy api;
  static std::once_flag once;
  std::call_once(once, []() {
    void* handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
      return;
    }
    // ⚠️ 用 _v2 显式版本符号（与 cuda_driver_test_support.h 同款 —— 测试侧实证
    // 工作）。无版本名（cuMemcpyHtoDAsync）在 libcuda 里是 6 字节 thunk，实测
    // 经它调用返回 CUDA_ERROR_INVALID_CONTEXT(201) —— SA-0148 诊断实锤。
    api.htod_async = reinterpret_cast<MemcpyHtoDAsyncFn>(
        dlsym(handle, "cuMemcpyHtoDAsync_v2"));
    api.dtoh = reinterpret_cast<MemcpyDtoHFn>(dlsym(handle, "cuMemcpyDtoH_v2"));
    api.ok = api.htod_async != nullptr && api.dtoh != nullptr;
    // handle 故意不 dlclose（dlsym 结果终身有效 —— 与 DriverHandle 同款策略）。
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

// 共享内存字节数（与 ctc_kernel.cu 文件头公式一致）。
int SmemBytes(int A, int Umax, int Smax) {
  return (2 * A + Umax + 4 * Smax + 1) * static_cast<int>(sizeof(float));
}

}  // namespace

bool CtcWorkspaceBytes(const CtcConfig& cfg, bool legacyLabels, size_t* bytes) {
  if (bytes == nullptr) return false;
  if (cfg.N <= 0 || cfg.T <= 0 || cfg.A <= 0 || cfg.Umax <= 0 || cfg.Smax <= 0) {
    return false;
  }
  // 暂存（legacy）：labels(totalLabels ≤ N·Umax) + labelLengths(N) +
  // inputLengths(N)，int；16 字节对齐。
  size_t stage = 0;
  if (legacyLabels) {
    const size_t labelsBytes =
        static_cast<size_t>(cfg.N) * cfg.Umax * sizeof(int);
    const size_t lensBytes =
        2 * static_cast<size_t>(cfg.N) * sizeof(int);
    stage = labelsBytes + lensBytes;
    stage = (stage + 15) & ~static_cast<size_t>(15);
  }
  const size_t alpha =
      static_cast<size_t>(cfg.N) * cfg.T * cfg.Smax * sizeof(float);
  if (alpha > static_cast<size_t>(kCtcAlphaBudget)) {
    return false;  // 护栏（launcher.h「v1 准入域」）
  }
  *bytes = stage + alpha;
  return true;
}

int LaunchCtcLoss(const CtcLossProblem& problem, void* stream) {
  CUcontext context = nullptr;
  const CUresult ctx_rc = CurrentContext(&context);
  if (ctx_rc != CUDA_SUCCESS) {
    return static_cast<int>(ctx_rc);
  }
  if (context == nullptr) {
    return kCtcNoContext;
  }
  const DriverApi& api = GetDriverApi();
  static ModuleCache cache;
  static const char* const kNames[] = {"ctc_loss_kernel"};
  CUmodule module = nullptr;
  CUfunction funcs[1] = {};
  const CUresult mod_rc =
      EnsureModule(api, context, &cache, kctc_kernel_ptx, kNames, 1, &module, funcs);
  if (mod_rc != CUDA_SUCCESS) {
    return static_cast<int>(mod_rc);
  }
  // 参数自检（准入面之外的最后一道防御）。
  // ⚠️ labelsDev/labelLengthsDev/inputLengthsDev **不在这里查**：legacy 路径
  // 门控留 nullptr（由本函数 H2D 暂存后填），v8 路径门控填调用方设备数组 ——
  // 两者都在暂存/门控后才非空 → 检查下移到暂存块之后（首版在此误拒 legacy →
  // 启动失败 → 全转发，SA-0148 单测实锤）。
  const CtcConfig& c = problem.cfg;
  if (c.probs == nullptr || c.costs == nullptr || c.alphaWs == nullptr ||
      c.N <= 0 || c.T <= 0 || c.A <= 0 || c.Umax <= 0 || c.Smax <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (c.wantGrad && c.grads == nullptr) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  // legacy 暂存源必须齐备。
  if (problem.legacyLabels &&
      (problem.hostLabels == nullptr || problem.hostLabelLengths == nullptr ||
       problem.hostInputLengths == nullptr)) {
    return CUDA_ERROR_INVALID_VALUE;
  }

  CtcConfig cfg = c;  // 按值拷贝（驱动 launch 时入参数空间）

  // ── legacy：host 标签 H2D 暂存进 workspace 前缀（stream 有序）───────────────
  if (problem.legacyLabels) {
    const CtcDriverMemcpy& dm = GetCtcDriverMemcpy();
    if (!dm.ok) {
      return CUDA_ERROR_NOT_INITIALIZED;
    }
    // ws 基址 = alphaWs - stageBytes（字节算术；门控按此布局放置）。
    char* wsBase = reinterpret_cast<char*>(const_cast<float*>(cfg.alphaWs)) -
                   static_cast<std::ptrdiff_t>(problem.stageBytes);
    CUdeviceptr ws = reinterpret_cast<CUdeviceptr>(wsBase);
    const size_t labelsBytes = problem.labelsCount * sizeof(int);
    const CUresult r1 = dm.htod_async(ws, problem.hostLabels, labelsBytes,
                                      reinterpret_cast<CUstream>(stream));
    const CUresult r2 = dm.htod_async(
        ws + labelsBytes, problem.hostLabelLengths,
        static_cast<size_t>(c.N) * sizeof(int), reinterpret_cast<CUstream>(stream));
    const CUresult r3 = dm.htod_async(
        ws + labelsBytes + static_cast<size_t>(c.N) * sizeof(int),
        problem.hostInputLengths,
        static_cast<size_t>(c.N) * sizeof(int), reinterpret_cast<CUstream>(stream));
    if (r1 != CUDA_SUCCESS || r2 != CUDA_SUCCESS || r3 != CUDA_SUCCESS) {
      return (r1 != CUDA_SUCCESS) ? static_cast<int>(r1)
                                  : static_cast<int>(r2 != CUDA_SUCCESS ? r2 : r3);
    }
    // 内核读暂存区。
    cfg.labelsDev = reinterpret_cast<const int*>(ws);
    cfg.labelLengthsDev = reinterpret_cast<const int*>(ws + labelsBytes);
    cfg.inputLengthsDev =
        reinterpret_cast<const int*>(ws + labelsBytes +
                                     static_cast<size_t>(c.N) * sizeof(int));
  }

  // 暂存/门控后：三个设备指针必须非空（legacy 暂存填 / v8 门控填）。
  if (cfg.labelsDev == nullptr || cfg.labelLengthsDev == nullptr ||
      cfg.inputLengthsDev == nullptr) {
    return CUDA_ERROR_INVALID_VALUE;
  }

  void* kernel_params[] = {ParamPtr(&cfg)};
  const CUresult rc = api.launch_kernel(
      funcs[0], static_cast<unsigned int>(c.N), 1, 1, kCtcBlock, 1, 1,
      SmemBytes(c.A, c.Umax, c.Smax), reinterpret_cast<CUstream>(stream),
      kernel_params, nullptr);
  return rc == CUDA_SUCCESS ? 0 : static_cast<int>(rc);
}

// ── 门控用 D2H（v8 标签校验；同步 —— 失败即拒 → 转发）────────────────────────
int CtcMemcpyDtoH(void* dst, const void* src, size_t bytes) {
  const CtcDriverMemcpy& dm = GetCtcDriverMemcpy();
  if (!dm.ok) {
    return static_cast<int>(CUDA_ERROR_NOT_INITIALIZED);
  }
  // 当前上下文检查（无上下文 → 拒绝；与启动器同款纪律）。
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