// OpenCuda · 单元测试 · cuDNN 批 B1 小算子（SA-0139 · T-cudnn-v1-b1-smallops）
//
// 被测符号（8 个，src/libcudart/cudnn/cudnn_b1_*.cc 的强定义）：
//   cudnnSoftmaxForward · cudnnSoftmaxBackward · cudnnActivationForward ·
//   cudnnActivationBackward · cudnnOpTensor · cudnnReduceTensor ·
//   cudnnAddTensor · cudnnScaleTensor
//
// ── 三层验证（与 test_cudnn_observed_ops.cc 同构）──────────────────────────────
//   1. **产物绑定**（B1BindingStrongDefinitions）：8 符号在产物 .dynsym 里必须
//      STB_GLOBAL 强定义（不是弱桩）—— W→T 的直接验证。**文件级 ELF 解析**，
//      不需 dlopen / GPU / 改名副本 → 场景 A/B 都跑。
//   2. **数值差分**（逐 op 族）：产物 vs 官方（同输入，容差档）+ 产物 vs 主机
//      double 参考（独立交叉 —— 双独立互证，各自独立正确）。需 GPU + 改名副本。
//   3. **路由**（准入→本地钩子 Δ；退化/NULL→转发 + reason Δ）。需改名副本。
//
// ── 场景 A/B 双验（红线 C）──────────────────────────────────────────────────────
//   场景 A（无 OPENCUDA_REAL_LIB_DIR、/opt/opencuda/cuda-real 不存在）：
//     绑定测试照跑；数值/路由测试**优雅 SKIP**（缺改名副本）。
//   场景 B：全套跑。
//
// ── 硬规矩对照（§9.2.1）────────────────────────────────────────────────────────
//   * 第 2 条：描述符/句柄/设备缓冲用完即销毁（RAII + 显式清理）；
//   * 第 3 条：官方会段错误的路径（optensor/reducetensor 的 NULL desc）**不进**
//     任何用例 —— 路由测试只测 NULL handle / 错 dtype / 坏枚举（官方回 2000/3000）；
//   * 第 4 条：不伪造句柄 —— 出参哨兵只用作「未写入」标记，绝不解引用；
//   * 第 5 条：失败路径出参「原样透传」—— 断言输出保持哨兵。
//
// ── 为什么声明要「转录」而不是 include <cudnn.h> ─────────────────────────────
//
// 单测目标 opencuda_unit_tests 的 include 路径**没有** cuDNN 头目录 → 本文件按
// 官方公开头文件抄录声明（AGENTS.md §7.2「引用官方头文件只复制声明」）。
// 出处：pip nvidia-cudnn-cu13 的官方头（cuDNN 9.24.0）。数值改动 = 改变测试语义。

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

#include "cublaslt/cublas_test_support.h"
#include "common/common_path.h"
#include "forward/forward_manifest.h"
#include "kernels/cuda_driver_test_support.h"
#include "test_framework.h"
#include "test_tolerance_path.h"

namespace {

using opencuda::cublas_test::OwnerPathOf;
using opencuda::cublas_test::QueryDynamicSymbol;
using opencuda::cublas_test::RenamedCopyPath;
using opencuda::cublas_test::SymbolBinding;

// ════════════════════════════════════════════════════════════════════════════
// 官方类型/数值转录（出处：cuDNN 9.24.0 官方公开头文件，只抄声明与数值）
// ════════════════════════════════════════════════════════════════════════════
enum OcStatus {
  kOcSuccess = 0,
  kOcBadParam = 2000,
  kOcNotSupported = 3000,
};

struct OcTensorStruct;
struct OcContext;
struct OcActStruct;
struct OcOpStruct;
struct OcRedStruct;
using OcTensorDesc = OcTensorStruct*;
using OcHandle = OcContext*;
using OcActDesc = OcActStruct*;
using OcOpDesc = OcOpStruct*;
using OcRedDesc = OcRedStruct*;

// cudnnDataType_t（本文件用到的）。
constexpr int kDataFloat = 0;
constexpr int kDataDouble = 1;
constexpr int kDataHalf = 2;
constexpr int kDataBf16 = 9;

constexpr char kCudnnSoname[] = "libcudnn.so.9";

const char* kNotReadySkipReason =
    "产物或官方改名副本未就绪（补救：① 先跑 tools/forward/prepare_real_libs.py "
    "准备改名副本；② 或 export OPENCUDA_REAL_LIB_DIR=<含改名副本的目录>）";

// ════════════════════════════════════════════════════════════════════════════
// 函数指针类型（参数/返回按官方声明转录；枚举用 int 承载 —— ABI 逐位一致）
// ════════════════════════════════════════════════════════════════════════════
using SoftmaxFwdFn = int (*)(OcHandle, int, int, const void*, OcTensorDesc,
                             const void*, const void*, OcTensorDesc, void*);
using SoftmaxBwdFn = int (*)(OcHandle, int, int, const void*, OcTensorDesc,
                             const void*, OcTensorDesc, const void*, const void*,
                             OcTensorDesc, void*);
using ActFwdFn = int (*)(OcHandle, OcActDesc, const void*, OcTensorDesc,
                         const void*, const void*, OcTensorDesc, void*);
using ActBwdFn = int (*)(OcHandle, OcActDesc, const void*, OcTensorDesc,
                         const void*, OcTensorDesc, const void*, OcTensorDesc,
                         const void*, const void*, OcTensorDesc, void*);
using OpTensorFn = int (*)(OcHandle, OcOpDesc, const void*, OcTensorDesc,
                           const void*, const void*, OcTensorDesc, const void*,
                           const void*, OcTensorDesc, void*);
using ReduceFn = int (*)(OcHandle, OcRedDesc, void*, size_t, void*, size_t,
                         const void*, OcTensorDesc, const void*, const void*,
                         OcTensorDesc, void*);
using AddFn = int (*)(OcHandle, const void*, OcTensorDesc, const void*,
                      const void*, OcTensorDesc, void*);
using ScaleFn = int (*)(OcHandle, OcTensorDesc, void*, const void*);

// fixture（官方侧）。
using CreateHandleFn = int (*)(OcHandle*);
using DestroyHandleFn = int (*)(OcHandle);
using CreateTensorFn = int (*)(OcTensorDesc*);
using DestroyTensorFn = int (*)(OcTensorDesc);
using SetTensorFn = int (*)(OcTensorDesc, int, int, const int*, const int*);
using CreateActFn = int (*)(OcActDesc*);
using DestroyActFn = int (*)(OcActDesc);
using SetActFn = int (*)(OcActDesc, int, int, double);
using SetActSwishFn = int (*)(OcActDesc, double);
using CreateOpFn = int (*)(OcOpDesc*);
using DestroyOpFn = int (*)(OcOpDesc);
using SetOpFn = int (*)(OcOpDesc, int, int, int);
using CreateRedFn = int (*)(OcRedDesc*);
using DestroyRedFn = int (*)(OcRedDesc);
using SetRedFn = int (*)(OcRedDesc, int, int, int, int, int);
using GetRedWsFn = int (*)(OcHandle, OcRedDesc, OcTensorDesc, OcTensorDesc,
                           size_t*);

// 钩子。
using CountFn = unsigned long long (*)(void);
using RejectCountFn = unsigned long long (*)(int);
using ResetFn = void (*)(void);

// ════════════════════════════════════════════════════════════════════════════
// 产物侧 / 官方侧加载
// ════════════════════════════════════════════════════════════════════════════
std::string ExecutableDir() {
  char buffer[4096];
  const ssize_t n = ::readlink("/proc/self/exe", buffer, sizeof(buffer) - 1);
  if (n <= 0) {
    return std::string();
  }
  buffer[n] = '\0';
  std::string path(buffer);
  const size_t slash = path.find_last_of('/');
  if (slash == std::string::npos) {
    return std::string();
  }
  return path.substr(0, slash);
}

std::string PickCudnnProductPath() {
  const std::string dir = ExecutableDir();
  if (dir.empty()) {
    return std::string();
  }
  const std::string path = dir + "/libcudnn.so.9";
  if (opencuda::common::FileExists(path)) {
    return path;
  }
  return std::string();
}

void* OpenOfficialCudnn() {
  static void* handle = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    const std::string path = RenamedCopyPath(kCudnnSoname);
    if (!path.empty()) {
      handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    }
  }
  return handle;
}

template <typename Fn>
Fn OfficialSym(const char* name) {
  void* handle = OpenOfficialCudnn();
  if (handle == nullptr) {
    return nullptr;
  }
  dlerror();
  void* address = dlsym(handle, name);
  if (address == nullptr) {
    return nullptr;
  }
  return reinterpret_cast<Fn>(address);
}

// 每符号的钩子四件套 + 全局 reset。
struct SymHooks {
  CountFn local = nullptr;
  CountFn forward = nullptr;
  CountFn fail = nullptr;
  RejectCountFn reject = nullptr;
  bool Ready() const {
    return local && forward && fail && reject;
  }
};

struct ProductApi {
  SoftmaxFwdFn softmax_fwd = nullptr;
  SoftmaxBwdFn softmax_bwd = nullptr;
  ActFwdFn act_fwd = nullptr;
  ActBwdFn act_bwd = nullptr;
  OpTensorFn optensor = nullptr;
  ReduceFn reducetensor = nullptr;
  AddFn addtensor = nullptr;
  ScaleFn scaletensor = nullptr;
  SymHooks softmax_forward, softmax_backward, activation_forward,
      activation_backward, optensor_h, reducetensor_h, addtensor_h,
      scaletensor_h;
  ResetFn reset = nullptr;
  std::string path;

  bool Ready() const {
    return !path.empty() && softmax_fwd && softmax_bwd && act_fwd && act_bwd &&
           optensor && reducetensor && addtensor && scaletensor && reset &&
           softmax_forward.Ready() && softmax_backward.Ready() &&
           activation_forward.Ready() && activation_backward.Ready() &&
           optensor_h.Ready() && reducetensor_h.Ready() &&
           addtensor_h.Ready() && scaletensor_h.Ready();
  }
};

ProductApi LoadProduct() {
  ProductApi api;
  api.path = PickCudnnProductPath();
  if (api.path.empty()) {
    return api;
  }
  void* handle = dlopen(api.path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    return api;
  }
  api.softmax_fwd = reinterpret_cast<SoftmaxFwdFn>(
      dlsym(handle, "cudnnSoftmaxForward"));
  api.softmax_bwd = reinterpret_cast<SoftmaxBwdFn>(
      dlsym(handle, "cudnnSoftmaxBackward"));
  api.act_fwd = reinterpret_cast<ActFwdFn>(
      dlsym(handle, "cudnnActivationForward"));
  api.act_bwd = reinterpret_cast<ActBwdFn>(
      dlsym(handle, "cudnnActivationBackward"));
  api.optensor = reinterpret_cast<OpTensorFn>(dlsym(handle, "cudnnOpTensor"));
  api.reducetensor = reinterpret_cast<ReduceFn>(
      dlsym(handle, "cudnnReduceTensor"));
  api.addtensor = reinterpret_cast<AddFn>(dlsym(handle, "cudnnAddTensor"));
  api.scaletensor = reinterpret_cast<ScaleFn>(
      dlsym(handle, "cudnnScaleTensor"));
  api.reset = reinterpret_cast<ResetFn>(
      dlsym(handle, "opencuda_cudnn_b1_admit_reset_stats"));
  auto hooks = [&](SymHooks* h, const char* base) {
    std::string b(base);
    h->local = reinterpret_cast<CountFn>(
        dlsym(handle, (b + "_local_count").c_str()));
    h->forward = reinterpret_cast<CountFn>(
        dlsym(handle, (b + "_forward_count").c_str()));
    h->fail = reinterpret_cast<CountFn>(
        dlsym(handle, (b + "_fail_count").c_str()));
    h->reject = reinterpret_cast<RejectCountFn>(
        dlsym(handle, (b + "_admit_reject_count").c_str()));
  };
  hooks(&api.softmax_forward, "opencuda_cudnn_b1_softmax_forward");
  hooks(&api.softmax_backward, "opencuda_cudnn_b1_softmax_backward");
  hooks(&api.activation_forward, "opencuda_cudnn_b1_activation_forward");
  hooks(&api.activation_backward, "opencuda_cudnn_b1_activation_backward");
  hooks(&api.optensor_h, "opencuda_cudnn_b1_optensor");
  hooks(&api.reducetensor_h, "opencuda_cudnn_b1_reducetensor");
  hooks(&api.addtensor_h, "opencuda_cudnn_b1_addtensor");
  hooks(&api.scaletensor_h, "opencuda_cudnn_b1_scaletensor");
  return api;
}

struct OfficialApi {
  SoftmaxFwdFn softmax_fwd = nullptr;
  SoftmaxBwdFn softmax_bwd = nullptr;
  ActFwdFn act_fwd = nullptr;
  ActBwdFn act_bwd = nullptr;
  OpTensorFn optensor = nullptr;
  ReduceFn reducetensor = nullptr;
  AddFn addtensor = nullptr;
  ScaleFn scaletensor = nullptr;
  // fixture。
  CreateHandleFn create_handle = nullptr;
  DestroyHandleFn destroy_handle = nullptr;
  CreateTensorFn create_tensor = nullptr;
  DestroyTensorFn destroy_tensor = nullptr;
  SetTensorFn set_tensor = nullptr;
  CreateActFn create_act = nullptr;
  DestroyActFn destroy_act = nullptr;
  SetActFn set_act = nullptr;
  SetActSwishFn set_act_swish = nullptr;
  CreateOpFn create_op = nullptr;
  DestroyOpFn destroy_op = nullptr;
  SetOpFn set_op = nullptr;
  CreateRedFn create_red = nullptr;
  DestroyRedFn destroy_red = nullptr;
  SetRedFn set_red = nullptr;
  GetRedWsFn get_red_ws = nullptr;

  bool Ready() const {
    return softmax_fwd && softmax_bwd && act_fwd && act_bwd && optensor &&
           reducetensor && addtensor && scaletensor && create_handle &&
           destroy_handle && create_tensor && destroy_tensor && set_tensor &&
           create_act && destroy_act && set_act && set_act_swish && create_op &&
           destroy_op && set_op && create_red && destroy_red && set_red &&
           get_red_ws;
  }
};

OfficialApi LoadOfficial() {
  OfficialApi api;
  api.softmax_fwd = OfficialSym<SoftmaxFwdFn>("cudnnSoftmaxForward");
  api.softmax_bwd = OfficialSym<SoftmaxBwdFn>("cudnnSoftmaxBackward");
  api.act_fwd = OfficialSym<ActFwdFn>("cudnnActivationForward");
  api.act_bwd = OfficialSym<ActBwdFn>("cudnnActivationBackward");
  api.optensor = OfficialSym<OpTensorFn>("cudnnOpTensor");
  api.reducetensor = OfficialSym<ReduceFn>("cudnnReduceTensor");
  api.addtensor = OfficialSym<AddFn>("cudnnAddTensor");
  api.scaletensor = OfficialSym<ScaleFn>("cudnnScaleTensor");
  api.create_handle = OfficialSym<CreateHandleFn>("cudnnCreate");
  api.destroy_handle = OfficialSym<DestroyHandleFn>("cudnnDestroy");
  api.create_tensor = OfficialSym<CreateTensorFn>("cudnnCreateTensorDescriptor");
  api.destroy_tensor = OfficialSym<DestroyTensorFn>("cudnnDestroyTensorDescriptor");
  api.set_tensor = OfficialSym<SetTensorFn>("cudnnSetTensorNdDescriptor");
  api.create_act = OfficialSym<CreateActFn>("cudnnCreateActivationDescriptor");
  api.destroy_act = OfficialSym<DestroyActFn>("cudnnDestroyActivationDescriptor");
  api.set_act = OfficialSym<SetActFn>("cudnnSetActivationDescriptor");
  api.set_act_swish =
      OfficialSym<SetActSwishFn>("cudnnSetActivationDescriptorSwishBeta");
  api.create_op = OfficialSym<CreateOpFn>("cudnnCreateOpTensorDescriptor");
  api.destroy_op = OfficialSym<DestroyOpFn>("cudnnDestroyOpTensorDescriptor");
  api.set_op = OfficialSym<SetOpFn>("cudnnSetOpTensorDescriptor");
  api.create_red =
      OfficialSym<CreateRedFn>("cudnnCreateReduceTensorDescriptor");
  api.destroy_red =
      OfficialSym<DestroyRedFn>("cudnnDestroyReduceTensorDescriptor");
  api.set_red = OfficialSym<SetRedFn>("cudnnSetReduceTensorDescriptor");
  api.get_red_ws =
      OfficialSym<GetRedWsFn>("cudnnGetReductionWorkspaceSize");
  return api;
}

// ════════════════════════════════════════════════════════════════════════════
// GPU 夹具 + 容差 + 比较 + 确定性输入（与 test_cudnn_observed_ops.cc 同款）
// ════════════════════════════════════════════════════════════════════════════
// 设备缓冲（ptr 以 void* 形态存 —— cudnn API 收 void*；驱动 API 收
// CUdeviceptr，用时转。与探针 DevBuf 同款）。
struct DeviceBuf {
  void* ptr = nullptr;
  size_t bytes = 0;
  ~DeviceBuf() {
    const auto& api = opencuda::kernel_test::GetDriver();
    if (ptr != nullptr && api.mem_free_v2 != nullptr) {
      api.mem_free_v2(
          static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(ptr)));
    }
  }
};

bool UploadDevice(const void* host, size_t bytes, DeviceBuf* buf,
                  std::string* error) {
  const auto& api = opencuda::kernel_test::GetDriver();
  CUdeviceptr ptr = 0;
  if (api.mem_alloc_v2(&ptr, bytes) != CUDA_SUCCESS) {
    *error = "cuMemAlloc_v2 失败";
    return false;
  }
  if (api.memcpy_htod_v2(ptr, host, bytes) != CUDA_SUCCESS) {
    *error = "cuMemcpyHtoD_v2 失败";
    api.mem_free_v2(ptr);
    return false;
  }
  buf->ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(ptr));
  buf->bytes = bytes;
  return true;
}

bool DownloadDevice(const DeviceBuf& buf, void* host, std::string* error) {
  const auto& api = opencuda::kernel_test::GetDriver();
  const CUdeviceptr ptr =
      static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(buf.ptr));
  if (api.memcpy_dtoh_v2(host, ptr, buf.bytes) != CUDA_SUCCESS) {
    *error = "cuMemcpyDtoH_v2 失败";
    return false;
  }
  return true;
}

void SyncDefault() { opencuda::kernel_test::GetDriver().stream_synchronize(nullptr); }

struct Tolerance {
  double rtol = 0.0;
  double atol = 0.0;
};

bool LoadCudnnTolerance(Tolerance* out) {
  std::string trace;
  const std::string path = ::opencuda::test::ResolveToleranceJsonPath(&trace);
  if (path.empty()) {
    std::fprintf(stderr, "    [tol] %s\n", trace.c_str());
    return false;
  }
  std::FILE* file = std::fopen(path.c_str(), "rb");
  if (file == nullptr) {
    return false;
  }
  std::string text;
  char buffer[4096];
  size_t got = 0;
  while ((got = std::fread(buffer, 1, sizeof(buffer), file)) > 0) {
    text.append(buffer, got);
  }
  std::fclose(file);
  const size_t lib = text.find("\"libcudnn.so.9\"");
  if (lib == std::string::npos) {
    return false;
  }
  const size_t numeric = text.find("\"numeric\"", lib);
  if (numeric == std::string::npos) {
    return false;
  }
  const size_t rtol_at = text.find("\"rtol\"", numeric);
  const size_t atol_at = text.find("\"atol\"", numeric);
  if (rtol_at == std::string::npos || atol_at == std::string::npos) {
    return false;
  }
  const size_t rtol_colon = text.find(':', rtol_at);
  const size_t atol_colon = text.find(':', atol_at);
  if (rtol_colon == std::string::npos || atol_colon == std::string::npos) {
    return false;
  }
  char* end = nullptr;
  out->rtol = std::strtod(text.c_str() + rtol_colon + 1, &end);
  if (end == text.c_str() + rtol_colon + 1) {
    return false;
  }
  out->atol = std::strtod(text.c_str() + atol_colon + 1, &end);
  if (end == text.c_str() + atol_colon + 1) {
    return false;
  }
  return out->rtol > 0.0 && out->atol > 0.0;
}

// CPU 参考比较的容差选择：HALF/BFLOAT16 的产物是 half 精度（相对粒度 ~2^-10
// ≈ 1e-3），与 double CPU 参考的差由 half 舍入主导 → 用 half 档（1e-2，留
// ~10x 余量，仍能抓公式/轴/广播类 gross 错误）；FLOAT/DOUBLE 用库级档。
// ⚠️ 这只用于「产物 vs CPU 参考」的独立交叉；「产物 vs 官方」始终用库级档
// （两者同精度，实测逐位/近逐位一致）。
Tolerance CpuRefTol(int dtype, const Tolerance& tol) {
  if (dtype == kDataHalf || dtype == kDataBf16) {
    return Tolerance{1.0e-2, 1.0e-2};
  }
  return tol;
}

int CompareTolerance(const std::vector<float>& actual,
                     const std::vector<float>& expected,
                     const Tolerance& tolerance, std::string* message) {
  if (actual.size() != expected.size()) {
    *message = "长度不一致";
    return 1;
  }
  int bad = 0;
  for (size_t i = 0; i < actual.size(); ++i) {
    const double got = actual[i];
    const double want = expected[i];
    if (std::isnan(got) != std::isnan(want)) {
      if (bad == 0) *message = "第 " + std::to_string(i) + " 个元素 NaN 不一致";
      ++bad;
      continue;
    }
    if (std::isnan(got)) continue;
    const double limit = tolerance.atol + tolerance.rtol * std::fabs(want);
    if (std::fabs(got - want) > limit) {
      if (bad == 0) {
        *message = "第 " + std::to_string(i) + " 个元素超差：实际 " +
                   std::to_string(got) + "，期望 " + std::to_string(want) +
                   "，限 " + std::to_string(limit);
      }
      ++bad;
    }
  }
  return bad;
}

// LCG 确定性输入（double —— CPU 参考与 FillHost 都吃 double）。
std::vector<double> DeterministicValues(size_t count, uint64_t seed, double lo,
                                        double hi) {
  std::vector<double> out(count);
  uint64_t state = seed * 2862933555777941757ULL + 3037000493ULL;
  for (size_t i = 0; i < count; ++i) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    const double u =
        static_cast<double>((state >> 33) & 0x7FFFFFFFULL) /
        static_cast<double>(0x7FFFFFFF);
    out[i] = lo + u * (hi - lo);
  }
  return out;
}

std::vector<int> ContiguousStrides(const std::vector<int>& dims) {
  std::vector<int> strides(dims.size(), 1);
  for (int i = static_cast<int>(dims.size()) - 2; i >= 0; --i) {
    strides[i] = strides[i + 1] * dims[i + 1];
  }
  return strides;
}

size_t Prod(const std::vector<int>& dims) {
  size_t p = 1;
  for (int d : dims) p *= static_cast<size_t>(d);
  return p;
}

// host 缓冲按 dtype 填充/读回（float/double/half/bf16）。
void FillHost(std::vector<unsigned char>* buf, int dtype,
              const std::vector<double>& values) {
  const size_t es = dtype == kDataDouble ? 8 : (dtype == kDataFloat ? 4 : 2);
  buf->assign(values.size() * es, 0);
  for (size_t i = 0; i < values.size(); ++i) {
    const double v = values[i];
    unsigned char* p = buf->data() + i * es;
    if (dtype == kDataFloat) {
      const float f = static_cast<float>(v);
      std::memcpy(p, &f, 4);
    } else if (dtype == kDataDouble) {
      std::memcpy(p, &v, 8);
    } else if (dtype == kDataHalf) {
      const __half h = __float2half(static_cast<float>(v));
      std::memcpy(p, &h, 2);
    } else {  // bf16
      const __nv_bfloat16 b = __float2bfloat16(static_cast<float>(v));
      std::memcpy(p, &b, 2);
    }
  }
}

std::vector<double> ReadHost(const std::vector<unsigned char>& buf, int dtype) {
  const size_t es = dtype == kDataDouble ? 8 : (dtype == kDataFloat ? 4 : 2);
  const size_t n = buf.size() / es;
  std::vector<double> out(n, 0.0);
  for (size_t i = 0; i < n; ++i) {
    const unsigned char* p = buf.data() + i * es;
    if (dtype == kDataFloat) {
      float f;
      std::memcpy(&f, p, 4);
      out[i] = f;
    } else if (dtype == kDataDouble) {
      std::memcpy(&out[i], p, 8);
    } else if (dtype == kDataHalf) {
      __half h;
      std::memcpy(&h, p, 2);
      out[i] = __half2float(h);
    } else {
      __nv_bfloat16 b;
      std::memcpy(&b, p, 2);
      out[i] = __bfloat162float(b);
    }
  }
  return out;
}

// double → 按 dtype 的 host 缓冲（alpha/beta 标量用）。
void FillScalar(std::vector<unsigned char>* buf, int dtype, double v) {
  FillHost(buf, dtype, {v});
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1. 产物绑定：8 符号 STB_GLOBAL 强定义（文件级 ELF 解析 —— 场景 A/B 都跑）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnB1SmallopsBinding, StrongDefinitionsInProduct) {
  const std::string path = PickCudnnProductPath();
  if (path.empty()) {
    SKIP_TEST("产物 libcudnn.so.9 不在可执行文件目录（先构建）");
  }
  static const char* const kSyms[] = {
      "cudnnSoftmaxForward",   "cudnnSoftmaxBackward",
      "cudnnActivationForward", "cudnnActivationBackward",
      "cudnnOpTensor",         "cudnnReduceTensor",
      "cudnnAddTensor",        "cudnnScaleTensor",
  };
  for (const char* sym : kSyms) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        QueryDynamicSymbol(path, sym);
    EXPECT_TRUE(info.binding == SymbolBinding::kGlobal);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.is_function);
  }
  // 钩子也必须是强定义（opencuda_cudnn_b1_*）。
  const opencuda::cublas_test::DynamicSymbolInfo hook =
      QueryDynamicSymbol(path, "opencuda_cudnn_b1_admit_reset_stats");
  EXPECT_TRUE(hook.binding == SymbolBinding::kGlobal);
  EXPECT_TRUE(hook.defined);
}

// ════════════════════════════════════════════════════════════════════════════
// CPU 参考（double 算术；独立交叉验证用 —— 双独立互证的「另一条路径」）
// ════════════════════════════════════════════════════════════════════════════
namespace {

// softmax 前向参考：mode 0=INSTANCE（每 n 一组 C·HW）/ 1=CHANNEL（每空间位一组
// C）；algo 0=FAST（不减 max）/ 1=ACCURATE（减 max）/ 2=LOG。NCHW 连续。
std::vector<double> RefSoftmaxFwd(const std::vector<double>& x,
                                  const std::vector<int>& dims, int mode,
                                  int algo) {
  const int n = dims[0], c = dims[1];
  long long hw = 1;
  for (size_t d = 2; d < dims.size(); ++d) hw *= dims[d];
  std::vector<double> out(x.size(), 0.0);
  auto group = [&](const std::vector<double>& g) {
    std::vector<double> r(g.size());
    double m = 0.0;
    if (algo != 0) {
      m = g[0];
      for (double v : g) m = std::fmax(m, v);
    }
    double sum = 0.0;
    for (double v : g) sum += std::exp(v - m);
    const double logsum = std::log(sum) + m;  // = logsumexp(x)。
    for (size_t i = 0; i < g.size(); ++i) {
      if (algo == 2) {
        // log-softmax = x_i − logsumexp(x) = g[i] − (m + log sum)。
        // ⚠️ 第一版误写 (g[i]-m)-logsum（双重减 m）—— 与官方/产物差一个 m。
        r[i] = g[i] - logsum;
      } else if (algo == 0) {
        r[i] = std::exp(g[i]) / sum;  // FAST：不减 max（参考也按此，小值下与减 max 同值）
      } else {
        r[i] = std::exp(g[i] - m) / sum;
      }
    }
    return r;
  };
  if (mode == 0) {
    const long long gsz = (long long)c * hw;
    for (int i = 0; i < n; ++i) {
      std::vector<double> g(x.begin() + i * gsz, x.begin() + (i + 1) * gsz);
      const std::vector<double> r = group(g);
      std::copy(r.begin(), r.end(), out.begin() + i * gsz);
    }
  } else {
    for (int i = 0; i < n; ++i) {
      for (long long p = 0; p < hw; ++p) {
        std::vector<double> g(c);
        for (int cc = 0; cc < c; ++cc)
          g[cc] = x[((size_t)i * c + cc) * hw + p];
        const std::vector<double> r = group(g);
        for (int cc = 0; cc < c; ++cc)
          out[((size_t)i * c + cc) * hw + p] = r[cc];
      }
    }
  }
  return out;
}

// softmax 反向参考：FAST/ACCURATE → dx = p·(dy − Σp·dy)；LOG → dx = dy − exp(y)·Σdy。
std::vector<double> RefSoftmaxBwd(const std::vector<double>& y,
                                  const std::vector<double>& dy,
                                  const std::vector<int>& dims, int mode,
                                  int algo) {
  const int n = dims[0], c = dims[1];
  long long hw = 1;
  for (size_t d = 2; d < dims.size(); ++d) hw *= dims[d];
  std::vector<double> out(y.size(), 0.0);
  auto group = [&](const std::vector<double>& gy,
                   const std::vector<double>& gdy) {
    std::vector<double> r(gy.size());
    if (algo == 2) {
      double s = 0.0;
      for (double v : gdy) s += v;
      for (size_t i = 0; i < gy.size(); ++i)
        r[i] = gdy[i] - std::exp(gy[i]) * s;
    } else {
      double s = 0.0;
      for (size_t i = 0; i < gy.size(); ++i) s += gy[i] * gdy[i];
      for (size_t i = 0; i < gy.size(); ++i) r[i] = gy[i] * (gdy[i] - s);
    }
    return r;
  };
  if (mode == 0) {
    const long long gsz = (long long)c * hw;
    for (int i = 0; i < n; ++i) {
      std::vector<double> gy(y.begin() + i * gsz, y.begin() + (i + 1) * gsz);
      std::vector<double> gdy(dy.begin() + i * gsz, dy.begin() + (i + 1) * gsz);
      const std::vector<double> r = group(gy, gdy);
      std::copy(r.begin(), r.end(), out.begin() + i * gsz);
    }
  } else {
    for (int i = 0; i < n; ++i) {
      for (long long p = 0; p < hw; ++p) {
        std::vector<double> gy(c), gdy(c);
        for (int cc = 0; cc < c; ++cc) {
          gy[cc] = y[((size_t)i * c + cc) * hw + p];
          gdy[cc] = dy[((size_t)i * c + cc) * hw + p];
        }
        const std::vector<double> r = group(gy, gdy);
        for (int cc = 0; cc < c; ++cc)
          out[((size_t)i * c + cc) * hw + p] = r[cc];
      }
    }
  }
  return out;
}

// activation 前向参考。
double RefActFwd(int mode, double v, double coef, double sbeta, int nanopt) {
  switch (mode) {
    case 0: return 1.0 / (1.0 + std::exp(-v));
    case 1: {
      if (std::isnan(v)) return nanopt == 1 ? v : 0.0;
      return v > 0 ? v : 0.0;
    }
    case 2: return std::tanh(v);
    case 3: {
      if (std::isnan(v)) return nanopt == 1 ? v : 0.0;
      return std::fmin(std::fmax(v, 0.0), coef);
    }
    case 4: return v >= 0 ? v : coef * (std::exp(v) - 1);
    case 6: {
      const double s = 1.0 / (1.0 + std::exp(-sbeta * v));
      return v * s;
    }
    default: return 0.0;
  }
}

// activation 反向导数参考（x 域）。
double RefActDeriv(int mode, double x, double coef, double sbeta) {
  switch (mode) {
    case 0: {
      const double s = 1.0 / (1.0 + std::exp(-x));
      return s * (1 - s);
    }
    case 1: return x > 0 ? 1.0 : 0.0;
    case 2: {
      const double t = std::tanh(x);
      return 1 - t * t;
    }
    case 3: return (x > 0 && x <= coef) ? 1.0 : 0.0;
    case 4: return x >= 0 ? 1.0 : coef * std::exp(x);
    case 6: {
      const double s = 1.0 / (1.0 + std::exp(-sbeta * x));
      return s + sbeta * x * s * (1 - s);
    }
    default: return 0.0;
  }
}

// optensor 参考（C = op(A,B)；nanOpt 仅 MIN/MAX）。
double RefOpTensor(int op, double a, double b, int nanopt) {
  const bool an = std::isnan(a), bn = std::isnan(b);
  switch (op) {
    case 0: return a + b;
    case 1: return a * b;
    case 2:  // MIN
      if (an && bn) return a;
      if (nanopt == 1) return (an || bn) ? (an ? a : b) : std::fmin(a, b);
      return an ? b : (bn ? a : std::fmin(a, b));
    case 3:  // MAX
      if (an && bn) return a;
      if (nanopt == 1) return (an || bn) ? (an ? a : b) : std::fmax(a, b);
      return an ? b : (bn ? a : std::fmax(a, b));
    case 4: return std::sqrt(a);
    case 5: return 1.0 - a;
    default: return 0.0;
  }
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 夹具（官方侧 handle + 张量描述符；RAII 清理）
// ════════════════════════════════════════════════════════════════════════════
namespace {

struct Fixtures {
  const OfficialApi* off = nullptr;
  OcHandle handle = nullptr;
  std::vector<OcTensorDesc> tens;
  ~Fixtures() {
    if (off == nullptr) return;
    for (OcTensorDesc t : tens) off->destroy_tensor(t);
    if (handle != nullptr) off->destroy_handle(handle);
  }
  bool Make(int ndesc, const std::vector<std::vector<int>>& dims_list,
            int dtype) {
    if (off->create_handle(&handle) != kOcSuccess || handle == nullptr) {
      return false;
    }
    for (const auto& dims : dims_list) {
      OcTensorDesc t = nullptr;
      if (off->create_tensor(&t) != kOcSuccess || t == nullptr) {
        return false;
      }
      tens.push_back(t);  // 先登记（set 失败也由析构清理）。
      const std::vector<int> strides = ContiguousStrides(dims);
      if (off->set_tensor(t, dtype, static_cast<int>(dims.size()), dims.data(),
                          strides.data()) != kOcSuccess) {
        return false;
      }
    }
    return static_cast<int>(ndesc) == static_cast<int>(tens.size());
  }
};

// alpha/beta 标量按 dtype 写入 host 缓冲。
void ScalarBuf(std::vector<unsigned char>* buf, int dtype, double v) {
  FillScalar(buf, dtype, v);
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 2. softmax 前向数值：产物 vs 官方（容差）+ vs CPU 参考（容差）+ 路由钩子
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnB1SmallopsNumerics, SoftmaxForward) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) {
    SKIP_TEST(kNotReadySkipReason);
  }
  Tolerance tol;
  if (!LoadCudnnTolerance(&tol)) {
    SKIP_TEST(std::string("读不到 tolerance.json 的 libcudnn 档") +
              ::opencuda::test::LastToleranceResolveTrace());
  }
  if (!opencuda::kernel_test::EnsureCurrentContext()) {
    SKIP_TEST("建不出 CUDA 上下文（无可用 GPU？）");
  }

  struct Case {
    const char* name;
    std::vector<int> dims;
    int mode, algo, dtype;
    uint64_t seed;
  };
  const std::vector<Case> cases = {
      {"f32_inst_accurate", {1, 4, 8, 8}, 0, 1, kDataFloat, 11},
      {"f32_inst_log", {1, 4, 8, 8}, 0, 2, kDataFloat, 12},
      {"f32_inst_fast", {1, 4, 8, 8}, 0, 0, kDataFloat, 13},
      {"f32_chan_accurate", {2, 4, 4, 4}, 1, 1, kDataFloat, 14},
      {"f32_chan_log", {2, 4, 4, 4}, 1, 2, kDataFloat, 15},
      {"f64_inst_accurate", {1, 2, 4, 4}, 0, 1, kDataDouble, 16},
      {"f32_3d", {2, 4, 8}, 0, 1, kDataFloat, 17},
      {"f32_5d", {1, 2, 2, 4, 4}, 0, 1, kDataFloat, 18},
      {"f32_inst_large", {1, 1, 1, 1024}, 0, 1, kDataFloat, 19},
  };
  for (const Case& c : cases) {
    const size_t total = Prod(c.dims);
    const size_t es = c.dtype == kDataDouble ? 8 : 4;
    Fixtures fx;
    fx.off = &official;
    if (!fx.Make(2, {c.dims, c.dims}, c.dtype)) {
      EXPECT_TRUE(false);
      std::fprintf(stderr, "    [sm_fwd:%s] 夹具创建失败\n", c.name);
      continue;
    }
    std::vector<double> xd = DeterministicValues(total, c.seed, -2.0, 2.0);
    std::vector<unsigned char> xh, yh(total * es, 0);
    FillHost(&xh, c.dtype, xd);
    DeviceBuf dx, dy_off, dy_prod;
    std::string error;
    if (!UploadDevice(xh.data(), xh.size(), &dx, &error) ||
        !UploadDevice(yh.data(), yh.size(), &dy_off, &error) ||
        !UploadDevice(yh.data(), yh.size(), &dy_prod, &error)) {
      EXPECT_TRUE(false);
      continue;
    }
    std::vector<unsigned char> ah, bh;
    ScalarBuf(&ah, c.dtype, 1.0);
    ScalarBuf(&bh, c.dtype, 0.0);

    // 官方先跑。
    const int rc_off = official.softmax_fwd(
        fx.handle, c.algo, c.mode, ah.data(), fx.tens[0], dx.ptr, bh.data(),
        fx.tens[1], dy_off.ptr);
    SyncDefault();
    // 产物后跑（reset 钩子）。
    product.reset();
    const int rc_prod = product.softmax_fwd(
        fx.handle, c.algo, c.mode, ah.data(), fx.tens[0], dx.ptr, bh.data(),
        fx.tens[1], dy_prod.ptr);
    SyncDefault();

    EXPECT_EQ(rc_prod, rc_off);
    if (rc_off != kOcSuccess || rc_prod != kOcSuccess) {
      std::fprintf(stderr, "    [sm_fwd:%s] rc 官方 %d / 产物 %d\n", c.name,
                   rc_off, rc_prod);
      continue;
    }
    std::vector<unsigned char> ob(total * es), op(total * es);
    EXPECT_TRUE(DownloadDevice(dy_off, ob.data(), &error));
    EXPECT_TRUE(DownloadDevice(dy_prod, op.data(), &error));
    const std::vector<double> y_off = ReadHost(ob, c.dtype);
    const std::vector<double> y_prod = ReadHost(op, c.dtype);

    // ① 产物 vs 官方（容差档）。
    std::vector<float> a(total), b(total);
    for (size_t i = 0; i < total; ++i) {
      a[i] = static_cast<float>(y_prod[i]);
      b[i] = static_cast<float>(y_off[i]);
    }
    std::string message;
    int bad = CompareTolerance(a, b, tol, &message);
    EXPECT_EQ(bad, 0);
    if (bad != 0) {
      std::fprintf(stderr, "    [sm_fwd:%s] vs 官方：%s\n", c.name,
                   message.c_str());
    }
    // ② 产物 vs CPU 参考（独立交叉）。
    const std::vector<double> ref = RefSoftmaxFwd(xd, c.dims, c.mode, c.algo);
    std::vector<float> ra(total), rr(total);
    for (size_t i = 0; i < total; ++i) {
      ra[i] = static_cast<float>(y_prod[i]);
      rr[i] = static_cast<float>(ref[i]);
    }
    bad = CompareTolerance(ra, rr, CpuRefTol(c.dtype, tol), &message);
    EXPECT_EQ(bad, 0);
    if (bad != 0) {
      std::fprintf(stderr, "    [sm_fwd:%s] vs CPU 参考：%s\n", c.name,
                   message.c_str());
    }
    // ③ 路由：本地作答。
    EXPECT_EQ(product.softmax_forward.local(), 1ULL);
    EXPECT_EQ(product.softmax_forward.forward(), 0ULL);
    EXPECT_EQ(product.softmax_forward.fail(), 0ULL);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 3. softmax 反向数值
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnB1SmallopsNumerics, SoftmaxBackward) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) {
    SKIP_TEST(kNotReadySkipReason);
  }
  Tolerance tol;
  if (!LoadCudnnTolerance(&tol)) {
    SKIP_TEST("tolerance");
  }
  if (!opencuda::kernel_test::EnsureCurrentContext()) {
    SKIP_TEST("no GPU");
  }
  struct Case {
    const char* name;
    std::vector<int> dims;
    int mode, algo, dtype;
    uint64_t seed;
  };
  const std::vector<Case> cases = {
      {"f32_inst_accurate", {1, 4, 8, 8}, 0, 1, kDataFloat, 21},
      {"f32_inst_log", {1, 4, 8, 8}, 0, 2, kDataFloat, 22},
      {"f32_chan", {2, 4, 4, 4}, 1, 1, kDataFloat, 23},
      {"f64_inst", {1, 2, 4, 4}, 0, 1, kDataDouble, 24},
  };
  for (const Case& c : cases) {
    const size_t total = Prod(c.dims);
    const size_t es = c.dtype == kDataDouble ? 8 : 4;
    Fixtures fx;
    fx.off = &official;
    if (!fx.Make(3, {c.dims, c.dims, c.dims}, c.dtype)) {
      EXPECT_TRUE(false);
      continue;
    }
    // y = 前向输出（先跑官方前向得到真实 y）；dy 随机。
    std::vector<double> xd = DeterministicValues(total, c.seed, -2.0, 2.0);
    std::vector<double> dyd = DeterministicValues(total, c.seed + 100, -0.5, 0.5);
    std::vector<unsigned char> xh, dyh;
    FillHost(&xh, c.dtype, xd);
    FillHost(&dyh, c.dtype, dyd);
    DeviceBuf dx, ddy, dy_off, dx_off, dx_prod;
    std::string error;
    // ⚠️ y（前向输出）/ dx_off / dx_prod 都要分配（零填充）—— 漏分配 →
    // 官方前向写 nullptr → rc!=0（第一版铁证）。
    const std::vector<unsigned char> zeros(total * es, 0);
    if (!UploadDevice(xh.data(), xh.size(), &dx, &error) ||
        !UploadDevice(dyh.data(), dyh.size(), &ddy, &error) ||
        !UploadDevice(zeros.data(), zeros.size(), &dy_off, &error) ||
        !UploadDevice(zeros.data(), zeros.size(), &dx_off, &error) ||
        !UploadDevice(zeros.data(), zeros.size(), &dx_prod, &error)) {
      EXPECT_TRUE(false);
      continue;
    }
    std::vector<unsigned char> ah, bh;
    ScalarBuf(&ah, c.dtype == kDataDouble ? kDataDouble : kDataFloat, 1.0);
    ScalarBuf(&bh, c.dtype == kDataDouble ? kDataDouble : kDataFloat, 0.0);
    // 官方前向 → y（dy_off 缓冲；xDesc/yDesc 同形，复用 tens[0]）。
    const int rc_fwd = official.softmax_fwd(
        fx.handle, c.algo, c.mode, ah.data(), fx.tens[0], dx.ptr, bh.data(),
        fx.tens[0], dy_off.ptr);
    SyncDefault();
    if (rc_fwd != kOcSuccess) {
      EXPECT_TRUE(false);
      continue;
    }
    // 官方反向（y=dy_off 缓冲，dy=ddy，dx=dx_off）。
    const int rc_off = official.softmax_bwd(
        fx.handle, c.algo, c.mode, ah.data(), fx.tens[0], dy_off.ptr,
        fx.tens[1], ddy.ptr, bh.data(), fx.tens[2], dx_off.ptr);
    SyncDefault();
    product.reset();
    const int rc_prod = product.softmax_bwd(
        fx.handle, c.algo, c.mode, ah.data(), fx.tens[0], dy_off.ptr,
        fx.tens[1], ddy.ptr, bh.data(), fx.tens[2], dx_prod.ptr);
    SyncDefault();
    EXPECT_EQ(rc_prod, rc_off);
    if (rc_off != kOcSuccess || rc_prod != kOcSuccess) {
      continue;
    }
    std::vector<unsigned char> obo(total * es), obp(total * es),
        ybv(total * es);
    EXPECT_TRUE(DownloadDevice(dx_off, obo.data(), &error));
    EXPECT_TRUE(DownloadDevice(dx_prod, obp.data(), &error));
    EXPECT_TRUE(DownloadDevice(dy_off, ybv.data(), &error));  // 前向输出 y。
    const std::vector<double> yv = ReadHost(ybv, c.dtype);
    const std::vector<double> x_off = ReadHost(obo, c.dtype);
    const std::vector<double> x_prod = ReadHost(obp, c.dtype);
    std::vector<float> a(total), b(total);
    for (size_t i = 0; i < total; ++i) {
      a[i] = static_cast<float>(x_prod[i]);
      b[i] = static_cast<float>(x_off[i]);
    }
    std::string message;
    EXPECT_EQ(CompareTolerance(a, b, tol, &message), 0);
    // CPU 参考。
    const std::vector<double> ref = RefSoftmaxBwd(yv, dyd, c.dims, c.mode, c.algo);
    std::vector<float> ra(total), rr(total);
    for (size_t i = 0; i < total; ++i) {
      ra[i] = static_cast<float>(x_prod[i]);
      rr[i] = static_cast<float>(ref[i]);
    }
    int bad = CompareTolerance(ra, rr, CpuRefTol(c.dtype, tol), &message);
    EXPECT_EQ(bad, 0);
    if (bad != 0) {
      std::fprintf(stderr, "    [sm_bwd:%s] vs CPU：%s\n", c.name, message.c_str());
    }
    EXPECT_EQ(product.softmax_backward.local(), 1ULL);
    EXPECT_EQ(product.softmax_backward.forward(), 0ULL);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 4. activation 前向/反向数值（desc 经官方 fixture 创建 → 产物经官方 getter 读）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnB1SmallopsNumerics, Activation) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) {
    SKIP_TEST(kNotReadySkipReason);
  }
  Tolerance tol;
  if (!LoadCudnnTolerance(&tol)) {
    SKIP_TEST("tolerance");
  }
  if (!opencuda::kernel_test::EnsureCurrentContext()) {
    SKIP_TEST("no GPU");
  }
  struct Case {
    const char* name;
    int mode, dtype, nanopt;
    double coef, sbeta;
    uint64_t seed;
  };
  const std::vector<Case> cases = {
      {"f32_relu", 1, kDataFloat, 0, 1.0, 1.0, 31},
      {"f32_sigmoid", 0, kDataFloat, 0, 1.0, 1.0, 32},
      {"f32_tanh", 2, kDataFloat, 0, 1.0, 1.0, 33},
      {"f32_clipped", 3, kDataFloat, 0, 2.0, 1.0, 34},
      {"f32_elu", 4, kDataFloat, 0, 0.5, 1.0, 35},
      {"f32_swish", 6, kDataFloat, 0, 1.0, 2.0, 36},
      {"f64_tanh", 2, kDataDouble, 0, 1.0, 1.0, 37},
      {"f16_relu", 1, kDataHalf, 0, 1.0, 1.0, 38},
      {"f16_sigmoid", 0, kDataHalf, 0, 1.0, 1.0, 39},
      {"bf16_relu", 1, kDataBf16, 0, 1.0, 1.0, 40},
      {"f32_relu_nanprop", 1, kDataFloat, 1, 1.0, 1.0, 41},
  };
  const std::vector<int> dims = {1, 4, 4, 4};
  const size_t total = Prod(dims);
  for (const Case& c : cases) {
    const size_t es = c.dtype == kDataDouble ? 8 : (c.dtype == kDataFloat ? 4 : 2);
    Fixtures fx;
    fx.off = &official;
    if (!fx.Make(2, {dims, dims}, c.dtype)) {
      EXPECT_TRUE(false);
      continue;
    }
    OcActDesc act = nullptr;
    if (official.create_act(&act) != kOcSuccess || act == nullptr) {
      EXPECT_TRUE(false);
      continue;
    }
    if (official.set_act(act, c.mode, c.nanopt, c.coef) != kOcSuccess) {
      EXPECT_TRUE(false);
      official.destroy_act(act);
      continue;
    }
    if (official.set_act_swish(act, c.sbeta) != kOcSuccess) {
      EXPECT_TRUE(false);
      official.destroy_act(act);
      continue;
    }
    std::vector<double> xd = DeterministicValues(total, c.seed, -3.0, 3.0);
    if (c.name == std::string("f32_relu_nanprop")) xd[0] = std::nan("");
    std::vector<unsigned char> xh, yh(total * es, 0);
    FillHost(&xh, c.dtype, xd);
    DeviceBuf dx, dy_off, dy_prod;
    std::string error;
    if (!UploadDevice(xh.data(), xh.size(), &dx, &error) ||
        !UploadDevice(yh.data(), yh.size(), &dy_off, &error) ||
        !UploadDevice(yh.data(), yh.size(), &dy_prod, &error)) {
      EXPECT_TRUE(false);
      official.destroy_act(act);
      continue;
    }
    std::vector<unsigned char> ah, bh;
    // alpha/beta 逐 dtype：DOUBLE→double*；其余（含 HALF/BF16）→float*（官方
    // legacy 标量规则，探针钉死）。
    ScalarBuf(&ah, c.dtype == kDataDouble ? kDataDouble : kDataFloat, 1.0);
    ScalarBuf(&bh, c.dtype == kDataDouble ? kDataDouble : kDataFloat, 0.0);
    const int rc_off = official.act_fwd(fx.handle, act, ah.data(), fx.tens[0],
                                        dx.ptr, bh.data(), fx.tens[1], dy_off.ptr);
    SyncDefault();
    product.reset();
    const int rc_prod = product.act_fwd(fx.handle, act, ah.data(), fx.tens[0],
                                        dx.ptr, bh.data(), fx.tens[1], dy_prod.ptr);
    SyncDefault();
    official.destroy_act(act);
    EXPECT_EQ(rc_prod, rc_off);
    if (rc_off != kOcSuccess || rc_prod != kOcSuccess) {
      continue;
    }
    std::vector<unsigned char> ob(total * es), op(total * es);
    DownloadDevice(dy_off, ob.data(), &error);
    DownloadDevice(dy_prod, op.data(), &error);
    const std::vector<double> y_off = ReadHost(ob, c.dtype);
    const std::vector<double> y_prod = ReadHost(op, c.dtype);
    std::vector<float> a(total), b(total);
    for (size_t i = 0; i < total; ++i) {
      a[i] = static_cast<float>(y_prod[i]);
      b[i] = static_cast<float>(y_off[i]);
    }
    std::string message;
    EXPECT_EQ(CompareTolerance(a, b, tol, &message), 0);
    // CPU 参考（NaN 用例只比 NaN 位置 —— 参考不算 NaN，单独处理）。
    if (c.name != std::string("f32_relu_nanprop")) {
      std::vector<float> ra(total), rr(total);
      for (size_t i = 0; i < total; ++i) {
        ra[i] = static_cast<float>(y_prod[i]);
        rr[i] = static_cast<float>(RefActFwd(c.mode, xd[i], c.coef, c.sbeta, c.nanopt));
      }
      EXPECT_EQ(CompareTolerance(ra, rr, CpuRefTol(c.dtype, tol), &message), 0);
      if (!message.empty()) {
        std::fprintf(stderr, "    [act:%s] vs CPU：%s\n", c.name, message.c_str());
      }
    }
    EXPECT_EQ(product.activation_forward.local(), 1ULL);
    EXPECT_EQ(product.activation_forward.forward(), 0ULL);
  }
}

TEST(CudnnB1SmallopsNumerics, ActivationBackward) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) {
    SKIP_TEST(kNotReadySkipReason);
  }
  Tolerance tol;
  if (!LoadCudnnTolerance(&tol)) SKIP_TEST("tolerance");
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");
  struct Case {
    const char* name;
    int mode, dtype;
    double coef, sbeta;
    uint64_t seed;
  };
  const std::vector<Case> cases = {
      {"f32_relu", 1, kDataFloat, 1.0, 1.0, 51},
      {"f32_sigmoid", 0, kDataFloat, 1.0, 1.0, 52},
      {"f32_tanh", 2, kDataFloat, 1.0, 1.0, 53},
      {"f32_clipped", 3, kDataFloat, 2.0, 1.0, 54},
      {"f32_elu", 4, kDataFloat, 0.5, 1.0, 55},
      {"f32_swish", 6, kDataFloat, 1.0, 2.0, 56},
      {"f64_tanh", 2, kDataDouble, 1.0, 1.0, 57},
  };
  const std::vector<int> dims = {1, 4, 4, 4};
  const size_t total = Prod(dims);
  for (const Case& c : cases) {
    const size_t es = c.dtype == kDataDouble ? 8 : 4;
    Fixtures fx;
    fx.off = &official;
    if (!fx.Make(3, {dims, dims, dims}, c.dtype)) {
      EXPECT_TRUE(false);
      continue;
    }
    OcActDesc act = nullptr;
    if (official.create_act(&act) != kOcSuccess || act == nullptr) {
      EXPECT_TRUE(false);
      continue;
    }
    official.set_act(act, c.mode, 0, c.coef);
    official.set_act_swish(act, c.sbeta);
    std::vector<double> xd = DeterministicValues(total, c.seed, -3.0, 3.0);
    std::vector<double> dyd = DeterministicValues(total, c.seed + 50, -0.5, 0.5);
    std::vector<unsigned char> xh, dyh;
    FillHost(&xh, c.dtype, xd);
    FillHost(&dyh, c.dtype, dyd);
    DeviceBuf dx, ddy, dy_buf, dx_off, dx_prod;
    std::string error;
    // ⚠️ y（dy_buf，前向输出）/ dx_off / dx_prod 都要分配（漏分配 → 官方前向
    // 写 nullptr → rc!=0，第一版铁证）。
    const std::vector<unsigned char> zeros(total * es, 0);
    if (!UploadDevice(xh.data(), xh.size(), &dx, &error) ||
        !UploadDevice(dyh.data(), dyh.size(), &ddy, &error) ||
        !UploadDevice(zeros.data(), zeros.size(), &dy_buf, &error) ||
        !UploadDevice(zeros.data(), zeros.size(), &dx_off, &error) ||
        !UploadDevice(zeros.data(), zeros.size(), &dx_prod, &error)) {
      EXPECT_TRUE(false);
      official.destroy_act(act);
      continue;
    }
    std::vector<unsigned char> ah, bh;
    // alpha/beta 逐 dtype：DOUBLE→double*；其余（含 HALF/BF16）→float*
    // （官方 legacy 标量规则，探针钉死 —— 写成 half 缓冲会被按 float 读错）。
    ScalarBuf(&ah, c.dtype == kDataDouble ? kDataDouble : kDataFloat, 1.0);
    ScalarBuf(&bh, c.dtype == kDataDouble ? kDataDouble : kDataFloat, 0.0);
    // 官方前向 → y（dy_buf 复用为 y）。
    if (official.act_fwd(fx.handle, act, ah.data(), fx.tens[0], dx.ptr, bh.data(),
                         fx.tens[1], dy_buf.ptr) != kOcSuccess) {
      EXPECT_TRUE(false);
      official.destroy_act(act);
      continue;
    }
    SyncDefault();
    // 官方反向（y=dy_buf, dy=ddy, x=dx → dx_off）。
    const int rc_off = official.act_bwd(
        fx.handle, act, ah.data(), fx.tens[1], dy_buf.ptr, fx.tens[2], ddy.ptr,
        fx.tens[0], dx.ptr, bh.data(), fx.tens[2], dx_off.ptr);
    SyncDefault();
    product.reset();
    const int rc_prod = product.act_bwd(
        fx.handle, act, ah.data(), fx.tens[1], dy_buf.ptr, fx.tens[2], ddy.ptr,
        fx.tens[0], dx.ptr, bh.data(), fx.tens[2], dx_prod.ptr);
    SyncDefault();
    official.destroy_act(act);
    EXPECT_EQ(rc_prod, rc_off);
    if (rc_off != kOcSuccess || rc_prod != kOcSuccess) continue;
    std::vector<unsigned char> obo(total * es), obp(total * es);
    DownloadDevice(dx_off, obo.data(), &error);
    DownloadDevice(dx_prod, obp.data(), &error);
    const std::vector<double> x_off = ReadHost(obo, c.dtype);
    const std::vector<double> x_prod = ReadHost(obp, c.dtype);
    std::vector<float> a(total), b(total);
    for (size_t i = 0; i < total; ++i) {
      a[i] = static_cast<float>(x_prod[i]);
      b[i] = static_cast<float>(x_off[i]);
    }
    std::string message;
    EXPECT_EQ(CompareTolerance(a, b, tol, &message), 0);
    // CPU 参考：dx = dy · f'(x)。
    std::vector<float> ra(total), rr(total);
    for (size_t i = 0; i < total; ++i) {
      ra[i] = static_cast<float>(x_prod[i]);
      rr[i] = static_cast<float>(dyd[i] * RefActDeriv(c.mode, xd[i], c.coef, c.sbeta));
    }
    int bad = CompareTolerance(ra, rr, CpuRefTol(c.dtype, tol), &message);
    EXPECT_EQ(bad, 0);
    if (bad != 0) {
      std::fprintf(stderr, "    [act_bwd:%s] vs CPU：%s\n", c.name, message.c_str());
    }
    EXPECT_EQ(product.activation_backward.local(), 1ULL);
    EXPECT_EQ(product.activation_backward.forward(), 0ULL);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 5. optensor 数值（逐 op × dtype×compType）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnB1SmallopsNumerics, OpTensor) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) SKIP_TEST(kNotReadySkipReason);
  Tolerance tol;
  if (!LoadCudnnTolerance(&tol)) SKIP_TEST("tolerance");
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");
  struct Case {
    const char* name;
    int op, dtype, comptype, nanopt;
    uint64_t seed;
  };
  const std::vector<Case> cases = {
      {"f32_add", 0, kDataFloat, kDataFloat, 0, 61},
      {"f32_mul", 1, kDataFloat, kDataFloat, 0, 62},
      {"f32_min", 2, kDataFloat, kDataFloat, 0, 63},
      {"f32_max", 3, kDataFloat, kDataFloat, 0, 64},
      {"f32_sqrt", 4, kDataFloat, kDataFloat, 0, 65},
      {"f32_not", 5, kDataFloat, kDataFloat, 0, 66},
      {"f64_add", 0, kDataDouble, kDataDouble, 0, 67},
      {"f16_add", 0, kDataHalf, kDataFloat, 0, 68},
      {"f16_mul", 1, kDataHalf, kDataFloat, 0, 69},
      {"f32_min_nanprop", 2, kDataFloat, kDataFloat, 1, 70},
  };
  const std::vector<int> dims = {1, 4, 4, 4};
  const size_t total = Prod(dims);
  for (const Case& c : cases) {
    const size_t es = c.dtype == kDataDouble ? 8 : (c.dtype == kDataFloat ? 4 : 2);
    Fixtures fx;
    fx.off = &official;
    if (!fx.Make(3, {dims, dims, dims}, c.dtype)) {
      EXPECT_TRUE(false);
      continue;
    }
    OcOpDesc op = nullptr;
    if (official.create_op(&op) != kOcSuccess || op == nullptr) {
      EXPECT_TRUE(false);
      continue;
    }
    official.set_op(op, c.op, c.comptype, c.nanopt);
    std::vector<double> ad = DeterministicValues(total, c.seed, -2.0, 3.0);
    std::vector<double> bd = DeterministicValues(total, c.seed + 10, -2.0, 3.0);
    if (c.op == 4) {  // SQRT：A 取非负。
      for (double& v : ad) v = std::fabs(v);
    }
    if (c.name == std::string("f32_min_nanprop")) { ad[0] = std::nan(""); bd[0] = std::nan(""); }
    std::vector<unsigned char> ah, bh, ch(total * es, 0);
    FillHost(&ah, c.dtype, ad);
    FillHost(&bh, c.dtype, bd);
    DeviceBuf da, db, dc_off, dc_prod;
    std::string error;
    if (!UploadDevice(ah.data(), ah.size(), &da, &error) ||
        !UploadDevice(bh.data(), bh.size(), &db, &error) ||
        !UploadDevice(ch.data(), ch.size(), &dc_off, &error) ||
        !UploadDevice(ch.data(), ch.size(), &dc_prod, &error)) {
      EXPECT_TRUE(false);
      official.destroy_op(op);
      continue;
    }
    std::vector<unsigned char> a1, a2, bt;
    // optensor 的 alpha 逐 dtype（FLOAT/HALF/BF16→float；DOUBLE→double）。
    ScalarBuf(&a1, c.dtype == kDataDouble ? kDataDouble : kDataFloat, 1.0);
    ScalarBuf(&a2, c.dtype == kDataDouble ? kDataDouble : kDataFloat, 1.0);
    ScalarBuf(&bt, c.dtype == kDataDouble ? kDataDouble : kDataFloat, 0.0);
    const int rc_off = official.optensor(
        fx.handle, op, a1.data(), fx.tens[0], da.ptr, a2.data(), fx.tens[1],
        db.ptr, bt.data(), fx.tens[2], dc_off.ptr);
    SyncDefault();
    product.reset();
    const int rc_prod = product.optensor(
        fx.handle, op, a1.data(), fx.tens[0], da.ptr, a2.data(), fx.tens[1],
        db.ptr, bt.data(), fx.tens[2], dc_prod.ptr);
    SyncDefault();
    official.destroy_op(op);
    EXPECT_EQ(rc_prod, rc_off);
    if (rc_off != kOcSuccess || rc_prod != kOcSuccess) {
      std::fprintf(stderr, "    [optensor:%s] rc 官方 %d / 产物 %d\n", c.name,
                   rc_off, rc_prod);
      continue;
    }
    std::vector<unsigned char> ob(total * es), opb(total * es);
    DownloadDevice(dc_off, ob.data(), &error);
    DownloadDevice(dc_prod, opb.data(), &error);
    const std::vector<double> c_off = ReadHost(ob, c.dtype);
    const std::vector<double> c_prod = ReadHost(opb, c.dtype);
    std::vector<float> a(total), b(total);
    for (size_t i = 0; i < total; ++i) {
      a[i] = static_cast<float>(c_prod[i]);
      b[i] = static_cast<float>(c_off[i]);
    }
    std::string message;
    int bad = CompareTolerance(a, b, tol, &message);
    EXPECT_EQ(bad, 0);
    if (bad != 0) {
      std::fprintf(stderr, "    [optensor:%s] vs 官方：%s\n", c.name, message.c_str());
    }
    // CPU 参考（NaN 用例只比 NaN 位置）。
    if (c.name != std::string("f32_min_nanprop")) {
      std::vector<float> ra(total), rr(total);
      for (size_t i = 0; i < total; ++i) {
        ra[i] = static_cast<float>(c_prod[i]);
        rr[i] = static_cast<float>(RefOpTensor(c.op, ad[i], bd[i], c.nanopt));
      }
      bad = CompareTolerance(ra, rr, CpuRefTol(c.dtype, tol), &message);
      EXPECT_EQ(bad, 0);
      if (bad != 0) {
        std::fprintf(stderr, "    [optensor:%s] vs CPU：%s\n", c.name, message.c_str());
      }
    }
    EXPECT_EQ(product.optensor_h.local(), 1ULL);
    EXPECT_EQ(product.optensor_h.forward(), 0ULL);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 6. reducetensor 数值（逐 op；轴 [N,C,H,W]→[1,C,1,1]；带 workspace）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnB1SmallopsNumerics, ReduceTensor) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) SKIP_TEST(kNotReadySkipReason);
  Tolerance tol;
  if (!LoadCudnnTolerance(&tol)) SKIP_TEST("tolerance");
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");
  struct Case {
    const char* name;
    int op, dtype, comptype;
    uint64_t seed;
  };
  const std::vector<Case> cases = {
      {"f32_add", 0, kDataFloat, kDataFloat, 81},
      {"f32_mul", 1, kDataFloat, kDataFloat, 82},
      {"f32_min", 2, kDataFloat, kDataFloat, 83},
      {"f32_max", 3, kDataFloat, kDataFloat, 84},
      {"f32_amax", 4, kDataFloat, kDataFloat, 85},
      {"f32_avg", 5, kDataFloat, kDataFloat, 86},
      {"f32_norm1", 6, kDataFloat, kDataFloat, 87},
      {"f32_norm2", 7, kDataFloat, kDataFloat, 88},
      {"f32_mulnozeros", 8, kDataFloat, kDataFloat, 89},
      {"f64_add", 0, kDataDouble, kDataDouble, 90},
      {"f16_add", 0, kDataHalf, kDataFloat, 91},
  };
  const std::vector<int> adims = {2, 3, 4, 4};   // [N,C,H,W]
  const std::vector<int> cdims = {1, 3, 1, 1};   // 每通道对 N,H,W 归约
  const size_t atotal = Prod(adims), ctotal = Prod(cdims);
  for (const Case& c : cases) {
    const size_t es = c.dtype == kDataDouble ? 8 : (c.dtype == kDataFloat ? 4 : 2);
    Fixtures fx;
    fx.off = &official;
    if (!fx.Make(2, {adims, cdims}, c.dtype)) {
      EXPECT_TRUE(false);
      continue;
    }
    OcRedDesc red = nullptr;
    if (official.create_red(&red) != kOcSuccess || red == nullptr) {
      EXPECT_TRUE(false);
      continue;
    }
    // set_red(op, comptype, nanopt=NOT_PROPAGATE, indices=NO_INDICES(0), 32BIT(0))。
    official.set_red(red, c.op, c.comptype, 0, 0, 0);
    // workspace 尺寸（官方 getter）。
    size_t ws = 0;
    if (official.get_red_ws(fx.handle, red, fx.tens[0], fx.tens[1], &ws) !=
        kOcSuccess) {
      EXPECT_TRUE(false);
      official.destroy_red(red);
      continue;
    }
    std::vector<unsigned char> wsbuf(ws ? ws : 1, 0);
    DeviceBuf da, dc_off, dc_prod, dws_off, dws_prod;
    std::string error;
    std::vector<double> ad = DeterministicValues(atotal, c.seed, -2.0, 3.0);
    if (c.op == 1 || c.op == 8) {  // MUL/MUL_NO_ZEROS：避免溢出，取值小。
      for (double& v : ad) v = std::fabs(v) * 0.5 + 0.5;
    }
    std::vector<unsigned char> ah;
    FillHost(&ah, c.dtype, ad);
    if (!UploadDevice(ah.data(), ah.size(), &da, &error) ||
        !UploadDevice(std::vector<unsigned char>(ctotal * es, 0).data(),
                      ctotal * es, &dc_off, &error) ||
        !UploadDevice(std::vector<unsigned char>(ctotal * es, 0).data(),
                      ctotal * es, &dc_prod, &error) ||
        !UploadDevice(wsbuf.data(), wsbuf.size(), &dws_off, &error) ||
        !UploadDevice(wsbuf.data(), wsbuf.size(), &dws_prod, &error)) {
      EXPECT_TRUE(false);
      official.destroy_red(red);
      continue;
    }
    std::vector<unsigned char> a1, bt;
    ScalarBuf(&a1, c.dtype == kDataDouble ? kDataDouble : kDataFloat, 1.0);
    ScalarBuf(&bt, c.dtype == kDataDouble ? kDataDouble : kDataFloat, 0.0);
    const int rc_off = official.reducetensor(
        fx.handle, red, nullptr, 0, dws_off.ptr, ws, a1.data(), fx.tens[0],
        da.ptr, bt.data(), fx.tens[1], dc_off.ptr);
    SyncDefault();
    product.reset();
    const int rc_prod = product.reducetensor(
        fx.handle, red, nullptr, 0, dws_prod.ptr, ws, a1.data(), fx.tens[0],
        da.ptr, bt.data(), fx.tens[1], dc_prod.ptr);
    SyncDefault();
    official.destroy_red(red);
    EXPECT_EQ(rc_prod, rc_off);
    if (rc_off != kOcSuccess || rc_prod != kOcSuccess) {
      std::fprintf(stderr, "    [reduce:%s] rc 官方 %d / 产物 %d\n", c.name,
                   rc_off, rc_prod);
      continue;
    }
    std::vector<unsigned char> ob(ctotal * es), opb(ctotal * es);
    DownloadDevice(dc_off, ob.data(), &error);
    DownloadDevice(dc_prod, opb.data(), &error);
    const std::vector<double> c_off = ReadHost(ob, c.dtype);
    const std::vector<double> c_prod = ReadHost(opb, c.dtype);
    std::vector<float> a(ctotal), b(ctotal);
    for (size_t i = 0; i < ctotal; ++i) {
      a[i] = static_cast<float>(c_prod[i]);
      b[i] = static_cast<float>(c_off[i]);
    }
    std::string message;
    int bad = CompareTolerance(a, b, tol, &message);
    EXPECT_EQ(bad, 0);
    if (bad != 0) {
      std::fprintf(stderr, "    [reduce:%s] vs 官方：%s\n", c.name, message.c_str());
    }
    // CPU 参考：每通道 c 对 {a[n][c][h][w]} 归约。
    const int N = adims[0], C = adims[1], H = adims[2], W = adims[3];
    std::vector<float> ra(ctotal), rr(ctotal);
    for (int ch = 0; ch < C; ++ch) {
      std::vector<double> g;
      for (int n = 0; n < N; ++n)
        for (int h = 0; h < H; ++h)
          for (int w = 0; w < W; ++w)
            g.push_back(ad[((n * C + ch) * H + h) * W + w]);
      double acc;
      switch (c.op) {
        case 0: acc = 0; for (double v : g) acc += v; break;
        case 1: acc = 1; for (double v : g) acc *= v; break;
        case 2: acc = g[0]; for (double v : g) acc = std::fmin(acc, v); break;
        case 3: acc = g[0]; for (double v : g) acc = std::fmax(acc, v); break;
        case 4: acc = 0; for (double v : g) acc = std::fmax(acc, std::fabs(v)); break;
        case 5: acc = 0; for (double v : g) acc += v; acc /= g.size(); break;
        case 6: acc = 0; for (double v : g) acc += std::fabs(v); break;
        case 7: acc = 0; for (double v : g) acc += v * v; acc = std::sqrt(acc); break;
        default: acc = 1; for (double v : g) if (v != 0) acc *= v; break;  // MUL_NO_ZEROS
      }
      ra[ch] = static_cast<float>(c_prod[ch]);
      rr[ch] = static_cast<float>(acc);
    }
    bad = CompareTolerance(ra, rr, CpuRefTol(c.dtype, tol), &message);
    EXPECT_EQ(bad, 0);
    if (bad != 0) {
      std::fprintf(stderr, "    [reduce:%s] vs CPU：%s\n", c.name, message.c_str());
    }
    EXPECT_EQ(product.reducetensor_h.local(), 1ULL);
    EXPECT_EQ(product.reducetensor_h.forward(), 0ULL);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 7. addtensor 数值（bias 广播）+ scaletensor 数值（任意 α）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnB1SmallopsNumerics, AddAndScale) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) SKIP_TEST(kNotReadySkipReason);
  Tolerance tol;
  if (!LoadCudnnTolerance(&tol)) SKIP_TEST("tolerance");
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  // ── addtensor：C = A广播（α=1,β=0）。A=[1,C,1,1] bias，C=[N,C,H,W]。──
  struct AddCase { const char* name; int dtype; uint64_t seed; };
  const std::vector<AddCase> adds = {
      {"f32", kDataFloat, 101}, {"f64", kDataDouble, 102},
      {"f16", kDataHalf, 103},
  };
  const std::vector<int> cdims = {2, 3, 4, 4}, adims = {1, 3, 1, 1};
  const size_t ctotal = Prod(cdims), atotal = Prod(adims);
  for (const AddCase& c : adds) {
    const size_t es = c.dtype == kDataDouble ? 8 : (c.dtype == kDataFloat ? 4 : 2);
    Fixtures fx;
    fx.off = &official;
    if (!fx.Make(2, {adims, cdims}, c.dtype)) { EXPECT_TRUE(false); continue; }
    std::vector<double> av(atotal), cv(ctotal, 0.0);
    for (size_t i = 0; i < atotal; ++i) av[i] = DeterministicValues(1, c.seed + i, -1.0, 1.0)[0];
    std::vector<unsigned char> ah, ch(ctotal * es, 0);
    FillHost(&ah, c.dtype, av);
    DeviceBuf da, dc_off, dc_prod;
    std::string error;
    if (!UploadDevice(ah.data(), ah.size(), &da, &error) ||
        !UploadDevice(ch.data(), ch.size(), &dc_off, &error) ||
        !UploadDevice(ch.data(), ch.size(), &dc_prod, &error)) {
      EXPECT_TRUE(false);
      continue;
    }
    std::vector<unsigned char> a1, bt;
    ScalarBuf(&a1, c.dtype == kDataDouble ? kDataDouble : kDataFloat, 1.0);
    ScalarBuf(&bt, c.dtype == kDataDouble ? kDataDouble : kDataFloat, 0.0);
    const int rc_off = official.addtensor(fx.handle, a1.data(), fx.tens[0],
                                          da.ptr, bt.data(), fx.tens[1], dc_off.ptr);
    SyncDefault();
    product.reset();
    const int rc_prod = product.addtensor(fx.handle, a1.data(), fx.tens[0],
                                          da.ptr, bt.data(), fx.tens[1], dc_prod.ptr);
    SyncDefault();
    EXPECT_EQ(rc_prod, rc_off);
    if (rc_off != kOcSuccess || rc_prod != kOcSuccess) continue;
    std::vector<unsigned char> ob(ctotal * es), opb(ctotal * es);
    DownloadDevice(dc_off, ob.data(), &error);
    DownloadDevice(dc_prod, opb.data(), &error);
    const std::vector<double> c_off = ReadHost(ob, c.dtype);
    const std::vector<double> c_prod = ReadHost(opb, c.dtype);
    std::vector<float> a(ctotal), b(ctotal);
    for (size_t i = 0; i < ctotal; ++i) {
      a[i] = static_cast<float>(c_prod[i]);
      b[i] = static_cast<float>(c_off[i]);
    }
    std::string message;
    EXPECT_EQ(CompareTolerance(a, b, tol, &message), 0);
    // CPU 参考：C[i] = A[broadcast]（NCHW：c 通道 bias = av[ch]）。
    const int C = cdims[1];
    std::vector<float> ra(ctotal), rr(ctotal);
    for (size_t i = 0; i < ctotal; ++i) {
      const int ch = static_cast<int>((i / (cdims[2] * cdims[3])) % C);
      ra[i] = static_cast<float>(c_prod[i]);
      rr[i] = static_cast<float>(av[ch]);
    }
    EXPECT_EQ(CompareTolerance(ra, rr, CpuRefTol(c.dtype, tol), &message), 0);
    EXPECT_EQ(product.addtensor_h.local(), 1ULL);
    EXPECT_EQ(product.addtensor_h.forward(), 0ULL);
  }

  // ── scaletensor：y = α·y（任意 α；in-place 各自缓冲）。──
  struct ScaleCase { const char* name; int dtype; double alpha; uint64_t seed; };
  const std::vector<ScaleCase> scales = {
      {"f32_a0.5", kDataFloat, 0.5, 111}, {"f32_a2", kDataFloat, 2.0, 112},
      {"f32_a-1", kDataFloat, -1.0, 113}, {"f32_a0", kDataFloat, 0.0, 114},
      {"f64_a3", kDataDouble, 3.0, 115},  {"f16_a0.5", kDataHalf, 0.5, 116},
  };
  const std::vector<int> ydims = {2, 3, 4, 4};
  const size_t ytotal = Prod(ydims);
  for (const ScaleCase& c : scales) {
    const size_t es = c.dtype == kDataDouble ? 8 : (c.dtype == kDataFloat ? 4 : 2);
    Fixtures fx;
    fx.off = &official;
    if (!fx.Make(1, {ydims}, c.dtype)) { EXPECT_TRUE(false); continue; }
    std::vector<double> yv = DeterministicValues(ytotal, c.seed, -2.0, 2.0);
    std::vector<unsigned char> yh;
    FillHost(&yh, c.dtype, yv);
    DeviceBuf dy_off, dy_prod;
    std::string error;
    if (!UploadDevice(yh.data(), yh.size(), &dy_off, &error) ||
        !UploadDevice(yh.data(), yh.size(), &dy_prod, &error)) {
      EXPECT_TRUE(false);
      continue;
    }
    std::vector<unsigned char> a1;
    ScalarBuf(&a1, c.dtype == kDataDouble ? kDataDouble : kDataFloat, c.alpha);
    const int rc_off = official.scaletensor(fx.handle, fx.tens[0], dy_off.ptr, a1.data());
    SyncDefault();
    product.reset();
    const int rc_prod = product.scaletensor(fx.handle, fx.tens[0], dy_prod.ptr, a1.data());
    SyncDefault();
    EXPECT_EQ(rc_prod, rc_off);
    if (rc_off != kOcSuccess || rc_prod != kOcSuccess) continue;
    std::vector<unsigned char> ob(ytotal * es), opb(ytotal * es);
    DownloadDevice(dy_off, ob.data(), &error);
    DownloadDevice(dy_prod, opb.data(), &error);
    const std::vector<double> y_off = ReadHost(ob, c.dtype);
    const std::vector<double> y_prod = ReadHost(opb, c.dtype);
    std::vector<float> a(ytotal), b(ytotal);
    for (size_t i = 0; i < ytotal; ++i) {
      a[i] = static_cast<float>(y_prod[i]);
      b[i] = static_cast<float>(y_off[i]);
    }
    std::string message;
    EXPECT_EQ(CompareTolerance(a, b, tol, &message), 0);
    // CPU 参考：y = α·y（α=0 → 0）。
    std::vector<float> ra(ytotal), rr(ytotal);
    for (size_t i = 0; i < ytotal; ++i) {
      ra[i] = static_cast<float>(y_prod[i]);
      rr[i] = static_cast<float>(c.alpha == 0.0 ? 0.0 : yv[i] * c.alpha);
    }
    EXPECT_EQ(CompareTolerance(ra, rr, CpuRefTol(c.dtype, tol), &message), 0);
    EXPECT_EQ(product.scaletensor_h.local(), 1ULL);
    EXPECT_EQ(product.scaletensor_h.forward(), 0ULL);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 8. 路由：退化/非法 → 转发 + reason Δ（官方会段错误的路径不进 —— §9.2.1 #3）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnB1SmallopsRouting, DegeneratePathsForward) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) SKIP_TEST(kNotReadySkipReason);
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  product.reset();
  const float a1 = 1.0f, b0 = 0.0f;

  // ① NULL handle（softmax）：官方回 2000（不崩溃）→ 我们转发 + reject(null_handle)。
  {
    Fixtures fx;
    fx.off = &official;
    if (fx.Make(1, {{1, 2, 3, 4}}, kDataFloat)) {
      const int rc = product.softmax_fwd(nullptr, 1, 0, &a1, fx.tens[0],
                                         nullptr, &b0, fx.tens[0], nullptr);
      // 官方 NULL handle → 2000；产物转发 → 同。
      EXPECT_EQ(rc, kOcBadParam);
      EXPECT_EQ(product.softmax_forward.forward(), 1ULL);
      EXPECT_EQ(product.softmax_forward.local(), 0ULL);
      // reject(null_handle=0) ≥ 1。
      EXPECT_TRUE(product.softmax_forward.reject(0) >= 1ULL);
    }
  }

  // ② softmax 坏枚举（algo=3）：官方 2000 → 转发 + reject(enum_value)。
  {
    Fixtures fx;
    fx.off = &official;
    if (fx.Make(2, {{1, 2, 3, 4}, {1, 2, 3, 4}}, kDataFloat)) {
      const size_t total = 24;
      std::vector<unsigned char> xh(total * 4, 0), yh(total * 4, 0);
      DeviceBuf dx, dy;
      std::string error;
      UploadDevice(xh.data(), xh.size(), &dx, &error);
      UploadDevice(yh.data(), yh.size(), &dy, &error);
      const unsigned long long fwd_before = product.softmax_forward.forward();
      const int rc = product.softmax_fwd(fx.handle, 3 /*bad algo*/, 0, &a1,
                                         fx.tens[0], dx.ptr, &b0, fx.tens[1],
                                         dy.ptr);
      EXPECT_EQ(rc, kOcBadParam);
      EXPECT_EQ(product.softmax_forward.forward(), fwd_before + 1ULL);
      EXPECT_TRUE(product.softmax_forward.reject(8 /*enum_value*/) >= 1ULL);
    }
  }

  // ③ activation IDENTITY（mode=5）：官方 fwd 拒绝 2000 → 转发 + reject(enum_value)。
  {
    Fixtures fx;
    fx.off = &official;
    if (fx.Make(2, {{1, 2, 3, 4}, {1, 2, 3, 4}}, kDataFloat)) {
      OcActDesc act = nullptr;
      official.create_act(&act);
      official.set_act(act, 5 /*IDENTITY*/, 0, 1.0);  // Set 可建 mode=5。
      const size_t total = 24;
      std::vector<unsigned char> xh(total * 4, 0), yh(total * 4, 0);
      DeviceBuf dx, dy;
      std::string error;
      UploadDevice(xh.data(), xh.size(), &dx, &error);
      UploadDevice(yh.data(), yh.size(), &dy, &error);
      const int rc = product.act_fwd(fx.handle, act, &a1, fx.tens[0], dx.ptr,
                                     &b0, fx.tens[1], dy.ptr);
      official.destroy_act(act);
      EXPECT_EQ(rc, kOcBadParam);  // 官方拒 IDENTITY → 2000。
      EXPECT_EQ(product.activation_forward.forward(), 1ULL);
      EXPECT_TRUE(product.activation_forward.reject(8 /*enum_value*/) >= 1ULL);
    }
  }

  // ④ addtensor 坏广播（A=[2,3,1,1] vs C=[3,3,4,4]）：官方 2000 → 转发 + reject(broadcast)。
  {
    Fixtures fx;
    fx.off = &official;
    if (fx.Make(2, {{2, 3, 1, 1}, {3, 3, 4, 4}}, kDataFloat)) {
      const size_t at = 6, ct = 3 * 3 * 4 * 4;
      std::vector<unsigned char> ah(at * 4, 0), ch(ct * 4, 0);
      DeviceBuf da, dc;
      std::string error;
      UploadDevice(ah.data(), ah.size(), &da, &error);
      UploadDevice(ch.data(), ch.size(), &dc, &error);
      const int rc = product.addtensor(fx.handle, &a1, fx.tens[0], da.ptr,
                                       &b0, fx.tens[1], dc.ptr);
      EXPECT_EQ(rc, kOcBadParam);
      EXPECT_EQ(product.addtensor_h.forward(), 1ULL);
      EXPECT_TRUE(product.addtensor_h.reject(10 /*broadcast*/) >= 1ULL);
    }
  }

  // ⑤ scaletensor INT8（dtype 不准入）：官方 rc=0 但产物转发（local==0, forward==1）。
  {
    // INT8 张量 desc（官方 fixture 可建）。
    OcTensorDesc yd = nullptr;
    if (official.create_tensor(&yd) == kOcSuccess && yd) {
      const int dims[4] = {1, 1, 2, 2};
      const int strides[4] = {4, 4, 2, 1};
      // INT8 = 3；set_tensor 用 int 承载 dtype。
      if (official.set_tensor(yd, 3, 4, dims, strides) == kOcSuccess) {
        OcHandle handle = nullptr;
        official.create_handle(&handle);
        const size_t total = 4;
        std::vector<unsigned char> yh(total, 0);
        DeviceBuf dy;
        std::string error;
        UploadDevice(yh.data(), yh.size(), &dy, &error);
        const signed char alpha8 = 1;
        const unsigned long long fwd_before = product.scaletensor_h.forward();
        const int rc = product.scaletensor(handle, yd, dy.ptr, &alpha8);
        // 官方 INT8 scale rc=0；产物转发 → 同 rc=0，但走转发路径。
        EXPECT_EQ(rc, kOcSuccess);
        EXPECT_EQ(product.scaletensor_h.forward(), fwd_before + 1ULL);
        EXPECT_EQ(product.scaletensor_h.local(), 0ULL);
        EXPECT_TRUE(product.scaletensor_h.reject(3 /*data_type*/) >= 1ULL);
        official.destroy_handle(handle);
      }
      official.destroy_tensor(yd);
    }
  }
}



