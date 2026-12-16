// OpenCuda · 单元测试 · cuDNN 批 C1 conv legacy 族（SA-0141 · T-cudnn-v1-c1-convlegacy）
//
// 被测符号（5 个，src/libcudart/cudnn/cudnn_c1_*.cc 的强定义）：
//   cudnnConvolutionForward · cudnnConvolutionBiasActivationForward ·
//   cudnnConvolutionBackwardBias · cudnnConvolutionBackwardData ·
//   cudnnConvolutionBackwardFilter
//
// ── 三层验证（与 test_cudnn_b2_transform.cc 同构）──────────────────────────────
//   1. **产物绑定**（CudnnC1ConvLegacyBinding）：5 符号 + 钩子在产物 .dynsym
//      里必须 STB_GLOBAL 强定义（不是弱桩）—— W→T 的直接验证。**文件级 ELF
//      解析**，不需 dlopen / GPU / 改名副本 → 场景 A/B 都跑。
//   2. **数值差分**（逐符号族）：产物 vs 官方（models.cudnn_conv 容差档）+
//      产物 vs 主机参考（独立交叉 —— 双独立互证，各自独立正确）。需 GPU +
//      改名副本。
//   3. **路由**（准入→本地钩子 Δ；退化/NULL/非准入 algo→转发 + reason Δ）。
//      需改名副本。
//
// ── 场景 A/B 双验（红线 C）──────────────────────────────────────────────────────
//   场景 A（无 OPENCUDA_REAL_LIB_DIR、/opt/opencuda/cuda-real 不存在）：
//     绑定测试照跑；数值/路由测试**优雅 SKIP**（缺改名副本）。
//   场景 B：全套跑。
//
// ── 硬规矩对照（§9.2.1）────────────────────────────────────────────────────────
//   * 第 2 条：描述符/句柄/设备缓冲用完即销毁（RAII + 显式清理）；
//   * 第 3 条：SA-0141 探针实证 5 符号的 NULL 参数官方**全 2000 无段错误**
//     （唯一怪癖 bfilter NULL wDesc → rc=0）—— NULL 路径**可以进**共享套件，
//     但只断言 rc 与转发计数（不断言输出）；
//   * 第 4 条：不伪造句柄 —— 出参哨兵只用作「未写入」标记，绝不解引用；
//   * 第 5 条：失败路径出参「原样透传」—— 断言输出保持哨兵（转发路径官方
//     自己写，我们不碰）。
//
// ── 为什么声明要「转录」而不是 include <cudnn.h> ─────────────────────────────
//
// 单测目标 opencuda_unit_tests 的 include 路径**没有** cuDNN 头目录 → 本文件按
// 官方公开头文件抄录声明（AGENTS.md §7.2「引用官方头文件只复制声明」）。
// 出处：pip nvidia-cudnn-cu13 的官方头（cuDNN 9.x）。数值改动 = 改变测试语义。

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
#include "kernels/cuda_driver_test_support.h"
#include "test_framework.h"
#include "test_tolerance_path.h"
#include "cudnn/conv_tolerance.h"

// conv_tolerance.h 的容差读取（models.cudnn_conv 档；SA-0127 hermetic 解析）。
using opencuda::cudnn_test::LoadConvTolerance;

namespace {

using opencuda::cublas_test::QueryDynamicSymbol;
using opencuda::cublas_test::RenamedCopyPath;
using opencuda::cublas_test::SymbolBinding;

// ════════════════════════════════════════════════════════════════════════════
// 官方类型/数值转录（出处：cuDNN 官方公开头文件，只抄声明与数值）
// ════════════════════════════════════════════════════════════════════════════
constexpr int kOcSuccess = 0;
constexpr int kOcBadParam = 2000;
constexpr int kOcNotSupported = 3000;
constexpr int kOcNotSupportedShape = 3002;

struct OcTensorStruct;
struct OcContext;
struct OcFilterStruct;
struct OcConvStruct;
struct OcActStruct;
using OcTensorDesc = OcTensorStruct*;
using OcHandle = OcContext*;
using OcFilterDesc = OcFilterStruct*;
using OcConvDesc = OcConvStruct*;
using OcActDesc = OcActStruct*;

// cudnnDataType_t（本文件用到的）。
constexpr int kDataFloat = 0;
constexpr int kDataDouble = 1;
constexpr int kDataHalf = 2;
constexpr int kDataBf16 = 9;

// cudnnTensorFormat_t。
constexpr int kFormatNchw = 0;

// cudnnConvolutionMode_t（⚠️ 与直觉相反：CONVOLUTION=0，CROSS_CORRELATION=1
// —— 官方公开头钉死，SA-0140/0141 探针复核）。
constexpr int kConvolution = 0;
constexpr int kCrossCorrelation = 1;

// cudnnConvolutionFwdAlgo_t（官方头钉死）。
constexpr int kFwdAlgoImplicitGemms = 0;      // IMPLICIT_GEMM
constexpr int kFwdAlgoImplicitPrecomp = 1;    // IMPLICIT_PRECOMP_GEMM
constexpr int kFwdAlgoWinogradNonfused = 7;   // WINOGRAD_NONFUSED
constexpr int kFwdAlgoCount = 8;

// cudnnConvolutionBwdDataAlgo_t / BwdFilterAlgo_t（官方头钉死）。
constexpr int kBwdDataAlgo0 = 0;
constexpr int kBwdDataAlgo1 = 1;
constexpr int kBwdDataAlgo2 = 2;
constexpr int kBwdFilterAlgo0 = 0;
constexpr int kBwdFilterAlgo1 = 1;
constexpr int kBwdFilterAlgo2 = 2;
constexpr int kBwdFilterAlgo3 = 3;

// cudnnActivationMode_t（本文件用到的）。
constexpr int kActRelu = 1;
constexpr int kActIdentity = 5;
constexpr int kActSigmoid = 0;

constexpr char kCudnnSoname[] = "libcudnn.so.9";

const char* kNotReadySkipReason =
    "产物或官方改名副本未就绪（补救：① 先跑 tools/forward/prepare_real_libs.py "
    "准备改名副本；② 或 export OPENCUDA_REAL_LIB_DIR=<含改名副本的目录>）";

// ════════════════════════════════════════════════════════════════════════════
// 函数指针类型（参数/返回按官方声明转录；枚举用 int 承载 —— ABI 逐位一致）
// ════════════════════════════════════════════════════════════════════════════
using ConvForwardFn = int (*)(OcHandle, const void*, OcTensorDesc, const void*,
                              OcFilterDesc, const void*, OcConvDesc, int,
                              void*, size_t, const void*, OcTensorDesc, void*);
using BiasActForwardFn =
    int (*)(OcHandle, const void*, OcTensorDesc, const void*, OcFilterDesc,
            const void*, OcConvDesc, int, void*, size_t, const void*,
            OcTensorDesc, const void*, OcTensorDesc, const void*, OcActDesc,
            OcTensorDesc, void*);
using BackwardBiasFn = int (*)(OcHandle, const void*, OcTensorDesc, const void*,
                               const void*, OcTensorDesc, void*);
using BackwardDataFn =
    int (*)(OcHandle, const void*, OcFilterDesc, const void*, OcTensorDesc,
            const void*, OcConvDesc, int, void*, size_t, const void*,
            OcTensorDesc, void*);
using BackwardFilterFn =
    int (*)(OcHandle, const void*, OcTensorDesc, const void*, OcTensorDesc,
            const void*, OcConvDesc, int, void*, size_t, const void*,
            OcFilterDesc, void*);

// fixture。
using CreateHandleFn = int (*)(OcHandle*);
using DestroyHandleFn = int (*)(OcHandle);
using CreateTensorFn = int (*)(OcTensorDesc*);
using DestroyTensorFn = int (*)(OcTensorDesc);
using SetTensorFn = int (*)(OcTensorDesc, int, int, const int*, const int*);
using CreateFilterFn = int (*)(OcFilterDesc*);
using DestroyFilterFn = int (*)(OcFilterDesc);
using SetFilterFn = int (*)(OcFilterDesc, int, int, int, const int*);
using CreateConvFn = int (*)(OcConvDesc*);
using DestroyConvFn = int (*)(OcConvDesc);
using SetConvFn = int (*)(OcConvDesc, int, const int*, const int*, const int*,
                          int, int);
using SetGroupCountFn = int (*)(OcConvDesc, int);
using CreateActFn = int (*)(OcActDesc*);
using DestroyActFn = int (*)(OcActDesc);
using SetActFn = int (*)(OcActDesc, int, int, double);

// 钩子。
using CountFn = unsigned long long (*)(void);
using RejectCountFn = unsigned long long (*)(int);
using ResetFn = void (*)(void);
using SummaryFn = const char* (*)(int);

// 准入拒绝原因（与 cudnn_c1_admit_stats.h 的枚举逐字对应 —— 只读转录）。
constexpr int kRjNullHandle = 0;
constexpr int kRjNullPointer = 1;
constexpr int kRjDescGetter = 2;
constexpr int kRjAlgo = 3;
constexpr int kRjConvMode = 4;
constexpr int kRjGroupCount = 5;
constexpr int kRjMathType = 6;
constexpr int kRjComputeType = 7;
constexpr int kRjDataType = 8;
constexpr int kRjFilterFormat = 9;
constexpr int kRjRank = 10;
constexpr int kRjNonContiguous = 11;
constexpr int kRjShape = 12;
constexpr int kRjDilation = 13;
constexpr int kRjBeta = 14;
constexpr int kRjAlphaBeta = 15;
constexpr int kRjActMode = 16;

// 符号 id（与实现侧枚举一致）。
constexpr int kSymConvForward = 0;
constexpr int kSymBiasActivationForward = 1;
constexpr int kSymBackwardBias = 2;
constexpr int kSymBackwardData = 3;
constexpr int kSymBackwardFilter = 4;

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

// 每符号的钩子四件套。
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
  ConvForwardFn conv_forward = nullptr;
  BiasActForwardFn bias_act_forward = nullptr;
  BackwardBiasFn backward_bias = nullptr;
  BackwardDataFn backward_data = nullptr;
  BackwardFilterFn backward_filter = nullptr;
  SymHooks conv_forward_h, bias_act_h, backward_bias_h, backward_data_h,
      backward_filter_h;
  ResetFn reset = nullptr;
  SummaryFn summary = nullptr;
  std::string path;

  bool Ready() const {
    return !path.empty() && conv_forward && bias_act_forward && backward_bias &&
           backward_data && backward_filter && reset &&
           conv_forward_h.Ready() && bias_act_h.Ready() &&
           backward_bias_h.Ready() && backward_data_h.Ready() &&
           backward_filter_h.Ready();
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
  api.conv_forward =
      reinterpret_cast<ConvForwardFn>(dlsym(handle, "cudnnConvolutionForward"));
  api.bias_act_forward = reinterpret_cast<BiasActForwardFn>(
      dlsym(handle, "cudnnConvolutionBiasActivationForward"));
  api.backward_bias = reinterpret_cast<BackwardBiasFn>(
      dlsym(handle, "cudnnConvolutionBackwardBias"));
  api.backward_data = reinterpret_cast<BackwardDataFn>(
      dlsym(handle, "cudnnConvolutionBackwardData"));
  api.backward_filter = reinterpret_cast<BackwardFilterFn>(
      dlsym(handle, "cudnnConvolutionBackwardFilter"));
  api.reset = reinterpret_cast<ResetFn>(
      dlsym(handle, "opencuda_cudnn_c1_admit_reset_stats"));
  api.summary = reinterpret_cast<SummaryFn>(
      dlsym(handle, "opencuda_cudnn_c1_admit_reject_summary"));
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
  hooks(&api.conv_forward_h, "opencuda_cudnn_c1_conv_forward");
  hooks(&api.bias_act_h, "opencuda_cudnn_c1_bias_activation_forward");
  hooks(&api.backward_bias_h, "opencuda_cudnn_c1_backward_bias");
  hooks(&api.backward_data_h, "opencuda_cudnn_c1_backward_data");
  hooks(&api.backward_filter_h, "opencuda_cudnn_c1_backward_filter");
  return api;
}

struct OfficialApi {
  ConvForwardFn conv_forward = nullptr;
  BiasActForwardFn bias_act_forward = nullptr;
  BackwardBiasFn backward_bias = nullptr;
  BackwardDataFn backward_data = nullptr;
  BackwardFilterFn backward_filter = nullptr;
  CreateHandleFn create_handle = nullptr;
  DestroyHandleFn destroy_handle = nullptr;
  CreateTensorFn create_tensor = nullptr;
  DestroyTensorFn destroy_tensor = nullptr;
  SetTensorFn set_tensor = nullptr;
  CreateFilterFn create_filter = nullptr;
  DestroyFilterFn destroy_filter = nullptr;
  SetFilterFn set_filter = nullptr;
  CreateConvFn create_conv = nullptr;
  DestroyConvFn destroy_conv = nullptr;
  SetConvFn set_conv = nullptr;
  SetGroupCountFn set_group_count = nullptr;
  CreateActFn create_act = nullptr;
  DestroyActFn destroy_act = nullptr;
  SetActFn set_act = nullptr;

  bool Ready() const {
    return conv_forward && bias_act_forward && backward_bias && backward_data &&
           backward_filter && create_handle && destroy_handle && create_tensor &&
           destroy_tensor && set_tensor && create_filter && destroy_filter &&
           set_filter && create_conv && destroy_conv && set_conv &&
           set_group_count && create_act && destroy_act && set_act;
  }
};

OfficialApi LoadOfficial() {
  OfficialApi api;
  api.conv_forward = OfficialSym<ConvForwardFn>("cudnnConvolutionForward");
  api.bias_act_forward =
      OfficialSym<BiasActForwardFn>("cudnnConvolutionBiasActivationForward");
  api.backward_bias =
      OfficialSym<BackwardBiasFn>("cudnnConvolutionBackwardBias");
  api.backward_data =
      OfficialSym<BackwardDataFn>("cudnnConvolutionBackwardData");
  api.backward_filter =
      OfficialSym<BackwardFilterFn>("cudnnConvolutionBackwardFilter");
  api.create_handle = OfficialSym<CreateHandleFn>("cudnnCreate");
  api.destroy_handle = OfficialSym<DestroyHandleFn>("cudnnDestroy");
  api.create_tensor =
      OfficialSym<CreateTensorFn>("cudnnCreateTensorDescriptor");
  api.destroy_tensor =
      OfficialSym<DestroyTensorFn>("cudnnDestroyTensorDescriptor");
  api.set_tensor = OfficialSym<SetTensorFn>("cudnnSetTensorNdDescriptor");
  api.create_filter =
      OfficialSym<CreateFilterFn>("cudnnCreateFilterDescriptor");
  api.destroy_filter =
      OfficialSym<DestroyFilterFn>("cudnnDestroyFilterDescriptor");
  api.set_filter = OfficialSym<SetFilterFn>("cudnnSetFilterNdDescriptor");
  api.create_conv = OfficialSym<CreateConvFn>("cudnnCreateConvolutionDescriptor");
  api.destroy_conv =
      OfficialSym<DestroyConvFn>("cudnnDestroyConvolutionDescriptor");
  api.set_conv = OfficialSym<SetConvFn>("cudnnSetConvolutionNdDescriptor");
  api.set_group_count =
      OfficialSym<SetGroupCountFn>("cudnnSetConvolutionGroupCount");
  api.create_act = OfficialSym<CreateActFn>("cudnnCreateActivationDescriptor");
  api.destroy_act = OfficialSym<DestroyActFn>("cudnnDestroyActivationDescriptor");
  api.set_act = OfficialSym<SetActFn>("cudnnSetActivationDescriptor");
  return api;
}

// ════════════════════════════════════════════════════════════════════════════
// GPU 夹具 + 容差 + 比较 + 确定性输入（与 test_cudnn_b2_transform.cc 同款）
// ════════════════════════════════════════════════════════════════════════════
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

void SyncDefault() {
  opencuda::kernel_test::GetDriver().stream_synchronize(nullptr);
}

size_t DtypeSize(int dtype) {
  switch (dtype) {
    case kDataFloat: return 4;
    case kDataDouble: return 8;
    case kDataHalf: return 2;
    case kDataBf16: return 2;
    default: return 0;
  }
}

// host 缓冲：double 值按 dtype 写入。
void FillHost(std::vector<unsigned char>* buf, int dtype,
              const std::vector<double>& values) {
  const size_t es = DtypeSize(dtype);
  buf->assign(values.size() * es, 0);
  for (size_t i = 0; i < values.size(); ++i) {
    const double v = values[i];
    unsigned char* p = buf->data() + i * es;
    switch (dtype) {
      case kDataFloat: { float f = (float)v; std::memcpy(p, &f, 4); break; }
      case kDataDouble: std::memcpy(p, &v, 8); break;
      case kDataHalf: { __half h = __float2half((float)v); std::memcpy(p, &h, 2); break; }
      case kDataBf16: { __nv_bfloat16 b = __float2bfloat16((float)v); std::memcpy(p, &b, 2); break; }
      default: break;
    }
  }
}

// 按 dtype 读回 double。
std::vector<double> ReadHost(const std::vector<unsigned char>& buf,
                             int dtype) {
  const size_t es = DtypeSize(dtype);
  if (es == 0) return {};
  const size_t n = buf.size() / es;
  std::vector<double> out(n, 0.0);
  for (size_t i = 0; i < n; ++i) {
    const unsigned char* p = buf.data() + i * es;
    switch (dtype) {
      case kDataFloat: { float f; std::memcpy(&f, p, 4); out[i] = f; break; }
      case kDataDouble: std::memcpy(&out[i], p, 8); break;
      case kDataHalf: { __half h; std::memcpy(&h, p, 2); out[i] = __half2float(h); break; }
      case kDataBf16: { __nv_bfloat16 b; std::memcpy(&b, p, 2); out[i] = __bfloat162float(b); break; }
      default: break;
    }
  }
  return out;
}

struct CmpResult {
  size_t n = 0;
  size_t mismatch = 0;
  double max_abs = 0.0;
  double max_rel = 0.0;
};

CmpResult CompareTol(const std::vector<double>& actual,
                     const std::vector<double>& expected,
                     const opencuda::kernel_test::Tolerance& tol) {
  CmpResult r;
  r.n = std::min(actual.size(), expected.size());
  for (size_t i = 0; i < r.n; ++i) {
    const double a = actual[i], e = expected[i];
    if (std::isnan(a) != std::isnan(e)) {
      ++r.mismatch;
      continue;
    }
    if (std::isnan(a)) continue;
    const double ad = std::fabs(a - e);
    const double limit = tol.atol + tol.rtol * std::fabs(e);
    if (ad > limit) ++r.mismatch;
    if (ad > r.max_abs) r.max_abs = ad;
    const double rel = ad / std::fmax(std::fabs(e), 1e-30);
    if (rel > r.max_rel) r.max_rel = rel;
  }
  if (actual.size() != expected.size()) r.mismatch += actual.size() - expected.size();
  return r;
}

// 确定性输入（固定图案；多槽不同值 —— 纪律⑧）。
std::vector<double> PatternValues(size_t n, double scale = 1.0) {
  static const double kPat[] = {0.0,   1.0,  -1.0,  0.5,  -0.25,
                                2.0,   -3.0, 4.5,   0.125, -0.75,
                                8.0,   0.0625, 3.25, -2.5, 0.375};
  std::vector<double> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = kPat[i % 15] * scale;
  return v;
}

std::vector<int> ContiguousStrides(const std::vector<int>& dims) {
  std::vector<int> strides(dims.size());
  long acc = 1;
  for (int i = (int)dims.size() - 1; i >= 0; --i) {
    strides[i] = (int)acc;
    acc *= dims[i];
  }
  return strides;
}

// ════════════════════════════════════════════════════════════════════════════
// fixture（官方侧；RAII）
// ════════════════════════════════════════════════════════════════════════════
struct Fixtures {
  const OfficialApi* off = nullptr;
  OcHandle handle = nullptr;
  std::vector<OcTensorDesc> tens;
  std::vector<OcFilterDesc> filters;
  std::vector<OcConvDesc> convs;
  std::vector<OcActDesc> acts;
  ~Fixtures() {
    if (off == nullptr) return;
    for (OcTensorDesc t : tens) off->destroy_tensor(t);
    for (OcFilterDesc f : filters) off->destroy_filter(f);
    for (OcConvDesc c : convs) off->destroy_conv(c);
    for (OcActDesc a : acts) off->destroy_act(a);
    if (handle != nullptr) off->destroy_handle(handle);
  }
  bool MakeHandle() {
    if (handle != nullptr) return true;
    return off->create_handle(&handle) == kOcSuccess && handle != nullptr;
  }
  OcTensorDesc MakeTensor(int dtype, const std::vector<int>& dims,
                          const std::vector<int>* strides = nullptr) {
    OcTensorDesc t = nullptr;
    if (off->create_tensor(&t) != kOcSuccess || t == nullptr) return nullptr;
    tens.push_back(t);
    const std::vector<int> st =
        strides ? *strides : ContiguousStrides(dims);
    if (off->set_tensor(t, dtype, (int)dims.size(), dims.data(),
                        st.data()) != kOcSuccess) {
      return nullptr;
    }
    return t;
  }
  OcFilterDesc MakeFilter(int dtype, const std::vector<int>& dims,
                          int format = kFormatNchw) {
    OcFilterDesc f = nullptr;
    if (off->create_filter(&f) != kOcSuccess || f == nullptr) return nullptr;
    filters.push_back(f);
    if (off->set_filter(f, dtype, format, (int)dims.size(),
                        dims.data()) != kOcSuccess) {
      return nullptr;
    }
    return f;
  }
  OcConvDesc MakeConv(const std::vector<int>& pad,
                      const std::vector<int>& stride,
                      const std::vector<int>& dil,
                      int mode = kCrossCorrelation, int compute = kDataFloat) {
    OcConvDesc c = nullptr;
    if (off->create_conv(&c) != kOcSuccess || c == nullptr) return nullptr;
    convs.push_back(c);
    if (off->set_conv(c, (int)dil.size(), pad.data(), stride.data(),
                      dil.data(), mode, compute) != kOcSuccess) {
      return nullptr;
    }
    return c;
  }
  OcActDesc MakeAct(int mode, int nanopt = 0, double coef = 0.0) {
    OcActDesc a = nullptr;
    if (off->create_act(&a) != kOcSuccess || a == nullptr) return nullptr;
    acts.push_back(a);
    if (off->set_act(a, mode, nanopt, coef) != kOcSuccess) {
      return nullptr;
    }
    return a;
  }
};

// ════════════════════════════════════════════════════════════════════════════
// CPU 参考（独立交叉验证 —— 双独立互证的「另一条路径」；double 域）
// ════════════════════════════════════════════════════════════════════════════
struct Geom {
  int n, c, h, w;  // x
  int k, r, s;     // w (KCRS)
  int ph, pw, sh, sw, dh, dw;
};

inline int OutSize(int input, int filter, int stride, int pad, int dilation) {
  return (input + 2 * pad - dilation * (filter - 1) - 1) / stride + 1;
}

// 前向参考（cross-correlation）：y = α·conv + β·y_old。
std::vector<double> RefFwd(const std::vector<double>& x,
                           const std::vector<double>& wt,
                           const std::vector<double>& y_old, const Geom& g,
                           double alpha, double beta) {
  const int p = OutSize(g.h, g.r, g.sh, g.ph, g.dh);
  const int q = OutSize(g.w, g.s, g.sw, g.pw, g.dw);
  std::vector<double> y((size_t)g.n * g.k * p * q, 0.0);
  for (int nn = 0; nn < g.n; ++nn)
    for (int kk = 0; kk < g.k; ++kk)
      for (int pp = 0; pp < p; ++pp)
        for (int qq = 0; qq < q; ++qq) {
          double acc = 0.0;
          for (int cc = 0; cc < g.c; ++cc)
            for (int rr = 0; rr < g.r; ++rr)
              for (int ss = 0; ss < g.s; ++ss) {
                const int ih = pp * g.sh + rr * g.dh - g.ph;
                const int iw = qq * g.sw + ss * g.dw - g.pw;
                if (ih < 0 || ih >= g.h || iw < 0 || iw >= g.w) continue;
                acc += x[(((size_t)nn * g.c + cc) * g.h + ih) * g.w + iw] *
                       wt[(((size_t)kk * g.c + cc) * g.r + rr) * g.s + ss];
              }
          const size_t idx = (((size_t)nn * g.k + kk) * p + pp) * q + qq;
          y[idx] = alpha * acc +
                   (beta != 0.0 && y_old.size() ? beta * y_old[idx] : 0.0);
        }
  return y;
}

// dgrad 参考：dx[n,c,h,w] = α·Σ_{k,r,s} dy[n,k,p,q]·w[k,c,r,s]（整除且 ∈ 界）。
std::vector<double> RefDgrad(const std::vector<double>& dy,
                             const std::vector<double>& wt,
                             const std::vector<double>& dx_old, const Geom& g,
                             double alpha, double beta) {
  const int p = OutSize(g.h, g.r, g.sh, g.ph, g.dh);
  const int q = OutSize(g.w, g.s, g.sw, g.pw, g.dw);
  std::vector<double> dx((size_t)g.n * g.c * g.h * g.w, 0.0);
  for (int nn = 0; nn < g.n; ++nn)
    for (int cc = 0; cc < g.c; ++cc)
      for (int hh = 0; hh < g.h; ++hh)
        for (int ww = 0; ww < g.w; ++ww) {
          double acc = 0.0;
          for (int kk = 0; kk < g.k; ++kk)
            for (int rr = 0; rr < g.r; ++rr) {
              const int th = hh + g.ph - rr * g.dh;
              if (th < 0 || th % g.sh != 0) continue;
              const int pp = th / g.sh;
              if (pp < 0 || pp >= p) continue;
              for (int ss = 0; ss < g.s; ++ss) {
                const int tw = ww + g.pw - ss * g.dw;
                if (tw < 0 || tw % g.sw != 0) continue;
                const int qq = tw / g.sw;
                if (qq < 0 || qq >= q) continue;
                acc += dy[(((size_t)nn * g.k + kk) * p + pp) * q + qq] *
                       wt[(((size_t)kk * g.c + cc) * g.r + rr) * g.s + ss];
              }
            }
          const size_t idx = (((size_t)nn * g.c + cc) * g.h + hh) * g.w + ww;
          dx[idx] = alpha * acc +
                    (beta != 0.0 && dx_old.size() ? beta * dx_old[idx] : 0.0);
        }
  return dx;
}

// wgrad 参考：dw[k,c,r,s] = α·Σ_{n,p,q} x[...]·dy[n,k,p,q]。
std::vector<double> RefWgrad(const std::vector<double>& x,
                             const std::vector<double>& dy,
                             const std::vector<double>& dw_old, const Geom& g,
                             double alpha, double beta) {
  const int p = OutSize(g.h, g.r, g.sh, g.ph, g.dh);
  const int q = OutSize(g.w, g.s, g.sw, g.pw, g.dw);
  std::vector<double> dw((size_t)g.k * g.c * g.r * g.s, 0.0);
  for (int kk = 0; kk < g.k; ++kk)
    for (int cc = 0; cc < g.c; ++cc)
      for (int rr = 0; rr < g.r; ++rr)
        for (int ss = 0; ss < g.s; ++ss) {
          double acc = 0.0;
          for (int nn = 0; nn < g.n; ++nn)
            for (int pp = 0; pp < p; ++pp)
              for (int qq = 0; qq < q; ++qq) {
                const int ih = pp * g.sh + rr * g.dh - g.ph;
                const int iw = qq * g.sw + ss * g.dw - g.pw;
                if (ih < 0 || ih >= g.h || iw < 0 || iw >= g.w) continue;
                acc += x[(((size_t)nn * g.c + cc) * g.h + ih) * g.w + iw] *
                       dy[(((size_t)nn * g.k + kk) * p + pp) * q + qq];
              }
          const size_t idx = (((size_t)kk * g.c + cc) * g.r + rr) * g.s + ss;
          dw[idx] = alpha * acc +
                    (beta != 0.0 && dw_old.size() ? beta * dw_old[idx] : 0.0);
        }
  return dw;
}

// bias 参考：db[c] = α·Σ_{n,t} dy[n,c,t] + β·db_old[c]。
std::vector<double> RefBias(const std::vector<double>& dy, int n, int c,
                            long long spatial, double alpha, double beta,
                            const std::vector<double>& db_old) {
  std::vector<double> db(c, 0.0);
  for (int cc = 0; cc < c; ++cc) {
    double acc = 0.0;
    for (int nn = 0; nn < n; ++nn)
      for (long long t = 0; t < spatial; ++t)
        acc += dy[((size_t)nn * c + cc) * spatial + (size_t)t];
    db[cc] = alpha * acc +
             (beta != 0.0 && db_old.size() ? beta * db_old[cc] : 0.0);
  }
  return db;
}

// 激活（double 域；RELU/IDENTITY —— fused 准入集）。
double ActValue(int mode, double v) {
  if (mode == kActRelu) return v > 0.0 ? v : 0.0;
  return v;  // IDENTITY
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1. 产物绑定：5 符号 + 钩子 STB_GLOBAL 强定义（场景 A/B 都跑）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnC1ConvLegacyBinding, StrongDefinitionsInProduct) {
  const std::string path = PickCudnnProductPath();
  if (path.empty()) {
    SKIP_TEST("产物 libcudnn.so.9 不在可执行文件目录（先构建）");
  }
  static const char* const kSyms[] = {
      "cudnnConvolutionForward",
      "cudnnConvolutionBiasActivationForward",
      "cudnnConvolutionBackwardBias",
      "cudnnConvolutionBackwardData",
      "cudnnConvolutionBackwardFilter",
  };
  for (const char* sym : kSyms) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        QueryDynamicSymbol(path, sym);
    EXPECT_TRUE(info.binding == SymbolBinding::kGlobal);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.is_function);
  }
  // 钩子也必须是强定义（opencuda_cudnn_c1_*）。
  const opencuda::cublas_test::DynamicSymbolInfo hook =
      QueryDynamicSymbol(path, "opencuda_cudnn_c1_admit_reset_stats");
  EXPECT_TRUE(hook.binding == SymbolBinding::kGlobal);
  EXPECT_TRUE(hook.defined);
}

// ════════════════════════════════════════════════════════════════════════════
// 共用：输入准备 + 比较断言
// ════════════════════════════════════════════════════════════════════════════
namespace {

// 把 double 值按 dtype 舍入后上传（参考计算也用舍入后的值 —— 官方收到什么
// 我们就参考什么；纪律⑩：产物/官方独立缓冲）。
bool UploadPattern(const std::vector<double>& vals, int dtype, DeviceBuf* buf,
                   std::string* error) {
  std::vector<unsigned char> host;
  FillHost(&host, dtype, vals);
  return UploadDevice(host.data(), host.size(), buf, error);
}

std::vector<double> DownloadAsDouble(const DeviceBuf& buf, int dtype) {
  std::vector<unsigned char> raw(buf.bytes, 0);
  std::string error;
  if (!DownloadDevice(buf, raw.data(), &error)) return {};
  return ReadHost(raw, dtype);
}

void ExpectWithin(const std::vector<double>& actual,
                  const std::vector<double>& expected,
                  const opencuda::kernel_test::Tolerance& tol,
                  const char* what) {
  const CmpResult r = CompareTol(actual, expected, tol);
  EXPECT_TRUE(r.mismatch == 0);
  if (r.mismatch != 0) {
    std::fprintf(stderr, "    %s mismatch=%zu/%zu max_abs=%.3e max_rel=%.3e\n",
                 what, r.mismatch, r.n, r.max_abs, r.max_rel);
  }
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 2. cudnnConvolutionForward 数值：fp32 × {G1,G2} × algo 0
//    产物 vs 官方（models.cudnn_conv fp32 档）+ vs CPU 参考 + 路由。
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnC1ConvLegacyForwardNumerics, Fp32ImplicitGemms) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) SKIP_TEST(kNotReadySkipReason);
  opencuda::kernel_test::Tolerance tol;
  if (!LoadConvTolerance("fp32", &tol)) SKIP_TEST("tolerance.json 缺 cudnn_conv fp32 档");
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  struct Case {
    Geom g;
    std::vector<int> x_dims, w_dims, y_dims, pad, stride, dil;
  };
  const std::vector<Case> cases = {
      {{2, 3, 5, 5, 4, 3, 3, 1, 1, 1, 1, 1, 1}, {2, 3, 5, 5}, {4, 3, 3, 3},
       {2, 4, 5, 5}, {1, 1}, {1, 1}, {1, 1}},
      {{2, 3, 4, 4, 2, 2, 2, 0, 0, 2, 2, 1, 1}, {2, 3, 4, 4}, {2, 3, 2, 2},
       {2, 2, 2, 2}, {0, 0}, {2, 2}, {1, 1}},
  };

  for (const Case& cs : cases) {
    Fixtures fx;
    fx.off = &official;
    if (!fx.MakeHandle()) continue;
    const OcTensorDesc xd = fx.MakeTensor(kDataFloat, cs.x_dims);
    const OcFilterDesc wd = fx.MakeFilter(kDataFloat, cs.w_dims);
    const OcConvDesc cd = fx.MakeConv(cs.pad, cs.stride, cs.dil);
    const OcTensorDesc yd = fx.MakeTensor(kDataFloat, cs.y_dims);
    if (xd == nullptr || wd == nullptr || cd == nullptr || yd == nullptr) continue;

    long long x_total = 1, w_total = 1, y_total = 1;
    for (int d : cs.x_dims) x_total *= d;
    for (int d : cs.w_dims) w_total *= d;
    for (int d : cs.y_dims) y_total *= d;
    const std::vector<double> x_vals = PatternValues((size_t)x_total);
    const std::vector<double> w_vals = PatternValues((size_t)w_total);
    DeviceBuf dx, dw, dy_off, dy_prod;
    std::string error;
    if (!UploadPattern(x_vals, kDataFloat, &dx, &error)) continue;
    if (!UploadPattern(w_vals, kDataFloat, &dw, &error)) continue;
    // β=0 → y_old 无关；但缓冲要按 y 全尺寸（哨兵填充证明全量覆写）。
    std::vector<unsigned char> ysent((size_t)y_total * 4, 0x7F);
    if (!UploadDevice(ysent.data(), ysent.size(), &dy_off, &error)) continue;
    if (!UploadDevice(ysent.data(), ysent.size(), &dy_prod, &error)) continue;

    std::vector<unsigned char> one(4, 0), zero(4, 0);
    float f_one = 1.0f, f_zero = 0.0f;
    std::memcpy(one.data(), &f_one, 4);
    std::memcpy(zero.data(), &f_zero, 4);

    product.reset();
    const int rc_off = official.conv_forward(
        fx.handle, one.data(), xd, dx.ptr, wd, dw.ptr, cd,
        kFwdAlgoImplicitGemms, nullptr, 0, zero.data(), yd, dy_off.ptr);
    const int rc_prod = product.conv_forward(
        fx.handle, one.data(), xd, dx.ptr, wd, dw.ptr, cd,
        kFwdAlgoImplicitGemms, nullptr, 0, zero.data(), yd, dy_prod.ptr);
    SyncDefault();
    EXPECT_EQ(rc_off, kOcSuccess);
    EXPECT_EQ(rc_prod, kOcSuccess);
    if (rc_off != kOcSuccess || rc_prod != kOcSuccess) continue;

    const std::vector<double> off_vals = DownloadAsDouble(dy_off, kDataFloat);
    const std::vector<double> prod_vals = DownloadAsDouble(dy_prod, kDataFloat);
    // ① 产物 vs 官方。
    ExpectWithin(prod_vals, off_vals, tol, "fwd fp32 vs 官方");
    // ② 产物 vs CPU 参考（独立路径）。
    const std::vector<double> y_old((size_t)y_total, 0.0);
    const std::vector<double> ref = RefFwd(x_vals, w_vals, y_old, cs.g, 1.0, 0.0);
    ExpectWithin(prod_vals, ref, tol, "fwd fp32 vs CPU 参考");
    // ③ 路由：local Δ=1，forward 不变。
    EXPECT_EQ(product.conv_forward_h.local(), 1ULL);
    EXPECT_EQ(product.conv_forward_h.forward(), 0ULL);
    if (product.conv_forward_h.local() != 1ULL && product.summary != nullptr) {
      std::fprintf(stderr, "    [diag] fwd 未走本地：reject 摘要 = %s\n",
                   product.summary(kSymConvForward));
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 3. cudnnConvolutionForward 数值：fp16/bf16 × G1 × algo 0（各自档位）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnC1ConvLegacyForwardNumerics, HalfBf16ImplicitGemms) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) SKIP_TEST(kNotReadySkipReason);
  opencuda::kernel_test::Tolerance tol_f16, tol_bf16;
  if (!LoadConvTolerance("fp16", &tol_f16)) SKIP_TEST("tolerance.json 缺 cudnn_conv fp16 档");
  if (!LoadConvTolerance("bf16", &tol_bf16)) SKIP_TEST("tolerance.json 缺 cudnn_conv bf16 档");
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  struct Case {
    int dtype;
    const char* tier_name;
    opencuda::kernel_test::Tolerance* tol;
  };
  const std::vector<Case> cases = {
      {kDataHalf, "fp16", &tol_f16}, {kDataBf16, "bf16", &tol_bf16},
  };
  const Geom g{2, 3, 5, 5, 4, 3, 3, 1, 1, 1, 1, 1, 1};
  const std::vector<int> x_dims{2, 3, 5, 5}, w_dims{4, 3, 3, 3},
      y_dims{2, 4, 5, 5}, pad{1, 1}, stride{1, 1}, dil{1, 1};

  for (const Case& cs : cases) {
    Fixtures fx;
    fx.off = &official;
    if (!fx.MakeHandle()) continue;
    const OcTensorDesc xd = fx.MakeTensor(cs.dtype, x_dims);
    const OcFilterDesc wd = fx.MakeFilter(cs.dtype, w_dims);
    const OcConvDesc cd = fx.MakeConv(pad, stride, dil);
    const OcTensorDesc yd = fx.MakeTensor(cs.dtype, y_dims);
    if (xd == nullptr || wd == nullptr || cd == nullptr || yd == nullptr) continue;

    long long x_total = 1, w_total = 1, y_total = 1;
    for (int d : x_dims) x_total *= d;
    for (int d : w_dims) w_total *= d;
    for (int d : y_dims) y_total *= d;
    const std::vector<double> x_vals = PatternValues((size_t)x_total);
    const std::vector<double> w_vals = PatternValues((size_t)w_total);
    DeviceBuf dx, dw, dy_off, dy_prod;
    std::string error;
    if (!UploadPattern(x_vals, cs.dtype, &dx, &error)) continue;
    if (!UploadPattern(w_vals, cs.dtype, &dw, &error)) continue;
    const size_t es = DtypeSize(cs.dtype);
    std::vector<unsigned char> ysent((size_t)y_total * es, 0x7F);
    if (!UploadDevice(ysent.data(), ysent.size(), &dy_off, &error)) continue;
    if (!UploadDevice(ysent.data(), ysent.size(), &dy_prod, &error)) continue;

    std::vector<unsigned char> one(4, 0), zero(4, 0);
    float f_one = 1.0f, f_zero = 0.0f;
    std::memcpy(one.data(), &f_one, 4);
    std::memcpy(zero.data(), &f_zero, 4);

    product.reset();
    const int rc_off = official.conv_forward(
        fx.handle, one.data(), xd, dx.ptr, wd, dw.ptr, cd,
        kFwdAlgoImplicitGemms, nullptr, 0, zero.data(), yd, dy_off.ptr);
    const int rc_prod = product.conv_forward(
        fx.handle, one.data(), xd, dx.ptr, wd, dw.ptr, cd,
        kFwdAlgoImplicitGemms, nullptr, 0, zero.data(), yd, dy_prod.ptr);
    SyncDefault();
    EXPECT_EQ(rc_off, kOcSuccess);
    EXPECT_EQ(rc_prod, kOcSuccess);
    if (rc_off != kOcSuccess || rc_prod != kOcSuccess) continue;

    const std::vector<double> off_vals = DownloadAsDouble(dy_off, cs.dtype);
    const std::vector<double> prod_vals = DownloadAsDouble(dy_prod, cs.dtype);
    ExpectWithin(prod_vals, off_vals, *cs.tol, cs.tier_name);
    // CPU 参考：输入按 dtype 舍入后的值（官方收到的就是舍入值）。
    std::vector<unsigned char> xround, wround;
    FillHost(&xround, cs.dtype, x_vals);
    FillHost(&wround, cs.dtype, w_vals);
    const std::vector<double> x_ref_vals = ReadHost(xround, cs.dtype);
    const std::vector<double> w_ref_vals = ReadHost(wround, cs.dtype);
    const std::vector<double> y_old((size_t)y_total, 0.0);
    const std::vector<double> ref =
        RefFwd(x_ref_vals, w_ref_vals, y_old, g, 1.0, 0.0);
    ExpectWithin(prod_vals, ref, *cs.tol, cs.tier_name);
    EXPECT_EQ(product.conv_forward_h.local(), 1ULL);
    EXPECT_EQ(product.conv_forward_h.forward(), 0ULL);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 4. cudnnConvolutionForward 路由：非准入 → 转发 + 对应 reason Δ（rc 与官方一致）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnC1ConvLegacyForwardRouting, RejectsForwardWithReason) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) SKIP_TEST(kNotReadySkipReason);
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  const std::vector<int> x_dims{2, 3, 5, 5}, w_dims{4, 3, 3, 3};
  long long x_total = 150, w_total = 108;

  struct RejectCase {
    const char* name;
    int algo;
    int mode;
    int group;  // 0 = 不 set
    double beta;
    std::vector<int> dil;
    std::vector<int> y_dims;  // ⚠️ 必须按 dil 重算（dilation2 → 3×3 非 5×5，
                              // 否则 shape 门先于 dilation 门 → reason 错位）
    bool null_handle;
    int expect_reason;
  };
  const std::vector<RejectCase> cases = {
      {"algo1_precomp", kFwdAlgoImplicitPrecomp, kCrossCorrelation, 0, 0.0,
       {1, 1}, {2, 4, 5, 5}, false, kRjAlgo},
      {"algo7_winograd_nonfused", kFwdAlgoWinogradNonfused, kCrossCorrelation,
       0, 0.0, {1, 1}, {2, 4, 5, 5}, false, kRjAlgo},
      {"mode_convolution", kFwdAlgoImplicitGemms, kConvolution, 0, 0.0,
       {1, 1}, {2, 4, 5, 5}, false, kRjConvMode},
      {"group2", kFwdAlgoImplicitGemms, kCrossCorrelation, 2, 0.0, {1, 1},
       {2, 4, 5, 5}, false, kRjGroupCount},
      {"beta_nonzero", kFwdAlgoImplicitGemms, kCrossCorrelation, 0, 0.5,
       {1, 1}, {2, 4, 5, 5}, false, kRjBeta},
      // dil=2 → 输出 = (5+2−2·2−1)/1+1 = 3（dims 乘出，禁魔数）。
      {"dilation2", kFwdAlgoImplicitGemms, kCrossCorrelation, 0, 0.0, {2, 2},
       {2, 4, 3, 3}, false, kRjDilation},
      {"null_handle", kFwdAlgoImplicitGemms, kCrossCorrelation, 0, 0.0,
       {1, 1}, {2, 4, 5, 5}, true, kRjNullHandle},
  };

  for (const RejectCase& rc_case : cases) {
    Fixtures fx;
    fx.off = &official;
    if (!fx.MakeHandle()) continue;
    const OcTensorDesc xd = fx.MakeTensor(kDataFloat, x_dims);
    const OcFilterDesc wd = fx.MakeFilter(kDataFloat, w_dims);
    const OcConvDesc cd =
        fx.MakeConv({1, 1}, {1, 1}, rc_case.dil, rc_case.mode);
    const OcTensorDesc yd = fx.MakeTensor(kDataFloat, rc_case.y_dims);
    if (xd == nullptr || wd == nullptr || cd == nullptr || yd == nullptr) continue;
    if (rc_case.group != 0) {
      if (official.set_group_count(cd, rc_case.group) != kOcSuccess) continue;
    }

    DeviceBuf dx, dw, dy_off, dy_prod;
    std::string error;
    if (!UploadPattern(PatternValues((size_t)x_total), kDataFloat, &dx, &error)) continue;
    if (!UploadPattern(PatternValues((size_t)w_total), kDataFloat, &dw, &error)) continue;
    long long y_total_case = 1;
    for (int d : rc_case.y_dims) y_total_case *= d;
    const size_t y_bytes = (size_t)y_total_case * 4;
    std::vector<unsigned char> ysent(y_bytes, 0x7F);
    if (!UploadDevice(ysent.data(), ysent.size(), &dy_off, &error)) continue;
    if (!UploadDevice(ysent.data(), ysent.size(), &dy_prod, &error)) continue;

    std::vector<unsigned char> one(4, 0), bh(4, 0);
    float f_one = 1.0f, f_beta = (float)rc_case.beta;
    std::memcpy(one.data(), &f_one, 4);
    std::memcpy(bh.data(), &f_beta, 4);

    product.reset();
    // ⚠️ null_handle 的基准侧也传 nullptr —— 官方对 NULL handle 回 2000
    // （探针钉死）；产物转发同一 nullptr → rc 一致性断言才对得齐。
    const OcHandle ph = rc_case.null_handle ? nullptr : fx.handle;
    const int rc_off = official.conv_forward(
        ph, one.data(), xd, dx.ptr, wd, dw.ptr, cd, rc_case.algo, nullptr, 0,
        bh.data(), yd, dy_off.ptr);
    const int rc_prod = product.conv_forward(
        ph, one.data(), xd, dx.ptr, wd, dw.ptr, cd, rc_case.algo, nullptr, 0,
        bh.data(), yd, dy_prod.ptr);
    SyncDefault();
    // rc 必须与官方一致（转发 = 官方行为；null_handle → 两侧同 2000）。
    EXPECT_EQ(rc_prod, rc_off);
    // 路由：forward Δ=1，local 不变，对应 reason Δ=1。
    EXPECT_EQ(product.conv_forward_h.forward(), 1ULL);
    EXPECT_EQ(product.conv_forward_h.local(), 0ULL);
    if (rc_case.expect_reason >= 0) {
      EXPECT_EQ(product.conv_forward_h.reject(rc_case.expect_reason), 1ULL);
    }
    if (product.conv_forward_h.forward() != 1ULL && product.summary != nullptr) {
      std::fprintf(stderr, "    [diag] %s 未转发：摘要 = %s\n", rc_case.name,
                   product.summary(kSymConvForward));
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 5. cudnnConvolutionBackwardBias 数值：fp32/fp64 × {α=1,β=0 | α=2,β=0.5}
//    产物 vs 官方 + vs CPU 参考 + 路由；拒绝面：bf16（官方 3000）/ 5D dy。
//    ⚠️ DOUBLE 无专属档 → 用 fp32 档（double 结果在 dyadic 图案下逐位精确，
//    档内绰绰有余；不预建新档 —— 数据驱动纪律）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnC1ConvLegacyBackwardBiasNumerics, FloatDoubleAndRejects) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) SKIP_TEST(kNotReadySkipReason);
  opencuda::kernel_test::Tolerance tol;
  if (!LoadConvTolerance("fp32", &tol)) SKIP_TEST("tolerance.json 缺 cudnn_conv fp32 档");
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  const int n = 2, c = 3, h = 5, w = 5;
  const long long spatial = (long long)h * w;
  const long long dy_total = (long long)n * c * spatial;

  struct Case {
    int dtype;
    double alpha, beta;
  };
  const std::vector<Case> cases = {
      {kDataFloat, 1.0, 0.0}, {kDataDouble, 1.0, 0.0},
      {kDataFloat, 2.0, 0.5},
  };

  for (const Case& cs : cases) {
    Fixtures fx;
    fx.off = &official;
    if (!fx.MakeHandle()) continue;
    const OcTensorDesc dyd = fx.MakeTensor(cs.dtype, {n, c, h, w});
    const OcTensorDesc dbd = fx.MakeTensor(cs.dtype, {1, c, 1, 1});
    if (dyd == nullptr || dbd == nullptr) continue;

    const std::vector<double> dy_vals = PatternValues((size_t)dy_total);
    const std::vector<double> db_old = PatternValues((size_t)c, 0.25);
    DeviceBuf ddy, ddb_off, ddb_prod;
    std::string error;
    if (!UploadPattern(dy_vals, cs.dtype, &ddy, &error)) continue;
    // db 预填 db_old（β≠0 时官方要读旧值；β=0 时无关 —— 同填充保两侧一致）。
    if (!UploadPattern(db_old, cs.dtype, &ddb_off, &error)) continue;
    if (!UploadPattern(db_old, cs.dtype, &ddb_prod, &error)) continue;

    // α/β 按 dtype 规则（DOUBLE → double*，其余 → float*）。
    const int scalar_dtype =
        cs.dtype == kDataDouble ? kDataDouble : kDataFloat;
    std::vector<unsigned char> ah, bh;
    FillHost(&ah, scalar_dtype, {cs.alpha});
    FillHost(&bh, scalar_dtype, {cs.beta});

    product.reset();
    const int rc_off = official.backward_bias(fx.handle, ah.data(), dyd,
                                              ddy.ptr, bh.data(), dbd,
                                              ddb_off.ptr);
    const int rc_prod = product.backward_bias(fx.handle, ah.data(), dyd,
                                              ddy.ptr, bh.data(), dbd,
                                              ddb_prod.ptr);
    SyncDefault();
    EXPECT_EQ(rc_off, kOcSuccess);
    EXPECT_EQ(rc_prod, kOcSuccess);
    if (rc_off != kOcSuccess || rc_prod != kOcSuccess) continue;

    const std::vector<double> off_vals = DownloadAsDouble(ddb_off, cs.dtype);
    const std::vector<double> prod_vals = DownloadAsDouble(ddb_prod, cs.dtype);
    ExpectWithin(prod_vals, off_vals, tol, "bbias vs 官方");
    const std::vector<double> ref =
        RefBias(dy_vals, n, c, spatial, cs.alpha, cs.beta, db_old);
    ExpectWithin(prod_vals, ref, tol, "bbias vs CPU 参考");
    EXPECT_EQ(product.backward_bias_h.local(), 1ULL);
    EXPECT_EQ(product.backward_bias_h.forward(), 0ULL);
  }

  // ── 拒绝面 ────────────────────────────────────────────────────────────────
  struct RejectCase {
    const char* name;
    int dtype;
    std::vector<int> dy_dims;
    std::vector<int> db_dims;
    int expect_reason;
    int expect_rc_off;  // 官方对该配置的 rc（转发一致性的基准）
  };
  const std::vector<RejectCase> rejects = {
      // BF16：官方 3000（探针钉死）→ 我们转发。
      {"bf16", kDataBf16, {n, c, h, w}, {1, c, 1, 1}, kRjDataType,
       kOcNotSupported},
      // 5D dy（3D conv）：官方 2000 → 我们转发（rank 门在前）。
      {"dy5d", kDataFloat, {1, c, 4, 4, 4}, {1, c, 1, 1}, kRjRank,
       kOcBadParam},
  };
  for (const RejectCase& rj : rejects) {
    Fixtures fx;
    fx.off = &official;
    if (!fx.MakeHandle()) continue;
    const OcTensorDesc dyd = fx.MakeTensor(rj.dtype, rj.dy_dims);
    const OcTensorDesc dbd = fx.MakeTensor(rj.dtype, rj.db_dims);
    if (dyd == nullptr || dbd == nullptr) continue;
    long long total = 1;
    for (int d : rj.dy_dims) total *= d;
    DeviceBuf ddy, ddb;
    std::string error;
    if (!UploadPattern(PatternValues((size_t)total), rj.dtype, &ddy, &error))
      continue;
    if (!UploadPattern(std::vector<double>(c, 0.0), rj.dtype, &ddb, &error))
      continue;
    std::vector<unsigned char> one(4, 0), zero(4, 0);
    float f_one = 1.0f, f_zero = 0.0f;
    std::memcpy(one.data(), &f_one, 4);
    std::memcpy(zero.data(), &f_zero, 4);

    product.reset();
    const int rc_off = official.backward_bias(fx.handle, one.data(), dyd,
                                              ddy.ptr, zero.data(), dbd,
                                              ddb.ptr);
    const int rc_prod = product.backward_bias(fx.handle, one.data(), dyd,
                                              ddy.ptr, zero.data(), dbd,
                                              ddb.ptr);
    SyncDefault();
    EXPECT_EQ(rc_prod, rc_off);
    if (rj.expect_rc_off >= 0) EXPECT_EQ(rc_off, rj.expect_rc_off);
    EXPECT_EQ(product.backward_bias_h.forward(), 1ULL);
    EXPECT_EQ(product.backward_bias_h.local(), 0ULL);
    EXPECT_EQ(product.backward_bias_h.reject(rj.expect_reason), 1ULL);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 6. cudnnConvolutionBiasActivationForward 数值：fp32 × {RELU, IDENTITY}
//    产物 vs 官方 + vs CPU 参考（act(a1·conv + a2·z + bias)）+ 路由；
//    拒绝面：SIGMOID act（官方 3000）/ algo 1。
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnC1ConvLegacyBiasActNumerics, ReluIdentityAndRejects) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) SKIP_TEST(kNotReadySkipReason);
  opencuda::kernel_test::Tolerance tol;
  if (!LoadConvTolerance("fp32", &tol)) SKIP_TEST("tolerance.json 缺 cudnn_conv fp32 档");
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  const Geom g{2, 3, 5, 5, 4, 3, 3, 1, 1, 1, 1, 1, 1};
  const std::vector<int> x_dims{2, 3, 5, 5}, w_dims{4, 3, 3, 3},
      y_dims{2, 4, 5, 5}, pad{1, 1}, stride{1, 1}, dil{1, 1};
  long long x_total = 150, w_total = 108, y_total = 200;

  struct Case {
    int act_mode;
    double alpha2;
  };
  const std::vector<Case> cases = {
      {kActRelu, 0.5}, {kActIdentity, 0.5}, {kActRelu, 0.0},
  };

  for (const Case& cs : cases) {
    Fixtures fx;
    fx.off = &official;
    if (!fx.MakeHandle()) continue;
    const OcTensorDesc xd = fx.MakeTensor(kDataFloat, x_dims);
    const OcFilterDesc wd = fx.MakeFilter(kDataFloat, w_dims);
    const OcConvDesc cd = fx.MakeConv(pad, stride, dil);
    const OcTensorDesc zd = fx.MakeTensor(kDataFloat, y_dims);
    const OcTensorDesc biasd = fx.MakeTensor(kDataFloat, {1, g.k, 1, 1});
    const OcActDesc ad = fx.MakeAct(cs.act_mode, 0, 1.0);
    const OcTensorDesc yd = fx.MakeTensor(kDataFloat, y_dims);
    if (xd == nullptr || wd == nullptr || cd == nullptr || zd == nullptr ||
        biasd == nullptr || ad == nullptr || yd == nullptr)
      continue;

    const std::vector<double> x_vals = PatternValues((size_t)x_total);
    const std::vector<double> w_vals = PatternValues((size_t)w_total);
    const std::vector<double> z_vals = PatternValues((size_t)y_total);
    const std::vector<double> bias_vals = PatternValues((size_t)g.k);
    DeviceBuf dx, dw, dz, dbias, dy_off, dy_prod;
    std::string error;
    if (!UploadPattern(x_vals, kDataFloat, &dx, &error)) continue;
    if (!UploadPattern(w_vals, kDataFloat, &dw, &error)) continue;
    if (!UploadPattern(z_vals, kDataFloat, &dz, &error)) continue;
    if (!UploadPattern(bias_vals, kDataFloat, &dbias, &error)) continue;
    std::vector<unsigned char> ysent((size_t)y_total * 4, 0x7F);
    if (!UploadDevice(ysent.data(), ysent.size(), &dy_off, &error)) continue;
    if (!UploadDevice(ysent.data(), ysent.size(), &dy_prod, &error)) continue;

    std::vector<unsigned char> a1h(4, 0), a2h(4, 0);
    float f_one = 1.0f, f_a2 = (float)cs.alpha2;
    std::memcpy(a1h.data(), &f_one, 4);
    std::memcpy(a2h.data(), &f_a2, 4);

    product.reset();
    const int rc_off = official.bias_act_forward(
        fx.handle, a1h.data(), xd, dx.ptr, wd, dw.ptr, cd,
        kFwdAlgoImplicitGemms, nullptr, 0, a2h.data(), zd, dz.ptr, biasd,
        dbias.ptr, ad, yd, dy_off.ptr);
    const int rc_prod = product.bias_act_forward(
        fx.handle, a1h.data(), xd, dx.ptr, wd, dw.ptr, cd,
        kFwdAlgoImplicitGemms, nullptr, 0, a2h.data(), zd, dz.ptr, biasd,
        dbias.ptr, ad, yd, dy_prod.ptr);
    SyncDefault();
    EXPECT_EQ(rc_off, kOcSuccess);
    EXPECT_EQ(rc_prod, kOcSuccess);
    if (rc_off != kOcSuccess || rc_prod != kOcSuccess) continue;

    const std::vector<double> off_vals = DownloadAsDouble(dy_off, kDataFloat);
    const std::vector<double> prod_vals = DownloadAsDouble(dy_prod, kDataFloat);
    ExpectWithin(prod_vals, off_vals, tol, "bact vs 官方");
    // CPU 参考：act(conv + α2·z + bias[c])；bias 通道 = (i/(P·Q)) % K。
    const std::vector<double> y_old((size_t)y_total, 0.0);
    const std::vector<double> conv = RefFwd(x_vals, w_vals, y_old, g, 1.0, 0.0);
    const long long pq = (long long)OutSize(g.h, g.r, g.sh, g.ph, g.dh) *
                         OutSize(g.w, g.s, g.sw, g.pw, g.dw);
    std::vector<double> ref((size_t)y_total, 0.0);
    for (long long i = 0; i < (long long)y_total; ++i) {
      const int ch = (int)((i / pq) % g.k);
      ref[(size_t)i] = ActValue(cs.act_mode,
                                conv[(size_t)i] + cs.alpha2 * z_vals[(size_t)i] +
                                    bias_vals[ch]);
    }
    ExpectWithin(prod_vals, ref, tol, "bact vs CPU 参考");
    EXPECT_EQ(product.bias_act_h.local(), 1ULL);
    EXPECT_EQ(product.bias_act_h.forward(), 0ULL);
  }

  // ── 拒绝面：SIGMOID act（官方 3000）/ algo 1（我们拒 → 转发）──────────────
  struct RejectCase {
    const char* name;
    int act_mode;
    int algo;
    int expect_reason;
  };
  const std::vector<RejectCase> rejects = {
      {"act_sigmoid", kActSigmoid, kFwdAlgoImplicitGemms, kRjActMode},
      {"algo1", kActRelu, kFwdAlgoImplicitPrecomp, kRjAlgo},
  };
  for (const RejectCase& rj : rejects) {
    Fixtures fx;
    fx.off = &official;
    if (!fx.MakeHandle()) continue;
    const OcTensorDesc xd = fx.MakeTensor(kDataFloat, x_dims);
    const OcFilterDesc wd = fx.MakeFilter(kDataFloat, w_dims);
    const OcConvDesc cd = fx.MakeConv(pad, stride, dil);
    const OcTensorDesc zd = fx.MakeTensor(kDataFloat, y_dims);
    const OcTensorDesc biasd = fx.MakeTensor(kDataFloat, {1, g.k, 1, 1});
    const OcActDesc ad = fx.MakeAct(rj.act_mode, 0, 1.0);
    const OcTensorDesc yd = fx.MakeTensor(kDataFloat, y_dims);
    if (xd == nullptr || wd == nullptr || cd == nullptr || zd == nullptr ||
        biasd == nullptr || ad == nullptr || yd == nullptr)
      continue;
    DeviceBuf dx, dw, dz, dbias, dy;
    std::string error;
    if (!UploadPattern(PatternValues((size_t)x_total), kDataFloat, &dx, &error))
      continue;
    if (!UploadPattern(PatternValues((size_t)w_total), kDataFloat, &dw, &error))
      continue;
    if (!UploadPattern(PatternValues((size_t)y_total), kDataFloat, &dz, &error))
      continue;
    if (!UploadPattern(PatternValues((size_t)g.k), kDataFloat, &dbias, &error))
      continue;
    std::vector<unsigned char> ysent((size_t)y_total * 4, 0x7F);
    if (!UploadDevice(ysent.data(), ysent.size(), &dy, &error)) continue;
    std::vector<unsigned char> a1h(4, 0), a2h(4, 0);
    float f_one = 1.0f, f_a2 = 0.5f;
    std::memcpy(a1h.data(), &f_one, 4);
    std::memcpy(a2h.data(), &f_a2, 4);

    product.reset();
    const int rc_off = official.bias_act_forward(
        fx.handle, a1h.data(), xd, dx.ptr, wd, dw.ptr, cd, rj.algo, nullptr, 0,
        a2h.data(), zd, dz.ptr, biasd, dbias.ptr, ad, yd, dy.ptr);
    const int rc_prod = product.bias_act_forward(
        fx.handle, a1h.data(), xd, dx.ptr, wd, dw.ptr, cd, rj.algo, nullptr, 0,
        a2h.data(), zd, dz.ptr, biasd, dbias.ptr, ad, yd, dy.ptr);
    SyncDefault();
    EXPECT_EQ(rc_prod, rc_off);
    EXPECT_EQ(product.bias_act_h.forward(), 1ULL);
    EXPECT_EQ(product.bias_act_h.local(), 0ULL);
    EXPECT_EQ(product.bias_act_h.reject(rj.expect_reason), 1ULL);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 7. cudnnConvolutionBackwardData（dgrad）数值：fp32 × {G1,G2,G3} × algo {0,1}
//    + fp16/bf16 × G1 × algo 1。产物 vs 官方 + vs CPU 参考 + 路由；
//    拒绝面：algo 2（FFT，官方收但我们不准入）/ β≠0。
//    ⚠️ G3（dilation=2）在准入面内 —— gather 公式天然支持 dilation
//    （探针实证官方 G3 与 CPU 参照逐位一致）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnC1ConvLegacyBackwardDataNumerics, FloatGeomsAlgoAndRejects) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) SKIP_TEST(kNotReadySkipReason);
  opencuda::kernel_test::Tolerance tol_f32, tol_f16, tol_bf16;
  if (!LoadConvTolerance("fp32", &tol_f32)) SKIP_TEST("缺 cudnn_conv fp32 档");
  if (!LoadConvTolerance("fp16", &tol_f16)) SKIP_TEST("缺 cudnn_conv fp16 档");
  if (!LoadConvTolerance("bf16", &tol_bf16)) SKIP_TEST("缺 cudnn_conv bf16 档");
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  struct Case {
    Geom g;
    int dtype;
    int algo;
    opencuda::kernel_test::Tolerance* tol;
    const char* name;
  };
  const std::vector<Case> cases = {
      // G1/G2/G3 × algo {0,1}（fp32）。
      {{2, 3, 5, 5, 4, 3, 3, 1, 1, 1, 1, 1, 1}, kDataFloat, kBwdDataAlgo0,
       &tol_f32, "G1_a0"},
      {{2, 3, 5, 5, 4, 3, 3, 1, 1, 1, 1, 1, 1}, kDataFloat, kBwdDataAlgo1,
       &tol_f32, "G1_a1"},
      {{2, 3, 4, 4, 2, 2, 2, 0, 0, 2, 2, 1, 1}, kDataFloat, kBwdDataAlgo1,
       &tol_f32, "G2_a1"},
      {{1, 2, 6, 6, 3, 3, 3, 0, 0, 1, 1, 2, 2}, kDataFloat, kBwdDataAlgo1,
       &tol_f32, "G3_a1_dil2"},
      // fp16/bf16 × G1 × algo 1。
      {{2, 3, 5, 5, 4, 3, 3, 1, 1, 1, 1, 1, 1}, kDataHalf, kBwdDataAlgo1,
       &tol_f16, "G1_a1_fp16"},
      {{2, 3, 5, 5, 4, 3, 3, 1, 1, 1, 1, 1, 1}, kDataBf16, kBwdDataAlgo1,
       &tol_bf16, "G1_a1_bf16"},
  };

  for (const Case& cs : cases) {
    Fixtures fx;
    fx.off = &official;
    if (!fx.MakeHandle()) continue;
    const int p = OutSize(cs.g.h, cs.g.r, cs.g.sh, cs.g.ph, cs.g.dh);
    const int q = OutSize(cs.g.w, cs.g.s, cs.g.sw, cs.g.pw, cs.g.dw);
    // w=[K,C,R,S] · dy=[N,K,P,Q] · dx=[N,C,H,W]
    const OcFilterDesc wd =
        fx.MakeFilter(cs.dtype, {cs.g.k, cs.g.c, cs.g.r, cs.g.s});
    const OcTensorDesc dyd =
        fx.MakeTensor(cs.dtype, {cs.g.n, cs.g.k, p, q});
    const OcTensorDesc dxd =
        fx.MakeTensor(cs.dtype, {cs.g.n, cs.g.c, cs.g.h, cs.g.w});
    const OcConvDesc cd = fx.MakeConv({cs.g.ph, cs.g.pw}, {cs.g.sh, cs.g.sw},
                                      {cs.g.dh, cs.g.dw});
    if (wd == nullptr || dyd == nullptr || dxd == nullptr || cd == nullptr)
      continue;

    const long long w_total =
        (long long)cs.g.k * cs.g.c * cs.g.r * cs.g.s;
    const long long dy_total = (long long)cs.g.n * cs.g.k * p * q;
    const long long dx_total =
        (long long)cs.g.n * cs.g.c * cs.g.h * cs.g.w;
    const std::vector<double> w_vals = PatternValues((size_t)w_total);
    const std::vector<double> dy_vals = PatternValues((size_t)dy_total);
    const std::vector<double> dx_old = PatternValues((size_t)dx_total);
    DeviceBuf dw, ddy, ddx_off, ddx_prod;
    std::string error;
    if (!UploadPattern(w_vals, cs.dtype, &dw, &error)) continue;
    if (!UploadPattern(dy_vals, cs.dtype, &ddy, &error)) continue;
    if (!UploadPattern(dx_old, cs.dtype, &ddx_off, &error)) continue;
    if (!UploadPattern(dx_old, cs.dtype, &ddx_prod, &error)) continue;

    std::vector<unsigned char> one(4, 0), zero(4, 0);
    float f_one = 1.0f, f_zero = 0.0f;
    std::memcpy(one.data(), &f_one, 4);
    std::memcpy(zero.data(), &f_zero, 4);

    product.reset();
    const int rc_off = official.backward_data(
        fx.handle, one.data(), wd, dw.ptr, dyd, ddy.ptr, cd, cs.algo, nullptr,
        0, zero.data(), dxd, ddx_off.ptr);
    const int rc_prod = product.backward_data(
        fx.handle, one.data(), wd, dw.ptr, dyd, ddy.ptr, cd, cs.algo, nullptr,
        0, zero.data(), dxd, ddx_prod.ptr);
    SyncDefault();
    EXPECT_EQ(rc_off, kOcSuccess);
    EXPECT_EQ(rc_prod, kOcSuccess);
    if (rc_off != kOcSuccess || rc_prod != kOcSuccess) continue;

    const std::vector<double> off_vals = DownloadAsDouble(ddx_off, cs.dtype);
    const std::vector<double> prod_vals = DownloadAsDouble(ddx_prod, cs.dtype);
    ExpectWithin(prod_vals, off_vals, *cs.tol, cs.name);
    // CPU 参考：输入按 dtype 舍入（官方收到舍入值）。
    std::vector<unsigned char> wround, dyround;
    FillHost(&wround, cs.dtype, w_vals);
    FillHost(&dyround, cs.dtype, dy_vals);
    const std::vector<double> ref = RefDgrad(
        ReadHost(dyround, cs.dtype), ReadHost(wround, cs.dtype), {}, cs.g, 1.0,
        0.0);
    ExpectWithin(prod_vals, ref, *cs.tol, cs.name);
    EXPECT_EQ(product.backward_data_h.local(), 1ULL);
    EXPECT_EQ(product.backward_data_h.forward(), 0ULL);
  }

  // ── 拒绝面：algo 2（FFT，官方收 → 我们转发）/ β≠0（官方收 → 转发）─────────
  struct RejectCase {
    const char* name;
    int algo;
    double beta;
    int expect_reason;
  };
  const std::vector<RejectCase> rejects = {
      {"algo2_fft", kBwdDataAlgo2, 0.0, kRjAlgo},
      {"beta_nonzero", kBwdDataAlgo1, 0.5, kRjBeta},
  };
  const Geom g{2, 3, 5, 5, 4, 3, 3, 1, 1, 1, 1, 1, 1};
  for (const RejectCase& rj : rejects) {
    Fixtures fx;
    fx.off = &official;
    if (!fx.MakeHandle()) continue;
    const int p = OutSize(g.h, g.r, g.sh, g.ph, g.dh);
    const int q = OutSize(g.w, g.s, g.sw, g.pw, g.dw);
    const OcFilterDesc wd = fx.MakeFilter(kDataFloat, {g.k, g.c, g.r, g.s});
    const OcTensorDesc dyd = fx.MakeTensor(kDataFloat, {g.n, g.k, p, q});
    const OcTensorDesc dxd = fx.MakeTensor(kDataFloat, {g.n, g.c, g.h, g.w});
    const OcConvDesc cd = fx.MakeConv({g.ph, g.pw}, {g.sh, g.sw},
                                      {g.dh, g.dw});
    if (wd == nullptr || dyd == nullptr || dxd == nullptr || cd == nullptr)
      continue;
    const long long w_total = (long long)g.k * g.c * g.r * g.s;
    const long long dy_total = (long long)g.n * g.k * p * q;
    const long long dx_total = (long long)g.n * g.c * g.h * g.w;
    DeviceBuf dw, ddy, ddx;
    std::string error;
    if (!UploadPattern(PatternValues((size_t)w_total), kDataFloat, &dw, &error))
      continue;
    if (!UploadPattern(PatternValues((size_t)dy_total), kDataFloat, &ddy, &error))
      continue;
    if (!UploadPattern(PatternValues((size_t)dx_total), kDataFloat, &ddx, &error))
      continue;
    std::vector<unsigned char> one(4, 0), bh(4, 0);
    float f_one = 1.0f, f_beta = (float)rj.beta;
    std::memcpy(one.data(), &f_one, 4);
    std::memcpy(bh.data(), &f_beta, 4);

    product.reset();
    const int rc_off = official.backward_data(
        fx.handle, one.data(), wd, dw.ptr, dyd, ddy.ptr, cd, rj.algo, nullptr,
        0, bh.data(), dxd, ddx.ptr);
    const int rc_prod = product.backward_data(
        fx.handle, one.data(), wd, dw.ptr, dyd, ddy.ptr, cd, rj.algo, nullptr,
        0, bh.data(), dxd, ddx.ptr);
    SyncDefault();
    EXPECT_EQ(rc_prod, rc_off);
    EXPECT_EQ(product.backward_data_h.forward(), 1ULL);
    EXPECT_EQ(product.backward_data_h.local(), 0ULL);
    EXPECT_EQ(product.backward_data_h.reject(rj.expect_reason), 1ULL);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 8. cudnnConvolutionBackwardFilter（wgrad）数值：fp32 × {G1,G2,G3} × algo {0,1,3}
//    + fp16/bf16 × G1 × algo 1。产物 vs 官方 + vs CPU 参考 + 路由；
//    拒绝面：algo 2（FFT）/ algo 4（官方 3000）/ β≠0。
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnC1ConvLegacyBackwardFilterNumerics, FloatGeomsAlgoAndRejects) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) SKIP_TEST(kNotReadySkipReason);
  opencuda::kernel_test::Tolerance tol_f32, tol_f16, tol_bf16;
  if (!LoadConvTolerance("fp32", &tol_f32)) SKIP_TEST("缺 cudnn_conv fp32 档");
  if (!LoadConvTolerance("fp16", &tol_f16)) SKIP_TEST("缺 cudnn_conv fp16 档");
  if (!LoadConvTolerance("bf16", &tol_bf16)) SKIP_TEST("缺 cudnn_conv bf16 档");
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  struct Case {
    Geom g;
    int dtype;
    int algo;
    opencuda::kernel_test::Tolerance* tol;
    const char* name;
  };
  const std::vector<Case> cases = {
      {{2, 3, 5, 5, 4, 3, 3, 1, 1, 1, 1, 1, 1}, kDataFloat, kBwdFilterAlgo0,
       &tol_f32, "G1_a0"},
      {{2, 3, 5, 5, 4, 3, 3, 1, 1, 1, 1, 1, 1}, kDataFloat, kBwdFilterAlgo1,
       &tol_f32, "G1_a1"},
      {{2, 3, 5, 5, 4, 3, 3, 1, 1, 1, 1, 1, 1}, kDataFloat, kBwdFilterAlgo3,
       &tol_f32, "G1_a3"},
      {{2, 3, 4, 4, 2, 2, 2, 0, 0, 2, 2, 1, 1}, kDataFloat, kBwdFilterAlgo1,
       &tol_f32, "G2_a1"},
      {{1, 2, 6, 6, 3, 3, 3, 0, 0, 1, 1, 2, 2}, kDataFloat, kBwdFilterAlgo1,
       &tol_f32, "G3_a1_dil2"},
      {{2, 3, 5, 5, 4, 3, 3, 1, 1, 1, 1, 1, 1}, kDataHalf, kBwdFilterAlgo1,
       &tol_f16, "G1_a1_fp16"},
      {{2, 3, 5, 5, 4, 3, 3, 1, 1, 1, 1, 1, 1}, kDataBf16, kBwdFilterAlgo1,
       &tol_bf16, "G1_a1_bf16"},
  };

  for (const Case& cs : cases) {
    Fixtures fx;
    fx.off = &official;
    if (!fx.MakeHandle()) continue;
    const int p = OutSize(cs.g.h, cs.g.r, cs.g.sh, cs.g.ph, cs.g.dh);
    const int q = OutSize(cs.g.w, cs.g.s, cs.g.sw, cs.g.pw, cs.g.dw);
    // x=[N,C,H,W] · dy=[N,K,P,Q] · dw=[K,C,R,S]
    const OcTensorDesc xd =
        fx.MakeTensor(cs.dtype, {cs.g.n, cs.g.c, cs.g.h, cs.g.w});
    const OcTensorDesc dyd =
        fx.MakeTensor(cs.dtype, {cs.g.n, cs.g.k, p, q});
    const OcFilterDesc dwd =
        fx.MakeFilter(cs.dtype, {cs.g.k, cs.g.c, cs.g.r, cs.g.s});
    const OcConvDesc cd = fx.MakeConv({cs.g.ph, cs.g.pw}, {cs.g.sh, cs.g.sw},
                                      {cs.g.dh, cs.g.dw});
    if (xd == nullptr || dyd == nullptr || dwd == nullptr || cd == nullptr)
      continue;

    const long long x_total =
        (long long)cs.g.n * cs.g.c * cs.g.h * cs.g.w;
    const long long dy_total = (long long)cs.g.n * cs.g.k * p * q;
    const long long dw_total =
        (long long)cs.g.k * cs.g.c * cs.g.r * cs.g.s;
    const std::vector<double> x_vals = PatternValues((size_t)x_total);
    const std::vector<double> dy_vals = PatternValues((size_t)dy_total);
    const std::vector<double> dw_old = PatternValues((size_t)dw_total);
    DeviceBuf dx, ddy, ddw_off, ddw_prod;
    std::string error;
    if (!UploadPattern(x_vals, cs.dtype, &dx, &error)) continue;
    if (!UploadPattern(dy_vals, cs.dtype, &ddy, &error)) continue;
    if (!UploadPattern(dw_old, cs.dtype, &ddw_off, &error)) continue;
    if (!UploadPattern(dw_old, cs.dtype, &ddw_prod, &error)) continue;

    std::vector<unsigned char> one(4, 0), zero(4, 0);
    float f_one = 1.0f, f_zero = 0.0f;
    std::memcpy(one.data(), &f_one, 4);
    std::memcpy(zero.data(), &f_zero, 4);

    product.reset();
    const int rc_off = official.backward_filter(
        fx.handle, one.data(), xd, dx.ptr, dyd, ddy.ptr, cd, cs.algo, nullptr,
        0, zero.data(), dwd, ddw_off.ptr);
    const int rc_prod = product.backward_filter(
        fx.handle, one.data(), xd, dx.ptr, dyd, ddy.ptr, cd, cs.algo, nullptr,
        0, zero.data(), dwd, ddw_prod.ptr);
    SyncDefault();
    EXPECT_EQ(rc_off, kOcSuccess);
    EXPECT_EQ(rc_prod, kOcSuccess);
    if (rc_off != kOcSuccess || rc_prod != kOcSuccess) continue;

    const std::vector<double> off_vals = DownloadAsDouble(ddw_off, cs.dtype);
    const std::vector<double> prod_vals = DownloadAsDouble(ddw_prod, cs.dtype);
    ExpectWithin(prod_vals, off_vals, *cs.tol, cs.name);
    std::vector<unsigned char> xround, dyround;
    FillHost(&xround, cs.dtype, x_vals);
    FillHost(&dyround, cs.dtype, dy_vals);
    const std::vector<double> ref = RefWgrad(ReadHost(xround, cs.dtype),
                                             ReadHost(dyround, cs.dtype), {},
                                             cs.g, 1.0, 0.0);
    ExpectWithin(prod_vals, ref, *cs.tol, cs.name);
    EXPECT_EQ(product.backward_filter_h.local(), 1ULL);
    EXPECT_EQ(product.backward_filter_h.forward(), 0ULL);
  }

  // ── 拒绝面 ────────────────────────────────────────────────────────────────
  struct RejectCase {
    const char* name;
    int algo;
    double beta;
    int expect_reason;
  };
  const std::vector<RejectCase> rejects = {
      {"algo2_fft", kBwdFilterAlgo2, 0.0, kRjAlgo},
      {"algo4_winograd", 4, 0.0, kRjAlgo},  // 官方 3000 → 转发一致
      {"beta_nonzero", kBwdFilterAlgo1, 0.5, kRjBeta},
  };
  const Geom g{2, 3, 5, 5, 4, 3, 3, 1, 1, 1, 1, 1, 1};
  for (const RejectCase& rj : rejects) {
    Fixtures fx;
    fx.off = &official;
    if (!fx.MakeHandle()) continue;
    const int p = OutSize(g.h, g.r, g.sh, g.ph, g.dh);
    const int q = OutSize(g.w, g.s, g.sw, g.pw, g.dw);
    const OcTensorDesc xd = fx.MakeTensor(kDataFloat, {g.n, g.c, g.h, g.w});
    const OcTensorDesc dyd = fx.MakeTensor(kDataFloat, {g.n, g.k, p, q});
    const OcFilterDesc dwd = fx.MakeFilter(kDataFloat, {g.k, g.c, g.r, g.s});
    const OcConvDesc cd = fx.MakeConv({g.ph, g.pw}, {g.sh, g.sw},
                                      {g.dh, g.dw});
    if (xd == nullptr || dyd == nullptr || dwd == nullptr || cd == nullptr)
      continue;
    const long long x_total = (long long)g.n * g.c * g.h * g.w;
    const long long dy_total = (long long)g.n * g.k * p * q;
    const long long dw_total = (long long)g.k * g.c * g.r * g.s;
    DeviceBuf dx, ddy, ddw;
    std::string error;
    if (!UploadPattern(PatternValues((size_t)x_total), kDataFloat, &dx, &error))
      continue;
    if (!UploadPattern(PatternValues((size_t)dy_total), kDataFloat, &ddy, &error))
      continue;
    if (!UploadPattern(PatternValues((size_t)dw_total), kDataFloat, &ddw, &error))
      continue;
    std::vector<unsigned char> one(4, 0), bh(4, 0);
    float f_one = 1.0f, f_beta = (float)rj.beta;
    std::memcpy(one.data(), &f_one, 4);
    std::memcpy(bh.data(), &f_beta, 4);

    product.reset();
    const int rc_off = official.backward_filter(
        fx.handle, one.data(), xd, dx.ptr, dyd, ddy.ptr, cd, rj.algo, nullptr,
        0, bh.data(), dwd, ddw.ptr);
    const int rc_prod = product.backward_filter(
        fx.handle, one.data(), xd, dx.ptr, dyd, ddy.ptr, cd, rj.algo, nullptr,
        0, bh.data(), dwd, ddw.ptr);
    SyncDefault();
    EXPECT_EQ(rc_prod, rc_off);
    EXPECT_EQ(product.backward_filter_h.forward(), 1ULL);
    EXPECT_EQ(product.backward_filter_h.local(), 0ULL);
    EXPECT_EQ(product.backward_filter_h.reject(rj.expect_reason), 1ULL);
  }
}
