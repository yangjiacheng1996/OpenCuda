// OpenCuda · 单元测试 · cuDNN 批 C2c Normalization 新 API 族（SA-0145 ·
// T-cudnn-v1-c2c-normalization）
//
// 被测符号（3 个，src/libcudart/cudnn/cudnn_c2c_{inference,training,backward}.cc
// 的强定义）：
//   cudnnNormalizationForwardInference · cudnnNormalizationForwardTraining ·
//   cudnnNormalizationBackward
//
// ── 三层验证（与 test_cudnn_c2a_bntraining.cc 同构）──────────────────────────
//   1. **产物绑定**（CudnnC2cNormBinding）：3 符号 + 钩子在产物 .dynsym 里必须
//      STB_GLOBAL 强定义（不是弱桩）—— W→T 的直接验证。**文件级 ELF 解析**，
//      不需 dlopen / GPU / 改名副本 → 场景 A/B 都跑。
//   2. **数值差分**（逐符号族）：产物 vs 官方（models.cudnn_conv fp32 档）+
//      产物 vs 主机 double 参照（独立交叉 —— 双独立互证，各自独立正确）。
//      需 GPU + 改名副本。含 **EMA 多轮链式** 与 **saved-null 重算路径**。
//   3. **路由**（准入→本地钩子 Δ；退化/非准入→转发 + reason Δ + rc 与官方一致）。
//      需改名副本。**段错误路径（NULL handle/desc）严禁进测试**（§9.2.1 第 3 条
//      —— err 矩阵实证 inf/bwd 的 NULL handle/desc 官方段错误）。
//
// ── 场景 A/B 双验（红线 C）──────────────────────────────────────────────────────
//   场景 A（无 OPENCUDA_REAL_LIB_DIR、/opt/opencuda/cuda-real 不存在）：
//     绑定测试照跑；数值/路由测试**优雅 SKIP**（缺改名副本）。
//   场景 B：全套跑。
//
// ── 为什么声明要「转录」而不是 include <cudnn.h> ─────────────────────────────
//
// 单测目标 opencuda_unit_tests 的 include 路径**没有** cuDNN 头目录 → 本文件按
// 官方公开头文件抄录声明（AGENTS.md §7.2「引用官方头文件只复制声明」）。
// 出处：pip nvidia-cudnn-cu13 的官方头 cudnn_ops.h（cuDNN 9.24）。
// 数值改动 = 改变测试语义。
//
// ── 语义 grounding（SA-0145 探针钉死；全表 docs/reports/surface/SA-0145.md）──
//
//   * alpha/beta（含反向 4 标量）= **host float***（官方 CPU 侧读）；
//   * y = scale[k]*(x-mean[k])/sqrt(var[k]+eps)+bias[k]；k：PER_CHANNEL→c /
//     PER_ACTIVATION→c*H*W+h*W+w（stats 对 N 广播）；
//   * 训练：y 用 batch biased 统计；running = f*batch+(1-f)*old；run_var 走
//     **无偏** m/(m-1)；resultSaveInvVariance = **逆标准差** 1/sqrt(biased+eps)；
//   * 反向：savedInvVariance 按逆标准差消费；saved 双 NULL → 官方从 x 重算；
//     y/dz/normBiasData 不被消费（ops=0）；
//   * 融合面（normOps ≥ 1）官方本平台全 3000 → 只测/只准入 normOps=NORM(0)。

#include <cuda.h>
#include <cuda_runtime_api.h>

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
// 官方类型/数值转录（出处：cuDNN 官方公开头 cudnn_ops.h / cudnn_graph.h）
// ════════════════════════════════════════════════════════════════════════════
constexpr int kOcSuccess = 0;
constexpr int kOcBadParam = 2000;
constexpr int kOcNotSupported = 3000;

// cudnnDataType_t / cudnnNormMode_t / cudnnNormOps_t / cudnnNormAlgo_t
// （本文件用到的；枚举值出处 cudnn_ops.h 1774-1824 行）。
constexpr int kDataFloat = 0;
constexpr int kDataDouble = 1;
constexpr int kNormPerActivation = 0;
constexpr int kNormPerChannel = 1;
constexpr int kNormOpsNorm = 0;
constexpr int kNormAlgoStandard = 0;

constexpr char kCudnnSoname[] = "libcudnn.so.9";

const char* kNotReadySkipReason =
    "产物或官方改名副本未就绪（补救：① 先跑 tools/forward/prepare_real_libs.py "
    "准备改名副本；② 或 export OPENCUDA_REAL_LIB_DIR=<含改名副本的目录>）";

// ════════════════════════════════════════════════════════════════════════════
// 函数指针类型（参数/返回按官方声明转录；枚举用 int 承载 —— ABI 逐位一致。
// 参数个数/顺序逐字对照 cudnn_ops.h：Inf=21 / Trn=28 / Bwd=33。）
// ════════════════════════════════════════════════════════════════════════════
using InfFn = int (*)(void*, int, int, int, const void*, const void*,
                      const void*, const void*, const void*, const void*,
                      const void*, const void*, const void*, const void*,
                      const void*, const void*, const void*, const void*,
                      void*, double, int);
using TrnFn = int (*)(void*, int, int, int, const void*, const void*,
                      const void*, const void*, const void*, const void*,
                      const void*, double, const void*, void*, void*, double,
                      void*, void*, const void*, const void*, const void*,
                      const void*, void*, void*, size_t, void*, size_t, int);
using BwdFn = int (*)(void*, int, int, int, const void*, const void*,
                      const void*, const void*, const void*, const void*,
                      const void*, const void*, const void*, const void*,
                      const void*, void*, const void*, void*, const void*,
                      const void*, const void*, void*, void*, double,
                      const void*, const void*, const void*, const void*,
                      void*, size_t, void*, size_t, int);
using CreateHandleFn = int (*)(void**);
using DestroyHandleFn = int (*)(void*);
using CreateTensorFn = int (*)(void**);
using DestroyTensorFn = int (*)(void*);
using SetTensor4dFn = int (*)(void*, int, int, int, int, int, int);
using SetTensorNdFn = int (*)(void*, int, int, const int*, const int*);

// 钩子。
using CountFn = unsigned long long (*)(void);
using RejectCountFn = unsigned long long (*)(int);
using ResetFn = void (*)(void);
using SummaryFn = const char* (*)(int);

// 准入拒绝原因（与 cudnn_c2c_admit_stats.h 的枚举逐字对应 —— 只读转录；
// ⚠️ 顺序纪律：结构判据先于标量判据 —— c2a/c2c 判例）。
constexpr int kRjNullHandle = 0;
constexpr int kRjNullPointer = 1;
constexpr int kRjDescGetter = 2;
constexpr int kRjMode = 3;
constexpr int kRjNormOps = 4;
constexpr int kRjAlgo = 5;
constexpr int kRjDataType = 6;
constexpr int kRjRank = 7;
constexpr int kRjNonContiguous = 8;
constexpr int kRjShape = 9;
constexpr int kRjEpsilon = 10;
constexpr int kRjGroupCnt = 11;
constexpr int kRjAlphaBeta = 12;
constexpr int kRjFactor = 13;
constexpr int kRjSavePairing = 14;
constexpr int kRjLaunchNoContext = 15;
constexpr int kRjLaunchFail = 16;

// 符号 id（与实现侧枚举一致）。
constexpr int kSymInf = 0;
constexpr int kSymTrn = 1;
constexpr int kSymBwd = 2;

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
  const std::string path(buffer);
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
  InfFn inf = nullptr;
  TrnFn trn = nullptr;
  BwdFn bwd = nullptr;
  SymHooks inf_h, trn_h, bwd_h;
  ResetFn reset = nullptr;
  SummaryFn summary = nullptr;
  std::string path;

  bool Ready() const {
    return !path.empty() && inf && trn && bwd && reset && summary &&
           inf_h.Ready() && trn_h.Ready() && bwd_h.Ready();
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
  api.inf = reinterpret_cast<InfFn>(
      dlsym(handle, "cudnnNormalizationForwardInference"));
  api.trn = reinterpret_cast<TrnFn>(
      dlsym(handle, "cudnnNormalizationForwardTraining"));
  api.bwd = reinterpret_cast<BwdFn>(dlsym(handle, "cudnnNormalizationBackward"));
  api.reset = reinterpret_cast<ResetFn>(
      dlsym(handle, "opencuda_cudnn_c2c_admit_reset_stats"));
  api.summary = reinterpret_cast<SummaryFn>(
      dlsym(handle, "opencuda_cudnn_c2c_admit_reject_summary"));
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
  hooks(&api.inf_h, "opencuda_cudnn_c2c_inf");
  hooks(&api.trn_h, "opencuda_cudnn_c2c_trn");
  hooks(&api.bwd_h, "opencuda_cudnn_c2c_bwd");
  return api;
}

struct OfficialApi {
  InfFn inf = nullptr;
  TrnFn trn = nullptr;
  BwdFn bwd = nullptr;
  CreateHandleFn create = nullptr;
  DestroyHandleFn destroy = nullptr;
  CreateTensorFn create_tensor = nullptr;
  DestroyTensorFn destroy_tensor = nullptr;
  SetTensor4dFn set_tensor4d = nullptr;
  SetTensorNdFn set_tensor_nd = nullptr;
  void* handle = nullptr;

  bool Ready() const {
    return inf && trn && bwd && create && destroy && create_tensor &&
           destroy_tensor && set_tensor4d && set_tensor_nd;
  }
};

OfficialApi LoadOfficial() {
  OfficialApi api;
  api.inf = OfficialSym<InfFn>("cudnnNormalizationForwardInference");
  api.trn = OfficialSym<TrnFn>("cudnnNormalizationForwardTraining");
  api.bwd = OfficialSym<BwdFn>("cudnnNormalizationBackward");
  api.create = OfficialSym<CreateHandleFn>("cudnnCreate");
  api.destroy = OfficialSym<DestroyHandleFn>("cudnnDestroy");
  api.create_tensor =
      OfficialSym<CreateTensorFn>("cudnnCreateTensorDescriptor");
  api.destroy_tensor =
      OfficialSym<DestroyTensorFn>("cudnnDestroyTensorDescriptor");
  api.set_tensor4d =
      OfficialSym<SetTensor4dFn>("cudnnSetTensor4dDescriptor");
  api.set_tensor_nd =
      OfficialSym<SetTensorNdFn>("cudnnSetTensorNdDescriptor");
  if (!api.Ready()) {
    return api;
  }
  if (api.create(&api.handle) != 0) {
    api.handle = nullptr;
  }
  return api;
}

// desc RAII（官方 policy 对象；只经官方 API 建/毁 —— 不接管生命周期；
// destroy 按值传参 —— C2b 教训⑯）。
struct TensorDesc {
  void* d = nullptr;
  const OfficialApi* api = nullptr;
  bool Set4d(int format, int dtype, int n, int c, int h, int w) {
    if (api == nullptr || api->create_tensor(&d) != 0) return false;
    if (api->set_tensor4d(d, format, dtype, n, c, h, w) != 0) return false;
    return true;
  }
  bool SetNd(int dtype, int nb, const int* dims) {
    if (api == nullptr || api->create_tensor(&d) != 0) return false;
    int strides[8] = {};
    long long acc = 1;
    for (int i = nb - 1; i >= 0; --i) {
      strides[i] = static_cast<int>(acc);
      acc *= dims[i];
    }
    if (api->set_tensor_nd(d, dtype, nb, dims, strides) != 0) return false;
    return true;
  }
  ~TensorDesc() {
    if (d && api) api->destroy_tensor(d);  // 按值传参。
  }
};

// ════════════════════════════════════════════════════════════════════════════
// GPU 夹具 + 比较 + 确定性输入（与 c2a 测试同款）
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

// 确定性图案（探针同款 LCG —— 多槽不同值、无对称，纪律⑧⑨）。
std::vector<double> PatternX(size_t n, uint32_t seed) {
  std::vector<double> v(n);
  uint32_t s = seed;
  for (size_t i = 0; i < n; ++i) {
    s = s * 1664525u + 1013904223u;
    const double u = static_cast<double>(s >> 8) / 16777216.0;
    v[i] = -1.5 + 3.0 * u + 0.0001 * static_cast<double>(i % 97);
  }
  return v;
}

std::vector<double> PatternPositive(size_t n, float base, float step,
                                    uint32_t seed) {
  std::vector<double> v(n);
  uint32_t s = seed;
  for (size_t i = 0; i < n; ++i) {
    s = s * 1103515245u + 12345u;
    const double u = static_cast<double>(s >> 9) / 8388608.0;
    v[i] = base + step * static_cast<double>(i) + 0.05 * u;
  }
  return v;
}

std::vector<float> ToF32(const std::vector<double>& v) {
  std::vector<float> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = static_cast<float>(v[i]);
  return o;
}

struct CmpStats {
  size_t n = 0;
  size_t mismatch = 0;
  size_t byte_diff = 0;
  double max_abs = 0.0;
};

CmpStats CompareVec(const std::vector<double>& a,
                    const std::vector<double>& b, double rtol, double atol) {
  CmpStats s;
  s.n = std::min(a.size(), b.size());
  for (size_t i = 0; i < s.n; ++i) {
    if (std::isnan(a[i]) != std::isnan(b[i])) { ++s.mismatch; continue; }
    if (std::isnan(a[i])) continue;
    if (a[i] != b[i]) ++s.byte_diff;
    const double ad = std::fabs(a[i] - b[i]);
    if (ad > atol + rtol * std::fabs(b[i])) ++s.mismatch;
    if (ad > s.max_abs) s.max_abs = ad;
  }
  if (a.size() != b.size()) s.mismatch += a.size() - b.size();
  return s;
}

void ExpectWithin(const char* what, const std::vector<double>& a,
                  const std::vector<double>& b, double rtol, double atol) {
  const CmpStats s = CompareVec(a, b, rtol, atol);
  if (s.mismatch != 0) {
    std::fprintf(stderr,
                 "    [cmp] %s n=%zu mismatch=%zu byte_diff=%zu max_abs=%.6e\n",
                 what, s.n, s.mismatch, s.byte_diff, s.max_abs);
    ::opencuda::test::ReportFailure(__FILE__, __LINE__,
                                    std::string(what) + " mismatch=" +
                                        std::to_string(s.mismatch));
  }
}

// ════════════════════════════════════════════════════════════════════════════
// CPU 参照（host double；独立实现 —— 双独立互证的一条腿。
// 与探针参照同构但**独立转录**，防止「参照抄实现」的循环论证。）
// ════════════════════════════════════════════════════════════════════════════
constexpr int kN = 2, kC = 3, kH = 4, kW = 5;
constexpr int kHW = kH * kW;
constexpr size_t kTotal = (size_t)kN * kC * kHW;  // 120
constexpr double kEps = 1e-5;

// 前向参照（ops=0；mode 1=PER_CHANNEL k=c / 0=PER_ACTIVATION k=c*HW+hw）。
std::vector<double> NormFwdRef(const std::vector<double>& x,
                               const std::vector<double>& scale,
                               const std::vector<double>& bias,
                               const std::vector<double>& mean,
                               const std::vector<double>& var, double eps,
                               int mode) {
  std::vector<double> y(kTotal);
  for (size_t i = 0; i < kTotal; ++i) {
    const int hw = static_cast<int>(i % kHW);
    const int c = static_cast<int>((i / kHW) % kC);
    const int k = (mode == kNormPerChannel) ? c : (c * kHW + hw);
    const double centered = x[i] - mean[k];
    const double denom = std::sqrt(var[k] + eps);
    y[i] = scale[k] * (centered / denom) + bias[k];
  }
  return y;
}

struct TrainRef {
  std::vector<double> y, run_mean, run_var, save_mean, save_invstd;
};

// 训练参照：y 用 batch biased 统计；running = f*batch+(1-f)*old（run_var 走
// 无偏 m/(m-1)）；save_mean = batch mean；save_invstd = 1/sqrt(biased+eps)。
// （全部 SA-0145 探针对官方 mismatch=0 钉死 —— 见文件头 grounding。）
TrainRef NormTrainRef(const std::vector<double>& x,
                      const std::vector<double>& scale,
                      const std::vector<double>& bias,
                      const std::vector<double>& old_runm,
                      const std::vector<double>& old_runv, double factor,
                      double eps) {
  TrainRef out;
  const int m = kN * kHW;
  out.y.assign(kTotal, 0.0);
  out.run_mean.assign(kC, 0.0);
  out.run_var.assign(kC, 0.0);
  out.save_mean.assign(kC, 0.0);
  out.save_invstd.assign(kC, 0.0);
  for (int c = 0; c < kC; ++c) {
    double s = 0.0;
    for (int n = 0; n < kN; ++n)
      for (int hw = 0; hw < kHW; ++hw)
        s += x[(size_t)n * kC * kHW + (size_t)c * kHW + hw];
    const double mean = s / m;
    double sv = 0.0;
    for (int n = 0; n < kN; ++n)
      for (int hw = 0; hw < kHW; ++hw) {
        const double d = x[(size_t)n * kC * kHW + (size_t)c * kHW + hw] - mean;
        sv += d * d;
      }
    const double biased = sv / m;
    const double unbiased = biased * m / (m - 1);
    for (int n = 0; n < kN; ++n)
      for (int hw = 0; hw < kHW; ++hw) {
        const size_t i = (size_t)n * kC * kHW + (size_t)c * kHW + hw;
        out.y[i] = scale[c] * ((x[i] - mean) / std::sqrt(biased + eps)) +
                   bias[c];
      }
    out.run_mean[c] = factor * mean + (1.0 - factor) * old_runm[c];
    out.run_var[c] = factor * unbiased + (1.0 - factor) * old_runv[c];
    out.save_mean[c] = mean;
    out.save_invstd[c] = 1.0 / std::sqrt(biased + eps);
  }
  return out;
}

struct BwdRef {
  std::vector<double> dx, dscale, dbias;
};

// 反向参照（解析；saved_mean/saved_invstd 按逆标准差消费 —— 探针钉死）。
BwdRef NormBwdRef(const std::vector<double>& x,
                  const std::vector<double>& dy,
                  const std::vector<double>& scale,
                  const std::vector<double>& mean,
                  const std::vector<double>& invstd, double eps) {
  BwdRef r;
  const int m = kN * kHW;
  r.dx.assign(kTotal, 0.0);
  r.dscale.assign(kC, 0.0);
  r.dbias.assign(kC, 0.0);
  for (int c = 0; c < kC; ++c) {
    double s1 = 0.0, s2 = 0.0;
    for (int n = 0; n < kN; ++n)
      for (int hw = 0; hw < kHW; ++hw) {
        const size_t i = (size_t)n * kC * kHW + (size_t)c * kHW + hw;
        const double xhat = (x[i] - mean[c]) * invstd[c];
        s1 += dy[i] * xhat;
        s2 += dy[i];
      }
    r.dscale[c] = s1;
    r.dbias[c] = s2;
    const double g = scale[c] * invstd[c];
    for (int n = 0; n < kN; ++n)
      for (int hw = 0; hw < kHW; ++hw) {
        const size_t i = (size_t)n * kC * kHW + (size_t)c * kHW + hw;
        const double xhat = (x[i] - mean[c]) * invstd[c];
        r.dx[i] = g * (dy[i] - s2 / m - xhat * s1 / m);
      }
  }
  (void)eps;
  return r;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 测试 1：产物绑定（ELF 解析；场景 A/B 都跑）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnC2cNormBinding, StrongDefinitionsInProduct) {
  const std::string path = PickCudnnProductPath();
  if (path.empty()) SKIP_TEST("产物 libcudnn.so.9 不在可执行文件目录（先构建）");
  const char* syms[] = {
      "cudnnNormalizationForwardInference",
      "cudnnNormalizationForwardTraining",
      "cudnnNormalizationBackward",
  };
  for (const char* sym : syms) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        QueryDynamicSymbol(path, sym);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == SymbolBinding::kGlobal);
  }
  // 钩子：reset 全局钩子 + 3 符号 local_count 至少存在。
  const char* hooks[] = {
      "opencuda_cudnn_c2c_admit_reset_stats",
      "opencuda_cudnn_c2c_inf_local_count",
      "opencuda_cudnn_c2c_trn_local_count",
      "opencuda_cudnn_c2c_bwd_local_count",
  };
  for (const char* hook : hooks) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        QueryDynamicSymbol(path, hook);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == SymbolBinding::kGlobal);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 2：ForwardInference 数值（PER_CHANNEL / PER_ACTIVATION；场景 B）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnC2cInfNumerics, PerChannelVsOfficialAndRef) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  opencuda::kernel_test::Tolerance tol;
  if (!LoadConvTolerance("fp32", &tol)) SKIP_TEST("tolerance.json 缺 cudnn_conv fp32 档");
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  const std::vector<double> x = PatternX(kTotal, 12345u);
  const std::vector<double> scale = PatternPositive(kC, 0.8f, 0.15f, 777u);
  const std::vector<double> bias = PatternPositive(kC, 0.3f, 0.11f, 321u);
  const std::vector<double> mean = PatternPositive(kC, 0.5f, 0.2f, 888u);
  const std::vector<double> var = PatternPositive(kC, 1.0f, 0.3f, 999u);
  const std::vector<float> xb = ToF32(x), sb = ToF32(scale), bb = ToF32(bias),
                          mb = ToF32(mean), vb = ToF32(var);
  const float alpha = 1.0f, beta = 0.0f;

  TensorDesc xd{nullptr, &official}, yd{nullptr, &official},
      sbd{nullptr, &official}, mvd{nullptr, &official};
  ASSERT_TRUE(xd.Set4d(0, kDataFloat, kN, kC, kH, kW));
  ASSERT_TRUE(yd.Set4d(0, kDataFloat, kN, kC, kH, kW));
  ASSERT_TRUE(sbd.Set4d(0, kDataFloat, 1, kC, 1, 1));
  ASSERT_TRUE(mvd.Set4d(0, kDataFloat, 1, kC, 1, 1));

  std::string err;
  DeviceBuf XB, SB, BB, MB, VB, YP, YOFF;
  ASSERT_TRUE(UploadDevice(xb.data(), xb.size() * 4, &XB, &err));
  ASSERT_TRUE(UploadDevice(sb.data(), sb.size() * 4, &SB, &err));
  ASSERT_TRUE(UploadDevice(bb.data(), bb.size() * 4, &BB, &err));
  ASSERT_TRUE(UploadDevice(mb.data(), mb.size() * 4, &MB, &err));
  ASSERT_TRUE(UploadDevice(vb.data(), vb.size() * 4, &VB, &err));
  const std::vector<float> zero(kTotal, 0.0f);
  ASSERT_TRUE(UploadDevice(zero.data(), zero.size() * 4, &YP, &err));
  ASSERT_TRUE(UploadDevice(zero.data(), zero.size() * 4, &YOFF, &err));

  product.reset();
  const int rc_prod = product.inf(
      official.handle, kNormPerChannel, kNormOpsNorm, kNormAlgoStandard,
      &alpha, &beta, xd.d, XB.ptr, sbd.d, SB.ptr, BB.ptr, mvd.d, MB.ptr,
      VB.ptr, nullptr, nullptr, nullptr, yd.d, YP.ptr, kEps, 1);
  const int rc_off = official.inf(
      official.handle, kNormPerChannel, kNormOpsNorm, kNormAlgoStandard,
      &alpha, &beta, xd.d, XB.ptr, sbd.d, SB.ptr, BB.ptr, mvd.d, MB.ptr,
      VB.ptr, nullptr, nullptr, nullptr, yd.d, YOFF.ptr, kEps, 1);
  ASSERT_EQ(rc_prod, kOcSuccess);
  ASSERT_EQ(rc_off, kOcSuccess);
  SyncDefault();

  // 路由钩子：本地 +1、转发 0。
  EXPECT_EQ(product.inf_h.local(), 1ull);
  EXPECT_EQ(product.inf_h.forward(), 0ull);

  std::vector<float> yp(kTotal), yoff(kTotal);
  ASSERT_TRUE(DownloadDevice(YP, yp.data(), &err));
  ASSERT_TRUE(DownloadDevice(YOFF, yoff.data(), &err));
  std::vector<double> ypv(yp.begin(), yp.end()),
      yoffv(yoff.begin(), yoff.end());
  const std::vector<double> ref =
      NormFwdRef(x, scale, bias, mean, var, kEps, kNormPerChannel);
  // ① 产物 vs 官方（容差档内）。
  ExpectWithin("inf PC y prod-vs-official", ypv, yoffv, tol.rtol, tol.atol);
  // ② 产物 vs CPU 参照（独立腿）。
  ExpectWithin("inf PC y prod-vs-ref", ypv, ref, tol.rtol, tol.atol);
}

TEST(CudnnC2cInfNumerics, PerActivationVsOfficialAndRef) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  opencuda::kernel_test::Tolerance tol;
  if (!LoadConvTolerance("fp32", &tol)) SKIP_TEST("tolerance.json 缺 cudnn_conv fp32 档");
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  const size_t stats_n = (size_t)kC * kHW;  // 60
  const std::vector<double> x = PatternX(kTotal, 12345u);
  const std::vector<double> scale = PatternPositive(stats_n, 0.8f, 0.05f, 777u);
  const std::vector<double> bias = PatternPositive(stats_n, 0.3f, 0.04f, 321u);
  const std::vector<double> mean = PatternPositive(stats_n, 0.5f, 0.06f, 888u);
  const std::vector<double> var = PatternPositive(stats_n, 1.0f, 0.08f, 999u);
  const std::vector<float> xb = ToF32(x), sb = ToF32(scale), bb = ToF32(bias),
                          mb = ToF32(mean), vb = ToF32(var);
  const float alpha = 1.0f, beta = 0.0f;

  TensorDesc xd{nullptr, &official}, yd{nullptr, &official},
      sbd{nullptr, &official}, mvd{nullptr, &official};
  ASSERT_TRUE(xd.Set4d(0, kDataFloat, kN, kC, kH, kW));
  ASSERT_TRUE(yd.Set4d(0, kDataFloat, kN, kC, kH, kW));
  // PER_ACTIVATION：stats [1,C,H,W]（derive 探针钉死的布局）。
  ASSERT_TRUE(sbd.Set4d(0, kDataFloat, 1, kC, kH, kW));
  ASSERT_TRUE(mvd.Set4d(0, kDataFloat, 1, kC, kH, kW));

  std::string err;
  DeviceBuf XB, SB, BB, MB, VB, YP, YOFF;
  ASSERT_TRUE(UploadDevice(xb.data(), xb.size() * 4, &XB, &err));
  ASSERT_TRUE(UploadDevice(sb.data(), sb.size() * 4, &SB, &err));
  ASSERT_TRUE(UploadDevice(bb.data(), bb.size() * 4, &BB, &err));
  ASSERT_TRUE(UploadDevice(mb.data(), mb.size() * 4, &MB, &err));
  ASSERT_TRUE(UploadDevice(vb.data(), vb.size() * 4, &VB, &err));
  const std::vector<float> zero(kTotal, 0.0f);
  ASSERT_TRUE(UploadDevice(zero.data(), zero.size() * 4, &YP, &err));
  ASSERT_TRUE(UploadDevice(zero.data(), zero.size() * 4, &YOFF, &err));

  const int rc_prod = product.inf(
      official.handle, kNormPerActivation, kNormOpsNorm, kNormAlgoStandard,
      &alpha, &beta, xd.d, XB.ptr, sbd.d, SB.ptr, BB.ptr, mvd.d, MB.ptr,
      VB.ptr, nullptr, nullptr, nullptr, yd.d, YP.ptr, kEps, 1);
  const int rc_off = official.inf(
      official.handle, kNormPerActivation, kNormOpsNorm, kNormAlgoStandard,
      &alpha, &beta, xd.d, XB.ptr, sbd.d, SB.ptr, BB.ptr, mvd.d, MB.ptr,
      VB.ptr, nullptr, nullptr, nullptr, yd.d, YOFF.ptr, kEps, 1);
  ASSERT_EQ(rc_prod, kOcSuccess);
  ASSERT_EQ(rc_off, kOcSuccess);
  SyncDefault();

  std::vector<float> yp(kTotal), yoff(kTotal);
  ASSERT_TRUE(DownloadDevice(YP, yp.data(), &err));
  ASSERT_TRUE(DownloadDevice(YOFF, yoff.data(), &err));
  std::vector<double> ypv(yp.begin(), yp.end()),
      yoffv(yoff.begin(), yoff.end());
  // PER_ACTIVATION 参照：k = c*HW + hw（stats 对 N 广播）。
  std::vector<double> ref(kTotal);
  for (size_t i = 0; i < kTotal; ++i) {
    const int hw = static_cast<int>(i % kHW);
    const int c = static_cast<int>((i / kHW) % kC);
    const size_t k = (size_t)c * kHW + hw;
    const double centered = x[i] - mean[k];
    const double denom = std::sqrt(var[k] + kEps);
    ref[i] = scale[k] * (centered / denom) + bias[k];
  }
  ExpectWithin("inf PA y prod-vs-official", ypv, yoffv, tol.rtol, tol.atol);
  ExpectWithin("inf PA y prod-vs-ref", ypv, ref, tol.rtol, tol.atol);
}

TEST(CudnnC2cInfNumerics, InPlaceMatchesRef) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  opencuda::kernel_test::Tolerance tol;
  if (!LoadConvTolerance("fp32", &tol)) SKIP_TEST("tolerance.json 缺 cudnn_conv fp32 档");
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  // 原地（x==y 同缓冲）：官方 rc=0 值级对（extras 探针）；我们内核别名安全。
  const std::vector<double> x = PatternX(kTotal, 12345u);
  const std::vector<double> scale = PatternPositive(kC, 0.8f, 0.15f, 777u);
  const std::vector<double> bias = PatternPositive(kC, 0.3f, 0.11f, 321u);
  const std::vector<double> mean = PatternPositive(kC, 0.5f, 0.2f, 888u);
  const std::vector<double> var = PatternPositive(kC, 1.0f, 0.3f, 999u);
  const std::vector<float> xb = ToF32(x), sb = ToF32(scale), bb = ToF32(bias),
                          mb = ToF32(mean), vb = ToF32(var);
  const float alpha = 1.0f, beta = 0.0f;

  TensorDesc xd{nullptr, &official}, sbd{nullptr, &official},
      mvd{nullptr, &official};
  ASSERT_TRUE(xd.Set4d(0, kDataFloat, kN, kC, kH, kW));
  ASSERT_TRUE(sbd.Set4d(0, kDataFloat, 1, kC, 1, 1));
  ASSERT_TRUE(mvd.Set4d(0, kDataFloat, 1, kC, 1, 1));

  std::string err;
  DeviceBuf XB, SB, BB, MB, VB;
  ASSERT_TRUE(UploadDevice(xb.data(), xb.size() * 4, &XB, &err));
  ASSERT_TRUE(UploadDevice(sb.data(), sb.size() * 4, &SB, &err));
  ASSERT_TRUE(UploadDevice(bb.data(), bb.size() * 4, &BB, &err));
  ASSERT_TRUE(UploadDevice(mb.data(), mb.size() * 4, &MB, &err));
  ASSERT_TRUE(UploadDevice(vb.data(), vb.size() * 4, &VB, &err));

  const int rc = product.inf(official.handle, kNormPerChannel, kNormOpsNorm,
                             kNormAlgoStandard, &alpha, &beta, xd.d, XB.ptr,
                             sbd.d, SB.ptr, BB.ptr, mvd.d, MB.ptr, VB.ptr,
                             nullptr, nullptr, nullptr, xd.d, XB.ptr, kEps, 1);
  ASSERT_EQ(rc, kOcSuccess);
  SyncDefault();
  std::vector<float> y(kTotal);
  ASSERT_TRUE(DownloadDevice(XB, y.data(), &err));
  std::vector<double> yv(y.begin(), y.end());
  const std::vector<double> ref =
      NormFwdRef(x, scale, bias, mean, var, kEps, kNormPerChannel);
  ExpectWithin("inf inplace y prod-vs-ref", yv, ref, tol.rtol, tol.atol);
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 3：ForwardTraining 数值（vs 官方 + vs 参照 + EMA 链式；场景 B）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnC2cTrnNumerics, MatchesOfficialAndRefWithEmaChain) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  opencuda::kernel_test::Tolerance tol;
  if (!LoadConvTolerance("fp32", &tol)) SKIP_TEST("tolerance.json 缺 cudnn_conv fp32 档");
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  const std::vector<double> x = PatternX(kTotal, 12345u);
  const std::vector<double> scale = PatternPositive(kC, 0.8f, 0.15f, 777u);
  const std::vector<double> bias = PatternPositive(kC, 0.3f, 0.11f, 321u);
  const std::vector<double> old_runm = PatternPositive(kC, 0.25f, 0.1f, 111u);
  const std::vector<double> old_runv = PatternPositive(kC, 1.5f, 0.2f, 222u);
  const std::vector<float> xb = ToF32(x), sb = ToF32(scale), bb = ToF32(bias),
                          omb = ToF32(old_runm), ovb = ToF32(old_runv);
  const float alpha = 1.0f, beta = 0.0f;
  const double factor = 0.5;

  TensorDesc xd{nullptr, &official}, yd{nullptr, &official},
      sbd{nullptr, &official}, mvd{nullptr, &official};
  ASSERT_TRUE(xd.Set4d(0, kDataFloat, kN, kC, kH, kW));
  ASSERT_TRUE(yd.Set4d(0, kDataFloat, kN, kC, kH, kW));
  ASSERT_TRUE(sbd.Set4d(0, kDataFloat, 1, kC, 1, 1));
  ASSERT_TRUE(mvd.Set4d(0, kDataFloat, 1, kC, 1, 1));

  std::string err;
  DeviceBuf XB, SB, BB, YP, YOFF, RMP, RVP, SMP, SVP, RMO, RVO, SMO, SVO;
  ASSERT_TRUE(UploadDevice(xb.data(), xb.size() * 4, &XB, &err));
  ASSERT_TRUE(UploadDevice(sb.data(), sb.size() * 4, &SB, &err));
  ASSERT_TRUE(UploadDevice(bb.data(), bb.size() * 4, &BB, &err));
  const std::vector<float> zero_y(kTotal, 0.0f), zero_c(kC, 0.0f);
  ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &YP, &err));
  ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &YOFF, &err));
  ASSERT_TRUE(UploadDevice(omb.data(), omb.size() * 4, &RMP, &err));
  ASSERT_TRUE(UploadDevice(ovb.data(), ovb.size() * 4, &RVP, &err));
  ASSERT_TRUE(UploadDevice(omb.data(), omb.size() * 4, &RMO, &err));
  ASSERT_TRUE(UploadDevice(ovb.data(), ovb.size() * 4, &RVO, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &SMP, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &SVP, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &SMO, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &SVO, &err));

  product.reset();
  // 第 1 轮。
  const int rc_prod = product.trn(
      official.handle, kNormPerChannel, kNormOpsNorm, kNormAlgoStandard,
      &alpha, &beta, xd.d, XB.ptr, sbd.d, SB.ptr, BB.ptr, factor, mvd.d,
      RMP.ptr, RVP.ptr, kEps, SMP.ptr, SVP.ptr, nullptr, nullptr, nullptr,
      yd.d, YP.ptr, nullptr, 0, nullptr, 0, 1);
  const int rc_off = official.trn(
      official.handle, kNormPerChannel, kNormOpsNorm, kNormAlgoStandard,
      &alpha, &beta, xd.d, XB.ptr, sbd.d, SB.ptr, BB.ptr, factor, mvd.d,
      RMO.ptr, RVO.ptr, kEps, SMO.ptr, SVO.ptr, nullptr, nullptr, nullptr,
      yd.d, YOFF.ptr, nullptr, 0, nullptr, 0, 1);
  ASSERT_EQ(rc_prod, kOcSuccess);
  ASSERT_EQ(rc_off, kOcSuccess);
  SyncDefault();
  EXPECT_EQ(product.trn_h.local(), 1ull);
  EXPECT_EQ(product.trn_h.forward(), 0ull);

  std::vector<float> yp(kTotal), yoff(kTotal), rmp(kC), rvp(kC),
      rmo(kC), rvo(kC), smp(kC), svp(kC), smo(kC), svo(kC);
  ASSERT_TRUE(DownloadDevice(YP, yp.data(), &err));
  ASSERT_TRUE(DownloadDevice(YOFF, yoff.data(), &err));
  ASSERT_TRUE(DownloadDevice(RMP, rmp.data(), &err));
  ASSERT_TRUE(DownloadDevice(RVP, rvp.data(), &err));
  ASSERT_TRUE(DownloadDevice(RMO, rmo.data(), &err));
  ASSERT_TRUE(DownloadDevice(RVO, rvo.data(), &err));
  ASSERT_TRUE(DownloadDevice(SMP, smp.data(), &err));
  ASSERT_TRUE(DownloadDevice(SVP, svp.data(), &err));
  ASSERT_TRUE(DownloadDevice(SMO, smo.data(), &err));
  ASSERT_TRUE(DownloadDevice(SVO, svo.data(), &err));

  std::vector<double> ypv(yp.begin(), yp.end()),
      yoffv(yoff.begin(), yoff.end()), rmpv(rmp.begin(), rmp.end()),
      rvpv(rvp.begin(), rvp.end()), rmov(rmo.begin(), rmo.end()),
      rvov(rvo.begin(), rvo.end()), smpv(smp.begin(), smp.end()),
      svpv(svp.begin(), svp.end()), smov(smo.begin(), smo.end()),
      svov(svo.begin(), svo.end());
  const TrainRef tr = NormTrainRef(x, scale, bias, old_runm, old_runv, factor,
                                   kEps);
  // ① 产物 vs 官方。
  ExpectWithin("trn y prod-vs-official", ypv, yoffv, tol.rtol, tol.atol);
  ExpectWithin("trn runm prod-vs-official", rmpv, rmov, tol.rtol, tol.atol);
  ExpectWithin("trn runv prod-vs-official", rvpv, rvov, tol.rtol, tol.atol);
  ExpectWithin("trn savem prod-vs-official", smpv, smov, tol.rtol, tol.atol);
  ExpectWithin("trn savev prod-vs-official", svpv, svov, tol.rtol, tol.atol);
  // ② 产物 vs CPU 参照（独立腿；running 无偏 + save=逆标准差判例）。
  ExpectWithin("trn y prod-vs-ref", ypv, tr.y, tol.rtol, tol.atol);
  ExpectWithin("trn runm prod-vs-ref", rmpv, tr.run_mean, tol.rtol, tol.atol);
  ExpectWithin("trn runv prod-vs-ref", rvpv, tr.run_var, tol.rtol, tol.atol);
  ExpectWithin("trn savem prod-vs-ref", smpv, tr.save_mean, tol.rtol, tol.atol);
  ExpectWithin("trn savev prod-vs-ref", svpv, tr.save_invstd, tol.rtol,
               tol.atol);

  // ③ 第 2 轮链式（running 从第 1 轮输出续；纪律⑤⑥：重传输入）。
  const std::vector<double> x2 = PatternX(kTotal, 54321u);
  const std::vector<float> x2b = ToF32(x2);
  ASSERT_TRUE(UploadDevice(x2b.data(), x2b.size() * 4, &XB, &err));
  const double factor2 = 0.9;
  const int rc_prod2 = product.trn(
      official.handle, kNormPerChannel, kNormOpsNorm, kNormAlgoStandard,
      &alpha, &beta, xd.d, XB.ptr, sbd.d, SB.ptr, BB.ptr, factor2, mvd.d,
      RMP.ptr, RVP.ptr, kEps, SMP.ptr, SVP.ptr, nullptr, nullptr, nullptr,
      yd.d, YP.ptr, nullptr, 0, nullptr, 0, 1);
  const int rc_off2 = official.trn(
      official.handle, kNormPerChannel, kNormOpsNorm, kNormAlgoStandard,
      &alpha, &beta, xd.d, XB.ptr, sbd.d, SB.ptr, BB.ptr, factor2, mvd.d,
      RMO.ptr, RVO.ptr, kEps, SMO.ptr, SVO.ptr, nullptr, nullptr, nullptr,
      yd.d, YOFF.ptr, nullptr, 0, nullptr, 0, 1);
  ASSERT_EQ(rc_prod2, kOcSuccess);
  ASSERT_EQ(rc_off2, kOcSuccess);
  SyncDefault();
  std::vector<float> yp2(kTotal), yoff2(kTotal), rmp2(kC), rvp2(kC),
      rmo2(kC), rvo2(kC);
  ASSERT_TRUE(DownloadDevice(YP, yp2.data(), &err));
  ASSERT_TRUE(DownloadDevice(YOFF, yoff2.data(), &err));
  ASSERT_TRUE(DownloadDevice(RMP, rmp2.data(), &err));
  ASSERT_TRUE(DownloadDevice(RVP, rvp2.data(), &err));
  ASSERT_TRUE(DownloadDevice(RMO, rmo2.data(), &err));
  ASSERT_TRUE(DownloadDevice(RVO, rvo2.data(), &err));
  std::vector<double> ypv2(yp2.begin(), yp2.end()),
      yoffv2(yoff2.begin(), yoff2.end()), rmpv2(rmp2.begin(), rmp2.end()),
      rvpv2(rvp2.begin(), rvp2.end()), rmov2(rmo2.begin(), rmo2.end()),
      rvov2(rvo2.begin(), rvo2.end());
  // 链式参照：以第 1 轮**官方输出**的 running 为输入（两侧同输入 → 可比）。
  const TrainRef tr2 = NormTrainRef(x2, scale, bias, rmov, rvov, factor2,
                                    kEps);
  ExpectWithin("trn r2 y prod-vs-official", ypv2, yoffv2, tol.rtol, tol.atol);
  ExpectWithin("trn r2 y prod-vs-ref", ypv2, tr2.y, tol.rtol, tol.atol);
  ExpectWithin("trn r2 runm prod-vs-ref", rmpv2, tr2.run_mean, tol.rtol,
               tol.atol);
  ExpectWithin("trn r2 runv prod-vs-ref", rvpv2, tr2.run_var, tol.rtol,
               tol.atol);
}

TEST(CudnnC2cTrnNumerics, SaveBothNullAccepted) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  opencuda::kernel_test::Tolerance tol;
  if (!LoadConvTolerance("fp32", &tol)) SKIP_TEST("tolerance.json 缺 cudnn_conv fp32 档");
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  // save 双 NULL：官方 rc=0 容忍不写（trn 探针）；我们 finalize save 可空。
  const std::vector<double> x = PatternX(kTotal, 12345u);
  const std::vector<double> scale = PatternPositive(kC, 0.8f, 0.15f, 777u);
  const std::vector<double> bias = PatternPositive(kC, 0.3f, 0.11f, 321u);
  const std::vector<double> old_runm = PatternPositive(kC, 0.25f, 0.1f, 111u);
  const std::vector<double> old_runv = PatternPositive(kC, 1.5f, 0.2f, 222u);
  const std::vector<float> xb = ToF32(x), sb = ToF32(scale), bb = ToF32(bias),
                          omb = ToF32(old_runm), ovb = ToF32(old_runv);
  const float alpha = 1.0f, beta = 0.0f;

  TensorDesc xd{nullptr, &official}, yd{nullptr, &official},
      sbd{nullptr, &official}, mvd{nullptr, &official};
  ASSERT_TRUE(xd.Set4d(0, kDataFloat, kN, kC, kH, kW));
  ASSERT_TRUE(yd.Set4d(0, kDataFloat, kN, kC, kH, kW));
  ASSERT_TRUE(sbd.Set4d(0, kDataFloat, 1, kC, 1, 1));
  ASSERT_TRUE(mvd.Set4d(0, kDataFloat, 1, kC, 1, 1));

  std::string err;
  DeviceBuf XB, SB, BB, YP, RMP, RVP;
  ASSERT_TRUE(UploadDevice(xb.data(), xb.size() * 4, &XB, &err));
  ASSERT_TRUE(UploadDevice(sb.data(), sb.size() * 4, &SB, &err));
  ASSERT_TRUE(UploadDevice(bb.data(), bb.size() * 4, &BB, &err));
  const std::vector<float> zero_y(kTotal, 0.0f);
  ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &YP, &err));
  ASSERT_TRUE(UploadDevice(omb.data(), omb.size() * 4, &RMP, &err));
  ASSERT_TRUE(UploadDevice(ovb.data(), ovb.size() * 4, &RVP, &err));

  const int rc = product.trn(
      official.handle, kNormPerChannel, kNormOpsNorm, kNormAlgoStandard,
      &alpha, &beta, xd.d, XB.ptr, sbd.d, SB.ptr, BB.ptr, 0.5, mvd.d, RMP.ptr,
      RVP.ptr, kEps, nullptr, nullptr, nullptr, nullptr, nullptr, yd.d,
      YP.ptr, nullptr, 0, nullptr, 0, 1);
  ASSERT_EQ(rc, kOcSuccess);
  SyncDefault();
  std::vector<float> yp(kTotal);
  ASSERT_TRUE(DownloadDevice(YP, yp.data(), &err));
  std::vector<double> ypv(yp.begin(), yp.end());
  const TrainRef tr = NormTrainRef(x, scale, bias, old_runm, old_runv, 0.5,
                                   kEps);
  ExpectWithin("trn savnull y prod-vs-ref", ypv, tr.y, tol.rtol, tol.atol);
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 4：Backward 数值（saved + 重算路径 + y 不消费；场景 B）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnC2cBwdNumerics, SavedAndRecomputeMatchOfficialAndRef) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  opencuda::kernel_test::Tolerance tol;
  if (!LoadConvTolerance("fp32", &tol)) SKIP_TEST("tolerance.json 缺 cudnn_conv fp32 档");
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  const std::vector<double> x = PatternX(kTotal, 12345u);
  const std::vector<double> dy = PatternX(kTotal, 13579u);
  const std::vector<double> scale = PatternPositive(kC, 0.8f, 0.15f, 777u);
  const std::vector<double> bias = PatternPositive(kC, 0.3f, 0.11f, 321u);
  const std::vector<double> old_runm = PatternPositive(kC, 0.25f, 0.1f, 111u);
  const std::vector<double> old_runv = PatternPositive(kC, 1.5f, 0.2f, 222u);
  const std::vector<float> xb = ToF32(x), dyb = ToF32(dy), sb = ToF32(scale),
                          bb = ToF32(bias), omb = ToF32(old_runm),
                          ovb = ToF32(old_runv);
  const float alpha = 1.0f, beta = 0.0f;

  TensorDesc xd{nullptr, &official}, yd{nullptr, &official},
      sbd{nullptr, &official}, mvd{nullptr, &official};
  ASSERT_TRUE(xd.Set4d(0, kDataFloat, kN, kC, kH, kW));
  ASSERT_TRUE(yd.Set4d(0, kDataFloat, kN, kC, kH, kW));
  ASSERT_TRUE(sbd.Set4d(0, kDataFloat, 1, kC, 1, 1));
  ASSERT_TRUE(mvd.Set4d(0, kDataFloat, 1, kC, 1, 1));

  std::string err;
  DeviceBuf XB, YB, SB, BB, DYB, RMP, RVP, SMP, SVP;
  ASSERT_TRUE(UploadDevice(xb.data(), xb.size() * 4, &XB, &err));
  ASSERT_TRUE(UploadDevice(dyb.data(), dyb.size() * 4, &DYB, &err));
  ASSERT_TRUE(UploadDevice(sb.data(), sb.size() * 4, &SB, &err));
  ASSERT_TRUE(UploadDevice(bb.data(), bb.size() * 4, &BB, &err));
  ASSERT_TRUE(UploadDevice(omb.data(), omb.size() * 4, &RMP, &err));
  ASSERT_TRUE(UploadDevice(ovb.data(), ovb.size() * 4, &RVP, &err));
  const std::vector<float> zero_y(kTotal, 0.0f), zero_c(kC, 0.0f);
  DeviceBuf YP, YOFF;
  ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &YP, &err));
  ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &YOFF, &err));
  // save 缓冲（前向写 → 反向读）。
  DeviceBuf SMP_P, SVP_P, SMP_O, SVO_O;
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &SMP_P, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &SVP_P, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &SMP_O, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &SVO_O, &err));

  // 第 1 步：两侧各做训练前向拿 save（同输入同 factor → save 应一致）。
  const int rc_trn_p = product.trn(
      official.handle, kNormPerChannel, kNormOpsNorm, kNormAlgoStandard,
      &alpha, &beta, xd.d, XB.ptr, sbd.d, SB.ptr, BB.ptr, 0.5, mvd.d, RMP.ptr,
      RVP.ptr, kEps, SMP_P.ptr, SVP_P.ptr, nullptr, nullptr, nullptr, yd.d,
      YP.ptr, nullptr, 0, nullptr, 0, 1);
  const int rc_trn_o = official.trn(
      official.handle, kNormPerChannel, kNormOpsNorm, kNormAlgoStandard,
      &alpha, &beta, xd.d, XB.ptr, sbd.d, SB.ptr, BB.ptr, 0.5, mvd.d, RMP.ptr,
      RVP.ptr, kEps, SMP_O.ptr, SVO_O.ptr, nullptr, nullptr, nullptr, yd.d,
      YOFF.ptr, nullptr, 0, nullptr, 0, 1);
  ASSERT_EQ(rc_trn_p, kOcSuccess);
  ASSERT_EQ(rc_trn_o, kOcSuccess);
  SyncDefault();

  // 第 2 步：反向（saved 路径）。dx/dscale/dbias 三输出各自独立缓冲。
  DeviceBuf DXP, DSC_P, DBI_P, DXO, DSC_O, DBI_O;
  ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &DXP, &err));
  ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &DXO, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &DSC_P, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &DSC_O, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &DBI_P, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &DBI_O, &err));

  product.reset();
  const int rc_p = product.bwd(
      official.handle, kNormPerChannel, kNormOpsNorm, kNormAlgoStandard,
      &alpha, &beta, &alpha, &beta, xd.d, XB.ptr, yd.d, YP.ptr, xd.d, DYB.ptr,
      nullptr, nullptr, xd.d, DXP.ptr, sbd.d, SB.ptr, BB.ptr, DSC_P.ptr,
      DBI_P.ptr, kEps, mvd.d, SMP_P.ptr, SVP_P.ptr, nullptr, nullptr, 0,
      nullptr, 0, 1);
  const int rc_o = official.bwd(
      official.handle, kNormPerChannel, kNormOpsNorm, kNormAlgoStandard,
      &alpha, &beta, &alpha, &beta, xd.d, XB.ptr, yd.d, YOFF.ptr, xd.d,
      DYB.ptr, nullptr, nullptr, xd.d, DXO.ptr, sbd.d, SB.ptr, BB.ptr,
      DSC_O.ptr, DBI_O.ptr, kEps, mvd.d, SMP_O.ptr, SVO_O.ptr, nullptr,
      nullptr, 0, nullptr, 0, 1);
  ASSERT_EQ(rc_p, kOcSuccess);
  ASSERT_EQ(rc_o, kOcSuccess);
  SyncDefault();
  EXPECT_EQ(product.bwd_h.local(), 1ull);
  EXPECT_EQ(product.bwd_h.forward(), 0ull);

  std::vector<float> dxp(kTotal), dxo(kTotal), dscp(kC), dso(kC), dbip(kC),
      dbo(kC);
  ASSERT_TRUE(DownloadDevice(DXP, dxp.data(), &err));
  ASSERT_TRUE(DownloadDevice(DXO, dxo.data(), &err));
  ASSERT_TRUE(DownloadDevice(DSC_P, dscp.data(), &err));
  ASSERT_TRUE(DownloadDevice(DSC_O, dso.data(), &err));
  ASSERT_TRUE(DownloadDevice(DBI_P, dbip.data(), &err));
  ASSERT_TRUE(DownloadDevice(DBI_O, dbo.data(), &err));
  std::vector<double> dxpv(dxp.begin(), dxp.end()),
      dxov(dxo.begin(), dxo.end()), dscp_v(dscp.begin(), dscp.end()),
      dso_v(dso.begin(), dso.end()), dbip_v(dbip.begin(), dbip.end()),
      dbo_v(dbo.begin(), dbo.end());
  // 解析参照（用**官方写出的** save 张量 —— 消费约定闭环）。
  std::vector<float> smv(kC), svv(kC);
  ASSERT_TRUE(DownloadDevice(SMP_O, smv.data(), &err));
  ASSERT_TRUE(DownloadDevice(SVO_O, svv.data(), &err));
  std::vector<double> smv_d(smv.begin(), smv.end()),
      svv_d(svv.begin(), svv.end());
  const BwdRef bref = NormBwdRef(x, dy, scale, smv_d, svv_d, kEps);
  ExpectWithin("bwd dx prod-vs-official", dxpv, dxov, tol.rtol, tol.atol);
  ExpectWithin("bwd dx prod-vs-ref", dxpv, bref.dx, tol.rtol, tol.atol);
  ExpectWithin("bwd dscale prod-vs-official", dscp_v, dso_v, tol.rtol,
               tol.atol);
  ExpectWithin("bwd dscale prod-vs-ref", dscp_v, bref.dscale, tol.rtol,
               tol.atol);
  ExpectWithin("bwd dbias prod-vs-official", dbip_v, dbo_v, tol.rtol,
               tol.atol);
  ExpectWithin("bwd dbias prod-vs-ref", dbip_v, bref.dbias, tol.rtol,
               tol.atol);

  // 第 3 步：saved 双 NULL → 官方从 x 重算（bwd_savednull 探针闭环）。
  DeviceBuf DXN, DSCN, DBIN;
  ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &DXN, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &DSCN, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &DBIN, &err));
  const int rc_pn = product.bwd(
      official.handle, kNormPerChannel, kNormOpsNorm, kNormAlgoStandard,
      &alpha, &beta, &alpha, &beta, xd.d, XB.ptr, yd.d, YP.ptr, xd.d, DYB.ptr,
      nullptr, nullptr, xd.d, DXN.ptr, sbd.d, SB.ptr, BB.ptr, DSCN.ptr,
      DBIN.ptr, kEps, mvd.d, nullptr, nullptr, nullptr, nullptr, 0, nullptr,
      0, 1);
  ASSERT_EQ(rc_pn, kOcSuccess);
  SyncDefault();
  std::vector<float> dxn(kTotal);
  ASSERT_TRUE(DownloadDevice(DXN, dxn.data(), &err));
  std::vector<double> dxnv(dxn.begin(), dxn.end());
  // 重算参照：batch 统计（biased）→ invstd → 同一解析式。
  {
    const TrainRef tr = NormTrainRef(x, scale, bias, old_runm, old_runv, 0.5,
                                     kEps);
    const BwdRef ref2 =
        NormBwdRef(x, dy, scale, tr.save_mean, tr.save_invstd, kEps);
    ExpectWithin("bwd savednull dx prod-vs-ref", dxnv, ref2.dx, tol.rtol,
                 tol.atol);
  }
}

TEST(CudnnC2cBwdNumerics, YGarbageInvariant) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  opencuda::kernel_test::Tolerance tol;
  if (!LoadConvTolerance("fp32", &tol)) SKIP_TEST("tolerance.json 缺 cudnn_conv fp32 档");
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  // yData 不被消费（bwd_ygarbage 探针：官方 dx 逐位一致）→ 产物侧同判据：
  // 垃圾 y 与正确 y 的 dx 必须一致（我们内核不读 y —— 复用 C2a 反向内核）。
  const std::vector<double> x = PatternX(kTotal, 12345u);
  const std::vector<double> dy = PatternX(kTotal, 13579u);
  const std::vector<double> scale = PatternPositive(kC, 0.8f, 0.15f, 777u);
  const std::vector<double> bias = PatternPositive(kC, 0.3f, 0.11f, 321u);
  const std::vector<double> old_runm = PatternPositive(kC, 0.25f, 0.1f, 111u);
  const std::vector<double> old_runv = PatternPositive(kC, 1.5f, 0.2f, 222u);
  const std::vector<float> xb = ToF32(x), dyb = ToF32(dy), sb = ToF32(scale),
                          bb = ToF32(bias), omb = ToF32(old_runm),
                          ovb = ToF32(old_runv);
  const float alpha = 1.0f, beta = 0.0f;

  TensorDesc xd{nullptr, &official}, yd{nullptr, &official},
      sbd{nullptr, &official}, mvd{nullptr, &official};
  ASSERT_TRUE(xd.Set4d(0, kDataFloat, kN, kC, kH, kW));
  ASSERT_TRUE(yd.Set4d(0, kDataFloat, kN, kC, kH, kW));
  ASSERT_TRUE(sbd.Set4d(0, kDataFloat, 1, kC, 1, 1));
  ASSERT_TRUE(mvd.Set4d(0, kDataFloat, 1, kC, 1, 1));

  std::string err;
  DeviceBuf XB, SB, BB, DYB, RMP, RVP, SMP, SVP, YB, DX1, DX2, DSC1, DSC2,
      DBI1, DBI2;
  ASSERT_TRUE(UploadDevice(xb.data(), xb.size() * 4, &XB, &err));
  ASSERT_TRUE(UploadDevice(dyb.data(), dyb.size() * 4, &DYB, &err));
  ASSERT_TRUE(UploadDevice(sb.data(), sb.size() * 4, &SB, &err));
  ASSERT_TRUE(UploadDevice(bb.data(), bb.size() * 4, &BB, &err));
  ASSERT_TRUE(UploadDevice(omb.data(), omb.size() * 4, &RMP, &err));
  ASSERT_TRUE(UploadDevice(ovb.data(), ovb.size() * 4, &RVP, &err));
  const std::vector<float> zero_y(kTotal, 0.0f), zero_c(kC, 0.0f);
  // ⚠️ YB 必须先上传（第一版漏了 → yData=NULL → 官方 2000，与 err 矩阵
  // trn null_y 一致 —— 测试抓出的自 bug）。
  ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &YB, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &SMP, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &SVP, &err));
  // 前向（拿 save + y）。
  const int rc_trn = product.trn(
      official.handle, kNormPerChannel, kNormOpsNorm, kNormAlgoStandard,
      &alpha, &beta, xd.d, XB.ptr, sbd.d, SB.ptr, BB.ptr, 0.5, mvd.d, RMP.ptr,
      RVP.ptr, kEps, SMP.ptr, SVP.ptr, nullptr, nullptr, nullptr, yd.d, YB.ptr,
      nullptr, 0, nullptr, 0, 1);
  ASSERT_EQ(rc_trn, kOcSuccess);
  SyncDefault();
  ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &DX1, &err));
  ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &DX2, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &DSC1, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &DSC2, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &DBI1, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &DBI2, &err));
  // 反向 ①：正确 y。
  const int rc1 = product.bwd(
      official.handle, kNormPerChannel, kNormOpsNorm, kNormAlgoStandard,
      &alpha, &beta, &alpha, &beta, xd.d, XB.ptr, yd.d, YB.ptr, xd.d, DYB.ptr,
      nullptr, nullptr, xd.d, DX1.ptr, sbd.d, SB.ptr, BB.ptr, DSC1.ptr,
      DBI1.ptr, kEps, mvd.d, SMP.ptr, SVP.ptr, nullptr, nullptr, 0, nullptr,
      0, 1);
  // 反向 ②：垃圾 y（999）。
  const std::vector<float> garbage(kTotal, 999.0f);
  ASSERT_TRUE(UploadDevice(garbage.data(), garbage.size() * 4, &YB, &err));
  const int rc2 = product.bwd(
      official.handle, kNormPerChannel, kNormOpsNorm, kNormAlgoStandard,
      &alpha, &beta, &alpha, &beta, xd.d, XB.ptr, yd.d, YB.ptr, xd.d, DYB.ptr,
      nullptr, nullptr, xd.d, DX2.ptr, sbd.d, SB.ptr, BB.ptr, DSC2.ptr,
      DBI2.ptr, kEps, mvd.d, SMP.ptr, SVP.ptr, nullptr, nullptr, 0, nullptr,
      0, 1);
  ASSERT_EQ(rc1, kOcSuccess);
  ASSERT_EQ(rc2, kOcSuccess);
  SyncDefault();
  std::vector<float> dx1(kTotal), dx2(kTotal);
  ASSERT_TRUE(DownloadDevice(DX1, dx1.data(), &err));
  ASSERT_TRUE(DownloadDevice(DX2, dx2.data(), &err));
  size_t bit_diff = 0;
  for (size_t i = 0; i < kTotal; ++i) {
    if (dx1[i] != dx2[i]) ++bit_diff;
  }
  EXPECT_EQ(bit_diff, 0u);  // 逐位一致 → y 确实不被消费。
  (void)tol;
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 5：路由（准入→本地；非准入→转发 + reason + rc 与官方一致；场景 B）
//
// ⚠️ 段错误路径（NULL handle / NULL desc —— inf/bwd 官方段错误，err 矩阵实证）
//    **严禁进测试**（§9.2.1 第 3 条）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnC2cRouting, AdmitLocalAndRejectForward) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  const std::vector<double> x = PatternX(kTotal, 12345u);
  const std::vector<double> scale = PatternPositive(kC, 0.8f, 0.15f, 777u);
  const std::vector<double> bias = PatternPositive(kC, 0.3f, 0.11f, 321u);
  const std::vector<double> mean = PatternPositive(kC, 0.5f, 0.2f, 888u);
  const std::vector<double> var = PatternPositive(kC, 1.0f, 0.3f, 999u);
  const std::vector<float> xb = ToF32(x), sb = ToF32(scale), bb = ToF32(bias),
                          mb = ToF32(mean), vb = ToF32(var);
  const float alpha = 1.0f, beta = 0.0f;
  const std::vector<float> zero(kTotal, 0.0f), zero_c(kC, 0.0f);

  TensorDesc xd{nullptr, &official}, yd{nullptr, &official},
      sbd{nullptr, &official}, mvd{nullptr, &official};
  ASSERT_TRUE(xd.Set4d(0, kDataFloat, kN, kC, kH, kW));
  ASSERT_TRUE(yd.Set4d(0, kDataFloat, kN, kC, kH, kW));
  ASSERT_TRUE(sbd.Set4d(0, kDataFloat, 1, kC, 1, 1));
  ASSERT_TRUE(mvd.Set4d(0, kDataFloat, 1, kC, 1, 1));

  std::string err;
  DeviceBuf XB, SB, BB, MB, VB, YP, YOFF;
  ASSERT_TRUE(UploadDevice(xb.data(), xb.size() * 4, &XB, &err));
  ASSERT_TRUE(UploadDevice(sb.data(), sb.size() * 4, &SB, &err));
  ASSERT_TRUE(UploadDevice(bb.data(), bb.size() * 4, &BB, &err));
  ASSERT_TRUE(UploadDevice(mb.data(), mb.size() * 4, &MB, &err));
  ASSERT_TRUE(UploadDevice(vb.data(), vb.size() * 4, &VB, &err));
  ASSERT_TRUE(UploadDevice(zero.data(), zero.size() * 4, &YP, &err));
  ASSERT_TRUE(UploadDevice(zero.data(), zero.size() * 4, &YOFF, &err));

  // 路由检查：调产物 + 官方，断言 rc 一致 + 钩子 Δ 符合预期。
  // ⚠️ 段错误路径（NULL handle/desc）不进测试（§9.2.1 第 3 条）。

  struct InfCase {
    const char* name;
    int mode, ops, algo, group;
    double eps;
    float a, b;
    int expect_reason;   // -1 = 准入（本地）
    int expect_official_rc;
  };
  const InfCase cases[] = {
      {"admit_pc", kNormPerChannel, kNormOpsNorm, kNormAlgoStandard, 1, kEps,
       1.0f, 0.0f, -1, kOcSuccess},
      {"mode_oob", 2, kNormOpsNorm, kNormAlgoStandard, 1, kEps, 1.0f, 0.0f,
       kRjMode, kOcNotSupported},
      {"ops_fused", kNormPerChannel, 1, kNormAlgoStandard, 1, kEps, 1.0f,
       0.0f, kRjNormOps, kOcNotSupported},
      {"algo_persist", kNormPerChannel, kNormOpsNorm, 1, 1, kEps, 1.0f, 0.0f,
       kRjAlgo, kOcSuccess},
      {"group2", kNormPerChannel, kNormOpsNorm, kNormAlgoStandard, 2, kEps,
       1.0f, 0.0f, kRjGroupCnt, kOcNotSupported},
      {"eps_neg", kNormPerChannel, kNormOpsNorm, kNormAlgoStandard, 1, -1.0,
       1.0f, 0.0f, kRjEpsilon, kOcBadParam},
      {"alpha_ne1", kNormPerChannel, kNormOpsNorm, kNormAlgoStandard, 1, kEps,
       2.0f, 0.0f, kRjAlphaBeta, kOcSuccess},
  };
  for (const auto& c : cases) {
    product.reset();
    const int rc_p = product.inf(
        official.handle, c.mode, c.ops, c.algo, &c.a, &c.b, xd.d, XB.ptr,
        sbd.d, SB.ptr, BB.ptr, mvd.d, MB.ptr, VB.ptr, nullptr, nullptr,
        nullptr, yd.d, YP.ptr, c.eps, c.group);
    const int rc_o = official.inf(
        official.handle, c.mode, c.ops, c.algo, &c.a, &c.b, xd.d, XB.ptr,
        sbd.d, SB.ptr, BB.ptr, mvd.d, MB.ptr, VB.ptr, nullptr, nullptr,
        nullptr, yd.d, YOFF.ptr, c.eps, c.group);
    EXPECT_EQ(rc_p, rc_o);
    if (rc_p != rc_o) {
      std::fprintf(stderr, "    [route] inf %s: prod rc=%d vs official rc=%d\n",
                   c.name, rc_p, rc_o);
    }
    if (c.expect_reason < 0) {
      EXPECT_EQ(product.inf_h.local(), 1ull);
      EXPECT_EQ(product.inf_h.forward(), 0ull);
    } else {
      EXPECT_EQ(product.inf_h.local(), 0ull);
      EXPECT_EQ(product.inf_h.forward(), 1ull);
      EXPECT_EQ(product.inf_h.reject(c.expect_reason), 1ull);
    }
    SyncDefault();
  }

  // dtype DOUBLE → 转发（官方 rc=0 —— double* 标量规则；我们无 fp64 内核）。
  {
    product.reset();
    TensorDesc xd64{nullptr, &official}, yd64{nullptr, &official},
        sbd64{nullptr, &official}, mvd64{nullptr, &official};
    ASSERT_TRUE(xd64.Set4d(0, kDataDouble, kN, kC, kH, kW));
    ASSERT_TRUE(yd64.Set4d(0, kDataDouble, kN, kC, kH, kW));
    ASSERT_TRUE(sbd64.Set4d(0, kDataDouble, 1, kC, 1, 1));
    ASSERT_TRUE(mvd64.Set4d(0, kDataDouble, 1, kC, 1, 1));
    DeviceBuf X64, Y64, SB64, BB64, M64, V64, YO64;
    // float 图案 → double 缓冲（DOUBLE 张量）。
    std::vector<double> x64(xb.begin(), xb.end()),
        s64(sb.begin(), sb.end()), b64(bb.begin(), bb.end()),
        m64(mb.begin(), mb.end()), v64(vb.begin(), vb.end());
    const std::vector<double> z64(kTotal, 0.0);
    ASSERT_TRUE(UploadDevice(x64.data(), x64.size() * 8, &X64, &err));
    ASSERT_TRUE(UploadDevice(s64.data(), s64.size() * 8, &SB64, &err));
    ASSERT_TRUE(UploadDevice(b64.data(), b64.size() * 8, &BB64, &err));
    ASSERT_TRUE(UploadDevice(m64.data(), m64.size() * 8, &M64, &err));
    ASSERT_TRUE(UploadDevice(v64.data(), v64.size() * 8, &V64, &err));
    ASSERT_TRUE(UploadDevice(z64.data(), z64.size() * 8, &Y64, &err));
    ASSERT_TRUE(UploadDevice(z64.data(), z64.size() * 8, &YO64, &err));
    const double da = 1.0, db = 0.0;  // DOUBLE → double* 标量（探针判例）。
    const int rc_p = product.inf(
        official.handle, kNormPerChannel, kNormOpsNorm, kNormAlgoStandard,
        &da, &db, xd64.d, X64.ptr, sbd64.d, SB64.ptr, BB64.ptr, mvd64.d,
        M64.ptr, V64.ptr, nullptr, nullptr, nullptr, yd64.d, Y64.ptr, kEps, 1);
    const int rc_o = official.inf(
        official.handle, kNormPerChannel, kNormOpsNorm, kNormAlgoStandard,
        &da, &db, xd64.d, X64.ptr, sbd64.d, SB64.ptr, BB64.ptr, mvd64.d,
        M64.ptr, V64.ptr, nullptr, nullptr, nullptr, yd64.d, YO64.ptr, kEps,
        1);
    EXPECT_EQ(rc_p, rc_o);
    EXPECT_EQ(product.inf_h.local(), 0ull);
    EXPECT_EQ(product.inf_h.forward(), 1ull);
    EXPECT_EQ(product.inf_h.reject(kRjDataType), 1ull);
    SyncDefault();
  }

  // rank-5 → 转发（官方 inf/trn/bwd 均 rc=0 —— inf_ranks/train_ranks/
  // bwd_ranks_clean 探针钉死；我们内核 rank-4 形态 → 三符号都转发）。
  {
    product.reset();
    const int dims5[5] = {1, 2, 3, 4, 5};
    const int sdims5[5] = {1, 2, 1, 1, 1};
    TensorDesc xd5{nullptr, &official}, yd5{nullptr, &official},
        sbd5{nullptr, &official}, mvd5{nullptr, &official};
    ASSERT_TRUE(xd5.SetNd(kDataFloat, 5, dims5));
    ASSERT_TRUE(yd5.SetNd(kDataFloat, 5, dims5));
    ASSERT_TRUE(sbd5.SetNd(kDataFloat, 5, sdims5));
    ASSERT_TRUE(mvd5.SetNd(kDataFloat, 5, sdims5));
    // rank-5 [1,2,3,4,5] total=120 → 复用现有缓冲（同元素数）。
    const int rc_p = product.inf(
        official.handle, kNormPerChannel, kNormOpsNorm, kNormAlgoStandard,
        &alpha, &beta, xd5.d, XB.ptr, sbd5.d, SB.ptr, BB.ptr, mvd5.d, MB.ptr,
        VB.ptr, nullptr, nullptr, nullptr, yd5.d, YP.ptr, kEps, 1);
    const int rc_o = official.inf(
        official.handle, kNormPerChannel, kNormOpsNorm, kNormAlgoStandard,
        &alpha, &beta, xd5.d, XB.ptr, sbd5.d, SB.ptr, BB.ptr, mvd5.d, MB.ptr,
        VB.ptr, nullptr, nullptr, nullptr, yd5.d, YOFF.ptr, kEps, 1);
    EXPECT_EQ(rc_p, rc_o);
    EXPECT_EQ(rc_o, kOcSuccess);  // 官方收 rank-5（inf_ranks 探针）。
    EXPECT_EQ(product.inf_h.local(), 0ull);
    EXPECT_EQ(product.inf_h.forward(), 1ull);
    EXPECT_EQ(product.inf_h.reject(kRjRank), 1ull);
    SyncDefault();
    // bwd rank-5：官方 rc=0（bwd_ranks_clean 干净复检）→ 我们转发 → rc 一致。
    DeviceBuf DXY, DSC, DBI;
    ASSERT_TRUE(UploadDevice(zero.data(), zero.size() * 4, &DXY, &err));
    ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &DSC, &err));
    ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &DBI, &err));
    product.reset();
    const int rc_pb = product.bwd(
        official.handle, kNormPerChannel, kNormOpsNorm, kNormAlgoStandard,
        &alpha, &beta, &alpha, &beta, xd5.d, XB.ptr, yd5.d, YP.ptr, xd5.d,
        XB.ptr, nullptr, nullptr, xd5.d, DXY.ptr, sbd5.d, SB.ptr, BB.ptr,
        DSC.ptr, DBI.ptr, kEps, mvd5.d, nullptr, nullptr, nullptr, nullptr, 0,
        nullptr, 0, 1);
    const int rc_ob = official.bwd(
        official.handle, kNormPerChannel, kNormOpsNorm, kNormAlgoStandard,
        &alpha, &beta, &alpha, &beta, xd5.d, XB.ptr, yd5.d, YOFF.ptr, xd5.d,
        XB.ptr, nullptr, nullptr, xd5.d, DXY.ptr, sbd5.d, SB.ptr, BB.ptr,
        DSC.ptr, DBI.ptr, kEps, mvd5.d, nullptr, nullptr, nullptr, nullptr, 0,
        nullptr, 0, 1);
    EXPECT_EQ(rc_pb, rc_ob);
    // ⚠️ 官方 bwd **接受** rank-5（rc=0 —— bwd_ranks_clean 干净复检；第一版
    // 探针的「bwd rank-5 → 2000」是 dyData=NULL 混杂 —— err 矩阵 NULL dy →
    // 2000）。我们仍只准入 rank-4（内核形态）→ 转发，官方行为原样。
    EXPECT_EQ(rc_ob, kOcSuccess);
    EXPECT_EQ(product.bwd_h.local(), 0ull);
    EXPECT_EQ(product.bwd_h.forward(), 1ull);
    EXPECT_EQ(product.bwd_h.reject(kRjRank), 1ull);
    SyncDefault();
  }

  // trn 路由：mode=0 转发（官方 rc=0）；factor 越界转发；save 单独转发
  // （官方 2000）；running NULL 转发（官方 rc=0）。
  {
    const std::vector<float> omb = ToF32(PatternPositive(kC, 0.25f, 0.1f, 111u));
    const std::vector<float> ovb = ToF32(PatternPositive(kC, 1.5f, 0.2f, 222u));
    DeviceBuf RMP, RVP, SMP, SVP;
    ASSERT_TRUE(UploadDevice(omb.data(), omb.size() * 4, &RMP, &err));
    ASSERT_TRUE(UploadDevice(ovb.data(), ovb.size() * 4, &RVP, &err));
    ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &SMP, &err));
    ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &SVP, &err));

    // mode=0（running 非空 + PA 布局 stats —— train_pa 探针钉死的几何）→
    // 转发（官方 rc=0）。
    product.reset();
    {
      const size_t pa_n = (size_t)kC * kHW;  // 60
      TensorDesc sbd_pa{nullptr, &official}, mvd_pa{nullptr, &official};
      ASSERT_TRUE(sbd_pa.Set4d(0, kDataFloat, 1, kC, kH, kW));
      ASSERT_TRUE(mvd_pa.Set4d(0, kDataFloat, 1, kC, kH, kW));
      DeviceBuf SB_PA, BB_PA;
      const std::vector<float> sb_pa =
          ToF32(PatternPositive(pa_n, 0.8f, 0.05f, 777u));
      const std::vector<float> bb_pa =
          ToF32(PatternPositive(pa_n, 0.3f, 0.04f, 321u));
      ASSERT_TRUE(UploadDevice(sb_pa.data(), sb_pa.size() * 4, &SB_PA, &err));
      ASSERT_TRUE(UploadDevice(bb_pa.data(), bb_pa.size() * 4, &BB_PA, &err));
      const int rc_p = product.trn(
          official.handle, kNormPerActivation, kNormOpsNorm,
          kNormAlgoStandard, &alpha, &beta, xd.d, XB.ptr, sbd_pa.d, SB_PA.ptr,
          BB_PA.ptr, 0.5, mvd_pa.d, RMP.ptr, RVP.ptr, kEps, SMP.ptr, SVP.ptr,
          nullptr, nullptr, nullptr, yd.d, YP.ptr, nullptr, 0, nullptr, 0, 1);
      const int rc_o = official.trn(
          official.handle, kNormPerActivation, kNormOpsNorm,
          kNormAlgoStandard, &alpha, &beta, xd.d, XB.ptr, sbd_pa.d, SB_PA.ptr,
          BB_PA.ptr, 0.5, mvd_pa.d, RMP.ptr, RVP.ptr, kEps, SMP.ptr, SVP.ptr,
          nullptr, nullptr, nullptr, yd.d, YOFF.ptr, nullptr, 0, nullptr, 0,
          1);
      EXPECT_EQ(rc_p, rc_o);
      EXPECT_EQ(rc_o, kOcSuccess);  // 官方 mode=0 训练 rc=0（train_pa 探针）。
      EXPECT_EQ(product.trn_h.local(), 0ull);
      EXPECT_EQ(product.trn_h.forward(), 1ull);
      EXPECT_EQ(product.trn_h.reject(kRjMode), 1ull);
      SyncDefault();
    }
    // factor=1.5 → 转发（官方 rc=0 仿射外推）。
    product.reset();
    {
      const int rc_p = product.trn(
          official.handle, kNormPerChannel, kNormOpsNorm,
          kNormAlgoStandard, &alpha, &beta, xd.d, XB.ptr, sbd.d, SB.ptr,
          BB.ptr, 1.5, mvd.d, RMP.ptr, RVP.ptr, kEps, SMP.ptr, SVP.ptr,
          nullptr, nullptr, nullptr, yd.d, YP.ptr, nullptr, 0, nullptr, 0, 1);
      const int rc_o = official.trn(
          official.handle, kNormPerChannel, kNormOpsNorm, kNormAlgoStandard,
          &alpha, &beta, xd.d, XB.ptr, sbd.d, SB.ptr, BB.ptr, 1.5, mvd.d,
          RMP.ptr, RVP.ptr, kEps, SMP.ptr, SVP.ptr, nullptr, nullptr, nullptr,
          yd.d, YOFF.ptr, nullptr, 0, nullptr, 0, 1);
      EXPECT_EQ(rc_p, rc_o);
      EXPECT_EQ(product.trn_h.local(), 0ull);
      EXPECT_EQ(product.trn_h.forward(), 1ull);
      EXPECT_EQ(product.trn_h.reject(kRjFactor), 1ull);
      SyncDefault();
    }
    // save 单独（mean only）→ 转发（官方 2000）。
    product.reset();
    {
      const int rc_p = product.trn(
          official.handle, kNormPerChannel, kNormOpsNorm,
          kNormAlgoStandard, &alpha, &beta, xd.d, XB.ptr, sbd.d, SB.ptr,
          BB.ptr, 0.5, mvd.d, RMP.ptr, RVP.ptr, kEps, SMP.ptr, nullptr,
          nullptr, nullptr, nullptr, yd.d, YP.ptr, nullptr, 0, nullptr, 0, 1);
      const int rc_o = official.trn(
          official.handle, kNormPerChannel, kNormOpsNorm,
          kNormAlgoStandard, &alpha, &beta, xd.d, XB.ptr, sbd.d, SB.ptr,
          BB.ptr, 0.5, mvd.d, RMP.ptr, RVP.ptr, kEps, SMP.ptr, nullptr,
          nullptr, nullptr, nullptr, yd.d, YOFF.ptr, nullptr, 0, nullptr, 0,
          1);
      EXPECT_EQ(rc_p, rc_o);
      EXPECT_EQ(rc_o, kOcBadParam);  // 官方 save 单独 2000（trn 探针）。
      EXPECT_EQ(product.trn_h.local(), 0ull);
      EXPECT_EQ(product.trn_h.forward(), 1ull);
      EXPECT_EQ(product.trn_h.reject(kRjSavePairing), 1ull);
      SyncDefault();
    }
    // running NULL → 转发（官方 rc=0 容忍）。
    product.reset();
    {
      const int rc_p = product.trn(
          official.handle, kNormPerChannel, kNormOpsNorm,
          kNormAlgoStandard, &alpha, &beta, xd.d, XB.ptr, sbd.d, SB.ptr,
          BB.ptr, 0.5, mvd.d, nullptr, nullptr, kEps, SMP.ptr, SVP.ptr,
          nullptr, nullptr, nullptr, yd.d, YP.ptr, nullptr, 0, nullptr, 0, 1);
      const int rc_o = official.trn(
          official.handle, kNormPerChannel, kNormOpsNorm, kNormAlgoStandard,
          &alpha, &beta, xd.d, XB.ptr, sbd.d, SB.ptr, BB.ptr, 0.5, mvd.d,
          nullptr, nullptr, kEps, SMP.ptr, SVP.ptr, nullptr, nullptr, nullptr,
          yd.d, YOFF.ptr, nullptr, 0, nullptr, 0, 1);
      EXPECT_EQ(rc_p, rc_o);
      EXPECT_EQ(rc_o, kOcSuccess);
      EXPECT_EQ(product.trn_h.local(), 0ull);
      EXPECT_EQ(product.trn_h.forward(), 1ull);
      EXPECT_EQ(product.trn_h.reject(kRjNullPointer), 1ull);
      SyncDefault();
    }
  }

  // bwd 路由：mode=0 转发（我们因梯度语义不闭环不准入 —— bwd_pa 探针：
  // 官方 mode=0 bwd rc=0 但 dx ≠ 官方前向数值梯度 4/120）。
  {
    DeviceBuf DXY, DSC, DBI;
    ASSERT_TRUE(UploadDevice(zero.data(), zero.size() * 4, &DXY, &err));
    ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &DSC, &err));
    ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &DBI, &err));
    product.reset();
    // mode=0（PC 布局 stats + saved=NULL —— 该退化组合官方 rc 未探针钉死，
    // 只断言路由契约：转发后 rc 与官方一致 + reason 计数）。
    {
      const int rc_p = product.bwd(
          official.handle, kNormPerActivation, kNormOpsNorm,
          kNormAlgoStandard, &alpha, &beta, &alpha, &beta, xd.d, XB.ptr,
          yd.d, YP.ptr, xd.d, XB.ptr, nullptr, nullptr, xd.d, DXY.ptr, sbd.d,
          SB.ptr, BB.ptr, DSC.ptr, DBI.ptr, kEps, mvd.d, nullptr, nullptr,
          nullptr, nullptr, 0, nullptr, 0, 1);
      const int rc_o = official.bwd(
          official.handle, kNormPerActivation, kNormOpsNorm,
          kNormAlgoStandard, &alpha, &beta, &alpha, &beta, xd.d, XB.ptr,
          yd.d, YOFF.ptr, xd.d, XB.ptr, nullptr, nullptr, xd.d, DXY.ptr,
          sbd.d, SB.ptr, BB.ptr, DSC.ptr, DBI.ptr, kEps, mvd.d, nullptr,
          nullptr, nullptr, nullptr, 0, nullptr, 0, 1);
      EXPECT_EQ(rc_p, rc_o);
      EXPECT_EQ(product.bwd_h.local(), 0ull);
      EXPECT_EQ(product.bwd_h.forward(), 1ull);
      EXPECT_EQ(product.bwd_h.reject(kRjMode), 1ull);
      SyncDefault();
    }
  }
}