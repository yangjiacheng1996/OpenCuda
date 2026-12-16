// OpenCuda · 单元测试 · cuDNN 批 C2a BN 训练族（SA-0143 · T-cudnn-v1-c2a-bntraining）
//
// 被测符号（4 个，src/libcudart/cudnn/cudnn_c2a_forward.cc / cudnn_c2a_backward.cc
// 的强定义）：
//   cudnnBatchNormalizationForwardTraining · cudnnBatchNormalizationForwardTrainingEx ·
//   cudnnBatchNormalizationBackward · cudnnBatchNormalizationBackwardEx
//
// ── 三层验证（与 test_cudnn_d1_causalconv1d.cc 同构）──────────────────────────
//   1. **产物绑定**（CudnnC2aBnTrainingBinding）：4 符号 + 钩子在产物 .dynsym
//      里必须 STB_GLOBAL 强定义（不是弱桩）—— W→T 的直接验证。**文件级 ELF
//      解析**，不需 dlopen / GPU / 改名副本 → 场景 A/B 都跑。
//   2. **数值差分**（逐符号族）：产物 vs 官方（models.cudnn_conv fp32 档）+
//      产物 vs 主机 double 参照（独立交叉 —— 双独立互证，各自独立正确）。
//      需 GPU + 改名副本。含 **EMA 多轮迭代一致性**（4 轮链式）。
//   3. **路由**（准入→本地钩子 Δ；退化/NULL/非准入→转发 + reason Δ + rc 与
//      官方一致）。需改名副本。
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
// 出处：pip nvidia-cudnn-cu13 的官方头 cudnn_ops_v9.h（cuDNN 9.24）。
// 数值改动 = 改变测试语义。
//
// ── 语义 grounding（SA-0143 探针钉死；全表 docs/reports/surface/SA-0143.md）──
//
//   * alpha/beta（含反向 4 标量）= **host float***（官方 CPU 侧读）；
//   * batch variance = biased；running_var 用**无偏**（m/(m-1)）；
//   * resultSaveInvVariance = **逆标准差** 1/sqrt(var_biased+eps)；反向按
//     逆标准差消费 savedInvVariance（闭环）；
//   * 融合面（bnOps ≥ 1）官方本平台全 3000 → 只测/只准入 bnOps=BN(0)；
//   * BackwardEx ops=BN：dx/dscale 与 Backward 逐位一致；dz 不被触碰。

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
// 官方类型/数值转录（出处：cuDNN 官方公开头 cudnn_ops_v9.h / cudnn_graph.h）
// ════════════════════════════════════════════════════════════════════════════
constexpr int kOcSuccess = 0;
constexpr int kOcBadParam = 2000;
constexpr int kOcNotSupported = 3000;

// cudnnDataType_t / cudnnBatchNormMode_t / cudnnBatchNormOps_t（本文件用到的）。
constexpr int kDataFloat = 0;
constexpr int kDataDouble = 1;
constexpr int kModePerActivation = 0;
constexpr int kModeSpatial = 1;
constexpr int kModeSpatialPersistent = 2;
constexpr int kOpsBn = 0;
constexpr int kOpsBnActivation = 1;

constexpr char kCudnnSoname[] = "libcudnn.so.9";

const char* kNotReadySkipReason =
    "产物或官方改名副本未就绪（补救：① 先跑 tools/forward/prepare_real_libs.py "
    "准备改名副本；② 或 export OPENCUDA_REAL_LIB_DIR=<含改名副本的目录>）";

// ════════════════════════════════════════════════════════════════════════════
// 函数指针类型（参数/返回按官方声明转录；枚举用 int 承载 —— ABI 逐位一致）
// ════════════════════════════════════════════════════════════════════════════
using FwdTrainFn = int (*)(void*, int, const void*, const void*, const void*,
                           const void*, const void*, void*, const void*,
                           const void*, const void*, double, void*, void*,
                           double, void*, void*);
using FwdTrainExFn = int (*)(void*, int, int, const void*, const void*,
                             const void*, const void*, const void*,
                             const void*, const void*, void*, const void*,
                             const void*, const void*, double, void*, void*,
                             double, void*, void*, void*, void*, size_t,
                             void*, size_t);
using BwdFn = int (*)(void*, int, const void*, const void*, const void*,
                      const void*, const void*, const void*, const void*,
                      const void*, const void*, void*, const void*,
                      const void*, void*, void*, double, const void*,
                      const void*);
using BwdExFn = int (*)(void*, int, int, const void*, const void*,
                        const void*, const void*, const void*, const void*,
                        const void*, const void*, const void*, const void*,
                        const void*, void*, const void*, void*, const void*,
                        const void*, const void*, void*, void*, double,
                        const void*, const void*, void*, void*, size_t,
                        void*, size_t);
using CreateHandleFn = int (*)(void**);
using DestroyHandleFn = int (*)(void*);
using CreateTensorFn = int (*)(void**);
using DestroyTensorFn = int (*)(void*);
using SetTensor4dFn = int (*)(void*, int, int, int, int, int, int);
using CreateActFn = int (*)(void**);
using DestroyActFn = int (*)(void*);
using SetActFn = int (*)(void*, int, int, double);

// 钩子。
using CountFn = unsigned long long (*)(void);
using RejectCountFn = unsigned long long (*)(int);
using ResetFn = void (*)(void);
using SummaryFn = const char* (*)(int);

// 准入拒绝原因（与 cudnn_c2a_admit_stats.h 的枚举逐字对应 —— 只读转录；
// ⚠️ 顺序纪律：结构判据（mode/bnOps/dtype/rank/连续/形状/epsilon）先于标量
// 判据（alpha/beta/factor/save 配对）—— SA-0143 路由测试判例）。
constexpr int kRjNullHandle = 0;
constexpr int kRjNullPointer = 1;
constexpr int kRjDescGetter = 2;
constexpr int kRjMode = 3;
constexpr int kRjBnOps = 4;
constexpr int kRjDataType = 5;
constexpr int kRjRank = 6;
constexpr int kRjNonContiguous = 7;
constexpr int kRjShape = 8;
constexpr int kRjEpsilon = 9;
constexpr int kRjAlphaBeta = 10;
constexpr int kRjFactor = 11;
constexpr int kRjSavePairing = 12;
constexpr int kRjLaunchNoContext = 13;
constexpr int kRjLaunchFail = 14;

// 符号 id（与实现侧枚举一致）。
constexpr int kSymFwdTrain = 0;
constexpr int kSymFwdTrainEx = 1;
constexpr int kSymBackward = 2;
constexpr int kSymBackwardEx = 3;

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
  FwdTrainFn fwd_train = nullptr;
  FwdTrainExFn fwd_train_ex = nullptr;
  BwdFn bwd = nullptr;
  BwdExFn bwd_ex = nullptr;
  SymHooks fwd_train_h, fwd_train_ex_h, bwd_h, bwd_ex_h;
  ResetFn reset = nullptr;
  SummaryFn summary = nullptr;
  std::string path;

  bool Ready() const {
    return !path.empty() && fwd_train && fwd_train_ex && bwd && bwd_ex &&
           reset && summary && fwd_train_h.Ready() && fwd_train_ex_h.Ready() &&
           bwd_h.Ready() && bwd_ex_h.Ready();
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
  api.fwd_train = reinterpret_cast<FwdTrainFn>(
      dlsym(handle, "cudnnBatchNormalizationForwardTraining"));
  api.fwd_train_ex = reinterpret_cast<FwdTrainExFn>(
      dlsym(handle, "cudnnBatchNormalizationForwardTrainingEx"));
  api.bwd = reinterpret_cast<BwdFn>(
      dlsym(handle, "cudnnBatchNormalizationBackward"));
  api.bwd_ex = reinterpret_cast<BwdExFn>(
      dlsym(handle, "cudnnBatchNormalizationBackwardEx"));
  api.reset = reinterpret_cast<ResetFn>(
      dlsym(handle, "opencuda_cudnn_c2a_admit_reset_stats"));
  api.summary = reinterpret_cast<SummaryFn>(
      dlsym(handle, "opencuda_cudnn_c2a_admit_reject_summary"));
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
  hooks(&api.fwd_train_h, "opencuda_cudnn_c2a_fwd_train");
  hooks(&api.fwd_train_ex_h, "opencuda_cudnn_c2a_fwd_train_ex");
  hooks(&api.bwd_h, "opencuda_cudnn_c2a_backward");
  hooks(&api.bwd_ex_h, "opencuda_cudnn_c2a_backward_ex");
  return api;
}

struct OfficialApi {
  FwdTrainFn fwd_train = nullptr;
  FwdTrainExFn fwd_train_ex = nullptr;
  BwdFn bwd = nullptr;
  BwdExFn bwd_ex = nullptr;
  CreateHandleFn create = nullptr;
  DestroyHandleFn destroy = nullptr;
  CreateTensorFn create_tensor = nullptr;
  DestroyTensorFn destroy_tensor = nullptr;
  SetTensor4dFn set_tensor4d = nullptr;
  CreateActFn create_act = nullptr;
  DestroyActFn destroy_act = nullptr;
  SetActFn set_act = nullptr;
  void* handle = nullptr;

  bool Ready() const {
    return fwd_train && fwd_train_ex && bwd && bwd_ex && create && destroy &&
           create_tensor && destroy_tensor && set_tensor4d && create_act &&
           destroy_act && set_act;
  }
};

OfficialApi LoadOfficial() {
  OfficialApi api;
  api.fwd_train =
      OfficialSym<FwdTrainFn>("cudnnBatchNormalizationForwardTraining");
  api.fwd_train_ex =
      OfficialSym<FwdTrainExFn>("cudnnBatchNormalizationForwardTrainingEx");
  api.bwd = OfficialSym<BwdFn>("cudnnBatchNormalizationBackward");
  api.bwd_ex = OfficialSym<BwdExFn>("cudnnBatchNormalizationBackwardEx");
  api.create = OfficialSym<CreateHandleFn>("cudnnCreate");
  api.destroy = OfficialSym<DestroyHandleFn>("cudnnDestroy");
  api.create_tensor =
      OfficialSym<CreateTensorFn>("cudnnCreateTensorDescriptor");
  api.destroy_tensor =
      OfficialSym<DestroyTensorFn>("cudnnDestroyTensorDescriptor");
  api.set_tensor4d =
      OfficialSym<SetTensor4dFn>("cudnnSetTensor4dDescriptor");
  api.create_act = OfficialSym<CreateActFn>("cudnnCreateActivationDescriptor");
  api.destroy_act =
      OfficialSym<DestroyActFn>("cudnnDestroyActivationDescriptor");
  api.set_act = OfficialSym<SetActFn>("cudnnSetActivationDescriptor");
  if (!api.Ready()) {
    return api;
  }
  if (api.create(&api.handle) != 0) {
    api.handle = nullptr;
  }
  return api;
}

// desc RAII（官方 policy 对象；只经官方 API 建/毁 —— 不接管生命周期）。
struct TensorDesc {
  void* d = nullptr;
  const OfficialApi* api = nullptr;
  bool Set4d(int format, int dtype, int n, int c, int h, int w) {
    if (api == nullptr || api->create_tensor(&d) != 0) return false;
    if (api->set_tensor4d(d, format, dtype, n, c, h, w) != 0) return false;
    return true;
  }
  ~TensorDesc() {
    if (d && api) api->destroy_tensor(d);
  }
};

struct ActDesc {
  void* d = nullptr;
  const OfficialApi* api = nullptr;
  bool SetRelu() {
    if (api == nullptr || api->create_act(&d) != 0) return false;
    // RELU=1（cudnn_graph.h 钉死）；nanopt=0（NOT_PROPAGATE_NAN）；coef=0。
    if (api->set_act(d, 1, 0, 0.0) != 0) return false;
    return true;
  }
  ~ActDesc() {
    if (d && api) api->destroy_act(d);
  }
};

// ════════════════════════════════════════════════════════════════════════════
// GPU 夹具 + 比较 + 确定性输入（与 test_cudnn_d1_causalconv1d.cc 同款）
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

// 富尾数图案（累加精度判别；SA-0141 判例：短尾数二进比无法判别）。
std::vector<double> PatternRich(size_t n) {
  static const double kRich[] = {
      0.3333333333333333,  0.6666666666666666,  1.0000001192092895,
      0.7071067811865476,  1.4142135623730951,  0.1428571428571429,
      2.9999998092651367,  0.8860712268956560,  1.7320508075688772,
      0.5773502588272095,  3.1415927410125732,  2.7182817459106445,
      0.6931471824645996,  1.6094379425048828,  0.3010299801826477};
  std::vector<double> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = kRich[i % 15];
  return v;
}

std::vector<double> PatternScale(size_t n) {
  // scale/bias/old-running 用「多槽不同值」图案（避开全 0 槽的假阴性）。
  static const double kPat[] = {1.0,  -1.0, 0.5,  -0.25, 2.0,
                                -3.0, 4.5,  0.125, -0.75, 8.0};
  std::vector<double> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = kPat[i % 10];
  return v;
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
                                        std::to_string(s.mismatch) +
                                        " max_abs=" + std::to_string(s.max_abs));
  }
}

// ════════════════════════════════════════════════════════════════════════════
// CPU 参照（double 域；独立交叉验证 —— 双独立互证的一翼）
// ════════════════════════════════════════════════════════════════════════════
struct BnTrainRef {
  std::vector<double> y;
  std::vector<double> run_mean;
  std::vector<double> run_var;   // EMA（running_var 用**无偏**方差）
  std::vector<double> save_mean;
  std::vector<double> save_invstd;  // 1/sqrt(var_biased+eps)
};

BnTrainRef RefBnTrain(const std::vector<double>& x,
                      const std::vector<double>& scale,
                      const std::vector<double>& bias, int n_count,
                      int c_count, int h_size, int w_size, double factor,
                      const std::vector<double>& old_mean,
                      const std::vector<double>& old_var, double eps,
                      bool save) {
  const int hw = h_size * w_size;
  const int m = n_count * hw;
  BnTrainRef r;
  r.y.assign((size_t)n_count * c_count * hw, 0.0);
  r.run_mean.assign(c_count, 0.0);
  r.run_var.assign(c_count, 0.0);
  if (save) {
    r.save_mean.assign(c_count, 0.0);
    r.save_invstd.assign(c_count, 0.0);
  }
  for (int c = 0; c < c_count; ++c) {
    double sum = 0.0;
    for (int nn = 0; nn < n_count; ++nn)
      for (int p = 0; p < hw; ++p)
        sum += x[((size_t)nn * c_count + c) * hw + p];
    const double mu = sum / m;
    double var = 0.0;
    for (int nn = 0; nn < n_count; ++nn)
      for (int p = 0; p < hw; ++p) {
        const double d = x[((size_t)nn * c_count + c) * hw + p] - mu;
        var += d * d;
      }
    var /= m;
    const double var_u = (m > 1) ? var * m / (m - 1) : 0.0;
    const double inv = 1.0 / std::sqrt(var + eps);
    for (int nn = 0; nn < n_count; ++nn)
      for (int p = 0; p < hw; ++p) {
        const size_t idx = ((size_t)nn * c_count + c) * hw + p;
        r.y[idx] = scale[c] * ((x[idx] - mu) * inv) + bias[c];
      }
    r.run_mean[c] = factor * mu + (1.0 - factor) * old_mean[c];
    r.run_var[c] = factor * var_u + (1.0 - factor) * old_var[c];
    if (save) {
      r.save_mean[c] = mu;
      r.save_invstd[c] = 1.0 / std::sqrt(var + eps);
    }
  }
  return r;
}

struct BnBwdRef {
  std::vector<double> dx;
  std::vector<double> dscale;
  std::vector<double> dbias;
};

BnBwdRef RefBnBwd(const std::vector<double>& x, const std::vector<double>& dy,
                  const std::vector<double>& scale,
                  const std::vector<double>& mean,
                  const std::vector<double>& invstd, int n_count, int c_count,
                  int h_size, int w_size) {
  const int hw = h_size * w_size;
  const int m = n_count * hw;
  BnBwdRef r;
  r.dx.assign((size_t)n_count * c_count * hw, 0.0);
  r.dscale.assign(c_count, 0.0);
  r.dbias.assign(c_count, 0.0);
  for (int c = 0; c < c_count; ++c) {
    double s1 = 0.0, s2 = 0.0;
    for (int nn = 0; nn < n_count; ++nn)
      for (int p = 0; p < hw; ++p) {
        const size_t idx = ((size_t)nn * c_count + c) * hw + p;
        const double xhat = (x[idx] - mean[c]) * invstd[c];
        s1 += dy[idx] * xhat;
        s2 += dy[idx];
      }
    r.dscale[c] = s1;
    r.dbias[c] = s2;
    const double g = scale[c] * invstd[c];
    for (int nn = 0; nn < n_count; ++nn)
      for (int p = 0; p < hw; ++p) {
        const size_t idx = ((size_t)nn * c_count + c) * hw + p;
        const double xhat = (x[idx] - mean[c]) * invstd[c];
        r.dx[idx] = g * (dy[idx] - s2 / m - xhat * s1 / m);
      }
  }
  return r;
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 1：产物绑定（ELF 解析；场景 A/B 都跑）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnC2aBnTrainingBinding, StrongDefinitionsInProduct) {
  const std::string path = PickCudnnProductPath();
  if (path.empty()) SKIP_TEST("产物 libcudnn.so.9 不在可执行文件目录（先构建）");
  const char* syms[] = {
      "cudnnBatchNormalizationForwardTraining",
      "cudnnBatchNormalizationForwardTrainingEx",
      "cudnnBatchNormalizationBackward",
      "cudnnBatchNormalizationBackwardEx",
  };
  for (const char* sym : syms) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        QueryDynamicSymbol(path, sym);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == SymbolBinding::kGlobal);
  }
  // 钩子至少一个存在（reset 全局钩子）。
  const opencuda::cublas_test::DynamicSymbolInfo hook =
      QueryDynamicSymbol(path, "opencuda_cudnn_c2a_admit_reset_stats");
  EXPECT_TRUE(hook.defined);
  EXPECT_TRUE(hook.binding == SymbolBinding::kGlobal);
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 2：ForwardTraining 数值（vs 官方 + vs CPU 参照；场景 B）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnC2aForwardNumerics, FloatSpatialVsOfficialAndRef) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  opencuda::kernel_test::Tolerance tol;
  if (!LoadConvTolerance("fp32", &tol)) SKIP_TEST("tolerance.json 缺 cudnn_conv fp32 档");
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  constexpr int N = 2, C = 3, H = 4, W = 5;
  constexpr int HW = H * W;
  constexpr size_t Total = (size_t)N * C * HW;
  const std::vector<double> x = PatternRich(Total);
  const std::vector<double> scale = PatternScale(C);
  const std::vector<double> bias = PatternScale(C);
  const std::vector<double> old_mean = PatternScale(C);
  std::vector<double> old_var(C);
  for (int c = 0; c < C; ++c) old_var[c] = std::fabs(old_mean[c]) + 1.0;
  const double factor = 0.5, eps = 1e-5;

  std::vector<float> xb(Total), sb(C), bb(C), omb(C), obv(C);
  for (size_t i = 0; i < Total; ++i) xb[i] = (float)x[i];
  for (int c = 0; c < C; ++c) {
    sb[c] = (float)scale[c]; bb[c] = (float)bias[c];
    omb[c] = (float)old_mean[c]; obv[c] = (float)old_var[c];
  }
  const float alpha = 1.0f, beta = 0.0f;

  TensorDesc xd{nullptr, &official}, yd{nullptr, &official}, bd{nullptr, &official};
  ASSERT_TRUE(xd.Set4d(0, kDataFloat, N, C, H, W));
  ASSERT_TRUE(yd.Set4d(0, kDataFloat, N, C, H, W));
  ASSERT_TRUE(bd.Set4d(0, kDataFloat, 1, C, 1, 1));

  std::string err;
  DeviceBuf XB, SB, BB, OMB, OBV, YP, YOFF, RMP, RVP, SMP, SVP, RMO, RVO,
      SMO, SVO;
  ASSERT_TRUE(UploadDevice(xb.data(), xb.size() * 4, &XB, &err));
  ASSERT_TRUE(UploadDevice(sb.data(), sb.size() * 4, &SB, &err));
  ASSERT_TRUE(UploadDevice(bb.data(), bb.size() * 4, &BB, &err));
  ASSERT_TRUE(UploadDevice(omb.data(), omb.size() * 4, &OMB, &err));
  ASSERT_TRUE(UploadDevice(obv.data(), obv.size() * 4, &OBV, &err));
  std::vector<float> zero_y(Total, 0.0f), zero_c(C, 0.0f);
  ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &YP, &err));
  ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &YOFF, &err));
  ASSERT_TRUE(UploadDevice(omb.data(), omb.size() * 4, &RMP, &err));
  ASSERT_TRUE(UploadDevice(omb.data(), omb.size() * 4, &RMO, &err));
  ASSERT_TRUE(UploadDevice(obv.data(), obv.size() * 4, &RVP, &err));
  ASSERT_TRUE(UploadDevice(obv.data(), obv.size() * 4, &RVO, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &SMP, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &SMO, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &SVP, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &SVO, &err));

  const int rc_prod = product.fwd_train(
      official.handle, kModeSpatial, &alpha, &beta, xd.d, XB.ptr, yd.d, YP.ptr,
      bd.d, SB.ptr, BB.ptr, factor, RMP.ptr, RVP.ptr, eps, SMP.ptr, SVP.ptr);
  const int rc_off = official.fwd_train(
      official.handle, kModeSpatial, &alpha, &beta, xd.d, XB.ptr, yd.d,
      YOFF.ptr, bd.d, SB.ptr, BB.ptr, factor, RMO.ptr, RVO.ptr, eps, SMO.ptr,
      SVO.ptr);
  ASSERT_EQ(rc_prod, kOcSuccess);
  ASSERT_EQ(rc_off, kOcSuccess);
  SyncDefault();

  std::vector<float> yp(Total), yoff(Total), rmp(C), rvp(C), rmo(C), rvo(C),
      smp(C), svp(C), smo(C), svo(C);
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

  std::vector<double> yd_v(yp.begin(), yp.end()), yoff_v(yoff.begin(), yoff.end());
  // ① 产物 vs 官方（容差档内）。
  ExpectWithin("fwd y prod-vs-official", yd_v, yoff_v, tol.rtol, tol.atol);
  ExpectWithin("fwd run_mean prod-vs-official",
               std::vector<double>(rmp.begin(), rmp.end()),
               std::vector<double>(rmo.begin(), rmo.end()), tol.rtol, tol.atol);
  ExpectWithin("fwd run_var prod-vs-official",
               std::vector<double>(rvp.begin(), rvp.end()),
               std::vector<double>(rvo.begin(), rvo.end()), tol.rtol, tol.atol);
  ExpectWithin("fwd save_mean prod-vs-official",
               std::vector<double>(smp.begin(), smp.end()),
               std::vector<double>(smo.begin(), smo.end()), tol.rtol, tol.atol);
  ExpectWithin("fwd save_invstd prod-vs-official",
               std::vector<double>(svp.begin(), svp.end()),
               std::vector<double>(svo.begin(), svo.end()), tol.rtol, tol.atol);
  // ② 产物 vs CPU double 参照（双独立互证）。
  const BnTrainRef ref = RefBnTrain(x, scale, bias, N, C, H, W, factor,
                                    old_mean, old_var, eps, true);
  ExpectWithin("fwd y prod-vs-ref", yd_v, ref.y, tol.rtol, tol.atol);
  ExpectWithin("fwd run_mean prod-vs-ref",
               std::vector<double>(rmp.begin(), rmp.end()), ref.run_mean,
               tol.rtol, tol.atol);
  ExpectWithin("fwd run_var prod-vs-ref",
               std::vector<double>(rvp.begin(), rvp.end()), ref.run_var,
               tol.rtol, tol.atol);
  ExpectWithin("fwd save_mean prod-vs-ref",
               std::vector<double>(smp.begin(), smp.end()), ref.save_mean,
               tol.rtol, tol.atol);
  ExpectWithin("fwd save_invstd prod-vs-ref",
               std::vector<double>(svp.begin(), svp.end()), ref.save_invstd,
               tol.rtol, tol.atol);
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 3：EMA 多轮迭代一致性（4 轮链式；产物 vs 官方链 + vs CPU 链）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnC2aForwardNumerics, EmaMultiRoundChain) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  opencuda::kernel_test::Tolerance tol;
  if (!LoadConvTolerance("fp32", &tol)) SKIP_TEST("tolerance.json 缺 cudnn_conv fp32 档");
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  constexpr int N = 2, C = 3, H = 4, W = 5;
  constexpr int HW = H * W;
  constexpr size_t Total = (size_t)N * C * HW;
  const double factors[] = {1.0, 0.5, 0.25, 0.75};  // 非对称 → 方向可辨
  const double eps = 1e-5;
  const std::vector<double> scale = PatternScale(C);
  const std::vector<double> bias = PatternScale(C);

  TensorDesc xd{nullptr, &official}, yd{nullptr, &official}, bd{nullptr, &official};
  ASSERT_TRUE(xd.Set4d(0, kDataFloat, N, C, H, W));
  ASSERT_TRUE(yd.Set4d(0, kDataFloat, N, C, H, W));
  ASSERT_TRUE(bd.Set4d(0, kDataFloat, 1, C, 1, 1));

  std::string err;
  std::vector<double> run_mean = PatternScale(C), run_var(C);
  for (int c = 0; c < C; ++c) run_var[c] = std::fabs(run_mean[c]) + 1.0;
  std::vector<double> chain_mean = run_mean, chain_var = run_var;  // CPU 链

  for (int round = 0; round < 4; ++round) {
    const double f = factors[round];
    // 每轮新输入（纪律：迭代探针每轮重传输入）。
    std::vector<double> x = PatternRich(Total);
    for (size_t i = 0; i < Total; ++i) x[i] += 0.5 * round;
    std::vector<float> xb(Total), sb(C), bb(C), omb(C), obv(C);
    for (size_t i = 0; i < Total; ++i) xb[i] = (float)x[i];
    for (int c = 0; c < C; ++c) {
      sb[c] = (float)scale[c]; bb[c] = (float)bias[c];
      omb[c] = (float)run_mean[c]; obv[c] = (float)run_var[c];
    }
    const float alpha = 1.0f, beta = 0.0f;
    DeviceBuf XB, SB, BB, OMB, OBV, YP, YOFF, RMP, RVP, RMO, RVO;
    std::vector<float> zero_y(Total, 0.0f);
    ASSERT_TRUE(UploadDevice(xb.data(), xb.size() * 4, &XB, &err));
    ASSERT_TRUE(UploadDevice(sb.data(), sb.size() * 4, &SB, &err));
    ASSERT_TRUE(UploadDevice(bb.data(), bb.size() * 4, &BB, &err));
    ASSERT_TRUE(UploadDevice(omb.data(), omb.size() * 4, &OMB, &err));
    ASSERT_TRUE(UploadDevice(obv.data(), obv.size() * 4, &OBV, &err));
    ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &YP, &err));
    ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &YOFF, &err));
    ASSERT_TRUE(UploadDevice(omb.data(), omb.size() * 4, &RMP, &err));
    ASSERT_TRUE(UploadDevice(omb.data(), omb.size() * 4, &RMO, &err));
    ASSERT_TRUE(UploadDevice(obv.data(), obv.size() * 4, &RVP, &err));
    ASSERT_TRUE(UploadDevice(obv.data(), obv.size() * 4, &RVO, &err));

    const int rc_p = product.fwd_train(official.handle, kModeSpatial, &alpha,
                                       &beta, xd.d, XB.ptr, yd.d, YP.ptr, bd.d,
                                       SB.ptr, BB.ptr, f, RMP.ptr, RVP.ptr,
                                       eps, nullptr, nullptr);
    const int rc_o = official.fwd_train(official.handle, kModeSpatial, &alpha,
                                        &beta, xd.d, XB.ptr, yd.d, YOFF.ptr,
                                        bd.d, SB.ptr, BB.ptr, f, RMO.ptr,
                                        RVO.ptr, eps, nullptr, nullptr);
    ASSERT_EQ(rc_p, kOcSuccess);
    ASSERT_EQ(rc_o, kOcSuccess);
    SyncDefault();

    std::vector<float> rmp(C), rvp(C), rmo(C), rvo(C);
    ASSERT_TRUE(DownloadDevice(RMP, rmp.data(), &err));
    ASSERT_TRUE(DownloadDevice(RVP, rvp.data(), &err));
    ASSERT_TRUE(DownloadDevice(RMO, rmo.data(), &err));
    ASSERT_TRUE(DownloadDevice(RVO, rvo.data(), &err));

    // CPU 链推进（double 域）。
    const BnTrainRef ref = RefBnTrain(x, scale, bias, N, C, H, W, f, run_mean,
                                      run_var, eps, false);
    for (int c = 0; c < C; ++c) {
      chain_mean[c] = ref.run_mean[c];
      chain_var[c] = ref.run_var[c];
    }
    // ① 产物 vs 官方（逐轮）。
    ExpectWithin("ema run_mean prod-vs-official",
                 std::vector<double>(rmp.begin(), rmp.end()),
                 std::vector<double>(rmo.begin(), rmo.end()), tol.rtol, tol.atol);
    ExpectWithin("ema run_var prod-vs-official",
                 std::vector<double>(rvp.begin(), rvp.end()),
                 std::vector<double>(rvo.begin(), rvo.end()), tol.rtol, tol.atol);
    // ② 产物 vs CPU 链（多轮累积分歧不放大）。
    ExpectWithin("ema run_mean prod-vs-ref",
                 std::vector<double>(rmp.begin(), rmp.end()), chain_mean,
                 tol.rtol, tol.atol);
    ExpectWithin("ema run_var prod-vs-ref",
                 std::vector<double>(rvp.begin(), rvp.end()), chain_var,
                 tol.rtol, tol.atol);
    // 链式：下一轮输入 = 本轮官方输出（两侧同输入 → 可比）。
    run_mean.assign(rmo.begin(), rmo.end());
    run_var.assign(rvo.begin(), rvo.end());
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 4：in-place + ForwardTrainingEx(ops=BN) 与 ForwardTraining 一致
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnC2aForwardNumerics, InPlaceAndExOpsBn) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  opencuda::kernel_test::Tolerance tol;
  if (!LoadConvTolerance("fp32", &tol)) SKIP_TEST("tolerance.json 缺 cudnn_conv fp32 档");
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  constexpr int N = 2, C = 3, H = 4, W = 5;
  constexpr int HW = H * W;
  constexpr size_t Total = (size_t)N * C * HW;
  const std::vector<double> x = PatternRich(Total);
  const std::vector<double> scale = PatternScale(C);
  const std::vector<double> bias = PatternScale(C);
  const std::vector<double> old_mean = PatternScale(C);
  std::vector<double> old_var(C);
  for (int c = 0; c < C; ++c) old_var[c] = std::fabs(old_mean[c]) + 1.0;
  const double factor = 0.5, eps = 1e-5;
  const float alpha = 1.0f, beta = 0.0f;

  TensorDesc xd{nullptr, &official}, yd{nullptr, &official}, bd{nullptr, &official};
  ASSERT_TRUE(xd.Set4d(0, kDataFloat, N, C, H, W));
  ASSERT_TRUE(yd.Set4d(0, kDataFloat, N, C, H, W));
  ASSERT_TRUE(bd.Set4d(0, kDataFloat, 1, C, 1, 1));

  std::string err;
  std::vector<float> xb(Total), sb(C), bb(C), omb(C), obv(C);
  for (size_t i = 0; i < Total; ++i) xb[i] = (float)x[i];
  for (int c = 0; c < C; ++c) {
    sb[c] = (float)scale[c]; bb[c] = (float)bias[c];
    omb[c] = (float)old_mean[c]; obv[c] = (float)old_var[c];
  }
  DeviceBuf XB, SB, BB, OMB, OBV;
  std::vector<float> zero_y(Total, 0.0f), zero_c(C, 0.0f);
  ASSERT_TRUE(UploadDevice(xb.data(), xb.size() * 4, &XB, &err));
  ASSERT_TRUE(UploadDevice(sb.data(), sb.size() * 4, &SB, &err));
  ASSERT_TRUE(UploadDevice(bb.data(), bb.size() * 4, &BB, &err));
  ASSERT_TRUE(UploadDevice(omb.data(), omb.size() * 4, &OMB, &err));
  ASSERT_TRUE(UploadDevice(obv.data(), obv.size() * 4, &OBV, &err));

  // ① in-place（x==y 同缓冲）vs 分离缓冲 —— 产物应 byte 级一致（探针 D 判例）。
  DeviceBuf YIP, YSEP, RMIP, RVIP, RMSEP, RVSEP;
  ASSERT_TRUE(UploadDevice(xb.data(), xb.size() * 4, &YIP, &err));  // y 初值 = x
  ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &YSEP, &err));
  ASSERT_TRUE(UploadDevice(omb.data(), omb.size() * 4, &RMIP, &err));
  ASSERT_TRUE(UploadDevice(obv.data(), obv.size() * 4, &RVIP, &err));
  ASSERT_TRUE(UploadDevice(omb.data(), omb.size() * 4, &RMSEP, &err));
  ASSERT_TRUE(UploadDevice(obv.data(), obv.size() * 4, &RVSEP, &err));
  const int rc_ip = product.fwd_train(official.handle, kModeSpatial, &alpha,
                                      &beta, xd.d, XB.ptr, yd.d, YIP.ptr, bd.d,
                                      SB.ptr, BB.ptr, factor, RMIP.ptr,
                                      RVIP.ptr, eps, nullptr, nullptr);
  const int rc_sep = product.fwd_train(official.handle, kModeSpatial, &alpha,
                                       &beta, xd.d, XB.ptr, yd.d, YSEP.ptr,
                                       bd.d, SB.ptr, BB.ptr, factor, RMSEP.ptr,
                                       RVSEP.ptr, eps, nullptr, nullptr);
  ASSERT_EQ(rc_ip, kOcSuccess);
  ASSERT_EQ(rc_sep, kOcSuccess);
  SyncDefault();
  std::vector<float> yip(Total), ysep(Total);
  ASSERT_TRUE(DownloadDevice(YIP, yip.data(), &err));
  ASSERT_TRUE(DownloadDevice(YSEP, ysep.data(), &err));
  EXPECT_TRUE(yip == ysep);  // byte 级（in-place 判例）

  // ② Ex(ops=BN) vs ForwardTraining —— 产物应 byte 级一致（同一内核路径）。
  DeviceBuf YEX, RMEX, RVEX;
  ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &YEX, &err));
  ASSERT_TRUE(UploadDevice(omb.data(), omb.size() * 4, &RMEX, &err));
  ASSERT_TRUE(UploadDevice(obv.data(), obv.size() * 4, &RVEX, &err));
  const int rc_ex = product.fwd_train_ex(
      official.handle, kModeSpatial, kOpsBn, &alpha, &beta, xd.d, XB.ptr,
      nullptr, nullptr, yd.d, YEX.ptr, bd.d, SB.ptr, BB.ptr, factor, RMEX.ptr,
      RVEX.ptr, eps, nullptr, nullptr, nullptr, nullptr, 0, nullptr, 0);
  ASSERT_EQ(rc_ex, kOcSuccess);
  SyncDefault();
  std::vector<float> yex(Total);
  ASSERT_TRUE(DownloadDevice(YEX, yex.data(), &err));
  EXPECT_TRUE(yex == ysep);  // Ex(ops=BN) 与 ForwardTraining 同路径 → byte 级

  // ③ 官方 Ex(ops=BN) vs 官方 ForwardTraining（容差档内 —— 交叉验证）。
  DeviceBuf YEXOFF, RMEXOFF, RVEXOFF;
  ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &YEXOFF, &err));
  ASSERT_TRUE(UploadDevice(omb.data(), omb.size() * 4, &RMEXOFF, &err));
  ASSERT_TRUE(UploadDevice(obv.data(), obv.size() * 4, &RVEXOFF, &err));
  const int rc_exoff = official.fwd_train_ex(
      official.handle, kModeSpatial, kOpsBn, &alpha, &beta, xd.d, XB.ptr,
      nullptr, nullptr, yd.d, YEXOFF.ptr, bd.d, SB.ptr, BB.ptr, factor,
      RMEXOFF.ptr, RVEXOFF.ptr, eps, nullptr, nullptr, nullptr, nullptr, 0,
      nullptr, 0);
  ASSERT_EQ(rc_exoff, kOcSuccess);
  SyncDefault();
  std::vector<float> yexoff(Total);
  ASSERT_TRUE(DownloadDevice(YEXOFF, yexoff.data(), &err));
  ExpectWithin("ex(ops=BN) y prod-vs-officialEx",
               std::vector<double>(yex.begin(), yex.end()),
               std::vector<double>(yexoff.begin(), yexoff.end()), tol.rtol,
               tol.atol);
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 5：Backward 数值（saved 提供 + saved=NULL 重算；vs 官方 + vs CPU 参照）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnC2aBackwardNumerics, FloatSavedAndRecompute) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  opencuda::kernel_test::Tolerance tol;
  if (!LoadConvTolerance("fp32", &tol)) SKIP_TEST("tolerance.json 缺 cudnn_conv fp32 档");
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  constexpr int N = 2, C = 3, H = 4, W = 5;
  constexpr int HW = H * W;
  constexpr size_t Total = (size_t)N * C * HW;
  const std::vector<double> x = PatternRich(Total);
  const std::vector<double> dy = PatternRich(Total);
  const std::vector<double> scale = PatternScale(C);
  const std::vector<double> bias = PatternScale(C);
  const std::vector<double> old_mean = PatternScale(C);
  std::vector<double> old_var(C);
  for (int c = 0; c < C; ++c) old_var[c] = std::fabs(old_mean[c]) + 1.0;
  const double factor = 0.5, eps = 1e-5;
  const float alpha = 1.0f, beta = 0.0f;

  TensorDesc xd{nullptr, &official}, bdd{nullptr, &official};
  ASSERT_TRUE(xd.Set4d(0, kDataFloat, N, C, H, W));
  ASSERT_TRUE(bdd.Set4d(0, kDataFloat, 1, C, 1, 1));

  std::string err;
  std::vector<float> xb(Total), dyb(Total), sb(C), bb(C), omb(C), obv(C);
  for (size_t i = 0; i < Total; ++i) { xb[i] = (float)x[i]; dyb[i] = (float)dy[i]; }
  for (int c = 0; c < C; ++c) {
    sb[c] = (float)scale[c]; bb[c] = (float)bias[c];
    omb[c] = (float)old_mean[c]; obv[c] = (float)old_var[c];
  }
  DeviceBuf XB, DYB, SB, BB, OMB, OBV;
  std::vector<float> zero_y(Total, 0.0f), zero_c(C, 0.0f);
  ASSERT_TRUE(UploadDevice(xb.data(), xb.size() * 4, &XB, &err));
  ASSERT_TRUE(UploadDevice(dyb.data(), dyb.size() * 4, &DYB, &err));
  ASSERT_TRUE(UploadDevice(sb.data(), sb.size() * 4, &SB, &err));
  ASSERT_TRUE(UploadDevice(bb.data(), bb.size() * 4, &BB, &err));
  ASSERT_TRUE(UploadDevice(omb.data(), omb.size() * 4, &OMB, &err));
  ASSERT_TRUE(UploadDevice(obv.data(), obv.size() * 4, &OBV, &err));

  // 前置：官方 forward(save) → saved_mean/saved_invstd（逆标准差语义）。
  DeviceBuf YF, RMF, RVF, SMF, SVF;
  ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &YF, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &RMF, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &RVF, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &SMF, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &SVF, &err));
  const int rc_fwd = official.fwd_train(
      official.handle, kModeSpatial, &alpha, &beta, xd.d, XB.ptr, xd.d,
      YF.ptr, bdd.d, SB.ptr, BB.ptr, factor, RMF.ptr, RVF.ptr, eps, SMF.ptr,
      SVF.ptr);
  ASSERT_EQ(rc_fwd, kOcSuccess);
  SyncDefault();

  // ① saved 提供：产物 vs 官方。
  DeviceBuf DXP, DSP, DBP, DXO, DSO, DBO;
  ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &DXP, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &DSP, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &DBP, &err));
  ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &DXO, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &DSO, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &DBO, &err));
  const int rc_bp = product.bwd(official.handle, kModeSpatial, &alpha, &beta,
                                &alpha, &beta, xd.d, XB.ptr, xd.d, DYB.ptr,
                                xd.d, DXP.ptr, bdd.d, SB.ptr, DSP.ptr, DBP.ptr,
                                eps, SMF.ptr, SVF.ptr);
  const int rc_bo = official.bwd(official.handle, kModeSpatial, &alpha, &beta,
                                 &alpha, &beta, xd.d, XB.ptr, xd.d, DYB.ptr,
                                 xd.d, DXO.ptr, bdd.d, SB.ptr, DSO.ptr,
                                 DBO.ptr, eps, SMF.ptr, SVF.ptr);
  ASSERT_EQ(rc_bp, kOcSuccess);
  ASSERT_EQ(rc_bo, kOcSuccess);
  SyncDefault();
  std::vector<float> dxp(Total), dsp(C), dbp(C), dxo(Total), dso(C), dbo(C);
  ASSERT_TRUE(DownloadDevice(DXP, dxp.data(), &err));
  ASSERT_TRUE(DownloadDevice(DSP, dsp.data(), &err));
  ASSERT_TRUE(DownloadDevice(DBP, dbp.data(), &err));
  ASSERT_TRUE(DownloadDevice(DXO, dxo.data(), &err));
  ASSERT_TRUE(DownloadDevice(DSO, dso.data(), &err));
  ASSERT_TRUE(DownloadDevice(DBO, dbo.data(), &err));
  ExpectWithin("bwd(saved) dx prod-vs-official",
               std::vector<double>(dxp.begin(), dxp.end()),
               std::vector<double>(dxo.begin(), dxo.end()), tol.rtol, tol.atol);
  ExpectWithin("bwd(saved) dscale prod-vs-official",
               std::vector<double>(dsp.begin(), dsp.end()),
               std::vector<double>(dso.begin(), dso.end()), tol.rtol, tol.atol);
  ExpectWithin("bwd(saved) dbias prod-vs-official",
               std::vector<double>(dbp.begin(), dbp.end()),
               std::vector<double>(dbo.begin(), dbo.end()), tol.rtol, tol.atol);

  // ② saved 提供：产物 vs CPU 参照（invstd = 官方 save 输出 —— 闭环语义）。
  std::vector<float> smf(C), svf(C);
  ASSERT_TRUE(DownloadDevice(SMF, smf.data(), &err));
  ASSERT_TRUE(DownloadDevice(SVF, svf.data(), &err));
  std::vector<double> mean_v(smf.begin(), smf.end()),
      invstd_v(svf.begin(), svf.end());
  const BnBwdRef ref = RefBnBwd(x, dy, scale, mean_v, invstd_v, N, C, H, W);
  ExpectWithin("bwd(saved) dx prod-vs-ref",
               std::vector<double>(dxp.begin(), dxp.end()), ref.dx, tol.rtol,
               tol.atol);
  ExpectWithin("bwd(saved) dscale prod-vs-ref",
               std::vector<double>(dsp.begin(), dsp.end()), ref.dscale,
               tol.rtol, tol.atol);
  ExpectWithin("bwd(saved) dbias prod-vs-ref",
               std::vector<double>(dbp.begin(), dbp.end()), ref.dbias,
               tol.rtol, tol.atol);

  // ③ saved=NULL（官方从 x 重算）：产物 vs 官方 + vs CPU 参照（biased + eps）。
  DeviceBuf DX2, DS2, DB2, DXO2, DSO2, DBO2;
  ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &DX2, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &DS2, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &DB2, &err));
  ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &DXO2, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &DSO2, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &DBO2, &err));
  const int rc_b2p = product.bwd(official.handle, kModeSpatial, &alpha, &beta,
                                 &alpha, &beta, xd.d, XB.ptr, xd.d, DYB.ptr,
                                 xd.d, DX2.ptr, bdd.d, SB.ptr, DS2.ptr,
                                 DB2.ptr, eps, nullptr, nullptr);
  const int rc_b2o = official.bwd(official.handle, kModeSpatial, &alpha, &beta,
                                  &alpha, &beta, xd.d, XB.ptr, xd.d, DYB.ptr,
                                  xd.d, DXO2.ptr, bdd.d, SB.ptr, DSO2.ptr,
                                  DBO2.ptr, eps, nullptr, nullptr);
  ASSERT_EQ(rc_b2p, kOcSuccess);
  ASSERT_EQ(rc_b2o, kOcSuccess);
  SyncDefault();
  std::vector<float> dx2(Total), dxo2(Total);
  ASSERT_TRUE(DownloadDevice(DX2, dx2.data(), &err));
  ASSERT_TRUE(DownloadDevice(DXO2, dxo2.data(), &err));
  ExpectWithin("bwd(NULL saved) dx prod-vs-official",
               std::vector<double>(dx2.begin(), dx2.end()),
               std::vector<double>(dxo2.begin(), dxo2.end()), tol.rtol, tol.atol);
  // CPU 参照（重算路径：biased + eps → invstd）。
  const BnTrainRef fref = RefBnTrain(x, scale, bias, N, C, H, W, factor,
                                     old_mean, old_var, eps, true);
  const BnBwdRef ref2 = RefBnBwd(x, dy, scale, fref.save_mean,
                                 fref.save_invstd, N, C, H, W);
  ExpectWithin("bwd(NULL saved) dx prod-vs-ref",
               std::vector<double>(dx2.begin(), dx2.end()), ref2.dx, tol.rtol,
               tol.atol);
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 6：BackwardEx(ops=BN) 与 Backward 一致 + dz 不被触碰
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnC2aBackwardExNumerics, OpsBnMatchesBackwardAndDzUntouched) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  opencuda::kernel_test::Tolerance tol;
  if (!LoadConvTolerance("fp32", &tol)) SKIP_TEST("tolerance.json 缺 cudnn_conv fp32 档");
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  constexpr int N = 2, C = 3, H = 4, W = 5;
  constexpr int HW = H * W;
  constexpr size_t Total = (size_t)N * C * HW;
  const std::vector<double> x = PatternRich(Total);
  const std::vector<double> dy = PatternRich(Total);
  const std::vector<double> scale = PatternScale(C);
  const double eps = 1e-5;
  const float alpha = 1.0f, beta = 0.0f;

  TensorDesc xd{nullptr, &official}, bdd{nullptr, &official};
  ASSERT_TRUE(xd.Set4d(0, kDataFloat, N, C, H, W));
  ASSERT_TRUE(bdd.Set4d(0, kDataFloat, 1, C, 1, 1));

  std::string err;
  std::vector<float> xb(Total), dyb(Total), sb(C);
  for (size_t i = 0; i < Total; ++i) { xb[i] = (float)x[i]; dyb[i] = (float)dy[i]; }
  for (int c = 0; c < C; ++c) sb[c] = (float)scale[c];
  DeviceBuf XB, DYB, SB;
  std::vector<float> zero_y(Total, 0.0f), zero_c(C, 0.0f);
  ASSERT_TRUE(UploadDevice(xb.data(), xb.size() * 4, &XB, &err));
  ASSERT_TRUE(UploadDevice(dyb.data(), dyb.size() * 4, &DYB, &err));
  ASSERT_TRUE(UploadDevice(sb.data(), sb.size() * 4, &SB, &err));

  // saved=NULL（重算路径 —— 两侧同路径可比）。
  // ① 产物 BackwardEx(ops=BN)。
  DeviceBuf DXE, DZE, DSE, DBE;
  std::vector<float> dzj(Total, 7.0f);  // dz 预填 7.0（未触碰判别）
  ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &DXE, &err));
  ASSERT_TRUE(UploadDevice(dzj.data(), dzj.size() * 4, &DZE, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &DSE, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &DBE, &err));
  const int rc_ex = product.bwd_ex(
      official.handle, kModeSpatial, kOpsBn, &alpha, &beta, &alpha, &beta,
      xd.d, XB.ptr, xd.d, XB.ptr, xd.d, DYB.ptr, xd.d, DZE.ptr, xd.d, DXE.ptr,
      bdd.d, SB.ptr, nullptr, DSE.ptr, DBE.ptr, eps, nullptr, nullptr,
      nullptr, nullptr, 0, nullptr, 0);
  ASSERT_EQ(rc_ex, kOcSuccess);
  SyncDefault();

  // ② 产物 Backward（同输入）。
  DeviceBuf DXB, DSB, DBB;
  ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &DXB, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &DSB, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &DBB, &err));
  const int rc_b = product.bwd(official.handle, kModeSpatial, &alpha, &beta,
                               &alpha, &beta, xd.d, XB.ptr, xd.d, DYB.ptr,
                               xd.d, DXB.ptr, bdd.d, SB.ptr, DSB.ptr, DBB.ptr,
                               eps, nullptr, nullptr);
  ASSERT_EQ(rc_b, kOcSuccess);
  SyncDefault();

  std::vector<float> dxe(Total), dze(Total), dxb(Total);
  ASSERT_TRUE(DownloadDevice(DXE, dxe.data(), &err));
  ASSERT_TRUE(DownloadDevice(DZE, dze.data(), &err));
  ASSERT_TRUE(DownloadDevice(DXB, dxb.data(), &err));
  // dx/dscale：Ex 与 Backward 同内核路径 → byte 级一致（探针判例）。
  EXPECT_TRUE(dxe == dxb);
  // dz 不被触碰（预填 7.0 全幸存 —— bwd_ex 探针判例）。
  bool dz_kept = true;
  for (size_t i = 0; i < Total; ++i)
    if (dze[i] != 7.0f) { dz_kept = false; break; }
  EXPECT_TRUE(dz_kept);

  // ③ 官方 BackwardEx(ops=BN) vs 产物（容差档内 —— 交叉验证）。
  DeviceBuf DXO, DSO, DBO;
  ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &DXO, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &DSO, &err));
  ASSERT_TRUE(UploadDevice(zero_c.data(), zero_c.size() * 4, &DBO, &err));
  const int rc_exo = official.bwd_ex(
      official.handle, kModeSpatial, kOpsBn, &alpha, &beta, &alpha, &beta,
      xd.d, XB.ptr, xd.d, XB.ptr, xd.d, DYB.ptr, xd.d, DZE.ptr, xd.d, DXO.ptr,
      bdd.d, SB.ptr, nullptr, DSO.ptr, DBO.ptr, eps, nullptr, nullptr,
      nullptr, nullptr, 0, nullptr, 0);
  ASSERT_EQ(rc_exo, kOcSuccess);
  SyncDefault();
  std::vector<float> dxo(Total);
  ASSERT_TRUE(DownloadDevice(DXO, dxo.data(), &err));
  ExpectWithin("bwd_ex(ops=BN) dx prod-vs-official",
               std::vector<double>(dxe.begin(), dxe.end()),
               std::vector<double>(dxo.begin(), dxo.end()), tol.rtol, tol.atol);
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 7：路由（准入→本地钩子 Δ；非准入→转发 + reason Δ + rc 与官方一致）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnC2aRouting, AdmitLocalAndRejectForward) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  constexpr int N = 2, C = 3, H = 4, W = 5;
  constexpr int HW = H * W;
  constexpr size_t Total = (size_t)N * C * HW;
  const std::vector<double> x = PatternRich(Total);
  const std::vector<double> scale(C, 1.0), bias(C, 0.0);
  const std::vector<double> old_mean(C, 0.0), old_var(C, 1.0);
  const double factor = 0.5, eps = 1e-5;
  const float alpha = 1.0f, beta = 0.0f;

  TensorDesc xd{nullptr, &official}, yd{nullptr, &official}, bd{nullptr, &official};
  ASSERT_TRUE(xd.Set4d(0, kDataFloat, N, C, H, W));
  ASSERT_TRUE(yd.Set4d(0, kDataFloat, N, C, H, W));
  ASSERT_TRUE(bd.Set4d(0, kDataFloat, 1, C, 1, 1));

  std::string err;
  std::vector<float> xb(Total), sb(C), bb(C), omb(C), obv(C);
  for (size_t i = 0; i < Total; ++i) xb[i] = (float)x[i];
  for (int c = 0; c < C; ++c) {
    sb[c] = (float)scale[c]; bb[c] = (float)bias[c];
    omb[c] = (float)old_mean[c]; obv[c] = (float)old_var[c];
  }
  DeviceBuf XB, SB, BB, OMB, OBV;
  std::vector<float> zero_y(Total, 0.0f), zero_c(C, 0.0f);
  ASSERT_TRUE(UploadDevice(xb.data(), xb.size() * 4, &XB, &err));
  ASSERT_TRUE(UploadDevice(sb.data(), sb.size() * 4, &SB, &err));
  ASSERT_TRUE(UploadDevice(bb.data(), bb.size() * 4, &BB, &err));
  ASSERT_TRUE(UploadDevice(omb.data(), omb.size() * 4, &OMB, &err));
  ASSERT_TRUE(UploadDevice(obv.data(), obv.size() * 4, &OBV, &err));

  product.reset();

  // ① 准入调用（ForwardTraining）→ local Δ=1，forwarded Δ=0，fail Δ=0。
  {
    DeviceBuf Y, RM, RV;
    ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &Y, &err));
    ASSERT_TRUE(UploadDevice(omb.data(), omb.size() * 4, &RM, &err));
    ASSERT_TRUE(UploadDevice(obv.data(), obv.size() * 4, &RV, &err));
    const int rc = product.fwd_train(official.handle, kModeSpatial, &alpha,
                                     &beta, xd.d, XB.ptr, yd.d, Y.ptr, bd.d,
                                     SB.ptr, BB.ptr, factor, RM.ptr, RV.ptr,
                                     eps, nullptr, nullptr);
    SyncDefault();
    ASSERT_EQ(rc, kOcSuccess);
    EXPECT_EQ(product.fwd_train_h.local(), (unsigned long long)1);
    EXPECT_EQ(product.fwd_train_h.forward(), (unsigned long long)0);
    EXPECT_EQ(product.fwd_train_h.fail(), (unsigned long long)0);
  }

  // ② 非准入：mode=PER_ACTIVATION → reason(mode) Δ=1 + forwarded Δ=1；
  //    rc 与官方一致（官方 PERACT 训练 rc=0 —— modes 探针）。
  {
    product.reset();
    DeviceBuf Y, RM, RV;
    ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &Y, &err));
    ASSERT_TRUE(UploadDevice(omb.data(), omb.size() * 4, &RM, &err));
    ASSERT_TRUE(UploadDevice(obv.data(), obv.size() * 4, &RV, &err));
    const int rc_p = product.fwd_train(official.handle, kModePerActivation,
                                       &alpha, &beta, xd.d, XB.ptr, yd.d,
                                       Y.ptr, bd.d, SB.ptr, BB.ptr, factor,
                                       RM.ptr, RV.ptr, eps, nullptr, nullptr);
    SyncDefault();
    const int rc_o = official.fwd_train(official.handle, kModePerActivation,
                                        &alpha, &beta, xd.d, XB.ptr, yd.d,
                                        Y.ptr, bd.d, SB.ptr, BB.ptr, factor,
                                        RM.ptr, RV.ptr, eps, nullptr, nullptr);
    SyncDefault();
    EXPECT_EQ(rc_p, rc_o);
    EXPECT_EQ(product.fwd_train_h.local(), (unsigned long long)0);
    EXPECT_EQ(product.fwd_train_h.forward(), (unsigned long long)1);
    EXPECT_EQ(product.fwd_train_h.reject(kRjMode), (unsigned long long)1);
  }

  // ③ 非准入：alpha≠1 → reason(alpha_beta) Δ=1。
  {
    product.reset();
    const float alpha2 = 2.0f;
    DeviceBuf Y, RM, RV;
    ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &Y, &err));
    ASSERT_TRUE(UploadDevice(omb.data(), omb.size() * 4, &RM, &err));
    ASSERT_TRUE(UploadDevice(obv.data(), obv.size() * 4, &RV, &err));
    const int rc = product.fwd_train(official.handle, kModeSpatial, &alpha2,
                                     &beta, xd.d, XB.ptr, yd.d, Y.ptr, bd.d,
                                     SB.ptr, BB.ptr, factor, RM.ptr, RV.ptr,
                                     eps, nullptr, nullptr);
    SyncDefault();
    ASSERT_EQ(rc, kOcSuccess);  // 官方接受（blend）→ 我们转发 → 官方算 → 0
    EXPECT_EQ(product.fwd_train_h.local(), (unsigned long long)0);
    EXPECT_EQ(product.fwd_train_h.reject(kRjAlphaBeta), (unsigned long long)1);
  }

  // ④ 非准入：factor ∉ [0,1] → reason(factor) Δ=1。
  {
    product.reset();
    DeviceBuf Y, RM, RV;
    ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &Y, &err));
    ASSERT_TRUE(UploadDevice(omb.data(), omb.size() * 4, &RM, &err));
    ASSERT_TRUE(UploadDevice(obv.data(), obv.size() * 4, &RV, &err));
    const int rc = product.fwd_train(official.handle, kModeSpatial, &alpha,
                                     &beta, xd.d, XB.ptr, yd.d, Y.ptr, bd.d,
                                     SB.ptr, BB.ptr, 1.5, RM.ptr, RV.ptr, eps,
                                     nullptr, nullptr);
    SyncDefault();
    ASSERT_EQ(rc, kOcSuccess);  // 官方仿射外推 rc=0（EDGE 探针）
    EXPECT_EQ(product.fwd_train_h.reject(kRjFactor), (unsigned long long)1);
  }

  // ⑤ 非准入：dtype=DOUBLE → reason(data_type) Δ=1（官方 rc=0 —— dtypes 探针）。
  {
    product.reset();
    TensorDesc xxd{nullptr, &official}, yyd{nullptr, &official},
        bbd{nullptr, &official};
    ASSERT_TRUE(xxd.Set4d(0, kDataDouble, N, C, H, W));
    ASSERT_TRUE(yyd.Set4d(0, kDataDouble, N, C, H, W));
    ASSERT_TRUE(bbd.Set4d(0, kDataDouble, 1, C, 1, 1));
    // DOUBLE 缓冲（alpha/beta 也是 double* —— 官方规则）。
    std::vector<double> xdb(Total), sdb(C, 1.0), bdb(C, 0.0), ombd(C, 0.0),
        obvd(C, 1.0), ydb(Total, 0.0), rmbd(C, 0.0), rvbd(C, 0.0);
    for (size_t i = 0; i < Total; ++i) xdb[i] = x[i];
    const double alpha_d = 1.0, beta_d = 0.0;
    DeviceBuf XB2, SB2, BB2, OMB2, OBV2, Y2, RM2, RV2;
    ASSERT_TRUE(UploadDevice(xdb.data(), xdb.size() * 8, &XB2, &err));
    ASSERT_TRUE(UploadDevice(sdb.data(), sdb.size() * 8, &SB2, &err));
    ASSERT_TRUE(UploadDevice(bdb.data(), bdb.size() * 8, &BB2, &err));
    ASSERT_TRUE(UploadDevice(ombd.data(), ombd.size() * 8, &OMB2, &err));
    ASSERT_TRUE(UploadDevice(obvd.data(), obvd.size() * 8, &OBV2, &err));
    ASSERT_TRUE(UploadDevice(ydb.data(), ydb.size() * 8, &Y2, &err));
    ASSERT_TRUE(UploadDevice(rmbd.data(), rmbd.size() * 8, &RM2, &err));
    ASSERT_TRUE(UploadDevice(rvbd.data(), rvbd.size() * 8, &RV2, &err));
    const int rc = product.fwd_train(official.handle, kModeSpatial, &alpha_d,
                                     &beta_d, xxd.d, XB2.ptr, yyd.d, Y2.ptr,
                                     bbd.d, SB2.ptr, BB2.ptr, factor, RM2.ptr,
                                     RV2.ptr, eps, nullptr, nullptr);
    SyncDefault();
    ASSERT_EQ(rc, kOcSuccess);  // 官方 DOUBLE 训练 rc=0（dtypes 探针）
    EXPECT_EQ(product.fwd_train_h.reject(kRjDataType), (unsigned long long)1);
  }

  // ⑥ 非准入：Ex bnOps=BN_ACTIVATION + 有效 actDesc(RELU) → reason(bn_ops)
  //    Δ=1；rc 与官方一致（官方融合面 3000 —— ex_fuse 探针；act=NULL 时官方
  //    2000 —— 路由测试判例，故本例必须给有效 actDesc 才到得了 3000）。
  {
    product.reset();
    ActDesc act_relu{nullptr, &official};
    ASSERT_TRUE(act_relu.SetRelu());
    DeviceBuf Y, RM, RV;
    ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &Y, &err));
    ASSERT_TRUE(UploadDevice(omb.data(), omb.size() * 4, &RM, &err));
    ASSERT_TRUE(UploadDevice(obv.data(), obv.size() * 4, &RV, &err));
    const int rc_p = product.fwd_train_ex(
        official.handle, kModeSpatial, kOpsBnActivation, &alpha, &beta, xd.d,
        XB.ptr, nullptr, nullptr, yd.d, Y.ptr, bd.d, SB.ptr, BB.ptr, factor,
        RM.ptr, RV.ptr, eps, nullptr, nullptr, act_relu.d, nullptr, 0,
        nullptr, 0);
    SyncDefault();
    const int rc_o = official.fwd_train_ex(
        official.handle, kModeSpatial, kOpsBnActivation, &alpha, &beta, xd.d,
        XB.ptr, nullptr, nullptr, yd.d, Y.ptr, bd.d, SB.ptr, BB.ptr, factor,
        RM.ptr, RV.ptr, eps, nullptr, nullptr, act_relu.d, nullptr, 0,
        nullptr, 0);
    SyncDefault();
    EXPECT_EQ(rc_p, kOcNotSupported);
    EXPECT_EQ(rc_p, rc_o);
    EXPECT_EQ(product.fwd_train_ex_h.reject(kRjBnOps), (unsigned long long)1);
  }

  // ⑦ NULL alpha → 转发；rc 与官方一致（官方 2000 —— errs 探针）。
  {
    product.reset();
    DeviceBuf Y, RM, RV;
    ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &Y, &err));
    ASSERT_TRUE(UploadDevice(omb.data(), omb.size() * 4, &RM, &err));
    ASSERT_TRUE(UploadDevice(obv.data(), obv.size() * 4, &RV, &err));
    const int rc_p = product.fwd_train(official.handle, kModeSpatial, nullptr,
                                       &beta, xd.d, XB.ptr, yd.d, Y.ptr, bd.d,
                                       SB.ptr, BB.ptr, factor, RM.ptr, RV.ptr,
                                       eps, nullptr, nullptr);
    SyncDefault();
    const int rc_o = official.fwd_train(official.handle, kModeSpatial, nullptr,
                                        &beta, xd.d, XB.ptr, yd.d, Y.ptr,
                                        bd.d, SB.ptr, BB.ptr, factor, RM.ptr,
                                        RV.ptr, eps, nullptr, nullptr);
    SyncDefault();
    EXPECT_EQ(rc_p, kOcBadParam);
    EXPECT_EQ(rc_p, rc_o);
    EXPECT_EQ(product.fwd_train_h.reject(kRjNullPointer), (unsigned long long)1);
  }
}

}  // namespace
