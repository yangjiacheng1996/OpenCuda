// OpenCuda · 单元测试 · cuDNN 批 D1 CausalConv1d 族（SA-0142 · T-cudnn-v1-d1-causalconv1d）
//
// 被测符号（6 个，src/libcudart/cudnn/cudnn_d1_causalconv1d.cc 的强定义）：
//   cudnnCausalConv1dForward · cudnnCausalConv1dBackward ·
//   cudnnCausalConv1dNwhForward · cudnnCausalConv1dNwhBackward ·
//   cudnnB2BCausalConv1dForward · cudnnB2BCausalConv1dBackward
//
// ── 三层验证（与 test_cudnn_c1_convlegacy.cc 同构）──────────────────────────────
//   1. **产物绑定**（CudnnD1CausalConv1dBinding）：6 符号 + 钩子在产物 .dynsym
//      里必须 STB_GLOBAL 强定义（不是弱桩）—— W→T 的直接验证。**文件级 ELF
//      解析**，不需 dlopen / GPU / 改名副本 → 场景 A/B 都跑。
//   2. **数值差分**（逐符号族）：产物 vs 官方（models.cudnn_conv 容差档）+
//      产物 vs 主机参考（独立交叉 —— 双独立互证，各自独立正确）。需 GPU +
//      改名副本。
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
// 出处：pip nvidia-cudnn-cu13 的官方头 cudnn_subquadratic_ops.h（cuDNN 9.24）。
// 数值改动 = 改变测试语义。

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
// 官方类型/数值转录（出处：cuDNN 官方公开头 cudnn_subquadratic_ops.h）
// ════════════════════════════════════════════════════════════════════════════
constexpr int kOcSuccess = 0;
constexpr int kOcBadParam = 2000;
constexpr int kOcNotSupported = 3000;
constexpr int kOcInternal = 5000;

// cudnnDataType_t（本文件用到的）。
constexpr int kDataFloat = 0;
constexpr int kDataDouble = 1;
constexpr int kDataHalf = 2;
constexpr int kDataBf16 = 9;

// cudnnCausalConv1dActivation_t（官方头钉死）。
constexpr int kActIdentity = 0;
constexpr int kActSilu = 1;

constexpr char kCudnnSoname[] = "libcudnn.so.9";

const char* kNotReadySkipReason =
    "产物或官方改名副本未就绪（补救：① 先跑 tools/forward/prepare_real_libs.py "
    "准备改名副本；② 或 export OPENCUDA_REAL_LIB_DIR=<含改名副本的目录>）";

// ════════════════════════════════════════════════════════════════════════════
// 函数指针类型（参数/返回按官方声明转录；枚举用 int 承载 —— ABI 逐位一致）
// ════════════════════════════════════════════════════════════════════════════
using CausalFwdFn = int (*)(void*, const void*, const void*, const void*, void*,
                            int, int, int, int, int, int);
using CausalBwdFn = int (*)(void*, const void*, const void*, const void*,
                            const void*, void*, void*, void*, int, int, int,
                            int, int, int, int);
using B2BFwdFn = int (*)(void*, const void*, const void*, const void*,
                         const void*, void*, void*, int, int, int, int, int,
                         int);
using B2BBwdFn = int (*)(void*, const void*, const void*, const void*,
                         const void*, const void*, const void*, void*, void*,
                         void*, void*, int, int, int, int, int, int, int);

// 钩子。
using CountFn = unsigned long long (*)(void);
using RejectCountFn = unsigned long long (*)(int);
using ResetFn = void (*)(void);
using SummaryFn = const char* (*)(int);

// 准入拒绝原因（与 cudnn_d1_admit_stats.h 的枚举逐字对应 —— 只读转录）。
constexpr int kRjNullPointer = 0;
constexpr int kRjDims = 1;
constexpr int kRjKernelSize = 2;
constexpr int kRjDataType = 3;
constexpr int kRjDwDataType = 4;
constexpr int kRjActivation = 5;
constexpr int kRjB2BKsizes = 6;
constexpr int kRjOverflow = 7;
constexpr int kRjLaunchNoContext = 8;
constexpr int kRjLaunchFail = 9;

// 符号 id（与实现侧枚举一致）。
constexpr int kSymCausalFwd = 0;
constexpr int kSymCausalBwd = 1;
constexpr int kSymCausalNwhFwd = 2;
constexpr int kSymCausalNwhBwd = 3;
constexpr int kSymB2BCausalFwd = 4;
constexpr int kSymB2BCausalBwd = 5;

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
  CausalFwdFn causal_fwd = nullptr;
  CausalBwdFn causal_bwd = nullptr;
  CausalFwdFn causal_nwh_fwd = nullptr;
  CausalBwdFn causal_nwh_bwd = nullptr;
  B2BFwdFn b2b_fwd = nullptr;
  B2BBwdFn b2b_bwd = nullptr;
  SymHooks causal_fwd_h, causal_bwd_h, causal_nwh_fwd_h, causal_nwh_bwd_h,
      b2b_fwd_h, b2b_bwd_h;
  ResetFn reset = nullptr;
  SummaryFn summary = nullptr;
  std::string path;

  bool Ready() const {
    return !path.empty() && causal_fwd && causal_bwd && causal_nwh_fwd &&
           causal_nwh_bwd && b2b_fwd && b2b_bwd && reset &&
           causal_fwd_h.Ready() && causal_bwd_h.Ready() &&
           causal_nwh_fwd_h.Ready() && causal_nwh_bwd_h.Ready() &&
           b2b_fwd_h.Ready() && b2b_bwd_h.Ready();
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
  api.causal_fwd =
      reinterpret_cast<CausalFwdFn>(dlsym(handle, "cudnnCausalConv1dForward"));
  api.causal_bwd =
      reinterpret_cast<CausalBwdFn>(dlsym(handle, "cudnnCausalConv1dBackward"));
  api.causal_nwh_fwd = reinterpret_cast<CausalFwdFn>(
      dlsym(handle, "cudnnCausalConv1dNwhForward"));
  api.causal_nwh_bwd = reinterpret_cast<CausalBwdFn>(
      dlsym(handle, "cudnnCausalConv1dNwhBackward"));
  api.b2b_fwd =
      reinterpret_cast<B2BFwdFn>(dlsym(handle, "cudnnB2BCausalConv1dForward"));
  api.b2b_bwd =
      reinterpret_cast<B2BBwdFn>(dlsym(handle, "cudnnB2BCausalConv1dBackward"));
  api.reset = reinterpret_cast<ResetFn>(
      dlsym(handle, "opencuda_cudnn_d1_admit_reset_stats"));
  api.summary = reinterpret_cast<SummaryFn>(
      dlsym(handle, "opencuda_cudnn_d1_admit_reject_summary"));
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
  hooks(&api.causal_fwd_h, "opencuda_cudnn_d1_causal_fwd");
  hooks(&api.causal_bwd_h, "opencuda_cudnn_d1_causal_bwd");
  hooks(&api.causal_nwh_fwd_h, "opencuda_cudnn_d1_causal_nwh_fwd");
  hooks(&api.causal_nwh_bwd_h, "opencuda_cudnn_d1_causal_nwh_bwd");
  hooks(&api.b2b_fwd_h, "opencuda_cudnn_d1_b2b_causal_fwd");
  hooks(&api.b2b_bwd_h, "opencuda_cudnn_d1_b2b_causal_bwd");
  return api;
}

struct OfficialApi {
  CausalFwdFn causal_fwd = nullptr;
  CausalBwdFn causal_bwd = nullptr;
  CausalFwdFn causal_nwh_fwd = nullptr;
  CausalBwdFn causal_nwh_bwd = nullptr;
  B2BFwdFn b2b_fwd = nullptr;
  B2BBwdFn b2b_bwd = nullptr;

  bool Ready() const {
    return causal_fwd && causal_bwd && causal_nwh_fwd && causal_nwh_bwd &&
           b2b_fwd && b2b_bwd;
  }
};

OfficialApi LoadOfficial() {
  OfficialApi api;
  api.causal_fwd =
      OfficialSym<CausalFwdFn>("cudnnCausalConv1dForward");
  api.causal_bwd =
      OfficialSym<CausalBwdFn>("cudnnCausalConv1dBackward");
  api.causal_nwh_fwd =
      OfficialSym<CausalFwdFn>("cudnnCausalConv1dNwhForward");
  api.causal_nwh_bwd =
      OfficialSym<CausalBwdFn>("cudnnCausalConv1dNwhBackward");
  api.b2b_fwd = OfficialSym<B2BFwdFn>("cudnnB2BCausalConv1dForward");
  api.b2b_bwd = OfficialSym<B2BBwdFn>("cudnnB2BCausalConv1dBackward");
  return api;
}

// ════════════════════════════════════════════════════════════════════════════
// GPU 夹具 + 容差 + 比较 + 确定性输入（与 test_cudnn_c1_convlegacy.cc 同款）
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
  static const double kPat[] = {0.0,   1.0,  -1.0, 0.5,  -0.25,
                                2.0,   -3.0, 4.5,  0.125, -0.75,
                                8.0,   0.0625, 3.25, -2.5, 0.375};
  std::vector<double> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = kPat[i % 15] * scale;
  return v;
}

// ════════════════════════════════════════════════════════════════════════════
// CPU 参考（独立交叉验证 —— 双独立互证的「另一条路径」；double 域）
//   语义来源：官方头 cudnn_subquadratic_ops.h 文档 + SA-0142 探针钉死
//   （因果左 pad K-1 / 交叉相关核序 / depthwise / bias 激活前 / SiLU /
//    B2B 五段链）。
// ════════════════════════════════════════════════════════════════════════════
double SigmoidRef(double z) {
  if (z >= 0.0) {
    const double e = std::exp(-z);
    return 1.0 / (1.0 + e);
  }
  const double e = std::exp(z);
  return e / (1.0 + e);
}

double ActRef(int act, double z) {
  return act == kActSilu ? z * SigmoidRef(z) : z;
}

double ActPrimeRef(int act, double z) {
  if (act != kActSilu) return 1.0;
  const double s = SigmoidRef(z);
  return s * (1.0 + z * (1.0 - s));
}

// 基础族前向参考：x=[n][c][L]（layout=0）或 [n][L][c]（layout=1）；
// w=[c][K]（weight_major=0）或 K-major 读取（weight_major=1：mem[k·dim+c]）；
// bias=[c] → y 同 x 布局。
std::vector<double> RefCausalFwd(const std::vector<double>& x,
                                 const std::vector<double>& w,
                                 const std::vector<double>& bias, int n_count,
                                 int c_count, int seq_len, int k_size,
                                 int act, int layout, int weight_major) {
  const size_t total = (size_t)n_count * c_count * seq_len;
  std::vector<double> y(total, 0.0);
  auto x_at = [&](long long nn, long long cc, long long t) {
    const size_t idx = (layout == 0)
                           ? ((size_t)nn * c_count + cc) * seq_len + t
                           : ((size_t)nn * seq_len + t) * c_count + cc;
    return x[idx];
  };
  for (int nn = 0; nn < n_count; ++nn) {
    for (int cc = 0; cc < c_count; ++cc) {
      for (int t = 0; t < seq_len; ++t) {
        double acc = 0.0;
        for (int k = 0; k < k_size; ++k) {
          const int src = t - k_size + 1 + k;
          if (src < 0 || src >= seq_len) continue;
          const size_t widx = (weight_major == 0)
                                  ? (size_t)cc * k_size + k
                                  : (size_t)k * c_count + cc;
          acc += x_at(nn, cc, src) * w[widx];
        }
        const size_t yidx = (layout == 0)
                                ? ((size_t)nn * c_count + cc) * seq_len + t
                                : ((size_t)nn * seq_len + t) * c_count + cc;
        y[yidx] = ActRef(act, acc + bias[cc]);
      }
    }
  }
  return y;
}

struct CausalBwdRefOut {
  std::vector<double> dx;
  std::vector<double> dw;  // [c][K]（C-major 输出）
  std::vector<double> db;  // [c]
};

// 基础族反向参考（dx/dweight/dbias；dw/db 为**增量**（调用方零预填模拟））。
CausalBwdRefOut RefCausalBwd(const std::vector<double>& x,
                             const std::vector<double>& w,
                             const std::vector<double>& bias,
                             const std::vector<double>& dy, int n_count,
                             int c_count, int seq_len, int k_size, int act,
                             int layout, int weight_major) {
  CausalBwdRefOut r;
  const size_t total = (size_t)n_count * c_count * seq_len;
  r.dx.assign(total, 0.0);
  r.dw.assign((size_t)c_count * k_size, 0.0);
  r.db.assign((size_t)c_count, 0.0);
  auto x_at = [&](long long nn, long long cc, long long t) {
    const size_t idx = (layout == 0)
                           ? ((size_t)nn * c_count + cc) * seq_len + t
                           : ((size_t)nn * seq_len + t) * c_count + cc;
    return x[idx];
  };
  auto w_at = [&](long long cc, long long k) {
    return (weight_major == 0) ? (size_t)cc * k_size + k
                               : (size_t)k * c_count + cc;
  };
  for (int nn = 0; nn < n_count; ++nn) {
    for (int cc = 0; cc < c_count; ++cc) {
      for (int t = 0; t < seq_len; ++t) {
        double zacc = 0.0;
        for (int k = 0; k < k_size; ++k) {
          const int src = t - k_size + 1 + k;
          if (src < 0 || src >= seq_len) continue;
          zacc += x_at(nn, cc, src) * w[w_at(cc, k)];
        }
        const size_t dyidx = (layout == 0)
                                 ? ((size_t)nn * c_count + cc) * seq_len + t
                                 : ((size_t)nn * seq_len + t) * c_count + cc;
        const double dconv = dy[dyidx] * ActPrimeRef(act, zacc + bias[cc]);
        r.db[cc] += dconv;
        for (int k = 0; k < k_size; ++k) {
          const int src = t - k_size + 1 + k;
          if (src < 0 || src >= seq_len) continue;
          r.dw[(size_t)cc * k_size + k] += x_at(nn, cc, src) * dconv;
          // dx 的转置散射：dconv[t] 对 x[src] 的贡献。
          const size_t dxidx = (layout == 0)
                                   ? ((size_t)nn * c_count + cc) * seq_len + src
                                   : ((size_t)nn * seq_len + src) * c_count + cc;
          r.dx[dxidx] += w[w_at(cc, k)] * dconv;
        }
      }
    }
  }
  return r;
}

// B2B 前向参考（钉死公式；x=[b][d][3][L]，y/yGated=[b][d][L]）。
struct B2BFwdRefOut {
  std::vector<double> y;
  std::vector<double> yg;
};

B2BFwdRefOut RefB2BFwd(const std::vector<double>& x,
                       const std::vector<double>& wp,
                       const std::vector<double>& wm,
                       const std::vector<double>& sb, int b_count, int d_count,
                       int seq_len, int kp, int km) {
  B2BFwdRefOut r;
  const size_t ytotal = (size_t)b_count * d_count * seq_len;
  r.y.assign(ytotal, 0.0);
  r.yg.assign(ytotal, 0.0);
  for (int bb = 0; bb < b_count; ++bb) {
    for (int dd = 0; dd < d_count; ++dd) {
      const size_t x_bd = ((size_t)bb * d_count + dd) * 3 * seq_len;
      const size_t y_bd = ((size_t)bb * d_count + dd) * seq_len;
      for (int t = 0; t < seq_len; ++t) {
        double mix = 0.0;
        for (int j = 0; j < km; ++j) {
          const int u = t - km + 1 + j;
          if (u < 0 || u >= seq_len) continue;
          double p1 = 0.0, p2 = 0.0;
          for (int k = 0; k < kp; ++k) {
            const int src = u - kp + 1 + k;
            if (src < 0 || src >= seq_len) continue;
            p1 += x[x_bd + seq_len + src] *
                  wp[((size_t)dd * 3 + 1) * kp + k];
            p2 += x[x_bd + 2 * seq_len + src] *
                  wp[((size_t)dd * 3 + 2) * kp + k];
          }
          mix += wm[(size_t)dd * km + j] * (p1 * p2);
        }
        double p1t = 0.0, p2t = 0.0;
        for (int k = 0; k < kp; ++k) {
          const int src = t - kp + 1 + k;
          if (src < 0 || src >= seq_len) continue;
          p1t += x[x_bd + seq_len + src] * wp[((size_t)dd * 3 + 1) * kp + k];
          p2t += x[x_bd + 2 * seq_len + src] * wp[((size_t)dd * 3 + 2) * kp + k];
        }
        const double g_t = p1t * p2t;
        const double y_val = mix + sb[dd] * g_t;
        double p0t = 0.0;
        for (int k = 0; k < kp; ++k) {
          const int src = t - kp + 1 + k;
          if (src < 0 || src >= seq_len) continue;
          p0t += x[x_bd + src] * wp[((size_t)dd * 3 + 0) * kp + k];
        }
        r.y[y_bd + t] = y_val;
        r.yg[y_bd + t] = p0t * y_val;
      }
    }
  }
  return r;
}

struct B2BBwdRefOut {
  std::vector<double> dx;   // [b][d][3][L]
  std::vector<double> dwp;  // [d][3][Kp]
  std::vector<double> dwm;  // [d][Km]
  std::vector<double> dsb;  // [d]
};

// B2B 反向参考（钉死前向的精确链式法则；增量输出）。
B2BBwdRefOut RefB2BBwd(const std::vector<double>& x,
                       const std::vector<double>& wp,
                       const std::vector<double>& wm,
                       const std::vector<double>& sb,
                       const std::vector<double>& y_fwd,
                       const std::vector<double>& dy, int b_count, int d_count,
                       int seq_len, int kp, int km) {
  B2BBwdRefOut r;
  r.dx.assign((size_t)b_count * d_count * 3 * seq_len, 0.0);
  r.dwp.assign((size_t)d_count * 3 * kp, 0.0);
  r.dwm.assign((size_t)d_count * km, 0.0);
  r.dsb.assign((size_t)d_count, 0.0);
  for (int bb = 0; bb < b_count; ++bb) {
    for (int dd = 0; dd < d_count; ++dd) {
      const size_t x_bd = ((size_t)bb * d_count + dd) * 3 * seq_len;
      const size_t y_bd = ((size_t)bb * d_count + dd) * seq_len;
      std::vector<double> proj0(seq_len), proj1(seq_len), proj2(seq_len),
          g(seq_len), dY(seq_len), dg(seq_len), dp0(seq_len), dp1(seq_len),
          dp2(seq_len);
      for (int t = 0; t < seq_len; ++t) {
        double a0 = 0.0, a1 = 0.0, a2 = 0.0;
        for (int k = 0; k < kp; ++k) {
          const int src = t - kp + 1 + k;
          if (src < 0 || src >= seq_len) continue;
          a0 += x[x_bd + src] * wp[((size_t)dd * 3 + 0) * kp + k];
          a1 += x[x_bd + seq_len + src] * wp[((size_t)dd * 3 + 1) * kp + k];
          a2 += x[x_bd + 2 * seq_len + src] * wp[((size_t)dd * 3 + 2) * kp + k];
        }
        proj0[t] = a0;
        proj1[t] = a1;
        proj2[t] = a2;
        g[t] = a1 * a2;
        dY[t] = dy[y_bd + t] * a0;
        dp0[t] = dy[y_bd + t] * y_fwd[y_bd + t];
      }
      for (int t = 0; t < seq_len; ++t) {
        double acc = sb[dd] * dY[t];
        for (int k = 0; k < km; ++k) {
          const int v = t + km - 1 - k;
          if (v < 0 || v >= seq_len) continue;
          acc += wm[(size_t)dd * km + k] * dY[v];
        }
        dg[t] = acc;
        dp1[t] = dg[t] * proj2[t];
        dp2[t] = dg[t] * proj1[t];
        r.dsb[dd] += dY[t] * g[t];
      }
      for (int s = 0; s < 3; ++s) {
        for (int k = 0; k < kp; ++k) {
          double acc = 0.0;
          for (int t = 0; t < seq_len; ++t) {
            const int src = t - kp + 1 + k;
            if (src < 0 || src >= seq_len) continue;
            const double dp = (s == 0) ? dp0[t] : (s == 1) ? dp1[t] : dp2[t];
            acc += x[x_bd + s * seq_len + src] * dp;
          }
          r.dwp[((size_t)dd * 3 + s) * kp + k] += acc;
        }
      }
      for (int k = 0; k < km; ++k) {
        double acc = 0.0;
        for (int t = 0; t < seq_len; ++t) {
          const int src = t - km + 1 + k;
          if (src < 0 || src >= seq_len) continue;
          acc += g[src] * dY[t];
        }
        r.dwm[(size_t)dd * km + k] += acc;
      }
      for (int s = 0; s < 3; ++s) {
        for (int t = 0; t < seq_len; ++t) {
          double acc = 0.0;
          for (int k = 0; k < kp; ++k) {
            const int src = t + kp - 1 - k;
            if (src < 0 || src >= seq_len) continue;
            const double dp = (s == 0) ? dp0[src] : (s == 1) ? dp1[src]
                                                             : dp2[src];
            acc += wp[((size_t)dd * 3 + s) * kp + k] * dp;
          }
          r.dx[x_bd + s * seq_len + t] += acc;
        }
      }
    }
  }
  return r;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1. 产物绑定：6 符号 + 钩子 STB_GLOBAL 强定义（场景 A/B 都跑）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnD1CausalConv1dBinding, StrongDefinitionsInProduct) {
  const std::string path = PickCudnnProductPath();
  if (path.empty()) {
    SKIP_TEST("产物 libcudnn.so.9 不在可执行文件目录（先构建）");
  }
  static const char* const kSyms[] = {
      "cudnnCausalConv1dForward",
      "cudnnCausalConv1dBackward",
      "cudnnCausalConv1dNwhForward",
      "cudnnCausalConv1dNwhBackward",
      "cudnnB2BCausalConv1dForward",
      "cudnnB2BCausalConv1dBackward",
  };
  for (const char* sym : kSyms) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        QueryDynamicSymbol(path, sym);
    EXPECT_TRUE(info.binding == SymbolBinding::kGlobal);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.is_function);
  }
  // 钩子也必须是强定义（opencuda_cudnn_d1_*）。
  const opencuda::cublas_test::DynamicSymbolInfo hook =
      QueryDynamicSymbol(path, "opencuda_cudnn_d1_admit_reset_stats");
  EXPECT_TRUE(hook.binding == SymbolBinding::kGlobal);
  EXPECT_TRUE(hook.defined);
}

// ════════════════════════════════════════════════════════════════════════════
// 共用：上传/下载 + 比较断言
// ════════════════════════════════════════════════════════════════════════════
namespace {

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
// 2. 基础族前向数值：fp32 × {IDENTITY, SILU} × 几何
//    产物 vs 官方（models.cudnn_conv fp32 档）+ vs CPU 参考 + 路由。
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnD1CausalFwdNumerics, FloatIdentitySilu) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) SKIP_TEST(kNotReadySkipReason);
  opencuda::kernel_test::Tolerance tol;
  if (!LoadConvTolerance("fp32", &tol)) SKIP_TEST("tolerance.json 缺 cudnn_conv fp32 档");
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  struct Case {
    int n, c, L, K, act;
  };
  const std::vector<Case> cases = {
      {2, 3, 11, 4, kActIdentity},
      {1, 5, 7, 2, kActIdentity},
      {3, 2, 16, 8, kActSilu},
      {2, 4, 9, 3, kActSilu},
  };

  for (const Case& cs : cases) {
    const long long x_total = (long long)cs.n * cs.c * cs.L;
    const std::vector<double> x_vals = PatternValues((size_t)x_total);
    const std::vector<double> w_vals = PatternValues((size_t)cs.c * cs.K);
    const std::vector<double> b_vals = PatternValues((size_t)cs.c, 0.5);
    DeviceBuf dx, dw, db, dy_off, dy_prod;
    std::string error;
    if (!UploadPattern(x_vals, kDataFloat, &dx, &error)) continue;
    if (!UploadPattern(w_vals, kDataFloat, &dw, &error)) continue;
    if (!UploadPattern(b_vals, kDataFloat, &db, &error)) continue;
    std::vector<unsigned char> ysent((size_t)x_total * 4, 0x7F);
    if (!UploadDevice(ysent.data(), ysent.size(), &dy_off, &error)) continue;
    if (!UploadDevice(ysent.data(), ysent.size(), &dy_prod, &error)) continue;

    product.reset();
    const int rc_off = official.causal_fwd(nullptr, dx.ptr, dw.ptr, db.ptr,
                                           dy_off.ptr, cs.n, cs.c, cs.L, cs.K,
                                           kDataFloat, cs.act);
    const int rc_prod = product.causal_fwd(nullptr, dx.ptr, dw.ptr, db.ptr,
                                           dy_prod.ptr, cs.n, cs.c, cs.L,
                                           cs.K, kDataFloat, cs.act);
    SyncDefault();
    EXPECT_EQ(rc_off, kOcSuccess);
    EXPECT_EQ(rc_prod, kOcSuccess);
    if (rc_off != kOcSuccess || rc_prod != kOcSuccess) continue;

    const std::vector<double> off_vals = DownloadAsDouble(dy_off, kDataFloat);
    const std::vector<double> prod_vals = DownloadAsDouble(dy_prod, kDataFloat);
    // ① 产物 vs 官方。
    ExpectWithin(prod_vals, off_vals, tol, "fwd fp32 vs 官方");
    // ② 产物 vs CPU 参考（独立路径）。
    const std::vector<double> ref =
        RefCausalFwd(x_vals, w_vals, b_vals, cs.n, cs.c, cs.L, cs.K, cs.act,
                     /*layout=*/0, /*weight_major=*/0);
    ExpectWithin(prod_vals, ref, tol, "fwd fp32 vs CPU 参考");
    // ③ 路由：local Δ=1，forward 不变。
    EXPECT_EQ(product.causal_fwd_h.local(), 1ULL);
    EXPECT_EQ(product.causal_fwd_h.forward(), 0ULL);
    if (product.causal_fwd_h.local() != 1ULL && product.summary != nullptr) {
      std::fprintf(stderr, "    [diag] fwd 未走本地：reject 摘要 = %s\n",
                   product.summary(kSymCausalFwd));
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 3. 基础族前向数值：fp16/bf16（各自档位）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnD1CausalFwdNumerics, HalfBf16) {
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
  const int n = 2, c = 3, L = 11, K = 4;
  const long long x_total = (long long)n * c * L;

  for (const Case& cs : cases) {
    const std::vector<double> x_vals = PatternValues((size_t)x_total);
    const std::vector<double> w_vals = PatternValues((size_t)c * K);
    const std::vector<double> b_vals = PatternValues((size_t)c, 0.5);
    DeviceBuf dx, dw, db, dy_off, dy_prod;
    std::string error;
    if (!UploadPattern(x_vals, cs.dtype, &dx, &error)) continue;
    if (!UploadPattern(w_vals, cs.dtype, &dw, &error)) continue;
    if (!UploadPattern(b_vals, cs.dtype, &db, &error)) continue;
    const size_t es = DtypeSize(cs.dtype);
    std::vector<unsigned char> ysent((size_t)x_total * es, 0x7F);
    if (!UploadDevice(ysent.data(), ysent.size(), &dy_off, &error)) continue;
    if (!UploadDevice(ysent.data(), ysent.size(), &dy_prod, &error)) continue;

    product.reset();
    const int rc_off = official.causal_fwd(nullptr, dx.ptr, dw.ptr, db.ptr,
                                           dy_off.ptr, n, c, L, K, cs.dtype,
                                           kActIdentity);
    const int rc_prod = product.causal_fwd(nullptr, dx.ptr, dw.ptr, db.ptr,
                                           dy_prod.ptr, n, c, L, K, cs.dtype,
                                           kActIdentity);
    SyncDefault();
    EXPECT_EQ(rc_off, kOcSuccess);
    EXPECT_EQ(rc_prod, kOcSuccess);
    if (rc_off != kOcSuccess || rc_prod != kOcSuccess) continue;

    const std::vector<double> off_vals = DownloadAsDouble(dy_off, cs.dtype);
    const std::vector<double> prod_vals = DownloadAsDouble(dy_prod, cs.dtype);
    ExpectWithin(prod_vals, off_vals, *cs.tol, cs.tier_name);
    // CPU 参考：输入按 dtype 舍入后的值（官方收到的就是舍入值）。
    std::vector<unsigned char> xround, wround, bround;
    FillHost(&xround, cs.dtype, x_vals);
    FillHost(&wround, cs.dtype, w_vals);
    FillHost(&bround, cs.dtype, b_vals);
    const std::vector<double> ref =
        RefCausalFwd(ReadHost(xround, cs.dtype), ReadHost(wround, cs.dtype),
                     ReadHost(bround, cs.dtype), n, c, L, K, kActIdentity,
                     /*layout=*/0, /*weight_major=*/0);
    ExpectWithin(prod_vals, ref, *cs.tol, cs.tier_name);
    EXPECT_EQ(product.causal_fwd_h.local(), 1ULL);
    EXPECT_EQ(product.causal_fwd_h.forward(), 0ULL);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 4. 基础族反向数值：fp32 × {IDENTITY, SILU}；dx/dweight/dbias 三输出
//    vs 官方 + vs CPU 参考 + 累加语义（预填）+ 路由。
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnD1CausalBwdNumerics, FloatIdentitySiluAndAccum) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) SKIP_TEST(kNotReadySkipReason);
  opencuda::kernel_test::Tolerance tol;
  if (!LoadConvTolerance("fp32", &tol)) SKIP_TEST("tolerance.json 缺 cudnn_conv fp32 档");
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  struct Case {
    int n, c, L, K, act;
  };
  const std::vector<Case> cases = {
      {2, 3, 9, 4, kActIdentity},
      {2, 3, 9, 4, kActSilu},
      {1, 5, 7, 2, kActIdentity},
  };

  for (const Case& cs : cases) {
    const long long x_total = (long long)cs.n * cs.c * cs.L;
    const std::vector<double> x_vals = PatternValues((size_t)x_total);
    const std::vector<double> w_vals = PatternValues((size_t)cs.c * cs.K);
    const std::vector<double> b_vals = PatternValues((size_t)cs.c, 0.5);
    const std::vector<double> dy_vals = PatternValues((size_t)x_total, 0.25);
    DeviceBuf dx, dw, db, ddy;
    std::string error;
    if (!UploadPattern(x_vals, kDataFloat, &dx, &error)) continue;
    if (!UploadPattern(w_vals, kDataFloat, &dw, &error)) continue;
    if (!UploadPattern(b_vals, kDataFloat, &db, &error)) continue;
    if (!UploadPattern(dy_vals, kDataFloat, &ddy, &error)) continue;

    // 官方侧 / 产物侧各自独立的 dx/dweight/dbias（零预填 —— 增量语义）。
    DeviceBuf ddx_off, ddw_off, ddb_off, ddx_prod, ddw_prod, ddb_prod;
    std::vector<unsigned char> dxsent((size_t)x_total * 4, 0x7F);
    std::vector<unsigned char> dwzero((size_t)cs.c * cs.K * 4, 0);
    std::vector<unsigned char> dbzero((size_t)cs.c * 4, 0);
    if (!UploadDevice(dxsent.data(), dxsent.size(), &ddx_off, &error)) continue;
    if (!UploadDevice(dwzero.data(), dwzero.size(), &ddw_off, &error)) continue;
    if (!UploadDevice(dbzero.data(), dbzero.size(), &ddb_off, &error)) continue;
    if (!UploadDevice(dxsent.data(), dxsent.size(), &ddx_prod, &error)) continue;
    if (!UploadDevice(dwzero.data(), dwzero.size(), &ddw_prod, &error)) continue;
    if (!UploadDevice(dbzero.data(), dbzero.size(), &ddb_prod, &error)) continue;

    product.reset();
    const int rc_off = official.causal_bwd(
        nullptr, dx.ptr, dw.ptr, db.ptr, ddy.ptr, ddx_off.ptr, ddw_off.ptr,
        ddb_off.ptr, cs.n, cs.c, cs.L, cs.K, kDataFloat, kDataFloat, cs.act);
    const int rc_prod = product.causal_bwd(
        nullptr, dx.ptr, dw.ptr, db.ptr, ddy.ptr, ddx_prod.ptr, ddw_prod.ptr,
        ddb_prod.ptr, cs.n, cs.c, cs.L, cs.K, kDataFloat, kDataFloat, cs.act);
    SyncDefault();
    EXPECT_EQ(rc_off, kOcSuccess);
    EXPECT_EQ(rc_prod, kOcSuccess);
    if (rc_off != kOcSuccess || rc_prod != kOcSuccess) continue;

    const CausalBwdRefOut ref =
        RefCausalBwd(x_vals, w_vals, b_vals, dy_vals, cs.n, cs.c, cs.L, cs.K,
                     cs.act, /*layout=*/0, /*weight_major=*/0);
    // ① 产物 vs 官方（三输出）。
    ExpectWithin(DownloadAsDouble(ddx_prod, kDataFloat),
                 DownloadAsDouble(ddx_off, kDataFloat), tol, "bwd dx vs 官方");
    ExpectWithin(DownloadAsDouble(ddw_prod, kDataFloat),
                 DownloadAsDouble(ddw_off, kDataFloat), tol, "bwd dw vs 官方");
    ExpectWithin(DownloadAsDouble(ddb_prod, kDataFloat),
                 DownloadAsDouble(ddb_off, kDataFloat), tol, "bwd db vs 官方");
    // ② 产物 vs CPU 参考（三输出）。
    ExpectWithin(DownloadAsDouble(ddx_prod, kDataFloat), ref.dx, tol,
                 "bwd dx vs CPU 参考");
    ExpectWithin(DownloadAsDouble(ddw_prod, kDataFloat), ref.dw, tol,
                 "bwd dw vs CPU 参考");
    ExpectWithin(DownloadAsDouble(ddb_prod, kDataFloat), ref.db, tol,
                 "bwd db vs CPU 参考");
    // ③ 路由。
    EXPECT_EQ(product.causal_bwd_h.local(), 1ULL);
    EXPECT_EQ(product.causal_bwd_h.forward(), 0ULL);

    // ④ 累加语义：dweight/dbias 预填图案 → 产物结果 = 预填 + 增量。
    {
      const std::vector<double> dw_pat = PatternValues((size_t)cs.c * cs.K, 0.125);
      const std::vector<double> db_pat = PatternValues((size_t)cs.c, -0.25);
      DeviceBuf ddw2, ddb2;
      if (!UploadPattern(dw_pat, kDataFloat, &ddw2, &error)) continue;
      if (!UploadPattern(db_pat, kDataFloat, &ddb2, &error)) continue;
      const int rc2 = product.causal_bwd(
          nullptr, dx.ptr, dw.ptr, db.ptr, ddy.ptr, ddx_prod.ptr, ddw2.ptr,
          ddb2.ptr, cs.n, cs.c, cs.L, cs.K, kDataFloat, kDataFloat, cs.act);
      SyncDefault();
      EXPECT_EQ(rc2, kOcSuccess);
      if (rc2 != kOcSuccess) continue;
      std::vector<double> dw_exp = ref.dw;
      for (size_t i = 0; i < dw_exp.size(); ++i) dw_exp[i] += dw_pat[i];
      std::vector<double> db_exp = ref.db;
      for (size_t i = 0; i < db_exp.size(); ++i) db_exp[i] += db_pat[i];
      ExpectWithin(DownloadAsDouble(ddw2, kDataFloat), dw_exp, tol,
                   "bwd 累加 dw");
      ExpectWithin(DownloadAsDouble(ddb2, kDataFloat), db_exp, tol,
                   "bwd 累加 db");
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 5. Nwh 数值：产物 vs 官方（K-major 权重 —— bug-compatible）+ vs CPU 参考
//    （layout=1, weight_major=1）+ Nwh/NCL 转置等价（同逻辑数据）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnD1CausalNwhNumerics, FwdAndTransposeEquivalence) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) SKIP_TEST(kNotReadySkipReason);
  opencuda::kernel_test::Tolerance tol;
  if (!LoadConvTolerance("fp32", &tol)) SKIP_TEST("tolerance.json 缺 cudnn_conv fp32 档");
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  const int n = 2, c = 3, L = 11, K = 4;
  const long long x_total = (long long)n * c * L;
  const std::vector<double> x_nchw = PatternValues((size_t)x_total);
  // NWH 内存 = 同逻辑数据按 [n][t][c] 排。
  std::vector<double> x_nwh((size_t)n * L * c);
  for (int nn = 0; nn < n; ++nn)
    for (int t = 0; t < L; ++t)
      for (int cc = 0; cc < c; ++cc)
        x_nwh[((size_t)nn * L + t) * c + cc] =
            x_nchw[((size_t)nn * c + cc) * L + t];
  const std::vector<double> w_vals = PatternValues((size_t)c * K);
  const std::vector<double> b_vals = PatternValues((size_t)c, 0.5);

  DeviceBuf dx_nchw, dx_nwh, dw, db, dy_off, dy_prod;
  std::string error;
  if (!UploadPattern(x_nchw, kDataFloat, &dx_nchw, &error)) return;
  if (!UploadPattern(x_nwh, kDataFloat, &dx_nwh, &error)) return;
  if (!UploadPattern(w_vals, kDataFloat, &dw, &error)) return;
  if (!UploadPattern(b_vals, kDataFloat, &db, &error)) return;
  std::vector<unsigned char> ysent((size_t)x_total * 4, 0x7F);
  if (!UploadDevice(ysent.data(), ysent.size(), &dy_off, &error)) return;
  if (!UploadDevice(ysent.data(), ysent.size(), &dy_prod, &error)) return;

  product.reset();
  // 官方 Nwh（K-major 权重是官方行为 —— 我们 bug-compatible）。
  const int rc_off = official.causal_nwh_fwd(nullptr, dx_nwh.ptr, dw.ptr,
                                             db.ptr, dy_off.ptr, n, c, L, K,
                                             kDataFloat, kActIdentity);
  const int rc_prod = product.causal_nwh_fwd(nullptr, dx_nwh.ptr, dw.ptr,
                                             db.ptr, dy_prod.ptr, n, c, L, K,
                                             kDataFloat, kActIdentity);
  SyncDefault();
  EXPECT_EQ(rc_off, kOcSuccess);
  EXPECT_EQ(rc_prod, kOcSuccess);
  if (rc_off != kOcSuccess || rc_prod != kOcSuccess) return;

  const std::vector<double> off_vals = DownloadAsDouble(dy_off, kDataFloat);
  const std::vector<double> prod_vals = DownloadAsDouble(dy_prod, kDataFloat);
  ExpectWithin(prod_vals, off_vals, tol, "nwh fwd vs 官方");
  // CPU 参考（layout=1, weight_major=1）。
  const std::vector<double> ref =
      RefCausalFwd(x_nwh, w_vals, b_vals, n, c, L, K, kActIdentity,
                   /*layout=*/1, /*weight_major=*/1);
  ExpectWithin(prod_vals, ref, tol, "nwh fwd vs CPU 参考");
  EXPECT_EQ(product.causal_nwh_fwd_h.local(), 1ULL);

  // Nwh/NCL 转置等价：官方 NCL（C-major 权重）vs 官方 Nwh（K-major）——
  // 同逻辑数据下，Nwh 的 K-major 读取 == NCL 的 C-major 读取当且仅当权重
  // 缓冲按 K-major 排。这里验证：把 NCL 权重按 K-major 重排后喂 Nwh，
  // 输出应与 NCL 输出转置对应。
  std::vector<double> w_kmajor((size_t)c * K);
  for (int cc = 0; cc < c; ++cc)
    for (int k = 0; k < K; ++k) w_kmajor[(size_t)k * c + cc] = w_vals[(size_t)cc * K + k];
  DeviceBuf dw_km, dy_nchw_off;
  if (!UploadPattern(w_kmajor, kDataFloat, &dw_km, &error)) return;
  if (!UploadDevice(ysent.data(), ysent.size(), &dy_nchw_off, &error)) return;
  const int rc_nchw = official.causal_fwd(nullptr, dx_nchw.ptr, dw.ptr,
                                          db.ptr, dy_nchw_off.ptr, n, c, L, K,
                                          kDataFloat, kActIdentity);
  const int rc_nwh_km = official.causal_nwh_fwd(nullptr, dx_nwh.ptr, dw_km.ptr,
                                                db.ptr, dy_off.ptr, n, c, L, K,
                                                kDataFloat, kActIdentity);
  SyncDefault();
  EXPECT_EQ(rc_nchw, kOcSuccess);
  EXPECT_EQ(rc_nwh_km, kOcSuccess);
  if (rc_nchw == kOcSuccess && rc_nwh_km == kOcSuccess) {
    const std::vector<double> y_nchw = DownloadAsDouble(dy_nchw_off, kDataFloat);
    const std::vector<double> y_nwh = DownloadAsDouble(dy_off, kDataFloat);
    // 转置对应：y_nwh[n][t][c] == y_nchw[n][c][t]。
    std::vector<double> y_nwh_t((size_t)x_total);
    for (int nn = 0; nn < n; ++nn)
      for (int t = 0; t < L; ++t)
        for (int cc = 0; cc < c; ++cc)
          y_nwh_t[((size_t)nn * c + cc) * L + t] =
              y_nwh[((size_t)nn * L + t) * c + cc];
    ExpectWithin(y_nwh_t, y_nchw, tol, "nwh(K-major 权重) vs nchw 转置");
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 5b. Nwh 反向数值：产物 vs 官方（dx/dweight/dbias 直比 —— 两者均 K-major
//     缓冲）+ vs CPU 参考（dx/dbias 直比；dweight 转置参考交叉 —— 官方/产物
//     Nwh 的 dweight 缓冲按 [k·dim+c] 存，参考按 [c·K+k] 存）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnD1CausalNwhNumerics, Backward) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) SKIP_TEST(kNotReadySkipReason);
  opencuda::kernel_test::Tolerance tol;
  if (!LoadConvTolerance("fp32", &tol)) SKIP_TEST("tolerance.json 缺 cudnn_conv fp32 档");
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  const int n = 2, c = 3, L = 9, K = 4;
  const long long x_total = (long long)n * c * L;
  // NWH 布局数据（[n][L][c]）。
  std::vector<double> x_nwh((size_t)x_total), dy_nwh((size_t)x_total);
  {
    const std::vector<double> x_nchw = PatternValues((size_t)x_total);
    const std::vector<double> dy_nchw = PatternValues((size_t)x_total, 0.25);
    for (int nn = 0; nn < n; ++nn)
      for (int t = 0; t < L; ++t)
        for (int cc = 0; cc < c; ++cc) {
          x_nwh[((size_t)nn * L + t) * c + cc] =
              x_nchw[((size_t)nn * c + cc) * L + t];
          dy_nwh[((size_t)nn * L + t) * c + cc] =
              dy_nchw[((size_t)nn * c + cc) * L + t];
        }
  }
  const std::vector<double> w_vals = PatternValues((size_t)c * K);
  const std::vector<double> b_vals = PatternValues((size_t)c, 0.5);

  DeviceBuf dx, dw, db, ddy;
  std::string error;
  if (!UploadPattern(x_nwh, kDataFloat, &dx, &error)) return;
  if (!UploadPattern(w_vals, kDataFloat, &dw, &error)) return;
  if (!UploadPattern(b_vals, kDataFloat, &db, &error)) return;
  if (!UploadPattern(dy_nwh, kDataFloat, &ddy, &error)) return;

  DeviceBuf ddx_off, ddw_off, ddb_off, ddx_prod, ddw_prod, ddb_prod;
  std::vector<unsigned char> dxsent((size_t)x_total * 4, 0x7F);
  std::vector<unsigned char> dwzero((size_t)c * K * 4, 0);
  std::vector<unsigned char> dbzero((size_t)c * 4, 0);
  if (!UploadDevice(dxsent.data(), dxsent.size(), &ddx_off, &error)) return;
  if (!UploadDevice(dwzero.data(), dwzero.size(), &ddw_off, &error)) return;
  if (!UploadDevice(dbzero.data(), dbzero.size(), &ddb_off, &error)) return;
  if (!UploadDevice(dxsent.data(), dxsent.size(), &ddx_prod, &error)) return;
  if (!UploadDevice(dwzero.data(), dwzero.size(), &ddw_prod, &error)) return;
  if (!UploadDevice(dbzero.data(), dbzero.size(), &ddb_prod, &error)) return;

  product.reset();
  const int rc_off = official.causal_nwh_bwd(
      nullptr, dx.ptr, dw.ptr, db.ptr, ddy.ptr, ddx_off.ptr, ddw_off.ptr,
      ddb_off.ptr, n, c, L, K, kDataFloat, kDataFloat, kActIdentity);
  const int rc_prod = product.causal_nwh_bwd(
      nullptr, dx.ptr, dw.ptr, db.ptr, ddy.ptr, ddx_prod.ptr, ddw_prod.ptr,
      ddb_prod.ptr, n, c, L, K, kDataFloat, kDataFloat, kActIdentity);
  SyncDefault();
  EXPECT_EQ(rc_off, kOcSuccess);
  EXPECT_EQ(rc_prod, kOcSuccess);
  if (rc_off != kOcSuccess || rc_prod != kOcSuccess) return;

  // ① 产物 vs 官方（三输出直比 —— 两者均 K-major dweight 缓冲）。
  ExpectWithin(DownloadAsDouble(ddx_prod, kDataFloat),
               DownloadAsDouble(ddx_off, kDataFloat), tol, "nwh bwd dx vs 官方");
  ExpectWithin(DownloadAsDouble(ddw_prod, kDataFloat),
               DownloadAsDouble(ddw_off, kDataFloat), tol, "nwh bwd dw vs 官方");
  ExpectWithin(DownloadAsDouble(ddb_prod, kDataFloat),
               DownloadAsDouble(ddb_off, kDataFloat), tol, "nwh bwd db vs 官方");

  // ② 产物 vs CPU 参考（layout=1, weight_major=1）。
  const CausalBwdRefOut ref =
      RefCausalBwd(x_nwh, w_vals, b_vals, dy_nwh, n, c, L, K, kActIdentity,
                   /*layout=*/1, /*weight_major=*/1);
  ExpectWithin(DownloadAsDouble(ddx_prod, kDataFloat), ref.dx, tol,
               "nwh bwd dx vs CPU 参考");
  ExpectWithin(DownloadAsDouble(ddb_prod, kDataFloat), ref.db, tol,
               "nwh bwd db vs CPU 参考");
  // dweight：产物/官方缓冲按 [k·dim+c] 存；参考按 [c·K+k] 存 → 转置参考交叉。
  std::vector<double> ref_dw_kmajor((size_t)c * K, 0.0);
  for (int cc = 0; cc < c; ++cc)
    for (int k = 0; k < K; ++k)
      ref_dw_kmajor[(size_t)k * c + cc] = ref.dw[(size_t)cc * K + k];
  ExpectWithin(DownloadAsDouble(ddw_prod, kDataFloat), ref_dw_kmajor, tol,
               "nwh bwd dw vs CPU 参考(转置)");
  EXPECT_EQ(product.causal_nwh_bwd_h.local(), 1ULL);
  EXPECT_EQ(product.causal_nwh_bwd_h.forward(), 0ULL);
}

// ════════════════════════════════════════════════════════════════════════════
// 6. B2B 数值：前向 y/yGated + 反向 dx/dwp/dwm/dsb vs 官方 + vs CPU 参考。
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnD1B2BNumerics, FwdAndBwd) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) SKIP_TEST(kNotReadySkipReason);
  opencuda::kernel_test::Tolerance tol;
  if (!LoadConvTolerance("fp32", &tol)) SKIP_TEST("tolerance.json 缺 cudnn_conv fp32 档");
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  struct Case {
    int b, d, L, kp, km;
  };
  const std::vector<Case> cases = {
      {2, 4, 9, 3, 5},
      {1, 3, 7, 2, 3},
      {2, 2, 12, 4, 8},
  };

  for (const Case& cs : cases) {
    const size_t x_total = (size_t)cs.b * cs.d * 3 * cs.L;
    const size_t y_total = (size_t)cs.b * cs.d * cs.L;
    const std::vector<double> x_vals = PatternValues(x_total);
    const std::vector<double> wp_vals = PatternValues((size_t)cs.d * 3 * cs.kp);
    const std::vector<double> wm_vals = PatternValues((size_t)cs.d * cs.km);
    const std::vector<double> sb_vals = PatternValues((size_t)cs.d, 0.5);
    const std::vector<double> dy_vals = PatternValues(y_total, 0.25);

    DeviceBuf dx, dwp, dwm, dsb, dyf_off, dyf_prod, dyg_off, dyg_prod;
    std::string error;
    if (!UploadPattern(x_vals, kDataFloat, &dx, &error)) continue;
    if (!UploadPattern(wp_vals, kDataFloat, &dwp, &error)) continue;
    if (!UploadPattern(wm_vals, kDataFloat, &dwm, &error)) continue;
    if (!UploadPattern(sb_vals, kDataFloat, &dsb, &error)) continue;
    std::vector<unsigned char> ysent(y_total * 4, 0x7F);
    if (!UploadDevice(ysent.data(), ysent.size(), &dyf_off, &error)) continue;
    if (!UploadDevice(ysent.data(), ysent.size(), &dyf_prod, &error)) continue;
    if (!UploadDevice(ysent.data(), ysent.size(), &dyg_off, &error)) continue;
    if (!UploadDevice(ysent.data(), ysent.size(), &dyg_prod, &error)) continue;

    // ── 前向 ──
    product.reset();
    const int rc_off_f = official.b2b_fwd(nullptr, dx.ptr, dwp.ptr, dwm.ptr,
                                          dsb.ptr, dyf_off.ptr, dyg_off.ptr,
                                          cs.b, cs.d, cs.L, cs.kp, cs.km,
                                          kDataFloat);
    const int rc_prod_f = product.b2b_fwd(nullptr, dx.ptr, dwp.ptr, dwm.ptr,
                                          dsb.ptr, dyf_prod.ptr, dyg_prod.ptr,
                                          cs.b, cs.d, cs.L, cs.kp, cs.km,
                                          kDataFloat);
    SyncDefault();
    EXPECT_EQ(rc_off_f, kOcSuccess);
    EXPECT_EQ(rc_prod_f, kOcSuccess);
    if (rc_off_f != kOcSuccess || rc_prod_f != kOcSuccess) continue;

    const B2BFwdRefOut ref_f =
        RefB2BFwd(x_vals, wp_vals, wm_vals, sb_vals, cs.b, cs.d, cs.L, cs.kp,
                  cs.km);
    ExpectWithin(DownloadAsDouble(dyf_prod, kDataFloat),
                 DownloadAsDouble(dyf_off, kDataFloat), tol, "b2b fwd y vs 官方");
    ExpectWithin(DownloadAsDouble(dyg_prod, kDataFloat),
                 DownloadAsDouble(dyg_off, kDataFloat), tol, "b2b fwd yGated vs 官方");
    ExpectWithin(DownloadAsDouble(dyf_prod, kDataFloat), ref_f.y, tol,
                 "b2b fwd y vs CPU 参考");
    ExpectWithin(DownloadAsDouble(dyg_prod, kDataFloat), ref_f.yg, tol,
                 "b2b fwd yGated vs CPU 参考");
    EXPECT_EQ(product.b2b_fwd_h.local(), 1ULL);

    // ── 反向（y 用官方前向的输出 —— 与框架保存 y 的路径一致）──
    DeviceBuf ddy, ddx_off, ddwp_off, ddwm_off, ddsb_off;
    DeviceBuf ddx_prod, ddwp_prod, ddwm_prod, ddsb_prod;
    if (!UploadPattern(dy_vals, kDataFloat, &ddy, &error)) continue;
    std::vector<unsigned char> dxsent(x_total * 4, 0x7F);
    std::vector<unsigned char> dwzero((size_t)cs.d * 3 * cs.kp * 4, 0);
    std::vector<unsigned char> dwmzero((size_t)cs.d * cs.km * 4, 0);
    std::vector<unsigned char> dsbzero((size_t)cs.d * 4, 0);
    if (!UploadDevice(dxsent.data(), dxsent.size(), &ddx_off, &error)) continue;
    if (!UploadDevice(dwzero.data(), dwzero.size(), &ddwp_off, &error)) continue;
    if (!UploadDevice(dwmzero.data(), dwmzero.size(), &ddwm_off, &error)) continue;
    if (!UploadDevice(dsbzero.data(), dsbzero.size(), &ddsb_off, &error)) continue;
    if (!UploadDevice(dxsent.data(), dxsent.size(), &ddx_prod, &error)) continue;
    if (!UploadDevice(dwzero.data(), dwzero.size(), &ddwp_prod, &error)) continue;
    if (!UploadDevice(dwmzero.data(), dwmzero.size(), &ddwm_prod, &error)) continue;
    if (!UploadDevice(dsbzero.data(), dsbzero.size(), &ddsb_prod, &error)) continue;

    const int rc_off_b = official.b2b_bwd(
        nullptr, dx.ptr, dwp.ptr, dwm.ptr, dsb.ptr, dyf_off.ptr, ddy.ptr,
        ddx_off.ptr, ddwp_off.ptr, ddwm_off.ptr, ddsb_off.ptr, cs.b, cs.d,
        cs.L, cs.kp, cs.km, kDataFloat, kDataFloat);
    const int rc_prod_b = product.b2b_bwd(
        nullptr, dx.ptr, dwp.ptr, dwm.ptr, dsb.ptr, dyf_prod.ptr, ddy.ptr,
        ddx_prod.ptr, ddwp_prod.ptr, ddwm_prod.ptr, ddsb_prod.ptr, cs.b, cs.d,
        cs.L, cs.kp, cs.km, kDataFloat, kDataFloat);
    SyncDefault();
    EXPECT_EQ(rc_off_b, kOcSuccess);
    EXPECT_EQ(rc_prod_b, kOcSuccess);
    if (rc_off_b != kOcSuccess || rc_prod_b != kOcSuccess) continue;

    const B2BBwdRefOut ref_b = RefB2BBwd(
        x_vals, wp_vals, wm_vals, sb_vals,
        DownloadAsDouble(dyf_prod, kDataFloat), dy_vals, cs.b, cs.d, cs.L,
        cs.kp, cs.km);
    ExpectWithin(DownloadAsDouble(ddx_prod, kDataFloat),
                 DownloadAsDouble(ddx_off, kDataFloat), tol, "b2b bwd dx vs 官方");
    ExpectWithin(DownloadAsDouble(ddwp_prod, kDataFloat),
                 DownloadAsDouble(ddwp_off, kDataFloat), tol, "b2b bwd dwp vs 官方");
    ExpectWithin(DownloadAsDouble(ddwm_prod, kDataFloat),
                 DownloadAsDouble(ddwm_off, kDataFloat), tol, "b2b bwd dwm vs 官方");
    ExpectWithin(DownloadAsDouble(ddsb_prod, kDataFloat),
                 DownloadAsDouble(ddsb_off, kDataFloat), tol, "b2b bwd dsb vs 官方");
    ExpectWithin(DownloadAsDouble(ddx_prod, kDataFloat), ref_b.dx, tol,
                 "b2b bwd dx vs CPU 参考");
    ExpectWithin(DownloadAsDouble(ddwp_prod, kDataFloat), ref_b.dwp, tol,
                 "b2b bwd dwp vs CPU 参考");
    ExpectWithin(DownloadAsDouble(ddwm_prod, kDataFloat), ref_b.dwm, tol,
                 "b2b bwd dwm vs CPU 参考");
    ExpectWithin(DownloadAsDouble(ddsb_prod, kDataFloat), ref_b.dsb, tol,
                 "b2b bwd dsb vs CPU 参考");
    EXPECT_EQ(product.b2b_bwd_h.local(), 1ULL);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 7. 路由：非准入 → 转发 + 对应 reason Δ（rc 与官方一致）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnD1CausalRouting, RejectsForwardWithReason) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) SKIP_TEST(kNotReadySkipReason);
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  const int n = 1, c = 2, L = 8, K = 4;
  const long long x_total = (long long)n * c * L;
  const std::vector<double> x_vals = PatternValues((size_t)x_total);
  const std::vector<double> w_vals = PatternValues((size_t)c * K);
  const std::vector<double> b_vals = PatternValues((size_t)c, 0.5);
  DeviceBuf dx, dw, db, dy;
  std::string error;
  if (!UploadPattern(x_vals, kDataFloat, &dx, &error)) return;
  if (!UploadPattern(w_vals, kDataFloat, &dw, &error)) return;
  if (!UploadPattern(b_vals, kDataFloat, &db, &error)) return;
  std::vector<unsigned char> ysent((size_t)x_total * 4, 0x7F);
  if (!UploadDevice(ysent.data(), ysent.size(), &dy, &error)) return;

  struct RejectCase {
    const char* name;
    int which;  // 0=fwd 1=bwd 2=nwh_fwd 3=nwh_bwd 4=b2b_fwd 5=b2b_bwd
    int kernel_size;
    int dtype;
    int dw_dtype;
    int act;
    bool null_y;
    int expect_sym;
    int expect_reason;
  };
  const std::vector<RejectCase> cases = {
      {"fwd_K1", 0, 1, kDataFloat, kDataFloat, kActIdentity, false,
       kSymCausalFwd, kRjKernelSize},
      {"fwd_K257", 0, 257, kDataFloat, kDataFloat, kActIdentity, false,
       kSymCausalFwd, kRjKernelSize},
      {"fwd_dtype_double", 0, K, kDataDouble, kDataFloat, kActIdentity, false,
       kSymCausalFwd, kRjDataType},
      {"fwd_act2", 0, K, kDataFloat, kDataFloat, 2, false, kSymCausalFwd,
       kRjActivation},
      {"fwd_null_y", 0, K, kDataFloat, kDataFloat, kActIdentity, true,
       kSymCausalFwd, kRjNullPointer},
      {"bwd_dwdt_half", 1, K, kDataFloat, kDataHalf, kActIdentity, false,
       kSymCausalBwd, kRjDwDataType},
      {"bwd_K257", 1, 257, kDataFloat, kDataFloat, kActIdentity, false,
       kSymCausalBwd, kRjKernelSize},
      {"nwhbwd_K129", 3, 129, kDataFloat, kDataFloat, kActIdentity, false,
       kSymCausalNwhBwd, kRjKernelSize},
      // nwh_fwd K=129：官方在 129 干净（nwhfwdmem 探针）→ 转发后 rc=0 一致。
      {"nwhfwd_K129", 2, 129, kDataFloat, kDataFloat, kActIdentity, false,
       kSymCausalNwhFwd, kRjKernelSize},
  };

  for (const RejectCase& rc : cases) {
    product.reset();
    int rc_off = -999, rc_prod = -999;
    void* py_off = rc.null_y ? nullptr : dy.ptr;
    void* py_prod = rc.null_y ? nullptr : dy.ptr;
    switch (rc.which) {
      case 0:  // fwd
        rc_off = official.causal_fwd(nullptr, dx.ptr, dw.ptr, db.ptr, py_off,
                                     n, c, L, rc.kernel_size, rc.dtype, rc.act);
        rc_prod = product.causal_fwd(nullptr, dx.ptr, dw.ptr, db.ptr, py_prod,
                                     n, c, L, rc.kernel_size, rc.dtype, rc.act);
        break;
      case 1: {  // bwd
        DeviceBuf ddx, ddw, ddb, ddy;
        std::vector<unsigned char> dwz((size_t)c * rc.kernel_size * 4, 0);
        std::vector<unsigned char> dbz((size_t)c * 4, 0);
        if (rc.kernel_size <= 0) continue;
        if (!UploadDevice(ysent.data(), ysent.size(), &ddx, &error)) continue;
        if (!UploadDevice(dwz.data(), dwz.size(), &ddw, &error)) continue;
        if (!UploadDevice(dbz.data(), dbz.size(), &ddb, &error)) continue;
        if (!UploadPattern(PatternValues((size_t)x_total, 0.25), kDataFloat,
                           &ddy, &error))
          continue;
        rc_off = official.causal_bwd(nullptr, dx.ptr, dw.ptr, db.ptr,
                                     ddy.ptr, ddx.ptr, ddw.ptr, ddb.ptr, n, c,
                                     L, rc.kernel_size, rc.dtype, rc.dw_dtype,
                                     rc.act);
        rc_prod = product.causal_bwd(nullptr, dx.ptr, dw.ptr, db.ptr,
                                     ddy.ptr, ddx.ptr, ddw.ptr, ddb.ptr, n, c,
                                     L, rc.kernel_size, rc.dtype, rc.dw_dtype,
                                     rc.act);
        break;
      }
      case 2:  // nwh_fwd
        rc_off = official.causal_nwh_fwd(nullptr, dx.ptr, dw.ptr, db.ptr,
                                         py_off, n, c, L, rc.kernel_size,
                                         rc.dtype, rc.act);
        rc_prod = product.causal_nwh_fwd(nullptr, dx.ptr, dw.ptr, db.ptr,
                                         py_prod, n, c, L, rc.kernel_size,
                                         rc.dtype, rc.act);
        break;
      case 3: {  // nwh_bwd
        DeviceBuf ddx, ddw, ddb, ddy;
        std::vector<unsigned char> dwz((size_t)c * rc.kernel_size * 4, 0);
        std::vector<unsigned char> dbz((size_t)c * 4, 0);
        if (rc.kernel_size <= 0) continue;
        if (!UploadDevice(ysent.data(), ysent.size(), &ddx, &error)) continue;
        if (!UploadDevice(dwz.data(), dwz.size(), &ddw, &error)) continue;
        if (!UploadDevice(dbz.data(), dbz.size(), &ddb, &error)) continue;
        if (!UploadPattern(PatternValues((size_t)x_total, 0.25), kDataFloat,
                           &ddy, &error))
          continue;
        rc_off = official.causal_nwh_bwd(nullptr, dx.ptr, dw.ptr, db.ptr,
                                         ddy.ptr, ddx.ptr, ddw.ptr, ddb.ptr, n,
                                         c, L, rc.kernel_size, rc.dtype,
                                         rc.dw_dtype, rc.act);
        rc_prod = product.causal_nwh_bwd(nullptr, dx.ptr, dw.ptr, db.ptr,
                                         ddy.ptr, ddx.ptr, ddw.ptr, ddb.ptr, n,
                                         c, L, rc.kernel_size, rc.dtype,
                                         rc.dw_dtype, rc.act);
        break;
      }
      default:
        continue;
    }
    SyncDefault();
    // rc 必须与官方一致（转发 = 官方行为）。
    EXPECT_EQ(rc_prod, rc_off);
    // 路由：forward Δ=1，local 不变，对应 reason Δ=1。
    const SymHooks* h = nullptr;
    switch (rc.expect_sym) {
      case kSymCausalFwd: h = &product.causal_fwd_h; break;
      case kSymCausalBwd: h = &product.causal_bwd_h; break;
      case kSymCausalNwhFwd: h = &product.causal_nwh_fwd_h; break;
      case kSymCausalNwhBwd: h = &product.causal_nwh_bwd_h; break;
      case kSymB2BCausalFwd: h = &product.b2b_fwd_h; break;
      case kSymB2BCausalBwd: h = &product.b2b_bwd_h; break;
      default: break;
    }
    if (h != nullptr) {
      EXPECT_EQ(h->forward(), 1ULL);
      EXPECT_EQ(h->local(), 0ULL);
      EXPECT_EQ(h->reject(rc.expect_reason), 1ULL);
      if (h->forward() != 1ULL && product.summary != nullptr) {
        std::fprintf(stderr, "    [diag] %s 未转发：摘要 = %s\n", rc.name,
                     product.summary(rc.expect_sym));
      }
    }
  }
}
