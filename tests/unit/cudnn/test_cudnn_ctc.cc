// OpenCuda · 单元测试 · cuDNN legacy CTC 损失族（SA-0148 · T-cudnn-v1-xl-ctc）
//
// 被测符号（2 个；本批分类 = 2 hybrid → 全部 W→T）：
//   cudnnCTCLoss    （src/libcudart/cudnn/cudnn_ctc_loss.cc）
//   cudnnCTCLoss_v8 （src/libcudart/cudnn/cudnn_ctc_loss_v8.cc）
// 证据链：docs/reports/surface/SA-0148.md。
//
// ── 四层验证（与 test_cudnn_mha.cc 同构）────────────────────────────────────
//   1. **产物绑定**（ELF 解析）：2 符号 = STB_GLOBAL（W→T）+ 10 钩子在产物
//      .dynsym。**文件级 ELF 解析**，不需 dlopen / GPU / 改名副本 → 场景 A/B 都跑。
//   2. **数值差分**（逐符号）：产物 vs 官方（models.cudnn_conv fp32 档
//      rtol=1e-5/atol=1e-4 —— 实测一致性 ~1e-6，余量 ≥100×）+ 产物 vs 主机
//      double 参照（独立交叉 —— 双独立互证）。需 GPU + 改名副本。
//      形状族 = suite 探针钉死的 4 族（末类标签 / 重复标签 / N=2 多字母表 /
//      A=2 最小字母表）。
//   3. **路由**（准入→本地钩子 Δ；退化→转发 + reason Δ + rc 与官方一致）。
//      需改名副本。拒绝面只用**官方不崩**的路径（label=0 / OOB / algo=7 /
//      ws 不足 —— fail 探针钉死官方段错误路径不进共享套件，红线 D）。
//   4. **确定性**：同输入 5 次重跑 bitwise 一致（det 探针钉死 algo0 确定性；
//      纪律⑳：bitwise 断言复跑 ≥5 次）。
//
// ── 场景 A/B 双验（红线 C）──────────────────────────────────────────────────────
//   场景 A（无 OPENCUDA_REAL_LIB_DIR、/opt/opencuda/cuda-real 不存在）：
//     绑定测试照跑；数值/路由/确定性测试**优雅 SKIP**（缺改名副本）。
//   场景 B：全套跑。
//
// ── 为什么声明要「转录」而不是 include <cudnn.h> ─────────────────────────────
//
// 单测目标 opencuda_unit_tests 的 include 路径**没有** cuDNN 头目录 → 本文件按
// 官方公开头文件抄录声明（AGENTS.md §7.2「引用官方头文件只复制声明」）。
// 出处：pip nvidia-cudnn-cu13 的官方头 cudnn_adv.h（cuDNN 9.24）。
// 数值改动 = 改变测试语义。
//
// ── 语义 grounding（SA-0148 探针钉死；全表 docs/reports/surface/SA-0148.md）──
//
//   * CTC forward-backward（公开算法 Graves 2006）；blank = **0**（探针钉死，
//     非 A-1）；折叠序 = runs-first；接受态 {2U-1, 2U}；「直接前进」边仅当
//     y[k+1] != y[k]（fx2）；**无** 2U 回入边（runs-first 下完成后重发末标签
//     会多出一个尾部标签）。
//   * cost = -log Z（NONE：p 原样；SOFTMAX：p = softmax）。
//   * 梯度（NONE）：official = g + p·1[g==0]（修正项 = 官方行为，经验规则 +
//     结构验证 —— 修正集 = 零后验类；机制未解释，报告申报）。
//   * 梯度（SOFTMAX）：official = Jacobian∘g = p·(g - Σ p·g)。
//   * 写入域：costs[n]；gradients 仅 t < inputLengths[n]（t ≥ L 槽位官方不碰）。
//   * OOB（L < minLen(y) = U + 相邻重复对数）：官方 cost=0 / grads 零或跳过 →
//     准入拒绝 → 转发（本测试只验路由，不验 OOB 数值）。

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <utility>
#include <vector>

#include "cublaslt/cublas_test_support.h"
#include "common/common_path.h"
#include "kernels/cuda_driver_test_support.h"
#include "test_framework.h"
#include "test_tolerance_path.h"
#include "cudnn/conv_tolerance.h"

// conv_tolerance.h 的容差读取（models.cudnn_conv 档；SA-0127 hermetic 解析）。
using opencuda::cudnn_test::LoadConvTolerance;

// ── 流式 EXPECT 宏（本 TU 重定义；与 test_cudnn_mha.cc 同款）────────────────
namespace oc_stream {
struct Assert {
  bool failed;
  const char* file;
  int line;
  std::string expr;
  ~Assert() {
    if (failed) ::opencuda::test::ReportFailure(file, line, expr);
  }
  template <class T>
  Assert& operator<<(const T&) {
    return *this;
  }
};
}  // namespace oc_stream

#undef EXPECT_TRUE
#define EXPECT_TRUE(expr) \
  ::oc_stream::Assert{!(expr), __FILE__, __LINE__, "EXPECT_TRUE(" #expr ")"}

#undef EXPECT_FALSE
#define EXPECT_FALSE(expr) \
  ::oc_stream::Assert{(expr), __FILE__, __LINE__, "EXPECT_FALSE(" #expr ")"}

#undef EXPECT_EQ
#define EXPECT_EQ(a, b) \
  ::oc_stream::Assert{!((a) == (b)), __FILE__, __LINE__, \
                      "EXPECT_EQ(" #a ", " #b ")"}

#undef EXPECT_NE
#define EXPECT_NE(a, b) \
  ::oc_stream::Assert{!((a) != (b)), __FILE__, __LINE__, \
                      "EXPECT_NE(" #a ", " #b ")"}

namespace {

using opencuda::cublas_test::QueryDynamicSymbol;
using opencuda::cublas_test::RenamedCopyPath;
using opencuda::cublas_test::SymbolBinding;

// ════════════════════════════════════════════════════════════════════════════
// 官方类型/数值转录（出处：cuDNN 官方公开头 cudnn_adv.h / cudnn_graph.h）
// ════════════════════════════════════════════════════════════════════════════
constexpr int kOcSuccess = 0;
constexpr int kOcBadParam = 2000;
constexpr int kOcNotSupported = 3000;

constexpr int kDataFloat = 0;

constexpr int kLossNormNone = 0;
constexpr int kLossNormSoftmax = 1;
constexpr int kCtcZeroOob = 0;
constexpr int kCtcSkipOob = 1;
constexpr int kAlgoDet = 0;
constexpr int kAlgoNonDet = 1;

constexpr char kCudnnSoname[] = "libcudnn.so.9";

const char* kNotReadySkipReason =
    "产物或官方改名副本未就绪（补救：① 先跑 tools/forward/prepare_real_libs.py "
    "准备改名副本；② 或 export OPENCUDA_REAL_LIB_DIR=<含改名副本的目录>）";

// 准入拒绝原因（与 cudnn_ctc_admit_stats.h 的枚举逐字对应 —— 只读转录）。
constexpr int kRjNullHandle = 0;
constexpr int kRjNullPointer = 1;
constexpr int kRjDescGetter = 2;
constexpr int kRjDataType = 3;
constexpr int kRjRank = 4;
constexpr int kRjLayout = 5;
constexpr int kRjCompType = 6;
constexpr int kRjNormMode = 7;
constexpr int kRjAlgo = 8;
constexpr int kRjShape = 9;
constexpr int kRjLabels = 10;
constexpr int kRjOob = 11;
constexpr int kRjGradPair = 12;
constexpr int kRjWorkspace = 13;
constexpr int kRjLaunchNoContext = 14;
constexpr int kRjLaunchFail = 15;

// ════════════════════════════════════════════════════════════════════════════
// 函数指针类型（参数/返回按官方声明转录；枚举用 int/void* 承载 —— ABI 逐位一致）
// ════════════════════════════════════════════════════════════════════════════
using CtcLossFn = int (*)(void*, void*, const void*, const int*, const int*,
                          const int*, void*, void*, void*, int, void*, void*,
                          size_t);
using CtcLossV8Fn = int (*)(void*, int, void*, void*, const void*, const int*,
                            const int*, const int*, void*, void*, void*,
                            size_t, void*);
using CreateHandleFn = int (*)(void**);
using DestroyHandleFn = int (*)(void*);
using CreateCtcFn = int (*)(void**);
using DestroyCtcFn = int (*)(void*);
using SetCtcV9Fn = int (*)(void*, int, int, int, int);
using GetCtcV9Fn = int (*)(void*, int*, int*, int*, int*);
using CreateTensorFn = int (*)(void**);
using DestroyTensorFn = int (*)(void*);
using SetTensorNdFn = int (*)(void*, int, int, const int*, const int*);
using GetTensorNdFn = int (*)(void*, int, int*, int*, int*, int*);
using WsSizeFn = int (*)(void*, void*, void*, const int*, const int*,
                         const int*, int, void*, size_t*);
using WsSizeV8Fn = int (*)(void*, int, void*, void*, void*, size_t*);

// 钩子。
using CountFn = unsigned long long (*)(void);
using RejectCountFn = unsigned long long (*)(int);
using ResetFn = void (*)(void);
using SummaryFn = const char* (*)(int);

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

struct SymHooks {
  CountFn local = nullptr;
  CountFn forward = nullptr;
  CountFn fail = nullptr;
  RejectCountFn reject = nullptr;
  bool Ready() const {
    return local && forward && fail && reject;
  }
};

struct CtcApi {
  CtcLossFn loss = nullptr;
  CtcLossV8Fn loss_v8 = nullptr;
  SymHooks loss_h, loss_v8_h;
  ResetFn reset = nullptr;
  SummaryFn summary = nullptr;
  std::string path;

  bool Ready() const {
    return !path.empty() && loss && loss_v8 && reset && summary &&
           loss_h.Ready() && loss_v8_h.Ready();
  }
};

CtcApi LoadProduct() {
  CtcApi api;
  api.path = PickCudnnProductPath();
  if (api.path.empty()) {
    return api;
  }
  void* handle = dlopen(api.path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    return api;
  }
  api.loss = reinterpret_cast<CtcLossFn>(dlsym(handle, "cudnnCTCLoss"));
  api.loss_v8 =
      reinterpret_cast<CtcLossV8Fn>(dlsym(handle, "cudnnCTCLoss_v8"));
  api.reset =
      reinterpret_cast<ResetFn>(dlsym(handle, "opencuda_cudnn_ctc_admit_reset_stats"));
  api.summary =
      reinterpret_cast<SummaryFn>(dlsym(handle, "opencuda_cudnn_ctc_admit_reject_summary"));
  auto hooks = [&](SymHooks* h, const char* base) {
    std::string b(base);
    h->local = reinterpret_cast<CountFn>(dlsym(handle, (b + "_local_count").c_str()));
    h->forward =
        reinterpret_cast<CountFn>(dlsym(handle, (b + "_forward_count").c_str()));
    h->fail = reinterpret_cast<CountFn>(dlsym(handle, (b + "_fail_count").c_str()));
    h->reject =
        reinterpret_cast<RejectCountFn>(dlsym(handle, (b + "_admit_reject_count").c_str()));
  };
  hooks(&api.loss_h, "opencuda_cudnn_ctc_loss");
  hooks(&api.loss_v8_h, "opencuda_cudnn_ctc_loss_v8");
  return api;
}

struct OfficialApi {
  CtcLossFn loss = nullptr;
  CtcLossV8Fn loss_v8 = nullptr;
  CreateHandleFn create = nullptr;
  DestroyHandleFn destroy = nullptr;
  CreateCtcFn create_ctc = nullptr;
  DestroyCtcFn destroy_ctc = nullptr;
  SetCtcV9Fn set_ctc_v9 = nullptr;
  GetCtcV9Fn get_ctc_v9 = nullptr;
  CreateTensorFn create_tensor = nullptr;
  DestroyTensorFn destroy_tensor = nullptr;
  SetTensorNdFn set_tensor_nd = nullptr;
  GetTensorNdFn get_tensor_nd = nullptr;
  WsSizeFn ws_size = nullptr;
  WsSizeV8Fn ws_size_v8 = nullptr;
  void* handle = nullptr;

  bool Ready() const {
    return loss && loss_v8 && create && destroy && create_ctc && destroy_ctc &&
           set_ctc_v9 && get_ctc_v9 && create_tensor && destroy_tensor &&
           set_tensor_nd && get_tensor_nd && ws_size && ws_size_v8;
  }
};

OfficialApi LoadOfficial() {
  OfficialApi api;
  api.loss = OfficialSym<CtcLossFn>("cudnnCTCLoss");
  api.loss_v8 = OfficialSym<CtcLossV8Fn>("cudnnCTCLoss_v8");
  api.create = OfficialSym<CreateHandleFn>("cudnnCreate");
  api.destroy = OfficialSym<DestroyHandleFn>("cudnnDestroy");
  api.create_ctc = OfficialSym<CreateCtcFn>("cudnnCreateCTCLossDescriptor");
  api.destroy_ctc = OfficialSym<DestroyCtcFn>("cudnnDestroyCTCLossDescriptor");
  api.set_ctc_v9 = OfficialSym<SetCtcV9Fn>("cudnnSetCTCLossDescriptor_v9");
  api.get_ctc_v9 = OfficialSym<GetCtcV9Fn>("cudnnGetCTCLossDescriptor_v9");
  api.create_tensor =
      OfficialSym<CreateTensorFn>("cudnnCreateTensorDescriptor");
  api.destroy_tensor =
      OfficialSym<DestroyTensorFn>("cudnnDestroyTensorDescriptor");
  api.set_tensor_nd =
      OfficialSym<SetTensorNdFn>("cudnnSetTensorNdDescriptor");
  api.get_tensor_nd =
      OfficialSym<GetTensorNdFn>("cudnnGetTensorNdDescriptor");
  api.ws_size = OfficialSym<WsSizeFn>("cudnnGetCTCLossWorkspaceSize");
  api.ws_size_v8 = OfficialSym<WsSizeV8Fn>("cudnnGetCTCLossWorkspaceSize_v8");
  if (api.create != nullptr && api.create(&api.handle) != 0) {
    api.handle = nullptr;
  }
  return api;
}

// ════════════════════════════════════════════════════════════════════════════
// GPU 夹具 + 比较（与 test_cudnn_mha.cc 同款）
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

// 逐元素容差比对（abs <= atol + rtol*|ref|；rules.numeric.mode 同款）。
void ExpectWithin(const char* what, const std::vector<double>& a,
                  const std::vector<double>& b, double rtol, double atol) {
  if (a.size() != b.size()) {
    ::opencuda::test::ReportFailure(__FILE__, __LINE__,
                                    std::string(what) + ": size mismatch");
    return;
  }
  double worst = 0;
  size_t worstI = 0;
  long long bad = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double diff = std::fabs(a[i] - b[i]);
    const double thresh = atol + rtol * std::fabs(b[i]);
    if (diff > thresh) ++bad;
    if (diff > worst) {
      worst = diff;
      worstI = i;
    }
  }
  if (bad != 0) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s: %lld/%zu 超差（worst %g @ %zu）", what,
                  bad, a.size(), worst, worstI);
    ::opencuda::test::ReportFailure(__FILE__, __LINE__, buf);
  }
}

// bitwise 比对（确定性测试用）。
bool BitwiseEqual(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) return false;
  }
  return true;
}

// ════════════════════════════════════════════════════════════════════════════
// 确定性输入（LCG —— 与探针同款，可复现）
// ════════════════════════════════════════════════════════════════════════════
struct Lcg {
  uint64_t s;
  explicit Lcg(uint64_t seed) : s(seed) {}
  uint32_t next() {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<uint32_t>(s >> 33);
  }
  double uniform() { return (next() >> 8) * (1.0 / 16777216.0); }
};

// ════════════════════════════════════════════════════════════════════════════
// 净室 CPU 参照（double）：CTC forward-backward（SA-0148 探针钉死规则）
//   blank=0；runs-first；接受态 {2U-1, 2U}；直接前进边仅当 y[k+1]!=y[k]；
//   无 2U 回入边。cost = -log Z；grad（NONE）= g + p·1[g==0]；
//   grad（SOFTMAX）= p·(g - Σ p·g)。
// ════════════════════════════════════════════════════════════════════════════
struct CtcRef {
  int A = 0;
  static constexpr int kBlank = 0;

  // probs [T][A] 行主序。logSpace：true → p = softmax(probs)。
  // gradOut [T][A]（可空）。返回 cost。
  double RunOne(const double* probs, int T, const std::vector<int>& y,
                double* gradOut, bool logSpace) const {
    const int U = static_cast<int>(y.size());
    const int S = 2 * U + 1;
    // 边表 edges[s] = [(a, s'), ...]
    std::vector<std::vector<std::pair<int, int>>> edges(S);
    for (int k = 0; k < U; ++k) {
      edges[2 * k].push_back({kBlank, 2 * k});
      edges[2 * k].push_back({y[k], 2 * k + 1});
    }
    edges[2 * U].push_back({kBlank, 2 * U});  // 无回入边
    for (int k = 0; k < U; ++k) {
      edges[2 * k + 1].push_back({y[k], 2 * k + 1});
      edges[2 * k + 1].push_back({kBlank, 2 * k + 2});
      if (k + 1 < U && y[k + 1] != y[k])
        edges[2 * k + 1].push_back({y[k + 1], 2 * k + 3});
    }
    // p[t][a]
    std::vector<double> p(static_cast<size_t>(T) * A, 0.0);
    for (int t = 0; t < T; ++t) {
      if (logSpace) {
        double m = -INFINITY;
        for (int a = 0; a < A; ++a)
          m = std::max(m, probs[static_cast<size_t>(t) * A + a]);
        double sum = 0.0;
        for (int a = 0; a < A; ++a)
          sum += std::exp(probs[static_cast<size_t>(t) * A + a] - m);
        for (int a = 0; a < A; ++a)
          p[static_cast<size_t>(t) * A + a] =
              std::exp(probs[static_cast<size_t>(t) * A + a] - m - std::log(sum));
      } else {
        for (int a = 0; a < A; ++a)
          p[static_cast<size_t>(t) * A + a] = probs[static_cast<size_t>(t) * A + a];
      }
    }
    // forward：fwd[m][s]（m = 0..T；fwd[0][0]=1）
    std::vector<std::vector<double>> fwd(static_cast<size_t>(T) + 1,
                                         std::vector<double>(S, 0.0));
    fwd[0][0] = 1.0;
    for (int m = 0; m < T; ++m) {
      for (int s = 0; s < S; ++s) {
        const double av = fwd[static_cast<size_t>(m)][s];
        if (av == 0.0) continue;
        for (const auto& e : edges[s])
          fwd[static_cast<size_t>(m) + 1][e.second] +=
              av * p[static_cast<size_t>(m) * A + e.first];
      }
    }
    double Z = 0.0;
    if (U > 0) {
      Z = fwd[static_cast<size_t>(T)][2 * U - 1] + fwd[static_cast<size_t>(T)][2 * U];
    } else {
      Z = fwd[static_cast<size_t>(T)][0];
    }
    const double cost = (Z <= 0.0) ? INFINITY : -std::log(Z);
    // backward：bwd[m][s]（bwd[T][accept]=1）
    std::vector<std::vector<double>> bwd(static_cast<size_t>(T) + 1,
                                         std::vector<double>(S, 0.0));
    if (U > 0) {
      bwd[static_cast<size_t>(T)][2 * U - 1] = 1.0;
      bwd[static_cast<size_t>(T)][2 * U] = 1.0;
    } else {
      bwd[static_cast<size_t>(T)][0] = 1.0;
    }
    for (int m = T - 1; m >= 0; --m) {
      for (int s = 0; s < S; ++s) {
        double bv = 0.0;
        for (const auto& e : edges[s])
          bv += p[static_cast<size_t>(m) * A + e.first] *
                bwd[static_cast<size_t>(m) + 1][e.second];
        bwd[static_cast<size_t>(m)][s] = bv;
      }
    }
    // 梯度
    if (gradOut && Z > 0.0) {
      std::fill(gradOut, gradOut + static_cast<size_t>(T) * A, 0.0);
      // g(j,a) = -(1/Z)·Σ_{(s,a,s')} fwd[j][s]·bwd[j+1][s']
      std::vector<double> g(static_cast<size_t>(T) * A, 0.0);
      for (int j = 0; j < T; ++j) {
        for (int s = 0; s < S; ++s) {
          const double av = fwd[static_cast<size_t>(j)][s];
          if (av == 0.0) continue;
          for (const auto& e : edges[s]) {
            g[static_cast<size_t>(j) * A + e.first] +=
                -(av * bwd[static_cast<size_t>(j) + 1][e.second]) / Z;
          }
        }
      }
      if (logSpace) {
        // SOFTMAX：official = p·(g - Σ_b p_b·g_b)
        for (int t = 0; t < T; ++t) {
          double dot = 0.0;
          for (int a = 0; a < A; ++a)
            dot += p[static_cast<size_t>(t) * A + a] *
                   g[static_cast<size_t>(t) * A + a];
          for (int a = 0; a < A; ++a)
            gradOut[static_cast<size_t>(t) * A + a] =
                p[static_cast<size_t>(t) * A + a] *
                (g[static_cast<size_t>(t) * A + a] - dot);
        }
      } else {
        // NONE：official = g + p·1[g==0]（修正项 —— 官方行为）
        for (int t = 0; t < T; ++t)
          for (int a = 0; a < A; ++a) {
            const double gg = g[static_cast<size_t>(t) * A + a];
            gradOut[static_cast<size_t>(t) * A + a] =
                (gg == 0.0) ? p[static_cast<size_t>(t) * A + a] : gg;
          }
      }
    }
    return cost;
  }
};

// ════════════════════════════════════════════════════════════════════════════
// 测试夹具：一次 CTC 调用的完整上下文（desc / 设备缓冲 / 参照）
// ════════════════════════════════════════════════════════════════════════════
struct CtcFixture {
  int T = 0, N = 0, A = 0;
  std::vector<int> labelLengths, inputLengths;
  std::vector<std::vector<int>> labels;
  std::vector<float> probs;  // [T][N][A]
  std::vector<int> labelsHost;
  // 官方对象
  void* ctcDesc = nullptr;
  void* pDesc = nullptr;
  void* gDesc = nullptr;
  OfficialApi* api = nullptr;
  std::string err;

  bool Setup(OfficialApi* official, int T_, int N_, int A_,
             const std::vector<std::vector<int>>& labels_,
             const std::vector<int>& inputLengths_, int normMode,
             uint64_t seed, bool useLogits) {
    api = official;
    T = T_; N = N_; A = A_;
    labels = labels_;
    inputLengths = inputLengths_;
    labelLengths.resize(N);
    labelsHost.clear();
    for (int n = 0; n < N; ++n) {
      labelLengths[n] = static_cast<int>(labels_[n].size());
      for (int x : labels_[n]) labelsHost.push_back(x);
    }
    // probs（LCG 确定性；useLogits → 存 logits 而非 softmax）
    Lcg rng(seed);
    probs.assign(static_cast<size_t>(T) * N * A, 0.0f);
    for (int t = 0; t < T; ++t)
      for (int n = 0; n < N; ++n) {
        double logits[8];
        for (int a = 0; a < A; ++a) logits[a] = (rng.uniform() - 0.5) * 4.0;
        double m = -1e30;
        for (int a = 0; a < A; ++a) m = std::max(m, logits[a]);
        double sum = 0.0;
        for (int a = 0; a < A; ++a) sum += std::exp(logits[a] - m);
        for (int a = 0; a < A; ++a) {
          const double v = useLogits ? logits[a] : std::exp(logits[a] - m) / sum;
          probs[static_cast<size_t>(t) * N * A + n * A + a] = static_cast<float>(v);
        }
      }
    // desc
    if (api->create_ctc(&ctcDesc) != 0 || !ctcDesc) {
      err = "create_ctc 失败";
      return false;
    }
    int maxU = 0;
    for (int n = 0; n < N; ++n) maxU = std::max(maxU, labelLengths[n]);
    if (api->set_ctc_v9(ctcDesc, kDataFloat, normMode, kCtcZeroOob, maxU) != 0) {
      err = "set_ctc_v9 失败";
      return false;
    }
    if (api->create_tensor(&pDesc) != 0 || !pDesc) {
      err = "create_tensor p 失败";
      return false;
    }
    if (api->create_tensor(&gDesc) != 0 || !gDesc) {
      err = "create_tensor g 失败";
      return false;
    }
    const int dm[3] = {T, N, A};
    const int st[3] = {N * A, A, 1};
    if (api->set_tensor_nd(pDesc, kDataFloat, 3, dm, st) != 0 ||
        api->set_tensor_nd(gDesc, kDataFloat, 3, dm, st) != 0) {
      err = "set_tensor_nd 失败";
      return false;
    }
    return true;
  }

  ~CtcFixture() {
    if (api == nullptr) return;
    if (pDesc) api->destroy_tensor(pDesc);
    if (gDesc) api->destroy_tensor(gDesc);
    if (ctcDesc) api->destroy_ctc(ctcDesc);
  }

  // 官方 ws 需求（legacy 查询）。
  size_t OfficialWs() const {
    size_t ws = 0;
    api->ws_size(api->handle, pDesc, gDesc, labelsHost.data(),
                 labelLengths.data(), inputLengths.data(), kAlgoDet, ctcDesc,
                 &ws);
    return ws;
  }
};

// 参照：每样本 cost + grad（[T][N][A] 展平 per-sample [T][A]）。
void RefAll(const CtcFixture& f, bool logSpace,
            std::vector<double>* costsOut, std::vector<double>* gradsOut) {
  CtcRef ref;
  ref.A = f.A;
  costsOut->assign(f.N, 0.0);
  gradsOut->clear();
  for (int n = 0; n < f.N; ++n) {
    const int T = f.inputLengths[n];
    std::vector<double> pIn(static_cast<size_t>(T) * f.A);
    for (int t = 0; t < T; ++t)
      for (int a = 0; a < f.A; ++a)
        pIn[static_cast<size_t>(t) * f.A + a] =
            static_cast<double>(
                f.probs[static_cast<size_t>(t) * f.N * f.A + n * f.A + a]);
    std::vector<double> gOut(static_cast<size_t>(T) * f.A, 0.0);
    (*costsOut)[n] = ref.RunOne(pIn.data(), T, f.labels[n], gOut.data(), logSpace);
    gradsOut->insert(gradsOut->end(), gOut.begin(), gOut.end());
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 1：产物绑定（ELF；场景 A/B 都跑）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnCtcBinding, TwoSymbolsGlobalPlusHooks) {
  const std::string path = PickCudnnProductPath();
  if (path.empty()) SKIP_TEST("产物 libcudnn.so.9 不在可执行文件目录（先构建）");
  // ① 2 符号强定义 → STB_GLOBAL（W→T 证明；本批全 hybrid）。
  const char* globals2[] = {
      "cudnnCTCLoss",
      "cudnnCTCLoss_v8",
  };
  for (const char* sym : globals2) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        QueryDynamicSymbol(path, sym);
    EXPECT_TRUE(info.defined) << sym << " 未定义";
    EXPECT_TRUE(info.binding == SymbolBinding::kGlobal)
        << sym << " binding 非 GLOBAL（W→T 失败？）";
  }
  // ② 钩子面（10 个 = 2 符号 × 4 + reset + summary）。
  const char* hooks[] = {
      "opencuda_cudnn_ctc_admit_reset_stats",
      "opencuda_cudnn_ctc_admit_reject_summary",
      "opencuda_cudnn_ctc_loss_local_count",
      "opencuda_cudnn_ctc_loss_forward_count",
      "opencuda_cudnn_ctc_loss_fail_count",
      "opencuda_cudnn_ctc_loss_admit_reject_count",
      "opencuda_cudnn_ctc_loss_v8_local_count",
      "opencuda_cudnn_ctc_loss_v8_forward_count",
      "opencuda_cudnn_ctc_loss_v8_fail_count",
      "opencuda_cudnn_ctc_loss_v8_admit_reject_count",
  };
  for (const char* sym : hooks) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        QueryDynamicSymbol(path, sym);
    EXPECT_TRUE(info.defined) << sym << " 未定义";
    EXPECT_TRUE(info.binding == SymbolBinding::kGlobal);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 2：legacy 数值（产物 vs 官方 + vs 参照 —— 双独立互证；4 形状族）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnCtcNumerics, LossVsOfficialAndRef) {
  const CtcApi product = LoadProduct();
  OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");
  opencuda::kernel_test::Tolerance tol{};
  if (!LoadConvTolerance("fp32", &tol))
    SKIP_TEST("tolerance.json 缺 cudnn_conv fp32 档");

  struct Case {
    const char* name;
    int T, N, A;
    std::vector<std::vector<int>> labels;
    std::vector<int> inputLengths;
    uint64_t seed;
  };
  Case cases[] = {
      {"lastClass", 6, 1, 5, {{4, 1}}, {6}, 101},
      {"dupLabels", 6, 1, 5, {{1, 1, 2}}, {6}, 102},
      {"batchA3", 8, 2, 3, {{1, 2}, {2, 1, 2}}, {8, 7}, 104},
      {"minAlpha", 4, 1, 2, {{1}}, {4}, 105},
  };

  for (const Case& cs : cases) {
    CtcFixture f;
    if (!f.Setup(&official, cs.T, cs.N, cs.A, cs.labels, cs.inputLengths,
                 kLossNormNone, cs.seed, /*useLogits=*/false)) {
      SKIP_TEST((std::string("fixture Setup 失败: ") + f.err).c_str());
      continue;
    }
    const size_t nCosts = static_cast<size_t>(cs.N);
    const size_t nGrads = static_cast<size_t>(cs.T) * cs.N * cs.A;
    const float kMagic = 1234.5f;

    // 产物侧（独立缓冲 —— 纪律⑩）。
    product.reset();
    DeviceBuf dProbs, dCosts, dGrads, dWs;
    std::vector<float> magicG(nGrads, kMagic);
    std::vector<float> magicC(nCosts + 8, kMagic);
    if (!UploadDevice(f.probs.data(), f.probs.size() * 4, &dProbs, &f.err) ||
        !UploadDevice(magicC.data(), magicC.size() * 4, &dCosts, &f.err) ||
        !UploadDevice(magicG.data(), magicG.size() * 4, &dGrads, &f.err)) {
      SKIP_TEST(f.err.c_str());
      continue;
    }
    const size_t wsNeed = f.OfficialWs();
    std::vector<char> wsHost(wsNeed + 4096, 0);
    if (!UploadDevice(wsHost.data(), wsHost.size(), &dWs, &f.err)) {
      SKIP_TEST(f.err.c_str());
      continue;
    }
    const int rcP = product.loss(official.handle, f.pDesc, dProbs.ptr,
                                 f.labelsHost.data(), f.labelLengths.data(),
                                 f.inputLengths.data(), dCosts.ptr, f.gDesc,
                                 dGrads.ptr, kAlgoDet, f.ctcDesc, dWs.ptr,
                                 wsHost.size());
    SyncDefault();
    if (rcP != kOcSuccess) {
      ::opencuda::test::ReportFailure(
          __FILE__, __LINE__,
          std::string("legacy ") + cs.name + " product rc=" + std::to_string(rcP));
      continue;
    }
    EXPECT_EQ(product.loss_h.local(), (unsigned long long)1) << cs.name;
    EXPECT_EQ(product.loss_h.forward(), (unsigned long long)0) << cs.name;
    std::vector<float> costsP(nCosts + 8), gradsP(nGrads);
    if (!DownloadDevice(dCosts, costsP.data(), &f.err) ||
        !DownloadDevice(dGrads, gradsP.data(), &f.err)) {
      SKIP_TEST(f.err.c_str());
      continue;
    }
    // 官方侧（独立缓冲）。
    DeviceBuf dCostsO, dGradsO;
    std::vector<float> magicC2(nCosts + 8, kMagic), magicG2(nGrads, kMagic);
    if (!UploadDevice(magicC2.data(), magicC2.size() * 4, &dCostsO, &f.err) ||
        !UploadDevice(magicG2.data(), magicG2.size() * 4, &dGradsO, &f.err)) {
      SKIP_TEST(f.err.c_str());
      continue;
    }
    const int rcO = official.loss(official.handle, f.pDesc, dProbs.ptr,
                                  f.labelsHost.data(), f.labelLengths.data(),
                                  f.inputLengths.data(), dCostsO.ptr, f.gDesc,
                                  dGradsO.ptr, kAlgoDet, f.ctcDesc, dWs.ptr,
                                  wsHost.size());
    SyncDefault();
    if (rcO != kOcSuccess) {
      ::opencuda::test::ReportFailure(
          __FILE__, __LINE__,
          std::string("legacy ") + cs.name + " official rc=" + std::to_string(rcO));
      continue;
    }
    std::vector<float> costsO(nCosts + 8), gradsO(nGrads);
    if (!DownloadDevice(dCostsO, costsO.data(), &f.err) ||
        !DownloadDevice(dGradsO, gradsO.data(), &f.err)) {
      SKIP_TEST(f.err.c_str());
      continue;
    }
    // 参照（double）。
    std::vector<double> refCosts, refGrads;
    RefAll(f, /*logSpace=*/false, &refCosts, &refGrads);

    // 比对：cost（全 N）+ grad（仅写入域 t < L_n —— t ≥ L 槽位产物/官方都不碰）。
    char tag[160];
    for (int n = 0; n < cs.N; ++n) {
      std::snprintf(tag, sizeof(tag), "legacy %s s%d cost prod-vs-off", cs.name, n);
      ExpectWithin(tag, std::vector<double>{(double)costsP[n]},
                   std::vector<double>{(double)costsO[n]}, tol.rtol, tol.atol);
      std::snprintf(tag, sizeof(tag), "legacy %s s%d cost prod-vs-ref", cs.name, n);
      ExpectWithin(tag, std::vector<double>{(double)costsP[n]},
                   std::vector<double>{refCosts[n]}, tol.rtol, tol.atol);
    }
    // grad：逐样本写入域 [t < L_n] 比对（展平 per-sample [T][A] vs [T][N][A]）。
    {
      std::vector<double> prodG, offG;
      for (int n = 0; n < cs.N; ++n) {
        const int T = f.inputLengths[n];
        for (int t = 0; t < T; ++t)
          for (int a = 0; a < cs.A; ++a) {
            prodG.push_back(gradsP[static_cast<size_t>(t) * cs.N * cs.A +
                                   n * cs.A + a]);
            offG.push_back(gradsO[static_cast<size_t>(t) * cs.N * cs.A +
                                  n * cs.A + a]);
          }
      }
      // refGrads 是 per-sample 拼接（顺序同）✓
      std::snprintf(tag, sizeof(tag), "legacy %s grad prod-vs-off", cs.name);
      ExpectWithin(tag, prodG, offG, tol.rtol, tol.atol);
      std::snprintf(tag, sizeof(tag), "legacy %s grad prod-vs-ref", cs.name);
      ExpectWithin(tag, prodG, refGrads, tol.rtol, tol.atol);
    }
    // 写入域：t ≥ L_n 的槽位产物不碰（magic 保留）—— 官方同。
    {
      long long badP = 0, badO = 0;
      for (int n = 0; n < cs.N; ++n) {
        const int T = f.inputLengths[n];
        for (int t = T; t < cs.T; ++t)
          for (int a = 0; a < cs.A; ++a) {
            const size_t idx =
                static_cast<size_t>(t) * cs.N * cs.A + n * cs.A + a;
            if (gradsP[idx] != kMagic) ++badP;
            if (gradsO[idx] != kMagic) ++badO;
          }
      }
      if (badP != 0) {
        ::opencuda::test::ReportFailure(
            __FILE__, __LINE__,
            std::string("legacy ") + cs.name +
                ": 产物写了 t≥L 槽位（bad=" + std::to_string(badP) + "）");
      }
      if (badO != 0) {
        ::opencuda::test::ReportFailure(
            __FILE__, __LINE__,
            std::string("legacy ") + cs.name +
                ": 官方写了 t≥L 槽位（bad=" + std::to_string(badO) + "）");
      }
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 3：SOFTMAX 模式数值（产物 vs 官方 + vs 参照）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnCtcNumerics, SoftmaxModeVsOfficialAndRef) {
  const CtcApi product = LoadProduct();
  OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");
  opencuda::kernel_test::Tolerance tol{};
  if (!LoadConvTolerance("fp32", &tol))
    SKIP_TEST("tolerance.json 缺 cudnn_conv fp32 档");

  // 输入 = logits（useLogits=true）；normMode = SOFTMAX。
  CtcFixture f;
  if (!f.Setup(&official, 6, 1, 5, {{4, 1}}, {6}, kLossNormSoftmax, 101,
               /*useLogits=*/true)) {
    SKIP_TEST((std::string("fixture Setup 失败: ") + f.err).c_str());
    return;
  }
  const size_t nCosts = 1, nGrads = static_cast<size_t>(6) * 1 * 5;
  const float kMagic = 1234.5f;
  product.reset();
  DeviceBuf dProbs, dCosts, dGrads, dWs;
  std::vector<float> magicG(nGrads, kMagic), magicC(nCosts + 8, kMagic);
  if (!UploadDevice(f.probs.data(), f.probs.size() * 4, &dProbs, &f.err) ||
      !UploadDevice(magicC.data(), magicC.size() * 4, &dCosts, &f.err) ||
      !UploadDevice(magicG.data(), magicG.size() * 4, &dGrads, &f.err)) {
    SKIP_TEST(f.err.c_str());
    return;
  }
  const size_t wsNeed = f.OfficialWs();
  std::vector<char> wsHost(wsNeed + 4096, 0);
  if (!UploadDevice(wsHost.data(), wsHost.size(), &dWs, &f.err)) {
    SKIP_TEST(f.err.c_str());
    return;
  }
  const int rcP = product.loss(official.handle, f.pDesc, dProbs.ptr,
                               f.labelsHost.data(), f.labelLengths.data(),
                               f.inputLengths.data(), dCosts.ptr, f.gDesc,
                               dGrads.ptr, kAlgoDet, f.ctcDesc, dWs.ptr,
                               wsHost.size());
  SyncDefault();
  if (rcP != kOcSuccess) {
    ::opencuda::test::ReportFailure(__FILE__, __LINE__,
                                    "softmax product rc=" + std::to_string(rcP));
    return;
  }
  std::vector<float> costsP(nCosts + 8), gradsP(nGrads);
  if (!DownloadDevice(dCosts, costsP.data(), &f.err) ||
      !DownloadDevice(dGrads, gradsP.data(), &f.err)) {
    SKIP_TEST(f.err.c_str());
    return;
  }
  DeviceBuf dCostsO, dGradsO;
  std::vector<float> magicC2(nCosts + 8, kMagic), magicG2(nGrads, kMagic);
  if (!UploadDevice(magicC2.data(), magicC2.size() * 4, &dCostsO, &f.err) ||
      !UploadDevice(magicG2.data(), magicG2.size() * 4, &dGradsO, &f.err)) {
    SKIP_TEST(f.err.c_str());
    return;
  }
  const int rcO = official.loss(official.handle, f.pDesc, dProbs.ptr,
                                f.labelsHost.data(), f.labelLengths.data(),
                                f.inputLengths.data(), dCostsO.ptr, f.gDesc,
                                dGradsO.ptr, kAlgoDet, f.ctcDesc, dWs.ptr,
                                wsHost.size());
  SyncDefault();
  if (rcO != kOcSuccess) {
    ::opencuda::test::ReportFailure(__FILE__, __LINE__,
                                    "softmax official rc=" + std::to_string(rcO));
    return;
  }
  std::vector<float> costsO(nCosts + 8), gradsO(nGrads);
  if (!DownloadDevice(dCostsO, costsO.data(), &f.err) ||
      !DownloadDevice(dGradsO, gradsO.data(), &f.err)) {
    SKIP_TEST(f.err.c_str());
    return;
  }
  std::vector<double> refCosts, refGrads;
  RefAll(f, /*logSpace=*/true, &refCosts, &refGrads);
  ExpectWithin("softmax cost prod-vs-off", std::vector<double>{(double)costsP[0]},
               std::vector<double>{(double)costsO[0]}, tol.rtol, tol.atol);
  ExpectWithin("softmax cost prod-vs-ref", std::vector<double>{(double)costsP[0]},
               std::vector<double>{refCosts[0]}, tol.rtol, tol.atol);
  std::vector<double> prodG, offG;
  for (int t = 0; t < 6; ++t)
    for (int a = 0; a < 5; ++a) {
      prodG.push_back(gradsP[static_cast<size_t>(t) * 5 + a]);
      offG.push_back(gradsO[static_cast<size_t>(t) * 5 + a]);
    }
  ExpectWithin("softmax grad prod-vs-off", prodG, offG, tol.rtol, tol.atol);
  ExpectWithin("softmax grad prod-vs-ref", prodG, refGrads, tol.rtol, tol.atol);
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 4：v8 数值（设备 labels）—— vs legacy bitwise + vs 参照
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnCtcNumerics, V8MatchesLegacyAndRef) {
  const CtcApi product = LoadProduct();
  OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");
  opencuda::kernel_test::Tolerance tol{};
  if (!LoadConvTolerance("fp32", &tol))
    SKIP_TEST("tolerance.json 缺 cudnn_conv fp32 档");

  CtcFixture f;
  if (!f.Setup(&official, 6, 2, 5, {{4, 1}, {1, 2, 3}}, {6, 5}, kLossNormNone,
               101, /*useLogits=*/false)) {
    SKIP_TEST((std::string("fixture Setup 失败: ") + f.err).c_str());
    return;
  }
  const size_t nCosts = static_cast<size_t>(f.N),
               nGrads = static_cast<size_t>(f.T) * f.N * f.A;
  const float kMagic = 1234.5f;
  product.reset();
  DeviceBuf dProbs, dCosts, dGrads, dWs, dLabels, dLabelLens, dInputLens;
  std::vector<float> magicG(nGrads, kMagic), magicC(nCosts + 8, kMagic);
  if (!UploadDevice(f.probs.data(), f.probs.size() * 4, &dProbs, &f.err) ||
      !UploadDevice(magicC.data(), magicC.size() * 4, &dCosts, &f.err) ||
      !UploadDevice(magicG.data(), magicG.size() * 4, &dGrads, &f.err) ||
      !UploadDevice(f.labelsHost.data(), f.labelsHost.size() * 4, &dLabels,
                    &f.err) ||
      !UploadDevice(f.labelLengths.data(), f.labelLengths.size() * 4,
                    &dLabelLens, &f.err) ||
      !UploadDevice(f.inputLengths.data(), f.inputLengths.size() * 4,
                    &dInputLens, &f.err)) {
    SKIP_TEST(f.err.c_str());
    return;
  }
  const size_t wsNeed = f.OfficialWs();
  std::vector<char> wsHost(wsNeed + 4096, 0);
  if (!UploadDevice(wsHost.data(), wsHost.size(), &dWs, &f.err)) {
    SKIP_TEST(f.err.c_str());
    return;
  }
  // 产物 v8（设备 labels）。
  const int rcP = product.loss_v8(
      official.handle, kAlgoDet, f.ctcDesc, f.pDesc, dProbs.ptr,
      static_cast<const int*>(dLabels.ptr),
      static_cast<const int*>(dLabelLens.ptr),
      static_cast<const int*>(dInputLens.ptr), dCosts.ptr, f.gDesc, dGrads.ptr,
      wsHost.size(), dWs.ptr);
  SyncDefault();
  if (rcP != kOcSuccess) {
    ::opencuda::test::ReportFailure(__FILE__, __LINE__,
                                    "v8 product rc=" + std::to_string(rcP));
    return;
  }
  EXPECT_EQ(product.loss_v8_h.local(), (unsigned long long)1);
  EXPECT_EQ(product.loss_v8_h.forward(), (unsigned long long)0);
  std::vector<float> costsP(nCosts + 8), gradsP(nGrads);
  if (!DownloadDevice(dCosts, costsP.data(), &f.err) ||
      !DownloadDevice(dGrads, gradsP.data(), &f.err)) {
    SKIP_TEST(f.err.c_str());
    return;
  }
  // 产物 legacy（同数据 —— v8 vs legacy bitwise 对照）。
  DeviceBuf dCostsL, dGradsL;
  std::vector<float> magicC3(nCosts + 8, kMagic), magicG3(nGrads, kMagic);
  if (!UploadDevice(magicC3.data(), magicC3.size() * 4, &dCostsL, &f.err) ||
      !UploadDevice(magicG3.data(), magicG3.size() * 4, &dGradsL, &f.err)) {
    SKIP_TEST(f.err.c_str());
    return;
  }
  const int rcL = product.loss(official.handle, f.pDesc, dProbs.ptr,
                               f.labelsHost.data(), f.labelLengths.data(),
                               f.inputLengths.data(), dCostsL.ptr, f.gDesc,
                               dGradsL.ptr, kAlgoDet, f.ctcDesc, dWs.ptr,
                               wsHost.size());
  SyncDefault();
  if (rcL != kOcSuccess) {
    ::opencuda::test::ReportFailure(__FILE__, __LINE__,
                                    "legacy product rc=" + std::to_string(rcL));
    return;
  }
  std::vector<float> costsL(nCosts + 8), gradsL(nGrads);
  if (!DownloadDevice(dCostsL, costsL.data(), &f.err) ||
      !DownloadDevice(dGradsL, gradsL.data(), &f.err)) {
    SKIP_TEST(f.err.c_str());
    return;
  }
  // v8 vs legacy：bitwise（探针钉死有效输入下一致）。
  bool costBitwise = true, gradBitwise = true;
  for (int n = 0; n < (int)nCosts; ++n)
    if (std::memcmp(&costsP[n], &costsL[n], sizeof(float)) != 0) costBitwise = false;
  for (size_t i = 0; i < nGrads; ++i)
    if (std::memcmp(&gradsP[i], &gradsL[i], sizeof(float)) != 0) {
      gradBitwise = false;
      break;
    }
  if (!costBitwise) {
    ::opencuda::test::ReportFailure(__FILE__, __LINE__,
                                    "v8 vs legacy cost 非 bitwise 一致");
  }
  if (!gradBitwise) {
    ::opencuda::test::ReportFailure(__FILE__, __LINE__,
                                    "v8 vs legacy grad 非 bitwise 一致");
  }
  // v8 vs 参照（容差）。
  std::vector<double> refCosts, refGrads;
  RefAll(f, /*logSpace=*/false, &refCosts, &refGrads);
  for (int n = 0; n < (int)nCosts; ++n) {
    char tag[160];
    std::snprintf(tag, sizeof(tag), "v8 s%d cost vs-ref", n);
    ExpectWithin(tag, std::vector<double>{(double)costsP[n]},
                 std::vector<double>{refCosts[n]}, tol.rtol, tol.atol);
  }
  std::vector<double> prodG, refG;
  for (int n = 0; n < (int)nCosts; ++n) {
    const int T = f.inputLengths[n];
    for (int t = 0; t < T; ++t)
      for (int a = 0; a < f.A; ++a)
        prodG.push_back(gradsP[static_cast<size_t>(t) * f.N * f.A + n * f.A + a]);
  }
  // refGrads per-sample 拼接（顺序同 prodG）✓
  ExpectWithin("v8 grad vs-ref", prodG, refGrads, tol.rtol, tol.atol);
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 5：路由（准入→本地；拒绝面→转发 + reason Δ + rc 与官方一致）
//   拒绝面只用官方不崩的路径（红线 D）：label=0 / OOB / algo=7 / ws 不足。
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnCtcRouting, AdmitLocalAndRejectsForward) {
  const CtcApi product = LoadProduct();
  OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  // ① 准入面：合法调用 → local Δ=1, forward Δ=0。
  {
    CtcFixture f;
    if (!f.Setup(&official, 6, 1, 5, {{4, 1}}, {6}, kLossNormNone, 101, false)) {
      SKIP_TEST((std::string("fixture Setup 失败: ") + f.err).c_str());
      return;
    }
    product.reset();
    DeviceBuf dProbs, dCosts, dWs;
    std::vector<float> magicC(16, 1234.5f);
    if (!UploadDevice(f.probs.data(), f.probs.size() * 4, &dProbs, &f.err) ||
        !UploadDevice(magicC.data(), magicC.size() * 4, &dCosts, &f.err)) {
      SKIP_TEST(f.err.c_str());
      return;
    }
    const size_t wsNeed = f.OfficialWs();
    std::vector<char> wsHost(wsNeed + 4096, 0);
    if (!UploadDevice(wsHost.data(), wsHost.size(), &dWs, &f.err)) {
      SKIP_TEST(f.err.c_str());
      return;
    }
    const int rc = product.loss(official.handle, f.pDesc, dProbs.ptr,
                                f.labelsHost.data(), f.labelLengths.data(),
                                f.inputLengths.data(), dCosts.ptr, f.gDesc,
                                nullptr, kAlgoDet, f.ctcDesc, dWs.ptr,
                                wsHost.size());
    SyncDefault();
    if (rc != kOcSuccess) {
      ::opencuda::test::ReportFailure(__FILE__, __LINE__,
                                      "routing admit rc=" + std::to_string(rc));
      return;
    }
    EXPECT_EQ(product.loss_h.local(), (unsigned long long)1);
    EXPECT_EQ(product.loss_h.forward(), (unsigned long long)0);
  }

  // ② 拒绝面：label=0（=blank，无效输入）→ kRejectLabels + 转发 + rc 与官方一致。
  {
    CtcFixture f;
    if (!f.Setup(&official, 6, 1, 5, {{0, 1}}, {6}, kLossNormNone, 101, false)) {
      SKIP_TEST((std::string("fixture Setup 失败: ") + f.err).c_str());
      return;
    }
    product.reset();
    DeviceBuf dProbs, dCosts, dWs;
    std::vector<float> magicC(16, 1234.5f);
    if (!UploadDevice(f.probs.data(), f.probs.size() * 4, &dProbs, &f.err) ||
        !UploadDevice(magicC.data(), magicC.size() * 4, &dCosts, &f.err)) {
      SKIP_TEST(f.err.c_str());
      return;
    }
    const size_t wsNeed = f.OfficialWs();
    std::vector<char> wsHost(wsNeed + 4096, 0);
    if (!UploadDevice(wsHost.data(), wsHost.size(), &dWs, &f.err)) {
      SKIP_TEST(f.err.c_str());
      return;
    }
    const int rcP = product.loss(official.handle, f.pDesc, dProbs.ptr,
                                 f.labelsHost.data(), f.labelLengths.data(),
                                 f.inputLengths.data(), dCosts.ptr, f.gDesc,
                                 nullptr, kAlgoDet, f.ctcDesc, dWs.ptr,
                                 wsHost.size());
    SyncDefault();
    const int rcO = official.loss(official.handle, f.pDesc, dProbs.ptr,
                                  f.labelsHost.data(), f.labelLengths.data(),
                                  f.inputLengths.data(), dCosts.ptr, f.gDesc,
                                  nullptr, kAlgoDet, f.ctcDesc, dWs.ptr,
                                  wsHost.size());
    SyncDefault();
    EXPECT_EQ(rcP, rcO) << "label=0 转发 rc 与官方不一致";
    EXPECT_EQ(product.loss_h.local(), (unsigned long long)0);
    EXPECT_EQ(product.loss_h.forward(), (unsigned long long)1);
    EXPECT_EQ(product.loss_h.reject(kRjLabels), (unsigned long long)1);
  }

  // ③ 拒绝面：OOB（L < minLen）→ kRejectOob + 转发 + rc 与官方一致。
  {
    CtcFixture f;
    // U=3（y=[1,2,3]，minLen=3），L=2 < 3 → OOB。
    if (!f.Setup(&official, 4, 1, 5, {{1, 2, 3}}, {2}, kLossNormNone, 106,
                 false)) {
      SKIP_TEST((std::string("fixture Setup 失败: ") + f.err).c_str());
      return;
    }
    product.reset();
    DeviceBuf dProbs, dCosts, dWs;
    std::vector<float> magicC(16, 1234.5f);
    if (!UploadDevice(f.probs.data(), f.probs.size() * 4, &dProbs, &f.err) ||
        !UploadDevice(magicC.data(), magicC.size() * 4, &dCosts, &f.err)) {
      SKIP_TEST(f.err.c_str());
      return;
    }
    const size_t wsNeed = f.OfficialWs();
    std::vector<char> wsHost(wsNeed + 4096, 0);
    if (!UploadDevice(wsHost.data(), wsHost.size(), &dWs, &f.err)) {
      SKIP_TEST(f.err.c_str());
      return;
    }
    const int rcP = product.loss(official.handle, f.pDesc, dProbs.ptr,
                                 f.labelsHost.data(), f.labelLengths.data(),
                                 f.inputLengths.data(), dCosts.ptr, f.gDesc,
                                 nullptr, kAlgoDet, f.ctcDesc, dWs.ptr,
                                 wsHost.size());
    SyncDefault();
    const int rcO = official.loss(official.handle, f.pDesc, dProbs.ptr,
                                  f.labelsHost.data(), f.labelLengths.data(),
                                  f.inputLengths.data(), dCosts.ptr, f.gDesc,
                                  nullptr, kAlgoDet, f.ctcDesc, dWs.ptr,
                                  wsHost.size());
    SyncDefault();
    EXPECT_EQ(rcP, rcO) << "OOB 转发 rc 与官方不一致";
    EXPECT_EQ(product.loss_h.local(), (unsigned long long)0);
    EXPECT_EQ(product.loss_h.forward(), (unsigned long long)1);
    EXPECT_EQ(product.loss_h.reject(kRjOob), (unsigned long long)1);
  }

  // ④ 拒绝面：algo=7（越界）→ kRejectAlgo + 转发 + rc=3000 与官方一致。
  {
    CtcFixture f;
    if (!f.Setup(&official, 6, 1, 5, {{4, 1}}, {6}, kLossNormNone, 101, false)) {
      SKIP_TEST((std::string("fixture Setup 失败: ") + f.err).c_str());
      return;
    }
    product.reset();
    DeviceBuf dProbs, dCosts, dGrads, dWs;
    std::vector<float> magicC(16, 1234.5f);
    std::vector<float> magicG(static_cast<size_t>(6) * 1 * 5, 1234.5f);
    if (!UploadDevice(f.probs.data(), f.probs.size() * 4, &dProbs, &f.err) ||
        !UploadDevice(magicC.data(), magicC.size() * 4, &dCosts, &f.err) ||
        !UploadDevice(magicG.data(), magicG.size() * 4, &dGrads, &f.err)) {
      SKIP_TEST(f.err.c_str());
      return;
    }
    const size_t wsNeed = f.OfficialWs();
    std::vector<char> wsHost(wsNeed + 4096, 0);
    if (!UploadDevice(wsHost.data(), wsHost.size(), &dWs, &f.err)) {
      SKIP_TEST(f.err.c_str());
      return;
    }
    // ⚠️ algo=7 的官方 rc 依赖 gradients：g=NULL → 官方 0（cost-only 忽略
    // algo）；g≠NULL → 官方 3000（fail5 探针）。这里传 gradients 验 3000 透传。
    const int rcP = product.loss(official.handle, f.pDesc, dProbs.ptr,
                                 f.labelsHost.data(), f.labelLengths.data(),
                                 f.inputLengths.data(), dCosts.ptr, f.gDesc,
                                 dGrads.ptr, /*algo=*/7, f.ctcDesc, dWs.ptr,
                                 wsHost.size());
    SyncDefault();
    const int rcO = official.loss(official.handle, f.pDesc, dProbs.ptr,
                                  f.labelsHost.data(), f.labelLengths.data(),
                                  f.inputLengths.data(), dCosts.ptr, f.gDesc,
                                  dGrads.ptr, /*algo=*/7, f.ctcDesc, dWs.ptr,
                                  wsHost.size());
    SyncDefault();
    EXPECT_EQ(rcP, rcO);
    EXPECT_EQ(rcP, kOcNotSupported);
    EXPECT_EQ(product.loss_h.local(), (unsigned long long)0);
    EXPECT_EQ(product.loss_h.forward(), (unsigned long long)1);
    EXPECT_EQ(product.loss_h.reject(kRjAlgo), (unsigned long long)1);
  }

  // ⑤ 拒绝面：workspace 不足 → kRejectWorkspace + 转发 + rc=2000 与官方一致。
  {
    CtcFixture f;
    if (!f.Setup(&official, 6, 1, 5, {{4, 1}}, {6}, kLossNormNone, 101, false)) {
      SKIP_TEST((std::string("fixture Setup 失败: ") + f.err).c_str());
      return;
    }
    product.reset();
    DeviceBuf dProbs, dCosts, dWs;
    std::vector<float> magicC(16, 1234.5f);
    if (!UploadDevice(f.probs.data(), f.probs.size() * 4, &dProbs, &f.err) ||
        !UploadDevice(magicC.data(), magicC.size() * 4, &dCosts, &f.err)) {
      SKIP_TEST(f.err.c_str());
      return;
    }
    // ws 给 1 字节（远小于官方需求 —— wssmall 探针：官方 2000）。
    std::vector<char> wsHost(1, 0);
    if (!UploadDevice(wsHost.data(), wsHost.size(), &dWs, &f.err)) {
      SKIP_TEST(f.err.c_str());
      return;
    }
    const int rcP = product.loss(official.handle, f.pDesc, dProbs.ptr,
                                 f.labelsHost.data(), f.labelLengths.data(),
                                 f.inputLengths.data(), dCosts.ptr, f.gDesc,
                                 nullptr, kAlgoDet, f.ctcDesc, dWs.ptr,
                                 wsHost.size());
    SyncDefault();
    const int rcO = official.loss(official.handle, f.pDesc, dProbs.ptr,
                                  f.labelsHost.data(), f.labelLengths.data(),
                                  f.inputLengths.data(), dCosts.ptr, f.gDesc,
                                  nullptr, kAlgoDet, f.ctcDesc, dWs.ptr,
                                  wsHost.size());
    SyncDefault();
    EXPECT_EQ(rcP, rcO);
    EXPECT_EQ(rcP, kOcBadParam);
    EXPECT_EQ(product.loss_h.local(), (unsigned long long)0);
    EXPECT_EQ(product.loss_h.forward(), (unsigned long long)1);
    EXPECT_EQ(product.loss_h.reject(kRjWorkspace), (unsigned long long)1);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 6：确定性（同输入 5 次重跑 bitwise 一致 —— 纪律⑳ 复跑 ≥5 次）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnCtcDeterminism, FiveRerunsBitwise) {
  const CtcApi product = LoadProduct();
  OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  CtcFixture f;
  if (!f.Setup(&official, 6, 2, 5, {{4, 1}, {1, 2, 3}}, {6, 5}, kLossNormNone,
               101, false)) {
    SKIP_TEST((std::string("fixture Setup 失败: ") + f.err).c_str());
    return;
  }
  const size_t nCosts = static_cast<size_t>(f.N),
               nGrads = static_cast<size_t>(f.T) * f.N * f.A;
  product.reset();
  DeviceBuf dProbs, dWs;
  if (!UploadDevice(f.probs.data(), f.probs.size() * 4, &dProbs, &f.err)) {
    SKIP_TEST(f.err.c_str());
    return;
  }
  const size_t wsNeed = f.OfficialWs();
  std::vector<char> wsHost(wsNeed + 4096, 0);
  if (!UploadDevice(wsHost.data(), wsHost.size(), &dWs, &f.err)) {
    SKIP_TEST(f.err.c_str());
    return;
  }
  std::vector<float> prevCosts, prevGrads;
  for (int run = 0; run < 5; ++run) {
    DeviceBuf dCosts, dGrads;
    std::vector<float> magicC(nCosts + 8, 1234.5f), magicG(nGrads, 1234.5f);
    if (!UploadDevice(magicC.data(), magicC.size() * 4, &dCosts, &f.err) ||
        !UploadDevice(magicG.data(), magicG.size() * 4, &dGrads, &f.err)) {
      SKIP_TEST(f.err.c_str());
      return;
    }
    const int rc = product.loss(official.handle, f.pDesc, dProbs.ptr,
                                f.labelsHost.data(), f.labelLengths.data(),
                                f.inputLengths.data(), dCosts.ptr, f.gDesc,
                                dGrads.ptr, kAlgoDet, f.ctcDesc, dWs.ptr,
                                wsHost.size());
    SyncDefault();
    if (rc != kOcSuccess) {
      ::opencuda::test::ReportFailure(__FILE__, __LINE__,
                                      "determinism run rc=" + std::to_string(rc));
      return;
    }
    std::vector<float> costs(nCosts + 8), grads(nGrads);
    if (!DownloadDevice(dCosts, costs.data(), &f.err) ||
        !DownloadDevice(dGrads, grads.data(), &f.err)) {
      SKIP_TEST(f.err.c_str());
      return;
    }
    if (run > 0) {
      if (!BitwiseEqual(std::vector<float>(costs.begin(), costs.begin() + nCosts),
                        std::vector<float>(prevCosts.begin(),
                                           prevCosts.begin() + nCosts))) {
        ::opencuda::test::ReportFailure(__FILE__, __LINE__,
                                        "determinism: cost run " +
                                            std::to_string(run) + " 非 bitwise");
        return;
      }
      if (!BitwiseEqual(grads, prevGrads)) {
        ::opencuda::test::ReportFailure(__FILE__, __LINE__,
                                        "determinism: grad run " +
                                            std::to_string(run) + " 非 bitwise");
        return;
      }
    }
    prevCosts = std::move(costs);
    prevGrads = std::move(grads);
  }
}

}  // namespace