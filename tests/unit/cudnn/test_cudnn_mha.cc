// OpenCuda · 单元测试 · cuDNN legacy MHA（多头注意力）族（SA-0147 · T-cudnn-v1-mha）
//
// 被测符号（3 个；本批分类 = 3 hybrid → 全部 W→T）：
//   cudnnMultiHeadAttnForward        （src/libcudart/cudnn/cudnn_mha_forward.cc）
//   cudnnMultiHeadAttnBackwardData   （src/libcudart/cudnn/cudnn_mha_backward.cc）
//   cudnnMultiHeadAttnBackwardWeights（同上）
// 证据链：docs/reports/surface/SA-0147.md。
//
// ── 四层验证（与 test_cudnn_stf.cc 同构）────────────────────────────────────
//   1. **产物绑定**（ELF 解析）：3 符号 = STB_GLOBAL（W→T）+ 14 钩子在产物
//      .dynsym。**文件级 ELF 解析**，不需 dlopen / GPU / 改名副本 → 场景 A/B 都跑。
//   2. **数值差分**（逐符号）：产物 vs 官方（models.cudnn_conv fp32 档）+
//      产物 vs 主机 double 参照（独立交叉 —— 双独立互证，各自独立正确）。
//      需 GPU + 改名副本。
//      ⚠ 官方引擎对 4-对齐小维度形状走低精度路径（TF32 类，~1e-2 相对噪声 ——
//      SA-0147 P4a 探针）→ **vs 官方对照用非 4-对齐形状**（官方干净 fp32，
//      P3/P4 实证 3e-7）；square 形状以「vs host double 参照」腿覆盖。
//      ⚠ dW（bwdWeights）的 dWK/dWV：官方 fp32 归约 vs 参照 double → ~1e-3
//      相对噪声（P4b 实测 maxad 3.9e-4 / maxrd 2.3e-3）—— 超出 cudnn_conv fp32
//      档（1e-5/1e-4）→ dW vs 官方用**噪声感知带判据**（相对 Frobenius ≤ 1e-2，
//      stf 带判例同款方法；余量 = 实测噪声 ~4×）+ dWQ/dWO 逐元素（实测 7e-8/
//      1.6e-7 干净）+ 全四组 vs 参照逐元素（双精度一致 ~1e-6）。
//   3. **路由**（准入→本地钩子 Δ；退化→转发 + reason Δ + rc 与官方一致）。
//      需改名副本。
//   4. **reserve 门控**（官方 bwd 读 reserve —— 污染探针）：本地 bwd **自包含**
//      （从 q/k/v/weights 重算 P，**不消费 reserve 内容** —— 主机侧读设备 reserve
//      会段错误，magic 配对留待 v2，见 cudnn_mha_common.h）→ 门 = reserve 非空
//      + ≥16B（训练态代理）。本方 fwd→本方 bwd = 本地；**官方 fwd→本方 bwd 亦
//      本地重算**（输出与官方 bwd 一致，皆正确梯度）；推理 fwd→bwd（reserve
//      NULL）= 转发（rc 与官方 2000 一致）。⚠ 测试名 MagicGatesLocalBackward 为
//      历史误称（实际门 = reserve 非空，非 magic 配对）—— 体 case ② 注释为准。
//
// ── 场景 A/B 双验（红线 C）──────────────────────────────────────────────────────
//   场景 A（无 OPENCUDA_REAL_LIB_DIR、/opt/opencuda/cuda-real 不存在）：
//     绑定测试照跑；数值/路由/配对测试**优雅 SKIP**（缺改名副本）。
//   场景 B：全套跑。
//
// ── 为什么声明要「转录」而不是 include <cudnn.h> ─────────────────────────────
//
// 单测目标 opencuda_unit_tests 的 include 路径**没有** cuDNN 头目录 → 本文件按
// 官方公开头文件抄录声明（AGENTS.md §7.2「引用官方头文件只复制声明」）。
// 出处：pip nvidia-cudnn-cu13 的官方头 cudnn_adv.h（cuDNN 9.24）。
// 数值改动 = 改变测试语义。
//
// ── 语义 grounding（SA-0147 探针钉死；全表 docs/reports/surface/SA-0147.md）──
//
//   * 公式：h_i = (W_V,i V)·softmax(sm·(K^T W_K,i^T)(W_Q,i q))；out = Σ_i W_O,i h_i
//     （+ bias + residual）；oProj=0 → 各头 h_i 拼接；
//   * 权重打包：官方 GetMultiHeadAttnWeights 报 dims=[nHeads,out,in] + strides
//     （Q/K/V head 交错、O head 分块 —— 一律按 strides 消费）；
//   * 写入域：t ≥ seqLenQO[b] 的输出槽位官方写 0（sentinel 探针）；
//   * 反向：解析 = 官方 = 数值伴随（P4b 三方对照）；addGrad SET/ADD 位级钉死；
//   * 官方 bwd 读 reserve（污染 → dQ 全变）；官方 bwdData 推理 reserve → 2000；
//   * 确定性：官方 fwd/bwdData 两次运行 bitwise 一致（reserve 恢复后）。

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

// ── 流式 EXPECT 宏（本 TU 重定义）────────────────────────────────────────────
// 框架宏是 do{...}while(0)，不支持 `<<` 流式上下文消息。这里用「临时对象 +
// 析构 ReportFailure」重定义 EXPECT_*（仅 EXPECT；ASSERT_* 保留框架 return
// 语义 —— 本文件 2 处 ASSERT<< 已去 <<）。语义：断言失败 → 析构时打点（带
// << 链消息）；通过 → 无操作。与框架 ReportFailure 同一汇点。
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
  ::oc_stream::Assert{((a) == (b)), __FILE__, __LINE__, \
                      "EXPECT_NE(" #a ", " #b ")"}

namespace {

using opencuda::cublas_test::QueryDynamicSymbol;
using opencuda::cublas_test::RenamedCopyPath;
using opencuda::cublas_test::SymbolBinding;

// ════════════════════════════════════════════════════════════════════════════
// 官方类型/数值转录（出处：cuDNN 官方公开头 cudnn_adv.h）
// ════════════════════════════════════════════════════════════════════════════
constexpr int kOcSuccess = 0;
constexpr int kOcBadParam = 2000;
constexpr int kOcNotSupported = 3000;

constexpr int kDataFloat = 0;
constexpr int kDataDouble = 1;
constexpr int kDataHalf = 2;

constexpr int kMathDefault = 0;
constexpr int kMathTensorOp = 1;

constexpr unsigned kAttnQueryMapAllToOne = 0u;
constexpr unsigned kAttnQueryMapOneToOne = 1u;
constexpr unsigned kAttnDisableBiases = 0u;
constexpr unsigned kAttnEnableBiases = 2u;

constexpr int kWgradAdd = 0;  // CUDNN_WGRAD_MODE_ADD
constexpr int kWgradSet = 1;  // CUDNN_WGRAD_MODE_SET

constexpr int kTensorNCHW = 0;

constexpr char kCudnnSoname[] = "libcudnn.so.9";

const char* kNotReadySkipReason =
    "产物或官方改名副本未就绪（补救：① 先跑 tools/forward/prepare_real_libs.py "
    "准备改名副本；② 或 export OPENCUDA_REAL_LIB_DIR=<含改名副本的目录>）";

// ════════════════════════════════════════════════════════════════════════════
// 函数指针类型（参数/返回按官方声明转录；枚举用 int/void* 承载 —— ABI 逐位一致）
// ════════════════════════════════════════════════════════════════════════════
using MhaFwdFn = int (*)(void*, void*, int, const int*, const int*, const int*,
                         const int*, void*, const void*, const void*, void*,
                         const void*, void*, const void*, void*, void*, size_t,
                         const void*, size_t, void*, size_t, void*);
using MhaBwdDataFn = int (*)(void*, void*, const int*, const int*, const int*,
                             const int*, void*, const void*, void*, void*,
                             const void*, void*, const void*, void*,
                             const void*, void*, const void*, size_t,
                             const void*, size_t, void*, size_t, void*);
using MhaBwdWeightsFn = int (*)(void*, void*, int, void*, const void*, void*,
                                const void*, void*, const void*, void*,
                                const void*, size_t, const void*, void*, size_t,
                                void*, size_t, void*);
using CreateHandleFn = int (*)(void**);
using DestroyHandleFn = int (*)(void*);
using CreateAttnFn = int (*)(void**);
using DestroyAttnFn = int (*)(void*);
using SetAttnFn = int (*)(void*, unsigned, int, double, int, int, int, void*,
                          void*, int, int, int, int, int, int, int, int, int,
                          int, int);
using GetAttnFn = int (*)(void*, unsigned*, int*, double*, int*, int*, int*,
                          void**, void**, int*, int*, int*, int*, int*, int*,
                          int*, int*, int*, int*);
using CreateSeqFn = int (*)(void**);
using DestroySeqFn = int (*)(void*);
using SetSeqFn = int (*)(void*, int, int, const int*, const int*, size_t,
                         const int*, void*);
using CreateDropoutFn = int (*)(void**);
using SetDropoutFn = int (*)(void*, void*, float, void*, size_t,
                             unsigned long long);
using DestroyDropoutFn = int (*)(void*);
using GetBuffersFn = int (*)(void*, void*, size_t*, size_t*, size_t*);
using GetWeightsFn = int (*)(void*, void*, int, size_t, const void*, void*,
                             void**);
using CreateTensorFn = int (*)(void**);
using DestroyTensorFn = int (*)(void*);
using SetTensor4dFn = int (*)(void*, int, int, int, int, int, int);
using GetTensorNdFn = int (*)(void*, int, int*, int*, int*, int*);

// 钩子。
using CountFn = unsigned long long (*)(void);
using RejectCountFn = unsigned long long (*)(int);
using ResetFn = void (*)(void);
using SummaryFn = const char* (*)(int);

// 准入拒绝原因（与 cudnn_mha_admit_stats.h 的枚举逐字对应 —— 只读转录）。
constexpr int kRjNullHandle = 0;
constexpr int kRjNullPointer = 1;
constexpr int kRjDescGetter = 2;
constexpr int kRjDataType = 3;
constexpr int kRjComputeType = 4;
constexpr int kRjDropout = 5;
constexpr int kRjBeam = 6;
constexpr int kRjCurrIdx = 7;
constexpr int kRjShape = 8;
constexpr int kRjLayout = 9;
constexpr int kRjWindow = 10;
constexpr int kRjSeqLen = 11;
constexpr int kRjWeightLayout = 12;
constexpr int kRjWorkBudget = 13;
constexpr int kRjReserve = 14;
constexpr int kRjLaunchNoContext = 15;
constexpr int kRjLaunchFail = 16;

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

struct MhaApi {
  MhaFwdFn fwd = nullptr;
  MhaBwdDataFn bwd_data = nullptr;
  MhaBwdWeightsFn bwd_weights = nullptr;
  SymHooks fwd_h, bwd_data_h, bwd_weights_h;
  ResetFn reset = nullptr;
  SummaryFn summary = nullptr;
  std::string path;

  bool Ready() const {
    return !path.empty() && fwd && bwd_data && bwd_weights && reset && summary &&
           fwd_h.Ready() && bwd_data_h.Ready() && bwd_weights_h.Ready();
  }
};

MhaApi LoadProduct() {
  MhaApi api;
  api.path = PickCudnnProductPath();
  if (api.path.empty()) {
    return api;
  }
  void* handle = dlopen(api.path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    return api;
  }
  api.fwd = reinterpret_cast<MhaFwdFn>(dlsym(handle, "cudnnMultiHeadAttnForward"));
  api.bwd_data =
      reinterpret_cast<MhaBwdDataFn>(dlsym(handle, "cudnnMultiHeadAttnBackwardData"));
  api.bwd_weights =
      reinterpret_cast<MhaBwdWeightsFn>(dlsym(handle, "cudnnMultiHeadAttnBackwardWeights"));
  api.reset =
      reinterpret_cast<ResetFn>(dlsym(handle, "opencuda_cudnn_mha_admit_reset_stats"));
  api.summary =
      reinterpret_cast<SummaryFn>(dlsym(handle, "opencuda_cudnn_mha_admit_reject_summary"));
  auto hooks = [&](SymHooks* h, const char* base) {
    std::string b(base);
    h->local = reinterpret_cast<CountFn>(dlsym(handle, (b + "_local_count").c_str()));
    h->forward =
        reinterpret_cast<CountFn>(dlsym(handle, (b + "_forward_count").c_str()));
    h->fail = reinterpret_cast<CountFn>(dlsym(handle, (b + "_fail_count").c_str()));
    h->reject =
        reinterpret_cast<RejectCountFn>(dlsym(handle, (b + "_admit_reject_count").c_str()));
  };
  hooks(&api.fwd_h, "opencuda_cudnn_mha_fwd");
  hooks(&api.bwd_data_h, "opencuda_cudnn_mha_bwd_data");
  hooks(&api.bwd_weights_h, "opencuda_cudnn_mha_bwd_weights");
  return api;
}

struct OfficialApi {
  MhaFwdFn fwd = nullptr;
  MhaBwdDataFn bwd_data = nullptr;
  MhaBwdWeightsFn bwd_weights = nullptr;
  CreateHandleFn create = nullptr;
  DestroyHandleFn destroy = nullptr;
  CreateAttnFn create_attn = nullptr;
  DestroyAttnFn destroy_attn = nullptr;
  SetAttnFn set_attn = nullptr;
  GetAttnFn get_attn = nullptr;
  CreateSeqFn create_seq = nullptr;
  DestroySeqFn destroy_seq = nullptr;
  SetSeqFn set_seq = nullptr;
  CreateDropoutFn create_dropout = nullptr;
  SetDropoutFn set_dropout = nullptr;
  DestroyDropoutFn destroy_dropout = nullptr;
  GetBuffersFn get_buffers = nullptr;
  GetWeightsFn get_weights = nullptr;
  CreateTensorFn create_tensor = nullptr;
  DestroyTensorFn destroy_tensor = nullptr;
  SetTensor4dFn set_tensor4d = nullptr;
  GetTensorNdFn get_tensor_nd = nullptr;
  void* handle = nullptr;

  bool Ready() const {
    return fwd && bwd_data && bwd_weights && create && destroy && create_attn &&
           destroy_attn && set_attn && get_attn && create_seq && destroy_seq &&
           set_seq && create_dropout && set_dropout && destroy_dropout &&
           get_buffers && get_weights && create_tensor && destroy_tensor &&
           set_tensor4d && get_tensor_nd;
  }
};

OfficialApi LoadOfficial() {
  OfficialApi api;
  api.fwd = OfficialSym<MhaFwdFn>("cudnnMultiHeadAttnForward");
  api.bwd_data = OfficialSym<MhaBwdDataFn>("cudnnMultiHeadAttnBackwardData");
  api.bwd_weights =
      OfficialSym<MhaBwdWeightsFn>("cudnnMultiHeadAttnBackwardWeights");
  api.create = OfficialSym<CreateHandleFn>("cudnnCreate");
  api.destroy = OfficialSym<DestroyHandleFn>("cudnnDestroy");
  api.create_attn = OfficialSym<CreateAttnFn>("cudnnCreateAttnDescriptor");
  api.destroy_attn = OfficialSym<DestroyAttnFn>("cudnnDestroyAttnDescriptor");
  api.set_attn = OfficialSym<SetAttnFn>("cudnnSetAttnDescriptor");
  api.get_attn = OfficialSym<GetAttnFn>("cudnnGetAttnDescriptor");
  api.create_seq = OfficialSym<CreateSeqFn>("cudnnCreateSeqDataDescriptor");
  api.destroy_seq = OfficialSym<DestroySeqFn>("cudnnDestroySeqDataDescriptor");
  api.set_seq = OfficialSym<SetSeqFn>("cudnnSetSeqDataDescriptor");
  api.create_dropout = OfficialSym<CreateDropoutFn>("cudnnCreateDropoutDescriptor");
  api.set_dropout = OfficialSym<SetDropoutFn>("cudnnSetDropoutDescriptor");
  api.destroy_dropout = OfficialSym<DestroyDropoutFn>("cudnnDestroyDropoutDescriptor");
  api.get_buffers = OfficialSym<GetBuffersFn>("cudnnGetMultiHeadAttnBuffers");
  api.get_weights =
      OfficialSym<GetWeightsFn>("cudnnGetMultiHeadAttnWeights");
  api.create_tensor = OfficialSym<CreateTensorFn>("cudnnCreateTensorDescriptor");
  api.destroy_tensor =
      OfficialSym<DestroyTensorFn>("cudnnDestroyTensorDescriptor");
  api.set_tensor4d = OfficialSym<SetTensor4dFn>("cudnnSetTensor4dDescriptor");
  api.get_tensor_nd = OfficialSym<GetTensorNdFn>("cudnnGetTensorNdDescriptor");
  if (!api.Ready()) {
    return api;
  }
  if (api.create(&api.handle) != 0) {
    api.handle = nullptr;
  }
  return api;
}

// ── desc RAII（官方 policy 对象；只经官方 API 建/毁 —— 纪律⑯ 按值传参）──────
struct AttnDesc {
  void* d = nullptr;
  const OfficialApi* api = nullptr;
  bool Set(unsigned mode, int nHeads, double sm, int dt, int cp, int mt,
           void* dropA, void* dropP, int qS, int kS, int vS, int qP, int kP,
           int vP, int OP, int qoMax, int kvMax, int maxB, int maxBeam) {
    if (api == nullptr || api->create_attn(&d) != 0) return false;
    if (api->set_attn(d, mode, nHeads, sm, dt, cp, mt, dropA, dropP, qS, kS,
                      vS, qP, kP, vP, OP, qoMax, kvMax, maxB, maxBeam) != 0)
      return false;
    return true;
  }
  ~AttnDesc() {
    if (d && api) api->destroy_attn(d);  // 按值传参。
  }
};

struct SeqDesc {
  void* d = nullptr;
  const OfficialApi* api = nullptr;
  bool Set(int dtype, const std::vector<int>& dimA, const std::vector<int>& axes,
           const std::vector<int>& lengths) {
    if (api == nullptr || api->create_seq(&d) != 0) return false;
    if (api->set_seq(d, dtype, (int)dimA.size(), dimA.data(), axes.data(),
                     lengths.size(), lengths.data(), nullptr) != 0)
      return false;
    return true;
  }
  ~SeqDesc() {
    if (d && api) api->destroy_seq(d);
  }
};

struct DropoutDesc {
  void* d = nullptr;
  const OfficialApi* api = nullptr;
  bool Set(void* handle, float ratio) {
    if (api == nullptr || api->create_dropout(&d) != 0) return false;
    // states=NULL, stateSize=0, seed=0 —— 官方 RNG（C2b 判例：不可复刻）。
    if (api->set_dropout(d, handle, ratio, nullptr, 0, 0) != 0) return false;
    return true;
  }
  ~DropoutDesc() {
    if (d && api) api->destroy_dropout(d);
  }
};

// ════════════════════════════════════════════════════════════════════════════
// GPU 夹具 + 比较 + 确定性输入（与 test_cudnn_stf.cc 同款）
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

// 非对称图案（逐槽不同值 —— 纪律⑧）。
std::vector<double> PatternAsym(size_t n, double seed) {
  std::vector<double> v(n);
  for (size_t i = 0; i < n; ++i) {
    const double s = std::sin((double)(i + 1) * 12.9898 + seed * 78.233) *
                     43758.5453;
    v[i] = (s - std::floor(s)) * 2.0 - 1.0;  // [-1, 1)
  }
  return v;
}

std::vector<float> ToF32(const std::vector<double>& v) {
  std::vector<float> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = (float)v[i];
  return o;
}

std::vector<double> FromF32(const std::vector<float>& v) {
  std::vector<double> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = (double)v[i];
  return o;
}

// 逐元素容差比对（abs <= atol + rtol*|ref|；rules.numeric.mode 同款）。
// 流式宏丢弃 << 消息 → 直接 ReportFailure 带 what 标签（区分各比对点）。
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

// 噪声感知带判据（相对 Frobenius；stf 带判例同款方法 —— 官方 fp32 归约噪声）。
void ExpectFrobWithin(const char* what, const std::vector<double>& a,
                      const std::vector<double>& b, double band) {
  if (a.size() != b.size()) {
    ::opencuda::test::ReportFailure(__FILE__, __LINE__,
                                    std::string(what) + ": size mismatch");
    return;
  }
  double num = 0, den = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double d = a[i] - b[i];
    num += d * d;
    den += b[i] * b[i];
  }
  const double rel = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
  if (rel > band) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s: relFrobenius %g > %g", what, rel, band);
    ::opencuda::test::ReportFailure(__FILE__, __LINE__, buf);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 宿主参照（double）—— 从 SA-0147 已验证探针移植（cpu_ref / ref_bwd，
// nonsquare 干净 fp32 形状 vs 官方 3e-7 / dQ 1.3e-7 / dWQ 7e-8）
// ════════════════════════════════════════════════════════════════════════════

struct MhaCfgT {
  int nHeads = 2, qSize = 3, kSize = 3, vSize = 3;
  int qProj = 6, kProj = 6, vProj = 6, oProj = 5;
  double sm = 0.5;
  int nQ = 4, nK = 4, B = 1;
  std::vector<int> lenQO, lenKV;  // size B
  std::vector<int> lo, hi;        // size nQ
  bool bias = false;
  bool residual = false;
  int currIdx = -1;
  int beam = 1;
};

struct MhaLayout {
  long long offE[8] = {};
  int strides[8][3] = {};
  int valid[8] = {};
};

// 恒等布局 [T][B][1][V] 元素索引。
inline size_t IdxTBV(int t, int b, int v, int B, int V) {
  return ((size_t)t * B + b) * V + v;
}

// 前向参照（double）。out 形状 [nQ][B][oV]（恒等布局展平）。
void RefMhaFwd(const MhaCfgT& c, const std::vector<float>& q,
               const std::vector<float>& k, const std::vector<float>& v,
               const std::vector<float>& residual,
               const std::vector<float>& w, const MhaLayout& L,
               std::vector<double>& out) {
  const int vDim = c.vProj > 0 ? c.vProj : c.vSize;
  const int oV = c.oProj > 0 ? c.oProj : c.nHeads * vDim;
  out.assign((size_t)c.nQ * c.B * oV, 0.0);
  auto W = [&](int kind, int i, int o, int ci) {
    return (double)w[L.offE[kind] + (long long)i * L.strides[kind][0] +
                     (long long)o * L.strides[kind][1] +
                     (long long)ci * L.strides[kind][2]];
  };
  auto B = [&](int kind, int i, int o) {
    if (!c.bias || !L.valid[kind]) return 0.0;
    return (double)w[L.offE[kind] + (long long)i * L.strides[kind][0] +
                     (long long)o * L.strides[kind][1]];
  };
  for (int b = 0; b < c.B; ++b) {
    for (int t = 0; t < c.nQ; ++t) {
      const bool valid = (c.currIdx < 0) ? (t < c.lenQO[b]) : (t == c.currIdx);
      if (!valid) continue;  // 无效槽位官方写 0（out 已 assign 0）。
      for (int i = 0; i < c.nHeads; ++i) {
        // q 投影
        std::vector<double> qi(c.qProj, 0.0);
        for (int p = 0; p < c.qProj; ++p) {
          double acc = B(4, i, p);
          for (int ci = 0; ci < c.qSize; ++ci)
            acc += W(0, i, p, ci) * (double)q[IdxTBV(t, b, ci, c.B, c.qSize)];
          qi[p] = acc;
        }
        // 窗口 + 分数 + softmax
        int sLo = c.lo[t], sHi = c.hi[t];
        if (sHi > c.lenKV[b]) sHi = c.lenKV[b];
        if (sLo > sHi) sLo = sHi;
        std::vector<double> scores;
        double mx = -1e300;
        for (int s = sLo; s < sHi; ++s) {
          double dot = 0;
          for (int p = 0; p < c.qProj; ++p) {
            double ki = B(5, i, p);
            for (int ci = 0; ci < c.kSize; ++ci)
              ki += W(1, i, p, ci) * (double)k[IdxTBV(s, b, ci, c.B, c.kSize)];
            dot += qi[p] * ki;
          }
          scores.push_back(c.sm * dot);
          mx = std::max(mx, scores.back());
        }
        double sum = 0;
        for (auto& x : scores) { x = std::exp(x - mx); sum += x; }
        if (sum > 0) for (auto& x : scores) x /= sum;
        // h_i = Σ_s P[s]·v_i[s]
        std::vector<double> hh(vDim, 0.0);
        {
          int x = 0;
          for (int s = sLo; s < sHi; ++s, ++x) {
            for (int p = 0; p < vDim; ++p) {
              double vi = B(6, i, p);
              for (int ci = 0; ci < c.vSize; ++ci)
                vi += W(2, i, p, ci) * (double)v[IdxTBV(s, b, ci, c.B, c.vSize)];
              hh[p] += scores[x] * vi;
            }
          }
        }
        // 输出投影
        if (c.oProj > 0) {
          for (int p = 0; p < c.oProj; ++p) {
            double acc = 0;
            for (int qq = 0; qq < vDim; ++qq) acc += W(3, i, p, qq) * hh[qq];
            out[IdxTBV(t, b, p, c.B, oV)] += acc;
          }
        } else {
          for (int p = 0; p < vDim; ++p)
            out[IdxTBV(t, b, i * vDim + p, c.B, oV)] += hh[p];
        }
      }
      if (c.oProj > 0 && c.bias)
        for (int p = 0; p < c.oProj; ++p)
          out[IdxTBV(t, b, p, c.B, oV)] += B(7, 0, p);
      if (c.residual)
        for (int p = 0; p < oV; ++p)
          out[IdxTBV(t, b, p, c.B, oV)] +=
              (double)residual[IdxTBV(t, b, p, c.B, c.qSize)];
    }
  }
}

// 反向参照（double）：dq/dk/dv（[nQ/nK][B][S]）+ dW 逻辑矩阵（打包前）。
// 公式 = SA-0147 P4b 三方对照钉死（解析 = 官方 = 数值伴随）。
struct MhaBwdRef {
  std::vector<double> dq, dk, dv;        // 打包前逻辑（与设备布局同：[T][B][S] 展平）
  std::vector<double> dWQ, dWK, dWV, dWO;  // 逻辑 [H][out][in]
  std::vector<double> dbQ, dbK, dbV, dbO;  // bias 梯度（可选）
};

void RefMhaBwd(const MhaCfgT& c, const std::vector<float>& q,
               const std::vector<float>& k, const std::vector<float>& v,
               const std::vector<float>& dout, const std::vector<float>& w,
               const MhaLayout& L, MhaBwdRef& R) {
  const int vDim = c.vProj > 0 ? c.vProj : c.vSize;
  const int oV = c.oProj > 0 ? c.oProj : c.nHeads * vDim;
  const int H = c.nHeads, P = c.qProj, S = c.qSize;
  R.dq.assign((size_t)c.nQ * c.B * S, 0.0);
  R.dk.assign((size_t)c.nK * c.B * c.kSize, 0.0);
  R.dv.assign((size_t)c.nK * c.B * c.vSize, 0.0);
  R.dWQ.assign((size_t)H * P * S, 0.0);
  R.dWK.assign((size_t)H * c.kProj * c.kSize, 0.0);
  R.dWV.assign((size_t)H * vDim * c.vSize, 0.0);
  R.dWO.assign((size_t)H * (c.oProj > 0 ? c.oProj : 0) * vDim, 0.0);
  R.dbQ.assign((size_t)H * P, 0.0);
  R.dbK.assign((size_t)H * c.kProj, 0.0);
  R.dbV.assign((size_t)H * vDim, 0.0);
  R.dbO.assign(c.oProj > 0 ? c.oProj : 0, 0.0);
  auto W = [&](int kind, int i, int o, int ci) {
    return (double)w[L.offE[kind] + (long long)i * L.strides[kind][0] +
                     (long long)o * L.strides[kind][1] +
                     (long long)ci * L.strides[kind][2]];
  };
  auto B = [&](int kind, int i, int o) {
    if (!c.bias || !L.valid[kind]) return 0.0;
    return (double)w[L.offE[kind] + (long long)i * L.strides[kind][0] +
                     (long long)o * L.strides[kind][1]];
  };
  (void)B;
  for (int b = 0; b < c.B; ++b) {
    for (int t = 0; t < c.nQ; ++t) {
      if (t >= c.lenQO[b]) continue;  // 无效槽位：输出恒 0 → 梯度 0。
      for (int i = 0; i < H; ++i) {
        // 前向重算：qh / kh[:, s] / vh[:, s] / scores / P
        std::vector<double> qh(P, 0.0);
        for (int p = 0; p < P; ++p) {
          double acc = c.bias ? B(4, i, p) : 0.0;
          for (int ci = 0; ci < S; ++ci)
            acc += W(0, i, p, ci) * (double)q[IdxTBV(t, b, ci, c.B, S)];
          qh[p] = acc;
        }
        int sLo = c.lo[t], sHi = c.hi[t];
        if (sHi > c.lenKV[b]) sHi = c.lenKV[b];
        if (sLo > sHi) sLo = sHi;
        const int winLen = sHi - sLo;
        std::vector<double> kh((size_t)P * winLen), vh((size_t)vDim * winLen);
        std::vector<double> scores(winLen);
        for (int s = 0; s < winLen; ++s) {
          for (int p = 0; p < P; ++p) {
            double acc = c.bias ? B(5, i, p) : 0.0;
            for (int ci = 0; ci < c.kSize; ++ci)
              acc += W(1, i, p, ci) *
                     (double)k[IdxTBV(sLo + s, b, ci, c.B, c.kSize)];
            kh[(size_t)p * winLen + s] = acc;
          }
          for (int p = 0; p < vDim; ++p) {
            double acc = c.bias ? B(6, i, p) : 0.0;
            for (int ci = 0; ci < c.vSize; ++ci)
              acc += W(2, i, p, ci) *
                     (double)v[IdxTBV(sLo + s, b, ci, c.B, c.vSize)];
            vh[(size_t)p * winLen + s] = acc;
          }
          double dot = 0;
          for (int p = 0; p < P; ++p) dot += qh[p] * kh[(size_t)p * winLen + s];
          scores[s] = c.sm * dot;
        }
        double mx = -1e300;
        for (auto& x : scores) mx = std::max(mx, x);
        double sum = 0;
        for (auto& x : scores) { x = std::exp(x - mx); sum += x; }
        if (sum > 0) for (auto& x : scores) x /= sum;  // P
        // dhh[p] = Σ_o WO[i,o,p]·dout[t,o]
        std::vector<double> dhh(vDim, 0.0);
        if (c.oProj > 0)
          for (int p = 0; p < vDim; ++p) {
            double acc = 0;
            for (int o = 0; o < c.oProj; ++o)
              acc += W(3, i, o, p) * (double)dout[IdxTBV(t, b, o, c.B, oV)];
            dhh[p] = acc;
          }
        // dP[s] = Σ_p vh[p,s]·dhh[p]；row = Σ P·dP；draw = sm·P·(dP − row)
        std::vector<double> dP(winLen), draw(winLen);
        double row = 0;
        for (int s = 0; s < winLen; ++s) {
          double acc = 0;
          for (int p = 0; p < vDim; ++p) acc += vh[(size_t)p * winLen + s] * dhh[p];
          dP[s] = acc;
          row += scores[s] * acc;
        }
        for (int s = 0; s < winLen; ++s)
          draw[s] = c.sm * scores[s] * (dP[s] - row);
        // dqh[p] = Σ_s draw[s]·kh[p,s]
        std::vector<double> dqh(P, 0.0);
        for (int p = 0; p < P; ++p) {
          double acc = 0;
          for (int s = 0; s < winLen; ++s)
            acc += draw[s] * kh[(size_t)p * winLen + s];
          dqh[p] = acc;
        }
        // dvh[p,s] = dhh[p]·P[s]（供 dkdv 跨 t 累加 —— 此处 per-(b,t) 局部）
        // dq[t,ci] += Σ_i Σ_p WQ[i,p,ci]·dqh[p]
        for (int ci = 0; ci < S; ++ci) {
          double acc = 0;
          for (int p = 0; p < P; ++p) acc += W(0, i, p, ci) * dqh[p];
          R.dq[IdxTBV(t, b, ci, c.B, S)] += acc;
        }
        // dWQ[i,p,ci] += dqh[p]·q[t,ci]；dbQ[i,p] += dqh[p]
        for (int p = 0; p < P; ++p) {
          R.dbQ[(size_t)i * P + p] += dqh[p];
          for (int ci = 0; ci < S; ++ci)
            R.dWQ[((size_t)i * P + p) * S + ci] +=
                dqh[p] * (double)q[IdxTBV(t, b, ci, c.B, S)];
        }
        // dWO[i,o,p] += hh_i[p]·dout[t,o]（hh 需重算）
        if (c.oProj > 0) {
          std::vector<double> hh(vDim, 0.0);
          for (int s = 0; s < winLen; ++s)
            for (int p = 0; p < vDim; ++p)
              hh[p] += scores[s] * vh[(size_t)p * winLen + s];
          for (int o = 0; o < c.oProj; ++o) {
            const double doVal = (double)dout[IdxTBV(t, b, o, c.B, oV)];
            for (int p = 0; p < vDim; ++p)
              R.dWO[((size_t)i * c.oProj + o) * vDim + p] += hh[p] * doVal;
          }
        }
        // dkh/dvh 跨 t 累加到 dk/dv（per-(b,s)）：dkh[p,s] = draw[s]·qh[p]
        //   → dk[s,ci] += Σ_i Σ_p WK[i,p,ci]·dkh[p,s]
        for (int s = 0; s < winLen; ++s) {
          const int sAbs = sLo + s;
          for (int ci = 0; ci < c.kSize; ++ci) {
            double acc = 0;
            for (int p = 0; p < P; ++p)
              acc += W(1, i, p, ci) * (draw[s] * qh[p]);
            R.dk[IdxTBV(sAbs, b, ci, c.B, c.kSize)] += acc;
          }
          for (int ci = 0; ci < c.vSize; ++ci) {
            double acc = 0;
            for (int p = 0; p < vDim; ++p)
              acc += W(2, i, p, ci) * (dhh[p] * scores[s]);
            R.dv[IdxTBV(sAbs, b, ci, c.B, c.vSize)] += acc;
          }
          // dWK[i,p,ci] += dkh[p,s]·k[s,ci]；dWV[i,p,ci] += dvh[p,s]·v[s,ci]
          for (int p = 0; p < P; ++p) {
            R.dbK[(size_t)i * P + p] += draw[s] * qh[p];
            for (int ci = 0; ci < c.kSize; ++ci)
              R.dWK[((size_t)i * P + p) * c.kSize + ci] +=
                  (draw[s] * qh[p]) * (double)k[IdxTBV(sAbs, b, ci, c.B, c.kSize)];
          }
          for (int p = 0; p < vDim; ++p) {
            R.dbV[(size_t)i * vDim + p] += dhh[p] * scores[s];
            for (int ci = 0; ci < c.vSize; ++ci)
              R.dWV[((size_t)i * vDim + p) * c.vSize + ci] +=
                  (dhh[p] * scores[s]) * (double)v[IdxTBV(sAbs, b, ci, c.B, c.vSize)];
          }
        }
      }
    }
    // dbO[o] += Σ_t dout[t,o]（oProj>0 且 bias；per-batch 累加到全局 dbO）
    if (c.oProj > 0 && c.bias) {
      for (int t = 0; t < c.nQ; ++t) {
        if (t >= c.lenQO[b]) continue;
        for (int o = 0; o < c.oProj; ++o)
          R.dbO[o] += (double)dout[IdxTBV(t, b, o, c.B, oV)];
      }
    }
  }
}

// ── 逻辑 dW → 打包布局 scatter（gap 置 0，比对时按 mask 过滤）──────────────────
void ScatterLogical(std::vector<double>& packed, const MhaLayout& L, int kind,
                    int nHeads, int outD, int inD,
                    const std::vector<double>& logical) {
  if (!L.valid[kind]) return;
  for (int i = 0; i < nHeads; ++i)
    for (int o = 0; o < outD; ++o)
      for (int ci = 0; ci < inD; ++ci) {
        const size_t pos = (size_t)(L.offE[kind] +
                                    (long long)i * L.strides[kind][0] +
                                    (long long)o * L.strides[kind][1] +
                                    (long long)ci * L.strides[kind][2]);
        if (pos < packed.size())
          packed[pos] = logical[((size_t)i * outD + o) * inD + ci];
      }
}
// bias 逻辑 [nHeads][out]（O bias [1][out]）→ 打包。
void ScatterBias(std::vector<double>& packed, const MhaLayout& L, int kind,
                 int rows, int outD, const std::vector<double>& logical) {
  if (!L.valid[kind]) return;
  for (int i = 0; i < rows; ++i)
    for (int o = 0; o < outD; ++o) {
      const size_t pos = (size_t)(L.offE[kind] +
                                  (long long)i * L.strides[kind][0] +
                                  (long long)o * L.strides[kind][1]);
      if (pos < packed.size()) packed[pos] = logical[(size_t)i * outD + o];
    }
}

// 带 mask 的逐元素比对（过滤打包布局的 gap —— gap 位两侧都不比对）。
void ExpectWithinMasked(const char* what, const std::vector<double>& a,
                        const std::vector<double>& b,
                        const std::vector<char>& mask, double rtol,
                        double atol) {
  if (a.size() != b.size() || a.size() != mask.size()) {
    ::opencuda::test::ReportFailure(__FILE__, __LINE__,
                                    std::string(what) + ": size mismatch");
    return;
  }
  double worst = 0;
  size_t worstI = 0;
  long long bad = 0, compared = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!mask[i]) continue;
    ++compared;
    const double diff = std::fabs(a[i] - b[i]);
    const double thresh = atol + rtol * std::fabs(b[i]);
    if (diff > thresh) ++bad;
    if (diff > worst) {
      worst = diff;
      worstI = i;
    }
  }
  if (compared == 0) {
    ::opencuda::test::ReportFailure(__FILE__, __LINE__,
                                    std::string(what) + ": mask 全空");
    return;
  }
  if (bad != 0) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s: %lld/%lld 超差（worst %g @ %zu）", what,
                  bad, compared, worst, worstI);
    ::opencuda::test::ReportFailure(__FILE__, __LINE__, buf);
  }
}

// 从布局构建有效位 mask（逐 kind 的 [d0,d1,d2] 张量区域）。
std::vector<char> BuildMask(size_t nElems, const MhaLayout& L,
                            const int dims[8][3]) {
  std::vector<char> mask(nElems, 0);
  for (int kind = 0; kind < 8; ++kind) {
    if (!L.valid[kind]) continue;
    for (int i = 0; i < dims[kind][0]; ++i)
      for (int o = 0; o < dims[kind][1]; ++o)
        for (int ci = 0; ci < dims[kind][2]; ++ci) {
          const long long pos = L.offE[kind] +
                                (long long)i * L.strides[kind][0] +
                                (long long)o * L.strides[kind][1] +
                                (long long)ci * L.strides[kind][2];
          if (pos >= 0 && pos < (long long)nElems) mask[(size_t)pos] = 1;
        }
  }
  return mask;
}

// ════════════════════════════════════════════════════════════════════════════
// MHA 夹具（desc + 设备缓冲 + 权重布局查询）
// ════════════════════════════════════════════════════════════════════════════
struct MhaFixture {
  MhaCfgT cfg;
  AttnDesc attn;
  SeqDesc qd, kd, vd, od;
  std::vector<float> q, k, v, residual, w;
  std::vector<float> dout;
  std::vector<int> devLenQO, devLenKV;
  DeviceBuf Q, K, V, RES, W, OUT, WS, RESV, RESV_OFF, DLQ, DLK;
  DeviceBuf DQ, DK, DV, DOUTB, DWB;
  MhaLayout L;
  int Ldims[8][3] = {};
  size_t wSize = 0, wsSize = 0, rsSize = 0;
  int oV = 0, vDim = 0;
  bool ok = false;
  std::string err;

  bool Setup(const OfficialApi* api, const MhaCfgT& c, bool training,
             bool withBwd) {
    cfg = c;
    if (cfg.lenQO.empty()) cfg.lenQO.assign(cfg.B, cfg.nQ);
    if (cfg.lenKV.empty()) cfg.lenKV.assign(cfg.B, cfg.nK);
    if (cfg.lo.empty()) cfg.lo.assign(cfg.nQ, 0);
    if (cfg.hi.empty()) cfg.hi.assign(cfg.nQ, cfg.nK);
    vDim = cfg.vProj > 0 ? cfg.vProj : cfg.vSize;
    oV = cfg.oProj > 0 ? cfg.oProj : cfg.nHeads * vDim;
    attn.api = api;
    const unsigned mode = (cfg.bias ? kAttnEnableBiases : kAttnDisableBiases) |
                          kAttnQueryMapAllToOne;
    const int qoMax = std::max(cfg.nQ, 8), kvMax = std::max(cfg.nK, 8);
    if (!attn.Set(mode, cfg.nHeads, cfg.sm, kDataFloat, kDataFloat, kMathDefault,
                  nullptr, nullptr, cfg.qSize, cfg.kSize, cfg.vSize, cfg.qProj,
                  cfg.kProj, cfg.vProj, cfg.oProj, qoMax, kvMax, cfg.B,
                  cfg.beam)) {
      err = "SetAttnDescriptor 失败";
      return false;
    }
    if (!qd.Set(kDataFloat, {cfg.nQ, cfg.B, cfg.beam, cfg.qSize}, {0, 1, 2, 3},
                cfg.lenQO) ||
        !kd.Set(kDataFloat, {cfg.nK, cfg.B, cfg.beam, cfg.kSize}, {0, 1, 2, 3},
                cfg.lenKV) ||
        !vd.Set(kDataFloat, {cfg.nK, cfg.B, cfg.beam, cfg.vSize}, {0, 1, 2, 3},
                cfg.lenKV) ||
        !od.Set(kDataFloat, {cfg.nQ, cfg.B, cfg.beam, oV}, {0, 1, 2, 3},
                cfg.lenQO)) {
      err = "SetSeqDataDescriptor 失败";
      return false;
    }
    if (api->get_buffers(api->handle, attn.d, &wSize, &wsSize,
                         training ? &rsSize : nullptr) != 0) {
      err = "GetMultiHeadAttnBuffers 失败";
      return false;
    }
    // host 填充（确定性非对称）。
    const size_t nq = (size_t)cfg.nQ * cfg.B * cfg.qSize;
    const size_t nk = (size_t)cfg.nK * cfg.B * cfg.kSize;
    const size_t nv = (size_t)cfg.nK * cfg.B * cfg.vSize;
    q = ToF32(PatternAsym(nq, 1.0));
    k = ToF32(PatternAsym(nk, 2.0));
    v = ToF32(PatternAsym(nv, 3.0));
    w.assign(wSize / 4, 0.0f);
    {
      const std::vector<double> wp = PatternAsym(wSize / 4, 4.0);
      for (size_t i = 0; i < w.size(); ++i) w[i] = (float)wp[i];
    }
    if (cfg.residual) residual = ToF32(PatternAsym(nq, 5.0));
    dout = ToF32(PatternAsym((size_t)cfg.nQ * cfg.B * oV, 6.0));
    devLenQO = cfg.lenQO;
    devLenKV = cfg.lenKV;
    // 上传。
    if (!UploadDevice(q.data(), q.size() * 4, &Q, &err) ||
        !UploadDevice(k.data(), k.size() * 4, &K, &err) ||
        !UploadDevice(v.data(), v.size() * 4, &V, &err) ||
        !UploadDevice(w.data(), w.size() * 4, &W, &err) ||
        !UploadDevice(devLenQO.data(), devLenQO.size() * 4, &DLQ, &err) ||
        !UploadDevice(devLenKV.data(), devLenKV.size() * 4, &DLK, &err))
      return false;
    if (cfg.residual &&
        !UploadDevice(residual.data(), residual.size() * 4, &RES, &err))
      return false;
    // 权重布局查询（官方 get_weights → 偏移 + strides）。
    if (!QueryLayout(api)) return false;
    // 输出 / 工作区 / reserve / bwd 缓冲。
    const size_t nOut = (size_t)cfg.nQ * cfg.B * oV;
    if (!UploadDevice(std::vector<float>(nOut, 0.0f).data(), nOut * 4, &OUT,
                      &err))
      return false;
    {
      const size_t wsBytes = wsSize ? wsSize : 1;
      CUdeviceptr p = 0;
      if (opencuda::kernel_test::GetDriver().mem_alloc_v2(&p, wsBytes) !=
          CUDA_SUCCESS) {
        err = "alloc WS";
        return false;
      }
      WS.ptr = reinterpret_cast<void*>((uintptr_t)p);
      WS.bytes = wsBytes;
    }
    if (training && rsSize) {
      CUdeviceptr p = 0;
      if (opencuda::kernel_test::GetDriver().mem_alloc_v2(&p, rsSize) !=
          CUDA_SUCCESS) {
        err = "alloc RESV";
        return false;
      }
      RESV.ptr = reinterpret_cast<void*>((uintptr_t)p);
      RESV.bytes = rsSize;
      // 官方侧独立 reserve（bwd 对照：本方/官方各一份 —— 官方 bwd 读自己的
      // reserve，本方 bwd 读自己的 magic 头；共用会互相污染）。
      CUdeviceptr p2 = 0;
      if (opencuda::kernel_test::GetDriver().mem_alloc_v2(&p2, rsSize) !=
          CUDA_SUCCESS) {
        err = "alloc RESV_OFF";
        return false;
      }
      RESV_OFF.ptr = reinterpret_cast<void*>((uintptr_t)p2);
      RESV_OFF.bytes = rsSize;
    }
    if (withBwd) {
      if (!UploadDevice(std::vector<float>(nq, 0.0f).data(), nq * 4, &DQ,
                        &err) ||
          !UploadDevice(std::vector<float>(nk, 0.0f).data(), nk * 4, &DK,
                        &err) ||
          !UploadDevice(std::vector<float>(nv, 0.0f).data(), nv * 4, &DV,
                        &err) ||
          !UploadDevice(dout.data(), dout.size() * 4, &DOUTB, &err) ||
          !UploadDevice(std::vector<float>(wSize / 4, 0.0f).data(), wSize,
                        &DWB, &err))
        return false;
    }
    ok = true;
    return true;
  }

  bool QueryLayout(const OfficialApi* api) {
    // 每 kind 的期望 out/in 维（与准入面同约定）。
    const int outDim[8] = {cfg.qProj, cfg.kProj, cfg.vProj, cfg.oProj,
                           cfg.qProj, cfg.kProj, cfg.vProj, cfg.oProj};
    (void)outDim;
    for (int kind = 0; kind < 8; ++kind) {
      L.valid[kind] = 0;
      const bool isBias = kind >= 4;
      if (isBias && !cfg.bias) continue;
      if (!isBias && outDim[kind] == 0) continue;
      void* td = nullptr;
      if (api->create_tensor(&td) != 0) {
        err = "create_tensor";
        return false;
      }
      api->set_tensor4d(td, kTensorNCHW, kDataFloat, 1, 1, 1, 1);
      void* wAddr = nullptr;
      const int rc = api->get_weights(api->handle, attn.d, kind, wSize, W.ptr,
                                      td, &wAddr);
      if (rc == 0 && wAddr != nullptr) {
        int dt = 0, nb = 0, dims[8] = {}, str[8] = {};
        api->get_tensor_nd(td, 8, &dt, &nb, dims, str);
        L.offE[kind] = ((char*)wAddr - (char*)W.ptr) / 4;
        for (int x = 0; x < 3 && x < nb; ++x) {
          L.strides[kind][x] = str[x];
          Ldims[kind][x] = dims[x];
        }
        L.valid[kind] = 1;
      }
      api->destroy_tensor(td);
      if (!L.valid[kind]) {
        err = "get_weights kind " + std::to_string(kind);
        return false;
      }
    }
    return true;
  }
};

// ════════════════════════════════════════════════════════════════════════════
// 调用辅助（产物 / 官方共用同一组 desc + 输入缓冲；out/reserve 各自独立）
// ════════════════════════════════════════════════════════════════════════════
int CallFwd(const MhaApi& api, void* handle, MhaFixture& f, void* outPtr,
            void* resPtr, bool training, int currIdx = -1) {
  return api.fwd(handle, f.attn.d, currIdx, f.cfg.lo.data(), f.cfg.hi.data(),
                 (const int*)f.DLQ.ptr, (const int*)f.DLK.ptr, f.qd.d, f.Q.ptr,
                 f.cfg.residual ? f.RES.ptr : nullptr, f.kd.d, f.K.ptr, f.vd.d,
                 f.V.ptr, f.od.d, outPtr, f.wSize, f.W.ptr, f.wsSize, f.WS.ptr,
                 training ? f.rsSize : 0, training ? resPtr : nullptr);
}
int CallFwdOfficial(const OfficialApi& api, MhaFixture& f, void* outPtr,
                    void* resPtr, bool training, int currIdx = -1) {
  return api.fwd(api.handle, f.attn.d, currIdx, f.cfg.lo.data(), f.cfg.hi.data(),
                 (const int*)f.DLQ.ptr, (const int*)f.DLK.ptr, f.qd.d, f.Q.ptr,
                 f.cfg.residual ? f.RES.ptr : nullptr, f.kd.d, f.K.ptr, f.vd.d,
                 f.V.ptr, f.od.d, outPtr, f.wSize, f.W.ptr, f.wsSize, f.WS.ptr,
                 training ? f.rsSize : 0, training ? resPtr : nullptr);
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 1：产物绑定（ELF 解析；场景 A/B 都跑）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnMhaBinding, ThreeSymbolsGlobalPlusHooks) {
  const std::string path = PickCudnnProductPath();
  if (path.empty()) SKIP_TEST("产物 libcudnn.so.9 不在可执行文件目录（先构建）");
  // ① 3 符号强定义 → STB_GLOBAL（W→T 证明；本批全 hybrid）。
  const char* globals3[] = {
      "cudnnMultiHeadAttnForward",
      "cudnnMultiHeadAttnBackwardData",
      "cudnnMultiHeadAttnBackwardWeights",
  };
  for (const char* sym : globals3) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        QueryDynamicSymbol(path, sym);
    EXPECT_TRUE(info.defined) << sym << " 未定义";
    EXPECT_TRUE(info.binding == SymbolBinding::kGlobal)
        << sym << " binding 非 GLOBAL（W→T 失败？）";
  }
  // ② 钩子面（14 个 = 3 符号 × 4 + reset + summary）。
  const char* hooks[] = {
      "opencuda_cudnn_mha_admit_reset_stats",
      "opencuda_cudnn_mha_admit_reject_summary",
      "opencuda_cudnn_mha_fwd_local_count",
      "opencuda_cudnn_mha_fwd_forward_count",
      "opencuda_cudnn_mha_fwd_fail_count",
      "opencuda_cudnn_mha_fwd_admit_reject_count",
      "opencuda_cudnn_mha_bwd_data_local_count",
      "opencuda_cudnn_mha_bwd_data_forward_count",
      "opencuda_cudnn_mha_bwd_data_fail_count",
      "opencuda_cudnn_mha_bwd_data_admit_reject_count",
      "opencuda_cudnn_mha_bwd_weights_local_count",
      "opencuda_cudnn_mha_bwd_weights_forward_count",
      "opencuda_cudnn_mha_bwd_weights_fail_count",
      "opencuda_cudnn_mha_bwd_weights_admit_reject_count",
  };
  for (const char* sym : hooks) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        QueryDynamicSymbol(path, sym);
    EXPECT_TRUE(info.defined) << sym << " 未定义";
    EXPECT_TRUE(info.binding == SymbolBinding::kGlobal);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 2：前向数值（产物 vs 官方 + vs CPU 参照 —— 双独立互证）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnMhaFwdNumerics, VsOfficialAndRef) {
  const MhaApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");
  opencuda::kernel_test::Tolerance tol{};
  if (!LoadConvTolerance("fp32", &tol))
    SKIP_TEST("tolerance.json 缺 cudnn_conv fp32 档");

  // 配置族：NS = 非 4-对齐（官方干净 fp32 —— vs 官方+vs 参照）；
  //         SQ = 4-对齐 square（官方 TF32 噪声 ~1e-2 —— 仅 vs 参照）。
  struct Case {
    const char* name;
    MhaCfgT cfg;
    bool vsOfficial;
  };
  MhaCfgT ns;  // 默认 NS（nHeads=2, sizes 3/6/5）
  MhaCfgT sq = ns;
  sq.qSize = sq.kSize = sq.vSize = 4;
  sq.qProj = sq.kProj = sq.vProj = sq.oProj = 4;
  MhaCfgT nsBias = ns;
  nsBias.bias = true;
  MhaCfgT nsO0 = ns;
  nsO0.oProj = 0;
  MhaCfgT nsRes = ns;
  nsRes.residual = true;
  nsRes.oProj = nsRes.qSize;  // 残差启用 → qDesc VECT(=qSize) 须 == oDesc VECT(=oV=oProj)
  Case cases[] = {
      {"NS_plain", ns, true},
      {"NS_bias", nsBias, true},
      {"NS_oProj0", nsO0, true},
      {"NS_residual", nsRes, true},
      {"SQ_plain", sq, false},  // square：官方 TF32 噪声 → 仅 vs 参照
  };

  for (const Case& cs : cases) {
    MhaFixture f;
    f.attn.api = &official;
    f.qd.api = &official;
    f.kd.api = &official;
    f.vd.api = &official;
    f.od.api = &official;
    if (!f.Setup(&official, cs.cfg, false, false)) {
      SKIP_TEST((std::string("fixture Setup 失败: ") + f.err).c_str());
      continue;
    }
    const size_t nOut = (size_t)f.cfg.nQ * f.cfg.B * f.oV;
    // 产物侧。
    product.reset();
    DeviceBuf OUTP;
    ASSERT_TRUE(UploadDevice(std::vector<float>(nOut, 0.0f).data(), nOut * 4,
                             &OUTP, &f.err));
    const int rcP = CallFwd(product, official.handle, f, OUTP.ptr, nullptr,
                            false, f.cfg.currIdx);
    SyncDefault();
    if (rcP != kOcSuccess) {
      ::opencuda::test::ReportFailure(
          __FILE__, __LINE__,
          std::string("fwd ") + cs.name + " product rc=" + std::to_string(rcP));
      return;
    }
    EXPECT_EQ(product.fwd_h.local(), (unsigned long long)1) << cs.name;
    EXPECT_EQ(product.fwd_h.forward(), (unsigned long long)0) << cs.name;
    std::vector<float> outP(nOut);
    ASSERT_TRUE(DownloadDevice(OUTP, outP.data(), &f.err));
    // 官方侧（独立缓冲 —— 纪律⑩）。
    DeviceBuf OUTO;
    ASSERT_TRUE(UploadDevice(std::vector<float>(nOut, 0.0f).data(), nOut * 4,
                             &OUTO, &f.err));
    const int rcO = CallFwdOfficial(official, f, OUTO.ptr, nullptr, false,
                                    f.cfg.currIdx);
    SyncDefault();
    if (rcO != kOcSuccess) {
      ::opencuda::test::ReportFailure(
          __FILE__, __LINE__,
          std::string("fwd ") + cs.name + " official rc=" + std::to_string(rcO));
      return;
    }
    std::vector<float> outO(nOut);
    ASSERT_TRUE(DownloadDevice(OUTO, outO.data(), &f.err));
    // CPU 参照（double）。
    std::vector<double> ref;
    RefMhaFwd(f.cfg, f.q, f.k, f.v, f.residual, f.w, f.L, ref);
    ASSERT_EQ(ref.size(), nOut);
    const std::vector<double> P = FromF32(outP), O = FromF32(outO);
    char tag[128];
    if (cs.vsOfficial) {
      std::snprintf(tag, sizeof(tag), "fwd %s product-vs-official", cs.name);
      ExpectWithin(tag, P, O, tol.rtol, tol.atol);
      std::snprintf(tag, sizeof(tag), "fwd %s official-vs-ref", cs.name);
      ExpectWithin(tag, O, ref, tol.rtol, tol.atol);
    }
    std::snprintf(tag, sizeof(tag), "fwd %s product-vs-ref", cs.name);
    ExpectWithin(tag, P, ref, tol.rtol, tol.atol);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 3：反向数据梯度数值（产物 vs 官方 + vs 参照）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnMhaBwdDataNumerics, VsOfficialAndRef) {
  const MhaApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");
  opencuda::kernel_test::Tolerance tol{};
  if (!LoadConvTolerance("fp32", &tol))
    SKIP_TEST("tolerance.json 缺 cudnn_conv fp32 档");

  MhaCfgT ns;  // NS 干净 fp32（P4b 实证：dQ 1.3e-7 / dK 1.8e-4 / dV 7.6e-4）
  MhaFixture f;
  f.attn.api = &official;
  f.qd.api = &official;
  f.kd.api = &official;
  f.vd.api = &official;
  f.od.api = &official;
  if (!f.Setup(&official, ns, true, true)) {
    SKIP_TEST((std::string("fixture Setup 失败: ") + f.err).c_str());
    return;
  }
  const size_t nq = (size_t)f.cfg.nQ * f.cfg.B * f.cfg.qSize;
  const size_t nk = (size_t)f.cfg.nK * f.cfg.B * f.cfg.kSize;
  const size_t nv = (size_t)f.cfg.nK * f.cfg.B * f.cfg.vSize;

  // 参照（double）：先算前向（参照需要 dout —— fixture 已填）。
  MhaBwdRef R;
  RefMhaBwd(f.cfg, f.q, f.k, f.v, f.dout, f.w, f.L, R);

  // 产物路径：fwd（训练，写 magic 到 RESV）→ bwdData（读 RESV）。
  product.reset();
  DeviceBuf OUTP;
  ASSERT_TRUE(UploadDevice(std::vector<float>((size_t)f.cfg.nQ * f.cfg.B * f.oV, 0.0f).data(),
                           (size_t)f.cfg.nQ * f.cfg.B * f.oV * 4, &OUTP, &f.err));
  ASSERT_EQ(CallFwd(product, official.handle, f, OUTP.ptr, f.RESV.ptr, true),
            kOcSuccess);
  SyncDefault();
  // 清 DQ/DK/DV → bwdData。
  ASSERT_TRUE(UploadDevice(std::vector<float>(nq, 0.0f).data(), nq * 4, &f.DQ, &f.err));
  ASSERT_TRUE(UploadDevice(std::vector<float>(nk, 0.0f).data(), nk * 4, &f.DK, &f.err));
  ASSERT_TRUE(UploadDevice(std::vector<float>(nv, 0.0f).data(), nv * 4, &f.DV, &f.err));
  const int rcPD = official.handle ? product.bwd_data(
      official.handle, f.attn.d, f.cfg.lo.data(), f.cfg.hi.data(), (const int*)f.DLQ.ptr,
      (const int*)f.DLK.ptr, f.od.d, f.DOUTB.ptr, f.qd.d, f.DQ.ptr, f.Q.ptr, f.kd.d,
      f.DK.ptr, f.K.ptr, f.vd.d, f.DV.ptr, f.V.ptr, f.wSize, f.W.ptr, f.wsSize,
      f.WS.ptr, f.rsSize, f.RESV.ptr)
                                   : kOcBadParam;
  SyncDefault();
  ASSERT_EQ(rcPD, kOcSuccess);
  EXPECT_EQ(product.bwd_data_h.local(), (unsigned long long)1);
  std::vector<float> dqP(nq), dkP(nk), dvP(nv);
  ASSERT_TRUE(DownloadDevice(f.DQ, dqP.data(), &f.err));
  ASSERT_TRUE(DownloadDevice(f.DK, dkP.data(), &f.err));
  ASSERT_TRUE(DownloadDevice(f.DV, dvP.data(), &f.err));

  // 官方路径：fwd（训练，RESV_OFF）→ bwdData（RESV_OFF）。
  DeviceBuf OUTO;
  ASSERT_TRUE(UploadDevice(std::vector<float>((size_t)f.cfg.nQ * f.cfg.B * f.oV, 0.0f).data(),
                           (size_t)f.cfg.nQ * f.cfg.B * f.oV * 4, &OUTO, &f.err));
  ASSERT_EQ(CallFwdOfficial(official, f, OUTO.ptr, f.RESV_OFF.ptr, true),
            kOcSuccess);
  SyncDefault();
  DeviceBuf DQO, DKO, DVO;
  ASSERT_TRUE(UploadDevice(std::vector<float>(nq, 0.0f).data(), nq * 4, &DQO, &f.err));
  ASSERT_TRUE(UploadDevice(std::vector<float>(nk, 0.0f).data(), nk * 4, &DKO, &f.err));
  ASSERT_TRUE(UploadDevice(std::vector<float>(nv, 0.0f).data(), nv * 4, &DVO, &f.err));
  const int rcOD = official.bwd_data(
      official.handle, f.attn.d, f.cfg.lo.data(), f.cfg.hi.data(), (const int*)f.DLQ.ptr,
      (const int*)f.DLK.ptr, f.od.d, f.DOUTB.ptr, f.qd.d, DQO.ptr, f.Q.ptr, f.kd.d, DKO.ptr,
      f.K.ptr, f.vd.d, DVO.ptr, f.V.ptr, f.wSize, f.W.ptr, f.wsSize, f.WS.ptr,
      f.rsSize, f.RESV_OFF.ptr);
  SyncDefault();
  ASSERT_EQ(rcOD, kOcSuccess);
  std::vector<float> dqO(nq), dkO(nk), dvO(nv);
  ASSERT_TRUE(DownloadDevice(DQO, dqO.data(), &f.err));
  ASSERT_TRUE(DownloadDevice(DKO, dkO.data(), &f.err));
  ASSERT_TRUE(DownloadDevice(DVO, dvO.data(), &f.err));

  // 比对：product vs official（dQ 严档；dK/dV 官方 fp32 噪声 → 带判据）。
  char tag[128];
  std::snprintf(tag, sizeof(tag), "bwdData dQ product-vs-official");
  ExpectWithin(tag, FromF32(dqP), FromF32(dqO), tol.rtol, tol.atol);
  std::snprintf(tag, sizeof(tag), "bwdData dK product-vs-official");
  ExpectFrobWithin(tag, FromF32(dkP), FromF32(dkO), 1e-2);
  std::snprintf(tag, sizeof(tag), "bwdData dV product-vs-official");
  ExpectFrobWithin(tag, FromF32(dvP), FromF32(dvO), 1e-2);
  // product vs 参照（双精度一致 → 严档）。
  std::snprintf(tag, sizeof(tag), "bwdData dQ product-vs-ref");
  ExpectWithin(tag, FromF32(dqP), R.dq, tol.rtol, tol.atol);
  std::snprintf(tag, sizeof(tag), "bwdData dK product-vs-ref");
  ExpectWithin(tag, FromF32(dkP), R.dk, tol.rtol, tol.atol);
  std::snprintf(tag, sizeof(tag), "bwdData dV product-vs-ref");
  ExpectWithin(tag, FromF32(dvP), R.dv, tol.rtol, tol.atol);
  // official vs 参照（官方 fp32 → dK/dV 带判据）。
  std::snprintf(tag, sizeof(tag), "bwdData dK official-vs-ref");
  ExpectFrobWithin(tag, FromF32(dkO), R.dk, 1e-2);
  std::snprintf(tag, sizeof(tag), "bwdData dV official-vs-ref");
  ExpectFrobWithin(tag, FromF32(dvO), R.dv, 1e-2);
}

// ── 参照逻辑 dW → 打包 scatter（全四组 + bias）───────────────────────────────
void ScatterAllRefDw(const MhaBwdRef& R, const MhaCfgT& c, const MhaLayout& L,
                     std::vector<double>& packed) {
  const int vDim = c.vProj > 0 ? c.vProj : c.vSize;
  std::fill(packed.begin(), packed.end(), 0.0);
  ScatterLogical(packed, L, 0, c.nHeads, c.qProj, c.qSize, R.dWQ);
  ScatterLogical(packed, L, 1, c.nHeads, c.kProj, c.kSize, R.dWK);
  ScatterLogical(packed, L, 2, c.nHeads, vDim, c.vSize, R.dWV);
  if (c.oProj > 0) ScatterLogical(packed, L, 3, c.nHeads, c.oProj, vDim, R.dWO);
  if (c.bias) {
    ScatterBias(packed, L, 4, c.nHeads, c.qProj, R.dbQ);
    ScatterBias(packed, L, 5, c.nHeads, c.kProj, R.dbK);
    ScatterBias(packed, L, 6, c.nHeads, vDim, R.dbV);
    if (c.oProj > 0) ScatterBias(packed, L, 7, 1, c.oProj, R.dbO);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 4：反向权重梯度数值（产物 vs 官方 + vs 参照；SET/ADD）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnMhaBwdWeightsNumerics, VsOfficialAndRef) {
  const MhaApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");
  opencuda::kernel_test::Tolerance tol{};
  if (!LoadConvTolerance("fp32", &tol))
    SKIP_TEST("tolerance.json 缺 cudnn_conv fp32 档");

  MhaCfgT ns;
  MhaFixture f;
  f.attn.api = &official;
  f.qd.api = &official;
  f.kd.api = &official;
  f.vd.api = &official;
  f.od.api = &official;
  if (!f.Setup(&official, ns, true, true)) {
    SKIP_TEST((std::string("fixture Setup 失败: ") + f.err).c_str());
    return;
  }
  const size_t nOut = (size_t)f.cfg.nQ * f.cfg.B * f.oV;
  const size_t nW = f.wSize / 4;

  // 参照 + scatter + mask。
  MhaBwdRef R;
  RefMhaBwd(f.cfg, f.q, f.k, f.v, f.dout, f.w, f.L, R);
  std::vector<double> refPacked(nW, 0.0);
  ScatterAllRefDw(R, f.cfg, f.L, refPacked);
  std::vector<char> mask = BuildMask(nW, f.L, f.Ldims);

  // 产物路径：fwd（RESV）→ bwdData（RESV）→ bwdWeights SET（RESV）。
  product.reset();
  DeviceBuf OUTP;
  ASSERT_TRUE(UploadDevice(std::vector<float>(nOut, 0.0f).data(), nOut * 4,
                           &OUTP, &f.err));
  ASSERT_EQ(CallFwd(product, official.handle, f, OUTP.ptr, f.RESV.ptr, true),
            kOcSuccess);
  SyncDefault();
  ASSERT_EQ(product.bwd_data(official.handle, f.attn.d, f.cfg.lo.data(),
                             f.cfg.hi.data(), (const int*)f.DLQ.ptr, (const int*)f.DLK.ptr, f.od.d,
                             f.DOUTB.ptr, f.qd.d, f.DQ.ptr, f.Q.ptr, f.kd.d,
                             f.DK.ptr, f.K.ptr, f.vd.d, f.DV.ptr, f.V.ptr,
                             f.wSize, f.W.ptr, f.wsSize, f.WS.ptr, f.rsSize,
                             f.RESV.ptr),
            kOcSuccess);
  SyncDefault();
  // 清 DWB → SET。
  ASSERT_TRUE(UploadDevice(std::vector<float>(nW, 0.0f).data(), f.wSize,
                           &f.DWB, &f.err));
  const int rcPW = product.bwd_weights(
      official.handle, f.attn.d, kWgradSet, f.qd.d, f.Q.ptr, f.kd.d, f.K.ptr,
      f.vd.d, f.V.ptr, f.od.d, f.DOUTB.ptr, f.wSize, f.W.ptr, f.DWB.ptr,
      f.wsSize, f.WS.ptr, f.rsSize, f.RESV.ptr);
  SyncDefault();
  ASSERT_EQ(rcPW, kOcSuccess);
  EXPECT_EQ(product.bwd_weights_h.local(), (unsigned long long)1);
  std::vector<float> dwP(nW);
  ASSERT_TRUE(DownloadDevice(f.DWB, dwP.data(), &f.err));

  // ADD（清零后）== SET（位级 —— wgrad 探针钉死）。
  ASSERT_TRUE(UploadDevice(std::vector<float>(nW, 0.0f).data(), f.wSize,
                           &f.DWB, &f.err));
  const int rcPA = product.bwd_weights(
      official.handle, f.attn.d, kWgradAdd, f.qd.d, f.Q.ptr, f.kd.d, f.K.ptr,
      f.vd.d, f.V.ptr, f.od.d, f.DOUTB.ptr, f.wSize, f.W.ptr, f.DWB.ptr,
      f.wsSize, f.WS.ptr, f.rsSize, f.RESV.ptr);
  SyncDefault();
  ASSERT_EQ(rcPA, kOcSuccess);
  std::vector<float> dwA(nW);
  ASSERT_TRUE(DownloadDevice(f.DWB, dwA.data(), &f.err));
  {
    long long diff = 0;
    for (size_t i = 0; i < nW; ++i)
      if (memcmp(&dwP[i], &dwA[i], 4) != 0) ++diff;
    EXPECT_EQ(diff, 0LL) << "ADD(zero) 与 SET 非位级一致（diff " << diff << "）";
  }

  // 官方路径：fwd（RESV_OFF）→ bwdData（RESV_OFF）→ bwdWeights SET（RESV_OFF）。
  DeviceBuf OUTO, DWBO;
  ASSERT_TRUE(UploadDevice(std::vector<float>(nOut, 0.0f).data(), nOut * 4,
                           &OUTO, &f.err));
  ASSERT_EQ(CallFwdOfficial(official, f, OUTO.ptr, f.RESV_OFF.ptr, true),
            kOcSuccess);
  SyncDefault();
  ASSERT_TRUE(UploadDevice(std::vector<float>(nW, 0.0f).data(), f.wSize,
                           &DWBO, &f.err));
  ASSERT_EQ(official.bwd_data(official.handle, f.attn.d, f.cfg.lo.data(),
                              f.cfg.hi.data(), (const int*)f.DLQ.ptr, (const int*)f.DLK.ptr, f.od.d,
                              f.DOUTB.ptr, f.qd.d, f.DQ.ptr, f.Q.ptr, f.kd.d,
                              f.DK.ptr, f.K.ptr, f.vd.d, f.DV.ptr, f.V.ptr,
                              f.wSize, f.W.ptr, f.wsSize, f.WS.ptr, f.rsSize,
                              f.RESV_OFF.ptr),
            kOcSuccess);
  SyncDefault();
  ASSERT_EQ(official.bwd_weights(
                official.handle, f.attn.d, kWgradSet, f.qd.d, f.Q.ptr, f.kd.d,
                f.K.ptr, f.vd.d, f.V.ptr, f.od.d, f.DOUTB.ptr, f.wSize, f.W.ptr,
                DWBO.ptr, f.wsSize, f.WS.ptr, f.rsSize, f.RESV_OFF.ptr),
            kOcSuccess);
  SyncDefault();
  std::vector<float> dwO(nW);
  ASSERT_TRUE(DownloadDevice(DWBO, dwO.data(), &f.err));

  // 比对。
  const std::vector<double> P = FromF32(dwP), O = FromF32(dwO);
  char tag[128];
  // product vs official —— **噪声感知带判据**：官方 dWK/dWV 走 fp32 归约（P4b
  // 实测 ~4e-4 噪声 / 2.3e-3 相对），逐元素严档（cudnn_conv fp32 1e-5/1e-4）
  // 对其不适用 → relFrobenius ≤ 1e-2（≈ 实测噪声 ~25× 余量；stf 带判例同款
  // 方法）。**逐元素严档正确性由下方 product-vs-ref 保证**（本方内核 double
  // 累加 vs 参照 double → 严档全过 = 公式逐元素正确）。
  std::snprintf(tag, sizeof(tag), "bwdWeights dW product-vs-official");
  ExpectFrobWithin(tag, P, O, 1e-2);
  // 全四组 vs 参照（双精度一致 → 逐元素严档 masked）。
  std::snprintf(tag, sizeof(tag), "bwdWeights dW product-vs-ref (masked)");
  ExpectWithinMasked(tag, P, refPacked, mask, tol.rtol, tol.atol);
  // 官方 vs 参照（官方 fp32 噪声 → 带判据）。
  std::snprintf(tag, sizeof(tag), "bwdWeights dW official-vs-ref");
  ExpectFrobWithin(tag, O, refPacked, 1e-2);
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 5：路由（准入→本地；退化→转发 + reason Δ + rc 与官方一致）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnMhaRouting, AdmitLocalAndDegenerateForward) {
  const MhaApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  auto runCase = [&](const char* name, const MhaCfgT& cfg, int expectReject,
                     bool training) {
    MhaFixture f;
    f.attn.api = &official;
    f.qd.api = &official;
    f.kd.api = &official;
    f.vd.api = &official;
    f.od.api = &official;
    if (!f.Setup(&official, cfg, training, false)) {
      ::opencuda::test::ReportFailure(
          __FILE__, __LINE__,
          std::string(name) + ": fixture Setup 失败 " + f.err);
      return;
    }
    const size_t nOut = (size_t)f.cfg.nQ * f.cfg.B * f.oV;
    DeviceBuf OUTP, OUTO;
    ASSERT_TRUE(UploadDevice(std::vector<float>(nOut, 0.0f).data(), nOut * 4,
                             &OUTP, &f.err));
    ASSERT_TRUE(UploadDevice(std::vector<float>(nOut, 0.0f).data(), nOut * 4,
                             &OUTO, &f.err));
    product.reset();
    const int rcP = CallFwd(product, official.handle, f, OUTP.ptr,
                            training ? f.RESV.ptr : nullptr, training,
                            f.cfg.currIdx);
    SyncDefault();
    const int rcO =
        CallFwdOfficial(official, f, OUTO.ptr, nullptr, false, f.cfg.currIdx);
    SyncDefault();
    // rc 必须与官方一致（错误码透传 —— §5.3）。
    EXPECT_EQ(rcP, rcO) << name << ": 产物 rc 与官方不一致";
    if (expectReject < 0) {
      // 准入 → 本地。
      EXPECT_EQ(product.fwd_h.local(), (unsigned long long)1) << name;
      EXPECT_EQ(product.fwd_h.forward(), (unsigned long long)0) << name;
    } else {
      // 退化 → 转发 + reason Δ。
      EXPECT_EQ(product.fwd_h.local(), (unsigned long long)0) << name;
      EXPECT_EQ(product.fwd_h.forward(), (unsigned long long)1) << name;
      EXPECT_EQ(product.fwd_h.reject(expectReject), (unsigned long long)1)
          << name << ": reject[reason " << expectReject << "] 未计数";
    }
  };

  // ① 准入（NS）→ 本地。
  runCase("admitted_NS", MhaCfgT{}, -1, false);
  // ② currIdx=0 → 转发 + kRjCurrIdx + rc 与官方一致（官方 2000）。
  //    （beam=2 路由 v1 不实测。SA-0147b 探针更正：先前「SeqDataDescriptor
  //    构建受限」实为 fixture bug —— beam>1 时官方要求 seqLengthArraySize =
  //    B×beam，传 B 会 rc=2000；探针实证 lenSize=B×beam 可建 desc，且官方
  //    getter 如实回显 maxBeamSize=2 → 准入 maxBeamSize!=1 → kRejectBeam
  //    结构安全。但官方 fwd 对 beam=2 的实际读写面未钉死（崩溃风险未评估，
  //    红线 D：官方会段错误的路径不进共享套件）→ v1 不进入；beam 拒绝由准入
  //    代码覆盖，路由机制由 DropoutForward 案例（kRjDropout）实证。）
  {
    MhaCfgT c;
    c.currIdx = 0;
    runCase("currIdx0", c, kRjCurrIdx, false);
  }
}

// dropout 路由（需非 NULL dropout desc —— 单独 fixture 路径）。
TEST(CudnnMhaRouting, DropoutForward) {
  const MhaApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  MhaCfgT cfg;
  MhaFixture f;
  f.attn.api = &official;
  f.qd.api = &official;
  f.kd.api = &official;
  f.vd.api = &official;
  f.od.api = &official;
  if (!f.Setup(&official, cfg, false, false)) {
    SKIP_TEST((std::string("fixture Setup 失败: ") + f.err).c_str());
    return;
  }
  // 挂 dropout desc（attnDesc 重建带 dropout）。
  DropoutDesc drop;
  drop.api = &official;
  ASSERT_TRUE(drop.Set(official.handle, 0.5f));
  // 重建 attnDesc（带 dropout）—— 直接改 f.attn 不行（RAII），新建一个。
  AttnDesc attnDrop;
  attnDrop.api = &official;
  ASSERT_TRUE(attnDrop.Set(kAttnDisableBiases, cfg.nHeads, cfg.sm, kDataFloat,
                           kDataFloat, kMathDefault, drop.d, drop.d, cfg.qSize,
                           cfg.kSize, cfg.vSize, cfg.qProj, cfg.kProj, cfg.vProj,
                           cfg.oProj, std::max(cfg.nQ, 8), std::max(cfg.nK, 8),
                           cfg.B, cfg.beam));
  const size_t nOut = (size_t)cfg.nQ * cfg.B * f.oV;
  DeviceBuf OUTP;
  ASSERT_TRUE(UploadDevice(std::vector<float>(nOut, 0.0f).data(), nOut * 4,
                           &OUTP, &f.err));
  product.reset();
  const int rcP = product.fwd(official.handle, attnDrop.d, -1, f.cfg.lo.data(),
                              f.cfg.hi.data(), (const int*)f.DLQ.ptr,
                              (const int*)f.DLK.ptr, f.qd.d, f.Q.ptr, nullptr,
                              f.kd.d, f.K.ptr, f.vd.d, f.V.ptr, f.od.d,
                              OUTP.ptr, f.wSize, f.W.ptr, f.wsSize, f.WS.ptr, 0,
                              nullptr);
  SyncDefault();
  const int rcO = official.fwd(official.handle, attnDrop.d, -1,
                               f.cfg.lo.data(), f.cfg.hi.data(),
                               (const int*)f.DLQ.ptr, (const int*)f.DLK.ptr,
                               f.qd.d, f.Q.ptr, nullptr, f.kd.d, f.K.ptr,
                               f.vd.d, f.V.ptr, f.od.d, OUTP.ptr, f.wSize,
                               f.W.ptr, f.wsSize, f.WS.ptr, 0, nullptr);
  SyncDefault();
  EXPECT_EQ(rcP, rcO) << "dropout: 产物 rc 与官方不一致";
  EXPECT_EQ(product.fwd_h.local(), (unsigned long long)0) << "dropout 应转发";
  EXPECT_EQ(product.fwd_h.forward(), (unsigned long long)1);
  EXPECT_EQ(product.fwd_h.reject(kRjDropout), (unsigned long long)1)
      << "dropout reject 未计数";
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 6：确定性（≥5 复跑 bitwise —— 纪律⑲；官方 fwd/bwdData 已探针钉死确定）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnMhaDeterminism, FiveRerunsBitwise) {
  const MhaApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  MhaCfgT cfg;  // NS
  MhaFixture f;
  f.attn.api = &official;
  f.qd.api = &official;
  f.kd.api = &official;
  f.vd.api = &official;
  f.od.api = &official;
  if (!f.Setup(&official, cfg, true, true)) {
    SKIP_TEST((std::string("fixture Setup 失败: ") + f.err).c_str());
    return;
  }
  const size_t nOut = (size_t)cfg.nQ * cfg.B * f.oV;
  const size_t nq = (size_t)cfg.nQ * cfg.B * cfg.qSize;

  // fwd ×5 bitwise。
  std::vector<std::vector<float>> runs;
  for (int r = 0; r < 5; ++r) {
    DeviceBuf OUT;
    ASSERT_TRUE(UploadDevice(std::vector<float>(nOut, 0.0f).data(), nOut * 4,
                             &OUT, &f.err));
    ASSERT_EQ(CallFwd(product, official.handle, f, OUT.ptr, f.RESV.ptr, true),
              kOcSuccess);
    SyncDefault();
    std::vector<float> o(nOut);
    ASSERT_TRUE(DownloadDevice(OUT, o.data(), &f.err));
    runs.push_back(std::move(o));
  }
  for (int r = 1; r < 5; ++r) {
    long long diff = 0;
    for (size_t i = 0; i < nOut; ++i)
      if (memcmp(&runs[0][i], &runs[r][i], 4) != 0) ++diff;
    EXPECT_EQ(diff, 0LL) << "fwd 第 " << r << " 复跑与第 0 次 bitwise 不一致";
  }

  // bwdData ×5（每次重跑 fwd 恢复 reserve —— det 探针同款）bitwise。
  // ⚠️ 恢复 reserve 的 fwd 需有效 out 缓冲（out=nullptr → 产品准入拒 null_pointer）。
  DeviceBuf OUTR;
  ASSERT_TRUE(UploadDevice(std::vector<float>(nOut, 0.0f).data(), nOut * 4,
                           &OUTR, &f.err));
  std::vector<std::vector<float>> gruns;
  for (int r = 0; r < 5; ++r) {
    ASSERT_EQ(CallFwd(product, official.handle, f, OUTR.ptr, f.RESV.ptr, true),
              kOcSuccess);
    SyncDefault();
    ASSERT_TRUE(UploadDevice(std::vector<float>(nq, 0.0f).data(), nq * 4,
                             &f.DQ, &f.err));
    ASSERT_EQ(product.bwd_data(official.handle, f.attn.d, f.cfg.lo.data(),
                               f.cfg.hi.data(), (const int*)f.DLQ.ptr, (const int*)f.DLK.ptr, f.od.d,
                               f.DOUTB.ptr, f.qd.d, f.DQ.ptr, f.Q.ptr, f.kd.d,
                               f.DK.ptr, f.K.ptr, f.vd.d, f.DV.ptr, f.V.ptr,
                               f.wSize, f.W.ptr, f.wsSize, f.WS.ptr, f.rsSize,
                               f.RESV.ptr),
              kOcSuccess);
    SyncDefault();
    std::vector<float> o(nq);
    ASSERT_TRUE(DownloadDevice(f.DQ, o.data(), &f.err));
    gruns.push_back(std::move(o));
  }
  for (int r = 1; r < 5; ++r) {
    long long diff = 0;
    for (size_t i = 0; i < nq; ++i)
      if (memcmp(&gruns[0][i], &gruns[r][i], 4) != 0) ++diff;
    EXPECT_EQ(diff, 0LL) << "bwdData 第 " << r << " 复跑与第 0 次 bitwise 不一致";
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 7：写入域（短序列 → 无效槽位官方写 0；产物 == 官方）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnMhaWriteDomain, ShortSeqInvalidSlotsZero) {
  const MhaApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  MhaCfgT cfg;  // NS，B=2，batch1 短序列 lenQO={4,2}
  cfg.B = 2;
  cfg.lenQO = {4, 2};
  cfg.lenKV = {4, 4};
  MhaFixture f;
  f.attn.api = &official;
  f.qd.api = &official;
  f.kd.api = &official;
  f.vd.api = &official;
  f.od.api = &official;
  if (!f.Setup(&official, cfg, false, false)) {
    SKIP_TEST((std::string("fixture Setup 失败: ") + f.err).c_str());
    return;
  }
  const size_t nOut = (size_t)cfg.nQ * cfg.B * f.oV;
  DeviceBuf OUTP, OUTO;
  ASSERT_TRUE(UploadDevice(std::vector<float>(nOut, -777.0f).data(), nOut * 4,
                           &OUTP, &f.err));
  ASSERT_TRUE(UploadDevice(std::vector<float>(nOut, -777.0f).data(), nOut * 4,
                           &OUTO, &f.err));
  ASSERT_EQ(CallFwd(product, official.handle, f, OUTP.ptr, nullptr, false),
            kOcSuccess);
  SyncDefault();
  ASSERT_EQ(CallFwdOfficial(official, f, OUTO.ptr, nullptr, false), kOcSuccess);
  SyncDefault();
  std::vector<float> oP(nOut), oO(nOut);
  ASSERT_TRUE(DownloadDevice(OUTP, oP.data(), &f.err));
  ASSERT_TRUE(DownloadDevice(OUTO, oO.data(), &f.err));
  // 产物 == 官方（逐元素严档）。
  opencuda::kernel_test::Tolerance tol{};
  ASSERT_TRUE(LoadConvTolerance("fp32", &tol));
  ExpectWithin("fwd short-seq product-vs-official", FromF32(oP), FromF32(oO),
               tol.rtol, tol.atol);
  // 无效槽位（b=1, t≥2）官方写 0（sentinel 探针钉死）—— 产物亦 0。
  for (int t = cfg.lenQO[1]; t < cfg.nQ; ++t)
    for (int p = 0; p < f.oV; ++p) {
      const size_t idx = IdxTBV(t, 1, p, cfg.B, f.oV);
      EXPECT_EQ(oP[idx], 0.0f) << "产物无效槽位 (" << t << "," << p
                               << ") 非 0";
      EXPECT_EQ(oO[idx], 0.0f) << "官方无效槽位 (" << t << "," << p << ") 非 0";
    }
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 8：reserve 配对（本方 fwd→本方 bwd 本地；官方 fwd→本方 bwd 转发；
//          推理 fwd→bwd 转发 + rc 与官方 2000 一致）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnMhaReservePairing, MagicGatesLocalBackward) {
  const MhaApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  MhaCfgT cfg;  // NS
  MhaFixture f;
  f.attn.api = &official;
  f.qd.api = &official;
  f.kd.api = &official;
  f.vd.api = &official;
  f.od.api = &official;
  if (!f.Setup(&official, cfg, true, true)) {
    SKIP_TEST((std::string("fixture Setup 失败: ") + f.err).c_str());
    return;
  }
  const size_t nOut = (size_t)cfg.nQ * cfg.B * f.oV;
  const size_t nq = (size_t)cfg.nQ * cfg.B * cfg.qSize;
  DeviceBuf OUT;
  ASSERT_TRUE(UploadDevice(std::vector<float>(nOut, 0.0f).data(), nOut * 4,
                           &OUT, &f.err));

  auto bwdProd = [&](void* res) -> int {
    if (!UploadDevice(std::vector<float>(nq, 0.0f).data(), nq * 4, &f.DQ,
                      &f.err)) {
      ::opencuda::test::ReportFailure(__FILE__, __LINE__, "reset DQ failed");
      return kOcBadParam;
    }
    return product.bwd_data(official.handle, f.attn.d, f.cfg.lo.data(),
                            f.cfg.hi.data(), (const int*)f.DLQ.ptr,
                            (const int*)f.DLK.ptr, f.od.d, f.DOUTB.ptr, f.qd.d,
                            f.DQ.ptr, f.Q.ptr, f.kd.d, f.DK.ptr, f.K.ptr,
                            f.vd.d, f.DV.ptr, f.V.ptr, f.wSize, f.W.ptr,
                            f.wsSize, f.WS.ptr, f.rsSize, res);
  };

  // ① 本方 fwd（训练，RESV 写 magic）→ 本方 bwdData（RESV）→ 本地。
  product.reset();
  ASSERT_EQ(CallFwd(product, official.handle, f, OUT.ptr, f.RESV.ptr, true),
            kOcSuccess);
  SyncDefault();
  ASSERT_EQ(bwdProd(f.RESV.ptr), kOcSuccess);
  SyncDefault();
  EXPECT_EQ(product.bwd_data_h.local(), (unsigned long long)1)
      << "本方 fwd→本方 bwd 应本地";
  EXPECT_EQ(product.bwd_data_h.forward(), (unsigned long long)0);

  // ② 官方 fwd（RESV_OFF 写官方 reserve）→ 本方 bwdData（RESV_OFF）
  //    → **本地重算**（本地 bwd 不消费 reserve 内容 —— 从 q/k/v/weights 重算 P，
  //    自包含；SA-0147 设计：reserve 是官方引擎的内部状态通道，本地路径重算
  //    绕开它）+ 输出与官方 bwdData 一致（皆正确梯度）。
  product.reset();
  ASSERT_EQ(CallFwdOfficial(official, f, OUT.ptr, f.RESV_OFF.ptr, true),
            kOcSuccess);
  SyncDefault();
  const int rcPair = bwdProd(f.RESV_OFF.ptr);
  SyncDefault();
  // 官方对照：官方 bwdData 读 RESV_OFF → rc。
  DeviceBuf DQO;
  ASSERT_TRUE(UploadDevice(std::vector<float>(nq, 0.0f).data(), nq * 4, &DQO,
                           &f.err));
  const int rcOff = official.bwd_data(
      official.handle, f.attn.d, f.cfg.lo.data(), f.cfg.hi.data(),
      (const int*)f.DLQ.ptr, (const int*)f.DLK.ptr, f.od.d, f.DOUTB.ptr, f.qd.d,
      DQO.ptr, f.Q.ptr, f.kd.d, f.DK.ptr, f.K.ptr, f.vd.d, f.DV.ptr, f.V.ptr,
      f.wSize, f.W.ptr, f.wsSize, f.WS.ptr, f.rsSize, f.RESV_OFF.ptr);
  SyncDefault();
  EXPECT_EQ(rcPair, rcOff) << "官方 reserve→本方 bwd rc 应与官方一致";
  EXPECT_EQ(product.bwd_data_h.local(), (unsigned long long)1)
      << "本地 bwd 重算自包含，官方 reserve 亦应本地";
  EXPECT_EQ(product.bwd_data_h.forward(), (unsigned long long)0);
  // 输出正确性：本方 dQ（重算）vs 官方 dQ（皆正确梯度）。
  {
    std::vector<float> dqP(nq), dqO(nq);
    ASSERT_TRUE(DownloadDevice(f.DQ, dqP.data(), &f.err));
    ASSERT_TRUE(DownloadDevice(DQO, dqO.data(), &f.err));
    ExpectWithin("reserve-pair dQ product-vs-official", FromF32(dqP),
                 FromF32(dqO), 1e-4, 1e-3);
  }

  // ③ 本方 fwd（推理，reserve NULL）→ 本方 bwdData（reserve NULL）→ 转发
  //    + rc 与官方一致（官方 bwdData 推理 reserve → 2000）。
  product.reset();
  ASSERT_EQ(CallFwd(product, official.handle, f, OUT.ptr, nullptr, false),
            kOcSuccess);
  SyncDefault();
  const int rcInf = product.bwd_data(official.handle, f.attn.d, f.cfg.lo.data(),
                                     f.cfg.hi.data(), (const int*)f.DLQ.ptr, (const int*)f.DLK.ptr,
                                     f.od.d, f.DOUTB.ptr, f.qd.d, f.DQ.ptr,
                                     f.Q.ptr, f.kd.d, f.DK.ptr, f.K.ptr, f.vd.d,
                                     f.DV.ptr, f.V.ptr, f.wSize, f.W.ptr,
                                     f.wsSize, f.WS.ptr, 0, nullptr);
  SyncDefault();
  const int rcOffInf = official.bwd_data(
      official.handle, f.attn.d, f.cfg.lo.data(), f.cfg.hi.data(), (const int*)f.DLQ.ptr,
      (const int*)f.DLK.ptr, f.od.d, f.DOUTB.ptr, f.qd.d, DQO.ptr, f.Q.ptr, f.kd.d, f.DK.ptr,
      f.K.ptr, f.vd.d, f.DV.ptr, f.V.ptr, f.wSize, f.W.ptr, f.wsSize, f.WS.ptr,
      0, nullptr);
  SyncDefault();
  EXPECT_EQ(rcInf, rcOffInf) << "推理 reserve→本方 bwd 转发后 rc 应与官方一致";
  EXPECT_EQ(rcOffInf, kOcBadParam) << "官方 bwdData 推理 reserve 应 2000";
  EXPECT_EQ(product.bwd_data_h.forward(), (unsigned long long)1);
}

}  // namespace


