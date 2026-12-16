// OpenCuda · 单元测试 · cuDNN 批 C2b 散件族（SA-0144 · T-cudnn-v1-c2b-misc）
//
// 被测符号（7 个，src/libcudart/cudnn/cudnn_c2b_{lrn,divnorm,pooling_bwd,
// dropout}.cc 的强定义）：
//   cudnnLRNCrossChannelForward · cudnnLRNCrossChannelBackward ·
//   cudnnDivisiveNormalizationForward · cudnnDivisiveNormalizationBackward ·
//   cudnnDropoutForward · cudnnDropoutBackward · cudnnPoolingBackward
//
// ── 三层验证（与 test_cudnn_c2a_bntraining.cc 同构）──────────────────────────
//   1. **产物绑定**（CudnnC2bBinding）：7 符号 + 钩子在产物 .dynsym 里必须
//      STB_GLOBAL 强定义（不是弱桩）—— W→T 的直接验证。**文件级 ELF 解析**，
//      不需 dlopen / GPU / 改名副本 → 场景 A/B 都跑。
//   2. **数值差分**（逐符号族）：产物 vs 官方（models.cudnn_conv fp32 档）+
//      产物 vs 主机 double 参照（独立交叉 —— 双独立互证，各自独立正确）。
//      需 GPU + 改名副本。
//   3. **路由**（准入→本地钩子 Δ；退化→转发 + reason Δ + rc 与官方一致）。
//      需改名副本。
//   4. **EP×2 = W 弱桩**（CudnnC2bBinding 的 WEAK 断言 + CudnnC2bEpWiring
//      的 wiring 字节级一致 + 钩子恒 0）—— PM 裁决 2026-12-16：EP 维持 W
//      （SA-0136 BdmmStayWeak 先例 + d_d「EP = 注记 + 不计进展」+「壳不爬」
//      + T 轨迹诚实性；五条依据全文 docs/reports/surface/SA-0144.md §6）。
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
// ── 语义 grounding（SA-0144 探针钉死；全表 docs/reports/surface/SA-0144.md）──
//
//   * LRN fwd：y = x·(k + (α_d/lrnN)·Σ_{dim1 窗} x²)^(−β_d)（窗 [c−lb, c+la]
//     裁剪；α_d **除以 lrnN** —— lrn_formula F2 判据）；
//   * LRN bwd：T 用**反向窗** [j−la, j+lb]（偶数 N 判据 lrn_bwd_n4）；
//     y 不被消费（y_garbage 判据）；
//   * DivNorm fwd：空间窗（每维 lrnN extent）+ α_d/lrnN^nd + 分子=x；
//     **means=NULL 准入**；
//   * PoolingBackward：MAX→首个 argmax（y 不消费；NaN：NOT_PROP 跳过 /
//     PROP 首个 NaN 获胜）；AVG_INC→dy/Π窗；AVG_EXC→dy/在界数；nd=2 准入；
//   * Dropout bwd：dx = dy·mask·(1/(1−p))；mask = reserveSpace 位掩码
//     （1 bit/元素，LSB first，bit=1=keep —— H1 判据 + 注入双向复核）；
//   * Dropout fwd / DivNorm bwd = **EP → W 弱桩**（PM 裁决 2026-12-16：
//     维持 W，强定义恒转发 = 壳不计 T；证据链保留于 SA-0144.md §1.3/§1.5；
//     wiring 测试 = CudnnC2bEpWiring：W 桩转发与官方字节级一致 + c2b 钩子
//     恒 0）。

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

constexpr int kDataFloat = 0;
constexpr int kDataDouble = 1;
constexpr int kDataHalf = 2;
constexpr int kDataBf16 = 9;

// cudnnPoolingMode_t / cudnnNanPropagation_t（本文件用到的）。
constexpr int kPoolMax = 0;
constexpr int kPoolAvgInc = 1;
constexpr int kPoolAvgExc = 2;
constexpr int kPoolMaxDet = 3;
constexpr int kNanNotPropagate = 0;
constexpr int kNanPropagate = 1;

constexpr char kCudnnSoname[] = "libcudnn.so.9";

const char* kNotReadySkipReason =
    "产物或官方改名副本未就绪（补救：① 先跑 tools/forward/prepare_real_libs.py "
    "准备改名副本；② 或 export OPENCUDA_REAL_LIB_DIR=<含改名副本的目录>）";

// ════════════════════════════════════════════════════════════════════════════
// 函数指针类型（参数/返回按官方声明转录；枚举用 int 承载 —— ABI 逐位一致）
// ════════════════════════════════════════════════════════════════════════════
using LrnFwdFn = int (*)(void*, void*, int, const void*, const void*,
                         const void*, const void*, const void*, void*);
using LrnBwdFn = int (*)(void*, void*, int, const void*, const void*,
                         const void*, const void*, const void*, const void*,
                         const void*, const void*, const void*, void*);
using DivnFwdFn = int (*)(void*, void*, int, const void*, const void*,
                          const void*, const void*, void*, void*, const void*,
                          const void*, void*);
using DivnBwdFn = int (*)(void*, void*, int, const void*, const void*,
                          const void*, const void*, const void*, void*,
                          void*, const void*, const void*, void*, void*);
using DropFwdFn = int (*)(void*, const void*, const void*, const void*,
                          const void*, void*, void*, size_t);
using DropBwdFn = int (*)(void*, const void*, const void*, const void*,
                          const void*, void*, void*, size_t);
using PoolBwdFn = int (*)(void*, const void*, const void*, const void*,
                          const void*, const void*, const void*, const void*,
                          const void*, const void*, const void*, void*);
using CreateHandleFn = int (*)(void**);
using DestroyHandleFn = int (*)(void*);
using CreateTensorFn = int (*)(void**);
using DestroyTensorFn = int (*)(void*);
using SetTensor4dFn = int (*)(void*, int, int, int, int, int, int);
using CreateLrnFn = int (*)(void**);
using DestroyLrnFn = int (*)(void*);
using SetLrnFn = int (*)(void*, unsigned, double, double, double);
using GetLrnFn = int (*)(void*, unsigned*, double*, double*, double*);
using CreatePoolFn = int (*)(void**);
using DestroyPoolFn = int (*)(void*);
using SetPoolNdFn = int (*)(void*, int, int, int, const int*, const int*,
                            const int*);
using CreateDropFn = int (*)(void**);
using DestroyDropFn = int (*)(void*);
using SetDropFn = int (*)(void*, void*, float, void*, size_t,
                          unsigned long long);
using DropStatesSizeFn = int (*)(void*, size_t*);
using DropReserveSizeFn = int (*)(const void*, size_t*);

// 钩子。
using CountFn = unsigned long long (*)(void);
using RejectCountFn = unsigned long long (*)(int);
using ResetFn = void (*)(void);
using SummaryFn = const char* (*)(int);

// 准入拒绝原因（与 cudnn_c2b_admit_stats.h 的枚举逐字对应 —— 只读转录）。
constexpr int kRjNullHandle = 0;
constexpr int kRjNullPointer = 1;
constexpr int kRjDescGetter = 2;
constexpr int kRjMode = 3;
constexpr int kRjMeans = 4;
constexpr int kRjDataType = 5;
constexpr int kRjRank = 6;
constexpr int kRjNonContiguous = 7;
constexpr int kRjShape = 8;
constexpr int kRjAlphaBeta = 9;
constexpr int kRjInPlace = 10;
constexpr int kRjEpExit = 11;
constexpr int kRjLaunchNoContext = 12;
constexpr int kRjLaunchFail = 13;

// 符号 id（与实现侧枚举一致）。
constexpr int kSymLrnFwd = 0;
constexpr int kSymLrnBwd = 1;
constexpr int kSymDivnFwd = 2;
constexpr int kSymDivnBwd = 3;
constexpr int kSymDropFwd = 4;
constexpr int kSymDropBwd = 5;
constexpr int kSymPoolBwd = 6;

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
  LrnFwdFn lrn_fwd = nullptr;
  LrnBwdFn lrn_bwd = nullptr;
  DivnFwdFn divn_fwd = nullptr;
  DivnBwdFn divn_bwd = nullptr;
  DropFwdFn drop_fwd = nullptr;
  DropBwdFn drop_bwd = nullptr;
  PoolBwdFn pool_bwd = nullptr;
  SymHooks lrn_fwd_h, lrn_bwd_h, divn_fwd_h, divn_bwd_h, drop_fwd_h,
      drop_bwd_h, pool_bwd_h;
  ResetFn reset = nullptr;
  SummaryFn summary = nullptr;
  std::string path;

  bool Ready() const {
    return !path.empty() && lrn_fwd && lrn_bwd && divn_fwd && divn_bwd &&
           drop_fwd && drop_bwd && pool_bwd && reset && summary &&
           lrn_fwd_h.Ready() && lrn_bwd_h.Ready() && divn_fwd_h.Ready() &&
           divn_bwd_h.Ready() && drop_fwd_h.Ready() && drop_bwd_h.Ready() &&
           pool_bwd_h.Ready();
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
  api.lrn_fwd = reinterpret_cast<LrnFwdFn>(
      dlsym(handle, "cudnnLRNCrossChannelForward"));
  api.lrn_bwd = reinterpret_cast<LrnBwdFn>(
      dlsym(handle, "cudnnLRNCrossChannelBackward"));
  api.divn_fwd = reinterpret_cast<DivnFwdFn>(
      dlsym(handle, "cudnnDivisiveNormalizationForward"));
  api.divn_bwd = reinterpret_cast<DivnBwdFn>(
      dlsym(handle, "cudnnDivisiveNormalizationBackward"));
  api.drop_fwd = reinterpret_cast<DropFwdFn>(
      dlsym(handle, "cudnnDropoutForward"));
  api.drop_bwd = reinterpret_cast<DropBwdFn>(
      dlsym(handle, "cudnnDropoutBackward"));
  api.pool_bwd = reinterpret_cast<PoolBwdFn>(
      dlsym(handle, "cudnnPoolingBackward"));
  api.reset = reinterpret_cast<ResetFn>(
      dlsym(handle, "opencuda_cudnn_c2b_admit_reset_stats"));
  api.summary = reinterpret_cast<SummaryFn>(
      dlsym(handle, "opencuda_cudnn_c2b_admit_reject_summary"));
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
  hooks(&api.lrn_fwd_h, "opencuda_cudnn_c2b_lrn_fwd");
  hooks(&api.lrn_bwd_h, "opencuda_cudnn_c2b_lrn_bwd");
  hooks(&api.divn_fwd_h, "opencuda_cudnn_c2b_divn_fwd");
  hooks(&api.divn_bwd_h, "opencuda_cudnn_c2b_divn_bwd");
  hooks(&api.drop_fwd_h, "opencuda_cudnn_c2b_drop_fwd");
  hooks(&api.drop_bwd_h, "opencuda_cudnn_c2b_drop_bwd");
  hooks(&api.pool_bwd_h, "opencuda_cudnn_c2b_pool_bwd");
  return api;
}

struct OfficialApi {
  LrnFwdFn lrn_fwd = nullptr;
  LrnBwdFn lrn_bwd = nullptr;
  DivnFwdFn divn_fwd = nullptr;
  DivnBwdFn divn_bwd = nullptr;
  DropFwdFn drop_fwd = nullptr;
  DropBwdFn drop_bwd = nullptr;
  PoolBwdFn pool_bwd = nullptr;
  CreateHandleFn create = nullptr;
  DestroyHandleFn destroy = nullptr;
  CreateTensorFn create_tensor = nullptr;
  DestroyTensorFn destroy_tensor = nullptr;
  SetTensor4dFn set_tensor4d = nullptr;
  CreateLrnFn create_lrn = nullptr;
  DestroyLrnFn destroy_lrn = nullptr;
  SetLrnFn set_lrn = nullptr;
  GetLrnFn get_lrn = nullptr;
  CreatePoolFn create_pool = nullptr;
  DestroyPoolFn destroy_pool = nullptr;
  SetPoolNdFn set_pool_nd = nullptr;
  CreateDropFn create_drop = nullptr;
  DestroyDropFn destroy_drop = nullptr;
  SetDropFn set_drop = nullptr;
  DropStatesSizeFn drop_states_size = nullptr;
  DropReserveSizeFn drop_reserve_size = nullptr;
  void* handle = nullptr;

  bool Ready() const {
    return lrn_fwd && lrn_bwd && divn_fwd && divn_bwd && drop_fwd && drop_bwd &&
           pool_bwd && create && destroy && create_tensor && destroy_tensor &&
           set_tensor4d && create_lrn && destroy_lrn && set_lrn && get_lrn &&
           create_pool && destroy_pool && set_pool_nd && create_drop &&
           destroy_drop && set_drop && drop_states_size && drop_reserve_size;
  }
};

OfficialApi LoadOfficial() {
  OfficialApi api;
  api.lrn_fwd = OfficialSym<LrnFwdFn>("cudnnLRNCrossChannelForward");
  api.lrn_bwd = OfficialSym<LrnBwdFn>("cudnnLRNCrossChannelBackward");
  api.divn_fwd =
      OfficialSym<DivnFwdFn>("cudnnDivisiveNormalizationForward");
  api.divn_bwd =
      OfficialSym<DivnBwdFn>("cudnnDivisiveNormalizationBackward");
  api.drop_fwd = OfficialSym<DropFwdFn>("cudnnDropoutForward");
  api.drop_bwd = OfficialSym<DropBwdFn>("cudnnDropoutBackward");
  api.pool_bwd = OfficialSym<PoolBwdFn>("cudnnPoolingBackward");
  api.create = OfficialSym<CreateHandleFn>("cudnnCreate");
  api.destroy = OfficialSym<DestroyHandleFn>("cudnnDestroy");
  api.create_tensor =
      OfficialSym<CreateTensorFn>("cudnnCreateTensorDescriptor");
  api.destroy_tensor =
      OfficialSym<DestroyTensorFn>("cudnnDestroyTensorDescriptor");
  api.set_tensor4d =
      OfficialSym<SetTensor4dFn>("cudnnSetTensor4dDescriptor");
  api.create_lrn = OfficialSym<CreateLrnFn>("cudnnCreateLRNDescriptor");
  api.destroy_lrn = OfficialSym<DestroyLrnFn>("cudnnDestroyLRNDescriptor");
  api.set_lrn = OfficialSym<SetLrnFn>("cudnnSetLRNDescriptor");
  api.get_lrn = OfficialSym<GetLrnFn>("cudnnGetLRNDescriptor");
  api.create_pool =
      OfficialSym<CreatePoolFn>("cudnnCreatePoolingDescriptor");
  api.destroy_pool =
      OfficialSym<DestroyPoolFn>("cudnnDestroyPoolingDescriptor");
  api.set_pool_nd =
      OfficialSym<SetPoolNdFn>("cudnnSetPoolingNdDescriptor");
  api.create_drop =
      OfficialSym<CreateDropFn>("cudnnCreateDropoutDescriptor");
  api.destroy_drop =
      OfficialSym<DestroyDropFn>("cudnnDestroyDropoutDescriptor");
  api.set_drop = OfficialSym<SetDropFn>("cudnnSetDropoutDescriptor");
  api.drop_states_size =
      OfficialSym<DropStatesSizeFn>("cudnnDropoutGetStatesSize");
  api.drop_reserve_size =
      OfficialSym<DropReserveSizeFn>("cudnnDropoutGetReserveSpaceSize");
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

struct LrnDesc {
  void* d = nullptr;
  const OfficialApi* api = nullptr;
  bool Set(unsigned n, double alpha, double beta, double k) {
    if (api == nullptr || api->create_lrn(&d) != 0) return false;
    if (api->set_lrn(d, n, alpha, beta, k) != 0) return false;
    return true;
  }
  ~LrnDesc() {
    if (d && api) api->destroy_lrn(d);
  }
};

struct PoolDesc {
  void* d = nullptr;
  const OfficialApi* api = nullptr;
  bool Set(int mode, int nan_opt, const std::vector<int>& window,
           const std::vector<int>& padding, const std::vector<int>& stride) {
    if (api == nullptr || api->create_pool(&d) != 0) return false;
    const int nd = static_cast<int>(window.size());
    if (api->set_pool_nd(d, mode, nan_opt, nd, window.data(), padding.data(),
                         stride.data()) != 0)
      return false;
    return true;
  }
  ~PoolDesc() {
    if (d && api) api->destroy_pool(d);
  }
};

// ════════════════════════════════════════════════════════════════════════════
// GPU 夹具 + 比较 + 确定性输入（与 test_cudnn_c2a_bntraining.cc 同款）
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

std::vector<double> PatternValues(size_t n, double scale) {
  static const double kPat[] = {0.0,   1.0,  -1.0, 0.5,  -0.25,
                                2.0,   -3.0, 4.5,  0.125, -0.75,
                                8.0,   0.0625, 3.25, -2.5, 0.375};
  std::vector<double> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = kPat[i % 15] * scale;
  return v;
}

std::vector<float> ToF32(const std::vector<double>& v) {
  std::vector<float> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = static_cast<float>(v[i]);
  return out;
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

// LRN 前向参照：y = x·(k + (α/N)·Σ_{W(c)} x²)^(−β)（W = dim1 窗，裁剪）。
std::vector<double> RefLrnFwd(const std::vector<double>& x, int n_count,
                              int c_count, long long hw, int lrn_n,
                              double alpha, double beta, double k) {
  const int lb = (lrn_n - 1) / 2;
  const int la = lrn_n - lb - 1;
  const double a = alpha / lrn_n;
  std::vector<double> y((size_t)n_count * c_count * hw, 0.0);
  for (int n = 0; n < n_count; ++n)
    for (int c = 0; c < c_count; ++c)
      for (long long s = 0; s < hw; ++s) {
        double S = 0.0;
        for (int j = std::max(0, c - lb); j <= std::min(c_count - 1, c + la);
             ++j) {
          const double v = x[((size_t)n * c_count + j) * hw + s];
          S += v * v;
        }
        y[((size_t)n * c_count + c) * hw + s] =
            x[((size_t)n * c_count + c) * hw + s] * std::pow(k + a * S, -beta);
      }
  return y;
}

// LRN 反向参照：T 用反向窗 Wrev(j) = [j−la, j+lb]。
std::vector<double> RefLrnBwd(const std::vector<double>& x,
                              const std::vector<double>& dy, int n_count,
                              int c_count, long long hw, int lrn_n,
                              double alpha, double beta, double k) {
  const int lb = (lrn_n - 1) / 2;
  const int la = lrn_n - lb - 1;
  const double a = alpha / lrn_n;
  const size_t total = (size_t)n_count * c_count * hw;
  std::vector<double> base(total), D(total);
  for (int n = 0; n < n_count; ++n)
    for (int c = 0; c < c_count; ++c)
      for (long long s = 0; s < hw; ++s) {
        double S = 0.0;
        for (int j = std::max(0, c - lb); j <= std::min(c_count - 1, c + la);
             ++j) {
          const double v = x[((size_t)n * c_count + j) * hw + s];
          S += v * v;
        }
        base[((size_t)n * c_count + c) * hw + s] = k + a * S;
        D[((size_t)n * c_count + c) * hw + s] =
            std::pow(k + a * S, -beta);
      }
  std::vector<double> dx(total, 0.0);
  for (int n = 0; n < n_count; ++n)
    for (int c = 0; c < c_count; ++c)
      for (long long s = 0; s < hw; ++s) {
        const size_t idx = ((size_t)n * c_count + c) * hw + s;
        double T = 0.0;
        for (int i = std::max(0, c - la); i <= std::min(c_count - 1, c + lb);
             ++i) {
          const size_t j = ((size_t)n * c_count + i) * hw + s;
          T += dy[j] * x[j] * std::pow(base[j], -beta - 1.0);
        }
        dx[idx] = D[idx] * dy[idx] - 2.0 * a * beta * x[idx] * T;
      }
  return dx;
}

// DivNorm 前向参照（means=NULL）：y = x·(k + (α/N^nd)·Σ_{空间窗} x²)^(−β)。
std::vector<double> RefDivnFwd(const std::vector<double>& x, int n_count,
                               int c_count, int h, int w, int lrn_n,
                               double alpha, double beta, double k) {
  const long long hw = (long long)h * w;
  const int nd = 2;
  const double a = alpha / std::pow((double)lrn_n, nd);
  const int lb = (lrn_n - 1) / 2;
  const int la = lrn_n - lb - 1;
  std::vector<double> y((size_t)n_count * c_count * hw, 0.0);
  for (int n = 0; n < n_count; ++n)
    for (int c = 0; c < c_count; ++c)
      for (int hh = 0; hh < h; ++hh)
        for (int ww = 0; ww < w; ++ww) {
          double S = 0.0;
          for (int i = std::max(0, hh - lb); i <= std::min(h - 1, hh + la);
               ++i)
            for (int j = std::max(0, ww - lb); j <= std::min(w - 1, ww + la);
                 ++j) {
              const double v = x[((size_t)n * c_count + c) * hw + i * w + j];
              S += v * v;
            }
          y[((size_t)n * c_count + c) * hw + hh * w + ww] =
              x[((size_t)n * c_count + c) * hw + hh * w + ww] *
              std::pow(k + a * S, -beta);
        }
  return y;
}

// PoolingBackward 参照（nd=2；语义见 c2b_pooling_bwd_kernel.cu 头）。
std::vector<double> RefPoolBwd(int mode, const std::vector<int>& xd,
                               const std::vector<int>& yd,
                               const std::vector<int>& window,
                               const std::vector<int>& padding,
                               const std::vector<int>& stride,
                               const std::vector<double>& dy,
                               const std::vector<double>& x) {
  const int n_count = xd[0], c_count = xd[1];
  const int xh = xd[2], xw = xd[3], yh = yd[2], yw = yd[3];
  std::vector<double> dx((size_t)n_count * c_count * xh * xw, 0.0);
  for (int n = 0; n < n_count; ++n)
    for (int c = 0; c < c_count; ++c)
      for (int oy = 0; oy < yh; ++oy)
        for (int ox = 0; ox < yw; ++ox) {
          const size_t oidx =
              (((size_t)n * c_count + c) * yh + oy) * yw + ox;
          const double dvo = dy[oidx];
          const long long xbase =
              ((long long)n * c_count + c) * (long long)(xh * xw);
          if (mode == 0 || mode == 3) {
            double best = 0.0;
            long long best_x = -1;
            bool have = false;
            for (int wy = 0; wy < window[0]; ++wy) {
              const int iy = oy * stride[0] + wy - padding[0];
              if (iy < 0 || iy >= xh) continue;
              for (int wx = 0; wx < window[1]; ++wx) {
                const int ix = ox * stride[1] + wx - padding[1];
                if (ix < 0 || ix >= xw) continue;
                const long long xoff = xbase + (long long)iy * xw + ix;
                const double v = x[(size_t)xoff];
                if (!have || v > best) {
                  have = true;
                  best = v;
                  best_x = xoff;
                }
              }
            }
            if (have) dx[(size_t)best_x] += dvo;
          } else {
            long long cnt = (long long)window[0] * window[1];
            if (mode == 2) {
              cnt = 0;
              for (int wy = 0; wy < window[0]; ++wy) {
                const int iy = oy * stride[0] + wy - padding[0];
                if (iy < 0 || iy >= xh) continue;
                for (int wx = 0; wx < window[1]; ++wx) {
                  const int ix = ox * stride[1] + wx - padding[1];
                  if (ix < 0 || ix >= xw) continue;
                  ++cnt;
                }
              }
              if (cnt == 0) continue;
            }
            for (int wy = 0; wy < window[0]; ++wy) {
              const int iy = oy * stride[0] + wy - padding[0];
              if (iy < 0 || iy >= xh) continue;
              for (int wx = 0; wx < window[1]; ++wx) {
                const int ix = ox * stride[1] + wx - padding[1];
                if (ix < 0 || ix >= xw) continue;
                dx[(size_t)(xbase + (long long)iy * xw + ix)] +=
                    dvo / (double)cnt;
              }
            }
          }
        }
  return dx;
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 1：产物绑定（ELF 解析；场景 A/B 都跑）
//
// ⚠️ PM 裁决 2026-12-16（follow-up #3）：EP×2（cudnnDropoutForward /
// cudnnDivisiveNormalizationBackward）**维持 W 弱桩** —— BdmmStayWeak 模式
// （SA-0136 先例：EP = 名称级蹦床 = 出口，强定义恒转发是壳、不计 T）。
// 本测试断言：5 real = STB_GLOBAL（W→T 证明）+ EP×2 = STB_WEAK。
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnC2bBinding, RealFiveGlobalEpTwoWeak) {
  const std::string path = PickCudnnProductPath();
  if (path.empty()) SKIP_TEST("产物 libcudnn.so.9 不在可执行文件目录（先构建）");
  // ① 5 个 real 强定义 → STB_GLOBAL。
  const char* real5[] = {
      "cudnnLRNCrossChannelForward",
      "cudnnLRNCrossChannelBackward",
      "cudnnDivisiveNormalizationForward",
      "cudnnDropoutBackward",
      "cudnnPoolingBackward",
  };
  int global_defined = 0;
  for (const char* sym : real5) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        QueryDynamicSymbol(path, sym);
    if (info.defined && info.binding == SymbolBinding::kGlobal) ++global_defined;
  }
  EXPECT_EQ(global_defined, 5);
  // ② EP×2 维持 W（BdmmStayWeak 模式）。
  const char* ep2[] = {
      "cudnnDropoutForward",
      "cudnnDivisiveNormalizationBackward",
  };
  int weak_defined = 0;
  for (const char* sym : ep2) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        QueryDynamicSymbol(path, sym);
    if (info.defined && info.binding == SymbolBinding::kWeak) ++weak_defined;
  }
  EXPECT_EQ(weak_defined, 2);
  // ③ 钩子面不缩（EP×2 的钩子保留但恒 0 —— W 桩不经过准入计数；
  //    可观测性由 W 桩的转发层调用计数满足）。
  const char* hooks[] = {
      "opencuda_cudnn_c2b_admit_reset_stats",
      "opencuda_cudnn_c2b_admit_reject_summary",
      "opencuda_cudnn_c2b_lrn_fwd_local_count",
      "opencuda_cudnn_c2b_lrn_bwd_local_count",
      "opencuda_cudnn_c2b_divn_fwd_local_count",
      "opencuda_cudnn_c2b_divn_bwd_local_count",
      "opencuda_cudnn_c2b_drop_fwd_local_count",
      "opencuda_cudnn_c2b_drop_bwd_local_count",
      "opencuda_cudnn_c2b_pool_bwd_local_count",
  };
  for (const char* sym : hooks) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        QueryDynamicSymbol(path, sym);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == SymbolBinding::kGlobal);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 2：LRN 数值（fwd + bwd；产物 vs 官方 + vs CPU 参照）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnC2bLrnNumerics, FwdAndBwdVsOfficialAndRef) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");
  opencuda::kernel_test::Tolerance tol{};
  if (!LoadConvTolerance("fp32", &tol))
    SKIP_TEST("tolerance.json 缺 cudnn_conv fp32 档");
  const double rtol = tol.rtol;
  const double atol = tol.atol;

  constexpr int N = 2, C = 4, H = 3, W = 4;
  constexpr long long HW = H * W;
  constexpr size_t Total = (size_t)N * C * HW;
  const unsigned lrn_n = 3;
  const double alpha_d = 0.1, beta_d = 0.5, k_d = 2.0;
  const std::vector<double> x = PatternRich(Total);
  const std::vector<double> dy = PatternValues(Total, 0.3);
  const float alpha_o = 1.0f, beta_o = 0.0f;

  TensorDesc xd{nullptr, &official}, yd{nullptr, &official};
  ASSERT_TRUE(xd.Set4d(0, kDataFloat, N, C, H, W));
  ASSERT_TRUE(yd.Set4d(0, kDataFloat, N, C, H, W));
  LrnDesc lrn{nullptr, &official};
  ASSERT_TRUE(lrn.Set(lrn_n, alpha_d, beta_d, k_d));

  std::string err;
  const std::vector<float> xb = ToF32(x), dyb = ToF32(dy);
  DeviceBuf XB, DYB, YP, YO, DXP, DXO;
  std::vector<float> zero_y(Total, 0.0f), zero_dx(Total, 0.0f);
  ASSERT_TRUE(UploadDevice(xb.data(), xb.size() * 4, &XB, &err));
  ASSERT_TRUE(UploadDevice(dyb.data(), dyb.size() * 4, &DYB, &err));

  // ── 前向 ──
  product.reset();
  ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &YP, &err));
  ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &YO, &err));
  const int rc_p = product.lrn_fwd(official.handle, lrn.d, 0, &alpha_o, xd.d,
                                   XB.ptr, &beta_o, yd.d, YP.ptr);
  SyncDefault();
  ASSERT_EQ(rc_p, kOcSuccess);
  EXPECT_EQ(product.lrn_fwd_h.local(), (unsigned long long)1);
  const int rc_o = official.lrn_fwd(official.handle, lrn.d, 0, &alpha_o, xd.d,
                                    XB.ptr, &beta_o, yd.d, YO.ptr);
  SyncDefault();
  ASSERT_EQ(rc_o, kOcSuccess);
  std::vector<float> yp(Total), yo(Total);
  ASSERT_TRUE(DownloadDevice(YP, yp.data(), &err));
  ASSERT_TRUE(DownloadDevice(YO, yo.data(), &err));
  std::vector<double> ypd(Total), yod(Total);
  for (size_t i = 0; i < Total; ++i) {
    ypd[i] = yp[i];
    yod[i] = yo[i];
  }
  ExpectWithin("lrn_fwd product-vs-official", ypd, yod, rtol, atol);
  ExpectWithin("lrn_fwd product-vs-ref", ypd,
               RefLrnFwd(x, N, C, HW, (int)lrn_n, alpha_d, beta_d, k_d), rtol,
               atol);

  // ── 反向（y 用官方前向的输出 —— 虽不被消费，契约面一致）──
  product.reset();
  ASSERT_TRUE(UploadDevice(zero_dx.data(), zero_dx.size() * 4, &DXP, &err));
  ASSERT_TRUE(UploadDevice(zero_dx.data(), zero_dx.size() * 4, &DXO, &err));
  const int rb_p = product.lrn_bwd(official.handle, lrn.d, 0, &alpha_o, yd.d,
                                   YO.ptr, yd.d, DYB.ptr, xd.d, XB.ptr,
                                   &beta_o, yd.d, DXP.ptr);
  SyncDefault();
  ASSERT_EQ(rb_p, kOcSuccess);
  EXPECT_EQ(product.lrn_bwd_h.local(), (unsigned long long)1);
  const int rb_o = official.lrn_bwd(official.handle, lrn.d, 0, &alpha_o, yd.d,
                                    YO.ptr, yd.d, DYB.ptr, xd.d, XB.ptr,
                                    &beta_o, yd.d, DXO.ptr);
  SyncDefault();
  ASSERT_EQ(rb_o, kOcSuccess);
  std::vector<float> dxp(Total), dxo(Total);
  ASSERT_TRUE(DownloadDevice(DXP, dxp.data(), &err));
  ASSERT_TRUE(DownloadDevice(DXO, dxo.data(), &err));
  std::vector<double> dxpd(Total), dxod(Total);
  for (size_t i = 0; i < Total; ++i) {
    dxpd[i] = dxp[i];
    dxod[i] = dxo[i];
  }
  ExpectWithin("lrn_bwd product-vs-official", dxpd, dxod, rtol, atol);
  ExpectWithin("lrn_bwd product-vs-ref", dxpd,
               RefLrnBwd(x, dy, N, C, HW, (int)lrn_n, alpha_d, beta_d, k_d),
               rtol, atol);
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 3：DivNorm 前向数值（means=NULL 准入面）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnC2bDivnNumerics, FwdMeansNullVsOfficialAndRef) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");
  opencuda::kernel_test::Tolerance tol{};
  if (!LoadConvTolerance("fp32", &tol))
    SKIP_TEST("tolerance.json 缺 cudnn_conv fp32 档");
  const double rtol = tol.rtol;
  const double atol = tol.atol;

  constexpr int N = 2, C = 4, H = 3, W = 4;
  constexpr size_t Total = (size_t)N * C * H * W;
  const unsigned lrn_n = 3;
  const double alpha_d = 0.1, beta_d = 0.5, k_d = 2.0;
  const std::vector<double> x = PatternRich(Total);
  const float alpha_o = 1.0f, beta_o = 0.0f;

  TensorDesc xd{nullptr, &official}, yd{nullptr, &official};
  ASSERT_TRUE(xd.Set4d(0, kDataFloat, N, C, H, W));
  ASSERT_TRUE(yd.Set4d(0, kDataFloat, N, C, H, W));
  LrnDesc lrn{nullptr, &official};
  ASSERT_TRUE(lrn.Set(lrn_n, alpha_d, beta_d, k_d));

  std::string err;
  const std::vector<float> xb = ToF32(x);
  DeviceBuf XB, TP, T2P, TO, T2O, YP, YO;
  std::vector<float> zero_t(Total, 0.0f);
  ASSERT_TRUE(UploadDevice(xb.data(), xb.size() * 4, &XB, &err));
  ASSERT_TRUE(UploadDevice(zero_t.data(), zero_t.size() * 4, &TP, &err));
  ASSERT_TRUE(UploadDevice(zero_t.data(), zero_t.size() * 4, &T2P, &err));
  ASSERT_TRUE(UploadDevice(zero_t.data(), zero_t.size() * 4, &TO, &err));
  ASSERT_TRUE(UploadDevice(zero_t.data(), zero_t.size() * 4, &T2O, &err));

  product.reset();
  ASSERT_TRUE(UploadDevice(zero_t.data(), zero_t.size() * 4, &YP, &err));
  ASSERT_TRUE(UploadDevice(zero_t.data(), zero_t.size() * 4, &YO, &err));
  const int rc_p = product.divn_fwd(official.handle, lrn.d, 0, &alpha_o, xd.d,
                                    XB.ptr, nullptr, TP.ptr, T2P.ptr, &beta_o,
                                    yd.d, YP.ptr);
  SyncDefault();
  ASSERT_EQ(rc_p, kOcSuccess);
  EXPECT_EQ(product.divn_fwd_h.local(), (unsigned long long)1);
  const int rc_o = official.divn_fwd(official.handle, lrn.d, 0, &alpha_o,
                                     xd.d, XB.ptr, nullptr, TO.ptr, T2O.ptr,
                                     &beta_o, yd.d, YO.ptr);
  SyncDefault();
  ASSERT_EQ(rc_o, kOcSuccess);
  std::vector<float> yp(Total), yo(Total);
  ASSERT_TRUE(DownloadDevice(YP, yp.data(), &err));
  ASSERT_TRUE(DownloadDevice(YO, yo.data(), &err));
  std::vector<double> ypd(Total), yod(Total);
  for (size_t i = 0; i < Total; ++i) {
    ypd[i] = yp[i];
    yod[i] = yo[i];
  }
  ExpectWithin("divn_fwd product-vs-official", ypd, yod, rtol, atol);
  ExpectWithin("divn_fwd product-vs-ref", ypd,
               RefDivnFwd(x, N, C, H, W, (int)lrn_n, alpha_d, beta_d, k_d),
               rtol, atol);
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 4：Dropout 反向数值（官方 fwd 产掩码 → 产物 bwd vs 官方 bwd + 掩码参照）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnC2bDropNumerics, BwdVsOfficialAndMaskRef) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");
  opencuda::kernel_test::Tolerance tol{};
  if (!LoadConvTolerance("fp32", &tol))
    SKIP_TEST("tolerance.json 缺 cudnn_conv fp32 档");
  const double rtol = tol.rtol;
  const double atol = tol.atol;

  constexpr int N = 1, C = 1, H = 1, W = 256;
  constexpr size_t Total = (size_t)N * C * H * W;
  const float p = 0.5f;
  const unsigned long long seed = 1234;
  const std::vector<double> dy = PatternValues(Total, 0.4);
  const std::vector<double> x(Total, 1.0);

  TensorDesc xd{nullptr, &official}, yd{nullptr, &official}, dxn{nullptr,
                                                                &official};
  ASSERT_TRUE(xd.Set4d(0, kDataFloat, N, C, H, W));
  ASSERT_TRUE(yd.Set4d(0, kDataFloat, N, C, H, W));
  ASSERT_TRUE(dxn.Set4d(0, kDataFloat, N, C, H, W));

  size_t states_size = 0, reserve_size = 0;
  ASSERT_EQ(official.drop_states_size(official.handle, &states_size),
            kOcSuccess);
  ASSERT_EQ(official.drop_reserve_size(xd.d, &reserve_size), kOcSuccess);
  ASSERT_TRUE(reserve_size >= (Total + 7) / 8);

  std::string err;
  const std::vector<float> xb = ToF32(x), dyb = ToF32(dy);
  DeviceBuf XB, DYB, STATES, RESERVE, YB, DXP, DXO;
  std::vector<unsigned char> zst(states_size, 0), rz(reserve_size, 0);
  std::vector<float> zero_y(Total, 0.0f), zero_dx(Total, 0.0f);
  ASSERT_TRUE(UploadDevice(xb.data(), xb.size() * 4, &XB, &err));
  ASSERT_TRUE(UploadDevice(dyb.data(), dyb.size() * 4, &DYB, &err));
  ASSERT_TRUE(UploadDevice(zst.data(), zst.size(), &STATES, &err));
  ASSERT_TRUE(UploadDevice(rz.data(), rz.size(), &RESERVE, &err));
  ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &YB, &err));

  // 官方 desc + 官方 fwd（产掩码进 RESERVE）。
  void* dd = nullptr;
  ASSERT_EQ(official.create_drop(&dd), kOcSuccess);
  ASSERT_EQ(official.set_drop(dd, official.handle, p, STATES.ptr, states_size,
                              seed),
            kOcSuccess);
  ASSERT_EQ(official.drop_fwd(official.handle, dd, xd.d, XB.ptr, yd.d, YB.ptr,
                              RESERVE.ptr, reserve_size),
            kOcSuccess);
  SyncDefault();

  // 产物 bwd（同一 RESERVE）vs 官方 bwd（同一 RESERVE）。
  product.reset();
  ASSERT_TRUE(UploadDevice(zero_dx.data(), zero_dx.size() * 4, &DXP, &err));
  ASSERT_TRUE(UploadDevice(zero_dx.data(), zero_dx.size() * 4, &DXO, &err));
  const int rc_p = product.drop_bwd(official.handle, dd, yd.d, DYB.ptr, dxn.d,
                                    DXP.ptr, RESERVE.ptr, reserve_size);
  SyncDefault();
  ASSERT_EQ(rc_p, kOcSuccess);
  EXPECT_EQ(product.drop_bwd_h.local(), (unsigned long long)1);
  const int rc_o = official.drop_bwd(official.handle, dd, yd.d, DYB.ptr,
                                     dxn.d, DXO.ptr, RESERVE.ptr, reserve_size);
  SyncDefault();
  ASSERT_EQ(rc_o, kOcSuccess);
  std::vector<float> dxp(Total), dxo(Total), yo(Total);
  ASSERT_TRUE(DownloadDevice(DXP, dxp.data(), &err));
  ASSERT_TRUE(DownloadDevice(DXO, dxo.data(), &err));
  ASSERT_TRUE(DownloadDevice(YB, yo.data(), &err));
  std::vector<double> dxpd(Total), dxod(Total);
  for (size_t i = 0; i < Total; ++i) {
    dxpd[i] = dxp[i];
    dxod[i] = dxo[i];
  }
  ExpectWithin("drop_bwd product-vs-official", dxpd, dxod, rtol, atol);
  // 掩码参照：dx = dy·mask·(1/(1−p))（mask = y != 0 —— H1 判据的 y 侧）。
  std::vector<double> maskref(Total);
  for (size_t i = 0; i < Total; ++i) {
    maskref[i] = (yo[i] != 0.0f) ? dy[i] * 2.0 : 0.0;
  }
  ExpectWithin("drop_bwd product-vs-mask-ref", dxpd, maskref, rtol, atol);
  // ⚠️ destroy 按**值**传 desc（判例：传 &dd = void** → 官方 free 栈地址 →
  // abort —— build4 core dump 根因；cudnnDestroyDropoutDescriptor 签名钉死）。
  official.destroy_drop(dd);
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 5：PoolingBackward 数值（4 mode；产物 vs 官方 + vs CPU 参照）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnC2bPoolNumerics, FourModesVsOfficialAndRef) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");
  opencuda::kernel_test::Tolerance tol{};
  if (!LoadConvTolerance("fp32", &tol))
    SKIP_TEST("tolerance.json 缺 cudnn_conv fp32 档");
  const double rtol = tol.rtol;
  const double atol = tol.atol;

  const std::vector<int> xd = {1, 2, 4, 5}, yd = {1, 2, 2, 2};
  const std::vector<int> window = {2, 2}, padding = {0, 0}, stride = {2, 2};
  const size_t xtotal = 40, ytotal = 8;
  const std::vector<double> x = PatternRich(xtotal);
  const std::vector<double> dy = PatternValues(ytotal, 0.5);
  const float alpha_o = 1.0f, beta_o = 0.0f;

  TensorDesc xdsc{nullptr, &official}, ydsc{nullptr, &official},
      dxsc{nullptr, &official};
  ASSERT_TRUE(xdsc.Set4d(0, kDataFloat, xd[0], xd[1], xd[2], xd[3]));
  ASSERT_TRUE(ydsc.Set4d(0, kDataFloat, yd[0], yd[1], yd[2], yd[3]));
  ASSERT_TRUE(dxsc.Set4d(0, kDataFloat, xd[0], xd[1], xd[2], xd[3]));

  // y = 窗口 max/avg（CPU 手算 —— 与参照同窗；bwd 不消费 y，但契约面给真值）。
  std::vector<double> y(ytotal, 0.0);
  for (int c = 0; c < 2; ++c)
    for (int oy = 0; oy < 2; ++oy)
      for (int ox = 0; ox < 2; ++ox) {
        double acc = 0.0, best = -INFINITY;
        int cnt = 0;
        for (int wy = 0; wy < 2; ++wy)
          for (int wx = 0; wx < 2; ++wx) {
            const double v = x[c * 20 + (oy * 2 + wy) * 5 + ox * 2 + wx];
            acc += v;
            ++cnt;
            if (v > best) best = v;
          }
        y[c * 4 + oy * 2 + ox] = best;  // mode 0/3 用；AVG 官方不消费 y。
      }
  const std::vector<float> xb = ToF32(x), dyb = ToF32(dy), yb = ToF32(y);

  std::string err;
  DeviceBuf XB, DYB, YBB, DXP, DXO;
  std::vector<float> zero_dx(xtotal, 0.0f);
  ASSERT_TRUE(UploadDevice(xb.data(), xb.size() * 4, &XB, &err));
  ASSERT_TRUE(UploadDevice(dyb.data(), dyb.size() * 4, &DYB, &err));
  ASSERT_TRUE(UploadDevice(yb.data(), yb.size() * 4, &YBB, &err));
  // dx 缓冲上传一次即可 —— 产物与官方都**全量覆写** dx（sentinels 判据），
  // 无需每轮重传/清零。
  ASSERT_TRUE(UploadDevice(zero_dx.data(), zero_dx.size() * 4, &DXP, &err));
  ASSERT_TRUE(UploadDevice(zero_dx.data(), zero_dx.size() * 4, &DXO, &err));
  product.reset();  // 循环前清零 → 4 个 mode 全准入 → local 累计 = 4。

  for (int mode : {kPoolMax, kPoolAvgInc, kPoolAvgExc, kPoolMaxDet}) {
    PoolDesc pd{nullptr, &official};
    ASSERT_TRUE(pd.Set(mode, kNanNotPropagate, window, padding, stride));
    const int rc_p = product.pool_bwd(official.handle, pd.d, &alpha_o, ydsc.d,
                                      YBB.ptr, ydsc.d, DYB.ptr, xdsc.d,
                                      XB.ptr, &beta_o, dxsc.d, DXP.ptr);
    SyncDefault();
    ASSERT_EQ(rc_p, kOcSuccess);
    const int rc_o = official.pool_bwd(official.handle, pd.d, &alpha_o,
                                       ydsc.d, YBB.ptr, ydsc.d, DYB.ptr,
                                       xdsc.d, XB.ptr, &beta_o, dxsc.d,
                                       DXO.ptr);
    SyncDefault();
    ASSERT_EQ(rc_o, kOcSuccess);
    std::vector<float> dxp(xtotal), dxo(xtotal);
    ASSERT_TRUE(DownloadDevice(DXP, dxp.data(), &err));
    ASSERT_TRUE(DownloadDevice(DXO, dxo.data(), &err));
    std::vector<double> dxpd(xtotal), dxod(xtotal);
    for (size_t i = 0; i < xtotal; ++i) {
      dxpd[i] = dxp[i];
      dxod[i] = dxo[i];
    }
    char what[96];
    std::snprintf(what, sizeof(what), "pool_bwd mode=%d product-vs-official",
                  mode);
    ExpectWithin(what, dxpd, dxod, rtol, atol);
    std::snprintf(what, sizeof(what), "pool_bwd mode=%d product-vs-ref",
                  mode);
    ExpectWithin(what, dxpd, RefPoolBwd(mode, xd, yd, window, padding, stride,
                                        dy, x),
                 rtol, atol);
  }
  EXPECT_EQ(product.pool_bwd_h.local(), (unsigned long long)4);
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 6：LRN 路由（准入→本地；退化→转发 + reason + rc 与官方一致）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnC2bRouting, LrnAdmitRejectForward) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  constexpr int N = 2, C = 4, H = 3, W = 4;
  constexpr size_t Total = (size_t)N * C * H * W;
  const std::vector<double> x = PatternRich(Total);
  const float alpha_o = 1.0f, beta_o = 0.0f;
  const std::vector<float> xb = ToF32(x);

  TensorDesc xd{nullptr, &official}, yd{nullptr, &official};
  ASSERT_TRUE(xd.Set4d(0, kDataFloat, N, C, H, W));
  ASSERT_TRUE(yd.Set4d(0, kDataFloat, N, C, H, W));
  LrnDesc lrn{nullptr, &official};
  ASSERT_TRUE(lrn.Set(3u, 0.1, 0.5, 2.0));
  // DOUBLE desc（非准入 dtype）。
  TensorDesc xdd{nullptr, &official}, ydd{nullptr, &official};
  ASSERT_TRUE(xdd.Set4d(0, kDataDouble, N, C, H, W));
  ASSERT_TRUE(ydd.Set4d(0, kDataDouble, N, C, H, W));
  // BF16 desc（官方 3000 面）。
  TensorDesc xdb{nullptr, &official}, ydb{nullptr, &official};
  ASSERT_TRUE(xdb.Set4d(0, kDataBf16, N, C, H, W));
  ASSERT_TRUE(ydb.Set4d(0, kDataBf16, N, C, H, W));

  std::string err;
  DeviceBuf XB, YP, YO;
  std::vector<float> zero_y(Total, 0.0f);
  ASSERT_TRUE(UploadDevice(xb.data(), xb.size() * 4, &XB, &err));

  // ① 准入 → local Δ=1。
  product.reset();
  ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &YP, &err));
  const int rc1 = product.lrn_fwd(official.handle, lrn.d, 0, &alpha_o, xd.d,
                                  XB.ptr, &beta_o, yd.d, YP.ptr);
  SyncDefault();
  ASSERT_EQ(rc1, kOcSuccess);
  EXPECT_EQ(product.lrn_fwd_h.local(), (unsigned long long)1);
  EXPECT_EQ(product.lrn_fwd_h.forward(), (unsigned long long)0);

  // ② DOUBLE dtype → reject(data_type) + forwarded；rc 与官方一致（官方 0）。
  {
    product.reset();
    std::vector<double> xd_d(Total);  // double 缓冲（值任意 —— 官方会算）。
    // DOUBLE 张量 → 官方按 double* 读标量（b1 规则）→ 配 double 标量缓冲。
    const double alpha_dbl = 1.0, beta_dbl = 0.0;
    DeviceBuf XDD, YDD;
    ASSERT_TRUE(UploadDevice(xd_d.data(), xd_d.size() * 8, &XDD, &err));
    ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 8, &YDD, &err));
    const int rc_p = product.lrn_fwd(official.handle, lrn.d, 0, &alpha_dbl,
                                     xdd.d, XDD.ptr, &beta_dbl, ydd.d,
                                     YDD.ptr);
    SyncDefault();
    const int rc_o = official.lrn_fwd(official.handle, lrn.d, 0, &alpha_dbl,
                                      xdd.d, XDD.ptr, &beta_dbl, ydd.d,
                                      YDD.ptr);
    SyncDefault();
    EXPECT_EQ(rc_p, rc_o);  // 官方 DOUBLE rc=0（dtypes 探针）→ 我们转发 → 0。
    EXPECT_EQ(product.lrn_fwd_h.local(), (unsigned long long)0);
    EXPECT_EQ(product.lrn_fwd_h.reject(kRjDataType), (unsigned long long)1);
    EXPECT_EQ(product.lrn_fwd_h.forward(), (unsigned long long)1);
  }

  // ③ BF16 → reject(data_type)；rc 与官方一致（官方 3000）。
  {
    product.reset();
    std::vector<unsigned char> xbf(Total * 2, 0);
    DeviceBuf XDB, YDB2;
    ASSERT_TRUE(UploadDevice(xbf.data(), xbf.size(), &XDB, &err));
    ASSERT_TRUE(UploadDevice(xbf.data(), xbf.size(), &YDB2, &err));
    const int rc_p = product.lrn_fwd(official.handle, lrn.d, 0, &alpha_o,
                                     xdb.d, XDB.ptr, &beta_o, ydb.d, YDB2.ptr);
    SyncDefault();
    const int rc_o = official.lrn_fwd(official.handle, lrn.d, 0, &alpha_o,
                                      xdb.d, XDB.ptr, &beta_o, ydb.d, YDB2.ptr);
    SyncDefault();
    EXPECT_EQ(rc_p, rc_o);
    EXPECT_EQ(rc_o, kOcNotSupported);  // BF16 官方 3000（lrn_dtypes 探针）。
    EXPECT_EQ(product.lrn_fwd_h.reject(kRjDataType), (unsigned long long)1);
  }

  // ④ mode=1（越枚举值）→ reject(mode)；rc 与官方一致（官方 0 —— mode_vals）。
  {
    product.reset();
    const int rc_p = product.lrn_fwd(official.handle, lrn.d, 1, &alpha_o,
                                     xd.d, XB.ptr, &beta_o, yd.d, YP.ptr);
    SyncDefault();
    const int rc_o = official.lrn_fwd(official.handle, lrn.d, 1, &alpha_o,
                                      xd.d, XB.ptr, &beta_o, yd.d, YP.ptr);
    SyncDefault();
    EXPECT_EQ(rc_p, rc_o);
    EXPECT_EQ(product.lrn_fwd_h.reject(kRjMode), (unsigned long long)1);
  }

  // ⑤ alpha=2.0（blend 未实现）→ reject(alpha_beta)；rc 与官方一致（0）。
  {
    product.reset();
    const float alpha2 = 2.0f;
    const int rc_p = product.lrn_fwd(official.handle, lrn.d, 0, &alpha2,
                                     xd.d, XB.ptr, &beta_o, yd.d, YP.ptr);
    SyncDefault();
    ASSERT_EQ(rc_p, kOcSuccess);  // 官方 blend rc=0 → 我们转发 → 官方算。
    EXPECT_EQ(product.lrn_fwd_h.reject(kRjAlphaBeta), (unsigned long long)1);
  }

  // ⑥ in-place（x==y）→ reject(in_place)；rc 与官方一致（官方支持原地 —— 0）。
  {
    product.reset();
    DeviceBuf XY;
    ASSERT_TRUE(UploadDevice(xb.data(), xb.size() * 4, &XY, &err));
    const int rc_p = product.lrn_fwd(official.handle, lrn.d, 0, &alpha_o,
                                     xd.d, XY.ptr, &beta_o, yd.d, XY.ptr);
    SyncDefault();
    const int rc_o = official.lrn_fwd(official.handle, lrn.d, 0, &alpha_o,
                                      xd.d, XY.ptr, &beta_o, yd.d, XY.ptr);
    SyncDefault();
    EXPECT_EQ(rc_p, rc_o);
    EXPECT_EQ(product.lrn_fwd_h.reject(kRjInPlace), (unsigned long long)1);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 7：EP×2 = W 弱桩的 wiring（BdmmStayWeak 模式；PM 裁决 2026-12-16）
//
// EP×2（cudnnDropoutForward / cudnnDivisiveNormalizationBackward）**无强
// 定义** —— 产物里的它们是生成器弱桩（名称级蹦床 → 转发层 → 官方）。本测试：
//   ① W 桩转发与官方直调**字节级一致**（y/reserve、dx/dMeans —— wiring
//      判据沿用，载体从强定义换成 W 桩）；
//   ② c2b 准入钩子对二者**恒 0**（W 桩不经过准入计数 —— 可观测性由 W 桩
//      的转发层调用计数满足，即「转发层即覆盖率探针」）。
// WEAK binding 断言在 CudnnC2bBinding（场景 A/B 都跑）；本测试需改名副本
// （W 桩转发目标）→ 场景 B。
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnC2bEpWiring, WeakStubForwardIsBitwiseOfficial) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  // ── DropoutForward：同 seed 两 desc → 掩码一致（drop_det 判据）→
  //    产物（转发）与官方的 y/reserve **字节级一致**。 ──
  {
    constexpr int N = 1, C = 1, H = 1, W = 256;
    constexpr size_t Total = (size_t)N * C * H * W;
    TensorDesc xd{nullptr, &official}, yd{nullptr, &official};
    ASSERT_TRUE(xd.Set4d(0, kDataFloat, N, C, H, W));
    ASSERT_TRUE(yd.Set4d(0, kDataFloat, N, C, H, W));
    size_t states_size = 0, reserve_size = 0;
    ASSERT_EQ(official.drop_states_size(official.handle, &states_size),
              kOcSuccess);
    ASSERT_EQ(official.drop_reserve_size(xd.d, &reserve_size), kOcSuccess);
    const std::vector<double> xv(Total, 1.0);
    const std::vector<float> xb = ToF32(xv);
    std::string err;
    DeviceBuf XB, ST1, ST2, R1, R2, Y1, Y2;
    std::vector<unsigned char> zst(states_size, 0), rz(reserve_size, 0);
    std::vector<float> zero_y(Total, 0.0f);
    ASSERT_TRUE(UploadDevice(xb.data(), xb.size() * 4, &XB, &err));
    ASSERT_TRUE(UploadDevice(zst.data(), zst.size(), &ST1, &err));
    ASSERT_TRUE(UploadDevice(zst.data(), zst.size(), &ST2, &err));
    ASSERT_TRUE(UploadDevice(rz.data(), rz.size(), &R1, &err));
    ASSERT_TRUE(UploadDevice(rz.data(), rz.size(), &R2, &err));
    void* dd1 = nullptr;
    void* dd2 = nullptr;
    ASSERT_EQ(official.create_drop(&dd1), kOcSuccess);
    ASSERT_EQ(official.create_drop(&dd2), kOcSuccess);
    ASSERT_EQ(official.set_drop(dd1, official.handle, 0.5f, ST1.ptr,
                                states_size, 4242),
              kOcSuccess);
    ASSERT_EQ(official.set_drop(dd2, official.handle, 0.5f, ST2.ptr,
                                states_size, 4242),
              kOcSuccess);
    product.reset();
    ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &Y1, &err));
    ASSERT_TRUE(UploadDevice(zero_y.data(), zero_y.size() * 4, &Y2, &err));
    // 产物 W 桩（名称级蹦床 → 转发层 → 官方）。
    const int rc_p = product.drop_fwd(official.handle, dd1, xd.d, XB.ptr,
                                      yd.d, Y1.ptr, R1.ptr, reserve_size);
    SyncDefault();
    ASSERT_EQ(rc_p, kOcSuccess);
    // W 桩不经过准入计数 → c2b 钩子恒 0（EP=W 回退的可观测性判据）。
    EXPECT_EQ(product.drop_fwd_h.local(), (unsigned long long)0);
    EXPECT_EQ(product.drop_fwd_h.forward(), (unsigned long long)0);
    EXPECT_EQ(product.drop_fwd_h.fail(), (unsigned long long)0);
    EXPECT_EQ(product.drop_fwd_h.reject(kRjEpExit), (unsigned long long)0);
    // 官方直调（同 seed 新 desc/states/reserve）。
    const int rc_o = official.drop_fwd(official.handle, dd2, xd.d, XB.ptr,
                                       yd.d, Y2.ptr, R2.ptr, reserve_size);
    SyncDefault();
    ASSERT_EQ(rc_o, kOcSuccess);
    std::vector<unsigned char> y1(Total * 4), y2(Total * 4), r1(reserve_size),
        r2(reserve_size);
    ASSERT_TRUE(DownloadDevice(Y1, y1.data(), &err));
    ASSERT_TRUE(DownloadDevice(Y2, y2.data(), &err));
    ASSERT_TRUE(DownloadDevice(R1, r1.data(), &err));
    ASSERT_TRUE(DownloadDevice(R2, r2.data(), &err));
    EXPECT_TRUE(y1 == y2);  // **字节级**（EP wiring 判据）。
    EXPECT_TRUE(r1 == r2);
    official.destroy_drop(dd1);
    official.destroy_drop(dd2);
  }

  // ── DivNormBackward：EP → 产物与官方 dx/dMeans **字节级一致**。 ──
  {
    constexpr int N = 2, C = 4, H = 3, W = 4;
    constexpr size_t Total = (size_t)N * C * H * W;
    const std::vector<double> x = PatternRich(Total);
    const std::vector<double> dy = PatternValues(Total, 0.3);
    const std::vector<float> xb = ToF32(x), dyb = ToF32(dy);
    TensorDesc xd{nullptr, &official};
    ASSERT_TRUE(xd.Set4d(0, kDataFloat, N, C, H, W));
    LrnDesc lrn{nullptr, &official};
    ASSERT_TRUE(lrn.Set(3u, 0.1, 0.5, 2.0));
    const float alpha_o = 1.0f, beta_o = 0.0f;
    std::string err;
    DeviceBuf XB, DYB, T1, T21, T22, DXP, DXP2, DMO, DMO2;
    std::vector<float> zero_t(Total, 0.0f), zero_dx(Total, 0.0f);
    ASSERT_TRUE(UploadDevice(xb.data(), xb.size() * 4, &XB, &err));
    ASSERT_TRUE(UploadDevice(dyb.data(), dyb.size() * 4, &DYB, &err));
    ASSERT_TRUE(UploadDevice(zero_t.data(), zero_t.size() * 4, &T1, &err));
    ASSERT_TRUE(UploadDevice(zero_t.data(), zero_t.size() * 4, &T21, &err));
    ASSERT_TRUE(UploadDevice(zero_t.data(), zero_t.size() * 4, &T22, &err));
    product.reset();
    ASSERT_TRUE(UploadDevice(zero_dx.data(), zero_dx.size() * 4, &DXP, &err));
    ASSERT_TRUE(UploadDevice(zero_dx.data(), zero_dx.size() * 4, &DXP2, &err));
    ASSERT_TRUE(UploadDevice(zero_dx.data(), zero_dx.size() * 4, &DMO, &err));
    ASSERT_TRUE(UploadDevice(zero_dx.data(), zero_dx.size() * 4, &DMO2, &err));
    const int rc_p = product.divn_bwd(official.handle, lrn.d, 0, &alpha_o,
                                      xd.d, XB.ptr, nullptr, DYB.ptr, T1.ptr,
                                      T21.ptr, &beta_o, xd.d, DXP.ptr,
                                      DMO.ptr);
    SyncDefault();
    ASSERT_EQ(rc_p, kOcSuccess);
    // W 桩不经过准入计数 → c2b 钩子恒 0（EP=W 回退的可观测性判据）。
    EXPECT_EQ(product.divn_bwd_h.local(), (unsigned long long)0);
    EXPECT_EQ(product.divn_bwd_h.forward(), (unsigned long long)0);
    EXPECT_EQ(product.divn_bwd_h.fail(), (unsigned long long)0);
    EXPECT_EQ(product.divn_bwd_h.reject(kRjEpExit), (unsigned long long)0);
    const int rc_o = official.divn_bwd(official.handle, lrn.d, 0, &alpha_o,
                                       xd.d, XB.ptr, nullptr, DYB.ptr, T1.ptr,
                                       T22.ptr, &beta_o, xd.d, DXP2.ptr,
                                       DMO2.ptr);
    SyncDefault();
    ASSERT_EQ(rc_o, kOcSuccess);
    std::vector<float> dxp(Total), dxo(Total), dmp(Total), dmo(Total);
    ASSERT_TRUE(DownloadDevice(DXP, dxp.data(), &err));
    ASSERT_TRUE(DownloadDevice(DXP2, dxo.data(), &err));
    ASSERT_TRUE(DownloadDevice(DMO, dmp.data(), &err));
    ASSERT_TRUE(DownloadDevice(DMO2, dmo.data(), &err));
    EXPECT_TRUE(dxp == dxo);  // **字节级**（EP wiring 判据）。
    EXPECT_TRUE(dmp == dmo);
  }
}

}  // namespace
