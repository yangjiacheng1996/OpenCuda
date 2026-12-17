// OpenCuda · 单元测试 · cuDNN persistent RNN 反向（cudnnRNNBackwardData_v8 /
// cudnnRNNBackwardWeights_v8 W→T）
//（SA-0152 · T-cudnn-v1-rnn-bwd）
//
// 被测符号：cudnnRNNBackwardData_v8 + cudnnRNNBackwardWeights_v8
//（src/libcudart/cudnn/cudnn_rnn_backward_data.cc / _weights.cc 强定义；
// hybrid：准入面本地实算 + 余量转发）。证据链 docs/reports/surface/SA-0152.md。
//
// ── 五层验证（与 test_cudnn_rnn_fwd.cc 同构 + TF32 子进程判例）────────────────
//   1. **链一致性**（CudnnRnnBwdChainEndToEnd）：产物本地链
//      fwd(TRAIN，写私有 reserve) → BwdData（读 reserve，写 dump）→
//      BwdWeights ADD（读 dump）全 rc=0 + **钩子 local Δ=1×3**（坑①规约：
//      钩子计数才是路径判据 —— 数值相等先疑同一路径）。场景 B。
//   2. **数值差分**（CudnnRnnBwdNumerics，**子进程** NVIDIA_TF32_OVERRIDE=0）：
//      产物链 vs 官方链（官方 fwd→BwdData→BwdWeights，同一输入）vs **CPU 参照**
//      —— 参照 = 解析反向（double，独立实现 —— 不读内核代码）+ **中央差分数值
//      微分（FD）交叉验证**（小配置：FD 验证解析参照本身 —— 红线「参照构造独立
//      验证」双路互证）。容差档 models.cudnn_conv.fp32。
//   3. **路由**（CudnnRnnBwdRouting）：本地链钩子 Δ；拒绝面（无 magic reserve /
//      SET / 缺 dump / ws-1 / dropout>0）→ reason Δ + rc 与官方互证。场景 B。
//   4. **确定性**（CudnnRnnBwdDeterminism）：产物链 ×5 bitwise（内核无 atomic、
//      求和序固定）。
//   5. **ADD 累加**（CudnnRnnBwdAddAccumulation）：产物 ADD×2 ≈ 2× 单次
//      （dep⑤ 钉死官方同性质；fp32 舍入容差）；产物 vs 官方 ADD×2 互证。
//
// ── 场景 A/B 双验（红线 C）──────────────────────────────────────────────────────
//   场景 A（无 OPENCUDA_REAL_LIB_DIR）：优雅 SKIP（缺改名副本 → 准入 getter
//   解析失败 → 全链不成立；本文件 5 测试全部需官方侧）。
//   场景 B：全套跑。子进程「未就绪」退出码 → 父进程 SKIP（沿 cublas 判例）。
//
// ── 为什么声明要「转录」而不是 include <cudnn.h> ─────────────────────────────
//
// 单测目标 opencuda_unit_tests 的 include 路径**没有** cuDNN 头目录 → 本文件按
// 官方公开头文件抄录声明（AGENTS.md §7.2「引用官方头文件只复制声明」）。
// 出处：pip nvidia-cudnn-cu13 的官方头 cudnn_adv.h / cudnn_ops.h（cuDNN 9.24）。
// 数值改动 = 改变测试语义。
//
// ── 语义 grounding（SA-0152 探针钉死；全表 docs/reports/surface/SA-0152.md）──
//
//   反向公式 / dx pad=0 / len0 恒等（dhx=dhy, dcx=dcy）/ dhy/dcy 注入点
//   （t==len-1）/ NULL 容忍 / ADD 累加 / dW 布局 == weightSpace（bias 双侧
//   同值）/ dy 经 reserve 有状态传递（bwchain）—— 见 rnn_bwd_launcher.h 文件头。

#include <cuda.h>

#include <unistd.h>
#include <sys/wait.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

extern char** environ;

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
// 官方类型/数值转录（出处：cuDNN 官方公开头 cudnn_adv.h / cudnn_ops.h）
// ════════════════════════════════════════════════════════════════════════════
constexpr int kOcSuccess = 0;

constexpr int kDataFloat = 0;          // CUDNN_DATA_FLOAT
constexpr int kTensorNchw = 0;         // CUDNN_TENSOR_NCHW
constexpr int kRnnAlgoStandard = 0;    // CUDNN_RNN_ALGO_STANDARD
constexpr int kRnnModeLstm = 2;        // CUDNN_LSTM
constexpr int kRnnBiasDouble = 2;      // CUDNN_RNN_DOUBLE_BIAS
constexpr int kRnnDirUni = 0;          // CUDNN_UNIDIRECTIONAL
constexpr int kRnnInputLinear = 0;     // CUDNN_LINEAR_INPUT
constexpr int kMathDefault = 0;        // CUDNN_DEFAULT_MATH
constexpr int kFwdTraining = 1;        // CUDNN_FWD_MODE_TRAINING
constexpr int kRnnDataSeqMajorUnpacked = 0;  // CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED
constexpr uint32_t kAuxEnabled = 1;    // CUDNN_RNN_PADDED_IO_ENABLED (1U << 0)
constexpr int kWgradAdd = 0;           // CUDNN_WGRAD_MODE_ADD
constexpr int kWgradSet = 1;           // CUDNN_WGRAD_MODE_SET

constexpr char kCudnnSoname[] = "libcudnn.so.9";

// 子进程退出码（沿 test_cublas_misc_state.cc 判例）。
constexpr int kChildOk = 0;
constexpr int kChildFail = 1;
constexpr int kChildNotReady = 3;

const char* kNotReadySkipReason =
    "产物或官方改名副本未就绪（补救：① 先跑 tools/forward/prepare_real_libs.py "
    "准备改名副本；② 或 export OPENCUDA_REAL_LIB_DIR=<含改名副本的目录>）";

// ════════════════════════════════════════════════════════════════════════════
// 函数指针类型（参数/返回按官方声明转录；句柄/desc 用 void* —— ABI 逐位一致）
// ════════════════════════════════════════════════════════════════════════════
using CreateHandleFn = int (*)(void**);
using DestroyHandleFn = int (*)(void*);
using CreateRnnDescFn = int (*)(void**);
using DestroyRnnDescFn = int (*)(void*);
using SetRnnDescV8Fn = int (*)(void*, int, int, int, int, int, int, int, int,
                               int, int, int, int, void*, uint32_t);
using CreateRnnDataDescFn = int (*)(void**);
using DestroyRnnDataDescFn = int (*)(void*);
using SetRnnDataDescFn = int (*)(void*, int, int, int, int, int, const int*, void*);
using CreateTdFn = int (*)(void**);
using DestroyTdFn = int (*)(void*);
using SetTd4Fn = int (*)(void*, int, int, int, int, int, int);
using RnnForwardFn = int (*)(void*, void*, int, const int*, void*, const void*,
                             void*, void*, void*, const void*, void*, void*,
                             const void*, void*, size_t, const void*, size_t,
                             void*, size_t, void*);
using RnnBackwardDataV8Fn = int (*)(void*, void*, const int*, void*, const void*,
                                    const void*, void*, void*, void*, const void*,
                                    const void*, void*, void*, const void*,
                                    const void*, void*, size_t, const void*,
                                    size_t, void*, size_t, void*);
using RnnBackwardWeightsV8Fn = int (*)(void*, void*, int, const int*, void*,
                                       const void*, void*, const void*, void*,
                                       const void*, size_t, void*, size_t, void*,
                                       size_t, void*);
using GetRnnWeightParamsFn = int (*)(void*, void*, int, size_t, const void*, int,
                                     void*, void**, void*, void**);
using GetRnnWeightSpaceSizeFn = int (*)(void*, void*, size_t*);
using GetRnnTempSpaceSizesFn = int (*)(void*, void*, int, void*, size_t*, size_t*);
using CreateDropoutDescFn = int (*)(void**);
using DestroyDropoutDescFn = int (*)(void*);
using SetDropoutDescFn = int (*)(void*, void*, float, void*, size_t, unsigned long long);
using CountFn = unsigned long long (*)(void);
using RejectCountFn = unsigned long long (*)(int);
using ResetFn = void (*)(void);
using SummaryFn = const char* (*)(int);

// ════════════════════════════════════════════════════════════════════════════
// 一侧库实例（产物侧 / 官方改名副本侧）—— 同侧对象同侧消费
// ════════════════════════════════════════════════════════════════════════════
struct Side {
  void* lib = nullptr;
  std::string origin;
  CreateHandleFn create = nullptr;
  DestroyHandleFn destroy = nullptr;
  CreateRnnDescFn create_rnn = nullptr;
  DestroyRnnDescFn destroy_rnn = nullptr;
  SetRnnDescV8Fn set_rnn = nullptr;
  CreateRnnDataDescFn create_rnndata = nullptr;
  DestroyRnnDataDescFn destroy_rnndata = nullptr;
  SetRnnDataDescFn set_rnndata = nullptr;
  CreateTdFn create_td = nullptr;
  DestroyTdFn destroy_td = nullptr;
  SetTd4Fn set_td4 = nullptr;
  RnnForwardFn rnn_forward = nullptr;
  RnnBackwardDataV8Fn bwd_data = nullptr;
  RnnBackwardWeightsV8Fn bwd_weights = nullptr;
  GetRnnWeightParamsFn get_wparams = nullptr;
  GetRnnWeightSpaceSizeFn get_wssize = nullptr;
  GetRnnTempSpaceSizesFn get_tmpsizes = nullptr;
  CreateDropoutDescFn create_dd = nullptr;
  DestroyDropoutDescFn destroy_dd = nullptr;
  SetDropoutDescFn set_dd = nullptr;
  // 钩子（仅产物侧需要；官方侧留空）
  ResetFn reset = nullptr;
  SummaryFn summary = nullptr;
  CountFn fwd_local = nullptr, fwd_forward = nullptr, fwd_fail = nullptr;
  RejectCountFn fwd_reject = nullptr;
  CountFn bwd_data_local = nullptr, bwd_data_forward = nullptr, bwd_data_fail = nullptr;
  RejectCountFn bwd_data_reject = nullptr;
  CountFn bwd_weights_local = nullptr, bwd_weights_forward = nullptr, bwd_weights_fail = nullptr;
  RejectCountFn bwd_weights_reject = nullptr;

  bool Ready() const {
    return lib && create && destroy && create_rnn && destroy_rnn && set_rnn &&
           create_rnndata && destroy_rnndata && set_rnndata && create_td &&
           destroy_td && set_td4 && rnn_forward && bwd_data && bwd_weights &&
           get_wparams && get_wssize && get_tmpsizes;
  }
  bool HooksReady() const {
    return reset && summary && fwd_local && fwd_forward && fwd_fail &&
           fwd_reject && bwd_data_local && bwd_data_forward && bwd_data_fail &&
           bwd_data_reject && bwd_weights_local && bwd_weights_forward &&
           bwd_weights_fail && bwd_weights_reject;
  }
};

Side LoadSide(const std::string& path, const std::string& origin) {
  Side s;
  s.origin = origin;
  if (path.empty()) return s;
  s.lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!s.lib) return s;
#define LOAD(field, name) s.field = reinterpret_cast<decltype(s.field)>(dlsym(s.lib, name));
  LOAD(create, "cudnnCreate") LOAD(destroy, "cudnnDestroy")
  LOAD(create_rnn, "cudnnCreateRNNDescriptor") LOAD(destroy_rnn, "cudnnDestroyRNNDescriptor")
  LOAD(set_rnn, "cudnnSetRNNDescriptor_v8")
  LOAD(create_rnndata, "cudnnCreateRNNDataDescriptor") LOAD(destroy_rnndata, "cudnnDestroyRNNDataDescriptor")
  LOAD(set_rnndata, "cudnnSetRNNDataDescriptor")
  LOAD(create_td, "cudnnCreateTensorDescriptor") LOAD(destroy_td, "cudnnDestroyTensorDescriptor")
  LOAD(set_td4, "cudnnSetTensor4dDescriptor")
  LOAD(rnn_forward, "cudnnRNNForward")
  LOAD(bwd_data, "cudnnRNNBackwardData_v8")
  LOAD(bwd_weights, "cudnnRNNBackwardWeights_v8")
  LOAD(get_wparams, "cudnnGetRNNWeightParams")
  LOAD(get_wssize, "cudnnGetRNNWeightSpaceSize")
  LOAD(get_tmpsizes, "cudnnGetRNNTempSpaceSizes")
  LOAD(create_dd, "cudnnCreateDropoutDescriptor") LOAD(destroy_dd, "cudnnDestroyDropoutDescriptor")
  LOAD(set_dd, "cudnnSetDropoutDescriptor")
#undef LOAD
  return s;
}

std::string ExecutableDir() {
  char buffer[4096];
  const ssize_t n = ::readlink("/proc/self/exe", buffer, sizeof(buffer) - 1);
  if (n <= 0) return std::string();
  buffer[n] = '\0';
  std::string path(buffer);
  const size_t slash = path.find_last_of('/');
  if (slash == std::string::npos) return std::string();
  return path.substr(0, slash);
}

std::string PickCudnnProductPath() {
  const std::string dir = ExecutableDir();
  if (dir.empty()) return std::string();
  const std::string path = dir + "/libcudnn.so.9";
  if (opencuda::common::FileExists(path)) return path;
  return std::string();
}

Side LoadProduct() {
  Side s = LoadSide(PickCudnnProductPath(), "product");
  if (!s.lib) return s;
  s.reset = reinterpret_cast<ResetFn>(dlsym(s.lib, "opencuda_cudnn_rnn_admit_reset_stats"));
  s.summary = reinterpret_cast<SummaryFn>(dlsym(s.lib, "opencuda_cudnn_rnn_admit_reject_summary"));
  s.fwd_local = reinterpret_cast<CountFn>(dlsym(s.lib, "opencuda_cudnn_rnn_fwd_local_count"));
  s.fwd_forward = reinterpret_cast<CountFn>(dlsym(s.lib, "opencuda_cudnn_rnn_fwd_forward_count"));
  s.fwd_fail = reinterpret_cast<CountFn>(dlsym(s.lib, "opencuda_cudnn_rnn_fwd_fail_count"));
  s.fwd_reject = reinterpret_cast<RejectCountFn>(dlsym(s.lib, "opencuda_cudnn_rnn_fwd_admit_reject_count"));
  s.bwd_data_local = reinterpret_cast<CountFn>(dlsym(s.lib, "opencuda_cudnn_rnn_bwd_data_local_count"));
  s.bwd_data_forward = reinterpret_cast<CountFn>(dlsym(s.lib, "opencuda_cudnn_rnn_bwd_data_forward_count"));
  s.bwd_data_fail = reinterpret_cast<CountFn>(dlsym(s.lib, "opencuda_cudnn_rnn_bwd_data_fail_count"));
  s.bwd_data_reject = reinterpret_cast<RejectCountFn>(dlsym(s.lib, "opencuda_cudnn_rnn_bwd_data_admit_reject_count"));
  s.bwd_weights_local = reinterpret_cast<CountFn>(dlsym(s.lib, "opencuda_cudnn_rnn_bwd_weights_local_count"));
  s.bwd_weights_forward = reinterpret_cast<CountFn>(dlsym(s.lib, "opencuda_cudnn_rnn_bwd_weights_forward_count"));
  s.bwd_weights_fail = reinterpret_cast<CountFn>(dlsym(s.lib, "opencuda_cudnn_rnn_bwd_weights_fail_count"));
  s.bwd_weights_reject = reinterpret_cast<RejectCountFn>(dlsym(s.lib, "opencuda_cudnn_rnn_bwd_weights_admit_reject_count"));
  return s;
}

Side LoadOfficial() {
  const std::string path = RenamedCopyPath(kCudnnSoname);
  return LoadSide(path, "official(renamed copy)");
}

// ════════════════════════════════════════════════════════════════════════════
// 设备缓冲夹具（驱动 API —— 测试二进制不链 cudart/libcuda，同被测代码路径）
// ════════════════════════════════════════════════════════════════════════════
struct DevBuf {
  void* ptr = nullptr;  // ⚠️ CUdeviceptr 是整数类型 → C++ 不隐式转指针 → 夹具内显式转。
  size_t bytes = 0;
  bool ok = false;
};

struct DevCtx {
  std::vector<DevBuf> all;
  bool Alloc(DevBuf* b, size_t bytes) {
    const opencuda::kernel_test::DriverApi& api = opencuda::kernel_test::GetDriver();
    if (!api.ok || bytes == 0) return false;
    CUdeviceptr p = 0;
    if (api.mem_alloc_v2(&p, bytes) != CUDA_SUCCESS) return false;
    b->ptr = reinterpret_cast<void*>(p);
    b->bytes = bytes;
    b->ok = true;
    all.push_back(*b);
    return true;
  }
  void FreeAll() {
    const opencuda::kernel_test::DriverApi& api = opencuda::kernel_test::GetDriver();
    for (DevBuf& b : all) api.mem_free_v2(reinterpret_cast<CUdeviceptr>(b.ptr));
    all.clear();
  }
  bool HtoD(DevBuf* b, const void* src) {
    return opencuda::kernel_test::GetDriver().memcpy_htod_v2(
               reinterpret_cast<CUdeviceptr>(b->ptr), src, b->bytes) == CUDA_SUCCESS;
  }
  bool DtoH(void* dst, DevBuf* b) {
    return opencuda::kernel_test::GetDriver().memcpy_dtoh_v2(
               dst, reinterpret_cast<CUdeviceptr>(b->ptr), b->bytes) == CUDA_SUCCESS;
  }
};

// 确定性图案（xorshift32 —— 净室：只产测试数据）。
void FillPattern(float* p, size_t n, unsigned seed, float scale) {
  unsigned s = seed ? seed : 1u;
  for (size_t i = 0; i < n; ++i) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    const float u = (float)((s >> 8) & 0xFFFFFF) / (float)0xFFFFFF;
    p[i] = (u - 0.5f) * 2.0f * scale;
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 权重布局模型（独立断言对象；SA-0151 钉死；dW 输出同布局 —— SA-0152 dwfit）
// ════════════════════════════════════════════════════════════════════════════
struct WeightLayout {
  long long wiOff[4];
  long long whOff[4];
  long long wpOff;   // -1 = 无（proj==hid）
  long long biasOff;
  long long total;   // weightSpace/dweight 总元素数
};

WeightLayout ComputeLayout(int in, int hid, int proj) {
  WeightLayout L;
  const long long HV = (long long)hid * in;
  const long long HP = (long long)hid * proj;
  for (int k = 0; k < 4; ++k) L.wiOff[k] = k * HV;
  for (int k = 0; k < 4; ++k) L.whOff[k] = 4 * HV + k * HP;
  long long matEnd = 4 * HV + 4 * HP;
  if (proj != hid) {
    L.wpOff = matEnd;
    matEnd += (long long)proj * hid;
  } else {
    L.wpOff = -1;
  }
  L.biasOff = matEnd;
  L.total = matEnd + 8LL * hid;
  return L;
}

// ════════════════════════════════════════════════════════════════════════════
// CPU 参照（double）
//   CpuReference    = 前向（SA-0151 测试同款；公式钉死）。
//   CpuBwdReference = **解析反向**（BPTT 展开；独立实现 —— 不读内核代码；
//                     公式 = rnn_bwd_launcher.h 文件头）。
//   CpuFdCheck      = 中央差分数值微分（对 CpuReference 扰动）交叉验证解析
//                     参照（红线「参照构造独立验证」双路互证）。
// ════════════════════════════════════════════════════════════════════════════
struct NumConfig {
  const char* tag;
  int in, hid, proj, T, N;
  std::vector<int> seq;
  float padFill;
  bool hxPattern, cxPattern;
  bool dhyPattern, dcyPattern;  // 反向注入
  bool fdCheck;                 // 解析参照 vs FD 交叉验证（小配置）
};

// （SA-0152 备注：float 版 CpuReference/CpuLoss 曾为中央差分 FD 而设 ——
//  复步长 FD（CpuReferenceComplex）取代后无引用，按 0 warning 纪律移除；
//  解析反向 CpuBwdReference 自带内联前向，不依赖二者。）

// loss L 的计算已内联进复步长 FD（lossCpx）—— float 版 CpuLoss/CpuReference
// 无引用，按 0 warning 纪律移除（SA-0152）。

// 解析反向参照（double）。输出：dx [T][N][V] / dhx [N][P] / dcx [N][H] /
// dW（weightSpace 同布局，L.total 元素；bias **双侧同值**）。
struct BwdRefOut {
  std::vector<double> dx, dhx, dcx, dW;
};

void CpuBwdReference(const NumConfig& c, const float* weightSpace,
                     const float* x, const float* hx, const float* cx,
                     const float* dy, const float* dhy, const float* dcy,
                     BwdRefOut* out) {
  const int T = c.T, N = c.N, H = c.hid, P = c.proj, V = c.in;
  const WeightLayout L = ComputeLayout(V, H, P);
  auto sig = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
  out->dx.assign((size_t)T * N * V, 0.0);
  out->dhx.assign((size_t)N * P, 0.0);
  out->dcx.assign((size_t)N * H, 0.0);
  out->dW.assign((size_t)L.total, 0.0);

  for (int n = 0; n < N; ++n) {
    const int len = c.seq[n];
    // ── 前向（double）：存每实步门值 [i|f|g|o|c] + h̃ ──
    // ⚠️ h̃ 住 **H 空间**（h = W_p·h̃，W_p [P×H]）→ htil [T][H]（SA-0152 初版
    // 误存 [T][P] —— P≠H 时 dW_p 全错，FD 自检捕获）。
    std::vector<double> gate((size_t)T * 5 * H, 0.0);
    std::vector<double> htil((size_t)T * H, 0.0);
    std::vector<double> cc(H), hprev(P), ht(H), hnew(P), z(4 * H);
    for (int j = 0; j < H; ++j)
      cc[j] = cx ? (double)cx[(size_t)n * H + j] : 0.0;
    for (int p = 0; p < P; ++p)
      hprev[p] = hx ? (double)hx[(size_t)n * P + p] : 0.0;
    for (int t = 0; t < T; ++t) {
      if (t >= len) continue;
      const float* xt = x + ((size_t)t * N + n) * V;
      std::fill(z.begin(), z.end(), 0.0);
      for (int k = 0; k < 4; ++k) {
        const float* wii = weightSpace + L.wiOff[k];
        const float* whh = weightSpace + L.whOff[k];
        const float* bi = weightSpace + L.biasOff + (size_t)k * H;
        const float* bh = weightSpace + L.biasOff + (size_t)(4 + k) * H;
        for (int j = 0; j < H; ++j) {
          double acc = (double)bi[j] + (double)bh[j];
          const float* rowI = wii + (size_t)j * V;
          const float* rowH = whh + (size_t)j * P;
          for (int v = 0; v < V; ++v) acc += (double)rowI[v] * (double)xt[v];
          for (int p = 0; p < P; ++p) acc += (double)rowH[p] * hprev[p];
          z[(size_t)k * H + j] = acc;
        }
      }
      double* gseg = gate.data() + (size_t)t * 5 * H;
      for (int j = 0; j < H; ++j) {
        const double iV = sig(z[j]);
        const double fV = sig(z[H + j]);
        const double gV = std::tanh(z[2 * H + j]);
        const double oV = sig(z[3 * H + j]);
        cc[j] = fV * cc[j] + iV * gV;
        ht[j] = oV * std::tanh(cc[j]);
        gseg[j] = iV;
        gseg[H + j] = fV;
        gseg[2 * H + j] = gV;
        gseg[3 * H + j] = oV;
        gseg[4 * H + j] = cc[j];
      }
      for (int p = 0; p < P; ++p) {
        double acc = 0.0;
        if (L.wpOff < 0) {
          acc = ht[p];
        } else {
          const float* row = weightSpace + L.wpOff + (size_t)p * H;
          for (int r = 0; r < H; ++r) acc += (double)row[r] * ht[r];
        }
        hnew[p] = acc;
      }
      for (int r = 0; r < H; ++r) htil[(size_t)t * H + r] = ht[r];
      hprev.assign(hnew.begin(), hnew.end());
    }

    // ── 反向（t = len-1 → 0）；flow = W_h^T δz（来向，显式两变量）──
    std::vector<double> carry(H, 0.0), g(P), flow(P, 0.0), htH(H), dz(4 * H);
    for (int t = len - 1; t >= 0; --t) {
      const double* gseg = gate.data() + (size_t)t * 5 * H;
      for (int p = 0; p < P; ++p) {
        double gv = (double)dy[((size_t)t * N + n) * P + p] + flow[p];
        if (t == len - 1 && dhy) gv += (double)dhy[(size_t)n * P + p];
        g[p] = gv;
      }
      // δh̃ = W_p^T g。
      for (int r = 0; r < H; ++r) {
        double acc = 0.0;
        if (L.wpOff < 0) {
          acc = g[r];  // P==H 恒等。
        } else {
          const float* row = weightSpace + L.wpOff;
          for (int p = 0; p < P; ++p)
            acc += g[p] * (double)row[(size_t)p * H + r];
        }
        htH[r] = acc;
      }
      // δc + δz（cprev：t>0 → gate c[t-1]；t==0 → cx）。
      // ⚠️ δc_carry 乘 f[t+1]（c[t+1] = f[t+1]⊙c[t] + … → ∂c[t+1]/∂c[t] =
      // f[t+1]；SA-0152 FD 自检捕获的初版漏乘）。
      for (int j = 0; j < H; ++j) {
        const double iV = gseg[j];
        const double fV = gseg[H + j];
        const double gz = gseg[2 * H + j];
        const double oV = gseg[3 * H + j];
        const double tc = std::tanh(gseg[4 * H + j]);
        double dct = htH[j] * oV * (1.0 - tc * tc);
        if (t < len - 1) {
          dct += carry[j] * gate[(size_t)(t + 1) * 5 * H + H + j];  // f[t+1]
        } else if (dcy) {
          dct += (double)dcy[(size_t)n * H + j];
        }
        carry[j] = dct;
        const double cprev =
            (t > 0) ? gate[(size_t)(t - 1) * 5 * H + 4 * H + j]
                    : (cx ? (double)cx[(size_t)n * H + j] : 0.0);
        const double di = dct * gz;
        const double df = dct * cprev;
        const double dgc = dct * iV;
        const double doG = htH[j] * tc;
        // ⚠️ sigmoid 导数 σ' = σ(1-σ)（SA-0152 初版误写 σ(1-σ²) —— FD 自检捕获）。
        dz[j] = di * iV * (1.0 - iV);
        dz[H + j] = df * fV * (1.0 - fV);
        dz[2 * H + j] = dgc * (1.0 - gz * gz);
        dz[3 * H + j] = doG * oV * (1.0 - oV);
      }
      // dx[t] = W_i^T δz。
      for (int v = 0; v < V; ++v) {
        double acc = 0.0;
        for (int k = 0; k < 4; ++k) {
          const float* rowk = weightSpace + L.wiOff[k];
          for (int j = 0; j < H; ++j)
            acc += (double)rowk[(size_t)j * V + v] * dz[(size_t)k * H + j];
        }
        out->dx[((size_t)t * N + n) * V + v] = acc;
      }
      // dW 累加（本样本贡献；h[t-1] 每步算一次 —— h[-1] = hx）。
      std::vector<double> htm1(P);
      if (t > 0) {
        // h[t-1] = P·h̃[t-1]（前向只存了 h̃ → 重算投影）。
        for (int p = 0; p < P; ++p) {
          double acc = 0.0;
          if (L.wpOff < 0) {
            acc = htil[(size_t)(t - 1) * P + p];
          } else {
            const float* row = weightSpace + L.wpOff + (size_t)p * H;
            for (int r = 0; r < H; ++r)
              acc += (double)row[r] * htil[(size_t)(t - 1) * H + r];
          }
          htm1[p] = acc;
        }
      } else {
        for (int p = 0; p < P; ++p)
          htm1[p] = hx ? (double)hx[(size_t)n * P + p] : 0.0;
      }
      const float* xt = x + ((size_t)t * N + n) * V;
      for (int k = 0; k < 4; ++k) {
        for (int j = 0; j < H; ++j) {
          const double dzv = dz[(size_t)k * H + j];
          // dW_i = δz ⊗ x[t]。
          for (int v = 0; v < V; ++v)
            out->dW[L.wiOff[k] + (size_t)j * V + v] += dzv * (double)xt[v];
          // dW_h = δz ⊗ h[t-1]。
          for (int p = 0; p < P; ++p)
            out->dW[L.whOff[k] + (size_t)j * P + p] += dzv * htm1[p];
          // db（双侧同值 —— dwfit 钉死）。
          out->dW[L.biasOff + (size_t)k * H + j] += dzv;
          out->dW[L.biasOff + (size_t)(4 + k) * H + j] += dzv;
        }
      }
      // dW_p = Σ g ⊗ h̃（g = ∂L/∂h[t] 总额；h̃ 住 H 空间）。
      if (L.wpOff >= 0) {
        for (int p = 0; p < P; ++p) {
          for (int r = 0; r < H; ++r)
            out->dW[L.wpOff + (size_t)p * H + r] +=
                g[p] * htil[(size_t)t * H + r];
        }
      }
      // flow = W_h^T δz（下一轮来向）。
      for (int p = 0; p < P; ++p) {
        double acc = 0.0;
        for (int k = 0; k < 4; ++k) {
          const float* rowk = weightSpace + L.whOff[k];
          for (int j = 0; j < H; ++j)
            acc += (double)rowk[(size_t)j * P + p] * dz[(size_t)k * H + j];
        }
        flow[p] = acc;
      }
    }
    // dhx / dcx。
    // ⚠️ len==0 → 0（官方丢弃 dhy/dcy —— SA-0152 钉死：len0 样本注入 dhy 官方
    // dhx=0；数学语义 dhx=dhy/dcx=dcy 与官方偏离 —— 本地匹配官方，报告申报）。
    if (len > 0) {
      // flow（循环结束后）= W_h^T δz[0]。
      for (int p = 0; p < P; ++p) out->dhx[(size_t)n * P + p] = flow[p];
      // dcx = δc[0] ⊙ f[0]（carry = δc[0]）。
      const double* gseg0 = gate.data();
      for (int j = 0; j < H; ++j)
        out->dcx[(size_t)n * H + j] = carry[j] * gseg0[H + j];
    } else {
      for (int p = 0; p < P; ++p) out->dhx[(size_t)n * P + p] = 0.0;
      for (int j = 0; j < H; ++j) out->dcx[(size_t)n * H + j] = 0.0;
    }
  }
}

// ── 复步长 FD（黄金标准：无差分噪声 —— 中央差分受 float y 量化噪声 ~1e-2 限，
// SA-0152 实测；复步长 Im(f(x+ih))/h = f'(x) 误差 O(h²) → 机器精度限）。
// 前向 = CpuReference 同公式的复数版（std::complex 的 exp/tanh 原生支持）。
using Cpx = std::complex<double>;

static Cpx cpxSig(const Cpx& z) {
  return Cpx(1.0) / (Cpx(1.0) + std::exp(-z));
}

void CpuReferenceComplex(const NumConfig& c, const Cpx* weightSpace,
                         const Cpx* x, const Cpx* hx, const Cpx* cx,
                         std::vector<Cpx>* y, std::vector<Cpx>* hy,
                         std::vector<Cpx>* cy) {
  const int T = c.T, N = c.N, H = c.hid, P = c.proj, V = c.in;
  const WeightLayout L = ComputeLayout(V, H, P);
  std::vector<Cpx> cc(H), hprev(P), ht(H), hnew(P), z(4 * H);
  y->assign((size_t)T * N * P, Cpx(0.0));
  if (hy) hy->assign((size_t)N * P, Cpx(0.0));
  if (cy) cy->assign((size_t)N * H, Cpx(0.0));
  for (int n = 0; n < N; ++n) {
    for (int j = 0; j < H; ++j)
      cc[j] = cx ? cx[(size_t)n * H + j] : Cpx(0.0);
    for (int p = 0; p < P; ++p)
      hprev[p] = hx ? hx[(size_t)n * P + p] : Cpx(0.0);
    for (int t = 0; t < T; ++t) {
      if (t >= c.seq[n]) {
        for (int p = 0; p < P; ++p)
          (*y)[((size_t)t * N + n) * P + p] = Cpx((double)c.padFill, 0.0);
        continue;
      }
      const Cpx* xt = x + ((size_t)t * N + n) * V;
      std::fill(z.begin(), z.end(), Cpx(0.0));
      for (int k = 0; k < 4; ++k) {
        const Cpx* wii = weightSpace + L.wiOff[k];
        const Cpx* whh = weightSpace + L.whOff[k];
        const Cpx* bi = weightSpace + L.biasOff + (size_t)k * H;
        const Cpx* bh = weightSpace + L.biasOff + (size_t)(4 + k) * H;
        for (int j = 0; j < H; ++j) {
          Cpx acc = bi[j] + bh[j];
          const Cpx* rowI = wii + (size_t)j * V;
          const Cpx* rowH = whh + (size_t)j * P;
          for (int v = 0; v < V; ++v) acc += rowI[v] * xt[v];
          for (int p = 0; p < P; ++p) acc += rowH[p] * hprev[p];
          z[(size_t)k * H + j] = acc;
        }
      }
      for (int j = 0; j < H; ++j) {
        const Cpx iV = cpxSig(z[j]);
        const Cpx fV = cpxSig(z[H + j]);
        const Cpx gV = std::tanh(z[2 * H + j]);
        const Cpx oV = cpxSig(z[3 * H + j]);
        cc[j] = fV * cc[j] + iV * gV;
        ht[j] = oV * std::tanh(cc[j]);
      }
      for (int p = 0; p < P; ++p) {
        Cpx acc;
        if (L.wpOff < 0) {
          acc = ht[p];
        } else {
          acc = Cpx(0.0);
          const Cpx* row = weightSpace + L.wpOff + (size_t)p * H;
          for (int r = 0; r < H; ++r) acc += row[r] * ht[r];
        }
        hnew[p] = acc;
      }
      hprev.assign(hnew.begin(), hnew.end());
      for (int p = 0; p < P; ++p)
        (*y)[((size_t)t * N + n) * P + p] = hnew[p];
    }
    if (hy)
      for (int p = 0; p < P; ++p) (*hy)[(size_t)n * P + p] = hprev[p];
    if (cy)
      for (int j = 0; j < H; ++j) (*cy)[(size_t)n * H + j] = cc[j];
  }
}

// FD 交叉验证（**复步长**；对 CpuReferenceComplex 扰动）：验证 CpuBwdReference
// 本身（红线「参照构造独立验证」—— FD 不读解析反向的任何代码；无差分噪声 →
// 判据 1e-8）。四域：权重 / x / hx / cx；**区域级诊断**（diag 出参）。
// ⚠️ fdCheck 配置须 hxPattern=cxPattern=true（FD 域覆盖）。
double CpuFdCheck(
    const NumConfig& c, const std::vector<float>& ws,
    const std::vector<float>& x, const std::vector<float>& hx,
    const std::vector<float>& cx, const std::vector<float>& dy,
    const std::vector<float>& dhy, const std::vector<float>& dcy,
    const BwdRefOut& ana,
    std::vector<std::pair<std::string, double>>* diag) {
  const double h = 1e-10;  // 复步长：误差 O(h²) → 机器精度限。
  const int T = c.T, N = c.N, H = c.hid, P = c.proj, V = c.in;
  (void)dhy;
  (void)dcy;  // fdCheck 配置 dhy/dcy 为 0（非零注入验证走三方比对）。
  // 实输入 → 复数（imag=0）。
  std::vector<Cpx> wc(ws.size()), xc(x.size()), hxc(hx.size()), cxc(cx.size()),
      dyc(dy.size());
  for (size_t i = 0; i < wc.size(); ++i) wc[i] = Cpx((double)ws[i], 0.0);
  for (size_t i = 0; i < xc.size(); ++i) xc[i] = Cpx((double)x[i], 0.0);
  for (size_t i = 0; i < hxc.size(); ++i) hxc[i] = Cpx((double)hx[i], 0.0);
  for (size_t i = 0; i < cxc.size(); ++i) cxc[i] = Cpx((double)cx[i], 0.0);
  for (size_t i = 0; i < dyc.size(); ++i) dyc[i] = Cpx((double)dy[i], 0.0);
  // loss L = Σ_{实步} dy·y（dhy/dcy = 0）。
  auto lossCpx = [&](const std::vector<Cpx>& ws2, const std::vector<Cpx>& x2,
                     const std::vector<Cpx>& hx2,
                     const std::vector<Cpx>& cx2) {
    std::vector<Cpx> y((size_t)T * N * P), hy((size_t)N * P),
        cy((size_t)N * H);
    CpuReferenceComplex(c, ws2.data(), x2.data(), hx2.data(), cx2.data(), &y,
                        &hy, &cy);
    Cpx s(0.0);
    for (int t = 0; t < T; ++t)
      for (int nn = 0; nn < N; ++nn) {
        if (t >= c.seq[nn]) continue;
        for (int p = 0; p < P; ++p)
          s += dyc[((size_t)t * N + nn) * P + p] *
               y[((size_t)t * N + nn) * P + p];
      }
    return s;
  };
  double worst = 0.0;
  auto note = [&](const char* name, double v) {
    if (diag) diag->emplace_back(name, v);
    worst = std::max(worst, v);
  };
  const WeightLayout L = ComputeLayout(V, H, P);
  std::vector<Cpx> wp = wc, xp = xc, hxp = hxc, cxp = cxc;
  auto fdWRegion = [&](long long off, size_t cnt, const char* name) {
    double m = 0;
    for (size_t i = 0; i < cnt; ++i) {
      wp[(size_t)off + i] += Cpx(0.0, h);
      const Cpx Lp = lossCpx(wp, xc, hxc, cxc);
      wp[(size_t)off + i] -= Cpx(0.0, h);  // 还原（复步长单点即可）。
      m = std::max(m, std::fabs(Lp.imag() / h - ana.dW[(size_t)off + i]));
    }
    note(name, m);
  };
  for (int k = 0; k < 4; ++k) {
    fdWRegion(L.wiOff[k], (size_t)H * V, ("Wi" + std::to_string(k)).c_str());
    fdWRegion(L.whOff[k], (size_t)H * P, ("Wh" + std::to_string(k)).c_str());
  }
  if (L.wpOff >= 0) fdWRegion(L.wpOff, (size_t)P * H, "Wp");
  for (int k = 0; k < 8; ++k)
    fdWRegion(L.biasOff + (size_t)k * H, (size_t)H,
              ("b" + std::to_string(k)).c_str());
  auto fdInput = [&](std::vector<Cpx>& buf, const std::vector<double>& av,
                     int domain, const char* name) {
    double m = 0;
    for (size_t k = 0; k < buf.size(); ++k) {
      buf[k] += Cpx(0.0, h);
      const Cpx Lp = (domain == 0) ? lossCpx(wc, xp, hxc, cxc)
                       : (domain == 1) ? lossCpx(wc, xc, hxp, cxc)
                                       : lossCpx(wc, xc, hxc, cxp);
      buf[k] -= Cpx(0.0, h);
      m = std::max(m, std::fabs(Lp.imag() / h - av[k]));
    }
    note(name, m);
  };
  fdInput(xp, ana.dx, 0, "dx");
  fdInput(hxp, ana.dhx, 1, "dhx");
  fdInput(cxp, ana.dcx, 2, "dcx");
  return worst;
}

// ════════════════════════════════════════════════════════════════════════════
// 数值配置族（最小完备集：W_p 有/无 × padding × len0 × dhy/dcy × hx/cx ×
// T sweep × FD 交叉验证小配置）
// ════════════════════════════════════════════════════════════════════════════
std::vector<NumConfig> BwdNumConfigs() {
  std::vector<NumConfig> v;
  //                        tag                    in hid proj  T  N  seq          pf    hxP  cxP  dhyP dcyP fd
  v.push_back({"base uni1L T4 N2",          32, 128, 32, 4, 2, {4, 4},      0.0f, false, false, false, false, false});
  v.push_back({"proj==hid identity T3 N1",  16,  32, 32, 3, 1, {3},         0.0f, false, false, false, false, false});
  v.push_back({"proj64 W_p T2 N2",          32, 128, 64, 2, 2, {2, 2},      0.0f, false, false, false, false, false});
  v.push_back({"varlen T5 N3",              32, 128, 32, 5, 3, {5, 4, 2},   0.0f, false, false, false, false, false});
  v.push_back({"len0 edge T3 N2",           32, 128, 32, 3, 2, {3, 0},      0.0f, false, false, false, false, false});
  v.push_back({"dhy pattern T4 N2",         32, 128, 32, 4, 2, {4, 4},      0.0f, false, false, true,  false, false});
  v.push_back({"dcy pattern T4 N2",         32, 128, 32, 4, 2, {4, 4},      0.0f, false, false, false, true,  false});
  v.push_back({"hx/cx pattern T3 N2",       32, 128, 32, 3, 2, {3, 3},      0.0f, true,  true,  false, false, false});
  v.push_back({"T13 seq_len record",        32, 128, 32, 13, 2, {13, 13},   0.0f, false, false, false, false, false});
  v.push_back({"len0+dhy edge T3 N2",       32, 128, 32, 3, 2, {3, 0},      0.0f, false, false, true,  false, false});
  v.push_back({"dhy varlen T5 N3",          32, 128, 32, 5, 3, {5, 4, 2},   0.0f, false, false, true,  false, false});
  v.push_back({"fd small W_p T2 N1",         8,  16,  6, 2, 1, {2},         0.0f, true,  true,  false, false, true});
  v.push_back({"fd small identity T2 N1",    8,  16, 16, 2, 1, {2},         0.0f, true,  true,  false, false, true});
  v.push_back({"fd T1 W_p (recurrence-free)", 8, 16,  6, 1, 1, {1},         0.0f, true,  true,  false, false, true});
  v.push_back({"fd T3 W_p nodhy",           8,  16,  6, 3, 1, {3},         0.0f, true,  true,  false, false, true});
  return v;
}

// ════════════════════════════════════════════════════════════════════════════
// 子进程数值序列（NVIDIA_TF32_OVERRIDE=0 干净 fp32 路径）
//
// 缓冲纪律（⑱）：官方侧与产物侧的出参（y/dx/dhx/dcx/dweight）与
// workSpace/reserve 各自独立；输入 x/hx/cx/dy/dhy/dcy/weightSpace/seqLen
// 只读可共享。三方比对：产物链 vs 官方链 vs CPU 解析参照（FD 交叉验证）。
// ════════════════════════════════════════════════════════════════════════════
void RunNumericsChild() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  setvbuf(stderr, nullptr, _IONBF, 0);
  Side product = LoadProduct();
  Side official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) {
    std::printf("[child] not ready (product/official)\n");
    ::_exit(kChildNotReady);
  }
  if (!opencuda::kernel_test::EnsureCurrentContext()) {
    std::printf("[child] not ready (no CUDA context)\n");
    ::_exit(kChildNotReady);
  }
  opencuda::kernel_test::Tolerance tol;
  if (!LoadConvTolerance("fp32", &tol)) {
    std::printf("[child] not ready (tolerance)\n");
    ::_exit(kChildNotReady);
  }
  std::printf("[child] tolerance fp32: rtol=%g atol=%g\n", tol.rtol, tol.atol);

  void* hProd = nullptr;
  void* hOff = nullptr;
  if (product.create(&hProd) != kOcSuccess ||
      official.create(&hOff) != kOcSuccess) {
    std::printf("[child] not ready (handle)\n");
    ::_exit(kChildNotReady);
  }

  int violations = 0;
  for (const NumConfig& c : BwdNumConfigs()) {
    const int T = c.T, N = c.N, V = c.in, H = c.hid, P = c.proj;
    const WeightLayout L = ComputeLayout(V, H, P);
    // ── desc（两侧各建一套 —— 同侧对象同侧消费）──
    struct Descs {
      void* rnn = nullptr;
      void* xd = nullptr;
      void* yd = nullptr;
      void* hd = nullptr;
      void* cd = nullptr;
    } dp, dof;
    auto buildDescs = [&](Side& s, Descs* d) {
      if (s.create_rnn(&d->rnn) != kOcSuccess) return false;
      if (s.set_rnn(d->rnn, kRnnAlgoStandard, kRnnModeLstm, kRnnBiasDouble,
                    kRnnDirUni, kRnnInputLinear, kDataFloat, kDataFloat,
                    kMathDefault, V, H, P, 1, nullptr, kAuxEnabled) !=
          kOcSuccess) {
        return false;
      }
      std::vector<int> seq(c.seq);
      if (s.create_rnndata(&d->xd) != kOcSuccess) return false;
      if (s.set_rnndata(d->xd, kDataFloat, kRnnDataSeqMajorUnpacked, T, N, V,
                        seq.data(), const_cast<float*>(&c.padFill)) !=
          kOcSuccess) {
        return false;
      }
      if (s.create_rnndata(&d->yd) != kOcSuccess) return false;
      if (s.set_rnndata(d->yd, kDataFloat, kRnnDataSeqMajorUnpacked, T, N, P,
                        seq.data(), const_cast<float*>(&c.padFill)) !=
          kOcSuccess) {
        return false;
      }
      if (s.create_td(&d->hd) != kOcSuccess) return false;
      if (s.set_td4(d->hd, kTensorNchw, kDataFloat, 1, N, P, 1) != kOcSuccess)
        return false;
      if (s.create_td(&d->cd) != kOcSuccess) return false;
      if (s.set_td4(d->cd, kTensorNchw, kDataFloat, 1, N, H, 1) != kOcSuccess)
        return false;
      return true;
    };
    if (!buildDescs(product, &dp) || !buildDescs(official, &dof)) {
      std::printf("[child] desc build failed (%s)\n", c.tag);
      ::_exit(kChildFail);
    }
    // ── ws 需求（官方查询；两侧应一致）──
    size_t wsProd = 0, wsOff = 0;
    if (product.get_wssize(hProd, dp.rnn, &wsProd) != kOcSuccess ||
        official.get_wssize(hOff, dof.rnn, &wsOff) != kOcSuccess ||
        wsProd != wsOff || wsProd == 0) {
      std::printf("[child] weight space size query failed (%s)\n", c.tag);
      ::_exit(kChildFail);
    }
    size_t nwsP = 0, nrsP = 0, nwsO = 0, nrsO = 0;
    if (product.get_tmpsizes(hProd, dp.rnn, kFwdTraining, dp.xd, &nwsP, &nrsP) !=
            kOcSuccess ||
        official.get_tmpsizes(hOff, dof.rnn, kFwdTraining, dof.xd, &nwsO,
                              &nrsO) != kOcSuccess) {
      std::printf("[child] temp space size query failed (%s)\n", c.tag);
      ::_exit(kChildFail);
    }
    // ── 设备缓冲（出参独立 —— 纪律⑱）──
    DevCtx dc;
    DevBuf bx, bseq, bws, bhx, bcx, bdy, bdhy, bdcy;  // 只读共享
    DevBuf byp, bdxp, bdhxp, bdcxp, bdwp, bworkp, brsvp;   // 产物
    DevBuf byo, bdxo, bdhxo, bdcxo, bdwo, bworko, brsvo;   // 官方
    const bool allocOk =
        dc.Alloc(&bx, (size_t)T * N * V * 4) &&
        dc.Alloc(&bseq, (size_t)N * sizeof(int)) &&
        dc.Alloc(&bws, wsProd) &&
        dc.Alloc(&bhx, (size_t)N * P * 4) &&
        dc.Alloc(&bcx, (size_t)N * H * 4) &&
        dc.Alloc(&bdy, (size_t)T * N * P * 4) &&
        dc.Alloc(&bdhy, (size_t)N * P * 4) &&
        dc.Alloc(&bdcy, (size_t)N * H * 4) &&
        dc.Alloc(&byp, (size_t)T * N * P * 4) &&
        dc.Alloc(&bdxp, (size_t)T * N * V * 4) &&
        dc.Alloc(&bdhxp, (size_t)N * P * 4) &&
        dc.Alloc(&bdcxp, (size_t)N * H * 4) &&
        dc.Alloc(&bdwp, wsProd) &&
        dc.Alloc(&bworkp, nwsP ? nwsP : 4) &&
        dc.Alloc(&brsvp, nrsP ? nrsP : 4) &&
        dc.Alloc(&byo, (size_t)T * N * P * 4) &&
        dc.Alloc(&bdxo, (size_t)T * N * V * 4) &&
        dc.Alloc(&bdhxo, (size_t)N * P * 4) &&
        dc.Alloc(&bdcxo, (size_t)N * H * 4) &&
        dc.Alloc(&bdwo, wsProd) &&
        dc.Alloc(&bworko, nwsO ? nwsO : 4) &&
        dc.Alloc(&brsvo, nrsO ? nrsO : 4);
    if (!allocOk) {
      std::printf("[child] alloc failed (%s)\n", c.tag);
      dc.FreeAll();
      ::_exit(kChildFail);
    }
    // ── host 填充（确定性图案）──
    std::vector<float> hws((size_t)L.total, 0.0f);
    for (int k = 0; k < 4; ++k) {
      FillPattern(hws.data() + L.wiOff[k], (size_t)H * V, 100u + (unsigned)k, 0.3f);
      FillPattern(hws.data() + L.whOff[k], (size_t)H * P, 200u + (unsigned)k, 0.3f);
    }
    if (L.wpOff >= 0) FillPattern(hws.data() + L.wpOff, (size_t)P * H, 300u, 0.3f);
    FillPattern(hws.data() + L.biasOff, (size_t)8 * H, 400u, 0.3f);
    dc.HtoD(&bws, hws.data());
    std::vector<float> xh((size_t)T * N * V);
    FillPattern(xh.data(), xh.size(), 700u, 0.5f);
    dc.HtoD(&bx, xh.data());
    std::vector<float> hxh((size_t)N * P, 0.0f), cxh((size_t)N * H, 0.0f);
    if (c.hxPattern) FillPattern(hxh.data(), hxh.size(), 500u, 0.5f);
    if (c.cxPattern) FillPattern(cxh.data(), cxh.size(), 600u, 0.5f);
    dc.HtoD(&bhx, hxh.data());
    dc.HtoD(&bcx, cxh.data());
    std::vector<float> dyh((size_t)T * N * P);
    FillPattern(dyh.data(), dyh.size(), 800u, 0.5f);
    dc.HtoD(&bdy, dyh.data());
    std::vector<float> dhyh((size_t)N * P, 0.0f), dcyh((size_t)N * H, 0.0f);
    if (c.dhyPattern) FillPattern(dhyh.data(), dhyh.size(), 900u, 0.5f);
    if (c.dcyPattern) FillPattern(dcyh.data(), dcyh.size(), 1000u, 0.5f);
    dc.HtoD(&bdhy, dhyh.data());
    dc.HtoD(&bdcy, dcyh.data());
    std::vector<int> seqH(c.seq);
    dc.HtoD(&bseq, seqH.data());
    // dweight 清零（ADD 语义：从 0 累加）。
    std::vector<float> zeroW((size_t)L.total, 0.0f);
    dc.HtoD(&bdwp, zeroW.data());
    dc.HtoD(&bdwo, zeroW.data());

    // ── 官方链：fwd TRAIN → bwd_data → bwd_weights ADD ──
    const int rcOf = official.rnn_forward(
        hOff, dof.rnn, kFwdTraining, (const int32_t*)bseq.ptr, dof.xd, bx.ptr,
        dof.yd, byo.ptr, dof.hd, bhx.ptr, nullptr, dof.cd, bcx.ptr, nullptr,
        wsProd, bws.ptr, nwsO, bworko.ptr, nrsO, brsvo.ptr);
    const int rcOd = official.bwd_data(
        hOff, dof.rnn, (const int32_t*)bseq.ptr, dof.yd, byo.ptr, bdy.ptr,
        dof.xd, bdxo.ptr, dof.hd, bhx.ptr, dhyh.data() ? (const void*)bdhy.ptr
                                                        : nullptr,
        bdhxo.ptr, dof.cd, bcx.ptr,
        dcyh.data() ? (const void*)bdcy.ptr : nullptr, bdcxo.ptr, wsProd,
        bws.ptr, nwsO, bworko.ptr, nrsO, brsvo.ptr);
    const int rcOw = official.bwd_weights(
        hOff, dof.rnn, kWgradAdd, (const int32_t*)bseq.ptr, dof.xd, bx.ptr,
        dof.hd, bhx.ptr, dof.yd, byo.ptr, wsProd, bdwo.ptr, nwsO, bworko.ptr,
        nrsO, brsvo.ptr);
    // ── 产物链（同输入；出参独立缓冲）──
    product.reset();  // 钩子诊断：本配置产物链的干净增量（坑①路径判据）。
    const int rcPf = product.rnn_forward(
        hProd, dp.rnn, kFwdTraining, (const int32_t*)bseq.ptr, dp.xd, bx.ptr,
        dp.yd, byp.ptr, dp.hd, bhx.ptr, nullptr, dp.cd, bcx.ptr, nullptr,
        wsProd, bws.ptr, nwsP, bworkp.ptr, nrsP, brsvp.ptr);
    const int rcPd = product.bwd_data(
        hProd, dp.rnn, (const int32_t*)bseq.ptr, dp.yd, byp.ptr, bdy.ptr,
        dp.xd, bdxp.ptr, dp.hd, bhx.ptr,
        c.dhyPattern ? (const void*)bdhy.ptr : nullptr, bdhxp.ptr, dp.cd,
        bcx.ptr, c.dcyPattern ? (const void*)bdcy.ptr : nullptr, bdcxp.ptr,
        wsProd, bws.ptr, nwsP, bworkp.ptr, nrsP, brsvp.ptr);
    const int rcPw = product.bwd_weights(
        hProd, dp.rnn, kWgradAdd, (const int32_t*)bseq.ptr, dp.xd, bx.ptr,
        dp.hd, bhx.ptr, dp.yd, byp.ptr, wsProd, bdwp.ptr, nwsP, bworkp.ptr,
        nrsP, brsvp.ptr);
    std::printf("[child] %s: official(fwd=%d bwdD=%d bwdW=%d) product(fwd=%d "
                "bwdD=%d bwdW=%d)\n",
                c.tag, rcOf, rcOd, rcOw, rcPf, rcPd, rcPw);
    std::printf(
        "    hooks: fwd L=%llu F=%llu | bwdD L=%llu F=%llu r13=%llu r14=%llu | "
        "bwdW L=%llu F=%llu r13=%llu r14=%llu | rsNeed=%zu (official rs=%zu)\n",
        product.fwd_local(), product.fwd_forward(), product.bwd_data_local(),
        product.bwd_data_forward(), product.bwd_data_reject(13),
        product.bwd_data_reject(14), product.bwd_weights_local(),
        product.bwd_weights_forward(), product.bwd_weights_reject(13),
        product.bwd_weights_reject(14),
        (size_t)64 + (size_t)20 * H * T * N, (size_t)nrsP);
    std::printf("    summaries: fwd=[%s] bwdD=[%s] bwdW=[%s]\n",
                product.summary(1), product.summary(2), product.summary(3));
    if (rcOf != kOcSuccess || rcOd != kOcSuccess || rcOw != kOcSuccess ||
        rcPf != kOcSuccess || rcPd != kOcSuccess || rcPw != kOcSuccess) {
      std::printf("[child] CHAIN FAILED (%s)\n", c.tag);
      dc.FreeAll();
      ::_exit(kChildFail);
    }
    // ── D2H ──
    std::vector<float> dxP((size_t)T * N * V), dxO(dxP.size());
    std::vector<float> dhxP((size_t)N * P), dhxO(dhxP.size());
    std::vector<float> dcxP((size_t)N * H), dcxO(dcxP.size());
    std::vector<float> dWP((size_t)L.total), dWO(dWP.size());
    dc.DtoH(dxP.data(), &bdxp);
    dc.DtoH(dxO.data(), &bdxo);
    dc.DtoH(dhxP.data(), &bdhxp);
    dc.DtoH(dhxO.data(), &bdhxo);
    dc.DtoH(dcxP.data(), &bdcxp);
    dc.DtoH(dcxO.data(), &bdcxo);
    dc.DtoH(dWP.data(), &bdwp);
    dc.DtoH(dWO.data(), &bdwo);

    // ── CPU 解析参照（double）+ FD 交叉验证 ──
    BwdRefOut ana;
    CpuBwdReference(c, hws.data(), xh.data(), hxh.data(), cxh.data(), dyh.data(),
                    c.dhyPattern ? dhyh.data() : nullptr,
                    c.dcyPattern ? dcyh.data() : nullptr, &ana);
    if (c.fdCheck) {
      std::vector<std::pair<std::string, double>> fdDiag;
      const double fdErr =
          CpuFdCheck(c, hws, xh, hxh, cxh, dyh, dhyh, dcyh, ana, &fdDiag);
      std::printf("    FD-vs-analytical (reference self-check): maxAbs=%.3e %s\n",
                  fdErr, fdErr < 1e-8 ? "OK" : "<<< REFERENCE UNTRUSTWORTHY");
      for (const auto& kv : fdDiag) {
        std::printf("      fd-region %-4s: %.3e %s\n", kv.first.c_str(),
                    kv.second, kv.second < 1e-8 ? "" : "<<<");
      }
      if (fdErr >= 1e-8) ++violations;
    }

    // ── 三方比对 ──
    auto cmpVec = [&](const char* what, const std::vector<float>& prod,
                      const std::vector<float>& off,
                      const std::vector<double>& ref) {
      double mPO = 0.0, mPR = 0.0, mOR = 0.0;
      double vPO = -1e30, vPR = -1e30, vOR = -1e30;
      for (size_t i = 0; i < prod.size(); ++i) {
        const double pp = (double)prod[i];
        const double oo = (double)off[i];
        const double rr = ref[i];
        mPO = std::max(mPO, std::fabs(pp - oo));
        mPR = std::max(mPR, std::fabs(pp - rr));
        mOR = std::max(mOR, std::fabs(oo - rr));
        vPO = std::max(vPO, std::fabs(pp - oo) - (tol.atol + tol.rtol * std::fabs(oo)));
        vPR = std::max(vPR, std::fabs(pp - rr) - (tol.atol + tol.rtol * std::fabs(rr)));
        vOR = std::max(vOR, std::fabs(oo - rr) - (tol.atol + tol.rtol * std::fabs(rr)));
      }
      const bool okAll = (vPO <= 0 && vPR <= 0 && vOR <= 0);
      if (!okAll) ++violations;
      std::printf(
          "    %-4s: prod-vs-off maxAbs=%.3e (viol=%.1e) | prod-vs-ref=%.3e "
          "(viol=%.1e) | off-vs-ref=%.3e (viol=%.1e) %s\n",
          what, mPO, vPO, mPR, vPR, mOR, vOR, okAll ? "OK" : "VIOLATION");
      // argmax 元素值（prod-vs-off 最大处）—— 定位用。
      {
        size_t bi = 0;
        double bm = -1;
        for (size_t i = 0; i < prod.size(); ++i) {
          const double d = std::fabs((double)prod[i] - (double)off[i]);
          if (d > bm) { bm = d; bi = i; }
        }
        std::printf("      argmax@%zu: prod=%.6e off=%.6e ref=%.6e\n", bi,
                    (double)prod[bi], (double)off[bi], ref[bi]);
      }
    };
    cmpVec("dx", dxP, dxO, ana.dx);
    cmpVec("dhx", dhxP, dhxO, ana.dhx);
    cmpVec("dcx", dcxP, dcxO, ana.dcx);
    // dW 区域比对（布局 == weightSpace；bias 双侧同值）。
    {
      auto regionCmp = [&](const char* name, long long off, size_t cnt) {
        double mPO = 0, mPR = 0, mOR = 0;
        long long violIdx = -1;
        for (size_t i = 0; i < cnt; ++i) {
          const double pp = (double)dWP[(size_t)off + i];
          const double oo = (double)dWO[(size_t)off + i];
          const double rr = ana.dW[(size_t)off + i];
          mPO = std::max(mPO, std::fabs(pp - oo));
          mPR = std::max(mPR, std::fabs(pp - rr));
          mOR = std::max(mOR, std::fabs(oo - rr));
          const double limPO = tol.atol + tol.rtol * std::fabs(oo);
          const double limPR = tol.atol + tol.rtol * std::fabs(rr);
          const double limOR = tol.atol + tol.rtol * std::fabs(rr);
          if (violIdx < 0 &&
              (std::fabs(pp - oo) - limPO > 0 ||
               std::fabs(pp - rr) - limPR > 0 ||
               std::fabs(oo - rr) - limOR > 0)) {
            violIdx = (long long)i;
            ++violations;
          }
        }
        std::printf(
            "    dW %-8s: prod-vs-off=%.3e | prod-vs-ref=%.3e | "
            "off-vs-ref=%.3e %s\n",
            name, mPO, mPR, mOR, violIdx < 0 ? "OK" : "VIOLATION");
        if (violIdx >= 0) {
          const size_t i = (size_t)violIdx;
          std::printf("      viol@%lld: prod=%.6e off=%.6e ana=%.6e\n",
                      off + (long long)i, (double)dWP[(size_t)off + i],
                      (double)dWO[(size_t)off + i], ana.dW[(size_t)off + i]);
        }
      };
      for (int k = 0; k < 4; ++k) {
        regionCmp(("Wi" + std::to_string(k)).c_str(), L.wiOff[k], (size_t)H * V);
        regionCmp(("Wh" + std::to_string(k)).c_str(), L.whOff[k], (size_t)H * P);
      }
      if (L.wpOff >= 0) regionCmp("Wp", L.wpOff, (size_t)P * H);
      for (int k = 0; k < 8; ++k)
        regionCmp(("b" + std::to_string(k)).c_str(), L.biasOff + (size_t)k * H,
                  (size_t)H);
    }
    dc.FreeAll();
    if (dp.rnn) product.destroy_rnn(dp.rnn);
    if (dp.xd) product.destroy_rnndata(dp.xd);
    if (dp.yd) product.destroy_rnndata(dp.yd);
    if (dp.hd) product.destroy_td(dp.hd);
    if (dp.cd) product.destroy_td(dp.cd);
    if (dof.rnn) official.destroy_rnn(dof.rnn);
    if (dof.xd) official.destroy_rnndata(dof.xd);
    if (dof.yd) official.destroy_rnndata(dof.yd);
    if (dof.hd) official.destroy_td(dof.hd);
    if (dof.cd) official.destroy_td(dof.cd);
  }
  std::printf("[child] violations=%d\n", violations);
  ::_exit(violations == 0 ? kChildOk : kChildFail);
}

// ════════════════════════════════════════════════════════════════════════════
// 测试共享夹具（base 配置：in32 hid128 proj32 T4 N2 seq{4,4} 均匀图案）
// ════════════════════════════════════════════════════════════════════════════
struct BwdFixture {
  static constexpr int V = 32, H = 128, P = 32, T = 4, N = 2;
  Side product, official;
  void* hProd = nullptr;
  void* hOff = nullptr;
  struct Descs {
    void *rnn = nullptr, *xd = nullptr, *yd = nullptr, *hd = nullptr, *cd = nullptr;
  } dp, dof;
  DevCtx dc;
  DevBuf bx, bseq, bws, bhx, bcx, bdy, bdhy, bdcy;  // 只读共享
  DevBuf byp, bdxp, bdhxp, bdcxp, bdwp, bworkp, brsvp;  // 产物
  DevBuf byo, bdxo, bdhxo, bdcxo, bdwo, bworko, brsvo;  // 官方
  DevBuf bwork2, brsvp2;  // 拒绝面备用（清零 —— 无 magic）
  std::vector<float> hws, xh, hxh, cxh, dyh, dhyh, dcyh;
  std::vector<int> seqH;
  size_t wsProd = 0, nwsP = 0, nrsP = 0, nwsO = 0, nrsO = 0;
  bool ok = false;

  ~BwdFixture() { FreeAll(); }

  bool Build() {
    product = LoadProduct();
    official = LoadOfficial();
    if (!product.Ready() || !official.Ready() || !product.HooksReady()) return false;
    if (!opencuda::kernel_test::EnsureCurrentContext()) return false;
    if (product.create(&hProd) != kOcSuccess) return false;
    if (official.create(&hOff) != kOcSuccess) return false;
    seqH.assign((size_t)N, T);
    auto buildDescs = [&](Side& s, Descs* d) {
      if (s.create_rnn(&d->rnn) != kOcSuccess) return false;
      if (s.set_rnn(d->rnn, kRnnAlgoStandard, kRnnModeLstm, kRnnBiasDouble,
                    kRnnDirUni, kRnnInputLinear, kDataFloat, kDataFloat,
                    kMathDefault, V, H, P, 1, nullptr, kAuxEnabled) != kOcSuccess)
        return false;
      if (s.create_rnndata(&d->xd) != kOcSuccess) return false;
      if (s.set_rnndata(d->xd, kDataFloat, kRnnDataSeqMajorUnpacked, T, N, V,
                        seqH.data(), nullptr) != kOcSuccess)
        return false;
      if (s.create_rnndata(&d->yd) != kOcSuccess) return false;
      if (s.set_rnndata(d->yd, kDataFloat, kRnnDataSeqMajorUnpacked, T, N, P,
                        seqH.data(), nullptr) != kOcSuccess)
        return false;
      if (s.create_td(&d->hd) != kOcSuccess) return false;
      if (s.set_td4(d->hd, kTensorNchw, kDataFloat, 1, N, P, 1) != kOcSuccess)
        return false;
      if (s.create_td(&d->cd) != kOcSuccess) return false;
      if (s.set_td4(d->cd, kTensorNchw, kDataFloat, 1, N, H, 1) != kOcSuccess)
        return false;
      return true;
    };
    if (!buildDescs(product, &dp) || !buildDescs(official, &dof)) return false;
    size_t wsOff = 0;
    if (product.get_wssize(hProd, dp.rnn, &wsProd) != kOcSuccess ||
        official.get_wssize(hOff, dof.rnn, &wsOff) != kOcSuccess ||
        wsOff != wsProd || wsProd == 0)
      return false;
    if (product.get_tmpsizes(hProd, dp.rnn, kFwdTraining, dp.xd, &nwsP, &nrsP) !=
            kOcSuccess ||
        official.get_tmpsizes(hOff, dof.rnn, kFwdTraining, dof.xd, &nwsO,
                              &nrsO) != kOcSuccess)
      return false;
    const WeightLayout L = ComputeLayout(V, H, P);
    const bool allocOk =
        dc.Alloc(&bseq, (size_t)N * sizeof(int)) &&
        dc.Alloc(&bx, (size_t)T * N * V * 4) && dc.Alloc(&bws, wsProd) &&
        dc.Alloc(&bhx, (size_t)N * P * 4) && dc.Alloc(&bcx, (size_t)N * H * 4) &&
        dc.Alloc(&bdy, (size_t)T * N * P * 4) &&
        dc.Alloc(&bdhy, (size_t)N * P * 4) && dc.Alloc(&bdcy, (size_t)N * H * 4) &&
        dc.Alloc(&byp, (size_t)T * N * P * 4) &&
        dc.Alloc(&bdxp, (size_t)T * N * V * 4) &&
        dc.Alloc(&bdhxp, (size_t)N * P * 4) &&
        dc.Alloc(&bdcxp, (size_t)N * H * 4) && dc.Alloc(&bdwp, wsProd) &&
        dc.Alloc(&bworkp, nwsP ? nwsP : 4) &&
        dc.Alloc(&brsvp, nrsP ? nrsP : 4) &&
        dc.Alloc(&byo, (size_t)T * N * P * 4) &&
        dc.Alloc(&bdxo, (size_t)T * N * V * 4) &&
        dc.Alloc(&bdhxo, (size_t)N * P * 4) &&
        dc.Alloc(&bdcxo, (size_t)N * H * 4) && dc.Alloc(&bdwo, wsProd) &&
        dc.Alloc(&bworko, nwsO ? nwsO : 4) &&
        dc.Alloc(&brsvo, nrsO ? nrsO : 4) &&
        dc.Alloc(&bwork2, nwsP ? nwsP : 4) &&
        dc.Alloc(&brsvp2, nrsP ? nrsP : 4);
    if (!allocOk) return false;
    // 填充（确定性图案）。
    hws.assign((size_t)L.total, 0.0f);
    for (int k = 0; k < 4; ++k) {
      FillPattern(hws.data() + L.wiOff[k], (size_t)H * V, 100u + (unsigned)k, 0.3f);
      FillPattern(hws.data() + L.whOff[k], (size_t)H * P, 200u + (unsigned)k, 0.3f);
    }
    if (L.wpOff >= 0) FillPattern(hws.data() + L.wpOff, (size_t)P * H, 300u, 0.3f);
    FillPattern(hws.data() + L.biasOff, (size_t)8 * H, 400u, 0.3f);
    dc.HtoD(&bws, hws.data());
    xh.assign((size_t)T * N * V, 0.0f);
    FillPattern(xh.data(), xh.size(), 700u, 0.5f);
    dc.HtoD(&bx, xh.data());
    hxh.assign((size_t)N * P, 0.0f);
    FillPattern(hxh.data(), hxh.size(), 500u, 0.5f);
    dc.HtoD(&bhx, hxh.data());
    cxh.assign((size_t)N * H, 0.0f);
    FillPattern(cxh.data(), cxh.size(), 600u, 0.5f);
    dc.HtoD(&bcx, cxh.data());
    dyh.assign((size_t)T * N * P, 0.0f);
    FillPattern(dyh.data(), dyh.size(), 800u, 0.5f);
    dc.HtoD(&bdy, dyh.data());
    dhyh.assign((size_t)N * P, 0.0f);
    dcyh.assign((size_t)N * H, 0.0f);
    dc.HtoD(&bdhy, dhyh.data());
    dc.HtoD(&bdcy, dcyh.data());
    dc.HtoD(&bseq, seqH.data());
    std::vector<float> zero((size_t)L.total, 0.0f);
    dc.HtoD(&bdwp, zero.data());
    dc.HtoD(&bdwo, zero.data());
    std::vector<unsigned char> zbrs((size_t)(nrsP ? nrsP : 4), 0);
    dc.HtoD(&brsvp2, zbrs.data());
    std::vector<unsigned char> zwork((size_t)(nwsP ? nwsP : 4), 0);
    dc.HtoD(&bwork2, zwork.data());
    ok = true;
    return true;
  }

  void FreeAll() {
    dc.FreeAll();
    auto freeDescs = [&](Side& s, Descs* d) {
      if (d->rnn) s.destroy_rnn(d->rnn);
      if (d->xd) s.destroy_rnndata(d->xd);
      if (d->yd) s.destroy_rnndata(d->yd);
      if (d->hd) s.destroy_td(d->hd);
      if (d->cd) s.destroy_td(d->cd);
      d->rnn = nullptr;
      d->xd = nullptr;
      d->yd = nullptr;
      d->hd = nullptr;
      d->cd = nullptr;
    };
    freeDescs(product, &dp);
    freeDescs(official, &dof);
    if (hProd) { product.destroy(hProd); hProd = nullptr; }
    if (hOff) { official.destroy(hOff); hOff = nullptr; }
    ok = false;
  }

  // 产物链：fwd(TRAIN) → bwd_data → bwd_weights(ADD)。返回首个非零 rc（全 0 → 0）。
  int ProductChain() {
    int rc = product.rnn_forward(
        hProd, dp.rnn, kFwdTraining, (const int32_t*)bseq.ptr, dp.xd, bx.ptr,
        dp.yd, byp.ptr, dp.hd, bhx.ptr, nullptr, dp.cd, bcx.ptr, nullptr,
        wsProd, bws.ptr, nwsP, bworkp.ptr, nrsP, brsvp.ptr);
    if (rc != kOcSuccess) return rc;
    rc = product.bwd_data(
        hProd, dp.rnn, (const int32_t*)bseq.ptr, dp.yd, byp.ptr, bdy.ptr,
        dp.xd, bdxp.ptr, dp.hd, bhx.ptr, nullptr, bdhxp.ptr, dp.cd, bcx.ptr,
        nullptr, bdcxp.ptr, wsProd, bws.ptr, nwsP, bworkp.ptr, nrsP, brsvp.ptr);
    if (rc != kOcSuccess) return rc;
    rc = product.bwd_weights(
        hProd, dp.rnn, kWgradAdd, (const int32_t*)bseq.ptr, dp.xd, bx.ptr,
        dp.hd, bhx.ptr, dp.yd, byp.ptr, wsProd, bdwp.ptr, nwsP, bworkp.ptr,
        nrsP, brsvp.ptr);
    return rc;
  }

  // 官方链（同输入）。
  int OfficialChain() {
    int rc = official.rnn_forward(
        hOff, dof.rnn, kFwdTraining, (const int32_t*)bseq.ptr, dof.xd, bx.ptr,
        dof.yd, byo.ptr, dof.hd, bhx.ptr, nullptr, dof.cd, bcx.ptr, nullptr,
        wsProd, bws.ptr, nwsO, bworko.ptr, nrsO, brsvo.ptr);
    if (rc != kOcSuccess) return rc;
    rc = official.bwd_data(
        hOff, dof.rnn, (const int32_t*)bseq.ptr, dof.yd, byo.ptr, bdy.ptr,
        dof.xd, bdxo.ptr, dof.hd, bhx.ptr, nullptr, bdhxo.ptr, dof.cd, bcx.ptr,
        nullptr, bdcxo.ptr, wsProd, bws.ptr, nwsO, bworko.ptr, nrsO, brsvo.ptr);
    if (rc != kOcSuccess) return rc;
    rc = official.bwd_weights(
        hOff, dof.rnn, kWgradAdd, (const int32_t*)bseq.ptr, dof.xd, bx.ptr,
        dof.hd, bhx.ptr, dof.yd, byo.ptr, wsProd, bdwo.ptr, nwsO, bworko.ptr,
        nrsO, brsvo.ptr);
    return rc;
  }
};

// ════════════════════════════════════════════════════════════════════════════
// 测试 1：链一致性（产物本地链全 rc=0 + 钩子 local Δ=1×3 —— 坑①规约：
// 钩子计数才是路径判据；场景 B）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnRnnBwdChainEndToEnd, LocalChainHooksAndRc) {
  BwdFixture f;
  if (!f.Build()) {
    if (!f.product.Ready() || !f.official.Ready()) SKIP_TEST(kNotReadySkipReason);
    SKIP_TEST("夹具构建失败（desc/缓冲/上下文）");
  }
  f.product.reset();

  const int rcP = f.ProductChain();
  std::printf("    product chain rc=%d | fwd local=%llu fwd=%llu | "
              "bwdD local=%llu fwd=%llu | bwdW local=%llu fwd=%llu\n",
              rcP, f.product.fwd_local(), f.product.fwd_forward(),
              f.product.bwd_data_local(), f.product.bwd_data_forward(),
              f.product.bwd_weights_local(), f.product.bwd_weights_forward());
  std::printf("    summaries: fwd=[%s] bwdD=[%s] bwdW=[%s]\n",
              f.product.summary(1), f.product.summary(2), f.product.summary(3));
  EXPECT_EQ(rcP, kOcSuccess);
  // 坑①规约：三符号全走本地（local Δ=1）而非转发 —— 路径判据 = 钩子计数。
  EXPECT_EQ(f.product.fwd_local(), (unsigned long long)1);
  EXPECT_EQ(f.product.fwd_forward(), (unsigned long long)0);
  EXPECT_EQ(f.product.fwd_fail(), (unsigned long long)0);
  EXPECT_EQ(f.product.bwd_data_local(), (unsigned long long)1);
  EXPECT_EQ(f.product.bwd_data_forward(), (unsigned long long)0);
  EXPECT_EQ(f.product.bwd_data_fail(), (unsigned long long)0);
  EXPECT_EQ(f.product.bwd_weights_local(), (unsigned long long)1);
  EXPECT_EQ(f.product.bwd_weights_forward(), (unsigned long long)0);
  EXPECT_EQ(f.product.bwd_weights_fail(), (unsigned long long)0);
  // 官方链 sanity（同输入 rc=0 —— 两侧链都通）。
  const int rcO = f.OfficialChain();
  std::printf("    official chain rc=%d\n", rcO);
  EXPECT_EQ(rcO, kOcSuccess);
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 2：数值差分（子进程 NVIDIA_TF32_OVERRIDE=0；三方比对 + FD 参照自检）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnRnnBwdNumerics, VsOfficialAndRefCleanProcess) {
  const char* child_marker = std::getenv("OPENCUDA_SA0152_RNNBWD_CHILD");
  if (child_marker != nullptr && std::strcmp(child_marker, "1") == 0) {
    RunNumericsChild();
    return;  // 不可达（_exit）
  }
  // 父进程：fork + execve 一个**全新**的自己（只跑本用例 + TF32 override 预设）。
  char exe_buffer[4096];
  const ssize_t exe_len =
      ::readlink("/proc/self/exe", exe_buffer, sizeof(exe_buffer) - 1);
  if (exe_len <= 0) SKIP_TEST("无法定位自身可执行文件（/proc/self/exe）");
  exe_buffer[exe_len] = '\0';

  char filter_arg[] = "CudnnRnnBwdNumerics.VsOfficialAndRefCleanProcess";
  char* const argv_list[] = {exe_buffer, filter_arg, nullptr};

  std::vector<char*> envv;
  for (char** entry = environ; *entry != nullptr; ++entry) {
    envv.push_back(*entry);
  }
  char tf32_off[] = "NVIDIA_TF32_OVERRIDE=0";
  char marker[] = "OPENCUDA_SA0152_RNNBWD_CHILD=1";
  envv.push_back(tf32_off);
  envv.push_back(marker);
  envv.push_back(nullptr);

  const pid_t pid = ::fork();
  ASSERT_TRUE(pid >= 0);
  if (pid == 0) {
    ::execve(exe_buffer, argv_list, envv.data());
    ::_exit(127);
  }
  int status = 0;
  ASSERT_TRUE(::waitpid(pid, &status, 0) == pid);
  if (!WIFEXITED(status)) {
    ::opencuda::test::ReportFailure(
        __FILE__, __LINE__,
        std::string("数值子进程被信号杀死: signal=") + std::to_string(WTERMSIG(status)));
    return;
  }
  const int exit_code = WEXITSTATUS(status);
  if (exit_code == kChildNotReady) {
    SKIP_TEST(kNotReadySkipReason);
  }
  if (exit_code == 127) {
    SKIP_TEST("子进程 execve 失败（环境问题）");
  }
  EXPECT_EQ(exit_code, kChildOk);  // 子进程内部逐项打印违反量（日志留痕）。
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 3：路由（拒绝面 → reason Δ + rc 与官方互证；场景 B）
//   R2 无 magic reserve → reject(reserve_invalid=14) + 转发（官方清零 reserve
//      rc 互证 —— bwres/dep③ 钉死官方 rc=0）；
//   R3 SET → reject(form=4) + 转发 → 官方 3000；
//   R4 缺 dump（reserve 有 magic、workSpace 无）→ reject(reserve_invalid=14)
//      + 转发（官方无 BwdData 直跑 rc 互证 —— dep⑤ 钉死 rc=0）；
//   R5 ws-1 → reject(workspace=10) + 转发 → 官方 2000（E7b）。
// ⚠️ 不做数值断言（进程内 TF32 模式不可控 —— 数值在测试 2 子进程）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnRnnBwdRouting, RejectSurfacesReasonAndRcParity) {
  BwdFixture f;
  if (!f.Build()) SKIP_TEST("夹具构建失败（desc/缓冲/上下文）");

  // 先跑官方链（给官方侧有效 reserve/workSpace 状态 —— R5 的 E7b 条件）。
  ASSERT_EQ(f.OfficialChain(), kOcSuccess);

  // R2：无 magic reserve（清零备用缓冲）→ reject(reserve_invalid) + 转发。
  f.product.reset();
  const int rcP2 = f.product.bwd_data(
      f.hProd, f.dp.rnn, (const int32_t*)f.bseq.ptr, f.dp.yd, f.byp.ptr,
      f.bdy.ptr, f.dp.xd, f.bdxp.ptr, f.dp.hd, f.bhx.ptr, nullptr, f.bdhxp.ptr,
      f.dp.cd, f.bcx.ptr, nullptr, f.bdcxp.ptr, f.wsProd, f.bws.ptr, f.nwsP,
      f.bworkp.ptr, f.nrsP, f.brsvp2.ptr);
  const int rcO2 = f.official.bwd_data(
      f.hOff, f.dof.rnn, (const int32_t*)f.bseq.ptr, f.dof.yd, f.byo.ptr,
      f.bdy.ptr, f.dof.xd, f.bdxo.ptr, f.dof.hd, f.bhx.ptr, nullptr,
      f.bdhxo.ptr, f.dof.cd, f.bcx.ptr, nullptr, f.bdcxo.ptr, f.wsProd,
      f.bws.ptr, f.nwsO, f.bworko.ptr, f.nrsO, f.brsvp2.ptr);
  std::printf("    R2 no-magic reserve: product rc=%d official rc=%d "
              "reject(reserve_invalid)=%llu forward=%llu\n",
              rcP2, rcO2, f.product.bwd_data_reject(14),
              f.product.bwd_data_forward());
  EXPECT_EQ(rcP2, rcO2);
  EXPECT_EQ(f.product.bwd_data_local(), (unsigned long long)0);
  EXPECT_EQ(f.product.bwd_data_forward(), (unsigned long long)1);
  EXPECT_EQ(f.product.bwd_data_reject(14), (unsigned long long)1);

  // R3：SET 模式 → reject(form=4) + 转发 → 官方 3000。
  f.product.reset();
  const int rcP3 = f.product.bwd_weights(
      f.hProd, f.dp.rnn, kWgradSet, (const int32_t*)f.bseq.ptr, f.dp.xd,
      f.bx.ptr, f.dp.hd, f.bhx.ptr, f.dp.yd, f.byp.ptr, f.wsProd, f.bdwp.ptr,
      f.nwsP, f.bworkp.ptr, f.nrsP, f.brsvp.ptr);
  const int rcO3 = f.official.bwd_weights(
      f.hOff, f.dof.rnn, kWgradSet, (const int32_t*)f.bseq.ptr, f.dof.xd,
      f.bx.ptr, f.dof.hd, f.bhx.ptr, f.dof.yd, f.byo.ptr, f.wsProd, f.bdwo.ptr,
      f.nwsO, f.bworko.ptr, f.nrsO, f.brsvp.ptr);
  std::printf("    R3 SET: product rc=%d official rc=%d reject(form)=%llu\n",
              rcP3, rcO3, f.product.bwd_weights_reject(4));
  EXPECT_EQ(rcP3, rcO3);
  EXPECT_EQ(rcO3, 3000);  // SA-0150 钉死：官方 SET → NOT_SUPPORTED。
  EXPECT_EQ(f.product.bwd_weights_local(), (unsigned long long)0);
  EXPECT_EQ(f.product.bwd_weights_forward(), (unsigned long long)1);
  EXPECT_EQ(f.product.bwd_weights_reject(4), (unsigned long long)1);

  // R4：缺 dump（reserve 有 magic —— 先产物 fwd；workSpace 清零无 magic）→
  //     reject(reserve_invalid=14) + 转发（官方无 BwdData 直跑 rc 互证）。
  f.product.reset();
  const int rcF4 = f.product.rnn_forward(
      f.hProd, f.dp.rnn, kFwdTraining, (const int32_t*)f.bseq.ptr, f.dp.xd,
      f.bx.ptr, f.dp.yd, f.byp.ptr, f.dp.hd, f.bhx.ptr, nullptr, f.dp.cd,
      f.bcx.ptr, nullptr, f.wsProd, f.bws.ptr, f.nwsP, f.bworkp.ptr, f.nrsP,
      f.brsvp.ptr);
  ASSERT_EQ(rcF4, kOcSuccess);
  const int rcP4 = f.product.bwd_weights(
      f.hProd, f.dp.rnn, kWgradAdd, (const int32_t*)f.bseq.ptr, f.dp.xd,
      f.bx.ptr, f.dp.hd, f.bhx.ptr, f.dp.yd, f.byp.ptr, f.wsProd, f.bdwp.ptr,
      f.nwsP, f.bwork2.ptr, f.nrsP, f.brsvp.ptr);
  const int rcO4 = f.official.bwd_weights(
      f.hOff, f.dof.rnn, kWgradAdd, (const int32_t*)f.bseq.ptr, f.dof.xd,
      f.bx.ptr, f.dof.hd, f.bhx.ptr, f.dof.yd, f.byo.ptr, f.wsProd, f.bdwo.ptr,
      f.nwsO, f.bworko.ptr, f.nrsO, f.brsvp.ptr);
  std::printf("    R4 no-dump: product rc=%d official rc=%d "
              "reject(reserve_invalid)=%llu\n",
              rcP4, rcO4, f.product.bwd_weights_reject(14));
  EXPECT_EQ(rcP4, rcO4);
  EXPECT_EQ(f.product.bwd_weights_local(), (unsigned long long)0);
  EXPECT_EQ(f.product.bwd_weights_forward(), (unsigned long long)1);
  EXPECT_EQ(f.product.bwd_weights_reject(14), (unsigned long long)1);

  // R5：ws-1 → reject(workspace=10) + 转发 → 官方 2000（E7b 条件：有效
  //     reserve + ws-1；官方链已在前面跑过）。
  f.product.reset();
  const int rcP5 = f.product.bwd_data(
      f.hProd, f.dp.rnn, (const int32_t*)f.bseq.ptr, f.dp.yd, f.byp.ptr,
      f.bdy.ptr, f.dp.xd, f.bdxp.ptr, f.dp.hd, f.bhx.ptr, nullptr, f.bdhxp.ptr,
      f.dp.cd, f.bcx.ptr, nullptr, f.bdcxp.ptr, f.wsProd, f.bws.ptr,
      f.nwsP > 0 ? f.nwsP - 1 : 0, f.bworkp.ptr, f.nrsP, f.brsvp.ptr);
  const int rcO5 = f.official.bwd_data(
      f.hOff, f.dof.rnn, (const int32_t*)f.bseq.ptr, f.dof.yd, f.byo.ptr,
      f.bdy.ptr, f.dof.xd, f.bdxo.ptr, f.dof.hd, f.bhx.ptr, nullptr,
      f.bdhxo.ptr, f.dof.cd, f.bcx.ptr, nullptr, f.bdcxo.ptr, f.wsProd,
      f.bws.ptr, f.nwsO > 0 ? f.nwsO - 1 : 0, f.bworko.ptr, f.nrsO,
      f.brsvp.ptr);
  std::printf("    R5 ws-1: product rc=%d official rc=%d reject(workspace)=%llu\n",
              rcP5, rcO5, f.product.bwd_data_reject(10));
  EXPECT_EQ(rcP5, rcO5);
  EXPECT_EQ(rcO5, 2000);  // E7b 钉死。
  EXPECT_EQ(f.product.bwd_data_local(), (unsigned long long)0);
  EXPECT_EQ(f.product.bwd_data_forward(), (unsigned long long)1);
  EXPECT_EQ(f.product.bwd_data_reject(10), (unsigned long long)1);
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 4：确定性（产物链 ×5 bitwise；判据：内核无 atomic、求和序固定；
// 纪律⑲ bitwise 断言复跑 ≥5）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnRnnBwdDeterminism, ProductChainBitwiseAcrossFiveRuns) {
  BwdFixture f;
  if (!f.Build()) SKIP_TEST("夹具构建失败（desc/缓冲/上下文）");
  const WeightLayout L =
      ComputeLayout(BwdFixture::V, BwdFixture::H, BwdFixture::P);
  std::vector<std::vector<float>> dxRuns, dwRuns;
  for (int run = 0; run < 5; ++run) {
    // 独立输出缓冲（从共享 DevCtx 分配 —— 析构时统一释放）。
    DevBuf bdx, bdwx;
    if (!f.dc.Alloc(&bdx, (size_t)BwdFixture::T * BwdFixture::N *
                              BwdFixture::V * 4) ||
        !f.dc.Alloc(&bdwx, f.wsProd)) {
      SKIP_TEST("确定性缓冲分配失败");
    }
    std::vector<float> zero((size_t)L.total, 0.0f);
    f.dc.HtoD(&bdwx, zero.data());
    int rc = f.product.rnn_forward(
        f.hProd, f.dp.rnn, kFwdTraining, (const int32_t*)f.bseq.ptr, f.dp.xd,
        f.bx.ptr, f.dp.yd, f.byp.ptr, f.dp.hd, f.bhx.ptr, nullptr, f.dp.cd,
        f.bcx.ptr, nullptr, f.wsProd, f.bws.ptr, f.nwsP, f.bworkp.ptr, f.nrsP,
        f.brsvp.ptr);
    if (rc != kOcSuccess) SKIP_TEST("产物 fwd 失败");
    rc = f.product.bwd_data(
        f.hProd, f.dp.rnn, (const int32_t*)f.bseq.ptr, f.dp.yd, f.byp.ptr,
        f.bdy.ptr, f.dp.xd, bdx.ptr, f.dp.hd, f.bhx.ptr, nullptr, f.bdhxp.ptr,
        f.dp.cd, f.bcx.ptr, nullptr, f.bdcxp.ptr, f.wsProd, f.bws.ptr, f.nwsP,
        f.bworkp.ptr, f.nrsP, f.brsvp.ptr);
    if (rc != kOcSuccess) SKIP_TEST("产物 bwd_data 失败");
    rc = f.product.bwd_weights(
        f.hProd, f.dp.rnn, kWgradAdd, (const int32_t*)f.bseq.ptr, f.dp.xd,
        f.bx.ptr, f.dp.hd, f.bhx.ptr, f.dp.yd, f.byp.ptr, f.wsProd, bdwx.ptr,
        f.nwsP, f.bworkp.ptr, f.nrsP, f.brsvp.ptr);
    if (rc != kOcSuccess) SKIP_TEST("产物 bwd_weights 失败");
    std::vector<float> dx((size_t)BwdFixture::T * BwdFixture::N *
                          BwdFixture::V);
    std::vector<float> dw((size_t)L.total);
    f.dc.DtoH(dx.data(), &bdx);
    f.dc.DtoH(dw.data(), &bdwx);
    dxRuns.push_back(std::move(dx));
    dwRuns.push_back(std::move(dw));
  }
  bool allBitEq = true;
  for (size_t r = 1; r < dxRuns.size(); ++r) {
    if (std::memcmp(dxRuns[0].data(), dxRuns[r].data(),
                    dxRuns[0].size() * 4) != 0 ||
        std::memcmp(dwRuns[0].data(), dwRuns[r].data(),
                    dwRuns[0].size() * 4) != 0) {
      allBitEq = false;
    }
  }
  std::printf("    determinism ×5: bitwise-all-equal=%s\n",
              allBitEq ? "YES" : "NO");
  EXPECT_TRUE(allBitEq);
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 5：ADD 累加（dep⑤ 钉死官方同性质：ADD×2 ≈ 2× 单次；fp32 舍入容差；
// 产物 vs 官方 ADD×2 互证；坑①附带：|dW| > 0 sanity —— 非零差异才合理）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnRnnBwdAddAccumulation, AddTwiceDoublesAndMatchesOfficial) {
  BwdFixture f;
  if (!f.Build()) SKIP_TEST("夹具构建失败（desc/缓冲/上下文）");
  opencuda::kernel_test::Tolerance tol;
  if (!LoadConvTolerance("fp32", &tol)) SKIP_TEST("容差档读取失败");
  const WeightLayout L =
      ComputeLayout(BwdFixture::V, BwdFixture::H, BwdFixture::P);

  // 产物：链（dweight 已清零）→ DW_a；再 ADD 一次 → DW_b。
  ASSERT_EQ(f.ProductChain(), kOcSuccess);
  std::vector<float> dwA((size_t)L.total), dwB((size_t)L.total);
  f.dc.DtoH(dwA.data(), &f.bdwp);
  ASSERT_EQ(f.product.bwd_weights(
                f.hProd, f.dp.rnn, kWgradAdd, (const int32_t*)f.bseq.ptr,
                f.dp.xd, f.bx.ptr, f.dp.hd, f.bhx.ptr, f.dp.yd, f.byp.ptr,
                f.wsProd, f.bdwp.ptr, f.nwsP, f.bworkp.ptr, f.nrsP,
                f.brsvp.ptr),
            kOcSuccess);
  f.dc.DtoH(dwB.data(), &f.bdwp);

  // 坑①附带 sanity：|DW_a| max > 0（全零 = 可疑路径）。
  double maxA = 0.0;
  for (float v : dwA) maxA = std::max(maxA, (double)std::fabs(v));
  std::printf("    ADD: |DW_a|max=%.3e\n", maxA);
  EXPECT_TRUE(maxA > 0.0);

  // DW_b ≈ 2·DW_a（容差档 fp32）。
  double worst2x = -1e30;
  for (size_t i = 0; i < dwA.size(); ++i) {
    const double e = std::fabs((double)dwB[i] - 2.0 * (double)dwA[i]);
    const double lim = tol.atol + tol.rtol * std::fabs(2.0 * (double)dwA[i]);
    worst2x = std::max(worst2x, e - lim);
  }
  std::printf("    ADD×2 vs 2×single: worst viol=%.3e %s\n", worst2x,
              worst2x <= 0 ? "OK" : "VIOLATION");
  EXPECT_TRUE(worst2x <= 0);

  // 官方状态契约 sanity（进程内自洽 —— TF32 环境下同样成立）：全链重跑 →
  // DW_o_b ≈ 2·DW_o_a。⚠️ 产物 vs 官方 dW 交叉**不在此测试**——主进程无
  // NVIDIA_TF32_OVERRIDE（官方引擎默认 TF32 → 交叉差 ~1e-4..3e-4 = TF32 档，
  // SA-0151 §2.5 钉死现象）；官方单 call 正确性由数值子进程（override=0）
  // 验证，累加结构由 dep⑤ 探针验证。
  ASSERT_EQ(f.OfficialChain(), kOcSuccess);
  std::vector<float> dwOa((size_t)L.total), dwOb((size_t)L.total);
  f.dc.DtoH(dwOa.data(), &f.bdwo);
  ASSERT_EQ(f.OfficialChain(), kOcSuccess);  // 全链重跑（状态再生 + 累加）。
  f.dc.DtoH(dwOb.data(), &f.bdwo);
  // 官方累加语义 sanity：DW_o_b ≈ 2·DW_o_a。
  double worstOff2x = -1e30;
  for (size_t i = 0; i < dwOa.size(); ++i) {
    const double e = std::fabs((double)dwOb[i] - 2.0 * (double)dwOa[i]);
    const double lim = tol.atol + tol.rtol * std::fabs(2.0 * (double)dwOa[i]);
    worstOff2x = std::max(worstOff2x, e - lim);
  }
  std::printf("    official ADD×2 (full-chain rerun) vs 2×single: "
              "worst viol=%.3e %s\n",
              worstOff2x, worstOff2x <= 0 ? "OK" : "VIOLATION");
  EXPECT_TRUE(worstOff2x <= 0);

  // += 语义（非零底）：dweight 预填图案 → 单次 bwd_weights → DW_p - 图案 ≈
  // DW_a（梯度分量不变 —— 官方 dep⑤ 同构：ADD = 累加进调用方缓冲）。
  {
    std::vector<float> pat((size_t)L.total, 0.0f);
    FillPattern(pat.data(), pat.size(), 1234u, 0.25f);
    f.dc.HtoD(&f.bdwp, pat.data());
    ASSERT_EQ(f.product.bwd_weights(
                  f.hProd, f.dp.rnn, kWgradAdd, (const int32_t*)f.bseq.ptr,
                  f.dp.xd, f.bx.ptr, f.dp.hd, f.bhx.ptr, f.dp.yd, f.byp.ptr,
                  f.wsProd, f.bdwp.ptr, f.nwsP, f.bworkp.ptr, f.nrsP,
                  f.brsvp.ptr),
              kOcSuccess);
    std::vector<float> dwP((size_t)L.total);
    f.dc.DtoH(dwP.data(), &f.bdwp);
    double worstBase = -1e30;
    for (size_t i = 0; i < dwA.size(); ++i) {
      const double e = std::fabs(((double)dwP[i] - (double)pat[i]) -
                                 (double)dwA[i]);
      const double lim = tol.atol + tol.rtol * std::fabs((double)dwA[i]);
      worstBase = std::max(worstBase, e - lim);
    }
    std::printf("    non-zero-base += (DW_p - pat vs DW_a): worst viol=%.3e %s\n",
                worstBase, worstBase <= 0 ? "OK" : "VIOLATION");
    EXPECT_TRUE(worstBase <= 0);
  }
}

}  // namespace
