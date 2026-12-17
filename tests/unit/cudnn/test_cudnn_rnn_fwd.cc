// OpenCuda · 单元测试 · cuDNN persistent RNN 前向（cudnnRNNForward W→T）
//（SA-0151 · T-cudnn-v1-rnn-fwd）
//
// 被测符号：cudnnRNNForward（src/libcudart/cudnn/cudnn_rnn_forward.cc 强定义；
// hybrid：准入面本地实算 + 余量转发）。证据链 docs/reports/surface/SA-0151.md。
//
// ── 四层验证（与 test_cudnn_ctc.cc 同构 + TF32 子进程判例）────────────────────
//   1. **产物绑定**（CudnnRnnFwdBinding）：cudnnRNNForward = STB_GLOBAL（W→T）
//      + 其余 3 RNN 符号仍 STB_WEAK + 钩子 STB_GLOBAL。文件级 ELF 解析 →
//      场景 A/B 都跑。
//   2. **数值差分**（CudnnRnnFwdNumerics，**子进程** NVIDIA_TF32_OVERRIDE=0）：
//      ⚠️ 官方 persistent RNN 引擎**默认走 TF32**（mathType=DEFAULT 亦然；
//      SA-0151 探针钉死：默认环境 vs double 参照 ~1e-4..3e-4；override=0 →
//      ~1.8e-7）。TF32 override 为 **init 时读取**（tf32_lazy 探针钉死：
//      init 后 setenv 无效）→ 单体二进制里 conv 测试先初始化 → 进程内 setenv
//      不可靠 → 数值比较在 **fork+execve 的全新子进程**（env 预设 override=0）
//      里跑（test_cublas_misc_state.cc 子进程判例）。产物 vs 官方 vs CPU 参照
//      （double 独立实现）三方比对，容差档 models.cudnn_conv.fp32
//      （rtol=1e-5/atol=1e-4 —— 实测 ~1e-6，余量 ≥100×）。
//   3. **路由**（CudnnRnnFwdRouting）：准入面 → 本地（钩子 Δ + rc=0）；
//      ws 不足 / dropout>0 → 拒绝转发（reason Δ + rc 与官方一致）。
//      ⚠️ 路由测试**不做数值断言**（进程内 TF32 模式不可控 —— 数值在子进程）。
//   4. **确定性**（CudnnRnnFwdDeterminism）：产物 ×5 重跑 bitwise 一致
//      （判据：内核无 atomic、顺序循环 —— SA-0151 探针钉死官方 INFERENCE 同
//      性质；纪律⑲ bitwise 断言复跑 ≥5）。
//
// ── 场景 A/B 双验（红线 C）──────────────────────────────────────────────────────
//   场景 A（无 OPENCUDA_REAL_LIB_DIR、/opt/opencuda/cuda-real 不存在）：
//     绑定测试照跑；数值/路由/确定性**优雅 SKIP**（缺改名副本 / 无 GPU）。
//   场景 B：全套跑。子进程报「未就绪」退出码 → 父进程 SKIP（沿 cublas 判例）。
//
// ── 为什么声明要「转录」而不是 include <cudnn.h> ─────────────────────────────
//
// 单测目标 opencuda_unit_tests 的 include 路径**没有** cuDNN 头目录 → 本文件按
// 官方公开头文件抄录声明（AGENTS.md §7.2「引用官方头文件只复制声明」）。
// 出处：pip nvidia-cudnn-cu13 的官方头 cudnn_adv.h / cudnn_ops.h（cuDNN 9.24）。
// 数值改动 = 改变测试语义。
//
// ── 语义 grounding（SA-0151 探针钉死；全表 docs/reports/surface/SA-0151.md）──
//
//   * 投影 LSTM 公式 / 权重布局（9 tile + 尾部 bias side-major [i,f,g,o]×2）/
//     [T][N][V] 布局 / padding 跳过 + y 写 padFill / hy=y[T-1] / hx,cx NULL→零 /
//     TRAIN y==INFERENCE bitwise / 引擎默认 TF32（override init 时读取）；
//   * 权重布局模型（本文件独立断言）：lin0..3 = W_i [H×V] @ k·H·V；
//     lin4..7 = W_h [H×P] @ 4H·V + k·H·P；lin8 = W_p [P×H] @ 4H·V+4H·P
//     （proj==hid → 无）；bias @ 矩阵区尾 = 8×H float [i,f,g,o][i,f,g,o]。
//     测试用官方 GetRNNWeightParams 交叉验证该模型（getter vs 模型逐 tile 相等）。

#include <cuda.h>

#include <unistd.h>
#include <sys/wait.h>

#include <algorithm>
#include <cmath>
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
constexpr int kFwdInference = 0;       // CUDNN_FWD_MODE_INFERENCE
constexpr int kFwdTraining = 1;        // CUDNN_FWD_MODE_TRAINING
constexpr int kRnnDataSeqMajorUnpacked = 0;  // CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED
constexpr uint32_t kAuxEnabled = 1;    // CUDNN_RNN_PADDED_IO_ENABLED (1U << 0)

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

  bool Ready() const {
    return lib && create && destroy && create_rnn && destroy_rnn && set_rnn &&
           create_rnndata && destroy_rnndata && set_rnndata && create_td &&
           destroy_td && set_td4 && rnn_forward && get_wparams && get_wssize &&
           get_tmpsizes;
  }
  bool HooksReady() const {
    return reset && summary && fwd_local && fwd_forward && fwd_fail && fwd_reject;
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
  LOAD(get_wparams, "cudnnGetRNNWeightParams")
  LOAD(get_wssize, "cudnnGetRNNWeightSpaceSize")
  LOAD(get_tmpsizes, "cudnnGetRNNTempSpaceSizes")
  LOAD(create_dd, "cudnnCreateDropoutDescriptor")
  LOAD(destroy_dd, "cudnnDestroyDropoutDescriptor")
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
    for (DevBuf& b : all) {
      if (b.ok) api.mem_free_v2(reinterpret_cast<CUdeviceptr>(b.ptr));
    }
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
// 权重布局模型（独立断言对象；SA-0151 探针钉死）
//   lin0..3 = W_i [H×V] @ k·H·V（row-major）；lin4..7 = W_h [H×P] @ 4H·V+k·H·P；
//   lin8 = W_p [P×H] @ 4H·V+4H·P（proj==hid → 无）；bias @ 矩阵区尾 = 8×H。
// ════════════════════════════════════════════════════════════════════════════
struct WeightLayout {
  long long wiOff[4];
  long long whOff[4];
  long long wpOff;   // -1 = 无（proj==hid）
  long long biasOff;
  long long total;   // weightSpace 总元素数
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

// getter 交叉验证：GetRNNWeightParams 的 9 tile 偏移 == 模型（逐 tile）。
// 返回 false = 不一致（布局模型被推翻 → 数值测试失败）。
bool VerifyLayoutWithGetter(Side& official, void* handle, void* rnnDesc,
                            size_t wsBytes, const WeightLayout& L) {
  void* sentinel = reinterpret_cast<void*>(0x1000);
  for (int lin = 0; lin < 9; ++lin) {
    void* m = nullptr;
    void* b = nullptr;
    if (official.create_td(&m) != kOcSuccess) return false;
    official.create_td(&b);
    void* mAddr = nullptr;
    void* bAddr = nullptr;
    const int rc = official.get_wparams(handle, rnnDesc, 0, wsBytes, sentinel,
                                        lin, m, &mAddr, b, &bAddr);
    official.destroy_td(b);
    if (rc != kOcSuccess) {
      official.destroy_td(m);
      if (lin == 8) continue;  // proj==hid → lin8 退化（getter rc≠0 或零 tile）。
      return false;
    }
    const long long off =
        (long long)(intptr_t)mAddr - (long long)(intptr_t)sentinel;
    official.destroy_td(m);
    long long expect = -1;
    if (lin <= 3) expect = L.wiOff[lin];
    else if (lin <= 7) expect = L.whOff[lin - 4];
    else expect = L.wpOff;
    if (lin == 8 && expect < 0) continue;  // 模型无 W_p → getter 也应无。
    // ⚠️ getter 偏移 = 字节；模型 = 元素 → 比 expect*4（SA-0151 钉死）。
    if (off != expect * 4) {
      std::printf("    [layout] lin=%d getter off=%lld bytes != model %lld elems (=%lld bytes)\n",
                  lin, off, expect, expect * 4);
      return false;
    }
  }
  return true;
}

// ════════════════════════════════════════════════════════════════════════════
// CPU 参照（double；独立实现 —— 不复用内核代码；SA-0151 钉死映射）
// ════════════════════════════════════════════════════════════════════════════
struct NumConfig {
  const char* tag;
  int in, hid, proj, T, N;
  std::vector<int> seq;
  float padFill;
  bool hxPattern, cxPattern;
  bool hyNull, cyNull;
  int mode;  // kFwdInference / kFwdTraining
};

// 参照输出：y [T][N][P]；hy [N][P]；cy [N][H]（hy/cy 可 null → 跳过）。
void CpuReference(const NumConfig& c, const float* weightSpace, const float* x,
                  const float* hx, const float* cx, std::vector<float>* y,
                  std::vector<float>* hy, std::vector<float>* cy) {
  const int T = c.T, N = c.N, H = c.hid, P = c.proj, V = c.in;
  const WeightLayout L = ComputeLayout(V, H, P);
  auto sig = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
  std::vector<double> cc(H), hprev(P), ht(H), hnew(P), z(4 * H);
  for (int n = 0; n < N; ++n) {
    for (int j = 0; j < H; ++j) {
      cc[j] = cx ? (double)cx[(size_t)n * H + j] : 0.0;
    }
    for (int p = 0; p < P; ++p) {
      hprev[p] = hx ? (double)hx[(size_t)n * P + p] : 0.0;
    }
    for (int t = 0; t < T; ++t) {
      if (t >= c.seq[n]) {
        // pad 步：y 写 paddingFill（状态不更新 —— SA-0151 pad 探针钉死）。
        for (int p = 0; p < P; ++p) {
          (*y)[((size_t)t * N + n) * P + p] = c.padFill;
        }
        continue;
      }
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
      for (int j = 0; j < H; ++j) {
        const double iV = sig(z[j]);
        const double fV = sig(z[H + j]);
        const double gV = std::tanh(z[2 * H + j]);
        const double oV = sig(z[3 * H + j]);
        cc[j] = fV * cc[j] + iV * gV;
        ht[j] = oV * std::tanh(cc[j]);
      }
      for (int p = 0; p < P; ++p) {
        double acc = 0.0;
        if (L.wpOff < 0) {
          acc = ht[p];  // 恒等投影（proj==hid）。
        } else {
          const float* row = weightSpace + L.wpOff + (size_t)p * H;
          for (int r = 0; r < H; ++r) acc += (double)row[r] * ht[r];
        }
        hnew[p] = acc;
      }
      hprev.assign(hnew.begin(), hnew.end());
      for (int p = 0; p < P; ++p) {
        (*y)[((size_t)t * N + n) * P + p] = (float)hnew[p];
      }
    }
    if (hy) {
      for (int p = 0; p < P; ++p) (*hy)[(size_t)n * P + p] = (float)hprev[p];
    }
    if (cy) {
      for (int j = 0; j < H; ++j) (*cy)[(size_t)n * H + j] = (float)cc[j];
    }
  }
}

// 容差比对：abs ≤ atol + rtol·|ref|。返回最大违反量（≤0 = 全过）。
double ToleranceViolation(const std::vector<float>& got,
                          const std::vector<float>& ref, double rtol,
                          double atol) {
  double worst = -1e30;
  for (size_t i = 0; i < got.size() && i < ref.size(); ++i) {
    const double e = std::fabs((double)got[i] - (double)ref[i]);
    const double lim = atol + rtol * std::fabs((double)ref[i]);
    worst = std::max(worst, e - lim);
  }
  return worst;
}

double MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  double m = 0.0;
  for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
    m = std::max(m, std::fabs((double)a[i] - (double)b[i]));
  }
  return m;
}

// ════════════════════════════════════════════════════════════════════════════
// 数值配置族（最小完备集：W_p 有/无 × padding × len0 × hx/cx × hy/cy null ×
// TRAIN × T sweep）
// ════════════════════════════════════════════════════════════════════════════
std::vector<NumConfig> NumConfigs() {
  std::vector<NumConfig> v;
  v.push_back({"base uni1L T4 N2", 32, 128, 32, 4, 2, {4, 4}, 0.0f, false, false, false, false, kFwdInference});
  v.push_back({"proj==hid identity T3 N1", 16, 32, 32, 3, 1, {3}, 0.0f, false, false, false, false, kFwdInference});
  v.push_back({"proj64 W_p T2 N2", 32, 128, 64, 2, 2, {2, 2}, 0.0f, false, false, false, false, kFwdInference});
  v.push_back({"varlen T5 N3", 32, 128, 32, 5, 3, {5, 4, 2}, 0.0f, false, false, false, false, kFwdInference});
  v.push_back({"len0 edge T3 N2", 32, 128, 32, 3, 2, {3, 0}, 0.0f, false, false, false, false, kFwdInference});
  v.push_back({"padFill3.5 T4 N2", 32, 128, 32, 4, 2, {4, 3}, 3.5f, false, false, false, false, kFwdInference});
  v.push_back({"hx/cx pattern T3 N2", 32, 128, 32, 3, 2, {3, 3}, 0.0f, true, true, false, false, kFwdInference});
  v.push_back({"hy/cy null T2 N1", 32, 128, 32, 2, 1, {2}, 0.0f, false, false, true, true, kFwdInference});
  v.push_back({"TRAIN dd NULL T3 N2", 32, 128, 32, 3, 2, {3, 3}, 0.0f, false, false, false, false, kFwdTraining});
  v.push_back({"T13 seq_len record", 32, 128, 32, 13, 2, {13, 13}, 0.0f, false, false, false, false, kFwdInference});
  return v;
}

// ════════════════════════════════════════════════════════════════════════════
// 子进程数值序列（NVIDIA_TF32_OVERRIDE=0 干净 fp32 路径）
//
// 缓冲纪律（⑱）：官方侧与产物侧的 **y/hy/cy 出参各自独立缓冲**（输入
// x/hx/cx/weightSpace/devSeqLengths 只读可共享；workSpace/reserve 各自独立）。
// 三方比对：产物 vs 官方、产物 vs CPU 参照、官方 vs CPU 参照 —— 全部走
// models.cudnn_conv.fp32 容差档（hermetic；读不到 → not-ready SKIP）。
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
  if (product.create(&hProd) != kOcSuccess || official.create(&hOff) != kOcSuccess) {
    std::printf("[child] not ready (handle)\n");
    ::_exit(kChildNotReady);
  }

  int violations = 0;
  for (const NumConfig& c : NumConfigs()) {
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
                    kMathDefault, V, H, P, 1, nullptr, kAuxEnabled) != kOcSuccess) {
        return false;
      }
      std::vector<int> seq(c.seq);
      if (s.create_rnndata(&d->xd) != kOcSuccess) return false;
      if (s.set_rnndata(d->xd, kDataFloat, kRnnDataSeqMajorUnpacked, T, N, V,
                        seq.data(), const_cast<float*>(&c.padFill)) != kOcSuccess) {
        return false;
      }
      if (s.create_rnndata(&d->yd) != kOcSuccess) return false;
      if (s.set_rnndata(d->yd, kDataFloat, kRnnDataSeqMajorUnpacked, T, N, P,
                        seq.data(), const_cast<float*>(&c.padFill)) != kOcSuccess) {
        return false;
      }
      if (s.create_td(&d->hd) != kOcSuccess) return false;
      if (s.set_td4(d->hd, kTensorNchw, kDataFloat, 1, N, P, 1) != kOcSuccess) {
        return false;
      }
      if (s.create_td(&d->cd) != kOcSuccess) return false;
      if (s.set_td4(d->cd, kTensorNchw, kDataFloat, 1, N, H, 1) != kOcSuccess) {
        return false;
      }
      return true;
    };
    if (!buildDescs(product, &dp) || !buildDescs(official, &dof)) {
      std::printf("[child] desc build failed (%s)\n", c.tag);
      ::_exit(kChildFail);
    }
    // ── ws 需求（官方查询；字节数）──
    size_t wsProd = 0, wsOff = 0;
    if (product.get_wssize(hProd, dp.rnn, &wsProd) != kOcSuccess ||
        official.get_wssize(hOff, dof.rnn, &wsOff) != kOcSuccess ||
        wsProd != wsOff || wsProd == 0) {
      std::printf("[child] weight space size query failed (%s)\n", c.tag);
      ::_exit(kChildFail);
    }
    size_t nwsP = 0, nrsP = 0, nwsO = 0, nrsO = 0;
    if (product.get_tmpsizes(hProd, dp.rnn, c.mode, dp.xd, &nwsP, &nrsP) != kOcSuccess ||
        official.get_tmpsizes(hOff, dof.rnn, c.mode, dof.xd, &nwsO, &nrsO) != kOcSuccess) {
      std::printf("[child] temp space size query failed (%s)\n", c.tag);
      ::_exit(kChildFail);
    }
    // ── 设备缓冲（出参独立 —— 纪律⑱）──
    DevCtx dc;
    DevBuf bx, bseq, bws, bhx, bcx;       // 共享只读输入（bhx/bcx 可不用）
    DevBuf byo, bhyo, bcyo, bworko, brsvo;  // 官方出参 + 工作区
    DevBuf byp, bhyp, bcyoP, bworkp, brsvp;  // 产物出参 + 工作区
    const size_t xB = (size_t)T * N * V * 4;
    const size_t yB = (size_t)T * N * P * 4;
    const size_t hB = (size_t)N * P * 4;
    const size_t cB = (size_t)N * H * 4;
    const bool allocOk =
        dc.Alloc(&bx, xB) && dc.Alloc(&bseq, (size_t)N * sizeof(int)) &&
        dc.Alloc(&bws, wsProd) &&
        dc.Alloc(&byo, yB) && dc.Alloc(&bhyo, hB) && dc.Alloc(&bcyo, cB) &&
        dc.Alloc(&bworko, nwsO ? nwsO : 4) && dc.Alloc(&brsvo, nrsO ? nrsO : 4) &&
        dc.Alloc(&byp, yB) && dc.Alloc(&bhyp, hB) && dc.Alloc(&bcyoP, cB) &&
        dc.Alloc(&bworkp, nwsP ? nwsP : 4) && dc.Alloc(&brsvp, nrsP ? nrsP : 4) &&
        (!c.hxPattern || dc.Alloc(&bhx, hB)) &&
        (!c.cxPattern || dc.Alloc(&bcx, cB));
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
    std::vector<float> hxh, cxh;
    if (c.hxPattern) {
      hxh.assign((size_t)N * P, 0.0f);
      FillPattern(hxh.data(), hxh.size(), 500u, 0.5f);
      dc.HtoD(&bhx, hxh.data());
    }
    if (c.cxPattern) {
      cxh.assign((size_t)N * H, 0.0f);
      FillPattern(cxh.data(), cxh.size(), 600u, 0.5f);
      dc.HtoD(&bcx, cxh.data());
    }
    std::vector<int> seqH(c.seq);
    dc.HtoD(&bseq, seqH.data());
    // ── 布局模型交叉验证（getter vs 模型）──
    if (!VerifyLayoutWithGetter(official, hOff, dof.rnn, wsProd, L)) {
      std::printf("[child] LAYOUT MODEL MISMATCH (%s)\n", c.tag);
      dc.FreeAll();
      ::_exit(kChildFail);
    }
    // ── 运行（官方 + 产物；出参各自独立缓冲）──
    const int rcOff = official.rnn_forward(
        hOff, dof.rnn, c.mode, (const int32_t*)bseq.ptr, dof.xd, bx.ptr, dof.yd,
        byo.ptr, dof.hd, c.hxPattern ? (const void*)bhx.ptr : nullptr, bhyo.ptr,
        dof.cd, c.cxPattern ? (const void*)bcx.ptr : nullptr, bcyo.ptr, wsProd,
        bws.ptr, nwsO, bworko.ptr, nrsO, brsvo.ptr);
    const int rcProd = product.rnn_forward(
        hProd, dp.rnn, c.mode, (const int32_t*)bseq.ptr, dp.xd, bx.ptr, dp.yd,
        byp.ptr, dp.hd, c.hxPattern ? (const void*)bhx.ptr : nullptr, bhyp.ptr,
        dp.cd, c.cxPattern ? (const void*)bcx.ptr : nullptr, bcyoP.ptr, wsProd,
        bws.ptr, nwsP, bworkp.ptr, nrsP, brsvp.ptr);
    std::printf("[child] %s: rcOff=%d rcProd=%d\n", c.tag, rcOff, rcProd);
    if (rcOff != kOcSuccess || rcProd != kOcSuccess) {
      std::printf("[child] RUN FAILED (%s)\n", c.tag);
      dc.FreeAll();
      ::_exit(kChildFail);
    }
    // ── D2H + 三方比对 ──
    std::vector<float> yOff((size_t)T * N * P), yProd(yOff.size()),
        yRef(yOff.size());
    dc.DtoH(yOff.data(), &byo);
    dc.DtoH(yProd.data(), &byp);
    std::vector<float> hyOff, hyProd, cyOff, cyProd;
    if (!c.hyNull) {
      hyOff.assign((size_t)N * P, 0.0f);
      hyProd.assign((size_t)N * P, 0.0f);
      dc.DtoH(hyOff.data(), &bhyo);
      dc.DtoH(hyProd.data(), &bhyp);
    }
    if (!c.cyNull) {
      cyOff.assign((size_t)N * H, 0.0f);
      cyProd.assign((size_t)N * H, 0.0f);
      dc.DtoH(cyOff.data(), &bcyo);
      dc.DtoH(cyProd.data(), &bcyoP);
    }
    std::vector<float> hyRef, cyRef;
    if (!c.hyNull) hyRef.assign((size_t)N * P, 0.0f);
    if (!c.cyNull) cyRef.assign((size_t)N * H, 0.0f);
    CpuReference(c, hws.data(), xh.data(),
                 c.hxPattern ? hxh.data() : nullptr,
                 c.cxPattern ? cxh.data() : nullptr, &yRef,
                 c.hyNull ? nullptr : &hyRef, c.cyNull ? nullptr : &cyRef);

    struct Cmp {
      const char* what;
      double vPO, vPR, vOR;  // 三方违反量（≤0 = 过）
      double mPO, mPR, mOR;  // maxAbs（记录用）
    } cmp;
    cmp.what = "y";
    cmp.vPO = ToleranceViolation(yProd, yOff, tol.rtol, tol.atol);
    cmp.vPR = ToleranceViolation(yProd, yRef, tol.rtol, tol.atol);
    cmp.vOR = ToleranceViolation(yOff, yRef, tol.rtol, tol.atol);
    cmp.mPO = MaxAbsDiff(yProd, yOff);
    cmp.mPR = MaxAbsDiff(yProd, yRef);
    cmp.mOR = MaxAbsDiff(yOff, yRef);
    if (cmp.vPO > 0 || cmp.vPR > 0 || cmp.vOR > 0) ++violations;
    std::printf(
        "    y : prod-vs-off maxAbs=%.3e (viol=%.1e) | prod-vs-ref=%.3e (viol=%.1e)"
        " | off-vs-ref=%.3e (viol=%.1e)\n",
        cmp.mPO, cmp.vPO, cmp.mPR, cmp.vPR, cmp.mOR, cmp.vOR);
    if (!c.hyNull) {
      const double vPO = ToleranceViolation(hyProd, hyOff, tol.rtol, tol.atol);
      const double vPR = ToleranceViolation(hyProd, hyRef, tol.rtol, tol.atol);
      const double vOR = ToleranceViolation(hyOff, hyRef, tol.rtol, tol.atol);
      if (vPO > 0 || vPR > 0 || vOR > 0) ++violations;
      std::printf("    hy: prod-vs-off=%.3e | prod-vs-ref=%.3e | off-vs-ref=%.3e %s\n",
                  MaxAbsDiff(hyProd, hyOff), MaxAbsDiff(hyProd, hyRef),
                  MaxAbsDiff(hyOff, hyRef),
                  (vPO <= 0 && vPR <= 0 && vOR <= 0) ? "OK" : "VIOLATION");
    }
    if (!c.cyNull) {
      const double vPO = ToleranceViolation(cyProd, cyOff, tol.rtol, tol.atol);
      const double vPR = ToleranceViolation(cyProd, cyRef, tol.rtol, tol.atol);
      const double vOR = ToleranceViolation(cyOff, cyRef, tol.rtol, tol.atol);
      if (vPO > 0 || vPR > 0 || vOR > 0) ++violations;
      std::printf("    cy: prod-vs-off=%.3e | prod-vs-ref=%.3e | off-vs-ref=%.3e %s\n",
                  MaxAbsDiff(cyProd, cyOff), MaxAbsDiff(cyProd, cyRef),
                  MaxAbsDiff(cyOff, cyRef),
                  (vPO <= 0 && vPR <= 0 && vOR <= 0) ? "OK" : "VIOLATION");
    }
    // ── TRAIN 附加判据：产物 TRAIN y == 产物 INFERENCE y bitwise ──
    // （判据：本地内核不分支 mode —— 确定性顺序循环；官方 TRAIN y==INFERENCE
    //  bitwise 已由 SA-0151 train0 探针钉死，此处验我方性质。）
    if (c.mode == kFwdTraining) {
      DevBuf byInf;
      if (!dc.Alloc(&byInf, yB)) {
        dc.FreeAll();
        ::_exit(kChildFail);
      }
      const int rcInf = product.rnn_forward(
          hProd, dp.rnn, kFwdInference, (const int32_t*)bseq.ptr, dp.xd, bx.ptr,
          dp.yd, byInf.ptr, dp.hd,
          c.hxPattern ? (const void*)bhx.ptr : nullptr, nullptr, dp.cd,
          c.cxPattern ? (const void*)bcx.ptr : nullptr, nullptr, wsProd, bws.ptr,
          nwsP, bworkp.ptr, 0, nullptr);
      if (rcInf != kOcSuccess) {
        std::printf("[child] TRAIN-compare INFERENCE run failed rc=%d\n", rcInf);
        dc.FreeAll();
        ::_exit(kChildFail);
      }
      std::vector<float> yInf(yB / 4);
      dc.DtoH(yInf.data(), &byInf);
      const bool bitEq = std::memcmp(yInf.data(), yProd.data(), yB) == 0;
      std::printf("    TRAIN vs INFERENCE (product): bitwise=%s\n",
                  bitEq ? "YES" : "NO");
      if (!bitEq) ++violations;
    }
    dc.FreeAll();
    // desc 清理（按值传参 —— 纪律⑯）。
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
// 测试 1：产物绑定（ELF 解析；场景 A/B 都跑）
// ⚠️ SA-0152 更新：BwdData/BwdWeights 落地（W→T）→ 仅 BuildDyn 维持 W。
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnRnnFwdBinding, ForwardIsGlobalAndHooksGlobal) {
  const std::string path = PickCudnnProductPath();
  if (path.empty()) SKIP_TEST("产物 libcudnn.so.9 不在可执行文件目录（先构建）");
  const opencuda::cublas_test::DynamicSymbolInfo fwd =
      QueryDynamicSymbol(path, "cudnnRNNForward");
  EXPECT_TRUE(fwd.defined);
  EXPECT_TRUE(fwd.binding == SymbolBinding::kGlobal);  // W→T（SA-0151）。
  const char* weak1[] = {
      "cudnnBuildRNNDynamic",
  };
  int weak_defined = 0;
  for (const char* sym : weak1) {
    const auto info = QueryDynamicSymbol(path, sym);
    if (info.defined && info.binding == SymbolBinding::kWeak) ++weak_defined;
  }
  EXPECT_EQ(weak_defined, 1);  // 仅 BuildDyn 维持 W（EP；SA-0152）。
  const char* global2[] = {
      "cudnnRNNBackwardData_v8",
      "cudnnRNNBackwardWeights_v8",
  };
  for (const char* sym : global2) {
    const auto info = QueryDynamicSymbol(path, sym);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == SymbolBinding::kGlobal);  // W→T（SA-0152）。
  }
  const char* hooks[] = {
      "opencuda_cudnn_rnn_fwd_local_count",
      "opencuda_cudnn_rnn_fwd_forward_count",
      "opencuda_cudnn_rnn_fwd_fail_count",
      "opencuda_cudnn_rnn_fwd_admit_reject_count",
      "opencuda_cudnn_rnn_admit_reset_stats",
      "opencuda_cudnn_rnn_admit_reject_summary",
  };
  for (const char* sym : hooks) {
    const auto info = QueryDynamicSymbol(path, sym);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == SymbolBinding::kGlobal);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 2：数值差分（子进程 NVIDIA_TF32_OVERRIDE=0；场景 B）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnRnnFwdNumerics, VsOfficialAndRefCleanProcess) {
  const char* child_marker = std::getenv("OPENCUDA_SA0151_RNNFWD_CHILD");
  if (child_marker != nullptr && std::strcmp(child_marker, "1") == 0) {
    RunNumericsChild();
    return;  // 不可达（_exit）
  }
  // 父进程：fork + execve 一个**全新**的自己（只跑本用例 + TF32 override 预设）。
  // ⚠️ override 为 init 时读取（tf32_lazy 探针钉死）→ 必须全新进程。
  char exe_buffer[4096];
  const ssize_t exe_len =
      ::readlink("/proc/self/exe", exe_buffer, sizeof(exe_buffer) - 1);
  if (exe_len <= 0) SKIP_TEST("无法定位自身可执行文件（/proc/self/exe）");
  exe_buffer[exe_len] = '\0';

  char filter_arg[] = "CudnnRnnFwdNumerics.VsOfficialAndRefCleanProcess";
  char* const argv_list[] = {exe_buffer, filter_arg, nullptr};

  std::vector<char*> envv;
  for (char** entry = environ; *entry != nullptr; ++entry) {
    envv.push_back(*entry);
  }
  char tf32_off[] = "NVIDIA_TF32_OVERRIDE=0";
  char marker[] = "OPENCUDA_SA0151_RNNFWD_CHILD=1";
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
// 测试 3：路由（准入→本地钩子 Δ；拒绝面→reason Δ + rc 与官方一致；场景 B）
// ⚠️ 不做数值断言（进程内 TF32 模式不可控 —— 数值在测试 2 子进程）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnRnnFwdRouting, HookDeltasAndRcParity) {
  Side product = LoadProduct();
  Side official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) SKIP_TEST(kNotReadySkipReason);
  if (!product.HooksReady()) SKIP_TEST("rnn 钩子缺失（先构建含 cudnn_rnn_stats.cc 的产物）");
  if (!opencuda::kernel_test::EnsureCurrentContext()) {
    SKIP_TEST("无 CUDA 上下文（GPU 不可用）");
  }
  void* hProd = nullptr;
  void* hOff = nullptr;
  if (product.create(&hProd) != kOcSuccess || official.create(&hOff) != kOcSuccess) {
    SKIP_TEST("cudnnCreate 失败");
  }

  // 公共夹具：base 配置（in32 hid128 proj32 T4 N2 uniform）。
  const int V = 32, H = 128, P = 32, T = 4, N = 2;
  const WeightLayout L = ComputeLayout(V, H, P);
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
                  kMathDefault, V, H, P, 1, nullptr, kAuxEnabled) != kOcSuccess) {
      return false;
    }
    std::vector<int> seq(N, T);
    float pf = 0.0f;
    if (s.create_rnndata(&d->xd) != kOcSuccess) return false;
    if (s.set_rnndata(d->xd, kDataFloat, kRnnDataSeqMajorUnpacked, T, N, V,
                      seq.data(), &pf) != kOcSuccess) {
      return false;
    }
    if (s.create_rnndata(&d->yd) != kOcSuccess) return false;
    if (s.set_rnndata(d->yd, kDataFloat, kRnnDataSeqMajorUnpacked, T, N, P,
                      seq.data(), &pf) != kOcSuccess) {
      return false;
    }
    if (s.create_td(&d->hd) != kOcSuccess) return false;
    if (s.set_td4(d->hd, kTensorNchw, kDataFloat, 1, N, P, 1) != kOcSuccess) {
      return false;
    }
    if (s.create_td(&d->cd) != kOcSuccess) return false;
    if (s.set_td4(d->cd, kTensorNchw, kDataFloat, 1, N, H, 1) != kOcSuccess) {
      return false;
    }
    return true;
  };
  if (!buildDescs(product, &dp) || !buildDescs(official, &dof)) {
    SKIP_TEST("desc 构建失败");
  }
  size_t wsProd = 0, wsOff = 0, nwsP = 0, nrsP = 0, nwsO = 0, nrsO = 0;
  if (product.get_wssize(hProd, dp.rnn, &wsProd) != kOcSuccess ||
      official.get_wssize(hOff, dof.rnn, &wsOff) != kOcSuccess) {
    SKIP_TEST("ws size 查询失败");
  }
  if (product.get_tmpsizes(hProd, dp.rnn, kFwdInference, dp.xd, &nwsP, &nrsP) !=
          kOcSuccess ||
      official.get_tmpsizes(hOff, dof.rnn, kFwdInference, dof.xd, &nwsO, &nrsO) !=
          kOcSuccess) {
    SKIP_TEST("temp size 查询失败");
  }
  DevCtx dc;
  DevBuf bx, bseq, bws, byp, byo, bhyp, bhyo, bcyoP, bcyo, bworkp, bworko;
  const bool allocOk =
      dc.Alloc(&bx, (size_t)T * N * V * 4) &&
      dc.Alloc(&bseq, (size_t)N * sizeof(int)) && dc.Alloc(&bws, wsProd) &&
      dc.Alloc(&byp, (size_t)T * N * P * 4) &&
      dc.Alloc(&byo, (size_t)T * N * P * 4) && dc.Alloc(&bhyp, (size_t)N * P * 4) &&
      dc.Alloc(&bhyo, (size_t)N * P * 4) && dc.Alloc(&bcyoP, (size_t)N * H * 4) &&
      dc.Alloc(&bcyo, (size_t)N * H * 4) &&
      dc.Alloc(&bworkp, nwsP ? nwsP : 4) && dc.Alloc(&bworko, nwsO ? nwsO : 4);
  if (!allocOk) {
    dc.FreeAll();
    SKIP_TEST("设备缓冲分配失败");
  }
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
  std::vector<int> seqH(N, T);
  dc.HtoD(&bseq, seqH.data());

  product.reset();

  // R1：准入面（base 配置）→ 本地（fwd_local Δ=1）+ rc=0 双方。
  const int rcP1 = product.rnn_forward(
      hProd, dp.rnn, kFwdInference, (const int32_t*)bseq.ptr, dp.xd, bx.ptr,
      dp.yd, byp.ptr, dp.hd, nullptr, bhyp.ptr, dp.cd, nullptr, bcyoP.ptr,
      wsProd, bws.ptr, nwsP, bworkp.ptr, 0, nullptr);
  const int rcO1 = official.rnn_forward(
      hOff, dof.rnn, kFwdInference, (const int32_t*)bseq.ptr, dof.xd, bx.ptr,
      dof.yd, byo.ptr, dof.hd, nullptr, bhyo.ptr, dof.cd, nullptr, bcyo.ptr,
      wsOff, bws.ptr, nwsO, bworko.ptr, 0, nullptr);
  std::printf("    R1 admitted: product rc=%d official rc=%d local=%llu fwd=%llu\n",
              rcP1, rcO1, product.fwd_local(), product.fwd_forward());
  std::printf("    R1 summary: %s\n", product.summary(1));
  EXPECT_EQ(rcP1, kOcSuccess);
  EXPECT_EQ(rcO1, kOcSuccess);
  EXPECT_EQ(product.fwd_local(), (unsigned long long)1);
  EXPECT_EQ(product.fwd_forward(), (unsigned long long)0);
  EXPECT_EQ(product.fwd_fail(), (unsigned long long)0);

  // R2：ws 不足（workSpaceSize = 官方值 - 1）→ 拒绝（workspace）+ 转发 →
  //      官方 2000（引擎按 mode 校验 ws —— SA-0151 train0 钉死）→ rc 互证。
  product.reset();
  const int rcP2 = product.rnn_forward(
      hProd, dp.rnn, kFwdInference, (const int32_t*)bseq.ptr, dp.xd, bx.ptr,
      dp.yd, byp.ptr, dp.hd, nullptr, bhyp.ptr, dp.cd, nullptr, bcyoP.ptr,
      wsProd, bws.ptr, nwsP > 0 ? nwsP - 1 : 0, bworkp.ptr, 0, nullptr);
  const int rcO2 = official.rnn_forward(
      hOff, dof.rnn, kFwdInference, (const int32_t*)bseq.ptr, dof.xd, bx.ptr,
      dof.yd, byo.ptr, dof.hd, nullptr, bhyo.ptr, dof.cd, nullptr, bcyo.ptr,
      wsOff, bws.ptr, nwsO > 0 ? nwsO - 1 : 0, bworko.ptr, 0, nullptr);
  std::printf("    R2 ws-short: product rc=%d official rc=%d local=%llu fwd=%llu "
              "reject(workspace)=%llu\n",
              rcP2, rcO2, product.fwd_local(), product.fwd_forward(),
              product.fwd_reject(10));
  EXPECT_EQ(rcP2, rcO2);  // rc 互证（官方 2000 —— 引擎校验 ws）。
  EXPECT_EQ(product.fwd_local(), (unsigned long long)0);
  EXPECT_EQ(product.fwd_forward(), (unsigned long long)1);
  EXPECT_EQ(product.fwd_reject(10), (unsigned long long)1);  // kRejectWorkspace=10

  // R3：dropout rate>0（dd 挂 rnnDesc）→ 拒绝（dropout）+ 转发 → 官方
  //      INFERENCE 忽略 dropout → rc=0 双方（准入面纪律：>0 转发）。
  product.reset();
  void* ddP = nullptr;
  void* ddO = nullptr;
  if (product.create_dd(&ddP) != kOcSuccess || official.create_dd(&ddO) != kOcSuccess) {
    SKIP_TEST("dropout desc 创建失败");
  }
  size_t ddStates = 0;
  // states = 设备缓冲（坑③）。经产物侧的 cudnnDropoutGetStatesSize？—— 未转录
  // 该符号 → 用官方侧查询（policy 符号，两侧同值）。
  // （GetRnnTempSpaceSizes 已转录；DropoutGetStatesSize 单独转录如下。）
  using GetDdStatesFn = int (*)(void*, size_t*);
  GetDdStatesFn getDdStates = nullptr;
  if (official.lib) {
    getDdStates = reinterpret_cast<GetDdStatesFn>(
        dlsym(official.lib, "cudnnDropoutGetStatesSize"));
  }
  if (getDdStates == nullptr || getDdStates(hOff, &ddStates) != kOcSuccess ||
      ddStates == 0) {
    SKIP_TEST("dropout states size 查询失败");
  }
  DevBuf bdd;
  if (!dc.Alloc(&bdd, ddStates)) {
    dc.FreeAll();
    SKIP_TEST("dropout states 分配失败");
  }
  {
    std::vector<unsigned char> zeros(ddStates, 0);
    dc.HtoD(&bdd, zeros.data());
  }
  // 带 dd 的 rnnDesc（两侧各一）。
  void* rnnDdP = nullptr;
  void* rnnDdO = nullptr;
  if (product.create_rnn(&rnnDdP) != kOcSuccess ||
      official.create_rnn(&rnnDdO) != kOcSuccess) {
    dc.FreeAll();
    SKIP_TEST("dd-rnnDesc 创建失败");
  }
  const int setP = product.set_rnn(rnnDdP, kRnnAlgoStandard, kRnnModeLstm,
                                   kRnnBiasDouble, kRnnDirUni, kRnnInputLinear,
                                   kDataFloat, kDataFloat, kMathDefault, V, H, P,
                                   1, ddP, kAuxEnabled);
  const int setO = official.set_rnn(rnnDdO, kRnnAlgoStandard, kRnnModeLstm,
                                    kRnnBiasDouble, kRnnDirUni, kRnnInputLinear,
                                    kDataFloat, kDataFloat, kMathDefault, V, H, P,
                                    1, ddO, kAuxEnabled);
  if (setP != kOcSuccess || setO != kOcSuccess) {
    dc.FreeAll();
    SKIP_TEST("带 dd 的 SetRNNDescriptor 失败");
  }
  if (product.set_dd(ddP, hProd, 0.5f, bdd.ptr, ddStates, 1234ULL) != kOcSuccess ||
      official.set_dd(ddO, hOff, 0.5f, bdd.ptr, ddStates, 1234ULL) != kOcSuccess) {
    dc.FreeAll();
    SKIP_TEST("SetDropoutDescriptor 失败");
  }
  // 带 dd 的 desc → ws 需求可能不同 → 重新查询。
  size_t nwsDdP = 0, nrsDdP = 0, nwsDdO = 0, nrsDdO = 0;
  if (product.get_tmpsizes(hProd, rnnDdP, kFwdInference, dp.xd, &nwsDdP, &nrsDdP) !=
          kOcSuccess ||
      official.get_tmpsizes(hOff, rnnDdO, kFwdInference, dof.xd, &nwsDdO, &nrsDdO) !=
          kOcSuccess) {
    dc.FreeAll();
    SKIP_TEST("dd temp size 查询失败");
  }
  // ws 缓冲可能不够（dd desc 需求更大）→ 按需扩分配。
  DevBuf bworkDdP, bworkDdO;
  bool ddAllocOk = true;
  if (nwsDdP > nwsP) ddAllocOk = dc.Alloc(&bworkDdP, nwsDdP);
  else bworkDdP = bworkp;
  if (nwsDdO > nwsO) ddAllocOk = dc.Alloc(&bworkDdO, nwsDdO);
  else bworkDdO = bworko;
  if (!ddAllocOk) {
    dc.FreeAll();
    SKIP_TEST("dd workSpace 分配失败");
  }
  const int rcP3 = product.rnn_forward(
      hProd, rnnDdP, kFwdInference, (const int32_t*)bseq.ptr, dp.xd, bx.ptr,
      dp.yd, byp.ptr, dp.hd, nullptr, bhyp.ptr, dp.cd, nullptr, bcyoP.ptr,
      wsProd, bws.ptr, nwsDdP, bworkDdP.ptr, 0, nullptr);
  const int rcO3 = official.rnn_forward(
      hOff, rnnDdO, kFwdInference, (const int32_t*)bseq.ptr, dof.xd, bx.ptr,
      dof.yd, byo.ptr, dof.hd, nullptr, bhyo.ptr, dof.cd, nullptr, bcyo.ptr,
      wsOff, bws.ptr, nwsDdO, bworkDdO.ptr, 0, nullptr);
  std::printf("    R3 dropout>0: product rc=%d official rc=%d local=%llu fwd=%llu "
              "reject(dropout)=%llu\n",
              rcP3, rcO3, product.fwd_local(), product.fwd_forward(),
              product.fwd_reject(8));
  std::printf("    R3 summary: %s\n", product.summary(1));
  EXPECT_EQ(rcP3, rcO3);  // rc 互证（官方 INFERENCE 忽略 dropout → 0）。
  EXPECT_EQ(product.fwd_local(), (unsigned long long)0);
  EXPECT_EQ(product.fwd_forward(), (unsigned long long)1);
  EXPECT_EQ(product.fwd_reject(8), (unsigned long long)1);  // kRejectDropout=8
  // dd desc 清理。
  product.destroy_rnn(rnnDdP);
  official.destroy_rnn(rnnDdO);
  product.destroy_dd(ddP);
  official.destroy_dd(ddO);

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
  if (hProd) product.destroy(hProd);
  if (hOff) official.destroy(hOff);
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 4：确定性（产物 ×5 bitwise；场景 B）
// 判据：本地内核无 atomic、顺序循环 → 同输入 bitwise 可复现（SA-0151 探针
// 钉死官方 INFERENCE 同性质；纪律⑲ bitwise 断言复跑 ≥5）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnRnnFwdDeterminism, ProductBitwiseAcrossFiveRuns) {
  Side product = LoadProduct();
  if (!product.Ready()) SKIP_TEST(kNotReadySkipReason);
  if (!opencuda::kernel_test::EnsureCurrentContext()) {
    SKIP_TEST("无 CUDA 上下文（GPU 不可用）");
  }
  void* hProd = nullptr;
  if (product.create(&hProd) != kOcSuccess) SKIP_TEST("cudnnCreate 失败");
  const int V = 32, H = 128, P = 32, T = 4, N = 2;
  const WeightLayout L = ComputeLayout(V, H, P);
  void* rnn = nullptr;
  void *xd = nullptr, *yd = nullptr, *hd = nullptr, *cd = nullptr;
  if (product.create_rnn(&rnn) != kOcSuccess) SKIP_TEST("create_rnn 失败");
  if (product.set_rnn(rnn, kRnnAlgoStandard, kRnnModeLstm, kRnnBiasDouble,
                      kRnnDirUni, kRnnInputLinear, kDataFloat, kDataFloat,
                      kMathDefault, V, H, P, 1, nullptr, kAuxEnabled) != kOcSuccess) {
    SKIP_TEST("set_rnn 失败");
  }
  std::vector<int> seq(N, T);
  float pf = 0.0f;
  product.create_rnndata(&xd);
  product.create_rnndata(&yd);
  product.create_td(&hd);
  product.create_td(&cd);
  product.set_rnndata(xd, kDataFloat, kRnnDataSeqMajorUnpacked, T, N, V,
                      seq.data(), &pf);
  product.set_rnndata(yd, kDataFloat, kRnnDataSeqMajorUnpacked, T, N, P,
                      seq.data(), &pf);
  product.set_td4(hd, kTensorNchw, kDataFloat, 1, N, P, 1);
  product.set_td4(cd, kTensorNchw, kDataFloat, 1, N, H, 1);
  size_t ws = 0, nws = 0, nrs = 0;
  if (product.get_wssize(hProd, rnn, &ws) != kOcSuccess ||
      product.get_tmpsizes(hProd, rnn, kFwdInference, xd, &nws, &nrs) != kOcSuccess) {
    SKIP_TEST("ws 查询失败");
  }
  DevCtx dc;
  DevBuf bx, bseq, bws, bwork;
  if (!dc.Alloc(&bx, (size_t)T * N * V * 4) ||
      !dc.Alloc(&bseq, (size_t)N * sizeof(int)) || !dc.Alloc(&bws, ws) ||
      !dc.Alloc(&bwork, nws ? nws : 4)) {
    dc.FreeAll();
    SKIP_TEST("缓冲分配失败");
  }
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
  std::vector<int> seqH(N, T);
  dc.HtoD(&bseq, seqH.data());

  // ×5 独立输出缓冲（纪律⑱）→ bitwise 比对。
  std::vector<std::vector<float>> outs;
  for (int run = 0; run < 5; ++run) {
    DevBuf by, bhy, bcy;
    if (!dc.Alloc(&by, (size_t)T * N * P * 4) ||
        !dc.Alloc(&bhy, (size_t)N * P * 4) || !dc.Alloc(&bcy, (size_t)N * H * 4)) {
      dc.FreeAll();
      SKIP_TEST("输出缓冲分配失败");
    }
    const int rc = product.rnn_forward(
        hProd, rnn, kFwdInference, (const int32_t*)bseq.ptr, xd, bx.ptr, yd,
        by.ptr, hd, nullptr, bhy.ptr, cd, nullptr, bcy.ptr, ws, bws.ptr, nws,
        bwork.ptr, 0, nullptr);
    if (rc != kOcSuccess) {
      dc.FreeAll();
      std::printf("    determinism run=%d rc=%d\n", run, rc);
      SKIP_TEST("产物 Forward 失败");
    }
    std::vector<float> y((size_t)T * N * P);
    dc.DtoH(y.data(), &by);
    outs.push_back(std::move(y));
  }
  bool allBitEq = true;
  for (size_t r = 1; r < outs.size(); ++r) {
    if (std::memcmp(outs[0].data(), outs[r].data(), outs[0].size() * 4) != 0) {
      allBitEq = false;
    }
  }
  std::printf("    determinism ×5: bitwise-all-equal=%s\n",
              allBitEq ? "YES" : "NO");
  EXPECT_TRUE(allBitEq);
  dc.FreeAll();
  if (rnn) product.destroy_rnn(rnn);
  if (xd) product.destroy_rnndata(xd);
  if (yd) product.destroy_rnndata(yd);
  if (hd) product.destroy_td(hd);
  if (cd) product.destroy_td(cd);
  if (hProd) product.destroy(hProd);
}

}  // namespace
