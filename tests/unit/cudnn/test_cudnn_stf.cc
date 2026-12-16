// OpenCuda · 单元测试 · cuDNN SpatialTf 空间变换族（SA-0146 · T-cudnn-v1-spatialtf）
//
// 被测符号（4 个；本批分类 = 1 hybrid + 3 出口维持 W）：
//   cudnnSpatialTfSamplerForward
//     （src/libcudart/cudnn/cudnn_stf_sampler.cc 的强定义 —— **hybrid**：
//      本地实算 + 张量 desc 经官方 getter 读 = 正常面）
//   cudnnSpatialTfGridGeneratorForward · cudnnSpatialTfGridGeneratorBackward
//     （**EP → W 弱桩**：stDesc 无公开 getter，grid 形状/dtype/rank 唯一来源
//      是 stDesc → 本地路径不可行 —— C2b 裁决 #3 判例）
//   cudnnSpatialTfSamplerBackward
//     （**诚实出口 → W 弱桩**：官方 bwd 有 stDesc 验证门（stDesc 空间维 ==
//      dyDesc 空间维否则 2000 —— probe3 c1–c6），stDesc 无 getter → 门不可
//      验证 → 无法保证错误透传 → 维持 W；计算语义已钉死并记录于
//      SA-0146.md §bwd-出口）
// 证据链：docs/reports/surface/SA-0146.md。
//
// ── 四层验证（与 test_cudnn_c2b_misc.cc 同构）────────────────────────────────
//   1. **产物绑定**（CudnnStfBinding）：Sampler×2 = STB_GLOBAL（W→T）+
//      GridGenerator×2 = STB_WEAK（EP 维持 W）+ 18 个钩子在产物 .dynsym。
//      **文件级 ELF 解析**，不需 dlopen / GPU / 改名副本 → 场景 A/B 都跑。
//   2. **数值差分**（逐符号）：产物 vs 官方（models.cudnn_conv fp32 档）+
//      产物 vs 主机 double 参照（独立交叉 —— 双独立互证，各自独立正确）。
//      需 GPU + 改名副本。
//   3. **路由**（准入→本地钩子 Δ；退化→转发 + reason Δ + rc 与官方一致）。
//      需改名副本。**段错误路径严禁进测试**（§9.2.1 第 3 条 —— err 矩阵
//      钉死：NULL stDesc 全族段错误；sf_fwd 的 alpha/beta/xDesc/yDesc NULL
//      段错误 → 这些路径不进本文件）。
//   4. **EP×2 = W 弱桩**（CudnnStfEpWiring：W 桩转发与官方字节级一致 +
//      stf 的 gg 钩子恒 0 —— W 桩不经过准入计数）。
//
// ── 场景 A/B 双验（红线 C）──────────────────────────────────────────────────────
//   场景 A（无 OPENCUDA_REAL_LIB_DIR、/opt/opencuda/cuda-real 不存在）：
//     绑定测试照跑；数值/路由/接线测试**优雅 SKIP**（缺改名副本）。
//   场景 B：全套跑。
//
// ── 为什么声明要「转录」而不是 include <cudnn.h> ─────────────────────────────
//
// 单测目标 opencuda_unit_tests 的 include 路径**没有** cuDNN 头目录 → 本文件按
// 官方公开头文件抄录声明（AGENTS.md §7.2「引用官方头文件只复制声明」）。
// 出处：pip nvidia-cudnn-cu13 的官方头 cudnn_ops_v9.h（cuDNN 9.24）。
// 数值改动 = 改变测试语义。
//
// ── 语义 grounding（SA-0146 探针钉死；全表 docs/reports/surface/SA-0146.md）──
//
//   * Sampler fwd：y = α·bilinear(x, grid) + β·y_old；x_pix=(gx+1)(W−1)/2
//     （align_corners=true 逆变换）；floor；**零填充边界**；逐通道；输出形状
//     = yDesc 空间维；grid [N,OH,OW,2] 通道序 (x,y)；
//   * Sampler bwd：dx = α·scatter(dy 经双线性权重) + β·dx_old；
//     dgrid = αD·Σ_c dy·∂s/∂g + βD·dgrid_old（解析式）；全写语义；
//   * 接受域：dtype 只 FLOAT（v1）；rank 只 4；空间维 ≥ 2；连续；α/β 任意
//     （blend 已实现）；
//   * 测试网格一律**内点非整数**（fx/fy ∈ (0.1,0.9)）或已探针的 OOB 面 ——
//     恰像素边界是导数不连续尖锐边（文档化，见内核文件头）。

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

constexpr int kSamplerBilinear = 0;  // 单枚举值（setval 探针：其余 2000）

constexpr char kCudnnSoname[] = "libcudnn.so.9";

const char* kNotReadySkipReason =
    "产物或官方改名副本未就绪（补救：① 先跑 tools/forward/prepare_real_libs.py "
    "准备改名副本；② 或 export OPENCUDA_REAL_LIB_DIR=<含改名副本的目录>）";

// ════════════════════════════════════════════════════════════════════════════
// 函数指针类型（参数/返回按官方声明转录；枚举用 int 承载 —— ABI 逐位一致）
// ════════════════════════════════════════════════════════════════════════════
using GgFwdFn = int (*)(void*, void*, const void*, void*);
using GgBwdFn = int (*)(void*, void*, const void*, void*);
using SfFwdFn = int (*)(void*, void*, const void*, const void*, const void*,
                        const void*, const void*, void*, void*);
using SfBwdFn = int (*)(void*, void*, const void*, const void*, const void*,
                        const void*, const void*, void*, const void*,
                        const void*, const void*, const void*, const void*,
                        void*);
using CreateHandleFn = int (*)(void**);
using DestroyHandleFn = int (*)(void*);
using CreateTensorFn = int (*)(void**);
using DestroyTensorFn = int (*)(void*);
using SetTensor4dFn = int (*)(void*, int, int, int, int, int, int);
using CreateStFn = int (*)(void**);
using DestroyStFn = int (*)(void*);
using SetStNdFn = int (*)(void*, int, int, int, const int*);

// 钩子。
using CountFn = unsigned long long (*)(void);
using RejectCountFn = unsigned long long (*)(int);
using ResetFn = void (*)(void);
using SummaryFn = const char* (*)(int);

// 准入拒绝原因（与 cudnn_stf_admit_stats.h 的枚举逐字对应 —— 只读转录）。
constexpr int kRjNullHandle = 0;
constexpr int kRjNullPointer = 1;
constexpr int kRjDescGetter = 2;
constexpr int kRjDataType = 3;
constexpr int kRjRank = 4;
constexpr int kRjNonContiguous = 5;
constexpr int kRjShape = 6;
constexpr int kRjInPlace = 7;
constexpr int kRjEpExit = 8;
constexpr int kRjLaunchNoContext = 9;
constexpr int kRjLaunchFail = 10;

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
  SfFwdFn sf_fwd = nullptr;
  SfBwdFn sf_bwd = nullptr;
  GgFwdFn gg_fwd = nullptr;
  GgBwdFn gg_bwd = nullptr;
  SymHooks sf_fwd_h, sf_bwd_h, gg_fwd_h, gg_bwd_h;
  ResetFn reset = nullptr;
  SummaryFn summary = nullptr;
  std::string path;

  bool Ready() const {
    return !path.empty() && sf_fwd && sf_bwd && gg_fwd && gg_bwd && reset &&
           summary && sf_fwd_h.Ready() && sf_bwd_h.Ready() &&
           gg_fwd_h.Ready() && gg_bwd_h.Ready();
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
  api.sf_fwd = reinterpret_cast<SfFwdFn>(
      dlsym(handle, "cudnnSpatialTfSamplerForward"));
  api.sf_bwd = reinterpret_cast<SfBwdFn>(
      dlsym(handle, "cudnnSpatialTfSamplerBackward"));
  api.gg_fwd = reinterpret_cast<GgFwdFn>(
      dlsym(handle, "cudnnSpatialTfGridGeneratorForward"));
  api.gg_bwd = reinterpret_cast<GgBwdFn>(
      dlsym(handle, "cudnnSpatialTfGridGeneratorBackward"));
  api.reset = reinterpret_cast<ResetFn>(
      dlsym(handle, "opencuda_cudnn_stf_admit_reset_stats"));
  api.summary = reinterpret_cast<SummaryFn>(
      dlsym(handle, "opencuda_cudnn_stf_admit_reject_summary"));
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
  hooks(&api.sf_fwd_h, "opencuda_cudnn_stf_sf_fwd");
  hooks(&api.sf_bwd_h, "opencuda_cudnn_stf_sf_bwd");
  hooks(&api.gg_fwd_h, "opencuda_cudnn_stf_gg_fwd");
  hooks(&api.gg_bwd_h, "opencuda_cudnn_stf_gg_bwd");
  return api;
}

struct OfficialApi {
  SfFwdFn sf_fwd = nullptr;
  SfBwdFn sf_bwd = nullptr;
  GgFwdFn gg_fwd = nullptr;
  GgBwdFn gg_bwd = nullptr;
  CreateHandleFn create = nullptr;
  DestroyHandleFn destroy = nullptr;
  CreateTensorFn create_tensor = nullptr;
  DestroyTensorFn destroy_tensor = nullptr;
  SetTensor4dFn set_tensor4d = nullptr;
  CreateStFn create_st = nullptr;
  DestroyStFn destroy_st = nullptr;
  SetStNdFn set_st_nd = nullptr;
  void* handle = nullptr;

  bool Ready() const {
    return sf_fwd && sf_bwd && gg_fwd && gg_bwd && create && destroy &&
           create_tensor && destroy_tensor && set_tensor4d && create_st &&
           destroy_st && set_st_nd;
  }
};

OfficialApi LoadOfficial() {
  OfficialApi api;
  api.sf_fwd = OfficialSym<SfFwdFn>("cudnnSpatialTfSamplerForward");
  api.sf_bwd = OfficialSym<SfBwdFn>("cudnnSpatialTfSamplerBackward");
  api.gg_fwd = OfficialSym<GgFwdFn>("cudnnSpatialTfGridGeneratorForward");
  api.gg_bwd = OfficialSym<GgBwdFn>("cudnnSpatialTfGridGeneratorBackward");
  api.create = OfficialSym<CreateHandleFn>("cudnnCreate");
  api.destroy = OfficialSym<DestroyHandleFn>("cudnnDestroy");
  api.create_tensor =
      OfficialSym<CreateTensorFn>("cudnnCreateTensorDescriptor");
  api.destroy_tensor =
      OfficialSym<DestroyTensorFn>("cudnnDestroyTensorDescriptor");
  api.set_tensor4d =
      OfficialSym<SetTensor4dFn>("cudnnSetTensor4dDescriptor");
  api.create_st =
      OfficialSym<CreateStFn>("cudnnCreateSpatialTransformerDescriptor");
  api.destroy_st =
      OfficialSym<DestroyStFn>("cudnnDestroySpatialTransformerDescriptor");
  api.set_st_nd =
      OfficialSym<SetStNdFn>("cudnnSetSpatialTransformerNdDescriptor");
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

struct StDesc {
  void* d = nullptr;
  const OfficialApi* api = nullptr;
  bool Set(int sampler, int dtype, const std::vector<int>& dims) {
    if (api == nullptr || api->create_st(&d) != 0) return false;
    if (api->set_st_nd(d, sampler, dtype, (int)dims.size(), dims.data()) !=
        0)
      return false;
    return true;
  }
  ~StDesc() {
    if (d && api) api->destroy_st(d);  // 纪律⑯：按值传参
  }
};

// ════════════════════════════════════════════════════════════════════════════
// GPU 夹具 + 比较 + 确定性输入（与 test_cudnn_c2b_misc.cc 同款）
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

// 非对称图案（逐槽不同值 —— 纪律⑧；插值系数判别）。
std::vector<double> PatternAsym(size_t n, double seed) {
  std::vector<double> v(n);
  for (size_t i = 0; i < n; ++i) {
    const double s = std::sin((double)(i + 1) * 12.9898 + seed * 78.233) *
                     43758.5453;
    v[i] = (s - std::floor(s)) * 6.0 - 3.0 + (double)i * 0.0137;
  }
  return v;
}

std::vector<float> ToF32(const std::vector<double>& v) {
  std::vector<float> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = static_cast<float>(v[i]);
  return out;
}

std::vector<double> FromF32(const std::vector<float>& v) {
  std::vector<double> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = (double)v[i];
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

// ── 非确定感知判据辅助（SA-0146 follow-up；PM 验收 flaky 修复）───────────────
//
// 背景：官方 gg_bwd（reduction 累加次序）与 sf_bwd dx（散射累加）**非确定**
// —— 同输入两次官方直调可差 1-ulp 级（PM 复跑 ×5：gg_bwd mismatch 3↔6、
// max_abs 4.77e-07↔3.81e-06 跨 run 变化 = 非确定铁证）。对非确定函数做
// bitwise（rtol=atol=0）断言必 racy。
//
// 判据（方案 A，非确定感知）：
//   band    = 官方 ×K 次直调的两两 max_abs 最大值（实测非确定带）；
//   floor   = kTerms · ulp(max|o1|)（首性原理最坏次序噪声上界：kTerms 个
//             项、每项舍入 ≤ ulp(部分和)/2 → 总噪声 ≤ kTerms·ulp/2；取
//             kTerms·ulp 为 2× 保守。覆盖 band=0 —— 非确定没在 K 次里显现）；
//   threshold = max(band, floor)；断言 |W 桩 − o1| ≤ threshold（逐元素）。
// 判别力：接线 bug（转错目标/垃圾指针/错符号）差 O(1) 量级 >> threshold
// （~1e-5..1e-4）→ 仍然抓得住。

// fp32 的 |v| 处 ulp：2^(floor(log2|v|) − 23)。
double F32Ulp(double v) {
  const double a = std::fabs(v);
  if (a == 0.0) return 0.0;
  return std::ldexp(1.0, (int)std::floor(std::log2(a)) - 23);
}

// 两向量最大绝对差（尺寸取 min）。
double MaxAbsDiff(const std::vector<double>& a, const std::vector<double>& b) {
  double m = 0.0;
  const size_t n = std::min(a.size(), b.size());
  for (size_t i = 0; i < n; ++i) {
    const double d = std::fabs(a[i] - b[i]);
    if (d > m) m = d;
  }
  return m;
}

// ════════════════════════════════════════════════════════════════════════════
// CPU 参照（double 域；独立交叉验证 —— 双独立互证的一翼；SA-0146 探针钉死的
// 语义：align_corners=true 逆变换 + floor + 零填充 + 逐通道）
// ════════════════════════════════════════════════════════════════════════════

// 单平面双线性采样（grid 值已是 fp32 量化后的 double）。
double RefSample(const std::vector<double>& plane, int H, int W, double gx,
                 double gy) {
  const double xpix = (gx + 1.0) * 0.5 * (double)(W - 1);
  const double ypix = (gy + 1.0) * 0.5 * (double)(H - 1);
  const double x0 = std::floor(xpix);
  const double y0 = std::floor(ypix);
  const double fx = xpix - x0;
  const double fy = ypix - y0;
  double acc = 0.0;
  for (int dyi = 0; dyi < 2; ++dyi) {
    const long long iy = (long long)y0 + dyi;
    if (iy < 0 || iy >= H) continue;  // 零填充
    const double wy = dyi ? fy : (1.0 - fy);
    for (int dxi = 0; dxi < 2; ++dxi) {
      const long long ix = (long long)x0 + dxi;
      if (ix < 0 || ix >= W) continue;
      const double wx = dxi ? fx : (1.0 - fx);
      acc += wx * wy * plane[(size_t)iy * (size_t)W + (size_t)ix];
    }
  }
  return acc;
}

// Sampler 前向参照：y = α·sample + β·y_old。
std::vector<double> RefSfFwd(const std::vector<double>& x, int N, int C,
                             int H, int W, const std::vector<double>& grid,
                             int OH, int OW, double alpha, double beta,
                             const std::vector<double>& yold) {
  std::vector<double> y((size_t)N * C * OH * OW, 0.0);
  for (int n = 0; n < N; ++n)
    for (int c = 0; c < C; ++c) {
      const std::vector<double> plane(
          x.begin() + (size_t)(n * C + c) * H * W,
          x.begin() + (size_t)(n * C + c) * H * W + H * W);
      for (int oh = 0; oh < OH; ++oh)
        for (int ow = 0; ow < OW; ++ow) {
          const size_t g = ((size_t)n * OH + oh) * OW + ow;
          const double s = RefSample(plane, H, W, grid[g * 2], grid[g * 2 + 1]);
          const size_t yi = ((size_t)n * C + c) * OH * OW + (size_t)oh * OW + ow;
          y[yi] = alpha * s + beta * yold[yi];
        }
    }
  return y;
}

// 测试网格构造器（内点非整数 —— 避开恰边界尖锐边；可加 OOB 面）。
// gx/gy 范围由调用方给（分数域）。
std::vector<float> MakeGrid(int N, int OH, int OW, double gx0, double gx1,
                            double gy0, double gy1) {
  std::vector<float> g((size_t)N * OH * OW * 2);
  for (int n = 0; n < N; ++n)
    for (int oh = 0; oh < OH; ++oh)
      for (int ow = 0; ow < OW; ++ow) {
        const size_t b = ((size_t)n * OH + oh) * OW + ow;
        const double t = OW > 1 ? (double)ow / (double)(OW - 1) : 0.5;
        const double u = OH > 1 ? (double)oh / (double)(OH - 1) : 0.5;
        g[b * 2] = (float)(gx0 + (gx1 - gx0) * t);
        g[b * 2 + 1] = (float)(gy0 + (gy1 - gy0) * u);
      }
  return g;
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 1：产物绑定（ELF 解析；场景 A/B 都跑）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnStfBinding, SamplerFwdGlobalThreeWeak) {
  const std::string path = PickCudnnProductPath();
  if (path.empty()) SKIP_TEST("产物 libcudnn.so.9 不在可执行文件目录（先构建）");
  // ① SamplerForward 强定义 → STB_GLOBAL（W→T 证明；本批唯一 hybrid）。
  {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        QueryDynamicSymbol(path, "cudnnSpatialTfSamplerForward");
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == SymbolBinding::kGlobal);
  }
  // ② 其余 3 个 = 出口维持 W（BdmmStayWeak 模式）：
  //    GridGenerator×2 = EP（stDesc 无 getter）；SamplerBackward = 诚实出口
  //    （官方 stDesc 验证门不可验证 —— probe3 c1–c6）。
  const char* weak3[] = {
      "cudnnSpatialTfGridGeneratorForward",
      "cudnnSpatialTfGridGeneratorBackward",
      "cudnnSpatialTfSamplerBackward",
  };
  int weak_defined = 0;
  for (const char* sym : weak3) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        QueryDynamicSymbol(path, sym);
    if (info.defined && info.binding == SymbolBinding::kWeak) ++weak_defined;
  }
  EXPECT_EQ(weak_defined, 3);
  // ③ 钩子面不缩（EP×2 的钩子保留但恒 0 —— W 桩不经过准入计数；
  //    可观测性由 W 桩的转发层调用计数满足）。
  const char* hooks[] = {
      "opencuda_cudnn_stf_admit_reset_stats",
      "opencuda_cudnn_stf_admit_reject_summary",
      "opencuda_cudnn_stf_gg_fwd_local_count",
      "opencuda_cudnn_stf_gg_bwd_local_count",
      "opencuda_cudnn_stf_sf_fwd_local_count",
      "opencuda_cudnn_stf_sf_bwd_local_count",
      "opencuda_cudnn_stf_sf_fwd_forward_count",
      "opencuda_cudnn_stf_sf_bwd_admit_reject_count",
  };
  for (const char* sym : hooks) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        QueryDynamicSymbol(path, sym);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == SymbolBinding::kGlobal);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 2：Sampler 前向数值（产物 vs 官方 + vs CPU 参照 —— 双独立互证）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnStfSfFwdNumerics, VsOfficialAndRef) {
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

  // 几何：x [2,3,4,5] → y [2,3,3,6]（输出形 ≠ 输入形 —— yDesc 驱动判据）。
  constexpr int N = 2, C = 3, H = 4, W = 5, OH = 3, OW = 6;
  constexpr size_t TotalX = (size_t)N * C * H * W;    // 120
  constexpr size_t TotalY = (size_t)N * C * OH * OW;  // 108
  const std::vector<double> x = PatternAsym(TotalX, 1.0);
  const std::vector<double> yold = PatternAsym(TotalY, 2.0);

  TensorDesc xd{nullptr, &official}, yd{nullptr, &official};
  ASSERT_TRUE(xd.Set4d(0, kDataFloat, N, C, H, W));
  ASSERT_TRUE(yd.Set4d(0, kDataFloat, N, C, OH, OW));
  StDesc st{nullptr, &official};
  ASSERT_TRUE(st.Set(kSamplerBilinear, kDataFloat, {N, C, H, W}));

  std::string err;
  const std::vector<float> xb = ToF32(x), yoldb = ToF32(yold);
  DeviceBuf XB, YOLD;
  ASSERT_TRUE(UploadDevice(xb.data(), xb.size() * 4, &XB, &err));
  ASSERT_TRUE(UploadDevice(yoldb.data(), yoldb.size() * 4, &YOLD, &err));

  // 三组网格：G1 内点收缩 / G2 G1+半像素移 / G3 含 OOB（零填充面）。
  struct GridCase {
    const char* name;
    std::vector<float> grid;
  };
  const GridCase cases[] = {
      {"G1_interior", MakeGrid(N, OH, OW, -0.6, 0.6, -0.5, 0.5)},
      {"G2_halfshift", [&] {
         std::vector<float> g = MakeGrid(N, OH, OW, -0.6, 0.6, -0.5, 0.5);
         for (size_t i = 0; i < g.size(); i += 2) g[i] += 0.25f;  // x 半像素移
         return g;
       }()},
      {"G3_oob", MakeGrid(N, OH, OW, -1.3, 1.3, -1.2, 1.1)},
  };
  const float alpha = 0.7f, beta = 0.3f;  // blend 已实现（任意值准入）

  for (const GridCase& gc : cases) {
    const std::vector<double> gridq = FromF32(gc.grid);  // 参照用 fp32 量化值
    DeviceBuf GRID, YP, YO;
    ASSERT_TRUE(UploadDevice(gc.grid.data(), gc.grid.size() * 4, &GRID, &err));
    // 产物侧（y 预填 y_old —— in/out）。
    product.reset();
    DeviceBuf YPB;
    ASSERT_TRUE(UploadDevice(yoldb.data(), yoldb.size() * 4, &YPB, &err));
    const int rc_p = product.sf_fwd(official.handle, st.d, &alpha, xd.d,
                                    XB.ptr, GRID.ptr, &beta, yd.d, YPB.ptr);
    SyncDefault();
    ASSERT_EQ(rc_p, kOcSuccess);
    EXPECT_EQ(product.sf_fwd_h.local(), (unsigned long long)1);
    EXPECT_EQ(product.sf_fwd_h.forward(), (unsigned long long)0);
    std::vector<float> yp(TotalY);
    ASSERT_TRUE(DownloadDevice(YPB, yp.data(), &err));
    // 官方侧（独立缓冲 —— 纪律⑩）。
    DeviceBuf YOB;
    ASSERT_TRUE(UploadDevice(yoldb.data(), yoldb.size() * 4, &YOB, &err));
    const int rc_o = official.sf_fwd(official.handle, st.d, &alpha, xd.d,
                                     XB.ptr, GRID.ptr, &beta, yd.d, YOB.ptr);
    SyncDefault();
    ASSERT_EQ(rc_o, kOcSuccess);
    std::vector<float> yo(TotalY);
    ASSERT_TRUE(DownloadDevice(YOB, yo.data(), &err));
    // CPU 参照（double）。
    const std::vector<double> yref =
        RefSfFwd(x, N, C, H, W, gridq, OH, OW, (double)alpha, (double)beta,
                 yold);
    const std::vector<double> YPD = FromF32(yp), YOD = FromF32(yo);
    char tag[96];
    std::snprintf(tag, sizeof(tag), "sf_fwd %s product-vs-official", gc.name);
    ExpectWithin(tag, YPD, YOD, rtol, atol);
    std::snprintf(tag, sizeof(tag), "sf_fwd %s product-vs-ref", gc.name);
    ExpectWithin(tag, YPD, yref, rtol, atol);
    std::snprintf(tag, sizeof(tag), "sf_fwd %s official-vs-ref", gc.name);
    ExpectWithin(tag, YOD, yref, rtol, atol);
  }
}

// 测试 3：SamplerBackward = 诚实出口 → W 弱桩的 wiring
//
// 官方 bwd 有 stDesc 验证门（stDesc 空间维 == dyDesc 空间维，否则 2000 ——
// probe3 c1–c6 钉死），stDesc 无 getter → 门不可验证 → 本地路径无法保证
// 错误透传（会伪造成功）→ 维持 W（详见 cudnn_stf_sampler.cc 文件头 +
// SA-0146.md §bwd-出口）。本测试：
//   ① W 桩转发与官方直调一致（dx 用 fp32 容差 —— 官方 dx 非确定；dgrid 用
//      非确定感知带判据 —— 官方 ×3 测带 + floor，不假设确定）；
//   ② stf 的 sf_bwd 钩子**恒 0**（W 桩不经过准入计数）。
// WEAK binding 断言在 CudnnStfBinding；本测试需改名副本 → 场景 B。
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnStfBwdWiring, WeakStubForwardIsBitwiseOfficial) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");
  // ⚠️ 官方 bwd 的 dx **非确定**（内部散射累加的次序噪声 —— 同输入两次
  // 官方调用实测 2/120 元素 1-ulp 差）→ dx 用 fp32 容差档比较。dgrid 的
  // 确定性**不再假设**（gg_bwd 事故教训：单次观察 ≠ 确定）→ 同方案 A
  // 非确定感知判据（官方 ×3 测带 + floor）。W 桩即官方代码路径，偏差只能
  // 来自官方自身非确定性。
  opencuda::kernel_test::Tolerance tol{};
  if (!LoadConvTolerance("fp32", &tol))
    SKIP_TEST("tolerance.json 缺 cudnn_conv fp32 档");

  constexpr int N = 2, C = 3, H = 4, W = 5, OH = 3, OW = 6;
  constexpr size_t TotalX = (size_t)N * C * H * W;
  constexpr size_t TotalY = (size_t)N * C * OH * OW;
  constexpr size_t TotalG = (size_t)N * OH * OW * 2;
  const std::vector<double> x = PatternAsym(TotalX, 3.0);
  const std::vector<double> dy = PatternAsym(TotalY, 4.0);
  const std::vector<double> dxold = PatternAsym(TotalX, 5.0);
  const std::vector<double> dgold = PatternAsym(TotalG, 6.0);
  const std::vector<float> gridb = MakeGrid(N, OH, OW, -0.6, 0.6, -0.5, 0.5);

  TensorDesc xd{nullptr, &official}, dxd{nullptr, &official};
  TensorDesc yd{nullptr, &official};
  ASSERT_TRUE(xd.Set4d(0, kDataFloat, N, C, H, W));
  ASSERT_TRUE(dxd.Set4d(0, kDataFloat, N, C, H, W));
  ASSERT_TRUE(yd.Set4d(0, kDataFloat, N, C, OH, OW));
  StDesc st{nullptr, &official};
  // stDesc 空间维 == dyDesc 空间维（官方 bwd 验证门 —— probe3 c1–c6；W 桩
  // 转发虽不经我们的准入，官方侧仍验证 → 给匹配形状）。
  ASSERT_TRUE(st.Set(kSamplerBilinear, kDataFloat, {N, C, OH, OW}));

  std::string err;
  const std::vector<float> xb = ToF32(x), dyb = ToF32(dy);
  const std::vector<float> dxoldb = ToF32(dxold), dgoldb = ToF32(dgold);
  DeviceBuf XB, DYB, GRID;
  ASSERT_TRUE(UploadDevice(xb.data(), xb.size() * 4, &XB, &err));
  ASSERT_TRUE(UploadDevice(dyb.data(), dyb.size() * 4, &DYB, &err));
  ASSERT_TRUE(UploadDevice(gridb.data(), gridb.size() * 4, &GRID, &err));
  const float alpha = 0.5f, beta = 0.25f, alphaD = 2.0f, betaD = 0.5f;

  // 产物侧（W 桩 → 转发层 → 官方）vs 官方侧 —— 独立缓冲（纪律⑩）。
  // dx：官方非确定（散射累加次序 —— 坑 P3：同输入两次官方调用 2/120 元素
  //     1-ulp 差）→ fp32 容差档比较。
  // dgrid：**不假设确定**（gg_bwd 事故教训：「dgrid 确定」曾基于单次观察，
  //     可能侥幸）→ 同方案 A 非确定感知：官方 ×3 测带 + floor。
  product.reset();
  DeviceBuf DXP, DGP, DXO, DGO, DXO2, DXO3, DGO2, DGO3;
  ASSERT_TRUE(UploadDevice(dxoldb.data(), dxoldb.size() * 4, &DXP, &err));
  ASSERT_TRUE(UploadDevice(dgoldb.data(), dgoldb.size() * 4, &DGP, &err));
  ASSERT_TRUE(UploadDevice(dxoldb.data(), dxoldb.size() * 4, &DXO, &err));
  ASSERT_TRUE(UploadDevice(dxoldb.data(), dxoldb.size() * 4, &DXO2, &err));
  ASSERT_TRUE(UploadDevice(dxoldb.data(), dxoldb.size() * 4, &DXO3, &err));
  ASSERT_TRUE(UploadDevice(dgoldb.data(), dgoldb.size() * 4, &DGO, &err));
  ASSERT_TRUE(UploadDevice(dgoldb.data(), dgoldb.size() * 4, &DGO2, &err));
  ASSERT_TRUE(UploadDevice(dgoldb.data(), dgoldb.size() * 4, &DGO3, &err));
  const int rc_p = product.sf_bwd(official.handle, st.d, &alpha, xd.d,
                                  XB.ptr, &beta, dxd.d, DXP.ptr, &alphaD,
                                  yd.d, DYB.ptr, GRID.ptr, &betaD, DGP.ptr);
  SyncDefault();
  ASSERT_EQ(rc_p, kOcSuccess);
  const int rc_o = official.sf_bwd(official.handle, st.d, &alpha, xd.d,
                                   XB.ptr, &beta, dxd.d, DXO.ptr, &alphaD,
                                   yd.d, DYB.ptr, GRID.ptr, &betaD, DGO.ptr);
  SyncDefault();
  ASSERT_EQ(rc_o, kOcSuccess);
  // 官方 ×2 追加直调（测 dgrid 非确定带）。⚠️ dx/dgrid 都是 in/out（β/βD
  // blend 读旧值）→ o2/o3 必须用**独立** dx 缓冲（DXO2/DXO3）—— 复用 DXO
  // 会让 o2 的 dx_old = o1 的结果 → 系统性偏差（本修复前的 bug：max_abs
  // 1.1、120/120 恒定 mismatch）。
  const int rc_o2 = official.sf_bwd(official.handle, st.d, &alpha, xd.d,
                                    XB.ptr, &beta, dxd.d, DXO2.ptr, &alphaD,
                                    yd.d, DYB.ptr, GRID.ptr, &betaD, DGO2.ptr);
  SyncDefault();
  const int rc_o3 = official.sf_bwd(official.handle, st.d, &alpha, xd.d,
                                    XB.ptr, &beta, dxd.d, DXO3.ptr, &alphaD,
                                    yd.d, DYB.ptr, GRID.ptr, &betaD, DGO3.ptr);
  SyncDefault();
  ASSERT_EQ(rc_o2, kOcSuccess);
  ASSERT_EQ(rc_o3, kOcSuccess);
  std::vector<float> dxp(TotalX), dgp(TotalG);
  std::vector<float> dxo(TotalX), dgo(TotalG), dgo2(TotalG), dgo3(TotalG);
  ASSERT_TRUE(DownloadDevice(DXP, dxp.data(), &err));
  ASSERT_TRUE(DownloadDevice(DGP, dgp.data(), &err));
  ASSERT_TRUE(DownloadDevice(DXO, dxo.data(), &err));
  ASSERT_TRUE(DownloadDevice(DGO, dgo.data(), &err));
  ASSERT_TRUE(DownloadDevice(DGO2, dgo2.data(), &err));
  ASSERT_TRUE(DownloadDevice(DGO3, dgo3.data(), &err));
  ExpectWithin("sf_bwd W-stub dx vs official (fp32 tol)", FromF32(dxp),
               FromF32(dxo), tol.rtol, tol.atol);
  {
    const std::vector<double> dgpD = FromF32(dgp);
    const std::vector<double> dgoD = FromF32(dgo);
    const std::vector<double> dgo2D = FromF32(dgo2);
    const std::vector<double> dgo3D = FromF32(dgo3);
    const double band = std::max(
        {MaxAbsDiff(dgoD, dgo2D), MaxAbsDiff(dgoD, dgo3D),
         MaxAbsDiff(dgo2D, dgo3D)});
    double max_abs_o1 = 0.0;
    for (double v : dgoD) max_abs_o1 = std::max(max_abs_o1, std::fabs(v));
    // kTerms = 4·C：dgrid 每输出元素已知归约 = C 通道；×4 余量覆盖官方内部
    // 结构未知（首性原理上界的保守放大 —— 与 gg_bwd 的 H·W 同量级纪律）。
    const int kTerms = 4 * C;
    const double floor_nd = (double)kTerms * F32Ulp(max_abs_o1);
    const double threshold = std::max(band, floor_nd);
    std::printf("    [band] sf_bwd dgrid band=%.3e floor=%.3e (kTerms=%d) threshold=%.3e\n",
                band, floor_nd, kTerms, threshold);
    ExpectWithin("sf_bwd W-stub dgrid vs official (nondet band)", dgpD, dgoD,
                 0.0, threshold);
  }

  // ② sf_bwd 钩子恒 0（W 桩不经过准入计数）。
  EXPECT_EQ(product.sf_bwd_h.local(), (unsigned long long)0);
  EXPECT_EQ(product.sf_bwd_h.forward(), (unsigned long long)0);
  EXPECT_EQ(product.sf_bwd_h.fail(), (unsigned long long)0);
  for (int reason = 0; reason <= kRjLaunchFail; ++reason) {
    EXPECT_EQ(product.sf_bwd_h.reject(reason), (unsigned long long)0);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 4：路由（准入→本地；退化→转发 + reason Δ + rc 与官方一致）
// ⚠️ 段错误路径（NULL stDesc / sf_fwd 的 NULL alpha/beta/xDesc/yDesc /
//    设备指针 alpha）严禁进本文件（§9.2.1 第 3 条 —— err 矩阵钉死）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnStfRouting, AdmitRejectForward) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  constexpr int N = 2, C = 3, H = 4, W = 5, OH = 3, OW = 6;
  constexpr size_t TotalX = (size_t)N * C * H * W;
  constexpr size_t TotalY = (size_t)N * C * OH * OW;
  const std::vector<double> x = PatternAsym(TotalX, 7.0);
  const std::vector<float> xb = ToF32(x);
  const std::vector<float> gridb = MakeGrid(N, OH, OW, -0.6, 0.6, -0.5, 0.5);
  const std::vector<float> yoldb(TotalY, 0.0f);

  TensorDesc xd{nullptr, &official}, yd{nullptr, &official};
  ASSERT_TRUE(xd.Set4d(0, kDataFloat, N, C, H, W));
  ASSERT_TRUE(yd.Set4d(0, kDataFloat, N, C, OH, OW));
  StDesc st{nullptr, &official};
  ASSERT_TRUE(st.Set(kSamplerBilinear, kDataFloat, {N, C, H, W}));
  // DOUBLE desc（非准入 dtype）。
  TensorDesc xdd{nullptr, &official}, ydd{nullptr, &official};
  ASSERT_TRUE(xdd.Set4d(0, kDataDouble, N, C, H, W));
  ASSERT_TRUE(ydd.Set4d(0, kDataDouble, N, C, OH, OW));
  StDesc st_d{nullptr, &official};
  ASSERT_TRUE(st_d.Set(kSamplerBilinear, kDataDouble, {N, C, H, W}));

  std::string err;
  DeviceBuf XB, GRID, YP;
  ASSERT_TRUE(UploadDevice(xb.data(), xb.size() * 4, &XB, &err));
  ASSERT_TRUE(UploadDevice(gridb.data(), gridb.size() * 4, &GRID, &err));
  ASSERT_TRUE(UploadDevice(yoldb.data(), yoldb.size() * 4, &YP, &err));
  const float alpha = 1.0f, beta = 0.0f;

  // ① 准入 → local Δ=1。
  product.reset();
  {
    const int rc = product.sf_fwd(official.handle, st.d, &alpha, xd.d, XB.ptr,
                                  GRID.ptr, &beta, yd.d, YP.ptr);
    SyncDefault();
    ASSERT_EQ(rc, kOcSuccess);
    EXPECT_EQ(product.sf_fwd_h.local(), (unsigned long long)1);
    EXPECT_EQ(product.sf_fwd_h.forward(), (unsigned long long)0);
  }
  // ② DOUBLE dtype → reject(data_type) + forwarded；rc 与官方一致（官方 0）。
  {
    product.reset();
    std::vector<double> xd_d(TotalX, 0.0), y_d(TotalY, 0.0);
    DeviceBuf XDD, YDD, GRIDD;
    ASSERT_TRUE(UploadDevice(xd_d.data(), xd_d.size() * 8, &XDD, &err));
    ASSERT_TRUE(UploadDevice(y_d.data(), y_d.size() * 8, &YDD, &err));
    // grid 也按 double 缓冲（stDesc DOUBLE 面 —— 官方值级全对，sf_dtype 探针）。
    std::vector<double> grid_d(gridb.size());
    for (size_t i = 0; i < gridb.size(); ++i) grid_d[i] = (double)gridb[i];
    ASSERT_TRUE(UploadDevice(grid_d.data(), grid_d.size() * 8, &GRIDD, &err));
    const double alpha_d = 1.0, beta_d = 0.0;
    const int rc_p = product.sf_fwd(official.handle, st_d.d, &alpha_d, xdd.d,
                                    XDD.ptr, GRIDD.ptr, &beta_d, ydd.d,
                                    YDD.ptr);
    SyncDefault();
    const int rc_o = official.sf_fwd(official.handle, st_d.d, &alpha_d, xdd.d,
                                     XDD.ptr, GRIDD.ptr, &beta_d, ydd.d,
                                     YDD.ptr);
    SyncDefault();
    EXPECT_EQ(rc_p, rc_o);  // 官方 DOUBLE rc=0 → 我们转发 → 0。
    EXPECT_EQ(product.sf_fwd_h.local(), (unsigned long long)0);
    EXPECT_EQ(product.sf_fwd_h.reject(kRjDataType), (unsigned long long)1);
    EXPECT_EQ(product.sf_fwd_h.forward(), (unsigned long long)1);
  }
  // ③ NULL grid → reject(null_pointer)；rc 与官方一致（官方 2000 —— err
  //    矩阵钉死的安全面；段错误面不进本文件）。
  {
    product.reset();
    const int rc_p = product.sf_fwd(official.handle, st.d, &alpha, xd.d,
                                    XB.ptr, nullptr, &beta, yd.d, YP.ptr);
    SyncDefault();
    const int rc_o = official.sf_fwd(official.handle, st.d, &alpha, xd.d,
                                     XB.ptr, nullptr, &beta, yd.d, YP.ptr);
    SyncDefault();
    EXPECT_EQ(rc_p, rc_o);
    EXPECT_EQ(rc_o, kOcBadParam);  // 官方 NULL grid → 2000（err 矩阵）。
    EXPECT_EQ(product.sf_fwd_h.reject(kRjNullPointer), (unsigned long long)1);
    EXPECT_EQ(product.sf_fwd_h.forward(), (unsigned long long)1);
  }
  // ④ NULL handle → reject(null_handle)；rc 与官方一致（官方 2000）。
  {
    product.reset();
    const int rc_p = product.sf_fwd(nullptr, st.d, &alpha, xd.d, XB.ptr,
                                    GRID.ptr, &beta, yd.d, YP.ptr);
    SyncDefault();
    const int rc_o = official.sf_fwd(nullptr, st.d, &alpha, xd.d, XB.ptr,
                                     GRID.ptr, &beta, yd.d, YP.ptr);
    SyncDefault();
    EXPECT_EQ(rc_p, rc_o);
    EXPECT_EQ(rc_o, kOcBadParam);
    EXPECT_EQ(product.sf_fwd_h.reject(kRjNullHandle), (unsigned long long)1);
  }
  // ⑤（原 bwd 用例已随 SamplerBackward → W 出口移除 —— W 桩不经过准入计数，
  //    其 wiring 由 CudnnStfBwdWiring 覆盖。）
}

// ════════════════════════════════════════════════════════════════════════════
// 测试 5：EP×2 = W 弱桩的 wiring（C2b 裁决 #3 判例）
//
// GridGenerator×2 **无强定义** —— 产物里的它们是生成器弱桩（名称级蹦床 →
// 转发层 → 官方）。本测试：
//   ① W 桩转发与官方直调**字节级一致**（grid / dtheta）；
//   ② stf 准入钩子对二者**恒 0**（W 桩不经过准入计数）。
// WEAK binding 断言在 CudnnStfBinding（场景 A/B 都跑）；本测试需改名副本
// （W 桩转发目标）→ 场景 B。
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnStfEpWiring, WeakStubForwardIsBitwiseOfficial) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready() || official.handle == nullptr)
    SKIP_TEST(kNotReadySkipReason);
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  constexpr int N = 2, C = 3, H = 4, W = 5;
  constexpr size_t TotalG = (size_t)N * H * W * 2;  // 80
  // 非平凡 theta（每样本不同 —— gg_theta 探针判据）。
  std::vector<float> theta(2 * 6);
  const double t0[6] = {0.8, -0.3, 0.1, 0.2, 0.9, -0.4};
  const double t1[6] = {-0.5, 0.25, 0.7, 0.6, 0.4, -0.2};
  for (int i = 0; i < 6; ++i) {
    theta[i] = (float)t0[i];
    theta[6 + i] = (float)t1[i];
  }
  // dgrid（bwd 输入）。
  std::vector<float> dgrid = ToF32(PatternAsym(TotalG, 9.0));

  StDesc st{nullptr, &official};
  ASSERT_TRUE(st.Set(kSamplerBilinear, kDataFloat, {N, C, H, W}));

  std::string err;
  DeviceBuf THETA, DGRID;
  ASSERT_TRUE(UploadDevice(theta.data(), theta.size() * 4, &THETA, &err));
  ASSERT_TRUE(UploadDevice(dgrid.data(), dgrid.size() * 4, &DGRID, &err));

  // ① gg_fwd：W 桩 vs 官方直调（独立缓冲 —— 纪律⑩）。
  product.reset();
  DeviceBuf GPP, GOO;
  std::vector<float> sentinel(TotalG, -1234.5f);
  ASSERT_TRUE(UploadDevice(sentinel.data(), sentinel.size() * 4, &GPP, &err));
  ASSERT_TRUE(UploadDevice(sentinel.data(), sentinel.size() * 4, &GOO, &err));
  const int rc_p = product.gg_fwd(official.handle, st.d, THETA.ptr, GPP.ptr);
  SyncDefault();
  ASSERT_EQ(rc_p, kOcSuccess);
  const int rc_o = official.gg_fwd(official.handle, st.d, THETA.ptr, GOO.ptr);
  SyncDefault();
  ASSERT_EQ(rc_o, kOcSuccess);
  std::vector<float> gp(TotalG), go(TotalG);
  ASSERT_TRUE(DownloadDevice(GPP, gp.data(), &err));
  ASSERT_TRUE(DownloadDevice(GOO, go.data(), &err));
  ExpectWithin("gg_fwd W-stub vs official (bitwise)", FromF32(gp), FromF32(go),
               0.0, 0.0);
  // 写入区非 sentinel（真的算了）。
  size_t sentinel_left = 0;
  for (float v : gp) if (v == -1234.5f) ++sentinel_left;
  EXPECT_EQ(sentinel_left, (size_t)0);

  // ② gg_bwd：W 桩 vs 官方直调 —— **非确定感知判据**（方案 A）。
  //    ⚠️ 官方 gg_bwd 非确定（reduction 累加次序噪声 —— PM 验收复跑 ×5：
  //    mismatch 3↔6、max_abs 4.77e-07↔3.81e-06 跨 run 变化 = 铁证）→
  //    bitwise 断言必 racy（本节修复的 bug；与 sf_bwd dx 同型 —— 坑 P3 漏网
  //    同类）。判据见文件上方「非确定感知判据辅助」注释：
  //    官方 ×3 测带 band = 两两 max_abs 最大；floor = kTerms·ulp(max|o1|)，
  //    kTerms = H·W（gg_bwd 每输出元素的累加项数；首性原理最坏次序噪声
  //    上界的 2× 保守）；threshold = max(band, floor)；断言 W 桩 ≤ threshold。
  //    接线 bug 差 O(1) >> threshold（~1e-4）→ 判别力保留。
  product.reset();
  DeviceBuf DTP, DTO1, DTO2, DTO3;
  std::vector<float> dtsent(12, -777.0f);
  ASSERT_TRUE(UploadDevice(dtsent.data(), dtsent.size() * 4, &DTP, &err));
  ASSERT_TRUE(UploadDevice(dtsent.data(), dtsent.size() * 4, &DTO1, &err));
  ASSERT_TRUE(UploadDevice(dtsent.data(), dtsent.size() * 4, &DTO2, &err));
  ASSERT_TRUE(UploadDevice(dtsent.data(), dtsent.size() * 4, &DTO3, &err));
  const int rc_pb = product.gg_bwd(official.handle, st.d, DGRID.ptr, DTP.ptr);
  SyncDefault();
  ASSERT_EQ(rc_pb, kOcSuccess);
  const int rc_o1 = official.gg_bwd(official.handle, st.d, DGRID.ptr, DTO1.ptr);
  SyncDefault();
  const int rc_o2 = official.gg_bwd(official.handle, st.d, DGRID.ptr, DTO2.ptr);
  SyncDefault();
  const int rc_o3 = official.gg_bwd(official.handle, st.d, DGRID.ptr, DTO3.ptr);
  SyncDefault();
  ASSERT_EQ(rc_o1, kOcSuccess);
  ASSERT_EQ(rc_o2, kOcSuccess);
  ASSERT_EQ(rc_o3, kOcSuccess);
  std::vector<float> dtp(12), dto1(12), dto2(12), dto3(12);
  ASSERT_TRUE(DownloadDevice(DTP, dtp.data(), &err));
  ASSERT_TRUE(DownloadDevice(DTO1, dto1.data(), &err));
  ASSERT_TRUE(DownloadDevice(DTO2, dto2.data(), &err));
  ASSERT_TRUE(DownloadDevice(DTO3, dto3.data(), &err));
  const std::vector<double> dtpD = FromF32(dtp);
  const std::vector<double> dto1D = FromF32(dto1);
  const std::vector<double> dto2D = FromF32(dto2);
  const std::vector<double> dto3D = FromF32(dto3);
  const double band = std::max(
      {MaxAbsDiff(dto1D, dto2D), MaxAbsDiff(dto1D, dto3D),
       MaxAbsDiff(dto2D, dto3D)});
  double max_abs_o1 = 0.0;
  for (double v : dto1D) max_abs_o1 = std::max(max_abs_o1, std::fabs(v));
  const int kTerms = H * W;  // gg_bwd 每输出元素累加项数（H·W 个空间位置）
  const double floor_nd = (double)kTerms * F32Ulp(max_abs_o1);
  const double threshold = std::max(band, floor_nd);
  std::printf("    [band] gg_bwd band=%.3e floor=%.3e (kTerms=%d) threshold=%.3e\n",
              band, floor_nd, kTerms, threshold);
  ExpectWithin("gg_bwd W-stub vs official (nondet band)", dtpD, dto1D, 0.0,
               threshold);

  // ③ stf 的 gg 钩子恒 0（W 桩不经过准入计数）。
  EXPECT_EQ(product.gg_fwd_h.local(), (unsigned long long)0);
  EXPECT_EQ(product.gg_fwd_h.forward(), (unsigned long long)0);
  EXPECT_EQ(product.gg_fwd_h.fail(), (unsigned long long)0);
  EXPECT_EQ(product.gg_bwd_h.local(), (unsigned long long)0);
  EXPECT_EQ(product.gg_bwd_h.forward(), (unsigned long long)0);
  EXPECT_EQ(product.gg_bwd_h.fail(), (unsigned long long)0);
  for (int reason = 0; reason <= kRjLaunchFail; ++reason) {
    EXPECT_EQ(product.gg_fwd_h.reject(reason), (unsigned long long)0);
    EXPECT_EQ(product.gg_bwd_h.reject(reason), (unsigned long long)0);
  }
}

}  // namespace
