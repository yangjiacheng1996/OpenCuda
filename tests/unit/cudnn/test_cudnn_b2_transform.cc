// OpenCuda · 单元测试 · cuDNN 批 B2 transform 族（SA-0140 · T-cudnn-v1-b2-transform）
//
// 被测符号（3 个，src/libcudart/cudnn/cudnn_b2_*.cc 的强定义）：
//   cudnnIm2Col · cudnnTransformTensor · cudnnTransformTensorEx
//
// ── 三层验证（与 test_cudnn_b1_smallops.cc 同构）──────────────────────────────
//   1. **产物绑定**（CudnnB2TransformBinding）：3 符号在产物 .dynsym 里必须
//      STB_GLOBAL 强定义（不是弱桩）—— W→T 的直接验证。**文件级 ELF 解析**，
//      不需 dlopen / GPU / 改名副本 → 场景 A/B 都跑。
//   2. **数值差分**（逐符号族）：产物 vs 官方（容差档）+ 产物 vs 主机参考
//      （独立交叉 —— 双独立互证，各自独立正确）。需 GPU + 改名副本。
//      im2col = 纯数据搬运（无算术）→ **字节级精确比对**（tolerance.json
//      rules.bytes 的「纯数据搬运」语义 —— 不是把计算 bitwise 当验收标准，
//      搬运的正确性定义就是字节一致）。
//   3. **路由**（准入→本地钩子 Δ；退化/NULL→转发 + reason Δ）。需改名副本。
//
// ── 场景 A/B 双验（红线 C）──────────────────────────────────────────────────────
//   场景 A（无 OPENCUDA_REAL_LIB_DIR、/opt/opencuda/cuda-real 不存在）：
//     绑定测试照跑；数值/路由测试**优雅 SKIP**（缺改名副本）。
//   场景 B：全套跑。
//
// ── 硬规矩对照（§9.2.1）────────────────────────────────────────────────────────
//   * 第 2 条：描述符/句柄/设备缓冲用完即销毁（RAII + 显式清理）；
//   * 第 3 条：**cudnnIm2Col 的 NULL handle / NULL xDesc / NULL wDesc /
//     NULL convDesc 官方段错误**（SA-0140 探针实证 exit=139）—— 这些路径
//     **不进**任何用例；路由测试只测 im2col 的 NULL x / NULL colBuffer（官方
//     2000，探针实证不崩溃）与 transform/Ex 的 NULL 系（官方全 2000）；
//   * 第 4 条：不伪造句柄 —— 出参哨兵只用作「未写入」标记，绝不解引用；
//   * 第 5 条：失败路径出参「原样透传」—— 断言输出保持哨兵。
//
// ── 为什么声明要「转录」而不是 include <cudnn.h> ─────────────────────────────
//
// 单测目标 opencuda_unit_tests 的 include 路径**没有** cuDNN 头目录 → 本文件按
// 官方公开头文件抄录声明（AGENTS.md §7.2「引用官方头文件只复制声明」）。
// 出处：pip nvidia-cudnn-cu13 的官方头（cuDNN 9.24.0）。数值改动 = 改变测试语义。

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

namespace {

using opencuda::cublas_test::QueryDynamicSymbol;
using opencuda::cublas_test::RenamedCopyPath;
using opencuda::cublas_test::SymbolBinding;

// ════════════════════════════════════════════════════════════════════════════
// 官方类型/数值转录（出处：cuDNN 9.24.0 官方公开头文件，只抄声明与数值）
// ════════════════════════════════════════════════════════════════════════════
constexpr int kOcSuccess = 0;
constexpr int kOcBadParam = 2000;
constexpr int kOcNotSupported = 3000;

struct OcTensorStruct;
struct OcContext;
struct OcFilterStruct;
struct OcConvStruct;
struct OcTransStruct;
using OcTensorDesc = OcTensorStruct*;
using OcHandle = OcContext*;
using OcFilterDesc = OcFilterStruct*;
using OcConvDesc = OcConvStruct*;
using OcTransDesc = OcTransStruct*;

// cudnnDataType_t（本文件用到的）。
constexpr int kDataFloat = 0;
constexpr int kDataDouble = 1;
constexpr int kDataHalf = 2;
constexpr int kDataInt8 = 3;
constexpr int kDataBf16 = 9;

// cudnnTensorFormat_t。
constexpr int kFormatNchw = 0;
constexpr int kFormatNhwc = 1;

// cudnnConvolutionMode_t（⚠️ 与直觉相反：CONVOLUTION=0，CROSS_CORRELATION=1
// —— 官方公开头 cudnn_graph.h 钉死，SA-0140 探针 gaps6/gaps7 复核：
// setter 传 CROSS_CORRELATION → getter 回读 1）。
constexpr int kConvolution = 0;
constexpr int kCrossCorrelation = 1;

constexpr char kCudnnSoname[] = "libcudnn.so.9";

const char* kNotReadySkipReason =
    "产物或官方改名副本未就绪（补救：① 先跑 tools/forward/prepare_real_libs.py "
    "准备改名副本；② 或 export OPENCUDA_REAL_LIB_DIR=<含改名副本的目录>）";

// ════════════════════════════════════════════════════════════════════════════
// 函数指针类型（参数/返回按官方声明转录；枚举用 int 承载 —— ABI 逐位一致）
// ════════════════════════════════════════════════════════════════════════════
using Im2ColFn = int (*)(OcHandle, OcTensorDesc, const void*, OcFilterDesc,
                         OcConvDesc, void*);
using TransformFn = int (*)(OcHandle, const void*, OcTensorDesc, const void*,
                            const void*, OcTensorDesc, void*);
using TransformExFn = int (*)(OcHandle, OcTransDesc, const void*, OcTensorDesc,
                              const void*, const void*, OcTensorDesc, void*);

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
using CreateTransFn = int (*)(OcTransDesc*);
using DestroyTransFn = int (*)(OcTransDesc);
using SetTransFn = int (*)(OcTransDesc, uint32_t, int, const int32_t*,
                           const int32_t*, const uint32_t*, int);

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
  Im2ColFn im2col = nullptr;
  TransformFn transform = nullptr;
  TransformExFn transform_ex = nullptr;
  SymHooks im2col_h, transform_h, transform_ex_h;
  ResetFn reset = nullptr;
  SummaryFn summary = nullptr;
  std::string path;

  bool Ready() const {
    return !path.empty() && im2col && transform && transform_ex && reset &&
           im2col_h.Ready() && transform_h.Ready() && transform_ex_h.Ready();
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
  api.im2col = reinterpret_cast<Im2ColFn>(dlsym(handle, "cudnnIm2Col"));
  api.transform =
      reinterpret_cast<TransformFn>(dlsym(handle, "cudnnTransformTensor"));
  api.transform_ex =
      reinterpret_cast<TransformExFn>(dlsym(handle, "cudnnTransformTensorEx"));
  api.reset = reinterpret_cast<ResetFn>(
      dlsym(handle, "opencuda_cudnn_b2_admit_reset_stats"));
  api.summary = reinterpret_cast<SummaryFn>(
      dlsym(handle, "opencuda_cudnn_b2_admit_reject_summary"));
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
  hooks(&api.im2col_h, "opencuda_cudnn_b2_im2col");
  hooks(&api.transform_h, "opencuda_cudnn_b2_transform_tensor");
  hooks(&api.transform_ex_h, "opencuda_cudnn_b2_transform_tensor_ex");
  return api;
}

struct OfficialApi {
  Im2ColFn im2col = nullptr;
  TransformFn transform = nullptr;
  TransformExFn transform_ex = nullptr;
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
  CreateTransFn create_trans = nullptr;
  DestroyTransFn destroy_trans = nullptr;
  SetTransFn set_trans = nullptr;

  bool Ready() const {
    return im2col && transform && transform_ex && create_handle &&
           destroy_handle && create_tensor && destroy_tensor && set_tensor &&
           create_filter && destroy_filter && set_filter && create_conv &&
           destroy_conv && set_conv && create_trans && destroy_trans &&
           set_trans;
  }
};

OfficialApi LoadOfficial() {
  OfficialApi api;
  api.im2col = OfficialSym<Im2ColFn>("cudnnIm2Col");
  api.transform = OfficialSym<TransformFn>("cudnnTransformTensor");
  api.transform_ex = OfficialSym<TransformExFn>("cudnnTransformTensorEx");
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
  api.create_trans =
      OfficialSym<CreateTransFn>("cudnnCreateTensorTransformDescriptor");
  api.destroy_trans =
      OfficialSym<DestroyTransFn>("cudnnDestroyTensorTransformDescriptor");
  api.set_trans =
      OfficialSym<SetTransFn>("cudnnSetTensorTransformDescriptor");
  return api;
}

// ════════════════════════════════════════════════════════════════════════════
// GPU 夹具 + 容差 + 比较 + 确定性输入（与 test_cudnn_b1_smallops.cc 同款）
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

struct Tolerance {
  double rtol = 0.0;
  double atol = 0.0;
};

bool LoadCudnnTolerance(Tolerance* out) {
  std::string trace;
  const std::string path = ::opencuda::test::ResolveToleranceJsonPath(&trace);
  if (path.empty()) {
    std::fprintf(stderr, "    [tol] %s\n", trace.c_str());
    return false;
  }
  std::FILE* file = std::fopen(path.c_str(), "rb");
  if (file == nullptr) {
    return false;
  }
  std::string text;
  char buffer[4096];
  size_t got = 0;
  while ((got = std::fread(buffer, 1, sizeof(buffer), file)) > 0) {
    text.append(buffer, got);
  }
  std::fclose(file);
  const size_t lib = text.find("\"libcudnn.so.9\"");
  if (lib == std::string::npos) {
    return false;
  }
  const size_t numeric = text.find("\"numeric\"", lib);
  if (numeric == std::string::npos) {
    return false;
  }
  const size_t rtol_at = text.find("\"rtol\"", numeric);
  const size_t atol_at = text.find("\"atol\"", numeric);
  if (rtol_at == std::string::npos || atol_at == std::string::npos) {
    return false;
  }
  const size_t rtol_colon = text.find(':', rtol_at);
  const size_t atol_colon = text.find(':', atol_at);
  if (rtol_colon == std::string::npos || atol_colon == std::string::npos) {
    return false;
  }
  char* end = nullptr;
  out->rtol = std::strtod(text.c_str() + rtol_colon + 1, &end);
  if (end == text.c_str() + rtol_colon + 1) {
    return false;
  }
  out->atol = std::strtod(text.c_str() + atol_colon + 1, &end);
  if (end == text.c_str() + atol_colon + 1) {
    return false;
  }
  return out->rtol > 0.0 && out->atol > 0.0;
}

// CPU 参考比较的容差选择（B1 同款）：HALF/BFLOAT16 用 half 档（1e-2）；
// FLOAT/DOUBLE 用库级档。⚠️ 只用于「产物 vs CPU 参考」；「产物 vs 官方」
// 始终用库级档（两者同精度）。
Tolerance CpuRefTol(int dtype, const Tolerance& tol) {
  if (dtype == kDataHalf || dtype == kDataBf16) {
    return Tolerance{1.0e-2, 1.0e-2};
  }
  return tol;
}

size_t DtypeSize(int dtype) {
  switch (dtype) {
    case kDataFloat: return 4;
    case kDataDouble: return 8;
    case kDataHalf: return 2;
    case kDataInt8: return 1;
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
      case kDataInt8: { int8_t x = (int8_t)v; std::memcpy(p, &x, 1); break; }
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
      case kDataInt8: { int8_t x; std::memcpy(&x, p, 1); out[i] = x; break; }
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
                     const Tolerance& tol) {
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

// 字节级比较（纯搬运符号用 —— im2col）。
size_t CompareBytes(const std::vector<unsigned char>& a,
                    const std::vector<unsigned char>& b) {
  size_t diff = 0;
  const size_t n = std::min(a.size(), b.size());
  for (size_t i = 0; i < n; ++i) {
    if (a[i] != b[i]) ++diff;
  }
  return diff + (a.size() != b.size() ? 1 : 0);
}

// 确定性输入（固定种子；多槽不同值 —— 纪律⑧）。
std::vector<double> PatternValues(size_t n) {
  static const double kPat[] = {0.0,   1.0,  -1.0,  0.5,  -0.25,
                                2.0,   -3.0, 4.5,   0.125, -0.75,
                                8.0,   -0.0, 3.25,  -2.5,  0.0625};
  std::vector<double> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = kPat[i % 15];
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
  std::vector<OcTransDesc> trans;
  ~Fixtures() {
    if (off == nullptr) return;
    for (OcTensorDesc t : tens) off->destroy_tensor(t);
    for (OcFilterDesc f : filters) off->destroy_filter(f);
    for (OcConvDesc c : convs) off->destroy_conv(c);
    for (OcTransDesc t : trans) off->destroy_trans(t);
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
                      int mode = kCrossCorrelation) {
    OcConvDesc c = nullptr;
    if (off->create_conv(&c) != kOcSuccess || c == nullptr) return nullptr;
    convs.push_back(c);
    if (off->set_conv(c, (int)dil.size(), pad.data(), stride.data(),
                      dil.data(), mode, kDataFloat) != kOcSuccess) {
      return nullptr;
    }
    return c;
  }
  OcTransDesc MakeTrans(uint32_t nb_dims, int dest_format,
                        const std::vector<int32_t>& pad_b,
                        const std::vector<int32_t>& pad_a,
                        const std::vector<uint32_t>& fold, int direction = 0) {
    OcTransDesc t = nullptr;
    if (off->create_trans(&t) != kOcSuccess || t == nullptr) return nullptr;
    trans.push_back(t);
    if (off->set_trans(t, nb_dims, dest_format,
                       pad_b.empty() ? nullptr : pad_b.data(),
                       pad_a.empty() ? nullptr : pad_a.data(),
                       fold.empty() ? nullptr : fold.data(),
                       direction) != kOcSuccess) {
      return nullptr;
    }
    return t;
  }
};

// ════════════════════════════════════════════════════════════════════════════
// CPU 参考（独立交叉验证用 —— 双独立互证的「另一条路径」）
// ════════════════════════════════════════════════════════════════════════════

// im2col 参考（legacy 布局 H1）：col[j·npq + n·P·Q + p·Q + q] =
// x[n,c, p·sh + r·dh − ph, q·sw + s·dw − pw]，越界 → 0。纯搬运（double 域）。
std::vector<double> RefIm2Col(const std::vector<double>& x, int n_count,
                              int c_count, int h_size, int w_size, int r_size,
                              int s_size, int pad_h, int pad_w, int stride_h,
                              int stride_w, int dil_h, int dil_w) {
  const int p = (h_size + 2 * pad_h - dil_h * (r_size - 1) - 1) / stride_h + 1;
  const int q = (w_size + 2 * pad_w - dil_w * (s_size - 1) - 1) / stride_w + 1;
  const long long npq = (long long)n_count * p * q;
  const long long total = (long long)c_count * r_size * s_size * npq;
  std::vector<double> out(total, 0.0);
  for (long long index = 0; index < total; ++index) {
    const long long j = index / npq;
    const long long colidx = index - j * npq;
    const long long nn = colidx / ((long long)p * q);
    const long long rem = colidx - nn * ((long long)p * q);
    const long long pp = rem / q;
    const long long qq = rem - pp * q;
    const long long cc = j / ((long long)r_size * s_size);
    const long long rs = j - cc * ((long long)r_size * s_size);
    const long long rr = rs / s_size;
    const long long ss = rs - rr * s_size;
    const long long ih = pp * stride_h + rr * dil_h - pad_h;
    const long long iw = qq * stride_w + ss * dil_w - pad_w;
    if (ih >= 0 && ih < h_size && iw >= 0 && iw < w_size) {
      const long long x_index =
          ((nn * c_count + cc) * h_size + ih) * w_size + iw;
      out[index] = x[x_index];
    }
  }
  return out;
}

// transform 参考：y = α·x + β·y（同形同布局）。
std::vector<double> RefTransform(const std::vector<double>& x,
                                 const std::vector<double>& y, double alpha,
                                 double beta) {
  std::vector<double> out(x.size());
  for (size_t i = 0; i < x.size(); ++i) {
    out[i] = alpha * x[i] + beta * y[i];
  }
  return out;
}

// Ex NHWC 参考：dest 物理序 ((n·H+h)·W+w)·C+c ← src NCHW ((n·C+c)·H+h)·W+w。
std::vector<double> RefTransformNhwc(const std::vector<double>& x,
                                     const std::vector<double>& y,
                                     double alpha, double beta, int n_count,
                                     int c_count, int h_size, int w_size) {
  const long long total = (long long)n_count * c_count * h_size * w_size;
  const long long hw = (long long)h_size * w_size;
  std::vector<double> out(total, 0.0);
  for (long long index = 0; index < total; ++index) {
    long long rem = index;
    const long long c = rem % c_count;
    rem /= c_count;
    const long long w = rem % w_size;
    rem /= w_size;
    const long long h = rem % h_size;
    const long long n = rem / h_size;
    const long long src = (n * c_count + c) * hw + h * w_size + w;
    out[index] = alpha * x[src] + beta * y[src];
  }
  return out;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1. 产物绑定：3 符号 STB_GLOBAL 强定义（文件级 ELF 解析 —— 场景 A/B 都跑）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnB2TransformBinding, StrongDefinitionsInProduct) {
  const std::string path = PickCudnnProductPath();
  if (path.empty()) {
    SKIP_TEST("产物 libcudnn.so.9 不在可执行文件目录（先构建）");
  }
  static const char* const kSyms[] = {
      "cudnnIm2Col", "cudnnTransformTensor", "cudnnTransformTensorEx",
  };
  for (const char* sym : kSyms) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        QueryDynamicSymbol(path, sym);
    EXPECT_TRUE(info.binding == SymbolBinding::kGlobal);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.is_function);
  }
  // 钩子也必须是强定义（opencuda_cudnn_b2_*）。
  const opencuda::cublas_test::DynamicSymbolInfo hook =
      QueryDynamicSymbol(path, "opencuda_cudnn_b2_admit_reset_stats");
  EXPECT_TRUE(hook.binding == SymbolBinding::kGlobal);
  EXPECT_TRUE(hook.defined);
}

// ════════════════════════════════════════════════════════════════════════════
// 2. cudnnIm2Col 数值：产物 vs 官方（**字节级** —— 纯搬运）+ vs CPU 参考
//    （字节级）+ 路由钩子。dtype × 几何矩阵。
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnB2TransformNumerics, Im2Col) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) SKIP_TEST(kNotReadySkipReason);
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  // 几何矩阵：{N,C,H,W} × {K,R,S} × {pad,stride,dil}。
  struct Geom {
    std::vector<int> x_dims, f_dims, pad, stride, dil;
  };
  const std::vector<Geom> geoms = {
      {{2, 2, 3, 4}, {3, 2, 2, 3}, {0, 0}, {1, 1}, {1, 1}},
      {{2, 2, 3, 4}, {3, 2, 2, 2}, {1, 0}, {2, 1}, {1, 2}},
      {{1, 3, 5, 5}, {2, 3, 3, 1}, {0, 1}, {1, 2}, {2, 1}},
      {{3, 2, 2, 2}, {2, 2, 1, 1}, {0, 0}, {1, 1}, {1, 1}},
  };
  const std::vector<int> dtypes = {kDataFloat, kDataDouble, kDataHalf,
                                   kDataBf16};

  for (int dtype : dtypes) {
    for (const Geom& g : geoms) {
      Fixtures fx;
      fx.off = &official;
      if (!fx.MakeHandle()) continue;
      const OcTensorDesc xd = fx.MakeTensor(dtype, g.x_dims);
      const OcFilterDesc fd = fx.MakeFilter(dtype, g.f_dims);
      const OcConvDesc cd = fx.MakeConv(g.pad, g.stride, g.dil);
      if (xd == nullptr || fd == nullptr || cd == nullptr) continue;

      const int n = g.x_dims[0], c = g.x_dims[1], h = g.x_dims[2],
                w = g.x_dims[3];
      const int r = g.f_dims[2], s = g.f_dims[3];
      const long long x_total = (long long)n * c * h * w;
      // 输入：确定性图案（多槽不同值）。
      const std::vector<double> xvals = PatternValues(x_total);
      std::vector<unsigned char> xh, yh_off, yh_prod;
      FillHost(&xh, dtype, xvals);
      DeviceBuf dx, dy_off, dy_prod;
      std::string error;
      if (!UploadDevice(xh.data(), xh.size(), &dx, &error)) continue;
      // 官方/产物**独立缓冲**（纪律⑩）。
      const int p = (h + 2 * g.pad[0] - g.dil[0] * (r - 1) - 1) / g.stride[0] + 1;
      const int q = (w + 2 * g.pad[1] - g.dil[1] * (s - 1) - 1) / g.stride[1] + 1;
      const long long col_total =
          (long long)c * r * s * n * p * q;
      yh_off.assign(col_total * DtypeSize(dtype), 0x7F);
      yh_prod = yh_off;
      if (!UploadDevice(yh_off.data(), yh_off.size(), &dy_off, &error)) continue;
      if (!UploadDevice(yh_prod.data(), yh_prod.size(), &dy_prod, &error)) continue;

      product.reset();
      const int rc_off = official.im2col(fx.handle, xd, dx.ptr, fd, cd,
                                         dy_off.ptr);
      const int rc_prod = product.im2col(fx.handle, xd, dx.ptr, fd, cd,
                                         dy_prod.ptr);
      SyncDefault();
      EXPECT_EQ(rc_off, kOcSuccess);
      EXPECT_EQ(rc_prod, kOcSuccess);
      if (rc_off != kOcSuccess || rc_prod != kOcSuccess) continue;

      // 下载（独立缓冲）。
      std::vector<unsigned char> out_off(col_total * DtypeSize(dtype), 0);
      std::vector<unsigned char> out_prod = out_off;
      DownloadDevice(dy_off, out_off.data(), &error);
      DownloadDevice(dy_prod, out_prod.data(), &error);

      // ① 产物 vs 官方：字节级（纯搬运 —— tolerance.json rules.bytes 语义）。
      const size_t diff_off = CompareBytes(out_prod, out_off);
      EXPECT_TRUE(diff_off == 0);
      if (diff_off != 0) {
        std::fprintf(stderr, "    im2col dtype=%d 几何不一致：官方 vs 产物 %zu 字节\n",
                     dtype, diff_off);
      }
      // ② 产物 vs CPU 参考：字节级（把参考按 dtype 舍入后比字节 —— 搬运无算术，
      //    参考值即输入值的 dtype 舍入）。
      std::vector<unsigned char> ref_bytes;
      FillHost(&ref_bytes, dtype,
               RefIm2Col(xvals, n, c, h, w, r, s, g.pad[0], g.pad[1],
                         g.stride[0], g.stride[1], g.dil[0], g.dil[1]));
      const size_t diff_ref = CompareBytes(out_prod, ref_bytes);
      EXPECT_TRUE(diff_ref == 0);
      if (diff_ref != 0) {
        std::fprintf(stderr, "    im2col dtype=%d 几何不一致：CPU 参考 vs 产物 %zu 字节\n",
                     dtype, diff_ref);
        // 诊断：首个差异**元素**（官方 / 产物 / 参考三方值，元素对齐读）。
        const size_t es = DtypeSize(dtype);
        const size_t n_el = std::min(out_prod.size(),
                                     std::min(out_off.size(), ref_bytes.size())) / es;
        for (size_t e = 0; e < n_el; ++e) {
          const std::vector<unsigned char> one_o(
              out_off.begin() + e * es, out_off.begin() + (e + 1) * es);
          const std::vector<unsigned char> one_p(
              out_prod.begin() + e * es, out_prod.begin() + (e + 1) * es);
          const std::vector<unsigned char> one_r(
              ref_bytes.begin() + e * es, ref_bytes.begin() + (e + 1) * es);
          if (one_o != one_r || one_p != one_r) {
            std::fprintf(stderr,
                         "    [diag] 元素 %zu：官方=%g 产物=%g 参考=%g\n",
                         e, ReadHost(one_o, dtype)[0],
                         ReadHost(one_p, dtype)[0], ReadHost(one_r, dtype)[0]);
            break;
          }
        }
      }
      // ③ 路由：local Δ=1，forward 不变。
      EXPECT_EQ(product.im2col_h.local(), 1ULL);
      EXPECT_EQ(product.im2col_h.forward(), 0ULL);
      if (product.im2col_h.local() != 1ULL && product.summary != nullptr) {
        std::fprintf(stderr, "    [diag] im2col dtype=%d 未走本地：reject 摘要 = %s\n",
                     dtype, product.summary(0));
      }
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 3. cudnnTransformTensor 数值：产物 vs 官方（容差）+ vs CPU 参考（容差）
//    + 路由钩子。dtype × α/β × rank；含同 strides 非连续 case。
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnB2TransformNumerics, TransformTensor) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) SKIP_TEST(kNotReadySkipReason);
  Tolerance tol;
  if (!LoadCudnnTolerance(&tol)) SKIP_TEST("tolerance.json 缺 libcudnn 档");
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  struct Case {
    int dtype;
    std::vector<int> dims;
    std::vector<int> strides;  // 空 = 连续；否则 x/y 同用此 strides。
    double alpha, beta;
  };
  const std::vector<Case> cases = {
      {kDataFloat, {2, 3, 4, 5}, {}, 2.0, 0.5},
      {kDataDouble, {2, 3, 4, 5}, {}, 2.0, 0.5},
      {kDataHalf, {2, 3, 4, 5}, {}, 2.0, 0.5},
      {kDataBf16, {2, 3, 4, 5}, {}, 2.0, 0.5},
      {kDataFloat, {3, 4}, {}, 1.0, 0.0},
      {kDataDouble, {2, 2, 2}, {}, -1.5, 2.0},
      // ⚠️ 非连续 case 不在这里 —— 准入面要求 x/y 连续（elementwise 内核按
      // 线性下标=内存偏移寻址），非连续 → 转发 → 见 Routing 测试。
  };

  for (const Case& cs : cases) {
    Fixtures fx;
    fx.off = &official;
    if (!fx.MakeHandle()) continue;
    const bool strided = !cs.strides.empty();
    const OcTensorDesc xd =
        fx.MakeTensor(cs.dtype, cs.dims, strided ? &cs.strides : nullptr);
    const OcTensorDesc yd =
        fx.MakeTensor(cs.dtype, cs.dims, strided ? &cs.strides : nullptr);
    if (xd == nullptr || yd == nullptr) continue;

    long long total = 1;
    for (int d : cs.dims) total *= d;
    // 缓冲跨度：非连续时按最大偏移 + 1。
    long long span = total;
    if (strided) {
      span = 0;
      // dims 全 2、strides {8,1} 的 case：span = (2-1)*8 + 2 = 10；通式：
      for (size_t d = 0; d < cs.dims.size(); ++d) {
        span += (long long)(cs.dims[d] - 1) * cs.strides[d];
      }
      // 上式对 {2,2}/{8,1} = 1 + 8 = 9？正确通式 = Σ (dims[d]-1)*strides[d] + 1
      // 只对「各维独立」成立 —— 这里直接用 Σ(dims[d]-1)*strides[d] + 1：
      span = 1;
      for (size_t d = 0; d < cs.dims.size(); ++d) {
        span += (long long)(cs.dims[d] - 1) * cs.strides[d];
      }
    }
    const std::vector<double> xvals = PatternValues(total);
    const std::vector<double> yvals = PatternValues(total);
    // host 缓冲按 span 布局填充（连续 = total）。
    std::vector<unsigned char> xh(span * DtypeSize(cs.dtype), 0x7F);
    std::vector<unsigned char> yh(span * DtypeSize(cs.dtype), 0x7F);
    {
      std::vector<unsigned char> tmp(total * DtypeSize(cs.dtype));
      FillHost(&tmp, cs.dtype, xvals);
      if (!strided) {
        xh = tmp;
      } else {
        // {2,2}/{8,1}：逻辑 (i,j) → 物理 i*8 + j。
        for (int i = 0; i < cs.dims[0]; ++i) {
          for (int j = 0; j < cs.dims[1]; ++j) {
            const size_t src = (i * cs.dims[1] + j) * DtypeSize(cs.dtype);
            const size_t dst = (size_t)(i * cs.strides[0] + j) * DtypeSize(cs.dtype);
            std::memcpy(xh.data() + dst, tmp.data() + src, DtypeSize(cs.dtype));
          }
        }
      }
      FillHost(&tmp, cs.dtype, yvals);
      if (!strided) {
        yh = tmp;
      } else {
        for (int i = 0; i < cs.dims[0]; ++i) {
          for (int j = 0; j < cs.dims[1]; ++j) {
            const size_t src = (i * cs.dims[1] + j) * DtypeSize(cs.dtype);
            const size_t dst = (size_t)(i * cs.strides[0] + j) * DtypeSize(cs.dtype);
            std::memcpy(yh.data() + dst, tmp.data() + src, DtypeSize(cs.dtype));
          }
        }
      }
    }
    DeviceBuf dx, dy_off, dy_prod;
    std::string error;
    if (!UploadDevice(xh.data(), xh.size(), &dx, &error)) continue;
    if (!UploadDevice(yh.data(), yh.size(), &dy_off, &error)) continue;
    if (!UploadDevice(yh.data(), yh.size(), &dy_prod, &error)) continue;

    // α/β 按 dtype 规则（DOUBLE → double*，其余 → float*）。
    std::vector<unsigned char> ah, bh;
    FillHost(&ah, cs.dtype == kDataDouble ? kDataDouble : kDataFloat,
             {cs.alpha});
    FillHost(&bh, cs.dtype == kDataDouble ? kDataDouble : kDataFloat,
             {cs.beta});

    product.reset();
    const int rc_off = official.transform(fx.handle, ah.data(), xd, dx.ptr,
                                          bh.data(), yd, dy_off.ptr);
    const int rc_prod = product.transform(fx.handle, ah.data(), xd, dx.ptr,
                                          bh.data(), yd, dy_prod.ptr);
    SyncDefault();
    EXPECT_EQ(rc_off, kOcSuccess);
    EXPECT_EQ(rc_prod, kOcSuccess);
    if (rc_off != kOcSuccess || rc_prod != kOcSuccess) continue;

    std::vector<unsigned char> out_off(span * DtypeSize(cs.dtype), 0);
    std::vector<unsigned char> out_prod = out_off;
    DownloadDevice(dy_off, out_off.data(), &error);
    DownloadDevice(dy_prod, out_prod.data(), &error);

    // ① 产物 vs 官方：库级容差（逻辑位比对 —— 只比 total 个逻辑元素）。
    std::vector<double> vals_off, vals_prod;
    if (!strided) {
      vals_off = ReadHost(out_off, cs.dtype);
      vals_prod = ReadHost(out_prod, cs.dtype);
    } else {
      // 非连续：按逻辑索引取。
      vals_off.resize(total);
      vals_prod.resize(total);
      for (int i = 0; i < cs.dims[0]; ++i) {
        for (int j = 0; j < cs.dims[1]; ++j) {
          const size_t off = (size_t)(i * cs.strides[0] + j) * DtypeSize(cs.dtype);
          const size_t li = (size_t)(i * cs.dims[1] + j);
          std::vector<unsigned char> one(
              out_off.begin() + off, out_off.begin() + off + DtypeSize(cs.dtype));
          std::vector<unsigned char> one2(
              out_prod.begin() + off,
              out_prod.begin() + off + DtypeSize(cs.dtype));
          vals_off[li] = ReadHost(one, cs.dtype)[0];
          vals_prod[li] = ReadHost(one2, cs.dtype)[0];
        }
      }
    }
    const CmpResult r_off = CompareTol(vals_prod, vals_off, tol);
    EXPECT_TRUE(r_off.mismatch == 0);
    if (r_off.mismatch != 0) {
      std::fprintf(stderr, "    transform dtype=%d vs 官方 mismatch=%zu max_abs=%.3e\n",
                   cs.dtype, r_off.mismatch, r_off.max_abs);
    }
    // ② 产物 vs CPU 参考（double 算术；HALF/BF16 用 half 档）。
    const std::vector<double> ref = RefTransform(xvals, yvals, cs.alpha, cs.beta);
    const CmpResult r_ref = CompareTol(vals_prod, ref,
                                       CpuRefTol(cs.dtype, tol));
    EXPECT_TRUE(r_ref.mismatch == 0);
    if (r_ref.mismatch != 0) {
      std::fprintf(stderr, "    transform dtype=%d vs CPU 参考 mismatch=%zu max_abs=%.3e\n",
                   cs.dtype, r_ref.mismatch, r_ref.max_abs);
    }
    // ③ 路由。
    EXPECT_EQ(product.transform_h.local(), 1ULL);
    EXPECT_EQ(product.transform_h.forward(), 0ULL);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 4. cudnnTransformTensorEx（NCHW identity）数值：产物 vs 官方 + vs CPU 参考
//    + 路由。恒等 fold + 零 pad + destFormat=NCHW（rank 2/4/6 × dtype）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnB2TransformNumerics, TransformTensorExNchw) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) SKIP_TEST(kNotReadySkipReason);
  Tolerance tol;
  if (!LoadCudnnTolerance(&tol)) SKIP_TEST("tolerance.json 缺 libcudnn 档");
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  struct Case {
    int dtype;
    std::vector<int> dims;
    double alpha, beta;
  };
  const std::vector<Case> cases = {
      {kDataFloat, {2, 3, 4, 5}, 2.0, 0.5},
      {kDataDouble, {2, 3, 4, 5}, 2.0, 0.5},
      {kDataHalf, {2, 3, 4, 5}, 2.0, 0.5},
      {kDataBf16, {2, 3, 4, 5}, 2.0, 0.5},
      {kDataFloat, {3, 4}, 1.0, 0.0},
      {kDataFloat, {2, 2, 2, 2, 2, 2}, -1.5, 2.0},
  };

  for (const Case& cs : cases) {
    Fixtures fx;
    fx.off = &official;
    if (!fx.MakeHandle()) continue;
    const uint32_t rank = (uint32_t)cs.dims.size();
    const std::vector<int32_t> zpad(rank, 0);
    const std::vector<uint32_t> fold(rank, 1);
    const OcTransDesc td = fx.MakeTrans(rank, kFormatNchw, zpad, zpad, fold,
                                        0 /*FOLD*/);
    const OcTensorDesc xd = fx.MakeTensor(cs.dtype, cs.dims);
    const OcTensorDesc yd = fx.MakeTensor(cs.dtype, cs.dims);
    if (td == nullptr || xd == nullptr || yd == nullptr) continue;

    long long total = 1;
    for (int d : cs.dims) total *= d;
    const std::vector<double> xvals = PatternValues(total);
    const std::vector<double> yvals = PatternValues(total);
    std::vector<unsigned char> xh, yh;
    FillHost(&xh, cs.dtype, xvals);
    FillHost(&yh, cs.dtype, yvals);
    DeviceBuf dx, dy_off, dy_prod;
    std::string error;
    if (!UploadDevice(xh.data(), xh.size(), &dx, &error)) continue;
    if (!UploadDevice(yh.data(), yh.size(), &dy_off, &error)) continue;
    if (!UploadDevice(yh.data(), yh.size(), &dy_prod, &error)) continue;

    std::vector<unsigned char> ah, bh;
    FillHost(&ah, cs.dtype == kDataDouble ? kDataDouble : kDataFloat,
             {cs.alpha});
    FillHost(&bh, cs.dtype == kDataDouble ? kDataDouble : kDataFloat,
             {cs.beta});

    product.reset();
    const int rc_off = official.transform_ex(fx.handle, td, ah.data(), xd,
                                             dx.ptr, bh.data(), yd,
                                             dy_off.ptr);
    const int rc_prod = product.transform_ex(fx.handle, td, ah.data(), xd,
                                             dx.ptr, bh.data(), yd,
                                             dy_prod.ptr);
    SyncDefault();
    EXPECT_EQ(rc_off, kOcSuccess);
    EXPECT_EQ(rc_prod, kOcSuccess);
    if (rc_off != kOcSuccess || rc_prod != kOcSuccess) continue;

    std::vector<unsigned char> out_off(total * DtypeSize(cs.dtype), 0);
    std::vector<unsigned char> out_prod = out_off;
    DownloadDevice(dy_off, out_off.data(), &error);
    DownloadDevice(dy_prod, out_prod.data(), &error);

    const std::vector<double> vals_off = ReadHost(out_off, cs.dtype);
    const std::vector<double> vals_prod = ReadHost(out_prod, cs.dtype);
    const CmpResult r_off = CompareTol(vals_prod, vals_off, tol);
    EXPECT_TRUE(r_off.mismatch == 0);
    const std::vector<double> ref =
        RefTransform(xvals, yvals, cs.alpha, cs.beta);
    const CmpResult r_ref = CompareTol(vals_prod, ref,
                                       CpuRefTol(cs.dtype, tol));
    EXPECT_TRUE(r_ref.mismatch == 0);
    EXPECT_EQ(product.transform_ex_h.local(), 1ULL);
    EXPECT_EQ(product.transform_ex_h.forward(), 0ULL);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 5. cudnnTransformTensorEx（NHWC 布局转换，rank-4）数值：产物 vs 官方 +
//    vs CPU 参考 + 路由。
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnB2TransformNumerics, TransformTensorExNhwc) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) SKIP_TEST(kNotReadySkipReason);
  Tolerance tol;
  if (!LoadCudnnTolerance(&tol)) SKIP_TEST("tolerance.json 缺 libcudnn 档");
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  const std::vector<int> dims{2, 3, 4, 5};  // N,C,H,W
  const std::vector<int> nhwc{3 * 4 * 5, 1, 5 * 3, 3};  // NHWC 打包步长
  const std::vector<int> dtypes = {kDataFloat, kDataDouble, kDataHalf,
                                   kDataBf16};

  for (int dtype : dtypes) {
    Fixtures fx;
    fx.off = &official;
    if (!fx.MakeHandle()) continue;
    const std::vector<int32_t> zpad(4, 0);
    const std::vector<uint32_t> fold{1, 1, 1, 1};
    const OcTransDesc td =
        fx.MakeTrans(4, kFormatNhwc, zpad, zpad, fold, 0 /*FOLD*/);
    const OcTensorDesc xd = fx.MakeTensor(dtype, dims);           // 连续 NCHW
    const OcTensorDesc yd = fx.MakeTensor(dtype, dims, &nhwc);    // NHWC 打包
    if (td == nullptr || xd == nullptr || yd == nullptr) continue;

    long long total = 1;  // ⚠️ 由 dims 乘出（第一版误写常量 24 —— 缓冲欠配）。
    for (int d : dims) total *= d;
    const std::vector<double> xvals = PatternValues(total);
    const std::vector<double> yvals(total, 0.0);  // β=0 → y_old 无关
    std::vector<unsigned char> xh, yh;
    FillHost(&xh, dtype, xvals);
    FillHost(&yh, dtype, yvals);
    DeviceBuf dx, dy_off, dy_prod;
    std::string error;
    if (!UploadDevice(xh.data(), xh.size(), &dx, &error)) continue;
    if (!UploadDevice(yh.data(), yh.size(), &dy_off, &error)) continue;
    if (!UploadDevice(yh.data(), yh.size(), &dy_prod, &error)) continue;

    std::vector<unsigned char> ah, bh;
    FillHost(&ah, dtype == kDataDouble ? kDataDouble : kDataFloat, {2.0});
    FillHost(&bh, dtype == kDataDouble ? kDataDouble : kDataFloat, {0.5});

    product.reset();
    const int rc_off = official.transform_ex(fx.handle, td, ah.data(), xd,
                                             dx.ptr, bh.data(), yd,
                                             dy_off.ptr);
    const int rc_prod = product.transform_ex(fx.handle, td, ah.data(), xd,
                                             dx.ptr, bh.data(), yd,
                                             dy_prod.ptr);
    SyncDefault();
    EXPECT_EQ(rc_off, kOcSuccess);
    EXPECT_EQ(rc_prod, kOcSuccess);
    if (rc_off != kOcSuccess || rc_prod != kOcSuccess) continue;

    std::vector<unsigned char> out_off(total * DtypeSize(dtype), 0);
    std::vector<unsigned char> out_prod = out_off;
    DownloadDevice(dy_off, out_off.data(), &error);
    DownloadDevice(dy_prod, out_prod.data(), &error);

    const std::vector<double> vals_off = ReadHost(out_off, dtype);
    const std::vector<double> vals_prod = ReadHost(out_prod, dtype);
    const CmpResult r_off = CompareTol(vals_prod, vals_off, tol);
    EXPECT_TRUE(r_off.mismatch == 0);
    if (r_off.mismatch != 0) {
      std::fprintf(stderr, "    ex-nhwc dtype=%d vs 官方 mismatch=%zu\n", dtype,
                   r_off.mismatch);
    }
    const std::vector<double> ref =
        RefTransformNhwc(xvals, yvals, 2.0, 0.5, 2, 3, 4, 5);
    const CmpResult r_ref =
        CompareTol(vals_prod, ref, CpuRefTol(dtype, tol));
    EXPECT_TRUE(r_ref.mismatch == 0);
    if (r_ref.mismatch != 0) {
      std::fprintf(stderr, "    ex-nhwc dtype=%d vs CPU 参考 mismatch=%zu\n",
                   dtype, r_ref.mismatch);
    }
    EXPECT_EQ(product.transform_ex_h.local(), 1ULL);
    EXPECT_EQ(product.transform_ex_h.forward(), 0ULL);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 6. 路由：退化路径转发 + reject reason（只测官方**不崩溃**的路径 ——
//    §9.2.1 第 3 条：im2col 的 NULL handle/xDesc/wDesc/convDesc 官方段错误，
//    探针专属，不进本套件）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CudnnB2TransformRouting, DegeneratePathsForward) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) SKIP_TEST(kNotReadySkipReason);
  if (!opencuda::kernel_test::EnsureCurrentContext()) SKIP_TEST("no GPU");

  product.reset();

  // ① transform NULL handle：官方 2000（不崩溃）→ 转发 + reject(null_handle)。
  {
    const float a1 = 1.0f, b0 = 0.0f;
    Fixtures fx;
    fx.off = &official;
    if (fx.MakeHandle()) {
      const OcTensorDesc xd = fx.MakeTensor(kDataFloat, {2, 3});
      const OcTensorDesc yd = fx.MakeTensor(kDataFloat, {2, 3});
      if (xd && yd) {
        const unsigned long long fwd_before = product.transform_h.forward();
        const int rc = product.transform(nullptr, &a1, xd, nullptr, &b0, yd,
                                         nullptr);
        EXPECT_EQ(rc, kOcBadParam);
        EXPECT_EQ(product.transform_h.forward(), fwd_before + 1ULL);
        EXPECT_EQ(product.transform_h.local(), 0ULL);
        EXPECT_TRUE(product.transform_h.reject(0 /*null_handle*/) >= 1ULL);
      }
    }
  }

  // ② transform x/y 不同形（[2,3] vs [2,4]）：官方 2000 → 转发 + reject(shape)。
  {
    Fixtures fx;
    fx.off = &official;
    if (fx.MakeHandle()) {
      const OcTensorDesc xd = fx.MakeTensor(kDataFloat, {2, 3});
      const OcTensorDesc yd = fx.MakeTensor(kDataFloat, {2, 4});
      if (xd && yd) {
        const size_t xt = 6, yt = 8;
        std::vector<unsigned char> xh(xt * 4, 0), yh(yt * 4, 0xEE);
        DeviceBuf dx, dy;
        std::string error;
        UploadDevice(xh.data(), xh.size(), &dx, &error);
        UploadDevice(yh.data(), yh.size(), &dy, &error);
        const float a1 = 1.0f, b0 = 0.0f;
        const int rc = product.transform(fx.handle, &a1, xd, dx.ptr, &b0, yd,
                                         dy.ptr);
        EXPECT_EQ(rc, kOcBadParam);
        EXPECT_TRUE(product.transform_h.reject(9 /*shape*/) >= 1ULL);
        // 出参原样透传（第 5 条）：官方失败 → y 保持哨兵 0xEE 不动。
        std::vector<unsigned char> out(yt * 4, 0);
        DownloadDevice(dy, out.data(), &error);
        EXPECT_TRUE(out == std::vector<unsigned char>(yt * 4, 0xEE));
      }
    }
  }

  // ③ transform INT8（dtype 不准入）：官方 rc=0（round-half-even 但未钉死）→
  //    产物转发（local=0, forward Δ）+ reject(data_type)。
  {
    Fixtures fx;
    fx.off = &official;
    if (fx.MakeHandle()) {
      const OcTensorDesc xd = fx.MakeTensor(kDataInt8, {1, 4});
      const OcTensorDesc yd = fx.MakeTensor(kDataInt8, {1, 4});
      if (xd && yd) {
        std::vector<unsigned char> xh(4, 1), yh(4, 0);
        DeviceBuf dx, dy;
        std::string error;
        UploadDevice(xh.data(), xh.size(), &dx, &error);
        UploadDevice(yh.data(), yh.size(), &dy, &error);
        const float a1 = 1.0f, b0 = 0.0f;
        const unsigned long long fwd_before = product.transform_h.forward();
        const int rc = product.transform(fx.handle, &a1, xd, dx.ptr, &b0, yd,
                                         dy.ptr);
        EXPECT_EQ(rc, kOcSuccess);  // 官方 INT8 rc=0。
        EXPECT_EQ(product.transform_h.forward(), fwd_before + 1ULL);
        EXPECT_EQ(product.transform_h.local(), 0ULL);
        EXPECT_TRUE(product.transform_h.reject(3 /*data_type*/) >= 1ULL);
      }
    }
  }

  // ④ transform in-place（x==y）：官方可用但产物不准入 → 转发 + reject(aliasing)。
  {
    Fixtures fx;
    fx.off = &official;
    if (fx.MakeHandle()) {
      const OcTensorDesc xd = fx.MakeTensor(kDataFloat, {2, 3});
      if (xd) {
        std::vector<unsigned char> yb(6 * 4, 0);
        DeviceBuf dy;
        std::string error;
        UploadDevice(yb.data(), yb.size(), &dy, &error);
        const float a1 = 1.0f, b0 = 0.0f;
        const unsigned long long fwd_before = product.transform_h.forward();
        const int rc = product.transform(fx.handle, &a1, xd, dy.ptr, &b0, xd,
                                         dy.ptr);
        EXPECT_EQ(rc, kOcSuccess);
        EXPECT_EQ(product.transform_h.forward(), fwd_before + 1ULL);
        EXPECT_TRUE(product.transform_h.reject(6 /*aliasing*/) >= 1ULL);
      }
    }
  }

  // ⑤ im2col NULL x（官方 2000，探针实证不崩溃）→ 转发 + reject(null_pointer)。
  //    ⚠️ 只测 NULL x / NULL colBuffer —— NULL handle/desc 官方段错误，
  //    探针专属（errors.out exit=139），不进本套件。
  {
    Fixtures fx;
    fx.off = &official;
    if (fx.MakeHandle()) {
      const OcTensorDesc xd = fx.MakeTensor(kDataFloat, {1, 2, 3, 4});
      const OcFilterDesc fd = fx.MakeFilter(kDataFloat, {2, 2, 2, 3});
      const OcConvDesc cd = fx.MakeConv({0, 0}, {1, 1}, {1, 1});
      if (xd && fd && cd) {
        std::vector<unsigned char> cb(1024, 0);
        DeviceBuf dy;
        std::string error;
        UploadDevice(cb.data(), cb.size(), &dy, &error);
        const int rc = product.im2col(fx.handle, xd, nullptr, fd, cd,
                                      dy.ptr);
        EXPECT_EQ(rc, kOcBadParam);
        EXPECT_TRUE(product.im2col_h.reject(1 /*null_pointer*/) >= 1ULL);
      }
    }
  }

  // ⑥ im2col INT8（官方 3000）→ 转发 + reject(data_type)；rc 完全一致。
  {
    Fixtures fx;
    fx.off = &official;
    if (fx.MakeHandle()) {
      const OcTensorDesc xd = fx.MakeTensor(kDataInt8, {1, 2, 3, 4});
      const OcFilterDesc fd = fx.MakeFilter(kDataInt8, {2, 2, 2, 3});
      const OcConvDesc cd = fx.MakeConv({0, 0}, {1, 1}, {1, 1});
      if (xd && fd && cd) {
        std::vector<unsigned char> xb(24, 0), cb(1024, 0);
        DeviceBuf dx, dy;
        std::string error;
        UploadDevice(xb.data(), xb.size(), &dx, &error);
        UploadDevice(cb.data(), cb.size(), &dy, &error);
        const unsigned long long fwd_before = product.im2col_h.forward();
        const int rc = product.im2col(fx.handle, xd, dx.ptr, fd, cd, dy.ptr);
        EXPECT_EQ(rc, kOcNotSupported);  // 官方 3000。
        EXPECT_EQ(product.im2col_h.forward(), fwd_before + 1ULL);
        EXPECT_TRUE(product.im2col_h.reject(3 /*data_type*/) >= 1ULL);
      }
    }
  }

  // ⑦ im2col rank-3（1D，官方 3000）→ 转发 + reject(rank)。
  {
    Fixtures fx;
    fx.off = &official;
    if (fx.MakeHandle()) {
      const OcTensorDesc xd = fx.MakeTensor(kDataFloat, {1, 2, 5});
      const OcFilterDesc fd = fx.MakeFilter(kDataFloat, {2, 2, 3});
      const OcConvDesc cd = fx.MakeConv({1}, {1}, {1});
      if (xd && fd && cd) {
        std::vector<unsigned char> xb(10 * 4, 0), cb(1024, 0);
        DeviceBuf dx, dy;
        std::string error;
        UploadDevice(xb.data(), xb.size(), &dx, &error);
        UploadDevice(cb.data(), cb.size(), &dy, &error);
        const int rc = product.im2col(fx.handle, xd, dx.ptr, fd, cd, dy.ptr);
        EXPECT_EQ(rc, kOcNotSupported);
        EXPECT_TRUE(product.im2col_h.reject(4 /*rank*/) >= 1ULL);
      }
    }
  }

  // ⑧ Ex fold>1（{2,1,1,1} → getter 回读 [2,1,0,0]）：官方 rc=0（identity）→
  //    产物转发（local=0）+ reject(trans_desc)。
  {
    Fixtures fx;
    fx.off = &official;
    if (fx.MakeHandle()) {
      const std::vector<int32_t> zpad(4, 0);
      const std::vector<uint32_t> fold{2, 1, 1, 1};
      const OcTransDesc td =
          fx.MakeTrans(4, kFormatNchw, zpad, zpad, fold, 0);
      const OcTensorDesc xd = fx.MakeTensor(kDataFloat, {2, 3, 4, 5});
      const OcTensorDesc yd = fx.MakeTensor(kDataFloat, {2, 3, 4, 5});
      if (td && xd && yd) {
        std::vector<unsigned char> xb(120 * 4, 0), yb(120 * 4, 0);
        DeviceBuf dx, dy;
        std::string error;
        UploadDevice(xb.data(), xb.size(), &dx, &error);
        UploadDevice(yb.data(), yb.size(), &dy, &error);
        const float a1 = 1.0f, b0 = 0.0f;
        const unsigned long long fwd_before = product.transform_ex_h.forward();
        const int rc = product.transform_ex(fx.handle, td, &a1, xd, dx.ptr,
                                            &b0, yd, dy.ptr);
        EXPECT_EQ(rc, kOcSuccess);  // 官方 identity rc=0。
        EXPECT_EQ(product.transform_ex_h.forward(), fwd_before + 1ULL);
        EXPECT_EQ(product.transform_ex_h.local(), 0ULL);
        EXPECT_TRUE(product.transform_ex_h.reject(10 /*trans_desc*/) >= 1ULL);
      }
    }
  }

  // ⑨ Ex pad≠0：官方 rc=0 → 产物转发 + reject(trans_desc)。
  {
    Fixtures fx;
    fx.off = &official;
    if (fx.MakeHandle()) {
      const std::vector<int32_t> pad_b{0, 0, 1, 0};
      const std::vector<int32_t> pad_a{0, 0, 0, 1};
      const std::vector<uint32_t> fold{1, 1, 1, 1};
      const OcTransDesc td =
          fx.MakeTrans(4, kFormatNchw, pad_b, pad_a, fold, 0);
      const OcTensorDesc xd = fx.MakeTensor(kDataFloat, {2, 3, 4, 5});
      // dest 几何由官方 pad 扩展 —— 这里 dest desc 用 src 同形（官方对
      // pad≠0 + 同形 dest 的行为 = 官方自己面对；产物只准入 pad=0）。
      const OcTensorDesc yd = fx.MakeTensor(kDataFloat, {2, 3, 4, 5});
      if (td && xd && yd) {
        std::vector<unsigned char> xb(120 * 4, 0), yb(120 * 4, 0);
        DeviceBuf dx, dy;
        std::string error;
        UploadDevice(xb.data(), xb.size(), &dx, &error);
        UploadDevice(yb.data(), yb.size(), &dy, &error);
        const float a1 = 1.0f, b0 = 0.0f;
        const unsigned long long fwd_before = product.transform_ex_h.forward();
        const int rc = product.transform_ex(fx.handle, td, &a1, xd, dx.ptr,
                                            &b0, yd, dy.ptr);
        // 产物转发 → rc = 官方行为（此组合官方未钉死 —— 只断言路由，不断言 rc）。
        (void)rc;
        EXPECT_EQ(product.transform_ex_h.forward(), fwd_before + 1ULL);
        EXPECT_TRUE(product.transform_ex_h.reject(10 /*trans_desc*/) >= 1ULL);
      }
    }
  }

  // ⑩ transform 同 strides 非连续（{2,2}/{8,1}）：官方 rc=0（探针 tss 实证
  //    正确）→ 产物不准入（elementwise 内核要求连续）→ 转发 + reject(non_contiguous)。
  {
    Fixtures fx;
    fx.off = &official;
    if (fx.MakeHandle()) {
      const std::vector<int> strides{8, 1};
      const OcTensorDesc xd =
          fx.MakeTensor(kDataFloat, {2, 2}, &strides);
      const OcTensorDesc yd =
          fx.MakeTensor(kDataFloat, {2, 2}, &strides);
      if (xd && yd) {
        // span = 1 + (2-1)*8 + (2-1)*1 = 10。
        std::vector<unsigned char> xh(10 * 4, 0), yh(10 * 4, 0);
        float* fxp = reinterpret_cast<float*>(xh.data());
        fxp[0] = 1.0f; fxp[1] = 2.0f; fxp[8] = 3.0f; fxp[9] = 4.0f;
        DeviceBuf dx, dy;
        std::string error;
        UploadDevice(xh.data(), xh.size(), &dx, &error);
        UploadDevice(yh.data(), yh.size(), &dy, &error);
        const float a1 = 2.0f, b0 = 0.0f;
        const unsigned long long fwd_before = product.transform_h.forward();
        const int rc = product.transform(fx.handle, &a1, xd, dx.ptr, &b0, yd,
                                         dy.ptr);
        EXPECT_EQ(rc, kOcSuccess);  // 官方对同 strides 非连续正确。
        EXPECT_EQ(product.transform_h.forward(), fwd_before + 1ULL);
        EXPECT_EQ(product.transform_h.local(), 0ULL);
        EXPECT_TRUE(product.transform_h.reject(5 /*non_contiguous*/) >= 1ULL);
        // 官方输出：逻辑 (i,j)·2 → 物理 i*8+j。
        std::vector<unsigned char> out(10 * 4, 0);
        DownloadDevice(dy, out.data(), &error);
        float* fo = reinterpret_cast<float*>(out.data());
        EXPECT_EQ(fo[0], 2.0f);
        EXPECT_EQ(fo[1], 4.0f);
        EXPECT_EQ(fo[8], 6.0f);
        EXPECT_EQ(fo[9], 8.0f);
      }
    }
  }
}