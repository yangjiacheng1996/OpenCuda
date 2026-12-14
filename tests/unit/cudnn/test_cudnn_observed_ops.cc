// OpenCuda · 单元测试 · cuDNN 观测面算子批（SA-0102：BN 推理 + pooling 家族 + GetVersion）
//
// 任务：T-cudnn-observed-ops · SA-0102（cudnn 观测面算子批 W→T 爬坡第一批）
//
// ⚠️ 2026-12-08 PM 决策（§9 决策点 = 选项 2，doctrine d_d「壳不爬」）后的绑定形态：
//   **3 个真实现（强定义 T）**：
//     cudnn_bn_inference.cc   ：cudnnBatchNormalizationForwardInference
//     cudnn_pooling_ops.cc    ：cudnnPoolingForward
//     cudnn_get_version.cc    ：cudnnGetVersion
//   **三件套维持 W（生成器弱桩，转发官方）**：
//     cudnnCreatePoolingDescriptor · cudnnDestroyPoolingDescriptor ·
//     cudnnSetPoolingNdDescriptor
//     —— 状态住在官方不透明对象（SA-0090/SA-0104「永不接管」论证）；壳 T = 零功能
//     增益且模糊 DoD#5 台账。处置记录见 docs/reports/surface/SA-0102.md §9 增补节。
//   涉及三件套的用例**保留**（现在是 W 桩转发路径的测试 —— 仍有价值：验证弱桩
//   存在、转发忠实、官方 getter 往返一致），期望从「本强定义 T」改为「W + 转发行为」。
//
// ── 本文件测什么（任务书 §三 验证矩阵 #1 的落地）──────────────────────────────
//
//   1. **产物绑定**（CudnnObservedOpsProduct，d_d 回退后形态）：3 个真实现
//      STB_GLOBAL 强定义 + 三件套 STB_WEAK 弱桩（生成器桩回归），归属都是产物。
//   2. **路由矩阵**（准入→本地 / 不支持组合→转发+reason 计数）：
//      每个拒绝组合验证「转发计数 +1、对应 reason +1、本地计数 0」，
//      且产物 rc == 官方 rc（不写死官方错误码数值，SA-0076/0090 同口径）。
//   3. **数值差分**（产物 vs 官方改名副本，同进程同输入；+ 主机参考独立交叉）：
//      BN = ResNet-50 真实形状族（512/1024/2048 通道 × 特征图，spatial + per-act）；
//      pooling = 观测形状（7×7 max、avg inc/exc 变体）+ 3D + NaN 两策略 + MAX_DET。
//      容差 = **现场读 tests/differential/tolerance.json 的 libcudnn.so.9 库级档**
//      （不另写一份数字，AGENTS.md §9.2；红线 A：既有档能套 —— fp32 全部套上，
//      fp16 不适用：官方 legacy BN 拒绝 HALF，pooling HALF 走转发，见交付说明）。
//   4. **错误路径**：只测「官方实测安全」的路径（§9.2.1 第 3 条）：
//      BN 的 NULL handle/xDesc/statsDesc **官方段错误** → 本文件**不测**（见
//      BnInferenceRoutingMatrix 注释）；NULL x/y/alpha → 2000（实测）可测。
//      pooling 的 NULL handle/desc/x → 2000、6 维 → 3000（均实测不崩溃）可测。
//
// ── 硬规矩对照（§9.2.1）──────────────────────────────────────────────────────
//   * 第 2 条：会改状态的用例自清理（描述符/句柄用完即销毁）；
//   * 第 3 条：官方会段错误的路径不进任何用例（BN NULL handle/xDesc/statsDesc）；
//   * 第 4 条：不伪造句柄 —— 句柄用官方 cudnnCreate 创建（fixture）；
//     出参哨兵只当值用、绝不解引用；
//   * 第 5 条：失败路径断言出参（y 缓冲）保持原样（官方不写我们也不写）。
//
// ── 为什么声明要「转录」而不是 include <cudnn.h> ─────────────────────────────
//
// 单测目标 opencuda_unit_tests 的 include 路径**没有** cuDNN 头目录 →
// 按官方公开头文件**抄录声明**（AGENTS.md §7.2「只复制声明」）。
// 出处：pip nvidia-cudnn-cu13 的官方头（cuDNN 9.24.0，
// site-packages/nvidia/cudnn/include/cudnn_ops_v9.h / cudnn_graph_v9.h）。
// 数值改动 = 改变测试语义，不要动。先例：test_cudnn_observed_forward.cc。

#include <cuda.h>

#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <tuple>
#include <vector>

#include "cublaslt/cublas_test_support.h"
#include "common/common_path.h"
#include "forward/forward_manifest.h"
#include "kernels/cuda_driver_test_support.h"
#include "test_framework.h"
#include "test_tolerance_path.h"  // SA-0127：tolerance.json 路径三级解析（hermetic 兜底）

namespace {

using opencuda::cublas_test::OwnerPathOf;
using opencuda::cublas_test::QueryDynamicSymbol;
using opencuda::cublas_test::RenamedCopyPath;
using opencuda::cublas_test::SameFile;
using opencuda::cublas_test::SymbolBinding;
using opencuda::kernel_test::DriverApi;
using opencuda::kernel_test::EnsureCurrentContext;
using opencuda::kernel_test::GetDriver;

// ════════════════════════════════════════════════════════════════════════════
// 官方类型/数值转录（出处：cuDNN 9.24.0 官方公开头文件，只抄声明与数值）
// ════════════════════════════════════════════════════════════════════════════

constexpr int kOcSuccess = 0;  // CUDNN_STATUS_SUCCESS（cudnn_graph.h:157）

// 不透明句柄/描述符类型（指针形态逐字转录；ABI 上任何 struct* 等价）。
//   cudnn_graph.h:123  typedef struct cudnnContext *cudnnHandle_t;
//   cudnn_ops_v9.h:83  typedef struct cudnnTensorStruct *cudnnTensorDescriptor_t;
//   cudnn_ops_v9.h:86  typedef struct cudnnPoolingStruct *cudnnPoolingDescriptor_t;
struct OcContext;
struct OcTensorStruct;
struct OcPoolingStruct;
using OcHandle = OcContext*;
using OcTensorDesc = OcTensorStruct*;
using OcPoolingDesc = OcPoolingStruct*;

// cudnnDataType_t（cudnn_graph.h:321-323）
constexpr int kDataFloat = 0;
constexpr int kDataHalf = 2;

// cudnnBatchNormMode_t（cudnn_ops_v9.h:1677-1686）
constexpr int kBNPerActivation = 0;
constexpr int kBNSpatial = 1;
constexpr int kBNSpatialPersistent = 2;

// cudnnPoolingMode_t（cudnn_ops_v9.h:1145-1150）
constexpr int kPoolMax = 0;
constexpr int kPoolAvgInc = 1;
constexpr int kPoolAvgExc = 2;
constexpr int kPoolMaxDet = 3;

// cudnnNanPropagation_t（cudnn_graph.h:366-367）
constexpr int kNanNotPropagate = 0;
constexpr int kNanPropagate = 1;

// 准入拒绝原因的枚举值（= src/libcudart/cudnn/cudnn_observed_ops_admit_stats.h
// 的 BnInferRejectReason / PoolingFwdRejectReason；该头文件是**只追加**契约，
// 数值不会变 —— 转录而非 include，与本文件其它官方数值同一纪律）。
constexpr int kBNRejectNullHandle = 0;
constexpr int kBNRejectNullPointer = 1;
constexpr int kBNRejectMode = 2;
constexpr int kBNRejectAlphaBeta = 3;
constexpr int kBNRejectDescGetter = 4;
constexpr int kBNRejectDataType = 5;
constexpr int kBNRejectShape = 6;
constexpr int kBNRejectEpsilon = 7;
constexpr int kPoolRejectNullHandle = 0;
constexpr int kPoolRejectNullPointer = 1;
constexpr int kPoolRejectAlphaBeta = 2;
constexpr int kPoolRejectDescGetter = 3;
constexpr int kPoolRejectMode = 4;
constexpr int kPoolRejectNanOpt = 5;
constexpr int kPoolRejectDataType = 6;
constexpr int kPoolRejectShape = 7;

// 函数指针类型（参数/返回按官方声明转录；dlsym 后 reinterpret_cast 调用）。
// 枚举一律用 int 承载（官方枚举在本平台以 32 位 int 传参，ABI 逐位一致 ——
// test_cudnn_observed_forward.cc 同款）。
using BnInferFn = int (*)(OcHandle, int, const void*, const void*,
                          OcTensorDesc, const void*, OcTensorDesc, void*,
                          OcTensorDesc, const void*, const void*, const void*,
                          const void*, double);
using PoolFwdFn = int (*)(OcHandle, OcPoolingDesc, const void*, OcTensorDesc,
                          const void*, const void*, OcTensorDesc, void*);
using CreatePoolFn = int (*)(OcPoolingDesc*);
using DestroyPoolFn = int (*)(OcPoolingDesc);
using SetPoolNdFn = int (*)(OcPoolingDesc, int, int, int, const int*, const int*,
                            const int*);
using GetPoolNdFn = int (*)(OcPoolingDesc, int, int*, int*, int*, int*, int*,
                            int*);
using GetTensorNdFn = int (*)(OcTensorDesc, int, int*, int*, int*, int*);
using CreateTensorFn = int (*)(OcTensorDesc*);
using DestroyTensorFn = int (*)(OcTensorDesc);
using SetTensorNdFn = int (*)(OcTensorDesc, int, int, const int*, const int*);
using CreateHandleFn = int (*)(OcHandle*);
using DestroyHandleFn = int (*)(OcHandle);
using GetVersionFn = size_t (*)(void);

// 观测钩子（产物导出；opencuda_cudnn_* → 承载清单 hook_patterns）。
using CountFn = unsigned long long (*)(void);
using RejectCountFn = unsigned long long (*)(int);
using ResetFn = void (*)(void);

// 本批符号表（d_d 回退后）：3 个真实现必须强定义 T；三件套必须是弱桩 W
// （生成器桩回归 —— 壳不爬，PM 2026-12-08 决策）。
const char* const kStrongSymbols[] = {
    "cudnnBatchNormalizationForwardInference",
    "cudnnPoolingForward",
    "cudnnGetVersion",
};
const char* const kShellSymbols[] = {
    "cudnnCreatePoolingDescriptor",
    "cudnnDestroyPoolingDescriptor",
    "cudnnSetPoolingNdDescriptor",
};

constexpr char kCudnnSoname[] = "libcudnn.so.9";

// SA-0123：「产物或官方改名副本未就绪」的统一 SKIP 文案 —— 旧文案
// （「产物或官方改名副本未就绪」）没写补救路径。两条补救路径：
//   ① 先跑 tools/forward/prepare_real_libs.py 生成改名副本；
//   ② 或 export OPENCUDA_REAL_LIB_DIR=<含改名副本的目录>。
const char* const kNotReadySkipReason =
    "产物或官方改名副本未就绪（补救：① 先跑 tools/forward/prepare_real_libs.py "
    "准备改名副本；② 或 export OPENCUDA_REAL_LIB_DIR=<含改名副本的目录>）";

// ════════════════════════════════════════════════════════════════════════════
// 产物侧 / 官方侧加载（test_cudnn_observed_forward.cc 同款）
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

struct ProductApi {
  BnInferFn bn_infer = nullptr;
  PoolFwdFn pool_fwd = nullptr;
  CreatePoolFn create_pool = nullptr;
  DestroyPoolFn destroy_pool = nullptr;
  SetPoolNdFn set_pool_nd = nullptr;
  GetVersionFn get_version = nullptr;
  // 钩子。
  CountFn bn_local = nullptr;
  CountFn bn_forward = nullptr;
  CountFn bn_fail = nullptr;
  RejectCountFn bn_reject = nullptr;
  CountFn bn_admit_local = nullptr;
  ResetFn bn_reset = nullptr;
  CountFn pool_local = nullptr;
  CountFn pool_forward = nullptr;
  CountFn pool_fail = nullptr;
  RejectCountFn pool_reject = nullptr;
  CountFn pool_admit_local = nullptr;
  ResetFn pool_reset = nullptr;
  CountFn version_local = nullptr;
  CountFn version_from_official = nullptr;
  CountFn version_fallback = nullptr;
  ResetFn version_reset = nullptr;
  std::string path;

  bool Ready() const {
    return !path.empty() && bn_infer != nullptr && pool_fwd != nullptr &&
           create_pool != nullptr && destroy_pool != nullptr &&
           set_pool_nd != nullptr && get_version != nullptr &&
           bn_local != nullptr && bn_forward != nullptr && bn_fail != nullptr &&
           bn_reject != nullptr && bn_admit_local != nullptr &&
           bn_reset != nullptr && pool_local != nullptr &&
           pool_forward != nullptr && pool_fail != nullptr &&
           pool_reject != nullptr && pool_admit_local != nullptr &&
           pool_reset != nullptr && version_local != nullptr &&
           version_from_official != nullptr && version_fallback != nullptr &&
           version_reset != nullptr;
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
  api.bn_infer = reinterpret_cast<BnInferFn>(
      dlsym(handle, "cudnnBatchNormalizationForwardInference"));
  api.pool_fwd = reinterpret_cast<PoolFwdFn>(dlsym(handle, "cudnnPoolingForward"));
  api.create_pool = reinterpret_cast<CreatePoolFn>(
      dlsym(handle, "cudnnCreatePoolingDescriptor"));
  api.destroy_pool = reinterpret_cast<DestroyPoolFn>(
      dlsym(handle, "cudnnDestroyPoolingDescriptor"));
  api.set_pool_nd = reinterpret_cast<SetPoolNdFn>(
      dlsym(handle, "cudnnSetPoolingNdDescriptor"));
  api.get_version = reinterpret_cast<GetVersionFn>(dlsym(handle, "cudnnGetVersion"));
  api.bn_local = reinterpret_cast<CountFn>(dlsym(handle, "opencuda_cudnn_bn_infer_local_count"));
  api.bn_forward = reinterpret_cast<CountFn>(dlsym(handle, "opencuda_cudnn_bn_infer_forward_count"));
  api.bn_fail = reinterpret_cast<CountFn>(dlsym(handle, "opencuda_cudnn_bn_infer_fail_count"));
  api.bn_reject = reinterpret_cast<RejectCountFn>(
      dlsym(handle, "opencuda_cudnn_bn_infer_admit_reject_count"));
  api.bn_admit_local = reinterpret_cast<CountFn>(
      dlsym(handle, "opencuda_cudnn_bn_infer_admit_local_count"));
  api.bn_reset = reinterpret_cast<ResetFn>(
      dlsym(handle, "opencuda_cudnn_bn_infer_admit_reset_stats"));
  api.pool_local = reinterpret_cast<CountFn>(dlsym(handle, "opencuda_cudnn_pool_forward_local_count"));
  api.pool_forward = reinterpret_cast<CountFn>(dlsym(handle, "opencuda_cudnn_pool_forward_forward_count"));
  api.pool_fail = reinterpret_cast<CountFn>(dlsym(handle, "opencuda_cudnn_pool_forward_fail_count"));
  api.pool_reject = reinterpret_cast<RejectCountFn>(
      dlsym(handle, "opencuda_cudnn_pool_forward_admit_reject_count"));
  api.pool_admit_local = reinterpret_cast<CountFn>(
      dlsym(handle, "opencuda_cudnn_pool_forward_admit_local_count"));
  api.pool_reset = reinterpret_cast<ResetFn>(
      dlsym(handle, "opencuda_cudnn_pool_forward_admit_reset_stats"));
  api.version_local = reinterpret_cast<CountFn>(
      dlsym(handle, "opencuda_cudnn_getversion_local_count"));
  api.version_from_official = reinterpret_cast<CountFn>(
      dlsym(handle, "opencuda_cudnn_getversion_from_official_count"));
  api.version_fallback = reinterpret_cast<CountFn>(
      dlsym(handle, "opencuda_cudnn_getversion_fallback_count"));
  api.version_reset = reinterpret_cast<ResetFn>(
      dlsym(handle, "opencuda_cudnn_getversion_admit_reset_stats"));
  return api;
}

struct OfficialApi {
  // 本批被测符号的官方对照侧。
  BnInferFn bn_infer = nullptr;
  PoolFwdFn pool_fwd = nullptr;
  CreatePoolFn create_pool = nullptr;
  DestroyPoolFn destroy_pool = nullptr;
  SetPoolNdFn set_pool_nd = nullptr;
  GetPoolNdFn get_pool_nd = nullptr;
  GetVersionFn get_version = nullptr;
  // fixture（不是本批被测对象、但需要官方行为做对照/清理）。
  GetTensorNdFn get_tensor_nd = nullptr;
  CreateTensorFn create_tensor = nullptr;
  DestroyTensorFn destroy_tensor = nullptr;
  SetTensorNdFn set_tensor_nd = nullptr;
  CreateHandleFn create_handle = nullptr;
  DestroyHandleFn destroy_handle = nullptr;

  bool Ready() const {
    return bn_infer != nullptr && pool_fwd != nullptr && create_pool != nullptr &&
           destroy_pool != nullptr && set_pool_nd != nullptr &&
           get_pool_nd != nullptr && get_version != nullptr &&
           get_tensor_nd != nullptr && create_tensor != nullptr &&
           destroy_tensor != nullptr && set_tensor_nd != nullptr &&
           create_handle != nullptr && destroy_handle != nullptr;
  }
};

OfficialApi LoadOfficial() {
  OfficialApi api;
  api.bn_infer = OfficialSym<BnInferFn>("cudnnBatchNormalizationForwardInference");
  api.pool_fwd = OfficialSym<PoolFwdFn>("cudnnPoolingForward");
  api.create_pool = OfficialSym<CreatePoolFn>("cudnnCreatePoolingDescriptor");
  api.destroy_pool = OfficialSym<DestroyPoolFn>("cudnnDestroyPoolingDescriptor");
  api.set_pool_nd = OfficialSym<SetPoolNdFn>("cudnnSetPoolingNdDescriptor");
  api.get_pool_nd = OfficialSym<GetPoolNdFn>("cudnnGetPoolingNdDescriptor");
  api.get_version = OfficialSym<GetVersionFn>("cudnnGetVersion");
  api.get_tensor_nd = OfficialSym<GetTensorNdFn>("cudnnGetTensorNdDescriptor");
  api.create_tensor = OfficialSym<CreateTensorFn>("cudnnCreateTensorDescriptor");
  api.destroy_tensor = OfficialSym<DestroyTensorFn>("cudnnDestroyTensorDescriptor");
  api.set_tensor_nd = OfficialSym<SetTensorNdFn>("cudnnSetTensorNdDescriptor");
  api.create_handle = OfficialSym<CreateHandleFn>("cudnnCreate");
  api.destroy_handle = OfficialSym<DestroyHandleFn>("cudnnDestroy");
  return api;
}

// ════════════════════════════════════════════════════════════════════════════
// GPU 夹具（驱动 API，与 test_cudnn_conv_gpu.cc 同一条路）
// ════════════════════════════════════════════════════════════════════════════

// 一块设备内存（RAII）。
struct DeviceBuf {
  CUdeviceptr ptr = 0;
  size_t bytes = 0;
  ~DeviceBuf() {
    const DriverApi& api = GetDriver();
    if (ptr != 0 && api.mem_free_v2 != nullptr) {
      api.mem_free_v2(ptr);
    }
  }
};

// 分配 + 上传。失败返回 false。
bool UploadDevice(const void* host, size_t bytes, DeviceBuf* buf, std::string* error) {
  const DriverApi& api = GetDriver();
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
  buf->ptr = ptr;
  buf->bytes = bytes;
  return true;
}

// 下载。
bool DownloadDevice(const DeviceBuf& buf, void* host, std::string* error) {
  const DriverApi& api = GetDriver();
  if (api.memcpy_dtoh_v2(host, buf.ptr, buf.bytes) != CUDA_SUCCESS) {
    *error = "cuMemcpyDtoH_v2 失败";
    return false;
  }
  return true;
}

void SyncDefault() {
  GetDriver().stream_synchronize(nullptr);
}

// ════════════════════════════════════════════════════════════════════════════
// 容差（唯一来源：tests/differential/tolerance.json 的 libcudnn.so.9 库级档）
// ════════════════════════════════════════════════════════════════════════════

struct Tolerance {
  double rtol = 0.0;
  double atol = 0.0;
};

// 读 libraries."libcudnn.so.9".numeric（红线 A：既有档能套 —— 本批 fp32 全套上；
// fp16 不适用：官方 legacy BN 拒绝 HALF，pooling HALF 走转发，见交付说明）。
//
// SA-0127：路径解析收敛到 ResolveToleranceJsonPath —— env OPENCUDA_TOLERANCE_JSON
// 覆盖 → 烘焙 OPENCUDA_REPO_ROOT → 构建目录副本（每次构建刷新）。烘焙树死了不再
// 假 SKIP（本文件的数值用例曾在 SA-0123 因此 masked 崩溃病灶）；全失败时解析轨迹
// 打 stderr 并写入 LastToleranceResolveTrace()（SKIP 调用点拼接）。**签名不变**。
bool LoadCudnnTolerance(Tolerance* out) {
  std::string trace;
  const std::string path = ::opencuda::test::ResolveToleranceJsonPath(&trace);
  if (path.empty()) {
    std::fprintf(stderr, "    [tol] %s\n", trace.c_str());
    return false;
  }
  std::FILE* file = std::fopen(path.c_str(), "rb");
  if (file == nullptr) {
    std::fprintf(stderr,
                 "    [tol] 打不开 %s（解析器确认其存在 —— 查权限/竞态）\n",
                 path.c_str());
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

// 逐元素比对（容差档；NaN 按「NaN 位置一致」判）。返回不合法元素个数。
int CompareTolerance(const std::vector<float>& actual,
                     const std::vector<float>& expected,
                     const Tolerance& tolerance, std::string* message) {
  if (actual.size() != expected.size()) {
    *message = "长度不一致";
    return 1;
  }
  int bad = 0;
  for (size_t i = 0; i < actual.size(); ++i) {
    const double got = actual[i];
    const double want = expected[i];
    if (std::isnan(got) != std::isnan(want)) {
      if (bad == 0) {
        *message = "第 " + std::to_string(i) + " 个元素 NaN 不一致";
      }
      ++bad;
      continue;
    }
    if (std::isnan(got)) {
      continue;
    }
    const double limit = tolerance.atol + tolerance.rtol * std::fabs(want);
    if (std::fabs(got - want) > limit) {
      if (bad == 0) {
        *message = "第 " + std::to_string(i) + " 个元素超差：实际 " +
                   std::to_string(got) + "，期望 " + std::to_string(want) +
                   "，限 " + std::to_string(limit);
      }
      ++bad;
    }
  }
  return bad;
}

// 逐位比对（转发路径的忠实性：产物转发后 = 官方同输入 → 应逐位一致）。
int CompareBitwise(const std::vector<float>& a, const std::vector<float>& b,
                   std::string* message) {
  if (a.size() != b.size()) {
    *message = "长度不一致";
    return 1;
  }
  int bad = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    const bool same = (std::isnan(a[i]) && std::isnan(b[i])) || (a[i] == b[i]);
    if (!same && bad == 0) {
      *message = "第 " + std::to_string(i) + " 个元素不一致：" +
                 std::to_string(a[i]) + " vs " + std::to_string(b[i]);
    }
    if (!same) {
      ++bad;
    }
  }
  return bad;
}

// ════════════════════════════════════════════════════════════════════════════
// 确定性输入 + 主机参考（独立交叉验证用）
// ════════════════════════════════════════════════════════════════════════════

// LCG（确定性；与 cudnn_conv_reference.h 的 ConvRandomValues 同思路）。
std::vector<float> DeterministicValues(size_t count, uint64_t seed,
                                       float lo, float hi) {
  std::vector<float> out(count);
  uint64_t state = seed * 2862933555777941757ULL + 3037000493ULL;
  for (size_t i = 0; i < count; ++i) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    const double u = static_cast<double>((state >> 33) & 0x7FFFFFFFULL) /
                     static_cast<double>(0x7FFFFFFF);
    out[i] = static_cast<float>(lo + u * (hi - lo));
  }
  return out;
}

std::vector<int> ContiguousStrides(const std::vector<int>& dims) {
  std::vector<int> strides(dims.size(), 1);
  for (int i = static_cast<int>(dims.size()) - 2; i >= 0; --i) {
    strides[i] = strides[i + 1] * dims[i + 1];
  }
  return strides;
}

// BN 推理的主机参考（double 算术；SA-0102 探针已证官方 vs double 参考 ≤ 2.6e-6）。
// spatial：stats [1,C,1,1]，k=c；per-act：stats [1,C,H,W]，k=c*H*W+h*W+w。
std::vector<float> ReferenceBnInference(const std::vector<float>& x, int n, int c,
                                        int h, int w,
                                        const std::vector<float>& scale,
                                        const std::vector<float>& bias,
                                        const std::vector<float>& mean,
                                        const std::vector<float>& var,
                                        bool per_activation, double epsilon) {
  const size_t total = static_cast<size_t>(n) * c * h * w;
  std::vector<float> out(total);
  for (size_t i = 0; i < total; ++i) {
    const size_t rem = i % (static_cast<size_t>(c) * h * w);
    const size_t k = per_activation ? rem : rem / (static_cast<size_t>(h) * w);
    const double centered = static_cast<double>(x[i]) - mean[k];
    const double denom = std::sqrt(static_cast<double>(var[k]) + epsilon);
    out[i] = static_cast<float>(
        static_cast<double>(scale[k]) * centered / denom + bias[k]);
  }
  return out;
}

// pooling 的主机参考（double 算术；通用 Nd，≤ 6 维 —— 测试只用 2D/3D）。
std::vector<float> ReferencePoolingMax(const std::vector<float>& x,
                                       const std::vector<int>& x_dims,
                                       const std::vector<int>& window,
                                       const std::vector<int>& pad,
                                       const std::vector<int>& stride,
                                       const std::vector<int>& y_dims) {
  const int nd = static_cast<int>(window.size());
  const std::vector<int> xs = ContiguousStrides(x_dims);
  size_t total_y = 1;
  for (int d : y_dims) total_y *= static_cast<size_t>(d);
  std::vector<float> out(total_y, 0.0f);
  size_t window_total = 1;
  for (int d : window) window_total *= static_cast<size_t>(d);
  for (size_t yi = 0; yi < total_y; ++yi) {
    // 解码 y 坐标（显式公式：coords[d] = (yi / step_d) % y_dims[d]，
    // step_d = Π_{e>d} y_dims[e] —— 最高位维在前）。
    std::vector<int> y_coords(y_dims.size(), 0);
    for (int d = 0; d < static_cast<int>(y_dims.size()); ++d) {
      size_t step = 1;
      for (int e = d + 1; e < static_cast<int>(y_dims.size()); ++e) {
        step *= static_cast<size_t>(y_dims[e]);
      }
      y_coords[d] = static_cast<int>((yi / step) % static_cast<size_t>(y_dims[d]));
    }
    // 窗口遍历
    double best = 0.0;
    bool has = false;
    for (size_t w = 0; w < window_total; ++w) {
      size_t t = w;
      bool in_range = true;
      long long x_index = 0;
      for (int d = 0; d < nd; ++d) {
        const int pos = static_cast<int>(t % static_cast<size_t>(window[d]));
        t /= static_cast<size_t>(window[d]);
        const long long coord = static_cast<long long>(y_coords[2 + d]) *
                                    stride[d] -
                                pad[d] + pos;
        if (coord < 0 || coord >= x_dims[2 + d]) {
          in_range = false;
        }
        x_index += coord * xs[2 + d];
      }
      if (!in_range) {
        continue;
      }
      const long long n = y_coords[0];
      const long long c = y_coords[1];
      const long long base = n * xs[0] + c * xs[1];
      const double v = x[static_cast<size_t>(base + x_index)];
      if (!has || v > best) {
        best = v;
        has = true;
      }
    }
    out[yi] = has ? static_cast<float>(best) : 0.0f;
  }
  return out;
}

std::vector<float> ReferencePoolingAvg(const std::vector<float>& x,
                                       const std::vector<int>& x_dims,
                                       const std::vector<int>& window,
                                       const std::vector<int>& pad,
                                       const std::vector<int>& stride,
                                       const std::vector<int>& y_dims,
                                       bool include_padding) {
  const int nd = static_cast<int>(window.size());
  const std::vector<int> xs = ContiguousStrides(x_dims);
  size_t total_y = 1;
  for (int d : y_dims) total_y *= static_cast<size_t>(d);
  std::vector<float> out(total_y, 0.0f);
  long long window_total = 1;
  for (int d : window) window_total *= d;
  for (size_t yi = 0; yi < total_y; ++yi) {
    // 解码 y 坐标（与 ReferencePoolingMax 同一显式公式）。
    std::vector<int> y_coords(y_dims.size(), 0);
    for (int d = 0; d < static_cast<int>(y_dims.size()); ++d) {
      size_t step = 1;
      for (int e = d + 1; e < static_cast<int>(y_dims.size()); ++e) {
        step *= static_cast<size_t>(y_dims[e]);
      }
      y_coords[d] = static_cast<int>((yi / step) % static_cast<size_t>(y_dims[d]));
    }
    double sum = 0.0;
    long long in_count = 0;
    for (long long w = 0; w < window_total; ++w) {
      long long t = w;
      bool in_range = true;
      long long x_index = 0;
      for (int d = 0; d < nd; ++d) {
        const int pos = static_cast<int>(t % window[d]);
        t /= window[d];
        const long long coord = static_cast<long long>(y_coords[2 + d]) *
                                    stride[d] -
                                pad[d] + pos;
        if (coord < 0 || coord >= x_dims[2 + d]) {
          in_range = false;
        }
        x_index += coord * xs[2 + d];
      }
      if (!in_range) {
        continue;
      }
      const long long n = y_coords[0];
      const long long c = y_coords[1];
      sum += x[static_cast<size_t>(n * xs[0] + c * xs[1] + x_index)];
      ++in_count;
    }
    const long long divisor = include_padding ? window_total
                                  : (in_count > 0 ? in_count : 1);
    out[yi] = static_cast<float>(sum / static_cast<double>(divisor));
  }
  return out;
}

// ════════════════════════════════════════════════════════════════════════════
// 1. 产物绑定（d_d 回退后的形态）：3 个真实现 = T；三件套 = W（生成器弱桩）
// ════════════════════════════════════════════════════════════════════════════

TEST(CudnnObservedOpsProduct, StrongImplsTAndTrioWeakPerDdRollback) {
  const std::string product_path = PickCudnnProductPath();
  if (product_path.empty()) {
    SKIP_TEST("找不到产物 libcudnn.so.9（在可执行文件目录）");
  }
  const std::string official_path =
      opencuda::forward::FindRealLibraryPath(kCudnnSoname);

  // ① 3 个真实现：STB_GLOBAL 强定义（不是弱桩），归属我们的产物。
  for (const char* symbol : kStrongSymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        QueryDynamicSymbol(product_path, symbol);
    if (info.binding == SymbolBinding::kNotFound) {
      SKIP_TEST(std::string("产物 .dynsym 里没有 ") + symbol +
                "（被版本脚本局部化？真实现必须是 T）");
    }
    EXPECT_TRUE(info.binding == SymbolBinding::kGlobal);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.is_function);

    void* handle = dlopen(product_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    ASSERT_TRUE(handle != nullptr);
    void* address = dlsym(handle, symbol);
    ASSERT_TRUE(address != nullptr);
    const std::string owner = OwnerPathOf(address);
    ASSERT_TRUE(!owner.empty());
    EXPECT_TRUE(SameFile(owner, product_path));
    if (!official_path.empty()) {
      EXPECT_FALSE(SameFile(owner, official_path));
    }
  }

  // ② 三件套：d_d 回退后必须是**弱桩 W**（生成器桩回归）—— 不再是强定义。
  //    归属仍是我们的产物（弱桩是生成器写进产物的，转发官方）；不是官方改名副本。
  for (const char* symbol : kShellSymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        QueryDynamicSymbol(product_path, symbol);
    if (info.binding == SymbolBinding::kNotFound) {
      SKIP_TEST(std::string("产物 .dynsym 里没有 ") + symbol +
                "（三件套的生成器弱桩缺失 —— 构建异常）");
    }
    EXPECT_TRUE(info.binding == SymbolBinding::kWeak);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.is_function);

    void* handle = dlopen(product_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    ASSERT_TRUE(handle != nullptr);
    void* address = dlsym(handle, symbol);
    ASSERT_TRUE(address != nullptr);
    const std::string owner = OwnerPathOf(address);
    ASSERT_TRUE(!owner.empty());
    EXPECT_TRUE(SameFile(owner, product_path));
    if (!official_path.empty()) {
      EXPECT_FALSE(SameFile(owner, official_path));
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 2. GetVersion：产物值 == 官方值（框架按它选 API 路径 —— 任务书 §二）
// ════════════════════════════════════════════════════════════════════════════

TEST(CudnnObservedOpsBehavior, GetVersionMatchesOfficial) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready()) {
    SKIP_TEST("产物未就绪（找不到 libcudnn.so.9 或符号缺失）");
  }
  if (!official.Ready()) {
    SKIP_TEST("cuDNN 的改名副本未准备（先跑 tools/forward/prepare_real_libs.py）");
  }

  product.version_reset();
  const size_t product_value = product.get_version();
  const size_t official_value = official.get_version();

  // 主判据：产物 == 官方（不写死数值 —— 版本是环境事实；本环境实测 92400，
  // 记录在交付说明；若基线漂移，这条断言依然成立）。
  EXPECT_EQ(product_value, official_value);
  EXPECT_TRUE(product_value > 0);

  // 路由：本地作答 + 值来自官方副本 + 无回退。
  EXPECT_EQ(product.version_local(), 1ULL);
  EXPECT_EQ(product.version_from_official(), 1ULL);
  EXPECT_EQ(product.version_fallback(), 0ULL);
}

// ════════════════════════════════════════════════════════════════════════════
// 3. pooling 描述符三件套（d_d 回退后 = 产物 W 桩）：Create/Set → 官方 getter 读回
//    —— 本用例现在是「W 桩转发忠实 + 官方 getter 往返」的测试（仍有价值）
// ════════════════════════════════════════════════════════════════════════════

TEST(CudnnObservedOpsBehavior, PoolingDescriptorRoundTripViaOfficialGetter) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) {
    SKIP_TEST(kNotReadySkipReason);
  }

  // 两个描述符（隔离性）。
  OcPoolingDesc d1 = nullptr;
  OcPoolingDesc d2 = nullptr;
  ASSERT_EQ(product.create_pool(&d1), kOcSuccess);
  ASSERT_EQ(product.create_pool(&d2), kOcSuccess);
  ASSERT_TRUE(d1 != nullptr && d2 != nullptr);
  EXPECT_TRUE(d1 != d2);

  // Set（产物 W 桩 → 转发到达官方对象，d_d 回退后形态）：两个不同的配置。
  const int w1[2] = {3, 3};
  const int p1[2] = {1, 1};
  const int s1[2] = {2, 2};
  ASSERT_EQ(product.set_pool_nd(d1, kPoolAvgExc, kNanPropagate, 2, w1, p1, s1),
            kOcSuccess);
  const int w2[3] = {2, 2, 2};
  const int p2[3] = {0, 0, 0};
  const int s2[3] = {2, 2, 2};
  ASSERT_EQ(product.set_pool_nd(d2, kPoolMax, kNanNotPropagate, 3, w2, p2, s2),
            kOcSuccess);

  // 官方 getter 读回 d1：状态确实到了官方对象（SA-0090 §2.1 同款论证的验证）。
  {
    int mode = -1;
    int nan_opt = -1;
    int nb = -1;
    int window[2] = {0, 0};
    int pad[2] = {0, 0};
    int stride[2] = {0, 0};
    ASSERT_EQ(official.get_pool_nd(d1, 2, &mode, &nan_opt, &nb, window, pad,
                                   stride),
              kOcSuccess);
    EXPECT_EQ(mode, kPoolAvgExc);
    EXPECT_EQ(nan_opt, kNanPropagate);
    EXPECT_EQ(nb, 2);
    EXPECT_TRUE(window[0] == 3 && window[1] == 3);
    EXPECT_TRUE(pad[0] == 1 && pad[1] == 1);
    EXPECT_TRUE(stride[0] == 2 && stride[1] == 2);
  }
  // 隔离：d2 读回不受 d1 影响。
  {
    int mode = -1;
    int nan_opt = -1;
    int nb = -1;
    int window[3] = {0, 0, 0};
    int pad[3] = {0, 0, 0};
    int stride[3] = {0, 0, 0};
    ASSERT_EQ(official.get_pool_nd(d2, 3, &mode, &nan_opt, &nb, window, pad,
                                   stride),
              kOcSuccess);
    EXPECT_EQ(mode, kPoolMax);
    EXPECT_EQ(nb, 3);
    EXPECT_TRUE(window[0] == 2 && window[1] == 2 && window[2] == 2);
  }

  // 自清理（§9.2.1 第 2 条）。
  EXPECT_EQ(product.destroy_pool(d1), kOcSuccess);
  EXPECT_EQ(product.destroy_pool(d2), kOcSuccess);
}

// ════════════════════════════════════════════════════════════════════════════
// 4. pooling 数值差分：产物 vs 官方（同输入）+ 主机参考独立交叉
// ════════════════════════════════════════════════════════════════════════════

struct PoolCase {
  const char* name;
  std::vector<int> x_dims;
  std::vector<int> window;
  std::vector<int> pad;
  std::vector<int> stride;
  int mode;
  int nan_opt;
  uint64_t seed;
  bool inject_nan;  // 在第一个元素放一个 NaN（只对 max 有意义）
};

std::vector<int> PoolingOutputDims(const std::vector<int>& x_dims,
                                   const std::vector<int>& window,
                                   const std::vector<int>& pad,
                                   const std::vector<int>& stride) {
  std::vector<int> y_dims = {x_dims[0], x_dims[1]};
  for (size_t d = 0; d < window.size(); ++d) {
    y_dims.push_back((x_dims[2 + d] + 2 * pad[d] - window[d]) / stride[d] + 1);
  }
  return y_dims;
}

void RunPoolingNumerics(const ProductApi& product, const OfficialApi& official,
                        const PoolCase& item) {
  // SA-0123：防御线（**不得只靠它** —— wrapper TEST 的 guard 才是主防线）。
  // 若将来有人删掉 wrapper 的 guard，这里把「空指针 core dump」变成可见 FAIL
  // （EXPECT_TRUE(false)），而不是静默跳过或崩溃。正常路径永不触发。
  if (!product.Ready() || !official.Ready()) {
    EXPECT_TRUE(false);
    return;
  }
  Tolerance tolerance;
  if (!LoadCudnnTolerance(&tolerance)) {
    SKIP_TEST(std::string("读不到 tolerance.json 的 libcudnn.so.9 档位（不另写一份容差）") +
              ::opencuda::test::LastToleranceResolveTrace());
  }
  if (!EnsureCurrentContext()) {
    SKIP_TEST("建不出 CUDA 上下文（当前环境没有可用 GPU？）");
  }

  const std::vector<int> y_dims =
      PoolingOutputDims(item.x_dims, item.window, item.pad, item.stride);
  size_t x_total = 1;
  for (int d : item.x_dims) x_total *= static_cast<size_t>(d);
  size_t y_total = 1;
  for (int d : y_dims) y_total *= static_cast<size_t>(d);

  std::vector<float> x_host = DeterministicValues(x_total, item.seed, -2.0f, 3.0f);
  if (item.inject_nan) {
    x_host[0] = std::nanf("");
  }

  // 描述符：x/y 用官方 fixture（非本批被测对象）；pooling 描述符用产物的
  // **W 桩**（d_d 回退后三件套 = 生成器弱桩，转发官方 —— 语义与强壳完全一致）。
  OcTensorDesc xd = nullptr;
  OcTensorDesc yd = nullptr;
  OcPoolingDesc pd = nullptr;
  OcHandle handle = nullptr;
  ASSERT_EQ(official.create_tensor(&xd), kOcSuccess);
  ASSERT_EQ(official.create_tensor(&yd), kOcSuccess);
  ASSERT_EQ(official.create_handle(&handle), kOcSuccess);
  ASSERT_EQ(product.create_pool(&pd), kOcSuccess);

  const std::vector<int> xs = ContiguousStrides(item.x_dims);
  const std::vector<int> ys = ContiguousStrides(y_dims);
  bool ok = official.set_tensor_nd(xd, kDataFloat,
                                   static_cast<int>(item.x_dims.size()),
                                   item.x_dims.data(), xs.data()) == kOcSuccess &&
            official.set_tensor_nd(yd, kDataFloat,
                                   static_cast<int>(y_dims.size()),
                                   y_dims.data(), ys.data()) == kOcSuccess &&
            product.set_pool_nd(pd, item.mode, item.nan_opt,
                                static_cast<int>(item.window.size()),
                                item.window.data(), item.pad.data(),
                                item.stride.data()) == kOcSuccess;
  if (!ok) {
    if (xd) official.destroy_tensor(xd);
    if (yd) official.destroy_tensor(yd);
    if (pd) product.destroy_pool(pd);
    if (handle) official.destroy_handle(handle);
    SKIP_TEST("描述符/句柄创建失败（环境）");
  }

  DeviceBuf dx;
  DeviceBuf dy_official;
  DeviceBuf dy_product;
  std::string error;
  const std::vector<float> zeros_y(y_total, 0.0f);
  ok = UploadDevice(x_host.data(), x_total * sizeof(float), &dx, &error) &&
       UploadDevice(zeros_y.data(), y_total * sizeof(float), &dy_official, &error) &&
       UploadDevice(zeros_y.data(), y_total * sizeof(float), &dy_product, &error);
  if (!ok) {
    EXPECT_TRUE(false);
    std::fprintf(stderr, "    [pool:%s] %s\n", item.name, error.c_str());
  }

  const float alpha = 1.0f;
  const float beta = 0.0f;

  // 官方先跑（对照侧），产物后跑（被测侧）—— 同输入。
  const int rc_official =
      official.pool_fwd(handle, pd, &alpha, xd,
                        reinterpret_cast<const void*>(dx.ptr), &beta, yd,
                        reinterpret_cast<void*>(dy_official.ptr));
  SyncDefault();
  product.pool_reset();
  const int rc_product =
      product.pool_fwd(handle, pd, &alpha, xd,
                       reinterpret_cast<const void*>(dx.ptr), &beta, yd,
                       reinterpret_cast<void*>(dy_product.ptr));
  SyncDefault();

  EXPECT_EQ(rc_product, rc_official);
  if (rc_official != kOcSuccess || rc_product != kOcSuccess) {
    std::fprintf(stderr, "    [pool:%s] rc 非成功：官方 %d / 产物 %d\n", item.name,
                 rc_official, rc_product);
  }

  std::vector<float> y_official(y_total);
  std::vector<float> y_product(y_total);
  if (rc_official == kOcSuccess && rc_product == kOcSuccess) {
    EXPECT_TRUE(DownloadDevice(dy_official, y_official.data(), &error));
    EXPECT_TRUE(DownloadDevice(dy_product, y_product.data(), &error));

    // ① 产物 vs 官方（容差档；max 类实测逐位一致，avg 类 ≤ 1e-7 量级）。
    std::string message;
    const int bad = CompareTolerance(y_product, y_official, tolerance, &message);
    EXPECT_EQ(bad, 0);
    if (bad != 0) {
      std::fprintf(stderr, "    [pool:%s] vs 官方：%s\n", item.name, message.c_str());
    }

    // ② 产物 vs 主机参考（独立交叉；NaN 用例只比 NaN 位置 —— 参考实现不算 NaN）。
    if (!item.inject_nan) {
      std::vector<float> reference;
      if (item.mode == kPoolMax || item.mode == kPoolMaxDet) {
        reference = ReferencePoolingMax(x_host, item.x_dims, item.window,
                                        item.pad, item.stride, y_dims);
      } else {
        reference = ReferencePoolingAvg(x_host, item.x_dims, item.window,
                                        item.pad, item.stride, y_dims,
                                        item.mode == kPoolAvgInc);
      }
      const int bad_ref = CompareTolerance(y_product, reference, tolerance, &message);
      EXPECT_EQ(bad_ref, 0);
      if (bad_ref != 0) {
        std::fprintf(stderr, "    [pool:%s] vs 主机参考：%s\n", item.name,
                     message.c_str());
      }
    } else {
      // NaN 用例：产物与官方的 NaN 位置必须一致，且与策略一致。
      int nan_mismatch = 0;
      for (size_t i = 0; i < y_total; ++i) {
        if (std::isnan(y_product[i]) != std::isnan(y_official[i])) {
          ++nan_mismatch;
        }
      }
      EXPECT_EQ(nan_mismatch, 0);
      bool has_nan = false;
      for (float v : y_product) {
        has_nan = has_nan || std::isnan(v);
      }
      EXPECT_EQ(has_nan, item.nan_opt == kNanPropagate);
    }
  }

  // 路由：产物本地路径（钩子 Δ）。
  EXPECT_EQ(product.pool_local(), 1ULL);
  EXPECT_EQ(product.pool_forward(), 0ULL);
  EXPECT_EQ(product.pool_fail(), 0ULL);
  EXPECT_EQ(product.pool_admit_local(), 1ULL);

  // 自清理。
  SyncDefault();
  official.destroy_tensor(xd);
  official.destroy_tensor(yd);
  product.destroy_pool(pd);
  official.destroy_handle(handle);
}

TEST(CudnnObservedOpsBehavior, PoolingForwardNumericsMatchOfficial) {
  // SA-0123：wrapper 层 guard —— 必须放循环之前。SKIP_TEST 是 return 型宏：
  // guard 放进 RunPoolingNumerics helper 只能 return 出 helper，下面的循环会
  // 带着空指针继续下一轮 → 缺改名副本时 core dump（PM 复现铁证，SA-0123 任务书
  // §一）。guard 未触发（env 齐备）时执行与修复前完全一致（同断言、同计数）。
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) {
    SKIP_TEST(kNotReadySkipReason);
  }
  const std::vector<PoolCase> cases = {
      // 观测形状族：ResNet 系 7×7 max（window 3 / stride 2）。
      {"max_7x7", {1, 2, 7, 7}, {3, 3}, {0, 0}, {2, 2}, kPoolMax,
       kNanNotPropagate, 11, false},
      // MAX_DETERMINISTIC：与 MAX 同值（探针实测）。
      {"max_det_7x7", {1, 2, 7, 7}, {3, 3}, {0, 0}, {2, 2}, kPoolMaxDet,
       kNanNotPropagate, 11, false},
      // avg 两变体（带 padding：除数语义的分水岭）。
      {"avg_inc_pad", {1, 2, 6, 6}, {3, 3}, {1, 1}, {1, 1}, kPoolAvgInc,
       kNanNotPropagate, 22, false},
      {"avg_exc_pad", {1, 2, 6, 6}, {3, 3}, {1, 1}, {1, 1}, kPoolAvgExc,
       kNanNotPropagate, 22, false},
      // 3D（探针实测官方支持）。
      {"max_3d", {1, 2, 5, 5, 5}, {2, 2, 2}, {0, 0, 0}, {2, 2, 2}, kPoolMax,
       kNanNotPropagate, 33, false},
      // NaN 两策略。
      {"max_nan_noprop", {1, 1, 3, 3}, {2, 2}, {0, 0}, {2, 2}, kPoolMax,
       kNanNotPropagate, 44, true},
      {"max_nan_prop", {1, 1, 3, 3}, {2, 2}, {0, 0}, {2, 2}, kPoolMax,
       kNanPropagate, 44, true},
  };
  for (const PoolCase& item : cases) {
    RunPoolingNumerics(product, official, item);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 5. BN 推理数值差分：ResNet-50 真实形状族 × spatial/per-act
// ════════════════════════════════════════════════════════════════════════════

struct BnCase {
  const char* name;
  int n;
  int c;
  int h;
  int w;
  bool per_activation;
  uint64_t seed;
};

void RunBnNumerics(const ProductApi& product, const OfficialApi& official,
                   const BnCase& item) {
  // SA-0123：防御线（**不得只靠它** —— wrapper TEST 的 guard 才是主防线）。
  // 与 RunPoolingNumerics 同款：若将来 wrapper 的 guard 被删，这里把
  // 「空指针 core dump」变成可见 FAIL。正常路径永不触发。
  if (!product.Ready() || !official.Ready()) {
    EXPECT_TRUE(false);
    return;
  }
  Tolerance tolerance;
  if (!LoadCudnnTolerance(&tolerance)) {
    SKIP_TEST(std::string("读不到 tolerance.json 的 libcudnn.so.9 档位") +
              ::opencuda::test::LastToleranceResolveTrace());
  }
  if (!EnsureCurrentContext()) {
    SKIP_TEST("建不出 CUDA 上下文（当前环境没有可用 GPU？）");
  }

  const size_t total = static_cast<size_t>(item.n) * item.c * item.h * item.w;
  const size_t stats_count =
      item.per_activation ? static_cast<size_t>(item.c) * item.h * item.w
                          : static_cast<size_t>(item.c);

  std::vector<float> x_host = DeterministicValues(total, item.seed, -2.0f, 2.0f);
  std::vector<float> scale_host =
      DeterministicValues(stats_count, item.seed + 1, 0.5f, 1.5f);
  std::vector<float> bias_host =
      DeterministicValues(stats_count, item.seed + 2, -0.5f, 0.5f);
  std::vector<float> mean_host =
      DeterministicValues(stats_count, item.seed + 3, -0.25f, 0.25f);
  std::vector<float> var_host =
      DeterministicValues(stats_count, item.seed + 4, 0.5f, 2.0f);

  // 描述符：x/y/stats 全用官方 fixture（本批被测对象是 BN 函数本身）。
  OcTensorDesc xd = nullptr;
  OcTensorDesc yd = nullptr;
  OcTensorDesc sd = nullptr;
  OcHandle handle = nullptr;
  ASSERT_EQ(official.create_tensor(&xd), kOcSuccess);
  ASSERT_EQ(official.create_tensor(&yd), kOcSuccess);
  ASSERT_EQ(official.create_tensor(&sd), kOcSuccess);
  ASSERT_EQ(official.create_handle(&handle), kOcSuccess);

  const std::vector<int> x_dims = {item.n, item.c, item.h, item.w};
  const std::vector<int> xs = ContiguousStrides(x_dims);
  std::vector<int> s_dims;
  std::vector<int> ss;
  if (item.per_activation) {
    s_dims = {1, item.c, item.h, item.w};
    ss = ContiguousStrides(s_dims);
  } else {
    s_dims = {1, item.c, 1, 1};
    ss = ContiguousStrides(s_dims);
  }

  bool ok = official.set_tensor_nd(xd, kDataFloat, 4, x_dims.data(), xs.data()) ==
                kOcSuccess &&
            official.set_tensor_nd(yd, kDataFloat, 4, x_dims.data(), xs.data()) ==
                kOcSuccess &&
            official.set_tensor_nd(sd, kDataFloat, 4, s_dims.data(), ss.data()) ==
                kOcSuccess;
  if (!ok) {
    official.destroy_tensor(xd);
    official.destroy_tensor(yd);
    official.destroy_tensor(sd);
    official.destroy_handle(handle);
    SKIP_TEST("描述符/句柄创建失败（环境）");
  }

  DeviceBuf dx;
  DeviceBuf dy_official;
  DeviceBuf dy_product;
  DeviceBuf dscale;
  DeviceBuf dbias;
  DeviceBuf dmean;
  DeviceBuf dvar;
  std::string error;
  const std::vector<float> zeros_y(total, 0.0f);
  ok = UploadDevice(x_host.data(), total * sizeof(float), &dx, &error) &&
       UploadDevice(zeros_y.data(), total * sizeof(float), &dy_official, &error) &&
       UploadDevice(zeros_y.data(), total * sizeof(float), &dy_product, &error) &&
       UploadDevice(scale_host.data(), stats_count * sizeof(float), &dscale,
                    &error) &&
       UploadDevice(bias_host.data(), stats_count * sizeof(float), &dbias,
                    &error) &&
       UploadDevice(mean_host.data(), stats_count * sizeof(float), &dmean,
                    &error) &&
       UploadDevice(var_host.data(), stats_count * sizeof(float), &dvar, &error);
  if (!ok) {
    EXPECT_TRUE(false);
    std::fprintf(stderr, "    [bn:%s] %s\n", item.name, error.c_str());
  }

  const float alpha = 1.0f;
  const float beta = 0.0f;
  const double epsilon = 1e-5;
  const int mode = item.per_activation ? kBNPerActivation : kBNSpatial;

  const int rc_official = official.bn_infer(
      handle, mode, &alpha, &beta, xd, reinterpret_cast<const void*>(dx.ptr), yd,
      reinterpret_cast<void*>(dy_official.ptr), sd,
      reinterpret_cast<const void*>(dscale.ptr),
      reinterpret_cast<const void*>(dbias.ptr),
      reinterpret_cast<const void*>(dmean.ptr),
      reinterpret_cast<const void*>(dvar.ptr), epsilon);
  SyncDefault();
  product.bn_reset();
  const int rc_product = product.bn_infer(
      handle, mode, &alpha, &beta, xd, reinterpret_cast<const void*>(dx.ptr), yd,
      reinterpret_cast<void*>(dy_product.ptr), sd,
      reinterpret_cast<const void*>(dscale.ptr),
      reinterpret_cast<const void*>(dbias.ptr),
      reinterpret_cast<const void*>(dmean.ptr),
      reinterpret_cast<const void*>(dvar.ptr), epsilon);
  SyncDefault();

  EXPECT_EQ(rc_product, rc_official);
  if (rc_official != kOcSuccess || rc_product != kOcSuccess) {
    std::fprintf(stderr, "    [bn:%s] rc 非成功：官方 %d / 产物 %d\n", item.name,
                 rc_official, rc_product);
  }

  std::vector<float> y_official(total);
  std::vector<float> y_product(total);
  if (rc_official == kOcSuccess && rc_product == kOcSuccess) {
    EXPECT_TRUE(DownloadDevice(dy_official, y_official.data(), &error));
    EXPECT_TRUE(DownloadDevice(dy_product, y_product.data(), &error));

    // ① 产物 vs 官方（容差档；探针实测官方 vs double 参考 ≤ 2.6e-6）。
    std::string message;
    const int bad = CompareTolerance(y_product, y_official, tolerance, &message);
    EXPECT_EQ(bad, 0);
    if (bad != 0) {
      std::fprintf(stderr, "    [bn:%s] vs 官方：%s\n", item.name, message.c_str());
    }

    // ② 产物 vs 主机参考（独立交叉）。
    const std::vector<float> reference = ReferenceBnInference(
        x_host, item.n, item.c, item.h, item.w, scale_host, bias_host, mean_host,
        var_host, item.per_activation, epsilon);
    const int bad_ref = CompareTolerance(y_product, reference, tolerance, &message);
    EXPECT_EQ(bad_ref, 0);
    if (bad_ref != 0) {
      std::fprintf(stderr, "    [bn:%s] vs 主机参考：%s\n", item.name,
                   message.c_str());
    }
  }

  // 路由：产物本地路径。
  EXPECT_EQ(product.bn_local(), 1ULL);
  EXPECT_EQ(product.bn_forward(), 0ULL);
  EXPECT_EQ(product.bn_fail(), 0ULL);
  EXPECT_EQ(product.bn_admit_local(), 1ULL);

  // 自清理。
  SyncDefault();
  official.destroy_tensor(xd);
  official.destroy_tensor(yd);
  official.destroy_tensor(sd);
  official.destroy_handle(handle);
}

TEST(CudnnObservedOpsBehavior, BnInferenceNumericsMatchOfficial) {
  // SA-0123：wrapper 层 guard —— 与 PoolingForwardNumericsMatchOfficial 同病灶
  // （PM 复现铁证：缺改名副本时本用例同样 core dump，registry 只点名 pooling、
  // BN 是同病灶漏记）。guard 必须放循环之前（SKIP_TEST 是 return 型宏，放
  // RunBnNumerics helper 里挡不住循环下一轮的空指针）。
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) {
    SKIP_TEST(kNotReadySkipReason);
  }
  // ResNet-50 真实形状族（coverage.csv observed shapes；N=1 单图推理）。
  const std::vector<BnCase> cases = {
      {"spatial_64_112", 1, 64, 112, 112, false, 101},
      {"spatial_256_56", 1, 256, 56, 56, false, 102},
      {"spatial_512_28", 1, 512, 28, 28, false, 103},
      {"spatial_1024_14", 1, 1024, 14, 14, false, 104},
      {"spatial_2048_7", 1, 2048, 7, 7, false, 105},
      {"peract_64_56", 1, 64, 56, 56, true, 106},
      {"spatial_8_32_28", 8, 32, 28, 28, false, 107},
  };
  for (const BnCase& item : cases) {
    RunBnNumerics(product, official, item);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 6. BN 推理路由矩阵（准入拒绝 → 转发 + reason 计数；rc 与官方相等）
// ════════════════════════════════════════════════════════════════════════════
//
// ⚠️ **不测**的路径（§9.2.1 第 3 条）：NULL handle / NULL xDesc / NULL
//    statsDesc —— 官方**段错误**（SA-0102 探针实测，独立进程捕捉）。我们的
//    实现对它们同样转发 → 官方段错误 → 行为一致，但「行为一致」无法用
//    测试表达（测试进程会跟着死）。
//
// 每个子用例：reset 钩子 → 产物调用 → 断言（rc == 官方 / reason Δ / 本地 Δ=0 /
// 转发 Δ=1 / y 缓冲按「官方不写则不写」断言）。

TEST(CudnnObservedOpsBehavior, BnInferenceRoutingMatrix) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) {
    SKIP_TEST(kNotReadySkipReason);
  }
  if (!EnsureCurrentContext()) {
    SKIP_TEST("建不出 CUDA 上下文（当前环境没有可用 GPU？）");
  }

  // 共用夹具：4D fp32 描述符 + 句柄 + 小缓冲。
  const std::vector<int> x_dims = {1, 4, 5, 5};
  const std::vector<int> xs = ContiguousStrides(x_dims);
  const std::vector<int> s_dims = {1, 4, 1, 1};
  const std::vector<int> ss = ContiguousStrides(s_dims);
  const size_t total = 100;
  const size_t stats_count = 4;

  OcTensorDesc xd = nullptr;
  OcTensorDesc yd = nullptr;
  OcTensorDesc sd = nullptr;
  OcTensorDesc sd_bad = nullptr;
  OcHandle handle = nullptr;
  ASSERT_EQ(official.create_tensor(&xd), kOcSuccess);
  ASSERT_EQ(official.create_tensor(&yd), kOcSuccess);
  ASSERT_EQ(official.create_tensor(&sd), kOcSuccess);
  ASSERT_EQ(official.create_tensor(&sd_bad), kOcSuccess);
  ASSERT_EQ(official.create_handle(&handle), kOcSuccess);
  ASSERT_EQ(official.set_tensor_nd(xd, kDataFloat, 4, x_dims.data(), xs.data()),
            kOcSuccess);
  ASSERT_EQ(official.set_tensor_nd(yd, kDataFloat, 4, x_dims.data(), xs.data()),
            kOcSuccess);
  ASSERT_EQ(official.set_tensor_nd(sd, kDataFloat, 4, s_dims.data(), ss.data()),
            kOcSuccess);
  // 形状不符的 stats 描述符：[1,C,2,2]（spatial mode 下官方实测回 2000、y 不变）。
  const std::vector<int> sbad_dims = {1, 4, 2, 2};
  const std::vector<int> sbad_str = ContiguousStrides(sbad_dims);
  ASSERT_EQ(official.set_tensor_nd(sd_bad, kDataFloat, 4, sbad_dims.data(),
                                   sbad_str.data()),
            kOcSuccess);

  std::vector<float> x_host = DeterministicValues(total, 7, -1.0f, 1.0f);
  std::vector<float> stats_host = DeterministicValues(stats_count, 8, 0.5f, 1.5f);
  DeviceBuf dx;
  DeviceBuf dscale;
  DeviceBuf dbias;
  DeviceBuf dmean;
  DeviceBuf dvar;
  std::string error;
  ASSERT_TRUE(UploadDevice(x_host.data(), total * sizeof(float), &dx, &error));
  ASSERT_TRUE(UploadDevice(stats_host.data(), stats_count * sizeof(float), &dscale,
                           &error));
  // bias/mean/var 复用同一块（值相同无妨 —— 路由用例不比对数值语义）。
  ASSERT_TRUE(UploadDevice(stats_host.data(), stats_count * sizeof(float), &dbias,
                           &error));
  ASSERT_TRUE(UploadDevice(stats_host.data(), stats_count * sizeof(float), &dmean,
                           &error));
  ASSERT_TRUE(UploadDevice(stats_host.data(), stats_count * sizeof(float), &dvar,
                           &error));

  const float alpha1 = 1.0f;
  const float beta0 = 0.0f;
  const float alpha2 = 2.0f;
  const double epsilon = 1e-5;

  // 调官方 + 产物各一次（独立 y 缓冲，哨兵 7.0），返回 (rc_off, rc_prod, yo, yp)。
  auto call_both = [&](int mode, const void* alpha, const void* beta,
                       OcTensorDesc x_desc, OcTensorDesc y_desc,
                       OcTensorDesc stats_desc, double eps) {
    const std::vector<float> zeros(total, 7.0f);
    DeviceBuf dy_o;
    DeviceBuf dy_p;
    std::string err;
    if (!UploadDevice(zeros.data(), total * sizeof(float), &dy_o, &err) ||
        !UploadDevice(zeros.data(), total * sizeof(float), &dy_p, &err)) {
      return std::make_tuple(-999, -999, std::vector<float>(),
                             std::vector<float>());
    }
    const int rc_off = official.bn_infer(
        handle, mode, alpha, beta, x_desc,
        reinterpret_cast<const void*>(dx.ptr), y_desc,
        reinterpret_cast<void*>(dy_o.ptr), stats_desc,
        reinterpret_cast<const void*>(dscale.ptr),
        reinterpret_cast<const void*>(dbias.ptr),
        reinterpret_cast<const void*>(dmean.ptr),
        reinterpret_cast<const void*>(dvar.ptr), eps);
    SyncDefault();
    product.bn_reset();
    const int rc_prod = product.bn_infer(
        handle, mode, alpha, beta, x_desc,
        reinterpret_cast<const void*>(dx.ptr), y_desc,
        reinterpret_cast<void*>(dy_p.ptr), stats_desc,
        reinterpret_cast<const void*>(dscale.ptr),
        reinterpret_cast<const void*>(dbias.ptr),
        reinterpret_cast<const void*>(dmean.ptr),
        reinterpret_cast<const void*>(dvar.ptr), eps);
    SyncDefault();
    std::vector<float> yo(total);
    std::vector<float> yp(total);
    DownloadDevice(dy_o, yo.data(), &err);
    DownloadDevice(dy_p, yp.data(), &err);
    return std::make_tuple(rc_off, rc_prod, yo, yp);
  };

  // r1：SPATIAL_PERSISTENT(2) → 转发（mode 拒绝）；官方照算 → 逐位一致。
  {
    auto [rc_off, rc_prod, yo, yp] =
        call_both(kBNSpatialPersistent, &alpha1, &beta0, xd, yd, sd, epsilon);
    EXPECT_EQ(rc_prod, rc_off);
    EXPECT_EQ(rc_off, kOcSuccess);
    std::string message;
    EXPECT_EQ(CompareBitwise(yp, yo, &message), 0);
    EXPECT_EQ(product.bn_reject(kBNRejectMode), 1ULL);
    EXPECT_EQ(product.bn_local(), 0ULL);
    EXPECT_EQ(product.bn_forward(), 1ULL);
  }

  // r2：HALF dtype → 转发（data_type 拒绝）；官方实测回 2000。
  {
    OcTensorDesc xh = nullptr;
    OcTensorDesc yh = nullptr;
    OcTensorDesc sh = nullptr;
    ASSERT_EQ(official.create_tensor(&xh), kOcSuccess);
    ASSERT_EQ(official.create_tensor(&yh), kOcSuccess);
    ASSERT_EQ(official.create_tensor(&sh), kOcSuccess);
    ASSERT_EQ(official.set_tensor_nd(xh, kDataHalf, 4, x_dims.data(), xs.data()),
              kOcSuccess);
    ASSERT_EQ(official.set_tensor_nd(yh, kDataHalf, 4, x_dims.data(), xs.data()),
              kOcSuccess);
    ASSERT_EQ(official.set_tensor_nd(sh, kDataHalf, 4, s_dims.data(), ss.data()),
              kOcSuccess);
    // HALF 数据缓冲（2 字节/元素）。
    DeviceBuf dxh;
    DeviceBuf dyh_o;
    DeviceBuf dyh_p;
    DeviceBuf dsh;
    std::string err;
    const std::vector<int16_t> xh_host(total, 0);
    const std::vector<int16_t> zeros_h(total, 0);
    const std::vector<int16_t> zeros_s(stats_count, 0);
    ASSERT_TRUE(UploadDevice(xh_host.data(), total * sizeof(int16_t), &dxh, &err));
    ASSERT_TRUE(UploadDevice(zeros_h.data(), total * sizeof(int16_t), &dyh_o, &err));
    ASSERT_TRUE(UploadDevice(zeros_h.data(), total * sizeof(int16_t), &dyh_p, &err));
    ASSERT_TRUE(UploadDevice(zeros_s.data(), stats_count * sizeof(int16_t), &dsh,
                             &err));
    const int rc_off = official.bn_infer(
        handle, kBNSpatial, &alpha1, &beta0, xh,
        reinterpret_cast<const void*>(dxh.ptr), yh,
        reinterpret_cast<void*>(dyh_o.ptr), sh,
        reinterpret_cast<const void*>(dsh.ptr),
        reinterpret_cast<const void*>(dsh.ptr),
        reinterpret_cast<const void*>(dsh.ptr),
        reinterpret_cast<const void*>(dsh.ptr), epsilon);
    SyncDefault();
    product.bn_reset();
    const int rc_prod = product.bn_infer(
        handle, kBNSpatial, &alpha1, &beta0, xh,
        reinterpret_cast<const void*>(dxh.ptr), yh,
        reinterpret_cast<void*>(dyh_p.ptr), sh,
        reinterpret_cast<const void*>(dsh.ptr),
        reinterpret_cast<const void*>(dsh.ptr),
        reinterpret_cast<const void*>(dsh.ptr),
        reinterpret_cast<const void*>(dsh.ptr), epsilon);
    SyncDefault();
    EXPECT_EQ(rc_prod, rc_off);
    EXPECT_EQ(rc_off, 2000);  // SA-0102 探针实测：官方拒绝 HALF（记录值，非判据来源）
    EXPECT_EQ(product.bn_reject(kBNRejectDataType), 1ULL);
    EXPECT_EQ(product.bn_local(), 0ULL);
    EXPECT_EQ(product.bn_forward(), 1ULL);
    official.destroy_tensor(xh);
    official.destroy_tensor(yh);
    official.destroy_tensor(sh);
  }

  // r3：alpha=2 → 转发（alpha_beta 拒绝）；官方照算 blend → 逐位一致。
  {
    auto [rc_off, rc_prod, yo, yp] =
        call_both(kBNSpatial, &alpha2, &beta0, xd, yd, sd, epsilon);
    EXPECT_EQ(rc_prod, rc_off);
    EXPECT_EQ(rc_off, kOcSuccess);
    std::string message;
    EXPECT_EQ(CompareBitwise(yp, yo, &message), 0);
    EXPECT_EQ(product.bn_reject(kBNRejectAlphaBeta), 1ULL);
    EXPECT_EQ(product.bn_local(), 0ULL);
    EXPECT_EQ(product.bn_forward(), 1ULL);
  }

  // r4：NULL x → 转发（null_pointer 拒绝）；官方实测回 2000、y 不写。
  {
    DeviceBuf dy_o;
    DeviceBuf dy_p;
    std::string err;
    const std::vector<float> zeros(total, 7.0f);
    ASSERT_TRUE(UploadDevice(zeros.data(), total * sizeof(float), &dy_o, &err));
    ASSERT_TRUE(UploadDevice(zeros.data(), total * sizeof(float), &dy_p, &err));
    const int rc_off = official.bn_infer(
        handle, kBNPerActivation, &alpha1, &beta0, xd, nullptr, yd,
        reinterpret_cast<void*>(dy_o.ptr), sd,
        reinterpret_cast<const void*>(dscale.ptr),
        reinterpret_cast<const void*>(dbias.ptr),
        reinterpret_cast<const void*>(dmean.ptr),
        reinterpret_cast<const void*>(dvar.ptr), epsilon);
    SyncDefault();
    product.bn_reset();
    const int rc_prod = product.bn_infer(
        handle, kBNPerActivation, &alpha1, &beta0, xd, nullptr, yd,
        reinterpret_cast<void*>(dy_p.ptr), sd,
        reinterpret_cast<const void*>(dscale.ptr),
        reinterpret_cast<const void*>(dbias.ptr),
        reinterpret_cast<const void*>(dmean.ptr),
        reinterpret_cast<const void*>(dvar.ptr), epsilon);
    SyncDefault();
    EXPECT_EQ(rc_prod, rc_off);
    EXPECT_EQ(rc_off, 2000);  // 探针实测
    std::vector<float> yp(total);
    DownloadDevice(dy_p, yp.data(), &err);
    // y 不写（哨兵 7.0 保持 —— §9.2.1 第 5 条）。
    bool unchanged = true;
    for (size_t i = 0; i < total; ++i) {
      unchanged = unchanged && (yp[i] == 7.0f);
    }
    EXPECT_TRUE(unchanged);
    EXPECT_EQ(product.bn_reject(kBNRejectNullPointer), 1ULL);
    EXPECT_EQ(product.bn_local(), 0ULL);
    EXPECT_EQ(product.bn_forward(), 1ULL);
  }

  // r5：stats 形状不符（[1,C,2,2]）→ 转发（shape 拒绝）；官方实测回 2000、y 不写。
  {
    DeviceBuf dy_o;
    DeviceBuf dy_p;
    std::string err;
    const std::vector<float> zeros(total, 7.0f);
    ASSERT_TRUE(UploadDevice(zeros.data(), total * sizeof(float), &dy_o, &err));
    ASSERT_TRUE(UploadDevice(zeros.data(), total * sizeof(float), &dy_p, &err));
    const int rc_off = official.bn_infer(
        handle, kBNPerActivation, &alpha1, &beta0, xd,
        reinterpret_cast<const void*>(dx.ptr), yd,
        reinterpret_cast<void*>(dy_o.ptr), sd_bad,
        reinterpret_cast<const void*>(dscale.ptr),
        reinterpret_cast<const void*>(dbias.ptr),
        reinterpret_cast<const void*>(dmean.ptr),
        reinterpret_cast<const void*>(dvar.ptr), epsilon);
    SyncDefault();
    product.bn_reset();
    const int rc_prod = product.bn_infer(
        handle, kBNPerActivation, &alpha1, &beta0, xd,
        reinterpret_cast<const void*>(dx.ptr), yd,
        reinterpret_cast<void*>(dy_p.ptr), sd_bad,
        reinterpret_cast<const void*>(dscale.ptr),
        reinterpret_cast<const void*>(dbias.ptr),
        reinterpret_cast<const void*>(dmean.ptr),
        reinterpret_cast<const void*>(dvar.ptr), epsilon);
    SyncDefault();
    EXPECT_EQ(rc_prod, rc_off);
    EXPECT_EQ(rc_off, 2000);  // 探针实测
    EXPECT_EQ(product.bn_reject(kBNRejectShape), 1ULL);
    EXPECT_EQ(product.bn_local(), 0ULL);
    EXPECT_EQ(product.bn_forward(), 1ULL);
  }

  // r6：epsilon < 0 → 转发（epsilon 拒绝）；官方实测回 2000。
  {
    auto [rc_off, rc_prod, yo, yp] =
        call_both(kBNSpatial, &alpha1, &beta0, xd, yd, sd, -1.0);
    EXPECT_EQ(rc_prod, rc_off);
    EXPECT_EQ(rc_off, 2000);  // 探针实测
    EXPECT_EQ(product.bn_reject(kBNRejectEpsilon), 1ULL);
    EXPECT_EQ(product.bn_local(), 0ULL);
    EXPECT_EQ(product.bn_forward(), 1ULL);
  }

  // 自清理。
  SyncDefault();
  official.destroy_tensor(xd);
  official.destroy_tensor(yd);
  official.destroy_tensor(sd);
  official.destroy_tensor(sd_bad);
  official.destroy_handle(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// 7. pooling 路由矩阵
// ════════════════════════════════════════════════════════════════════════════

TEST(CudnnObservedOpsBehavior, PoolingForwardRoutingMatrix) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) {
    SKIP_TEST(kNotReadySkipReason);
  }
  if (!EnsureCurrentContext()) {
    SKIP_TEST("建不出 CUDA 上下文（当前环境没有可用 GPU？）");
  }

  const std::vector<int> x_dims = {1, 2, 6, 6};
  const std::vector<int> xs = ContiguousStrides(x_dims);
  const std::vector<int> y_dims = {1, 2, 3, 3};  // window 3 / stride 2 / pad 0
  const std::vector<int> ys = ContiguousStrides(y_dims);
  const size_t total_x = 36;
  const size_t total_y = 18;

  OcTensorDesc xd = nullptr;
  OcTensorDesc yd = nullptr;
  OcPoolingDesc pd = nullptr;
  OcHandle handle = nullptr;
  ASSERT_EQ(official.create_tensor(&xd), kOcSuccess);
  ASSERT_EQ(official.create_tensor(&yd), kOcSuccess);
  ASSERT_EQ(official.create_handle(&handle), kOcSuccess);
  ASSERT_EQ(product.create_pool(&pd), kOcSuccess);
  ASSERT_EQ(official.set_tensor_nd(xd, kDataFloat, 4, x_dims.data(), xs.data()),
            kOcSuccess);
  ASSERT_EQ(official.set_tensor_nd(yd, kDataFloat, 4, y_dims.data(), ys.data()),
            kOcSuccess);
  const int w[2] = {3, 3};
  const int p[2] = {0, 0};
  const int s[2] = {2, 2};
  ASSERT_EQ(product.set_pool_nd(pd, kPoolMax, kNanNotPropagate, 2, w, p, s),
            kOcSuccess);

  std::vector<float> x_host = DeterministicValues(total_x, 5, -1.0f, 1.0f);
  DeviceBuf dx;
  std::string error;
  ASSERT_TRUE(UploadDevice(x_host.data(), total_x * sizeof(float), &dx, &error));

  const float alpha1 = 1.0f;
  const float beta0 = 0.0f;
  const float alpha2 = 2.0f;

  // p1：HALF dtype → 转发（data_type 拒绝）。官方**支持** HALF pooling
  // （探针实测 rc=0）→ 转发后官方照算 → 产物输出与官方逐位一致。
  {
    OcTensorDesc xh = nullptr;
    OcTensorDesc yh = nullptr;
    OcPoolingDesc ph = nullptr;
    ASSERT_EQ(official.create_tensor(&xh), kOcSuccess);
    ASSERT_EQ(official.create_tensor(&yh), kOcSuccess);
    ASSERT_EQ(product.create_pool(&ph), kOcSuccess);
    const std::vector<int> hy_dims = {1, 2, 3, 3};
    const std::vector<int> hy_str = ContiguousStrides(hy_dims);
    ASSERT_EQ(official.set_tensor_nd(xh, kDataHalf, 4, x_dims.data(), xs.data()),
              kOcSuccess);
    ASSERT_EQ(official.set_tensor_nd(yh, kDataHalf, 4, hy_dims.data(),
                                     hy_str.data()),
              kOcSuccess);
    ASSERT_EQ(product.set_pool_nd(ph, kPoolMax, kNanNotPropagate, 2, w, p, s),
              kOcSuccess);
    DeviceBuf dxh;
    DeviceBuf dyh_o;
    DeviceBuf dyh_p;
    std::string err;
    const std::vector<int16_t> zeros_xh(total_x, 0);
    const std::vector<int16_t> zeros_yh(total_y, 0);
    ASSERT_TRUE(UploadDevice(zeros_xh.data(), total_x * sizeof(int16_t), &dxh, &err));
    ASSERT_TRUE(UploadDevice(zeros_yh.data(), total_y * sizeof(int16_t), &dyh_o, &err));
    ASSERT_TRUE(UploadDevice(zeros_yh.data(), total_y * sizeof(int16_t), &dyh_p, &err));
    const int rc_off = official.pool_fwd(
        handle, ph, &alpha1, xh, reinterpret_cast<const void*>(dxh.ptr), &beta0,
        yh, reinterpret_cast<void*>(dyh_o.ptr));
    SyncDefault();
    product.pool_reset();
    const int rc_prod = product.pool_fwd(
        handle, ph, &alpha1, xh, reinterpret_cast<const void*>(dxh.ptr), &beta0,
        yh, reinterpret_cast<void*>(dyh_p.ptr));
    SyncDefault();
    EXPECT_EQ(rc_prod, rc_off);
    EXPECT_EQ(rc_off, kOcSuccess);  // 探针实测：官方支持 HALF pooling
    std::vector<int16_t> yo(total_y);
    std::vector<int16_t> yp(total_y);
    DownloadDevice(dyh_o, yo.data(), &err);
    DownloadDevice(dyh_p, yp.data(), &err);
    // 转发忠实性：产物转发后 = 官方同输入 → 逐位一致。
    EXPECT_TRUE(yo == yp);
    EXPECT_EQ(product.pool_reject(kPoolRejectDataType), 1ULL);
    EXPECT_EQ(product.pool_local(), 0ULL);
    EXPECT_EQ(product.pool_forward(), 1ULL);
    official.destroy_tensor(xh);
    official.destroy_tensor(yh);
    product.destroy_pool(ph);
  }

  // p2：6 维空间 pooling → 转发（shape 拒绝：nd > 5）；官方实测回 3000
  // （NOT_SUPPORTED）、不崩溃、y 不写。
  {
    const std::vector<int> x6 = {1, 2, 4, 4, 4, 4, 4, 4};
    const std::vector<int> xs6 = ContiguousStrides(x6);
    const std::vector<int> y6 = {1, 2, 2, 2, 2, 2, 2, 2};
    const std::vector<int> ys6 = ContiguousStrides(y6);
    const int w6[6] = {2, 2, 2, 2, 2, 2};
    const int p6[6] = {0, 0, 0, 0, 0, 0};
    const int s6[6] = {2, 2, 2, 2, 2, 2};
    OcTensorDesc x6d = nullptr;
    OcTensorDesc y6d = nullptr;
    OcPoolingDesc p6d = nullptr;
    ASSERT_EQ(official.create_tensor(&x6d), kOcSuccess);
    ASSERT_EQ(official.create_tensor(&y6d), kOcSuccess);
    ASSERT_EQ(product.create_pool(&p6d), kOcSuccess);
    ASSERT_EQ(official.set_tensor_nd(x6d, kDataFloat, 8, x6.data(), xs6.data()),
              kOcSuccess);
    ASSERT_EQ(official.set_tensor_nd(y6d, kDataFloat, 8, y6.data(), ys6.data()),
              kOcSuccess);
    ASSERT_EQ(product.set_pool_nd(p6d, kPoolMax, kNanNotPropagate, 6, w6, p6, s6),
              kOcSuccess);
    size_t x6_total = 1;
    for (int d : x6) x6_total *= static_cast<size_t>(d);
    size_t y6_total = 1;
    for (int d : y6) y6_total *= static_cast<size_t>(d);
    DeviceBuf dx6;
    DeviceBuf dy6_o;
    DeviceBuf dy6_p;
    std::string err;
    ASSERT_TRUE(UploadDevice(DeterministicValues(x6_total, 9, -1.0f, 1.0f).data(),
                             x6_total * sizeof(float), &dx6, &err));
    const std::vector<float> zeros6(y6_total, 7.0f);
    ASSERT_TRUE(UploadDevice(zeros6.data(), y6_total * sizeof(float), &dy6_o, &err));
    ASSERT_TRUE(UploadDevice(zeros6.data(), y6_total * sizeof(float), &dy6_p, &err));
    const int rc_off = official.pool_fwd(
        handle, p6d, &alpha1, x6d, reinterpret_cast<const void*>(dx6.ptr), &beta0,
        y6d, reinterpret_cast<void*>(dy6_o.ptr));
    SyncDefault();
    product.pool_reset();
    const int rc_prod = product.pool_fwd(
        handle, p6d, &alpha1, x6d, reinterpret_cast<const void*>(dx6.ptr), &beta0,
        y6d, reinterpret_cast<void*>(dy6_p.ptr));
    SyncDefault();
    EXPECT_EQ(rc_prod, rc_off);
    EXPECT_EQ(rc_off, 3000);  // 探针实测：NOT_SUPPORTED（不崩溃）
    // y 不写（哨兵保持）。
    std::vector<float> yp(y6_total);
    DownloadDevice(dy6_p, yp.data(), &err);
    bool unchanged = true;
    for (float v : yp) {
      unchanged = unchanged && (v == 7.0f);
    }
    EXPECT_TRUE(unchanged);
    EXPECT_EQ(product.pool_reject(kPoolRejectShape), 1ULL);
    EXPECT_EQ(product.pool_local(), 0ULL);
    EXPECT_EQ(product.pool_forward(), 1ULL);
    official.destroy_tensor(x6d);
    official.destroy_tensor(y6d);
    product.destroy_pool(p6d);
  }

  // p3：alpha=2 → 转发（alpha_beta 拒绝）；官方照算 blend → 逐位一致。
  {
    DeviceBuf dy_o;
    DeviceBuf dy_p;
    std::string err;
    const std::vector<float> zeros_y(total_y, 0.0f);
    ASSERT_TRUE(UploadDevice(zeros_y.data(), total_y * sizeof(float), &dy_o, &err));
    ASSERT_TRUE(UploadDevice(zeros_y.data(), total_y * sizeof(float), &dy_p, &err));
    const int rc_off = official.pool_fwd(
        handle, pd, &alpha2, xd, reinterpret_cast<const void*>(dx.ptr), &beta0,
        yd, reinterpret_cast<void*>(dy_o.ptr));
    SyncDefault();
    product.pool_reset();
    const int rc_prod = product.pool_fwd(
        handle, pd, &alpha2, xd, reinterpret_cast<const void*>(dx.ptr), &beta0,
        yd, reinterpret_cast<void*>(dy_p.ptr));
    SyncDefault();
    EXPECT_EQ(rc_prod, rc_off);
    EXPECT_EQ(rc_off, kOcSuccess);
    std::vector<float> yo(total_y);
    std::vector<float> yp(total_y);
    DownloadDevice(dy_o, yo.data(), &err);
    DownloadDevice(dy_p, yp.data(), &err);
    EXPECT_TRUE(yo == yp);
    EXPECT_EQ(product.pool_reject(kPoolRejectAlphaBeta), 1ULL);
    EXPECT_EQ(product.pool_local(), 0ULL);
    EXPECT_EQ(product.pool_forward(), 1ULL);
  }

  // p4：NULL x → 转发（null_pointer 拒绝）；官方实测回 2000。
  {
    const int rc_off = official.pool_fwd(handle, pd, &alpha1, xd, nullptr, &beta0,
                                         yd, nullptr);
    SyncDefault();
    product.pool_reset();
    const int rc_prod = product.pool_fwd(handle, pd, &alpha1, xd, nullptr, &beta0,
                                         yd, nullptr);
    SyncDefault();
    EXPECT_EQ(rc_prod, rc_off);
    EXPECT_EQ(rc_off, 2000);  // 探针实测
    EXPECT_EQ(product.pool_reject(kPoolRejectNullPointer), 1ULL);
    EXPECT_EQ(product.pool_local(), 0ULL);
    EXPECT_EQ(product.pool_forward(), 1ULL);
  }

  // p5：NULL handle → 转发（null_handle 拒绝）；官方实测回 2000。
  {
    const int rc_off = official.pool_fwd(nullptr, pd, &alpha1, xd,
                                         reinterpret_cast<const void*>(dx.ptr),
                                         &beta0, yd, nullptr);
    SyncDefault();
    product.pool_reset();
    const int rc_prod = product.pool_fwd(nullptr, pd, &alpha1, xd,
                                         reinterpret_cast<const void*>(dx.ptr),
                                         &beta0, yd, nullptr);
    SyncDefault();
    EXPECT_EQ(rc_prod, rc_off);
    EXPECT_EQ(rc_off, 2000);  // 探针实测
    EXPECT_EQ(product.pool_reject(kPoolRejectNullHandle), 1ULL);
    EXPECT_EQ(product.pool_local(), 0ULL);
    EXPECT_EQ(product.pool_forward(), 1ULL);
  }

  // 自清理。
  SyncDefault();
  official.destroy_tensor(xd);
  official.destroy_tensor(yd);
  product.destroy_pool(pd);
  official.destroy_handle(handle);
}

}  // namespace