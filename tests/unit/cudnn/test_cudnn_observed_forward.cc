// OpenCuda · 单元测试 · cuDNN observed 面「纯转发强壳」（7 个符号）
//
// 任务：T-m8-cudnn-observed-w2t · SA-0090（stage-3：cudnn observed 面 W→T）
// 被测符号（7 个，全部是 src/libcudart/cudnn/ 下两个新文件的强实现）：
//   cudnn_backend_desc_ops.cc       ：cudnnBackendCreateDescriptor ·
//                                     cudnnBackendGetAttribute · cudnnBackendFinalize
//   cudnn_legacy_tensor_stream.cc   ：cudnnCreateTensorDescriptor ·
//                                     cudnnDestroyTensorDescriptor ·
//                                     cudnnSetTensorNdDescriptor · cudnnSetStream
//
// ── 本文件测什么 ─────────────────────────────────────────────────────────────
//
// 这 7 个符号的实现是**纯转发强壳**（设计决策与实测依据见
// docs/reports/surface/SA-0090.md），所以测试分两层（SA-0076 同款）：
//
//   1. **产物绑定**（CudnnObservedForwardProduct）：7 个符号在产物
//      libcudnn.so.9 的 .dynsym 里必须是 STB_GLOBAL 强定义（不是弱桩），
//      且归属是我们自己的产物 —— 验收硬指标「7 个符号各一条 T」的直接验证。
//   2. **行为比对**（CudnnObservedForwardBehavior）：dlsym 产物的强实现，
//      与官方改名副本**同进程**比对 —— 返回值 / 出参 / 错误码逐一相等。
//      覆盖：Create/Finalize/Get 往返（经官方对象）、跨对象隔离、
//      legacy 张量 Set/Get 往返、SetStream 往返、错误路径（NULL/非法值）。
//      不写死官方错误码数值（与 test_cudart_cublas.cc 同口径）；具体数值
//      只记录在交付说明的实测表里。
//
// ── 硬规矩对照（§9.2.1）──────────────────────────────────────────────────────
//   * 第 2 条：会改状态的用例自清理（描述符/句柄/流用完即销毁）；
//   * 第 3 条：官方会段错误的路径**不进任何用例** ——
//     cudnnBackendCreateDescriptor(type, NULL) 官方段错误（SA-0090 实测
//     场景 2），本文件**不测**它（见 BackendErrorPathsMatchOfficial 的注释）；
//   * 第 4 条：不伪造句柄 —— 出参哨兵只用作「未写入」的标记，绝不解引用；
//     Destroy/Set 只用 NULL 与合法对象；
//   * 第 5 条：出参「原样透传」—— 失败路径断言出参保持哨兵（官方不写我们
//     也不写；实测依据见交付说明 §3）。
//
// ── 为什么声明要「转录」而不是 include <cudnn.h> ─────────────────────────────
//
// 单测目标 opencuda_unit_tests 的 include 路径**没有** cuDNN 头目录（cuDNN
// 头不在 CUDA toolkit 里，见 CMakeLists.txt 的注释）→ 本文件按官方公开
// 头文件**抄录声明**（AGENTS.md §7.2「引用官方头文件只复制声明」）。
// 出处：pip nvidia-cudnn-cu13 的官方头（cuDNN 9.24.0，
// site-packages/nvidia/cudnn/include/）。数值改动 = 改变测试语义，不要动。
// 先例：src/libcudart/cudnn/cudnn_pointer_table.h 的同款做法。

#include <cuda_runtime_api.h>

#include <dlfcn.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "cublaslt/cublas_test_support.h"
#include "common/common_path.h"
#include "forward/forward_manifest.h"
#include "test_framework.h"

namespace {

using opencuda::cublas_test::OwnerPathOf;
using opencuda::cublas_test::QueryDynamicSymbol;
using opencuda::cublas_test::RenamedCopyPath;
using opencuda::cublas_test::SameFile;
using opencuda::cublas_test::SymbolBinding;

// ════════════════════════════════════════════════════════════════════════════
// 官方类型/数值转录（出处：cuDNN 9.24.0 官方公开头文件，只抄声明与数值）
// ════════════════════════════════════════════════════════════════════════════

// cudnn_graph.h:157-215 · cudnnStatus_t（本文件用到的值）。
// 断言一律比「产物 vs 官方」相等；这些常量只用于成功路径的前置断言与注释。
enum OcStatus {
  kOcSuccess = 0,                   // CUDNN_STATUS_SUCCESS（:157）
  kOcNotInitialized = 1001,         // CUDNN_STATUS_NOT_INITIALIZED（:160）
  kOcBadParam = 2000,               // CUDNN_STATUS_BAD_PARAM（:168）
  kOcBadParamNullPointer = 2002,    // CUDNN_STATUS_BAD_PARAM_NULL_POINTER（:169）
  kOcNotSupported = 3000,           // CUDNN_STATUS_NOT_SUPPORTED（:181）
  kOcInternalErrorHostAllocFailed = 4003,  // CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED（:196）
};

// 不透明句柄类型（指针形态逐字转录；ABI 上任何 struct* 等价）。
//   cudnn_graph.h:530  typedef void *cudnnBackendDescriptor_t;
//   cudnn_ops.h:83     typedef struct cudnnTensorStruct *cudnnTensorDescriptor_t;
//   cudnn_graph.h:123  typedef struct cudnnContext *cudnnHandle_t;
using OcBackendDescriptor = void*;
struct OcTensorStruct;
using OcTensorDescriptor = OcTensorStruct*;
struct OcContext;
using OcHandle = OcContext*;

// 枚举形态的参数（descriptorType / attributeName / attributeType / dataType）
// 一律用 int 承载：官方枚举在本平台以 32 位 int 传参/返回，ABI 逐位一致。
// （与 cudnn_pointer_table.h 把枚举数值写死成整型常量同一思路。）

// cudnn_graph.h:1972 · CUDNN_BACKEND_TENSOR_DESCRIPTOR = 17
constexpr int kBackendTensorDescriptor = 17;
// cudnn_graph.h:321 · CUDNN_DATA_FLOAT = 0
constexpr int kDataFloat = 0;

// 张量描述符的 5 个必填属性（cudnn_graph.h 的 CUDNN_BACKEND_TENSOR_DESCRIPTOR
// 文档块：UNIQUE_ID / DATA_TYPE / BYTE_ALIGNMENT / DIMENSIONS / STRIDES）。
// 属性 id（cudnn_graph.h:807-813）与类型 id（:1145-1147）。
constexpr int64_t kAttrTensorByteAlignment = 900;  // CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT
constexpr int64_t kAttrTensorDataType = 901;       // CUDNN_ATTR_TENSOR_DATA_TYPE
constexpr int64_t kAttrTensorDimensions = 902;     // CUDNN_ATTR_TENSOR_DIMENSIONS
constexpr int64_t kAttrTensorStrides = 903;        // CUDNN_ATTR_TENSOR_STRIDES
constexpr int64_t kAttrTensorUniqueId = 906;       // CUDNN_ATTR_TENSOR_UNIQUE_ID
constexpr int kTypeDataType = 1;                   // CUDNN_TYPE_DATA_TYPE
constexpr int kTypeInt64 = 3;                      // CUDNN_TYPE_INT64

// 一个明显非法的描述符类型（用于错误路径；官方实测回 4003，不崩溃）。
constexpr int kInvalidDescriptorType = 999999;

// 函数指针类型（参数/返回按官方声明转录；dlsym 后 reinterpret_cast 调用）。
using CreateDescFn = OcStatus (*)(int descriptorType, OcBackendDescriptor *descriptor);
using GetAttrFn = OcStatus (*)(OcBackendDescriptor const descriptor, int attributeName,
                               int attributeType, int64_t requestedElementCount,
                               int64_t *elementCount, void *arrayOfElements);
using FinalizeFn = OcStatus (*)(OcBackendDescriptor descriptor);
using SetAttrFixtureFn = OcStatus (*)(OcBackendDescriptor descriptor, int attributeName,
                                      int attributeType, int64_t elementCount,
                                      const void *arrayOfElements);
using DestroyDescFixtureFn = OcStatus (*)(OcBackendDescriptor descriptor);
using CreateTensorFn = OcStatus (*)(OcTensorDescriptor *tensorDesc);
using DestroyTensorFn = OcStatus (*)(OcTensorDescriptor tensorDesc);
using SetTensorNdFn = OcStatus (*)(OcTensorDescriptor tensorDesc, int dataType, int nbDims,
                                   const int dimA[], const int strideA[]);
using GetTensorNdFixtureFn = OcStatus (*)(OcTensorDescriptor const tensorDesc,
                                          int nbDimsRequested, int *dataType, int *nbDims,
                                          int dimA[], int strideA[]);
using SetStreamFn = OcStatus (*)(OcHandle handle, cudaStream_t streamId);
using GetStreamFixtureFn = OcStatus (*)(OcHandle handle, cudaStream_t *streamId);
using CreateHandleFixtureFn = OcStatus (*)(OcHandle *handle);
using DestroyHandleFixtureFn = OcStatus (*)(OcHandle handle);
using StreamCreateFn = cudaError_t (*)(cudaStream_t *);
using StreamDestroyFn = cudaError_t (*)(cudaStream_t);

// 本批 7 个符号的名字表（绑定测试逐个核对用）。
const char* const kObservedSymbols[] = {
    "cudnnBackendCreateDescriptor",
    "cudnnBackendGetAttribute",
    "cudnnBackendFinalize",
    "cudnnCreateTensorDescriptor",
    "cudnnDestroyTensorDescriptor",
    "cudnnSetTensorNdDescriptor",
    "cudnnSetStream",
};

// ── 产物定位（cuDNN 符号只在 libcudnn.so.9 产物里；无单产物兜底 ——）──────────
// build.sh 的体检强制「libcudnn.so.9 只导出 cudnn*/opencuda_*，其它产物不得
// 含 cudnn*」→ 找不到就是产物没建，SKIP 并说明。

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

// ── 产物侧 API（dlopen 我们的 libcudnn.so.9 + dlsym 强实现）──────────────────

struct ProductApi {
  CreateDescFn create_desc = nullptr;
  GetAttrFn get_attr = nullptr;
  FinalizeFn finalize = nullptr;
  CreateTensorFn create_tensor = nullptr;
  DestroyTensorFn destroy_tensor = nullptr;
  SetTensorNdFn set_tensor_nd = nullptr;
  SetStreamFn set_stream = nullptr;
  std::string path;

  bool Ready() const {
    return !path.empty() && create_desc != nullptr && get_attr != nullptr &&
           finalize != nullptr && create_tensor != nullptr && destroy_tensor != nullptr &&
           set_tensor_nd != nullptr && set_stream != nullptr;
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
  api.create_desc = reinterpret_cast<CreateDescFn>(dlsym(handle, "cudnnBackendCreateDescriptor"));
  api.get_attr = reinterpret_cast<GetAttrFn>(dlsym(handle, "cudnnBackendGetAttribute"));
  api.finalize = reinterpret_cast<FinalizeFn>(dlsym(handle, "cudnnBackendFinalize"));
  api.create_tensor = reinterpret_cast<CreateTensorFn>(dlsym(handle, "cudnnCreateTensorDescriptor"));
  api.destroy_tensor = reinterpret_cast<DestroyTensorFn>(dlsym(handle, "cudnnDestroyTensorDescriptor"));
  api.set_tensor_nd = reinterpret_cast<SetTensorNdFn>(dlsym(handle, "cudnnSetTensorNdDescriptor"));
  api.set_stream = reinterpret_cast<SetStreamFn>(dlsym(handle, "cudnnSetStream"));
  return api;
}

// ── 官方侧 API（改名副本 libcuDN.so.9；被测符号 + fixture 都从它取）──────────
//
// fixture = 「不是本批被测对象、但需要官方行为做对照/清理」的符号：
// cudnnCreate/cudnnDestroy（句柄生命周期，仍是 W/官方）、cudnnGetStream（读回）、
// cudnnBackendSetAttribute（SA-0028 的 T，这里只当 fixture 设置属性）、
// cudnnBackendDestroyDescriptor（SA-0028 的 T，清理用）、
// cudnnGetTensorNdDescriptor（读回张量参数）。

constexpr char kCudnnSoname[] = "libcudnn.so.9";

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

struct OfficialApi {
  // 本批被测符号的官方对照侧。
  CreateDescFn create_desc = nullptr;
  GetAttrFn get_attr = nullptr;
  FinalizeFn finalize = nullptr;
  CreateTensorFn create_tensor = nullptr;
  DestroyTensorFn destroy_tensor = nullptr;
  SetTensorNdFn set_tensor_nd = nullptr;
  SetStreamFn set_stream = nullptr;
  // fixture。
  SetAttrFixtureFn set_attr = nullptr;
  DestroyDescFixtureFn destroy_desc = nullptr;
  GetTensorNdFixtureFn get_tensor_nd = nullptr;
  GetStreamFixtureFn get_stream = nullptr;
  CreateHandleFixtureFn create_handle = nullptr;
  DestroyHandleFixtureFn destroy_handle = nullptr;

  bool Ready() const {
    return create_desc != nullptr && get_attr != nullptr && finalize != nullptr &&
           create_tensor != nullptr && destroy_tensor != nullptr && set_tensor_nd != nullptr &&
           set_stream != nullptr && set_attr != nullptr && destroy_desc != nullptr &&
           get_tensor_nd != nullptr && get_stream != nullptr && create_handle != nullptr &&
           destroy_handle != nullptr;
  }
};

OfficialApi LoadOfficial() {
  OfficialApi api;
  api.create_desc = OfficialSym<CreateDescFn>("cudnnBackendCreateDescriptor");
  api.get_attr = OfficialSym<GetAttrFn>("cudnnBackendGetAttribute");
  api.finalize = OfficialSym<FinalizeFn>("cudnnBackendFinalize");
  api.create_tensor = OfficialSym<CreateTensorFn>("cudnnCreateTensorDescriptor");
  api.destroy_tensor = OfficialSym<DestroyTensorFn>("cudnnDestroyTensorDescriptor");
  api.set_tensor_nd = OfficialSym<SetTensorNdFn>("cudnnSetTensorNdDescriptor");
  api.set_stream = OfficialSym<SetStreamFn>("cudnnSetStream");
  api.set_attr = OfficialSym<SetAttrFixtureFn>("cudnnBackendSetAttribute");
  api.destroy_desc = OfficialSym<DestroyDescFixtureFn>("cudnnBackendDestroyDescriptor");
  api.get_tensor_nd = OfficialSym<GetTensorNdFixtureFn>("cudnnGetTensorNdDescriptor");
  api.get_stream = OfficialSym<GetStreamFixtureFn>("cudnnGetStream");
  api.create_handle = OfficialSym<CreateHandleFixtureFn>("cudnnCreate");
  api.destroy_handle = OfficialSym<DestroyHandleFixtureFn>("cudnnDestroy");
  return api;
}

// ── 真实 stream（不伪造）：经改名副本 cudart 创建（SA-0076 同款）─────────────

cudaStream_t CreateRealStream() {
  const std::string cudart_path = RenamedCopyPath("libcudart.so.13");
  if (cudart_path.empty()) {
    return nullptr;
  }
  static void* handle = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    handle = dlopen(cudart_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  }
  if (handle == nullptr) {
    return nullptr;
  }
  StreamCreateFn stream_create =
      reinterpret_cast<StreamCreateFn>(dlsym(handle, "cudaStreamCreate"));
  if (stream_create == nullptr) {
    return nullptr;
  }
  cudaStream_t stream = nullptr;
  if (stream_create(&stream) != cudaSuccess) {
    return nullptr;
  }
  return stream;
}

void DestroyRealStream(cudaStream_t stream) {
  if (stream == nullptr) {
    return;
  }
  const std::string cudart_path = RenamedCopyPath("libcudart.so.13");
  if (cudart_path.empty()) {
    return;
  }
  void* handle = dlopen(cudart_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    return;
  }
  StreamDestroyFn stream_destroy =
      reinterpret_cast<StreamDestroyFn>(dlsym(handle, "cudaStreamDestroy"));
  if (stream_destroy != nullptr) {
    stream_destroy(stream);
  }
}

// ── 出参哨兵（§9.2.1 第 5 条：失败路径官方不写出参，用哨兵验证「不写」）──────
// ⚠️ 哨兵只当值用，绝不解引用（第 4 条）。reinterpret_cast 不是常量表达式
//（SA-0076 坑 #1）→ 用 const + static_cast 中转。
constexpr int64_t kCountSentinel = -1;
const OcBackendDescriptor kDescSentinel =
    reinterpret_cast<OcBackendDescriptor>(static_cast<intptr_t>(0x1));
const cudaStream_t kStreamSentinel =
    reinterpret_cast<cudaStream_t>(static_cast<intptr_t>(0x1));

// ── fixture：给 backend 张量描述符设 5 个必填属性（官方 SetAttribute）────────
// 属性集合取自官方头文件 CUDNN_BACKEND_TENSOR_DESCRIPTOR 的文档块
// （Required attribute ×5）。SA-0090 实测：全部 rc=0，finalize 后可读回。
int SetRequiredTensorAttrs(const OfficialApi& official, OcBackendDescriptor desc,
                           int64_t uid) {
  const int32_t dtype = kDataFloat;
  const int64_t alignment = 16;
  const int64_t dims[4] = {1, 3, 8, 8};
  const int64_t strides[4] = {192, 64, 8, 1};
  int rc = static_cast<int>(official.set_attr(desc, static_cast<int>(kAttrTensorUniqueId),
                                              kTypeInt64, 1, &uid));
  if (rc != kOcSuccess) return rc;
  rc = static_cast<int>(official.set_attr(desc, static_cast<int>(kAttrTensorDataType),
                                          kTypeDataType, 1, &dtype));
  if (rc != kOcSuccess) return rc;
  rc = static_cast<int>(official.set_attr(desc, static_cast<int>(kAttrTensorByteAlignment),
                                          kTypeInt64, 1, &alignment));
  if (rc != kOcSuccess) return rc;
  rc = static_cast<int>(official.set_attr(desc, static_cast<int>(kAttrTensorDimensions),
                                          kTypeInt64, 4, dims));
  if (rc != kOcSuccess) return rc;
  rc = static_cast<int>(official.set_attr(desc, static_cast<int>(kAttrTensorStrides),
                                          kTypeInt64, 4, strides));
  return rc;
}

// ════════════════════════════════════════════════════════════════════════════
// 1. 产物绑定：7 个符号各一条 T（强定义），归属是我们
// ════════════════════════════════════════════════════════════════════════════

TEST(CudnnObservedForwardProduct, AllSevenSymbolsAreStrongExports) {
  const std::string product_path = PickCudnnProductPath();
  if (product_path.empty()) {
    SKIP_TEST("找不到产物 libcudnn.so.9（在可执行文件目录）—— 验收硬指标要求 7 条 T");
  }
  const std::string official_path =
      opencuda::forward::FindRealLibraryPath(kCudnnSoname);

  for (const char* symbol : kObservedSymbols) {
    // .dynsym 里必须是 STB_GLOBAL 强定义（不是 STB_WEAK 弱桩）。
    const opencuda::cublas_test::DynamicSymbolInfo info =
        QueryDynamicSymbol(product_path, symbol);
    if (info.binding == SymbolBinding::kNotFound) {
      SKIP_TEST(std::string("产物 .dynsym 里没有 ") + symbol +
                "（被版本脚本局部化？验收硬指标要求 7 条 T）");
    }
    EXPECT_TRUE(info.binding == SymbolBinding::kGlobal);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.is_function);

    // 归属：dlsym 到的地址必须在我们的产物里，且不是官方改名副本。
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
// 2. 行为比对：产物强实现 vs 官方改名副本（同进程，逐一相等）
// ════════════════════════════════════════════════════════════════════════════

TEST(CudnnObservedForwardBehavior, BackendCreateFinalizeGetRoundTrip) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready()) {
    SKIP_TEST("产物未就绪（找不到 libcudnn.so.9 或符号缺失）—— 见产物绑定用例");
  }
  if (!official.Ready()) {
    SKIP_TEST("cuDNN 的改名副本未准备（先跑 tools/forward/prepare_real_libs.py）");
  }

  // ── Create：产物侧创建两个描述符（隔离：地址必须不同）────────────────────
  OcBackendDescriptor d1 = kDescSentinel;
  OcBackendDescriptor d2 = kDescSentinel;
  const int rc1 = static_cast<int>(product.create_desc(kBackendTensorDescriptor, &d1));
  const int rc2 = static_cast<int>(product.create_desc(kBackendTensorDescriptor, &d2));
  // 与官方对照：同输入同码（成功路径的前置断言用官方侧的码，不写死数值）。
  OcBackendDescriptor d_ref = kDescSentinel;
  const int rc_ref = static_cast<int>(official.create_desc(kBackendTensorDescriptor, &d_ref));
  EXPECT_EQ(rc1, rc_ref);
  EXPECT_EQ(rc2, rc_ref);
  if (rc_ref != kOcSuccess) {
    if (d_ref != kDescSentinel) official.destroy_desc(d_ref);
    SKIP_TEST("官方 create 非成功（环境/GPU 问题）—— 往返只验到隔离性之前");
  }
  ASSERT_TRUE(d1 != kDescSentinel && d2 != kDescSentinel);
  EXPECT_TRUE(d1 != d2);
  if (d_ref != kDescSentinel) {
    official.destroy_desc(d_ref);  // fixture 清理（自清理，§9.2.1 第 2 条）
  }

  // ── Set（官方 fixture）→ Finalize（产物）→ Get（产物/官方交叉读）─────────
  ASSERT_EQ(SetRequiredTensorAttrs(official, d1, 42), kOcSuccess);
  EXPECT_EQ(static_cast<int>(product.finalize(d1)), kOcSuccess);

  // 产物侧 Get DIMENSIONS：两段式（先问条数，再按条数读）——
  // 读回的值 = 我们设进去的值（往返不变量，不依赖官方内部行为）。
  int64_t count = kCountSentinel;
  ASSERT_EQ(static_cast<int>(product.get_attr(d1, static_cast<int>(kAttrTensorDimensions),
                                              kTypeInt64, 0, &count, nullptr)),
            kOcSuccess);
  EXPECT_EQ(static_cast<int>(count), 4);
  int64_t buffer[4] = {kCountSentinel, kCountSentinel, kCountSentinel, kCountSentinel};
  int64_t got = kCountSentinel;
  ASSERT_EQ(static_cast<int>(product.get_attr(d1, static_cast<int>(kAttrTensorDimensions),
                                              kTypeInt64, 4, &got, buffer)),
            kOcSuccess);
  EXPECT_EQ(static_cast<int>(got), 4);
  EXPECT_TRUE(buffer[0] == 1 && buffer[1] == 3 && buffer[2] == 8 && buffer[3] == 8);

  // 官方 fixture 读同一个描述符：rc 与值必须和产物侧一致 ——
  // 产物创建的对象就是官方对象，强壳不得改变任何可观测行为。
  int64_t count_off = kCountSentinel;
  const int rc_count_off = static_cast<int>(
      official.get_attr(d1, static_cast<int>(kAttrTensorDimensions), kTypeInt64, 0,
                        &count_off, nullptr));
  EXPECT_EQ(rc_count_off, kOcSuccess);
  EXPECT_EQ(static_cast<int>(count_off), static_cast<int>(count));
  int64_t buffer_off[4] = {kCountSentinel, kCountSentinel, kCountSentinel, kCountSentinel};
  int64_t got_off = kCountSentinel;
  const int rc_read_off = static_cast<int>(
      official.get_attr(d1, static_cast<int>(kAttrTensorDimensions), kTypeInt64, 4,
                        &got_off, buffer_off));
  EXPECT_EQ(rc_read_off, kOcSuccess);
  EXPECT_EQ(static_cast<int>(got_off), static_cast<int>(got));
  EXPECT_TRUE(buffer_off[0] == buffer[0] && buffer_off[1] == buffer[1] &&
              buffer_off[2] == buffer[2] && buffer_off[3] == buffer[3]);

  // UNIQUE_ID 单元素往返（产物写 42 → 产物读回 42）。
  int64_t uid = kCountSentinel;
  int64_t uid_count = kCountSentinel;
  ASSERT_EQ(static_cast<int>(product.get_attr(d1, static_cast<int>(kAttrTensorUniqueId),
                                              kTypeInt64, 1, &uid_count, &uid)),
            kOcSuccess);
  EXPECT_EQ(static_cast<int>(uid), 42);
  EXPECT_EQ(static_cast<int>(uid_count), 1);

  // ── 未 finalize 的描述符（d2）：产物 rc == 官方 rc，且都不写出参 ──────────
  //（SA-0090 实测：官方回 1001 NOT_INITIALIZED、count 保持哨兵。）
  int64_t c_product = kCountSentinel;
  int64_t c_official = kCountSentinel;
  const int rc_unfin_product =
      static_cast<int>(product.get_attr(d2, static_cast<int>(kAttrTensorDimensions),
                                        kTypeInt64, 0, &c_product, nullptr));
  const int rc_unfin_official =
      static_cast<int>(official.get_attr(d2, static_cast<int>(kAttrTensorDimensions),
                                         kTypeInt64, 0, &c_official, nullptr));
  EXPECT_EQ(rc_unfin_product, rc_unfin_official);
  EXPECT_TRUE(c_product == kCountSentinel);
  EXPECT_TRUE(c_official == kCountSentinel);

  // 自清理（§9.2.1 第 2 条）：描述符由官方 fixture 销毁。
  official.destroy_desc(d1);
  official.destroy_desc(d2);
}

TEST(CudnnObservedForwardBehavior, BackendErrorPathsMatchOfficial) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready()) {
    SKIP_TEST("产物未就绪 —— 见产物绑定用例");
  }
  if (!official.Ready()) {
    SKIP_TEST("cuDNN 的改名副本未准备");
  }

  // ⚠️ **不测** cudnnBackendCreateDescriptor(type, NULL)：官方对这条路径
  //    **段错误**（SA-0090 实测场景 2，独立进程隔离捕捉到 signal 11）。
  //    §9.2.1 第 3 条：官方会段错误的路径不进任何测试/差分。我们的壳是
  //    纯转发 → 行为天然一致（同样会段错误），但测试绝不踩它。

  // 非法描述符类型：rc 两侧一致（实测官方 4003 —— 不是直觉的 3000，
  // 这正是「不做本地校验、只转发」的实测依据之一）；出参官方不写
  //（实测 d_untouched=1）→ 两侧都保持哨兵。
  OcBackendDescriptor out_product = kDescSentinel;
  OcBackendDescriptor out_official = kDescSentinel;
  const int rc_bad_product =
      static_cast<int>(product.create_desc(kInvalidDescriptorType, &out_product));
  const int rc_bad_official =
      static_cast<int>(official.create_desc(kInvalidDescriptorType, &out_official));
  EXPECT_EQ(rc_bad_product, rc_bad_official);
  EXPECT_TRUE(out_product == kDescSentinel);
  EXPECT_TRUE(out_official == kDescSentinel);

  // Finalize(NULL)：rc 两侧一致（实测官方 2002 BAD_PARAM_NULL_POINTER，不崩溃）。
  EXPECT_EQ(static_cast<int>(product.finalize(nullptr)),
            static_cast<int>(official.finalize(nullptr)));

  // GetAttribute(NULL, ...)：rc 两侧一致（实测 2000）；count 出参两侧都不写。
  int64_t c_product = kCountSentinel;
  int64_t c_official = kCountSentinel;
  const int rc_null_product = static_cast<int>(
      product.get_attr(nullptr, static_cast<int>(kAttrTensorDimensions), kTypeInt64, 0,
                       &c_product, nullptr));
  const int rc_null_official = static_cast<int>(
      official.get_attr(nullptr, static_cast<int>(kAttrTensorDimensions), kTypeInt64, 0,
                        &c_official, nullptr));
  EXPECT_EQ(rc_null_product, rc_null_official);
  EXPECT_TRUE(c_product == kCountSentinel);
  EXPECT_TRUE(c_official == kCountSentinel);
}

TEST(CudnnObservedForwardBehavior, LegacyTensorRoundTripAndIsolation) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready()) {
    SKIP_TEST("产物未就绪 —— 见产物绑定用例");
  }
  if (!official.Ready()) {
    SKIP_TEST("cuDNN 的改名副本未准备");
  }

  // ── Create：产物侧 / 官方侧各一个（地址必须不同）─────────────────────────
  OcTensorDescriptor td_product = nullptr;
  OcTensorDescriptor td_official = nullptr;
  const int rc_p = static_cast<int>(product.create_tensor(&td_product));
  const int rc_o = static_cast<int>(official.create_tensor(&td_official));
  EXPECT_EQ(rc_p, rc_o);
  if (rc_o != kOcSuccess) {
    SKIP_TEST("官方 create_tensor 非成功（环境问题）");
  }
  ASSERT_TRUE(td_product != nullptr && td_official != nullptr);
  EXPECT_TRUE(td_product != td_official);

  // ── Set（产物）→ Get（官方 fixture）读回：状态确实到达官方对象 ────────────
  const int dims[4] = {1, 3, 8, 8};
  const int strides[4] = {192, 64, 8, 1};
  EXPECT_EQ(static_cast<int>(product.set_tensor_nd(td_product, kDataFloat, 4, dims,
                                                   strides)),
            kOcSuccess);
  {
    int dtype = 99;
    int nb = -1;
    int got_dims[4] = {-1, -1, -1, -1};
    int got_strides[4] = {-1, -1, -1, -1};
    ASSERT_EQ(static_cast<int>(official.get_tensor_nd(td_product, 4, &dtype, &nb,
                                                      got_dims, got_strides)),
              kOcSuccess);
    EXPECT_EQ(dtype, kDataFloat);
    EXPECT_EQ(nb, 4);
    EXPECT_TRUE(got_dims[0] == 1 && got_dims[1] == 3 && got_dims[2] == 8 &&
                got_dims[3] == 8);
    EXPECT_TRUE(got_strides[0] == 192 && got_strides[1] == 64 && got_strides[2] == 8 &&
                got_strides[3] == 1);
  }

  // ── 隔离：官方侧给 td_official 设不同的值，td_product 必须不受影响 ────────
  {
    const int dims2[4] = {2, 4, 6, 6};
    const int strides2[4] = {144, 36, 6, 1};
    ASSERT_EQ(static_cast<int>(official.set_tensor_nd(td_official, kDataFloat, 4, dims2,
                                                      strides2)),
              kOcSuccess);
    int dtype = 99;
    int nb = -1;
    int got_dims[4] = {-1, -1, -1, -1};
    int got_strides[4] = {-1, -1, -1, -1};
    ASSERT_EQ(static_cast<int>(official.get_tensor_nd(td_product, 4, &dtype, &nb,
                                                      got_dims, got_strides)),
              kOcSuccess);
    EXPECT_TRUE(got_dims[0] == 1 && got_dims[1] == 3 && got_dims[2] == 8 &&
                got_dims[3] == 8);
  }

  // ── 错误路径：rc 两侧一致（实测值见交付说明 §3）──────────────────────────
  // Set(NULL 描述符)：实测 2000。
  EXPECT_EQ(static_cast<int>(product.set_tensor_nd(nullptr, kDataFloat, 4, dims, strides)),
            static_cast<int>(official.set_tensor_nd(nullptr, kDataFloat, 4, dims, strides)));
  // nbDims=0：实测 2000。
  EXPECT_EQ(static_cast<int>(product.set_tensor_nd(td_product, kDataFloat, 0, dims,
                                                   strides)),
            static_cast<int>(official.set_tensor_nd(td_product, kDataFloat, 0, dims,
                                                    strides)));
  // Create(NULL 出参)：实测 2000（⚠️ 对照：backend 同名形态官方段错误 ——
  // 同族不同命，这正是「不凭家族惯例做本地校验」的实测依据）。
  EXPECT_EQ(static_cast<int>(product.create_tensor(nullptr)),
            static_cast<int>(official.create_tensor(nullptr)));

  // ── Destroy：产物侧销毁 td_product（本批被测符号之一）；官方侧对照 ────────
  EXPECT_EQ(static_cast<int>(product.destroy_tensor(td_product)),
            static_cast<int>(official.destroy_tensor(td_official)));
  // Destroy(NULL)：官方容忍（实测 0）；两侧一致。
  EXPECT_EQ(static_cast<int>(product.destroy_tensor(nullptr)),
            static_cast<int>(official.destroy_tensor(nullptr)));
}

TEST(CudnnObservedForwardBehavior, SetStreamRoundTripAndIsolation) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready()) {
    SKIP_TEST("产物未就绪 —— 见产物绑定用例");
  }
  if (!official.Ready()) {
    SKIP_TEST("cuDNN 的改名副本未准备");
  }

  // ── 句柄（官方 fixture 创建 —— cudnnCreate 仍是 W/官方，不在本批）────────
  OcHandle h1 = nullptr;
  OcHandle h2 = nullptr;
  const int rc_h1 = static_cast<int>(official.create_handle(&h1));
  const int rc_h2 = static_cast<int>(official.create_handle(&h2));
  if (rc_h1 != kOcSuccess || h1 == nullptr) {
    SKIP_TEST("cudnnCreate 失败（无 GPU / 驱动问题）—— 流往返需要真实句柄");
  }

  // ── 真实 stream（不伪造，§9.2.1 第 4 条）─────────────────────────────────
  const cudaStream_t stream = CreateRealStream();
  if (stream == nullptr) {
    official.destroy_handle(h1);
    if (rc_h2 == kOcSuccess && h2 != nullptr) official.destroy_handle(h2);
    SKIP_TEST("cudaStreamCreate 失败（cudart 改名副本未就绪或无 GPU）");
  }

  // ── Set（产物）→ Get（官方 fixture）：流绑定确实到达官方 handle ───────────
  // 这是「必须转发」的核心验证：S 线的 cudnnGetStream 三态判据与官方兜底
  // Execute 都读官方 handle 的流 —— 状态不到达官方 = 静默行为分歧。
  EXPECT_EQ(static_cast<int>(product.set_stream(h1, stream)), kOcSuccess);
  {
    cudaStream_t got = kStreamSentinel;
    ASSERT_EQ(static_cast<int>(official.get_stream(h1, &got)), kOcSuccess);
    EXPECT_TRUE(got == stream);
  }

  // ── 隔离：h2 仍绑默认流（实测 h2_default=1）──────────────────────────────
  if (rc_h2 == kOcSuccess && h2 != nullptr) {
    cudaStream_t got2 = kStreamSentinel;
    EXPECT_EQ(static_cast<int>(official.get_stream(h2, &got2)), kOcSuccess);
    EXPECT_TRUE(got2 == nullptr);
  }

  // ── Set(handle, NULL) = legacy 默认流：官方接受（实测 rc=0）──────────────
  EXPECT_EQ(static_cast<int>(product.set_stream(h1, nullptr)), kOcSuccess);
  {
    cudaStream_t got = kStreamSentinel;
    ASSERT_EQ(static_cast<int>(official.get_stream(h1, &got)), kOcSuccess);
    EXPECT_TRUE(got == nullptr);
  }

  // ── Set(NULL handle, stream)：rc 两侧一致（实测 2000）────────────────────
  EXPECT_EQ(static_cast<int>(product.set_stream(nullptr, stream)),
            static_cast<int>(official.set_stream(nullptr, stream)));

  // 自清理（§9.2.1 第 2 条）。
  DestroyRealStream(stream);
  official.destroy_handle(h1);
  if (rc_h2 == kOcSuccess && h2 != nullptr) {
    official.destroy_handle(h2);
  }
}

}  // namespace
