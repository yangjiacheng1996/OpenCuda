// OpenCuda · 单元测试 · cuDNN 描述符派生 hybrid 三枚（SA-0107 的 3 个新 T 符号）
//
// 任务：T-class1-localizable-subset · SA-0107
// 被测符号（src/libcudart/cudnn/cudnn_desc_helpers.cc 的强实现）：
//   cudnnGetPooling2dForwardOutputDim / cudnnGetPoolingNdForwardOutputDim
//   cudnnDeriveBNTensorDescriptor
//
// ── 声明转录（test_cudnn_observed_ops.cc 同款；单测目标没有 cudnn include 路径）──
//
// 不透明类型与函数签名逐字转录自 cuDNN 9.24.0 公开头（cudnn_ops.h /
// cudnn_graph.h）—— 只抄声明与数值（净室，AGENTS.md §7.2）。
//
// ── 本文件测什么（验证矩阵 §三 #1）────────────────────────────────────────────
//
// hybrid 符号的两层验证：
//   1. **本地路径断言**：成功矩阵的每个配置，产物结果 == 测试内的**参考实现**
//      （独立重写的公开公式/模式语义）—— 证明「逻辑是我们的且正确」；
//   2. **对照官方**：同一官方描述符上，产物结果 == 官方改名副本结果
//      （rc + 出参 + 描述符读回逐值）—— 证明与官方行为一致。
//   错误矩阵：rc 相等 + 出参纪律相等（OutDim2d 写 0 / OutDimNd 不动 /
//   DeriveBN 不改动 —— 三种纪律逐函数复刻，官方实测见实现文件头）。
//
// ── 描述符来源（SA-0104「永不接管」）──────────────────────────────────────────
//
// 所有描述符经**官方改名副本**的 Create/Set 建立（对象归官方）；产物函数只
// 读它们 / 经官方 setter 写。测试收尾 Destroy（自清理，§9.2.1 第 2 条）。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// 本文件在 tests/ 下（不参与 gen_forwarders 扫描），仍只用 // 行注释。

#include <dlfcn.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "cublaslt/cublas_test_support.h"
#include "common/common_path.h"
#include "test_framework.h"

namespace {

using opencuda::cublas_test::QueryDynamicSymbol;
using opencuda::cublas_test::RenamedCopyPath;
using opencuda::cublas_test::SymbolBinding;

constexpr char kCudnnSoname[] = "libcudnn.so.9";

// ── 官方类型/数值转录（cuDNN 9.24.0 公开头）────────────────────────────────────

constexpr int kOcSuccess = 0;      // CUDNN_STATUS_SUCCESS
constexpr int kOcBadParam = 2000;  // CUDNN_STATUS_BAD_PARAM

// 池化模式（cudnn_ops.h 转录）。
constexpr int kPoolMax = 0;
constexpr int kPoolAvgInc = 1;
constexpr int kPoolAvgExc = 2;
constexpr int kPoolMaxDet = 3;
constexpr int kNanNotPropagate = 0;

// BN 模式（cudnn_ops.h 转录）。
constexpr int kBnPerActivation = 0;
constexpr int kBnSpatial = 1;
constexpr int kBnSpatialPersistent = 2;

// dtype（cudnn_graph.h 转录）。
constexpr int kDtFloat = 0;
constexpr int kDtDouble = 1;

struct OcTensorStruct;
struct OcPoolingStruct;
using OcTensorDesc = OcTensorStruct*;
using OcPoolingDesc = OcPoolingStruct*;

// 官方建描述符 / 读回（经改名副本）。
using CreateTensorFn = int (*)(OcTensorDesc*);
using DestroyTensorFn = int (*)(OcTensorDesc);
using SetTensorNdFn = int (*)(OcTensorDesc, int, int, const int*, const int*);
using GetTensorNdFn = int (*)(const OcTensorDesc, int, int*, int*, int*, int*);
using CreatePoolingFn = int (*)(OcPoolingDesc*);
using DestroyPoolingFn = int (*)(OcPoolingDesc);
using SetPooling2dFn = int (*)(OcPoolingDesc, int, int, int, int, int, int, int,
                               int);
using SetPoolingNdFn = int (*)(OcPoolingDesc, int, int, int, const int*,
                               const int*, const int*);

// 被测三枚（产物与官方同签名）。
using OutDim2dFn = int (*)(const OcPoolingDesc, const OcTensorDesc, int*, int*,
                           int*, int*);
using OutDimNdFn = int (*)(const OcPoolingDesc, const OcTensorDesc, int, int*);
using DeriveBnFn = int (*)(OcTensorDesc, const OcTensorDesc, int);

const char* const kSymbols[] = {
    "cudnnGetPooling2dForwardOutputDim",
    "cudnnGetPoolingNdForwardOutputDim",
    "cudnnDeriveBNTensorDescriptor",
};

// 出参哨兵（§9.2.1 第 5 条）。
constexpr int kIntSentinel = -7;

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

std::string PickProductPath() {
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

struct OfficialApi {
  CreateTensorFn create_tensor = nullptr;
  DestroyTensorFn destroy_tensor = nullptr;
  SetTensorNdFn set_tensor_nd = nullptr;
  GetTensorNdFn get_tensor_nd = nullptr;
  CreatePoolingFn create_pooling = nullptr;
  DestroyPoolingFn destroy_pooling = nullptr;
  SetPooling2dFn set_pooling2d = nullptr;
  SetPoolingNdFn set_pooling_nd = nullptr;
  OutDim2dFn outdim2d = nullptr;
  OutDimNdFn outdimnd = nullptr;
  DeriveBnFn derive_bn = nullptr;

  bool Ready() const {
    return create_tensor != nullptr && destroy_tensor != nullptr &&
           set_tensor_nd != nullptr && get_tensor_nd != nullptr &&
           create_pooling != nullptr && destroy_pooling != nullptr &&
           set_pooling2d != nullptr && set_pooling_nd != nullptr &&
           outdim2d != nullptr && outdimnd != nullptr && derive_bn != nullptr;
  }
};

OfficialApi LoadOfficial() {
  OfficialApi api;
  api.create_tensor = OfficialSym<CreateTensorFn>("cudnnCreateTensorDescriptor");
  api.destroy_tensor = OfficialSym<DestroyTensorFn>("cudnnDestroyTensorDescriptor");
  api.set_tensor_nd = OfficialSym<SetTensorNdFn>("cudnnSetTensorNdDescriptor");
  api.get_tensor_nd = OfficialSym<GetTensorNdFn>("cudnnGetTensorNdDescriptor");
  api.create_pooling = OfficialSym<CreatePoolingFn>("cudnnCreatePoolingDescriptor");
  api.destroy_pooling = OfficialSym<DestroyPoolingFn>("cudnnDestroyPoolingDescriptor");
  api.set_pooling2d = OfficialSym<SetPooling2dFn>("cudnnSetPooling2dDescriptor");
  api.set_pooling_nd = OfficialSym<SetPoolingNdFn>("cudnnSetPoolingNdDescriptor");
  api.outdim2d = OfficialSym<OutDim2dFn>("cudnnGetPooling2dForwardOutputDim");
  api.outdimnd = OfficialSym<OutDimNdFn>("cudnnGetPoolingNdForwardOutputDim");
  api.derive_bn = OfficialSym<DeriveBnFn>("cudnnDeriveBNTensorDescriptor");
  return api;
}

struct ProductApi {
  OutDim2dFn outdim2d = nullptr;
  OutDimNdFn outdimnd = nullptr;
  DeriveBnFn derive_bn = nullptr;
  std::string path;

  bool Ready() const {
    return !path.empty() && outdim2d != nullptr && outdimnd != nullptr &&
           derive_bn != nullptr;
  }
};

ProductApi LoadProduct() {
  ProductApi api;
  api.path = PickProductPath();
  if (api.path.empty()) {
    return api;
  }
  void* handle = dlopen(api.path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    return api;
  }
  api.outdim2d = reinterpret_cast<OutDim2dFn>(
      dlsym(handle, "cudnnGetPooling2dForwardOutputDim"));
  api.outdimnd = reinterpret_cast<OutDimNdFn>(
      dlsym(handle, "cudnnGetPoolingNdForwardOutputDim"));
  api.derive_bn = reinterpret_cast<DeriveBnFn>(
      dlsym(handle, "cudnnDeriveBNTensorDescriptor"));
  return api;
}

// ── RAII 描述符（自清理，§9.2.1 第 2 条）──────────────────────────────────────

struct TensorGuard {
  const OfficialApi* api;
  OcTensorDesc desc = nullptr;
  explicit TensorGuard(const OfficialApi* a) : api(a) {
    if (api != nullptr && api->create_tensor != nullptr) {
      api->create_tensor(&desc);
    }
  }
  ~TensorGuard() {
    if (api != nullptr && desc != nullptr && api->destroy_tensor != nullptr) {
      api->destroy_tensor(desc);
    }
  }
  TensorGuard(const TensorGuard&) = delete;
  TensorGuard& operator=(const TensorGuard&) = delete;
};

struct PoolGuard {
  const OfficialApi* api;
  OcPoolingDesc desc = nullptr;
  explicit PoolGuard(const OfficialApi* a) : api(a) {
    if (api != nullptr && api->create_pooling != nullptr) {
      api->create_pooling(&desc);
    }
  }
  ~PoolGuard() {
    if (api != nullptr && desc != nullptr && api->destroy_pooling != nullptr) {
      api->destroy_pooling(desc);
    }
  }
  PoolGuard(const PoolGuard&) = delete;
  PoolGuard& operator=(const PoolGuard&) = delete;
};

// ── 参考实现（测试内独立重写 —— 验证矩阵 #1 的「对照参考实现」）─────────────────

// 池化输出公式（公开文档；与实现同源但独立书写）。
int RefPoolDim(int in_dim, int window, int padding, int stride) {
  return (in_dim + 2 * padding - window) / stride + 1;
}

// 连续 strides。
void RefContiguousStrides(const std::vector<int>& dims, std::vector<int>* out) {
  out->assign(dims.size(), 1);
  for (int d = static_cast<int>(dims.size()) - 2; d >= 0; --d) {
    (*out)[d] = (*out)[d + 1] * dims[d + 1];
  }
}

// 描述符读回快照。
struct DescSnapshot {
  int dtype = -1;
  int nb = -1;
  std::vector<int> dims;
  std::vector<int> strides;
};

DescSnapshot ReadBack(const OfficialApi& api, OcTensorDesc desc) {
  DescSnapshot s;
  int dtype = -1;
  int nb = -1;
  int dims[8] = {0};
  int strides[8] = {0};
  const int rc = api.get_tensor_nd(desc, 8, &dtype, &nb, dims, strides);
  if (rc != kOcSuccess) {
    return s;
  }
  s.dtype = dtype;
  s.nb = nb;
  const int take = (nb > 0 && nb <= 8) ? nb : 0;
  for (int i = 0; i < take; ++i) {
    s.dims.push_back(dims[i]);
    s.strides.push_back(strides[i]);
  }
  return s;
}

bool SnapshotsEqual(const DescSnapshot& a, const DescSnapshot& b) {
  return a.dtype == b.dtype && a.nb == b.nb && a.dims == b.dims &&
         a.strides == b.strides;
}

// ── 1. 产物绑定 ──────────────────────────────────────────────────────────────

TEST(CudnnDescHelpersProduct, StrongDefinitionsInProduct) {
  const std::string product = PickProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到产物 libcudnn.so.9（在可执行文件目录）");
  }
  for (const char* symbol : kSymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        QueryDynamicSymbol(product, symbol);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == SymbolBinding::kGlobal);
  }
}

// ── 2. OutDim2d 成功矩阵（产物 vs 官方 vs 参考）────────────────────────────────

TEST(CudnnDescHelpersOutDim2d, SuccessMatrixMatchesOfficialAndReference) {
  const ProductApi prod = LoadProduct();
  const OfficialApi off = LoadOfficial();
  if (!prod.Ready() || !off.Ready()) {
    SKIP_TEST("产物或官方改名副本未就绪");
  }
  // 配置表：{mode, windowH, windowW, padH, padW, strideH, strideW,
  //          N, C, H, W}
  struct Case {
    int mode;
    int wh, ww, ph, pw, sh, sw;
    int n, c, h, w;
  };
  const Case cases[] = {
      {kPoolMax, 2, 2, 0, 0, 2, 2, 16, 3, 224, 224},
      {kPoolAvgInc, 2, 2, 1, 1, 2, 2, 16, 3, 224, 224},
      {kPoolMaxDet, 3, 3, 0, 0, 2, 2, 16, 3, 224, 224},
      {kPoolMax, 1, 1, 0, 0, 1, 1, 16, 3, 224, 224},
      {kPoolAvgExc, 5, 5, 2, 2, 3, 3, 8, 3, 64, 64},
      {kPoolMax, 7, 7, 3, 3, 4, 4, 4, 2, 32, 48},
  };
  for (const Case& cs : cases) {
    PoolGuard pool(&off);
    TensorGuard x(&off);
    if (pool.desc == nullptr || x.desc == nullptr) {
      SKIP_TEST("描述符创建失败");
    }
    // Set2d 参数序：window H/W, padding H/W, stride H/W（公开头转录）。
    EXPECT_EQ(off.set_pooling2d(pool.desc, cs.mode, kNanNotPropagate, cs.wh,
                                cs.ww, cs.ph, cs.pw, cs.sh, cs.sw),
              kOcSuccess);
    const int xdims[4] = {cs.n, cs.c, cs.h, cs.w};
    int xstrides[4];
    std::vector<int> dvec(xdims, xdims + 4);
    std::vector<int> svec;
    RefContiguousStrides(dvec, &svec);
    xstrides[0] = svec[0];
    xstrides[1] = svec[1];
    xstrides[2] = svec[2];
    xstrides[3] = svec[3];
    EXPECT_EQ(off.set_tensor_nd(x.desc, kDtFloat, 4, xdims, xstrides),
              kOcSuccess);

    int prod_n = 0, prod_c = 0, prod_h = 0, prod_w = 0;
    int off_n = 0, off_c = 0, off_h = 0, off_w = 0;
    const int prod_rc =
        prod.outdim2d(pool.desc, x.desc, &prod_n, &prod_c, &prod_h, &prod_w);
    const int off_rc =
        off.outdim2d(pool.desc, x.desc, &off_n, &off_c, &off_h, &off_w);
    EXPECT_EQ(prod_rc, off_rc);
    if (prod_rc != kOcSuccess) {
      continue;
    }
    // 对照官方。
    EXPECT_EQ(prod_n, off_n);
    EXPECT_EQ(prod_c, off_c);
    EXPECT_EQ(prod_h, off_h);
    EXPECT_EQ(prod_w, off_w);
    // 对照参考实现（我们的逻辑独立验证）。
    EXPECT_EQ(prod_n, cs.n);
    EXPECT_EQ(prod_c, cs.c);
    EXPECT_EQ(prod_h, RefPoolDim(cs.h, cs.wh, cs.ph, cs.sh));
    EXPECT_EQ(prod_w, RefPoolDim(cs.w, cs.ww, cs.pw, cs.sw));
  }
}

// ── 3. OutDim2d 错误矩阵（rc 相等 + 两侧出参都写 0）──────────────────────────────

TEST(CudnnDescHelpersOutDim2d, ErrorMatrixMatchesOfficialZeroDiscipline) {
  const ProductApi prod = LoadProduct();
  const OfficialApi off = LoadOfficial();
  if (!prod.Ready() || !off.Ready()) {
    SKIP_TEST("产物或官方改名副本未就绪");
  }
  PoolGuard pool2d(&off);
  PoolGuard pool3d(&off);
  TensorGuard x4(&off);
  TensorGuard x3(&off);
  TensorGuard x5(&off);
  if (pool2d.desc == nullptr || pool3d.desc == nullptr || x4.desc == nullptr ||
      x3.desc == nullptr || x5.desc == nullptr) {
    SKIP_TEST("描述符创建失败");
  }
  EXPECT_EQ(off.set_pooling2d(pool2d.desc, kPoolMax, kNanNotPropagate, 2, 2, 0,
                              0, 2, 2),
            kOcSuccess);
  const int w3[3] = {2, 2, 2};
  const int p3[3] = {0, 0, 0};
  const int s3[3] = {2, 2, 2};
  EXPECT_EQ(off.set_pooling_nd(pool3d.desc, kPoolMax, kNanNotPropagate, 3, w3,
                               p3, s3),
            kOcSuccess);
  const int d4[4] = {16, 3, 224, 224};
  int st4[4];
  {
    std::vector<int> dv(d4, d4 + 4);
    std::vector<int> sv;
    RefContiguousStrides(dv, &sv);
    for (int i = 0; i < 4; ++i) st4[i] = sv[i];
  }
  EXPECT_EQ(off.set_tensor_nd(x4.desc, kDtFloat, 4, d4, st4), kOcSuccess);
  const int d3[3] = {16, 224, 224};
  const int st3[3] = {224 * 224, 224, 1};
  EXPECT_EQ(off.set_tensor_nd(x3.desc, kDtFloat, 3, d3, st3), kOcSuccess);
  const int d5[5] = {8, 3, 16, 16, 16};
  const int st5[5] = {3 * 16 * 16 * 16, 16 * 16 * 16, 16 * 16, 16, 1};
  EXPECT_EQ(off.set_tensor_nd(x5.desc, kDtFloat, 5, d5, st5), kOcSuccess);

  // 每个错误格显式逐格写（NULL 参数组合需要不同指针）。

  // ① NULL poolingDesc。
  {
    int pn = 1, pc = 1, ph = 1, pw = 1, on = 1, oc = 1, oh = 1, ow = 1;
    const int prc = prod.outdim2d(nullptr, x4.desc, &pn, &pc, &ph, &pw);
    const int orc = off.outdim2d(nullptr, x4.desc, &on, &oc, &oh, &ow);
    EXPECT_EQ(prc, orc);
    EXPECT_EQ(prc, kOcBadParam);
    EXPECT_EQ(pn, 0);
    EXPECT_EQ(pc, 0);
    EXPECT_EQ(ph, 0);
    EXPECT_EQ(pw, 0);
    EXPECT_EQ(on, 0);
    EXPECT_EQ(oc, 0);
    EXPECT_EQ(oh, 0);
    EXPECT_EQ(ow, 0);
  }
  // ② NULL inputTensorDesc。
  {
    int pn = 1, pc = 1, ph = 1, pw = 1, on = 1, oc = 1, oh = 1, ow = 1;
    const int prc = prod.outdim2d(pool2d.desc, nullptr, &pn, &pc, &ph, &pw);
    const int orc = off.outdim2d(pool2d.desc, nullptr, &on, &oc, &oh, &ow);
    EXPECT_EQ(prc, orc);
    EXPECT_EQ(prc, kOcBadParam);
    EXPECT_EQ(pn, 0);
    EXPECT_EQ(pw, 0);
    EXPECT_EQ(on, 0);
    EXPECT_EQ(ow, 0);
  }
  // ③ 3 维张量（2d 函数期望 4D）。
  {
    int pn = 1, pc = 1, ph = 1, pw = 1, on = 1, oc = 1, oh = 1, ow = 1;
    const int prc = prod.outdim2d(pool2d.desc, x3.desc, &pn, &pc, &ph, &pw);
    const int orc = off.outdim2d(pool2d.desc, x3.desc, &on, &oc, &oh, &ow);
    EXPECT_EQ(prc, orc);
    EXPECT_EQ(prc, kOcBadParam);
    EXPECT_EQ(pn, 0);
    EXPECT_EQ(pw, 0);
    EXPECT_EQ(on, 0);
    EXPECT_EQ(ow, 0);
  }
  // ④ 5 维张量。
  {
    int pn = 1, pc = 1, ph = 1, pw = 1, on = 1, oc = 1, oh = 1, ow = 1;
    const int prc = prod.outdim2d(pool2d.desc, x5.desc, &pn, &pc, &ph, &pw);
    const int orc = off.outdim2d(pool2d.desc, x5.desc, &on, &oc, &oh, &ow);
    EXPECT_EQ(prc, orc);
    EXPECT_EQ(prc, kOcBadParam);
    EXPECT_EQ(pn, 0);
    EXPECT_EQ(pw, 0);
    EXPECT_EQ(on, 0);
    EXPECT_EQ(ow, 0);
  }
  // ⑤ 3 维池化描述符（2d 函数期望 2D）。
  {
    int pn = 1, pc = 1, ph = 1, pw = 1, on = 1, oc = 1, oh = 1, ow = 1;
    const int prc = prod.outdim2d(pool3d.desc, x4.desc, &pn, &pc, &ph, &pw);
    const int orc = off.outdim2d(pool3d.desc, x4.desc, &on, &oc, &oh, &ow);
    EXPECT_EQ(prc, orc);
    EXPECT_EQ(prc, kOcBadParam);
    EXPECT_EQ(pn, 0);
    EXPECT_EQ(pw, 0);
    EXPECT_EQ(on, 0);
    EXPECT_EQ(ow, 0);
  }
}

// ── 4. OutDimNd 成功矩阵 ──────────────────────────────────────────────────────

TEST(CudnnDescHelpersOutDimNd, SuccessMatrixMatchesOfficialAndReference) {
  const ProductApi prod = LoadProduct();
  const OfficialApi off = LoadOfficial();
  if (!prod.Ready() || !off.Ready()) {
    SKIP_TEST("产物或官方改名副本未就绪");
  }
  // ① nb=4，2d 池化（MAXDET 3x3 s2 p0），16x3x224x224。
  {
    PoolGuard pool(&off);
    TensorGuard x(&off);
    EXPECT_EQ(off.set_pooling2d(pool.desc, kPoolMaxDet, kNanNotPropagate, 3, 3,
                                0, 0, 2, 2),
              kOcSuccess);
    const int d[4] = {16, 3, 224, 224};
    int st[4];
    std::vector<int> dv(d, d + 4);
    std::vector<int> sv;
    RefContiguousStrides(dv, &sv);
    for (int i = 0; i < 4; ++i) st[i] = sv[i];
    EXPECT_EQ(off.set_tensor_nd(x.desc, kDtFloat, 4, d, st), kOcSuccess);
    int pout[8], oout[8];
    for (int i = 0; i < 8; ++i) {
      pout[i] = kIntSentinel;
      oout[i] = kIntSentinel;
    }
    const int prc = prod.outdimnd(pool.desc, x.desc, 4, pout);
    const int orc = off.outdimnd(pool.desc, x.desc, 4, oout);
    EXPECT_EQ(prc, orc);
    if (prc == kOcSuccess) {
      for (int i = 0; i < 4; ++i) {
        EXPECT_EQ(pout[i], oout[i]);
      }
      EXPECT_EQ(pout[0], 16);
      EXPECT_EQ(pout[1], 3);
      EXPECT_EQ(pout[2], RefPoolDim(224, 3, 0, 2));
      EXPECT_EQ(pout[3], RefPoolDim(224, 3, 0, 2));
    }
  }
  // ② nb=5，3d 池化（3x3x3 s2 p0），8x3x16x16x16。
  {
    PoolGuard pool(&off);
    TensorGuard x(&off);
    const int w[3] = {3, 3, 3};
    const int p[3] = {0, 0, 0};
    const int s[3] = {2, 2, 2};
    EXPECT_EQ(off.set_pooling_nd(pool.desc, kPoolMax, kNanNotPropagate, 3, w,
                                 p, s),
              kOcSuccess);
    const int d[5] = {8, 3, 16, 16, 16};
    const int st[5] = {3 * 16 * 16 * 16, 16 * 16 * 16, 16 * 16, 16, 1};
    EXPECT_EQ(off.set_tensor_nd(x.desc, kDtFloat, 5, d, st), kOcSuccess);
    int pout[8], oout[8];
    for (int i = 0; i < 8; ++i) {
      pout[i] = kIntSentinel;
      oout[i] = kIntSentinel;
    }
    const int prc = prod.outdimnd(pool.desc, x.desc, 5, pout);
    const int orc = off.outdimnd(pool.desc, x.desc, 5, oout);
    EXPECT_EQ(prc, orc);
    if (prc == kOcSuccess) {
      for (int i = 0; i < 5; ++i) {
        EXPECT_EQ(pout[i], oout[i]);
      }
      EXPECT_EQ(pout[2], RefPoolDim(16, 3, 0, 2));
      EXPECT_EQ(pout[3], RefPoolDim(16, 3, 0, 2));
      EXPECT_EQ(pout[4], RefPoolDim(16, 3, 0, 2));
    }
  }
  // ③ nb=3，1d 池化（2x2 s2 p0），4x3x32。
  {
    PoolGuard pool(&off);
    TensorGuard x(&off);
    const int w[1] = {2};
    const int p[1] = {0};
    const int s[1] = {2};
    EXPECT_EQ(off.set_pooling_nd(pool.desc, kPoolAvgInc, kNanNotPropagate, 1,
                                 w, p, s),
              kOcSuccess);
    const int d[3] = {4, 3, 32};
    const int st[3] = {3 * 32, 32, 1};
    EXPECT_EQ(off.set_tensor_nd(x.desc, kDtFloat, 3, d, st), kOcSuccess);
    int pout[4], oout[4];
    for (int i = 0; i < 4; ++i) {
      pout[i] = kIntSentinel;
      oout[i] = kIntSentinel;
    }
    const int prc = prod.outdimnd(pool.desc, x.desc, 3, pout);
    const int orc = off.outdimnd(pool.desc, x.desc, 3, oout);
    EXPECT_EQ(prc, orc);
    if (prc == kOcSuccess) {
      for (int i = 0; i < 3; ++i) {
        EXPECT_EQ(pout[i], oout[i]);
      }
      EXPECT_EQ(pout[2], RefPoolDim(32, 2, 0, 2));
    }
  }
}

// ── 5. OutDimNd 错误矩阵（rc 相等 + 两侧出参都不动）──────────────────────────────

TEST(CudnnDescHelpersOutDimNd, ErrorMatrixMatchesOfficialUntouchedDiscipline) {
  const ProductApi prod = LoadProduct();
  const OfficialApi off = LoadOfficial();
  if (!prod.Ready() || !off.Ready()) {
    SKIP_TEST("产物或官方改名副本未就绪");
  }
  PoolGuard pool2d(&off);
  PoolGuard pool3d(&off);
  TensorGuard x4(&off);
  TensorGuard x5(&off);
  if (pool2d.desc == nullptr || pool3d.desc == nullptr || x4.desc == nullptr ||
      x5.desc == nullptr) {
    SKIP_TEST("描述符创建失败");
  }
  EXPECT_EQ(off.set_pooling2d(pool2d.desc, kPoolMax, kNanNotPropagate, 2, 2, 0,
                              0, 2, 2),
            kOcSuccess);
  const int w3[3] = {3, 3, 3};
  const int p3[3] = {0, 0, 0};
  const int s3[3] = {2, 2, 2};
  EXPECT_EQ(off.set_pooling_nd(pool3d.desc, kPoolMax, kNanNotPropagate, 3, w3,
                               p3, s3),
            kOcSuccess);
  const int d4[4] = {16, 3, 224, 224};
  int st4[4];
  {
    std::vector<int> dv(d4, d4 + 4);
    std::vector<int> sv;
    RefContiguousStrides(dv, &sv);
    for (int i = 0; i < 4; ++i) st4[i] = sv[i];
  }
  EXPECT_EQ(off.set_tensor_nd(x4.desc, kDtFloat, 4, d4, st4), kOcSuccess);
  const int d5[5] = {8, 3, 16, 16, 16};
  const int st5[5] = {3 * 16 * 16 * 16, 16 * 16 * 16, 16 * 16, 16, 1};
  EXPECT_EQ(off.set_tensor_nd(x5.desc, kDtFloat, 5, d5, st5), kOcSuccess);

  // 错误格统一验证器：rc 相等 + 两侧哨兵都保持（官方实测「不动」纪律）。
  auto CheckUntouched = [&](const char* /*name*/, const OcPoolingDesc pool,
                            const OcTensorDesc tensor, int nb) {
    int pout[12], oout[12];
    for (int i = 0; i < 12; ++i) {
      pout[i] = kIntSentinel;
      oout[i] = kIntSentinel;
    }
    const int prc = prod.outdimnd(pool, tensor, nb, pout);
    const int orc = off.outdimnd(pool, tensor, nb, oout);
    EXPECT_EQ(prc, orc);
    EXPECT_EQ(prc, kOcBadParam);
    for (int i = 0; i < 12; ++i) {
      EXPECT_EQ(pout[i], kIntSentinel);
      EXPECT_EQ(oout[i], kIntSentinel);
    }
  };
  // nb 越界（3d 池化）。
  for (int nb : {0, -1, 2, 6, 8, 9}) {
    CheckUntouched("nb_out_of_range", pool3d.desc, x5.desc, nb);
  }
  // nb 与池化维数不匹配。
  CheckUntouched("2d_pool_nb5", pool2d.desc, x5.desc, 5);
  CheckUntouched("3d_pool_nb4", pool3d.desc, x4.desc, 4);
  // NULL poolingDesc（官方实测：2000 + 出参不动）。
  CheckUntouched("null_pool", nullptr, x4.desc, 4);
}

// ── 6. DeriveBN 成功矩阵（rc + 读回逐值 + 参考）──────────────────────────────────

TEST(CudnnDescHelpersDeriveBn, SuccessMatrixMatchesOfficialAndReference) {
  const ProductApi prod = LoadProduct();
  const OfficialApi off = LoadOfficial();
  if (!prod.Ready() || !off.Ready()) {
    SKIP_TEST("产物或官方改名副本未就绪");
  }
  struct Case {
    int dtype;
    std::vector<int> xdims;
    std::vector<int> xstrides;
    int mode;
  };
  auto MakeContiguous = [](const std::vector<int>& dims) {
    std::vector<int> s;
    RefContiguousStrides(dims, &s);
    return s;
  };
  const Case cases[] = {
      {kDtFloat, {16, 3, 224, 224}, {}, kBnPerActivation},
      {kDtFloat, {16, 3, 224, 224}, {}, kBnSpatial},
      {kDtFloat, {16, 3, 224, 224}, {}, kBnSpatialPersistent},
      {kDtFloat, {8, 3, 16, 16, 16}, {}, kBnSpatial},
      {kDtFloat, {8, 3, 16, 16, 16}, {}, kBnPerActivation},
      {kDtDouble, {4, 8, 16, 16}, {}, kBnSpatial},
  };
  for (const Case& cs : cases) {
    TensorGuard x(&off);
    TensorGuard bn_prod(&off);
    TensorGuard bn_off(&off);
    if (x.desc == nullptr || bn_prod.desc == nullptr ||
        bn_off.desc == nullptr) {
      SKIP_TEST("描述符创建失败");
    }
    std::vector<int> strides =
        cs.xstrides.empty() ? MakeContiguous(cs.xdims) : cs.xstrides;
    EXPECT_EQ(off.set_tensor_nd(x.desc, cs.dtype,
                                static_cast<int>(cs.xdims.size()),
                                cs.xdims.data(), strides.data()),
              kOcSuccess);
    const int prc = prod.derive_bn(bn_prod.desc, x.desc, cs.mode);
    const int orc = off.derive_bn(bn_off.desc, x.desc, cs.mode);
    EXPECT_EQ(prc, orc);
    if (prc != kOcSuccess) {
      continue;
    }
    // 对照官方：读回逐值相等（dtype / nb / dims / strides）。
    const DescSnapshot psnap = ReadBack(off, bn_prod.desc);
    const DescSnapshot osnap = ReadBack(off, bn_off.desc);
    EXPECT_TRUE(SnapshotsEqual(psnap, osnap));
    // 对照参考实现（我们的逻辑独立验证）。
    std::vector<int> expected_dims = cs.xdims;
    expected_dims[0] = 1;
    if (cs.mode != kBnPerActivation) {
      for (size_t d = 2; d < expected_dims.size(); ++d) {
        expected_dims[d] = 1;
      }
    }
    std::vector<int> expected_strides;
    RefContiguousStrides(expected_dims, &expected_strides);
    EXPECT_EQ(psnap.dtype, cs.dtype);
    EXPECT_EQ(psnap.nb, static_cast<int>(cs.xdims.size()));
    EXPECT_TRUE(psnap.dims == expected_dims);
    EXPECT_TRUE(psnap.strides == expected_strides);
  }
}

// ── 7. DeriveBN 错误矩阵（rc 相等 + 不改动纪律）───────────────────────────────────

TEST(CudnnDescHelpersDeriveBn, ErrorMatrixMatchesOfficialUntouchedDiscipline) {
  const ProductApi prod = LoadProduct();
  const OfficialApi off = LoadOfficial();
  if (!prod.Ready() || !off.Ready()) {
    SKIP_TEST("产物或官方改名副本未就绪");
  }
  TensorGuard x(&off);
  const int d4[4] = {16, 3, 224, 224};
  const int st4[4] = {3 * 224 * 224, 224 * 224, 224, 1};
  EXPECT_EQ(off.set_tensor_nd(x.desc, kDtFloat, 4, d4, st4), kOcSuccess);

  // 非法 mode：rc 相等（2000）且 derivedBnDesc **不被改动**。
  // 「不改动」验证：先把两侧 derived 置为已知状态（官方 Set 一个可识别形状），
  // 调用后读回必须仍是已知状态。
  for (int mode : {3, -1, 99}) {
    TensorGuard bn_prod(&off);
    TensorGuard bn_off(&off);
    if (bn_prod.desc == nullptr || bn_off.desc == nullptr) {
      SKIP_TEST("描述符创建失败");
    }
    const int known[4] = {9, 8, 7, 6};
    // 已知状态：Set 为 [9,8,7,6] 连续。
    const int ks[4] = {8 * 7 * 6, 7 * 6, 6, 1};
    EXPECT_EQ(off.set_tensor_nd(bn_prod.desc, kDtFloat, 4, known, ks),
              kOcSuccess);
    EXPECT_EQ(off.set_tensor_nd(bn_off.desc, kDtFloat, 4, known, ks),
              kOcSuccess);
    const DescSnapshot before = ReadBack(off, bn_prod.desc);
    const int prc = prod.derive_bn(bn_prod.desc, x.desc, mode);
    const int orc = off.derive_bn(bn_off.desc, x.desc, mode);
    EXPECT_EQ(prc, orc);
    EXPECT_EQ(prc, kOcBadParam);
    const DescSnapshot after = ReadBack(off, bn_prod.desc);
    EXPECT_TRUE(SnapshotsEqual(before, after));  // 产物侧不改动
    const DescSnapshot off_after = ReadBack(off, bn_off.desc);
    EXPECT_TRUE(SnapshotsEqual(before, off_after));  // 官方侧不改动（对照）
  }
  // NULL derivedBnDesc：rc 相等（2000）。
  {
    const int prc = prod.derive_bn(nullptr, x.desc, kBnSpatial);
    const int orc = off.derive_bn(nullptr, x.desc, kBnSpatial);
    EXPECT_EQ(prc, orc);
    EXPECT_EQ(prc, kOcBadParam);
  }
}

// ── 8. 观测钩子 ───────────────────────────────────────────────────────────────

TEST(CudnnDescHelpersBehavior, ObservationHooksCountLocalAndError) {
  const ProductApi prod = LoadProduct();
  const OfficialApi off = LoadOfficial();
  if (!prod.Ready() || !off.Ready()) {
    SKIP_TEST("产物或官方改名副本未就绪");
  }
  using CountFn = unsigned long long (*)();
  using ResetFn = void (*)();
  void* handle = dlopen(prod.path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    SKIP_TEST("产物 dlopen 失败");
  }
  ResetFn reset = reinterpret_cast<ResetFn>(
      dlsym(handle, "opencuda_cudnn_deschelpers_admit_reset_stats"));
  CountFn d2_local = reinterpret_cast<CountFn>(
      dlsym(handle, "opencuda_cudnn_deschelpers_outdim2d_local_count"));
  CountFn d2_error = reinterpret_cast<CountFn>(
      dlsym(handle, "opencuda_cudnn_deschelpers_outdim2d_error_count"));
  if (reset == nullptr || d2_local == nullptr || d2_error == nullptr) {
    SKIP_TEST("观测钩子缺失");
  }
  reset();
  TensorGuard x(&off);
  PoolGuard pool(&off);
  EXPECT_EQ(off.set_pooling2d(pool.desc, kPoolMax, kNanNotPropagate, 2, 2, 0,
                              0, 2, 2),
            kOcSuccess);
  const int d4[4] = {16, 3, 224, 224};
  const int st4[4] = {3 * 224 * 224, 224 * 224, 224, 1};
  EXPECT_EQ(off.set_tensor_nd(x.desc, kDtFloat, 4, d4, st4), kOcSuccess);
  int n = 0, c = 0, h = 0, w = 0;
  prod.outdim2d(pool.desc, x.desc, &n, &c, &h, &w);  // 成功 +1 local
  prod.outdim2d(nullptr, x.desc, &n, &c, &h, &w);    // 错误 +1 local +1 error
  EXPECT_EQ(d2_local(), 2ULL);
  EXPECT_EQ(d2_error(), 1ULL);
  reset();
}

}  // namespace