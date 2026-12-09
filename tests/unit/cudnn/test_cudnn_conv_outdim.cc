// OpenCuda · 单元测试 · cuDNN Conv 输出维度 hybrid 两枚（SA-0108 的新 T 符号）
//
// 任务：T-class1-final-five · SA-0108
// 被测符号（src/libcudart/cudnn/cudnn_conv_outdim.cc 的强实现）：
//   cudnnGetConvolution2dForwardOutputDim / cudnnGetConvolutionNdForwardOutputDim
//
// ── 声明转录（test_cudnn_desc_helpers.cc 同款；单测目标没有 cudnn include 路径）──
//
// 不透明类型与函数签名逐字转录自 cuDNN 9.24.0 公开头（cudnn_cnn.h /
// cudnn_ops.h / cudnn_graph.h）—— 只抄声明与数值（净室，AGENTS.md §7.2）。
//
// ── 本文件测什么（验证矩阵 §二 #1）────────────────────────────────────────────
//
//   1. **本地路径断言**：成功矩阵的每个配置，产物结果 == 测试内的**参考实现**
//      （独立重写的公开卷积输出公式）+ **对照官方**（rc + 出参逐值）；
//   2. **错误矩阵**：rc 相等 + 出参纪律相等 —— 2d 版两种纪律（结构错误写 0 /
//      几何错误 n/c 写实际值 + h/w「有效则计算值否则 0」）；Nd 版两种纪律
//      （结构错误不动 / 几何错误 N,K 已写 + 空间维按序停）—— 全部官方实测
//      （~/sa0108/probe*.out），逐函数复刻不混。
//
// ── 描述符来源（SA-0104「永不接管」）──────────────────────────────────────────
//
// 所有描述符经**官方改名副本**的 Create/Set 建立（对象归官方）；产物函数只读。
// 测试收尾 Destroy（自清理，§9.2.1 第 2 条）。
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

// 卷积模式（cudnn_cnn.h 转录）。
constexpr int kConvCorrelation = 1;
// dtype（cudnn_graph.h 转录）。
constexpr int kDtFloat = 0;
// 张量格式（cudnn_graph.h 转录）。
constexpr int kFormatNchw = 0;

struct OcTensorStruct;
struct OcConvStruct;
struct OcFilterStruct;
using OcTensorDesc = OcTensorStruct*;
using OcConvDesc = OcConvStruct*;
using OcFilterDesc = OcFilterStruct*;

// 官方建描述符 / 设置（经改名副本）。
using CreateTensorFn = int (*)(OcTensorDesc*);
using DestroyTensorFn = int (*)(OcTensorDesc);
using SetTensorNdFn = int (*)(OcTensorDesc, int, int, const int*, const int*);
using CreateConvFn = int (*)(OcConvDesc*);
using DestroyConvFn = int (*)(OcConvDesc);
using SetConv2dFn = int (*)(OcConvDesc, int, int, int, int, int, int, int, int);
using SetConvNdFn = int (*)(OcConvDesc, int, const int*, const int*,
                            const int*, int, int);
using SetGroupCountFn = int (*)(OcConvDesc, int);
using CreateFilterFn = int (*)(OcFilterDesc*);
using DestroyFilterFn = int (*)(OcFilterDesc);
using SetFilterNdFn = int (*)(OcFilterDesc, int, int, int, const int*);

// 被测两枚（产物与官方同签名）。
using ConvOutDim2dFn = int (*)(const OcConvDesc, const OcTensorDesc,
                               const OcFilterDesc, int*, int*, int*, int*);
using ConvOutDimNdFn = int (*)(const OcConvDesc, const OcTensorDesc,
                               const OcFilterDesc, int, int*);

const char* const kSymbols[] = {
    "cudnnGetConvolution2dForwardOutputDim",
    "cudnnGetConvolutionNdForwardOutputDim",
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
  CreateConvFn create_conv = nullptr;
  DestroyConvFn destroy_conv = nullptr;
  SetConv2dFn set_conv2d = nullptr;
  SetConvNdFn set_convnd = nullptr;
  SetGroupCountFn set_group_count = nullptr;
  CreateFilterFn create_filter = nullptr;
  DestroyFilterFn destroy_filter = nullptr;
  SetFilterNdFn set_filter_nd = nullptr;
  ConvOutDim2dFn outdim2d = nullptr;
  ConvOutDimNdFn outdimnd = nullptr;

  bool Ready() const {
    return create_tensor != nullptr && destroy_tensor != nullptr &&
           set_tensor_nd != nullptr && create_conv != nullptr &&
           destroy_conv != nullptr && set_conv2d != nullptr &&
           set_convnd != nullptr && set_group_count != nullptr &&
           create_filter != nullptr && destroy_filter != nullptr &&
           set_filter_nd != nullptr && outdim2d != nullptr &&
           outdimnd != nullptr;
  }
};

OfficialApi LoadOfficial() {
  OfficialApi api;
  api.create_tensor = OfficialSym<CreateTensorFn>("cudnnCreateTensorDescriptor");
  api.destroy_tensor = OfficialSym<DestroyTensorFn>("cudnnDestroyTensorDescriptor");
  api.set_tensor_nd = OfficialSym<SetTensorNdFn>("cudnnSetTensorNdDescriptor");
  api.create_conv = OfficialSym<CreateConvFn>("cudnnCreateConvolutionDescriptor");
  api.destroy_conv = OfficialSym<DestroyConvFn>("cudnnDestroyConvolutionDescriptor");
  api.set_conv2d = OfficialSym<SetConv2dFn>("cudnnSetConvolution2dDescriptor");
  api.set_convnd = OfficialSym<SetConvNdFn>("cudnnSetConvolutionNdDescriptor");
  api.set_group_count =
      OfficialSym<SetGroupCountFn>("cudnnSetConvolutionGroupCount");
  api.create_filter = OfficialSym<CreateFilterFn>("cudnnCreateFilterDescriptor");
  api.destroy_filter =
      OfficialSym<DestroyFilterFn>("cudnnDestroyFilterDescriptor");
  api.set_filter_nd = OfficialSym<SetFilterNdFn>("cudnnSetFilterNdDescriptor");
  api.outdim2d =
      OfficialSym<ConvOutDim2dFn>("cudnnGetConvolution2dForwardOutputDim");
  api.outdimnd =
      OfficialSym<ConvOutDimNdFn>("cudnnGetConvolutionNdForwardOutputDim");
  return api;
}

struct ProductApi {
  ConvOutDim2dFn outdim2d = nullptr;
  ConvOutDimNdFn outdimnd = nullptr;
  std::string path;

  bool Ready() const {
    return !path.empty() && outdim2d != nullptr && outdimnd != nullptr;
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
  api.outdim2d = reinterpret_cast<ConvOutDim2dFn>(
      dlsym(handle, "cudnnGetConvolution2dForwardOutputDim"));
  api.outdimnd = reinterpret_cast<ConvOutDimNdFn>(
      dlsym(handle, "cudnnGetConvolutionNdForwardOutputDim"));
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

struct ConvGuard {
  const OfficialApi* api;
  OcConvDesc desc = nullptr;
  explicit ConvGuard(const OfficialApi* a) : api(a) {
    if (api != nullptr && api->create_conv != nullptr) {
      api->create_conv(&desc);
    }
  }
  ~ConvGuard() {
    if (api != nullptr && desc != nullptr && api->destroy_conv != nullptr) {
      api->destroy_conv(desc);
    }
  }
  ConvGuard(const ConvGuard&) = delete;
  ConvGuard& operator=(const ConvGuard&) = delete;
};

struct FilterGuard {
  const OfficialApi* api;
  OcFilterDesc desc = nullptr;
  explicit FilterGuard(const OfficialApi* a) : api(a) {
    if (api != nullptr && api->create_filter != nullptr) {
      api->create_filter(&desc);
    }
  }
  ~FilterGuard() {
    if (api != nullptr && desc != nullptr && api->destroy_filter != nullptr) {
      api->destroy_filter(desc);
    }
  }
  FilterGuard(const FilterGuard&) = delete;
  FilterGuard& operator=(const FilterGuard&) = delete;
};

// ── 参考实现（测试内独立重写 —— 验证矩阵 #1 的「对照参考实现」）─────────────────

// 卷积输出公式（公开文档；与实现同源但独立书写）。
int RefConvDim(int in_dim, int filter_dim, int padding, int stride,
               int dilation) {
  return (in_dim + 2 * padding - dilation * (filter_dim - 1) - 1) / stride + 1;
}

// 连续 strides。
void RefContiguousStrides(const std::vector<int>& dims, std::vector<int>* out) {
  out->assign(dims.size(), 1);
  for (int d = static_cast<int>(dims.size()) - 2; d >= 0; --d) {
    (*out)[d] = (*out)[d + 1] * dims[d + 1];
  }
}

std::vector<int> MakeContiguous(const std::vector<int>& dims) {
  std::vector<int> s;
  RefContiguousStrides(dims, &s);
  return s;
}

// ── 1. 产物绑定 ──────────────────────────────────────────────────────────────

TEST(CudnnConvOutDimProduct, StrongDefinitionsInProduct) {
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

// ── 2. Conv2d 成功矩阵（产物 vs 官方 vs 参考）────────────────────────────────

TEST(CudnnConvOutDim2d, SuccessMatrixMatchesOfficialAndReference) {
  const ProductApi prod = LoadProduct();
  const OfficialApi off = LoadOfficial();
  if (!prod.Ready() || !off.Ready()) {
    SKIP_TEST("产物或官方改名副本未就绪");
  }
  // 配置表：输入 N,C,H,W；滤波 K,R,S；pad/stride/dilation H,W；mode；groups。
  struct Case {
    int n, c, h, w;
    int k, kr, ks;
    int ph, pw, sh, sw, dh, dw;
    int mode, groups;
  };
  const Case cases[] = {
      {16, 3, 224, 224, 64, 7, 7, 3, 3, 2, 2, 1, 1, 1, 1},
      {16, 3, 224, 224, 64, 7, 7, 3, 3, 2, 2, 2, 2, 1, 1},
      {16, 3, 224, 224, 64, 7, 7, 3, 3, 2, 2, 1, 1, 0, 1},
      {8, 32, 56, 56, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1, 8},
      {4, 16, 33, 33, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1},
      {8, 8, 35, 35, 16, 3, 5, 1, 2, 2, 1, 1, 2, 1, 1},
      {2, 4, 17, 17, 8, 3, 3, 3, 3, 1, 1, 3, 3, 1, 1},
  };
  for (const Case& cs : cases) {
    ConvGuard conv(&off);
    TensorGuard x(&off);
    FilterGuard f(&off);
    if (conv.desc == nullptr || x.desc == nullptr || f.desc == nullptr) {
      SKIP_TEST("描述符创建失败");
    }
    // Set2d 参数序：pad H/W, stride H/W(u,v), dilation H/W（公开头转录）。
    EXPECT_EQ(off.set_conv2d(conv.desc, cs.ph, cs.pw, cs.sh, cs.sw, cs.dh,
                             cs.dw, cs.mode, kDtFloat),
              kOcSuccess);
    if (cs.groups != 1) {
      EXPECT_EQ(off.set_group_count(conv.desc, cs.groups), kOcSuccess);
    }
    const std::vector<int> xdims = {cs.n, cs.c, cs.h, cs.w};
    const std::vector<int> xstr = MakeContiguous(xdims);
    EXPECT_EQ(off.set_tensor_nd(x.desc, kDtFloat, 4, xdims.data(),
                                xstr.data()),
              kOcSuccess);
    const std::vector<int> fdims = {cs.k, cs.c / cs.groups, cs.kr, cs.ks};
    EXPECT_EQ(off.set_filter_nd(f.desc, kDtFloat, kFormatNchw, 4,
                                fdims.data()),
              kOcSuccess);

    int pn = 0, pc = 0, phh = 0, pw = 0, on = 0, oc = 0, oh = 0, ow = 0;
    const int prc =
        prod.outdim2d(conv.desc, x.desc, f.desc, &pn, &pc, &phh, &pw);
    const int orc =
        off.outdim2d(conv.desc, x.desc, f.desc, &on, &oc, &oh, &ow);
    EXPECT_EQ(prc, orc);
    if (prc != kOcSuccess) {
      continue;
    }
    // 对照官方。
    EXPECT_EQ(pn, on);
    EXPECT_EQ(pc, oc);
    EXPECT_EQ(phh, oh);
    EXPECT_EQ(pw, ow);
    // 对照参考实现（我们的逻辑独立验证）。
    EXPECT_EQ(pn, cs.n);
    EXPECT_EQ(pc, cs.k);
    EXPECT_EQ(phh, RefConvDim(cs.h, cs.kr, cs.ph, cs.sh, cs.dh));
    EXPECT_EQ(pw, RefConvDim(cs.w, cs.ks, cs.pw, cs.sw, cs.dw));
  }
}

// ── 3. Conv2d 结构错误矩阵（rc 相等 + 两侧出参都写 0）───────────────────────────

TEST(CudnnConvOutDim2d, StructuralErrorMatrixMatchesOfficialZeroDiscipline) {
  const ProductApi prod = LoadProduct();
  const OfficialApi off = LoadOfficial();
  if (!prod.Ready() || !off.Ready()) {
    SKIP_TEST("产物或官方改名副本未就绪");
  }
  // 公共夹具：2d 卷积 p1 s1 d1；4D 张量 16x3x224x224；4D 滤波 64x3x3x3。
  ConvGuard conv(&off);
  TensorGuard x4(&off);
  TensorGuard x3(&off);
  TensorGuard x5(&off);
  TensorGuard xc32(&off);
  FilterGuard f4(&off);
  FilterGuard f3(&off);
  FilterGuard fc32(&off);
  if (conv.desc == nullptr || x4.desc == nullptr || f4.desc == nullptr) {
    SKIP_TEST("描述符创建失败");
  }
  EXPECT_EQ(off.set_conv2d(conv.desc, 1, 1, 1, 1, 1, 1, kConvCorrelation,
                           kDtFloat),
            kOcSuccess);
  const std::vector<int> d4 = {16, 3, 224, 224};
  const std::vector<int> s4 = MakeContiguous(d4);
  EXPECT_EQ(off.set_tensor_nd(x4.desc, kDtFloat, 4, d4.data(), s4.data()),
            kOcSuccess);
  const std::vector<int> d3 = {16, 224, 224};
  const std::vector<int> s3 = {224 * 224, 224, 1};
  EXPECT_EQ(off.set_tensor_nd(x3.desc, kDtFloat, 3, d3.data(), s3.data()),
            kOcSuccess);
  const std::vector<int> d5 = {8, 3, 16, 16, 16};
  const std::vector<int> s5 = MakeContiguous(d5);
  EXPECT_EQ(off.set_tensor_nd(x5.desc, kDtFloat, 5, d5.data(), s5.data()),
            kOcSuccess);
  const std::vector<int> dc32 = {16, 32, 56, 56};
  const std::vector<int> sc32 = MakeContiguous(dc32);
  EXPECT_EQ(off.set_tensor_nd(xc32.desc, kDtFloat, 4, dc32.data(),
                              sc32.data()),
            kOcSuccess);
  const std::vector<int> fd4 = {64, 3, 3, 3};
  EXPECT_EQ(off.set_filter_nd(f4.desc, kDtFloat, kFormatNchw, 4, fd4.data()),
            kOcSuccess);
  const std::vector<int> fd3 = {64, 3, 3};
  EXPECT_EQ(off.set_filter_nd(f3.desc, kDtFloat, kFormatNchw, 3, fd3.data()),
            kOcSuccess);
  const std::vector<int> fdc32 = {64, 32, 3, 3};
  EXPECT_EQ(off.set_filter_nd(fc32.desc, kDtFloat, kFormatNchw, 4,
                              fdc32.data()),
            kOcSuccess);
  ConvGuard conv3(&off);
  {
    const int p[3] = {1, 1, 1}, s[3] = {1, 1, 1}, d[3] = {1, 1, 1};
    EXPECT_EQ(off.set_convnd(conv3.desc, 3, p, s, d, kConvCorrelation,
                             kDtFloat),
              kOcSuccess);
  }

  // 错误格统一验证器：rc 相等（2000）+ 两侧四个出参都写 0（官方实测纪律）。
  auto CheckZero = [&](const char* /*name*/, const OcConvDesc cv,
                       const OcTensorDesc tx, const OcFilterDesc ft) {
    int pn = 1, pc = 1, phh = 1, pw = 1, on = 1, oc = 1, oh = 1, ow = 1;
    const int prc = prod.outdim2d(cv, tx, ft, &pn, &pc, &phh, &pw);
    const int orc = off.outdim2d(cv, tx, ft, &on, &oc, &oh, &ow);
    EXPECT_EQ(prc, orc);
    EXPECT_EQ(prc, kOcBadParam);
    EXPECT_EQ(pn, 0);
    EXPECT_EQ(pc, 0);
    EXPECT_EQ(phh, 0);
    EXPECT_EQ(pw, 0);
    EXPECT_EQ(on, 0);
    EXPECT_EQ(oc, 0);
    EXPECT_EQ(oh, 0);
    EXPECT_EQ(ow, 0);
  };
  CheckZero("null_conv", nullptr, x4.desc, f4.desc);
  CheckZero("null_x", conv.desc, nullptr, f4.desc);
  CheckZero("null_f", conv.desc, x4.desc, nullptr);
  CheckZero("x3d", conv.desc, x3.desc, f4.desc);
  CheckZero("x5d", conv.desc, x5.desc, f4.desc);
  CheckZero("conv3d", conv3.desc, x4.desc, f4.desc);
  CheckZero("f3d", conv.desc, x4.desc, f3.desc);
  CheckZero("c_mismatch", conv.desc, x4.desc, fc32.desc);
  // groups 不整除 C（g=3，输入 C=32）。
  {
    ConvGuard gconv(&off);
    EXPECT_EQ(off.set_conv2d(gconv.desc, 1, 1, 1, 1, 1, 1, kConvCorrelation,
                             kDtFloat),
              kOcSuccess);
    EXPECT_EQ(off.set_group_count(gconv.desc, 3), kOcSuccess);
    CheckZero("groups_bad", gconv.desc, xc32.desc, fc32.desc);
  }
}

// ── 4. Conv2d 几何错误矩阵（n/c 写实际值 + h/w「有效则计算值否则 0」）──────────────

TEST(CudnnConvOutDim2d, GeometryErrorMatchesOfficialPartialWriteDiscipline) {
  const ProductApi prod = LoadProduct();
  const OfficialApi off = LoadOfficial();
  if (!prod.Ready() || !off.Ready()) {
    SKIP_TEST("产物或官方改名副本未就绪");
  }
  // 结构一：pad0 s1 d1 卷积；三种几何（h 有效 w 无效 / h 无效 / 都无效）。
  ConvGuard conv(&off);
  if (conv.desc == nullptr) {
    SKIP_TEST("描述符创建失败");
  }
  EXPECT_EQ(off.set_conv2d(conv.desc, 0, 0, 1, 1, 1, 1, kConvCorrelation,
                           kDtFloat),
            kOcSuccess);
  struct GeomCase {
    std::vector<int> xdims;
    std::vector<int> fdims;
  };
  const GeomCase cases[] = {
      {{2, 3, 32, 8}, {16, 3, 3, 9}},   // h=30 有效，w 无效
      {{2, 3, 8, 32}, {16, 3, 9, 3}},   // h 无效，w 有效
      {{2, 3, 8, 8}, {16, 3, 9, 9}},    // 都无效
  };
  for (const GeomCase& gc : cases) {
    TensorGuard x(&off);
    FilterGuard f(&off);
    const std::vector<int> xs = MakeContiguous(gc.xdims);
    EXPECT_EQ(off.set_tensor_nd(x.desc, kDtFloat, 4, gc.xdims.data(),
                                xs.data()),
              kOcSuccess);
    EXPECT_EQ(off.set_filter_nd(f.desc, kDtFloat, kFormatNchw, 4,
                                gc.fdims.data()),
              kOcSuccess);
    int pn = 1, pc = 1, phh = 1, pw = 1, on = 1, oc = 1, oh = 1, ow = 1;
    const int prc = prod.outdim2d(conv.desc, x.desc, f.desc, &pn, &pc, &phh,
                                  &pw);
    const int orc = off.outdim2d(conv.desc, x.desc, f.desc, &on, &oc, &oh, &ow);
    EXPECT_EQ(prc, orc);
    EXPECT_EQ(prc, kOcBadParam);
    // 官方实测纪律：n/c 写实际值；h/w 有效则计算值、无效写 0；h 无效时 w 也写 0。
    EXPECT_EQ(pn, on);
    EXPECT_EQ(pc, oc);
    EXPECT_EQ(phh, oh);
    EXPECT_EQ(pw, ow);
    const int ref_h = RefConvDim(gc.xdims[2], gc.fdims[2], 0, 1, 1);
    const int ref_w = RefConvDim(gc.xdims[3], gc.fdims[3], 0, 1, 1);
    EXPECT_EQ(pn, gc.xdims[0]);
    EXPECT_EQ(pc, gc.fdims[0]);
    EXPECT_EQ(phh, ref_h > 0 ? ref_h : 0);
    EXPECT_EQ(pw, (ref_h > 0 && ref_w > 0) ? ref_w : 0);
  }
}

// ── 5. ConvNd 成功矩阵（含 nb=0/1/2 只写 N/K 的特例）────────────────────────────

TEST(CudnnConvOutDimNd, SuccessMatrixMatchesOfficialAndReference) {
  const ProductApi prod = LoadProduct();
  const OfficialApi off = LoadOfficial();
  if (!prod.Ready() || !off.Ready()) {
    SKIP_TEST("产物或官方改名副本未就绪");
  }
  // ① 5D（3 空间维），pad(1,0,0) s1 d1。
  {
    ConvGuard conv(&off);
    TensorGuard x(&off);
    FilterGuard f(&off);
    const int p[3] = {1, 0, 0}, s[3] = {1, 1, 1}, d[3] = {1, 1, 1};
    EXPECT_EQ(off.set_convnd(conv.desc, 3, p, s, d, kConvCorrelation,
                             kDtFloat),
              kOcSuccess);
    const std::vector<int> xd = {8, 3, 16, 16, 16};
    const std::vector<int> xs = MakeContiguous(xd);
    EXPECT_EQ(off.set_tensor_nd(x.desc, kDtFloat, 5, xd.data(), xs.data()),
              kOcSuccess);
    const std::vector<int> fd = {4, 3, 3, 3, 3};
    EXPECT_EQ(off.set_filter_nd(f.desc, kDtFloat, kFormatNchw, 5, fd.data()),
              kOcSuccess);
    int pout[8], oout[8];
    for (int i = 0; i < 8; ++i) {
      pout[i] = kIntSentinel;
      oout[i] = kIntSentinel;
    }
    const int prc = prod.outdimnd(conv.desc, x.desc, f.desc, 5, pout);
    const int orc = off.outdimnd(conv.desc, x.desc, f.desc, 5, oout);
    EXPECT_EQ(prc, orc);
    if (prc == kOcSuccess) {
      for (int i = 0; i < 5; ++i) {
        EXPECT_EQ(pout[i], oout[i]);
      }
      EXPECT_EQ(pout[0], 8);
      EXPECT_EQ(pout[1], 4);
      EXPECT_EQ(pout[2], RefConvDim(16, 3, 1, 1, 1));
      EXPECT_EQ(pout[3], RefConvDim(16, 3, 0, 1, 1));
      EXPECT_EQ(pout[4], RefConvDim(16, 3, 0, 1, 1));
    }
  }
  // ② 4D + 2d 卷积（SetConvolution2d 建的 desc 也可经 Nd 函数读）。
  {
    ConvGuard conv(&off);
    TensorGuard x(&off);
    FilterGuard f(&off);
    EXPECT_EQ(off.set_conv2d(conv.desc, 3, 3, 2, 2, 1, 1, kConvCorrelation,
                             kDtFloat),
              kOcSuccess);
    const std::vector<int> xd = {16, 3, 224, 224};
    const std::vector<int> xs = MakeContiguous(xd);
    EXPECT_EQ(off.set_tensor_nd(x.desc, kDtFloat, 4, xd.data(), xs.data()),
              kOcSuccess);
    const std::vector<int> fd = {64, 3, 7, 7};
    EXPECT_EQ(off.set_filter_nd(f.desc, kDtFloat, kFormatNchw, 4, fd.data()),
              kOcSuccess);
    int pout[8], oout[8];
    for (int i = 0; i < 8; ++i) {
      pout[i] = kIntSentinel;
      oout[i] = kIntSentinel;
    }
    const int prc = prod.outdimnd(conv.desc, x.desc, f.desc, 4, pout);
    const int orc = off.outdimnd(conv.desc, x.desc, f.desc, 4, oout);
    EXPECT_EQ(prc, orc);
    if (prc == kOcSuccess) {
      for (int i = 0; i < 4; ++i) {
        EXPECT_EQ(pout[i], oout[i]);
      }
      EXPECT_EQ(pout[2], RefConvDim(224, 7, 3, 2, 1));
      EXPECT_EQ(pout[3], RefConvDim(224, 7, 3, 2, 1));
    }
  }
  // ③ nb=0/1/2 → 只写 N/K 且 rc=0（官方实测特例）。
  {
    ConvGuard conv(&off);
    TensorGuard x(&off);
    FilterGuard f(&off);
    const int p[2] = {1, 1}, s[2] = {1, 1}, d[2] = {1, 1};
    EXPECT_EQ(off.set_convnd(conv.desc, 2, p, s, d, kConvCorrelation,
                             kDtFloat),
              kOcSuccess);
    const std::vector<int> xd = {16, 3, 224, 224};
    const std::vector<int> xs = MakeContiguous(xd);
    EXPECT_EQ(off.set_tensor_nd(x.desc, kDtFloat, 4, xd.data(), xs.data()),
              kOcSuccess);
    const std::vector<int> fd = {64, 3, 3, 3};
    EXPECT_EQ(off.set_filter_nd(f.desc, kDtFloat, kFormatNchw, 4, fd.data()),
              kOcSuccess);
    for (int nb : {0, 1, 2}) {
      int pout[8], oout[8];
      for (int i = 0; i < 8; ++i) {
        pout[i] = kIntSentinel;
        oout[i] = kIntSentinel;
      }
      const int prc = prod.outdimnd(conv.desc, x.desc, f.desc, nb, pout);
      const int orc = off.outdimnd(conv.desc, x.desc, f.desc, nb, oout);
      EXPECT_EQ(prc, orc);
      EXPECT_EQ(prc, kOcSuccess);
      EXPECT_EQ(pout[0], oout[0]);
      EXPECT_EQ(pout[1], oout[1]);
      EXPECT_EQ(pout[0], 16);
      EXPECT_EQ(pout[1], 64);
    }
  }
  // ④ 6D（4 空间维），nb=6。
  {
    ConvGuard conv(&off);
    TensorGuard x(&off);
    FilterGuard f(&off);
    const int p[4] = {1, 0, 0, 0}, s[4] = {1, 1, 1, 1}, d[4] = {1, 1, 1, 1};
    EXPECT_EQ(off.set_convnd(conv.desc, 4, p, s, d, kConvCorrelation,
                             kDtFloat),
              kOcSuccess);
    const std::vector<int> xd = {2, 3, 8, 8, 8, 8};
    const std::vector<int> xs = MakeContiguous(xd);
    EXPECT_EQ(off.set_tensor_nd(x.desc, kDtFloat, 6, xd.data(), xs.data()),
              kOcSuccess);
    const std::vector<int> fd = {4, 3, 3, 3, 3, 3};
    EXPECT_EQ(off.set_filter_nd(f.desc, kDtFloat, kFormatNchw, 6, fd.data()),
              kOcSuccess);
    int pout[10], oout[10];
    for (int i = 0; i < 10; ++i) {
      pout[i] = kIntSentinel;
      oout[i] = kIntSentinel;
    }
    const int prc = prod.outdimnd(conv.desc, x.desc, f.desc, 6, pout);
    const int orc = off.outdimnd(conv.desc, x.desc, f.desc, 6, oout);
    EXPECT_EQ(prc, orc);
    if (prc == kOcSuccess) {
      for (int i = 0; i < 6; ++i) {
        EXPECT_EQ(pout[i], oout[i]);
      }
      EXPECT_EQ(pout[2], RefConvDim(8, 3, 1, 1, 1));
      EXPECT_EQ(pout[3], RefConvDim(8, 3, 0, 1, 1));
    }
  }
}

// ── 6. ConvNd 结构错误矩阵（rc 相等 + 两侧出参都不动）────────────────────────────

TEST(CudnnConvOutDimNd, StructuralErrorMatrixMatchesOfficialUntouchedDiscipline) {
  const ProductApi prod = LoadProduct();
  const OfficialApi off = LoadOfficial();
  if (!prod.Ready() || !off.Ready()) {
    SKIP_TEST("产物或官方改名副本未就绪");
  }
  ConvGuard conv2(&off);
  ConvGuard conv3(&off);
  TensorGuard x4(&off);
  TensorGuard x6(&off);
  TensorGuard x8(&off);
  FilterGuard f4(&off);
  FilterGuard f6(&off);
  FilterGuard f8(&off);
  FilterGuard fc3(&off);
  if (conv2.desc == nullptr || x4.desc == nullptr || f4.desc == nullptr) {
    SKIP_TEST("描述符创建失败");
  }
  const int p2[2] = {1, 1}, s2[2] = {1, 1}, d2[2] = {1, 1};
  EXPECT_EQ(off.set_convnd(conv2.desc, 2, p2, s2, d2, kConvCorrelation,
                           kDtFloat),
            kOcSuccess);
  const int p3[3] = {1, 1, 1}, s3[3] = {1, 1, 1}, d3[3] = {1, 1, 1};
  EXPECT_EQ(off.set_convnd(conv3.desc, 3, p3, s3, d3, kConvCorrelation,
                           kDtFloat),
            kOcSuccess);
  const std::vector<int> xd4 = {16, 3, 224, 224};
  const std::vector<int> xs4 = MakeContiguous(xd4);
  EXPECT_EQ(off.set_tensor_nd(x4.desc, kDtFloat, 4, xd4.data(), xs4.data()),
            kOcSuccess);
  const std::vector<int> xd6 = {2, 3, 8, 8, 8, 8};
  const std::vector<int> xs6 = MakeContiguous(xd6);
  EXPECT_EQ(off.set_tensor_nd(x6.desc, kDtFloat, 6, xd6.data(), xs6.data()),
            kOcSuccess);
  const std::vector<int> xd8 = {2, 3, 4, 4, 4, 4, 4, 4};
  const std::vector<int> xs8 = MakeContiguous(xd8);
  EXPECT_EQ(off.set_tensor_nd(x8.desc, kDtFloat, 8, xd8.data(), xs8.data()),
            kOcSuccess);
  const std::vector<int> fd4 = {64, 3, 3, 3};
  EXPECT_EQ(off.set_filter_nd(f4.desc, kDtFloat, kFormatNchw, 4, fd4.data()),
            kOcSuccess);
  const std::vector<int> fd6 = {4, 3, 2, 2, 2, 2};
  EXPECT_EQ(off.set_filter_nd(f6.desc, kDtFloat, kFormatNchw, 6, fd6.data()),
            kOcSuccess);
  const std::vector<int> fd8 = {4, 3, 2, 2, 2, 2, 2, 2};
  EXPECT_EQ(off.set_filter_nd(f8.desc, kDtFloat, kFormatNchw, 8, fd8.data()),
            kOcSuccess);
  const std::vector<int> fc3d = {64, 3, 3, 3};  // C=3 与 C=32 不匹配用
  EXPECT_EQ(off.set_filter_nd(fc3.desc, kDtFloat, kFormatNchw, 4,
                              fc3d.data()),
            kOcSuccess);
  TensorGuard xc32(&off);
  const std::vector<int> xdc32 = {4, 32, 64, 64};
  const std::vector<int> xsc32 = MakeContiguous(xdc32);
  EXPECT_EQ(off.set_tensor_nd(xc32.desc, kDtFloat, 4, xdc32.data(),
                              xsc32.data()),
            kOcSuccess);
  FilterGuard fc16(&off);
  const std::vector<int> fdc16 = {64, 16, 3, 3};
  EXPECT_EQ(off.set_filter_nd(fc16.desc, kDtFloat, kFormatNchw, 4,
                              fdc16.data()),
            kOcSuccess);

  // 错误格统一验证器：rc 相等（2000）+ 两侧哨兵都保持（官方实测「不动」纪律）。
  auto CheckUntouched = [&](const char* /*name*/, const OcConvDesc cv,
                            const OcTensorDesc tx, const OcFilterDesc ft,
                            int nb) {
    int pout[12], oout[12];
    for (int i = 0; i < 12; ++i) {
      pout[i] = kIntSentinel;
      oout[i] = kIntSentinel;
    }
    const int prc = prod.outdimnd(cv, tx, ft, nb, pout);
    const int orc = off.outdimnd(cv, tx, ft, nb, oout);
    EXPECT_EQ(prc, orc);
    EXPECT_EQ(prc, kOcBadParam);
    for (int i = 0; i < 12; ++i) {
      EXPECT_EQ(pout[i], kIntSentinel);
      EXPECT_EQ(oout[i], kIntSentinel);
    }
  };
  CheckUntouched("null_conv", nullptr, x4.desc, f4.desc, 4);
  CheckUntouched("null_x", conv2.desc, nullptr, f4.desc, 4);
  CheckUntouched("null_f", conv2.desc, x4.desc, nullptr, 4);
  // NULL 出参数组需要单独形态（不能传数组）：
  {
    const int prc = prod.outdimnd(conv2.desc, x4.desc, f4.desc, 4, nullptr);
    const int orc = off.outdimnd(conv2.desc, x4.desc, f4.desc, 4, nullptr);
    EXPECT_EQ(prc, orc);
    EXPECT_EQ(prc, kOcBadParam);
  }
  CheckUntouched("nb_neg", conv2.desc, x4.desc, f4.desc, -1);
  CheckUntouched("nb9", conv3.desc, x6.desc, f6.desc, 9);
  // 严格维数约束破坏：8D 张量 + 2d 卷积 + nb=4（官方实测 2000 不动）。
  CheckUntouched("strict_violation", conv2.desc, x8.desc, f8.desc, 4);
  // nb > 张量维数：6D 张量 + nb=7。
  CheckUntouched("nb_gt_tensor", conv2.desc, x6.desc, f6.desc, 7);
  // C 不匹配（输入 C=32，滤波 C=3，g=1）。
  CheckUntouched("c_mismatch", conv2.desc, xc32.desc, fc3.desc, 4);
  // groups 不整除（g=3，输入 C=32）。
  {
    ConvGuard gconv(&off);
    EXPECT_EQ(off.set_convnd(gconv.desc, 2, p2, s2, d2, kConvCorrelation,
                             kDtFloat),
              kOcSuccess);
    EXPECT_EQ(off.set_group_count(gconv.desc, 3), kOcSuccess);
    CheckUntouched("groups_bad", gconv.desc, xc32.desc, fc16.desc, 4);
  }
}

// ── 7. ConvNd 几何错误矩阵（N/K 已写 + 空间维按序停）──────────────────────────────

TEST(CudnnConvOutDimNd, GeometryErrorMatchesOfficialStopDiscipline) {
  const ProductApi prod = LoadProduct();
  const OfficialApi off = LoadOfficial();
  if (!prod.Ready() || !off.Ready()) {
    SKIP_TEST("产物或官方改名副本未就绪");
  }
  // ① 全部空间维无效（5D，pad0，9^3 滤波）。
  {
    ConvGuard conv(&off);
    TensorGuard x(&off);
    FilterGuard f(&off);
    const int p[3] = {0, 0, 0}, s[3] = {1, 1, 1}, d[3] = {1, 1, 1};
    EXPECT_EQ(off.set_convnd(conv.desc, 3, p, s, d, kConvCorrelation,
                             kDtFloat),
              kOcSuccess);
    const std::vector<int> xd = {2, 3, 8, 8, 8};
    const std::vector<int> xs = MakeContiguous(xd);
    EXPECT_EQ(off.set_tensor_nd(x.desc, kDtFloat, 5, xd.data(), xs.data()),
              kOcSuccess);
    const std::vector<int> fd = {4, 3, 9, 9, 9};
    EXPECT_EQ(off.set_filter_nd(f.desc, kDtFloat, kFormatNchw, 5, fd.data()),
              kOcSuccess);
    int pout[8], oout[8];
    for (int i = 0; i < 8; ++i) {
      pout[i] = kIntSentinel;
      oout[i] = kIntSentinel;
    }
    const int prc = prod.outdimnd(conv.desc, x.desc, f.desc, 5, pout);
    const int orc = off.outdimnd(conv.desc, x.desc, f.desc, 5, oout);
    EXPECT_EQ(prc, orc);
    EXPECT_EQ(prc, kOcBadParam);
    // 官方实测：N/K 已写；空间维一个都没写（第一个即无效）。
    EXPECT_EQ(pout[0], oout[0]);
    EXPECT_EQ(pout[1], oout[1]);
    EXPECT_EQ(pout[0], 2);
    EXPECT_EQ(pout[1], 4);
    for (int i = 2; i < 5; ++i) {
      EXPECT_EQ(pout[i], kIntSentinel);
      EXPECT_EQ(oout[i], kIntSentinel);
    }
  }
  // ② 部分空间维无效（4D，dim0 有效 dim1 无效）。
  {
    ConvGuard conv(&off);
    TensorGuard x(&off);
    FilterGuard f(&off);
    const int p[2] = {0, 0}, s[2] = {1, 1}, d[2] = {1, 1};
    EXPECT_EQ(off.set_convnd(conv.desc, 2, p, s, d, kConvCorrelation,
                             kDtFloat),
              kOcSuccess);
    const std::vector<int> xd = {2, 3, 32, 8};
    const std::vector<int> xs = MakeContiguous(xd);
    EXPECT_EQ(off.set_tensor_nd(x.desc, kDtFloat, 4, xd.data(), xs.data()),
              kOcSuccess);
    const std::vector<int> fd = {16, 3, 3, 9};
    EXPECT_EQ(off.set_filter_nd(f.desc, kDtFloat, kFormatNchw, 4, fd.data()),
              kOcSuccess);
    int pout[8], oout[8];
    for (int i = 0; i < 8; ++i) {
      pout[i] = kIntSentinel;
      oout[i] = kIntSentinel;
    }
    const int prc = prod.outdimnd(conv.desc, x.desc, f.desc, 4, pout);
    const int orc = off.outdimnd(conv.desc, x.desc, f.desc, 4, oout);
    EXPECT_EQ(prc, orc);
    EXPECT_EQ(prc, kOcBadParam);
    EXPECT_EQ(pout[0], oout[0]);
    EXPECT_EQ(pout[1], oout[1]);
    EXPECT_EQ(pout[2], oout[2]);
    EXPECT_EQ(pout[2], RefConvDim(32, 3, 0, 1, 1));  // 有效维已写
    EXPECT_EQ(pout[3], kIntSentinel);                // 无效维未写
    EXPECT_EQ(oout[3], kIntSentinel);
  }
}

// ── 8. 观测钩子 ───────────────────────────────────────────────────────────────

TEST(CudnnConvOutDimBehavior, ObservationHooksCountLocalAndError) {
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
      dlsym(handle, "opencuda_cudnn_convoutdim_admit_reset_stats"));
  CountFn d2_local = reinterpret_cast<CountFn>(
      dlsym(handle, "opencuda_cudnn_convoutdim_conv2d_local_count"));
  CountFn d2_error = reinterpret_cast<CountFn>(
      dlsym(handle, "opencuda_cudnn_convoutdim_conv2d_error_count"));
  if (reset == nullptr || d2_local == nullptr || d2_error == nullptr) {
    SKIP_TEST("观测钩子缺失");
  }
  reset();
  ConvGuard conv(&off);
  TensorGuard x(&off);
  FilterGuard f(&off);
  EXPECT_EQ(off.set_conv2d(conv.desc, 1, 1, 1, 1, 1, 1, kConvCorrelation,
                           kDtFloat),
            kOcSuccess);
  const std::vector<int> xd = {16, 3, 224, 224};
  const std::vector<int> xs = MakeContiguous(xd);
  EXPECT_EQ(off.set_tensor_nd(x.desc, kDtFloat, 4, xd.data(), xs.data()),
            kOcSuccess);
  const std::vector<int> fd = {64, 3, 3, 3};
  EXPECT_EQ(off.set_filter_nd(f.desc, kDtFloat, kFormatNchw, 4, fd.data()),
            kOcSuccess);
  int n = 0, c = 0, h = 0, w = 0;
  prod.outdim2d(conv.desc, x.desc, f.desc, &n, &c, &h, &w);  // 成功 +1 local
  prod.outdim2d(nullptr, x.desc, f.desc, &n, &c, &h, &w);    // 错误 +1 local +1 error
  EXPECT_EQ(d2_local(), 2ULL);
  EXPECT_EQ(d2_error(), 1ULL);
  reset();
}

}  // namespace