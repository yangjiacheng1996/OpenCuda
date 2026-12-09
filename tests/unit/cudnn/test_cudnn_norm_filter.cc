// OpenCuda · 单元测试 · cuDNN Norm 派生 + 滤波器尺寸 hybrid 两枚（SA-0108 的新 T 符号）
//
// 任务：T-class1-final-five · SA-0108
// 被测符号（src/libcudart/cudnn/cudnn_norm_filter.cc 的强实现）：
//   cudnnDeriveNormTensorDescriptor / cudnnGetFilterSizeInBytes
//
// ── 声明转录（test_cudnn_desc_helpers.cc 同款；单测目标没有 cudnn include 路径）──
//
// 不透明类型与函数签名逐字转录自 cuDNN 9.24.0 公开头（cudnn_ops.h /
// cudnn_graph.h）—— 只抄声明与数值（净室，AGENTS.md §7.2）。
//
// ── 本文件测什么（验证矩阵 §二 #1）────────────────────────────────────────────
//
//   DeriveNorm：成功矩阵（mode 0/1 × 4D/5D × FLOAT/DOUBLE）对照官方读回逐值 +
//   对照参考实现；错误矩阵复刻官方**部分写纪律**（null_mv → sb 已写入 /
//   null_sb → 均不改动 / mode 非法 → 不改动 / group != 1 → 3000 不改动）。
//   GetFilterSizeInBytes：dtype 扫描（0,1,2,3,5,6,7,8,9）+ 5D + NHWC 对照官方；
//   错误矩阵（NULL desc → 2000 + size=0 / 未 Set → rc=0 size=0）。
//
// ── 描述符来源（SA-0104「永不接管」）──────────────────────────────────────────
//
// 所有描述符经**官方改名副本**的 Create/Set 建立（对象归官方）；产物函数只
// 读它们 / 经官方 setter 写。测试收尾 Destroy（自清理，§9.2.1 第 2 条）。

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

constexpr int kOcSuccess = 0;       // CUDNN_STATUS_SUCCESS
constexpr int kOcBadParam = 2000;   // CUDNN_STATUS_BAD_PARAM
constexpr int kOcNotSupported = 3000;  // CUDNN_STATUS_NOT_SUPPORTED

// Norm 模式（cudnn_ops.h 转录；deprecated typedef → 数字键 + 注释锚定）。
constexpr int kNormPerActivation = 0;
constexpr int kNormPerChannel = 1;

// dtype（cudnn_graph.h 转录）。
constexpr int kDtFloat = 0;
constexpr int kDtDouble = 1;

// 张量格式（cudnn_graph.h 转录）。
constexpr int kFormatNchw = 0;
constexpr int kFormatNhwc = 1;

struct OcTensorStruct;
struct OcFilterStruct;
using OcTensorDesc = OcTensorStruct*;
using OcFilterDesc = OcFilterStruct*;

using CreateTensorFn = int (*)(OcTensorDesc*);
using DestroyTensorFn = int (*)(OcTensorDesc);
using SetTensorNdFn = int (*)(OcTensorDesc, int, int, const int*, const int*);
using GetTensorNdFn = int (*)(const OcTensorDesc, int, int*, int*, int*, int*);
using CreateFilterFn = int (*)(OcFilterDesc*);
using DestroyFilterFn = int (*)(OcFilterDesc);
using SetFilterNdFn = int (*)(OcFilterDesc, int, int, int, const int*);

// 被测两枚（产物与官方同签名）。
using DeriveNormFn = int (*)(OcTensorDesc, OcTensorDesc, const OcTensorDesc,
                             int, int);
using FilterSizeFn = int (*)(const OcFilterDesc, size_t*);

const char* const kSymbols[] = {
    "cudnnDeriveNormTensorDescriptor",
    "cudnnGetFilterSizeInBytes",
};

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
  CreateFilterFn create_filter = nullptr;
  DestroyFilterFn destroy_filter = nullptr;
  SetFilterNdFn set_filter_nd = nullptr;
  DeriveNormFn derive_norm = nullptr;
  FilterSizeFn filter_size = nullptr;

  bool Ready() const {
    return create_tensor != nullptr && destroy_tensor != nullptr &&
           set_tensor_nd != nullptr && get_tensor_nd != nullptr &&
           create_filter != nullptr && destroy_filter != nullptr &&
           set_filter_nd != nullptr && derive_norm != nullptr &&
           filter_size != nullptr;
  }
};

OfficialApi LoadOfficial() {
  OfficialApi api;
  api.create_tensor = OfficialSym<CreateTensorFn>("cudnnCreateTensorDescriptor");
  api.destroy_tensor = OfficialSym<DestroyTensorFn>("cudnnDestroyTensorDescriptor");
  api.set_tensor_nd = OfficialSym<SetTensorNdFn>("cudnnSetTensorNdDescriptor");
  api.get_tensor_nd = OfficialSym<GetTensorNdFn>("cudnnGetTensorNdDescriptor");
  api.create_filter = OfficialSym<CreateFilterFn>("cudnnCreateFilterDescriptor");
  api.destroy_filter = OfficialSym<DestroyFilterFn>("cudnnDestroyFilterDescriptor");
  api.set_filter_nd = OfficialSym<SetFilterNdFn>("cudnnSetFilterNdDescriptor");
  api.derive_norm =
      OfficialSym<DeriveNormFn>("cudnnDeriveNormTensorDescriptor");
  api.filter_size = OfficialSym<FilterSizeFn>("cudnnGetFilterSizeInBytes");
  return api;
}

struct ProductApi {
  DeriveNormFn derive_norm = nullptr;
  FilterSizeFn filter_size = nullptr;
  std::string path;

  bool Ready() const {
    return !path.empty() && derive_norm != nullptr && filter_size != nullptr;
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
  api.derive_norm = reinterpret_cast<DeriveNormFn>(
      dlsym(handle, "cudnnDeriveNormTensorDescriptor"));
  api.filter_size = reinterpret_cast<FilterSizeFn>(
      dlsym(handle, "cudnnGetFilterSizeInBytes"));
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

// ── 参考实现与读回（测试内独立重写）─────────────────────────────────────────────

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

// dtype → 每元素字节数（公开枚举注释「vectorized」锚定 + 官方库实测表）。
size_t RefElemBytes(int dtype) {
  switch (dtype) {
    case 0: return 4;   // FLOAT
    case 1: return 8;   // DOUBLE
    case 2: return 2;   // HALF
    case 3: return 1;   // INT8
    case 5: return 4;   // INT8x4
    case 6: return 1;   // UINT8
    case 7: return 4;   // UINT8x4
    case 8: return 32;  // INT8x32
    case 9: return 2;   // BFLOAT16
    default: return 0;
  }
}

// ── 1. 产物绑定 ──────────────────────────────────────────────────────────────

TEST(CudnnNormFilterProduct, StrongDefinitionsInProduct) {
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

// ── 2. DeriveNorm 成功矩阵（rc + 读回逐值 + 参考）────────────────────────────────

TEST(CudnnNormFilterDeriveNorm, SuccessMatrixMatchesOfficialAndReference) {
  const ProductApi prod = LoadProduct();
  const OfficialApi off = LoadOfficial();
  if (!prod.Ready() || !off.Ready()) {
    SKIP_TEST("产物或官方改名副本未就绪");
  }
  struct Case {
    std::vector<int> xdims;
    int dtype;
    int mode;
  };
  const Case cases[] = {
      {{16, 3, 224, 224}, kDtFloat, kNormPerActivation},
      {{16, 3, 224, 224}, kDtFloat, kNormPerChannel},
      {{8, 3, 16, 16, 16}, kDtFloat, kNormPerActivation},
      {{8, 3, 16, 16, 16}, kDtFloat, kNormPerChannel},
      {{4, 8, 16, 16}, kDtDouble, kNormPerChannel},
      {{4, 8, 16, 16}, kDtDouble, kNormPerActivation},
  };
  for (const Case& cs : cases) {
    TensorGuard x(&off);
    TensorGuard sb_prod(&off), mv_prod(&off), sb_off(&off), mv_off(&off);
    if (x.desc == nullptr || sb_prod.desc == nullptr ||
        mv_prod.desc == nullptr || sb_off.desc == nullptr ||
        mv_off.desc == nullptr) {
      SKIP_TEST("描述符创建失败");
    }
    const std::vector<int> xs = MakeContiguous(cs.xdims);
    EXPECT_EQ(off.set_tensor_nd(x.desc, cs.dtype,
                                static_cast<int>(cs.xdims.size()),
                                cs.xdims.data(), xs.data()),
              kOcSuccess);
    const int prc = prod.derive_norm(sb_prod.desc, mv_prod.desc, x.desc,
                                     cs.mode, 1);
    const int orc =
        off.derive_norm(sb_off.desc, mv_off.desc, x.desc, cs.mode, 1);
    EXPECT_EQ(prc, orc);
    if (prc != kOcSuccess) {
      continue;
    }
    // 对照官方：两个派生 desc 读回逐值相等。
    EXPECT_TRUE(SnapshotsEqual(ReadBack(off, sb_prod.desc),
                               ReadBack(off, sb_off.desc)));
    EXPECT_TRUE(SnapshotsEqual(ReadBack(off, mv_prod.desc),
                               ReadBack(off, mv_off.desc)));
    // 对照参考实现（我们的逻辑独立验证）。
    std::vector<int> expected_dims = cs.xdims;
    expected_dims[0] = 1;
    if (cs.mode == kNormPerChannel) {
      for (size_t d = 2; d < expected_dims.size(); ++d) {
        expected_dims[d] = 1;
      }
    }
    const std::vector<int> expected_strides = MakeContiguous(expected_dims);
    const DescSnapshot snap = ReadBack(off, sb_prod.desc);
    EXPECT_EQ(snap.dtype, cs.dtype);
    EXPECT_EQ(snap.nb, static_cast<int>(cs.xdims.size()));
    EXPECT_TRUE(snap.dims == expected_dims);
    EXPECT_TRUE(snap.strides == expected_strides);
  }
}

// ── 3. DeriveNorm 错误矩阵（不改动 / 部分写纪律逐格复刻）───────────────────────────

TEST(CudnnNormFilterDeriveNorm, ErrorMatrixMatchesOfficialDisciplines) {
  const ProductApi prod = LoadProduct();
  const OfficialApi off = LoadOfficial();
  if (!prod.Ready() || !off.Ready()) {
    SKIP_TEST("产物或官方改名副本未就绪");
  }
  TensorGuard x(&off);
  const std::vector<int> xd = {16, 3, 224, 224};
  const std::vector<int> xs = MakeContiguous(xd);
  EXPECT_EQ(off.set_tensor_nd(x.desc, kDtFloat, 4, xd.data(), xs.data()),
            kOcSuccess);
  // 已知状态（「不改动」判定基线）。
  const std::vector<int> known = {9, 8, 7, 6};
  const std::vector<int> ks = {8 * 7 * 6, 7 * 6, 6, 1};

  // ① mode 非法（2 / -1）→ 2000 且两 desc 不改动。
  for (int mode : {2, -1, 99}) {
    TensorGuard sbp(&off), mvP(&off), sbo(&off), mvo(&off);
    EXPECT_EQ(off.set_tensor_nd(sbp.desc, kDtFloat, 4, known.data(),
                                ks.data()),
              kOcSuccess);
    EXPECT_EQ(off.set_tensor_nd(mvP.desc, kDtFloat, 4, known.data(),
                                ks.data()),
              kOcSuccess);
    EXPECT_EQ(off.set_tensor_nd(sbo.desc, kDtFloat, 4, known.data(),
                                ks.data()),
              kOcSuccess);
    EXPECT_EQ(off.set_tensor_nd(mvo.desc, kDtFloat, 4, known.data(),
                                ks.data()),
              kOcSuccess);
    const DescSnapshot before = ReadBack(off, sbp.desc);
    const int prc = prod.derive_norm(sbp.desc, mvP.desc, x.desc, mode, 1);
    const int orc = off.derive_norm(sbo.desc, mvo.desc, x.desc, mode, 1);
    EXPECT_EQ(prc, orc);
    EXPECT_EQ(prc, kOcBadParam);
    EXPECT_TRUE(SnapshotsEqual(before, ReadBack(off, sbp.desc)));
    EXPECT_TRUE(SnapshotsEqual(before, ReadBack(off, sbo.desc)));
  }
  // ② groupCnt != 1（0 / 2 / -1）→ 3000 且不改动（官方实测 NOT_SUPPORTED）。
  for (int group : {0, 2, -1}) {
    TensorGuard sbp(&off), mvP(&off), sbo(&off), mvo(&off);
    EXPECT_EQ(off.set_tensor_nd(sbp.desc, kDtFloat, 4, known.data(),
                                ks.data()),
              kOcSuccess);
    EXPECT_EQ(off.set_tensor_nd(mvP.desc, kDtFloat, 4, known.data(),
                                ks.data()),
              kOcSuccess);
    EXPECT_EQ(off.set_tensor_nd(sbo.desc, kDtFloat, 4, known.data(),
                                ks.data()),
              kOcSuccess);
    EXPECT_EQ(off.set_tensor_nd(mvo.desc, kDtFloat, 4, known.data(),
                                ks.data()),
              kOcSuccess);
    const DescSnapshot before = ReadBack(off, sbp.desc);
    const int prc = prod.derive_norm(sbp.desc, mvP.desc, x.desc,
                                     kNormPerChannel, group);
    const int orc =
        off.derive_norm(sbo.desc, mvo.desc, x.desc, kNormPerChannel, group);
    EXPECT_EQ(prc, orc);
    EXPECT_EQ(prc, kOcNotSupported);
    EXPECT_TRUE(SnapshotsEqual(before, ReadBack(off, sbp.desc)));
    EXPECT_TRUE(SnapshotsEqual(before, ReadBack(off, sbo.desc)));
  }
  // ③ NULL sb → 2000 且 mv 不改动。
  {
    TensorGuard mvP(&off), mvo(&off);
    EXPECT_EQ(off.set_tensor_nd(mvP.desc, kDtFloat, 4, known.data(),
                                ks.data()),
              kOcSuccess);
    EXPECT_EQ(off.set_tensor_nd(mvo.desc, kDtFloat, 4, known.data(),
                                ks.data()),
              kOcSuccess);
    const DescSnapshot before = ReadBack(off, mvP.desc);
    const int prc = prod.derive_norm(nullptr, mvP.desc, x.desc,
                                     kNormPerChannel, 1);
    const int orc = off.derive_norm(nullptr, mvo.desc, x.desc,
                                     kNormPerChannel, 1);
    EXPECT_EQ(prc, orc);
    EXPECT_EQ(prc, kOcBadParam);
    EXPECT_TRUE(SnapshotsEqual(before, ReadBack(off, mvP.desc)));
    EXPECT_TRUE(SnapshotsEqual(before, ReadBack(off, mvo.desc)));
  }
  // ④ NULL mv → 2000 但 **sb 已写入派生值**（官方实测部分写纪律）。
  {
    TensorGuard sbp(&off), sbo(&off);
    const int prc = prod.derive_norm(sbp.desc, nullptr, x.desc,
                                     kNormPerChannel, 1);
    const int orc = off.derive_norm(sbo.desc, nullptr, x.desc,
                                     kNormPerChannel, 1);
    EXPECT_EQ(prc, orc);
    EXPECT_EQ(prc, kOcBadParam);
    // 两侧 sb 都被写入 [1,C,1,1] 连续（官方实测 + 对照）。
    const DescSnapshot psnap = ReadBack(off, sbp.desc);
    const DescSnapshot osnap = ReadBack(off, sbo.desc);
    EXPECT_TRUE(SnapshotsEqual(psnap, osnap));
    const std::vector<int> expected = {1, 3, 1, 1};
    const std::vector<int> expected_strides = MakeContiguous(expected);
    EXPECT_TRUE(psnap.dims == expected);
    EXPECT_TRUE(psnap.strides == expected_strides);
  }
}

// ── 4. GetFilterSizeInBytes 成功矩阵（dtype 扫描 + 5D + NHWC）──────────────────────

TEST(CudnnNormFilterFilterSize, SuccessMatrixMatchesOfficialAndReference) {
  const ProductApi prod = LoadProduct();
  const OfficialApi off = LoadOfficial();
  if (!prod.Ready() || !off.Ready()) {
    SKIP_TEST("产物或官方改名副本未就绪");
  }
  // dtype 扫描（合法可 Set 的 9 个；4/10/11/12 被 Set 拒绝 → 跳过）。
  const int dtypes[] = {0, 1, 2, 3, 5, 6, 7, 8, 9};
  const std::vector<int> dims = {4, 8, 3, 3};
  for (int dt : dtypes) {
    FilterGuard f(&off);
    if (f.desc == nullptr) {
      SKIP_TEST("描述符创建失败");
    }
    if (off.set_filter_nd(f.desc, dt, kFormatNchw, 4, dims.data()) !=
        kOcSuccess) {
      continue;  // Set 拒绝的 dtype（不可达）→ 跳过。
    }
    size_t psize = 12345, osize = 54321;
    const int prc = prod.filter_size(f.desc, &psize);
    const int orc = off.filter_size(f.desc, &osize);
    EXPECT_EQ(prc, orc);
    if (prc != kOcSuccess) {
      continue;
    }
    EXPECT_EQ(psize, osize);
    // 对照参考实现：元素总数 × 字节数。
    size_t elements = 1;
    for (int d : dims) {
      elements *= static_cast<size_t>(d);
    }
    EXPECT_EQ(psize, elements * RefElemBytes(dt));
  }
  // 5D 滤波器。
  {
    FilterGuard f(&off);
    const std::vector<int> d5 = {4, 8, 3, 3, 3};
    EXPECT_EQ(off.set_filter_nd(f.desc, kDtFloat, kFormatNchw, 5, d5.data()),
              kOcSuccess);
    size_t psize = 0, osize = 0;
    const int prc = prod.filter_size(f.desc, &psize);
    const int orc = off.filter_size(f.desc, &osize);
    EXPECT_EQ(prc, orc);
    if (prc == kOcSuccess) {
      EXPECT_EQ(psize, osize);
      EXPECT_EQ(psize, 4u * 8u * 27u * 4u);
    }
  }
  // NHWC format（size 与 layout 无关，官方实测）。
  {
    FilterGuard f(&off);
    EXPECT_EQ(off.set_filter_nd(f.desc, kDtFloat, kFormatNhwc, 4,
                                dims.data()),
              kOcSuccess);
    size_t psize = 0, osize = 0;
    const int prc = prod.filter_size(f.desc, &psize);
    const int orc = off.filter_size(f.desc, &osize);
    EXPECT_EQ(prc, orc);
    if (prc == kOcSuccess) {
      EXPECT_EQ(psize, osize);
      EXPECT_EQ(psize, 288u * 4u);
    }
  }
}

// ── 5. GetFilterSizeInBytes 错误矩阵（NULL desc 写 0 / 未 Set → 0 且 rc=0）──────────

TEST(CudnnNormFilterFilterSize, ErrorMatrixMatchesOfficialDisciplines) {
  const ProductApi prod = LoadProduct();
  const OfficialApi off = LoadOfficial();
  if (!prod.Ready() || !off.Ready()) {
    SKIP_TEST("产物或官方改名副本未就绪");
  }
  // ① NULL desc → 2000 且 size 写 0（官方实测）。
  {
    size_t psize = 777, osize = 888;
    const int prc = prod.filter_size(nullptr, &psize);
    const int orc = off.filter_size(nullptr, &osize);
    EXPECT_EQ(prc, orc);
    EXPECT_EQ(prc, kOcBadParam);
    EXPECT_EQ(psize, 0u);
    EXPECT_EQ(osize, 0u);
  }
  // ② 未 Set 的 desc（getter 回 nb=0）→ rc=0 且 size=0（官方实测）。
  {
    FilterGuard f(&off);
    if (f.desc == nullptr) {
      SKIP_TEST("描述符创建失败");
    }
    size_t psize = 777, osize = 888;
    const int prc = prod.filter_size(f.desc, &psize);
    const int orc = off.filter_size(f.desc, &osize);
    EXPECT_EQ(prc, orc);
    EXPECT_EQ(prc, kOcSuccess);
    EXPECT_EQ(psize, osize);
    EXPECT_EQ(psize, 0u);
  }
}

// ── 6. 观测钩子 ───────────────────────────────────────────────────────────────

TEST(CudnnNormFilterBehavior, ObservationHooksCountLocalAndError) {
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
      dlsym(handle, "opencuda_cudnn_normfilter_admit_reset_stats"));
  CountFn fs_local = reinterpret_cast<CountFn>(
      dlsym(handle, "opencuda_cudnn_normfilter_filtersize_local_count"));
  CountFn fs_error = reinterpret_cast<CountFn>(
      dlsym(handle, "opencuda_cudnn_normfilter_filtersize_error_count"));
  if (reset == nullptr || fs_local == nullptr || fs_error == nullptr) {
    SKIP_TEST("观测钩子缺失");
  }
  reset();
  FilterGuard f(&off);
  const std::vector<int> dims = {4, 8, 3, 3};
  EXPECT_EQ(off.set_filter_nd(f.desc, kDtFloat, kFormatNchw, 4, dims.data()),
            kOcSuccess);
  size_t size = 0;
  prod.filter_size(f.desc, &size);            // 成功 +1 local
  prod.filter_size(nullptr, &size);           // 错误 +1 local +1 error
  EXPECT_EQ(fs_local(), 2ULL);
  EXPECT_EQ(fs_error(), 1ULL);
  reset();
}

}  // namespace