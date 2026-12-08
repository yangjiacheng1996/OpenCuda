// OpenCuda · 单元测试 · cuDNN 错误串 + 库属性（SA-0107 的 2 个新 T 符号）
//
// 任务：T-class1-localizable-subset · SA-0107
// 被测符号（src/libcudart/cudnn/cudnn_error_string.cc 的强实现）：
//   cudnnGetErrorString / cudnnGetProperty
//
// ── 声明转录（test_cudnn_observed_ops.cc 同款；单测目标没有 cudnn include 路径）──
//
// 不透明类型与函数签名逐字转录自 cuDNN 9.24.0 公开头（cudnn_graph.h /
// cudnn_ops.h / library_types.h）—— 只抄声明与数值（净室，AGENTS.md §7.2）。
//
// ── 本文件测什么（验证矩阵 §三 #1/#2）────────────────────────────────────────
//
//   1. **产物绑定**：2 个符号在产物 libcudnn.so.9 的 .dynsym 里是 STB_GLOBAL。
//   2. **行为比对**：与官方改名副本同进程比对 ——
//        * GetErrorString：全部 49 个公开枚举值 + 未定义值（1/2/999/1999/
//          2020/3999/5999/99999/-1）**逐字节**相等（表内容一致性是硬断言）；
//        * GetProperty：合法 type 的 rc+value 相等；非法 type / NULL 出参的
//          rc 相等（=2000）**且两侧出参哨兵都保持**（§9.2.1 第 5 条）；
//        * 自洽断言：三分量解码 == cudnnGetVersion 的公开编码分解。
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

#include "cublaslt/cublas_test_support.h"
#include "common/common_path.h"
#include "test_framework.h"

namespace {

using opencuda::cublas_test::QueryDynamicSymbol;
using opencuda::cublas_test::RenamedCopyPath;
using opencuda::cublas_test::SymbolBinding;

constexpr char kCudnnSoname[] = "libcudnn.so.9";

// ── 官方类型/数值转录（cuDNN 9.24.0 公开头）────────────────────────────────────

constexpr int kOcSuccess = 0;     // CUDNN_STATUS_SUCCESS（cudnn_graph.h）
constexpr int kOcBadParam = 2000;  // CUDNN_STATUS_BAD_PARAM

// 不透明描述符/句柄类型（指针形态逐字转录；ABI 上任何 struct* 等价）。
struct OcTensorStruct;
using OcTensorDesc = OcTensorStruct*;

// 函数签名转录（参数/返回与公开头声明一致；枚举按 ABI = int）。
using GetErrorStringFn = const char* (*)(int);
using GetPropertyFn = int (*)(int, int*);
using GetVersionFn = size_t (*)();

const char* const kSymbols[] = {
    "cudnnGetErrorString",
    "cudnnGetProperty",
};

// 出参哨兵（§9.2.1 第 5 条）。
constexpr int kIntSentinel = 0x5A5A5A5A;

// 全部公开枚举值（cudnn_graph.h 转录；与实现文件的表同源 —— 表内容以
// **官方实际返回**为硬断言基准，不是以本清单为准）。
const int kAllEnumCodes[] = {
    0,
    1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008,
    2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2010, 2011,
    2012,
    3000, 3001, 3002, 3003, 3004, 3005, 3006, 3007, 3008, 3009, 3010, 3011,
    3012, 3013, 3014,
    4000, 4001, 4002, 4003, 4004, 4005, 4006,
    5000, 5001, 5002, 5003, 5004};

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

struct ProductApi {
  GetErrorStringFn get_error_string = nullptr;
  GetPropertyFn get_property = nullptr;
  GetVersionFn get_version = nullptr;  // 自洽断言用（SA-0102 已 T）
  std::string path;

  bool Ready() const {
    return !path.empty() && get_error_string != nullptr &&
           get_property != nullptr && get_version != nullptr;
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
  api.get_error_string = reinterpret_cast<GetErrorStringFn>(
      dlsym(handle, "cudnnGetErrorString"));
  api.get_property =
      reinterpret_cast<GetPropertyFn>(dlsym(handle, "cudnnGetProperty"));
  api.get_version =
      reinterpret_cast<GetVersionFn>(dlsym(handle, "cudnnGetVersion"));
  return api;
}

// ── 1. 产物绑定 ──────────────────────────────────────────────────────────────

TEST(CudnnErrorStringProduct, StrongDefinitionsInProduct) {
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

// ── 2. 行为比对 ──────────────────────────────────────────────────────────────

TEST(CudnnErrorStringBehavior, AllEnumCodesMatchOfficialByteForByte) {
  const ProductApi prod = LoadProduct();
  if (!prod.Ready()) {
    SKIP_TEST("产物未就绪（找不到 libcudnn.so.9 或符号缺失）");
  }
  const GetErrorStringFn off =
      OfficialSym<GetErrorStringFn>("cudnnGetErrorString");
  if (off == nullptr) {
    SKIP_TEST("官方改名副本未就绪");
  }
  for (int code : kAllEnumCodes) {
    const char* prod_s = prod.get_error_string(code);
    const char* off_s = off(code);
    EXPECT_TRUE((prod_s == nullptr) == (off_s == nullptr));
    if (prod_s != nullptr && off_s != nullptr) {
      EXPECT_STR_EQ(prod_s, off_s);
    }
  }
}

TEST(CudnnErrorStringBehavior, UnknownCodesMatchOfficial) {
  const ProductApi prod = LoadProduct();
  if (!prod.Ready()) {
    SKIP_TEST("产物未就绪");
  }
  const GetErrorStringFn off =
      OfficialSym<GetErrorStringFn>("cudnnGetErrorString");
  if (off == nullptr) {
    SKIP_TEST("官方改名副本未就绪");
  }
  // 未定义码：官方实测回 "CUDNN_UNKNOWN_STATUS"（非 NULL）—— 逐字节。
  for (int code : {1, 2, 999, 1999, 2020, 3999, 5999, 99999, -1}) {
    const char* prod_s = prod.get_error_string(code);
    const char* off_s = off(code);
    EXPECT_TRUE((prod_s == nullptr) == (off_s == nullptr));
    if (prod_s != nullptr && off_s != nullptr) {
      EXPECT_STR_EQ(prod_s, off_s);
    }
  }
}

TEST(CudnnErrorStringBehavior, GetPropertyValidTypesMatchOfficial) {
  const ProductApi prod = LoadProduct();
  if (!prod.Ready()) {
    SKIP_TEST("产物未就绪");
  }
  const GetPropertyFn off = OfficialSym<GetPropertyFn>("cudnnGetProperty");
  if (off == nullptr) {
    SKIP_TEST("官方改名副本未就绪");
  }
  for (int type : {0, 1, 2}) {
    int prod_value = kIntSentinel;
    int off_value = kIntSentinel;
    const int prod_rc = prod.get_property(type, &prod_value);
    const int off_rc = off(type, &off_value);
    EXPECT_EQ(prod_rc, off_rc);
    EXPECT_EQ(prod_value, off_value);
  }
  // 自洽断言：三分量解码 == cudnnGetVersion 的公开编码分解（我们的逻辑）。
  const size_t version = prod.get_version();
  int major = 0;
  int minor = 0;
  int patch = 0;
  EXPECT_EQ(prod.get_property(0, &major), kOcSuccess);
  EXPECT_EQ(prod.get_property(1, &minor), kOcSuccess);
  EXPECT_EQ(prod.get_property(2, &patch), kOcSuccess);
  EXPECT_EQ(major * 10000 + minor * 100 + patch,
            static_cast<int>(version));
}

TEST(CudnnErrorStringBehavior, GetPropertyInvalidAndNullMatchOfficial) {
  const ProductApi prod = LoadProduct();
  if (!prod.Ready()) {
    SKIP_TEST("产物未就绪");
  }
  const GetPropertyFn off = OfficialSym<GetPropertyFn>("cudnnGetProperty");
  if (off == nullptr) {
    SKIP_TEST("官方改名副本未就绪");
  }
  // 非法 type：rc 相等（官方实测 = 2000）且两侧出参哨兵都保持。
  for (int type : {3, -1, 999}) {
    int prod_value = kIntSentinel;
    int off_value = kIntSentinel;
    const int prod_rc = prod.get_property(type, &prod_value);
    const int off_rc = off(type, &off_value);
    EXPECT_EQ(prod_rc, off_rc);
    EXPECT_EQ(prod_value, kIntSentinel);
    EXPECT_EQ(off_value, kIntSentinel);
  }
  // NULL 出参：rc 相等。
  EXPECT_EQ(prod.get_property(0, nullptr), off(0, nullptr));
}

TEST(CudnnErrorStringBehavior, ObservationHooksCountLocalAnswers) {
  const ProductApi prod = LoadProduct();
  if (!prod.Ready()) {
    SKIP_TEST("产物未就绪");
  }
  using CountFn = unsigned long long (*)();
  using ResetFn = void (*)();
  void* handle = dlopen(prod.path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    SKIP_TEST("产物 dlopen 失败");
  }
  ResetFn reset = reinterpret_cast<ResetFn>(
      dlsym(handle, "opencuda_cudnn_errorstring_admit_reset_stats"));
  CountFn table_local = reinterpret_cast<CountFn>(
      dlsym(handle, "opencuda_cudnn_errorstring_local_count"));
  CountFn prop_local = reinterpret_cast<CountFn>(
      dlsym(handle, "opencuda_cudnn_getproperty_local_count"));
  if (reset == nullptr || table_local == nullptr || prop_local == nullptr) {
    SKIP_TEST("观测钩子缺失");
  }
  reset();
  EXPECT_EQ(table_local(), 0ULL);
  EXPECT_EQ(prop_local(), 0ULL);
  prod.get_error_string(0);
  int value = 0;
  prod.get_property(0, &value);
  prod.get_property(999, &value);  // 错误路径也计数（我们作答）
  EXPECT_EQ(table_local(), 1ULL);
  EXPECT_EQ(prop_local(), 2ULL);
  reset();
}

}  // namespace