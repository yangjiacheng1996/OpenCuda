// OpenCuda · 单元测试 · cuBLASLt 版本/状态/错误族（SA-0107 的 5 个新 T 符号）
//
// 任务：T-class1-localizable-subset · SA-0107
// 被测符号（src/libcudart/cublaslt/cublaslt_version_status.cc 的强实现）：
//   cublasLtGetVersion / cublasLtGetCudartVersion / cublasLtGetProperty
//   cublasLtGetStatusName / cublasLtGetStatusString
//
// ── 本文件测什么（验证矩阵 §三 #1/#2）────────────────────────────────────────
//
//   1. **产物绑定**（CublasLtVersionStatusProduct）：5 个符号在产物
//      libcublasLt.so.13 的 .dynsym 里必须是 STB_GLOBAL 强定义（不是弱桩）。
//   2. **行为比对**（CublasLtVersionStatusBehavior）：dlsym 产物的强实现，与
//      官方改名副本**同进程**比对 ——
//        * GetVersion / GetCudartVersion：返回值相等（grounding 的值 = 官方值）；
//        * GetProperty：合法 type 的 rc+value 相等；非法 type / NULL 出参的
//          rc 相等（=7）**且两侧出参哨兵都保持**（官方实测不写出参，
//          §9.2.1 第 5 条）；
//        * 状态名/串表：**逐字节**比对全部枚举值 + 空隙值 + 未定义值
//          （表内容一致性是硬断言 —— 验证矩阵 #2）；
//        * 自洽断言：GetProperty 三分量解码 == GetVersion 的公开编码分解
//          （v/10000、(v/100)%100、v%100 —— 我们的逻辑 vs 我们的另一个答案）。
//
// ── 硬规矩对照（§9.2.1）──────────────────────────────────────────────────────
//   * 第 5 条：失败路径出参用哨兵验证「两侧都不写」；
//   * 本批符号全部无状态（版本事实/常量表）→ 无自清理负担。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/** 下的强定义。本文件在 tests/ 下（不参与那个扫描），
// 但仍只用 // 行注释，保持一致。

#include <cublasLt.h>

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

using opencuda::cublas_test::kCublasLtSoname;
using opencuda::cublas_test::OfficialSymbol;
using opencuda::cublas_test::QueryDynamicSymbol;
using opencuda::cublas_test::RenamedCopyPath;
using opencuda::cublas_test::SymbolBinding;

// 官方裸函数指针类型（公开头 cublasLt.h → 与官方实现一致）。
using GetVersionFn = decltype(&::cublasLtGetVersion);
using GetCudartVersionFn = decltype(&::cublasLtGetCudartVersion);
using GetPropertyFn = decltype(&::cublasLtGetProperty);
using GetNameFn = decltype(&::cublasLtGetStatusName);
using GetStringFn = decltype(&::cublasLtGetStatusString);

const char* const kSymbols[] = {
    "cublasLtGetVersion",
    "cublasLtGetCudartVersion",
    "cublasLtGetProperty",
    "cublasLtGetStatusName",
    "cublasLtGetStatusString",
};

// 出参哨兵：失败路径若未写出参，哨兵保持（§9.2.1 第 5 条）。
constexpr int kIntSentinel = 0x5A5A5A5A;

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
  const std::string path = dir + "/libcublasLt.so.13";
  if (opencuda::common::FileExists(path)) {
    return path;
  }
  return std::string();
}

struct ProductApi {
  GetVersionFn get_version = nullptr;
  GetCudartVersionFn get_cudart_version = nullptr;
  GetPropertyFn get_property = nullptr;
  GetNameFn get_name = nullptr;
  GetStringFn get_string = nullptr;
  std::string path;

  bool Ready() const {
    return !path.empty() && get_version != nullptr &&
           get_cudart_version != nullptr && get_property != nullptr &&
           get_name != nullptr && get_string != nullptr;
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
  api.get_version =
      reinterpret_cast<GetVersionFn>(dlsym(handle, "cublasLtGetVersion"));
  api.get_cudart_version = reinterpret_cast<GetCudartVersionFn>(
      dlsym(handle, "cublasLtGetCudartVersion"));
  api.get_property =
      reinterpret_cast<GetPropertyFn>(dlsym(handle, "cublasLtGetProperty"));
  api.get_name =
      reinterpret_cast<GetNameFn>(dlsym(handle, "cublasLtGetStatusName"));
  api.get_string =
      reinterpret_cast<GetStringFn>(dlsym(handle, "cublasLtGetStatusString"));
  return api;
}

// ── 1. 产物绑定 ──────────────────────────────────────────────────────────────

TEST(CublasLtVersionStatusProduct, StrongDefinitionsInProduct) {
  const std::string product = PickProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到产物 libcublasLt.so.13（在可执行文件目录）");
  }
  for (const char* symbol : kSymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        QueryDynamicSymbol(product, symbol);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == SymbolBinding::kGlobal);
  }
}

// ── 2. 行为比对 ──────────────────────────────────────────────────────────────

TEST(CublasLtVersionStatusBehavior, VersionAndCudartVersionMatchOfficial) {
  const ProductApi prod = LoadProduct();
  if (!prod.Ready()) {
    SKIP_TEST("产物未就绪（找不到 libcublasLt.so.13 或符号缺失）");
  }
  const GetVersionFn off_version =
      OfficialSymbol<GetVersionFn>(kCublasLtSoname, "cublasLtGetVersion");
  const GetCudartVersionFn off_cudart =
      OfficialSymbol<GetCudartVersionFn>(kCublasLtSoname, "cublasLtGetCudartVersion");
  if (off_version == nullptr || off_cudart == nullptr) {
    SKIP_TEST("官方改名副本未就绪");
  }
  EXPECT_EQ(prod.get_version(), off_version());
  EXPECT_EQ(prod.get_cudart_version(), off_cudart());
}

TEST(CublasLtVersionStatusBehavior, GetPropertyValidTypesMatchOfficial) {
  const ProductApi prod = LoadProduct();
  if (!prod.Ready()) {
    SKIP_TEST("产物未就绪");
  }
  const GetPropertyFn off =
      OfficialSymbol<GetPropertyFn>(kCublasLtSoname, "cublasLtGetProperty");
  if (off == nullptr) {
    SKIP_TEST("官方改名副本未就绪");
  }
  for (int type : {0, 1, 2}) {
    int prod_value = kIntSentinel;
    int off_value = kIntSentinel;
    const cublasStatus_t prod_rc =
        prod.get_property(static_cast<libraryPropertyType>(type), &prod_value);
    const cublasStatus_t off_rc =
        off(static_cast<libraryPropertyType>(type), &off_value);
    EXPECT_EQ(static_cast<int>(prod_rc), static_cast<int>(off_rc));
    EXPECT_EQ(prod_value, off_value);
  }
  // 自洽断言：三分量解码 == GetVersion 的公开编码分解（我们的逻辑）。
  const size_t version = prod.get_version();
  int major = 0;
  int minor = 0;
  int patch = 0;
  EXPECT_EQ(static_cast<int>(prod.get_property(MAJOR_VERSION, &major)), 0);
  EXPECT_EQ(static_cast<int>(prod.get_property(MINOR_VERSION, &minor)), 0);
  EXPECT_EQ(static_cast<int>(prod.get_property(PATCH_LEVEL, &patch)), 0);
  EXPECT_EQ(major * 10000 + minor * 100 + patch,
            static_cast<int>(version));
}

TEST(CublasLtVersionStatusBehavior, GetPropertyInvalidAndNullMatchOfficial) {
  const ProductApi prod = LoadProduct();
  if (!prod.Ready()) {
    SKIP_TEST("产物未就绪");
  }
  const GetPropertyFn off =
      OfficialSymbol<GetPropertyFn>(kCublasLtSoname, "cublasLtGetProperty");
  if (off == nullptr) {
    SKIP_TEST("官方改名副本未就绪");
  }
  // 非法 type：rc 相等（官方实测 = 7）且两侧出参哨兵都保持（不写出参）。
  for (int type : {-1, 3, 999}) {
    int prod_value = kIntSentinel;
    int off_value = kIntSentinel;
    const cublasStatus_t prod_rc =
        prod.get_property(static_cast<libraryPropertyType>(type), &prod_value);
    const cublasStatus_t off_rc =
        off(static_cast<libraryPropertyType>(type), &off_value);
    EXPECT_EQ(static_cast<int>(prod_rc), static_cast<int>(off_rc));
    EXPECT_EQ(prod_value, kIntSentinel);
    EXPECT_EQ(off_value, kIntSentinel);
  }
  // NULL 出参：rc 相等。
  const cublasStatus_t prod_rc = prod.get_property(MAJOR_VERSION, nullptr);
  const cublasStatus_t off_rc = off(MAJOR_VERSION, nullptr);
  EXPECT_EQ(static_cast<int>(prod_rc), static_cast<int>(off_rc));
}

TEST(CublasLtVersionStatusBehavior, StatusNameAndStringTablesMatchOfficial) {
  const ProductApi prod = LoadProduct();
  if (!prod.Ready()) {
    SKIP_TEST("产物未就绪");
  }
  const GetNameFn off_name =
      OfficialSymbol<GetNameFn>(kCublasLtSoname, "cublasLtGetStatusName");
  const GetStringFn off_string =
      OfficialSymbol<GetStringFn>(kCublasLtSoname, "cublasLtGetStatusString");
  if (off_name == nullptr || off_string == nullptr) {
    SKIP_TEST("官方改名副本未就绪");
  }
  // 全部枚举值（公开头 cublas_api.h:89-100）+ 空隙值 + 未定义值 —— 逐字节。
  const int codes[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                       16, 17, 99, 999, -1};
  for (int code : codes) {
    const char* prod_n = prod.get_name(static_cast<cublasStatus_t>(code));
    const char* off_n = off_name(static_cast<cublasStatus_t>(code));
    const char* prod_s = prod.get_string(static_cast<cublasStatus_t>(code));
    const char* off_s = off_string(static_cast<cublasStatus_t>(code));
    // NULL 性一致 + 内容逐字节一致（官方实测未定义码回 "unrecognized status"）。
    EXPECT_TRUE((prod_n == nullptr) == (off_n == nullptr));
    if (prod_n != nullptr && off_n != nullptr) {
      EXPECT_STR_EQ(prod_n, off_n);
    }
    EXPECT_TRUE((prod_s == nullptr) == (off_s == nullptr));
    if (prod_s != nullptr && off_s != nullptr) {
      EXPECT_STR_EQ(prod_s, off_s);
    }
  }
}

TEST(CublasLtVersionStatusBehavior, ObservationHooksCountLocalAnswers) {
  const ProductApi prod = LoadProduct();
  if (!prod.Ready()) {
    SKIP_TEST("产物未就绪");
  }
  using CountFn = unsigned long long (*)();
  using ResetFn = void (*)();
  auto* handle = dlopen(prod.path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    SKIP_TEST("产物 dlopen 失败");
  }
  ResetFn reset = reinterpret_cast<ResetFn>(
      dlsym(handle, "opencuda_cublaslt_versionstat_admit_reset_stats"));
  CountFn local = reinterpret_cast<CountFn>(
      dlsym(handle, "opencuda_cublaslt_versionstat_local_count"));
  CountFn table_local = reinterpret_cast<CountFn>(
      dlsym(handle, "opencuda_cublaslt_versionstat_table_local_count"));
  if (reset == nullptr || local == nullptr || table_local == nullptr) {
    SKIP_TEST("观测钩子缺失");
  }
  reset();
  EXPECT_EQ(local(), 0ULL);
  EXPECT_EQ(table_local(), 0ULL);
  prod.get_version();
  prod.get_name(CUBLAS_STATUS_SUCCESS);
  EXPECT_EQ(local(), 1ULL);
  EXPECT_EQ(table_local(), 1ULL);
  reset();
}

}  // namespace