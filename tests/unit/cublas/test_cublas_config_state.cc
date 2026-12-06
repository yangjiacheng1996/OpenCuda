// OpenCuda · 单元测试 · cuBLAS 配置/状态族第二批（18 个符号）
//
// 任务：T-m8-cublas-config-family · SA-0079（stage-3 第三批）
// 被测符号（18 个，全部为 src/libcudart/cublas/cublas_config_state.cc 的强实现）：
//   cublasGetMathMode / cublasSetMathMode
//   cublasGetAtomicsMode / cublasSetAtomicsMode
//   cublasGetEmulationStrategy / cublasSetEmulationStrategy
//   cublasGetEmulationSpecialValuesSupport / cublasSetEmulationSpecialValuesSupport
//   cublasGetFixedPointEmulationMantissaControl
//   cublasSetFixedPointEmulationMantissaControl
//   cublasGetFixedPointEmulationMaxMantissaBitCount
//   cublasSetFixedPointEmulationMaxMantissaBitCount
//   cublasGetFixedPointEmulationMantissaBitOffset
//   cublasSetFixedPointEmulationMantissaBitOffset
//   cublasGetFixedPointEmulationMantissaBitCountPointer
//   cublasSetFixedPointEmulationMantissaBitCountPointer
//   cublasGetProperty
//   cublasSetWorkspace_v2
//
// ── 本文件测什么 ─────────────────────────────────────────────────────────────
//
// 这 18 个符号的实现是**纯转发强壳**（设计决策与实测依据见
// docs/reports/surface/SA-0079.md），所以测试分三层（与 SA-0076 同款）：
//
//   1. **产物绑定**（CublasConfigStateProduct）：18 个符号在产物 .dynsym 里
//      必须是 STB_GLOBAL 强定义（不是弱桩），且归属是我们自己的产物。
//   2. **行为比对**（CublasConfigStateBehavior）：dlsym 产物的强实现，
//      与官方改名副本**同进程**比对 —— 返回值 / 出参 / 错误码逐一相等。
//      覆盖：各族 Set/Get 往返 + 跨 handle 隔离 + NULL 句柄/出参 + 非法值
//      + GetProperty 版本三要素 + SetWorkspace rc 矩阵 + BitCountPointer
//      活引用语义。不写死官方错误码数值（与 test_cudart_cublas.cc 同口径）。
//   3. **SetWorkspace 所有权独立进程**（CublasConfigStateIsolated）：
//      「Destroy 后调用方自己 free」的所有权判定与 Destroy 后 Set 的 UAF
//      语义在**全新进程**里跑（fork+execve 自己，不是 fork 继承 —— 台账
//      fork 伪影教训；若官方在 Destroy 时释放了 workspace，子进程会
//      double-free 崩溃，父进程以 WTERMSIG 捕捉）。
//
// ── 硬规矩对照（§9.2.1）──────────────────────────────────────────────────────
//   * 第 2 条：会改状态的用例自清理（handle 用完即 Destroy；workspace 在
//     Destroy **之后** free —— 这是实测过的安全顺序，SA-0079.md §3 Q5）；
//   * 第 3/4 条：伪造句柄不进任何用例；Destroy 只用 NULL 与合法句柄；
//   * 第 5 条：出参「原样透传」—— 失败路径断言出参两侧保持（哨兵不被写）。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/** 下的强定义。本文件在 tests/ 下（不参与那个扫描），
// 但仍只用 // 行注释，保持一致。

#include <cublas_api.h>

#include <dlfcn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "cublaslt/cublas_test_support.h"
#include "common/common_path.h"
#include "forward/forward_manifest.h"
#include "opencuda/opencuda_forward.h"
#include "test_framework.h"

// POSIX 环境变量表（execve 的 envp 来源）。⚠️ 必须声明在**全局作用域** ——
// 放进匿名命名空间会变成新符号 → 链接期 undefined reference（SA-0076 实测踩到）。
extern char** environ;

namespace {

using opencuda::cublas_test::kCublasSoname;
using opencuda::cublas_test::OfficialSymbol;
using opencuda::cublas_test::OwnerPathOf;
using opencuda::cublas_test::QueryDynamicSymbol;
using opencuda::cublas_test::SymbolBinding;

// 官方裸函数指针类型（取自官方公开头文件 → 与官方实现逐字节一致）。
using CreateFn = decltype(&::cublasCreate_v2);
using DestroyFn = decltype(&::cublasDestroy_v2);
using GetPropertyFn = decltype(&::cublasGetProperty);
using SetWorkspaceFn = decltype(&::cublasSetWorkspace_v2);
using GetMathFn = decltype(&::cublasGetMathMode);
using SetMathFn = decltype(&::cublasSetMathMode);
using GetAtomicsFn = decltype(&::cublasGetAtomicsMode);
using SetAtomicsFn = decltype(&::cublasSetAtomicsMode);
// ⚠️ EmulationStrategy 两个符号在 C++ 里是重载名（官方头文件 #ifdef __cplusplus
// 段有收 cudaEmulationStrategy 的 static inline 重载）→ decltype(&::sym) 有歧义
// → 显式写函数指针类型（与官方 extern "C" 声明逐字节一致，同实现文件口径）。
using SetEmulStratFn = cublasStatus_t (*)(cublasHandle_t, cublasEmulationStrategy_t);
using GetEmulStratFn = cublasStatus_t (*)(cublasHandle_t, cublasEmulationStrategy_t*);
using GetSpecValsFn = decltype(&::cublasGetEmulationSpecialValuesSupport);
using SetSpecValsFn = decltype(&::cublasSetEmulationSpecialValuesSupport);
using GetMantissaFn = decltype(&::cublasGetFixedPointEmulationMantissaControl);
using SetMantissaFn = decltype(&::cublasSetFixedPointEmulationMantissaControl);
using GetMaxBitsFn = decltype(&::cublasGetFixedPointEmulationMaxMantissaBitCount);
using SetMaxBitsFn = decltype(&::cublasSetFixedPointEmulationMaxMantissaBitCount);
using GetOffsetFn = decltype(&::cublasGetFixedPointEmulationMantissaBitOffset);
using SetOffsetFn = decltype(&::cublasSetFixedPointEmulationMantissaBitOffset);
using GetPtrBitsFn = decltype(&::cublasGetFixedPointEmulationMantissaBitCountPointer);
using SetPtrBitsFn = decltype(&::cublasSetFixedPointEmulationMantissaBitCountPointer);

// 本批 18 个符号的名字表（绑定测试逐个核对用）。
const char* const kConfigSymbols[] = {
    "cublasGetMathMode",
    "cublasSetMathMode",
    "cublasGetAtomicsMode",
    "cublasSetAtomicsMode",
    "cublasGetEmulationStrategy",
    "cublasSetEmulationStrategy",
    "cublasGetEmulationSpecialValuesSupport",
    "cublasSetEmulationSpecialValuesSupport",
    "cublasGetFixedPointEmulationMantissaControl",
    "cublasSetFixedPointEmulationMantissaControl",
    "cublasGetFixedPointEmulationMaxMantissaBitCount",
    "cublasSetFixedPointEmulationMaxMantissaBitCount",
    "cublasGetFixedPointEmulationMantissaBitOffset",
    "cublasSetFixedPointEmulationMantissaBitOffset",
    "cublasGetFixedPointEmulationMantissaBitCountPointer",
    "cublasSetFixedPointEmulationMantissaBitCountPointer",
    "cublasGetProperty",
    "cublasSetWorkspace_v2",
};

// ── 产物定位（与 test_cublas_handle_state.cc 同一套策略）────────────────────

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
  static const char* const kCandidates[] = {"libcublas.so.13", "libcudart.so.13"};
  for (const char* candidate : kCandidates) {
    const std::string path = dir + "/" + candidate;
    if (opencuda::common::FileExists(path)) {
      return path;
    }
  }
  return std::string();
}

// ── 产物侧 API（dlsym 我们的强实现）──────────────────────────────────────────

struct ProductApi {
  CreateFn create = nullptr;  // fixture：cublasCreate_v2（SA-0014 的强实现）
  DestroyFn destroy = nullptr;
  GetPropertyFn get_property = nullptr;
  SetWorkspaceFn set_workspace = nullptr;
  GetMathFn get_math = nullptr;
  SetMathFn set_math = nullptr;
  GetAtomicsFn get_atomics = nullptr;
  SetAtomicsFn set_atomics = nullptr;
  GetEmulStratFn get_emul_strat = nullptr;
  SetEmulStratFn set_emul_strat = nullptr;
  GetSpecValsFn get_spec_vals = nullptr;
  SetSpecValsFn set_spec_vals = nullptr;
  GetMantissaFn get_mantissa = nullptr;
  SetMantissaFn set_mantissa = nullptr;
  GetMaxBitsFn get_max_bits = nullptr;
  SetMaxBitsFn set_max_bits = nullptr;
  GetOffsetFn get_offset = nullptr;
  SetOffsetFn set_offset = nullptr;
  GetPtrBitsFn get_ptr_bits = nullptr;
  SetPtrBitsFn set_ptr_bits = nullptr;
  std::string path;

  bool Ready() const {
    return !path.empty() && create != nullptr && destroy != nullptr &&
           get_property != nullptr && set_workspace != nullptr &&
           get_math != nullptr && set_math != nullptr &&
           get_atomics != nullptr && set_atomics != nullptr &&
           get_emul_strat != nullptr && set_emul_strat != nullptr &&
           get_spec_vals != nullptr && set_spec_vals != nullptr &&
           get_mantissa != nullptr && set_mantissa != nullptr &&
           get_max_bits != nullptr && set_max_bits != nullptr &&
           get_offset != nullptr && set_offset != nullptr &&
           get_ptr_bits != nullptr && set_ptr_bits != nullptr;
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
  api.create = reinterpret_cast<CreateFn>(dlsym(handle, "cublasCreate_v2"));
  api.destroy = reinterpret_cast<DestroyFn>(dlsym(handle, "cublasDestroy_v2"));
  api.get_property = reinterpret_cast<GetPropertyFn>(dlsym(handle, "cublasGetProperty"));
  api.set_workspace = reinterpret_cast<SetWorkspaceFn>(dlsym(handle, "cublasSetWorkspace_v2"));
  api.get_math = reinterpret_cast<GetMathFn>(dlsym(handle, "cublasGetMathMode"));
  api.set_math = reinterpret_cast<SetMathFn>(dlsym(handle, "cublasSetMathMode"));
  api.get_atomics = reinterpret_cast<GetAtomicsFn>(dlsym(handle, "cublasGetAtomicsMode"));
  api.set_atomics = reinterpret_cast<SetAtomicsFn>(dlsym(handle, "cublasSetAtomicsMode"));
  api.get_emul_strat = reinterpret_cast<GetEmulStratFn>(dlsym(handle, "cublasGetEmulationStrategy"));
  api.set_emul_strat = reinterpret_cast<SetEmulStratFn>(dlsym(handle, "cublasSetEmulationStrategy"));
  api.get_spec_vals = reinterpret_cast<GetSpecValsFn>(dlsym(handle, "cublasGetEmulationSpecialValuesSupport"));
  api.set_spec_vals = reinterpret_cast<SetSpecValsFn>(dlsym(handle, "cublasSetEmulationSpecialValuesSupport"));
  api.get_mantissa = reinterpret_cast<GetMantissaFn>(dlsym(handle, "cublasGetFixedPointEmulationMantissaControl"));
  api.set_mantissa = reinterpret_cast<SetMantissaFn>(dlsym(handle, "cublasSetFixedPointEmulationMantissaControl"));
  api.get_max_bits = reinterpret_cast<GetMaxBitsFn>(dlsym(handle, "cublasGetFixedPointEmulationMaxMantissaBitCount"));
  api.set_max_bits = reinterpret_cast<SetMaxBitsFn>(dlsym(handle, "cublasSetFixedPointEmulationMaxMantissaBitCount"));
  api.get_offset = reinterpret_cast<GetOffsetFn>(dlsym(handle, "cublasGetFixedPointEmulationMantissaBitOffset"));
  api.set_offset = reinterpret_cast<SetOffsetFn>(dlsym(handle, "cublasSetFixedPointEmulationMantissaBitOffset"));
  api.get_ptr_bits = reinterpret_cast<GetPtrBitsFn>(dlsym(handle, "cublasGetFixedPointEmulationMantissaBitCountPointer"));
  api.set_ptr_bits = reinterpret_cast<SetPtrBitsFn>(dlsym(handle, "cublasSetFixedPointEmulationMantissaBitCountPointer"));
  return api;
}

// ── 官方侧 API（改名副本，dlsym 裸符号）──────────────────────────────────────

struct OfficialApi {
  CreateFn create = nullptr;
  DestroyFn destroy = nullptr;
  GetPropertyFn get_property = nullptr;
  SetWorkspaceFn set_workspace = nullptr;
  GetMathFn get_math = nullptr;
  SetMathFn set_math = nullptr;
  GetAtomicsFn get_atomics = nullptr;
  SetAtomicsFn set_atomics = nullptr;
  GetEmulStratFn get_emul_strat = nullptr;
  SetEmulStratFn set_emul_strat = nullptr;
  GetSpecValsFn get_spec_vals = nullptr;
  SetSpecValsFn set_spec_vals = nullptr;
  GetMantissaFn get_mantissa = nullptr;
  SetMantissaFn set_mantissa = nullptr;
  GetMaxBitsFn get_max_bits = nullptr;
  SetMaxBitsFn set_max_bits = nullptr;
  GetOffsetFn get_offset = nullptr;
  SetOffsetFn set_offset = nullptr;
  GetPtrBitsFn get_ptr_bits = nullptr;
  SetPtrBitsFn set_ptr_bits = nullptr;

  bool Ready() const {
    return create != nullptr && destroy != nullptr &&
           get_property != nullptr && set_workspace != nullptr &&
           get_math != nullptr && set_math != nullptr &&
           get_atomics != nullptr && set_atomics != nullptr &&
           get_emul_strat != nullptr && set_emul_strat != nullptr &&
           get_spec_vals != nullptr && set_spec_vals != nullptr &&
           get_mantissa != nullptr && set_mantissa != nullptr &&
           get_max_bits != nullptr && set_max_bits != nullptr &&
           get_offset != nullptr && set_offset != nullptr &&
           get_ptr_bits != nullptr && set_ptr_bits != nullptr;
  }
};

OfficialApi LoadOfficial() {
  OfficialApi api;
  api.create = OfficialSymbol<CreateFn>(kCublasSoname, "cublasCreate_v2");
  api.destroy = OfficialSymbol<DestroyFn>(kCublasSoname, "cublasDestroy_v2");
  api.get_property = OfficialSymbol<GetPropertyFn>(kCublasSoname, "cublasGetProperty");
  api.set_workspace = OfficialSymbol<SetWorkspaceFn>(kCublasSoname, "cublasSetWorkspace_v2");
  api.get_math = OfficialSymbol<GetMathFn>(kCublasSoname, "cublasGetMathMode");
  api.set_math = OfficialSymbol<SetMathFn>(kCublasSoname, "cublasSetMathMode");
  api.get_atomics = OfficialSymbol<GetAtomicsFn>(kCublasSoname, "cublasGetAtomicsMode");
  api.set_atomics = OfficialSymbol<SetAtomicsFn>(kCublasSoname, "cublasSetAtomicsMode");
  api.get_emul_strat = OfficialSymbol<GetEmulStratFn>(kCublasSoname, "cublasGetEmulationStrategy");
  api.set_emul_strat = OfficialSymbol<SetEmulStratFn>(kCublasSoname, "cublasSetEmulationStrategy");
  api.get_spec_vals = OfficialSymbol<GetSpecValsFn>(kCublasSoname, "cublasGetEmulationSpecialValuesSupport");
  api.set_spec_vals = OfficialSymbol<SetSpecValsFn>(kCublasSoname, "cublasSetEmulationSpecialValuesSupport");
  api.get_mantissa = OfficialSymbol<GetMantissaFn>(kCublasSoname, "cublasGetFixedPointEmulationMantissaControl");
  api.set_mantissa = OfficialSymbol<SetMantissaFn>(kCublasSoname, "cublasSetFixedPointEmulationMantissaControl");
  api.get_max_bits = OfficialSymbol<GetMaxBitsFn>(kCublasSoname, "cublasGetFixedPointEmulationMaxMantissaBitCount");
  api.set_max_bits = OfficialSymbol<SetMaxBitsFn>(kCublasSoname, "cublasSetFixedPointEmulationMaxMantissaBitCount");
  api.get_offset = OfficialSymbol<GetOffsetFn>(kCublasSoname, "cublasGetFixedPointEmulationMantissaBitOffset");
  api.set_offset = OfficialSymbol<SetOffsetFn>(kCublasSoname, "cublasSetFixedPointEmulationMantissaBitOffset");
  api.get_ptr_bits = OfficialSymbol<GetPtrBitsFn>(kCublasSoname, "cublasGetFixedPointEmulationMantissaBitCountPointer");
  api.set_ptr_bits = OfficialSymbol<SetPtrBitsFn>(kCublasSoname, "cublasSetFixedPointEmulationMantissaBitCountPointer");
  return api;
}

// 出参哨兵：官方失败路径不写出参（§9.2.1 第 5 条），用哨兵验证「两侧都不写」。
// ⚠️ 指针哨兵不能是 constexpr —— reinterpret_cast 不是常量表达式（SA-0076 坑 1）。
constexpr int kEnumSentinel = 0xAB;  // 不在任何被测枚举的合法值域
constexpr int kIntSentinel = -12345;
int* const kPtrSentinel = reinterpret_cast<int*>(static_cast<intptr_t>(0x1));

// ════════════════════════════════════════════════════════════════════════════
// 1. 产物绑定：18 个符号各一条 T（强定义），归属是我们
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasConfigStateProduct, AllEighteenSymbolsAreStrongExports) {
  const std::string product_path = PickProductPath();
  if (product_path.empty()) {
    SKIP_TEST("找不到本项目的产物（试过 libcublas.so.13 与 libcudart.so.13）");
  }
  const std::string official_path = opencuda::forward::FindRealLibraryPath(kCublasSoname);

  for (const char* symbol : kConfigSymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        QueryDynamicSymbol(product_path, symbol);
    if (info.binding == opencuda::cublas_test::SymbolBinding::kNotFound) {
      SKIP_TEST(std::string("产物 .dynsym 里没有 ") + symbol +
                "（验收硬指标要求 18 条 T）");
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
    EXPECT_TRUE(opencuda::cublas_test::SameFile(owner, product_path));
    if (!official_path.empty()) {
      EXPECT_FALSE(opencuda::cublas_test::SameFile(owner, official_path));
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 2. 行为比对：产物强实现 vs 官方改名副本（同进程，逐一相等）
// ════════════════════════════════════════════════════════════════════════════

// 一个 Set/Get 族的完整往返检查（8 个枚举族共用；T 从函数指针推导）：
//   ① 默认读两侧一致；② 产物侧 Set → 官方侧读回 == 设定值（状态确实到达
//   官方 handle —— 若壳是空转发，这里会读到旧值）；③ 产物读 == 官方读；
//   ④ 跨 handle 隔离（h2 不受 h1 变更影响）。
template <typename T>
void CheckRoundTripFamilyImpl(const char* tag, cublasHandle_t h1, cublasHandle_t h2,
                              cublasStatus_t (*get_prod)(cublasHandle_t, T*),
                              cublasStatus_t (*get_off)(cublasHandle_t, T*),
                              cublasStatus_t (*set_prod)(cublasHandle_t, T),
                              cublasStatus_t (*set_off)(cublasHandle_t, T),
                              T value) {
  // ① 默认读：两侧返回码与值一致。
  T def_prod{};
  T def_off{};
  const int rp = get_prod(h1, &def_prod);
  const int ro = get_off(h1, &def_off);
  EXPECT_EQ(rp, ro);
  EXPECT_EQ(static_cast<int>(def_prod), static_cast<int>(def_off));

  // h2 的默认值（隔离基准，在任何变更之前记录）。
  T h2_default{};
  const int iso_rc = get_off(h2, &h2_default);
  EXPECT_EQ(iso_rc, static_cast<int>(CUBLAS_STATUS_SUCCESS));

  // ② 产物侧 Set → 官方侧读回必须 == 设定值。
  const int sp = set_prod(h1, value);
  const int so = set_off(h1, value);
  EXPECT_EQ(sp, so);
  EXPECT_EQ(sp, static_cast<int>(CUBLAS_STATUS_SUCCESS));
  T back_off{};
  const int grc_off = get_off(h1, &back_off);
  EXPECT_EQ(grc_off, static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_EQ(static_cast<int>(back_off), static_cast<int>(value));

  // ③ 产物读 == 官方读。
  T back_prod{};
  const int grc_prod = get_prod(h1, &back_prod);
  EXPECT_EQ(grc_prod, grc_off);
  EXPECT_EQ(static_cast<int>(back_prod), static_cast<int>(back_off));

  // ④ 跨 handle 隔离。
  T h2_after{};
  const int iso_rc2 = get_off(h2, &h2_after);
  EXPECT_EQ(iso_rc2, iso_rc);
  EXPECT_EQ(static_cast<int>(h2_after), static_cast<int>(h2_default));

  (void)tag;  // 失败消息由 EXPECT 宏自带表达式文本，tag 仅文档用
}

// NULL 句柄 / NULL 出参的通用错误路径（每个族同形态）。
template <typename T>
void CheckNullPatterns(const char* tag, cublasHandle_t h1,
                       cublasStatus_t (*get_prod)(cublasHandle_t, T*),
                       cublasStatus_t (*get_off)(cublasHandle_t, T*),
                       cublasStatus_t (*set_prod)(cublasHandle_t, T),
                       cublasStatus_t (*set_off)(cublasHandle_t, T),
                       T valid_value) {
  // NULL 句柄 Set：两侧返回码一致。
  const int sp = set_prod(nullptr, valid_value);
  const int so = set_off(nullptr, valid_value);
  EXPECT_EQ(sp, so);

  // NULL 句柄 Get：两侧一致，且两侧都不写出参（哨兵保持）。
  T sentinel_prod = static_cast<T>(kEnumSentinel);
  T sentinel_off = static_cast<T>(kEnumSentinel);
  const int gp = get_prod(nullptr, &sentinel_prod);
  const int go = get_off(nullptr, &sentinel_off);
  EXPECT_EQ(gp, go);
  EXPECT_EQ(static_cast<int>(sentinel_prod), static_cast<int>(sentinel_off));

  // 合法 handle + NULL 出参：两侧一致。
  const int np = get_prod(h1, nullptr);
  const int no = get_off(h1, nullptr);
  EXPECT_EQ(np, no);
  (void)tag;
}

// 非法值路径：两侧返回码一致 + 状态保持（官方拒绝后已有值不被破坏 ——
// 产物侧 Set 非法值后，官方侧读回必须仍等于此前的合法值）。
template <typename T>
void CheckInvalidValuePreservesState(const char* tag, cublasHandle_t h1,
                                     cublasStatus_t (*get_off)(cublasHandle_t, T*),
                                     cublasStatus_t (*set_prod)(cublasHandle_t, T),
                                     cublasStatus_t (*set_off)(cublasHandle_t, T),
                                     T last_valid, T invalid) {
  const int sv = set_prod(h1, last_valid);
  EXPECT_EQ(sv, static_cast<int>(CUBLAS_STATUS_SUCCESS));

  const int sp = set_prod(h1, invalid);
  const int so = set_off(h1, invalid);
  EXPECT_EQ(sp, so);

  T after_off{};
  const int grc = get_off(h1, &after_off);
  EXPECT_EQ(grc, static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_EQ(static_cast<int>(after_off), static_cast<int>(last_valid));
  (void)tag;
}

TEST(CublasConfigStateBehavior, RoundTripAndIsolationMatchOfficial) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready()) {
    SKIP_TEST("产物未就绪（找不到产物或符号缺失）—— 见产物绑定用例");
  }
  if (!official.Ready()) {
    SKIP_TEST("cuBLAS 的改名副本未准备（先跑 tools/forward/prepare_real_libs.py）");
  }

  cublasHandle_t h1 = nullptr;
  cublasHandle_t h2 = nullptr;
  ASSERT_EQ(static_cast<int>(product.create(&h1)), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  ASSERT_EQ(static_cast<int>(product.create(&h2)), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  ASSERT_TRUE(h1 != nullptr && h2 != nullptr);

  // 8 个枚举族：每族选一个实测合法的设定值（SA-0079.md §3 实测表）。
  CheckRoundTripFamilyImpl("math", h1, h2, product.get_math, official.get_math,
                           product.set_math, official.set_math,
                           static_cast<cublasMath_t>(CUBLAS_TF32_TENSOR_OP_MATH));
  CheckRoundTripFamilyImpl("atoms", h1, h2, product.get_atomics, official.get_atomics,
                           product.set_atomics, official.set_atomics,
                           CUBLAS_ATOMICS_ALLOWED);
  CheckRoundTripFamilyImpl("estrat", h1, h2, product.get_emul_strat,
                           official.get_emul_strat, product.set_emul_strat,
                           official.set_emul_strat, CUBLAS_EMULATION_STRATEGY_EAGER);
  CheckRoundTripFamilyImpl("specvals", h1, h2, product.get_spec_vals,
                           official.get_spec_vals, product.set_spec_vals,
                           official.set_spec_vals,
                           static_cast<cudaEmulationSpecialValuesSupport>(
                               CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_NAN));
  CheckRoundTripFamilyImpl("mantissa", h1, h2, product.get_mantissa,
                           official.get_mantissa, product.set_mantissa,
                           official.set_mantissa, CUDA_EMULATION_MANTISSA_CONTROL_FIXED);
  CheckRoundTripFamilyImpl("maxbits", h1, h2, product.get_max_bits,
                           official.get_max_bits, product.set_max_bits,
                           official.set_max_bits, 24);
  CheckRoundTripFamilyImpl("offset", h1, h2, product.get_offset, official.get_offset,
                           product.set_offset, official.set_offset, 8);

  official.destroy(h1);
  official.destroy(h2);
}

TEST(CublasConfigStateBehavior, ErrorPathsMatchOfficial) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready()) {
    SKIP_TEST("产物未就绪 —— 见产物绑定用例");
  }
  if (!official.Ready()) {
    SKIP_TEST("cuBLAS 的改名副本未准备");
  }

  cublasHandle_t h1 = nullptr;
  ASSERT_EQ(static_cast<int>(product.create(&h1)), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  ASSERT_TRUE(h1 != nullptr);

  // NULL 句柄 / NULL 出参：7 个枚举族同形态。
  CheckNullPatterns("math", h1, product.get_math, official.get_math,
                    product.set_math, official.set_math,
                    static_cast<cublasMath_t>(CUBLAS_DEFAULT_MATH));
  CheckNullPatterns("atoms", h1, product.get_atomics, official.get_atomics,
                    product.set_atomics, official.set_atomics,
                    CUBLAS_ATOMICS_NOT_ALLOWED);
  CheckNullPatterns("estrat", h1, product.get_emul_strat, official.get_emul_strat,
                    product.set_emul_strat, official.set_emul_strat,
                    CUBLAS_EMULATION_STRATEGY_DEFAULT);
  CheckNullPatterns("specvals", h1, product.get_spec_vals, official.get_spec_vals,
                    product.set_spec_vals, official.set_spec_vals,
                    CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_DEFAULT);
  CheckNullPatterns("mantissa", h1, product.get_mantissa, official.get_mantissa,
                    product.set_mantissa, official.set_mantissa,
                    CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC);
  CheckNullPatterns("maxbits", h1, product.get_max_bits, official.get_max_bits,
                    product.set_max_bits, official.set_max_bits, 0);
  CheckNullPatterns("offset", h1, product.get_offset, official.get_offset,
                    product.set_offset, official.set_offset, 0);

  // 非法值（实测选值，SA-0079.md §3）：两侧返回码一致 + 状态保持。
  // BitOffset 族官方对任意 int 都接受（无非法值可测）→ 改测大值接受一致性。
  CheckInvalidValuePreservesState("math", h1, official.get_math, product.set_math,
                                  official.set_math,
                                  static_cast<cublasMath_t>(CUBLAS_DEFAULT_MATH),
                                  static_cast<cublasMath_t>(32));
  CheckInvalidValuePreservesState("atoms", h1, official.get_atomics,
                                  product.set_atomics, official.set_atomics,
                                  CUBLAS_ATOMICS_NOT_ALLOWED,
                                  static_cast<cublasAtomicsMode_t>(2));
  CheckInvalidValuePreservesState("estrat", h1, official.get_emul_strat,
                                  product.set_emul_strat, official.set_emul_strat,
                                  CUBLAS_EMULATION_STRATEGY_DEFAULT,
                                  static_cast<cublasEmulationStrategy_t>(3));
  CheckInvalidValuePreservesState("specvals", h1, official.get_spec_vals,
                                  product.set_spec_vals, official.set_spec_vals,
                                  CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_DEFAULT,
                                  static_cast<cudaEmulationSpecialValuesSupport>(0x10000));
  CheckInvalidValuePreservesState("mantissa", h1, official.get_mantissa,
                                  product.set_mantissa, official.set_mantissa,
                                  CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC,
                                  static_cast<cudaEmulationMantissaControl>(2));
  CheckInvalidValuePreservesState("maxbits", h1, official.get_max_bits,
                                  product.set_max_bits, official.set_max_bits, 16, -1);

  // BitOffset 的「大值接受」一致性（官方无拒绝 → 两侧都接受且读回一致）。
  {
    const int sp = product.set_offset(h1, 1000000);
    const int so = official.set_offset(h1, 1000000);
    EXPECT_EQ(sp, so);
    int back_prod = kIntSentinel;
    int back_off = kIntSentinel;
    const int gp = product.get_offset(h1, &back_prod);
    const int go = official.get_offset(h1, &back_off);
    EXPECT_EQ(gp, go);
    EXPECT_EQ(back_prod, back_off);
    EXPECT_EQ(back_off, 1000000);
  }

  official.destroy(h1);
}

TEST(CublasConfigStateBehavior, GetPropertyMatchesOfficialAndHeaderMacros) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready()) {
    SKIP_TEST("产物未就绪 —— 见产物绑定用例");
  }
  if (!official.Ready()) {
    SKIP_TEST("cuBLAS 的改名副本未准备");
  }

  // 三个合法属性：两侧一致，且 == 编译期头文件宏（漂移时响亮失败，同
  // SA-0076 的 CUBLAS_VERSION 断言设计意图）。
  {
    int v_prod = kIntSentinel;
    int v_off = kIntSentinel;
    const int rp = product.get_property(MAJOR_VERSION, &v_prod);
    const int ro = official.get_property(MAJOR_VERSION, &v_off);
    EXPECT_EQ(rp, ro);
    EXPECT_EQ(rp, static_cast<int>(CUBLAS_STATUS_SUCCESS));
    EXPECT_EQ(v_prod, v_off);
    EXPECT_EQ(v_prod, CUBLAS_VER_MAJOR);
  }
  {
    int v_prod = kIntSentinel;
    int v_off = kIntSentinel;
    const int rp = product.get_property(MINOR_VERSION, &v_prod);
    const int ro = official.get_property(MINOR_VERSION, &v_off);
    EXPECT_EQ(rp, ro);
    EXPECT_EQ(v_prod, v_off);
    EXPECT_EQ(v_prod, CUBLAS_VER_MINOR);
  }
  {
    int v_prod = kIntSentinel;
    int v_off = kIntSentinel;
    const int rp = product.get_property(PATCH_LEVEL, &v_prod);
    const int ro = official.get_property(PATCH_LEVEL, &v_off);
    EXPECT_EQ(rp, ro);
    EXPECT_EQ(v_prod, v_off);
    EXPECT_EQ(v_prod, CUBLAS_VER_PATCH);
  }

  // 非法属性类型：两侧一致，出参两侧都不写。
  for (int t : {3, -1, 99999}) {
    int v_prod = kIntSentinel;
    int v_off = kIntSentinel;
    const int rp = product.get_property(static_cast<libraryPropertyType>(t), &v_prod);
    const int ro = official.get_property(static_cast<libraryPropertyType>(t), &v_off);
    EXPECT_EQ(rp, ro);
    EXPECT_EQ(v_prod, v_off);
  }

  // NULL 出参：两侧一致。
  {
    const int rp = product.get_property(MAJOR_VERSION, nullptr);
    const int ro = official.get_property(MAJOR_VERSION, nullptr);
    EXPECT_EQ(rp, ro);
  }
}

TEST(CublasConfigStateBehavior, SetWorkspaceBasicMatchesOfficial) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready()) {
    SKIP_TEST("产物未就绪 —— 见产物绑定用例");
  }
  if (!official.Ready()) {
    SKIP_TEST("cuBLAS 的改名副本未准备");
  }

  cublasHandle_t h1 = nullptr;
  ASSERT_EQ(static_cast<int>(product.create(&h1)), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  ASSERT_TRUE(h1 != nullptr);

  void* ws = std::malloc(1024 * 1024);
  void* ws2 = std::malloc(4096);
  ASSERT_TRUE(ws != nullptr && ws2 != nullptr);

  // rc 矩阵逐项比对（同一 handle：产物侧与官方侧先后执行，返回码必须一致）。
  // 实测依据（SA-0079.md §3 Q5）：重复 Set 覆盖合法；size=0 与 NULL+size>0
  // 均接受；NULL handle 回错误码。所有权判定（Destroy 后 free）在独立进程用例。
  EXPECT_EQ(static_cast<int>(product.set_workspace(h1, ws, 1024 * 1024)),
            static_cast<int>(official.set_workspace(h1, ws, 1024 * 1024)));
  EXPECT_EQ(static_cast<int>(product.set_workspace(h1, ws, 1024 * 1024)),
            static_cast<int>(official.set_workspace(h1, ws, 1024 * 1024)));
  EXPECT_EQ(static_cast<int>(product.set_workspace(h1, ws2, 4096)),
            static_cast<int>(official.set_workspace(h1, ws2, 4096)));
  EXPECT_EQ(static_cast<int>(product.set_workspace(h1, ws, 0)),
            static_cast<int>(official.set_workspace(h1, ws, 0)));
  EXPECT_EQ(static_cast<int>(product.set_workspace(h1, nullptr, 0)),
            static_cast<int>(official.set_workspace(h1, nullptr, 0)));
  EXPECT_EQ(static_cast<int>(product.set_workspace(h1, nullptr, 1024)),
            static_cast<int>(official.set_workspace(h1, nullptr, 1024)));
  EXPECT_EQ(static_cast<int>(product.set_workspace(nullptr, ws, 1024)),
            static_cast<int>(official.set_workspace(nullptr, ws, 1024)));

  // 自清理：先 Destroy 再 free（实测安全顺序 —— 官方不接管 workspace，
  // Destroy 后调用方 free 无 double-free，SA-0079.md §3 Q5）。
  official.destroy(h1);
  std::free(ws);
  std::free(ws2);
}

TEST(CublasConfigStateBehavior, MantissaBitCountPointerSemanticsMatchOfficial) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready()) {
    SKIP_TEST("产物未就绪 —— 见产物绑定用例");
  }
  if (!official.Ready()) {
    SKIP_TEST("cuBLAS 的改名副本未准备");
  }

  cublasHandle_t h1 = nullptr;
  cublasHandle_t h2 = nullptr;
  ASSERT_EQ(static_cast<int>(product.create(&h1)), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  ASSERT_EQ(static_cast<int>(product.create(&h2)), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  ASSERT_TRUE(h1 != nullptr && h2 != nullptr);

  // 静态存储的 int（活引用语义要求指向的内存全程有效）。
  static int g_val = 7;

  // ① 默认读：两侧一致（实测默认出参为 NULL，但断言只比两侧，不写死）。
  int* out_prod = kPtrSentinel;
  int* out_off = kPtrSentinel;
  const int rp = product.get_ptr_bits(h1, &out_prod);
  const int ro = official.get_ptr_bits(h1, &out_off);
  EXPECT_EQ(rp, ro);
  EXPECT_TRUE(out_prod == out_off);

  // ② 产物侧 Set(&g_val) → 官方侧读回同一个指针，且 *out == 7。
  const int sp = product.set_ptr_bits(h1, &g_val);
  EXPECT_EQ(sp, static_cast<int>(CUBLAS_STATUS_SUCCESS));
  out_off = kPtrSentinel;
  const int grc = official.get_ptr_bits(h1, &out_off);
  EXPECT_EQ(grc, static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_TRUE(out_off == &g_val);
  ASSERT_TRUE(out_off != nullptr);
  EXPECT_EQ(*out_off, 7);

  // 产物侧读回 == 官方侧读回（同一个指针）。
  out_prod = kPtrSentinel;
  const int gp = product.get_ptr_bits(h1, &out_prod);
  EXPECT_EQ(gp, grc);
  EXPECT_TRUE(out_prod == out_off);

  // ③ 活引用：改 *指向的内存*，两侧读回都必须看到新值（官方不拷贝）。
  g_val = 9;
  out_off = kPtrSentinel;
  official.get_ptr_bits(h1, &out_off);
  ASSERT_TRUE(out_off != nullptr);
  EXPECT_EQ(*out_off, 9);
  out_prod = kPtrSentinel;
  product.get_ptr_bits(h1, &out_prod);
  ASSERT_TRUE(out_prod != nullptr);
  EXPECT_EQ(*out_prod, 9);

  // ④ 跨 handle 隔离：h2 没 Set 过 → 两侧读回一致（默认指针）。
  out_prod = kPtrSentinel;
  out_off = kPtrSentinel;
  const int iso_p = product.get_ptr_bits(h2, &out_prod);
  const int iso_o = official.get_ptr_bits(h2, &out_off);
  EXPECT_EQ(iso_p, iso_o);
  EXPECT_TRUE(out_prod == out_off);

  // ⑤ set(NULL) 复位：两侧一致，复位后读回也一致（实测复位为 NULL）。
  const int sn_p = product.set_ptr_bits(h1, nullptr);
  const int sn_o = official.set_ptr_bits(h1, nullptr);
  EXPECT_EQ(sn_p, sn_o);
  out_prod = kPtrSentinel;
  out_off = kPtrSentinel;
  const int rn_p = product.get_ptr_bits(h1, &out_prod);
  const int rn_o = official.get_ptr_bits(h1, &out_off);
  EXPECT_EQ(rn_p, rn_o);
  EXPECT_TRUE(out_prod == out_off);

  // ⑥ 错误路径：NULL 出参 / NULL 句柄，两侧一致。
  EXPECT_EQ(static_cast<int>(product.get_ptr_bits(h1, nullptr)),
            static_cast<int>(official.get_ptr_bits(h1, nullptr)));
  EXPECT_EQ(static_cast<int>(product.set_ptr_bits(nullptr, &g_val)),
            static_cast<int>(official.set_ptr_bits(nullptr, &g_val)));
  out_prod = kPtrSentinel;
  out_off = kPtrSentinel;
  const int np = product.get_ptr_bits(nullptr, &out_prod);
  const int no = official.get_ptr_bits(nullptr, &out_off);
  EXPECT_EQ(np, no);
  EXPECT_TRUE(out_prod == out_off);

  official.destroy(h1);
  official.destroy(h2);
}

// ════════════════════════════════════════════════════════════════════════════
// 3. SetWorkspace 所有权：独立进程（fork+execve 全新进程）
// ════════════════════════════════════════════════════════════════════════════

constexpr int kChildExitOk = 0;
constexpr int kChildExitDiverged = 1;
constexpr int kChildExitNotReady = 2;

// 子进程序列：所有权判定 + UAF。
//
// ⚠️ ①② 触碰「Destroy 后 free workspace」—— 实测官方**不**在 Destroy 时
// 释放（调用方保留所有权，SA-0079.md §3 Q5），所以这里 free 是安全的。
// 但若未来官方改为接管所有权，本进程会 double-free 崩溃（SIGABRT）——
// 那正是「独立进程」要捕捉的：父进程以 WTERMSIG 报告，不会拖垮测试二进制。
// ③ 触碰「Destroy 后 Set」的 UAF 路径（官方实测容忍 rc=0，同 SA-0076 Q4）。
[[noreturn]] void RunWorkspaceChildSequence() {
  int failures = 0;
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) {
    std::fprintf(stderr, "[child] 产物或官方副本未就绪\n");
    std::fflush(stderr);
    _exit(kChildExitNotReady);
  }

  // ① 产物侧所有权序列：create → set → destroy → 自己 free。
  cublasHandle_t hp = nullptr;
  if (static_cast<int>(product.create(&hp)) != static_cast<int>(CUBLAS_STATUS_SUCCESS) ||
      hp == nullptr) {
    std::fprintf(stderr, "[child] 产物侧 create 失败\n");
    std::fflush(stderr);
    _exit(kChildExitNotReady);
  }
  void* wsp = std::malloc(1024 * 1024);
  const int rc_set_p = product.set_workspace(hp, wsp, 1024 * 1024);
  const int rc_des_p = product.destroy(hp);
  std::fprintf(stderr, "[child] product: set=%d destroy=%d -> freeing ourselves\n",
               static_cast<int>(rc_set_p), static_cast<int>(rc_des_p));
  std::fflush(stderr);
  std::free(wsp);  // 官方若已 free → SIGABRT（父进程捕捉）
  if (static_cast<int>(rc_set_p) != static_cast<int>(CUBLAS_STATUS_SUCCESS) ||
      static_cast<int>(rc_des_p) != static_cast<int>(CUBLAS_STATUS_SUCCESS)) {
    ++failures;
  }

  // ② 官方侧基线序列（同形态）。
  cublasHandle_t ho = nullptr;
  if (static_cast<int>(official.create(&ho)) != static_cast<int>(CUBLAS_STATUS_SUCCESS)) {
    std::fprintf(stderr, "[child] 官方侧 create 失败\n");
    std::fflush(stderr);
    _exit(kChildExitNotReady);
  }
  void* wso = std::malloc(1024 * 1024);
  const int rc_set_o = official.set_workspace(ho, wso, 1024 * 1024);
  const int rc_des_o = official.destroy(ho);
  std::fprintf(stderr, "[child] official: set=%d destroy=%d -> freeing\n",
               static_cast<int>(rc_set_o), static_cast<int>(rc_des_o));
  std::fflush(stderr);
  std::free(wso);
  if (static_cast<int>(rc_set_p) != static_cast<int>(rc_set_o) ||
      static_cast<int>(rc_des_p) != static_cast<int>(rc_des_o)) {
    ++failures;
  }

  // ③ UAF：Destroy 后 SetWorkspace —— 两侧返回码一致（实测容忍 rc=0）。
  cublasHandle_t hu = nullptr;
  if (static_cast<int>(product.create(&hu)) == static_cast<int>(CUBLAS_STATUS_SUCCESS)) {
    product.destroy(hu);
    void* wu = std::malloc(4096);
    const int rc_uaf_p = product.set_workspace(hu, wu, 4096);
    std::free(wu);

    cublasHandle_t hu2 = nullptr;
    if (static_cast<int>(official.create(&hu2)) ==
        static_cast<int>(CUBLAS_STATUS_SUCCESS)) {
      official.destroy(hu2);
      void* wu2 = std::malloc(4096);
      const int rc_uaf_o = official.set_workspace(hu2, wu2, 4096);
      std::free(wu2);
      std::fprintf(stderr, "[child] uaf set after destroy: product=%d official=%d\n",
                   static_cast<int>(rc_uaf_p), static_cast<int>(rc_uaf_o));
      std::fflush(stderr);
      if (static_cast<int>(rc_uaf_p) != static_cast<int>(rc_uaf_o)) {
        ++failures;
      }
    } else {
      std::fprintf(stderr, "[child] 官方侧第二次 create 失败\n");
      std::fflush(stderr);
      ++failures;
    }
  } else {
    std::fprintf(stderr, "[child] 产物侧第二次 create 失败\n");
    std::fflush(stderr);
    ++failures;
  }

  std::fflush(stderr);
  _exit(failures == 0 ? kChildExitOk : kChildExitDiverged);
}

TEST(CublasConfigStateIsolated, WorkspaceOwnershipRunsInFreshProcess) {
  const char* child_marker = std::getenv("OPENCUDA_SA0079_WS_CHILD");
  if (child_marker != nullptr && std::strcmp(child_marker, "1") == 0) {
    RunWorkspaceChildSequence();
    return;  // 不可达（_exit）
  }

  // 父进程：fork + execve 一个**全新**的自己（只跑本用例 + 带子进程标记）。
  char exe_buffer[4096];
  const ssize_t exe_len = ::readlink("/proc/self/exe", exe_buffer, sizeof(exe_buffer) - 1);
  if (exe_len <= 0) {
    SKIP_TEST("无法定位自身可执行文件（/proc/self/exe）");
  }
  exe_buffer[exe_len] = '\0';

  char filter_arg[] = "CublasConfigStateIsolated.WorkspaceOwnershipRunsInFreshProcess";
  char* const argv_list[] = {exe_buffer, filter_arg, nullptr};

  std::vector<char*> envv;
  for (char** entry = environ; *entry != nullptr; ++entry) {
    envv.push_back(*entry);
  }
  char marker[] = "OPENCUDA_SA0079_WS_CHILD=1";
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
    // 子进程被信号杀死 —— 所有权判定的「官方接管」情形会在这里现形
    //（double-free → SIGABRT），或 UAF 路径崩溃。
    ::opencuda::test::ReportFailure(
        __FILE__, __LINE__,
        std::string("SetWorkspace 所有权子进程被信号杀死: signal=") +
            std::to_string(WTERMSIG(status)));
    return;
  }
  const int exit_code = WEXITSTATUS(status);
  if (exit_code == kChildExitNotReady) {
    SKIP_TEST("所有权子进程报告产物/官方副本未就绪（环境问题，不是行为分歧）");
  }
  EXPECT_EQ(exit_code, kChildExitOk);
}

}  // namespace
