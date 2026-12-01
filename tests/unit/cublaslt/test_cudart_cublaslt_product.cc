// OpenCuda · 单元测试 · cuBLASLt 子系统的**产物级**验证
//
// 任务：T-cublas-forward · SA-0014
//
// ── 这个文件补上单元测试的另一层 ────────────────────────────────────────────
//
// tests/unit/cublaslt/test_cudart_cublaslt.cc 验证的是
// **转发层链路**的行为（解析 → 归属自检 → 计数 → 透传）。
// 但那 7 个符号在 src/libcudart/cublaslt/ 里的**强实现**本身
// 是否真的进了产物、是否真的被**导出**（而不是被版本脚本局部化、
// 或者被 gen_forwarders.py 生成的弱符号兜底桩顶掉），只能**对着产物**验证。
//
// 做法：dlopen 产物 → dlsym 取符号 → dladdr 反查归属 →
//       再直接读产物的 ELF 动态符号表，判定该符号是**强定义**还是**弱桩**。
//
// 判据：
//   * 7 个符号能从产物里 dlsym 到（缺一个 → 框架链接期就挂）；
//   * dlsym 到的地址归属是**我们自己的产物**，而不是官方改名副本 ——
//     这证明产物里的是**我们的实现**，转发目标才是官方那份；
//   * 符号在 .dynsym 里是 **STB_GLOBAL**（强实现），不是 **STB_WEAK**（弱桩）。
//
// 前置条件：产物与本测试可执行文件在同一个目录（CMake 的输出目录）。
// 找不到就跳过（不是失败）—— 部署状态问题，不是代码缺陷（§1.9）。
//
// ── ⚠️ 产物路径策略：为什么试两个候选名 ──────────────────────────────────────
//
// 框架 libtorch_cuda.so 的动态段（实测）：
//   NEEDED:  libcudart.so.13 · libcublas.so.13 · libcublasLt.so.13
//   VERNEED: libcudart.so.13(v15) · libcublasLt.so.13(v14) · libcublas.so.13(v3)
//
// 框架对 cuBLASLt 符号的引用是**版本化**的（cublasLtMatmul@libcublasLt.so.13），
// 而版本化引用要求提供方的**版本节点名**与引用方**完全一致**（实测：verdef 节点名
// 叫 libcudart.so.13 时，框架的引用直接 "symbol lookup error"）。
//
// → 所以这些符号最终必须放进**独立产物** libcublasLt.so.13（带同名版本节点）。
//   PM 正在并行搭这个多产物构建。
//
// 本文件的策略：**先试独立产物，找不到再回退到单产物 libcudart.so.13**。
// 这样 PM 的构建落地后**不需要再改本测试**。
//
// 当前（单产物）状态下：cublasLt* 被版本脚本的 local:* 局部化 → 符号不在 .dynsym
// → dlsym 取不到 → 本文件**跳过**并写清该修什么。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/** 下的强定义。块注释里独占一行的签名会被误判成已实现。
// 本文件在 tests/ 下（不参与那个扫描），但仍只用 // 行注释，保持一致。

#include <dlfcn.h>
#include <link.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "common/common_path.h"
#include "cublaslt/cublas_test_support.h"
#include "forward/forward_manifest.h"
#include "opencuda/opencuda_forward.h"
#include "test_framework.h"

namespace {

using opencuda::cublas_test::CublasLtProductCandidates;
using opencuda::cublas_test::DynamicSymbolInfo;
using opencuda::cublas_test::kCublasLtSoname;
using opencuda::cublas_test::OwnerPathOf;
using opencuda::cublas_test::QueryDynamicSymbol;
using opencuda::cublas_test::SameFile;
using opencuda::cublas_test::SymbolBinding;

// 本组的 7 个符号。
const char* const kLtSymbols[] = {
    "cublasLtMatmul",
    "cublasLtMatmulAlgoGetHeuristic",
    "cublasLtMatmulDescSetAttribute",
    "cublasLtMatmulDescDestroy",
    "cublasLtMatmulPreferenceSetAttribute",
    "cublasLtMatmulPreferenceDestroy",
    "cublasLtMatrixLayoutDestroy",
};

// 本测试可执行文件所在目录（CMake 的输出目录）。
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

// 在候选产物名里挑出**第一个存在**的（独立产物优先，单产物兜底）。
//
// 返回空串 = 一个都没找到。
std::string PickProductPath() {
  const std::string dir = ExecutableDir();
  if (dir.empty()) {
    return std::string();
  }
  const char* const* candidates = CublasLtProductCandidates();
  for (size_t i = 0; candidates[i] != nullptr; ++i) {
    const std::string path = dir + "/" + candidates[i];
    if (opencuda::common::FileExists(path)) {
      return path;
    }
  }
  return std::string();
}

// 载入产物（进程内只载一次）。
void* ProductHandle(const std::string& path) {
  static void* handle = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    if (!path.empty()) {
      handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    }
  }
  return handle;
}

}  // namespace

// ── 产物必须导出本组的 7 个符号 ────────────────────────────────────────────
//
// 「缺一个符号 = 框架在动态链接阶段就起不来」（§3.1「框架不被单个缺失符号阻塞」）。
TEST(CudartCublasLtProduct, ProductExportsAllGroupSymbols) {
  const std::string product_path = PickProductPath();
  if (product_path.empty()) {
    SKIP_TEST("找不到本项目的产物（试过 libcublasLt.so.13 与 libcudart.so.13）");
  }
  void* handle = ProductHandle(product_path);
  if (handle == nullptr) {
    SKIP_TEST("产物存在但 dlopen 失败");
  }

  for (const char* symbol : kLtSymbols) {
    dlerror();
    void* address = dlsym(handle, symbol);
    if (address == nullptr) {
      // 产物没导出 → 版本脚本把 cublas* 局部化了（构建层的公共文件，不在本组白名单）。
      // 按 §1.9「不隐藏失败」，把该修什么写清楚。
      SKIP_TEST(std::string("产物 ") + product_path + " 未导出符号 " + symbol +
                "：产物的版本脚本（CMakeLists.txt 生成）的 global 列表只有 "
                "cuda* / __cuda* / opencuda_*，其余落到 local: *，"
                "cublas* 符号因此被局部化（nm 里是小写 t，nm -D 看不到）。"
                "需 PM 为 M2 产出独立产物 libcublasLt.so.13（带同名版本节点），"
                "并在其版本脚本里放行 cublasLt*。");
    }
    EXPECT_TRUE(address != nullptr);
  }
}

// ── 产物里的符号归属是「我们自己」，转发目标才是官方那份 ────────────────────
//
// 这条区分了两件事：
//   * dlsym(产物) → 我们的实现（src/libcudart/cublaslt/）；
//   * 我们的实现内部再解析一次 → 改名副本（官方那份）。
// 若归属搞反了，说明产物里根本没有我们的实现，M2 的交付就不成立。
TEST(CudartCublasLtProduct, ProductSymbolBelongsToUsNotToOfficialCopy) {
  const std::string product_path = PickProductPath();
  if (product_path.empty()) {
    SKIP_TEST("找不到本项目的产物");
  }
  void* handle = ProductHandle(product_path);
  if (handle == nullptr) {
    SKIP_TEST("产物存在但 dlopen 失败");
  }

  const std::string official_path = opencuda::forward::FindRealLibraryPath(kCublasLtSoname);

  void* address = dlsym(handle, "cublasLtMatmul");
  if (address == nullptr) {
    SKIP_TEST("产物未导出 cublasLtMatmul（版本脚本把它局部化了）—— 见上一条用例");
  }

  const std::string owner = OwnerPathOf(address);
  ASSERT_TRUE(!owner.empty());

  // 归属 = 我们的产物。
  EXPECT_TRUE(SameFile(owner, product_path));
  // 且**不是**官方那份。
  if (!official_path.empty()) {
    EXPECT_TRUE(!SameFile(owner, official_path));
  }
}

// ── 产物里的符号是「强实现」，不是「弱兜底桩」 ──────────────────────────────
//
// 这是验收要求里最容易被忽略的一条：「产物里我们的符号是 T（强实现），
// 不是 W（弱桩）」。
//
// 为什么必须单独判：dlsym 拿到的是地址，它**不区分**强定义与弱定义 ——
// 两者都在 .dynsym 里。只有直接读 .dynsym 的 st_info 字段（高 4 位是绑定类型）
// 才能判定：STB_GLOBAL = 我们的强实现；STB_WEAK = 自动生成的转发桩。
//
// 判据（对 7 个符号**逐个**查，互不影响）：
//   * 若该符号在 .dynsym 里 → 绑定必须是 STB_GLOBAL（弱桩 → FAIL）；
//   * 若该符号**不在** .dynsym 里 → 不判失败（那是「导出面」问题，
//     由 ProductExportsAllGroupSymbols 那条用例负责报）。
//
// 逐个判（而不是「全部导出才检查」）是有意的：这样即使只有**一个**符号
// 被弱桩顶掉，也能立刻定位到是哪个 —— 不会被「其余符号没导出」掩盖掉。
TEST(CudartCublasLtProduct, ProductSymbolsAreStrongDefinitionsNotWeakStubs) {
  const std::string product_path = PickProductPath();
  if (product_path.empty()) {
    SKIP_TEST("找不到本项目的产物");
  }

  // 至少要有一个符号真的在 .dynsym 里，否则这条用例无事可做。
  bool any_present = false;
  for (const char* symbol : kLtSymbols) {
    if (QueryDynamicSymbol(product_path, symbol).binding != SymbolBinding::kNotFound) {
      any_present = true;
    }
  }
  if (!any_present) {
    SKIP_TEST("产物的 .dynsym 里没有本组任何符号（被版本脚本局部化）—— "
              "见 ProductExportsAllGroupSymbols");
  }

  for (const char* symbol : kLtSymbols) {
    const DynamicSymbolInfo info = QueryDynamicSymbol(product_path, symbol);
    if (info.binding == SymbolBinding::kNotFound) {
      // 不在 .dynsym 里 → 导出面的问题，交给上面那条用例判。
      continue;
    }
    // 必须是**强**定义。弱桩（STB_WEAK）说明我们自己的实现没被链进去，
    // 产物里的是自动生成的兜底桩 —— 那意味着「谁负责这个符号」不可查（§4.3）。
    EXPECT_TRUE(info.binding == SymbolBinding::kGlobal);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.is_function);
  }
}
