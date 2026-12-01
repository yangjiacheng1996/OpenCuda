// OpenCuda · 单元测试 · 转发层机制
//
// 覆盖任务书 §2.6 要求的五个机制点：
//
//   1. 真实库改名的正确性（soname 确实变了）
//   2. dlsym 缓存命中
//   3. 错误码透传
//   4. 调用计数正确
//   5. 「加载的确实是官方那份、不是我们自己的」（用 dladdr 反查）
//
// ── 测试的前置条件 ───────────────────────────────────────────────────────────
//
// 这些测试需要一个**已准备好的改名副本**（官方 libcudart.so.13 复制 + 改过
// DT_SONAME）。前置条件不满足时**跳过**而不是失败 —— 因为「改名区还没准备」
// 是部署状态，不是代码缺陷（AGENTS.md §1.9：不隐藏失败，但也不该把
// 环境问题报成代码问题）。
//
// 前置条件由环境变量给出：
//   OPENCUDA_REAL_LIB_DIR      改名区目录（默认 /opt/opencuda/cuda-real）
//   OPENCUDA_REAL_LIBS_MANIFEST 清单路径（默认 <改名区>/real_libs.manifest）
//
// **这些测试不假设官方的任何行为**：只断言「我们转发的返回值 == 官方那份
// 直接调用的返回值」。官方返回什么是官方的事（差分测试的职责，§9.2），
// 本层只验证「转发是透明的」。

#include <dlfcn.h>
#include <link.h>
#include <sys/stat.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "common/common_path.h"
#include "forward/forward_dispatch.h"
#include "forward/forward_library.h"
#include "forward/forward_manifest.h"
#include "opencuda/opencuda_forward.h"
#include "test_framework.h"

namespace {

using opencuda::forward::ForwardLibrary;
using opencuda::forward::GetLibrary;
using opencuda::forward::ResolveSymbolInLibrary;

constexpr char kCudartSoname[] = "libcudart.so.13";

// 改名副本是否就绪。返回副本的绝对路径；不在则返回空串。
std::string PreparedRealCopyPath() {
  const std::string path =
      opencuda::forward::FindRealLibraryPath(kCudartSoname);
  if (path.empty() || !opencuda::common::FileExists(path)) {
    return std::string();
  }
  return path;
}

// 用 dladdr 反查某地址属于哪个共享对象文件。
std::string OwnerPathOf(const void* address) {
  Dl_info info;
  std::memset(&info, 0, sizeof(info));
  if (dladdr(address, &info) == 0 || info.dli_fname == nullptr) {
    return std::string();
  }
  return std::string(info.dli_fname);
}

}  // namespace

// ── 机制点 1：真实库改名的正确性 ─────────────────────────────────────────────
//
// 「改名」这件事本身由 tools/forward/prepare_real_libs.py 完成
// （它复用 E4 的 elf_soname.patch_soname）。本测试从**运行期视角**验证结果。
//
// 判据选得很讲究：**不**去解析 ELF（那正是任务书要求「不要重写 ELF 解析」
// 的地方），而是问动态链接器一个**行为问题**：
//
//   「按**裸名** dlopen 官方 soname，会不会拿到改名副本？」
//
// 动态链接器把已加载对象按它的 **DT_SONAME** 登记。所以：
//   * 若副本的 soname 仍是 libcudart.so.13 → 按裸名 dlopen 会**命中副本**
//     → 任何按 soname 的解析（NEEDED libcudart.so.13、裸名 dlopen）
//        都可能命中「官方那份」→ 我们的转发被静默绕过 =「假绿」（§5.3）。
//   * 若副本的 soname 已改成唯一名 → 按裸名 dlopen **拿不到**副本，
//     只有按**绝对路径**才能拿到它 —— 这正是转发层要的行为。
//
// 所以断言是：按裸名 dlopen(官方 soname) 的结果**不等于**副本的句柄。
TEST(ForwardMechanism, RenamedCopyIsNotReachableByOriginalSoname) {
  const std::string copy_path = PreparedRealCopyPath();
  if (copy_path.empty()) {
    SKIP_TEST("改名副本未准备（先跑 tools/forward/prepare_real_libs.py）");
  }

  // 按绝对路径加载副本。
  void* copy_handle = dlopen(copy_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  ASSERT_TRUE(copy_handle != nullptr);

  // 按**裸名**（官方 soname）查询已加载对象。
  // RTLD_NOLOAD：只查不加载 —— 避免把官方那份真的拉进进程。
  void* by_name = dlopen(kCudartSoname, RTLD_NOLOAD | RTLD_LAZY);
  if (by_name != nullptr) {
    // 拿到的不是副本 —— 说明副本没被登记成这个 soname，改名是成功的。
    EXPECT_TRUE(by_name != copy_handle);
    dlclose(by_name);
  }

  // 按**副本的新 soname** 查询 → 必须命中副本本身。
  // 这条证明副本确实有一个**自己的**唯一 soname（而不是压根没有 soname）。
  const opencuda::forward::Manifest manifest = opencuda::forward::LoadManifest();
  const auto it = manifest.entries.find(kCudartSoname);
  if (manifest.loaded && it != manifest.entries.end() &&
      !it->second.patched_soname.empty()) {
    void* by_patched = dlopen(it->second.patched_soname.c_str(), RTLD_NOLOAD | RTLD_LAZY);
    if (by_patched != nullptr) {
      EXPECT_TRUE(by_patched == copy_handle);
      dlclose(by_patched);
    }
  }

  dlclose(copy_handle);
}

// ── 机制点 1b：改名副本的 soname 长度约束 ────────────────────────────────────
//
// DT_STRTAB 不重定位 → 新 soname 的字符串必须塞进原字符串的位置，
// 所以 **新 soname 长度必须 ≤ 原 soname 长度**（含结尾 NUL）。
// 超限时必须**明确报错**，不能静默截断（截断会产生可能撞名的名字）。
//
// 判据读清单里记录的（由 prepare_real_libs.py 校验过并写下的）值。
TEST(ForwardMechanism, PatchedSonameFitsOriginalSlot) {
  const opencuda::forward::Manifest manifest = opencuda::forward::LoadManifest();
  if (!manifest.loaded) {
    SKIP_TEST("清单不存在（先跑 tools/forward/prepare_real_libs.py）: " + manifest.error);
  }

  for (const auto& entry : manifest.entries) {
    const std::string& original = entry.first;
    const std::string& patched = entry.second.patched_soname;
    if (patched.empty()) {
      continue;
    }
    // 核心约束：长度不超。
    EXPECT_TRUE(patched.size() <= original.size());
    // 且必须**确实不同** —— 相同就等于没改名。
    EXPECT_STR_NE(patched, original);
  }
}

// ── 机制点 2：dlsym 缓存命中 ─────────────────────────────────────────────────
//
// 判据不是「性能」，而是**可观察的事实**：同一个符号解析两次，
// 第二次必须走缓存（缓存表大小不增长、地址相同），
// 并且解析出来的地址必须来自改名副本。
TEST(ForwardMechanism, SymbolResolutionIsCached) {
  if (PreparedRealCopyPath().empty()) {
    SKIP_TEST("改名副本未准备");
  }

  ForwardLibrary* lib = GetLibrary(kCudartSoname);
  ASSERT_TRUE(lib != nullptr);

  // ⚠️ 缓存是**进程级共享状态**：别的用例可能已经解析过同一符号
  //    （device 组的用例就解析了 cudaGetDeviceCount）。
  //    若不显式确认前置条件，「首次解析 +1」就只在「本用例先跑」时成立
  //    → 断言依赖测试执行顺序 → 谁先跑谁背锅（实测踩过）。
  //
  // 探针符号选的是 **cudaProfilerStart**：官方导出、但本仓库无任何用例引用它
  //    （唯一出现处是 gen_forwarders.py 的符号清单，不是调用）。
  const char* kProbe = "cudaProfilerStart";
  ASSERT_TRUE(!lib->IsCached(kProbe));

  const size_t before = lib->CachedSymbolCount();
  void* first = lib->Resolve(kProbe);
  ASSERT_TRUE(first != nullptr);

  // 前置条件已显式确认 → 「首次解析必然新增一条」是确定性的
  const size_t after_first = lib->CachedSymbolCount();
  EXPECT_EQ(after_first, before + 1);
  EXPECT_TRUE(lib->IsCached(kProbe));

  // 第二次解析：地址必须相同，且缓存表**不再增长**。
  void* second = lib->Resolve(kProbe);
  EXPECT_TRUE(first == second);
  EXPECT_EQ(lib->CachedSymbolCount(), after_first);
}

// ── 机制点 3：错误码透传 ─────────────────────────────────────────────────────
//
// 判据：**我们转发出去的返回值** == **直接调用官方那份的返回值**。
// 不预设官方会返回什么（那是差分测试的职责，§9.2）。
//
// 用一个「参数非法必然失败」的调用来观察错误码：
// cudaSetDevice(9999) 在官方 CUDA 13.0 返回 cudaErrorInvalidDevice(101)
//（E4 实测记录，见 tests/differential/README.md §8.1）。
// 但本测试**不断言 101** —— 只断言「两边一致」。
TEST(ForwardMechanism, ErrorCodeIsPassedThrough) {
  const std::string copy_path = PreparedRealCopyPath();
  if (copy_path.empty()) {
    SKIP_TEST("改名副本未准备");
  }

  // 直接加载改名副本，拿官方那份的 cudaSetDevice。
  using RawFn = int (*)(int);
  void* raw_handle = dlopen(copy_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  ASSERT_TRUE(raw_handle != nullptr);
  RawFn raw_set_device = reinterpret_cast<RawFn>(dlsym(raw_handle, "cudaSetDevice"));
  ASSERT_TRUE(raw_set_device != nullptr);

  // 走我们的转发层。
  using ForwardFn = decltype(&::cudaSetDevice);
  ForwardFn real = opencuda::forward::ResolveAs<ForwardFn>("cudaSetDevice");
  ASSERT_TRUE(real != nullptr);

  const int official_rc = raw_set_device(9999);
  const int forwarded_rc =
      opencuda::forward::ForwardCall("libcudart", "cudaSetDevice", real, 9999);

  // 透传：完全一致（含「官方返回的是错误」这件事本身）。
  EXPECT_EQ(forwarded_rc, official_rc);

  dlclose(raw_handle);
}

// ── 机制点 3b：转发失败时**不得**伪造成功 ────────────────────────────────────
//
// 解析一个不存在的符号 → 转发层必须返回**错误码**，而不是 cudaSuccess。
// 这是 §5.3「明确的错误语义」的红线：伪造成功会让错误在更远的地方爆炸。
TEST(ForwardMechanism, FailedForwardDoesNotFakeSuccess) {
  if (PreparedRealCopyPath().empty()) {
    SKIP_TEST("改名副本未准备");
  }

  using FakeFn = int (*)(void);
  FakeFn missing = opencuda::forward::ResolveAs<FakeFn>("cudaSymbolThatDoesNotExist");
  EXPECT_TRUE(missing == nullptr);

  const int rc = opencuda::forward::ForwardCudart<FakeFn>("cudaSymbolThatDoesNotExist");
  // 必须是错误码（cudaErrorSymbolNotFound = 500），绝不是 0。
  EXPECT_NE(rc, 0);
  EXPECT_EQ(rc, 500);
}

// ── 机制点 3c：不同返回类型的失败值 ──────────────────────────────────────────
//
// 转发失败时要返回什么，取决于返回类型：
//   * 状态码类（cudaError_t / int）→ 官方错误码（500）；
//   * 指针类（如 cudaGetErrorString 的 const char*）→ nullptr；
//   * void → 无值。
//
// **任何一种都不能是「看起来成功」的值**（0 / nullptr 对状态码而言就是成功）。
TEST(ForwardMechanism, FailureValueMatchesReturnType) {
  // 状态码类
  EXPECT_EQ(opencuda::forward::ForwardFailure<int>::Value(), 500);
  EXPECT_EQ(opencuda::forward::ForwardFailure<cudaError_t>::Value(),
            static_cast<cudaError_t>(500));
  EXPECT_EQ(opencuda::forward::ForwardFailure<unsigned>::Value(), 500u);

  // 指针类
  const char* text = opencuda::forward::ForwardFailure<const char*>::Value();
  EXPECT_TRUE(text == nullptr);

  // void：能编译通过即正确（没有可断言的值）。
  opencuda::forward::ForwardFailure<void>::Value();
}

// ── 机制点 4：调用计数正确 ───────────────────────────────────────────────────
TEST(ForwardMechanism, CallCounterCountsCalls) {
  if (PreparedRealCopyPath().empty()) {
    SKIP_TEST("改名副本未准备");
  }

  opencuda::forward::ResetCounts();

  using ForwardFn = decltype(&::cudaGetDeviceCount);
  const uint64_t before = opencuda::forward::CallCount("cudaGetDeviceCount");

  int count = 0;
  for (int i = 0; i < 5; ++i) {
    opencuda::forward::ForwardCudart<ForwardFn>("cudaGetDeviceCount", &count);
  }

  const uint64_t after = opencuda::forward::CallCount("cudaGetDeviceCount");
  EXPECT_EQ(after - before, static_cast<uint64_t>(5));

  // 快照里也要能看到。
  bool found = false;
  for (const opencuda::forward::SymbolCount& item : opencuda::forward::SnapshotCounts()) {
    if (item.symbol == "cudaGetDeviceCount") {
      found = true;
      EXPECT_STR_EQ(item.library, "libcudart");
      EXPECT_TRUE(item.calls >= 5);
      EXPECT_TRUE(item.forwarded >= 5);
    }
  }
  EXPECT_TRUE(found);
}

// ── 机制点 5：加载的确实是官方那份、不是我们自己的 ───────────────────────────
//
// 这是最关键的一条：它防的是「转发层转发了自己」这种**静默无限递归**。
//
// 判据：
//   * 解析出的符号地址，用 dladdr 反查，归属文件必须是**改名副本**；
//   * 归属文件**不等于**我们自己的产物路径；
//   * 我们自己产物里的同名符号（如果有）地址与之**不同**。
TEST(ForwardMechanism, LoadedSymbolComesFromRealCopyNotFromUs) {
  const std::string copy_path = PreparedRealCopyPath();
  if (copy_path.empty()) {
    SKIP_TEST("改名副本未准备");
  }

  ForwardLibrary* lib = GetLibrary(kCudartSoname);
  ASSERT_TRUE(lib != nullptr);

  void* address = lib->Resolve("cudaGetDeviceCount");
  ASSERT_TRUE(address != nullptr);

  const std::string owner = OwnerPathOf(address);
  ASSERT_TRUE(!owner.empty());

  // 归属必须是改名副本。
  // （用 SameFile 语义比较：副本可能是软链接，路径字符串不一定相等。）
  struct stat st_owner;
  struct stat st_copy;
  if (::stat(owner.c_str(), &st_owner) == 0 && ::stat(copy_path.c_str(), &st_copy) == 0) {
    EXPECT_TRUE(st_owner.st_dev == st_copy.st_dev && st_owner.st_ino == st_copy.st_ino);
  } else {
    EXPECT_STR_EQ(owner, copy_path);
  }

  // 归属**不能**是我们自己产物里的那个符号。
  // 本测试二进制的 main 程序地址 → 归属是测试可执行文件；用它做对照：
  // 若转发的符号归属落在测试可执行文件上，就说明转到了「我们自己」。
  void* self = reinterpret_cast<void*>(&PreparedRealCopyPath);
  const std::string self_owner = OwnerPathOf(self);
  EXPECT_TRUE(self_owner != owner);

  // 归属文件里不应该出现我们产物的 soname —— 改名副本的 soname 已被改掉。
  EXPECT_TRUE(owner.find(".real") != std::string::npos);
}

// ── 清单读取 ─────────────────────────────────────────────────────────────────
//
// 清单是「准备期 ↔ 运行期」的契约：运行期靠它找到副本的绝对路径。
// 它读错了 = 转发层找不到官方库。
TEST(ForwardMechanism, ManifestParsesEntries) {
  const opencuda::forward::Manifest manifest = opencuda::forward::LoadManifest();
  if (!manifest.loaded) {
    SKIP_TEST("清单不存在（先跑 tools/forward/prepare_real_libs.py）: " + manifest.error);
  }

  ASSERT_TRUE(!manifest.entries.empty());

  // 每条记录都必须有绝对路径 —— 运行期 dlopen 用绝对路径（§5.3）。
  for (const auto& entry : manifest.entries) {
    EXPECT_TRUE(!entry.first.empty());
    EXPECT_TRUE(!entry.second.real_path.empty());
    EXPECT_TRUE(entry.second.real_path[0] == '/');
  }

  // 若清单里有 libcudart，它的新 soname 必须与官方 soname 不同。
  const auto it = manifest.entries.find(kCudartSoname);
  if (it != manifest.entries.end()) {
    EXPECT_TRUE(it->second.patched_soname != std::string(kCudartSoname));
    EXPECT_TRUE(it->second.patched_soname.size() <= std::string(kCudartSoname).size());
  }
}

// ── 计数导出格式 ─────────────────────────────────────────────────────────────
//
// 导出物要被 coverage 工具链消费（§4.2），所以 schema 必须是**约定好的字符串**，
// 且每个符号都要有 library + symbol + calls 三个字段。
TEST(ForwardMechanism, ExportedCountsAreConsumable) {
  opencuda::forward::ResetCounts();

  using ForwardFn = decltype(&::cudaGetLastError);
  opencuda::forward::ForwardCudart<ForwardFn>("cudaGetLastError");

  const std::string json = opencuda::forward::ExportCountsJson();
  EXPECT_TRUE(json.find("opencuda.forward.counts/1") != std::string::npos);
  EXPECT_TRUE(json.find("\"symbol\"") != std::string::npos);
  EXPECT_TRUE(json.find("\"library\"") != std::string::npos);
  EXPECT_TRUE(json.find("\"calls\"") != std::string::npos);
  EXPECT_TRUE(json.find("cudaGetLastError") != std::string::npos);
}

// ── 库标识 ↔ 官方 soname 的映射表 ────────────────────────────────────────────
//
// coverage.csv 的 library 列用「库标识」（libcudart / cublas / …），
// 而 dlopen 用「官方 soname」（libcudart.so.13 / …）。两者搞混 = 转发到错的库。
//
// 映射表必须与 docs/versions/manifest.lock 的 replaceable_lib_sonames 一致
// （AGENTS.md §4.2：manifest 是 SSOT）。这里逐条核对 libcudart 那几个关键项。
TEST(ForwardMechanism, LibraryMappingMatchesManifest) {
  EXPECT_STR_EQ(opencuda::forward::OfficialSonameForLibrary("libcudart"), "libcudart.so.13");
  EXPECT_STR_EQ(opencuda::forward::OfficialSonameForLibrary("cublas"), "libcublas.so.13");
  EXPECT_STR_EQ(opencuda::forward::OfficialSonameForLibrary("cublasLt"), "libcublasLt.so.13");
  EXPECT_STR_EQ(opencuda::forward::OfficialSonameForLibrary("cudnn"), "libcudnn.so.9");
  EXPECT_STR_EQ(opencuda::forward::OfficialSonameForLibrary("cufft"), "libcufft.so.12");
  EXPECT_STR_EQ(opencuda::forward::OfficialSonameForLibrary("curand"), "libcurand.so.10");
  EXPECT_STR_EQ(opencuda::forward::OfficialSonameForLibrary("cusparse"), "libcusparse.so.12");
  EXPECT_STR_EQ(opencuda::forward::OfficialSonameForLibrary("cusolver"), "libcusolver.so.12");
  EXPECT_STR_EQ(opencuda::forward::OfficialSonameForLibrary("nccl"), "libnccl.so.2");

  // 未知库标识 → 空串（不是 nullptr，避免调用方漏判）。
  EXPECT_STR_EQ(opencuda::forward::OfficialSonameForLibrary("noSuchLibrary"), "");
  EXPECT_STR_EQ(opencuda::forward::OfficialSonameForLibrary(nullptr), "");

  // 反向映射必须能回来。
  EXPECT_STR_EQ(opencuda::forward::LibraryForOfficialSoname("libcudart.so.13"), "libcudart");
  // 未知 soname → 原样返回（且是**值**，不是悬垂指针）。
  EXPECT_STR_EQ(opencuda::forward::LibraryForOfficialSoname("libunknown.so.1"),
                "libunknown.so.1");

  // 映射表必须自洽（无空项、无重复、反向可逆）。
  EXPECT_TRUE(opencuda::forward::VerifyLibraryMappings());
  EXPECT_TRUE(opencuda::forward::SelfCheck());

  // 转发层机制的版本标识（现场排查用）。
  EXPECT_STR_EQ(opencuda::forward::ForwardLayerVersion(), "opencuda-forward/1");
}
