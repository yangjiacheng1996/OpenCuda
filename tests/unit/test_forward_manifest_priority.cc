// OpenCuda · 单元测试 · manifest / 目录 的解析优先级（SA-0078 · T-manifest-env-priority）
//
// 背景：real_libs.manifest 钉**绝对路径**，构建目录换代后条目指向旧副本
// （已踩 6 次；SA-0075 交付了 run.sh 的检测告警，本批是行为修法）。
// FindRealLibraryPath 的优先级现为：
//
//   ① <OPENCUDA_REAL_LIB_DIR>/<soname>.real 存在（常规文件） → 用它（dir）
//   ② 否则 manifest 条目指向的路径 → 用它（manifest）
//   ③ 否则 → 空串（调用方报 kLibraryNotFound，错误语义与从前一致）
//
// 这些用例是**纯路径解析**测试：
//   * 不 dlopen 任何东西（.real 用 dummy 普通文件即可 —— FileExists 只
//     stat 常规文件）→ 不需要 GPU、不需要官方库、不需要准备改名区；
//   * 通过环境变量构造各种目录/清单组合，用完**必须还原**（同进程内
//     其它用例依赖真实环境，见 test_forward_mechanism.cc 的前置条件）。

#include <sys/stat.h>

#include <cstdlib>
#include <fstream>
#include <string>

#include "common/common_path.h"
#include "forward/forward_manifest.h"
#include "test_framework.h"

namespace {

using opencuda::forward::FindRealLibraryPath;
using opencuda::forward::LoadManifest;

// 环境变量守卫：构造时设置（value==nullptr → 删除），析构时**精确还原**
// （原来不存在 → 删除；原来存在 → 恢复原值）。测试失败/跳过都必须还原。
class EnvGuard {
 public:
  EnvGuard(const char* name, const char* value) : name_(name) {
    const char* old = std::getenv(name);
    had_old_ = (old != nullptr);
    if (had_old_) {
      old_ = old;
    }
    Apply(value);
  }
  ~EnvGuard() { Apply(had_old_ ? old_.c_str() : nullptr); }

  EnvGuard(const EnvGuard&) = delete;
  EnvGuard& operator=(const EnvGuard&) = delete;

 private:
  void Apply(const char* value) {
    if (value == nullptr) {
      ::unsetenv(name_.c_str());
    } else {
      ::setenv(name_.c_str(), value, 1);
    }
  }

  std::string name_;
  bool had_old_ = false;
  std::string old_;
};

// mkdtemp 建一个空临时目录（返回绝对路径，尾部带 '/'）。
std::string MakeTempDir(const char* prefix) {
  char tmpl[] = "/tmp/oc_sa0078_XXXXXX";
  char* dir = ::mkdtemp(tmpl);
  if (dir == nullptr) {
    return std::string();
  }
  return std::string(dir) + "/";
}

// 写一个普通文件（内容无所谓 —— 解析层只 stat 存在性）。
bool WriteDummyFile(const std::string& path) {
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    return false;
  }
  out << "dummy";
  return static_cast<bool>(out);
}

void WriteFile(const std::string& path, const std::string& content) {
  std::ofstream out(path, std::ios::binary);
  out << content;
}

// 清掉本用例造的临时目录（尽力而为，失败不影响判定）。
void RemoveTree(const std::string& dir) {
  const std::string cmd = "rm -rf '" + dir + "'";
  const int rc = std::system(cmd.c_str());
  (void)rc;
}

constexpr char kSoname[] = "libfake.so.1";

}  // namespace

// ── 行为证明 A（解析层）：目录有 .real + manifest 陈旧 → 目录赢 ────────────────
//
// manifest 条目指向一个**不存在的旧目录**（陈旧），但权威目录下有符合默认
// 命名约定的 .real → 必须返回权威目录下的路径（来源 = dir）。
TEST(ManifestPriority, DirCopyBeatsStaleManifestEntry) {
  const std::string dir = MakeTempDir("a");
  ASSERT_TRUE(!dir.empty());

  // 陈旧 manifest：条目指向旧构建目录（不存在）。
  const std::string stale_path = "/tmp/oc_sa0078_old_build_gone/libfake.so.1.2.3.real";
  WriteFile(dir + "real_libs.manifest",
            std::string(kSoname) + " " + stale_path + " libfAk.so.1\n");
  // 权威目录下有默认命名的 .real。
  ASSERT_TRUE(WriteDummyFile(dir + std::string(kSoname) + ".real"));

  EnvGuard dir_guard("OPENCUDA_REAL_LIB_DIR", dir.c_str());
  EnvGuard manifest_guard("OPENCUDA_REAL_LIB_MANIFEST", nullptr);  // 用默认位置

  const std::string found = FindRealLibraryPath(kSoname);
  EXPECT_STR_EQ(found, dir + std::string(kSoname) + ".real");

  RemoveTree(dir);
}

// ── 行为证明 B（解析层）：目录没有 .real + manifest 有效 → fallback ───────────
TEST(ManifestPriority, ManifestFallbackWhenDirCopyMissing) {
  const std::string dir = MakeTempDir("b");
  const std::string other = MakeTempDir("bm");
  ASSERT_TRUE(!dir.empty() && !other.empty());

  // manifest 条目指向另一个目录里**存在**的副本（非常规命名）。
  const std::string real_copy = other + "libfake.so.1.2.3.real";
  ASSERT_TRUE(WriteDummyFile(real_copy));
  WriteFile(dir + "real_libs.manifest",
            std::string(kSoname) + " " + real_copy + " libfAk.so.1\n");
  // 权威目录下**没有** <soname>.real → ① 不命中。

  EnvGuard dir_guard("OPENCUDA_REAL_LIB_DIR", dir.c_str());
  EnvGuard manifest_guard("OPENCUDA_REAL_LIB_MANIFEST", nullptr);

  const std::string found = FindRealLibraryPath(kSoname);
  EXPECT_STR_EQ(found, real_copy);

  RemoveTree(dir);
  RemoveTree(other);
}

// ── 失败语义保持：manifest 条目在但副本缺失 → 仍返回条目路径 ──────────────────
//
// 这是 SA-0078 之前的**既有**语义：FindRealLibraryPath 对 manifest 条目
// 不做存在性检查（存在性与「改名副本不存在: <路径>」错误由调用方负责）。
// 本用例把该语义钉死 —— 优先级重排**不得**顺手改变它（AGENTS §5.3：
// 错误语义不得变更）。
TEST(ManifestPriority, StaleManifestEntryKeepsLegacyReturnSemantics) {
  const std::string dir = MakeTempDir("c");
  ASSERT_TRUE(!dir.empty());

  const std::string stale_path = "/tmp/oc_sa0078_missing_copy/libfake.so.1.2.3.real";
  WriteFile(dir + "real_libs.manifest",
            std::string(kSoname) + " " + stale_path + " libfAk.so.1\n");
  // 目录里没有 .real → ① 不命中；② 命中但文件不存在。

  EnvGuard dir_guard("OPENCUDA_REAL_LIB_DIR", dir.c_str());
  EnvGuard manifest_guard("OPENCUDA_REAL_LIB_MANIFEST", nullptr);

  const std::string found = FindRealLibraryPath(kSoname);
  // 必须**非空**且等于条目路径 —— 调用方会接着报「改名副本不存在」。
  EXPECT_STR_EQ(found, stale_path);

  RemoveTree(dir);
}

// ── 行为证明 C（解析层）：哪都没有 → 空串（调用方报 kLibraryNotFound）─────────
TEST(ManifestPriority, NothingFoundReturnsEmpty) {
  const std::string dir = MakeTempDir("d");
  ASSERT_TRUE(!dir.empty());

  // 空目录 + 空 manifest（只有注释）→ 什么也找不到。
  WriteFile(dir + "real_libs.manifest", "# 什么都没有\n");

  EnvGuard dir_guard("OPENCUDA_REAL_LIB_DIR", dir.c_str());
  EnvGuard manifest_guard("OPENCUDA_REAL_LIB_MANIFEST", nullptr);

  EXPECT_TRUE(FindRealLibraryPath(kSoname).empty());

  // manifest 存在但没有该 soname 的条目 → 同样空串。
  WriteFile(dir + "real_libs.manifest", "libother.so.1 /tmp/x/libother.so.1.real o\n");
  EXPECT_TRUE(FindRealLibraryPath(kSoname).empty());

  RemoveTree(dir);
}

// ── OPENCUDA_REAL_LIB_MANIFEST 覆盖仍然生效 ───────────────────────────────────
//
// 优先级重排只动了「目录 vs manifest」的顺序，**没有**动 manifest 自身
// 的定位规则：OPENCUDA_REAL_LIB_MANIFEST 指定时必须用它（哪怕不在
// OPENCUDA_REAL_LIB_DIR 下）。
TEST(ManifestPriority, ManifestEnvOverrideStillHonored) {
  const std::string dir = MakeTempDir("e");
  const std::string elsewhere = MakeTempDir("em");
  ASSERT_TRUE(!dir.empty() && !elsewhere.empty());

  const std::string real_copy = elsewhere + "libfake.so.1.2.3.real";
  ASSERT_TRUE(WriteDummyFile(real_copy));
  WriteFile(elsewhere + "custom.manifest",
            std::string(kSoname) + " " + real_copy + " libfAk.so.1\n");
  // 权威目录下**没有** real_libs.manifest → 默认位置读不到。

  EnvGuard dir_guard("OPENCUDA_REAL_LIB_DIR", dir.c_str());
  EnvGuard manifest_guard("OPENCUDA_REAL_LIB_MANIFEST",
                          (elsewhere + "custom.manifest").c_str());

  const std::string found = FindRealLibraryPath(kSoname);
  EXPECT_STR_EQ(found, real_copy);

  RemoveTree(dir);
  RemoveTree(elsewhere);
}

// ── manifest 相对路径仍相对**权威目录**解析 ───────────────────────────────────
//
// MakeAbsolute 的基准是 RealLibDir()（= env 优先）→ 目录换代后相对条目
// 自动跟着新目录走（这是相对路径条目天然免疫「陈旧」的原因）。
TEST(ManifestPriority, RelativeEntryResolvedAgainstAuthoritativeDir) {
  const std::string dir = MakeTempDir("f");
  ASSERT_TRUE(!dir.empty());
  ASSERT_TRUE(::mkdir((dir + "sub").c_str(), 0755) == 0);
  ASSERT_TRUE(WriteDummyFile(dir + "sub/libfake.so.1.2.3.real"));

  WriteFile(dir + "real_libs.manifest",
            std::string(kSoname) + " sub/libfake.so.1.2.3.real libfAk.so.1\n");

  EnvGuard dir_guard("OPENCUDA_REAL_LIB_DIR", dir.c_str());
  EnvGuard manifest_guard("OPENCUDA_REAL_LIB_MANIFEST", nullptr);

  const std::string found = FindRealLibraryPath(kSoname);
  EXPECT_STR_EQ(found, dir + "sub/libfake.so.1.2.3.real");
  EXPECT_TRUE(found[0] == '/');  // 必须是绝对路径（dlopen 不走 CWD）

  RemoveTree(dir);
}

// ── ① 的「常规文件」判据：目录的同名条目不算数 ────────────────────────────────
//
// FileExists 只认 S_ISREG（目录不能 dlopen）。若 <权威目录>/<soname>.real
// 恰好是个**目录**（比如手误 mkdir），① 必须不命中，落到 ②。
TEST(ManifestPriority, DirCandidateMustBeRegularFile) {
  const std::string dir = MakeTempDir("g");
  const std::string other = MakeTempDir("gm");
  ASSERT_TRUE(!dir.empty() && !other.empty());

  // 权威目录下放一个**目录**冒充 .real。
  ASSERT_TRUE(::mkdir((dir + std::string(kSoname) + ".real").c_str(), 0755) == 0);
  // manifest 指向别处真实文件。
  const std::string real_copy = other + "libfake.so.1.2.3.real";
  ASSERT_TRUE(WriteDummyFile(real_copy));
  WriteFile(dir + "real_libs.manifest",
            std::string(kSoname) + " " + real_copy + " libfAk.so.1\n");

  EnvGuard dir_guard("OPENCUDA_REAL_LIB_DIR", dir.c_str());
  EnvGuard manifest_guard("OPENCUDA_REAL_LIB_MANIFEST", nullptr);

  const std::string found = FindRealLibraryPath(kSoname);
  EXPECT_STR_EQ(found, real_copy);  // ① 被跳过 → ② 命中

  RemoveTree(dir);
  RemoveTree(other);
}

// ── LoadManifest 本身不受优先级重排影响（回归钉子）────────────────────────────
//
// 重排只动了 FindRealLibraryPath；LoadManifest 的读取位置、条目解析、
// 相对路径绝对化必须原样（test_forward_mechanism.cc 的 ManifestParsesEntries
// 依赖真实清单，这里用构造清单做**确定性**对照）。
TEST(ManifestPriority, LoadManifestUnchangedByReorder) {
  const std::string dir = MakeTempDir("h");
  ASSERT_TRUE(!dir.empty());

  WriteFile(dir + "real_libs.manifest",
            "# 注释行\n"
            "\n"
            "libalpha.so.1 alpha.real libAlPh.so.1\n"
            "libbeta.so.1 /abs/beta.real libBeTa.so.1\n"
            "broken-line\n");  // 字段不足 → 跳过并 WARN

  EnvGuard dir_guard("OPENCUDA_REAL_LIB_DIR", dir.c_str());
  EnvGuard manifest_guard("OPENCUDA_REAL_LIB_MANIFEST", nullptr);

  const opencuda::forward::Manifest manifest = LoadManifest();
  ASSERT_TRUE(manifest.loaded);
  EXPECT_EQ(manifest.entries.size(), static_cast<size_t>(2));
  EXPECT_STR_EQ(manifest.entries.at("libalpha.so.1").real_path, dir + "alpha.real");
  EXPECT_STR_EQ(manifest.entries.at("libalpha.so.1").patched_soname, "libAlPh.so.1");
  EXPECT_STR_EQ(manifest.entries.at("libbeta.so.1").real_path, "/abs/beta.real");

  RemoveTree(dir);
}
