// OpenCuda · 单元测试 · 仓内资产路径的三级解析（hermetic 兜底）
//
// 任务：T-infra-hermetic-tolerance · SA-0127
//
// ── 为什么需要这个头（病根链，SA-0123 两次实证）────────────────────────────────
//
// CMakeLists.txt 把 OPENCUDA_REPO_ROOT="<configure 时的源码树>" 烘焙进测试二进制，
// 测试现场用它定位仓内资产（tests/differential/tolerance.json / cudnn 画像 JSON /
// 生成器自动扫描用例的源码快照）。**构建时的源码树若被删除或改名**（常见：agent 的
// ~/saNNNN-clean scratch 树在批次结束后被清理），所有依赖这些资产的用例**假 SKIP** ——
// 不失败、但静默失去覆盖，且会 masked 崩溃类病灶：
//
//   SA-0123 实证：PM 用旧构建目录的二进制复现 cudnn core dump —— 烘焙 REPO_ROOT
//   （~/sa0122-land-clean）已死 → tolerance 读不到 → 数值用例**在到达空指针前提前
//   SKIP** → 第一次复现「没崩」的假象；symlink 复活路径才忠实复现（exit=139）。
//
// ── 修复：三级解析（本头文件是唯一收敛点）────────────────────────────────────
//
//   a. env 覆盖（OPENCUDA_TOLERANCE_JSON / OPENCUDA_REPO_ROOT）—— 显式、最高优先；
//   b. 烘焙的 OPENCUDA_REPO_ROOT（现行行为，向后兼容）；
//   c. <executable_dir>/<资产> —— **构建期副本**（CMakeLists.txt 的
//      opencuda_test_asset_copies 每次构建刷新）→ **hermetic 兜底**：烘焙树死了
//      测试照样跑。
//   d. 全失败 → 返回空；trace 记录每次尝试的路径与结局，调用方的 SKIP 理由带上它
//      （「理由要能指路」—— SA-0123 教训）。
//
// ⚠️ 纪律（AGENTS.md §9.2）：容差**现场读文件**、读不到就 SKIP —— 本头文件只解决
//    「去哪读」，**永远不**提供写死的兜底数字。
//
// ⚠️ 维护契约：tests/unit 新增「仓内资产依赖」（REPO_ROOT 一族）时，走这里的共享
//    解析器，并在 CMakeLists.txt 的 opencuda_test_asset_copies 加对应副本行 ——
//    不要再直接烘焙路径读文件。

#ifndef OPENCUDA_TESTS_UNIT_TEST_TOLERANCE_PATH_H_
#define OPENCUDA_TESTS_UNIT_TEST_TOLERANCE_PATH_H_

#include <cstdlib>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

namespace opencuda {
namespace test {

// 测试可执行文件所在目录（/proc/self/exe；仅 Linux —— 与仓内各处 ExecutableDir()
// 同款取法，见 cudart/cudart_test_support.h 等）。空串 = 取不到。
inline std::string TestExecutableDir() {
  char buffer[4096];
  const ssize_t n = ::readlink("/proc/self/exe", buffer, sizeof(buffer) - 1);
  if (n <= 0) {
    return std::string();
  }
  buffer[n] = '\0';
  const std::string path(buffer);
  const size_t slash = path.find_last_of('/');
  if (slash == std::string::npos) {
    return std::string();
  }
  return path.substr(0, slash);
}

// 文件是否存在（自足 stat 实现 —— 测试头文件保持零项目依赖，不拉 src/common）。
inline bool PathFileExists(const std::string& path) {
  if (path.empty()) {
    return false;
  }
  struct stat st;
  return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

// 最近一次 tolerance.json 解析**失败**的轨迹（空串 = 最近一次解析成功或还没跑过）。
//
// 供各测试的 SKIP 调用点拼接进 SKIP 理由（「理由要能指路」）。测试串行跑
// （RunAll 顺序执行），无并发访问，不需要锁。解析成功时清空 —— 防止陈旧轨迹
// 误导后面的用例。
inline std::string& LastToleranceResolveTrace() {
  static std::string trace;
  return trace;
}

// 仓内**相对路径**资产的三级解析（如 "docs/cudnn_profile/raw/x.json"、
// "src/libcudart/device/device_query.cc"）。
//
// 顺序（先命中先用）：
//   a. env OPENCUDA_REPO_ROOT + rel —— 若设且文件存在（把 SA-0123 的
//      「symlink/env 复活死树」操作路径正规化）；
//   b. 烘焙的 OPENCUDA_REPO_ROOT + rel —— 现行行为，向后兼容；
//   c. <executable_dir>/rel —— 构建期副本，**按仓内相对布局镜像**
//      （CMakeLists.txt opencuda_test_asset_copies 每次构建刷新）→ hermetic 兜底。
//
// 成功返回绝对路径（*trace = 命中来源）；全失败返回空串（*trace = 解析轨迹）。
inline std::string ResolveRepoAssetPath(const std::string& rel, std::string* trace) {
  std::string attempts;
  auto attempt = [&attempts](const std::string& entry) {
    if (!attempts.empty()) {
      attempts += "；";
    }
    attempts += entry;
  };

  // a. env OPENCUDA_REPO_ROOT —— 显式覆盖（若设且存在）。
  const char* env_root = ::getenv("OPENCUDA_REPO_ROOT");
  if (env_root != nullptr && env_root[0] != '\0') {
    const std::string path = std::string(env_root) + "/" + rel;
    if (PathFileExists(path)) {
      if (trace != nullptr) *trace = "env OPENCUDA_REPO_ROOT → " + path;
      return path;
    }
    attempt("env OPENCUDA_REPO_ROOT=" + std::string(env_root) + " → " + path + " 不存在");
  } else {
    attempt("env OPENCUDA_REPO_ROOT 未设置");
  }

  // b. 烘焙的 OPENCUDA_REPO_ROOT（现行行为）。
#ifdef OPENCUDA_REPO_ROOT
  {
    const std::string path = std::string(OPENCUDA_REPO_ROOT) + "/" + rel;
    if (PathFileExists(path)) {
      if (trace != nullptr) *trace = "烘焙 OPENCUDA_REPO_ROOT → " + path;
      return path;
    }
    attempt("烘焙 OPENCUDA_REPO_ROOT=" + std::string(OPENCUDA_REPO_ROOT) + " → " + path +
            " 不存在");
  }
#else
  attempt("烘焙 OPENCUDA_REPO_ROOT 未定义");
#endif

  // c. 构建期副本（hermetic 兜底；按仓内相对布局镜像）。
  const std::string exe_dir = TestExecutableDir();
  if (!exe_dir.empty()) {
    const std::string path = exe_dir + "/" + rel;
    if (PathFileExists(path)) {
      if (trace != nullptr) *trace = "构建目录副本（hermetic）→ " + path;
      return path;
    }
    attempt("构建目录副本 " + path + " 不存在");
  } else {
    attempt("取不到可执行文件目录（/proc/self/exe）");
  }

  if (trace != nullptr) {
    *trace = "解析轨迹：" + attempts +
             "。补救：重跑构建（opencuda_test_asset_copies 会刷新副本），"
             "或 export OPENCUDA_REPO_ROOT=<活源码树根>";
  }
  return std::string();
}

// tolerance.json 的仓内相对路径（唯一真相源，AGENTS.md §9.2）。
inline const char* const kToleranceJsonRepoPath = "tests/differential/tolerance.json";

// tolerance.json 的解析 —— 三个收敛点（gemm_tolerance.h / gemm_half_tolerance.h /
// test_cudnn_observed_ops.cc 的 LoadCudnnTolerance）共用。
//
// 顺序（任务书 SA-0127 §二.2 钉死）：
//   a. env OPENCUDA_TOLERANCE_JSON（若设且存在）—— 显式覆盖，最高优先；
//   b. 烘焙 OPENCUDA_REPO_ROOT + tests/differential/tolerance.json（现行行为）；
//   c. <executable_dir>/tolerance.json —— 构建期副本，**平铺**在构建目录根
//      （与 CMakeLists.txt opencuda_test_asset_copies 的副本布局钉死一致）
//      → hermetic 兜底；
//   d. 全失败 → 返回空串。
//
// 失败时：*trace 与 LastToleranceResolveTrace() 同时写入「（解析轨迹：…）」后缀 ——
// 前者给 helper 打 stderr，后者给 SKIP 调用点拼接（24 处调用点统一走这条路）。
// 成功时：LastToleranceResolveTrace() 清空（防陈旧轨迹误导）。
inline std::string ResolveToleranceJsonPath(std::string* trace) {
  std::string attempts;
  auto attempt = [&attempts](const std::string& entry) {
    if (!attempts.empty()) {
      attempts += "；";
    }
    attempts += entry;
  };

  // a. env OPENCUDA_TOLERANCE_JSON —— 显式覆盖（若设且存在）。
  const char* env_tol = ::getenv("OPENCUDA_TOLERANCE_JSON");
  if (env_tol != nullptr && env_tol[0] != '\0') {
    const std::string path(env_tol);
    if (PathFileExists(path)) {
      LastToleranceResolveTrace().clear();
      if (trace != nullptr) *trace = "env OPENCUDA_TOLERANCE_JSON → " + path;
      return path;
    }
    attempt("env OPENCUDA_TOLERANCE_JSON=" + path + " 不存在");
  } else {
    attempt("env OPENCUDA_TOLERANCE_JSON 未设置");
  }

  // b. 烘焙的 OPENCUDA_REPO_ROOT（现行行为，向后兼容）。
#ifdef OPENCUDA_REPO_ROOT
  {
    const std::string path = std::string(OPENCUDA_REPO_ROOT) + "/" + kToleranceJsonRepoPath;
    if (PathFileExists(path)) {
      LastToleranceResolveTrace().clear();
      if (trace != nullptr) *trace = "烘焙 OPENCUDA_REPO_ROOT → " + path;
      return path;
    }
    attempt("烘焙 OPENCUDA_REPO_ROOT=" + std::string(OPENCUDA_REPO_ROOT) + " → " + path +
            " 不存在");
  }
#else
  attempt("烘焙 OPENCUDA_REPO_ROOT 未定义");
#endif

  // c. 构建期副本（hermetic 兜底；**平铺**布局 —— 副本在构建目录根，
  //    与测试二进制同目录）。
  const std::string exe_dir = TestExecutableDir();
  if (!exe_dir.empty()) {
    const std::string path = exe_dir + "/tolerance.json";
    if (PathFileExists(path)) {
      LastToleranceResolveTrace().clear();
      if (trace != nullptr) *trace = "构建目录副本（hermetic）→ " + path;
      return path;
    }
    attempt("构建目录副本 " + path + " 不存在");
  } else {
    attempt("取不到可执行文件目录（/proc/self/exe）");
  }

  // d. 全失败 → 空串 + 带轨迹的理由（stderr 与 SKIP 理由共用）。
  const std::string full = "（解析轨迹：" + attempts +
                           "。补救：重跑构建生成副本，"
                           "或 export OPENCUDA_TOLERANCE_JSON=<tolerance.json 绝对路径>）";
  LastToleranceResolveTrace() = full;
  if (trace != nullptr) *trace = full;
  return std::string();
}

}  // namespace test
}  // namespace opencuda

#endif  // OPENCUDA_TESTS_UNIT_TEST_TOLERANCE_PATH_H_
