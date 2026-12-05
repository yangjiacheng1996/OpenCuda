#include "forward/forward_manifest.h"

#include <cstdlib>
#include <sstream>
#include <vector>

#include "common/common_log.h"
#include "common/common_path.h"

namespace opencuda {
namespace forward {

const char* const kManifestFileName = "real_libs.manifest";

namespace {

// 去掉首尾空白（清单是人手写的，可能有多余空格）。
std::string Trim(const std::string& in) {
  size_t begin = 0;
  size_t end = in.size();
  while (begin < end && (in[begin] == ' ' || in[begin] == '\t' || in[begin] == '\r' ||
                         in[begin] == '\n')) {
    ++begin;
  }
  while (end > begin && (in[end - 1] == ' ' || in[end - 1] == '\t' || in[end - 1] == '\r' ||
                         in[end - 1] == '\n')) {
    --end;
  }
  return in.substr(begin, end - begin);
}

std::vector<std::string> SplitFields(const std::string& line) {
  std::vector<std::string> fields;
  std::istringstream stream(line);
  std::string field;
  while (stream >> field) {
    fields.push_back(field);
  }
  return fields;
}

// 清单里的路径可能是相对的（相对改名区目录）。这里统一成绝对路径 ——
// dlopen 相对路径会走 CWD，行为不可预期。
std::string MakeAbsolute(const std::string& path, const std::string& base_dir) {
  if (!path.empty() && path[0] == '/') {
    return path;
  }
  return common::JoinPath(base_dir, path);
}

}  // namespace

Manifest LoadManifest() {
  Manifest manifest;

  std::string manifest_path;
  const char* env = std::getenv("OPENCUDA_REAL_LIB_MANIFEST");
  if (env != nullptr && *env != '\0') {
    manifest_path = std::string(env);
  } else {
    manifest_path = common::JoinPath(common::RealLibDir(), kManifestFileName);
  }
  manifest.path = manifest_path;

  std::string content;
  if (!common::ReadFile(manifest_path, &content)) {
    // 清单不存在是**正常状态**（改名区还没准备），不是错误。
    manifest.loaded = false;
    manifest.error = "清单不存在: " + manifest_path;
    return manifest;
  }

  std::istringstream stream(content);
  std::string line;
  int line_no = 0;
  while (std::getline(stream, line)) {
    ++line_no;
    const std::string trimmed = Trim(line);
    if (trimmed.empty() || trimmed[0] == '#') {
      continue;
    }
    const std::vector<std::string> fields = SplitFields(trimmed);
    if (fields.size() < 2) {
      // 记下来但不中断：一份坏清单不该让整个转发层起不来。
      common::LogWarn("real_libs.manifest 第 " + std::to_string(line_no) +
                      " 行字段不足，已跳过: " + trimmed);
      continue;
    }
    RealLibraryEntry entry;
    entry.soname = fields[0];
    entry.real_path = MakeAbsolute(fields[1], common::RealLibDir());
    entry.patched_soname = fields.size() >= 3 ? fields[2] : std::string();
    manifest.entries[entry.soname] = entry;
  }

  manifest.loaded = true;
  return manifest;
}

std::string FindRealLibraryPath(const std::string& soname) {
  // 优先级（SA-0078 起，根治「manifest 陈旧」陷阱 —— 已踩 6 次）：
  //
  //   ① <改名区>/<soname>.real 存在（常规文件） → 用它（来源标注 dir）
  //   ② 否则 manifest 条目 → 用它（来源标注 manifest）
  //   ③ 否则 → 空串（调用方报「找不到官方库 …」，语义与从前一致）
  //
  // 为什么目录优先于 manifest：manifest 钉的是**绝对路径**，构建目录换代后
  // （如 cp -r 旧 cuda-real）条目仍指向**旧目录**的副本 → 转发层会静默从旧
  // 目录加载，「产物认为自己在用新目录」是错的。OPENCUDA_REAL_LIB_DIR 是调用
  // 方声明的**权威目录**：那里有同名 .real 就必须用它。manifest 只作
  // 「副本名不符合默认命名约定」（如 libcudart.so.13.0.real）时的 fallback。
  const std::string dir_candidate =
      common::JoinPath(common::RealLibDir(), soname + ".real");
  if (common::FileExists(dir_candidate)) {
    return dir_candidate;
  }

  // ② fallback：manifest 条目。
  //
  // ⚠️ 注意语义：**条目在就直接返回，不检查文件存在性** —— 这是本函数在
  // SA-0078 之前的既有失败语义：存在性检查与错误消息（「改名副本不存在:
  // <路径>」）由调用方 forward_library.cc 负责。不在这里改成「返回空串」，
  // 否则失败时的错误码/日志会变（AGENTS §5.3：错误语义不得变更）。
  const Manifest manifest = LoadManifest();
  if (manifest.loaded) {
    const auto it = manifest.entries.find(soname);
    if (it != manifest.entries.end()) {
      return it->second.real_path;
    }
  }

  // ③ 两处都没有 → 空串（调用方报 kLibraryNotFound）。
  return std::string();
}

}  // namespace forward
}  // namespace opencuda
