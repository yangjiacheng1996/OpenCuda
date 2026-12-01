#include "common/common_path.h"

#include <cstdio>
#include <cstdlib>
#include <sys/stat.h>

namespace opencuda {
namespace common {

std::string RealLibDir() {
  const char* env = std::getenv("OPENCUDA_REAL_LIB_DIR");
  if (env != nullptr && *env != '\0') {
    return std::string(env);
  }
#ifdef OPENCUDA_DEFAULT_REAL_LIB_DIR
  return std::string(OPENCUDA_DEFAULT_REAL_LIB_DIR);
#else
  return std::string("/opt/opencuda/cuda-real");
#endif
}

std::string JoinPath(const std::string& dir, const std::string& name) {
  if (dir.empty()) {
    return name;
  }
  if (name.empty()) {
    return dir;
  }
  if (dir.back() == '/') {
    return dir + name;
  }
  return dir + "/" + name;
}

std::string DirName(const std::string& path) {
  const size_t pos = path.find_last_of('/');
  if (pos == std::string::npos) {
    return std::string(".");
  }
  if (pos == 0) {
    return std::string("/");
  }
  return path.substr(0, pos);
}

std::string BaseName(const std::string& path) {
  const size_t pos = path.find_last_of('/');
  if (pos == std::string::npos) {
    return path;
  }
  return path.substr(pos + 1);
}

bool FileExists(const std::string& path) {
  struct stat st;
  if (::stat(path.c_str(), &st) != 0) {
    return false;
  }
  // 只接受普通文件：目录虽然 stat 成功，但不能 dlopen。
  return S_ISREG(st.st_mode) != 0;
}

bool ReadFile(const std::string& path, std::string* out) {
  if (out == nullptr) {
    return false;
  }
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) {
    return false;
  }
  out->clear();
  char buf[8192];
  size_t n = 0;
  while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) {
    out->append(buf, n);
  }
  const bool ok = std::ferror(f) == 0;
  std::fclose(f);
  if (!ok) {
    out->clear();
  }
  return ok;
}

}  // namespace common
}  // namespace opencuda
