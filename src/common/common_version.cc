#include "common/common_version.h"

#include <cstdio>

#include "opencuda/opencuda_version.h"

namespace opencuda {
namespace common {

std::string ShortVersionString() { return std::string(OPENCUDA_VERSION_STRING); }

const char* CudaBaseline() { return OPENCUDA_CUDA_BASELINE; }

std::string VersionString() {
  std::string branch = "unknown";
#ifdef OPENCUDA_BRANCH
  branch = OPENCUDA_BRANCH;
#endif
  char buf[128];
  std::snprintf(buf, sizeof(buf), "%s (cuda %s, branch %s)", OPENCUDA_VERSION_STRING,
                OPENCUDA_CUDA_BASELINE, branch.c_str());
  return std::string(buf);
}

}  // namespace common
}  // namespace opencuda
