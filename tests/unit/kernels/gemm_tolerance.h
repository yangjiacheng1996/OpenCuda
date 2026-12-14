// OpenCuda · 单元测试 · fp32 GEMM 的**容差档位**（唯一来源：tolerance.json）
//
// 任务：T-m2-gemm-fp32 · SA-0019
//
// ── 为什么容差要从文件里读，而不是写在测试里 ─────────────────────────────────
//
// AGENTS.md §9.2：「数值比较用容差，容差必须写进 coverage.csv 的 tolerance 字段，
// 并在测试代码里引用**同一份配置**，**不允许测试与矩阵漂移**」。
//
// 本项目的**唯一**容差真相是 tests/differential/tolerance.json 里的
// models.cublas_lt_gemm.fp32：
//
//     "fp32": { "rtol": 1.0e-05, "atol": 1.0e-04 }
//
// 所以测试**现场读它**。
//
// ⚠️ 读不到就**跳过**测试（返回 false），**不用**一份写死的数字兜底 ——
//    写死就等于「另写一份容差」，那正是要避免的漂移来源。

#ifndef OPENCUDA_TESTS_UNIT_KERNELS_GEMM_TOLERANCE_H_
#define OPENCUDA_TESTS_UNIT_KERNELS_GEMM_TOLERANCE_H_

#include <cstdio>
#include <cstdlib>
#include <string>

#include "test_tolerance_path.h"  // SA-0127：tolerance.json 路径三级解析（hermetic 兜底）

namespace opencuda {
namespace kernel_test {

// 一个「数值比较」的容差档位。
struct Tolerance {
  double rtol = 0.0;
  double atol = 0.0;
};

// 从 tests/differential/tolerance.json 读 models.cublas_lt_gemm.fp32 档位。
//
// 返回 false → 读不到 / 解析失败（调用方应跳过测试，不要用兜底数字）。
//
// SA-0127：路径解析收敛到 ResolveToleranceJsonPath —— env OPENCUDA_TOLERANCE_JSON
// 覆盖 → 烘焙 OPENCUDA_REPO_ROOT → 构建目录副本（每次构建刷新）。烘焙树死了不再
// 假 SKIP；全失败时解析轨迹打 stderr 并写入 LastToleranceResolveTrace()（SKIP
// 调用点拼接它 —— 「理由要能指路」）。**签名不变**（并行批依赖）。
inline bool LoadFp32Tolerance(Tolerance* out) {
  std::string trace;
  const std::string path = ::opencuda::test::ResolveToleranceJsonPath(&trace);
  if (path.empty()) {
    std::fprintf(stderr, "    [tol] %s\n", trace.c_str());
    return false;
  }
  std::FILE* file = std::fopen(path.c_str(), "rb");
  if (file == nullptr) {
    std::fprintf(stderr,
                 "    [tol] 打不开 %s（解析器确认其存在 —— 查权限/竞态）\n",
                 path.c_str());
    return false;
  }
  std::string text;
  char buffer[4096];
  size_t got = 0;
  while ((got = std::fread(buffer, 1, sizeof(buffer), file)) > 0) {
    text.append(buffer, got);
  }
  std::fclose(file);

  // 先定位 "cublas_lt_gemm" 段，再在它**之后**找 "fp32" 档位。
  const size_t model = text.find("\"cublas_lt_gemm\"");
  if (model == std::string::npos) {
    return false;
  }
  const size_t fp32 = text.find("\"fp32\"", model);
  if (fp32 == std::string::npos) {
    return false;
  }
  const size_t rtol_at = text.find("\"rtol\"", fp32);
  const size_t atol_at = text.find("\"atol\"", fp32);
  if (rtol_at == std::string::npos || atol_at == std::string::npos) {
    return false;
  }
  const size_t rtol_colon = text.find(':', rtol_at);
  const size_t atol_colon = text.find(':', atol_at);
  if (rtol_colon == std::string::npos || atol_colon == std::string::npos) {
    return false;
  }
  char* end = nullptr;
  out->rtol = std::strtod(text.c_str() + rtol_colon + 1, &end);
  if (end == text.c_str() + rtol_colon + 1) {
    return false;
  }
  out->atol = std::strtod(text.c_str() + atol_colon + 1, &end);
  if (end == text.c_str() + atol_colon + 1) {
    return false;
  }
  return out->rtol > 0.0 && out->atol > 0.0;
}

}  // namespace kernel_test
}  // namespace opencuda

#endif  // OPENCUDA_TESTS_UNIT_KERNELS_GEMM_TOLERANCE_H_
