// OpenCuda · 单元测试 · fp16/bf16 GEMM 的**容差档位**（唯一来源：tolerance.json）
//
// 任务：T-kernel-fp16-bf16-gemm · SA-0094
//
// 与 gemm_tolerance.h（fp32）同款纪律：容差**现场读**
// tests/differential/tolerance.json 的 models.cublas_lt_gemm.{fp16,bf16}，
// 读不到就跳过测试 —— **不用**写死的数字兜底（AGENTS.md §9.2，
// 「不允许测试与矩阵漂移」）。本批**不新造档位**（任务书 §一 #3）。

#ifndef OPENCUDA_TESTS_UNIT_KERNELS_GEMM_HALF_TOLERANCE_H_
#define OPENCUDA_TESTS_UNIT_KERNELS_GEMM_HALF_TOLERANCE_H_

#include <cstdio>
#include <cstdlib>
#include <string>

#include "kernels/gemm_tolerance.h"   // Tolerance 结构体
#include "test_tolerance_path.h"      // SA-0127：tolerance.json 路径三级解析（hermetic 兜底）

namespace opencuda {
namespace kernel_test {

// 从 tolerance.json 的 models.cublas_lt_gemm 段读指定 dtype 档位（"fp16"/"bf16"）。
// 返回 false → 读不到 / 解析失败（调用方应跳过测试）。
//
// SA-0127：路径解析与 gemm_tolerance.h 同款收敛到 ResolveToleranceJsonPath
// （env 覆盖 → 烘焙 REPO_ROOT → 构建目录副本）；烘焙树死了不再假 SKIP。
// **签名不变**（并行批依赖）。
inline bool LoadHalfTolerance(const char* dtype_key, Tolerance* out) {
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

  const std::string model = "\"cublas_lt_gemm\"";
  const size_t model_at = text.find(model);
  if (model_at == std::string::npos) {
    return false;
  }
  const std::string key = std::string("\"") + dtype_key + "\"";
  const size_t dtype_at = text.find(key, model_at);
  if (dtype_at == std::string::npos) {
    return false;
  }
  const size_t rtol_at = text.find("\"rtol\"", dtype_at);
  const size_t atol_at = text.find("\"atol\"", dtype_at);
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

inline bool LoadFp16Tolerance(Tolerance* out) {
  return LoadHalfTolerance("fp16", out);
}

inline bool LoadBf16Tolerance(Tolerance* out) {
  return LoadHalfTolerance("bf16", out);
}

}  // namespace kernel_test
}  // namespace opencuda

#endif  // OPENCUDA_TESTS_UNIT_KERNELS_GEMM_HALF_TOLERANCE_H_
