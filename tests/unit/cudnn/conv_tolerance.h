// OpenCuda · 单元测试 · cuDNN 自算卷积的**容差档位**（唯一来源：tolerance.json）
//
// 任务：T-cudnn-ownconv-expand · SA-0138
//
// ── 为什么从文件读而不是写在测试里 ─────────────────────────────────────────
//
// 与 gemm_tolerance.h 同一纪律（AGENTS.md §9.2「不允许测试与矩阵漂移」）：
// 唯一容差真相 = tests/differential/tolerance.json 的 **models.cudnn_conv** 段
// （SA-0138 建档：bf16/fp16/fp32 三档， derivation 注明实测来源）。
// 测试现场读它；读不到就 **SKIP**（不用写死的数字兜底）。

#ifndef OPENCUDA_TESTS_UNIT_CUDNN_CONV_TOLERANCE_H_
#define OPENCUDA_TESTS_UNIT_CUDNN_CONV_TOLERANCE_H_

#include <cstdio>
#include <cstdlib>
#include <string>

#include "kernels/gemm_tolerance.h"   // Tolerance 结构体 + 解析路径（SA-0127）
#include "test_tolerance_path.h"

namespace opencuda {
namespace cudnn_test {

// 从 tests/differential/tolerance.json 读 models.cudnn_conv.<dtype> 档位。
// dtype ∈ {"fp32", "fp16", "bf16"}。
//
// 返回 false → 读不到 / 解析失败 / 该 dtype 档不存在（调用方应 SKIP，
// 不要用兜底数字 —— 与 gemm_tolerance.h 的 LoadFp32Tolerance 同语义）。
inline bool LoadConvTolerance(const char* dtype, kernel_test::Tolerance* out) {
  if (dtype == nullptr || out == nullptr) {
    return false;
  }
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

  // 先定位 "cudnn_conv" 段，再在它**之后**找 dtype 档（与 gemm_tolerance.h
  // 的两段定位同构 —— 防止误读其它段里的同名键）。
  const std::string section_key = std::string("\"cudnn_conv\"");
  const size_t section = text.find(section_key);
  if (section == std::string::npos) {
    return false;
  }
  const std::string dtype_key = std::string("\"") + dtype + "\"";
  const size_t tier = text.find(dtype_key, section);
  if (tier == std::string::npos) {
    return false;
  }
  const size_t rtol_at = text.find("\"rtol\"", tier);
  const size_t atol_at = text.find("\"atol\"", tier);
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
  return out->rtol >= 0.0 && out->atol >= 0.0;
}

}  // namespace cudnn_test
}  // namespace opencuda

#endif  // OPENCUDA_TESTS_UNIT_CUDNN_CONV_TOLERANCE_H_
