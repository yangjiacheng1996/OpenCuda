// OpenCuda · cuBLASLt · heuristics 搜索偏好（转发实现）
//
// 任务：T-cublas-forward · SA-0014
//
// ── 本文件负责的符号 ────────────────────────────────────────────────────────
//
//   cublasLtMatmulPreferenceSetAttribute —— 设置搜索偏好（实测 5 次）
//   cublasLtMatmulPreferenceDestroy      —— 销毁搜索偏好（实测 1 次）
//
// 偏好描述符管的是「heuristics 怎么搜」：搜索模式（BEST_FIT /
// LIMITED_BY_ALGO_ID）、workspace 上限、是否允许自定义选项等。
// PyTorch 每次 GEMM 前都会新建偏好、设 workspace 上限与搜索模式、跑完销毁。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D）：两者都只在 libcublasLt.so.13 里 → 库标识 "cublasLt"。
//
// ── M2 阶段一的边界：只做转发 ──────────────────────────────────────────────
//
//   * **不做本地参数校验** —— 官方自己判 attr 是否受支持、buf 大小是否匹配。
//     实测：官方对 NULL 偏好描述符的 SetAttribute 返回
//     CUBLAS_STATUS_INVALID_VALUE(7)，而 Destroy(NULL) 返回 SUCCESS(0)。
//     我们不预判，两条路径都原样透传。
//   * **不改写返回值**、**不加工 buf 与 sizeInBytes**。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 用正则扫 src/libcudart/** 下的强定义，
// 以便跳过为这些符号生成弱符号兜底桩。该正则按「行首的完整定义形态」匹配，
// 因此**块注释里独占一行的签名会被误判**成已实现 → 该符号不再生成兜底桩
// → 产物里缺这个符号 → 框架链接期起不来。
//
// 所以本文件**只用 // 行注释**，并且不在注释里写出完整形态的签名。

#include <cublasLt.h>

#include "opencuda/opencuda_forward_template.h"

// 设置 heuristics 搜索偏好。buf 指向属性值（大小由 sizeInBytes 给出），
// attr 说明这是哪个偏好项。
//
// ⚠️ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cublasStatus_t cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t pref, cublasLtMatmulPreferenceAttributes_t attr, const void* buf, size_t sizeInBytes) {
  return OPENCUDA_FORWARD_LIBRARY("cublasLt", cublasLtMatmulPreferenceSetAttribute, pref, attr, buf, sizeInBytes);
}

// 销毁 heuristics 搜索偏好。
//
// ⚠️ 官方对 NULL 偏好返回 SUCCESS —— 我们不校验，原样透传。
//
// ⚠️ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t pref) {
  return OPENCUDA_FORWARD_LIBRARY("cublasLt", cublasLtMatmulPreferenceDestroy, pref);
}
