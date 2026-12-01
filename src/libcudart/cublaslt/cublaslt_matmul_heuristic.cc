// OpenCuda · cuBLASLt · 算法的 heuristics 查询（转发实现）
//
// 任务：T-cublas-forward · SA-0014
//
// ── 本文件负责的符号 ────────────────────────────────────────────────────────
//
//   cublasLtMatmulAlgoGetHeuristic —— 查询「哪些算法能跑这个 GEMM」
//                      （coverage.csv：P1，实测 1 次）
//
// ── 为什么这个符号是 M2 的核心 ──────────────────────────────────────────────
//
// AGENTS.md §4.4 的风险表里有一条：「cuBLASLt heuristics 行为不同」——
// 「行为逼近比『实现一个 GEMM』更难」。官方的 heuristics 会按当前 GPU、
// 当前形状、当前 workspace 上限挑出一个**具体的算法配置**
// （tile / splitK / reduction scheme / cta swizzling / stages / …）。
//
// PyTorch 实际取的是**第一个**结果（index 0）并照它下发。
// 所以将来我们自己实现 GEMM 时：数值对齐**不够**，heuristics 的**选择**也要对齐，
// 否则「数值能过但性能与行为对不上，且无从诊断」。
//
// → 因此本符号**必须原样转发**，不得替换成「我们自己挑算法」。
//   这正是本阶段要保住的东西。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D）：只有 libcublasLt.so.13 导出它 → 库标识 "cublasLt"。
//
// ── M2 阶段一的边界：只做转发 ──────────────────────────────────────────────
//
//   * **不做本地参数校验**（官方自己判 requestedAlgoCount ≤ 0 等）。
//   * **不改写返回值** —— 官方返回 CUBLAS_STATUS_NOT_SUPPORTED(15) 时
//     「当前配置没有可用 heuristic」是一个**有意义**的答案，转发层必须原样保留。
//   * **不加工 heuristicResultsArray** —— 那是官方的出参数组，
//     每个元素含 algo 描述符、workspaceSize、state、wavesCount。
//     我们只负责把指针送下去，绝不预填、绝不拷贝、绝不改写。
//
// ── 官方的一个反直觉行为（SA-0015 实测）────────────────────────────────────
//
// 形状不匹配的 heuristics 查询，官方**照样返回 SUCCESS**，而且**照样返回
// 7 个算法**（不是 0 个）。
//
// → 这正是「不要自己加参数校验」的最好例子：若我们按直觉写成「形状不匹配就
//   返回 CUBLAS_STATUS_INVALID_VALUE」，就与官方不一致了。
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

// 查询可用的矩阵乘算法。heuristicResultsArray 是出参数组，由官方填写；
// returnAlgoCount 是出参，写回实际填了几个。
//
// ⚠️ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cublasStatus_t cublasLtMatmulAlgoGetHeuristic(cublasLtHandle_t lightHandle, cublasLtMatmulDesc_t operationDesc, cublasLtMatrixLayout_t Adesc, cublasLtMatrixLayout_t Bdesc, cublasLtMatrixLayout_t Cdesc, cublasLtMatrixLayout_t Ddesc, cublasLtMatmulPreference_t preference, int requestedAlgoCount, cublasLtMatmulHeuristicResult_t heuristicResultsArray[], int* returnAlgoCount) {
  return OPENCUDA_FORWARD_LIBRARY("cublasLt", cublasLtMatmulAlgoGetHeuristic, lightHandle, operationDesc, Adesc, Bdesc, Cdesc, Ddesc, preference, requestedAlgoCount, heuristicResultsArray, returnAlgoCount);
}
