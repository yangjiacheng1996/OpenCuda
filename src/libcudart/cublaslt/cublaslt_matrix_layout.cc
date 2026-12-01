// OpenCuda · cuBLASLt · 矩阵布局描述符（转发实现）
//
// 任务：T-cublas-forward · SA-0014
//
// ── 本文件负责的符号 ────────────────────────────────────────────────────────
//
//   cublasLtMatrixLayoutDestroy —— 销毁矩阵布局描述符（实测 3 次）
//
// 布局描述符描述「这个矩阵在显存里长什么样」：行数、列数、leading dimension、
// 数据类型、存储顺序（行主序 / 列主序）。
// PyTorch 每次 GEMM 会为 A / B / C / D 各建一个布局、跑完销毁 —— 所以实测 3 次
// （一次 GEMM 的三个中间布局）。
//
// ⚠️ 注意本组**没有** cublasLtMatrixLayoutCreate。
//   它不在 coverage.csv 的实测清单里（实测 0 次 —— PyTorch 走的是
//   cublasLtMatmul 的「布局由框架自己算好再传进来」这条路径），
//   所以本阶段不接管它。**不要顺手加**：AGENTS.md §6.1「调用图驱动」——
//   新增实现前要确认该符号在调用图中出现过，或有明确的保留理由。
//   将来若要接管，需要先在 coverage.csv 里补一行并说明理由。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D）：只在 libcublasLt.so.13 里 → 库标识 "cublasLt"。
//
// ── M2 阶段一的边界：只做转发 ──────────────────────────────────────────────
//
//   * **不做本地参数校验** —— 官方对 NULL 布局描述符返回
//     CUBLAS_STATUS_SUCCESS(0)（实测）。我们若自己判空返回 INVALID_VALUE，
//     就与官方不一致了。
//   * **不改写返回值**。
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

// 销毁矩阵布局描述符。
//
// ⚠️ 官方对 NULL 布局返回 SUCCESS —— 我们不校验，原样透传。
//
// ⚠️ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t matLayout) {
  return OPENCUDA_FORWARD_LIBRARY("cublasLt", cublasLtMatrixLayoutDestroy, matLayout);
}
