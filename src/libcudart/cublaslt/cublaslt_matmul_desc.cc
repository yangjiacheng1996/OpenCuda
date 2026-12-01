// OpenCuda · cuBLASLt · 矩阵乘描述符（转发实现）
//
// 任务：T-cublas-forward · SA-0014
//
// ── 本文件负责的符号 ────────────────────────────────────────────────────────
//
//   cublasLtMatmulDescSetAttribute —— 设置矩阵乘描述符的属性（实测 4 次）
//   cublasLtMatmulDescDestroy      —— 销毁矩阵乘描述符（实测 1 次）
//
// 描述符里装着「这次 GEMM 怎么算」的全部元信息：compute type、scale type、
// pointer mode、转置标志（TRANSA / TRANSB）等。
// PyTorch 每次 addmm / linear 都会新建一个描述符、设几个属性、跑完销毁。
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D）：两者都只在 libcublasLt.so.13 里 → 库标识 "cublasLt"。
//
// ── M2 阶段一的边界：只做转发 ──────────────────────────────────────────────
//
//   * **不做本地参数校验** —— 校验是官方的语义。官方对 NULL 描述符的实测行为：
//       cublasLtMatmulDescSetAttribute(NULL, ...) → CUBLAS_STATUS_INVALID_VALUE(7)
//       cublasLtMatmulDescDestroy(NULL)          → CUBLAS_STATUS_SUCCESS(0)
//     注意这两个**不一样**！销毁 NULL 描述符官方返回 SUCCESS。
//     我们若自己加一层「描述符为空就返回 INVALID_VALUE」，销毁路径就会与官方
//     不一致（我们返回 7，官方返回 0）—— 而框架按 cublasStatus_t 的具体值分支，
//     改写等于违约（§6.2「错误码必须透传」）。
//   * **不改写返回值**、**不加工 buf** —— buf 是官方读入的属性值，
//     原样送下去。
//   * **不加工 sizeInBytes** —— 它是官方校验「buf 的大小对不对」的依据，
//     我们不能替它改。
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

// 设置矩阵乘描述符的属性。buf 指向属性值（大小由 sizeInBytes 给出），
// attr 说明这是哪个属性。
//
// ⚠️ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t matmulDesc, cublasLtMatmulDescAttributes_t attr, const void* buf, size_t sizeInBytes) {
  return OPENCUDA_FORWARD_LIBRARY("cublasLt", cublasLtMatmulDescSetAttribute, matmulDesc, attr, buf, sizeInBytes);
}

// 销毁矩阵乘描述符。
//
// ⚠️ 官方对 NULL 描述符返回 SUCCESS —— 我们不校验，原样透传。
//
// ⚠️ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t matmulDesc) {
  return OPENCUDA_FORWARD_LIBRARY("cublasLt", cublasLtMatmulDescDestroy, matmulDesc);
}
