// OpenCuda · cuBLASLt · GEMM 的执行（转发实现）
//
// 任务：T-cublas-forward · SA-0014
//
// ── 本文件负责的符号 ────────────────────────────────────────────────────────
//
//   cublasLtMatmul —— cuBLASLt 的矩阵乘入口
//                      （coverage.csv：P1，实测 1 次；PyTorch 实际用的入口）
//
// ── 归属哪个库 ──────────────────────────────────────────────────────────────
//
// 官方实测（nm -D，pip 落位 nvidia/cu13/lib）：
//
//   libcublasLt.so.13  导出 cublasLtMatmul
//   libcublas.so.13    【不】导出 cublasLtMatmul
//
// → 本符号必须走库标识 "cublasLt"（转发层映射到官方 soname libcublasLt.so.13）。
//
//   ⚠️ 用错库标识不只是「解析不到」：dlsym(handle, sym) 会**顺着依赖**找，
//      所以用 "cublas" 去解析 cublasLtMatmul 反而可能**解析到**
//      （在 libcublasLt 的改名副本里）—— 然后被转发层的**归属自检**拒绝
//      （§5.3：符号必须属于本次加载的那份库）→ 转发失败。
//      归属自检在这里是**保护**，不是障碍。
//
// ── M2 阶段一的边界：只做转发，不实现 GEMM 语义 ────────────────────────────
//
// AGENTS.md §3.1「未实现的函数转发给官方库」；本阶段不实现任何 GEMM 计算。
// 所以本文件：
//
//   * **不做本地参数校验** —— 校验是官方的语义。我们若自己判「desc 为空就返回
//     CUBLAS_STATUS_INVALID_VALUE」，就预设了官方的校验顺序与错误码。框架
//     （PyTorch）是按 cublasStatus_t 的**具体值**分支的（§6.2「错误码必须透传」），
//     改写会让它走错恢复路径。
//   * **不改写返回值** —— 官方返回什么就返回什么，包括非 0 的错误码。
//   * **不做参数加工** —— 描述符、矩阵指针、workspace、stream 一律原样送下去。
//
// ── ⚠️ 官方的一个「会段错误」的输入（SA-0015 实测，本组最重要的坑）──────────
//
// 官方在 cublasLtMatmul 收到 **NULL 的 operationDesc** 时**直接段错误**
// （进程挂掉，不是返回错误码）。
//
// 后果有两层：
//
//   1. **实现侧**：我们绝不能自己去解引用 desc（更不能加「desc 为空就返回
//      INVALID_VALUE」这种校验）—— 那会与官方**不一致**，而且框架按错误码分支
//      时会走错路径。透传就是透传。
//   2. **测试侧**：单元测试**不能**包含「desc=NULL」这个用例 —— 官方会段错误，
//      整个测试进程挂掉，后面的用例全跑不了。改测 **NULL handle**
//      （官方返回 CUBLAS_STATUS_NOT_INITIALIZED(1)，且不会崩）。
//      → 实测（见交付说明）：官方对 handle 的检查**先于** desc 的解引用，
//        所以 handle=NULL 时安全返回 1。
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

// 执行一次矩阵乘：D = alpha * op(A) * op(B) + beta * op(C)。
//
// 参数全部原样透传：描述符、矩阵数据指针、布局描述符、alpha/beta 标量指针、
// 算法描述符、workspace 及其大小、stream。
//
// ⚠️ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cublasStatus_t cublasLtMatmul(cublasLtHandle_t lightHandle, cublasLtMatmulDesc_t computeDesc, const void* alpha, const void* A, cublasLtMatrixLayout_t Adesc, const void* B, cublasLtMatrixLayout_t Bdesc, const void* beta, const void* C, cublasLtMatrixLayout_t Cdesc, void* D, cublasLtMatrixLayout_t Ddesc, const cublasLtMatmulAlgo_t* algo, void* workspace, size_t workspaceSizeInBytes, cudaStream_t stream) {
  return OPENCUDA_FORWARD_LIBRARY("cublasLt", cublasLtMatmul, lightHandle, computeDesc, alpha, A, Adesc, B, Bdesc, beta, C, Cdesc, D, Ddesc, algo, workspace, workspaceSizeInBytes, stream);
}
