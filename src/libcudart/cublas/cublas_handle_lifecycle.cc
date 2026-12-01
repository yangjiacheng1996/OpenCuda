// OpenCuda · cuBLAS · handle 的创建（转发实现）
//
// 任务：T-cublas-forward · SA-0014
//
// ── 本文件负责的符号 ────────────────────────────────────────────────────────
//
//   cublasCreate_v2  —— 经典 cuBLAS API 的 handle 创建（coverage.csv：P1，实测 1 次）
//
// ── 归属哪个库（转发时必须说对，否则解析不到）──────────────────────────────
//
// 官方实测（nm -D，pip 落位 nvidia/cu13/lib）：
//
//   libcublas.so.13    导出 cublasCreate_v2
//   libcublasLt.so.13  【不】导出 cublasCreate_v2
//
// 所以本符号必须走库标识 "cublas"（转发层映射到官方 soname libcublas.so.13，
// 见 src/forward/forward_symbol.h 的库标识↔soname 映射表）。
//
// ⚠️ 反过来，7 个 cublasLt* 符号住在 libcublasLt.so.13 里，必须走 "cublasLt"。
//    这不是风格问题而是**功能问题**：转发层的「归属自检」要求解析到的符号
//    必须属于**本次加载的那份库**（§5.3「反查符号归属，确认拿到的是官方那份
//    而不是我们自己」）。用错库标识时，要么解析不到，要么解析到但归属不符
//    → 被自检拒绝 → 转发失败。
//
// ── M2 阶段一的边界：只做转发，不实现 GEMM 语义 ────────────────────────────
//
// AGENTS.md §3.1「未实现的函数转发给官方库」；本阶段（cuBLAS 接入转发层）
// 不实现任何 GEMM 计算。所以：
//
//   * **不做本地参数校验** —— 校验是官方的语义。我们若自己加一层「handle 指针
//     为空就返回 CUBLAS_STATUS_INVALID_VALUE」，就等于**预设**了官方的校验顺序
//     与错误码。框架（PyTorch）是按 cublasStatus_t 的**具体值**分支的
//     （§6.2「错误码必须透传」），改写会让它走错恢复路径。
//   * **不改写返回值** —— 官方返回什么就返回什么，包括非 0 的错误码。
//   * **不做参数加工** —— 句柄指针原样送下去。
//
// ── 一个必须记住的官方事实（SA-0015 实测）──────────────────────────────────
//
// 官方头文件 cublas_api.h **只声明** cublasSgemm_v2，但 .so 里仍导出
// 无后缀的 cublasSgemm（旧原型）。调用它会打印
// "On entry to SGEMM parameter number 1 had an illegal value"，
// 然后**返回 SUCCESS 但结果全 0** —— 静默错误，比崩溃更危险。
//
// → **本项目不转发无后缀的 cublasSgemm**，也不在本文件里引入它。
//   将来若要转发经典 GEMM 入口，只能是 cublasSgemm_v2。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 用正则扫 src/libcudart/** 下的强定义，
// 以便跳过为这些符号生成弱符号兜底桩。该正则按「行首的完整定义形态」匹配，
// 因此**块注释里独占一行的签名会被误判**成已实现 → 该符号不再生成兜底桩
// → 产物里缺这个符号 → 框架链接期起不来。
//
// 所以本文件**只用 // 行注释**，并且不在注释里写出完整形态的签名。

#include <cublas_api.h>

#include "opencuda/opencuda_forward_template.h"

// 创建经典 cuBLAS handle。handle 是出参，句柄由官方写回。
extern "C" cublasStatus_t cublasCreate_v2(cublasHandle_t* handle) {
  return OPENCUDA_FORWARD_LIBRARY("cublas", cublasCreate_v2, handle);
}
