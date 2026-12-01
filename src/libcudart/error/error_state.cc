// OpenCuda · libcudart · error · 错误状态查询（转发实现）
//
// ── 本文件负责的符号 ────────────────────────────────────────────────────────
//
//   cudaGetLastError    —— 取**并清除**当前线程的最后错误（P0，实测 85 次）
//   cudaPeekAtLastError  —— 只取当前线程的最后错误，**不清除**（P2，长尾）
//
// ── 这两个是「每线程错误状态」的唯一读取入口 ────────────────────────────────
//
// 官方语义（公开文档口径 + 实测）：
//
//   * 状态是**线程局部**的（thread-local）—— 每个线程各有一份；
//   * `cudaGetLastError` 返回状态**并把它重置为 cudaSuccess**；
//   * `cudaPeekAtLastError` 只返回状态，**不重置**。
//
// ⚠️ 这条差异对我们的转发有直接影响：**两个符号必须各自独立地转发到官方**，
//    绝不能「用同一个缓存的值」或「自己实现一个线程局部变量」。
//    我们自己维护一份错误状态 = 实现 CUDA 的语义（而且必然与官方脱节：
//    官方在**任何** API 调用失败时都会设置这个状态，我们看不到那些调用）。
//    所以这里老老实实转发，让官方的线程局部状态自己管自己。
//
// 实测（官方，本机）：
//   cudaSetDevice(-1) → 101（cudaErrorInvalidDevice），并把线程的 last error 置为 101；
//   随后 cudaPeekAtLastError() → 101（再 peek 一次仍是 101，不清零）；
//   随后 cudaGetLastError()  → 101（取走），再 peek → 0（已被清除）。
//
// 框架（PyTorch）用 cudaGetLastError 做「上一次调用是否失败」的判定，
// 用 cudaPeekAtLastError 做「看一眼但别清掉」的判定 —— 语义错了会直接
// 让框架误判错误（§6.2「错误码必须透传」）。
//
// ── M1 的边界：只转发，不重实现 ────────────────────────────────────────────
//
//   * **不做本地状态缓存** —— 见上，缓存就等于自己实现错误状态。
//   * **不改写返回值** —— 官方返回什么就返回什么。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义。它**不区分注释与代码** —— 块注释里独占一行的
// 完整签名会被误判成「已实现的强定义」→ 弱符号兜底桩不再生成 → 产物里直接
// 缺这个符号 → 框架在动态链接阶段起不来。
// 所以本文件**只用 // 行注释**，且注释里绝不写「独占一行的完整签名」。

#include <cuda_runtime_api.h>

#include "opencuda/opencuda_forward_template.h"

// ── 转发**无参**的 CUDA Runtime 符号 ─────────────────────────────────────────
//
// 为什么不能直接用 OPENCUDA_FORWARD_CUDA：那个宏的展开是
//
//   ForwardCudart<decltype(&::sym)>(#sym, __VA_ARGS__)
//
// 无参调用时 __VA_ARGS__ 为空 → 展开成 `("cudaGetLastError", )` → 尾逗号 →
// 编译错误（实测："expected primary-expression before ')' token"）。
//
// 模板头文件是 SA-0007 的白名单，本 Agent 不得修改它，所以在这里定义一个
// **等价**宏：展开结果与 OPENCUDA_FORWARD_CUDA 完全一致（同一个 ForwardCudart、
// 同一个符号名字符串、同一套「解析 → 归属自检 → 打点 → 原样透传」语义），
// 只是没有那个尾逗号。
//
// ⚠️ 本文件早期版本在**本地**定义过同名宏 —— 那会造成跨文件重复定义，
//    且下一个实现无参符号的 Agent 还要再踩一次。
//    已收进公共模板头：include/opencuda/opencuda_forward_template.h
//    → OPENCUDA_FORWARD_CUDA_NOARG

// ── cudaGetLastError ────────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:1165）：
//
//   extern __host__ __cudart_builtin__ cudaError_t CUDARTAPI
//       cudaGetLastError(void);
//
// 取走并清除当前线程的最后错误。没有出参。
extern "C" cudaError_t cudaGetLastError(void) {
  return OPENCUDA_FORWARD_CUDA_NOARG(cudaGetLastError);
}

// ── cudaPeekAtLastError ─────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:1216）：
//
//   extern __host__ __cudart_builtin__ cudaError_t CUDARTAPI
//       cudaPeekAtLastError(void);
//
// 只看当前线程的最后错误，**不清除**。没有出参。
extern "C" cudaError_t cudaPeekAtLastError(void) {
  return OPENCUDA_FORWARD_CUDA_NOARG(cudaPeekAtLastError);
}
