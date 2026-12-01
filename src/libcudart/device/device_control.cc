// OpenCuda · libcudart · device · 设备选择与全局同步（转发实现）
//
// ── 本文件负责的符号 ────────────────────────────────────────────────────────
//
//   cudaSetDevice          —— 切换当前设备（P2，长尾，但属于公开 API 的基本盘）
//   cudaDeviceReset        —— 销毁当前设备上的全部资源（P2，长尾）
//   cudaDeviceSynchronize  —— 等待当前设备上**所有**流的工作完成（P0）
//
// ── 为什么 cudaDeviceSynchronize 是 P0 ──────────────────────────────────────
//
// coverage.csv 实测：一次 ResNet-50 推理里被调用 2 次（稳态单次推理 1 次），
// 由 `aten::conv2d` 触发。它的返回值语义（cudaSuccess / cudaErrorNotReady / …）
// 被框架按**具体值**分支 —— 所以绝不能改写错误码（§6.2「错误码必须透传」）。
//
// 它与 `cudaStreamSynchronize`（stream 组，SA-0010）不是一回事：
//   * cudaStreamSynchronize  等**某一个流**；
//   * cudaDeviceSynchronize 等**当前设备上的所有流**（含别的流、别的上下文）。
// 框架在「推理结束、等所有 GPU 工作落地」的节点用后者。
//
// ── M1 的边界：只转发，不重实现 ────────────────────────────────────────────
//
//   * **不做本地参数校验** —— `cudaSetDevice` 的参数合法性由官方判定
//     （实测官方对 device = -1 返回 101 = cudaErrorInvalidDevice）。
//     我们若自己判「device < 0 就返回某个错误码」，很可能与官方的**具体值**不同
//     → 框架按 cudaError_t 的具体值分支时走错恢复路径（§6.2）。
//   * **不改写返回值** —— 官方返回什么就返回什么。
//   * **不做参数加工** —— int / void 一律原样送到官方。
//
// ⚠️ cudaDeviceReset 是**破坏性**的（官方文档口径：销毁当前设备上所有资源）。
//    它在这里只是「转发」这一个动作 —— 我们不替官方决定何时调用它。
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
// 无参调用时 __VA_ARGS__ 为空 → 展开成 `("cudaDeviceReset", )` → 尾逗号 →
// 编译错误（实测："expected primary-expression before ')' token"）。
//
// → 用模板头文件里为此准备的 **OPENCUDA_FORWARD_CUDA_NOARG**
//   （展开结果与 OPENCUDA_FORWARD_CUDA 完全一致：同一个 ForwardCudart、
//    同一个符号名字符串、同一套「解析 → 归属自检 → 打点 → 原样透传」语义，
//    只是没有那个尾逗号）。
//
// ⚠️ 本文件早期版本在**本地**定义过同名宏 —— 那会造成跨文件重复定义，
//    且下一个实现无参符号的 Agent 还要再踩一次。已收进公共模板头。

// ── cudaSetDevice ───────────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:1659）：
//
//   extern __host__ cudaError_t CUDARTAPI cudaSetDevice(int device);
//
// 切换**调用线程**的当前设备。官方会为该设备建立主上下文（primary context）。
//
// ⚠️ 这是**线程局部**的状态：官方文档口径，同一进程的不同线程可以有各自的当前设备。
//    我们不缓存、不镜像这个状态（缓存就等于自己实现了一套设备语义）。
extern "C" cudaError_t cudaSetDevice(int device) {
  return OPENCUDA_FORWARD_CUDA(cudaSetDevice, device);
}

// ── cudaDeviceReset ─────────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:330）：
//
//   extern __host__ cudaError_t CUDARTAPI cudaDeviceReset(void);
//
// 销毁当前设备上的全部资源并重置该设备的状态。破坏性操作 —— 官方自己决定
// 它的语义（哪些资源被销毁、错误码怎么给），我们只转发这一次调用。
extern "C" cudaError_t cudaDeviceReset(void) {
  return OPENCUDA_FORWARD_CUDA_NOARG(cudaDeviceReset);
}

// ── cudaDeviceSynchronize ───────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:352）：
//
//   extern __host__ __cudart_builtin__ cudaError_t CUDARTAPI
//       cudaDeviceSynchronize(void);
//
// 阻塞直到当前设备上**所有**流的工作完成。没有出参。
extern "C" cudaError_t cudaDeviceSynchronize(void) {
  return OPENCUDA_FORWARD_CUDA_NOARG(cudaDeviceSynchronize);
}
