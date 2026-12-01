// OpenCuda · libcudart · device · 设备查询与属性读取（转发实现）
//
// ── 本文件负责的符号 ────────────────────────────────────────────────────────
//
//   cudaGetDevice                    —— 取当前设备号（P0，实测 5739 次/模型运行）
//   cudaGetDeviceCount               —— 取设备总数（P0，实测 3 次）
//   cudaDeviceGetAttribute           —— 读设备属性
//   cudaDeviceGetStreamPriorityRange —— 读流的优先级区间
//
// ── 为什么 cudaGetDevice 单独要说一句 ────────────────────────────────────────
//
// 它是 coverage.csv 里**调用频次最高**的符号（实测 5739 次，一次 ResNet-50 推理；
//  稳态单次推理 2198 次）。框架在每次张量分配 / 算子下发前都会问一句「当前设备是几」。
//
// 因此这一路的**性能与计数准确性**最关键：
//   * 计数 —— 转发层每次经过都打点（§6.2「转发层即探针」），coverage.csv 的 calls 列
//     就来自这里。打点坏了，覆盖率矩阵全是假数据。
//   * 性能 —— 转发层是「解析（带缓存）→ 归属自检 → 打点 → 调用」四步，
//     其中 dlsym 结果有缓存（AGENTS.md §5.3「懒加载 + 缓存」），所以稳态下
//     不重复 dlsym。这里**不做任何本地快路径** —— 一旦我们自己做「当前设备号」的
//     缓存，就会与官方的设备切换语义脱节（cudaSetDevice 之后必须立刻看到新值），
//     那是**语义重实现**，超出 M1 的范围。
//
// ── M1 的边界：只转发，不重实现 ────────────────────────────────────────────
//
//   * **不做本地参数校验** —— 校验是官方的语义。我们若自己判「出参为 NULL 就返回
//     cudaErrorInvalidValue」，就会与官方不一致（实测官方对 `cudaGetDevice(nullptr)`
//     返回 1 = cudaErrorInvalidValue，但对 `cudaDeviceGetStreamPriorityRange(nullptr,
//     nullptr)` 返回 **0** —— 官方根本不查这两个出参）。我们自己加校验就会在后者上
//     与官方不一致 → 框架按 cudaError_t 的**具体值**分支时走错路径
//     （AGENTS.md §6.2「错误码必须透传」）。
//   * **不改写返回值** —— 官方返回什么就返回什么，包括非 0 的错误码。
//   * **不做参数加工** —— int* / enum / int 一律原样送到官方。
//
// 计数（转发层即覆盖率探针，§6.2）在转发路径上**自动完成**，不需要手写。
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

// ── cudaGetDevice ───────────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:1681）：
//
//   extern __host__ __cudart_builtin__ cudaError_t CUDARTAPI
//       cudaGetDevice(int *device);
//
// 出参 device 由**官方**写入（当前设备号）。我们只透传指针，不预写、不校验。
//
// ⚠️ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cudaError_t cudaGetDevice(int* device) {
  return OPENCUDA_FORWARD_CUDA(cudaGetDevice, device);
}

// ── cudaGetDeviceCount ──────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:1277）：
//
//   extern __host__ __cudart_builtin__ cudaError_t CUDARTAPI
//       cudaGetDeviceCount(int *count);
//
// 出参 count 由官方写入（设备总数）。
extern "C" cudaError_t cudaGetDeviceCount(int* count) {
  return OPENCUDA_FORWARD_CUDA(cudaGetDeviceCount, count);
}

// ── cudaDeviceGetAttribute ──────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:1324）：
//
//   extern __host__ __cudart_builtin__ cudaError_t CUDARTAPI
//       cudaDeviceGetAttribute(int *value, enum cudaDeviceAttr attr, int device);
//
// 出参 value 由官方写入（属性值）。attr 与 device 是**入参**，原样透传。
//
// ⚠️ 参数里的 `enum cudaDeviceAttr` 在 C++ 下就是 `cudaDeviceAttr`
//    （官方头文件写的是 C 风格的 `enum X`，C++ 里 enum 名本身就是类型名），
//    所以签名用 `cudaDeviceAttr` 即可 —— decltype 取到的类型与官方逐字节一致。
extern "C" cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int device) {
  return OPENCUDA_FORWARD_CUDA(cudaDeviceGetAttribute, value, attr, device);
}

// ── cudaDeviceGetStreamPriorityRange ───────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:568）：
//
//   extern __host__ __cudart_builtin__ cudaError_t CUDARTAPI
//       cudaDeviceGetStreamPriorityRange(int *leastPriority, int *greatestPriority);
//
// 两个出参都由官方写入（优先级区间，least ≥ greatest）。
extern "C" cudaError_t cudaDeviceGetStreamPriorityRange(int* leastPriority, int* greatestPriority) {
  return OPENCUDA_FORWARD_CUDA(cudaDeviceGetStreamPriorityRange, leastPriority, greatestPriority);
}
