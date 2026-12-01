// OpenCuda · libcudart · module · 函数名与参数布局查询（转发实现）
//
// ── 本文件负责的符号 ────────────────────────────────────────────────────────
//
//   cudaFuncGetName      —— 取函数的**名字**（出参：名字字符串指针）
//   cudaFuncGetParamInfo —— 取 kernel 参数在设备端布局里的**偏移与大小**（出参）
//
// 官方声明（cuda_runtime_api.h）：
//
//   extern __host__ __cudart_builtin__ cudaError_t CUDARTAPI
//       cudaFuncGetName(const char **name, const void *func);                    // :4056
//
//   extern __host__ __cudart_builtin__ cudaError_t CUDARTAPI
//       cudaFuncGetParamInfo(const void *func, size_t paramIndex,
//                             size_t *paramOffset, size_t *paramSize);            // :4079
//
// 两个都是 coverage.csv 里的 **P2 长尾**（resnet50 实测 0 次），
// 但属于 libcudart 的公开 API，必须有导出面。
//
// ── 出参必须**原样透传指针** ────────────────────────────────────────────────
//
// 这两个符号都是**出参型**：官方往调用方给的缓冲里写值。
//
//   cudaFuncGetName      → 写 `*name`（一个指向官方内部字符串常量的指针）
//   cudaFuncGetParamInfo → 写 `*paramOffset` 与 `*paramSize`
//
// 所以转发时**只把指针本身送过去**，绝不：
//
//   * 解引用它（那是调用方的内存，不是我们的）；
//   * 预填默认值（官方在错误路径上**不写**出参 —— 实测出参保持哨兵值；
//     我们若预填，就等于把「官方没写」变成了「我们写了」，掩盖了官方行为）；
//   * 事后回读并校验（那是**我们**在替官方做语义判断）。
//
// 官方实测行为（用于设计测试的判据，不是用来断言的期望值）：
//
//   cudaFuncGetName(name=NULL, 合法 func)   → 1  (cudaErrorInvalidValue)
//   cudaFuncGetName(合法 name, func=NULL)   → 98 (cudaErrorInvalidDeviceFunction)
//   cudaFuncGetName(合法 name, 非 kernel)   → 400 (cudaErrorInvalidResourceHandle)
//   cudaFuncGetParamInfo(func=NULL, ...)    → 98，且**不写**两个出参
//   cudaFuncGetParamInfo(合法 func, idx 越界) → 1，且**不写**两个出参
//
// ── M1 的边界：只转发，不重实现 ────────────────────────────────────────────
//
//   * **不做本地参数校验** —— 校验是官方的语义（§6.2「错误码必须透传」）。
//   * **不改写返回值**、**不做参数加工** —— 一律原样透传。
//
// ⚠️ 注释里**不要**写独占一行的完整签名（`extern "C" ... (...) {`）：
//    tools/forward/gen_forwarders.py 的自动扫描用正则扫 src/libcudart/**，
//    它不区分注释与代码 —— 块注释里的签名会被误判成「已实现的强定义」，
//    于是弱符号兜底桩不再生成，产物里直接**缺这个符号**，框架链接期起不来。
//    本文件全部用 `//` 行注释（行注释不会被那个正则命中）。

#include <cuda_runtime_api.h>

#include "opencuda/opencuda_forward_template.h"

// 取函数名。名字字符串由官方写入 `*name`（指针原样透传，不解引用）。
//
// ⚠️ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cudaError_t cudaFuncGetName(const char** name, const void* func) {
  return OPENCUDA_FORWARD_CUDA(cudaFuncGetName, name, func);
}

// 取 kernel 参数在设备端参数布局里的偏移与大小。两个出参指针原样透传。
//
// ⚠️ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cudaError_t cudaFuncGetParamInfo(const void* func, size_t paramIndex, size_t* paramOffset, size_t* paramSize) {
  return OPENCUDA_FORWARD_CUDA(cudaFuncGetParamInfo, func, paramIndex, paramOffset, paramSize);
}
