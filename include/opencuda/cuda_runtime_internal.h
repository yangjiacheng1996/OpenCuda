// OpenCuda · CUDA Runtime **内部入口**声明
//
// ════════════════════════════════════════════════════════════════════════════
//  为什么需要这个文件（一个实测得来的、必须记录下来的坑）
// ════════════════════════════════════════════════════════════════════════════
//
// 官方 libcudart.so.13 导出一批 `__cuda*` 符号（实测 nm -D：15 个），
// 其中 **9 个被框架直接引用**（实测 readelf --dyn-syms libtorch_cuda.so）：
//
//     __cudaGetKernel            __cudaLaunchKernel
//     __cudaPopCallConfiguration __cudaPushCallConfiguration
//     __cudaRegisterFatBinary    __cudaRegisterFatBinaryEnd
//     __cudaRegisterFunction     __cudaRegisterVar
//     __cudaUnregisterFatBinary
//
// 这些是 **nvcc 生成的代码**与**框架**进入 CUDA Runtime 的**内部入口**
// （AGENTS.md §4.2 的 coverage.csv 里 `__cudaLaunchKernel` 就在 P0 名单上：
// 实测一次模型运行被调用 67 次）。
//
// **问题**：它们的声明在官方头文件里，但被条件编译挡住了：
//
//   * `__cudaLaunchKernel` / `__cudaLaunchKernel_ptsz` / `__cudaGetKernel`
//     在 `crt/device_functions.h`，位于 `#if defined(__CUDACC__)` 之内
//     —— 而我们用**纯 g++** 编译（AGENTS.md §8.2：统一 gcc/g++，不用 nvcc 编 .cc）；
//   * `__cudaPopCallConfiguration` / `__cudaRegister*` 在 `crt/host_runtime.h`，
//     位于 `#if !defined(__CUDA_INTERNAL_COMPILATION__)` 之内 —— 我们不是内部编译；
//   * 强行 `#define __CUDA_INCLUDE_COMPILER_INTERNAL_HEADERS__` 去包含它们会
//     触发 NVIDIA 的 `#warning`，而且 `crt/device_functions.h` 在纯 g++ 下会
//     因为 `__DEVICE_HOST_FUNCTIONS_STATIC_DECL__` 未定义而**编译失败**
//     （实测：`error: '__DEVICE_HOST_FUNCTIONS_STATIC_DECL__' does not name a type`）。
//
// **解法**：在本文件里**逐字抄写这些入口的声明**（签名与官方一致），
// 让纯 g++ 也能拿到正确的函数指针类型。
//
// 合规（AGENTS.md §7.2）：
//   * 「引用 NVIDIA 官方头文件时，只复制声明（API 签名），不复制实现」
//     —— 本文件**只有声明**，没有一行实现；
//   * 不反编译、不提取官方实现细节、不把官方二进制入库；
//   * 每条声明都注明了它在官方头文件里的**确切出处**（文件 + 行号 + 原文），
//     便于逐条复核。
//
// **ABI 零变更**：这些声明的签名与官方**逐字一致**（参数类型、顺序、返回类型），
// 所以函数指针的 ABI 与官方实现完全相同。

#ifndef OPENCUDA_CUDA_RUNTIME_INTERNAL_H_
#define OPENCUDA_CUDA_RUNTIME_INTERNAL_H_

#include <cuda_runtime_api.h>

// 官方头文件里这些声明位于 `extern "C" {}` 块内（cuda_runtime_api.h 第 283 行起），
// 所以这里必须用 extern "C" —— 否则 C++ 名字修饰会让符号名对不上。
extern "C" {

// 出处：crt/device_functions.h:2930
//   extern "C" cudaError_t CUDARTAPI __cudaGetKernel(cudaKernel_t *, const void *);
cudaError_t __cudaGetKernel(cudaKernel_t* kernel, const void* func);

// 出处：crt/device_functions.h:2932-2939
//   extern "C"  cudaError_t CUDARTAPI __cudaLaunchKernel(
//           cudaKernel_t kernel, dim3 gridDim, dim3 blockDim,
//           void **args, size_t sharedMem, cudaStream_t stream);
cudaError_t __cudaLaunchKernel(cudaKernel_t kernel, dim3 gridDim, dim3 blockDim, void** args,
                               size_t sharedMem, cudaStream_t stream);

// 出处：crt/device_functions.h:2941-2948（与上面同参，只是 per-thread stream 变体）
cudaError_t __cudaLaunchKernel_ptsz(cudaKernel_t kernel, dim3 gridDim, dim3 blockDim, void** args,
                                    size_t sharedMem, cudaStream_t stream);

// 出处：crt/host_runtime.h:86-91
//   extern "C" cudaError_t CUDARTAPI __cudaPopCallConfiguration(
//     dim3 *gridDim, dim3 *blockDim, size_t *sharedMem, void *stream);
//
// 注意第四个参数是 `void*`（不是 cudaStream_t）—— 与官方一致，不要「顺手改成」
// cudaStream_t：两者在 x86-64 上 ABI 相同，但语义上官方就是 void*。
cudaError_t __cudaPopCallConfiguration(dim3* gridDim, dim3* blockDim, size_t* sharedMem,
                                        void* stream);

// 出处：crt/device_functions.h:2924-2927
//   extern "C" __host__ __device__ unsigned CUDARTAPI __cudaPushCallConfiguration(
//           dim3 gridDim, dim3 blockDim = 1, size_t sharedMem = 0,
//           struct CUstream_st *stream = 0);
//
// 返回类型是 **unsigned**（不是 cudaError_t）—— 官方如此，抄错会让调用方
// 把返回值当成错误码判断。
unsigned __cudaPushCallConfiguration(dim3 gridDim, dim3 blockDim, size_t sharedMem,
                                    struct CUstream_st* stream);

// 出处：crt/host_runtime.h:189-191
//   extern void** CUDARTAPI __cudaRegisterFatBinary(void *fatCubin);
void** __cudaRegisterFatBinary(void* fatCubin);

// 出处：crt/host_runtime.h:193-195
//   extern void CUDARTAPI __cudaRegisterFatBinaryEnd(void **fatCubinHandle);
void __cudaRegisterFatBinaryEnd(void** fatCubinHandle);

// 出处：crt/host_runtime.h:197-199
//   extern void CUDARTAPI __cudaUnregisterFatBinary(void **fatCubinHandle);
void __cudaUnregisterFatBinary(void** fatCubinHandle);

// 出处：crt/host_runtime.h:201-210
//   extern void CUDARTAPI __cudaRegisterVar(
//           void **fatCubinHandle, char *hostVar, char *deviceAddress,
//           const char *deviceName, int ext, size_t size, int constant, int global);
void __cudaRegisterVar(void** fatCubinHandle, char* hostVar, char* deviceAddress,
                       const char* deviceName, int ext, size_t size, int constant, int global);

// 出处：crt/host_runtime.h:246-257
//   extern void CUDARTAPI __cudaRegisterFunction(
//           void **fatCubinHandle, const char *hostFun, char *deviceFun,
//           const char *deviceName, int thread_limit, uint3 *tid, uint3 *bid,
//           dim3 *bDim, dim3 *gDim, int *wSize);
void __cudaRegisterFunction(void** fatCubinHandle, const char* hostFun, char* deviceFun,
                            const char* deviceName, int thread_limit, uint3* tid, uint3* bid,
                            dim3* bDim, dim3* gDim, int* wSize);

}  // extern "C"

#endif  // OPENCUDA_CUDA_RUNTIME_INTERNAL_H_
