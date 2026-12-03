/* OpenCuda · SA-0033 · 图 API 结构体宽度/偏移守卫
 *
 * 为什么需要它
 * ------------
 * runtime 与 driver 的图节点参数结构体**宽度不同**，直接 memcpy 会静默读错字段：
 *
 *   struct cudaKernelNodeParams  (runtime)  = 56 B
 *   CUDA_KERNEL_NODE_PARAMS_v1   (driver 基名 ABI) = 56 B   ← 与 runtime 逐字节相同
 *   CUDA_KERNEL_NODE_PARAMS      (driver _v2 ABI) = 72 B   ← 多 kern@56 / ctx@64
 *
 *   struct cudaMemcpy3DParms     (runtime)  = 160 B
 *   CUDA_MEMCPY3D                (driver)   = 200 B   ← 差 40 B，必须逐字段转换
 *
 * 头文件 `cuda.h:160` 把 `cuGraphAddKernelNode` 重定向到 `cuGraphAddKernelNode_v2`，
 * 而 `libcuda.so.1` 的**基名 `cuGraphAddKernelNode` 是 v1 ABI** —— 取错符号就静默出错。
 *
 * 用法：
 *   nvcc -std=c++17 -O2 -I<cuda>/include -o struct_sizes struct_sizes.cu -lcuda -lcudart
 *   ./struct_sizes
 *
 * 把它接进单元测试（static_assert）就能在编译期挡住这类错误。
 */
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stddef.h>

int main(void)
{
    printf("--- kernel node params ---\n");
    printf("sizeof(struct cudaKernelNodeParams)   = %zu\n", sizeof(struct cudaKernelNodeParams));
    printf("sizeof(struct cudaKernelNodeParamsV2) = %zu\n", sizeof(struct cudaKernelNodeParamsV2));
    printf("sizeof(CUDA_KERNEL_NODE_PARAMS_v1)    = %zu\n", sizeof(CUDA_KERNEL_NODE_PARAMS_v1));
    printf("sizeof(CUDA_KERNEL_NODE_PARAMS)      = %zu\n", sizeof(CUDA_KERNEL_NODE_PARAMS));
    printf("sizeof(CUDA_KERNEL_NODE_PARAMS_v3)    = %zu\n", sizeof(CUDA_KERNEL_NODE_PARAMS_v3));
    printf("offsetof(cudaKernelNodeParams,func)           = %zu\n",
           offsetof(struct cudaKernelNodeParams, func));
    printf("offsetof(cudaKernelNodeParams,gridDim)        = %zu\n",
           offsetof(struct cudaKernelNodeParams, gridDim));
    printf("offsetof(cudaKernelNodeParams,blockDim)       = %zu\n",
           offsetof(struct cudaKernelNodeParams, blockDim));
    printf("offsetof(cudaKernelNodeParams,sharedMemBytes) = %zu\n",
           offsetof(struct cudaKernelNodeParams, sharedMemBytes));
    printf("offsetof(cudaKernelNodeParams,kernelParams)   = %zu\n",
           offsetof(struct cudaKernelNodeParams, kernelParams));
    printf("offsetof(cudaKernelNodeParams,extra)          = %zu\n",
           offsetof(struct cudaKernelNodeParams, extra));
    printf("offsetof(CUDA_KERNEL_NODE_PARAMS,kern)        = %zu\n",
           offsetof(CUDA_KERNEL_NODE_PARAMS, kern));
    printf("offsetof(CUDA_KERNEL_NODE_PARAMS,ctx)         = %zu\n",
           offsetof(CUDA_KERNEL_NODE_PARAMS, ctx));

    printf("--- memcpy / memset / host / instantiate node params ---\n");
    printf("sizeof(cudaMemcpy3DParms)              = %zu\n", sizeof(cudaMemcpy3DParms));
    printf("sizeof(CUDA_MEMCPY3D)                  = %zu\n", sizeof(CUDA_MEMCPY3D));
    printf("sizeof(CUDA_MEMCPY2D)                  = %zu\n", sizeof(CUDA_MEMCPY2D));
    printf("sizeof(cudaMemsetParams)               = %zu\n", sizeof(cudaMemsetParams));
    printf("sizeof(CUDA_MEMSET_NODE_PARAMS)        = %zu\n", sizeof(CUDA_MEMSET_NODE_PARAMS));
    printf("sizeof(cudaHostNodeParams)             = %zu\n", sizeof(cudaHostNodeParams));
    printf("sizeof(CUDA_HOST_NODE_PARAMS)          = %zu\n", sizeof(CUDA_HOST_NODE_PARAMS));
    printf("sizeof(cudaGraphInstantiateParams)     = %zu\n", sizeof(cudaGraphInstantiateParams));
    printf("sizeof(CUDA_GRAPH_INSTANTIATE_PARAMS)  = %zu\n", sizeof(CUDA_GRAPH_INSTANTIATE_PARAMS));
    printf("sizeof(cudaGraphNodeParams)            = %zu\n", sizeof(cudaGraphNodeParams));
    printf("sizeof(CUgraphNodeParams)              = %zu\n", sizeof(CUgraphNodeParams));
    printf("sizeof(cudaGraphEdgeData)              = %zu\n", sizeof(cudaGraphEdgeData));
    printf("sizeof(CUgraphEdgeData)                = %zu\n", sizeof(CUgraphEdgeData));

    printf("--- 判定 ---\n");
    printf("kernel node params: runtime(%zu) == v1(%zu) ? %s\n",
           sizeof(struct cudaKernelNodeParams), sizeof(CUDA_KERNEL_NODE_PARAMS_v1),
           sizeof(struct cudaKernelNodeParams) == sizeof(CUDA_KERNEL_NODE_PARAMS_v1)
               ? "YES -> 基名 ABI 可直接 memcpy" : "NO");
    printf("kernel node params: runtime(%zu) == v2(%zu) ? %s\n",
           sizeof(struct cudaKernelNodeParams), sizeof(CUDA_KERNEL_NODE_PARAMS),
           sizeof(struct cudaKernelNodeParams) == sizeof(CUDA_KERNEL_NODE_PARAMS)
               ? "YES" : "NO -> _v2 ABI 必须自己组装 72 B");
    printf("memcpy3D params  : runtime(%zu) == driver(%zu) ? %s\n",
           sizeof(cudaMemcpy3DParms), sizeof(CUDA_MEMCPY3D),
           sizeof(cudaMemcpy3DParms) == sizeof(CUDA_MEMCPY3D)
               ? "YES -> 可 memcpy" : "NO -> 必须逐字段转换");
    return 0;
}
