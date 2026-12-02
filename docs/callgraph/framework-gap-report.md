# 三大框架调用图 · 覆盖缺口报告

> 调用图: `all-models.merged.json`
> 覆盖率矩阵: `docs/callgraph/coverage.csv`（**只读**，本次不修改）
> 模型: resnet50(pytorch), vit_b16(pytorch), resnet50(tensorflow), transformer(tensorflow), cnn(jax), transformer(jax)

## 1. 各框架热点符号（按 calls）

### jax

| 模型 | 符号 | 库 | calls（一次模型运行） | 稳态单次推理 | 矩阵状态 |
| --- | --- | --- | --- | --- | --- |
| cnn-jax | `cudnnBackendCreateDescriptor` | cudnn | 23945 | 3 | forwarded |
| cnn-jax | `cudnnBackendDestroyDescriptor` | cudnn | 23939 | 3 | forwarded |
| cnn-jax | `cudnnBackendSetAttribute` | cudnn | 7441 | 9 | forwarded |
| cnn-jax | `cudnnBackendGetAttribute` | cudnn | 7215 | 0 | forwarded |
| cnn-jax | `cudnnBackendFinalize` | cudnn | 1983 | 3 | forwarded |
| transformer-jax | `cublasLtMatmulDescSetAttribute` | cublas | 760 | 0 | forwarded |
| transformer-jax | `cudaGetFuncBySymbol` | libcudart | 740 | 0 | forwarded |
| cnn-jax | `cublasLtMatrixLayoutSetAttribute` | cublas | 594 | 0 | （矩阵里没有） |
| cnn-jax | `cudaGetFuncBySymbol` | libcudart | 509 | 0 | forwarded |
| transformer-jax | `cublasLtMatmulAlgoConfigGetAttribute` | cublas | 315 | 0 | （矩阵里没有） |
| cnn-jax | `cublasLtMatrixLayoutDestroy` | cublas | 309 | 0 | forwarded |
| transformer-jax | `cublasLtMatmulAlgoConfigSetAttribute` | cublas | 280 | 0 | （矩阵里没有） |
| transformer-jax | `cublasLtMatrixLayoutGetAttribute` | cublas | 270 | 0 | （矩阵里没有） |
| cnn-jax | `cudnnBackendExecute` | cudnn | 251 | 3 | forwarded |
| cnn-jax | `cublasLtMatmulDescSetAttribute` | cublas | 193 | 0 | forwarded |
| transformer-jax | `cublasLtMatrixLayoutSetAttribute` | cublas | 144 | 0 | （矩阵里没有） |
| transformer-jax | `cudaPeekAtLastError` | libcudart | 143 | 0 | forwarded |
| transformer-jax | `cublasLtMatmul` | cublas | 140 | 0 | implemented |
| cnn-jax | `cublasLtMatmul` | cublas | 96 | 0 | implemented |
| cnn-jax | `cublasLtMatmulDescDestroy` | cublas | 95 | 0 | forwarded |

### pytorch

| 模型 | 符号 | 库 | calls（一次模型运行） | 稳态单次推理 | 矩阵状态 |
| --- | --- | --- | --- | --- | --- |
| resnet50-pytorch | `cudaGetDevice` | libcudart | 5739 | 2198 | forwarded |
| vit_b16-pytorch | `cudaGetDevice` | libcudart | 3613 | 1914 | forwarded |
| resnet50-pytorch | `cudnnBackendCreateDescriptor` | cudnn | 1364 | 1364 | forwarded |
| resnet50-pytorch | `cudnnBackendDestroyDescriptor` | cudnn | 1318 | 1318 | forwarded |
| resnet50-pytorch | `cudnnBackendSetAttribute` | cudnn | 918 | 918 | forwarded |
| resnet50-pytorch | `cudnnBackendGetAttribute` | cudnn | 431 | 431 | forwarded |
| resnet50-pytorch | `cudaStreamIsCapturing` | libcudart | 339 | 5 | forwarded |
| resnet50-pytorch | `cudaMemcpyAsync` | libcudart | 321 | 1 | forwarded |
| resnet50-pytorch | `cudaStreamSynchronize` | libcudart | 321 | 1 | forwarded |
| vit_b16-pytorch | `cublasLtMatmulPreferenceSetAttribute` | cublas | 245 | 245 | forwarded |
| resnet50-pytorch | `cudnnBackendFinalize` | cudnn | 237 | 237 | forwarded |
| vit_b16-pytorch | `cublasLtMatmulDescSetAttribute` | cublas | 196 | 196 | forwarded |
| vit_b16-pytorch | `cudaStreamIsCapturing` | libcudart | 188 | 16 | forwarded |
| vit_b16-pytorch | `cudaMemcpyAsync` | libcudart | 153 | 1 | forwarded |
| vit_b16-pytorch | `cudaStreamSynchronize` | libcudart | 153 | 1 | forwarded |
| vit_b16-pytorch | `cublasLtMatrixLayoutDestroy` | cublas | 147 | 147 | forwarded |
| vit_b16-pytorch | `cudaGetLastError` | libcudart | 123 | 103 | forwarded |
| resnet50-pytorch | `cudnnCreateTensorDescriptor` | cudnn | 106 | 106 | forwarded |
| resnet50-pytorch | `cudnnDestroyTensorDescriptor` | cudnn | 106 | 106 | forwarded |
| resnet50-pytorch | `cudnnSetStream` | cudnn | 106 | 106 | forwarded |

### tensorflow

| 模型 | 符号 | 库 | calls（一次模型运行） | 稳态单次推理 | 矩阵状态 |
| --- | --- | --- | --- | --- | --- |
| resnet50-tensorflow | `cudnnBackendCreateDescriptor` | cudnn | 49421 | 53 | forwarded |
| resnet50-tensorflow | `cudnnBackendDestroyDescriptor` | cudnn | 49355 | 53 | forwarded |
| resnet50-tensorflow | `cudnnBackendGetAttribute` | cudnn | 17837 | 0 | forwarded |
| resnet50-tensorflow | `cudnnBackendSetAttribute` | cudnn | 1859 | 159 | forwarded |
| resnet50-tensorflow | `cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags` | libcudart | 972 | 486 | （矩阵里没有） |
| resnet50-tensorflow | `cudnnBackendFinalize` | cudnn | 766 | 53 | forwarded |
| resnet50-tensorflow | `cudaLaunchKernel` | libcudart | 589 | 134 | forwarded |
| resnet50-tensorflow | `cublasLtMatrixLayoutSetAttribute` | cublas | 498 | 0 | （矩阵里没有） |
| resnet50-tensorflow | `cudaDeviceGetAttribute` | libcudart | 433 | 216 | forwarded |
| resnet50-tensorflow | `cublasLtMatmulPreferenceSetAttribute` | cublas | 372 | 0 | forwarded |
| resnet50-tensorflow | `cudaGetFuncBySymbol` | libcudart | 336 | 0 | forwarded |
| resnet50-tensorflow | `cudnnBackendExecute` | cudnn | 275 | 53 | forwarded |
| resnet50-tensorflow | `cublasLtMatrixLayoutDestroy` | cublas | 252 | 0 | forwarded |
| resnet50-tensorflow | `cublasLtMatmulDescSetAttribute` | cublas | 226 | 0 | forwarded |
| resnet50-tensorflow | `cudaGetDevice` | libcudart | 109 | 54 | forwarded |
| resnet50-tensorflow | `cudaFuncGetAttributes` | libcudart | 108 | 54 | forwarded |
| transformer-tensorflow | `cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags` | libcudart | 108 | 54 | （矩阵里没有） |
| transformer-tensorflow | `cudaLaunchKernel` | libcudart | 105 | 36 | forwarded |
| resnet50-tensorflow | `cudnnGetProperty` | cudnn | 93 | 0 | （矩阵里没有） |
| resnet50-tensorflow | `cublasLtCreate` | cublas | 89 | 0 | （矩阵里没有） |

## 2. 各框架**还没实现**的符号（矩阵里 status ≠ implemented）

| 框架 | 模型 | 符号 | 库 | calls | 矩阵 status | 矩阵 priority |
| --- | --- | --- | --- | --- | --- | --- |
| jax | cnn-jax | `cudnnBackendCreateDescriptor` | cudnn | 23945 | forwarded | P1 |
| jax | cnn-jax | `cudnnBackendDestroyDescriptor` | cudnn | 23939 | forwarded | P1 |
| jax | cnn-jax | `cudnnBackendSetAttribute` | cudnn | 7441 | forwarded | P1 |
| jax | cnn-jax | `cudnnBackendGetAttribute` | cudnn | 7215 | forwarded | P1 |
| jax | cnn-jax | `cudnnBackendFinalize` | cudnn | 1983 | forwarded | P1 |
| jax | transformer-jax | `cublasLtMatmulDescSetAttribute` | cublas | 760 | forwarded | P1 |
| jax | transformer-jax | `cudaGetFuncBySymbol` | libcudart | 740 | forwarded | P2 |
| jax | cnn-jax | `cublasLtMatrixLayoutSetAttribute` | cublas | 594 | （矩阵里没有） | - |
| jax | cnn-jax | `cudaGetFuncBySymbol` | libcudart | 509 | forwarded | P2 |
| jax | transformer-jax | `cublasLtMatmulAlgoConfigGetAttribute` | cublas | 315 | （矩阵里没有） | - |
| jax | cnn-jax | `cublasLtMatrixLayoutDestroy` | cublas | 309 | forwarded | P1 |
| jax | transformer-jax | `cublasLtMatmulAlgoConfigSetAttribute` | cublas | 280 | （矩阵里没有） | - |
| jax | transformer-jax | `cublasLtMatrixLayoutGetAttribute` | cublas | 270 | （矩阵里没有） | - |
| jax | cnn-jax | `cudnnBackendExecute` | cudnn | 251 | forwarded | P1 |
| jax | cnn-jax | `cublasLtMatmulDescSetAttribute` | cublas | 193 | forwarded | P1 |
| jax | transformer-jax | `cublasLtMatrixLayoutSetAttribute` | cublas | 144 | （矩阵里没有） | - |
| jax | transformer-jax | `cudaPeekAtLastError` | libcudart | 143 | forwarded | P2 |
| jax | cnn-jax | `cublasLtMatmulDescDestroy` | cublas | 95 | forwarded | P1 |
| jax | transformer-jax | `cublasLtMatmulAlgoCapGetAttribute` | cublas | 70 | （矩阵里没有） | - |
| jax | transformer-jax | `cublasLtMatmulDescGetAttribute` | cublas | 70 | （矩阵里没有） | - |
| jax | cnn-jax | `cudnnGraphVersionCheck` | cudnn | 68 | （矩阵里没有） | - |
| jax | cnn-jax | `cudnnOpsVersionCheck` | cudnn | 68 | （矩阵里没有） | - |
| jax | cnn-jax | `cudaPeekAtLastError` | libcudart | 43 | forwarded | P2 |
| jax | transformer-jax | `cublasLtGetVersion` | cublas | 36 | （矩阵里没有） | - |
| jax | transformer-jax | `cublasLtMatmulAlgoCheck` | cublas | 35 | （矩阵里没有） | - |
| jax | transformer-jax | `cublasLtMatmulAlgoInit` | cublas | 35 | （矩阵里没有） | - |
| jax | cnn-jax | `cublasLtCreate` | cublas | 24 | （矩阵里没有） | - |
| jax | transformer-jax | `cublasLtMatrixLayoutDestroy` | cublas | 24 | forwarded | P1 |
| jax | cnn-jax | `cublasLtMatmulPreferenceSetAttribute` | cublas | 18 | forwarded | P1 |
| jax | cnn-jax | `cublasLtMatrixTransform` | cublas | 12 | （矩阵里没有） | - |
| jax | cnn-jax | `cublasLtMatrixTransformDescDestroy` | cublas | 12 | （矩阵里没有） | - |
| jax | cnn-jax | `cublasLtMatrixTransformDescSetAttribute` | cublas | 12 | （矩阵里没有） | - |
| jax | cnn-jax | `cublasLtGetVersion` | cublas | 7 | （矩阵里没有） | - |
| jax | transformer-jax | `cublasLtMatmulAlgoGetHeuristic` | cublas | 6 | forwarded | P1 |
| jax | transformer-jax | `cublasLtMatmulDescDestroy` | cublas | 6 | forwarded | P1 |
| jax | transformer-jax | `cublasLtMatmulPreferenceDestroy` | cublas | 6 | forwarded | P1 |
| jax | transformer-jax | `cublasLtMatmulPreferenceSetAttribute` | cublas | 6 | forwarded | P1 |
| jax | cnn-jax | `cudnnSetStream` | cudnn | 6 | forwarded | P1 |
| jax | cnn-jax | `cublasLtMatmulAlgoGetHeuristic` | cublas | 3 | forwarded | P1 |
| jax | cnn-jax | `cublasLtMatmulPreferenceDestroy` | cublas | 3 | forwarded | P1 |
| jax | cnn-jax | `cudnnCreate` | cudnn | 3 | forwarded | P1 |
| jax | cnn-jax | `cusparseGetProperty` | cusparse | 3 | （矩阵里没有） | - |
| jax | transformer-jax | `cusparseGetProperty` | cusparse | 3 | （矩阵里没有） | - |
| jax | cnn-jax | `cudaRuntimeGetVersion` | libcudart | 3 | forwarded | P2 |
| jax | transformer-jax | `cudaRuntimeGetVersion` | libcudart | 3 | forwarded | P2 |
| jax | cnn-jax | `cudaGetDeviceCount` | libcudart | 2 | forwarded | P0 |
| jax | transformer-jax | `cudaGetDeviceCount` | libcudart | 2 | forwarded | P0 |
| jax | transformer-jax | `cublasCreate_v2` | cublas | 1 | forwarded | P1 |
| jax | cnn-jax | `cublasGetVersion_v2` | cublas | 1 | （矩阵里没有） | - |
| jax | transformer-jax | `cublasGetVersion_v2` | cublas | 1 | （矩阵里没有） | - |
| jax | transformer-jax | `cublasLtCreate` | cublas | 1 | （矩阵里没有） | - |
| jax | cnn-jax | `cufftGetVersion` | cufft | 1 | （矩阵里没有） | - |
| jax | transformer-jax | `cufftGetVersion` | cufft | 1 | （矩阵里没有） | - |
| pytorch | resnet50-pytorch | `cudaGetDevice` | libcudart | 5739 | forwarded | P0 |
| pytorch | vit_b16-pytorch | `cudaGetDevice` | libcudart | 3613 | forwarded | P0 |
| pytorch | resnet50-pytorch | `cudnnBackendCreateDescriptor` | cudnn | 1364 | forwarded | P1 |
| pytorch | resnet50-pytorch | `cudnnBackendDestroyDescriptor` | cudnn | 1318 | forwarded | P1 |
| pytorch | resnet50-pytorch | `cudnnBackendSetAttribute` | cudnn | 918 | forwarded | P1 |
| pytorch | resnet50-pytorch | `cudnnBackendGetAttribute` | cudnn | 431 | forwarded | P1 |
| pytorch | resnet50-pytorch | `cudaStreamIsCapturing` | libcudart | 339 | forwarded | P1 |
| pytorch | resnet50-pytorch | `cudaMemcpyAsync` | libcudart | 321 | forwarded | P0 |
| pytorch | resnet50-pytorch | `cudaStreamSynchronize` | libcudart | 321 | forwarded | P0 |
| pytorch | vit_b16-pytorch | `cublasLtMatmulPreferenceSetAttribute` | cublas | 245 | forwarded | P1 |
| pytorch | resnet50-pytorch | `cudnnBackendFinalize` | cudnn | 237 | forwarded | P1 |
| pytorch | vit_b16-pytorch | `cublasLtMatmulDescSetAttribute` | cublas | 196 | forwarded | P1 |
| pytorch | vit_b16-pytorch | `cudaStreamIsCapturing` | libcudart | 188 | forwarded | P1 |
| pytorch | vit_b16-pytorch | `cudaMemcpyAsync` | libcudart | 153 | forwarded | P0 |
| pytorch | vit_b16-pytorch | `cudaStreamSynchronize` | libcudart | 153 | forwarded | P0 |
| pytorch | vit_b16-pytorch | `cublasLtMatrixLayoutDestroy` | cublas | 147 | forwarded | P1 |
| pytorch | vit_b16-pytorch | `cudaGetLastError` | libcudart | 123 | forwarded | P0 |
| pytorch | resnet50-pytorch | `cudnnCreateTensorDescriptor` | cudnn | 106 | forwarded | P1 |
| pytorch | resnet50-pytorch | `cudnnDestroyTensorDescriptor` | cudnn | 106 | forwarded | P1 |
| pytorch | resnet50-pytorch | `cudnnSetStream` | cudnn | 106 | forwarded | P1 |
| pytorch | resnet50-pytorch | `cudnnSetTensorNdDescriptor` | cudnn | 106 | forwarded | P1 |
| pytorch | vit_b16-pytorch | `__cudaLaunchKernel` | libcudart | 100 | forwarded | P0 |
| pytorch | resnet50-pytorch | `cudaGetLastError` | libcudart | 85 | forwarded | P0 |
| pytorch | resnet50-pytorch | `__cudaLaunchKernel` | libcudart | 67 | forwarded | P0 |
| pytorch | vit_b16-pytorch | `cudnnBackendCreateDescriptor` | cudnn | 58 | forwarded | P1 |
| pytorch | vit_b16-pytorch | `cudnnBackendDestroyDescriptor` | cudnn | 56 | forwarded | P1 |
| pytorch | resnet50-pytorch | `cudnnBackendExecute` | cudnn | 53 | forwarded | P1 |
| pytorch | resnet50-pytorch | `cudnnBatchNormalizationForwardInference` | cudnn | 53 | forwarded | P1 |
| pytorch | vit_b16-pytorch | `cublasLtMatmulAlgoGetHeuristic` | cublas | 49 | forwarded | P1 |
| pytorch | vit_b16-pytorch | `cublasLtMatmulDescDestroy` | cublas | 49 | forwarded | P1 |
| pytorch | vit_b16-pytorch | `cublasLtMatmulPreferenceDestroy` | cublas | 49 | forwarded | P1 |
| pytorch | vit_b16-pytorch | `cudnnBackendSetAttribute` | cudnn | 36 | forwarded | P1 |
| pytorch | resnet50-pytorch | `cudaGetDriverEntryPointByVersion` | libcudart | 35 | forwarded | P2 |
| pytorch | vit_b16-pytorch | `cudaGetDriverEntryPointByVersion` | libcudart | 35 | forwarded | P2 |
| pytorch | vit_b16-pytorch | `cudaMalloc` | libcudart | 23 | forwarded | P0 |
| pytorch | vit_b16-pytorch | `cudnnBackendGetAttribute` | cudnn | 21 | forwarded | P1 |
| pytorch | resnet50-pytorch | `cudaMalloc` | libcudart | 18 | forwarded | P0 |
| pytorch | vit_b16-pytorch | `cudnnBackendFinalize` | cudnn | 9 | forwarded | P1 |
| pytorch | resnet50-pytorch | `cublasLtMatmulPreferenceSetAttribute` | cublas | 5 | forwarded | P1 |
| pytorch | resnet50-pytorch | `cublasLtMatmulDescSetAttribute` | cublas | 4 | forwarded | P1 |
| pytorch | resnet50-pytorch | `cublasLtMatrixLayoutDestroy` | cublas | 3 | forwarded | P1 |
| pytorch | resnet50-pytorch | `cudaGetDeviceCount` | libcudart | 3 | forwarded | P0 |
| pytorch | vit_b16-pytorch | `cudaGetDeviceCount` | libcudart | 3 | forwarded | P0 |
| pytorch | vit_b16-pytorch | `cudnnGetVersion` | cudnn | 2 | forwarded | P1 |
| pytorch | resnet50-pytorch | `cudaDeviceSynchronize` | libcudart | 2 | forwarded | P0 |
| pytorch | vit_b16-pytorch | `cudaDeviceSynchronize` | libcudart | 2 | forwarded | P0 |
| pytorch | resnet50-pytorch | `cudaGetDeviceProperties` | libcudart | 2 | uncovered | P2 |
| pytorch | vit_b16-pytorch | `cudaGetDeviceProperties` | libcudart | 2 | uncovered | P2 |
| pytorch | resnet50-pytorch | `cublasCreate_v2` | cublas | 1 | forwarded | P1 |
| pytorch | vit_b16-pytorch | `cublasCreate_v2` | cublas | 1 | forwarded | P1 |
| pytorch | resnet50-pytorch | `cublasLtMatmulAlgoGetHeuristic` | cublas | 1 | forwarded | P1 |
| pytorch | resnet50-pytorch | `cublasLtMatmulDescDestroy` | cublas | 1 | forwarded | P1 |
| pytorch | resnet50-pytorch | `cublasLtMatmulPreferenceDestroy` | cublas | 1 | forwarded | P1 |
| pytorch | vit_b16-pytorch | `cudnnBackendExecute` | cudnn | 1 | forwarded | P1 |
| pytorch | resnet50-pytorch | `cudnnCreate` | cudnn | 1 | forwarded | P1 |
| pytorch | vit_b16-pytorch | `cudnnCreate` | cudnn | 1 | forwarded | P1 |
| pytorch | resnet50-pytorch | `cudnnGetVersion` | cudnn | 1 | forwarded | P1 |
| pytorch | vit_b16-pytorch | `cudnnSetStream` | cudnn | 1 | forwarded | P1 |
| pytorch | resnet50-pytorch | `cudaDeviceGetStreamPriorityRange` | libcudart | 1 | forwarded | P2 |
| pytorch | vit_b16-pytorch | `cudaDeviceGetStreamPriorityRange` | libcudart | 1 | forwarded | P2 |
| tensorflow | resnet50-tensorflow | `cudnnBackendCreateDescriptor` | cudnn | 49421 | forwarded | P1 |
| tensorflow | resnet50-tensorflow | `cudnnBackendDestroyDescriptor` | cudnn | 49355 | forwarded | P1 |
| tensorflow | resnet50-tensorflow | `cudnnBackendGetAttribute` | cudnn | 17837 | forwarded | P1 |
| tensorflow | resnet50-tensorflow | `cudnnBackendSetAttribute` | cudnn | 1859 | forwarded | P1 |
| tensorflow | resnet50-tensorflow | `cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags` | libcudart | 972 | （矩阵里没有） | - |
| tensorflow | resnet50-tensorflow | `cudnnBackendFinalize` | cudnn | 766 | forwarded | P1 |
| tensorflow | resnet50-tensorflow | `cudaLaunchKernel` | libcudart | 589 | forwarded | P2 |
| tensorflow | resnet50-tensorflow | `cublasLtMatrixLayoutSetAttribute` | cublas | 498 | （矩阵里没有） | - |
| tensorflow | resnet50-tensorflow | `cudaDeviceGetAttribute` | libcudart | 433 | forwarded | P2 |
| tensorflow | resnet50-tensorflow | `cublasLtMatmulPreferenceSetAttribute` | cublas | 372 | forwarded | P1 |
| tensorflow | resnet50-tensorflow | `cudaGetFuncBySymbol` | libcudart | 336 | forwarded | P2 |
| tensorflow | resnet50-tensorflow | `cudnnBackendExecute` | cudnn | 275 | forwarded | P1 |
| tensorflow | resnet50-tensorflow | `cublasLtMatrixLayoutDestroy` | cublas | 252 | forwarded | P1 |
| tensorflow | resnet50-tensorflow | `cublasLtMatmulDescSetAttribute` | cublas | 226 | forwarded | P1 |
| tensorflow | resnet50-tensorflow | `cudaGetDevice` | libcudart | 109 | forwarded | P0 |
| tensorflow | resnet50-tensorflow | `cudaFuncGetAttributes` | libcudart | 108 | forwarded | P2 |
| tensorflow | transformer-tensorflow | `cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags` | libcudart | 108 | （矩阵里没有） | - |
| tensorflow | transformer-tensorflow | `cudaLaunchKernel` | libcudart | 105 | forwarded | P2 |
| tensorflow | resnet50-tensorflow | `cudnnGetProperty` | cudnn | 93 | （矩阵里没有） | - |
| tensorflow | resnet50-tensorflow | `cublasLtCreate` | cublas | 89 | （矩阵里没有） | - |
| tensorflow | resnet50-tensorflow | `cublasLtMatmulDescDestroy` | cublas | 82 | forwarded | P1 |
| tensorflow | transformer-tensorflow | `cublasSetPointerMode_v2` | cublas | 64 | （矩阵里没有） | - |
| tensorflow | resnet50-tensorflow | `cublasLtGetVersion` | cublas | 63 | （矩阵里没有） | - |
| tensorflow | resnet50-tensorflow | `cublasLtMatmulAlgoGetHeuristic` | cublas | 62 | forwarded | P1 |
| tensorflow | resnet50-tensorflow | `cublasLtMatmulPreferenceDestroy` | cublas | 62 | forwarded | P1 |
| tensorflow | transformer-tensorflow | `cudaDeviceGetAttribute` | libcudart | 49 | forwarded | P2 |
| tensorflow | transformer-tensorflow | `cublasGetPointerMode_v2` | cublas | 32 | （矩阵里没有） | - |
| tensorflow | transformer-tensorflow | `cublasSetStream_v2` | cublas | 32 | （矩阵里没有） | - |
| tensorflow | transformer-tensorflow | `cudnnGetProperty` | cudnn | 27 | （矩阵里没有） | - |
| tensorflow | resnet50-tensorflow | `cudnnGraphVersionCheck` | cudnn | 22 | （矩阵里没有） | - |
| tensorflow | resnet50-tensorflow | `cudnnOpsVersionCheck` | cudnn | 22 | （矩阵里没有） | - |
| tensorflow | resnet50-tensorflow | `cublasGetVersion_v2` | cublas | 21 | （矩阵里没有） | - |
| tensorflow | transformer-tensorflow | `cudaGetDevice` | libcudart | 13 | forwarded | P0 |
| tensorflow | transformer-tensorflow | `cudaFuncGetAttributes` | libcudart | 12 | forwarded | P2 |
| tensorflow | resnet50-tensorflow | `cudaRuntimeGetVersion` | libcudart | 9 | forwarded | P2 |
| tensorflow | transformer-tensorflow | `cudaRuntimeGetVersion` | libcudart | 9 | forwarded | P2 |
| tensorflow | resnet50-tensorflow | `cudnnCreateTensorDescriptor` | cudnn | 5 | forwarded | P1 |
| tensorflow | resnet50-tensorflow | `cudnnDestroyTensorDescriptor` | cudnn | 5 | forwarded | P1 |
| tensorflow | resnet50-tensorflow | `cudnnSetTensorNdDescriptor` | cudnn | 5 | forwarded | P1 |
| tensorflow | resnet50-tensorflow | `cublasSetPointerMode_v2` | cublas | 4 | （矩阵里没有） | - |
| tensorflow | resnet50-tensorflow | `cublasLtMatrixTransform` | cublas | 3 | （矩阵里没有） | - |
| tensorflow | resnet50-tensorflow | `cublasLtMatrixTransformDescDestroy` | cublas | 3 | （矩阵里没有） | - |
| tensorflow | resnet50-tensorflow | `cublasLtMatrixTransformDescSetAttribute` | cublas | 3 | （矩阵里没有） | - |
| tensorflow | resnet50-tensorflow | `cudnnCreate` | cudnn | 3 | forwarded | P1 |
| tensorflow | resnet50-tensorflow | `cudnnCreatePoolingDescriptor` | cudnn | 3 | （矩阵里没有） | - |
| tensorflow | resnet50-tensorflow | `cudnnDestroyPoolingDescriptor` | cudnn | 3 | （矩阵里没有） | - |
| tensorflow | resnet50-tensorflow | `cudnnPoolingForward` | cudnn | 3 | （矩阵里没有） | - |
| tensorflow | resnet50-tensorflow | `cudnnSetPoolingNdDescriptor` | cudnn | 3 | （矩阵里没有） | - |
| tensorflow | resnet50-tensorflow | `cudaGetDeviceCount` | libcudart | 3 | forwarded | P0 |
| tensorflow | transformer-tensorflow | `cudaGetDeviceCount` | libcudart | 3 | forwarded | P0 |
| tensorflow | resnet50-tensorflow | `cublasGetPointerMode_v2` | cublas | 2 | （矩阵里没有） | - |
| tensorflow | resnet50-tensorflow | `cublasSetStream_v2` | cublas | 2 | （矩阵里没有） | - |
| tensorflow | resnet50-tensorflow | `cudnnSetStream` | cudnn | 2 | forwarded | P1 |
| tensorflow | resnet50-tensorflow | `cudaGetDeviceProperties_v2` | libcudart | 2 | （矩阵里没有） | - |
| tensorflow | transformer-tensorflow | `cudaGetDeviceProperties_v2` | libcudart | 2 | （矩阵里没有） | - |
| tensorflow | resnet50-tensorflow | `cudaSetDevice` | libcudart | 2 | forwarded | P2 |
| tensorflow | transformer-tensorflow | `cudaSetDevice` | libcudart | 2 | forwarded | P2 |
| tensorflow | resnet50-tensorflow | `cublasCreate_v2` | cublas | 1 | forwarded | P1 |
| tensorflow | transformer-tensorflow | `cublasCreate_v2` | cublas | 1 | forwarded | P1 |
| tensorflow | transformer-tensorflow | `cublasLtCreate` | cublas | 1 | （矩阵里没有） | - |
| tensorflow | resnet50-tensorflow | `cudnnGetVersion` | cudnn | 1 | forwarded | P1 |
| tensorflow | resnet50-tensorflow | `cudaDeviceGetStreamPriorityRange` | libcudart | 1 | forwarded | P2 |
| tensorflow | transformer-tensorflow | `cudaDeviceGetStreamPriorityRange` | libcudart | 1 | forwarded | P2 |
| tensorflow | resnet50-tensorflow | `cudaPeekAtLastError` | libcudart | 1 | forwarded | P2 |

## 3. 三个决策问题

### Q1 · TensorFlow 到底调不调**经典 cuBLAS API**？

| 符号 | 库 | resnet50-pytorch calls | vit_b16-pytorch calls | resnet50-tensorflow calls | transformer-tensorflow calls | cnn-jax calls | transformer-jax calls |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `cublasSetPointerMode_v2` | cublas | 0 | 0 | 4 | 64 | 0 | 0 |
| `cublasSetStream_v2` | cublas | 0 | 0 | 2 | 32 | 0 | 0 |
| `cublasSgemm_v2` | cublas | 0 | 0 | 2 | 24 | 0 | 0 |
| `cublasSgemmStridedBatched` | cublas | 0 | 0 | 0 | 8 | 0 | 0 |

### Q2 · JAX 的卷积走不走 **cuDNN**？

| 符号 | resnet50-pytorch calls | vit_b16-pytorch calls | resnet50-tensorflow calls | transformer-tensorflow calls | cnn-jax calls | transformer-jax calls |
| --- | --- | --- | --- | --- | --- | --- |
| `cudnnBackendCreateDescriptor` | 1364 | 58 | 49421 | 0 | 23945 | 0 |
| `cudnnBackendDestroyDescriptor` | 1318 | 56 | 49355 | 0 | 23939 | 0 |
| `cudnnBackendGetAttribute` | 431 | 21 | 17837 | 0 | 7215 | 0 |
| `cudnnBackendSetAttribute` | 918 | 36 | 1859 | 0 | 7441 | 0 |
| `cudnnBackendFinalize` | 237 | 9 | 766 | 0 | 1983 | 0 |
| `cudnnBackendExecute` | 53 | 1 | 275 | 0 | 251 | 0 |
| `cudnnGetProperty` | 0 | 0 | 93 | 27 | 0 | 0 |
| `cudnnSetStream` | 106 | 1 | 2 | 0 | 6 | 0 |
| `cudnnCreateTensorDescriptor` | 106 | 0 | 5 | 0 | 0 | 0 |
| `cudnnDestroyTensorDescriptor` | 106 | 0 | 5 | 0 | 0 | 0 |
| `cudnnSetTensorNdDescriptor` | 106 | 0 | 5 | 0 | 0 | 0 |
| `cudnnGraphVersionCheck` | 0 | 0 | 22 | 0 | 68 | 0 |
| `cudnnOpsVersionCheck` | 0 | 0 | 22 | 0 | 68 | 0 |
| `cudnnBatchNormalizationForwardInference` | 53 | 0 | 0 | 0 | 0 | 0 |
| `cudnnCreate` | 1 | 1 | 3 | 0 | 3 | 0 |
| `cudnnGetVersion` | 1 | 2 | 1 | 0 | 0 | 0 |
| `cudnnCreatePoolingDescriptor` | 0 | 0 | 3 | 0 | 0 | 0 |
| `cudnnDestroyPoolingDescriptor` | 0 | 0 | 3 | 0 | 0 | 0 |
| `cudnnPoolingForward` | 0 | 0 | 3 | 0 | 0 | 0 |
| `cudnnSetPoolingNdDescriptor` | 0 | 0 | 3 | 0 | 0 | 0 |

JAX 侧 `__cudaLaunchKernel`（XLA 自己生成的融合 kernel）次数：

- `__cudaLaunchKernel`: resnet50-pytorch=67, vit_b16-pytorch=100, resnet50-tensorflow=0, transformer-tensorflow=0, cnn-jax=0, transformer-jax=0
- `cudaLaunchKernel`: resnet50-pytorch=0, vit_b16-pytorch=0, resnet50-tensorflow=589, transformer-tensorflow=105, cnn-jax=0, transformer-jax=0

> ⚠️ **XLA/XLA-GPU 的 kernel 发射走的是 CUDA Driver API（`cuLaunchKernel`），不是 Runtime API**（实测：nsys 的 CUDA API 轨迹里只有 `cu*`，没有 `cudaLaunchKernel`）。
> 而 **Driver 层不在 OpenCuda 的替换范围内**（`AGENTS.md` §3.2：保留官方 `libcuda.so`） → 所以 JAX 的「自研 kernel」对覆盖率矩阵**没有影响**。

### Q3 · 哪些库（cuFFT / cuSOLVER / cuSPARSE / cuRAND / NCCL …）真的被用到？

| 库 | 总 calls | resnet50-pytorch | vit_b16-pytorch | resnet50-tensorflow | transformer-tensorflow | cnn-jax | transformer-jax | 矩阵里有多少行 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cudnn | 189614 | 4800 | 185 | 119683 | 27 | 64919 | 0 | 13 |
| libcudart | 15643 | 6933 | 4396 | 2565 | 304 | 557 | 888 | 53 |
| cublas | 6320 | 17 | 785 | 1771 | 162 | 1379 | 2206 | 11 |
| cusparse | 6 | 0 | 0 | 0 | 0 | 3 | 3 | 0 |
| cufft | 2 | 0 | 0 | 0 | 0 | 1 | 1 | 0 |

## 4. **矩阵里完全没有**的符号（新的覆盖缺口）

| 库 | 符号 | resnet50-pytorch | vit_b16-pytorch | resnet50-tensorflow | transformer-tensorflow | cnn-jax | transformer-jax | 合计 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cublas | `cublasLtMatrixLayoutSetAttribute` | 0 | 0 | 498 | 0 | 594 | 144 | 1236 |
| libcudart | `cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags` | 0 | 0 | 972 | 108 | 0 | 0 | 1080 |
| cublas | `cublasLtMatmulAlgoConfigGetAttribute` | 0 | 0 | 0 | 0 | 0 | 315 | 315 |
| cublas | `cublasLtMatmulAlgoConfigSetAttribute` | 0 | 0 | 0 | 0 | 0 | 280 | 280 |
| cublas | `cublasLtMatrixLayoutGetAttribute` | 0 | 0 | 0 | 0 | 0 | 270 | 270 |
| cudnn | `cudnnGetProperty` | 0 | 0 | 93 | 27 | 0 | 0 | 120 |
| cublas | `cublasLtCreate` | 0 | 0 | 89 | 1 | 24 | 1 | 115 |
| cublas | `cublasLtGetVersion` | 0 | 0 | 63 | 0 | 7 | 36 | 106 |
| cudnn | `cudnnGraphVersionCheck` | 0 | 0 | 22 | 0 | 68 | 0 | 90 |
| cudnn | `cudnnOpsVersionCheck` | 0 | 0 | 22 | 0 | 68 | 0 | 90 |
| cublas | `cublasLtMatmulAlgoCapGetAttribute` | 0 | 0 | 0 | 0 | 0 | 70 | 70 |
| cublas | `cublasLtMatmulDescGetAttribute` | 0 | 0 | 0 | 0 | 0 | 70 | 70 |
| cublas | `cublasSetPointerMode_v2` | 0 | 0 | 4 | 64 | 0 | 0 | 68 |
| cublas | `cublasLtMatmulAlgoCheck` | 0 | 0 | 0 | 0 | 0 | 35 | 35 |
| cublas | `cublasLtMatmulAlgoInit` | 0 | 0 | 0 | 0 | 0 | 35 | 35 |
| cublas | `cublasGetPointerMode_v2` | 0 | 0 | 2 | 32 | 0 | 0 | 34 |
| cublas | `cublasSetStream_v2` | 0 | 0 | 2 | 32 | 0 | 0 | 34 |
| cublas | `cublasGetVersion_v2` | 0 | 0 | 21 | 0 | 1 | 1 | 23 |
| cublas | `cublasLtMatrixTransform` | 0 | 0 | 3 | 0 | 12 | 0 | 15 |
| cublas | `cublasLtMatrixTransformDescDestroy` | 0 | 0 | 3 | 0 | 12 | 0 | 15 |
| cublas | `cublasLtMatrixTransformDescSetAttribute` | 0 | 0 | 3 | 0 | 12 | 0 | 15 |
| cusparse | `cusparseGetProperty` | 0 | 0 | 0 | 0 | 3 | 3 | 6 |
| libcudart | `cudaGetDeviceProperties_v2` | 0 | 0 | 2 | 2 | 0 | 0 | 4 |
| cudnn | `cudnnCreatePoolingDescriptor` | 0 | 0 | 3 | 0 | 0 | 0 | 3 |
| cudnn | `cudnnDestroyPoolingDescriptor` | 0 | 0 | 3 | 0 | 0 | 0 | 3 |
| cudnn | `cudnnPoolingForward` | 0 | 0 | 3 | 0 | 0 | 0 | 3 |
| cudnn | `cudnnSetPoolingNdDescriptor` | 0 | 0 | 3 | 0 | 0 | 0 | 3 |
| cufft | `cufftGetVersion` | 0 | 0 | 0 | 0 | 1 | 1 | 2 |

合计 **28** 个新符号。

