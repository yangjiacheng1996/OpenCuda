# OpenCuda 覆盖率报告

> 数据来源：`docs/callgraph/coverage.csv`（SSOT，AGENTS.md §4.2）
> 本报告由 `tools/coverage/gen_coverage.py` 生成，请勿手工编辑。

## 1. 结论先行

| 指标 | 数值 | 说明 |
| --- | --- | --- |
| 符号总数 | 74 | 覆盖率矩阵的行数 |
| **覆盖率** | 0.0% | `implemented` / 总行数 |
| 转发率 | 70.3% | `forwarded` / 总行数 |
| 未覆盖 | 29.7% | `uncovered` / 总行数 |
| 阻塞 | 0.0% | `blocked` / 总行数 |
| **关键路径未覆盖率** | **8** | `priority=P0 且 status≠implemented` 的行数（**唯一红线指标**） |
| P0 符号总数 | 8 | 阻塞级符号的规模 |

## 2. 按库统计

| 库 | 总数 | implemented | forwarded | uncovered | blocked | 覆盖率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cublas` | 8 | 0 | 0 | 8 | 0 | 0.0% |
| `cudnn` | 13 | 0 | 0 | 13 | 0 | 0.0% |
| `libcudart` | 53 | 0 | 52 | 1 | 0 | 0.0% |

## 3. 按 priority 统计

| priority | 总数 | implemented | forwarded | uncovered | blocked | 未覆盖率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **P0** | 8 | 0 | 8 | 0 | 0 | 100.0% |
| **P1** | 22 | 0 | 1 | 21 | 0 | 100.0% |
| **P2** | 44 | 0 | 43 | 1 | 0 | 100.0% |

## 4. 关键路径未覆盖清单（P0 且 status≠implemented）

| 库 | 符号 | calls | status | 容差 | owner | 备注 |
| --- | --- | ---: | --- | --- | --- | --- |
| `libcudart` | `cudaGetDevice` | 5739 | forwarded | rtol=0,atol=0 | SA-0008 | 阻塞级：CUDA Runtime 核心能力（显存/发射/拷贝/同步/设备/错误码），本次实测 5739 次 —— 缺了它模型跑不起来; 一次模型运行=5739 次；稳态(单次推理)=2198 次; soname=libcudart.so.1 |
| `libcudart` | `cudaMemcpyAsync` | 321 | forwarded | rtol=1e-05,atol=0.001 | SA-0009 | 阻塞级：CUDA Runtime 核心能力（显存/发射/拷贝/同步/设备/错误码），本次实测 321 次 —— 缺了它模型跑不起来; 一次模型运行=321 次；稳态(单次推理)=1 次; soname=libcudart.so.13; by |
| `libcudart` | `cudaStreamSynchronize` | 321 | forwarded | exact | SA-0010 | 阻塞级：CUDA Runtime 核心能力（显存/发射/拷贝/同步/设备/错误码），本次实测 321 次 —— 缺了它模型跑不起来; 一次模型运行=321 次；稳态(单次推理)=1 次; soname=libcudart.so.13; 来源 |
| `libcudart` | `cudaGetLastError` | 85 | forwarded | rtol=0,atol=0 | SA-0008 | 阻塞级：CUDA Runtime 核心能力（显存/发射/拷贝/同步/设备/错误码），本次实测 85 次 —— 缺了它模型跑不起来; 一次模型运行=85 次；稳态(单次推理)=71 次; soname=libcudart.so.13; 来源o |
| `libcudart` | `__cudaLaunchKernel` | 67 | forwarded | exact | SA-0011 | 阻塞级：CUDA Runtime 核心能力（显存/发射/拷贝/同步/设备/错误码），本次实测 67 次 —— 缺了它模型跑不起来; 一次模型运行=67 次；稳态(单次推理)=67 次; soname=libcudart.so.13; byt |
| `libcudart` | `cudaMalloc` | 18 | forwarded | rtol=0,atol=0 | SA-0009 | 阻塞级：CUDA Runtime 核心能力（显存/发射/拷贝/同步/设备/错误码），本次实测 18 次 —— 缺了它模型跑不起来; 一次模型运行=18 次；稳态(单次推理)=4 次; soname=libcudart.so.13; byte |
| `libcudart` | `cudaGetDeviceCount` | 3 | forwarded | rtol=0,atol=0 | SA-0008 | 阻塞级：CUDA Runtime 核心能力（显存/发射/拷贝/同步/设备/错误码），本次实测 3 次 —— 缺了它模型跑不起来; 一次模型运行=3 次；稳态(单次推理)=0 次; soname=libcudart.so.13; 来源op=a |
| `libcudart` | `cudaDeviceSynchronize` | 2 | forwarded | rtol=0,atol=0 | SA-0008 | 阻塞级：CUDA Runtime 核心能力（显存/发射/拷贝/同步/设备/错误码），本次实测 2 次 —— 缺了它模型跑不起来; 一次模型运行=2 次；稳态(单次推理)=1 次; soname=libcudart.so.13; 来源op=a |

## 5. 高频符号 Top 20（实测调用次数）

| 库 | 符号 | calls | priority | status | dtypes |
| --- | --- | ---: | --- | --- | --- |
| `libcudart` | `cudaGetDevice` | 5739 | P0 | forwarded | float32 |
| `cudnn` | `cudnnBackendCreateDescriptor` | 1364 | P1 | uncovered | float32 |
| `cudnn` | `cudnnBackendDestroyDescriptor` | 1318 | P1 | uncovered | float32 |
| `cudnn` | `cudnnBackendSetAttribute` | 918 | P1 | uncovered | float32 |
| `cudnn` | `cudnnBackendGetAttribute` | 431 | P1 | uncovered | float32 |
| `libcudart` | `cudaStreamIsCapturing` | 339 | P1 | forwarded | - |
| `libcudart` | `cudaMemcpyAsync` | 321 | P0 | forwarded | float32 |
| `libcudart` | `cudaStreamSynchronize` | 321 | P0 | forwarded | float32 |
| `cudnn` | `cudnnBackendFinalize` | 237 | P1 | uncovered | float32 |
| `cudnn` | `cudnnCreateTensorDescriptor` | 106 | P1 | uncovered | - |
| `cudnn` | `cudnnDestroyTensorDescriptor` | 106 | P1 | uncovered | - |
| `cudnn` | `cudnnSetStream` | 106 | P1 | uncovered | float32 |
| `cudnn` | `cudnnSetTensorNdDescriptor` | 106 | P1 | uncovered | - |
| `libcudart` | `cudaGetLastError` | 85 | P0 | forwarded | float32 |
| `libcudart` | `__cudaLaunchKernel` | 67 | P0 | forwarded | float32 |
| `cudnn` | `cudnnBackendExecute` | 53 | P1 | uncovered | float32 |
| `cudnn` | `cudnnBatchNormalizationForwardInference` | 53 | P1 | uncovered | float32 |
| `libcudart` | `cudaGetDriverEntryPointByVersion` | 35 | P2 | forwarded | - |
| `libcudart` | `cudaMalloc` | 18 | P0 | forwarded | - |
| `cublas` | `cublasLtMatmulPreferenceSetAttribute` | 5 | P1 | uncovered | - |

## 6. 状态分布

```
blocked          0  
forwarded       52  ##########################
implemented      0  
uncovered       22  ###########
```

## 7. 指标口径

* **覆盖率** = `implemented` 行数 / 总行数（按库、按 priority 分别统计）
* **转发率** = `forwarded` / 总行数 —— 转发率高不是失败，是阶段性状态
* **关键路径未覆盖率** = `priority=P0 且 status≠implemented` 的行数 —— 唯一的「能否跑通」红线指标
* `calls` 列来自实测（调用图 JSON），禁止手填；容差与测试代码引用同一份配置

