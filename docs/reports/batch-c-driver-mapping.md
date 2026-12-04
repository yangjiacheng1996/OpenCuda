# 批次 C（stream / launch / dispatch / event）的驱动映射

> 生成于 2026-12-04 · 来源：`tools/runtime_survey/gen_driver_mapping.py`（**只读官方公开头文件**，不碰二进制实现 → 净室）。
> 用途：下一批派单前的**事实底稿** —— 免得 Agent 从零查「对应哪个驱动符号、要不要带版本后缀」。

## 0. 一句话结论

- **16 个有驱动等价物** → 可以自研（驱动薄封装）；
- **2 个没有**（`cudaEventCreateWithFlags` / `cudaEventCreateFromEGLSync`）→ **只转发**；
- ⚠️ **3 个有已知陷阱**（见 §2）—— 取错就是**静默的 ABI 错配**。

## stream 族（11 个）

| runtime 符号 | 驱动符号 | cuda.h 行号 | 备注 |
| --- | --- | --- | --- |
| `cudaStreamCreateWithFlags` | cuStreamCreate | 14949 | - |
| `cudaStreamCreateWithPriority` | cuStreamCreateWithPriority | 15002 | - |
| `cudaStreamGetAttribute` | cuStreamGetAttribute | 15866 | cuda.h:228 → __CUDA_API_PTSZ(cuStreamGetAttribute)（per-thread default stream 变体；默认编译不加 _ptsz） |
| `cudaStreamSetAttribute` | cuStreamSetAttribute | 15889 | cuda.h:229 → __CUDA_API_PTSZ(cuStreamSetAttribute)（per-thread default stream 变体；默认编译不加 _ptsz） |
| `cudaStreamCopyAttributes` | cuStreamCopyAttributes | 15845 | cuda.h:227 → __CUDA_API_PTSZ(cuStreamCopyAttributes)（per-thread default stream 变体；默认编译不加 _ptsz） |
| `cudaStreamGetDevice` | cuStreamGetDevice | 15060 | cuda.h:200 → __CUDA_API_PTSZ(cuStreamGetDevice)（per-thread default stream 变体；默认编译不加 _ptsz） |
| `cudaStreamGetId` | cuStreamGetId | 15123 | cuda.h:198 → __CUDA_API_PTSZ(cuStreamGetId)（per-thread default stream 变体；默认编译不加 _ptsz） |
| `cudaStreamGetPriority` | cuStreamGetPriority | 15034 | cuda.h:197 → __CUDA_API_PTSZ(cuStreamGetPriority)（per-thread default stream 变体；默认编译不加 _ptsz） |
| `cudaStreamWaitEvent` | cuStreamWaitEvent | 15268 | cuda.h:203 → __CUDA_API_PTSZ(cuStreamWaitEvent)（per-thread default stream 变体；默认编译不加 _ptsz） |
| `cudaStreamAddCallback` | cuStreamAddCallback | 15343 | cuda.h:206 → __CUDA_API_PTSZ(cuStreamAddCallback)（per-thread default stream 变体；默认编译不加 _ptsz） |
| `cudaStreamAttachMemAsync` | cuStreamAttachMemAsync | 15736 | cuda.h:207 → __CUDA_API_PTSZ(cuStreamAttachMemAsync)（per-thread default stream 变体；默认编译不加 _ptsz） |

## launch 族（2 个）

| runtime 符号 | 驱动符号 | cuda.h 行号 | 备注 |
| --- | --- | --- | --- |
| `cudaLaunchCooperativeKernel` | cuLaunchCooperativeKernel | 17913 | cuda.h:219 → __CUDA_API_PTSZ(cuLaunchCooperativeKernel)（per-thread default stream 变体；默认编译不加 _ptsz） |
| `cudaKernelSetAttributeForDevice` | cuKernelSetAttribute | 8415 | - |

## dispatch 族（2 个）

| runtime 符号 | 驱动符号 | cuda.h 行号 | 备注 |
| --- | --- | --- | --- |
| `cudaGetDriverEntryPoint` | cuGetProcAddress_v2 (= cuGetProcAddress) | 24347 | - |
| `cudaGetExportTable` | cuGetExportTable | 24683 | - |

## event 族（4 个）

| runtime 符号 | 驱动符号 | cuda.h 行号 | 备注 |
| --- | --- | --- | --- |
| `cudaEventCreateWithFlags` | **无驱动等价物** | - | → **只转发**（runtime 独有，驱动侧没有等价物） |
| `cudaEventCreateFromEGLSync` | **无驱动等价物** | - | → **只转发**（runtime 独有，驱动侧没有等价物） |
| `cudaEventRecordWithFlags` | cuEventRecordWithFlags | 16039 | cuda.h:211 → __CUDA_API_PTSZ(cuEventRecordWithFlags)（per-thread default stream 变体；默认编译不加 _ptsz） |

## 2. 三个已知陷阱（派单时必须写进任务书）

| # | 陷阱 | 现象 | 修法 |
| --- | --- | --- | --- |
| 1 | **`cudaStreamGetAttribute`/`SetAttribute` 的结构体** | runtime 的 `cudaStreamAttrValue` ↔ 驱动的 `CUstreamAttrValue`；后者内含 `CUaccessPolicyWindow` —— 而它**有 `_v1` 变体**（`cuda.h:1751`）→ 结构体宽度可能不同 | **逐字段转换 + `static_assert(sizeof/offsetof)`**；**不许 memcpy 整个结构体** |
| 2 | **`cudaLaunchCooperativeKernel` 的参数个数不同** | runtime 是**打包**的 6 参（`dim3 gridDim, dim3 blockDim, void** args, size_t sharedMem, cudaStream_t`），驱动是**散参**且**多一个 `void** extra`** | 逐参数搬；`extra` 传 NULL |
| 3 | **`cudaGetDriverEntryPoint` → `cuGetProcAddress_v2`** | 驱动的 `cuGetProcAddress` 与 `cuGetProcAddress_v2` **共存**（基名 = v1 ABI） | 必须用 **`_v2`** |

## 3. 这一批还没做的部分

- **24 个变体**（`cudaStreamGetAttribute_ptsz` 等）要等本批的**基名**落地才能做
  → 见 `docs/runtime-surface.md` §C8 的权威清单（PTDS 15 + PTSZ 53 = 68）。
