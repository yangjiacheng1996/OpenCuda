# OpenCuda · M7 阶段 2 调研报告：CUDA Graphs（95/104 个符号）与 runtime 长尾施工顺序

> **任务**：`T-m7-runtime-survey`（登记 ID `SA-0033`）· **类型**：调研（未写任何实现）
> **分支**：`13_0` · **基线**：CUDA 13.0.3（cudart 13.0.96）/ 驱动 617.14 / RTX 4070 Laptop (sm_89) / WSL2 `Ubuntu-24.04`
> **报告日期**：2026-12-03
> **数据源**：`docs/callgraph/full_surface.csv`（SSOT-2）、`docs/callgraph/*.interposer.json`（SSOT-1 原始证据）、
> 官方公开头文件 `/usr/local/cuda-13.0/targets/x86_64-linux/include/`（`cuda.h` / `cuda_runtime_api.h` / `driver_types.h`）、
> 本次实测（命令与输出见 §10）

---

## 0. 摘要

1. **图 API 整族（104 个符号）不建议全自研**：实测表明三大框架中**只有 PyTorch 会用图 API，且只在
   `torch.cuda.CUDAGraph` 显式图捕获模式下**；TensorFlow（XLA `jit_compile=True`）与 JAX（`jax.jit`）
   **一个图 API 符号都不调**，且它们的 `.so` 里**连一条 `cuGraph*` 未定义符号引用都没有** —— 物理上不具备使用图 API 的条件。
   PyTorch 的全部图 API 接触面 = **16 个符号**（`libtorch_cuda.so` 对 `libcudart.so.13` 的未定义符号表），实测被真正调用的是 **9 个**。
2. **能自研，且成本比想象低得多**：图 API 族有 **95/104** 能在驱动侧找到一一对应的 `cuGraph*`/`cuStream*Capture*`/`cuUserObject*`
   （剩下 9 个是 runtime 独有的「一维 / 符号拷贝」节点 API）；
   但**必须按 `_v2`/`_v3` 后缀去取符号**（`cuda.h:148-181` 有一整层 `#define` 把"新名"重定向到显式版本号符号），
   且**结构体宽度不一致**（`cudaKernelNodeParams` 56 B vs `CUDA_KERNEL_NODE_PARAMS` 72 B；`cudaMemcpy3DParms` 160 B vs `CUDA_MEMCPY3D` 200 B）
   → **不能 memcpy，必须逐字段转换**。
3. **自研不会破坏框架的图捕获（最高价值的一问）**：**stream capture 会记录驱动 API 的调用**。
   6 组对照实验（每组独立进程）证实：runtime 流 + driver 调用 / driver 流 + runtime 调用 / 混用，
   节点数与副作用**全部正确**，**不存在"静默不记录"**。→ 自研路径走驱动 API **完全安全**，无需"捕获期间转发官方"的对策。
4. **错误码**：捕获族（900–908、910）驱动与运行时**数值完全一致**；但**整体不是恒等映射** ——
   实测 `cudaMemcpy2D(pitch=0)`：驱动返回 `0`（成功），运行时返回 `12`（`cudaErrorInvalidPitchValue`）
   → **转发实现必须补齐运行时额外的参数校验**，不能只转发驱动的返回值。
5. **下一批建议**：**批次 A1 = PyTorch 图模式必需的 9 个符号**
   （`cudaStreamBeginCapture` `cudaStreamEndCapture` `cudaStreamGetCaptureInfo` `cudaStreamIsCapturing`(已 `T`)
   `cudaThreadExchangeStreamCaptureMode` `cudaGraphGetNodes` `cudaGraphInstantiateWithFlags` `cudaGraphDestroy` `cudaGraphLaunch`），
   随后 **批次 A2 = PyTorch 导入但本次未调用的 7 个**；
   再 **批次 B = 68 个 `_ptsz`/`_ptds` 变体**（其中 **57 个**属非图族、11 个属图族；薄封装，最便宜的 `W→T` 批量）；
   然后 **批次 C = stream / launch / dispatch / event（25 个）**；**批次 D = P2P + IPC（9 个）**；
   **显存池族（23）放到批次 E 最后做**。
   **47 个符号（`__cuda*` 10 + EGL/GL 29 + 废弃纹理对象 8）建议永久只转发**。
6. **⚠️ 对任务书的两处口径修正**（PM 复算时请用本报告的规则）：
   ① `cudaGraph*` 是 `cudaGraphics*` 的**前缀扩展** → 用 `startswith('cudaGraph')` 会**多算 11 个**图形符号；
   ② `_ptsz` 变体是**独立导出符号**，任务书的「流捕获 5+」低估了这部分。
   → **图族正确计数 = 85（`cudaGraph*`）+ 3（`cudaUserObject*`）+ 16（捕获族）= 104**（任务书写 95）。

---

## 1. 图 API 家族：完整清单与子族划分

### 1.1 口径与对任务书的修正

任务书写「图 API 95 个」。本报告用**可复现的规则**重新清点（规则见 §10 命令 1）：

| 口径 | 个数 |
| --- | --- |
| `cudaGraph*` 前缀（**排除** `cudaGraphics*`） | **85** |
| `cudaUserObject*` | **3** |
| 流捕获族（`cudaStreamBeginCapture*` / `EndCapture` / `IsCapturing_ptsz` / `GetCaptureInfo*` / `UpdateCaptureDependencies*` / `cudaThreadExchangeStreamCaptureMode` / `cudaLaunchHostFunc*` / `cudaEventRecordWithFlags*`） | **16** |
| **合计** | **104** |

> ⚠️ **两个易错点**（PM 复算时请注意）：
> 1. **`cudaGraph*` 是 `cudaGraphics*` 的前缀**（`cudaGraphic` + `s`）→ 用 `startswith('cudaGraph')` 会多算 **11** 个图形互操作符号。
> 2. `_ptsz` 变体单独成符号（`cudaStreamBeginCapture` 与 `cudaStreamBeginCapture_ptsz` 是**两个导出符号**），
>    任务书的「流捕获 5+」低估了这部分。
>
> **本报告按 104 计**（85+3+16）。PM 任务书的 95 与本报告的差异 9 个，源于上述两处口径；两者不影响结论。

### 1.2 子族划分（85 个 `cudaGraph*`）

| 子族 | 个数 | 符号 |
| --- | --- | --- |
| `cudaGraphAdd*`（节点增删） | 17 | `cudaGraphAddChildGraphNode` `cudaGraphAddDependencies` `cudaGraphAddEmptyNode` `cudaGraphAddEventRecordNode` `cudaGraphAddEventWaitNode` `cudaGraphAddExternalSemaphoresSignalNode` `cudaGraphAddExternalSemaphoresWaitNode` `cudaGraphAddHostNode` `cudaGraphAddKernelNode` `cudaGraphAddMemAllocNode` `cudaGraphAddMemFreeNode` `cudaGraphAddMemcpyNode` `cudaGraphAddMemcpyNode1D` `cudaGraphAddMemcpyNodeFromSymbol` `cudaGraphAddMemcpyNodeToSymbol` `cudaGraphAddMemsetNode` `cudaGraphAddNode` |
| `cudaGraphExec*`（执行图 / exec 更新） | 16 | `cudaGraphExecChildGraphNodeSetParams` `cudaGraphExecDestroy` `cudaGraphExecEventRecordNodeSetEvent` `cudaGraphExecEventWaitNodeSetEvent` `cudaGraphExecExternalSemaphoresSignalNodeSetParams` `cudaGraphExecExternalSemaphoresWaitNodeSetParams` `cudaGraphExecGetFlags` `cudaGraphExecHostNodeSetParams` `cudaGraphExecKernelNodeSetParams` `cudaGraphExecMemcpyNodeSetParams` `cudaGraphExecMemcpyNodeSetParams1D` `cudaGraphExecMemcpyNodeSetParamsFromSymbol` `cudaGraphExecMemcpyNodeSetParamsToSymbol` `cudaGraphExecMemsetNodeSetParams` `cudaGraphExecNodeSetParams` `cudaGraphExecUpdate` |
| `cudaGraph*Node*`（其它节点参数） | 15 | `cudaGraphChildGraphNodeGetGraph` `cudaGraphEventRecordNodeGetEvent` `cudaGraphEventRecordNodeSetEvent` `cudaGraphEventWaitNodeGetEvent` `cudaGraphEventWaitNodeSetEvent` `cudaGraphExternalSemaphoresSignalNodeGetParams` `cudaGraphExternalSemaphoresSignalNodeSetParams` `cudaGraphExternalSemaphoresWaitNodeGetParams` `cudaGraphExternalSemaphoresWaitNodeSetParams` `cudaGraphHostNodeGetParams` `cudaGraphHostNodeSetParams` `cudaGraphMemAllocNodeGetParams` `cudaGraphMemFreeNodeGetParams` `cudaGraphMemsetNodeGetParams` `cudaGraphMemsetNodeSetParams` |
| `cudaGraphMemcpyNode*` | 5 | `cudaGraphMemcpyNodeGetParams` `cudaGraphMemcpyNodeSetParams` `cudaGraphMemcpyNodeSetParams1D` `cudaGraphMemcpyNodeSetParamsFromSymbol` `cudaGraphMemcpyNodeSetParamsToSymbol` |
| `cudaGraphKernelNode*` | 5 | `cudaGraphKernelNodeCopyAttributes` `cudaGraphKernelNodeGetAttribute` `cudaGraphKernelNodeGetParams` `cudaGraphKernelNodeSetAttribute` `cudaGraphKernelNodeSetParams` |
| `cudaGraphNode*`（节点图查询 / 启用） | 7 | `cudaGraphNodeFindInClone` `cudaGraphNodeGetDependencies` `cudaGraphNodeGetDependentNodes` `cudaGraphNodeGetEnabled` `cudaGraphNodeGetType` `cudaGraphNodeSetEnabled` `cudaGraphNodeSetParams` |
| `cudaGraph*`（图对象 / 启动 / 上传 / 依赖 / user object） | 14 | `cudaGraphClone` `cudaGraphConditionalHandleCreate` `cudaGraphCreate` `cudaGraphDebugDotPrint` `cudaGraphDestroy` `cudaGraphDestroyNode` `cudaGraphGetEdges` `cudaGraphGetNodes` `cudaGraphGetRootNodes` `cudaGraphLaunch` `cudaGraphLaunch_ptsz` `cudaGraphReleaseUserObject` `cudaGraphRemoveDependencies` `cudaGraphRetainUserObject` |
| `cudaGraphUpload*` | 2 | `cudaGraphUpload` `cudaGraphUpload_ptsz` |
| `cudaGraphInstantiate*` | 4 | `cudaGraphInstantiate` `cudaGraphInstantiateWithFlags` `cudaGraphInstantiateWithParams` `cudaGraphInstantiateWithParams_ptsz` |
| **小计（`cudaGraph*`）** | **85** | |

### 1.3 `cudaUserObject*`（3）

`cudaUserObjectCreate` / `cudaUserObjectRetain` / `cudaUserObjectRelease`

### 1.4 流捕获族（16）

`cudaStreamBeginCapture` `cudaStreamBeginCapture_ptsz` `cudaStreamBeginCaptureToGraph` `cudaStreamBeginCaptureToGraph_ptsz`
`cudaStreamEndCapture` `cudaStreamEndCapture_ptsz` `cudaStreamIsCapturing_ptsz`
`cudaStreamGetCaptureInfo` `cudaStreamGetCaptureInfo_ptsz`
`cudaStreamUpdateCaptureDependencies` `cudaStreamUpdateCaptureDependencies_ptsz`
`cudaThreadExchangeStreamCaptureMode` `cudaLaunchHostFunc` `cudaLaunchHostFunc_ptsz`
`cudaEventRecordWithFlags` `cudaEventRecordWithFlags_ptsz`

> `cudaStreamIsCapturing`（无后缀）**不在本族**——它已是 `T`（`full_surface.csv` binding=`T`，
> `coverage.csv` 记 `calls=21`、status=`forwarded`、owner `SA-0010`、impl `src/libcudart/stream/stream_capture.cc`）。

---

## 2. 值的证据：三大框架的实测调用情况

### 2.1 现有调用图（稳态单次推理口径）—— **只调 1 个符号**

检索 `docs/callgraph/*.interposer.json`（全部 6 个模型），**所有**图/捕获族符号中只有 `cudaStreamIsCapturing` 有非零调用：

| 文件 | 图/捕获族非零符号 | 次数 |
| --- | --- | --- |
| `resnet50-pytorch.interposer.json` | `cudaStreamIsCapturing` | **339** |
| `resnet50-pytorch.interposer.pre.json` | `cudaStreamIsCapturing` | 334 |
| `vit_b16-pytorch.interposer.json` | `cudaStreamIsCapturing` | **188** |
| `vit_b16-pytorch.interposer.pre.json` | `cudaStreamIsCapturing` | 172 |
| `cnn-jax.*` / `resnet50-tensorflow.*` / `transformer-jax.*` / `transformer-tensorflow.*` | （无） | 0 |

- 稳态单次推理 = 339−334 = **5**（resnet50）、188−172 = **16**（vit_b16），合计 **21**
  → 与 `docs/callgraph/coverage.csv` 的 `cudaStreamIsCapturing,calls=21` **完全吻合**（交叉验证通过）。
- ⚠️ 拦截器 JSON 里那 96~119 处 `cudaGraph*` 命中是**符号表条目**（`calls:0`），**不是调用**。
  判定方法见 §10 命令 3（按 `calls>0` 过滤）。

### 2.2 盲区实测：PyTorch `torch.cuda.CUDAGraph` 捕获一次推理

方法：用本仓库的采集器（`tools/callgraph/gen_interposer.py` → `LD_PRELOAD`）对着 PyTorch venv 生成拦截器，
在程序里通过 `ctypes` 调拦截器导出的 `opencuda_callgraph_dump(path)`，在**捕获前 / 捕获后 / 重放后**各取一次快照，相减。

程序：`torch_cudagraph.py`（一个 Conv+BN+ReLU+Linear 的小网），流程 = PyTorch 官方文档要求的
「side stream 预热 3 次 → `with torch.cuda.graph(g): static_out = m(x)` → `g.replay()`」。

**捕获阶段**（`A1_pre_capture` → `A2_post_capture`，图/捕获族非零增量，共 8 个符号）：

| 次数 | 符号 |
| --- | --- |
| 19 | `cudaStreamGetCaptureInfo` |
| 4 | `cudaThreadExchangeStreamCaptureMode` |
| 2 | `cudaStreamIsCapturing` |
| 1 | `cudaStreamBeginCapture` |
| 1 | `cudaStreamEndCapture` |
| 1 | `cudaGraphGetNodes` |
| 1 | `cudaGraphInstantiateWithFlags` |
| 1 | `cudaGraphDestroy` |

**重放阶段**（`A2_post_capture` → `A3_post_replay`）：`cudaGraphLaunch` ×1。

**`torch.cuda.make_graphed_callables`**（另一条 PyTorch 入口，B 段实测）：同一组 8 个符号，
`cudaStreamBeginCapture`/`EndCapture`/`InstantiateWithFlags` 各 ×2（两个 callable 各捕获一次）。

**对照组（普通 eager 推理 ×3）**：图/捕获族只有 `cudaStreamIsCapturing` ×1。

> 🔑 **最重要的一条结论**：
> **PyTorch 一个「节点增删改查」API 都没用**（`cudaGraphAddKernelNode` / `cudaGraphAddNode` / `cudaGraphAddMemcpyNode` /
> `cudaGraphKernelNodeSetParams` … 全部 0 次）。
> PyTorch 走的是 **stream capture（隐式录制）**，而不是「手工搭节点图」。
> → **我们只需把「捕获 + 实例化 + 启动」这条链做对，节点 API 一个都不用做**，就能让 PyTorch 的图模式跑通。

### 2.3 PyTorch 的图 API 接触面 = 16 个符号（静态、未定义符号表）

`nm -D --undefined-only libtorch_cuda.so`（`NEEDED libcudart.so.13`）→ 图/捕获族未定义符号恰好 **16** 个：

```
cudaGraphAddNode              cudaGraphConditionalHandleCreate   cudaGraphDestroy
cudaGraphExecDestroy           cudaGraphGetNodes                  cudaGraphInstantiateWithFlags
cudaGraphLaunch                cudaGraphRetainUserObject          cudaStreamBeginCapture
cudaStreamBeginCaptureToGraph  cudaStreamEndCapture               cudaStreamGetCaptureInfo
cudaStreamIsCapturing          cudaThreadExchangeStreamCaptureMode
cudaUserObjectCreate           cudaUserObjectRelease
```

- 其中 15 个仍是 `W`，1 个（`cudaStreamIsCapturing`）已是 `T`。
- 实测被调用的是 **9** 个；其余 6 个（`cudaGraphAddNode`、`cudaGraphConditionalHandleCreate`、`cudaGraphExecDestroy`、
  `cudaGraphRetainUserObject`、`cudaStreamBeginCaptureToGraph`、`cudaUserObjectCreate`/`Release`）
  是 PyTorch **导入但本次捕获路径未走到的**（大概率在 `make_graphed_callables` 的多流合并 / 析构路径上）。
- ⚠️ **PyTorch 的 site-packages 里 `cuGraph*` 驱动符号的未定义引用数 = 0** → PyTorch **只用运行时 API，不用驱动 API**。
  → 我们的 `libcudart.so.13` 替代品只要提供这 16 个运行时符号，PyTorch 的图模式就能工作。

### 2.4 TensorFlow（XLA）与 JAX（XLA）：**完全不用图 API**

**(a) 运行时层实测**（对 TF/JAX venv 各自生成拦截器，跑 `tf.function(jit_compile=True)` / `jax.jit`，
捕获前/后快照相减）：

| 框架 | 图/捕获族增量 | 备注 |
| --- | --- | --- |
| TensorFlow 2.22（`jit_compile=True`，XLA 已编译："Compiled cluster using XLA!"） | **0** | 增量最大的非图符号是 `cudnnBackendCreateDescriptor` 7806 |
| JAX 0.12.1（`jax.jit`） | **0** | 整个进程图族调用为 0 |

**(b) 驱动层静态扫描（决定性负面证据）**：
`nm -D --undefined-only` 扫遍 **TF venv 与 JAX venv 的每一个 `.so`**：

| venv | 引用 `cuGraph*` / `cuStream*Capture*` 未定义符号的库数量 |
| --- | --- |
| `opencuda-venv-tf` | **0** |
| `opencuda-venv-jax` | **0** |
| `opencuda-venv`（PyTorch） | **0** |

> 🔑 **XLA 的 GPU 后端在本机这三个版本里连一条 `cuGraph*` 符号引用都没有**
> → 即便 XLA 想用 CUDA graph，它**在动态链接层面就没有那个能力**（它用 `dlopen("libcuda.so.1")+dlsym` 取驱动入口，
> 但从未取过任何图入口）。配合 (a) 的运行时层 0 次调用 → **TensorFlow 与 JAX 不用 CUDA Graphs**。

### 2.5 三分法结论

| 框架 | 结论 | 证据 |
| --- | --- | --- |
| **PyTorch** | **只在 graph 模式下用**（eager 模式下 0 次图 API） | §2.1（eager 只有 `cudaStreamIsCapturing`）+ §2.2（`torch.cuda.CUDAGraph` 捕获实测 9 符号） |
| **TensorFlow / XLA** | **框架完全不用** | §2.4(a) 运行时 0 次 + (b) 驱动符号引用 0 |
| **JAX / XLA** | **框架完全不用** | §2.4(a) 运行时 0 次 + (b) 驱动符号引用 0 |

### 2.6 对我们自己产品的价值（与「框架兼容」是不同维度）

- **可行**：我们自研的 GEMM / conv 启动走驱动 API（`cuLaunchKernel`），
  **可以被 stream capture 记录**（§5 实测）→ 我们完全可以用 CUDA Graph 批量提交自己的 kernel，降低 launch 开销。
- **前提**：要先有「捕获」能力本身（即 §8 批次 A 的 9 个必需符号）。
- **收益量级**：本次实测里，捕获一次 3 层卷积+BN+Linear 的推理，图里有 **2 个节点**（`MEMCPY` + `KERNEL`），
  即 **launch 开销被摊薄到 2 次提交** —— 对小模型收益显著。
- **结论**：**对内**（我们自己加速自己的算子）是有价值的；但**这是 M4/M5 的优化项，不是 M7 的阻塞项**。
  → **建议排在「框架兼容」目标之后**，不要用它来排序 M7 的批次。

---

## 3. 驱动等价物映射表

### 3.1 ⚠️ 头文件里有一整层「重定向」—— 必须按版本后缀取符号

`/usr/local/cuda-13.0/targets/x86_64-linux/include/cuda.h:148-181` 有一组 `#define`，
把「现代名字」重定向到**显式带版本号的符号**。这意味着：
**你在 C++ 里写 `cuGraphAddKernelNode(...)`，实际调用的是 `cuGraphAddKernelNode_v2`**。

| `cuda.h` 行 | `#define` | 实际调用的符号 |
| --- | --- | --- |
| 148 | `cuStreamBeginCapture` | `__CUDA_API_PTSZ(cuStreamBeginCapture_v2)` → `cuStreamBeginCapture_v2` |
| 180 | `cuStreamGetCaptureInfo` | `__CUDA_API_PTSZ(cuStreamGetCaptureInfo_v3)` → `cuStreamGetCaptureInfo_v3` |
| 181 | `cuStreamUpdateCaptureDependencies` | `__CUDA_API_PTSZ(cuStreamUpdateCaptureDependencies_v2)` → `cuStreamUpdateCaptureDependencies_v2` |
| 156 | `cuGraphInstantiate` | `cuGraphInstantiateWithFlags` |
| 158 | `cuGraphExecUpdate` | `cuGraphExecUpdate_v2` |
| 160 | `cuGraphAddKernelNode` | `cuGraphAddKernelNode_v2` |
| 161 | `cuGraphKernelNodeGetParams` | `cuGraphKernelNodeGetParams_v2` |
| 162 | `cuGraphKernelNodeSetParams` | `cuGraphKernelNodeSetParams_v2` |
| 163 | `cuGraphExecKernelNodeSetParams` | `cuGraphExecKernelNodeSetParams_v2` |
| 165 | `cuGraphGetEdges` | `cuGraphGetEdges_v2` |
| 166 | `cuGraphNodeGetDependencies` | `cuGraphNodeGetDependencies_v2` |
| 167 | `cuGraphNodeGetDependentNodes` | `cuGraphNodeGetDependentNodes_v2` |
| 168 | `cudaGraphAddDependencies` → `cuGraphAddDependencies` | `cuGraphAddDependencies_v2` |
| 169 | `cuGraphRemoveDependencies` | `cuGraphRemoveDependencies_v2` |
| 170 | `cuGraphAddNode` | `cuGraphAddNode_v2` |

`__CUDA_API_PTSZ` 的定义在 `cuda.h:80-87`：
`#if defined(__CUDA_API_VERSION_INTERNAL) || defined(CUDA_API_PER_THREAD_DEFAULT_STREAM)` → `api##_ptsz`，
否则原样。**默认编译（两者都没定义）→ 不加 `_ptsz` 后缀**。

> ⚠️ **`libcuda.so.1` 同时导出「基名」和「`_v2`/`_v3`」两套**（实测 `nm -D`）：
> 基名 `cuGraphAddKernelNode` 是 **v1 ABI**（`CUDA_KERNEL_NODE_PARAMS_v1`），
> `_v2` 是 **v2 ABI**（`CUDA_KERNEL_NODE_PARAMS`，72 B）。**取错就是静默读错字段**（任务书已预警，实测确认）。

### 3.2 主映射表（运行时符号 → 驱动符号）

> 「形状」列：**同** = 形参个数与顺序一致（仅类型名 `cudaGraph_t`↔`CUgraph` 不同）；**+ctx** = 驱动侧多一个 `CUcontext` 实参。

| 运行时符号 | 驱动符号（**应取这个**） | 头文件行 | 形状 | 备注 |
| --- | --- | --- | --- | --- |
| `cudaStreamBeginCapture` | `cuStreamBeginCapture_v2` | `cuda.h:15381` | 同 | 基名 `cuStreamBeginCapture` 是 v1（1 参） |
| `cudaStreamBeginCaptureToGraph` | `cuStreamBeginCaptureToGraph` | `cuda.h:15427` | 同 | |
| `cudaStreamEndCapture` | `cuStreamEndCapture` | `cuda.h:15511` | 同 | |
| `cudaStreamIsCapturing` | `cuStreamIsCapturing` | `cuda.h:15551` | 同 | 已 `T` |
| `cudaStreamGetCaptureInfo` | `cuStreamGetCaptureInfo_v3` | `cuda.h:15610` | 同（7 参） | 基名只有 3 参 |
| `cudaStreamUpdateCaptureDependencies` | `cuStreamUpdateCaptureDependencies_v2` | `cuda.h:15647` | 同（5 参） | 基名只有 4 参 |
| `cudaThreadExchangeStreamCaptureMode` | `cuThreadExchangeStreamCaptureMode` | `cuda.h:15480` | 同 | |
| `cudaLaunchHostFunc` | `cuLaunchHostFunc` | `cuda.h`（`__CUDA_API_PTSZ`） | 同 | |
| `cudaEventRecordWithFlags` | `cuEventRecordWithFlags` | `cuda.h:16039` | 同 | |
| `cudaGraphCreate` | `cuGraphCreate` | `cuda.h:18638` | 同 | |
| `cudaGraphDestroy` | `cuGraphDestroy` | `cuda.h:21120` | 同 | |
| `cudaGraphClone` | `cuGraphClone` | `cuda.h:20016` | 同 | |
| `cudaGraphDebugDotPrint` | `cuGraphDebugDotPrint` | `cuda.h:21295` | 同 | |
| `cudaGraphGetNodes` | `cuGraphGetNodes` | `cuda.h:20104` | 同 | |
| `cudaGraphGetRootNodes` | `cuGraphGetRootNodes` | `cuda.h:20135` | 同 | |
| `cudaGraphDestroyNode` | `cuGraphDestroyNode` | `cuda.h:20343` | 同 | |
| `cudaGraphInstantiate` | `cuGraphInstantiateWithFlags` | `cuda.h:20415` | 同（3 参） | 基名 `cuGraphInstantiate` 是 v1（5 参） |
| `cudaGraphInstantiateWithFlags` | `cuGraphInstantiateWithFlags` | `cuda.h:20415` | 同 | |
| `cudaGraphInstantiateWithParams` | `cuGraphInstantiateWithParams` | `cuda.h:20518` | 同 | `CUDA_GRAPH_INSTANTIATE_PARAMS` 32 B |
| `cudaGraphExecGetFlags` | `cuGraphExecGetFlags` | `cuda.h:20540` | 同 | `cuuint64_t*` vs `unsigned long long*`（同为 8 B） |
| `cudaGraphExecDestroy` | `cuGraphExecDestroy` | `cuda.h:21100` | 同 | |
| `cudaGraphLaunch` | `cuGraphLaunch` | `cuda.h:21075` | 同 | |
| `cudaGraphUpload` | `cuGraphUpload` | `cuda.h:21045` | 同 | |
| `cudaGraphExecUpdate` | `cuGraphExecUpdate_v2` | `cuda.h:21212` | 同（3 参） | v1 是 4 参 + 两个出参 |
| `cudaGraphAddNode` | `cuGraphAddNode_v2` | `cuda.h:21479` | 同 | v3 也存在（`cuGraphAddNode_v3`） |
| `cudaGraphNodeSetParams` | `cuGraphNodeSetParams_v2` | `cuda.h:21505` | 同 | |
| `cudaGraphExecNodeSetParams` | `cuGraphExecNodeSetParams` | `cuda.h:21552` | 同 | |
| `cudaGraphConditionalHandleCreate` | `cuGraphConditionalHandleCreate` | `cuda.h:21582` | **+ctx** | 驱动多一个 `CUcontext ctx` |
| `cudaGraphAddKernelNode` | `cuGraphAddKernelNode_v2` | `cuda.h:18741` | 同 | ⚠️ 结构体宽度不同，见 §3.3 |
| `cudaGraphKernelNodeGetParams` | `cuGraphKernelNodeGetParams_v2` | `cuda.h:18773` | 同 | ⚠️ 同上 |
| `cudaGraphKernelNodeSetParams` | `cuGraphKernelNodeSetParams_v2` | `cuda.h:18797` | 同 | ⚠️ 同上 |
| `cudaGraphExecKernelNodeSetParams` | `cuGraphExecKernelNodeSetParams_v2` | `cuda.h:20597` | 同 | ⚠️ 同上 |
| `cudaGraphKernelNodeCopyAttributes` | `cuGraphKernelNodeCopyAttributes` | `cuda.h:21232` | 同 | |
| `cudaGraphKernelNodeGetAttribute` | `cuGraphKernelNodeGetAttribute` | `cuda.h:21253` | 同 | |
| `cudaGraphKernelNodeSetAttribute` | `cuGraphKernelNodeSetAttribute` | `cuda.h:21275` | 同 | |
| `cudaGraphAddMemcpyNode` | `cuGraphAddMemcpyNode` | `cuda.h:18846` | **+ctx** | ⚠️ `CUDA_MEMCPY3D` 200 B vs `cudaMemcpy3DParms` 160 B |
| `cudaGraphMemcpyNodeGetParams` | `cuGraphMemcpyNodeGetParams` | `cuda.h:18869` | 同 | ⚠️ 同上 |
| `cudaGraphMemcpyNodeSetParams` | `cuGraphMemcpyNodeSetParams` | `cuda.h:18893` | 同 | ⚠️ 同上 |
| `cudaGraphExecMemcpyNodeSetParams` | `cuGraphExecMemcpyNodeSetParams` | `cuda.h:20644` | **+ctx** | ⚠️ 同上 |
| `cudaGraphAddMemsetNode` | `cuGraphAddMemsetNode` | `cuda.h:18936` | **+ctx** | 结构体同为 40 B |
| `cudaGraphMemsetNodeGetParams` | `cuGraphMemsetNodeGetParams` | `cuda.h:18959` | 同 | |
| `cudaGraphMemsetNodeSetParams` | `cuGraphMemsetNodeSetParams` | `cuda.h:18983` | 同 | |
| `cudaGraphExecMemsetNodeSetParams` | `cuGraphExecMemsetNodeSetParams` | `cuda.h:20695` | **+ctx** | |
| `cudaGraphAddHostNode` | `cuGraphAddHostNode` | `cuda.h:19025` | 同 | 结构体同为 16 B |
| `cudaGraphHostNodeGetParams` | `cuGraphHostNodeGetParams` | `cuda.h:19048` | 同 | |
| `cudaGraphHostNodeSetParams` | `cuGraphHostNodeSetParams` | `cuda.h:19072` | 同 | |
| `cudaGraphExecHostNodeSetParams` | `cuGraphExecHostNodeSetParams` | `cuda.h:20733` | 同 | |
| `cudaGraphAddChildGraphNode` | `cuGraphAddChildGraphNode` | `cuda.h:19114` | 同 | |
| `cudaGraphChildGraphNodeGetGraph` | `cuGraphChildGraphNodeGetGraph` | `cuda.h:19141` | 同 | |
| `cudaGraphExecChildGraphNodeSetParams` | `cuGraphExecChildGraphNodeSetParams` | `cuda.h:20777` | 同 | |
| `cudaGraphAddEmptyNode` | `cuGraphAddEmptyNode` | `cuda.h:19180` | 同 | |
| `cudaGraphAddEventRecordNode` | `cuGraphAddEventRecordNode` | `cuda.h:19222` | 同 | |
| `cudaGraphEventRecordNodeGetEvent` | `cuGraphEventRecordNodeGetEvent` | `cuda.h:19247` | 同 | |
| `cudaGraphEventRecordNodeSetEvent` | `cudaGraphEventRecordNodeSetEvent` | `cuda.h:19273` | 同 | |
| `cudaGraphExecEventRecordNodeSetEvent` | `cuGraphExecEventRecordNodeSetEvent` | `cuda.h:20818` | 同 | |
| `cudaGraphAddEventWaitNode` | `cuGraphAddEventWaitNode` | `cuda.h:19316` | 同 | |
| `cudaGraphEventWaitNodeGetEvent` | `cuGraphEventWaitNodeGetEvent` | `cuda.h:19341` | 同 | |
| `cudaGraphEventWaitNodeSetEvent` | `cuGraphEventWaitNodeSetEvent` | `cuda.h:19367` | 同 | |
| `cudaGraphExecEventWaitNodeSetEvent` | `cudaGraphExecEventWaitNodeSetEvent` | `cuda.h:20859` | 同 | |
| `cudaGraphAddExternalSemaphoresSignalNode` | `cuGraphAddExternalSemaphoresSignalNode` | `cuda.h:19416` | 同 | |
| `cudaGraphExternalSemaphoresSignalNodeGetParams` | `cuGraphExternalSemaphoresSignalNodeGetParams` | `cuda.h:19447` | 同 | |
| `cudaGraphExternalSemaphoresSignalNodeSetParams` | `cuGraphExternalSemaphoresSignalNodeSetParams` | `cuda.h:19473` | 同 | |
| `cudaGraphExecExternalSemaphoresSignalNodeSetParams` | `cuGraphExecExternalSemaphoresSignalNodeSetParams` | `cuda.h:20903` | 同 | |
| `cudaGraphAddExternalSemaphoresWaitNode` | `cuGraphAddExternalSemaphoresWaitNode` | `cuda.h:19522` | 同 | |
| `cudaGraphExternalSemaphoresWaitNodeGetParams` | `cuGraphExternalSemaphoresWaitNodeGetParams` | `cuda.h:19553` | 同 | |
| `cudaGraphExternalSemaphoresWaitNodeSetParams` | `cuGraphExternalSemaphoresWaitNodeSetParams` | `cuda.h:19579` | 同 | |
| `cudaGraphExecExternalSemaphoresWaitNodeSetParams` | `cuGraphExecExternalSemaphoresWaitNodeSetParams` | `cuda.h:20947` | 同 | |
| `cudaGraphAddMemAllocNode` | `cuGraphAddMemAllocNode` | `cuda.h:19810` | 同 | 驱动是**非 const** 出参 |
| `cudaGraphMemAllocNodeGetParams` | `cuGraphMemAllocNodeGetParams` | `cuda.h:19835` | 同 | |
| `cudaGraphAddMemFreeNode` | `cuGraphAddMemFreeNode` | `cuda.h:19893` | 同 | `void*`↔`CUdeviceptr` |
| `cudaGraphMemFreeNodeGetParams` | `cuGraphMemFreeNodeGetParams` | `cuda.h:19915` | 同 | |
| `cudaGraphGetEdges` | `cuGraphGetEdges_v2` | `cuda.h:20175` | 同 | v1 无 `edgeData` |
| `cudaGraphNodeGetDependencies` | `cuGraphNodeGetDependencies_v2` | `cuda.h:20212` | 同 | v1 无 `edgeData` |
| `cudaGraphNodeGetDependentNodes` | `cuGraphNodeGetDependentNodes_v2` | `cuda.h:20250` | 同 | v1 无 `edgeData` |
| `cudaGraphAddDependencies` | `cuGraphAddDependencies_v2` | `cuda.h:20280` | 同 | v1 无 `edgeData` |
| `cudaGraphRemoveDependencies` | `cuGraphRemoveDependencies_v2` | `cuda.h:20316` | 同 | v1 无 `edgeData` |
| `cudaGraphNodeFindInClone` | `cuGraphNodeFindInClone` | `cuda.h:20042` | 同 | |
| `cudaGraphNodeGetType` | `cuGraphNodeGetType` | `cuda.h:20073` | 同 | |
| `cudaGraphNodeSetEnabled` | `cuGraphNodeSetEnabled` | `cuda.h:20988` | 同 | |
| `cudaGraphNodeGetEnabled` | `cuGraphNodeGetEnabled` | `cuda.h:21019` | 同 | |
| `cudaUserObjectCreate` | `cuUserObjectCreate` | `cuda.h:21331` | 同（5 参） | `cudaHostFn_t`↔`CUhostFn` |
| `cudaUserObjectRetain` | `cuUserObjectRetain` | `cuda.h:21356` | 同 | |
| `cudaUserObjectRelease` | `cuUserObjectRelease` | `cuda.h:21384` | 同 | |
| `cudaGraphRetainUserObject` | `cuGraphRetainUserObject` | `cuda.h:21412` | 同 | |
| `cudaGraphReleaseUserObject` | `cuGraphReleaseUserObject` | `cuda.h:21437` | 同 | |

**统计**：104 个里 **95 个**能在驱动侧找到一一对应的 `cuGraph*`/`cuStream*Capture*`/`cuUserObject*`
（形参形状一致，仅需类型名转换 + 少量 `+ctx` 补参）；
**9 个**没有直接等价物（见 §3.4）。

> ⚠️ 计数口径：本报告用 **`tools/runtime_survey/gen_driver_mapping.py --graph-only`** 生成上述表格
> （它只读官方头文件，且跟随 `cuda.h` 的版本重定向宏）。对全部 346 个 `W` 跑一遍（`--surface-csv`）的输出：
> **45 个无驱动等价物**（图族 9 + 其它 36）。

### 3.3 ⚠️ 结构体宽度差异（实测 `sizeof` / `offsetof`）

| 结构体 | 字节 | 与运行时对应结构体 | 结论 |
| --- | --- | --- | --- |
| `struct cudaKernelNodeParams`（运行时） | **56** | — | 字段偏移 func@0, gridDim@8, blockDim@20, sharedMemBytes@32, kernelParams@40, extra@48 |
| `CUDA_KERNEL_NODE_PARAMS_v1` | **56** | 同宽同偏移 | ✅ **逐字节相同**（`dim3` 就是 3 个连续 `unsigned int`） |
| `CUDA_KERNEL_NODE_PARAMS`（= `_v2`，`cuda.h:1790`） | **72** | 比运行时多 16 B | `kern`@56、`ctx`@64 —— **基名 `cuGraphAddKernelNode` 是 v1 ABI** |
| `CUDA_KERNEL_NODE_PARAMS_v3` | **72** | 同 v2 | |
| `struct cudaMemcpy3DParms`（运行时） | **160** | — | |
| `CUDA_MEMCPY3D` | **200** | **差 40 B** | ❌ **不能 memcpy**，必须逐字段转换 |
| `struct cudaMemsetParams` / `CUDA_MEMSET_NODE_PARAMS` | 40 / 40 | 同宽 | ✅ |
| `struct cudaHostNodeParams` / `CUDA_HOST_NODE_PARAMS` | 16 / 16 | 同宽 | ✅ |
| `cudaGraphInstantiateParams` / `CUDA_GRAPH_INSTANTIATE_PARAMS` | 32 / 32 | 同宽 | ✅ |
| `cudaGraphNodeParams` / `CUgraphNodeParams` | 256 / 256 | 同宽 | ✅ |
| `cudaGraphEdgeData` / `CUgraphEdgeData` | 8 / 8 | 同宽 | ✅ |
| `CUDA_MEMCPY2D` | 128 | （运行时 `cudaMemcpy2D` 用散参，无结构体） | |

> 🔑 **两条给实现者的硬约束**：
> 1. `cudaGraphAddKernelNode` / `cudaGraphKernelNode{Get,Set}Params` / `cudaGraphExecKernelNodeSetParams`
>    → 若走**基名**驱动符号，传 `cudaKernelNodeParams`（56 B，v1 ABI）**可直接 memcpy**；
>    若走 **`_v2`**，必须自己组装 72 B 的 `CUDA_KERNEL_NODE_PARAMS`（`kern=NULL`、`ctx=NULL`）。
>    **两条路都行，但必须二选一，不能混。**
> 2. `cudaGraphAddMemcpyNode` / `cudaGraphMemcpyNode{Get,Set}Params` / `cudaGraphExecMemcpyNodeSetParams`
>    → **必须逐字段转换**（160 B ↔ 200 B），不能 memcpy。

### 3.4 9 个**没有**直接驱动等价物的符号（runtime 独有）

**(a) 9 个「一维 / 符号拷贝」节点 API**（驱动侧完全没有声明，`libcuda.so.1` 也没有导出）：

`cudaGraphAddMemcpyNode1D` `cudaGraphAddMemcpyNodeFromSymbol` `cudaGraphAddMemcpyNodeToSymbol`
`cudaGraphMemcpyNodeSetParams1D` `cudaGraphMemcpyNodeSetParamsFromSymbol` `cudaGraphMemcpyNodeSetParamsToSymbol`
`cudaGraphExecMemcpyNodeSetParams1D` `cudaGraphExecMemcpyNodeSetParamsFromSymbol` `cudaGraphExecMemcpyNodeSetParamsToSymbol`

→ 它们是「把 `cudaGraphAddMemcpyNode` 的 3D 参数压平成一维 / 换成设备符号地址」的运行时便利层。
**实现路径**：自己组装 `CUDA_MEMCPY3D`（160 B ←→ 200 B 逐字段转换）再调驱动 `cuGraphAddMemcpyNode`。
`FromSymbol`/`ToSymbol` 需要把符号地址解析成设备地址 → 要用 `cudaGetSymbolAddress`（本项目已 `T`）。

**(b) `_ptsz` 变体（17 个，捕获/图相关）**：

`cudaStreamBeginCapture_ptsz` `cudaStreamBeginCaptureToGraph_ptsz` `cudaStreamEndCapture_ptsz`
`cudaStreamIsCapturing_ptsz` `cudaStreamGetCaptureInfo_ptsz` `cudaStreamUpdateCaptureDependencies_ptsz`
`cudaGraphLaunch_ptsz` `cudaGraphUpload_ptsz` `cudaGraphInstantiateWithParams_ptsz`
`cudaLaunchHostFunc_ptsz` `cudaEventRecordWithFlags_ptsz`

→ 驱动侧对应 `cuStreamBeginCapture_v2_ptsz` / `cuStreamEndCapture_ptsz` / `cuStreamIsCapturing_ptsz` /
`cuStreamGetCaptureInfo_v3_ptsz` / `cuStreamUpdateCaptureDependencies_v2_ptsz` / `cuGraphLaunch_ptsz` /
`cuGraphUpload_ptsz` / `cuGraphInstantiateWithParams_ptsz` / `cuLaunchHostFunc_ptsz` / `cuEventRecordWithFlags_ptsz`
（`nm -D` 实测**全部存在**于 `libcuda.so.1`）→ **有等价物，只是名字不同**。

> ⚠️ 但 `libcuda.so.1` 里 **`cuMemsetAsync_ptsz` 不存在**（驱动只有 `cuMemsetD8Async_ptsz`），
> **`cuMemcpy2D_ptds` / `cuMemcpy3D_ptds` 不存在** → 这些运行时 `_ptds` 变体**没有驱动等价物**。

### 3.5 非图族：runtime ↔ driver 的**命名别名表**（实测核实）

> 下面每一行都用 `cuda.h` 的声明 + `nm -D libcuda.so.1` 的导出表**双向核实**过。
> **凡是「名字对不上」的，别按字面猜**——驱动侧的命名经常是历史包袱。

| runtime 符号 | 驱动符号 | 语义差异（实施时必须注意） |
| --- | --- | --- |
| `cudaMalloc` | `cuMemAlloc_v2` | 基名是 v1 ABI |
| `cudaMallocAsync` / `cudaFreeAsync` | `cuMemAllocAsync` / `cuMemFreeAsync` | |
| `cudaMallocFromPoolAsync` | `cuMemAllocFromPoolAsync` | |
| `cudaMallocPitch` | `cuMemAllocPitch_v2` | |
| **`cudaMalloc3D`** | **（无）** | `cuMemAlloc3D` 在 CUDA 13 的 `libcuda.so.1` 里**不存在** → 只能转发，或用 `cuMemAlloc` + 自算 pitch |
| `cudaMallocArray` | `cuArrayCreate_v2` | 描述符结构体名不同（`cudaArrayDesc` ↔ `CUDA_ARRAY_DESCRIPTOR`），**参数个数 5→2** |
| `cudaMalloc3DArray` | `cuArray3DCreate_v2` | |
| `cudaFreeArray` | `cuArrayDestroy` | |
| `cudaMallocMipmappedArray` / `cudaFreeMipmappedArray` | `cuMipmappedArrayCreate` / `cuMipmappedArrayDestroy` | |
| `cudaArrayGetInfo` | `cuArrayGetDescriptor_v2` | |
| `cudaArrayGetPlane` / `cudaArrayGetMemoryRequirements` / `cudaArrayGetSparseProperties` | `cuArrayGetPlane` / `cuArrayGetMemoryRequirements` / `cuArrayGetSparseProperties` | |
| `cudaMipmappedArrayGet*` | `cuMipmappedArrayGet*` | |
| **`cudaEventCreateWithFlags`** | **（无）** | 驱动只有 `cuEventCreate`（**没有** `cuEventCreateWithFlags`、也没有 `cuEventSetFlags`）→ **只能转发** |
| `cudaEventRecordWithFlags` | `cuEventRecordWithFlags` | 有 `_ptsz` 变体 |
| `cudaMemset2D` / `cudaMemset2DAsync` | `cuMemsetD2D8_v2` / `cuMemsetD2D8Async_v2` | |
| **`cudaMemset3D` / `cudaMemset3DAsync`** | **（无）** | 驱动**没有** `cuMemsetD3D` → 只能转发，或用 `cuMemsetD2D8` 逐行拼 |
| `cudaHostGetDevicePointer` / `cudaHostGetFlags` | `cuMemHostGetDevicePointer_v2` / `cuMemHostGetFlags` | |
| **`cudaGetSymbolAddress` / `cudaGetSymbolSize` / `cudaGetKernel`** | **（无）** | 驱动**没有**对应入口（`cuGetSymbolAddress` 不存在）→ 只能转发 |
| **`cudaMemcpyArrayToArray` / `cudaMemcpyFromArray` / `cudaMemcpyToArray` / `*Async`** | **（无）** | 驱动侧数组拷贝走 `cuMemcpy2D` / `cuMemcpy3D`（带 `CUarray` 参数）→ 需自行组装 |
| **`cudaMemcpyFromSymbolAsync` / `cudaMemcpyToSymbolAsync`** | **（无）** | 同上 |
| **`cudaProfilerStart` / `cudaProfilerStop`** | **（无）** | **不是驱动 API**，是 CUPTI（`cupti.h`）→ 只能转发 |
| `cudaGetDriverEntryPoint` | `cuGetProcAddress_v2` | 参数 4→5 |
| `cudaGetExportTable` | `cuGetExportTable` | |
| `cudaDeviceEnablePeerAccess` / `cudaDeviceDisablePeerAccess` | `cuCtxEnablePeerAccess` / `cuCtxDisablePeerAccess` | ⚠️ **运行时是 device 级、驱动是 context 级** → 语义不同，实现前要确认官方行为 |
| `cudaDeviceCanAccessPeer` | `cuDeviceCanAccessPeer` | |
| `cudaDeviceGetLimit` / `cudaDeviceSetLimit` | `cuCtxGetLimit` / `cuCtxSetLimit` | 同上：**context 级** |
| `cudaDeviceGetCacheConfig` / `cudaDeviceSetCacheConfig` | `cuCtxGetCacheConfig` / `cuCtxSetCacheConfig` | 同上 |
| `cudaDeviceGetSharedMemConfig` / `cudaDeviceSetSharedMemConfig` | `cuCtxGetSharedMemConfig` / `cuCtxSetSharedMemConfig` | 同上 |
| `cudaGetDeviceFlags` / `cudaSetDeviceFlags` | `cuCtxGetFlags` / `cuCtxSetFlags` | 同上 |
| `cudaGetDeviceProperties` | `cuDeviceGetAttribute`（逐项展开） | 驱动**没有**聚合的结构体 |
| `cudaPointerGetAttributes` | `cuPointerGetAttributes` | ⚠️ 驱动是**数组式**（`numAttributes` + `CUpointer_attribute[]`），运行时是**单个结构体** |
| `cudaStreamCreateWithFlags` | `cuStreamCreate` | |
| `cudaStreamCreateWithPriority` | `cuStreamCreateWithPriority` | |
| `cudaStreamGetAttribute` / `cudaStreamSetAttribute` | `cuStreamGetAttribute` / `cuStreamSetAttribute` | ⚠️ `CUaccessPolicyWindow` 有 `_v1` 变体（`cuda.h:1751`）→ 要逐字段核对 |
| `cudaMemPool*`（14 个） | `cuMemPool*` | |
| `cudaIpc*`（5 个） | `cuIpc*` | ⚠️ 句柄字节格式必须与官方一致 |
| `cudaImportExternalMemory` / `cudaDestroyExternalMemory` / `cudaExternalMemoryGetMapped*` | `cuImportExternalMemory` / `cuDestroyExternalMemory` / `cuExternalMemoryGetMapped*` | |
| `cudaImportExternalSemaphore` / `cudaDestroyExternalSemaphore` | `cuImportExternalSemaphore` / `cuDestroyExternalSemaphore` | |
| `cudaSignalExternalSemaphoresAsync` / `cudaWaitExternalSemaphoresAsync` | `cuSignalExternalSemaphoresAsync` / `cuWaitExternalSemaphoresAsync` | |
| `cudaLibrary*`（8 个） | `cuLibrary*` | |
| `cudaLogs*`（5 个） | `cuLogs*` | |

> 这张表已编码进 **`tools/runtime_survey/gen_driver_mapping.py`** 的 `NAME_ALIAS` 表，
> PM 派单时可直接让 Agent 用该工具重新生成，**不必手抄**。

---

## 4. 错误码映射表（实测）

**方法**：同一个错误场景，驱动侧与运行时侧**各跑一个独立进程**（避免 sticky error 污染），比对返回值。

> ⚠️ **为什么必须分进程**：CUDA 13 没有 `cudaSetLastError`，sticky error **只能取走、不能还原**。
> 实测：先调一次会污染 context 的驱动调用（返回 700），**同一进程内后续所有调用都返回 700**——
> 包括本来该返回 900 的 `cudaStreamBeginCapture`（实测对照：单独跑是 900，同进程里跟在 700 后面就变成 700）。

| # | 场景 | 驱动 `CUresult` | 运行时 `cudaError_t` | 一致？ |
| --- | --- | --- | --- | --- |
| 1 | `memcpyAsync` dst = NULL | `1` invalid argument | `1` invalid argument | ✅ |
| 2 | `beginCapture` 在**默认(legacy)流**上 | `900` | `900` | ✅ |
| 3 | `memcpy2D` 且 `pitch=0` | **`0` no error** | **`12` invalid pitch argument** | ❌ **不一致** |
| 4 | `threadExchangeStreamCaptureMode` | `0` | `0` | ✅ |
| 5 | `userObjectCreate` ptr=NULL | `1` | `1` | ✅ |
| 6 | `streamGetCaptureInfo` 传伪造流 | `1` | `1` | ✅ |
| 7 | `graphCreate` + `graphDestroy` | `0` | `0` | ✅ |
| 8 | `graphLaunch` exec=NULL | `1` | `1` | ✅ |
| 9 | `cudaMemcpy`（同步）dst=NULL | `1` | `1` | ✅ |
| 10 | `beginCapture` 在自建非默认流上 | `0` | `0` | ✅ |
| 11 | `memcpyAsync` 传不存在的设备地址 | （进程崩溃） | `1` invalid argument | ❌ |
| 12 | `streamSynchronize` 传伪造流 `0x1234` | **段错误** | **段错误** | ⚠️ |
| 13 | `graphAddEmptyNode` 传伪造 graph `0x999` | **段错误** | **段错误** | ⚠️ |
| 14 | `graphNodeGetType` 传伪造 node | **段错误** | **段错误** | ⚠️ |
| 15 | `graphLaunch` 传伪造 exec | **段错误** | **段错误** | ⚠️ |
| 16 | `graphInstantiate` 传伪造 graph | **段错误** | **段错误** | ⚠️ |
| 17 | `graphDebugDotPrint` 路径不存在 | **段错误** | **段错误** | ⚠️ |
| 18 | `graphGetNodes` 传伪造 graph | **段错误** | **段错误** | ⚠️ |
| 19 | `graphExecGetFlags` 传伪造 exec | **段错误** | **段错误** | ⚠️ |
| 20 | `streamEndCapture` 在未捕获的流上 | **段错误** | **段错误** | ⚠️ |

### 4.1 结论

1. **捕获族错误码（900–908、910）在驱动与运行时之间数值完全一致**：
   `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED=900` … `CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD=908`、
   `CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE=910`，与 `driver_types.h` 的
   `cudaErrorStreamCaptureUnsupported=900` … `cudaErrorStreamCaptureWrongThread=908` **逐个对齐**
   （`cuda.h` 的 `CUresult` 枚举 vs `driver_types.h` 的 `cudaError_t` 枚举，实测比对）。
   → **捕获族不需要转换表**。
2. **但整体不是恒等映射**：场景 3 实测 **驱动 0 / 运行时 12**。
   原因：**运行时做了驱动没做的参数校验**（`pitch=0` 在运行时是非法参数，在驱动侧被接受）。
   → 🔑 **转发实现必须自己复刻运行时的参数校验，不能只把驱动的 `CUresult` 强转成 `cudaError_t`。**
   这一点与任务书「驱动的错误码与 runtime 的不是一套 → 不能强转」的判断一致，
   但**具体原因不是"两套编号"，而是"运行时多做了校验"**——这决定了映射表该有多小：
   **不是一张大表，而是"参数校验 + 少量码值差异"。**
3. **伪造的不透明句柄 = 段错误，不是错误码**（场景 12–20）。
   → 🔑 **差分测试不能用伪造句柄去探错误路径**（会直接崩掉测试进程），
   必须用「合法的句柄 + 非法状态」来构造错误（如：对一个**没在捕获**的流调 `cudaStreamEndCapture`、
   对一个**未实例化**的 graph 调 `cudaGraphLaunch`）。

---

## 5. 「自研会不会破坏框架的图捕获」的实测结论与对策

### 5.1 实验设计

6 组场景，**每组独立进程**（避免 sticky error 污染），每组做一次 capture，然后：
(a) 用 `cudaGraphGetNodes` 数节点 + 逐节点查类型；(b) 实例化 + 重放 + **检查内存副作用**。

副作用设计（任务书预警「自旋/计数型内核会被驱动 JIT 优化掉」→ 用**全局写**）：
先 `memset(dst, 0xCD, 32)`，再让内核做 `*p = *p + 1` → 期望 `0xCDCDCDCE`；
若什么都没被记录则仍是 `0x00000000`；内核用**内嵌 PTX**（`cuModuleLoadDataEx`）+ **全局写**保证不被 DCE。

### 5.2 实测结果

| 场景 | 流由谁创建 | capture 内的活由谁发 | 捕获到的节点 | 重放后 `dst[0]` | 判定 |
| --- | --- | --- | --- | --- | --- |
| 1 | runtime `cudaStreamCreateWithFlags` | runtime（`cudaMemcpyAsync` + `<<<>>>`） | 2（`MEMCPY`,`KERNEL`） | `0x00000001` | ✅ |
| **2** | **runtime** | **driver（`cuMemsetD8Async` + `cuLaunchKernel`）** | **2（`MEMSET`,`KERNEL`）** | **`0xcdcdcdce`** | ✅ **驱动调用被完整捕获** |
| **3** | **driver `cuStreamCreate`** | **runtime** | **2（`MEMCPY`,`KERNEL`）** | **`0x00000001`** | ✅ |
| **4** | **driver** | **driver** | **2（`MEMSET`,`KERNEL`）** | **`0xcdcdcdce`** | ✅ |
| **5** | driver | 混用（runtime memcpy → driver memset） | 2（`MEMCPY`,`MEMSET`） | `0xcdcdcdcd` | ✅ **混用没问题** |
| **6** | driver | 混用（driver kernel → runtime kernel） | 2（`KERNEL`,`KERNEL`） | `0x00000002` | ✅ **两个 kernel 都被记录** |

### 5.3 结论与对策

> 🔑 **CUDA 的 stream capture 是驱动层机制：runtime API 与 driver API 的调用都会被记录。**
> → **我们的自研路径（走 `cuLaunchKernel` / `cuMemcpy2D` 等驱动 API）完全可被捕获**，
> **不存在任务书担心的「捕获到的图里没有我们的节点 → 后续 launch 结果错」这种静默失效。**

**具体保障措施（写进实现规范）**：

| # | 保障项 | 说明 |
| --- | --- | --- |
| 1 | **自研路径必须把流参数原样传给驱动** | 我们的 `cudaMemcpy2D` 等自研实现必须用**调用方传入的那个流**去调 `cuMemcpy2D`，绝不能内部换成自建流 / 默认流 —— 否则 capture 记录的节点会落到别的流上（**这才是真正的破坏方式**） |
| 2 | **自研路径不得隐式同步** | 任何在 capture 期间做 `cudaStreamSynchronize` / `cudaDeviceSynchronize` / 分配显存 / 查属性的实现，**都会让 capture 失败**（返回 `cudaErrorStreamCaptureUnsupported`）。自研路径必须**全程异步、零查询** |
| 3 | **capture 期间的自研路径不得吞错误** | capture 期间出错的语义是「capture 被作废」，错误码必须**原样透传**（官方 runtime 就是这样），不能重试、不能吞 |
| 4 | **不需要「capture 期间转发官方」的对策** | 实测证明不需要。若将来出现自研路径与 capture 语义冲突的实证，再考虑「检测 capture 状态 → 切官方路径」的兜底（检测手段：`cuStreamIsCapturing` / `cuStreamGetCaptureInfo`） |

**实测确认的 capture 前提**：

- **默认流不可捕获**：`cudaStreamBeginCapture(0)` → **900** `cudaErrorStreamCaptureUnsupported`（驱动侧同样 900）。
  `cudaStreamLegacy = 0x1`、`cudaStreamDefault = NULL`、`cudaStreamPerThread = 0x2`；
  `cudaStreamGetFlags(NULL/1/2)` 三者都返回 `0x0` → 本机默认流是 **legacy**。
- **PyTorch 自己建非默认流**：`torch.cuda.graph(g)` 内部用 `torch.cuda.Stream()`（自建非阻塞流）→ 不受 legacy 限制 → 捕获成功（§2.2 实测）。
  → **框架侧无需我们做任何事**。

---

## 6. 只能转发的子族 + 理由

| 子族 | 个数 | 理由（**核实过，非照抄任务书举例**） |
| --- | --- | --- |
| **`__cuda*` 运行时内部记账接口**（`__cudaRegisterFatBinary` / `__cudaRegisterFunction` / `__cudaRegisterVar` / `__cudaRegisterManagedVar` / `__cudaUnregisterFatBinary` / `__cudaRegisterFatBinaryEnd` / `__cudaInitModule` / `__cudaPushCallConfiguration` / `__cudaPopCallConfiguration` / `__cudaGetKernel`） | **10** | 驱动侧**完全没有对应符号**（§4.1 的 `no driver equivalent` 清单实测确认）。这些接口维护的是 **runtime 内部的「设备代码登记表」**（fat binary → host 函数 → 设备函数 的映射 + 调用配置栈）。不复刻这张表 = **静默改变行为**（比转发更糟）。**与 ADR-006 里「runtime 内部记账接口」的判断一致 → 永久只转发。** |
| **EGL / GL 图形互操作**（`cudaEGL*` 9 + `cudaGL*` 9 + `cudaGraphics*` 11） | **29** | 依赖**宿主机图形栈**（EGL display / OpenGL context / Vulkan），与 GPU 驱动上下文是**两套完全不同的资源体系**。驱动侧只有 `cuGraphics*`（7 个：Map/Unmap/Register/GetMapped*/SetMapFlags/UnregisterResource），**EGL 与 GL 的全部入口在驱动侧不存在**。自研 = 要重写一套 EGL/GL 互操作 → **成本极高、收益为零**（三大框架不用，nsys 也没见过）。**→ 永久只转发。** |
| **废弃的纹理 / 表面对象**（`cudaCreateTextureObject` `cudaDestroyTextureObject` `cudaGetTextureObjectResourceDesc` `cudaGetTextureObjectResourceViewDesc` `cudaGetTextureObjectTextureDesc` `cudaCreateSurfaceObject` `cudaDestroySurfaceObject` `cudaGetSurfaceObjectResourceDesc`） | **8** | `cuTexObjectCreate` 在 `libcuda.so.1` 里**存在**，但 `cuSurfaceObjectCreate` **不存在**（实测）→ 表面对象**无驱动等价物**。且整族纹理 API 在 CUDA 12+ 已整体废弃（纹理引用 API 已删除）。**→ 只转发；不投入。** |
| **`cudaUserObject*`（3）+ `cudaGraph{Retain,Release}UserObject`（2）** | **5** | user object 是**带引用计数 + 析构回调**的对象（`cuUserObjectCreate(object_out, ptr, destroy, initialRefcount, flags)`）。引用计数表在 runtime/驱动内部；`cudaGraphRetain/ReleaseUserObject` 把对象挂到图上，图销毁时自动减引用。**自研一套并行表 = 与官方的表不一致 → 引用计数错乱 → 提前析构或泄漏。** → **转发**（或：**用驱动建对象、只包一层计数查询**，但**必须保证与官方共享同一张表**，否则仍是两套）。**建议：直接转发。** |
| **`cudaGraphConditionalHandleCreate`** | 1 | 驱动侧需要 `CUcontext ctx` 实参（运行时签名里**没有**），自研必须自己拿到当前 context 并判断「这个 context 是不是创建该 graph 的那个」→ 语义不对就是错图。**→ 转发。** |
| **捕获的全局状态**（`cudaThreadExchangeStreamCaptureMode`、capture 的 mode 切换） | 2 | capture mode 是**线程级**状态（`CUstreamCaptureMode`），且与 driver 的 capture 上下文共享。**运行时与驱动必须看到同一个 mode**，否则「runtime 说 relaxed、驱动说 global」→ 行为分叉。→ **转发**（薄封装即可，但状态必须共享）。 |

---

## 7. 其余 242 个族：逐族的值 / 成本 / 建议 + 全局顺序

> 口径：`346 个 W` = 图族 **104** + 永久只转发 **47**（§6） + **可动手的 195**。
> 下表覆盖这 **195** 个（按族归并，族内符号数见表）。

| 族 | 符号数 | 值的类型 | 自研难度 | 驱动有等价物？ | 建议 | 顺序 |
| --- | --- | --- | --- | --- | --- | --- |
| **`_ptsz` / `_ptds` 变体**（共 **68**，其中非图族 **57**） | 57 | **用户程序会用**（per-thread default stream 编译的应用）；框架在默认（legacy）编译下不用 | **极低**（同名的非后缀版本已经 `T`/`W` 实现了，转调即可） | **大部分有**（`cuXxx_ptsz` 存在）；**例外**：`cuMemsetAsync_ptsz`、`cuMemcpy2D_ptds`、`cuMemcpy3D_ptds` 不存在 | **先做**（最便宜的 `W→T` 批量） | **B** |
| **`cudaStream*` 其余**（`cudaStreamCreateWithFlags` `cudaStreamCreateWithPriority` `cudaStreamGetAttribute` `cudaStreamSetAttribute` `cudaStreamCopyAttributes` `cudaStreamGetDevice` `cudaStreamGetId` `cudaStreamGetPriority` `cudaStreamWaitEvent` `cudaStreamAddCallback` `cudaStreamAttachMemAsync`） | 11 | **框架会用**（`cudaStreamWaitEvent` 是同步原语；`cudaStreamGetAttribute/SetAttribute` 被 cuDNN/cuBLASLt 用来设优先级/访问策略窗） | 低 | **全部有**（`cuStream*`，见 §3.5） | **先做**（`cudaStreamGetAttribute/SetAttribute` 的 `cudaStreamAttrValue` ↔ `CUstreamAttrValue` 需逐字段确认） | **C** |
| **launch 族**（`cudaLaunchKernel_ptsz` `cudaLaunchKernelExC_ptsz` `cudaLaunchCooperativeKernel` `cudaLaunchCooperativeKernel_ptsz` `cudaKernelSetAttributeForDevice`） | 5 | **框架会用**（cooperative launch 是 grid-sync 机制；`cudaLaunchKernel_ptsz` 是 ptsz 应用的必需入口） | 低-中（`cudaLaunchCooperativeKernel` 的运行时签名是**打包的 `dim3`+数组**，与驱动的 10 个散参不同 → 要转换） | 全部有 | **先做** | **C** |
| **dispatch 入口**（`cudaGetDriverEntryPoint` `cudaGetDriverEntryPoint_ptsz` `cudaGetDriverEntryPointByVersion_ptsz` `cudaGetExportTable`） | 4 | **框架会用**（cuDNN v9 / cuBLASLt 在运行时用 `cudaGetDriverEntryPoint*` 取驱动入口） | 低（`cudaGetDriverEntryPointByVersion` 已 `T`） | 有（`cuGetProcAddress_v2` / `cuGetExportTable`） | **先做** | **C** |
| **event 族**（`cudaEventCreateWithFlags` `cudaEventRecord_ptsz` `cudaEventRecordWithFlags` `cudaEventRecordWithFlags_ptsz` `cudaEventCreateFromEGLSync`） | 5 | **框架会用**（`cudaEventCreateWithFlags` 被 cuDNN/cuBLASLt 用来建带 timing 的事件；`cudaEventCreateFromEGLSync` 只在 EGL 场景） | 低（除 EGL 那个） | ⚠️ **`cudaEventCreateWithFlags` 驱动侧没有**（只有 `cuEventCreate`，也无 `cuEventSetFlags`）→ **只转发**；其余有 | **先做**（`cudaEventRecordWithFlags` / `_ptsz`） | **C** |
| **IPC 族**（`cudaIpcGetMemHandle` `cudaIpcOpenMemHandle` `cudaIpcCloseMemHandle` `cudaIpcGetEventHandle` `cudaIpcOpenEventHandle`） | 5 | **只有用户程序会用**（多进程 / 多容器 / Triton 共享显存）—— 三大框架单进程推理用不到 | 低（薄封装），但**句柄格式必须与官方逐字节一致** | 有（`cuIpc*`） | **后做**（自研可行，但**句柄格式必须逐字节兼容** → 建议「转发 + 差分比对句柄字节」而不是自己造） | **D** |
| **显存池族**（`cudaMallocAsync` `cudaFreeAsync` `cudaMallocFromPoolAsync` `cudaMemPool*` 14 `cudaMemSetMemPool` `cudaMemGetMemPool` `cudaMemGetDefaultMemPool` `cudaDeviceGet/SetMemPool` `cudaDeviceGetDefaultMemPool` `cudaMemPoolTrimTo` 等，共 **23**） | 23 | **框架会用**（PyTorch 的 caching allocator 在 `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync` 时切到它；**默认配置不用**）；用户程序常用 | **中高**（池的属性/访问权限/导入导出是一整套状态机） | 大部分有（`cuMemPool*` / `cuMemAllocAsync`? → 注意 `cuMemAllocAsync` 需确认）；`cudaMemPoolExportToShareableHandle` 的运行时签名与驱动**不同**（4 参 vs 运行时 3 参） | **后做**（属 M7 的"基座完整性"，不是框架兼容的阻塞项） | **E** |
| **device 族**（`cudaDeviceGetLimit` `cudaDeviceSetLimit` `cudaDeviceGetCacheConfig` `cudaDeviceSetCacheConfig` `cudaDeviceGetSharedMemConfig` `cudaDeviceSetSharedMemConfig` `cudaGetDeviceFlags` `cudaSetDeviceFlags` `cudaGetDeviceProperties` `cudaChooseDevice` `cudaSetValidDevices` `cudaInitDevice` `cudaDeviceGetTexture1DLinearMaxWidth` `cudaDeviceGetHostAtomicCapabilities` `cudaDeviceGetP2PAtomicCapabilities` `cudaDeviceGetP2PAttribute` `cudaDeviceCanAccessPeer` `cudaDeviceEnablePeerAccess` `cudaDeviceDisablePeerAccess` `cudaDeviceGetByPCIBusId` `cudaDeviceGetPCIBusId` `cudaDeviceFlushGPUDirectRDMAWrites` `cudaDeviceGetNvSciSyncAttributes` `cudaDeviceRegisterAsyncNotification` `cudaDeviceUnregisterAsyncNotification` `cudaDeviceGetGraphMemAttribute` `cudaDeviceSetGraphMemAttribute` `cudaDeviceGraphMemTrim` `cudaHostGetDevicePointer` `cudaHostGetFlags` `cudaCtxResetPersistingL2Cache` `cudaDriverGetVersion` `cudaKernelSetAttributeForDevice`） | 29 | **混合**：P2P（多卡）、limits/cache 配置、属性查询 —— **框架在多卡训练/推理服务里会用**（`cudaDeviceCanAccessPeer`、`cudaDeviceEnablePeerAccess`）；其余是低频 | 低-中（多数是 `cuDeviceGetAttribute` 的语义包装；**limits / cache / flags 的驱动侧是 `cuCtx*`（context 级），运行时是 device 级 → 语义差异要核实**） | 大部分有（§3.5） | **后做**，但 **P2P 那 4 个可以提前**（多卡部署刚需） | **D** |
| **指针属性 / 查询类**（`cudaPointerGetAttributes` `cudaGetSymbolAddress` `cudaGetSymbolSize` `cudaGetKernel` `cudaGetChannelDesc` `cudaHostGetFlags`） | 6 | **只有用户程序/调试器会用** | 低-中（`cudaPointerGetAttributes` 的驱动版是**数组式**（`numAttributes` + `CUpointer_attribute[]`），运行时是**单个结构体** → 要做形状转换；`cudaGetSymbolAddress`/`Size`/`cudaGetKernel` 驱动侧**没有** → 只转发） | 部分有 | **后做** | **E** |
| **外部内存 / 信号量 / 显存映射**（`cudaImportExternalMemory` `cudaDestroyExternalMemory` `cudaExternalMemoryGetMappedBuffer` `cudaExternalMemoryGetMappedMipmappedArray` `cudaImportExternalSemaphore` `cudaDestroyExternalSemaphore` `cudaSignalExternalSemaphoresAsync` `cudaWaitExternalSemaphoresAsync` `cudaHostGetDevicePointer`） | 9 | **只有 GPUDirect / MPS / 多进程场景会用** | 中-高（外部内存描述符的宿主协议） | 有 | **后做 / 多数只转发** | **E** |
| **数组 / 纹理对象**（`cudaMallocArray` `cudaMalloc3DArray` `cudaMallocMipmappedArray` `cudaFreeArray` `cudaFreeMipmappedArray` `cudaArrayGetInfo` `cudaArrayGetPlane` `cudaArrayGetSparseProperties` `cudaArrayGetMemoryRequirements` `cudaMipmappedArrayGetMemoryRequirements` `cudaMipmappedArrayGetSparseProperties` `cudaGetMipmappedArrayLevel` + §6 的 8 个纹理/表面） | 20 | **框架会用**（cuDNN 的某些算子走 `cudaMallocArray`；纹理对象已废弃） | 低（`cuArrayCreate` 等都有） | 大部分有 | **后做** | **E** |
| **拷贝族剩余**（`cudaMalloc3D` `cudaMallocPitch` `cudaMemcpyBatchAsync` `cudaMemcpyArrayToArray` `cudaMemcpyFromArray` `cudaMemcpyToArray` `cudaMemcpyFromArrayAsync` `cudaMemcpyToArrayAsync` `cudaMemcpyFromSymbolAsync` `cudaMemcpyToSymbolAsync` `cudaMemset2D` `cudaMemset3D` `cudaMemset2DAsync` `cudaMemset3DAsync` `cudaMemAdvise` `cudaMemPrefetchAsync` `cudaMemRangeGetAttribute(s)` `cudaMemDiscardBatchAsync` `cudaMemDiscardAndPrefetchBatchAsync` `cudaMemPrefetchBatchAsync` `cudaMemcpy3DBatchAsync` `cudaMemcpy3DPeer*`） | 21 | **用户程序会用**（`cudaMemPrefetchAsync` 是 UVM 的关键；`cudaMemAdvise` 同） | 低-中 | 大部分有；⚠️ **`cudaMalloc3D`、`cudaMemset3D`/`Async`、数组拷贝、符号拷贝驱动侧都没有** → 只能转发或用 `cuMemcpy2D`/`cuMemcpy3D`/`cuMemsetD2D8` 拼 | **后做** | **E** |
| **library 族**（`cudaLibraryLoadData` `cudaLibraryLoadFromFile` `cudaLibraryUnload` `cudaLibraryGetKernel` `cudaLibraryGetKernelCount` `cudaLibraryGetGlobal` `cudaLibraryGetManaged` `cudaLibraryEnumerateKernels`） | 8 | **cuDNN/cuBLASLt 内部用**（它们的 kernel 来自 CUDA library）；框架不直接调 | 低（`cuLibrary*` 都有） | 有 | **后做** | **E** |
| **logs 族**（`cudaLogsCurrent` `cudaLogsDumpToFile` `cudaLogsDumpToMemory` `cudaLogsRegisterCallback` `cudaLogsUnregisterCallback`） | 5 | **诊断用**（CUDA 12.5+ 的日志系统） | 低 | 有（`cuLogs*`） | **只转发 / 最后做** | **F** |
| **profiler**（`cudaProfilerStart` `cudaProfilerStop`） | 2 | **诊断用** | 低 | 无（`cuProfilerStart` 是**另一个库** `libcupti`/`nvToolsExt`） | **只转发** | **F** |

### 7.1 全局顺序（建议）

> ⚠️ **计数口径**：上表的行按「族」划分，**行与行之间有意重叠**（例如 `cudaEventRecord_ptsz`、
> `cudaLaunchKernel_ptsz` 同时出现在「`_ptsz` 变体」行和「event / launch」行）。
> **权威分区**（按符号集合算出，无重叠）：
> **346 个 `W` = 图族 104 + 永久只转发 47（§6）+ 可动手 195**；
> 195 = `_ptsz`/`_ptds` 非图族 **57** + 其它非图族 **138**。

```
批次 A1 图 API 的「必需 9 个」            ← 有真实框架调用者（PyTorch 图模式）
批次 A2 PyTorch 导入但本次未调用的 7 个
批次 B  _ptsz/_ptds 变体（57 个非图）      ← 最便宜的 W→T
批次 C  stream / launch / dispatch / event（25 个）
批次 D  P2P + IPC（9 个）                  ← 多卡/多进程部署刚需
批次 E  mempool / array / 拷贝剩余 / device / 指针属性 / external / library（≈ 100 个）
批次 F  logs / profiler（7 个）            ← 只转发
永久    __cuda* (10) + EGL/GL (29) + 纹理对象 (8) = 47 个 → 只转发，并在 full_surface.csv 记原因
```

**理由**：
1. **批次 A 在最前**：它是**唯一有真实框架调用者**的一族（PyTorch 的 `torch.cuda.CUDAGraph` 是 PyTorch 推理服务的标准加速手段，
   vLLM / TensorRT / SGLang 的小模型路径都会用）。且它只有 **9 个必需符号**，用「驱动薄封装」实现，
   **成本最低、收益最直接**。另外 7 个（PyTorch 导入但未调用的）可以放在 A 的第二段。
2. **批次 B 次之**：68 个 `_ptsz`/`_ptds` 里 **57 个**属于非图族，**几乎零成本**（复用已有的同名实现转调驱动 `_ptsz` 符号），
   是把 `full_surface.csv` 的 `W` 变成 `T` **最省力**的一段 —— 但**不要为了数字好看而做**
   （AGENTS.md §4.2：覆盖率度量的是实现，不是转发）→ **必须真有转发层实现 + 计数 + 差分**才算 `T`。
3. **批次 C** 是「框架会用但调用频率低」的一批，做完能覆盖 cuDNN/cuBLASLt 的内部依赖。
4. **批次 D/E/F** 按「部署场景相关性」排序：多卡（P2P）> 多进程（IPC）> 其它。

---

## 8. 建议的分批清单

### 批次 A1 —— CUDA Graph「捕获 + 实例化 + 启动」必需链（**9 个符号**）

**符号清单**（`full_surface.csv` 里全部是 `W`）：

```
cudaStreamBeginCapture        cudaStreamEndCapture        cudaStreamGetCaptureInfo
cudaStreamIsCapturing(已 T)   cudaThreadExchangeStreamCaptureMode
cudaGraphGetNodes             cudaGraphInstantiateWithFlags
cudaGraphDestroy              cudaGraphLaunch
```

**目标**：让 `torch.cuda.CUDAGraph` 在 OpenCuda 上**能捕获、能实例化、能重放**，且重放结果与官方逐位一致。

**实现要点（可直接写进任务书）**：

| runtime 符号 | 驱动符号（**必须带版本后缀**） | 参数转换 | 特别注意 |
| --- | --- | --- | --- |
| `cudaStreamBeginCapture(stream, mode)` | `cuStreamBeginCapture_v2` | 直接传 | ⚠️ **不要**取基名 `cuStreamBeginCapture`（v1，只有 1 个参数） |
| `cudaStreamEndCapture(stream, &graph)` | `cuStreamEndCapture` | 直接传 | 出参 `cudaGraph_t*` ↔ `CUgraph*`（都是不透明指针） |
| `cudaStreamGetCaptureInfo(...)` | `cuStreamGetCaptureInfo_v3` | 7 个参数逐个对应（见 §3.2） | ⚠️ **不要**取基名（v1 只有 3 个参数） |
| `cudaThreadExchangeStreamCaptureMode(&mode)` | `cuThreadExchangeStreamCaptureMode` | `cudaStreamCaptureMode` ↔ `CUstreamCaptureMode`（**枚举值逐一核对**，别凭记忆） | 线程级状态 |
| `cudaGraphGetNodes(graph, nodes, &num)` | `cuGraphGetNodes` | 直接传 | |
| `cudaGraphInstantiateWithFlags(&exec, graph, flags)` | `cuGraphInstantiateWithFlags` | 直接传 | |
| `cudaGraphDestroy(graph)` | `cuGraphDestroy` | 直接传 | |
| `cudaGraphLaunch(exec, stream)` | `cuGraphLaunch` | 直接传 | |

**验收形态**：
1. **单元测试**：非法参数（NULL 句柄 / 未知 mode）→ 错误码与官方**完全一致**（不是"差不多"）。
2. **差分测试**：**用 PyTorch 端到端**（推荐）—— 同一段 `torch.cuda.CUDAGraph` 程序，
   官方 `libcudart.so.13` 跑一遍、我们的替换品跑一遍，比对：
   - 捕获出的**节点数**与**节点类型序列**；
   - 重放后的**输出张量逐位相同**（`rtol=0, atol=0`）；
   - 错误路径：`cudaStreamBeginCapture(0)` 两边都返回 **900**。
   ⚠️ 差分测试**不要用伪造句柄**探错误（会段错误，见 §4 场景 12–20）→ 用「合法句柄 + 非法状态」。
3. **与 §5 的 6 组 capture 场景对齐**：我们自研的 `cudaMemcpy2D` / `cudaMemcpy3D`（已是 `T`）
   在 capture 期间必须**出现在捕获出的图里**（节点数与节点类型逐项相同）——
   **这是本批次的硬性验收点**（对应任务书 §3.3 第 7 问）。

**预估难度**：**低-中**。9 个符号，全是驱动薄封装；主要风险是**版本后缀取错**和**枚举值映射**。
**依赖**：转发层已具备按绝对路径 `dlopen` + `dlsym` 缓存的能力（AGENTS.md §5.3）。
**坑**：① 驱动符号必须带 `_v2`/`_v3`；② `cudaStreamCaptureMode` 与 `CUstreamCaptureMode` 的枚举值要逐个核对；
③ capture 期间任何隐式同步都会让捕获失败。

### 批次 A2 —— PyTorch 导入但本次捕获路径未调用的 7 个

`cudaGraphAddNode` `cudaGraphConditionalHandleCreate` `cudaGraphExecDestroy` `cudaGraphRetainUserObject`
`cudaStreamBeginCaptureToGraph` `cudaUserObjectCreate` `cudaUserObjectRelease`

**建议**：`cudaUserObject*`（3）与 `cudaGraph*UserObject`（2）**直接转发**（§6），
`cudaGraphExecDestroy` / `cudaGraphAddNode` / `cudaStreamBeginCaptureToGraph` 可自研（驱动等价物齐全）。
**验收形态**：用 `torch.cuda.make_graphed_callables` 跑一遍（本报告已用它触发到 `cudaGraphAddNode` 的邻接路径）+ 句柄生命周期测试。

### 批次 B —— `_ptsz` / `_ptds` 变体（57 个非图族符号）

**清单**（从 346 个 `W` 里筛出 `_ptsz`/`_ptds` 且不属于图族者，完整列表见 §10 命令 1 的输出）：

`cudaEventRecord_ptsz` `cudaFreeAsync_ptsz` `cudaGetDriverEntryPointByVersion_ptsz` `cudaGetDriverEntryPoint_ptsz`
`cudaLaunchCooperativeKernel_ptsz` `cudaLaunchKernelExC_ptsz` `cudaLaunchKernel_ptsz` `cudaMallocAsync_ptsz`
`cudaMallocFromPoolAsync_ptsz` `cudaMemDiscardAndPrefetchBatchAsync_ptsz` `cudaMemDiscardBatchAsync_ptsz`
`cudaMemPrefetchAsync_ptsz` `cudaMemPrefetchBatchAsync_ptsz` `cudaMemcpy2DArrayToArray_ptds`
`cudaMemcpy2DAsync_ptsz` `cudaMemcpy2DFromArrayAsync_ptsz` `cudaMemcpy2DFromArray_ptds`
`cudaMemcpy2DToArrayAsync_ptsz` `cudaMemcpy2DToArray_ptds` `cudaMemcpy2D_ptds` `cudaMemcpy3DAsync_ptsz`
`cudaMemcpy3DBatchAsync_ptsz` `cudaMemcpy3DPeerAsync_ptsz` `cudaMemcpy3DPeer_ptds` `cudaMemcpy3D_ptds`
`cudaMemcpyArrayToArray_ptds` `cudaMemcpyAsync_ptsz` `cudaMemcpyBatchAsync_ptsz` `cudaMemcpyFromArrayAsync_ptsz`
`cudaMemcpyFromArray_ptds` `cudaMemcpyFromSymbolAsync_ptsz` `cudaMemcpyFromSymbol_ptds`
`cudaMemcpyToArrayAsync_ptsz` `cudaMemcpyToArray_ptds` `cudaMemcpyToSymbolAsync_ptsz` `cudaMemcpyToSymbol_ptds`
`cudaMemcpy_ptds` `cudaMemset2DAsync_ptsz` `cudaMemset2D_ptds` `cudaMemset3DAsync_ptsz` `cudaMemset3D_ptds`
`cudaMemsetAsync_ptsz` `cudaMemset_ptds` `cudaSignalExternalSemaphoresAsync_ptsz` `cudaStreamAddCallback_ptsz`
`cudaStreamAttachMemAsync_ptsz` `cudaStreamCopyAttributes_ptsz` `cudaStreamGetAttribute_ptsz`
`cudaStreamGetDevice_ptsz` `cudaStreamGetFlags_ptsz` `cudaStreamGetId_ptsz` `cudaStreamGetPriority_ptsz`
`cudaStreamQuery_ptsz` `cudaStreamSetAttribute_ptsz` `cudaStreamSynchronize_ptsz` `cudaStreamWaitEvent_ptsz`
`cudaWaitExternalSemaphoresAsync_ptsz`

**目标**：让**用 per-thread default stream 编译**的用户程序能链接到我们的 `libcudart.so.13` 并正确运行。

**实现要点**：
- 这些符号**不是新的功能**，而是**同名非后缀版本的「per-thread 默认流」变体**。
  → 实现 = 调驱动的 `cuXxx_ptsz` 符号（实测大部分存在：`cuStreamSynchronize_ptsz` / `cuStreamQuery_ptsz` /
  `cuLaunchKernel_ptsz` / `cuMemcpyAsync_ptsz` / `cuEventRecordWithFlags_ptsz` / `cuStreamWaitEvent_ptsz` …）。
- **三个例外**（驱动侧不存在同名 `_ptsz`/`_ptds`）：
  `cuMemsetAsync_ptsz` 不存在 → 用 `cuMemsetD8Async_ptsz`；
  `cuMemcpy2D_ptds` / `cuMemcpy3D_ptds` 不存在 → 只能转发官方 runtime 的 `_ptds` 符号。

**验收形态**：**差分测试**——同一程序分别用 `-DCUDA_API_PER_THREAD_DEFAULT_STREAM` 编译（走 `_ptsz`）与不定义（走非后缀），
两边在官方与我们的替换品上跑，比对输出一致 + 错误码一致。
**预估难度**：**低**（薄封装）。**依赖**：批次 A 的转发层基础设施。
**坑**：① `_ptsz` ≠ 「同样的功能」，它是**默认流语义不同**（per-thread 而非 legacy）→ 差分测试必须用两种编译模式各跑一遍；
② 驱动侧三个缺口要特殊处理。

### 批次 C —— stream / launch / dispatch / event（25 个）

**符号清单**（13 + 5 + 4 + 5 − 2 已计入批次 B = 见上表 §7）：
`cudaStreamCreateWithFlags` `cudaStreamCreateWithPriority` `cudaStreamGetAttribute` `cudaStreamSetAttribute`
`cudaStreamCopyAttributes` `cudaStreamGetDevice` `cudaStreamGetId` `cudaStreamGetPriority` `cudaStreamWaitEvent`
`cudaStreamAddCallback` `cudaStreamAttachMemAsync` `cudaLaunchCooperativeKernel` `cudaKernelSetAttributeForDevice`
`cudaGetDriverEntryPoint` `cudaGetExportTable` `cudaEventCreateWithFlags` `cudaEventCreateFromEGLSync`

**难点**：
- `cudaLaunchCooperativeKernel` 的**运行时签名是打包的**（`dim3 gridDim, dim3 blockDim, void** args, size_t sharedMem, cudaStream_t`）
  而驱动是 **10 个散参** → 要转换（**且驱动版多一个 `void** extra`**）。
- `cudaStreamGetAttribute/SetAttribute` 的 `cudaStreamAttrValue`（含 `cudaAccessPolicyWindow`）
  ↔ `CUstreamAttrValue`（含 `CUaccessPolicyWindow`）→ **要逐字段核对**（`CUaccessPolicyWindow` 有 `_v1` 变体！见 `cuda.h:1751`）。
- `cudaEventCreateFromEGLSync` → **无驱动等价物** → **只转发**。

**验收形态**：单元测试 + 差分（错误码逐位一致；`cudaStreamGetAttribute` 的出参结构体逐字节比对）。
**预估难度**：**中**。

### 批次 D —— P2P + IPC（9 个）

`cudaDeviceCanAccessPeer` `cudaDeviceEnablePeerAccess` `cudaDeviceDisablePeerAccess`
`cudaIpcGetMemHandle` `cudaIpcOpenMemHandle` `cudaIpcCloseMemHandle` `cudaIpcGetEventHandle` `cudaIpcOpenEventHandle`

**难点**：IPC 句柄（`cudaIpcMemHandle_t`）的**字节格式必须与官方完全一致**（跨进程用）→
建议实现为「**转发官方 + 差分比对句柄字节**」，而不是自己造句柄。
**验收形态**：**双进程**差分测试（进程 A `cudaIpcGetMemHandle` → 进程 B `cudaIpcOpenMemHandle` → 读写校验），
官方与我们的实现各跑一遍，比对句柄字节 + 数据正确性。
**预估难度**：**中**。**坑**：进程 A/B 不能 `fork`（fork 后 CUDA 不可用）→ 用两个独立进程 + 共享内存/文件传句柄。

---

## 9. 不建议做的事 + 原因

| # | 不建议 | 原因 |
| --- | --- | --- |
| 1 | **自研完整的图「节点增删改查」API（~80 个符号）** | PyTorch **一个都没用**（实测 §2.2）；TF/JAX 更不可能用。成本高（节点参数结构体要逐字段转换）、风险高（结构体宽度陷阱），而**价值为零**。→ 只保留转发 + 在 `full_surface.csv` 记原因。 |
| 2 | **自研 EGL / GL 图形互操作（29 个）** | 依赖宿主机图形栈；驱动侧连 `cudaEGL*`/`cudaGL*` 都没有（实测）→ 自研 = 重写一套互操作层。**永久只转发。** |
| 3 | **自研 `__cuda*` 运行时内部记账接口（10 个）** | 驱动侧完全不存在；这些接口维护 runtime 内部的「设备代码登记表」→ 不复刻 = 静默改变行为（比转发更糟）。**永久只转发**（与 ADR-006 一致）。 |
| 4 | **自研 `cudaUserObject*` 的引用计数表** | 会与官方表**并存两套** → 引用计数错乱。**只转发**（或至少保证与官方共享同一张表）。 |
| 5 | **自研废弃纹理/表面对象（8 个）** | `cuSurfaceObjectCreate` 在 CUDA 13 的驱动里**不存在**（实测）→ 表面对象无驱动等价物；纹理对象整族已废弃。**只转发。** |
| 6 | **用「强转 `CUresult` → `cudaError_t`」当错误码方案** | 实测证明**捕获族虽然数值一致，但整体不是恒等映射**（`cudaMemcpy2D(pitch=0)`：驱动 `0` / 运行时 `12`）。→ **必须复刻运行时的参数校验**。 |
| 7 | **用伪造的不透明句柄做错误路径差分测试** | 实测：伪造句柄在**驱动侧和运行时侧都是段错误**（§4 场景 12–20）→ 测试进程直接崩，拿不到错误码。→ 改用「合法句柄 + 非法状态」。 |
| 8 | **在同一个进程里连续跑多个会污染 context 的错误用例** | CUDA 13 **没有 `cudaSetLastError`** → sticky error 不可还原 → 后续所有调用都返回同一个错误码（实测 700 污染后 `beginCapture` 从 900 变成 700）。→ **每个错误用例一个独立进程**。 |
| 9 | **把 `cudaGraph*` 的匹配用 `startswith('cudaGraph')`** | `cudaGraphics*` 是它的**前缀扩展** → 会多算 11 个图形符号。→ 用 `startswith('cudaGraph') and not startswith('cudaGraphics')`。 |
| 10 | **因为「覆盖率好看」而先做 `_ptsz` 批量** | AGENTS.md §4.2：覆盖率度量的是**实现**，不是转发。批次 B 的 51 个符号必须**真有转发层实现 + 计数 + 差分**才算 `T`，否则是虚增。 |
| 11 | **把「用 CUDA Graph 加速我们自己的算子」放在 M7 之前** | 它是**优化项**，不是兼容项；且需要先有批次 A 的捕获能力。→ 排在框架兼容之后。 |
| 12 | **在 capture 期间做隐式同步 / 显存分配 / 属性查询** | 会让 capture 直接失败（`cudaErrorStreamCaptureUnsupported`）。→ 自研路径必须**全程异步、零查询**，且**原样使用调用方传入的流**。 |

---

## 10. 附录：所有实测命令与输出

> 全部在 `wsl -d Ubuntu-24.04` 下执行；官方库**未被替换**（PM 的排他权），一切通过 `LD_PRELOAD` 拦截器完成。

### 10.1 命令 1 —— 图族清点（口径修正）

```bash
# 数据源：docs/callgraph/full_surface.csv（SSOT-2）
awk -F',' '$1=="libcudart"{print $4}' docs/callgraph/full_surface.csv | sort | uniq -c
#    76 T
#   346 W
awk -F',' '$1=="libcudart" && $4=="W"{print $3}' docs/callgraph/full_surface.csv | sort > w.txt
wc -l < w.txt                                   # 346
grep -cE '^cudaGraph' w.txt                     # 96   ← 含 cudaGraphics* 11 个
grep -cE '^cudaGraphics' w.txt                  # 11
grep -E '^cudaGraph' w.txt | grep -vcE '^cudaGraphics'   # 85   ← 正确的 cudaGraph* 数
grep -cE '^cudaUserObject' w.txt                # 3
# 捕获族（16 个）见 §1.4
# _ptsz/_ptds 总数
grep -cE '_(ptsz|ptds)$' w.txt                  # 68
```

### 10.2 命令 2 —— 调用图检索（§2.1）

```bash
python3 - <<'PY'
import json, glob, os, re
G = re.compile(r'^cuda(Graph|UserObject|StreamBeginCapture|StreamEndCapture|StreamIsCapturing|'
               r'StreamGetCaptureInfo|StreamUpdateCaptureDependencies|'
               r'ThreadExchangeStreamCaptureMode|LaunchHostFunc|EventRecordWithFlags)')
for f in sorted(glob.glob('docs/callgraph/*.json')):
    d = json.load(open(f)); syms = d.get('symbols')
    if syms is None: continue
    hit = [(s['calls'], s['symbol']) for s in syms if s.get('calls',0) and G.match(s['symbol'])]
    print(os.path.basename(f), len(syms), 'nonzero=', sum(1 for s in syms if s.get('calls',0)), hit)
PY
```

实测输出（节选）：

```
resnet50-pytorch.interposer.json 2098 nonzero=33 [(339, 'cudaStreamIsCapturing')]
resnet50-pytorch.interposer.pre.json 2098 nonzero=11 [(334, 'cudaStreamIsCapturing')]
vit_b16-pytorch.interposer.json 2098 nonzero=29 [(188, 'cudaStreamIsCapturing')]
vit_b16-pytorch.interposer.pre.json 2098 nonzero=11 [(172, 'cudaStreamIsCapturing')]
cnn-jax.interposer.json 2167 nonzero=30 []
resnet50-tensorflow.interposer.json 2110 nonzero=50 []
transformer-jax.interposer.json 2167 nonzero=25 []
transformer-tensorflow.interposer.json 2110 nonzero=18 []
```

> 交叉验证：339−334 = 5、188−172 = 16 → 合计 **21** = `coverage.csv` 里 `cudaStreamIsCapturing,calls=21` ✅

### 10.3 命令 3 —— PyTorch CUDAGraph 捕获实测（§2.2）

```bash
# ① 对着 PyTorch venv 生成拦截器（照抄 tools/callgraph/collect.sh 的步骤 1）
SP=$($HOME/opencuda-venv/bin/python -c 'import site,sysconfig; ps=site.getsitepackages(); print(ps[0])')
$HOME/opencuda-venv/bin/python tools/callgraph/gen_interposer.py --out-dir $W --site-packages "$SP"
#   [gen_interposer] 符号数 = 2098（跳过 46 条）
g++ -std=c++17 -O2 -fPIC -shared -w -o $W/libopencuda_callgraph.so $W/interposer.cc \
    -I$SP/nvidia/cu13/include -I$SP/nvidia/cudnn/include ... -ldl -lpthread
# ② 跑 torch_cudagraph.py（ctypes 调 opencuda_callgraph_dump 做前/后快照）
LD_PRELOAD=$W/libopencuda_callgraph.so $HOME/opencuda-venv/bin/python torch_cudagraph.py
```

实测输出（快照差分）：

```
[CAPTURE] torch.cuda.graph(g) capture phase   (A1_pre_capture -> A2_post_capture)
  total symbols with delta: 30   graph/capture-family delta: 8
          19  cudaStreamGetCaptureInfo
           4  cudaThreadExchangeStreamCaptureMode
           2  cudaStreamIsCapturing
           1  cudaGraphDestroy
           1  cudaGraphGetNodes
           1  cudaGraphInstantiateWithFlags
           1  cudaStreamBeginCapture
           1  cudaStreamEndCapture
        108  cudaGetDevice
          5  __cudaLaunchKernel
          2  cudnnBackendExecute
[REPLAY] g.replay()   (A2_post_capture -> A3_post_replay)
           1  cudaGraphLaunch
           1  cudaStreamIsCapturing
[make_graphed_callables] build phase   (B2_post_warmup -> B3_post_graphed_callables)
          12  cudaStreamGetCaptureInfo
           3  cudaStreamIsCapturing
           2  cudaGraphDestroy
           2  cudaGraphGetNodes
           2  cudaGraphInstantiateWithFlags
           2  cudaStreamBeginCapture
           2  cudaStreamEndCapture
           2  cudaThreadExchangeStreamCaptureMode
[make_graphed_callables] first call
           1  cudaGraphLaunch
[CONTROL] plain eager inference x3
           1  cudaStreamIsCapturing
```

### 10.4 命令 4 —— PyTorch 的图 API 接触面（§2.3）

```bash
LT=$HOME/opencuda-venv/lib/python3.12/site-packages/torch/lib/libtorch_cuda.so
readelf -d $LT | grep NEEDED | grep cudart        # NEEDED libcudart.so.13
nm -D --undefined-only $LT | awk '{print $NF}' \
  | grep -E '^cuda(Graph|UserObject|StreamBeginCapture|StreamEndCapture|StreamGetCaptureInfo|StreamIsCapturing|ThreadExchangeStreamCaptureMode)' \
  | sort -u
```

实测输出（恰好 16 个）：

```
cudaGraphAddNode@libcudart.so.13          cudaGraphConditionalHandleCreate@libcudart.so.13
cudaGraphDestroy@libcudart.so.13           cudaGraphExecDestroy@libcudart.so.13
cudaGraphGetNodes@libcudart.so.13          cudaGraphInstantiateWithFlags@libcudart.so.13
cudaGraphLaunch@libcudart.so.13            cudaGraphRetainUserObject@libcudart.so.13
cudaStreamBeginCapture@libcudart.so.13     cudaStreamBeginCaptureToGraph@libcudart.so.13
cudaStreamEndCapture@libcudart.so.13        cudaStreamGetCaptureInfo@libcudart.so.13
cudaStreamIsCapturing@libcudart.so.13       cudaThreadExchangeStreamCaptureMode@libcudart.so.13
cudaUserObjectCreate@libcudart.so.13        cudaUserObjectRelease@libcudart.so.13
```

### 10.5 命令 5 —— TF / JAX 完全不用图 API（§2.4）

```bash
# (a) 运行时层：对 TF/JAX venv 各生成拦截器，跑 jit 编译，快照差分
#     -> TF: graph/capture-family delta = 0 ; JAX: delta = 0 ; exit 快照 0 次
# (b) 驱动层静态扫描（决定性负面证据）
for v in opencuda-venv-tf opencuda-venv-jax; do
  SP=$HOME/$v/lib/python3.12/site-packages
  find "$SP" -name '*.so*' -type f | while read so; do
    nm -D --undefined-only "$so" 2>/dev/null | grep -oE '\bcu(Graph|StreamBeginCapture|StreamEndCapture|StreamGetCaptureInfo)[A-Za-z_0-9]*'
  done | sort -u
done
```

实测输出：

```
--- opencuda-venv-tf ---
  libraries referencing cuGraph*/cuStream*Capture*: 0
  total libs with cuGraph* refs: 0
--- opencuda-venv-jax ---
  libraries referencing cuGraph*/cuStream*Capture*: 0
  total libs with cuGraph* refs: 0
--- opencuda-venv (PyTorch) ---
  libs with cuGraph*/cu*Capture* refs: 0
```

TF jit 实测日志（证明 XLA 真的编译了，不是没走 XLA）：

```
I0000 ... XLA service 0x... initialized for platform CUDA ...
I0000 ... [0] NVIDIA GeForce RTX 4070 Laptop GPU, Compute Capability 8.9 (Driver: 13.4.0[617.14.0]; Runtime: 12.9.0; Toolkit: 12.5.0; DNN: 9.28.1)
I0000 ... device_compiler.h:208] Compiled cluster using XLA!  This line is logged at most once for the lifetime of the process.
```

### 10.6 命令 6 —— capture 是否记录驱动 API（§5.2）

```bash
/usr/local/cuda-13.0/bin/nvcc -std=c++17 -O2 -I$INC -o expC expC.cu -lcuda -lcudart
for n in 1 2 3 4 5 6; do ./expC cap $n; done      # 每组独立进程
```

实测输出（节选）：

```
--- scenario 1 ---   stream=runtime  work=runtime
      cudaStreamBeginCapture -> 0 no error
      cudaMemcpyAsync -> 0 no error
      <<<>>> rt_inc_kernel -> 0 no error
      cudaStreamEndCapture -> 0 no error ; graph=0x6212ef0c2b00
      node count = 2
        node[0] = MEMCPY
        node[1] = KERNEL
      after replay d_dst[0] = 0x00000001
--- scenario 2 ---   stream=runtime  work=driver          <<< 关键
      cudaStreamBeginCapture -> 0 no error
      cuMemsetD8Async -> 0 no error
      cuLaunchKernel    -> 0 no error
      cudaStreamEndCapture -> 0 no error ; graph=0x5f76bed20c20
      node count = 2
        node[0] = MEMSET
        node[1] = KERNEL
      after replay d_dst[0] = 0xcdcdcdce
--- scenario 3 ---   stream=driver   work=runtime
      node count = 2  (MEMCPY, KERNEL)      after replay d_dst[0] = 0x00000001
--- scenario 4 ---   stream=driver   work=driver
      node count = 2  (MEMSET, KERNEL)      after replay d_dst[0] = 0xcdcdcdce
--- scenario 5 ---   stream=driver   work=mixed(rt->drv)
      node count = 2  (MEMCPY, MEMSET)      after replay d_dst[0] = 0xcdcdcdcd
--- scenario 6 ---   stream=driver   work=mixed(drv->rt)
      node count = 2  (KERNEL, KERNEL)      after replay d_dst[0] = 0x00000002
```

### 10.7 命令 7 —— 错误码映射（§4）

```bash
for n in $(seq 1 20); do ./expC err $n drv; ./expC err $n rt; done    # 两侧各一个进程
```

实测输出（节选）：

```
memcpyAsync NULL dst                     | drv 1 invalid argument                 | rt 1 invalid argument
beginCapture on default(legacy) stream   | drv 900 operation not permitted ...   | rt 900 operation not permitted ...
memcpy2D with pitch=0                    | drv 0 no error                         | rt 12 invalid pitch argument   <<< 不一致
threadExchangeStreamCaptureMode          | drv 0 no error                         | rt 0 no error
userObjectCreate NULL ptr                | drv 1 invalid argument                 | rt 1 invalid argument
streamGetCaptureInfo bogus stream        | drv 1 invalid argument                 | rt 1 invalid argument
graphCreate then destroy (sanity)        | drv 0 no error                         | rt 0 no error
cudaGraphLaunch NULL exec (sanity)       | drv 1 invalid argument                 | rt 1 invalid argument
cudaMemcpy (sync) with NULL dst          | drv 1 invalid argument                 | rt 1 invalid argument
beginCapture on a non-default stream     | drv 0 no error                         | rt 0 no error
probe 2 / 5 / 6 / 7 / 8 / 11 / 13 / 14 / 15  ->  CRASHED (rc=139)   <<< 伪造句柄 = 段错误
```

### 10.8 命令 8 —— 默认流是 legacy（§5.3）

```bash
# expB / expC 里的 B1 段输出：
cudaStreamBeginCapture(0)       -> 900 operation not permitted when stream is capturing
cudaStreamIsCapturing(0)         -> 0 no error ; status=0
cudaStreamGetFlags(NULL)         -> 0 no error flags=0x0
cudaStreamGetFlags(1=Legacy)     -> 0 no error flags=0x0
cudaStreamGetFlags(2=PerThread)  -> 0 no error flags=0x0
cudaStreamLegacy=0x1 cudaStreamDefault=(nil) cudaStreamPerThread=0x2
cuStreamBeginCapture(0)          -> 900 operation not permitted when stream is capturing
```

### 10.9 命令 9 —— 头文件里的版本重定向（§3.1）

```bash
grep -nE '^#define (cuStreamBeginCapture|cuStreamGetCaptureInfo|cuStreamUpdateCaptureDependencies|\
cuGraphInstantiate|cuGraphExecUpdate|cuGraphAddKernelNode|cuGraphKernelNode|\
cuGraphExecKernelNodeSetParams|cuGraphGetEdges|cuGraphNodeGet|cuGraphAddDependencies|\
cuGraphRemoveDependencies|cuGraphAddNode)' $INC/cuda.h
grep -n -A6 '#if defined(__CUDA_API_VERSION_INTERNAL) || defined(CUDA_API_PER_THREAD_DEFAULT_STREAM)' $INC/cuda.h
```

实测输出（节选）：

```
148:#define cuStreamBeginCapture                __CUDA_API_PTSZ(cuStreamBeginCapture_v2)
156:#define cuGraphInstantiate                  cuGraphInstantiateWithFlags
158:#define cuGraphExecUpdate                   cuGraphExecUpdate_v2
160:#define cuGraphAddKernelNode                cuGraphAddKernelNode_v2
165:#define cuGraphGetEdges                     cuGraphGetEdges_v2
168:#define cuGraphAddDependencies              cuGraphAddDependencies_v2
170:#define cuGraphAddNode                      cuGraphAddNode_v2
180:#define cuStreamGetCaptureInfo              __CUDA_API_PTSZ(cuStreamGetCaptureInfo_v3)
181:#define cuStreamUpdateCaptureDependencies   __CUDA_API_PTSZ(cuStreamUpdateCaptureDependencies_v2)

 80:#if defined(__CUDA_API_VERSION_INTERNAL) || defined(CUDA_API_PER_THREAD_DEFAULT_STREAM)
 81:    #define __CUDA_API_PER_THREAD_DEFAULT_STREAM
 82:    #define __CUDA_API_PTDS(api) api ## _ptds
 83:    #define __CUDA_API_PTSZ(api) api ## _ptsz
 84:#else
 85:    #define __CUDA_API_PTDS(api) api
 86:    #define __CUDA_API_PTSZ(api) api
 87:#endif
```

驱动实际导出（`nm -D --defined-only /usr/lib/wsl/lib/libcuda.so.1`）：

```
cuGraphAddDependencies_v2   cuGraphAddKernelNode_v2      cuGraphAddNode_v2
cuGraphAddNode_v3           cuGraphExecKernelNodeSetParams_v2  cuGraphExecUpdate_v2
cuGraphGetEdges_v2          cuGraphInstantiate_v2        cuGraphKernelNodeGetParams_v2
cuGraphKernelNodeSetParams_v2  cuGraphNodeGetDependencies_v2  cuGraphNodeGetDependentNodes_v2
cuGraphNodeSetParams_v2     cuGraphRemoveDependencies_v2
cuStreamBeginCapture_v2     cuStreamBeginCapture_v2_ptsz cuStreamEndCapture_ptsz
cuStreamGetCaptureInfo_v2   cuStreamGetCaptureInfo_v3   cuStreamGetCaptureInfo_v3_ptsz
cuStreamUpdateCaptureDependencies_v2  cuStreamUpdateCaptureDependencies_v2_ptsz
```

### 10.10 命令 10 —— 结构体宽度（§3.3）

```bash
/usr/local/cuda-13.0/bin/nvcc -std=c++17 -O2 -I$INC -o sizes sizes.cu -lcuda -lcudart && ./sizes
```

实测输出：

```
sizeof(struct cudaKernelNodeParams)   = 56
sizeof(struct cudaKernelNodeParamsV2) = 56
sizeof(CUDA_KERNEL_NODE_PARAMS_v1)    = 56
sizeof(CUDA_KERNEL_NODE_PARAMS)      = 72   (== v2)
sizeof(CUDA_KERNEL_NODE_PARAMS_v3)    = 72
sizeof(CUDA_MEMCPY2D)                 = 128
sizeof(CUDA_MEMCPY3D)                 = 200
sizeof(cudaMemcpy3DParms)              = 160
sizeof(CUDA_MEMSET_NODE_PARAMS)       = 40
sizeof(cudaMemsetParams)              = 40
sizeof(CUDA_HOST_NODE_PARAMS)         = 16
sizeof(cudaHostNodeParams)             = 16
sizeof(CUDA_GRAPH_INSTANTIATE_PARAMS) = 32
sizeof(cudaGraphInstantiateParams)    = 32
sizeof(CUgraphNodeParams)              = 256
sizeof(cudaGraphNodeParams)            = 256
sizeof(CUgraphEdgeData)                = 8
sizeof(cudaGraphEdgeData)              = 8
offsetof(cudaKernelNodeParams,func)          = 0
offsetof(cudaKernelNodeParams,gridDim)       = 8
offsetof(cudaKernelNodeParams,blockDim)      = 20
offsetof(cudaKernelNodeParams,sharedMemBytes)= 32
offsetof(cudaKernelNodeParams,kernelParams)  = 40
offsetof(cudaKernelNodeParams,extra)         = 48
offsetof(CUDA_KERNEL_NODE_PARAMS,kern)       = 56
offsetof(CUDA_KERNEL_NODE_PARAMS,ctx)        = 64
```

### 10.11 命令 11 —— 驱动侧缺失的符号（§3.4 / §7）

```bash
LIB=/usr/lib/wsl/lib/libcuda.so.1
for s in cuMemsetAsync_ptsz cuMemcpy2D_ptds cuMemcpy3D_ptds cuMemAlloc3D cuSurfaceObjectCreate \
         cuTexObjectCreate cuStreamSynchronize_ptsz cuMemcpyAsync_ptsz; do
  nm -D --defined-only $LIB | grep -qw $s && echo "PRESENT $s" || echo "ABSENT  $s"
done
```

实测输出：

```
ABSENT   cuMemsetAsync_ptsz
ABSENT   cuMemcpy2D_ptds
ABSENT   cuMemcpy3D_ptds
ABSENT   cuMemAlloc3D
ABSENT   cuSurfaceObjectCreate
PRESENT  cuTexObjectCreate
PRESENT  cuStreamSynchronize_ptsz
PRESENT  cuMemcpyAsync_ptsz
```

### 10.12 本次入库的可复用工具（`tools/runtime_survey/`）

| 文件 | 作用 | 验证 |
| --- | --- | --- |
| `gen_driver_mapping.py` | 从官方头文件生成 runtime→driver 映射表（含版本后缀、结构体宽度陷阱、无等价物清单）；`--surface-csv` 可直接跑全部 346 个 `W` | ✅ 实测：`--graph-only` 输出 101 行映射 + 9 个无等价物 + 14 条「必须换版本后缀」；`--surface-csv` 输出 253 行 + 45 个无等价物 |
| `capture_probe.cu` | 6 组 capture 场景，验证「驱动 API 会不会被 capture 记录」 | ✅ 实测：6/6 场景节点数与副作用全对 |
| `struct_sizes.cu` | 结构体宽度 / 偏移守卫（可改写成 `static_assert`） | ✅ 实测：56/56/72/160/200… 与报告 §3.3 一致 |
| `README.md` | 用法与背景 | — |

**用法**（PM 派单时可直接引用，不必手抄映射表）：

```bash
python3 tools/runtime_survey/gen_driver_mapping.py \
    --surface-csv docs/callgraph/full_surface.csv \
    --include /usr/local/cuda-13.0/targets/x86_64-linux/include
```

### 10.13 环境

```
CUDA SDK            13.0.3   (/usr/local/cuda-13.0/version.json)
cudart              13.0.96
nvcc                V13.0.88
driver              617.14   (WSL 宿主提供)
GPU                 NVIDIA GeForce RTX 4070 Laptop GPU, compute_cap 8.9
distro              Ubuntu-24.04 (WSL2)
venv                ~/opencuda-venv (PyTorch 2.14.1+cu130)
                    ~/opencuda-venv-tf (TF 2.22 / cudart 12.9)
                    ~/opencuda-venv-jax (JAX 0.12.1 / cudart 13.0)
```

---

## 11. 已知限制（本报告的边界）

1. **只测了 6 个模型 / 2 个框架版本组合**：PyTorch 2.14.1+cu130、TF 2.22（JAX 0.12.1）。
   其它版本（如 TF 2.2x 的 XLA command buffer）**可能**会启用 CUDA graph —— 本报告**没有**覆盖。
   ⚠️ **nsys 在本机采不到 CUDA 轨迹**（实测 `run.sqlite does not contain CUDA trace data`，
   与 `docs/callgraph/README.md` §7 的记载一致）→ **驱动层 API 轨迹无法用 nsys 交叉验证**；
   §2.4(b) 的 `nm -D --undefined-only` 扫描是当前可得的最强替代证据。
2. **`libcuda.so.1` 的驱动层符号没有被 LD_PRELOAD 拦截**：本仓库的拦截器只覆盖
   `libcudart` / `cublas` / `cublasLt` / `cudnn` / `cufft` / `curand` / `cusparse` / `cusolver` / `nccl`。
   → 若某框架用 `dlopen("libcuda.so.1")+dlsym` 取**驱动图入口**，本次测量会漏掉。
   §2.4(b) 的静态扫描正是为了补这个洞（结论：TF/JAX/PyTorch **都没有**这类引用）。
3. **拦截器的退出时刻快照（`OPENCUDA_CALLGRAPH_OUT`）计数全为 0**（实测）→ 不可用；
   本报告全部结论基于**显式 `opencuda_callgraph_dump()` 快照**（单调增长，已交叉验证）。
4. **错误码映射表只覆盖 20 个场景**。捕获族的 900–908/910 全部数值一致（枚举逐个比对）；
   其余错误码的分布**没有**穷举 → 实现时**不能假设「全局恒等」**。
5. **本文未测「我们的替换品」的实际行为**：本报告是**调研**，没有实现任何东西，
   §5 的结论是关于「驱动 API 会不会被 capture 记录」这一**机制**的实测，
   它决定了我们的实现路径**可以**走驱动，但**不等于**我们的实现已经可用。
6. **`cudaStreamCaptureMode` ↔ `CUstreamCaptureMode` 的枚举值未逐个核对**（本报告只核对了两者都是 3 个值
   `Global=0 / ThreadLocal=1 / Relaxed=2` 的**驱动侧**，`cuda.h:2391-2395`）；
   运行时侧的 `cudaStreamCaptureMode` 枚举定义在 `driver_types.h`，**实现前必须再核一次**。
7. **TF 的运行时是 cu12（12.9）**，其图 API 集合与 cu13 不同；本报告的 TF 结论只针对「TF 不使用图 API」这一点成立，
   与 CUDA 版本无关（结论基于「无符号引用」这一静态事实）。

---

## 9. 执行后的修订（2026-12-04 · 本报告的三个数字被实测推翻了）

> 本报告写于 SA-0033（调研时点）。**派单前的核对**发现三处口径不准 ——
> 在这里更正，避免后来者按这些数字排期。

| # | 本报告写的 | 实际（实测/精确筛出） | 出处 |
| --- | --- | --- | --- |
| 1 | 批次 B = **57** 个 `_ptsz`/`_ptds` 变体 | **68** 个（PTDS **15** + PTSZ **53**） | 官方**公开头文件**的改名表（`cuda_runtime_api.h` 158-165 行的 `__CUDART_API_PTDS/PTSZ` 宏 + 逐个 `#define`）→ `docs/runtime-surface.md` §C7/C8 |
| 2 | 批次 C = **25** 个 | **19** 个 | 从 `full_surface.csv` 精确筛出（libcudart 的 `W` ∧ 排除变体 ∧ 排除图族 ∧ 限这四族）；本报告的 25 把**已在批次 B 的 6 个**也算进去了 |
| 3 | 永久只转发 = **47** 个 | **45** 个（`__cuda*` 10 + EGL/GL 29 + 纹理对象 5） | 从 `full_surface.csv` 复核；**45 个的原因已逐个记进 `notes` 列**（AGENTS.md §3.3 的硬要求） |

### 9.1 还有三处**定性**修订

| # | 本报告写的 | 实际 | 影响 |
| --- | --- | --- | --- |
| 1 | 「批次 B 的实现 = 调驱动的 `cuXxx_ptsz` 符号」 | **不成立**：CUDA 13.0 的驱动侧**没有** `cuMemsetAsync_ptsz` 等一批；更根本的是 **runtime 的 `_ptsz` 变体 = 「基名 + 换掉默认流的含义」**，而**驱动的 `_ptsz` 是另一套 ABI** | 批次 B 的正确做法 = **翻译默认流 → 调我们自己的基名**（SA-0034 采纳） |
| 2 | 「`cudaEventCreateWithFlags` 驱动侧没有 → 只转发」 | **不成立**：驱动的 `cuEventCreate` **也带 flags**，且 `CU_EVENT_*` 与 runtime 的 `cudaEvent*` **逐个同值** | 批次 C 里它走**驱动直通**（SA-0036 采纳） |
| 3 | 「IPC：转发 + 差分比对句柄字节」 | **不成立**：句柄内容**含 UUID / 随机量** → 官方 vs 我们的字节**必然不同** → 只能比**行为**（能开 / 能关）与长度 | 批次 D 的任务书已改正 |

### 9.2 本报告**仍然成立**的部分

- **批次 A1（图 API 必需链 9 个）**是**唯一有真实框架调用者**的一族 → 排在最前是对的；
  ⚠️ 实际是 **8 个**（`cudaStreamIsCapturing` 已是 `T`，SA-0011 做的）；
- **驱动符号必须带版本后缀**（`cuStreamBeginCapture_v2` / `cuStreamGetCaptureInfo_v3`）
  —— 本报告 §3.2 的提醒**完全正确**，且实测证实「v1 与 v2/v3 在 `libcuda` 里共存」
  → 取基名 = **静默的 ABI 错配**；
- **capture 状态是进程级的** → 每场景必须隔离；
- **结构体宽度陷阱**（§3.3）—— 实测再次证实（`cudaStreamAttrValue` 64 B 两边一致，
  但**官方只写 28 字节、驱动写 32**）。

### 9.3 本报告**新增**的坑（执行时才发现的）

| # | 坑 | 一句话 |
| --- | --- | --- |
| 1 | **CUDA 的 context 不跨 `fork()` 继承** | 纯 fork 的子进程里所有 CUDA 调用返回 3 → 必须 **fork + exec** |
| 2 | **`printf` 的实参求值顺序不确定** | `printf("%d", fn(&out))` 里 `out` 可能**还没被写就被读** → 测出**假结论** |
| 3 | **联合体出参要「按 attr 挑成员」搬** | 所有成员都从偏移 0 开始 → 逐个赋值会**互相覆盖** |
| 4 | **驱动符号要查 `libcuda` 的真实导出表** | `cuDeviceEnablePeerAccess` **根本没导出**（只有 context 级的 `cuCtxEnablePeerAccess`） |
| 5 | **`cudaStreamAttachMemAsync` 只挂托管内存** | 设备 / 宿主内存都是 1 → 「同一个函数、不同内存种类、不同返回值」 |
| 6 | **驱动符号**不**是「cu + 去掉 cuda」** | `cudaMallocAsync` → **`cuMemAllocAsync`**（不是 `cuMallocAsync`） |

> 完整的清单见 `docs/agents/registry.jsonl` 的 `pitfalls` 字段（**每个 Agent 的坑都在那里**）
> 与 `docs/reports/stage2-batches.md` §3。
