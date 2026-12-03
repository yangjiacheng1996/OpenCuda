# OpenCuda · runtime 调研工具（SA-0033 产出）

本目录是 **M7 阶段 2 调研**（`T-m7-runtime-survey`，登记 ID `SA-0033`）留下的**可复用测量工具**。
调研报告：[`docs/reports/cuda-graph-analysis.md`](../../docs/reports/cuda-graph-analysis.md)。

> 净室说明：所有工具**只读官方公开头文件**（`cuda.h` / `cuda_runtime_api.h` / `driver_types.h`）
> 或**只做只读测量**，**不复制、不反编译任何官方实现**；**不替换任何官方库**。

---

## 1. `gen_driver_mapping.py` —— runtime → driver 映射表生成器

**为什么需要它**：CUDA 头文件里有一整层「版本重定向」——
`cuda.h:160` 的 `#define cuGraphAddKernelNode cuGraphAddKernelNode_v2`、
`cuda.h:180` 的 `#define cuStreamGetCaptureInfo __CUDA_API_PTSZ(cuStreamGetCaptureInfo_v3)`……
**同一个名字在头文件里指向的是带版本号的另一个符号**，
而 `libcuda.so.1` 同时导出「基名（v1 ABI）」与「`_v2`/`_v3` ABI」两套。

→ 直接 `dlsym("cuGraphAddKernelNode")` 拿到的是 **v1 结构体布局**（56 B），
  传 v2 结构体（72 B）给它 = **静默读错字段**。

**用法**：

```bash
# 全部 libcudart 导出符号
python3 tools/runtime_survey/gen_driver_mapping.py \
    --include /usr/local/cuda-13.0/targets/x86_64-linux/include

# 只看图 API 族
python3 tools/runtime_survey/gen_driver_mapping.py --graph-only

# 只处理 full_surface.csv 里 libcudart 的 W 符号（346 个）
python3 tools/runtime_survey/gen_driver_mapping.py \
    --surface-csv docs/callgraph/full_surface.csv
```

**输出**：Markdown 表格（runtime 符号 → 应 dlsym 的驱动符号 + `cuda.h` 行号 + 形参数是否一致），
外加三份清单：
1. **无驱动等价物**的符号；
2. **同名但必须换版本后缀**的符号；
3. `cuda.h` 里全部相关的**版本重定向宏**。

---

## 2. `capture_probe.cu` —— capture 是否记录驱动 API 的探针

**回答的问题**（报告 §5）：我们的自研路径走**驱动 API**（`cuLaunchKernel` / `cuMemcpy2D`…）。
CUDA 的 stream capture 能不能捕获**驱动 API** 的调用？会不会**静默不记录**？

**结论（实测）**：**能捕获**。6 个场景全部正确，**不存在静默丢弃**。

**用法**：

```bash
nvcc -std=c++17 -O2 -I/usr/local/cuda-13.0/targets/x86_64-linux/include \
     -o /tmp/capture_probe tools/runtime_survey/capture_probe.cu -lcuda -lcudart
for n in 1 2 3 4 5 6; do /tmp/capture_probe $n; done
```

| 场景 | 流由谁创建 | capture 内的活由谁发 |
| --- | --- | --- |
| 1 | runtime | runtime |
| **2** | **runtime** | **driver** ← 关键 |
| 3 | driver | runtime |
| 4 | driver | driver |
| 5 | driver | 混用（runtime → driver） |
| 6 | driver | 混用（driver → runtime） |

**读法**：`d_dst[0] == 0xcdcdcdce` → 被捕获且重放正确；`0x00000000` → 静默丢弃。

> ⚠️ **必须每个场景一个独立进程**：CUDA 13 **没有 `cudaSetLastError`** → sticky error 不可还原，
> 一个污染 context 的调用会让同进程后续所有调用返回同一个错误码。

---

## 3. `struct_sizes.cu` —— 结构体宽度 / 偏移守卫

**为什么需要它**：runtime 与 driver 的图节点参数结构体**宽度不同**，
直接 memcpy 会静默读错字段：

| 结构体 | 字节 |
| --- | --- |
| `struct cudaKernelNodeParams`（runtime） | 56 |
| `CUDA_KERNEL_NODE_PARAMS_v1`（driver 基名 ABI） | 56 ← 与 runtime **逐字节相同** |
| `CUDA_KERNEL_NODE_PARAMS`（driver `_v2` ABI） | 72（`kern`@56、`ctx`@64） |
| `struct cudaMemcpy3DParms`（runtime） | 160 |
| `CUDA_MEMCPY3D`（driver） | 200 ← 差 40 B，**必须逐字段转换** |

**用法**：

```bash
nvcc -std=c++17 -O2 -I/usr/local/cuda-13.0/targets/x86_64-linux/include \
     -o /tmp/struct_sizes tools/runtime_survey/struct_sizes.cu -lcuda -lcudart
/tmp/struct_sizes
```

**建议**：把关键尺寸写进单元测试的 `static_assert`（编译期挡住这类错误）。

---

## 4. 本目录**没有**的东西（以及为什么）

| 没放 | 原因 |
| --- | --- |
| PyTorch `torch.cuda.CUDAGraph` 捕获程序 | **一次性探针**（依赖 PyTorch venv 路径与模型），不适合入库；报告 §10.3 已贴出命令与输出 |
| TF / JAX 的 `jit_compile` 程序 | 同上（一次性探针） |
| 错误码映射探针（20 个场景） | 同上；结论已进报告 §4 的表格 |

> 按任务书要求：**只放要长期复用的**；一次性探针写在临时目录，不进仓库。
