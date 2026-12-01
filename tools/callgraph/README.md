# OpenCuda · E3 调用图采集器

本目录是 `docs/callgraph/coverage.csv`（SSOT）的**生产工具**。
入口：`tools/callgraph/collect.sh`（`scripts/run_all.sh` 的第 2 步）。

## 1. 采集手段选型（为什么是 LD_PRELOAD，而不是 CUPTI / nsys）

| 手段 | 能看到什么 | 看不到什么 | 本项目用不用 |
| --- | --- | --- | --- |
| **CUPTI** Activity API | CUDA Runtime / Driver API 调用、kernel、memcpy | **CUDA-X 库入口**（cuBLAS / cuBLASLt / cuDNN / cuFFT / cuRAND / cuSPARSE / cuSOLVER / NCCL） | 否（见下） |
| **nsys** 2025.3.2 | CUDA Runtime / Driver API 调用、kernel、memcpy、NVTX | **同上** | **是**（交叉验证 + GPU 侧视图） |
| **LD_PRELOAD 符号拦截** | **每一个公开库入口的调用次数**（含 CUDA-X） | 库内部实现 | **是（主手段）** |

**结论**：覆盖率矩阵要求**符号级**调用次数，而 `AGENTS.md` §4.2 定义的 `library`
列包含 `cublas` / `cudnn` / `cufft` / `curand` / `cusparse` / `cusolver` / `nccl`
—— 这些库的入口 **nsys 与 CUPTI 的 runtime/driver API 轨迹里根本不会出现**
（它们只覆盖 CUDA Runtime 与 Driver API）。
因此主手段是 **`LD_PRELOAD` 符号拦截**；nsys 作为**独立交叉验证**与 GPU 侧视图
（kernel 名字、grid 维度、memcpy 字节数）保留在采集结果里。

CUPTI 在本机可用（`libcupti.so.13`），但它与 nsys 覆盖的是同一类数据
（runtime/driver API），无法补上 CUDA-X 的缺口，故未作为主手段。

## 2. 拦截器怎么来的（净室）

`tools/callgraph/gen_interposer.py` **从官方公开头文件自动派生**一份
`LD_PRELOAD` 拦截器：

* 输入头文件：`cuda_runtime_api.h` / `cublas_api.h` / `cublasLt.h` / `cudnn.h`
  （含 `cudnn_graph_v9.h`）/ `cufft.h` / `curand.h` / `cusparse.h` /
  `cusolverDn.h` / `cusolverSp.h` / `nccl.h`
  —— **只读官方声明，不改一个字**；
* 解析：先用 `g++ -E -P` 预处理（让 `#if` 正确求值），再按顶层 `;` 切分声明，
  解析出「返回类型 + 函数名 + 参数列表」；
* 过滤：与目标 `.so` 的**真实导出符号**（`nm -D --defined-only`）取交集 ——
  只拦真正存在的符号；
* 生成：每个符号一个 trampoline，调用真实实现的同时计数。

真实实现**一律转发给官方库**，拦截器不复制、不修改任何官方代码。
生成结果与官方头文件逐函数对应 —— 头文件变，生成结果跟着变。

## 3. 三个必须知道的坑（都实测踩过）

### 3.1 `RTLD_NEXT` 语义陷阱 —— 必须按绝对路径 `dlopen`

PyTorch 的 `libtorch_global_deps.so` 只把 **`libcudart.so.13`** 拉进**全局**作用域：

```text
$ readelf -d libtorch_global_deps.so | grep NEEDED
  libcudart.so.13   libpthread.so.0  libm.so.6  libdl.so.2  libgomp.so.1  libc.so.6
```

cuBLAS / cuDNN / cuFFT … 只是 `libtorch_cuda.so` 的**局部**依赖，
`dlsym(RTLD_NEXT, "cudnnCreate")` 在全局作用域里**找不到** → 返回 NULL。

后果：拦截器把 `cudnnCreate` 当成「成功但没干活」，cuDNN handle 没建起来 →
下游 `cudnnBackendExecute` 失败 → 框架抛 `RuntimeError: cuDNN error: `（错误串为空，
因为 `cudnnGetErrorString` 也拿到了 NULL）。

**做法**（与 `AGENTS.md` §5.3 转发层的规定一致）：按**绝对路径** `dlopen` 目标 `.so`
再 `dlsym`。`dlopen` 按 inode 去重，拿到的**还是 PyTorch 正在用的那一份实例**，
句柄与状态共享，不会出现「第二份 cuDNN」。

### 3.2 nvcc 的 `<<<>>>` 展开成 `__cudaLaunchKernel`，不是 `cudaLaunchKernel`

```text
$ nm -D --undefined-only libtorch_cuda.so | grep Launch
  __cudaLaunchKernel@libcudart.so.13
  cudaLaunchKernel@libcudart.so.13
  cudaLaunchKernelExC@libcudart.so.13
```

CUDA 12+ 里 `<<<>>>` 走的是**内部**入口 `__cudaLaunchKernel`。
只拦公开的 `cudaLaunchKernel` → **实测 0 次**，而 nsys 同一模型看到 640 次。
两者都对，只是数的不是同一个符号。拦截器同时覆盖
`__cudaLaunchKernel` / `__cudaLaunchKernel_ptsz` / `cudaLaunchKernel` / `cudaLaunchKernelExC`。

### 3.3 数组形参要按「退化后的类型」写

cuBLAS 的批量接口用 `cuComplex* const Aarray[]` 这种形参。
形参里的数组会**退化**成指针（`cuComplex* const*`），生成 trampoline 时必须用退化后的类型，
否则编译出来的签名和官方声明对不上（表现为段错误或 ABI 不一致）。

## 4. 计数口径

| 口径 | 含义 | 在哪 |
| --- | --- | --- |
| `calls` | **一次完整模型运行**（模型加载 + 一次推理）的调用次数 | 调用图 JSON 的 `symbols[].calls` → `coverage.csv` 的 `calls` 列 |
| `calls_after_load` | **稳态单次推理**的调用次数（= 推理后快照 − 推理前快照） | 调用图 JSON 的 `symbols[].calls_after_load` |

两个口径都来自**两次显式快照**（推理前 / 推理后），不依赖进程退出时的析构回调 ——
后者在某些退出路径下不可靠。

## 5. 产物

```text
docs/callgraph/
├── resnet50-pytorch.json                 ★ 调用图（合并后的最终产物）
├── resnet50-pytorch.interposer.json        推理后快照（一次模型运行）
├── resnet50-pytorch.interposer.pre.json    推理前快照（模型加载）
├── resnet50-pytorch.profiler.json          PyTorch profiler 的 op 级 dtype / shape
├── resnet50-pytorch.run.json               本次运行的元信息（版本、权重指纹、耗时）
├── resnet50-pytorch.nsys_api.csv           nsys CUDA API 汇总（交叉验证）
├── resnet50-pytorch.nsys_kern.csv          nsys GPU kernel 汇总
├── resnet50-pytorch.nsys_mem.csv          nsys GPU 访存汇总
└── coverage.csv                          ★ 覆盖率矩阵（SSOT）
```

## 6. 复现

```bash
# 在 WSL 的 Ubuntu-24.04 里
cd /mnt/d/workspace/github/OpenCuda
OPENCUDA_MODEL=resnet50 bash tools/callgraph/collect.sh
python3 tools/callgraph/build_coverage_csv.py \
    --callgraph docs/callgraph/resnet50-pytorch.json \
    --out docs/callgraph/coverage.csv
OPENCUDA_OUT_DIR=docs/reports python3 tools/coverage/gen_coverage.py
```

> ⚠️ **可执行位**：`scripts/run_all.sh` 用 `[ -x ]` 判断步骤是否存在。
> 本仓库在 Windows 上 checkout，`git config core.fileMode = false` → git 一律记成 `100644`，
> **checkout 到 Linux 后所有 `.sh` 都会丢掉可执行位**。
> 本目录的 `collect.sh` 已在 index 里记成 `100755`（`git update-index --chmod=+x`）；
> `scripts/*.sh`（`run_all.sh` / `setup_env.sh` / `new_version_branch.sh` / `run_container.sh`）
> 是**既有文件、同样问题**，请 PM 在自己的提交里一并 `git update-index --chmod=+x`。

环境变量：

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `OPENCUDA_MODEL` | `resnet50` | 模型标识（决定输出文件名） |
| `OPENCUDA_OUT_DIR` | `docs/callgraph` | 调用图 JSON 输出目录 |
| `OPENCUDA_VENV` | `$HOME/opencuda-venv` | venv 路径 |
| `OPENCUDA_BUILD_DIR` | `/tmp/opencuda-callgraph-build` | 中间产物目录（**必须**在本地 ext4，勿放 `/mnt/*`） |
| `OPENCUDA_WARMUP` | `0` | 预热轮数（默认 0 = 一次模型运行就是「加载 + 一次推理」） |
| `OPENCUDA_NSYS` | 自动 | `0` = 跳过 nsys 交叉验证 |

## 7. 已知限制

* **采集不改动官方库**：拦截器只是 `LD_PRELOAD` 到进程里，不替换任何 `.so`；
  官方基线环境保持原样（`AGENTS.md` §1.8 的替换实验由 E4 在**另一个 venv** 里做）。
* **只覆盖公开入口**：库内部的私有调用不算（例如 cuDNN 内部自己调的 `cuLaunchKernel`）。
* **`dtypes` / `shapes` 是启发式归因**：来自 PyTorch profiler 的 op 级信息，
  按 `tools/callgraph/opmap.py` 的映射表挂到库符号上；映射表在
  调用图 JSON 的 `op_attribution` 字段里留痕，可逐条复核。
* **单模型单输入形状**：结论只对 `resnet50 / batch=1 / 224×224 / fp32` 成立。
* **nsys 的 GPU kernel 汇总在本机为空**：`cuda_gpu_kern_sum` 报告
  「does not contain CUDA kernel data」—— WSL 下 GPU 侧活动没有被 nsys 采到；
  CUDA API 轨迹正常（见 `resnet50-pytorch.nsys_api.csv`）。
* **nsys 与拦截器的数字不能逐项对齐**：nsys 跑在**独立进程**里，且 CUPTI 注入本身
  会额外创建 CUDA 事件 / 流 / 拷贝（实测 nsys 多出 `cudaEventCreateWithFlags`=19、
  `cudaStreamCreateWithFlags`=16、约 3 次额外 `cudaMemcpyAsync`）。
  拦截器的数字是**没有注入污染**的那一份 → 以拦截器为准，nsys 只做定性交叉验证。
