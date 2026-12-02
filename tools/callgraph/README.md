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

### 3.4 TF / JAX(XLA) 走 `dlopen + dlsym` —— 必须**额外拦截 dlsym**

**实测（E7）**：XLA / StreamExecutor **不把 CUDA 库写进 NEEDED**，而是在运行时
`dlopen("libcuda.so.1")` + `dlsym(handle, "cuXxx")` 取入口。
LD_PRELOAD 的 trampoline 只在**动态链接器**解析符号时生效 ——
显式 `dlsym(handle, ...)` 拿到的是**库自己那份**，**绕过**了我们。

后果（不开这个开关时）：

| 框架 | 拦截器覆盖的符号数 | 实际命中 | 结论 |
| --- | --- | --- | --- |
| PyTorch | 2098 | 33 | 走 NEEDED 链接路径 ✓ 不受影响 |
| TensorFlow | 2110 | 39（不拦截）/ 50（拦截） | 部分入口走 dlsym |
| JAX | 2167 | **1**（不拦截）/ 30（拦截） | 几乎全部走 dlsym |

做法（`--intercept-dlsym` / `OPENCUDA_INTERCEPT_DLSYM=1`）：

* 拦截 `dlsym`，若请求的名字是我们**已经**拦下的 CUDA 符号 → 返回**我们的 trampoline**；
* trampoline **按调用方给的 handle** 取真实实现（`dlsym(handle, name)`），
  **不 dlopen** → 不会在「目标库自己的构造函数里」重入加载器；
* 真 dlsym 用 `dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5")` 取（不能用 dlsym 取 dlsym）。

**三个必踩的坑**（都实测崩过）：

| 坑 | 现象 | 处理 |
| --- | --- | --- |
| trampoline 里 `dlopen` 目标库 | 在 **cuDNN 的构造函数**里段错误（重入加载器） | 先 `RTLD_NOLOAD` 拿已加载的实例；更好的是**按调用方给的 handle** 解析 |
| 同一个符号名被**不同的库**各 dlsym 一次 | 用错库的符号 → 段错误（`cudnnGetVersion` 在 `libcudnn.so.9` 是 v9 签名、在 `libcudnn_graph.so.9` 是旧签名） | handle 变了就**重新解析**（`g_ocg_handle_gen` 版本号） |
| `&name` 取地址 | C++ 头文件里的**重载** → 编译报 "address of overloaded function" | 写成 `static_cast` 到**具体函数指针类型**（目标类型参与重载决议 → 非模板版本胜出） |

**不重定向名单**（`DLSYM_NO_REDIRECT`）：签名在不同库里可能不一致的符号
（`cudnnGetVersion` / `cudnnGetProperty`）—— 它们走正常链接器路径时仍会被拦截。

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
| `OPENCUDA_FRAMEWORK` | `pytorch` | 框架标识：`pytorch` / `tensorflow` / `jax` |
| `OPENCUDA_OUT_DIR` | `docs/callgraph` | 调用图 JSON 输出目录 |
| `OPENCUDA_VENV` | `$HOME/opencuda-venv` | venv 路径（**每个框架一个独立 venv**） |
| `OPENCUDA_BUILD_DIR` | `/tmp/opencuda-callgraph-build` | 中间产物目录（**必须**在本地 ext4，勿放 `/mnt/*`） |
| `OPENCUDA_WARMUP` | `0` | 预热轮数（默认 0 = 一次模型运行就是「加载 + 一次推理」） |
| `OPENCUDA_NSYS` | 自动 | `0` = 跳过 nsys 交叉验证 |

### 6.1 三大框架（E7 实测）

| 框架 | 运行器 | venv | CUDA | 模型 |
| --- | --- | --- | --- | --- |
| PyTorch | `model_runner.py` | `~/opencuda-venv` | **cu13**（wheel 自带 `nvidia/cu13/`） | `resnet50` / `vit_b16` |
| TensorFlow | `model_runner_tf.py` | `~/opencuda-venv-tf` | **cu12**（wheel 只提供 CUDA 12） | `resnet50` / `transformer` |
| JAX | `model_runner_jax.py` | `~/opencuda-venv-jax` | **cu13**（`jax[cuda13]`） | `cnn` / `transformer` |

```bash
OPENCUDA_MODEL=resnet50 OPENCUDA_FRAMEWORK=tensorflow \
OPENCUDA_VENV=~/opencuda-venv-tf \
bash tools/callgraph/collect.sh

OPENCUDA_MODEL=cnn OPENCUDA_FRAMEWORK=jax \
OPENCUDA_VENV=~/opencuda-venv-jax \
bash tools/callgraph/collect.sh
```

**每个框架必须用独立 venv** —— 三个框架的 wheel 各自带 `nvidia-*-cu12` / `nvidia-*-cu13`，
装在同一个 site-packages 里会互相覆盖（而且**绝不能**动 PyTorch 的 `~/opencuda-venv`）。

**模型说明**：

| 模型 | 构造方式 | 权重 |
| --- | --- | --- |
| TF `resnet50` | `tf.keras.applications.ResNet50` | **随机初始化**（`weights=None`，固定 seed）—— keras 权重桶从本机访问返回 **403 AccessDenied** |
| TF `transformer` | 手搭 Keras（`MultiHeadAttention` + `Dense` + `LayerNormalization` + GELU），2 层 / d_model=256 / 8 头 / seq=128 | 随机初始化（固定 seed） |
| JAX `cnn` | 纯 `jax.lax`（3× conv3×3 + relu，后两层 stride 2 下采样 + FC） | 随机初始化（固定 PRNGKey） |
| JAX `transformer` | 纯 `jax.numpy`（einsum 注意力 + FFN + LayerNorm），2 层 / d_model=256 / 8 头 / seq=128 | 随机初始化（固定 PRNGKey） |

> ⚠️ **调用图与权重数值无关** —— 只取决于算子结构、dtype、shape ✓
> （算子族完全一致，所以随机初始化不影响结论的可复现性）。

**`warmup` 的口径**：TF / JAX **用 `OPENCUDA_WARMUP=1`**（PyTorch 基线用 0）——
TF 的 `tf.function` tracing 与 JAX 的 XLA 编译 + autotune 都发生在**第一次**调用里，
不放进预热的话测量窗口里全是编译噪声。代价：TF / JAX 的 `calls` 比 PyTorch 多含 1 次预热推理；
**跨框架比较请用 `calls_after_load`**。

### 6.2 两套 CUDA 库布局（拦截器必须认得）

| 布局 | 谁在用 | 目录结构 | soname |
| --- | --- | --- | --- |
| **cu13 聚合** | PyTorch 2.14+cu130、JAX `cuda13` | 全部在 `nvidia/cu13/lib`（cuDNN 在 `nvidia/cudnn/`、NCCL 在 `nvidia/nccl/`） | `libcudart.so.13` / `libcublas.so.13` / `libcufft.so.12` … |
| **cu12 按组件** | TensorFlow 2.22 | `nvidia/cuda_runtime/lib`、`nvidia/cublas/lib`、`nvidia/cufft/lib` … | `libcudart.so.12` / `libcublas.so.12` / `libcufft.so.11` … |

`gen_interposer.py` 因此**不再写死** soname 与目录，而是**探测**：

* `so_globs`（如 `libcublas.so.*`）在 `site-packages/nvidia/*/lib` 里找实际存在的文件；
* 头文件按「venv 的 include 目录优先、系统 CUDA 兜底」的顺序解析；
* **venv 的 CUDA 大版本与系统 CUDA 不一致时，`collect.sh` 自动加 `--no-system-cuda`** ——
  否则 CUDA 12 与 CUDA 13 的头文件会混在一起打架。

> ⚠️ **拦截器必须对着被测 venv 里那一份 CUDA 库生成**：它的 trampoline 用
> **绝对路径 `dlopen`** 真实实现（见 §3.1 的 `RTLD_NEXT` 陷阱）——
> 路径错了就会拿到**另一份 CUDA 运行时**的实例。

### 6.3 合并多份调用图 + 与矩阵的差异

```bash
python3 tools/callgraph/model_runner.py --out-dir docs/callgraph \
    --merge-callgraphs docs/callgraph/*.json \
    --model-key model-framework \
    --merge-output docs/callgraph/all-models.merged.json
```

> ⚠️ `--model-key model-framework`：**跨框架的同名模型必须用它** ——
> 否则 TF 的 `transformer` 与 JAX 的 `transformer` 会**互相覆盖**
> （`calls_by_model` 的键只按模型名取）。
> 默认值 `model` = 旧行为，不影响既有用法。

产物里的 `coverage_diff` 给出与 `docs/callgraph/coverage.csv` 的差异
（新符号 / 调用次数变大 / 各模型各自的增量）。
**矩阵是 PM 的白名单**（AGENTS.md §1.5 第 9 步）—— 本步骤**只读**它。

缺口报告（热点符号 + 未实现清单 + 三个决策问题）：

```bash
python3 tools/callgraph/framework_gap_report.py \
    --merged docs/callgraph/all-models.merged.json \
    --markdown docs/callgraph/framework-gap-report.md
```

## 7. 已知限制

* **采集不改动官方库**：拦截器只是 `LD_PRELOAD` 到进程里，不替换任何 `.so`；
  官方基线环境保持原样（`AGENTS.md` §1.8 的替换实验由 E4 在**另一个 venv** 里做）。
* **只覆盖公开入口**：库内部的私有调用不算（例如 cuDNN 内部自己调的 `cuLaunchKernel`）。
* **`dtypes` / `shapes` 是启发式归因**：来自 PyTorch profiler 的 op 级信息，
  按 `tools/callgraph/opmap.py` 的映射表挂到库符号上；映射表在
  调用图 JSON 的 `op_attribution` 字段里留痕，可逐条复核。
  **只有 PyTorch 有这一层**（TF / JAX 没有等价的 op 级 profiler）。
* **单模型单输入形状**：结论只对 `resnet50 / batch=1 / 224×224 / fp32` 成立。
* **nsys 的 GPU kernel 汇总在本机为空**：`cuda_gpu_kern_sum` 报告
  「does not contain CUDA kernel data」—— WSL 下 GPU 侧活动没有被 nsys 采到；
  CUDA API 轨迹正常（见 `resnet50-pytorch.nsys_api.csv`）。
* **nsys 与拦截器的数字不能逐项对齐**：nsys 跑在**独立进程**里，且 CUPTI 注入本身
  会额外创建 CUDA 事件 / 流 / 拷贝（实测 nsys 多出 `cudaEventCreateWithFlags`=19、
  `cudaStreamCreateWithFlags`=16、约 3 次额外 `cudaMemcpyAsync`）。
  拦截器的数字是**没有注入污染**的那一份 → 以拦截器为准，nsys 只做定性交叉验证。

### 7.1 可复现性（E7 实测）

| 口径 | 两次采集是否一致 | 说明 |
| --- | --- | --- |
| `calls_after_load`（**稳态单次推理**） | ✅ **四个模型全部逐符号一致** | 推荐的稳定口径 |
| `calls`（一次完整模型运行，含编译/建图阶段） | ⚠️ cuDNN 相关符号有 **0.006% ~ 0.3%** 的浮动 | 见下 |

浮动全部落在 **cuDNN 建图阶段**（`cudnnBackendGetAttribute` / `SetAttribute` / `Finalize`）——
cuDNN 的 **engine heuristic** 会按当时的显存/耗时挑候选 engine，
探到的候选数不是确定值 → 建图阶段的调用次数天然有抖动。

→ **跨次比较请用 `calls_after_load`**；`calls` 列的绝对值只作「量级参考」。

### 7.2 TensorFlow 的两个现象（不是 bug）

* **XLA 预分配显存失败**：TF 的 XLA 会试着预分配一大块显存（实测 5.39 / 4.85 / 4.36 GiB），
  在 8 GB 卡上会报 `CUDA_ERROR_OUT_OF_MEMORY` —— **XLA 随后会退到更小的分配并正常工作**，
  不影响结果（stderr 里能看到这几行 E0000）。
* **oneDNN 日志**：`port.cc:153] oneDNN custom operations are on` 是 TF 的 CPU 算子提示，与 GPU 无关。

