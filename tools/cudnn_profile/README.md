# OpenCuda · E3 · cuDNN backend 画像工具（SA-0026 / E9-cudnn-graph-profile）

## 这个目录干什么

**只测量，不实现。**

回答一个问题：**「我们自己算 cuDNN 卷积」到底要覆盖什么？**

因为 cuDNN 的描述符家族（`CreateDescriptor` / `SetAttribute` / `GetAttribute` /
`Finalize` / `DestroyDescriptor` / `Execute`）**要么全本地、要么全转发** ——
官方描述符是**不透明结构体**，一旦「创建」由我们接管，官方在「执行」时就会去
解引用我们的对象 → 崩。所以这个决定必须**一次性**做对，而做对的前提是
**先量清楚框架到底怎么用这套 API**。

## 文件

| 文件 | 作用 |
| --- | --- |
| `probe_cudnn_backend.c` | **只记录、不改行为**的 `LD_PRELOAD` 探针（拦 6 个 backend 入口） |
| `collect.sh` | 采集流程：编译探针 → 挂到框架运行器上跑模型 → 落 JSON |
| `collect_edge.sh` | 官方边界行为实测（**不挂探针**，逐条触发边界输入取返回码） |
| `edge_cases.c` | 边界行为的用例集（每个用例 fork 子进程，官方崩溃也不会带走后面的用例） |
| `analyze.py` | 把原始 JSON 加工成规格表 + 可行性判定；**id → 名字现场从官方头文件解析** |
| `report_template.md` | 报告模板（`{{...}}` 占位由 `analyze.py` 填） |
| `verify_unchanged.py` | 「探针不改行为」的验证：输出结果的 sha256（可 `--dump` 存 `.npy`） |
| `verify_unchanged.sh` | 验收自检：挂探针前后 sha256 **集合**比对 + 官方库指纹比对 |
| `measure_nondeterminism.sh` | 量化「官方自身的非确定性」→ **给出我们自己实现卷积时的容差下限** |

## 用法

```bash
# 1) 采画像（三个框架各一个 venv）
OPENCUDA_MODEL=resnet50 OPENCUDA_FRAMEWORK=pytorch    OPENCUDA_VENV=~/opencuda-venv    bash tools/cudnn_profile/collect.sh
OPENCUDA_MODEL=resnet50 OPENCUDA_FRAMEWORK=tensorflow OPENCUDA_VENV=~/opencuda-venv-tf bash tools/cudnn_profile/collect.sh
OPENCUDA_MODEL=cnn      OPENCUDA_FRAMEWORK=jax        OPENCUDA_VENV=~/opencuda-venv-jax bash tools/cudnn_profile/collect.sh

# 2) 采官方边界行为
bash tools/cudnn_profile/collect_edge.sh

# 3) 量化官方自身的非确定性（容差下限）
bash tools/cudnn_profile/measure_nondeterminism.sh

# 4) 生成报告
python3 tools/cudnn_profile/analyze.py \
    --cudnn-include ~/opencuda-venv/lib/python3.12/site-packages/nvidia/cudnn/include \
    --out docs/cudnn-profile.md --summary docs/cudnn_profile/summary.json

# 5) 验收自检（探针不改行为 + 官方原件指纹未变）
bash tools/cudnn_profile/verify_unchanged.sh
```

> ⚠️ `verify_unchanged.sh` 比的是**哈希集合**而不是单次哈希 ——
> JAX/XLA 的 cuDNN 路径**自身就不是逐位确定的**（见 `docs/cudnn-profile.md` 附录 D.4），
> 单次比对会给出**假失败**。

## 探针的三个坑（都实测踩过，见 `probe_cudnn_backend.c` 顶部注释）

1. **trampoline 里 `dlopen` 目标库** → 在 *cuDNN 自己的构造函数里* 段错误（重入加载器）。
   做法：优先 `RTLD_NOLOAD` 拿「已经加载」的实例。
2. **TF / JAX 走 `dlopen + dlsym(handle, ...)`** → `LD_PRELOAD` 的 trampoline 被绕过。
   做法：额外拦截 `dlsym`，并**按调用方给的 handle** 取真实实现。
3. **拦截 `dlsym` 自身会无限递归** → 官方壳库（`libcudnn.so.9`）的转发桩内部会
   `dlsym` 同一个名字。做法：三个 thread_local 守卫。

## 与 `tools/callgraph/` 的关系

* **模型**完全复用（同一批 `model_runner{,_tf,_jax}.py`）；
* **拦截器不同**：调用图那边只要「符号级计数」，这边要「参数级画像」；
* 两个拦截器**都导出 `cudnnBackend*` 符号** → **不能同时 `LD_PRELOAD`**，
  所以本目录**单独**跑，产出放在 `docs/cudnn_profile/raw/`，
  **不动** `docs/callgraph/coverage.csv`。

## ⚠️ 提交前请 PM 处理：可执行位

本仓库在 Windows 上 checkout，`git config core.fileMode = false` → git 一律记成 `100644`。
本目录的 4 个 `.sh` 需要在提交时补上可执行位：

```bash
git update-index --chmod=+x tools/cudnn_profile/collect.sh \
    tools/cudnn_profile/collect_edge.sh \
    tools/cudnn_profile/measure_nondeterminism.sh \
    tools/cudnn_profile/verify_unchanged.sh
```

（与 `tools/callgraph/README.md` §6 的同一提醒 —— `scripts/*.sh` 也需要。）
