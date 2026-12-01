# OpenCuda · E5 官方基线回归资产

> **本目录是 M0 的「官方基线复现」产出物**（`AGENTS.md` §1.13 · E5）。
> 职责：在**未经 OpenCuda 改动的官方 CUDA 13.0** 上把选定模型跑通，
> 留下**可复现**的基线输出，作为差分测试（E4）的**对照侧**。
>
> 「官方基线」的定义见 `VERSIONS.md`：**未经 OpenCuda 改动的官方 CUDA 安装**。
> 本任务**只跑官方基线，不替换任何官方 `.so`**。

---

## 1. 一句话用法

```bash
# 在 WSL2 · Ubuntu-24.04 里
cd /mnt/d/workspace/github/OpenCuda

bash tests/models/run_baseline.sh            # 生成 / 刷新基线
bash tests/models/run_baseline.sh --check    # 复跑并与基线比对（要求逐位一致）
```

产物：`tests/models/baseline/resnet50_imagenet1k_v1.json`（基线输出 + 运行指纹）
与 `tests/models/baseline/linkage_evidence.txt`（链接方式证据）。

### 复跑比对的语义（PM 复跑时请注意）

基线文件里有 **2 个字段每次运行天然不同**（已由基线文件的 `fingerprint.volatile_fields` 标出）：

| 字段 | 为什么变 |
| --- | --- |
| `fingerprint.generated_at_utc` | 生成时间戳 |
| `fingerprint.raw_head` | `nvidia-smi` 的**采样瞬间**快照（时间、温度、显存占用） |

**基线数值本身**（`results` 里的 `input_sha256` / `logits.sha256` / `features.sha256` /
`top5`）是**逐位一致**的。`--check` 模式比对的正是这些字段，并输出机器可读的
`bit_identical` / `match` 结论 —— 这是比「整文件 diff」更准确的复现判据：

```bash
bash tests/models/run_baseline.sh --check     # 退出码 0 = 逐位一致
```

> 若确实要做整文件 diff，请先剔除上面两个 volatile 字段。

---

## 2. 目录清单

| 文件 | 作用 |
| --- | --- |
| `resnet50_imagenet1k_v1.json` | **模型规格（机器可读，SSOT）**：模型、权重、预处理、种子、容差、确定性标志 |
| `make_input.py` | **确定性输入生成**（库 + CLI）：种子 → 图像 → 官方预处理 → 张量 |
| `run_baseline.py` | **基线运行器**：跑模型、采指纹、算输出摘要、自检比对 |
| `run_baseline.sh` | ★ **一键入口**（`bash -n` 通过，可执行） |
| `download_weights.sh` | 权重 / 示例图下载（幂等，按 sha256 强校验） |
| `verify_linkage.sh` | 链接方式与实际加载路径证据（`AGENTS.md` §5.3 要求 E5 必须先确认） |
| `baseline/resnet50_imagenet1k_v1.json` | **基线输出**（含运行指纹） |
| `baseline/linkage_evidence.txt` | 链接方式证据（每次运行自动重采） |
| `DELIVERY.md` | 交付说明（`AGENTS.md` §1.7 模板） |

---

## 3. 模型与权重来源

| 项 | 值 |
| --- | --- |
| 模型 | `torchvision.models.resnet50` |
| 权重 | `ResNet50_Weights.IMAGENET1K_V1`（ImageNet-1K，top-1 = 76.13%） |
| 权重 URL | <https://download.pytorch.org/models/resnet50-0676ba61.pth> |
| 权重 sha256 | `0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a` |
| 权重大小 | 102 530 333 字节 |
| 权重落位 | `${TORCH_HOME:-~/.cache/torch}/hub/checkpoints/resnet50-0676ba61.pth`（torchvision 的规范位置） |
| 类目 | 1000 类（ImageNet-1K），来自 `weights.meta["categories"]` |

> **权重不入库**（`AGENTS.md` §10.2）。仓库里只有 URL + sha256 + 下载脚本。
> `download_weights.sh` 每次都按 sha256 **强校验**，上游若变动会**显式失败**，
> 而不是悄悄换掉基线的对照内容。

### 为什么是 torchvision 0.29.1 而不是 0.29.0

wheel METADATA 实测（`https://download.pytorch.org/whl/cu130/torchvision/`）：

| torchvision | `Requires-Dist: torch` | 结论 |
| --- | --- | --- |
| 0.29.1+cu130 | `torch (>=2.14.0)` | ✅ 兼容已锁定的 `torch 2.14.1+cu130` |
| 0.29.0+cu130 | `torch (==2.14.0)` | ❌ 会把 torch **降级**到 2.14.0，破坏 `VERSIONS.md` 的锁定 |
| 0.28.0+cu130 | `torch (==2.13.0)` | ❌ 版本不匹配 |

安装时用 `--no-deps`，确保已锁定的 `torch 2.14.1+cu130` 一个字节都不动。

---

## 4. 输入生成（可复现）

脚本：`make_input.py` · 规格里的输入定义：`resnet50_imagenet1k_v1.json` → `inputs`

| input id | 类型 | seed | 资产 | 用途 |
| --- | --- | --- | --- | --- |
| `synthetic_noise` | 合成 | **20261201** | 无（零外部依赖） | **数值差分主基线** |
| `dog` | 图片文件 | — | `https://github.com/pytorch/hub/raw/master/images/dog.jpg`<br>sha256 `f3f87bb8ab3c26c7ecfd3ac60421d7f32b0503d1d6c5baf8bac42ed93d86351a`<br>661 378 字节 | **语义锚点**：确认「模型+权重+预处理」接线正确 |

预处理（走 torchvision 官方 `ResNet50_Weights.IMAGENET1K_V1.transforms()`）：

```text
Resize(256, BILINEAR) → CenterCrop(224) → ToTensor → Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
→ 张量 (1, 3, 224, 224) float32
```

### 种子 → 像素：为什么不用 `numpy.random`

随机数流的**逐字节稳定性在库版本之间不保证**（NumPy 对 `Generator` 明确声明流可能变化；
PyTorch 的 CPU RNG 也只承诺同一版本内一致）。基线资产的价值恰恰在于「换台机器、
换个库版本还能得到同一个输入」，所以合成输入的像素流由 **SHA-256 计数器流**导出：

```text
bytes[i] = SHA256(f"{seed}:{counter}") 串接后取前 n 字节
```

只用标准库 `hashlib`，**与 numpy / torch / Pillow 的版本无关**，且完全由 `seed` 决定。

### 输入张量的指纹（实测）

| input id | input sha256 | mean | std |
| --- | --- | --- | --- |
| `synthetic_noise` | `6cf24dd1860c6aa8de4e7cb52432f90cccb26c7c14b647032ab93b13049730d3` | 0.22936856746673584 | 1.2907519340515137 |
| `dog` | `791a0f0caae0b9e4a81d7ad9fe3db67514bc2f67fbff71fb4d29f6cd66ff011d` | 0.31697192788124084 | 1.4922995567321777 |

> `dog` 输入的 sha256 依赖 **Pillow 的双线性缩放实现** → 换 Pillow 大版本可能改变它。
> 因此 Pillow 版本（13.0.0）写进了运行指纹；任何漂移都能被 sha256 立刻发现。

---

## 5. 期望输出摘要（黄金参考）

基线文件：`baseline/resnet50_imagenet1k_v1.json` → `results`

### `synthetic_noise`

| 量 | 值 |
| --- | --- |
| logits shape | `(1, 1000)` |
| logits sha256 | `8a32140d95b86bede51968c2e87d66cbf480c72293ebf3d42568325c81b4afda` |
| logits min / max / mean / std | -5.326612949371338 / 9.405326843261719 / 5.727767984353704e-06 / 1.971313714981079 |
| features (avgpool 后 2048 维) sha256 | `4820d32082bb85fcab9e005cab2b5a8ec1bd7b1a3b6495c9a5945c7d00a5bd0c` |
| top-1 | `window screen`（idx 904，p = 0.5523205995559692） |
| top-5 | window screen / strainer / honeycomb / chain mail / shower curtain |

### `dog`

| 量 | 值 |
| --- | --- |
| logits shape | `(1, 1000)` |
| logits sha256 | `f29cfd4c83c2cfbe32a9ee3133c1d3962250b5647f44cd4aee3f86f35ffdd87d` |
| logits min / max / mean / std | -5.55359411239624 / 12.77558708190918 / 7.503986580559285e-06 / 1.989251971244812 |
| features (avgpool 后 2048 维) sha256 | `c0e2eb483423d7c3433146b4ce641381f8591583f7b33af257a4324b0195663a` |
| top-1 | **`Samoyed`**（idx 258，p = 0.8732957243919373） |
| top-5 | Samoyed / Pomeranian / white wolf / keeshond / Eskimo dog |

> `dog` 的 top-1 = **Samoyed**（ImageNet idx 258）—— 这与 PyTorch 官方文档里
> ResNet-50 + IMAGENET1K_V1 对该示例图的已知结果一致 → **语义锚点成立**：
> 模型、权重、预处理三者的接线是正确的。

> `features`（avgpool 之后的 2048 维）是为了**定位首个发散层**而额外记录的：
> logits 相同不代表中间层相同，features 的 sha256 能把发散定位到 conv 栈还是 fc 之前。

---

## 6. 容差（口径对齐 `tests/differential/tolerance.json`）

> **权威口径是 E4 的 `tests/differential/tolerance.json`**（schema `opencuda/differential-tolerance/v1`）
> —— 那个文件归 E4 所有，本目录**不写它**。

### 6.1 数值规则逐字一致

E4 的 `rules.numeric.mode` = `abs<=atol+rtol*|reference|`
—— `run_baseline.py` 的比较函数实现的正是这个式子（`d <= atol + rtol*|reference|`）。

### 6.2 模型级档位及其推导

E4 的 schema 是**逐库逐符号**的（`libraries.<soname>.numeric` / `.symbols.<sym>.numeric`），
**没有**模型级段落。E5 这一侧声明模型级档位，并给出可追溯的推导：

| 比较对象 | rtol | atol | 推导依据 |
| --- | --- | --- | --- |
| `logits` | 1e-5 | 1e-3 | 取 E4 对**本次运行实际加载的库**给出的最宽档位：rtol=1e-5（`libcublas.so.13` / `libcublasLt.so.13` / `libcudnn.so.9` 库级档）、atol=1e-3（`libcudart.so.13` 的 `cudaMemcpy` / `cudaMemcpyAsync` 符号级档） |
| `features` | 1e-5 | 1e-5 | avgpool 前的特征只过 conv 栈（cuDNN）+ 运行时调度（cudart），不经 memcpy 搬运 → 取库级档 |
| `top1_class` | — | — | 类别判定**必须完全一致**（对齐 E4 `rules.error_code.mode = exact`：离散结果不设容差） |
| `top5_prob` | 1e-3 | 1e-4 | 概率空间独立档位：logits 的绝对档位经 softmax 后在 p≈0.5 处约放大 2 倍（`p(1-p)` 因子），故放宽一档 |
| **官方 ↔ 官方 复跑** | **0** | **0** | **必须逐位一致**（`--check` 走这条） |

> 端到端模型跨约 **50 层**累积误差，模型级档位**不严于** E4 的单阶段上界。

### 6.3 对齐是**自动**的，且有凭证

`run_baseline.py` 的容差解析顺序：

```text
--tolerance 显式指定
  →  tests/differential/tolerance.json（E4 产出，自动探测）
       · 若含 models.<id> 段 → 直接采用（前向兼容，E4 将来加了就自动生效）
       · 否则用「本次运行实际加载的库」反查逐库容差，算出 effective_numeric
  →  resnet50_imagenet1k_v1.json 的 tolerance.default（兜底）
```

解析结果写进基线文件的 `tolerance_resolved` 字段，其中 `library_alignment`
记录了 **E4 的逐库容差 ↔ 本模型的端到端容差** 的逐项对照 —— **那就是口径对齐的凭证**。
`AGENTS.md` §9.2「不允许测试与矩阵漂移」由此得到满足。

---

## 7. 运行指纹（基线文件里的 `fingerprint`）

基线文件自带全部运行指纹，缺一项基线就不可复现：

```text
torch 版本 / torch.version.cuda / cuDNN 版本 / torchvision 版本 / Python 版本
驱动版本（NVIDIA-SMI / KMD / CUDA UMD）
GPU 型号 / 算力 / 显存 / SM 数
输入 seed / shape / dtype / sha256
权重 sha256 / 规格文件 sha256
确定性标志位（cudnn.benchmark / deterministic / allow_tf32 / conv.fp32_precision / matmul.allow_tf32）
进程实际加载的 CUDA 库路径（替换面证据）
主机 / 平台 / 生成时间
```

### 数值策略：固定用「真 fp32」

```text
cudnn.benchmark        = False
cudnn.deterministic    = True
cudnn.allow_tf32       = False
cudnn.conv.fp32_precision = "ieee"
matmul.allow_tf32      = False
```

**为什么**：实测 TF32 会把 logits 改变约 **5.2e-3** 量级 —— 这远大于跨实现的数值容差，
用它做黄金参考会把「TF32 vs 真 fp32」误判成「OpenCuda 有 bug」。
**E4 的差分侧必须用同样的标志位**，否则不可比。

---

## 8. 链接方式证据（`AGENTS.md` §5.3 强制要求）

`AGENTS.md` §5.3 写明：*「E5（官方基线复现）必须先做 `readelf -d <target>.so | grep NEEDED`
确认链接方式，否则『替换 `.so` 后框架毫无变化』会被误判成转发层有 bug。」*

`verify_linkage.sh` 采集三组证据，每次运行自动刷新到 `baseline/linkage_evidence.txt`：

1. **`readelf -d libtorch_cuda.so | grep NEEDED`** —— 含 `libcudart.so.13` ✅
   （另有 `libcublas.so.13` / `libcublasLt.so.13` / `libcudnn.so.9` / `libcusparse.so.12`
   / `libcusparseLt.so.0` / `libcufft.so.12` / `libcurand.so.10` / `libcufile.so.0`
   / `libnvrtc.so.13` / `libnccl.so.2` 共 11 个 CUDA 库）
2. **本地定义的 cudart 符号数 = 0** —— 无静态内嵌 → 替换官方 `libcudart.so.13` 对 PyTorch 有效
3. **进程实际加载的库路径**（`/proc/self/maps`）—— 全部落在
   `site-packages/nvidia/*/lib/`（**pip 落位**），Driver API 落在
   `/usr/lib/wsl/drivers/nvcvi.inf_amd64_*/`

另外还断言了 **compat 目录红线**：`/usr/local/cuda-13.0/compat` **不得**出现在
`LD_LIBRARY_PATH` 中（它装的是原生 Linux `libcuda.so`，会盖掉 WSL 的 driver loader）。

---

## 9. 环境与红线

| 项 | 值 |
| --- | --- |
| 官方 venv | `/home/lucy/opencuda-venv`（**只读使用**；可用 `OPENCUDA_VENV` 覆盖） |
| torch | 2.14.1+cu130（`torch.version.cuda` = 13.0） |
| torchvision | 0.29.1+cu130（本任务新增安装） |
| pillow | 13.0.0（本任务新增安装） |
| GPU | RTX 4070 Laptop，Ada `sm_89`，8188 MiB |
| 驱动 | KMD 617.14 / CUDA UMD 13.4 |

**本任务的红线遵守情况**：

- ❌ **没有**替换 / 覆盖 / 修改任何官方 `.so` —— 安装 torchvision 前后对
  `site-packages/nvidia/**` 与 `torch/lib/**` 的 **59 个 `.so`** 做了 sha256 全量比对，
  **校验和自始至终未变**（`torch` 本体版本也未被改动：安装 torchvision 时用了 `--no-deps`）；
- ❌ **没有**碰 E4 的 `opencuda-venv-diff`；
- ❌ **没有**把 `/usr/local/cuda-13.0/compat` 加进 `LD_LIBRARY_PATH`；
- ❌ **没有**提交权重 / 大型二进制进仓库；
- ❌ **没有**自行 `git commit` / `git push`；
- ✅ 只修改了白名单目录 `tests/models/`。

> ⚠️ **显存**：8 GB 卡，且用户的 ComfyUI 常态占用约 3 GB（实测 3094–3337 MiB）。
> ResNet-50 推理本身只占几百 MB，余量充足。**未 kill 任何用户进程。**

---

## 10. 已知限制

1. **基线绑定本机**：指纹记录了 RTX 4070 Laptop / `sm_89` / 驱动 617.14。
   换 GPU 或换驱动后，logits 的**逐位一致**不再保证（cuDNN 会挑不同的 kernel）；
   `AGENTS.md` §8.3 规定次验证机（RTX 3090，`sm_86`）的结论**必须标注机器与时间**，
   且不进 CI 门禁。
2. **`dog` 输入依赖 Pillow 的双线性缩放实现** —— 换 Pillow 大版本可能改变 input sha256
   （Pillow 版本已写进指纹，漂移会被立刻发现）。
3. **`dog.jpg` 的 URL 是分支名（`master`）不是 commit sha** —— 上游若改动会触发
   sha256 校验失败（**显式失败**，不会悄悄换基线）。这是有意为之的「宁可失败也不要静默漂移」。
4. **`features` 只到 avgpool** —— 更细的逐层指纹（如每层输出 sha256）留给
   M2/M3 的 cuBLAS / cuDNN 差分定位，届时由 E3 的调用图配合补齐。
5. **只覆盖推理** —— 训练路径（反向传播、优化器、随机数）按 `AGENTS.md` §4.1
   「先推理后训练」不在 M0 范围内。
6. **git 记录的文件模式是 `100644`** —— 本仓库检出在 DrvFs 上且 `core.filemode=false`，
   与既有的 `scripts/*.sh` 一致；因此**规范调用方式是 `bash tests/models/run_baseline.sh`**，
   而不是 `./tests/models/run_baseline.sh`。
