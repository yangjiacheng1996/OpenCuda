# E5 交付说明 · 官方基线复现

> 任务：`E5-baseline` · 里程碑：**M0** · 分支：`13_0`
> 交付形态：非开发者型 Sub Agent（`AGENTS.md` §1.13）· 白名单：`tests/models/`

---

## 改了什么

**新增目录 `tests/models/`（唯一改动范围，白名单内）**：

| 文件 | 说明 |
| --- | --- |
| `tests/models/README.md` | 目录说明：模型/权重来源、输入生成、种子、期望输出摘要、容差、运行指纹、链接方式证据、已知限制 |
| `tests/models/resnet50_imagenet1k_v1.json` | **模型规格（机器可读，SSOT）**：模型、权重 URL+sha256、预处理参数、seed、容差、确定性标志、输入清单 |
| `tests/models/make_input.py` | **确定性输入生成器**（库 + CLI）：SHA-256 计数器流把 seed 映射成像素 → torchvision 官方预处理 → `(1,3,224,224)` float32；记录输入 sha256 |
| `tests/models/run_baseline.py` | **基线运行器**：固定数值策略 → 加载模型 → 前向 → 采集运行指纹 → 算输出摘要（logits / features / top-5）→ 自检比对 |
| `tests/models/run_baseline.sh` | ★ **一键入口**（`bash -n` 通过，WSL 侧 `chmod +x` 已执行） |
| `tests/models/download_weights.sh` | 权重 / 示例图下载（幂等，按 sha256 + 字节数强校验） |
| `tests/models/verify_linkage.sh` | 链接方式与实际加载路径证据采集（`AGENTS.md` §5.3 强制要求） |
| `tests/models/baseline/resnet50_imagenet1k_v1.json` | **基线输出**（含完整运行指纹） |
| `tests/models/baseline/linkage_evidence.txt` | 链接方式证据（每次运行自动重采） |
| `tests/models/DELIVERY.md` | 本文件 |

**环境侧改动（任务书明确授权）**：

- `opencuda-venv` 内 `pip install --no-deps torchvision==0.29.1+cu130 --index-url https://download.pytorch.org/whl/cu130`
- `opencuda-venv` 内 `pip install pillow`（13.0.0）
- **未改动 `torch` 本体**（`--no-deps` 保证了这一点，已用版本号 + `.so` sha256 双重核验）

---

## 为什么这么改

| 决策 | 依据 |
| --- | --- |
| 选 ResNet-50 / IMAGENET1K_V1 | `BASELINE.md` M3 的验收标准就是「ResNet 跑通」；`README.md` 路线图把 cuDNN Conv 的成功标志定为 ResNet。它同时压到 cuBLAS GEMM + cuDNN Conv + cuDNN Pooling/BN/ReLU 全链路，覆盖面最大 |
| 选 **torchvision 0.29.1**（不是 0.29.0） | wheel METADATA 实测：`0.29.1` 要求 `torch (>=2.14.0)`；`0.29.0` 要求 `torch (==2.14.0)` —— 后者会把 `VERSIONS.md` 已锁定的 `torch 2.14.1+cu130` **降级**。任务书要求「先看 METADATA，别猜版本号」，此处按实测结论执行 |
| 权重用 `resnet50-0676ba61.pth` | 与 `ResNet50_Weights.IMAGENET1K_V1` 配套；sha256 以**实际下载到的文件**为准并逐字节记录（不同 torchvision 版本的权重文件名不同） |
| 合成输入用 **SHA-256 计数器流**而不是 `numpy.random` | 随机数流的逐字节稳定性在库版本之间**不保证**（NumPy 明确声明 `Generator` 流可能变化；PyTorch CPU RNG 也只承诺同版本内一致）。基线资产的价值在于跨机、跨库版本可复现 —— 用 `hashlib` 就与 numpy/torch/Pillow 版本彻底解耦 |
| 固定「真 fp32」（关 TF32） | 实测 TF32 让 logits 变化约 **5.2e-3**，远大于跨实现容差 → 用 TF32 做黄金参考会把「TF32 vs fp32」误判成「OpenCuda 有 bug」 |
| 基线**不提交权重/图片** | `AGENTS.md` §10.2「不提交模型权重与大型二进制」。仓库里只有 URL + sha256 + 下载脚本 |
| 额外记录 **avgpool 后的 2048 维 features** | logits 相同 ≠ 中间层相同。features 的 sha256 能把发散定位到「conv 栈」还是「fc 之前」 |
| 额外加 `dog` 输入作**语义锚点** | 纯合成噪声只能证明「数值稳定」，不能证明「模型+权重+预处理接线正确」。`dog` 的 top-1 = `Samoyed`(idx 258) 与 PyTorch 官方文档的已知结果一致 → 接线正确性有独立佐证 |
| 容差**不写** `tests/differential/tolerance.json` | 该文件归 E4。E5 侧只在规格里声明模型级默认值，运行时**自动探测并优先读取** E4 的文件；并用「本次运行实际加载的库」反查 E4 的逐库容差，把对照结果写进基线文件的 `tolerance_resolved.library_alignment`（`AGENTS.md` §9.2「不允许测试与矩阵漂移」） |
| 额外产出 `verify_linkage.sh` | `AGENTS.md` §5.3 明确点名 E5：「必须先做 `readelf -d <target>.so \| grep NEEDED` 确认链接方式，否则『替换 `.so` 后框架毫无变化』会被误判成转发层有 bug」 |

---

## 与官方的行为差异

**无。** 本任务产出的是**官方基线本身**，不实现任何 CUDA API。

唯一与「裸跑 torchvision」的差异是**数值策略被显式固定**（关 TF32、`cudnn.deterministic=True`），
这是为了让基线可复现；标志位全部写进运行指纹，E4 的差分侧需用同样设置。

---

## 已知限制

1. **基线绑定本机**：指纹记录 RTX 4070 Laptop / `sm_89` / 驱动 617.14 / CUDA UMD 13.4。
   换 GPU 或换驱动后「逐位一致」不再保证（cuDNN 会挑不同 kernel）。次验证机
   （RTX 3090，`sm_86`）的结论按 `AGENTS.md` §8.3 必须标注机器与时间，且不进 CI 门禁。
2. **`dog` 输入依赖 Pillow 的双线性缩放实现** —— 换 Pillow 大版本可能改变 input sha256
   （Pillow 版本已进指纹，漂移可被立刻发现）。
3. **`dog.jpg` 的 URL 用的是分支名 `master` 而非 commit sha** —— 上游若变动会触发 sha256
   校验失败（**显式失败**，不会静默换基线）。有意「宁可失败也不要静默漂移」。
4. **`features` 只到 avgpool** —— 逐层指纹留给 M2/M3 的 cuBLAS / cuDNN 发散定位，届时由 E3 的调用图配合补齐。
5. **只覆盖推理** —— 训练路径不在 M0 范围（`AGENTS.md` §4.1「先推理后训练」）。
6. **git 记录的文件模式是 `100644`** —— 仓库检出在 DrvFs 上且 `core.filemode=false`，
   与既有 `scripts/*.sh` 一致。**规范调用方式是 `bash tests/models/run_baseline.sh`**。
7. **需要 `pillow` 与 `torchvision`** —— 本任务新装进官方 venv；若 PM 重建 venv，
   需按 §9 的命令重装（`--no-deps` 必须保留）。

---

## 请求 PM 验证的具体观察点

| # | 观察点 | 怎么验 | 期望 |
| --- | --- | --- | --- |
| 1 | **入口可执行、语法正确** | `bash -n tests/models/run_baseline.sh` | 通过，退出码 0 |
| 2 | **一键复现出与基线文件一致的输出** | `bash tests/models/run_baseline.sh --check` | `[OK] 复跑结果与基线逐位一致`，退出码 0。<br>⚠️ 比对的是 `results` 里的**数值指纹**（input/logits/features 的 sha256 + top-1 类别），**不是整文件 diff** —— `fingerprint.generated_at_utc` 与 `fingerprint.raw_head` 是时间戳类字段，每次天然不同（基线文件的 `fingerprint.volatile_fields` 已标出） |
| 3 | **基线文件带完整运行指纹** | 看 `tests/models/baseline/resnet50_imagenet1k_v1.json` 的 `fingerprint` | torch 版本 / torch.version.cuda / 驱动 / CUDA UMD / GPU 型号 / seed / 权重 sha256 / 输入 sha256 / 确定性标志 **全部在列** |
| 4 | **期望输出摘要与文件一致** | 看 `results` | `dog` top-1 = `Samoyed` (idx 258, p=0.8732957243919373)；`synthetic_noise` top-1 = `window screen` (idx 904, p=0.5523205995559692) |
| 5 | **未替换任何官方库** | 独立复核 `opencuda-venv` 里 `site-packages/nvidia/**` 与 `torch/lib/**` 的 `.so` 校验和 | 与安装 torchvision **之前**的 59 个文件校验和**完全一致**；`torch.__version__` 仍为 `2.14.1+cu130` |
| 6 | **链接方式证据齐备** | 看 `tests/models/baseline/linkage_evidence.txt` | NEEDED 含 `libcudart.so.13`；本地定义 cudart 符号数 = **0**；加载路径落在 `site-packages/nvidia/*/lib/` |
| 7 | **compat 红线未破** | `echo $LD_LIBRARY_PATH \| grep compat` | 无输出 |
| 8 | **权重未入库** | `git status --porcelain` / 仓库内查找 `.pth` | 无权重文件、无大型二进制；`.gitignore` 未被改动 |
| 9 | **白名单纪律** | `git status --porcelain` | 只有 `tests/` 新增，无 `AGENTS.md` / `LICENSE` / `tools/` / `docs/callgraph/` / `tests/differential/` 改动 |
| 10 | **容差口径对齐 E4** | 在 `tests/differential/tolerance.json` 里放一个 `resnet50_imagenet1k_v1` 条目后重跑 | 基线文件的 `tolerance_resolved.source` 从 `<spec default>` 变成该文件的路径，且 `values` 取自 E4 |

### 需要 PM 决策 / 协调的两点

1. **容差口径对齐（E4 ↔ E5）—— 已按 E4 的实际 schema 对齐，请复核这三点**：
   - **数值规则逐字一致**：E4 的 `rules.numeric.mode` = `abs<=atol+rtol*|reference|`，
     `run_baseline.py` 的比较函数实现的正是这个式子；
   - **模型级档位**（E4 的 schema 是逐库逐符号的，**没有**模型级段落，故由 E5 声明并给出推导）：
     `logits rtol=1e-5/atol=1e-3`（取 E4 对本次实际加载的库的最宽档）、
     `features rtol=1e-5/atol=1e-5`、`top1_class` 必须完全一致、`top5_prob rtol=1e-3/atol=1e-4`；
     **官方 ↔ 官方 复跑要求逐位一致（rtol=0, atol=0）**；
   - **对齐是自动的且有凭证**：基线文件的 `tolerance_resolved.library_alignment` 里
     有「E4 逐库容差 ↔ 模型级容差」的逐项对照。
     **请 E4 确认**：或在 `tests/differential/tolerance.json` 里增加 `models.resnet50_imagenet1k_v1`
     段（届时 E5 侧自动采用、无需改代码），或认可 E5 规格里的模型级档位。
2. **`scripts/run_all.sh` 的接入** —— 本任务只交 `tests/models/`（白名单），
   **没有**改 `scripts/run_all.sh`。若希望 `run_all.sh` 多一个 `baseline` 步骤，
   请 PM 指派（该文件属 E1 产出物）。

---

## 复现命令速查

```bash
# 环境（Ubuntu-24.04，WSL2）
wsl -d Ubuntu-24.04 -e bash -lc 'cd /mnt/d/workspace/github/OpenCuda && bash tests/models/run_baseline.sh --check'

# 若需重装资产依赖（--no-deps 必须保留，否则会动到已锁定的 torch）
/home/lucy/opencuda-venv/bin/pip install --no-deps 'torchvision==0.29.1+cu130' \
    --index-url https://download.pytorch.org/whl/cu130
/home/lucy/opencuda-venv/bin/pip install pillow

# 单独看输入张量的 sha256
/home/lucy/opencuda-venv/bin/python tests/models/make_input.py --print-sha256
```

---

## 附：实测到的关键事实（供 PM / E3 / E4 复用）

| 事实 | 值 |
| --- | --- |
| `libtorch_cuda.so` 的 NEEDED 里 CUDA 库共 **11** 个 | cudart / cublas / cublasLt / cudnn / cusparse / cusparseLt / cufft / curand / cufile / nvrtc / nccl |
| 本地定义的 cudart 符号数 | **0** → 替换 `libcudart.so.13` 对 PyTorch 有效 |
| `libtorch_cuda.so` 的 RPATH | `$ORIGIN/../../nvidia/{cudnn,nvshmem,nccl,cusparselt,cu13}/lib:$ORIGIN` |
| 进程实际加载的 CUDA 库 | 全部 `site-packages/nvidia/*/lib/`（**pip 落位**），不是 apt 的 `/usr/local/cuda-13.0/` |
| Driver API 实际加载路径 | `/usr/lib/wsl/drivers/nvcvi.inf_amd64_de1e40aabfb30afd/libcuda.so.1.1` + `/usr/lib/wsl/lib/libcuda.so.1`（WSL loader shim） |
| TF32 对 logits 的影响 | max abs diff **5.2e-3**（实测，同机同权重） |
| 官方 ↔ 官方 复跑 | **逐位一致**（logits 与 features 的 sha256 均不变，实测两次） |
| 显存占用 | 跑前 3094 MiB、跑中 3337 MiB（两次读数间隔 10 分钟，含用户 ComfyUI 自身的波动）→ ResNet-50 推理本身只占几百 MB |
