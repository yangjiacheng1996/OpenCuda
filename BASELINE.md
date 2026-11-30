# 当前分支基线 · 13_0

> 本文件记录**本分支**的版本事实：CUDA 版本、GPU 架构、Driver、框架与 CUDA-X 库版本，
> 以及**本分支的构建环境与验证硬件**。
>
> - **一份分支一份 `BASELINE.md`** —— 文件名在所有分支上相同，靠所在分支区分。
> - 本文件是 `AGENTS.md` §13 指向的唯一分支特定文档；`AGENTS.md` 本身在所有分支上完全一致。
> - 全部版本分支的横向矩阵见 [`VERSIONS.md`](VERSIONS.md)。

## 基线表

| 维度 | 取值 |
| --- | --- |
| **分支** | `13_0` |
| **CUDA Toolkit 基线** | **13.0（锁定）** —— 装在 **WSL 虚拟机内**（容器镜像自带，或逐个装 toolkit 组件包） |
| **宿主 OS** | Windows —— **仅作宿主**，不参与构建与测试 |
| **主开发/测试环境** | **WSL2 · Ubuntu 24.04 LTS（OpenCuda 专用，新建）** —— CUDA 13.0 的 apt 源与此版本严格对应 |
| **宿主发行版** | `Ubuntu-26.04`（用户的日常环境，含 ComfyUI / 1Panel）—— **OpenCuda 不得改动它** |
| **资源** | 16 vCPU / 15 GB RAM / 根分区剩余 909 GB（宿主 26.04 实测值；24.04 实例以其自身为准） |
| **GPU（WSL 透传）** | RTX 4070 Laptop，Ada `sm_89`，8188 MiB，驱动 **617.14** |
| **工具链** | **gcc / g++ 15.2.0** —— 统一 gcc 工具链（"万物皆可gcc"） |
| **构建系统** | cmake **待装** · make 4.4.1 · ninja **待装** |
| **容器** | Docker 29.7.2 + nvidia-container-toolkit 1.20.1；国内镜像源已配 |
| **Python** | 3.14.4 / pip 25.1.1（框架版本 M0 锁定） |
| **GPU 架构下限** | Turing（`sm_75`）起 —— CUDA 13.0 已移除 Maxwell / Pascal / Volta 的离线编译支持 |
| **Driver** | 与 CUDA 13.0 匹配的官方版本，**不修改**；已装 **617.14** |
| **PyTorch / TensorFlow / JAX** | M0 确定具体版本，写入 `VERSIONS.md` manifest |
| **cuDNN / NCCL / cuBLAS 等** | M0 确定具体版本，写入 manifest |
| **当前里程碑** | **M0**（环境与基线）—— 尚无稳定代码 |
| **当前覆盖率** | 无调用图数据，`coverage.csv` 待 M0 采集后生成 |

### 为什么锁定 CUDA 13.0

1. **ComfyUI 采用 13.0** —— 同机同驱动下已有一套跑通的 CUDA 13.0 生态，出问题时可直接对照排查；
2. **13.x 的第一个大版本** —— 大版本的首个版本是 NVIDIA 特性最集中、文档最全、第三方库适配最充分的一版，适合作为兼容基线；
3. **13.2 不采用** —— 宿主 Windows 上恰好装的是 13.2，但它是 13.x 的后续版本；**基线跟"首个大版本"对齐，而不是跟机器上碰巧装着的版本对齐**。

### 工具链宪法

继承 cpp 项目宪法（v1.4.0 §V）：

- **统一 gcc 工具链**（"万物皆可gcc"）—— 本项目全部构建在 **WSL + gcc** 下进行；
- **禁用 MinGW-w64**（ABI 与 MSVC 不兼容，产物无法与 MSVC 侧链接）；
- **MSVC 仅**在必须适配 Windows 原生 ABI 的少数场景使用 —— 本项目当前**没有**这种场景。

> Windows 宿主上已装的 **CUDA 13.2 不参与**本分支的任何构建与验证；CUDA 13.0 以容器内 toolkit 为准。

## 验证硬件

| 角色 | 硬件 | 架构 | 显存 | 可用性 |
| --- | --- | --- | --- | --- |
| **主验证机** | 七彩虹 MEOW R16 笔记本 / AMD Ryzen 9 7840HX<br>运行于 WSL2 Ubuntu 26.04.1 | **Ada Lovelace `sm_89`**<br>（RTX 4070 Laptop） | 8 GB | **常驻可用** —— M0–M4 全部主验证在此进行 |
| **次验证机** | 家庭主机<br>GPU：NVIDIA RTX 3090 | **Ampere `sm_86`** | 24 GB | **机会性** —— 需与 ComfyUI 生成任务错峰，**不进 CI** |

**目标 GPU 架构（编译目标）**：`sm_89`（主）+ `sm_86`（次，用于架构可移植性验证）；发布建议扩至 `sm_80` 起（含 `sm_90` / `sm_120`）。

### 为什么主验证机选 RTX 40 系而不是 30 系

1. **FP8 张量核**：CUDA 13.0 Release Notes 明确 *"Added support for f8E4M3FN and f8E5M2 types on Ada (sm_89)"*。
   Ada 原生具备 FP8（e4m3 / e5m2）张量核能力，**Ampere（`sm_80` / `sm_86`）没有**。
   这直接决定了 M2（cuBLAS GEMM）与 M4（Transformer 算子）能触及的 dtype 上限。
2. **CUDA 13.0 适配路径更新**：CUDA 13.0 的架构下限为 `sm_75`，`sm_86` 与 `sm_89` 均完整支持；
   而 Ada 是 CUDA 13.x 一手优化与 cuBLAS / cuDNN 内核优先覆盖的新架构，调试与差分基线更贴近当前生态。
3. **框架侧覆盖**：PyTorch 2.8+ 官方 wheel 覆盖 `sm_70/75/80/86/89/90/100/120`，`sm_89` 在列。

### 显存约束（影响 M4 规模）

主验证机仅 **8 GB 显存**：

- **M0–M3 不受影响** —— `libcudart` / cuBLAS GEMM / cuDNN Conv 的全部差分测试在此完成；
- **M4（小 LLM 推理）受限** —— 8 GB 可跑 BERT-base 与 1.5B 级模型；7B 级模型需 **4bit 量化**（约 3.5–4.5 GB）方可容纳，`fp16`（约 14 GB）放不下；
- **应对**：优先用量化模型做 M4 验收；需要更大模型时用次验证机 RTX 3090（24 GB），但需人工协调 ComfyUI 错峰，**不得写进 CI**。

### 次验证机（RTX 3090）的定位

- **架构可移植性验证**：`sm_86` 与主机的 `sm_89` 跨架构，可证明实现没有把架构特性硬编码；
- **大显存场景**：24 GB 用于 M4 需要 fp16 的更大模型；
- **约束**：ComfyUI 占用期间不可用 → **机会性资源，禁止进 CI**，结论需注明验证机器与时间。

## M0 已识别的环境待办

> 全部待办**只在专用的 `Ubuntu-24.04` 发行版内**进行；用户的 `Ubuntu-26.04` 不动。

| # | 事项 | 现状 | 需要做什么 |
| --- | --- | --- | --- |
| 1 | **新建 Ubuntu 24.04 发行版** | 只有 `Ubuntu-26.04` | `wsl --install -d Ubuntu-24.04`（Windows 侧执行，需管理员）<br>装好后设用户名/密码，再 `wsl --set-default Ubuntu-24.04` |
| 2 | **Docker 权限** | 用户 `andy` **不在 `docker` 组** → `/var/run/docker.sock` 拒绝访问 | 在 24.04 内 `sudo usermod -aG docker $USER` + 重启该发行版；**不要**用 `sudo docker` 代替 |
| 3 | **Docker + nvidia-container-toolkit** | 仅 26.04 发行版里有 | 在 24.04 内按 NVIDIA 官方文档装 docker-ce 与 nvidia-container-toolkit |
| 4 | **cmake / ninja** | 均**未安装** | 24.04 内 `apt install cmake ninja-build` |
| 5 | **安装 CUDA 13.0** | 24.04 内**无 CUDA**（预期） | 两条路径见下方「CUDA 13.0 的安装形态」；**绝不可在 WSL 内装驱动** |
| 6 | **gcc 与 CUDA 的版本兼容** | 24.04 默认 gcc 13.x | 容器内 gcc 由镜像自带；原生安装时若报 "unsupported GNU version"，装较旧 gcc 或改走容器 |
| 7 | **构建目录位置** | 仓库在 `/mnt/d/...`（9p） | 构建目录放 WSL 本地 ext4（`~/opencuda-build`），否则编译会被小文件 I/O 拖死 |
| 8 | **WSL 代理** | 宿主 localhost 代理**未镜像**进 WSL | WSL 内 `pip`/`apt`/`docker pull` 一律走国内镜像源；**不要**配 `127.0.0.1` 代理 |

> **注意**：需要 `sudo` 的步骤**必须由人类执行**（WSL 内无免密 sudo），PM 只能把命令写进周报的「需要你处理」。

### CUDA 13.0 的安装形态（两条路径，择一）

> **红线：绝不在 WSL 内安装 NVIDIA 内核驱动。** WSL2 的 GPU 驱动由宿主 Windows 提供；
> apt 的 `cuda-toolkit-13-0` 元包依赖 `nvidia-open (>= 580.82.07)`（内核驱动），
> 装它会与宿主驱动冲突。**不要**装 `cuda-13-0` / `cuda-drivers-13-0` / `nvidia-dkms`。

| 路径 | 做法 | 优点 | 代价 |
| --- | --- | --- | --- |
| **A. 容器（推荐）** | 拉 `nvidia/cuda:13.0-devel-ubuntu24.04`，用 `docker run --gpus all` | 版本精确（就是 13.0）；自带匹配的 gcc；**替换官方 CUDA 只在容器内做**，天然满足 §1.8 的还原红线；镜像走国内 docker 镜像源 | 需先完成待办 #2 #3（docker 组 + container-toolkit） |
| **B. WSL 原生** | 加 NVIDIA 的 **`ubuntu2404`** apt 源（与 24.04 发行版**严格对应**，依赖无版本冲突），**逐个**安装 toolkit 组件包（`cuda-nvcc-13-0` `cuda-cudart-13-0` `cuda-crt-13-0` `cuda-cccl-13-0` `cuda-nvtx-13-0` `cuda-profiler-api-13-0` `cuda-command-line-tools-13-0` `libcublas-dev-13-0` `libcufft-dev-13-0` `libcurand-dev-13-0` `libcusolver-dev-13-0` `libcusparse-dev-13-0`）；若需用户态 `libcuda` 再加 `cuda-compat-13-0`（**仅用户态库、无内核模块**，正是 WSL2 的正确做法） | WSL 里直接有 `nvcc`，迭代编译最快；无容器启动开销；**因为发行版就是 24.04，apt 依赖完美匹配** | **无国内 CUDA 镜像**（aliyun / ustc / sjtu 全 404），只能从 NVIDIA 直连，约 **1 MB/s → 3.57 GB ≈ 60 分钟** |

> **注意**：`cuda-toolkit-13-0` 只存在于 NVIDIA 的 **`ubuntu2404`** 源（`ubuntu2604` 源里没有 13-0，只有 13-2 等后续版本）—— 这也正是选用 `Ubuntu-24.04` 发行版的原因。
> 两条路径可叠加：容器用于隔离的差分测试，原生安装用于日常快速编译迭代。

## 本分支的近期目标（M0 验收）

M0 的 5 项验收对应 [AGENTS.md §1.13](#113-非开发者型-sub-agent-清单) 的 5 个非开发者型 Sub Agent：

1. **[E1]** `VERSIONS.md` 写死上述版本组合，并给出可复现的获取方式；
2. **[E2]** 提供容器镜像（`docker/Dockerfile.cuda13.0`）与一键脚本（`scripts/setup_env.sh`、`scripts/run_all.sh`）；
3. **[E3]** 打通调用图采集（`tools/callgraph/`），产出首个 `coverage.csv`；
4. **[E4]** 打通差分测试框架（`tests/differential/`），至少覆盖一个 `libcudart` 符号；
5. **[E5]** 官方基线可复现：选定模型在**官方 CUDA 13.0** 上跑通并留下基线输出。

## 边界提醒

- 本分支的所有兼容性声明**仅对上述锁定组合成立**；矩阵外组合只做 best-effort；
- 与其他版本分支的差异只应在**版本相关层**（API 差异、cuDNN/NCCL 版本、Driver 要求）；
- **共享规范以 `main` 为准**，本分支不得单独修改 `AGENTS.md` 等共享文档。
