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
| **CUDA Toolkit 基线** | **13.0（锁定）** —— 已装：`cuda-toolkit-13-0` 13.0.3-1（`nvcc` release **13.0, V13.0.88**，前缀 `/usr/local/cuda-13.0`），位于 **WSL 虚拟机内** |
| **宿主 OS** | Windows —— **仅作宿主**，不参与构建与测试 |
| **主开发/测试环境** | **WSL2 · Ubuntu 24.04 LTS（OpenCuda 专用，新建）** —— CUDA 13.0 的 apt 源与此版本严格对应 |
| **宿主发行版** | `Ubuntu-26.04`（用户的日常环境，含 ComfyUI / 1Panel）—— **OpenCuda 不得改动它** |
| **资源** | 16 vCPU / 15 GB RAM / 根分区 1007 GB（可用 955 GB，24.04 实例实测值） |
| **GPU（WSL 透传）** | RTX 4070 Laptop，Ada `sm_89`，8188 MiB，驱动 **617.14**（WSL 内 `nvidia-smi`：KMD 617.14 / CUDA UMD 13.4 → 可向下兼容运行 CUDA 13.0 运行时） |
| **工具链** | **gcc / g++ 13.3.0**（24.04 默认 `4:13.2.0-7ubuntu1`，实际装到 13.3.0）—— 统一 gcc 工具链（"万物皆可gcc"）。CUDA 13.0 的 nvcc 支持到 GCC 14 → **无需降级 gcc** |
| **构建系统** | ✅ **已装**（2026-W49 当晚）：cmake **3.28.3** · ninja **1.11.1** · make（build-essential 自带） |
| **容器** | 24.04 内：Docker **待装**（将用 aliyun 的 docker-ce）+ nvidia-container-toolkit **待装**（将用 CUDA 官方源的 `1.20.2-1`）。<br>26.04 内已有 docker-ce 29.7.2 + toolkit 1.20.1（**仅作安装参考，不改动**） |
| **Python** | 24.04 系统自带 **3.12.3**（`python3-pip` 待装）；26.04 为 3.14.4。框架版本 M0 锁定 |
| **GPU 架构下限** | Turing（`sm_75`）起 —— CUDA 13.0 已移除 Maxwell / Pascal / Volta 的离线编译支持 |
| **Driver** | 与 CUDA 13.0 匹配的官方版本，**不修改**；已装 **617.14** |
| **PyTorch / TensorFlow / JAX** | **PyTorch 2.14.1+cu130**（唯一 CUDA 13.0 兼容项）。TF 2.22 依赖全为 `nvidia-*-cu12` → 不支持 CUDA 13；JAX 0.12.1 有 `jax-cuda13-plugin` 但 XLA 融合会掩盖底层调用 → 调用图失真，故排除。M0 写入 `VERSIONS.md` manifest |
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
| 1 | **新建 Ubuntu 24.04 发行版** | ✅ **已完成**（2026-W49 盘点确认）：`Ubuntu-24.04` 24.04.5 LTS 已安装并在运行，用户 **`lucy`**（在 `sudo` 组） | 无需再装。**建议不改默认发行版** —— 默认仍是 `Ubuntu-26.04`（用户的日常环境，含 ComfyUI / 1Panel），统一用 `wsl -d Ubuntu-24.04` 显式指定即可 |
| 2 | **Docker 权限** | ✅ **已解决**（2026-W49 当晚）：`docker` 组原本存在但**成员为空**，用户 `lucy` 无权访问 `/var/run/docker.sock` | 根因：`sudo usermod -aG docker $USER` —— `sudo` 会把 `$USER` 重置为 root；且第三方一键脚本（`linuxmirrors.cn/docker.sh`）只建组不加人。修法：`sudo usermod -aG docker lucy`（**写用户名，不要用 `$USER`**），然后**退出并重进** WSL 让组关系生效；**不要**用 `sudo docker` 代替 |
| 3 | **Docker + nvidia-container-toolkit** | ✅ **已完成**（2026-W49 当晚）：docker-ce **29.10.1**（daemon `active` + `enabled`，systemd 已开）；nvidia-container-toolkit **1.20.2**，`nvidia-container-runtime` 已注册进 `/etc/docker/daemon.json` | 无需再装。registry 镜像源已配 `https://docker.1ms.run`（实测 token 流程通，`nvidia/cuda:13.0.3-base-ubuntu24.04` 与 `ubuntu:24.04` 的 manifest 均 HTTP 200） |
| 4 | **cmake / ninja** | ✅ **已完成**（2026-W49 当晚）：gcc **13.3.0** / cmake **3.28.3** / ninja **1.11.1** / Python **3.12.3** | 无需再装。gcc 13.3 在 CUDA 13.0 nvcc 的支持范围（GCC ≤ 14）内 ✅ |
| 5 | **安装 CUDA 13.0** | ✅ **已完成**（2026-W49 当晚）：`cuda-toolkit-13-0` 13.0.3-1 + `cuda-compat-13-0` 580.196.11-1ubuntu1，共 **102 个包 / 3406 MB 下载 / 7027 MB 安装**，耗时 29 min（1951 kB/s） | 无需再装。`nvcc` → **release 13.0, V13.0.88**；前缀 `/usr/local/cuda-13.0`，`/usr/local/cuda` → `/etc/alternatives/cuda`。**驱动红线已核验干净**（无 `nvidia-open` / `nvidia-dkms` / `cuda-drivers` / `nvidia-driver`） |
| 6 | **gcc 与 CUDA 的版本兼容** | ✅ **已排除风险**：24.04 默认 gcc 为 `4:13.2.0-7ubuntu1`，CUDA 13.0 的 nvcc 支持到 GCC 14 | 无需降级 gcc。容器内 gcc 由镜像自带 |
| 7 | **构建目录位置** | 仓库在 `/mnt/d/...`（9p） | 构建目录放 WSL 本地 ext4（`~/opencuda-build`），否则编译会被小文件 I/O 拖死 |
| 8 | **WSL 代理** | 宿主 localhost 代理**未镜像**进 WSL（每次进 WSL 都有该警告） | WSL 内 `pip`/`apt`/`docker pull` 一律走国内镜像源；**不要**配 `127.0.0.1` 代理。实测直连可用，**不构成阻塞** |
| 9 | **apt 换国内源**（新增） | 官方 `archive.ubuntu.com` 实测仅 **100 KB/s**；aliyun **1.92 MB/s**、ustc 1.63 MB/s、tuna 0.79 MB/s | 改 `/etc/apt/sources.list.d/ubuntu.sources` 的 `URIs` 为 `https://mirrors.aliyun.com/ubuntu/` |
| 10 | **Docker Hub 不可达**（新增，2026-W49） | `registry-1.docker.io` 与 `auth.docker.io` 均超时 | **已缓解**：registry 镜像源 `https://docker.1ms.run` 可用（token 流程通，manifest 200，blob ~564 KB/s）；`nvidia/cuda:13.0.3-base-ubuntu24.04` 仅 142 MB（可拉），但 `13.0.3-devel`（3.97 GB）仍偏慢 → **推荐本地构建**（`FROM ubuntu:24.04` + apt 装 CUDA 13.0，基础镜像仅 29.8 MB）；差分测试按 AGENTS.md §8.3 走「WSL 内专用目录」隔离 |
| 11 | **cuDNN apt 源缺失**（新增，2026-W49，M3 风险） | `developer.download.nvidia.com/compute/cudnn/repos/ubuntu2404/x86_64/` 被 301 到 `.cn`，而 `.cn` **无** cuDNN 目录（404 `Not found`） | M0 用**框架 wheel 自带的 cuDNN** 绕开；M3 再单独评估（`nvidia/cuda:*-cudnn-devel-*` 镜像亦含 cuDNN） |

> **注意**：需要 `sudo` 的步骤**必须由人类执行**（WSL 内无免密 sudo），PM 只能把命令写进周报的「需要你处理」。

### CUDA 13.0 的安装形态（两条路径，择一）

> **红线：绝不在 WSL 内安装 NVIDIA 内核驱动。** WSL2 的 GPU 驱动由宿主 Windows 提供。
>
> **2026-W49 实测更正（依据 NVIDIA `ubuntu2404` 源的 `Packages.gz` 全量依赖图）**：
> `cuda-toolkit-13-0`（13.0.3-1）的**依赖闭包共 61 个包，不含** `nvidia-open` / `cuda-drivers*` /
> `nvidia-driver*` / `nvidia-dkms*` —— 它**本身是驱动无关的，可以安全安装**。
> 真正会拉内核驱动的是 **`cuda` 元包**：从 `cuda 12.6.0-1` 到 `cuda 13.3.1-1` 的**每一个版本**都依赖
> `nvidia-open`（13.0.3 版为 `nvidia-open >= 580.126.20`），而 `cuda 13.4+` 则已改指向 `cuda-13-4`/`cuda-13-5`
> —— 也就是说 `cuda` 元包**既危险又会版本漂移**。
>
> **禁止安装：`cuda`、`cuda-drivers-*`、`cuda-driver-*`、`nvidia-driver-*`、`nvidia-open-*`、`nvidia-dkms-*`。**
> **允许安装：`cuda-toolkit-13-0`（实测驱动无关）、`cuda-compat-13-0`（无任何 Depends，仅用户态 libcuda）。**

| 路径 | 做法 | 优点 | 代价 |
| --- | --- | --- | --- |
| **A. 容器** | **用官方镜像** `nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04`（**只存在 patch 级标签**，无 `13.0-devel-*` 小版本别名），`docker run --gpus all` | 版本精确且**原封不动**（cuDNN 9.x / CUPTI / Nsight / nvcc 全带）；**镜像里没有内核驱动**（驱动永远在宿主）；与 apt 的 13.0.3-1、pip 的 `cuda-toolkit==13.0.3` 三方版本对齐 | 需走国内 registry 代理（Docker Hub 直连超时）；实测 **2.19 MB/s → 4325 MB ≈ 33 分钟**，一次性投入后由 dockerd 缓存复用。<br>⚠️ **容器不承担「给框架提供 CUDA」** —— PyTorch 的 RPATH 指向 pip 包的 `nvidia/cu13/lib/`（见下「CUDA 库的三种等价载体」） |
| **B. WSL 原生（推荐）** | 加 NVIDIA 的 **`ubuntu2404`** apt 源（与 24.04 发行版**严格对应**，依赖无版本冲突），直接 `sudo apt install -y cuda-toolkit-13-0`（**驱动无关，可安全安装**）；若需用户态 `libcuda` 再加 `cuda-compat-13-0`（**仅用户态库、无内核模块**，正是 WSL2 的正确做法） | WSL 里直接有 `nvcc`，迭代编译最快；无容器启动开销；**因为发行版就是 24.04，apt 依赖完美匹配**；**一次安装即得到完整 CUDA-X**（cuBLAS / cuFFT / cuRAND / cuSolver / cuSPARSE） | NVIDIA 官方源在本机 **301 跳转到 `developer.download.nvidia.cn`（中国 CDN）**，实测 **2.2 MB/s** → 3.5 GB ≈ **27 分钟**（不是原估的 60 分钟） |

> **注意**：`cuda-toolkit-13-0` 只存在于 NVIDIA 的 **`ubuntu2404`** 源（`ubuntu2604` 源里没有 13-0，只有 13-2 等后续版本）—— 这也正是选用 `Ubuntu-24.04` 发行版的原因。
> CUDA 13.0 的**安装前缀实测为 `/usr/local/cuda-13.0/`**（`/usr/local/cuda` 为其符号链接）。
> 同一个 `ubuntu2404` 源里还有 **`nvidia-container-toolkit`（最高 `1.20.2-1`）** → 装 container-toolkit **不必**访问慢速的 `nvidia.github.io`（实测 192 KB/s）。
> 两条路径可叠加：容器用于隔离的差分测试，原生安装用于日常快速编译迭代。

### CUDA 库的三种等价载体（2026-12-01 实测）

同一套 **CUDA 13.0.3** 构建有三条分发渠道，**二进制同源、版本逐个对齐**：

| 载体 | 落位 | 谁在用 |
| --- | --- | --- |
| **apt** | `/usr/local/cuda-13.0/targets/x86_64-linux/lib/` | 我们自己编译的 CUDA 程序 |
| **pip** | `<venv>/lib/python3.12/site-packages/nvidia/cu13/lib/` | **PyTorch 实际加载的就是这里**（`libtorch_cuda.so` 的 RPATH 指向 `$ORIGIN/../../nvidia/cu13/lib`） |
| **官方镜像** | `/usr/local/cuda-13.0/`（容器内） | 容器里的编译与隔离对照 |

版本对应（pip ↔ apt）：

```text
nvidia-cuda-runtime 13.0.96  ≡ cuda-cudart-13-0  13.0.96-1
nvidia-cublas        13.1.1.3 ≡ libcublas-13-0    13.1.1.3-1
nvidia-cufft         12.0.0.61≡ libcufft-13-0     12.0.0.61-1
nvidia-curand        10.4.0.35≡ libcurand-13-0    10.4.0.35-1
nvidia-cusolver      12.0.4.66≡ libcusolver-13-0  12.0.4.66-1
nvidia-cusparse      12.6.3.3 ≡ libcusparse-13-0  12.6.3.3-1
nvidia-cufile        1.15.1.6 ≡ libcufile-13-0    1.15.1.6-1
nvidia-cuda-cupti    13.0.85  ≡ cuda-cupti-13-0   13.0.85-1
nvidia-cuda-nvrtc    13.0.88  ≡ cuda-nvrtc-13-0   13.0.88-1
```

> **「官方基线」的选型因此不是问题** —— 三者等价；但**替换必须作用在 pip 落位**上，
> 否则对 PyTorch 无效（这正是 `AGENTS.md` §5.3 转发层的前提）。
> `cuda-toolkit==13.0.3` 本身是纯 meta 包（0.0 MB），只负责把上表的 granular 包拉进来。

## 本分支的近期目标（M0 验收）

M0 的 5 项验收对应 [AGENTS.md §1.13](#113-非开发者型-sub-agent-清单) 的 5 个非开发者型 Sub Agent：

| # | 验收项 | 状态 | 关键证据 |
| --- | --- | --- | --- |
| 1 | **[E1]** `VERSIONS.md` 写死上述版本组合，并给出可复现的获取方式 | ✅ | CUDA 13.0 小节无「待定」残留，每行带实测来源；`scripts/setup_env.sh` 幂等（8 步 + 4 条红线断言） |
| 2 | **[E2]** 提供容器镜像与一键脚本 | ✅ | `docker/Dockerfile.cuda13.0`（基础镜像 `nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04`）+ `scripts/run_container.sh`；`--check` exit=0，三条红线全绿 |
| 3 | **[E3]** 打通调用图采集，产出首个 `coverage.csv` | ✅ | `tools/callgraph/`（LD_PRELOAD 拦截器，2098 个符号）+ `tools/coverage/gen_coverage.py`；矩阵 59 行，表头与 AGENTS.md §4.2 的 12 列逐字符一致，calls **59/59** 可从 JSON 复算 |
| 4 | **[E4]** 打通差分测试框架，至少覆盖一个 `libcudart` 符号 | ✅ | `tests/differential/`：13 个 libcudart 符号 / 17 用例 / 6 失败用例 / 34 判定项；替换-还原-校验三件套；官方 `.so` 逐字节还原 |
| 5 | **[E5]** 官方基线可复现 | ✅ | `tests/models/`：ResNet-50 推理在官方 CUDA 13.0 上 logits 与 features **逐位一致**，top-1 = `Samoyed`（与 PyTorch 官方文档一致） |

> **M0 已于 2026-12-01 结项。** 首个覆盖率矩阵的读数：总行数 59、覆盖率 0%、转发率 0%、
> **关键路径未覆盖率 = 8**（`priority=P0` 且 `status≠implemented` 的 `libcudart` 核心符号）。
> 这 8 个 P0 即 **M1（转发层 + `libcudart` 最小集）** 的第一批实现目标。
> 详见 `.harness/weekly_reports/2026-W49.md` §17。

## 边界提醒

- 本分支的所有兼容性声明**仅对上述锁定组合成立**；矩阵外组合只做 best-effort；
- 与其他版本分支的差异只应在**版本相关层**（API 差异、cuDNN/NCCL 版本、Driver 要求）；
- **共享规范以 `main` 为准**，本分支不得单独修改 `AGENTS.md` 等共享文档。
