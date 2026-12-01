# 版本矩阵 / Version Matrix

> 本文件记录 **OpenCuda ↔ CUDA Toolkit ↔ Driver ↔ 框架 ↔ CUDA-X 库** 的锁定组合。
>
> **只承诺锁定组合上的兼容性。** 矩阵外的组合仅做 best-effort，不保证可用。
> 每增加一个 CUDA 版本分支，本文件新增一节（见 `AGENTS.md` §10.1）。

## 使用说明

- 本文件与各分支的 `BASELINE.md`「当前分支基线」必须保持一致；两者冲突时以该分支的 `BASELINE.md` 为准，并同步修正本文件。
- **本文件在所有版本分支上内容一致**（共享文档）。"当前所在分支是哪一条基线"以该分支的 `BASELINE.md` 为准，本文件不重复标记。
- 「官方基线」= 未经 OpenCuda 改动的官方 CUDA 安装，用于差分测试的对照侧。
- 所有版本号一旦锁定即**不修改**；升级视为一次基线变更，需重跑回归并更新本文件。

**状态图例**：`🔒 已锁定` · `⬜ 待定` · `⚠️ 已知问题` · `❌ 不支持`

---

## CUDA 13.0（分支 `13_0`）

> **实测日期**：2026-12-01 · **实测环境**：WSL2 `Ubuntu-24.04` 发行版（Ubuntu 24.04.5 LTS，systemd 已开）
> / 宿主 Windows + RTX 4070 Laptop（Ada `sm_89`，8188 MiB）/ 驱动 617.14。
> **机器可读版本清单**：[`docs/versions/manifest.lock`](docs/versions/manifest.lock)。

| 维度 | 取值 | 状态 | 实测来源 |
| --- | --- | --- | --- |
| CUDA Toolkit | **13.0** —— apt 包 `cuda-toolkit-13-0` **13.0.3-1**；`nvcc` **release 13.0, V13.0.88**；前缀 `/usr/local/cuda-13.0` | 🔒 已锁定 | `dpkg -l cuda-toolkit-13-0` → `13.0.3-1`；`/usr/local/cuda-13.0/bin/nvcc --version` → `V13.0.88` |
| GPU 架构 | Turing（`sm_75`）起 —— CUDA 13.0 已移除 Maxwell / Pascal / Volta 的离线编译支持 | 🔒 已锁定 | CUDA 13.0 Release Notes（公开文档）；本机实测 `sm_89`（`nvidia-smi --query-gpu=compute_cap` → `8.9`） |
| 目标 GPU 架构（编译目标） | `sm_75`–`sm_120`（CUDA 13.0 支持区间）；实际验证目标见各分支 `BASELINE.md` | 🔒 已锁定 | 各分支 `BASELINE.md`「验证硬件」 |
| Driver | 宿主 Windows **617.14**（WSL 内 KMD 617.14 / CUDA UMD 13.4）—— **不修改** | 🔒 已锁定 | 宿主 `nvidia-smi` → `617.14`；WSL 内 `nvidia-smi` → `NVIDIA-SMI 615.78.02 / KMD Version: 617.14 / CUDA UMD Version: 13.4` |
| Python | **3.12.3**（24.04 系统自带，`python3-venv` 已装） | 🔒 已锁定 | `python3 --version` → `Python 3.12.3`；`python3 -m ensurepip --version` → `pip 24.0` |
| OS | **WSL2 · Ubuntu 24.04 LTS**（专用发行版 `Ubuntu-24.04`，`/etc/wsl.conf` 已开 `systemd=true`；宿主 Windows 仅作宿主） | 🔒 已锁定 | `cat /etc/os-release` → `Ubuntu 24.04.5 LTS`；`cat /etc/wsl.conf` → `[boot] systemd=true` |
| PyTorch | **2.14.1+cu130** | 🔒 已锁定 | `https://download.pytorch.org/whl/cu130/torch/` 索引存在 `torch-2.14.1%2Bcu130-cp312-cp312-linux_x86_64.whl`；wheel METADATA `Version: 2.14.1+cu130` |
| TensorFlow | **不纳入 CUDA 13.0 基线** —— TF 2.22.0 的 GPU 依赖**全部**为 `nvidia-*-cu12` 且约束 `cu12 < 13.0`，不支持 CUDA 13 | ❌ 不支持 | `https://pypi.org/pypi/tensorflow/2.22.0/json` 的 `requires_dist`：如 `nvidia-cublas-cu12<13.0,>=12.5.3.2`、`nvidia-cudnn-cu12<10.0,>=9.10.2.21`、`nvidia-nccl-cu12<3.0,>=2.30.7` |
| JAX | **不纳入 CUDA 13.0 基线** —— 虽有 `jax-cuda13-plugin` 0.12.1，但 XLA 会把底层 CUDA API 调用融合掉 → **调用图失真**，与本项目「调用图驱动」的方法论冲突 | ❌ 不支持 | PyPI `jax-cuda13-plugin` → 最新 `0.12.1`；XLA 融合行为见 `.harness/weekly_reports/2026-W49.md` §12.1 |
| cuBLAS / cuBLASLt | 随 CUDA 13.0 —— apt `libcublas-13-0` **13.1.1.3-1**；**框架侧实际加载 pip `nvidia-cublas` 13.1.1.3**（落位 `nvidia/cu13/lib/`） | 🔒 已锁定 | `dpkg -l libcublas-13-0` → `13.1.1.3-1`；torch METADATA `Requires-Dist: cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvjitlink,nvrtc,nvtx]==13.0.3` |
| cuDNN | **9.24.0.43** —— pip 包 `nvidia-cudnn-cu13==9.24.0.43`，提供 `libcudnn.so.9`（落位 `nvidia/cudnn/lib/`）；⚠️ apt 源在 `.cn` CDN 上缺失，故走 pip 包 | 🔒 已锁定 | torch METADATA `Requires-Dist: nvidia-cudnn-cu13==9.24.0.43`；`readelf -d libtorch_cuda.so` → `NEEDED libcudnn.so.9` |
| cuFFT | 随 CUDA 13.0 —— apt `libcufft-13-0` **12.0.0.61-1**；**框架侧实际加载 pip `nvidia-cufft` 12.0.0.61**（落位 `nvidia/cu13/lib/`） | 🔒 已锁定 | `dpkg -l libcufft-13-0` → `12.0.0.61-1`；torch METADATA（同上） |
| cuRAND | 随 CUDA 13.0 —— apt `libcurand-13-0` **10.4.0.35-1**；**框架侧实际加载 pip `nvidia-curand` 10.4.0.35**（落位 `nvidia/cu13/lib/`） | 🔒 已锁定 | `dpkg -l libcurand-13-0` → `10.4.0.35-1`；torch METADATA（同上） |
| cuSPARSE | 随 CUDA 13.0 —— apt `libcusparse-13-0` **12.6.3.3-1**；**框架侧实际加载 pip `nvidia-cusparse` 12.6.3.3**（落位 `nvidia/cu13/lib/`） | 🔒 已锁定 | `dpkg -l libcusparse-13-0` → `12.6.3.3-1`；torch METADATA（同上） |
| cuSOLVER | 随 CUDA 13.0 —— apt `libcusolver-13-0` **12.0.4.66-1**；**框架侧实际加载 pip `nvidia-cusolver` 12.0.4.66**（落位 `nvidia/cu13/lib/`） | 🔒 已锁定 | `dpkg -l libcusolver-13-0` → `12.0.4.66-1`；torch METADATA（同上） |
| NCCL | **2.30.7** —— pip 包 `nvidia-nccl-cu13==2.30.7`，提供 `libnccl.so.2`（落位 `nvidia/nccl/lib/`） | 🔒 已锁定 | torch METADATA `Requires-Dist: nvidia-nccl-cu13==2.30.7`；`readelf -d libtorch_cuda.so` → `NEEDED libnccl.so.2` |

> **版本严丝合缝**：torch 2.14.1+cu130 的依赖 `cuda-toolkit[...]==13.0.3` 与 apt 装的
> `cuda-toolkit-13-0` **13.0.3-1** 是**同一个 patch 版本** —— 框架与工具链不会跨版本。

### 官方 CUDA 库的真实落位（**pip 包**，不是 apt、不是镜像）

> 这是本项目「替换官方 `.so`」的**落点**事实 —— 改错地方，PyTorch 行为不会有任何变化。

`libtorch_cuda.so` 的 RPATH（实测）：

```text
RPATH: $ORIGIN/../../nvidia/cudnn/lib : $ORIGIN/../../nvidia/nvshmem/lib :
       $ORIGIN/../../nvidia/nccl/lib  : $ORIGIN/../../nvidia/cusparselt/lib :
       $ORIGIN/../../nvidia/cu13/lib  : $ORIGIN
```

其中 `$ORIGIN` = `<venv>/lib/python3.12/site-packages/torch/lib` → 因此：

| 落位 | 内容 | 可否替换 |
| --- | --- | --- |
| `<venv>/lib/python3.12/site-packages/nvidia/cu13/lib/` | `libcudart.so.13` `libcublas.so.13` `libcublasLt.so.13` `libcufft.so.12` `libcurand.so.10` `libcusparse.so.12` `libcusolver.so.12` `libcufile.so.0` `libnvrtc.so.13` `libnvjitlink.so.13` `libnvtx.so.13` `libcupti.so.13` | ✅ **可替换**（CUDA Runtime + CUDA-X） |
| `<venv>/lib/python3.12/site-packages/nvidia/cudnn/lib/` | `libcudnn.so.9` | ✅ **可替换**（cuDNN） |
| `<venv>/lib/python3.12/site-packages/nvidia/nccl/lib/` | `libnccl.so.2` | ✅ **可替换**（NCCL） |
| `<venv>/lib/python3.12/site-packages/nvidia/cusparselt/lib/` | `libcusparseLt.so.0` | ✅ **可替换**（cuSPARSELt） |
| `<venv>/lib/python3.12/site-packages/nvidia/nvshmem/lib/` | `libnvshmem.so` | ✅ **可替换** |
| `/usr/lib/wsl/lib/libcuda.so.1` | WSL loader shim（Compat 层） | ❌ **不可替换** |
| `/usr/lib/wsl/drivers/nvcvi.inf_amd64_*/` | 真实 Driver API + PTX JIT + GSP 固件 | ❌ **不可替换** |

> **锁定键**：`cuda_lib_source=pip:nvidia/cu13/lib`
> **替换面清单**：`replaceable_libdirs` · `replaceable_libraries` · `non_replaceable_libraries`
> （机器可读定义见 [`docs/versions/manifest.lock`](docs/versions/manifest.lock)）。

> ⚠️ **不是** `/usr/local/cuda-13.0/targets/x86_64-linux/lib/`（那是 apt 装的另一份拷贝），
> **也不是**容器镜像里的 —— PyTorch 按 RPATH 加载的是 pip 落位的那份。
> 机器可读定义见 [`docs/versions/manifest.lock`](docs/versions/manifest.lock) 的
> `replaceable_libdirs` / `replaceable_libraries` / `non_replaceable_libraries`。

#### pip 包与 apt 包是同一套 CUDA 13.0.3 构建（版本逐个对齐）

`cuda-toolkit==13.0.3` 是**纯 meta 包**（`py2.py3-none-any.whl`，0.0 MB），它把 granular 包拉进来，
全部装进 `nvidia/cu13/lib/`：

| pip 包 | 版本 | 对应 apt 包 | apt 版本 |
| --- | --- | --- | --- |
| `nvidia-cuda-runtime` | 13.0.96 | `cuda-cudart-13-0` | 13.0.96-1 |
| `nvidia-cublas` | 13.1.1.3 | `libcublas-13-0` | 13.1.1.3-1 |
| `nvidia-cufft` | 12.0.0.61 | `libcufft-13-0` | 12.0.0.61-1 |
| `nvidia-curand` | 10.4.0.35 | `libcurand-13-0` | 10.4.0.35-1 |
| `nvidia-cusolver` | 12.0.4.66 | `libcusolver-13-0` | 12.0.4.66-1 |
| `nvidia-cusparse` | 12.6.3.3 | `libcusparse-13-0` | 12.6.3.3-1 |
| `nvidia-cufile` | 1.15.1.6 | `libcufile-13-0` | 1.15.1.6-1 |
| `nvidia-cuda-cupti` | 13.0.85 | `cuda-cupti-13-0` | 13.0.85-1 |
| `nvidia-cuda-nvrtc` | 13.0.88 | `cuda-nvrtc-13-0` | 13.0.88-1 |
| `nvidia-nvjitlink` | ≥13.0.88 | `libnvjitlink-13-0` | 13.0.88-1 |
| `nvidia-nvtx` | 13.0.85 | `cuda-nvtx-13-0` | 13.0.85-1 |
| `nvidia-npp` | 13.0.1.2 | `libnpp-13-0` | 13.0.1.2-1 |
| `nvidia-nvjpeg` | 13.0.1.86 | `libnvjpeg-13-0` | 13.0.1.86-1 |

加上 torch 自己钉的：`nvidia-cudnn-cu13==9.24.0.43`、`nvidia-cusparselt-cu13==0.8.1`、
`nvidia-nccl-cu13==2.30.7`、`nvidia-nvshmem-cu13==3.4.5`。

### 本基线的复现方式

> 一键脚本：[`scripts/setup_env.sh`](scripts/setup_env.sh)（幂等，重复执行不报错、不重复下载）。
> 机器可读清单：[`docs/versions/manifest.lock`](docs/versions/manifest.lock)。
> 全流程入口：[`scripts/run_all.sh`](scripts/run_all.sh)。

```bash
# ① 进入专用的 Ubuntu-24.04 发行版（**不要**在日常用的 Ubuntu-26.04 里跑）
wsl -d Ubuntu-24.04 -e bash -lc 'cd /mnt/d/workspace/github/OpenCuda && ./scripts/setup_env.sh'

# ② 只跑三条红线断言，不安装任何东西（随时可自查）
./scripts/setup_env.sh --check

# ③ 跳过 PyTorch（只要工具链与 CUDA 13.0）
./scripts/setup_env.sh --skip-torch

# ④ 全流程：setup → 调用图采集 → 差分测试 → 覆盖率报告
./scripts/run_all.sh
```

脚本依次完成（每步都做了「已安装就跳过」的幂等判断）：

| 步骤 | 做什么 | 落点 |
| --- | --- | --- |
| 1 | apt 换国内源（`ubuntu.sources` 是 deb822 格式，改 `URIs`） | `https://mirrors.aliyun.com/ubuntu/`（实测 1.92 MB/s） |
| 2 | 基础工具链 `build-essential cmake ninja-build git curl wget unzip pkg-config python3-dev python3-pip python3-venv ca-certificates gnupg` | 系统 |
| 3 | Docker CE + `nvidia-container-toolkit`（走同一个 CUDA `ubuntu2404` 源，无需访问慢速 `nvidia.github.io`） | `mirrors.aliyun.com/docker-ce/linux/ubuntu`（`noble` / `stable`） |
| 4 | Docker 组权限：`sudo usermod -aG docker "$(id -un)"` | ⚠️ **必须写用户名**，不能写 `$USER`（`sudo` 会把 `$USER` 重置为 root） |
| 5 | CUDA 官方 apt 源：`cuda-keyring_1.1-1_all.deb` | `developer.download.nvidia.cn/.../ubuntu2404/x86_64/`（实测走中国 CDN，~2.2 MB/s） |
| 6 | `apt install cuda-toolkit-13-0 cuda-compat-13-0` | `/usr/local/cuda-13.0`（**只装这两个**，绝不含内核驱动包） |
| 7 | `CUDA_HOME` / `PATH` / `LD_LIBRARY_PATH` 写入 `~/.bashrc`（带标记块，重复执行不重复追加） | `~/.bashrc` |
| 8 | 建 venv + 装 PyTorch | `pip install torch==2.14.1+cu130 --index-url https://download.pytorch.org/whl/cu130` |
| 9 | **安装后核验**：打印「替换面清单」（要动 / 不能动的全部库）+ 跑四条红线断言 | 见上文「官方 CUDA 库的真实落位」 |

> **容器路径（B1 决策）**：Docker Hub 在本机不可达，`nvidia/cuda:13.0.3-devel-ubuntu24.04`（3973.7 MB）
> 拉不动 → **本地构建**镜像（`FROM ubuntu:24.04` + apt 装 `cuda-toolkit-13-0`，基础镜像仅 ~29.8 MB）；
> 差分测试按 `AGENTS.md` §8.3 走「WSL 内专用目录」隔离。

### 本基线的已知问题

| 现象 | 原因 | 应对 |
| --- | --- | --- |
| 拉不到 `nvidia/cuda:13.0-devel-ubuntu24.04` | 上游 `nvidia/cuda` 共 **2177 个标签**中**没有任何** `13.x-devel-*` 小版本别名；CUDA 13.0 只有 patch 级标签 `13.0.0`–`13.0.3`（实测 `GET /v2/nvidia/cuda/manifests/13.0-devel-ubuntu24.04` → **HTTP 404** `unknown tag`） | 用 patch 级标签 `nvidia/cuda:13.0.3-devel-ubuntu24.04`（实测 manifest HTTP 200，amd64 digest `sha256:7d56ebe2…f59119c`，14 层，压缩后 **3973.7 MB**），或**本地构建**镜像（`FROM ubuntu:24.04` + apt 装 `cuda-toolkit-13-0`） |
| Docker Hub 不可达（`registry-1.docker.io` / `auth.docker.io` 均超时） | 网络环境所限（实测 `GET registry-1.docker.io/v2/` → `000` 超时） | 已配 registry 镜像源 `https://docker.1ms.run`（token 流程通，`nvidia/cuda:13.0.3-base-ubuntu24.04` 与 `ubuntu:24.04` 的 manifest 均 HTTP 200）；**不要**为此改宿主网络 |
| 公共 registry 代理的 blob 带宽只有 ~564 KB/s | 代理限速（实测 8 MB range 请求：`docker.1ms.run` ≈ **564 KB/s**；另一公共代理 `docker.1panel.live` 仅 ≈ 93 KB/s） | 3.97 GB 的 CUDA 镜像按 564 KB/s 也要 ≈ 2 小时 → 不可接受，**优先本地构建**（基础镜像仅 29.8 MB） |
| cuDNN 的 apt 源取不到（`developer.download.nvidia.cn/compute/cudnn/repos/ubuntu2404/x86_64/` → **404 Not found**） | 中国 CDN 未同步 cuDNN 仓库（`.com` 被 301 到 `.cn`，`.cn` 无该目录） | **走 pip 包**：`nvidia-cudnn-cu13==9.24.0.43`（torch 2.14.1+cu130 依赖自带，提供 `libcudnn.so.9`）；M3 实现 cuDNN 时再单独评估 |
| `cuda-compat-13-0` 的 `compat/` 目录一旦进入库搜索路径就会让 CUDA 崩 | compat 里是**原生 Linux** `libcuda.so`（依赖真实内核模块），会盖掉 WSL 的 loader；WSL 侧真实 Driver API（`/usr/lib/wsl/drivers/nvcvi.inf_amd64_*/libcuda.so.1.1`，**762** 个 `cu*` 符号）是 compat 包（`libcuda.so.580.196.11`，**707** 个）的**严格超集** | **compat 目录不得出现在 `LD_LIBRARY_PATH` / `ld.so.conf*` 中**。`setup_env.sh` 内置断言②：`ldconfig -p` 里 `libcuda.so.1` 必须解析到 `/usr/lib/wsl/lib/` |
| `archive.ubuntu.com` 只有 ~100 KB/s | 未换国内 apt 源 | 把 `ubuntu.sources` 的 `URIs` 改为 `https://mirrors.aliyun.com/ubuntu/`（实测 1.92 MB/s） |
| NVIDIA 官方源跳转行为可能变化 | `developer.download.nvidia.com` 在本机 301 到 `.cn` | `setup_env.sh` 里**不硬编码**跳转后的主机名，只用原始 URL 让 apt 自己跟随；keyring 的 deb 直接取 `.cn` CDN 地址（实测 ~2.2 MB/s） |

---

## 分支总览

| CUDA 版本 | 分支 | 状态 |
| --- | --- | --- |
| 13.0 | `13_0` | 🟢 已建立 |

> 新增版本分支时同步更新本表，并在上方新增一节（格式与「CUDA 13.0」一致）。

---

## 相关文档

- `README.md` §3.5 版本锁定
- `AGENTS.md` §10.1 分支模型
- `BASELINE.md` 当前分支基线
- `docs/versions/manifest.lock` 机器可读的版本锁定清单
- `scripts/setup_env.sh` 环境复现脚本（幂等）
- `docs/callgraph/coverage.csv` 覆盖率矩阵
