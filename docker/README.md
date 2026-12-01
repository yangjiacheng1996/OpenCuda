# OpenCuda 容器镜像（CUDA 13.0 · 分支 `13_0`）

> 产出方：**E2 · 容器化 Agent**（`AGENTS.md` §1.13）。
> 镜像定义：[`Dockerfile.cuda13.0`](Dockerfile.cuda13.0) · 一键入口：[`../scripts/run_container.sh`](../scripts/run_container.sh)

---

## 0. 一句话

> **容器镜像 ≠ 框架跑官方 CUDA 的地方。**
>
> 这个镜像承担的是 **① 我们自己 CUDA 程序的编译/运行环境** 和
> **②「官方基线」侧的隔离对照**；**框架仍然在宿主 venv 里跑、用 pip 包的官方 CUDA 库**。

---

## 1. 用途边界（最容易被误解的地方）

实测（2026-W49 §12.2 / §13.2）：

```text
$ readelf -d libtorch_cuda.so | grep RPATH
RPATH: $ORIGIN/../../nvidia/cudnn/lib : $ORIGIN/../../nvidia/nvshmem/lib :
       $ORIGIN/../../nvidia/nccl/lib : $ORIGIN/../../nvidia/cusparselt/lib :
       $ORIGIN/../../nvidia/cu13/lib : $ORIGIN
```

`$ORIGIN` = `<venv>/lib/python3.12/site-packages/torch/lib`，于是：

```text
<venv>/.../site-packages/nvidia/cu13/lib/       ← PyTorch 真正加载的官方 CUDA 库
<venv>/.../site-packages/nvidia/cudnn/lib/       ← libcudnn.so.9
<venv>/.../site-packages/nvidia/nccl/lib/        ← libnccl.so.2
<venv>/.../site-packages/nvidia/cusparselt/lib/  ← libcusparseLt.so.0
```

**既不是** apt 的 `/usr/local/cuda-13.0/targets/x86_64-linux/lib/`，
**也不是本镜像里的** `/usr/local/cuda/targets/x86_64-linux/lib/`。

框架在宿主 venv 里跑、用 pip 包的库；本镜像承担两个职责：

| # | 职责 | 具体内容 |
| --- | --- | --- |
| ① | **我们自己的 CUDA 程序** | M1 的自研 kernel、差分探针、E3 的调用图采集工具的**编译 + 运行**环境（nvcc / CUDA-X / CUPTI / Nsight / cuDNN 9.x 全在镜像里） |
| ② | **「官方基线」侧的隔离对照** | 干净官方 CUDA 13.0 环境 **vs** 替换后的 OpenCuda —— 替换只发生在容器内 / WSL 内专用目录，永远不碰 Windows 宿主与 WSL 系统库（`AGENTS.md` §1.8） |

> **推论**：要验证「框架跑在 OpenCuda 上」，要动的是 **venv 里的 pip 库**（E4 的替换/还原工具负责）；
> 要验证「我们自己写的 `.so` 行为对不对」，才用本镜像。
> 两者**不要混为一谈** —— 否则会得出「替换了镜像里的库但框架毫无变化」这种错误结论。

---

## 2. 三条红线

| # | 红线 | 原因 | 落地方式 |
| --- | --- | --- | --- |
| **R1** | 镜像内**不得存在** NVIDIA 内核驱动包（`nvidia-open` / `nvidia-dkms` / `nvidia-driver` / `cuda-drivers` / `cuda-driver`） | WSL 的驱动由宿主 Windows 提供；容器靠 `nvidia-container-runtime` 注入宿主驱动 | Dockerfile 里是**构建期硬断言**（违反即构建失败）；`opencuda-check-driver` 运行期再查一次 |
| **R2** | `/usr/local/cuda/compat`（→ `/usr/local/cuda-13.0/compat`）**绝不能**进 `LD_LIBRARY_PATH` / `ld.so.conf`（同理：`/usr/local/cuda/lib64/stubs` 里的 `libcuda.so` 只是链接桩，也绝不能上路径） | compat 里的 `libcuda.so.1` 是**原生 Linux** 驱动库（依赖真实内核模块）；WSL 宿主注入的 Driver API 是它的**严格超集**（762 个 `cu*` 符号 vs 707 个）。compat / stubs 一旦上路径 → 盖掉宿主驱动 → **CUDA 直接崩** | `LD_LIBRARY_PATH` 里没有它们；构建期删除任何指向 compat / stubs 的 `ld.so.conf.d` 条目；`opencuda-check-driver` 运行期**硬断言** |
| **R3** | `/usr/lib/wsl/lib/` 与 `/usr/lib/wsl/drivers/` 属宿主驱动栈（Compat 层），**永不替换、永不 bind-mount 覆盖** | 那是 Windows 宿主投递的真实 Driver API / PTX JIT / GSP 固件 | `run_container.sh` 不挂载这两个路径；运行期检查「容器内不应出现它们」 |

---

## 3. 为什么用 NVIDIA 官方镜像，而不是自建（`FROM ubuntu:24.04` + apt 装 CUDA）

| 维度 | 官方镜像 `nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04` | 自建（`ubuntu:24.04` + apt） |
| --- | --- | --- |
| **保真度** | NVIDIA 原封不动的产物；nvcc / cudart / CUDA-X / **CUPTI** / **Nsight** / **cuDNN 9.x** 全带且版本自洽 | 要自己拼 58 个包，容易漏（尤其 CUPTI / Nsight） |
| **免维护** | 上游维护 patch 与安全更新 | 每次 CUDA 升版都要重做一遍依赖闭包 |
| **版本对齐** | `13.0.3` 与 apt 的 `cuda-toolkit-13-0` 13.0.3-1、pip 的 `cuda-toolkit==13.0.3` **三方同 patch** | 容易出现 patch 漂移（.3 vs .2） |
| **驱动风险** | 官方镜像**本身就没有内核驱动**（与 R1 一致） | 要自己确保不误装 `cuda` 元包（会拉 `nvidia-open`） |
| **cuDNN** | M3 需要的 cuDNN 9.x 直接可用（apt 的 cuDNN 源在本机被 301 到 `.cn` 后 **404**） | 只能从框架 wheel 里绕 |
| **代价** | 拉取 4325.3 MB | 基础镜像只有 29.8 MB |

**代价与对策**：官方镜像大，但实测（2026-W49 §13.1，**带宽空闲时**重测）：

```text
nvidia/cuda:13.0.3-devel-ubuntu24.04          3973.7 MB   2.15 MB/s → 30.7 分钟
nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04    4325.3 MB   2.19 MB/s → 32.9 分钟   ← 用这个
nvidia/cuda:13.0.3-base-ubuntu24.04             142.0 MB   1.93 MB/s →  1.2 分钟
```

2.19 MB/s ≈ NVIDIA apt CDN 的 2.2 MB/s —— **两者几乎一样**。
（早先「官方镜像拉不动」的结论来自一个坏代理 `docker.1panel.live` 的 93 KB/s，
以及**在 3.4 GB toolkit 下载占满带宽时**的采样 —— 结论已作废，见 2026-W49 §13.1。）

---

## 4. 镜像里没有、也不该有内核驱动

- 官方 `nvidia/cuda` 镜像**本就没有** `nvidia.ko` / `nvidia-uvm.ko`；
- WSL 里同样**没有** Linux 内核模块 —— 内核模块的对应物是 **Windows 侧的 `nvlddmkm.sys`**（108.7 MB）；
- 容器的 GPU 能力由 **`nvidia-container-runtime`**（本机 1.20.2，已注册进 `/etc/docker/daemon.json`）
  在 `docker run --gpus all` 时**从宿主注入**：
  `libcuda.so.1`、`libnvidia-ptxjitcompiler`、GSP 固件、`nvidia-smi` 等；
- 因此**不需要**、也**不允许**在镜像里塞任何 `nvidia*.ko` 或 `cuda-drivers-*` 包（R1）。

自检：`docker run --rm --gpus all <image> nvidia-smi` 能看到 RTX 4070 即为正常。

---

## 5. 拉取慢 / 拉不动时的应对

| 现象 | 原因 | 处置 |
| --- | --- | --- |
| `registry-1.docker.io` / `auth.docker.io` 超时 | Docker Hub 直连被墙 | **已配** registry 代理：`/etc/docker/daemon.json` 的 `registry-mirrors` → `https://docker.1ms.run`（实测 token 流程通、manifest 200、blob ~2.2 MB/s） |
| **`docker pull` 报 `could not fetch content descriptor`** | **代理能出 manifest 与 layer blob，却拿不到 image config blob** —— 它对 config blob 的媒体类型协商有缺陷（用 curl 不带 `Accept` 请求同一个 blob 能拿到 200，用 docker 的 `Accept: application/vnd.docker.container.image.v1+json` 请求就 404）。`dockerproxy.net` / `docker.1panel.live` 同样失败 | **改从 NVIDIA 自家 registry `nvcr.io` 拉**（可直连、提供同一镜像），再 `docker tag` 成规范名让 Dockerfile 的 `FROM` 命中本地镜像。见下方「兜底路径」 |
| `docker pull` 很慢但能下 | 代理带宽有限 | 预期 ~33 分钟；**一次性**成本，之后 dockerd 本地缓存复用。期间不要并发跑别的下载（会互相抢带宽，2026-W49 的坏数据就是这么来的） |
| `docker pull` 报 `unknown tag` | 用了不存在的标签 | 官方 `nvidia/cuda` **只有 patch 级标签**（`13.0.0`–`13.0.3`），**不存在** `13.0-devel-ubuntu24.04` 这类小版本别名 |
| 代理也慢/挂 | 公共代理质量不稳 | 换代理；或人类提供**阿里云个人镜像加速器**地址；或退回「本地构建」（`FROM ubuntu:24.04` + apt 装 CUDA 13.0，见 `BASELINE.md` 路径 A 兜底） |

> **不要**在 WSL 里配 `127.0.0.1` 代理（宿主 localhost 代理没有镜像进 WSL）。

### 5.1 兜底路径：从 `nvcr.io` 拉取并重打规范 tag

```bash
# 1) 从 NVIDIA 自家 registry 拉（可直连）
docker pull nvcr.io/nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04

# 2) 重打成规范名，让 Dockerfile 的 FROM 命中本地镜像（不改 Dockerfile）
docker tag nvcr.io/nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04 \
           nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04

# 3) 校验内容同一性（**必须做**，别省）
docker inspect --format '{{.Id}}' nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04
# 期望 image ID（= config blob digest）= sha256:bff9236e6fefbc528c24dbf2ea753b4afac833c12fb7af51cb4d19fa01afe95d
```

**为什么可以信任这条路**：内容寻址 —— digest 相同即字节相同。实测两侧完全一致：

| 检查项 | Docker Hub 侧 | nvcr.io 侧 |
| --- | --- | --- |
| amd64 manifest digest | `sha256:a85c9f5a…8cdd4` | `sha256:a85c9f5a…8cdd4` ✅ 相同 |
| index（manifest list）digest | `sha256:0230b7f2…7dd` | `sha256:0230b7f2…7dd` ✅ 相同 |
| config blob digest | `sha256:bff9236e…95d`（代理取不到） | `sha256:bff9236e…95d` ✅ 相同，HTTP 200 |
| 15 条 diff_ids | — | 与本地拉下来的逐条一致 ✅ |

> **拉取耗时实测**：`nvcr.io` 路线 **2332 s / 38.9 分钟**（15 层 + config，全部 Pull complete）。

---

## 6. 构建与运行

### 6.1 构建

```bash
cd <repo-root>
# build context 必须是 docker/ 目录（不是仓库根 —— 仓库在 /mnt/d 上，上下文越少越快）
docker build -f docker/Dockerfile.cuda13.0 -t opencuda:13.0.3-base docker
```

便捷封装（R4：正式构建权归构建 Agent / PM，本脚本只是把命令写对）：

```bash
./scripts/run_container.sh --build
```

> **本地 tag 命名说明**：`opencuda:13.0.3-base` 里的 `base` 指**我们自己的基线版本编号**，
> **不代表** CUDA 的 `base` 层（`nvidia/cuda:*-base` 是没有 nvcc 的 runtime 层）。
> 本镜像实际是 **devel**（含 nvcc + cuDNN）。

### 6.2 运行

```bash
./scripts/run_container.sh --check        # 自检：GPU 可见 + 库解析路径 + 三条红线
./scripts/run_container.sh                # 交互式 shell
./scripts/run_container.sh -- nvcc --version
```

等价的手工命令：

```bash
docker run --rm -it --gpus all \
  -v /mnt/d/workspace/github/OpenCuda:/workspace/OpenCuda:ro \
  -v "$HOME/opencuda-build:/opt/opencuda-build:rw" \
  -w /workspace/OpenCuda \
  opencuda:13.0.3-base bash
```

### 6.3 挂载约定（`run_container.sh` 自动处理）

| 宿主 | 容器内 | 读写 | 说明 |
| --- | --- | --- | --- |
| 仓库根 | `/workspace/OpenCuda` | ro（`--rw` 可改） | 源码只读挂载；**构建目录不在这里** |
| `~/opencuda-build` | `/opt/opencuda-build` | rw | **必须在 WSL 本地 ext4**（`/mnt/*` 是 9p，小文件 I/O 极慢） |
| `<build-dir>/lib` | `/opt/opencuda/lib` | ro | 本实现 `.so` 的安装点；目录为空时**不挂载**（保留镜像内置产物） |

> 仓库挂在 `/mnt/d`（9p）上**只读**用没问题；**编译输出**必须落在 `~/opencuda-build`（ext4）。

### 6.4 `--gpus all` 与 GPU 可见性

```bash
docker run --rm --gpus all opencuda:13.0.3-base nvidia-smi
```

`--gpus all` 依赖宿主已注册 `nvidia-container-runtime`（本机 1.20.2 ✅）。
容器内可见设备由 `NVIDIA_VISIBLE_DEVICES` / `NVIDIA_DRIVER_CAPABILITIES` 控制
（镜像里已设为 `all` / `compute,utility`）。

---

## 7. 「本实现 `.so`」的安装点

| 路径 | 用途 |
| --- | --- |
| `/opt/opencuda/lib` | **首选安装点**。放与官方**同名同 soname** 的库（如 `libcudart.so.13`）；`LD_LIBRARY_PATH` 里它排第一 → **不改动系统目录**即可「替换」官方库 |
| `/opt/opencuda/include` | 本实现对外头文件（签名与官方一致） |
| `/opt/opencuda/cuda-real` | **转发层的「官方库改名区」**：官方 `libcudart.so.13.0.96` 改名后拷到这里（如 `libcudart.so.13.0.96.real`），本实现的 `libcudart.so.13` 占据原 soname，再 `dlopen("<abs>/...real")` 转发（`AGENTS.md` §5.3「改名而非覆盖」） |

两种填充方式：

1. **运行期挂载（默认，迭代最快）**：把宿主构建产物目录挂到 `/opt/opencuda/lib`。
2. **构建期固化**：把产物放进 `docker/artifacts/` 再 build：

   ```bash
   cp build/libcudart.so.13 docker/artifacts/
   docker build -f docker/Dockerfile.cuda13.0 -t opencuda:13.0.3-base docker
   ```

   > `docker/artifacts/` 默认只有 `.gitkeep` → 镜像里的安装点是**空目录**。
   > 仓库的 `.gitignore` 已忽略 `*.so` / `*.so.*`，**官方/自研二进制不会入库**（§7.2 合规红线）。

**如何确认替换是否生效**（两种方式都打印）：

```bash
# 容器内
ldconfig -p | grep -E 'libcudart|libcuda'
opencuda-check-driver          # 会明确报告「命中本实现」还是「命中官方 CUDA」
```

### 7.1 运行期的库搜索顺序（镜像内已固定）

```text
LD_LIBRARY_PATH = /opt/opencuda/lib            ← ① 本实现（同名同 soname 优先命中）
                  /usr/local/nvidia/lib
                  /usr/local/nvidia/lib64
                  /usr/local/cuda/lib64        ← ② 官方 CUDA 13.0
ld.so.cache                                  ← ③ 宿主注入的 libcuda.so.1 / PTX JIT 等
```

- `/usr/local/cuda/lib64` 是**显式列出**的：不能依赖基础镜像是否把 CUDA 目录登记进
  `ldconfig` 缓存 —— 没登记的话 `libcudart.so.13` 就找不到，镜像直接不可用。
- `/usr/local/cuda/compat` 与 `/usr/local/cuda/lib64/stubs` **都不在**上面任何一条路径里
  （红线 R2）。`stubs/libcuda.so` 只是链接桩，被优先选中就加载不到真实驱动了。
- 替换生效的判据：`libcudart.so.13` 解析到 `/opt/opencuda/lib/...` 而不是
  `/usr/local/cuda/...`。

---

## 8. 镜像内容清单

| 项 | 说明 |
| --- | --- |
| 基础 | `nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04`（Ubuntu 24.04 + CUDA 13.0 + cuDNN 9.x + CUPTI + Nsight） |
| 构建依赖 | `build-essential` / `cmake` / `ninja-build` / `binutils` / `pkg-config` / `git` / `curl` / `python3(-dev/-pip)` |
| 可选依赖 | `patchelf`（改 soname/RPATH，转发层要用）· `strace`（符号解析追踪）· `libgtest-dev` / `libgmock-dev`（单元测试）· `file` |
| **不装** | 任何 CUDA 包（基础镜像已带，重复装只会版本漂移）；任何内核驱动包（R1）；任何 `compat` 上路径配置（R2） |
| 自带工具 | `/usr/local/bin/opencuda-check-driver`（自检）· `/etc/bash.bashrc.d/opencuda`（交互式 shell 打印库解析路径） |

---

## 9. 已知限制

| # | 限制 | 影响 / 规避 |
| --- | --- | --- |
| 1 | **本镜像不是框架的 CUDA 来源** | 框架在宿主 venv 跑、用 pip 的 `nvidia/cu13/lib`；要验证框架侧替换需用 E4 的替换/还原工具 |
| 2 | 镜像 4.3 GB，首次拉取 ~33 分钟 | 一次性成本，之后本地缓存复用；或退回「本地构建」路径 |
| 3 | 仓库在 `/mnt/d`（9p），**编译输出必须**落 `~/opencuda-build`（ext4） | `run_container.sh` 已硬拦截 `/mnt/*` 作为构建目录 |
| 4 | `libgtest-dev` 等可选包来自 `universe` 源，若基础镜像源被裁剪会缺失 | Dockerfile 逐包安装，缺失只 `WARN` 不失败；此时用 `/usr/src/googletest` 或 CMake `FetchContent` |
| 5 | 容器内看不到 WSL 的驱动栈路径（`/usr/lib/wsl/...`） | 这是**预期**的：驱动由 `nvidia-container-runtime` 以标准路径注入；R3 检查会确认它没被误挂载 |
| 6 | `NV_CUDA_COMPAT` 沿用基础镜像的值（刻意未清空） | 它**不是**库搜索路径；真正的守门人是 `opencuda-check-driver` 的运行期硬断言 |

---

## 10. 与其他 Agent 的接口

| 对方 | 本镜像提供 |
| --- | --- |
| **E1**（环境与版本锁定） | 版本三方对齐：镜像 `13.0.3` = apt `cuda-toolkit-13-0` 13.0.3-1 = pip `cuda-toolkit==13.0.3` |
| **E3**（调用图采集） | 容器内有 `nvcc` / `CUPTI` / `libcupti.so.13` / `Nsight`；`strace` 可追踪 `dlopen` 与符号解析 |
| **E4**（差分框架） | 隔离替换点 `/opt/opencuda/lib` + 官方改名区 `/opt/opencuda/cuda-real`；`patchelf` 可改 soname/RPATH |
| **E5**（官方基线） | 干净官方 CUDA 13.0 容器 = 官方基线的一侧；容器内 `nvidia-smi` 可确认 RTX 4070 可见 |
| **构建 Agent** | `run_container.sh --build` 给出了正确的 build context 与 tag |

---

## 11. 相关文件

```text
docker/
├── Dockerfile.cuda13.0     # 镜像定义（本文件描述的那一份）
├── README.md               # 本文件
├── .dockerignore           # build context = docker/ 时的排除规则
├── artifacts/.gitkeep      # 构建期固化产物的落点（默认空）
├── opencuda-check-driver   # → /usr/local/bin/opencuda-check-driver（镜像内自检）
└── bashrc-opencuda         # → /etc/bash.bashrc.d/opencuda（交互式 shell 提示）
scripts/run_container.sh    # 一键入口（构建 / 运行 / --check）
```

> 免责声明：CUDA、NVIDIA 驱动及相关商标、文档受其各自许可协议约束；本项目与 NVIDIA 无任何隶属或授权关系。
