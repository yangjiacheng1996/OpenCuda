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

| 维度 | 取值 | 状态 |
| --- | --- | --- |
| CUDA Toolkit | 13.0 | 🔒 已锁定 |
| GPU 架构 | Turing（`sm_75`）起 —— CUDA 13.0 已移除 Maxwell / Pascal / Volta 的离线编译支持 | 🔒 已锁定 |
| 目标 GPU 架构（编译目标） | `sm_75`–`sm_120`（CUDA 13.0 支持区间）；实际验证目标见各分支 `BASELINE.md` | 🔒 已锁定 |
| Driver | 宿主 Windows **617.14**（WSL 内 KMD 617.14 / CUDA UMD 13.4）—— **不修改** | 🔒 已锁定 |
| Python | **3.12.3**（24.04 系统自带；`python3-pip` 待装） | 🔒 已锁定 |
| OS | **WSL2 · Ubuntu 24.04 LTS**（专用发行版；宿主 Windows 仅作宿主） | 🔒 已锁定 |
| PyTorch | 待定（M0 写入 manifest） | ⬜ 待定 |
| TensorFlow | 待定（M0 写入 manifest） | ⬜ 待定 |
| JAX | 待定（M0 写入 manifest） | ⬜ 待定 |
| cuBLAS / cuBLASLt | 随 CUDA 13.0 | 🔒 已锁定 |
| cuDNN | 待定（M0 写入 manifest）—— ⚠️ apt 源在 `.cn` CDN 上缺失，暂用框架 wheel 自带 | ⬜ 待定 |
| cuFFT | 随 CUDA 13.0 | 🔒 已锁定 |
| cuRAND | 随 CUDA 13.0 | 🔒 已锁定 |
| cuSPARSE | 随 CUDA 13.0 | 🔒 已锁定 |
| cuSolver | 随 CUDA 13.0 | 🔒 已锁定 |
| NCCL | 可选，待定（M0 写入 manifest） | ⬜ 待定 |

### 本基线的复现方式

> M0 完成后由 `docker/Dockerfile.cuda13.0` + `scripts/setup_env.sh` 落地，此处暂留占位。

```bash
# TODO(M0): 填入真实的镜像标签与脚本入口
docker build -f docker/Dockerfile.cuda13.0 -t opencuda:13.0 .
./scripts/setup_env.sh
```

### 本基线的已知问题

| 现象 | 原因 | 应对 |
| --- | --- | --- |
| 拉不到 `nvidia/cuda:13.0-devel-ubuntu24.04` | 上游**没有**小版本别名标签，CUDA 13.0 只有 `13.0.0`–`13.0.3` 的 patch 级标签 | 改用 patch 级标签，或**本地构建**镜像（`FROM ubuntu:24.04` + apt 装 `cuda-toolkit-13-0`） |
| Docker Hub 不可达（`registry-1.docker.io` / `auth.docker.io` 超时） | 网络环境所限 | 走国内 registry 代理，或本地构建；**不要**为此改宿主网络 |
| 公共 registry 代理的 blob 只有 ~93 KB/s | 代理限速 | 3.97 GB 的 CUDA 镜像 ≈ 12 小时 → 不可接受，优先本地构建 |
| cuDNN 的 apt 源取不到（`developer.download.nvidia.cn/compute/cudnn/...` → 404） | 中国 CDN 未同步 cuDNN 仓库 | M0 用**框架 wheel 自带的 cuDNN**；M3 单独评估 |
| `archive.ubuntu.com` 只有 ~100 KB/s | 未换国内 apt 源 | 把 `ubuntu.sources` 的 `URIs` 改为 `https://mirrors.aliyun.com/ubuntu/`（实测 1.92 MB/s） |
| NVIDIA 官方源跳转行为可能变化 | `developer.download.nvidia.com` 在本机 301 到 `.cn` | `setup_env.sh` 里**不硬编码**跳转后的主机名，只用原始 URL 让 apt 自己跟随 |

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
- `docs/callgraph/coverage.csv` 覆盖率矩阵
