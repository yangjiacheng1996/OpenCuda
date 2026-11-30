# 当前分支基线 · 13_0

> 本文件记录**本分支**的版本事实：CUDA 版本、GPU 架构、Driver、框架与 CUDA-X 库版本。
>
> - **一份分支一份 `BASELINE.md`** —— 文件名在所有分支上相同，靠所在分支区分。
> - 本文件是 `AGENTS.md` §13 指向的唯一分支特定文档；`AGENTS.md` 本身在所有分支上完全一致。
> - 全部版本分支的横向矩阵见 [`VERSIONS.md`](VERSIONS.md)。

## 基线表

| 维度 | 取值 |
| --- | --- |
| **分支** | `13_0` |
| **CUDA Toolkit 基线** | **13.0（锁定）** |
| **GPU** | NVIDIA Ampere（RTX 30 系列）及后续架构；**先验证一张卡** |
| **Driver** | 与 CUDA 13.0 匹配的官方版本，**不修改** |
| **PyTorch / TensorFlow / JAX** | M0 确定具体版本，写入 `VERSIONS.md` manifest |
| **cuDNN / NCCL / cuBLAS 等** | M0 确定具体版本，写入 manifest |
| **Python / OS** | M0 确定，优先容器化 |
| **目标 GPU 架构（编译目标）** | `sm_80`（Ampere）起，覆盖至当前验证卡 |
| **当前里程碑** | **M0**（环境与基线）—— 尚无稳定代码 |
| **当前覆盖率** | 无调用图数据，`coverage.csv` 待 M0 采集后生成 |

## 本分支的近期目标（M0 验收）

1. `VERSIONS.md` 写死上述版本组合，并给出可复现的获取方式；
2. 提供容器镜像（`docker/Dockerfile.cuda13.0`）与一键脚本（`scripts/setup_env.sh`、`scripts/run_all.sh`）；
3. 打通调用图采集（`tools/callgraph/`），产出首个 `coverage.csv`；
4. 打通差分测试框架（`tests/differential/`），至少覆盖一个 `libcudart` 符号；
5. 官方基线可复现：选定模型在**官方 CUDA 13.0** 上跑通并留下基线输出。

## 边界提醒

- 本分支的所有兼容性声明**仅对上述锁定组合成立**；矩阵外组合只做 best-effort；
- 与其他版本分支的差异只应在**版本相关层**（API 差异、cuDNN/NCCL 版本、Driver 要求）；
- **共享规范以 `main` 为准**，本分支不得单独修改 `AGENTS.md` 等共享文档。
