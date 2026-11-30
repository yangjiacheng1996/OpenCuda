# 版本矩阵 / Version Matrix

> 本文件记录 **OpenCuda ↔ CUDA Toolkit ↔ Driver ↔ 框架 ↔ CUDA-X 库** 的锁定组合。
>
> **只承诺锁定组合上的兼容性。** 矩阵外的组合仅做 best-effort，不保证可用。
> 每增加一个 CUDA 版本分支，本文件新增一节（见 `AGENTS.md` §10.1）。

## 使用说明

- 本文件与各分支的 `AGENTS.md` §13「当前分支基线」必须保持一致；两者冲突时以该分支的 `AGENTS.md` §13 为准，并同步修正本文件。
- **本文件在所有版本分支上内容一致**（共享文档）。"当前所在分支是哪一条基线"以 `AGENTS.md` §13 为准，本文件不重复标记。
- 「官方基线」= 未经 OpenCuda 改动的官方 CUDA 安装，用于差分测试的对照侧。
- 所有版本号一旦锁定即**不修改**；升级视为一次基线变更，需重跑回归并更新本文件。

**状态图例**：`🔒 已锁定` · `⬜ 待定` · `⚠️ 已知问题` · `❌ 不支持`

---

## CUDA 13.0（分支 `13_0`）

| 维度 | 取值 | 状态 |
| --- | --- | --- |
| CUDA Toolkit | 13.0 | 🔒 已锁定 |
| GPU 架构 | NVIDIA Ampere（RTX 30 系列）及后续 | 🔒 已锁定（先验证一张卡） |
| 目标 GPU 架构（编译目标） | `sm_80` 起，覆盖至当前验证卡 | 🔒 已锁定 |
| Driver | 与 CUDA 13.0 匹配的官方版本（不修改） | 🔒 已锁定（具体版本待 M0 记录） |
| Python | 待定（M0 确定，优先容器化） | ⬜ 待定 |
| OS | 待定（M0 确定，优先容器化） | ⬜ 待定 |
| PyTorch | 待定（M0 写入 manifest） | ⬜ 待定 |
| TensorFlow | 待定（M0 写入 manifest） | ⬜ 待定 |
| JAX | 待定（M0 写入 manifest） | ⬜ 待定 |
| cuBLAS / cuBLASLt | 随 CUDA 13.0 | 🔒 已锁定 |
| cuDNN | 待定（M0 写入 manifest） | ⬜ 待定 |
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
| 待 M0 填充 | — | — |

---

## CUDA 12.8（分支 `12_8`）

| 维度 | 取值 | 状态 |
| --- | --- | --- |
| CUDA Toolkit | 12.8 | 🔒 已锁定 |
| GPU 架构 | NVIDIA Ampere（RTX 30 系列）及后续（含 Blackwell） | 🔒 已锁定（先验证一张卡） |
| 目标 GPU 架构（编译目标） | `sm_80` 起，覆盖至当前验证卡（含 Blackwell `sm_100` / `sm_120`） | 🔒 已锁定 |
| Driver | 与 CUDA 12.8 匹配的官方版本（不修改） | 🔒 已锁定（具体版本待 M0 记录） |
| Python | 待定（M0 确定，优先容器化） | ⬜ 待定 |
| OS | 待定（M0 确定，优先容器化） | ⬜ 待定 |
| PyTorch | 待定（需选用支持 CUDA 12.8 的构建） | ⬜ 待定 |
| TensorFlow | 待定（需选用支持 CUDA 12.8 的构建） | ⬜ 待定 |
| JAX | 待定（需选用支持 CUDA 12.8 的构建） | ⬜ 待定 |
| cuBLAS / cuBLASLt | 随 CUDA 12.8 | 🔒 已锁定 |
| cuDNN | 待定（需与 CUDA 12.8 匹配） | ⬜ 待定 |
| cuFFT | 随 CUDA 12.8 | 🔒 已锁定 |
| cuRAND | 随 CUDA 12.8 | 🔒 已锁定 |
| cuSPARSE | 随 CUDA 12.8 | 🔒 已锁定 |
| cuSolver | 随 CUDA 12.8 | 🔒 已锁定 |
| NCCL | 可选，待定（M0 写入 manifest） | ⬜ 待定 |

### 本基线的复现方式

> M0 完成后由 `docker/Dockerfile.cuda12.8` + `scripts/setup_env.sh` 落地，此处暂留占位。

```bash
# TODO(M0): 填入真实的镜像标签与脚本入口
docker build -f docker/Dockerfile.cuda12.8 -t opencuda:12.8 .
./scripts/setup_env.sh
```

### 本基线的已知问题

| 现象 | 原因 | 应对 |
| --- | --- | --- |
| 待 M0 填充 | — | — |

---

## 分支总览

| CUDA 版本 | 分支 | 状态 |
| --- | --- | --- |
| 13.0 | `13_0` | 🟢 已建立 |
| 12.8 | `12_8` | 🟢 已建立 |

> 新增版本分支时同步更新本表，并在上方新增一节（格式与「CUDA 13.0」一致）。

---

## 相关文档

- `README.md` §3.5 版本锁定
- `AGENTS.md` §10.1 分支模型 · §13 当前分支基线
- `docs/callgraph/coverage.csv` 覆盖率矩阵
