# 当前分支基线 · 13_0

> 本文件记录**本分支**的版本事实：CUDA 版本、GPU 架构、Driver、框架与 CUDA-X 库版本，以及**本分支的验证硬件**。
>
> - **一份分支一份 `BASELINE.md`** —— 文件名在所有分支上相同，靠所在分支区分。
> - 本文件是 `AGENTS.md` §13 指向的唯一分支特定文档；`AGENTS.md` 本身在所有分支上完全一致。
> - 全部版本分支的横向矩阵见 [`VERSIONS.md`](VERSIONS.md)。

## 基线表

| 维度 | 取值 |
| --- | --- |
| **分支** | `13_0` |
| **CUDA Toolkit 基线** | **13.0（锁定）** |
| **GPU 架构下限** | Turing（`sm_75`）起 —— CUDA 13.0 已移除 Maxwell / Pascal / Volta 的离线编译支持 |
| **Driver** | 与 CUDA 13.0 匹配的官方版本，**不修改**；开发机已装 **617.14** |
| **PyTorch / TensorFlow / JAX** | M0 确定具体版本，写入 `VERSIONS.md` manifest |
| **cuDNN / NCCL / cuBLAS 等** | M0 确定具体版本，写入 manifest |
| **Python / OS** | M0 确定，优先容器化 |
| **当前里程碑** | **M0**（环境与基线）—— 尚无稳定代码 |
| **当前覆盖率** | 无调用图数据，`coverage.csv` 待 M0 采集后生成 |

## 验证硬件

| 角色 | 硬件 | 架构 | 显存 | 可用性 |
| --- | --- | --- | --- | --- |
| **主验证机** | 七彩虹 MEOW R16 笔记本<br>CPU：AMD Ryzen 9 7840HX | **Ada Lovelace `sm_89`**<br>（RTX 4070 Laptop） | 8 GB | **常驻可用** —— M0–M4 全部主验证在此进行 |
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
