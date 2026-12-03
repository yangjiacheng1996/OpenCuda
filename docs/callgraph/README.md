# 调用图与覆盖率矩阵

本目录存放 **调用图原始数据** 与 **覆盖率矩阵**。覆盖率矩阵是 OpenCuda 的进度事实来源（SSOT）。

## 文件

| 文件 | 说明 |
| --- | --- |
| `coverage.csv` | ★ **覆盖率矩阵**：每个被调用的符号一行。见下方字段说明。 |
| `<model>-<framework>.json` | 调用图原始数据，命名 `<模型>-<框架>.json`，如 `resnet-pytorch.json`。 |
| `<model>-<framework>.interposer.json` | 拦截器**推理后**快照 = 一次完整模型运行（加载 + 一次推理）。 |
| `<model>-<framework>.interposer.pre.json` | 拦截器**推理前**快照（模型加载阶段）；与上一项相减 = 稳态单次推理。 |
| `<model>-<framework>.profiler.json` | PyTorch profiler 的 op 级 dtype / shape 汇总（**只有 PyTorch 有**）。 |
| `<model>-<framework>.run.json` | 本次运行的元信息（框架版本、权重 URL + sha256、耗时、GPU）。 |
| `<model>-<framework>.nsys_*.csv` | Nsight Systems 的 CUDA API / kernel / 访存汇总（交叉验证）。 |
| `all-models.merged.json` | **多模型调用图合并产物**（三大框架）+ `coverage_diff` 差异清单。 |
| `framework-gap-report.md` | 缺口报告：各框架热点符号、未实现清单、三个决策问题。 |

> 采集工具与选型理由见 [`tools/callgraph/README.md`](../../tools/callgraph/README.md)。

## ⚠️ 这些 JSON **不压缩、不精简、不裁剪**（人类 2026-12-03 决定）

本目录的原始数据约 **14 MB**，占全仓库字节的 **80%**。有人会建议压缩 / 只留 merged /
把单模型版本 gzip 化 —— **一律不做**。

理由（人类原话）：

> 本项目价值很大，json 文件更可以证明本项目的价值，
> 如果连 1 分钟都不愿意等的人，不配 clone 本项目。

补充理由（PM 侧的技术事实）：

- 这些 JSON 是**覆盖率矩阵的原始证据**：`coverage.csv` 的每个 `calls` / `dtypes` / `shapes`
  都能回溯到具体某次采集的具体记录。**精简掉 = 矩阵不可验证**；
- `.interposer.json` 与 `.interposer.pre.json` **成对**才有意义（相减 = 稳态单次推理，
  这是 `calls` 口径的由来；只留一份 → 口径消失）；
- 仓库实际克隆成本并不高：`.git` 约 **10 MB**、工作树约 **18 MB**（2026-12-03 实测）
  → 克隆是**秒级**，不是分钟级。体积换来的不是「变慢」，是**证据完整**；
- GitHub 的语言统计**本来就不计入 JSON**（Linguist 把 JSON 归为 data 类型）→
  压缩它**不会**让语言条变好看，只会让证据变少。

→ **护栏**：任何「顺手优化仓库体积」的建议，先读这一段再决定；改之前问人类。

## `coverage.csv` 字段

```
library,symbol,calls,priority,dtypes,shapes,status,owner,impl_path,test_path,tolerance,notes
```

| 字段 | 含义 | 取值 |
| --- | --- | --- |
| `library` | 所属库 | `libcudart` / `cublas` / `cudnn` / `cufft` / `curand` / `cusparse` / `cusolver` / `nccl` |
| `symbol` | 符号名 | 如 `cudaMalloc`、`cublasLtMatmul` |
| `calls` | 真实模型运行中的调用次数 | 整数（来自调用图采集） |
| `priority` | 优先级 | `P0` 阻塞 / `P1` 关键路径 / `P2` 长尾 |
| `dtypes` | 观测到的 dtype | 逗号分隔，如 `float32,bfloat16` |
| `shapes` | 观测到的 shape | 逗号分隔 |
| `status` | 状态 | `uncovered` / `forwarded` / `implemented` / `blocked` |
| `owner` | 认领人 | 姓名或 handle，空表示无人认领 |
| `impl_path` | 实现路径 | 相对仓库根；`forwarded` 时填转发层入口 |
| `test_path` | 测试路径 | 相对仓库根 |
| `tolerance` | 数值容差 | 如 `rtol=1e-5,atol=1e-6`；无数值比较填 `-` |
| `notes` | 备注 | 风险、待办、与官方的行为差异 |

**状态流转**：`uncovered` → `forwarded`（先保证跑通）→ `implemented`（替换热点）。

## 采集方法（M0 交付）

**主手段：`LD_PRELOAD` 符号拦截器**（`tools/callgraph/gen_interposer.py` 从官方公开头文件自动派生）——
它是唯一能给出 **CUDA-X 库入口**（cuBLAS / cuDNN / cuFFT …）**符号级调用次数**的手段；
nsys 与 CUPTI 的 runtime/driver API 轨迹覆盖不到这些入口。

三选一或组合，详见 [`tools/callgraph/README.md`](../../tools/callgraph/README.md)：

- **LD_PRELOAD 拦截** —— 符号级调用次数（主手段）；
- **nsys** —— CUDA API / kernel / 访存轨迹（交叉验证 + GPU 侧视图）；
- **PyTorch profiler** —— op 级 dtype / shape（挂到库符号上）。

采集步骤：

1. 在**官方 CUDA 13.0 基线**环境下跑选定模型（推理优先）；
2. 保存原始数据为 `<model>-<framework>.json`（+ 旁边的若干证据文件）；
3. 用 `tools/callgraph/build_coverage_csv.py` 归并生成 `coverage.csv`；
4. 用 `tools/coverage/gen_coverage.py` 生成 `docs/reports/coverage.md`；
5. 人工确认 `priority`（结合调用频次 × 模型关键度 × 实现难度）。

### `calls` 列的口径

`calls` = **一次完整模型运行**（模型加载 + 一次推理）的调用次数，实测值。
`coverage.csv` 里的 `calls` **只能**从 `<model>-<framework>.json` 取，禁止手填。
调用图 JSON 另有一列 `calls_after_load` = 稳态单次推理的调用次数
（= 推理后快照 − 推理前快照），用于区分「一次性初始化」与「每次推理都走」的符号。

### 当前基线（M0 首份矩阵）

| 项 | 值 |
| --- | --- |
| 模型 / 框架 | `resnet50` / PyTorch `2.14.1+cu130`（batch=1, 224×224, fp32） |
| GPU | RTX 4070 Laptop（sm_89）/ 驱动 617.14（WSL 宿主提供） |
| 权重 | `https://download.pytorch.org/models/resnet50-0676ba61.pth`（sha256 `0676ba61…fb8a`，**不入库**） |
| 矩阵行数 | 59（实测被调用 33 + CUDA Runtime 核心 API 中本次未走到的部分） |
| 关键路径未覆盖率 | 8（P0 且 `status≠implemented`） |

## 三大框架基线（E7 实测，2026-12-02）

| 框架 | 版本 | CUDA | 模型 | 被调用符号 | 一次模型运行的总调用 |
| --- | --- | --- | --- | --- | --- |
| PyTorch | 2.14.1+cu130 | cu13 | `resnet50` / `vit_b16` | 33 / — | 5739 / 3613（`cudaGetDevice`） |
| TensorFlow | 2.22.0（Keras 3.15.1） | **cu12** | `resnet50` / `transformer` | 50 / 18 | 124019 / 493 |
| JAX | 0.12.1 | cu13 | `cnn` / `transformer` | 30 / 25 | 66859 / 3098 |

**结论摘要**（详见 `framework-gap-report.md`）：

* **TensorFlow 走经典 cuBLAS API** —— `cublasSgemm_v2`（transformer 24 次/推理）
  与 `cublasSgemmStridedBatched`（8 次/推理）都真实被调用 →
  自研实现 SA-0020 / SA-0021 **有真实调用者** ✓
* **JAX 的卷积走 cuDNN** —— `cudnnBackendExecute` 251 次（cuDNN v9 backend API）→
  cuDNN 值得自研 ✓
* **cuFFT / cuSOLVER / cuSPARSE / cuRAND / NCCL 都不是真实缺口** ——
  只在初始化时出现版本/属性查询（`cufftGetVersion` / `cusparseGetProperty`），
  真实算子调用 **0 次** ✓

> ⚠️ 口径：TF / JAX 的 `calls` 含 **1 次预热**（tracing / XLA 编译）；
> 跨框架比较请用 **`calls_after_load`**（稳态单次推理，两次采集逐符号一致 ✓）。

## 维护规则

- **任何实现类 PR 都必须同步更新本表**，否则视为未完成；
- `tolerance` 必须与测试代码引用**同一份配置**，不允许两处漂移；
- `owner` 认领即登记，避免重复实现；
- CI 应校验：本表可解析、状态取值合法、`implemented` 行存在对应 `impl_path` 与 `test_path`。

## 相关文档

- `AGENTS.md` §4.2 进度度量 · §5.4 调用图驱动的工作方式 · §9 差分测试规范
- `README.md` §3.4 工作方式
