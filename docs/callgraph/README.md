# 调用图与覆盖率矩阵

本目录存放 **调用图原始数据** 与 **覆盖率矩阵**。覆盖率矩阵是 OpenCuda 的进度事实来源（SSOT）。

## 文件

| 文件 | 说明 |
| --- | --- |
| `coverage.csv` | ★ **覆盖率矩阵**：每个被调用符号一行。见下方字段说明。 |
| `<model>-<framework>.json` | 调用图原始数据，命名 `<模型>-<框架>.json`，如 `resnet-pytorch.json`。 |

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

三选一或组合，详见 `tools/callgraph/`：

- **CUPTI** —— 最完整，能拿到 kernel、stream、dtype、shape；
- **`LD_PRELOAD` 拦截** —— 轻量，适合统计符号调用次数；
- **PyTorch / TF / JAX profiler** —— 框架侧视角，便于按模型归因。

采集步骤：

1. 在**官方 CUDA 13.0** 基线环境下跑选定模型（推理优先）；
2. 保存原始数据为 `<model>-<framework>.json`；
3. 用 `tools/coverage/` 归并生成 `coverage.csv`；
4. 人工确认 `priority`（结合调用频次 × 模型关键度 × 实现难度）。

## 维护规则

- **任何实现类 PR 都必须同步更新本表**，否则视为未完成；
- `tolerance` 必须与测试代码引用**同一份配置**，不允许两处漂移；
- `owner` 认领即登记，避免重复实现；
- CI 应校验：本表可解析、状态取值合法、`implemented` 行存在对应 `impl_path` 与 `test_path`。

## 相关文档

- `AGENTS.md` §3.2 进度度量 · §4.4 调用图驱动的工作方式 · §8 差分测试规范
- `README.md` §3.4 工作方式
