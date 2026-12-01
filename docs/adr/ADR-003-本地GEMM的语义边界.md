# ADR-003 · 本地 GEMM 的语义边界（准入 / 转发兜底 / 已知差异）

> 状态：**已采纳**（2026-12-02）
> 适用范围：`src/libcudart/cublaslt/cublaslt_matmul_execute.cc`、`src/kernels/**`
> 关联里程碑：M2（cuBLAS GEMM）第二阶段
> 前置：ADR-002（内核怎么进 GPU）

---

## 1. 背景

M2 第二阶段把 `cublasLtMatmul` 从「纯转发」改成「**自研内核优先，不支持则原样转发**」。

于是有两个问题必须先定下来：

1. **哪些输入我们自己算，哪些交给官方？**
2. **我们自己算的那部分，与官方的行为差在哪？**

第 2 个问题更重要：差分测试只能证明「在测到的输入上两者一致」，
**不能**证明「我们的实现对所有输入都与官方一致」。
所以差异必须**写下来**，而不是等人踩到。

---

## 2. 决策

### 2.1 准入清单（全部满足才走本地路径）

| # | 条件 |
| --- | --- |
| 1 | handle / desc / 四个布局 / alpha / beta / A / B / C / D **均非空** |
| 2 | `COMPUTE_TYPE` == `CUBLAS_COMPUTE_32F`；`SCALE_TYPE` == `CUDA_R_32F` |
| 3 | `POINTER_MODE` == `CUBLASLT_POINTER_MODE_HOST` |
| 4 | `EPILOGUE` == `CUBLASLT_EPILOGUE_DEFAULT` |
| 5 | `TRANSA` / `TRANSB` ∈ {`CUBLAS_OP_N`, `CUBLAS_OP_T`}；`TRANSC` == `CUBLAS_OP_N` |
| 6 | 四个布局：`TYPE` == 32F；`ORDER` ∈ {ROW, COL}；`BATCH_COUNT` == 1 |
| 7 | `LD` 够用（ROW：`ld ≥ 列数`；COL：`ld ≥ 行数`，都是**存储矩阵**的） |
| 8 | 形状自洽（D 是 m×n；A 是 m×k 或 k×m；B 是 k×n 或 n×k；C 是 m×n） |
| 9 | 三个维度与四个 `ld` 都不超过 `INT32_MAX`（内核参数是 int32） |

**任何一条不满足 → 原样转发给官方。**

### 2.2 为什么「不支持就转发」而不是「不支持就报错」

- 官方的行为是**唯一真相**（AGENTS.md §6.2「错误码必须透传」）：
  框架按 `cublasStatus_t` 的**具体值**分支，我们改写会让它走错恢复路径；
- 官方的「能不能算某个形状」是**设备相关**的（官方可能返回 `NOT_SUPPORTED`，
  我们却什么形状都能算）—— 这种差异**交给官方决定**，我们不重复实现它的能力表；
- ⚠️ **官方在 `operationDesc == NULL` 时会段错误**（实测，SA-0015）。
  所以本地路径**绝不能**自己解引用 desc，**更不能**加「desc 为空就返回 INVALID_VALUE」
  这种校验 —— 那会与官方不一致，且框架按错误码分支时会走错路径。

### 2.3 本地路径**忽略** `algo` 与 `workspace`

我们不实现 split-K，因此不需要 workspace，也不需要官方 heuristics 选出来的算法。

- `algo` 指针**不解引用**；
- `workspace` / `workspaceSizeInBytes` **原样忽略**。

### 2.4 驱动错误 → `cublasStatus_t` 的固定映射

| 驱动错误 | 映射到 | 理由 |
| --- | --- | --- |
| `INVALID_CONTEXT` / `NOT_INITIALIZED` / `DEINITIALIZED` / `NO_DEVICE` / `INVALID_DEVICE` | `CUBLAS_STATUS_NOT_INITIALIZED(1)` | 环境类；与官方对 NULL handle 的返回值同族 |
| 其余（非法地址 / 启动失败 / 内存不足 / 模块加载失败 …） | `CUBLAS_STATUS_EXECUTION_FAILED(13)` | 官方在 GEMM 执行失败时也落这一档 |

**绝不返回 `CUBLAS_STATUS_SUCCESS` 冒充成功**（§5.3）。

---

## 3. 已知差异（**必须写下来**，而不是等人踩到）

| # | 差异 | 影响 |
| --- | --- | --- |
| 1 | 本地路径**忽略 `algo` 与 `workspace`** | 调用方传一个与形状不匹配的**非法 algo** 时，官方返回 `INVALID_VALUE`，我们**会成功** |
| 2 | **不做算法可行性检查** | 官方可能因设备/形状不支持返回 `NOT_SUPPORTED`；我们什么形状都能算 → 比官方「更愿意成功」 |
| 3 | **累加结构不同**（我们顺序 + 补偿；官方分层归约） | 实测的 10 个 fp32 形状上**逐位一致**；未测的形状上不保证 |
| 4 | **允许 C 与 D 主序不同** | 官方可能要求一致；我们分别支持 |
| 5 | 本地路径**没有官方那么「挑剔」** | 官方会拒绝的一些输入我们接受 → 差异 1、2 的根源 |

---

## 4. 累加精度：为什么是 Kahan 补偿求和

这是本轮**最重要的实测结论**，也是最容易被漏掉的一类坑。

### 4.1 现象

朴素 fp32 顺序累加在 `m=4096, n=1, k=4096` 时，**聚合量** `out_sum` 偏 **22.5**，
而该档位的限是 `atol + rtol·|ref| = 1.538` → **超 14 倍**，差分用例会红。

### 4.2 为什么逐元素比对抓不住

单元素的相对误差约 `sqrt(k)·eps ≈ 3.8e-6`，**小于** `rtol = 1e-5`
→ 逐元素比对**全绿**。只有**聚合量**（`out_sum` / `out_mean` / `out_max_abs`）才暴露。

> **推广**：数值算子的差分判据**必须包含聚合量**。
> 只比逐元素，会放过「每个元素都差一点、但加在一起偏很多」的误差。

### 4.3 为什么不用 fp64 累加

能用（精度足够），但：消费卡的 fp64 速率是 fp32 的 **1/64** →
`4096³` 要 **633 ms**（官方 59 ms，慢 11 倍）。
本项目的目标平台就是消费卡（AGENTS.md §2.1）→ 不可接受。

### 4.4 为什么不用 tensor core / TF32

`CUBLAS_COMPUTE_32F` 走的是 fp32 FMA。TF32 只有 10 位尾数，
与官方的数值差一个量级 → 直接打爆容差。

### 4.5 最终方案：Kahan 补偿求和（全 fp32）

- 10 个形状上与官方**逐位一致**（0 个元素不同）；
- `4096³` 用时 **60 ms**（官方 59 ms，**持平**）；
- 补偿求和在「和可精确表示」时与朴素累加**完全等价**（补偿量恒为 0）
  → 不会把原本逐位相同的结果弄成不同。

---

## 5. 被否决的替代方案

### 5.1 fp64 累加
见 §4.3：消费卡上慢 11 倍。

### 5.2 朴素 fp32 顺序累加
见 §4.1：聚合量超差 14 倍。

### 5.3 自己实现 split-K（用上 workspace 与 algo）
本轮不做。理由：split-K 需要**跨 block 的归约**（原子加或两遍归约），
会引入新的数值结构（官方那种分层归约），反而更难逼近官方的逐位结果。
先做「顺序 + 补偿」这一档，它已经能与官方逐位一致。

### 5.4 本地路径里校验 desc 非空
见 §2.2：与官方不一致（官方会段错误），且框架按错误码分支。

### 5.5 用 `cudaGetFuncBySymbol` 取内核句柄
需要 cudart → 被 ADR-002 否决。

---

## 6. 参考

- `src/libcudart/cublaslt/cublaslt_matmul_execute.cc` —— 准入判断与分派
- `src/kernels/gemm_kernel.cu` —— 内核（Kahan 累加）
- `src/kernels/gemm_launcher.h` / `.cc` —— 启动器
- `tests/unit/kernels/` —— 内核单测（含「聚合量」回归用例）
- `tests/differential/cases/cublas_cases.json` —— 差分用例（`gemm.*` 族）
- ADR-002 · 自写内核的承载方式（PTX + CUDA 驱动 API）
