# ADR-004 · 经典 cuBLAS API 的语义细节（列主序 / 批量 / GEMV 的 m-n 角色）

> 状态：**已采纳**（2026-12-02）
> 适用范围：`src/libcudart/cublas/**`
> 关联：ADR-003（本地 GEMM 的语义边界）· ADR-001（转发层机制）
> 前置：SA-0020（`cublasSgemm_v2`）· SA-0021（`cublasSgemmStridedBatched` + `cublasSgemv_v2`）

---

## 1. 背景

经典 cuBLAS API（`cublasSgemm_v2` / `cublasSgemmStridedBatched` / `cublasSgemv_v2` …）
与 cuBLASLt 的语义**不一样**，而它们的官方声明**没有把差异写在头文件里** ——
头文件只有一行签名，m/n 的含义、ld 的下限、stride 的单位都只能靠**实测**确定。

本文记录这些实测结果。**每一条都是实测的**（不是推理），因为写错的后果是
**静默算错**（不崩、返回 SUCCESS、结果全 0 或错值）。

---

## 2. 列主序与 ld 的下限

- 经典 API 是**列主序**（cuBLASLt 家族可以是行主序）→ 线性下标 = `行 + 列 * ld`；
- `ld` 的下限是**存储矩阵的行数**（**不是**结果矩阵的）：

| 矩阵 | 存储形状 | ld 下限 |
| --- | --- | --- |
| A（`transa == N`） | m×k | `lda >= m` |
| A（`transa == T`） | k×m | `lda >= k` |
| B（`transb == N`） | k×n | `ldb >= k` |
| B（`transb == T`） | n×k | `ldb >= n` |
| C / D | m×n | `ldc >= m` |

⚠️ **写反了不会崩，只会静默算错。**

---

## 3. 批量 GEMM 的 stride

`cublasSgemmStridedBatched` 的 `strideA / strideB / strideC`：

- 单位是**元素个数**（不是字节）；
- `stride` **可以是 0**（多批共享同一块 A/B）→ 我们的实现天然支持，不因此转发；
- `i * stride` 必须用 **64 位**算（`stride` 是 `long long`；用 int 算会溢出）；
- 每一批是**独立**的 GEMM → 实现上逐批调用内核即可。

---

## 4. ⚠️ `cublasSgemv_v2` 的 m/n 角色（**反直觉，必须实测**）

官方声明：

```c
cublasStatus_t cublasSgemv_v2(cublasHandle_t handle, cublasOperation_t trans,
                              int m, int n, const float* alpha,
                              const float* A, int lda, const float* x, int incx,
                              const float* beta, float* y, int incy);
```

**实测（CUDA 13.0 / RTX 4070 Laptop / 官方改名副本）**：

| 事实 | 证据 |
| --- | --- |
| `A` 在**两种 trans 下都是 m×n** 的列主序矩阵，`lda >= m` | `m=4,n=3,lda=3,trans=T` → `INVALID_VALUE(7)`；`m=3,n=4,lda=3,trans=T` → `SUCCESS` |
| `trans == N`：**归约 n 项、输出 m 项** | `m=5,n=3,lda=7` → y 写 5 个值 |
| `trans == T`：**归约 m 项、输出 n 项**（m/n 角色互换） | `m=5,n=3,lda=7,trans=T` → y=[55,160,265,0,0]（命中「归约 5 输出 3」）；`m=3,n=5` → y 写 5 个值 |

**测法**（可复现）：把整块缓冲填满（`buf[q]=q+1`）、x 也填满（`x[p]=p+1`），
把两种解释的预测值都算出来对比。

→ 我们的映射（按官方实测）：

```text
trans == N → m_gemm = m,  k_gemm = n,  trans_a = false
trans == T → m_gemm = n,  k_gemm = m,  trans_a = true
```

⚠️ **若按「A 是 m×n、y 长度 m」的直觉写**，trans=T 时会算出**长度不同的结果**
→ 差分会红，而且错得很「自信」（长度对、内容错）。

> 推广：**经典 API 的 m/n 语义不能靠类比**。cuBLASLt 的 `cublasLtMatmul` 与
> 经典 `cublasSgemv_v2` 的 m/n 含义**不同**（前者是矩阵乘，后者是矩阵向量乘），
> 而两者的参数表长得几乎一样。

---

## 5. 其他实测细节

| 事项 | 实测行为 |
| --- | --- |
| `incx` / `incy` | 只支持 `== 1`；其余**转发放行**（带 stride 的 GEMV 要另一个内核，不要硬凑） |
| `NULL handle` | 官方返回 `CUBLAS_STATUS_NOT_INITIALIZED(1)`，**不崩** → 交给官方 |
| `NULL` 矩阵指针 | 官方返回 `CUBLAS_STATUS_INVALID_VALUE(7)`，**不崩** → 交给官方 |
| 指针指向非法设备地址 | 官方**段错误** → **绝不能进单元测试**（会带崩整个测试进程） |
| 无后缀的 `cublasSgemm` | 官方 .so 里那个旧原型会打印 illegal value 后**返回 SUCCESS 但结果全 0** → **只做 `_v2`** |
| pointer mode | 必须是 `CUBLAS_POINTER_MODE_HOST`；否则 alpha/beta 在设备内存，`*alpha` 会读非法地址 → 转发放行 |
| math mode | 我们**不查**：我们恒用 fp32 顺序累加 + Kahan 补偿，精度**不低于**官方（官方可能用 TF32） |

---

## 6. 与官方的已知差异

1. **不查 math mode** → 官方在 TF32 档位下可能用 TF32，我们不会 → **我们更精确**；
2. **不做算法可行性检查** → 官方可能对某些形状返回 `NOT_SUPPORTED`，我们什么形状都能算
   → 我们「更愿意成功」（同 ADR-003 的差异 #2）；
3. **累加结构不同**（我们顺序 + Kahan；官方可能分层 / split-K）
   → 实测的 18 个本地路径用例上与官方**逐位一致**，未测形状不保证；
4. **每次调用多两次官方 getter**（取 stream 与 pointer mode）—— 这两个属性可变，必须每次重读。

---

## 7. 数值验证的判据

- 与官方**逐位比对**是首选证据（实测做到了）；
- 若不逐位：**不许放宽容差来「通过」** → 用 `tests/differential/tolerance.json` 的
  `models.cublas_lt_gemm.fp32` 档位判定，并给出**最大绝对差 / 最大相对差**与差异来源；
- 判定用容差、逐位与否只**记录**（AGENTS.md §7.3：禁止把 bitwise 当验收标准）。

---

## 8. 参考

- `src/libcudart/cublas/cublas_sgemm_v2.cc` · `cublas_sgemm_strided_batched.cc` · `cublas_sgemv_v2.cc`
- `tests/unit/cublas/test_cublas_sgemm.cc` · `test_cublas_sgemm_batch_gemv.cc`
- `tests/differential/lib/probe_cublas.py` 的 `_case_cublas_sgemm`
- ADR-003 · 本地 GEMM 的语义边界
- ADR-001 · 转发层机制
