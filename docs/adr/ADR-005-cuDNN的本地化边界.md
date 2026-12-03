# ADR-005 · cuDNN 的本地化边界（描述符层转发 + 只在 Execute 截胡）

> 状态：**已确认**（人类 2026-12-02 确认采纳；PM 认可；依据见 `docs/cudnn-profile.md` §5.2 的实测）
> **修订 R1（2026-12-03，人类确认）**：描述符层允许**只读记录**（`SetAttribute` 抄变体包指针表），
> 行为零改变 —— 起因是公开 getter 读不回指针（附录 F.4.3），详见 §3.0；确认记录见周报 §49
> 确认记录：`.harness/weekly_reports/2026-W49.md` §45 · §49
> 适用范围：`src/libcudart/cudnn/**`
> 关联：ADR-001（转发层机制）· ADR-003（本地 GEMM 的语义边界）
> 前置：SA-0023（第四个产物）· SA-0025（差分的 cuDNN 拓扑）· SA-0026（图使用画像）

---

## 1. 背景

M3 的目标是「**我们自己算卷积**」。问题在于：**从哪一层开始接管？**

cuDNN 的 backend API 是一族六件套：
`cudnnBackendCreateDescriptor` / `SetAttribute` / `GetAttribute` /
`Finalize` / `DestroyDescriptor` / `Execute`。

任务书原本的预设是「**整个家族本地化**」。理由是：cuDNN 的描述符是**官方的不透明结构体**，
一旦「创建」由我们接管，官方在「执行」时就会去**解引用我们的对象** → **崩**。

SA-0026 的实测画像把这个决定**推翻**了。

---

## 2. 实测依据（三条）

| # | 事实 | 推论 |
| --- | --- | --- |
| 1 | **core 层框架「只写不读」**：`Get` 的 core 属性计数 = **0**（全部 16 个 `Get` id 都在 engine/info 层） | 我们**不必作答任何 core 语义**，只要读得到值即可 |
| 2 | **engine/info 层占描述符开销的 97.3%**（74,786 个里只有 2.7% 属于 core），而框架要读 **10 个无公开规范**的只读属性（`NUMERICAL_NOTE` / `BEHAVIOR_NOTE` / `GLOBAL_INDEX` / `KNOB_CHOICES` / JSON 表示） | 本地化 engine/info 层 = **伪造半个 cuDNN 的语义**，而公开 API 里**没有**「框架会拿这些值做什么」的规范 → **收益不抵风险** |
| 3 | **融合只发生在 JAX/XLA**（conv → pointwise(ADD) ×2 → pointwise(RELU)）；**PyTorch / TF 的图只有卷积** | 「只实现卷积」对两个框架成立；JAX 另加三个逐元素算子即可 |

---

## 3. 决策

**描述符层全部转发给官方，只在 `cudnnBackendExecute` 截胡。**
**（2026-12-03 修订：描述符层允许「只读记录」，见 §3.0 —— 实测驱动，行为零改变）**

```text
框架 ──Create/Set/Get/Finalize/Destroy──→ 官方 cuDNN   （对象始终是官方的）→ 转发
     │                                      └─ Set(VARIANT_PACK 指针表) 时抄一笔（只读，§3.0）
     └──→ 我们的 cudnnBackendExecute ──识别得出？──是──→ 自己算卷积
                                    └──否──→ 转发给官方 Execute（兜底）
```

### 3.0 边界修订：描述符层允许「只读记录」（2026-12-03）

S1 的实测把「只在 Execute 处截胡」这条**字面**边界顶开了，原因是一处公开 getter 缺口：

* 自己算卷积，必须要 **X / W / Y 的显存地址**；
* 官方 `cudnnBackendGetAttribute` 对变体包的
  `CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS(1000)` / `DATA_POINTERS(1001)`，
  在 **finalize 之后一律返回 `NOT_SUPPORTED(3000)`**（任何 `requestedElementCount` 都是）；
* plan 的 JSON 表示（`405`）里有**完整的卷积图**，但**没有任何指针**
  （实测见 `docs/cudnn-profile.md` 附录 F.4.3）。

唯一可行路径：**框架把地址交到我们手上的那一刻，顺手抄一笔** ——
框架每次卷积前都会 `SetAttribute(variantPack, DATA_POINTERS, …)`
（PyTorch 实测 53 次 / 一次稳态推理，与 conv 层数相等）。

修订后的边界 —— **行为零改变**：

| 层 | 允许做什么 | 禁止做什么 |
| --- | --- | --- |
| 描述符层 | **只读记录**：`cudnnBackendSetAttribute` 处抄下 `VARIANT_PACK` 的 `1000/1001/1003`；`cudnnBackendDestroyDescriptor` 处清表 | 创建 / 替换 / 修改官方对象；改变任何返回值；伪造任何属性（`Get` 仍原样转发官方） |
| `cudnnBackendExecute` | 读 plan JSON、重建参数、自己算（S2）；识别不出就转发 | —— |

**为什么这不破坏 §3.1 的「崩溃风险为零」**：记录的是**我们自己的旁路表**，
官方对象一个字节都没动，官方也永远不会看到我们的结构体 ——
崩不崩仍只取决于官方自己。


### 3.1 为什么这条路更安全

| 性质 | 说明 |
| --- | --- |
| **崩溃风险为零** | 官方对象始终是官方的 → 官方永远不会解引用「我们的不透明结构体」→ 任务书担心的那个坑**不存在** |
| **零伪造** | 引擎筛选、数值语义、JSON 表示全由官方负责 |
| **工作量可控** | 只需读 **36 个 core 层 `Set` 属性**（全部有公开文档 ✓）；**不需要作答任何东西** ✓ |
| **可渐进** | 识别不了的图直接转发 → **永远不会「全盘崩」** ✓ |

### 3.2 两条硬性实现约束

1. **我们的 `cudnnBackendExecute` 必须是【强符号】**。
   我们的兜底桩是**弱符号**，而**子库导出的是强符号** → 弱符号输给强符号 →
   我们的实现被**静默绕过**（框架照样跑、测试照样绿 = **假绿**）。
   → 机制：`gen_forwarders.py` 的 `discover_implemented()` 扫 `src/libcudart/**` 的强定义
   → 找到我们的实现 → 不再生成弱桩 ✓（与 `cublasSgemm_v2` 同一套 ✓）；
   → 差分框架的**绑定类型检查项**会当场验证「被测侧 = T（强）」✓。
2. **重建器必须「遇到不认识的就转发」** ✓（永远不崩）。

### 3.3 阶段划分

| 阶段 | 做什么 | 完成判据 |
| --- | --- | --- |
| S0 | 实测画像 | ✅ `docs/cudnn-profile.md` |
| **S1** | **图重建器**：从官方 plan 的 JSON 表示（`405`）读出卷积参数（conv desc + 3 个张量） | ✅ 三个框架的 execute 都能重建出与官方一致的卷积参数（PyTorch 稳态 53/53） |
| **S1.5** | **指针表只读记录**（§3.0）：`SetAttribute` 抄 `VARIANT_PACK` 的 uid→地址，`DestroyDescriptor` 清表 | 三个框架的 execute 都能拿到**非空**且正确的 X/W/Y 地址 |
| **S2** | **直通卷积 kernel**（fp32，NCHW + NHWC，**stride 1/2/16 · pad 0/1/3 · dilation 1**，取自实测画像；路线 = **im2col + 复用现有 Kahan GEMM**） | 与官方 cuDNN 的输出在**约定容差**内一致 |
| **S3** | 接上 JAX 的**融合**（conv + 3 个 pointwise） | 融合图也算对 |
| **S4** | 收尾：workspace / stream / 多流 / 错误码透传 | 框架端到端跑通 |

---

## 4. 容差的下限（有实测依据，不是拍脑袋）

⚠️ **官方自身就不是逐位确定的**：同一配置（**不挂探针**）连跑 5 次出现 **2 种结果**，
`max_abs_diff = 1.79e-07`、`max_rel_diff = 8.03e-07`（fp32 的 ULP 量级）。

→ **我们的容差不可能比「官方 vs 官方」更严** → S2 的容差下限取
`rtol=1e-5, atol=1e-6`（比实测下限宽一个量级，给算法差异留余量）✓

---

## 5. 仍然要小心的三点（诚实列出）

1. **cuDNN 的 plan 是「官方对象」**：我们在 Execute 处不调用官方 → **官方的 engine 预缓存不会被触发**；
   若框架依赖「执行一次后 cuDNN 内部有状态」，需要单独验证。
2. **覆盖面**：画像只覆盖 6 个模型 → 换模型可能出现新的属性 id
   （SDPA / int8 量化 / 多 GPU）→ 重建器必须**遇到不认识的就转发** ✓
3. **CUDA-graph 捕获路径**：PM 已查 → 画像里**没有** `cudnnBackendPopulateCudaGraph` /
   `UpdateCudaGraph` 的调用 → 三个框架的卷积路径**不走图捕获** → 「只截胡 Execute」不漏 ✓
   （若将来走图捕获，S2 必须同时拦 `PopulateCudaGraph` —— 已记在 S4 的检查项里。）

---

## 6. 被否决的替代方案

| 方案 | 否决理由 |
| --- | --- |
| **描述符家族整个本地化**（任务书预设） | 要**伪造** engine/info 层的 10 个无公开规范的只读语义 → 覆盖 97.3% 的开销却只得到 2.7% 的核心 → 收益不抵风险 |
| 只转发 `Execute`、但**我们自建描述符** | 官方会解引用我们的结构体 → **崩**（且要自己维护属性簿记） |
| **完全不做**（继续转发） | 卷积是 CNN 的全部计算量 → 「让框架跑在 OpenCuda 上」这一目标就停在转发层 |
| 用 `cudnnBackendGetAttribute` 在**每次 Set 时**记录属性 | 我们的兜底桩是生成的、只透传参数 → 要改生成器才能取到值 → 而「Execute 时从官方描述符读」更简单且不依赖生成器 |

---

## 7. 参考

- `docs/cudnn-profile.md` —— 画像与判定（**数字与依据都在那**）
- `docs/cudnn_profile/` —— 原始数据（六模型画像 / 边界用例 / 非确定性测量 / 验证）
- `tests/differential/lib/probe_cudnn.py` —— cuDNN 差分拓扑（绑定类型检查项）
- ADR-001 · 转发层机制 · ADR-003 · 本地 GEMM 的语义边界
