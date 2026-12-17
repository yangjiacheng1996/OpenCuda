# cublasLt W 面逐符号 triage 定稿（Phase-3 深水区入场券）

> **日期**：2026-12-17 · **执行**：PM（fact-base 实核 `docs/callgraph/full_surface.csv` + 头文件 `/usr/local/cuda-13.0/include/cublasLt.h` + SA-0103/SA-0107 台账）
> **背景**：用户裁决（2026-12-17 大阶段检查点）「先框架端到端验证 → 再 cublasLt 深水区」= 已采纳。E2E 收官（`7d7d169`）后入场。方法论沿 SA-0137 cudnn triage。

## 一、结论先行

**cublasLt W=172 中，活跃爬坡项 = 1（cublasLtMatrixTransform）；其余 171 = 既有台账判定的政策面（不返工，尊重 SA-0103/SA-0107 裁决）。**

**全库（cudart/cublas/cublasLt/cudnn）活跃爬坡队列至此 = 1 符号**（本报告 + §三 全库扫描）。SA-0153 落地（或诚实出口）后 = **Phase-3 覆盖率爬坡全库队列清空**。

## 二、cublasLt W=172 三分类

| 类 | 数量 | 判定依据 | 处置 |
| --- | --- | --- | --- |
| **名称级转发桩** | **135** | roster 148 成员（无 typed 签名唯一 ABI）；**全部 observed=0 / calls=0**（任何框架未调用） | 政策（SA-0080 族谱 + SA-0136 BdmmStayWeak 先例）——不爬 |
| **typed 政策 W** | **36** | 同一 SA-0107 §3.1-3.5 判例注记：「官方不透明句柄/描述符/算法库/进程级状态（Logger/HeuristicsCache）的生命周期与纯状态读写：对象生命周期必须官方分配（SA-0090 崩溃红线 + SA-0104 永不接管）；状态读写必须到达官方（SA-0076 影子方案实测否决）；算法库/启发器不公开；无纯逻辑可留 —— d_d 壳不爬」 | 政策（实证裁决在案）——不爬（复议 = 返工） |
| **真爬坡候选** | **1** | `cublasLtMatrixTransform`（L1311，obs=1 calls=0）—— SA-0103 §3.4-b 推荐 B「视为需专门内核的转换计算」= 爬坡队列 (iii)·小 | **SA-0153 派单**（本报告 §四） |

**observed=1 的 12 个 typed 符号**（Create/AlgoCapGetAttribute/AlgoCheck/AlgoConfigGet/Set/AlgoInit/MatmulDescGet/MatrixLayoutGet/Set/TransformDescDestroy/SetAttribute）= TF/JAX **加载期观测**（calls=0，稳态无调用；SA-0024 interposer 口径）——全在 36 typed 政策类内，算法内省族 = 「算法库/启发器不公开」判例覆盖，**不复议**。

## 三、全库活跃爬坡队列扫描（防「清空」声明有漏）

| 库 | W 总数 | 「爬坡队列」标记命中 | 实判 |
| --- | --- | --- | --- |
| libcudart | 39 | 0 | 全政策/名称级/EP（历批台账） |
| cublas | 69 | 4（bdmm ×4） | **EP 修正历史短语**（SA-0136：「原『爬坡队列』分类有误 —— 实为无公开签名符号，政策类」）——非活跃爬坡 |
| cublasLt | 172 | 1（MatrixTransform） | **= 1 活跃爬坡**（本报告 §二） |
| cudnn | 167 | 7（Dropout 描述符族） | **policy-ratified 2026-12-16**（注记中「算子本体 = 类 (iii) 爬坡队列」指 DropoutForward/Backward 本体——已处置：fwd=EP（SA-0144 RNG 判例）/ bwd=real T；描述符族本身 = 政策批准维持转发 = ADR-006 合法终态）——非活跃爬坡 |

**→ 全库活跃爬坡队列 = 1（cublasLtMatrixTransform）。**

## 四、cublasLtMatrixTransform 事实钉死（SA-0153 输入）

- **签名**（cublasLt.h L1041）：`cublasLtMatrixTransform(handle, transformDesc, alpha, A, Adesc, beta, B, Bdesc, C, Cdesc, stream)`；
- **语义**（头文件公开文档）：「Matrix layout conversion helper (**C = alpha * op(A) + beta * op(B)**)」—— 改变内存序 / 缩放平移；
- **可行性**：transformDesc / Adesc / Bdesc / Cdesc 均为官方分配对象，但 **getter 存在**（TransformDescGetAttribute L1314 / MatrixLayoutGetAttribute L1308 均官方导出）→ **desc 可读 → hybrid 准入可能**（沿 cudnn MHA/CTC/RNN 判例：经改名副本 dlsym 官方 getter 读字段 + 本地布局转换核）；
- **已知坑**（头文件 L1164 自曝）：官方 bug —— planar-complex 矩阵的 batch stride 解释错误（stride=256 时每复元素 4B 实为 2B+2B）→ **bug-compatible 面**（D1 Nwh 判例：官方异常如实兼容 + 注记）；
- **工作量**：SA-0103 判 (iii)·小 —— 专用布局转换核（转置/内存序 + alpha/beta 缩放）；数值 = vs 官方 + vs CPU 参照；
- **obs=1 calls=0**：加载期观测（TF/JAX），稳态无调用 —— 爬坡价值 = ADR-006 终局（全部导出函数自研）+ 队列清空，非框架热路径。

## 五、处置

1. **SA-0153 派单**：cublasLtMatrixTransform 爬坡批（小批：探针 desc 可读性 → 布局转换核 → 数值差分 → bug-compatible 面注记；诚实出口可接受）；
2. **落地（或诚实出口）后**：全库爬坡队列清空 = **Phase-3 覆盖率爬坡全库收官** → 里程碑呈报 + 后续路线（候选：TF/JAX 框架端到端 / bf16 容差正式档 / EP 台账复核 —— 呈用户择时）；
3. **不返工承诺**：135 名称级 + 36 typed 政策 = 既有实证裁决（SA-0076/SA-0090/SA-0104/SA-0107），本轮**不复议**（复议 = 返工，违背用户「不返工」裁决）；若未来有新证据（如官方开放算法库 ABI）再议。
