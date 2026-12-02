# cuDNN backend 实测画像 · 「我们自己实现 cuDNN 卷积」要覆盖什么

> 任务：`E9-cudnn-graph-profile`（登记 ID `SA-0026`，PM 派发）
> 采集手段：`LD_PRELOAD` 探针 `tools/cudnn_profile/probe_cudnn_backend.c`（**只记录、不改行为**）
> 原始数据：`docs/cudnn_profile/raw/*.cudnnprofile.json` · `docs/cudnn_profile/edge-cases.json`
> 复现：`bash tools/cudnn_profile/collect.sh` → `python3 tools/cudnn_profile/analyze.py`
> 环境：WSL2 · Ubuntu-24.04 · RTX 4070 Laptop (sm_89) · 驱动 617.14 · CUDA 13.0 · cuDNN 9.24（pip 包）
> 覆盖模型：{{MODELS}}

## 0. 结论先行

{{SECTION0}}

## 1. 描述符类型使用表

{{SECTION1}}

## 2. 属性使用表

{{SECTION2}}

## 3. 图的形状：一次卷积到底建了什么

{{SECTION3}}

## 4. 融合算子清单：我们能不能自己算

{{SECTION4}}

## 5. 可行性判定

{{SECTION5}}

## 6. 实测的官方行为（错误码 / 边界）

{{SECTION6}}

## 附录 A · 六个入口的调用次数（探针实测）

{{TOTALS_TABLE}}

## 附录 B · 与 SA-0024 调用图的交叉印证

{{CROSSCHECK}}

## 附录 C · 必须支持的属性 id 清单

{{ATTR_CORE_LIST}}

## 附录 D · 验收自检结果（「探针不改行为」）

{{VERIFICATION}}

## 附录 E · 方法与已知限制

### E.1 探针怎么做到「不改行为」

* 六个入口的**参数原样转发、返回值原样返回**；探针只读调用方的缓冲，不写。
* 记录发生在调用真实实现的**前后**，锁只覆盖记录动作，**不跨越**真实调用。
* 真实实现**一律由动态链接器解析**（`dlsym(RTLD_NEXT)` / 绝对路径 `dlopen`），
  探针**不链接任何 CUDA / cuDNN 库**（`readelf -d` 校验过 `NEEDED` 里没有它们）。
* 探针**不替换任何官方库**，只做 `LD_PRELOAD` 符号拦截 → 官方基线指纹不变。

### E.2 五个必须知道的坑（都实测踩过）

| 坑 | 现象 | 处理 |
| --- | --- | --- |
| trampoline 里 `dlopen` 目标库 | 在 **cuDNN 自己的构造函数里**段错误（重入加载器） | 优先 `RTLD_NOLOAD` 拿「已加载」的实例；绝不盲目 dlopen 正在初始化的库 |
| TF / JAX 走 `dlopen + dlsym(handle, ...)` | `LD_PRELOAD` 的 trampoline 被**绕过** | 额外拦截 `dlsym`，把调用方的 handle 记下来，trampoline 按**调用方给的 handle** 取真实实现 |
| 拦截 `dlsym` 自身会**无限递归** | 官方壳库（`libcudnn.so.9`）的转发桩内部会 `dlsym` 同一个名字 | 三个 thread_local 守卫：`g_in_resolver` / `g_inside_real` / `g_in_trampoline` —— 这三种上下文里的 `dlsym` 一律放行 |
| **官方会复用描述符句柄** | `DestroyDescriptor` 之后同一个指针再被 `CreateDescriptor` 出来 → 按「句柄→记录」一对一映射会**把新一代的属性记到旧一代身上**（实测：TF 一次运行 49375 次 Create 只留下 4338 条记录 → 画像全错） | 每一次 Create 都**新建一条记录**，哈希槽指向最新一代；旧记录保留（历史引用仍指向正确的那一代） |
| 属性 / 引用是**全局追加**的 | 不同描述符的记录会**交错** → 不能靠「起始下标 + 个数」切片（实测会出现「TENSOR 描述符上挂着 `EXECUTION_PLAN_ENGINE_CONFIG`」这种荒谬结果） | 每条记录打 **owner 标签**，dump 时用**计数排序**（O(n)）重排成「每个描述符一段」 |

### E.3 「探针不改行为」是怎么验收的

* `tools/cudnn_profile/verify_unchanged.sh`：每个框架 × 模型，**不挂探针**连跑 N 次、
  **挂探针**连跑 N 次，比对两组输出的 **sha256 集合**。
* 为什么比「集合」而不是比「单次」：JAX/XLA 的 cuDNN 路径**自身就不是逐位确定的**
  （见 D.4）→ 单次比对会给出**假失败**。
* 同时比对**官方 cuDNN 原件（`libcudnn.so.9` + 9 个子库）的 sha256**，确认采集过程
  **没有替换、没有改写**任何官方文件。

### E.4 官方（cuDNN heuristic + XLA autotune）**自身**就是非确定的

实测：同一个配置、**不挂探针**、连跑 5 次 → 出现 **2 种**不同的输出。

| 量 | 实测 |
| --- | --- |
| 不同结果数 | 2 / 5 次运行 |
| `max_abs_diff` | 1.788e-07 |
| `max_rel_diff` | 8.033e-07 |
| 输出里有多少元素不同 | 8 / 10 |

原因：cuDNN 的 heuristic **按当时的耗时挑 engine**，候选不同 → **累加顺序不同** → bit 级不同。
（`tools/callgraph/README.md` §7.1 记录过同一现象的「调用次数」侧面。）

**这条测量的生产价值**：它给出了**我们自己实现卷积时的容差下限** ——
我们的结果**不可能比「官方 vs 官方」更一致**，否则等于要求「比官方还准」。

证据：`docs/cudnn_profile/nondeterminism.json`（由 `tools/cudnn_profile/measure_nondeterminism.sh` 产出）。

### E.5 已知限制

* 画像只覆盖 **cuDNN 9.x 的 backend API**；经典 `cudnnConvolutionForward` 路径不在本任务范围内。
* 探针只拦 **6 个 backend 入口**；`cudnnGetProperty` / `cudnnSetStream` 等经典 API 由既有的
  `tools/callgraph` 拦截器负责，本报告不重复统计。
* 探针记录的是**公开 API 的 id / 计数 / 维度 / 步长**；不读取官方描述符的内部内存
  （官方描述符是**不透明结构体**，读它就等于「复制官方实现」，违反 §7.2 红线）。
* TF / XLA 的建图发生在 tracing 期，**大部分描述符在预热轮里创建** → 探针是**累计**计数，
  报告里的「一次完整模型运行」口径 = 加载 + 预热 + 推理（与 `tools/callgraph` 的
  `calls` 口径一致）；跨框架比较请用 `calls_after_load`。
* 「官方边界行为」一节由**独立程序**（不挂探针）逐条触发得到；其中
  `cudnnBackendCreateDescriptor(TENSOR, NULL)` 会让官方**直接段错误** —— 这是实测事实，
  不是探针引入的。
