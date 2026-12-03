# OpenCuda

OpenCuda 是一个开源、功能兼容的 **CUDA 用户态 Toolkit 子集**实现：在 NVIDIA 官方驱动、固件与 GPU 之上，重实现 PyTorch、TensorFlow、JAX 实际调用到的 `libcudart` 与 CUDA-X 函数。项目不替换驱动、不改固件、不设计硬件，目标只有一个——**让三大神经网络框架跑在 OpenCuda 上**；OpenCuda 以 CUDA 13.0 作为兼容基线。

> **先看这一张图**：本项目在 NVIDIA 生态里的位置见 [§3.3.1 全景层级](#331-全景层级) —— 从应用、神经网络框架、CUDA-X、CUDA Runtime、Compat、kernel module、GSP 固件到显卡硬件，OpenCuda 只切其中两层。

- **项目阶段**：预研 / 设计（尚无稳定代码）
- **兼容基线**：CUDA 13.0（锁定）
- **目标平台**：NVIDIA Ampere（RTX 30 系列）及后续架构
- **目标框架**：PyTorch / TensorFlow / JAX
- **许可证**：MIT

> **给 AI 智能体与协作者的读者**：请先阅读 [`AGENTS.md`](AGENTS.md) —— 它是本项目的执行规范（里程碑、覆盖率矩阵、转发层机制、测试与差分测试约定、分支与提交规范）。本 README 面向**读者**，AGENTS.md 面向**执行者**。

> **免责声明**
>
> 1. 本文中的“农奴”“买办阶级”“大清朝”等均为**修辞隐喻**，用于讨论人机协作中的管理成本问题，不指向任何现实群体或政治立场。
> 2. OpenCuda 是面向**互操作性、学习与开源生态**的兼容实现项目。项目遵循净室（clean-room）与最小必要原则，只使用公开文档、公开头文件/符号、合法的动态分析与差分测试获取信息；不参与、不鼓励任何未经授权的攻击、窃取或侵犯知识产权行为。
> 3. 本项目保留 NVIDIA 官方驱动、固件与 GPU；CUDA、NVIDIA 等为其各自权利人的商标，本项目与 NVIDIA 无任何隶属或授权关系。请遵守所在地法律及相应软件许可协议。

**阅读提示**：前两节是作者的观点与隐喻；只关心技术的读者可直接跳到[第三节](#三项目蓝图用户态-cuda-toolkit-子集)。

## 目录

- [一、缘起：我对 LLM 与编程智能体的几点判断](#一缘起我对-llm-与编程智能体的几点判断)
- [二、一个隐喻：从“农奴”到“买办”](#二一个隐喻从农奴到买办)
- [三、项目蓝图：用户态 CUDA Toolkit 子集](#三项目蓝图用户态-cuda-toolkit-子集)
- [四、如何参与](#四如何参与)
- [五、许可证](#五许可证)
- [附录 A：名词表](#附录-a名词表)
- [附录 B：参考资料](#附录-b参考资料)

---

## 一、缘起：我对 LLM 与编程智能体的几点判断

以下观点是我创建本项目的出发点。

### 1.1 零代码编程已经发生，人机分工正在上移

2026 年，LLM/VLM 等大模型，配合 OpenCode、Cline、DeepSeek Harness 等开源编程 ReAct（Reasoning + Acting）智能体，已经足以支撑程序员全年“零手写代码”的开发方式。新的职责划分大致是：

- **用户**：提出需求；
- **产品经理**：对接、收集、整理需求；
- **架构师**：分析需求特征，设计软件架构与数据结构；
- **高级工程师**：按架构把系统拆成一个个 feature 提示词；
- **初级 / 中级工程师**：按 feature 落地代码。

Superpowers、Spec Kit 这类以规格与测试为核心的开发框架（Spec-Driven Development / Test-Driven Development），让模型能够沿着 feature 提示词稳定地产出可验证的代码。TDD 的意义在于给模型一套“红绿灯”：测试先把验收标准写死，模型再反复迭代直到通过，从而**大幅压低幻觉**。当然，测试只覆盖你写得出来的部分，TDD 不是万能药，但它确实是目前最有效的工程约束之一。

ReAct 智能体正在淘汰过去只会“闷头写代码”的岗位——人被推向 feature 的上游，转向定义、拆解与验收。feature 以下我无敌，feature 以上一对一；需求与架构层只能一对一地与人类协作。

### 1.2 人类决定上限，模型决定速度

**人类决定了大模型的高度，大模型决定了人类的速度。**

遗憾的是，上下文窗口终究有限，模型无法同时掌握项目全貌。因此 feature 之上仍然需要人的指导与构思。即便把现有项目全部微调、蒸馏，或重新预训练进模型权重，也替代不了人在软件项目中的位置。

作为个人开发者，你依然很难独立设计一个超大型项目。做一个粗略估算：以一个百万级 Token 上下文的模型为例，一轮规格闭环大约只能覆盖 1 个 feature、约 1 万行 `src` 代码（不包含 Spec 和测试代码）；若按扁平化管理的极限 10 个人，等于每人管理 10 个 feature 计算，个人开发者可维护的项目规模大约在 **10 万行 `src`** 量级。

而且这个过程极其烧脑、相当痛苦。因此，**提高人与大模型的交互效率**，将是未来人工智能的重要方向；如何把模型的产出**可视化、面板化**，是智能体必须解决的问题。

### 1.3 图框架：让人看懂“一个 end 是否可用”

大模型把程序员从代码中解放出来，也把人往上游赶、往管理岗位赶。人天生偏爱 e2e（End-to-End，端到端）的体验：知其然，不必知其所以然。我只想知道产出能不能用、功能好不好用、是否符合预期——可读性、跨平台性、性能是否达标；至于它怎么实现，我不关心。

一个 end 可以很大，大到一整个软件；也可以很小，小到一个 feature 或一个函数。人类快速判断一个 end 是否可用的最直接方式，是**看图**——这也是领导们偏爱数字大屏的原因。

把函数视作节点、把 `main` 函数展开成调用流程图，并做到高度可交互，是编程智能体与人类协作的重要手段。我很高兴看到 LangGraph 这样的图框架；也希望未来每种编程语言都能拥有属于自己的、功能强大的图框架。

---

## 二、一个隐喻：从“农奴”到“买办”

> 本节是一个思想实验式的隐喻，讨论的是**管理成本**，不是历史或政治论断。

### 2.1 管理成本的悖论

作为个人开发者，你能用大模型做什么？大模型就像你手里的“无限农奴”（码农也是“农”）。你成了管理者，而要管理庞大数量的“农奴”，就要付出高昂的管理成本；身心俱疲、时间一长，你反而会觉得大模型是个垃圾技术。

真正该思考的是：**如何在持续降低自身管理成本的同时，创造出最有价值的软件？** 我的答案是——做一次“买办阶级”式的资源整合。

### 2.2 大清朝的隐喻：为什么“买办”最舒服

在大清朝的隐喻里，四万万同胞是“农奴”。农奴不会主动创造有价值的东西；没有县衙老爷带着，他们不知道如何发展自己。而县衙老爷们又被繁重的管理任务耗干了创造力与企业家精神。

创新来自“自由”——身体的自由、言论的自由、资源的自由、时间上的自由。人口过多的国家很难发展科技：科技减少岗位、推高失业，百姓就要造反；统治者为了创造就业，只能压低生产力去迎合庞大人口；官员拿到权力后，也更容易走向贪腐与逢迎。整个国家像一盘螃蟹，谁想往上爬，都会被一群人拽下来。

你无法阻止生育，而越是底层越倾向于多生——孩子对底层父母而言像彩票：多生几个，总有一个能“混得开”，一人得道，鸡犬升天。于是国家陷入王朝周期律，约三百年一次大洗牌。这是任何人口爆炸型国家的结构性结局，不是基因、肤色、宗教、文化、制度或法律所能轻易突破的。

那么在那个隐喻里，哪个阶级最吃香？是以李鸿章为代表的**“买办阶级”**。皇上要保住江山社稷，就要发展军事科技，“落后就要挨打”；底层只能被压榨，除非考中举人“上岸”；官员则一边压榨农奴，一边让皇上安心——对外提升军事实力，对内加强维稳。

大清无法内生发展科技（人口与科技悖论），但中堂大人手里有人力和民脂民膏，如何变成科技？靠个人创新？办企业？不——太累。正确做法是把洋人的科技变成自己的科技，即“三板斧”：**能买就买，买不了就学（公派留学生），学不到就偷（间谍）。**

### 2.3 落到个人开发者：四步“买办”清单

作为中国大陆的一名普通开发者，如何用大模型完成一次“买办”式整合，让“烧Token”变成“破解美国闭源软件”，让自己成为买办阶级？我把它拆成四步：

1. **找缺口**：洋大人有、而我们没有的技术是什么？（卡脖子技术）
2. **判断可得性**：这项技术能不能买、能不能学？（“农奴”可以学，“民脂民膏”可以买）
3. **合法获取信息**：如果买不到、学不到，能否通过公开漏洞披露、安全研究、逆向工程等**合法**途径补齐认知？
4. **做逆向工程**：如果仍拿不到，就做逆向工程，用可验证的行为无限逼近原系统。

> 第 3、4 步都以合法、可验证为前提：优先使用公开文档、公开漏洞披露、安全研究与净室逆向；不以攻击、窃取或侵犯知识产权为手段。这既是底线，也是开源项目能长期存活的前提。

把这个隐喻落到 OpenCuda：**GPU、固件、Driver 继续用 NVIDIA 官方的（“洋人的科技”），我们只重实现 `cuda.run` 安装包里三大框架真正调用的用户态函数。** 这是“买办”式整合里最现实、也最可交付的一层。

---

## 三、项目蓝图：用户态 CUDA Toolkit 子集

### 3.1 为什么是 CUDA

NVIDIA RTX 显卡是 21 世纪的“核弹”，而让 NVIDIA 显卡大卖的是 CUDA。我的判断是：**只要 CUDA 被开源，围绕开源 CUDA 的软件生态就会反过来削弱 NVIDIA 的护城河。**

最近有很多人鼓吹“将大模型刻进芯片”，用牺牲通用性换取推理速度和低成本。我相信以后实时学习的大模型一定存在，到时候算子的通用性又会变成首要参考指标。

CUDA 是闭源的，且具备很强的不可替代性。它形成了一个正向循环：

> 早期先发优势 → 吸引开发者 → 开发者发现问题并上报 → NVIDIA 完善 CUDA → 吸引更多开发者

没有任何一家公司拥有如此庞大的开发者群体来给 CUDA 提交 bug，这正是 CUDA 难以替代的原因。OpenCuda 要做的，是用工程手段**复现这个正向循环**：先兼容，再补齐，再用测试把行为钉死。

但“复现”不等于“从驱动到硬件全部重写”。本项目只取最现实、也最直接的一层：**保留 NVIDIA 的 GPU、固件和 Driver，重实现 `cuda.run` 中三大框架实际调用的用户态 Toolkit 函数。** 这样不需要逆向驱动，也不需要设计硬件，可以把精力集中在“让神经网络在 OpenCuda 上跑通”这一件事上。

### 3.2 目标、范围与非目标

**目标**

- 让 PyTorch、TensorFlow、JAX 跑在 OpenCuda 上；OpenCuda 以 **CUDA 13.0** 作为兼容基线，跑通选定的神经网络模型；
- 重实现三大框架实际调用到的 `cuda.run` 导出函数，包含 `libcudart` 与 CUDA-X 子集；
- 未实现的函数**先**转发给官方库，保证框架不被单个缺失符号阻塞 —— 但这只是**开发期的脚手架**，
  终局是全部导出函数都由我们实现（少数无法自研的符号才长期保留转发，且逐个记录原因）；
- 用差分测试让行为逼近官方实现；
- 锁定版本，提供可复现的测试环境。

> **终局目标（2026-12-03 决定，见 `docs/adr/ADR-006-全量实现的三阶段路线与矩阵口径.md`）**：
> **全部导出函数最终都由我们实现**，转发层只是**脚手架**而不是终点。分三阶段推进：
> **①** 把已有的强符号做扎实 → **②** 补齐**全部 cuda runtime 函数**（runtime 是基座，不能漏）
> → **③** 补齐剩余 CUDA-X。
> 当前阶段的范围仍由**调用图动态确定**（三大框架实际调用到的那些先做），
> 进度分别由 `docs/callgraph/coverage.csv`（被调用矩阵）与
> `docs/callgraph/full_surface.csv`（全量进度表）度量。

**范围**

| 层 | 本项目是否替换 | 说明 |
| --- | --- | --- |
| 框架层（PyTorch / TensorFlow / JAX） | 否 | 直接使用官方框架 |
| 用户态 Toolkit（`libcudart`、CUDA-X） | **是（分阶段全覆盖）** | 终局全覆盖；当前 = 已实现 + 未实现转发 |
| Driver（`libcuda.so`、PTX JIT） | 否 | 保留官方 |
| 内核模块 / GSP 固件 | 否 | 保留官方 |
| GPU 硬件 | 否 | 保留官方 |

**非目标**

- 不替换 NVIDIA Driver、内核模块、GSP 固件或 GPU；
- 不追求**一次性**全量重实现 `cuda.run` 的全部导出函数（分阶段推进，终局是全覆盖）；
- 不以性能超越官方为目标（性能是后续优化项）；
- 不做 SASS 逆向、驱动逆向、硬件设计标准或流片；
- 不承诺跨 CUDA / Driver / 框架版本的普遍兼容，只承诺锁定组合。

**成功标准**

- 选定模型在 OpenCuda 上端到端跑通（推理优先，训练次之）；
- 覆盖率报告清晰区分“已实现 / 已转发 / 未覆盖”；
- 数值误差在约定容差内；
- 版本矩阵与一键复现脚本可查、可用；
- **（终局条件）** 每个承载库的官方导出集 **一个不缺**（`missing = 0`），
  且每个仍在转发的符号都有**记录在案**的“为什么不能自研”。

### 3.3 架构：NVIDIA 生态层级全景与 OpenCuda 的位置

#### 3.3.1 全景层级

要读懂本项目，先要能一眼看出 NVIDIA 生态的完整层级，以及 **OpenCuda 恰好切在哪两刀之间**：

```text
╔════════════════════════════════════════════════════════════════════════╗
║  应用              ComfyUI / 推理服务 / 训练脚本                      ║  ← 用户自己的
╠════════════════════════════════════════════════════════════════════════╣
║  神经网络框架      PyTorch · TensorFlow · JAX                        ║  ← 官方 wheel，不替换
╠════════════════════════════════════════════════════════════════════════╣
║  CUDA-X            cuBLAS · cuBLASLt · cuDNN · cuFFT · cuRAND ·       ║
║                    cuSOLVER · cuSPARSE · NPP · nvJPEG · cuFile ·     ║  ┐
║                    NCCL                                               ║  │
╠════════════════════════════════════════════════════════════════════════╣  │  ← OpenCuda
║  CUDA Runtime      libcudart.so.13                                   ║  ┘    的战场
║                                                                       ║        （转发是
╠════════════════════════════════════════════════════════════════════════╣        脚手架，
║  Compat            libcuda.so.1（Driver API）                        ║        终局全部
║  （用户态驱动）    libnvidia-ptxjitcompiler（PTX JIT）               ║  ← 保留官方  自己实现）
║                    libnvidia-nvvm · libnvidia-gpucomp                ║     永不替换
╠════════════════════════════════════════════════════════════════════════╣
║  kernel module     nvidia.ko · nvidia-uvm.ko                        ║  ← 保留官方
╠════════════════════════════════════════════════════════════════════════╣
║  GSP 固件          GPU System Processor 固件（跑在 GPU 内的协处理器）║  ← 保留官方
╠════════════════════════════════════════════════════════════════════════╣
║  显卡硬件          RTX 4070 Laptop（Ada sm_89）                      ║  ← 保留官方
╚════════════════════════════════════════════════════════════════════════╝
```

> **两条切线**：上面一条切在 **CUDA Runtime 与 Compat 之间**，下面一条切在 **GSP 固件与硬件之间**。
> 中间的 **Compat + kernel module + GSP 固件 + 硬件** 四层是 OpenCuda **永不触碰的底座**。

#### 3.3.2 层级明细

| 层级 | 组成 | Linux 上装在哪 | WSL 上装在哪 | OpenCuda |
| --- | --- | --- | --- | --- |
| 应用 | 用户自己的推理 / 训练程序 | 用户目录 | 用户目录 | 不碰 |
| 神经网络框架 | PyTorch / TensorFlow / JAX | 官方 wheel（常自带 `nvidia-*` 库） | 同左 | 不碰，直接用官方框架 |
| **CUDA-X** | cuBLAS / cuBLASLt / cuDNN / cuFFT / cuRAND / cuSOLVER / cuSPARSE / NPP / nvJPEG / cuFile / NCCL | `cuda.run` → `/usr/local/cuda-13.0/targets/x86_64-linux/lib/` | 同左 | **先转发，后替换热点** |
| **CUDA Runtime** | `libcudart.so.13`（实测 407 个 `cuda*` 导出符号） | `cuda.run` → 同上目录 | 同左 | **先转发，后替换热点** |
| **Compat** | `libcuda.so.1`（Driver API）、`libnvidia-ptxjitcompiler`（PTX JIT）、`libnvidia-nvvm`、`libnvidia-gpucomp`、`libcudadebugger` | `driver.run` → `/usr/lib/x86_64-linux-gnu/` | **宿主驱动包投放**：`/usr/lib/wsl/lib/libcuda.so.1` 是 **loader shim**（硬链接到 `libcuda_loader.so`），真正的 Driver API 在 `/usr/lib/wsl/drivers/nvcvi.inf_amd64_*/libcuda.so.1.1`（26.9 MB，762 个 `cu*` 符号）；同目录还有 `libnvidia-ptxjitcompiler.so.1`（43.5 MB）、`libnvidia-nvvm.so.4`、`libnvidia-gpucomp.so`、`libcudadebugger.so.1` | **永不替换** |
| **kernel module** | `nvidia.ko` · `nvidia-uvm.ko` | `driver.run` | **Linux 侧无 `.ko`**；对应物是 Windows 侧的 `nvlddmkm.sys`（108.7 MB） | **永不替换** |
| **GSP 固件** | GPU System Processor 固件 | `driver.run` | 由宿主驱动包投放：`/usr/lib/wsl/drivers/nvcvi.inf_amd64_*/gsp_ga10x.bin`（Ada，25.8 MB）、`gsp_tu10x.bin`（Hopper，21.8 MB）；另有 GPU 微码 `ucodes_ga10x.bin`（55.5 MB） | **永不替换** |
| **显卡硬件** | RTX 4070 Laptop（Ada `sm_89`，8 GB） | — | 透传 | **永不替换** |

#### 3.3.3 Linux 与 WSL 的安装等价关系

同一份 CUDA 生态，在 Linux 与 WSL 上的**打包方式不同，但层级完全一致**：

```text
Linux:  cuda_13.0.x_linux.run --toolkit      ≡  WSL:  apt install cuda-toolkit-13-0
          （CUDA Runtime + CUDA-X）                        （CUDA Runtime + CUDA-X）
Linux:  NVIDIA-Linux-x86_64-*.run（用户态）   ≡  WSL:  apt install cuda-compat-13-0
          （Compat：libcuda / PTX JIT / gpucomp）         （Compat：libcuda / PTX JIT / gpucomp）
Linux:  NVIDIA-Linux-x86_64-*.run（内核模块） ≢  WSL:  ————
          （nvidia.ko + GSP 固件）                        （不存在，宿主提供）
```

两个易踩的坑：

- **`cuda` 元包 ≠ `cuda-toolkit-13-0`**：前者会拉 `nvidia-open` **内核驱动**，在 WSL 里装它会与宿主驱动冲突；后者的依赖闭包里**不含任何内核驱动包**，是 WSL 下的正解。
- **`cuda-compat-13-0` 在 WSL 里完全无用且有隐患**：实测本机 WSL 侧的真实 Driver API（762 个 `cu*` 符号）是 CUDA 13.0 compat 包（707 个）的**严格超集**（多出的 55 个全是 CUDA 13.x 新 API：`cuLogicalEndpoint*`、`cuSubgrid*`、`cuGraphAddNode_v3`、`cuLaunchHostFunc_v2` …），也就是说 compat 提供的每个能力宿主驱动都已有、且版本更新。**绝不可把 `/usr/local/cuda-13.0/compat` 加进 `LD_LIBRARY_PATH` 或 `ld.so.conf`**，否则其中的原生 Linux `libcuda.so` 会盖掉 WSL 的 loader → CUDA 直接崩溃。

#### 3.3.4 关于 PTX 与 SASS

- **PTX** 是虚拟 ISA（公开规范）；**SASS** 是 GPU 的原生 ISA。
- PTX → SASS 的**运行时 JIT** 由 Compat 层的 `libnvidia-ptxjitcompiler` 完成 —— 这正是「官方 Driver 是底座」的技术含义：**OpenCuda 不需要自写编译器**。
- Toolkit 侧的 `libnvvm` 负责 PTX → LLVM IR（`nvcc` 用），属可替换层。

#### 3.3.5 四个要点

1. **`cuda.run` 与 Driver 是两个包**：本项目只接管 `cuda.run` 这一层的用户态库；Driver 包保持原样。
2. **官方 Driver 是底座**：Context、内存、Launch、PTX JIT 都直接用官方实现，不需要自己写编译器或驱动。
3. **未实现就转发（脚手架）**：通过 `dlopen` 加载改名后的官方库，再用 `dlsym` 转发；避免符号递归。
   它保证「框架永远不被单个缺失符号阻塞」，让实现可以**逐个**推进 —— 但**不是终局**：
   终局是每个符号都有自己的实现（少数无法自研的符号才长期保留转发）。
4. **cuDNN / NCCL 是独立包**：通常不在基础 `cuda.run` 里，但同属用户态 CUDA-X，纳入同一策略。

### 3.4 工作方式：调用图驱动，而不是 API 列表驱动

**调用图决定「先做谁」，不决定「做不做」** —— 终局是全部导出函数都由我们实现，
没被框架调过的符号照样要实现（只是排在后面）。

不要按 `cuda.run` 的导出符号表盲目实现（那会先啃最难、最没人用的长尾）。正确顺序是：

1. **抓调用图**：用 CUPTI、`LD_PRELOAD` 或 PyTorch profiler，记录三大框架在真实模型上调用到的库、符号、次数、dtype、shape；
2. **建两张表**：`coverage.csv`（被调用矩阵）与 `full_surface.csv`（全量进度表 = 官方导出全集），
   每个函数标记为“已实现 / 已转发 / 未覆盖”，并记录所属库与优先级；
3. **按价值排序**：优先级 = 调用频次 × 模型关键度 × 实现难度；
4. **实现或转发**：先转发保证跑通，再**逐个**把“已转发”变成“已实现”（脚手架逐步拆除）；
5. **差分测试**：同一模型在官方 CUDA 与 OpenCuda 上跑，比较输出、日志与性能；
6. **回归**：固定模型、输入、随机种子与容差，纳入 CI。

这条流水线是项目的核心。没有调用图，就会把时间浪费在框架永远不调用的函数上 ——
但那是**排序**问题，不是「做不做」的问题。

### 3.5 版本锁定

只承诺锁定组合上的兼容性。基线如下：

| 维度 | 锁定策略 |
| --- | --- |
| CUDA Toolkit | **13.0**（已装：`nvcc release 13.0, V13.0.88`） |
| GPU | 主验证 **RTX 4070 Laptop（Ada `sm_89`，8 GB）**；次验证 RTX 3090（Ampere `sm_86`，24 GB，机会性、不进 CI） |
| Driver | 宿主 Windows **617.14**（KMD 617.14 / CUDA UMD 13.4），**不修改** |
| PyTorch / TensorFlow / JAX | M0 确定具体版本，写入 manifest |
| cuDNN / NCCL / cuBLAS 等 | M0 确定具体版本，写入 manifest |
| Python / OS | **Python 3.12.3** · **WSL2 · Ubuntu 24.04 LTS**（专用发行版） |

维护 `VERSIONS.md`（或 CI manifest），记录 OpenCuda ↔ CUDA ↔ Driver ↔ 框架的对应关系；不在矩阵内的组合只做 best-effort。

### 3.6 路线图

| 阶段 | 目标 | 主要工作 | 验收 |
| --- | --- | --- | --- |
| P0 | 环境与基线 | 锁定版本、容器、调用图工具、差分测试框架 | 能复现官方基线 |
| P1 | 转发层 + `libcudart` 最小集 | 替换 `.so`、`dlopen` 转发、memory/stream/event/module/launch | 自定义 kernel 与最小 Tensor 程序跑通 |
| P2 | cuBLAS GEMM | CUTLASS/自写 SGEMM/HGEMM/BF16 GEMM，覆盖 cuBLASLt 最小路径 | PyTorch MLP 跑通 |
| P3 | cuDNN Conv | conv2d、pooling、activation 子集 | ResNet 跑通 |
| P4 | Transformer 算子 | attention、LayerNorm、softmax、GEMM | BERT / 小 LLM 推理跑通 |
| P5 | 三大框架 + 其他 CUDA-X | TF/JAX 接入；cuFFT/cuRAND/cuSPARSE/cuSolver；NCCL 可选 | 选定模型在三大框架跑通 |
| P6 | 覆盖率与性能 | 热点优化、覆盖率仪表盘、兼容性报告 | 已实现/转发/未覆盖清晰，性能基线可追踪 |
| P7 | **cuda runtime 全量** | 把 `libcudart` 的全部导出函数变成我们的实现（按子系统切批） | 官方导出集一个不缺（`missing = 0`），且剩余转发都有记录在案的原因 |
| P8 | **其余 CUDA-X 全量** | cuBLAS 家族 / cuDNN / cuFFT / cuSPARSE / cuSOLVER / cuRAND / NCCL 的全部导出函数 | 每个承载库 `missing = 0` |

> **P0–P6 是「能力」阶段**（跑通什么），**P7–P8 是「覆盖」阶段**（实现多少）。
> 前者决定先做哪个子系统，后者决定终局要做完多少 —— 调用图只影响**顺序**。

**建议先推理、后训练**：推理路径更短、确定性更强，适合先建立闭环；训练涉及反向传播、优化器、随机数、更多 dtype，放到后面。

### 3.7 可行性与风险

**为什么可行**

- 官方 Driver 与 PTX JIT 保留，底层不需要逆向；
- `libcudart` 与 CUDA-X 的 API 大多有公开文档；
- 符号表 + 差分测试可以逼近未文档化行为；
- 转发机制让“未实现”不阻塞“跑通”，也让实现可以**逐个**推进（它是脚手架，不是终局）；
- CUTLASS / Triton / 自写 CUDA 提供开源算子基础；
- 版本锁定大幅降低兼容复杂度。

**主要风险**

- **ABI / 版本**：soname、版本化符号、结构体布局、CUDA/Driver 兼容矩阵；必须锁定版本。
- **框架自带库**：PyTorch wheel 常自带 `nvidia-*` 库（`site-packages/nvidia/...`），替换系统 CUDA 未必生效；要针对实际加载路径或精确 soname。
- **静态链接**：⚠️ **实测 CUDA 13.0 的 `nvcc` 默认静态链接 CUDA Runtime** —— 默认编译出的二进制**没有** `libcudart.so.13` 的 NEEDED 条目，cudart 符号被内嵌进可执行文件。这类二进制**既不会被替换的 `.so` 影响，也拦不住 `LD_PRELOAD`**。因此「替换官方 `.so`」这条路的前提是目标**动态链接** cudart（`-cudart shared`，或框架 wheel 本身就是动态链接），必须先用 `readelf -d <target> | grep NEEDED` 核实。
- **cuDNN 复杂度**：v8/v9 frontend/backend、engine heuristics、graph API；即使子集也要大量工作。
- **cuBLASLt heuristics**：PyTorch 的 GEMM 路径依赖启发式选择，行为逼近比“实现一个 GEMM”更难。
- **性能**：功能跑通不等于可用；Tensor Core 优化是长期工程。可先转发热点，逐步替换。
- **数值差异**：不同实现的舍入/累加顺序不同，用容差测试，不追求 bitwise。
- **长尾覆盖**：模型越多，调用图越大；需要持续维护覆盖率。
- **法律与许可**：官方头文件/库受 NVIDIA 许可约束；重实现要净室，避免复制代码；先做合规评估。
- **转发实现**：`RTLD_NEXT` 在替换 `.so` 后可能找不到原库；需要改名官方库并用 `dlopen` 绝对路径加载。

**边界说明**

- 本项目不试图从驱动反推显卡硬件设计标准。驱动是“软件–硬件契约”，不是“硬件设计图纸”；微架构、PHY、工艺、封装、验证都不在用户态 Toolkit 里。
- 如果未来要做硬件，那是另一个项目，需要 ISA/微架构/PDK/IP/EDA/流片，不能从本项目的驱动兼容层直接推导。

---

## 四、如何参与

欢迎任何形式的贡献，尤其是“可验证”的贡献：

- **调用图与覆盖率**：补充 PyTorch / TensorFlow / JAX 在真实模型上的 CUDA 调用清单；
- **版本矩阵**：维护 CUDA / Driver / 框架 / cuDNN / NCCL 的兼容组合与容器镜像；
- **`libcudart` 实现**：认领 memory、stream、event、module、launch 等最小闭环；
- **CUDA-X 算子**：用 CUTLASS / Triton / 自写 CUDA 实现 cuBLAS、cuDNN、cuFFT 等子集；
- **转发层**：完善 `dlopen` / `dlsym` 转发、符号版本与 ABI 适配；
- **测试与差分**：为具体算子/接口编写回归测试与差分测试；
- **性能与文档**：热点优化、覆盖率仪表盘、把隐性知识写成可评审的文档。

**不欢迎**：任何未经授权的攻击、窃取、代码复制或规避许可的行为。违反者将被移出项目。

### 4.1 协作模型

本项目使用 **OpenCode** 组织开发：人工创建一个**项目经理（PM）会话**作为唯一指挥中心，PM 再派生 Sub Agent 干活。

```text
人类（提需求 / 决策 / 验收）
          │
          ▼
   项目经理会话 PM ────→ Sub Agent（一个函数一个）────→ 构建 Agent（唯一编译权）
          │                                               │
          └────────→ 测试：PM 串行调度 ─────────────────────┘
                    （替换官方 CUDA → 跑测试 → 还原并校验）
```

几条关键规则：

- **一个 CUDA 函数一个 Sub Agent**，彼此不通信，只向 PM 汇报；
- **编译权与测试权集中**：Sub Agent 不得自行编译、打包或运行测试 —— 测试需要替换官方 CUDA 库，是**全局排他资源**，由 PM 排他、串行调度；
- **Sub Agent 只测自己的函数**（及其前置依赖），不得越界测试其它函数；
- 每次替换官方 CUDA 后**必须还原并校验**，校验失败即 P0 事故。

完整协议见 [`AGENTS.md` §1 执行架构：角色与协作协议](AGENTS.md#1-执行架构角色与协作协议)。

---

## 五、许可证

本项目采用 **MIT License**，Copyright (c) 2026 杨家成。详见 [LICENSE](../LICENSE)。

> 注意：MIT 仅覆盖本仓库自有代码；CUDA、NVIDIA 驱动及相关商标、二进制与文档仍受其各自许可约束。

---

## 附录 A：名词表

- **`libcudart`**：CUDA Runtime，用户态库，向上提供 `cudaMalloc`、`cudaMemcpy`、`cudaLaunchKernel` 等接口，向下调用 Driver API。
- **CUDA-X**：CUDA 的加速库集合，包括 cuBLAS、cuDNN、cuFFT、cuRAND、cuSPARSE、cuSolver、NCCL 等。
- **Driver API**：`libcuda.so` 提供的底层接口，负责 Context、内存、模块加载与 Kernel Launch。
- **Compat（用户态驱动栈）**：`driver.run` 中不含内核模块的那部分 —— `libcuda.so`、`libnvidia-ptxjitcompiler`、`libnvidia-nvvm`、`libnvidia-gpucomp` 等；在 Linux 上由 `cuda-compat-13-0` 提供，在 WSL 上由宿主 Windows 提供。
- **kernel module（`.ko`）**：`nvidia.ko` / `nvidia-uvm.ko`，Linux 内核与 GPU 之间的驱动接口；WSL 下不存在。
- **GSP（GPU System Processor）**：GPU 内部的一颗协处理器，运行 GSP 固件；驱动负责把固件加载进 GPU。
- **PTX / SASS**：CUDA 的虚拟指令集 / NVIDIA GPU 的实际机器指令集；本项目保留官方 Driver 的 PTX JIT。
- **转发（forwarding）**：OpenCuda 未实现的符号，通过 `dlopen` + `dlsym` 交给官方库执行。
  在本项目里它是**开发期的脚手架**（终局：全部符号自己实现；少数无法自研的符号长期保留转发）。
- **ABI / API**：二进制接口 / 源码级接口；替换 `.so` 时主要受 ABI 约束。
- **soname**：动态库的共享对象名，决定运行时加载哪个 `.so`。
- **调用图（call graph）**：框架在一次真实运行中实际调用到的库、函数与次数。
- **差分测试**：同一输入分别跑官方实现与自研实现，比较输出与副作用是否一致。
- **净室（clean-room）**：在未接触受保护实现细节的前提下，仅依据公开行为与文档独立实现兼容版本。
- **CUTLASS / Triton / CUPTI**：开源 GEMM/Conv 模板库 / GPU Kernel 编译器 / NVIDIA 的性能与调用追踪工具。
- **ReAct / SDD / TDD**：Reasoning + Acting 智能体范式 / 规格驱动开发 / 测试驱动开发。

## 附录 B：参考资料

- NVIDIA CUDA Toolkit：https://developer.nvidia.com/cuda-toolkit
- CUDA 文档：https://docs.nvidia.com/cuda/
- CUDA Installation Guide for Linux（含元包表与 runfile 对照）：https://docs.nvidia.com/cuda/archive/13.0.0/cuda-installation-guide-linux/
- CUDA Driver API：https://docs.nvidia.com/cuda/cuda-driver-api/
- CUDA Runtime API：https://docs.nvidia.com/cuda/cuda-runtime-api/
- cuBLAS：https://docs.nvidia.com/cuda/cublas/
- cuDNN：https://docs.nvidia.com/cudnn/
- cuFFT：https://docs.nvidia.com/cuda/cufft/
- cuRAND：https://docs.nvidia.com/cuda/curand/
- cuSPARSE：https://docs.nvidia.com/cuda/cusparse/
- cuSolver：https://docs.nvidia.com/cuda/cusolver/
- NCCL：https://github.com/NVIDIA/nccl
- CUTLASS：https://github.com/NVIDIA/cutlass
- CUPTI：https://docs.nvidia.com/cuda/cupti/
- Triton：https://github.com/triton-lang/triton
- PyTorch：https://github.com/pytorch/pytorch
- TensorFlow：https://github.com/tensorflow/tensorflow
- JAX：https://github.com/jax-ml/jax
- ZLUDA（CUDA API 兼容层，先行项目）：https://github.com/vosen/ZLUDA
- GitHub Spec Kit：https://github.com/github/spec-kit
- LangGraph：https://github.com/langchain-ai/langgraph
