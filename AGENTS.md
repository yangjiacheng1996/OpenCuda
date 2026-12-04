# AGENTS.md

> OpenCuda 面向 **编程智能体与人类协作者** 的最高层操作指南（**宪法级**：只放不可违反的规则与判据，细节靠指针）。
>
> - 每分支一份的是 [`BASELINE.md`](BASELINE.md)（版本事实）；**本文件在所有分支逐字节相同**，由 `main` 拥有（§10.1）。
> - 冲突优先级：`AGENTS.md` > `docs/` 规范文档 > `README.md`。发现矛盾，改 README。
> - 读者分工：`README.md` 讲「是什么/为什么」，本文件讲「怎么做/做错会怎样」。

## 目录

| # | 章节 | # | 章节 |
| --- | --- | --- | --- |
| [§0](#0-如何使用本文件) | 开工前 / 提交前 / 配额 / 并发 | [§7](#7-项目约束) | 红线 |
| [§1](#1-执行架构角色与协作协议) | 角色与协作协议（R1–R14） | [§8](#8-补充目录结构与代码约定) | 目录与代码约定 |
| [§2](#2-项目背景) | 背景 | [§9](#9-补充测试与差分测试规范) | 测试与差分 |
| [§3](#3-项目目的) | 目的与 DoD | [§10](#10-补充分支提交与版本管理) | 分支 / 提交 / 推送 |
| [§4](#4-项目里程碑与进度管理) | 里程碑与两张进度表 | [§11](#11-补充智能体标准工作流playbook) | Playbook |
| [§5](#5-项目架构) | 架构与转发层 | [§12](#12-补充文档沟通与术语) | 文档与沟通 |
| [§6](#6-项目优秀经验) | 已验证的经验 | [§13](#13-当前分支基线) | 分支基线在哪查 |

---

## 0. 如何使用本文件

### 0.1 每次开工前（必做，60 秒内完成）

0. **确认角色**（人类 / PM / 构建 Agent / Sub Agent）→ 见 [§1](#1-执行架构角色与协作协议)。**角色决定你能做什么。**
1. **必须在版本分支上开工**（当前 `13_0`）。**`main` 上不得开工**（§10.1）。
2. `git branch --show-current` + 读该分支 `BASELINE.md`。
3. **（PM）** 读 `.harness/` 顶层全部 `.md`（跳过 `README.md` 与 `weekly_reports/`）并入台账，**再**开工（§1.11）。
4. 读 `README.md` §3 蓝图 + 本文件 [§4](#4-项目里程碑与进度管理)。
5. 查 `docs/callgraph/coverage.csv`（状态 `implemented`/`forwarded`/`uncovered`）与 `docs/callgraph/full_surface.csv`（**SSOT-2**，`binding` = `T`/`W`/`missing`）。**`missing` 优先**（它让程序起不来，§4.2.1）。
6. 符号已被认领（`owner` 非空且 `doing`）→ **换目标**，不并行重复实现。
7. **（PM）** 查额度：`python3 tools/quota/minimax_quota.py --quiet`，退出码非 0 不派单（§0.4）。
8. **（PM）** 数在途 Sub Agent，**≤ 3**（§0.5 / [R14](#13-十四条硬性协议)）。

### 0.2 每次提交前（必做自检）

- [ ] 新增/修改的公开符号有单元测试；有差分测试（官方 vs 本实现），**容差已写明**
- [ ] `coverage.csv` 相关行的状态 / 计数 / 备注已更新
- [ ] `full_surface.csv` 已重新生成（`T`/`W`/`missing` 变化已体现；**`missing` 不为零 = 缺陷，不许带病提交**）
- [ ] 新增依赖、目录布局变化已回写 §8
- [ ] 提交信息符合 [§10.3](#103-提交信息规范)（含中文用 `-F <UTF-8 文件>`，**不用 PowerShell `-m`**）
- [ ] **提交没让目录树骤降**：`python tools/repo/tree_gate.py` 通过（一次提交的完整树 = 你往索引里放了什么，`git status` 看不出来，周报 §79）
- [ ] **仓库根干净**：无 `CMakeCache.txt`、无畸形命名构建残留（`git status` 干净 ≠ 干净，见 [§8.2](#82-代码约定)）
- [ ] 未触碰 `LICENSE`；未引入 NVIDIA 源码或二进制；**Sub Agent 未 `git push`**（PM 已获长期授权，§10.5）

### 0.3 自主边界

**PM**

| 可自主 | 必须先问人类 | 禁止 |
| --- | --- | --- |
| 创建/调度/回收 Sub Agent、下发任务书 | 变更分层边界（如接管 Driver）；**变更并发上限（R14）** | 亲自写实现（R9）；同时在途 > 3（R14） |
| 调度构建 Agent 编译打包 | 变更版本锁定矩阵 | 擅自合并 / 建 PR；改 `LICENSE`、删免责声明 |
| 串行调度测试与官方 CUDA 替换还原 | 引入重量级第三方依赖 | 无净室来源地「复刻」官方实现 |
| 统一更新 `coverage.csv`、维护台账与登记表 | 突破 [§7](#7-项目约束) 红线 | 只在对话里汇报而不落盘（R13） |
| 每周写 `.harness/weekly_reports/`；自由 `git push` | —— | **在 `main` 上开工** |

**实现 Sub Agent**

| 可自主 | 必须先问 PM | 禁止 |
| --- | --- | --- |
| 实现任务书指定的**那一个**函数（族） | 改白名单外任何文件 | 编译、打包、跑测试（R4/R5）；与其他 Agent 通信（R2） |
| 写该函数的单测与差分测试代码 | 改公共头文件 | 自行 commit / push |
| 交付说明里记录行为差异与已知限制 | 需要跑测试时申请排期 | —— |

> **PM 是 Sub Agent 的唯一指挥者（R11）**：人类不直接管理 Sub Agent。

### 0.4 MiniMax模型的配额纪律（派单前必查）

> **仅当模型来自 MiniMax 供应商时适用**；其他供应商跳过本节。
> 额度是外部约束，**不能等 Agent 报错才知道** —— 撞上上限的中断是**静默且昂贵**的（可能已跑了几十分钟、写了文件、准备提交）。

```bash
python3 tools/quota/minimax_quota.py --quiet     # 纯 HTTP，零模型 token；派单前用这个
```

| 退出码 | 判定 | PM 的动作 |
| --- | --- | --- |
| `0` | `DISPATCH_OK` | 正常派单 |
| `1` | `HOLD_DISPATCH` | 5 小时窗口已用 ≥ 80% → **停止派新单**；当前任务**跑完为止**；等下一个刷新点并明确告知人类 |
| `2` | `STOP_ALL` | 周额度耗尽 → **全部停止** |
| `3` | 查询失败 | 按「额度未知」**保守处理**：暂停派单，先排查 |

纪律：**派单前查一次，每派完一批再查一次**；额度不足时 **PM 自己的活照做**（调度、验收、文档、跑测试不额外耗额度）；**不要**为赶进度硬派 —— 静默中断的代价远大于等待。

- 字段语义陷阱（`usage_count` 是**剩余量**；`total_count` 对文本模型返回 0）见 `tools/quota/README.md`。**判据一律用 `*_remaining_percent`。**
- ⚠️ **额度检查要在能找到 `auth.json` 的一侧跑**：凭据在 **Windows** 家目录，WSL 的 `~` 下没有 → 永远退出码 3、自动化形同虚设。冷启动更快的写法：仓库根执行 `python tools/quota/minimax_quota.py --quiet`（Windows 侧）。

#### 工作日的自动续作（PM 专属）

人类工作时段 08:30–18:00；额度刷新点 **20:00 / 00:00 / 05:00** 机器通常关着 → 纯 cron 触发不了。

1. **保证存在覆盖这三个点的 automation**（cron，时区 `Asia/Shanghai`）；人类周末关机 → **只设工作日**。
2. **提示词自我激活**：醒来若额度不足，就用剩余额度给自己**续一个一次性 `at` 任务**（下一个刷新点）→ 形成不依赖 cron 的续作链。`at` 错过会在人类回来时补跑，cron 错过要等下个槽位。
3. **周额度已耗尽 → 不添加任何定时任务**（只会空转耗【积分】）。

**Coding Plan 与积分分清**：Token Plan 额度免费、随便用；**积分是真金白银**。Token Plan 耗尽后请求回落到积分 → 「额度不足」的正确动作是**续一个等待任务**，**不是反复重试**。

> automation 的 shell 动作跑在 **Windows PowerShell**（工作目录 = 仓库根，`~` = `C:\Users\<用户>`，`/tmp` 不认）→ 命令必须写 PowerShell 语法；跨平台的活**写成脚本文件**；⚠️ PowerShell 文本管道破坏 UTF-8 → 含中文的输出走脚本文件（`docs/agents/README.md` §3）。

### 0.5 并发纪律（同时在途 Sub Agent 上限 3）

> **无论哪个供应商的模型都适用。** 模型服务端并发 = 5 个请求，每会话同时只压 1 个 → **PM 1 + Sub Agent ≤ 3 + 预留 1 = 5**。
> OpenCode **没有**「最大并发 subagent」配置项（`subagent_depth` 是嵌套深度）→ **只能 PM 自律**。

| 谁 | 槽位 |
| --- | --- |
| PM 会话 | 1 |
| Sub Agent（**同时在途**，含 E1–E5 与构建 Agent；已交付未验收仍占位） | **≤ 3** |
| OpenCode 隐藏维护会话（`title`/`compaction`/`summary`，走同一模型） | 预留 1 |

⚠️ **超限不报错，是排队**：表现为「某个 Agent 卡住半天没输出」，最后可能撞超时 —— 比报错更难排查，且期间它已写了一半文件。
⚠️ **`subagent` 工具永远后台跑，OpenCode 不拦**：**一条消息里发几个 `subagent` 调用就是几个并发**。

PM 三条动作：**① 派单前数在途**（只数未回收的会话）；**② 满了就等**，收到某个 `<background-result kind="subagent">` 回报后再补一个；**③ 一轮只发一批，最多 3 个**。

**与 §0.4 两条取严**：

| 额度判定 | 同时在途上限 |
| --- | --- |
| `0` `DISPATCH_OK` | **3** |
| `1` `HOLD_DISPATCH` | **1**（退回人类 2026-12-03 的「一次只派一个」） |
| `2` `STOP_ALL` / `3` 未知 | **0** |
| **非 MiniMax 供应商**（§0.4 不适用，当前 `strata/iq3_s` 即此类） | **3**（只有一档，无降级；但服务端并发上限仍按本节前表自查） |

---

## 1. 执行架构：角色与协作协议

### 1.1 角色拓扑

```text
人类（需求 / 决策 / 验收 / 合并）
  │  只通过 .harness/ 目录交互（R12），不进入任何智能体会话（R11）
  v
PM 会话（唯一指挥中心 · 唯一信息汇聚点）
  ├── 派单 / 回收 ──> Sub Agent A / B / C / E1–E5   ──> 只向 PM 汇报（R3）
  ├── 唯一编译权 ──> 构建 / 打包 Agent ──> 产物
  └── 排他串行 ───> 测试：替换官方 CUDA → 跑 → 还原 → 校验
```

⚠️ **同一时刻只允许 3 个 Sub Agent 在跑（R14）**，见 [§0.5](#05-并发纪律同时在途-sub-agent-上限-3)。

### 1.2 角色职责

| 角色 | 数量 | 职责 | 明确禁止 |
| --- | --- | --- | --- |
| **人类** | 1 | 只经 `.harness/` 与 PM 交互；读周报 | 直接指挥 / 对话 Sub Agent |
| **PM** | 1 会话 | 全权调度 Sub Agent；维护任务台账与 [§1.15 登记表](#115-sub-agent-登记表)；独占构建权与测试调度权；统一更新覆盖率矩阵；每周写周报；自由 `git push` | 亲自写实现；擅自改需求 / 红线；擅自合并 / 建 PR；汇报不落盘 |
| **实现 Sub Agent** | 并行，**在途 ≤ 3** | 交付**一个** CUDA 函数：实现 + 单测 + 差分代码 + 交付说明 | 编译 / 打包 / 自行测试；与其他 Agent 通信；改白名单外文件；自行 commit / push |
| **非开发者型 Sub Agent** | M0 为 5 个（§1.13），**在途 ≤ 3** | 各做一项专属非实现任务 | 实现 CUDA API；越出任务书白名单；自行编译打包测试 |
| **构建 / 打包 Agent** | 1（计入 R14 的 3 个槽位） | 唯一执行编译打包；回报日志、产物路径、校验和 | 改源码语义；跑测试；自行扩大构建范围 |

### 1.3 十四条硬性协议

| # | 协议 | 理由 |
| --- | --- | --- |
| **R1** | **一函数一 Agent**（只约束开发者型；非开发者型按各自任务书，不受此条约束） | 粒度对齐一轮规格闭环；控制上下文，降低返工 |
| **R2** | **Sub Agent 零互通信**（不对话、不读对方会话、不假设其产物） | 避免上下文污染与 N² 通信；PM 是唯一汇聚点 |
| **R3** | **单向汇报**：只向 PM 汇报、只接受 PM 指令 | 指挥链单一 |
| **R4** | **编译权独占**：只有构建 / 打包 Agent 可编译打包 | 编译是全局动作，共享目录会被互相污染 |
| **R5** | **测试需授权**：Sub Agent 不得自行运行任何测试 | 测试要替换官方 CUDA，全局排他 |
| **R6** | **测试范围受限**：只测自己的函数及其前置依赖，不测非依赖函数 | 结论可归因，防越界 |
| **R7** | **测试串行**：同一时刻只有一个测试在跑，PM 排他调度 | 替换库是文件系统级全局状态 |
| **R8** | **环境必还原**：替换官方 CUDA 后必须还原并校验，失败即 **P0 事故** | 污染的环境让后续所有结论不可信 |
| **R9** | **PM 不写实现** | 保护 PM 的稀缺注意力；守住 R1 粒度 |
| **R10** | **人类是唯一决策点**：范围 / 红线变更、合并、建 PR 需人类确认；`git push` 已长期授权 PM（§10.5） | 防止智能体链自行扩大变更面 |
| **R11** | **人类不直接管理 Sub Agent** | R3 延伸，避免多头指令 |
| **R12** | **`.harness/` 是唯一人机通道** | 可追溯、可异步、不依赖会话上下文 |
| **R13** | **汇报必须落盘，每周一次** → `.harness/weekly_reports/YYYY-Www.md` | 只在对话里说 = 没汇报 |
| **R14** | **同时在途 Sub Agent ≤ 3**；额度 `HOLD_DISPATCH` 时降回 **1**（两条取严），细则见 [§0.5](#05-并发纪律同时在途-sub-agent-上限-3) | 超限是**静默排队**而非报错；无配置项，须 PM 数并自律 |

### 1.4 为什么这样设计

- **编译与测试是全局排他资源**：并发编译产出混合来源的产物；并发测试会出现「A 在测、B 把库换回去」的**假阴性**。
- **隔离通信换来可控上下文**：只有 PM 需要全局上下文，Sub Agent 上下文小而干净（对应 [§2.2](#22-为什么现在做作者的三条判断) 的「人类决定上限，模型决定速度」）。
- **单函数粒度 = 一轮「规格 → 测试 → 实现 → 差分」闭环**，即 [§11.1](#111-接一个新任务) 的流程。

### 1.5 PM 的调度循环

```text
1 读 .harness/ 指令 → 台账          2 选本轮并行任务组（文件不重叠、依赖就绪、在途 ≤ 3）
3 下发任务书（一轮最多 3 个）        4 并行等待交付；每回收一个才补派一个
5 冻结源码 → 构建 Agent 编译        6 编译错误原文回传原属 Agent（PM 不代改）
7 编译通过 → 逐个串行调度测试        8 失败回传原属 Agent，回到 5 / 7
9 PM 统一更新 coverage.csv          10 落盘周报，再在会话里给摘要
```

### 1.6 任务书模板（PM → Sub Agent）

字段缺一不可：`【任务 ID】T-<符号> / E<n>-<名字>`（与登记表 task 一致）· `【登记 ID】SA-xxxx`（派单前分配并写入 `docs/agents/registry.jsonl`）· `【目标符号】`精确签名含参数语义与错误码 · `【允许修改】`文件白名单 · `【前置依赖】`已完成的符号白名单（白名单外视为不可用）· `【交付物】`实现 + 单测 + 差分代码 + 交付说明 · `【禁止事项】`编译 / 打包 / 执行测试 / 与其他 Agent 通信 / 改白名单外文件 / 自行 commit push / 改公共头文件（除非显式授权）· `【验收标准】`PM 如何验证（行为点、错误码、容差）· `【提问方式】`只问 PM，无法决策时停下来问，**不得猜测**。

### 1.7 Sub Agent 的交付规范

- **交付物**：实现源文件 + 单元测试 + 差分测试代码 + 交付说明。**不含**编译产物与测试日志。
- **交付说明模板**：`改了什么` / `为什么这么改`（对齐官方的公开行为依据）/ `与官方的行为差异`（有则写明）/ `已知限制` / `请求 PM 验证的点`。
- **禁止**写「我测试通过了」（无测试权，R5）。**但允许自行编译并运行「纯单元测试」** —— 前提是不替换任何官方库、不跑差分与集成测试、不触碰排他锁（校准后的规则，见登记表 `SA-0007`）。
- **必须写清**改了哪些文件、实现了哪些符号、**踩到什么坑** —— PM 回填进登记表的 `files` / `symbols` / `pitfalls`。**「坑」是最贵的知识，不写等于没发生。**
- 需要测试时向 PM 提交**测试申请**（目标、依赖符号、期望观察点、构建配置），由 PM 排期。

### 1.8 测试协调协议（PM 执行）

本项目**唯一必须串行化**的环节：

```text
① 确认无其它测试在跑（排他锁） ② 构建 Agent 产出当前快照产物 ③ 备份官方 CUDA（清单+校验和）
④ 替换（LD_LIBRARY_PATH / wheel 内库 / 精确 soname） ⑤ 跑：单元 → 差分 → 集成
⑥ 还原 ⑦ 校验还原（存在 + 校验和 + 可 dlopen） ⑧ 记录并回传 PM
```

**红线**：替换**只在测试容器内或 WSL 专用目录**，禁替 Windows 宿主与 WSL 系统库；⑥⑦ 必须 `finally` 语义（成功 / 失败 / 崩溃 / 超时都还原）；⑦ 失败 = **P0 事故**，立即停测并上报人类；替换状态下**禁止 git 操作与编辑源码**；每次替换留痕（时间、路径、来源、校验和）。

### 1.9 异常与冲突处理

| 场景 | PM 的处理 |
| --- | --- |
| 两个 Sub Agent 改同一文件 | 暂停其一并划定归属；公共文件一律 PM 统一改 |
| 请求改公共头文件 | PM 决定；批准后 PM 改，Sub Agent 只提 diff 建议 |
| 前置依赖未完成 | 允许先转发兜底打通链路，但差分必须等真实实现就绪后**重跑** |
| 编译失败 | 原文回传对应 Agent，PM 不代改 |
| 测试环境污染 / 还原失败 | 立即还原并校验；无法还原则上报人类并中止测试排期 |
| 两个 Agent 需要彼此信息 | PM 传递 |
| Sub Agent 越界 | 制止、回收会话、重发任务书，台账记明 |

### 1.10 PM → 人类的汇报规范

**先落盘 `.harness/weekly_reports/YYYY-Www.md`，再在会话里给摘要（R13）。** 每次必含：① 当前里程碑与总体进度（覆盖率、转发率、**关键路径未覆盖率**）② 本轮完成任务表（符号 → 状态）③ 测试汇总（通过 / 失败 / 待测，失败附原因）④ 阻塞与风险 ⑤ 需人类决策：**≤ 3 条，每条给选项 + 推荐项**（§12.2）。**不隐藏失败。**

### 1.11 人机交互通道：`.harness/` 目录

**`.harness/` 是人类与 PM 之间唯一的交互通道（R12）。** 人类不进入智能体会话（R11），PM 不依赖对话上下文传递信息。

```text
.harness/
├── README.md            # 目录约定（PM 维护）
├── prompt/              # 人类手写提示词存档（my_readme.md、init_project_manager.md）
├── <任意 .md>           # 人类 → PM：需求 / 优先级 / 决策答复 / 反馈
└── weekly_reports/      # PM → 人类：YYYY-Www.md（README.md 存周报格式与模板）
```

PM 必守：

1. **开工前先读**顶层全部 `.md`（跳过 `README.md`、`weekly_reports/`）并入台账，**再**调度；
2. **汇报必须落盘**：先写 `.harness/weekly_reports/YYYY-Www.md` 再摘要。**文件里没有 = 没汇报**；
3. **每周一份**，文件名 ISO 周编号 `YYYY-Www.md`；同周多次进展**合并进同一份**；
4. **决策闭环**：人类写的每条决策，下一份周报必须回执「已采纳 / 已否决 / 待澄清」；
5. **历史只追加不重写**；写错就新增更正段落并标注日期；
6. 周报随分支提交到当前版本分支（§10.2）。

**周报模板与格式**见 `.harness/weekly_reports/README.md`（单一来源，本文件不重复）。要点：结论先行；正文六段 —— 结论先行 / 本周完成 / 测试结果 / 阻塞与风险 / 下周计划 / 待你处理。

### 1.12 角色指令模板

- **实现 Sub Agent**：`你是 OpenCuda 的实现 Sub Agent。只实现这一个符号：<签名>；只允许修改：<白名单>；前置依赖：<白名单>；禁止：编译、打包、跑测试、与其他 Agent 通信、改白名单外文件、自行 commit/push、改公共头文件；交付：实现 + 单测 + 差分代码 + 交付说明；疑问只问 PM，无法决策就停下来问，不要猜。`
- **构建 / 打包 Agent**：`唯一职责：按 PM 指定配置编译打包；禁止：改任何源文件语义、跑测试、自行扩大构建范围；发现源码错误原样回报 PM，不自行修补；输出：编译日志、产物路径、校验和。`
- **非开发者型（E1–E5）**：`你是<角色名> Sub Agent（非开发者型，§1.13）。只做这一件：<任务>；只允许修改：<白名单>；前置未就绪就不开工，向 PM 报告；禁止：实现 CUDA API、编译、打包、测试、与其他 Agent 通信、改白名单外文件、自行 commit/push；交付：<清单> + 交付说明（§1.7）。`

### 1.13 非开发者型 Sub Agent 清单

M0 另有 5 个，与实现 Sub Agent **平级**，各做一件事。

| # | 角色 | 专属任务 | 产出物 | 前置 |
| --- | --- | --- | --- | --- |
| **E1** | 环境与版本锁定 | 锁定 CUDA / Driver / 框架 / cuDNN 版本 | `VERSIONS.md`、`scripts/setup_env.sh` | 人类给版本 |
| **E2** | 容器化 | 当前分支 CUDA 版本的可复现镜像 | `docker/Dockerfile.cuda<x.y>` | E1 |
| **E3** | 调用图采集 | CUPTI / `LD_PRELOAD` 采集工具与首个调用图 | `tools/callgraph/`、`docs/callgraph/*.json` | E1+E2 |
| **E4** | 差分测试框架 | 官方 vs 本实现的差分框架与**替换 / 还原**工具；必须支持**用例族**（同签名形态一族共用一个探针 + 多用例条目），否则 M7/M8 上千符号没法逐个验收 | `tests/differential/`、替换还原脚本 | E1+E2 |
| **E5** | 官方基线复现 | 在**官方** CUDA 上跑通选定模型，留基线输出 | `tests/models/` 基线资产与输出 | E1+E2 |

规则：E1–E5 **不受 R1 约束**，但各只做自己那一件、**不实现 `src/` 下的 CUDA API**；同样**不得自行编译 / 打包 / 测试**（R4/R5）；**E1 阻塞所有 E**，E1+E2 就绪后 E3/E4/E5 可并行；任务书同样按 §1.6 白名单写清；E2 镜像标签跟随 `BASELINE.md`；E 的产出物是**基础设施**，必须随代码提交并过 CI（§10.4）。

### 1.14 与其他章节的关系

单函数实现流程 → §11.1 ｜ 差分写法与容差 → §9 ｜ 覆盖率字段与更新时机 → §4.2 ｜ 任务粒度 → §4.3 ｜ 红线 → §7 ｜ 人机通道与周报 → §1.11 ｜ Sub Agent 登记表 → §1.15 与 [`docs/agents/`](docs/agents/README.md) ｜ 版本基线 → `BASELINE.md`。

### 1.15 Sub Agent 登记表

> M1 起会有成百上千个 Sub Agent：「这符号谁做的」「这文件谁改过」「哪次踩的坑」不能靠翻会话历史。

**位置**：[`docs/agents/registry.jsonl`](docs/agents/registry.jsonl)（一行一个 JSON，**只追加**）· 字段定义 [`docs/agents/README.md`](docs/agents/README.md) · 查询助手 [`docs/agents/query.py`](docs/agents/query.py)
**核心是 `session` 字段**：后来者可 follow-up 续上当年那个会话，不必从零重建上下文。

PM 义务：① **派单前**追加一行（`status:"dispatched"`），拿到 `session` 回填 `id`，**同时**把 `coverage.csv` 的 `owner` 填该 `id`；② **验收后**回填 `status:"done"`、`verified:true`、`finished`、实际 `commits`、`pitfalls`；③ **失败 / 回退**：`status:"failed"` / `"reverted"` 并在 `pitfalls` 写明原因；④ **只追加，不重写历史行**。

```bash
python3 docs/agents/query.py --symbol cudaMalloc      # 谁做过这个符号
python3 docs/agents/query.py --file tests/differential/
python3 docs/agents/query.py --session ses_xxx
python3 docs/agents/query.py --status doing           # 现在谁在干什么
python3 docs/agents/query.py --pitfall                # 谁踩过坑（复用知识）
```

Sub Agent 侧**不写登记表**（避免并发写冲突），但交付说明必须写清文件 / 符号 / 坑，由 PM 回填。

---

## 2. 项目背景

### 2.1 是什么

开源、功能兼容的 **CUDA 用户态 Toolkit 子集**实现：

- **保留** NVIDIA 的 GPU、固件、内核模块、GSP、Driver（`libcuda.so` / PTX JIT）；
- **重实现** `cuda.run` 中 PyTorch / TensorFlow / JAX **实际调用到**的用户态函数，涵盖 `libcudart` 与 CUDA-X（cuBLAS / cuDNN / cuFFT / cuRAND / cuSPARSE / cuSolver / NCCL）子集；
- **终局**：这些用户态库的**全部**导出函数都由我们实现，转发只是开发期**脚手架**（ADR-006）；
- 兼容基线 **CUDA 13.0**；目标平台 **Ampere（RTX 30 系）及后续**；许可证 **MIT**。

一句话：**让三大神经网络框架跑在 OpenCuda 上。** 不替换驱动、不改固件、不设计硬件。

### 2.2 为什么现在做（作者的三条判断）

1. **零代码编程已发生，人机分工上移**：用户提需求 → 产品整理 → 架构师设计 → 高级工程师拆 feature → 初中级按 feature 落地。SDD/TDD 框架给模型装上「红绿灯」（TDD），把幻觉率压下来。
2. **人类决定上限，模型决定速度**：上下文有限 → feature 之上必须有人类介入。一轮规格闭环 ≈ 1 个 feature ≈ 1 万行 `src`；个人开发者可维护规模 ≈ 10 万行。「提高人与模型的交互效率」（产出可视化、面板化）是隐藏命题。
3. **图框架是判断「一个 end 可用」的通用手段**：把函数当节点、把 `main` 展开成可交互调用流程图，是协作的关键基础设施。

### 2.3 "买办阶级"隐喻（思想实验，非历史或政治论断）

个人开发者的困境是模型越多、管理成本越高；解法是**资源整合** —— 保留不可替代的底座（GPU / 固件 / Driver），只重实现可控可交付的那一层。四步法（**合法与可验证是前提**）：① **找缺口**（终局 = 全部能力；当前按调用图排序）② **判断可得性**（公开文档 / 头文件 / 符号能否自行实现）③ **合法获取信息**（公开漏洞披露、安全研究、合法动态分析、差分测试）④ **逆向逼近**（净室 clean-room，以可验证行为逼近，不接触受保护实现细节）。

> ⚠️ **免责声明（README 原文口径，引用时必须保留）**
> 1. 「农奴」「买办阶级」「大清朝」均为**修辞隐喻**，用于讨论人机协作的管理成本，不指向任何现实群体或政治立场。
> 2. OpenCuda 面向**互操作性、学习与开源生态**的兼容实现，遵循**净室**与**最小必要**，只用公开文档、公开头文件 / 符号、合法动态分析与差分测试获取信息；不参与、不鼓励任何未经授权的攻击、窃取或侵犯知识产权行为。
> 3. 项目保留 NVIDIA 官方驱动、固件与 GPU；CUDA、NVIDIA 等为其各自权利人的商标，本项目与 NVIDIA 无任何隶属或授权关系。

---

## 3. 项目目的

### 3.1 目标

让 **PyTorch / TensorFlow / JAX 跑在 OpenCuda 上**（基线 CUDA 13.0，跑通选定模型）；重实现它们实际调用到的 `cuda.run` 导出函数（`libcudart` + CUDA-X 子集）；**未实现的先转发官方**保证不被单个符号阻塞 —— 但转发是**脚手架**，终局是**全部**导出函数自己实现（ADR-006），只有少数「无法自研」的符号长期转发（如 runtime 内部托管内存登记表接口），且**逐个记录原因**；用**差分测试**逼近官方行为；**锁定版本**并提供可复现环境。

三阶段（§4.5）：阶段 1 把已有强符号做扎实 → 阶段 2 补齐**全部 cuda runtime**（基座，不能漏）→ 阶段 3 补齐剩余 CUDA-X。

### 3.2 范围

| 层 | 是否替换 | 说明 |
| --- | --- | --- |
| 框架层（PyTorch / TF / JAX） | 否 | 直接用官方 |
| 用户态 Toolkit（`libcudart`、CUDA-X） | **是（分阶段全覆盖）** | 终局全覆盖；当前 = 已实现 + 转发兜底 |
| Driver / 内核模块 / GSP / GPU | 否 | 全部保留官方 |

### 3.3 非目标

不替换 Driver / 内核模块 / GSP / GPU；**不追求一次性**全量重实现（按 §4.5 分阶段，终局全覆盖）；**不以性能超越官方为目标**；不做 SASS 逆向、驱动逆向、硬件设计标准或流片；不承诺跨版本普遍兼容，**只承诺锁定组合**。

### 3.4 成功标准（Definition of Done）

1. 选定模型端到端跑通（推理优先，训练次之）；2. 覆盖率报告**清晰区分**「已实现 / 已转发 / 未覆盖」；3. 数值误差落在**事先约定的容差**内（不追求 bitwise）；4. 版本矩阵与一键复现脚本可查可用；5. **（终局，ADR-006）** 每个承载库的官方导出集 **`missing = 0`**，且每个仍为 `W` 的符号都有**记录在案**的「为什么不能自研」（写进 `registry.jsonl` 的 `pitfalls` 与 `full_surface.csv` 的 `notes`）—— **「全绿但一堆说不清为什么还在转发」不算完成**。

---

## 4. 项目里程碑与进度管理

### 4.1 里程碑（对应 README 路线图 P0–P6）

| 里程碑 | 目标 | 验收标准 |
| --- | --- | --- |
| **M0** | 环境与基线：锁版本、容器、调用图工具、差分框架 | 能复现官方基线 |
| **M1** | 转发层 + `libcudart` 最小集（memory / stream / event / module / launch） | 自定义 kernel 与最小 Tensor 程序跑通 |
| **M2** | cuBLAS GEMM（含 cuBLASLt 最小路径） | PyTorch MLP 跑通 |
| **M3** | cuDNN conv / pool / activation 子集 | ResNet 跑通 |
| **M4** | attention / LayerNorm / softmax / GEMM | BERT 或小 LLM 推理跑通 |
| **M5** | TF / JAX 接入 + cuFFT / cuRAND / cuSPARSE / cuSolver（NCCL 可选） | 选定模型在三大框架跑通 |
| **M6** | 热点优化、覆盖率仪表盘、兼容性报告 | 三态清晰、性能基线可追踪 |
| **M7**（阶段 2） | **`libcudart` 全量**（按子系统切批） | 官方导出集 **`missing = 0`**，每个 `W` 都有记录在案的原因 |
| **M8**（阶段 3） | **其余 CUDA-X 全量**，新承载库走 `docs/versions/carriers.toml`（ADR-007） | 每个承载库 `missing = 0`，`T` 占比尽量高 |

> M0–M6 是**能力**里程碑（跑通什么），M7–M8 是**覆盖**里程碑（实现多少）。
> ⚠️ 人类 2026-12-03：**M7/M8 里即使三大框架一次都没调用，也照样要实现** —— runtime 是基座，不能漏基座函数。

**顺序：先推理，后训练**（推理路径短、确定性强，先建立闭环）。

### 4.2 进度度量：覆盖率矩阵是唯一事实来源

**SSOT-1**：`docs/callgraph/coverage.csv`，每个被调用的符号一行：

```
library,symbol,calls,priority,dtypes,shapes,status,owner,impl_path,test_path,tolerance,notes
```

| 字段 | 要点 |
| --- | --- |
| `library` | `libcudart` / `cublas` / `cudnn` / `cufft` / `curand` / `cusparse` / `cusolver` / `nccl` |
| `calls` | 真实模型运行中的调用次数（调用图采集）。⚠️ **口径 = 稳态单次推理**（`calls_after_load`）；TF 含 tracing、XLA 含编译与 autotune，与 PyTorch 不可比（实测 TF/ResNet-50 完整 124019 次，稳态 1330 次） |
| `priority` | `P0` 阻塞 / `P1` 关键路径 / `P2` 长尾 |
| `status` | `uncovered` → `forwarded` → `implemented`（或 `blocked`） |
| `owner` | **填登记表句柄 `SA-xxxx`**（不是 session ID） |
| `tolerance` | 如 `rtol=1e-5,atol=1e-6`；测试必须引用同一份配置 |

**任何实现 PR 都必须同步更新本表**，否则视为未完成。派生指标：覆盖率 = `implemented`/总行数；转发率 = `forwarded`/总行数（**高不是失败，是阶段性状态**，但终局目标 → 0）；**关键路径未覆盖率**（`P0` 且 `≠implemented`）= 「能否跑通」的唯一红线。

**覆盖率的正确用法**（人类 2026-12-02）：**不要为了提高覆盖率而做事。** 分子只数 `implemented`，如实记录状态不会改变分子，**隐瞒才是问题**。分母只放**实测调用图出现过**的符号；框架链接期需要但运行时没调到的**不进矩阵**。**例外**：我们实现了它 → 进 `full_surface.csv`（`binding=T`、`calls` 如实记 `0` 并注明原因）。选任务的依据是「**哪个缺口对让框架真跑起来最关键**」，不是「哪个动作让数字好看」。

#### 4.2.1 第二张表：全量进度表（SSOT-2）

`coverage.csv` 只表达「被调用」，表达不了「还差多少」→ `docs/callgraph/full_surface.csv`（**SSOT-2**，人类 2026-12-03 / ADR-006）：

| 表 | 口径 | 回答 |
| --- | --- | --- |
| `coverage.csv`（SSOT-1） | 实测调用图出现过的符号 | 三大框架跑通没有 |
| `full_surface.csv`（SSOT-2） | 每个承载库的**官方导出全集** | 阶段 1/2/3 走到哪了 |

字段：`library,soname,symbol,binding,stage,observed,calls,owner,notes`，`binding` = **绑定形态**：

| `binding` | 含义 | 判定 |
| --- | --- | --- |
| `T` | 我们自己的**强定义** | ✅ 终态 |
| `W` | 自动生成的**弱桩**（转发官方） | ⚠️ 过渡态，不是完成 |
| `missing` | 官方有、我们**连兜底都没有** | ❌ **缺陷**，一调就动态链接失败 |

**生成**：`python3 tools/coverage/full_surface.py --real-dir <改名副本目录> --prod-dir <产物目录>`，**不手写**；每次 T/W/missing 变化都要重新生成（提交前跑，§0.2）；**`missing` 优先于 `W`**。

### 4.3 任务拆解与执行纪律

一个任务 = 一个 CUDA 函数（或一组强耦合、不可分的函数），`src` 控制在 **~1 万行以内**，超出即拆（与 R1 一致）；**先写测试再写实现**，验收标准先固化成可执行测试；一次只认领一个原子符号族（如「memory 一组」）；**认领即登记**（`owner` + `doing`），认领前先查 §1.15 防重复实现。

### 4.4 风险登记（每次提交前复核）

| 风险 | 应对 |
| --- | --- |
| ABI / 版本（soname、符号版本化、结构体布局） | 锁版本；先做 ABI 兼容性检查脚本 |
| 框架自带 `nvidia-*` 库 / 静态链接 CUDA | 以**实际加载路径**为准定位并替换；必要时改 wheel 内库 |
| cuDNN v8/v9 frontend、engine heuristics；cuBLASLt heuristics | 只做子集，engine 层先转发；差分**记录 heuristics 选择结果** |
| 数值差异（舍入与累加顺序） | 容差测试，**不追求 bitwise** |
| 长尾覆盖膨胀 | 覆盖率矩阵持续维护 + 定期裁剪未使用路径 |
| **导出集缺符号（`missing`）** | 每次构建后跑 `tools/coverage/full_surface.py`，**`missing` 必须为 0 才算一个承载「合格」** |
| 法律与许可 | 净室；只用公开信息；不复制 NVIDIA 代码 |

### 4.5 三阶段路线（ADR-006）

> 人类 2026-12-03：最终目标是**全部导出函数都由我们实现**，转发层是**脚手架**而不是终点。

| 阶段 | 目标 | 完成判据 |
| --- | --- | --- |
| **1** | 把已是强符号（`T`）的做扎实 | 每个 T 都有单测 + 差分用例，无已知行为差异 |
| **2** | **全部 `libcudart`** 由我们实现（按子系统切批） | **硬指标 `missing = 0`** · **软指标 `T` 占比尽量高** |
| **3** | 剩余 CUDA-X（cuBLAS 家族 / cuDNN / cuFFT / cuSPARSE / cuSOLVER / cuRAND / NCCL） | 每个承载库 `missing = 0`，能自研的 `T` 占比尽量高 |

**阶段 2 判据 (a) 覆盖硬、(b) 全自研尽力**的理由：`__cudaRegisterHostVar` / `__cudaRegisterUnifiedTable` 是 runtime **内部记账**接口 —— 不复刻托管内存表就等于**静默改变行为**，比转发**更糟**；`cudaVDPAU*` 依赖宿主 libvdpau。其余大部分 runtime 函数是**薄封装**，自研无障碍。

新增承载库成本（ADR-007）：**加一段 `[carrier.*]` + 放实现**，全部事实集中在 `docs/versions/carriers.toml`。

**执行纪律**：在途 ≤ 3（R14，额度 `HOLD_DISPATCH` 降回 1）；任务 = 一个**函数族**（不违反 R1）；阶段 2 按子系统再按函数族切批；**`missing` 优先于 `W`**；**不因「调用图里没有」就禁止实现**（实现了就进 `full_surface.csv`，`calls` 记 `0` 并注明原因）；覆盖率分子仍只数 `implemented`。

---

## 5. 项目架构

### 5.1 分层图

```text
PyTorch · TensorFlow · JAX
   └─ OpenCuda 用户态 Toolkit 子集（libcudart · cuBLAS · cuDNN · …）
        ├─ 已实现（终局：全部）：OpenCuda kernel / CUTLASS / Triton / 自写 CUDA
        └─ 转发官方 .so —— 开发期脚手架，不是终局（ADR-006）
             └─ NVIDIA 官方 Driver（保留）：libcuda.so · libnvidia-ptxjitcompiler.so
                  └─ NVIDIA 官方内核模块 / GSP 固件 / GPU（保留）
```

### 5.2 四个架构要点

1. **`cuda.run` 与 Driver 是两个包**：只接管 `cuda.run` 这一层用户态库，Driver 包原样。
2. **官方 Driver 是底座**：Context、内存管理、Kernel Launch、PTX JIT 直接用官方 → **不需要自写编译器或驱动**。
3. **未实现就转发**（脚手架）：`dlopen` **改名后**的官方库再 `dlsym` 转发；终局是每个符号都有自己的实现。
4. **cuDNN / NCCL 是独立包**：同属用户态 CUDA-X，纳入同一策略。

### 5.3 转发层机制（`src/forward/`）

全项目最关键的机制。完整实测依据与推导见 [`docs/adr/ADR-001-转发层机制.md`](docs/adr/ADR-001-转发层机制.md)（§3 DT_SONAME、§5.2 部署顺序、§5.3 多库依赖、§5.4 符号版本、§5.5 `$ORIGIN`）。

**六条硬规定**：

1. **改名必须包含改掉副本的 `DT_SONAME`**，不只是改文件名。只改文件名会让 `libcudart.so.13` 在进程里**出现两次** → 任何按 soname 的解析都可能命中**官方那份** → **我们的转发被静默绕过**（最难排查的「假绿」）。`DT_STRTAB` 不重定位 → 新 soname 长度必须 **≤** 原名（≤16 字节）→ **直接复用 `tests/differential/lib/elf_soname.py` 的 `patch_soname()`**。
2. **多库依赖时副本的 `DT_NEEDED` 也要一并改**（M2 实测）：否则加载器把**原版**依赖拉进进程 → 差分变成「官方 vs 官方」，永远全绿 = **假绿**；副本旁还需建「新 soname 同名」的符号链接。
3. **绝对路径 `dlopen("<abs>/libXX.so.N.real", RTLD_NOW|RTLD_LOCAL)`**，**禁 `RTLD_NEXT`**（库被替换后可能找不到原库 / 自递归）；`dlsym` 结果**缓存**。
4. **错误语义必须透传**官方错误码，不伪造成功；**禁止在转发层做任何 ABI 变更**（结构体布局、枚举值、错误码数值与官方严格一致）。
5. **转发层即覆盖率探针**：每个符号的调用计数直接喂 `calls` 字段。
6. **顺序不可颠倒**：① 先 `tools/forward/prepare_real_libs.py` 把官方原件复制成改名副本（原件不动）→ ② 再把 pip 落位的 `libcudart.so.13` **原地替换**成我们的产物 → ③ 框架按 RPATH 加载我们的产物 → 转发到 ① 的副本。颠倒会让转发层去加载**已被替换掉**的路径。

**两个生效前提（实测 CUDA 13.0 / nvcc V13.0.88）**：

- **目标程序必须动态链接 `libcudart.so.13`**。`nvcc` **默认静态链接** runtime（`readelf -d` 无 NEEDED 条目）→ 这种二进制既不会被替换的 `.so` 影响，也拦不住 `LD_PRELOAD`。须满足其一：编译加 `-cudart shared`；目标本来动态链接（**已实测** PyTorch 2.14.1+cu130 的 `libtorch_cuda.so` 是）；或换静态库重链接 / 改 wheel 内库。**E5 开工前必须先 `readelf -d <target>.so | grep NEEDED`**，否则「替换后毫无变化」会被误判成转发层有 bug。
- **注入方式：`LD_LIBRARY_PATH` 对框架无效**。`libtorch_cuda.so` 用 **`DT_RPATH`**（`$ORIGIN/../../nvidia/cu13/lib`），glibc 里 **RPATH 优先于 `LD_LIBRARY_PATH`** → 必须**原地替换** pip 落位的文件（备份 → 替换 → 还原 → 校验，即 `tests/differential/lib/replace_libs.py` 那套）。

> ⚠️ **转发层在终局仍然存在** —— 少数符号**无法自研**（runtime 内部托管内存登记表 `__cudaRegisterHostVar` / `__cudaRegisterUnifiedTable`、依赖宿主 libvdpau 的 `cudaVDPAU*`、已废弃的纹理 / 图形 API）：它们的正确行为就是**转发官方**。判断标准见 [§3.4](#34-成功标准definition-of-done) 第 5 条。

### 5.4 调用图驱动的工作方式（项目核心流水线）

**调用图决定「先做谁」，不决定「做不做」**（ADR-006）：没被框架调过的符号照样进 `full_surface.csv`、照样要实现。**不要按导出符号表盲目实现**。

```text
1 抓调用图（CUPTI / LD_PRELOAD / profiler：库、符号、次数、dtype、shape）
2 建两张表（coverage.csv SSOT-1 · full_surface.csv SSOT-2）
3 按价值排序（priority = 频次 × 关键度 × 难度；排序只决定顺序）
4 实现或转发（先转发保证跑通，再逐个把 W 变 T）
5 差分测试（同一模型在官方与 OpenCuda 上跑，比输出 / 日志 / 性能）
6 回归（固定模型、输入、随机种子与容差，纳入 CI）
```

新增实现请求都应确认符号在调用图中出现过，或说明为何需要它（框架可选路径、用户显式调用）；**阶段 2/3 的符号常常不在调用图里** → 证据来源改为「官方导出表 + 公开头文件声明 + `full_surface.csv` 的 binding / notes」。

### 5.5 模块划分建议

| 模块 | 职责 | 依赖 |
| --- | --- | --- |
| `src/forward/` | 改名库加载、符号转发、调用计数 | 仅 libc |
| `src/common/` | 错误码、日志、ABI 辅助、版本、`driver_init` | 仅 libc |
| `src/libcudart/` | memory / stream / event / module / launch / device / error | forward、common |
| `src/cublas/` `cudnn/` `cufft/` `curand/` `cusparse/` `cusolver/` `nccl/` | CUDA-X（GEMM / conv / FFT / 随机 / 稀疏 / 求解 / 通信） | libcudart、common |
| `src/kernels/` | 自写 CUDA kernel / CUTLASS / Triton 集成 | libcudart |
| `tools/callgraph/` `tools/coverage/` | 调用图采集；覆盖率矩阵生成与校验 | 独立工具链 |
| `tests/` | unit / differential / integration / models | 被测库 |

### 5.6 版本分支与基线

一个 CUDA 版本 = 一个分支，分支名 `<major>_<minor>`；已开放：`13_0`。分支内版本事实只写在 `BASELINE.md` 与 `VERSIONS.md`；**本文件在所有分支逐字节相同**；不承诺跨版本兼容，矩阵外组合 best-effort。详见 [§10.1](#101-分支模型)。

---

## 6. 项目优秀经验

### 6.1 方法论层面

调用图驱动而非 API 列表驱动（§4.2/§5.4）· 先转发后替换（框架永不被单个符号阻塞）· 先推理后训练（§4.1）· 版本锁定换复杂度（§10.1/`VERSIONS.md`）· **差分测试是唯一的行为真相**（不以记忆或猜测为准）· **容差而非 bitwise**（每个算子写明 `rtol/atol`）· TDD 给模型装红绿灯（验收标准先固化成测试）· feature 以上人做主、以下交给模型 · 可视化 / 看图判断可用性（覆盖率仪表盘与调用流程图是核心交付物）· 一个任务 ~1 万行 `src` 以内 · **净室 + 最小必要**（能用公开文档解决就不做动态分析）。

### 6.2 工程层面

- **错误码必须透传**：框架靠精确 `cudaError_t` 分支，伪造成功会让错误在更远处爆炸。
- **ABI 稳定优先于功能丰富**：soname、符号版本化、结构体布局、枚举值与官方严格一致，否则整链路一起崩。
- **一库一文件一职责**，避免「什么都干」的大文件；**先跑通再优化**（优化单独 PR + 性能基线数据）；**测试资产固定**（模型 / 输入 / 种子 / 容差入库）；**文档与代码同 PR**。
- ⚠️ **直连驱动必须自己保证驱动已初始化**：官方 runtime 会惰性 `cuInit`，我们直接 `dlopen`+`dlsym` 调驱动 → 若某符号是**进程的第一个 CUDA 调用**，驱动未初始化 → 返回 **3**（`CUDA_ERROR_NOT_INITIALIZED`），而官方返回业务错误码。**所有驱动直通路径的公开入口都要先调 `EnsureDriverInitialized()`**（`cuInit(0)` 幂等，实测不影响官方 runtime 后续工作）→ 实现见 `src/common/driver_init.{h,cc}`。（2026-12-04 验收发现的**跨批次 P1 缺陷** `ISSUE-0001`，当时 8 个符号受影响。）
- ⚠️ **差分测不出「第一个调用」类问题**：差分的全部用例在同一进程跑，前面的用例已把驱动初始化了 → 进程级状态（驱动是否已初始化、捕获是否开着）**必须用「独立进程 + 只调一个符号」的探针**验。（与「用例必须自清理」是同一纪律的两面，见 [§9.2.1](#921-差分用例的七条硬规矩)。）

---

## 7. 项目约束

> 硬性红线。违反即无效贡献，会被要求回退或重构。

### 7.1 边界红线

❌ 不替换 / 不修改 / 不逆向 NVIDIA **Driver、内核模块、GSP 固件、GPU**；❌ 不做 SASS 逆向与驱动逆向；❌ 不做硬件设计标准、ISA / 微架构、PDK / IP / EDA、流片；❌ 不追求一次性全量重实现（按 §4.5 分阶段，终局全覆盖，转发只是脚手架）；❌ 不以性能超越官方为目标；❌ 不承诺跨版本普遍兼容。

### 7.2 合规红线

❌ 不复制、不反编译、不从官方二进制提取代码；❌ 不引入 NVIDIA 源码或二进制入库（官方 `.so` 只能**运行时作测试基线**）。
✅ 只用公开文档、公开头文件 / 符号、合法动态分析、差分测试；✅ 保持**净室**（依据是「公开可观察的行为」，不是「内部实现细节」）；✅ 引用官方头文件只复制**声明**；✅ `LICENSE`（MIT）只覆盖本仓库自有代码，CUDA / NVIDIA 及其商标仍归各自许可。

### 7.3 工程约束

**ABI**：soname、符号版本化、结构体布局、枚举值必须与官方一致。
**加载路径**：框架 wheel 自带 `nvidia-*`，替系统 CUDA 未必生效 → 以实际加载路径 / 精确 soname 为准。
**静态链接**：需重编译或替换 wheel 内库。
**数值**：所有数值测试必须声明容差；**禁止**把 bitwise 一致当目标或验收标准。
**性能**：优化 PR 必须附可复现的前后数据，无数据不接受。
**CI**：回归必须固定模型、输入、随机种子与容差，可复跑。

### 7.4 协作约束

❌ 未经授权的攻击、窃取、代码复制或规避许可 → 移出项目；❌ 智能体不得自行**合并分支 / 建 PR / 改 tag / 删远端分支 / force push**、改 `LICENSE`、删 README 免责声明；✅ **`git push` 已长期授权给 PM**（§10.5），**Sub Agent 仍不得自行 commit / push**；❌ 未获授权不得改 §3 范围与 §7 红线；✅ 欢迎**可验证**的贡献。

---

## 8. 补充：目录结构与代码约定

### 8.1 目标目录

```text
OpenCuda/
├── AGENTS.md BASELINE.md README.md LICENSE VERSIONS.md
├── .harness/                 # 人机通道：人类写指令 / PM 写周报（§1.11）
├── CMakeLists.txt
├── docs/
│   ├── callgraph/            # coverage.csv（SSOT-1）+ full_surface.csv（SSOT-2）+ 原始 json【分支数据】
│   ├── agents/               # registry.jsonl（★）+ README.md + query.py【分支数据】
│   ├── versions/             # carriers.toml（承载清单，ADR-007）、manifest.lock
│   ├── adr/                  # ADR-NNN-标题.md（规范类，main 拥有）
│   └── reports/              # 覆盖率 / 性能 / 兼容性报告【分支数据】
├── include/opencuda/         # 对外头文件（签名与官方一致）
├── src/{common,forward,libcudart/{memory,stream,event,module,launch,device,error},
│        cublas,cudnn,cufft,curand,cusparse,cusolver,nccl,kernels}/
├── tests/{unit,differential,integration,models}/
├── tools/{callgraph,coverage,forward,quota}/
├── third_party/              # CUTLASS / Triton（按需 submodule）
├── scripts/ docker/ .github/workflows/
```

### 8.2 代码约定

- **语言**：C++17 + CUDA C++（`src/`）；Python 只用于工具、测试编排与差分分析。
- **工具链**：统一 **gcc/g++**，构建与测试一律在 **WSL2（Ubuntu）**；**禁用 MinGW-w64**（ABI 不兼容）；**MSVC 仅**用于必须适配 Windows 原生 ABI 的场景（当前没有）。Windows **仅为宿主**。
- **CUDA 版本**：**13.0 锁定**，以 WSL 内安装的 toolkit 为准；宿主 Windows 上的 CUDA 不参与任何构建与验证。
- **构建目录必须在 WSL 本地 ext4**（如 `~/opencuda-build`），**不要**写在 `/mnt/*`（9p/DrvFs 小文件 I/O 极慢）；**禁止落在仓库根**。已实测两条逃逸路径：① Windows 侧把 `~/...` 当路径 → `~` 不展开、`:` 变私有区字符 **U+F03A**，造出 `C`+U+F03A+`Users22909/`；② `cmake " -G <gen>"` 引号错位 → 造出目录 `' -G'`。**判据：仓库根出现任何 `CMakeCache.txt` 即异常。**
  ⚠️ `git status` 干净 ≠ 干净：`CMakeCache.txt` / `CMakeFiles/` 已被 `.gitignore` 忽略，`git check-ignore ' -G'` 也看不见它；PowerShell `-like 'C?Users*'` 匹配不到 U+F03A → 按**码点**定位、用 `-LiteralPath` 删除：
  `Get-ChildItem -Force | Where-Object { $_.Name.Contains([char]0xF03A) }` → `Remove-Item -LiteralPath ... -Recurse -Force`
- **命名**：公开函数与类型 `PascalCase`（对齐官方，如 `cudaMalloc`）；内部 `snake_case`；宏 `OPENCUDA_` 前缀；文件 `<subsystem>_<topic>.{cc,cu}`。
- **公共头文件**：签名与官方一致，扩展能力用 `opencuda_` 前缀，**不得改官方语义**。
- **实现体模板**：参数校验 → 状态检查 → 分派（本地 / 转发）→ 错误映射 → 计数上报。
- **注释**说明**为什么**这么设计；引用官方行为处注明来源（公开文档章节 / 差分用例编号）。
- `src/` 内**禁止**硬编码绝对路径、机器特定假设、未标注的 magic number；**禁止**静默忽略错误（所有 `cudaError_t` 显式处理）。
- **禁止**用 PowerShell 文本管道（`Get-Content` / `Set-Content` / `Out-File`）改仓库文件：按 ANSI 处理 UTF-8 → **中文损坏**（实测一次改写损坏 111 行）。→ 用 `edit` 工具，或在 **WSL 内**脚本改（`python3` / `sed`）。
- **禁止**压缩 / 精简 `docs/callgraph/*.json`（约 14 MB，占仓库字节 80%）：它们是 `calls`/`dtypes`/`shapes` 的唯一可回溯证据，且 `.interposer.json` 与 `.interposer.pre.json` **成对**才构成「稳态单次推理」口径（人类 2026-12-03；详见 `docs/callgraph/README.md`）。

### 8.3 构建与测试环境约定

主环境 **WSL2 · Ubuntu**（具体版本 / 资源 / 工具链 / 容器见 `BASELINE.md`），Windows 只是宿主。已知坑：

| 事项 | 约定 |
| --- | --- |
| **代理** | WSL **不镜像** Windows 的 localhost 代理；WSL 内 `pip` / `apt` / `docker pull` 一律走**国内镜像源**；不要在 WSL 配 `127.0.0.1` 代理（NAT 下不通） |
| **Docker 权限** | 不在 `docker` 组时 socket 拒绝访问：`sudo usermod -aG docker $(id -un)` + **重新登录**。⚠️ 不要写 `$USER`（`sudo` 的 `env_reset` 会把它变成 **root** → 加错人）；不要用 `sudo docker` 代替（污染容器内文件属主）；第三方安装脚本只建组不加人 |
| **GPU 容器** | `docker run --gpus all`（`nvidia-container-toolkit` 已就位）。⚠️ 官方 `nvidia/cuda` 只有 patch 级标签（13.0 为 `13.0.0`–`13.0.3-devel-ubuntu24.04`，**不存在** `13.0-devel-ubuntu24.04`）；Docker Hub 不可达时本地构建（`FROM ubuntu:24.04` + apt `cuda-toolkit-13-0`）。容器自带独立 Ubuntu 24.04 用户空间，宿主发行版不影响它 |
| **发行版隔离** | 一切系统级改动只在**专用 `Ubuntu-24.04`** 内；**不要**动用户的 `Ubuntu-26.04`（上面有 ComfyUI、1Panel 等） |
| **CUDA 13.0 安装** | **驱动红线**：WSL2 驱动由宿主 Windows 提供，**绝不可在 WSL 内装内核驱动**；**禁装 `cuda` 元包**（12.6–13.3.1 每个版本都依赖 `nvidia-open`）及 `cuda-drivers-*` / `nvidia-driver-*` / `nvidia-open-*` / `nvidia-dkms-*`。**可行**：① 加 NVIDIA `ubuntu2404` apt 源后 `sudo apt install -y cuda-toolkit-13-0`（实测依赖闭包 61 包，**不含内核驱动**，一次装齐 CUDA-X）；② 需要用户态 `libcuda` 时装 `cuda-compat-13-0`（**只含用户态库**）；③ 或容器自带 toolkit |
| **仓库位置** | 源码可留在 `/mnt/d/...`，**构建目录必须 WSL ext4**（§8.2） |
| **官方 CUDA 替换** | 只在容器内或 WSL 专用目录替换还原；**永不**替换 Windows 宿主与 WSL 系统库（[§1.8](#18-测试协调协议pm-执行)）；还原失败 = P0 |
| **跨机验证** | 次验证机（RTX 3090）的结论**必须标注机器与时间**；它是机会性资源，结果不进 CI 门禁 |

---

## 9. 补充：测试与差分测试规范

### 9.1 三层测试

| 层 | 目的 | 要求 |
| --- | --- | --- |
| **unit** | 单个符号行为 | 覆盖错误路径（空指针、非法参数、状态非法） |
| **differential** | 与官方行为一致 | **同一输入、同一设备、同一调用序列**，比返回值、输出缓冲、日志 |
| **integration** | 框架级端到端 | 固定模型 + 输入 + 随机种子，输出在容差内 |

### 9.2 差分测试写法

```text
输入准备 → 官方路径执行 → 存基线（输出 / 错误码 / 日志）
         → 本实现路径执行 → 存结果
         → 比较（数值用容差；错误码要求完全一致；日志可选）
```

- 容差写进 `coverage.csv` 的 `tolerance`，测试代码引用**同一份配置**，**不允许测试与矩阵漂移**；
- **错误码必须完全一致**（不能只比 `cudaSuccess` vs 非 0）；**必须含失败用例**（官方报错的输入，我们也必须报同类错误）；
- 基线与被测跑在**同一进程生命周期的两段**，避免跨机器 / 跨版本状态差异；
- 差分失败时**先怀疑容差设置**，再怀疑实现 —— 两者都要留证据。

> ⚠️ **量级**：终局要覆盖 ~1600 个导出符号，「每个符号手写一条差分」不现实 → 框架必须支持**用例族**：同签名形态的一族符号**共用一个探针实现 + 多个用例条目**（例：`cudaOccupancy*` 4 个符号共用一个探针）。此能力属 **E4** 职责；缺它 M7/M8 会卡在「没法验收」。

#### 9.2.1 差分用例的**七条硬规矩**

> SA-0034 / SA-0035 / SA-0036 攒出来的：每条背后都是一次「差分红了，回头查才发现是用例写错（或实现写错）」。完整案例见 `tests/differential/README.md` §19 与 `registry.jsonl` 的 `pitfalls`。

| # | 规矩 | 为什么 |
| --- | --- | --- |
| 1 | **期望值以「官方在我们这个输入下的返回值」为准** | 照抄别人的实测表 → 那表可能是在另一个入参 / 另一种内存上量的（PM 连栽两次） |
| 2 | **全部用例在同一进程跑** → 会改状态的用例**必须自清理** | 一次没关掉的捕获会污染后面所有用例（实测：后续全变 906/900/0） |
| 3 | **官方会段错误的路径不进差分** | 探针进程崩 → **所有**用例结果都没了 |
| 4 | **不要用伪造句柄**探错误路径 | 官方对伪造的图 / 执行图 / 事件句柄会段错误 → 只能用「合法句柄 + 非法状态」 |
| 5 | **多出参 API 的出参要「原样透传」** | 官方在某些路径只写一部分出参，用局部变量中转会把官方不写的覆盖成 0 |
| 6 | 汇总里的 `cases` = 目录用例数 **× 两侧** | 看汇总先除以 2 才是「我们写了多少条」 |
| 7 | **排队语义 / 状态机只能由单元测试覆盖** | 需要「自旋内核标尺」（带全局写副作用，否则被 JIT 优化掉）+ 每场景独立进程 |

### 9.3 回归资产

`tests/models/` 固定：模型结构或权重来源、输入张量生成脚本、随机种子、期望输出摘要、容差。CI 直接消费，保证回归可复现。

---

## 10. 补充：分支、提交与版本管理

### 10.1 分支模型

```text
origin/main      # 共享规范主线：AGENTS.md / BASELINE.md 模板 / VERSIONS.md / docs/ / scripts/ / .harness/ / .gitattributes
└── 13_0         # 版本分支 = 共享规范 + 本分支 BASELINE.md + 全部实现（= 仓库默认分支）
```

- **工作分支 = 版本分支**（当前 `13_0`）。**`main` 不是工作分支，不得在 `main` 上开工**（它的 `BASELINE.md` 是模板）。
- **每个版本分支只多一份 `BASELINE.md`**，其余共享文件与 `main` **逐字节相同**；**`AGENTS.md` 禁止在任何分支单独修改**。
- **`docs/` 两类要分清**：**规范类**（`docs/adr/`、`docs/versions/`、`scripts/`）由 **`main` 拥有**、各分支逐字节相同；**分支数据类**（`docs/callgraph/` 含 `coverage.csv`、`docs/reports/`、`docs/agents/`）各分支自己维护。
- **共享规范的单一来源是 `main`**：规范类改动**先改 `main`**，再把**同一提交** cherry-pick 到各版本分支（用 SHA，不手改复制）。ADR 若在版本分支新建，**必须**同步到 `main`。
- **默认分支 = `13_0`**（人类 2026-12-03）：GitHub 语言统计只统计默认分支 → 现显示 C++ 51% / Python 30% / Shell 9%。副作用：「Compare & pull request」默认目标变成 `13_0`（本仓库流程不依赖 PR，暂无影响）。改默认分支需仓库管理员权限（`Settings → General → Default branch`）。

**新版本分支流程**：

| 步 | 操作 |
| --- | --- |
| 1 | `git switch -c <major>_<minor> main`，或 `./scripts/new_version_branch.sh <major>_<minor>` |
| 2 | 填写该分支 `BASELINE.md`（把模板换成真实基线） |
| 3 | `VERSIONS.md` 增一节 + 更新分支总览表 |
| 4 | 更新本节与 [§5.6](#56-版本分支与基线) 的分支列表 |
| 5 | 新分支 `src/` 从**转发层**起步 |
| 6 | 提交 `docs: bootstrap <major>_<minor> branch from main` |

> ⚠️ **并行 Agent 工作期间，PM 禁止切换分支。** `git switch` 会把目标分支没有的目录从工作区删掉（`src/` `tests/` `include/` `tools/` `CMakeLists.txt` `docs/adr/`）→ **删掉正在被 Agent 写入的文件**。
> **正确做法：用 git plumbing 把改动提到 `main`**（只动 refs 与对象库，**完全不碰工作区**）：
>
> ```bash
> # ⚠️ 整段放进**子 shell**：`GIT_INDEX_FILE` 泄漏到后面的常规 `git commit`，
> #    等于把「只装了几个文件的索引」当完整目录树提交（周报 §79 的真实事故：tip 只剩 1 个文件）。
> (
>   BLOB=$(git hash-object -w <file>)          # -w 必须，否则 write-tree 报 invalid object
>   TMP=$(mktemp); rm -f "$TMP"
>   export GIT_INDEX_FILE="$TMP"
>   git read-tree main
>   git update-index --add --cacheinfo "100644,$BLOB,<file>"
>   TREE=$(git write-tree); TIP=$(git rev-parse main)
>   # WSL 侧 git 没有 user.name/email → 从现有提交里读身份，不新增全局配置：
>   export GIT_AUTHOR_NAME="$(git log -1 --format=%an 13_0)"
>   export GIT_AUTHOR_EMAIL="$(git log -1 --format=%ae 13_0)"
>   COMMIT=$(git commit-tree "$TREE" -p "$TIP" -F "$MSG_FILE")   # 含中文用 -F <UTF-8 文件>，见 §10.3
>   git update-ref refs/heads/main "$COMMIT" "$TIP"
> )
> # 提交后必查目录树文件数（骤降 = 事故）：
> #   git ls-tree -r --name-only main | wc -l      或   python tools/repo/tree_gate.py
> ```
>
> **plumbing 与常规 `git commit` 不得共用一个进程**；用完 `unset GIT_INDEX_FILE`。

### 10.2 提交前检查

见 [§0.2](#02-每次提交前必做自检)。另：一个提交只做一件事，跨里程碑必须拆开；确认无误提交生成的 `.so`（`.gitignore` 已忽略 `*.so` / `*.a` / `build/`）；**不提交**官方 `.so`、模型权重、大型二进制。

### 10.3 提交信息规范

```text
<type>(<scope>): <简短描述>

<正文：为什么做、怎么做、影响面、验证方式>

<footer: 关联 issue / 里程碑，如 Closes #12, M1>
```

`type`：`feat` `fix` `docs` `test` `refactor` `build` `ci` `chore` `perf`。

> ⚠️ **含中文时，Windows / PowerShell 侧禁用 `git commit -m "中文"`**（人类 2026-12-04）。`-m` 按 ANSI 码页处理 → 中文变 `?` 与半字符，**命令不报错**，损坏直接进历史。
> **正确做法**：提交信息写成 **UTF-8 文件**，`git commit -F <file>`；或在 **WSL 侧**提交（bash 下 UTF-8 直通）。写坏了：**推送前** `git commit --amend -F <file>` 就地修正；**已推出去的**不改写历史，按 §1.11 规则 5 在周报里新增更正段落。
> **同一坑的三个实例**：① `git commit -m "中文"`；② `Get-Content` / `Set-Content` / `Out-File` 改仓库文件（§8.2）；③ 历史遗留的 GBK 字节（例：`.gitignore` 曾有一行注释是 GBK，由 `90828f0` 引入，已于 `a9e2981` 修为 UTF-8）—— 读到时不要当成显示问题。

### 10.4 分支合并规则

实现分支合入版本分支前必须过 CI（构建 + 单测 + 差分回归）；合并要求**覆盖率矩阵已更新**且关键路径未覆盖率不增加；**合并由人工确认，智能体不得自行合并**。

### 10.5 推送策略（人类 2026-12-03 授权：**自由推送**）

> 人类原话：「你有个规律，你喜欢在 5 小时额度用尽后 push 一下，这是个好习惯，那么本项目不再限制你 push，你可以自由地 push 代码。」

- **PM 可自由 `git push`** 到 `main` 与当前版本分支，无每日批次上限（旧上限作废）；
- **仍禁止**：合并分支、创建 PR、改 tag、删远端分支、`--force` / `--force-with-lease`、改 `LICENSE`、删 README 免责声明（**改写已推送历史**属同类动作，只在人类当次明确授权时可执行，且必须在周报里记录，实例见周报 §79-§80）；
- **Sub Agent 仍不得自行 `git commit` / `git push`**。

**「额度窗口用尽」是天然检查点**（值得保留的节奏）：那一刻没有 Agent 在写代码 → 工作树自洽；预检可跑完整；provider 中断随时可能发生（实测 SA-0027 就这样被切断）→ 推上去不怕丢；对齐刷新点就是「继续干活」的起点。

**推送前必做**：`scripts/prepush_check.sh --branches` **全绿才推**（① 敏感信息扫描 ② 共享规范文件在 `main` 与版本分支逐字节一致 ③ 提交信息合规 ④ 产物体检：soname / 导出符号 / 依赖面 ⑤ **目录树体检**：`python tools/repo/tree_gate.py`，提交里文件数骤降即失败；纯 Python + 只读 git，**WSL 与 Windows PowerShell 都能跑**）。

**推送纪律**：`main` 与版本分支**同一批推**；**不推还会被 amend 的提交**（先定稿：测试全绿、验收完成）；推送不碰工作树（与并行 Agent 不冲突）；推完在周报记一笔（哪些分支、哪些提交）。

---

## 11. 补充：智能体标准工作流（Playbook）

> 本节「定位 → 收集证据 → 写规格 → 写测试 → 实现 → 交付 → 编译 → 差分验证 → 汇报」闭环就是本项目**全部**的 SDD 流程，不再叠加第二套框架（理由见 [§11.5](#115-为什么本项目不走-spec-kit--sd-澄清流水线)）。

### 11.1 接一个新任务

```text
[PM]  1 定位目标符号（查 coverage.csv 的状态与 owner；认领前先查 §1.15）
[PM]  2 下发任务书（§1.6）
[Sub] 3 收集证据：调用图 JSON、公开文档章节、官方头文件声明
          ⚠️ 阶段 2/3 的符号常常不在调用图里 → 改用「官方导出表 + 公开头文件声明 + full_surface.csv 的 binding/notes」
[Sub] 4 写规格：输入 / 输出 / 错误语义 / 容差 / 验收命令
[Sub] 5 写测试：先让它红
[Sub] 6 实现：最小可用实现 + 转发兜底
[Sub] 7 交付：源 + 测试 + 交付说明（§1.7），不自行编译或测试
[PM]  8 编译：构建 Agent 唯一执行；失败原文回传
[PM]  9 差分验证：串行调度（替换 → 跑 → 还原 → 校验，§1.8）
[PM] 10 更新矩阵：coverage.csv（PM 统一写）+ 重新生成 full_surface.csv
[Sub]11 修复：按 PM 回传的错误与日志迭代，回到 6
[PM] 12 汇报（§1.10）
```

### 11.2 新增一个 API 实现的检查点

- [ ] 官方公开头文件中有该声明，签名与语义已抄录（**仅声明**）
- [ ] 调用图确认会被调用，或有明确的保留理由
- [ ] 错误码与官方一致（含非法参数的错误值）
- [ ] 未实现路径有转发兜底
- [ ] 单测 + 差分齐备，容差已写入矩阵
- [ ] 转发 / 实现两条路径都能被覆盖率统计观测到
- [ ] 只改动了任务书白名单内的文件
- [ ] 交付说明按 §1.7 写全（含 `pitfalls`）

### 11.3 常见陷阱速查

| 症状 | 高频原因 |
| --- | --- |
| 替换了系统 CUDA 但框架行为没变 | 框架加载的是 wheel 自带 `site-packages/nvidia/*`；或目标静态链接 cudart（§5.3） |
| `dlopen` 后符号自递归 | 用了 `RTLD_NEXT` 而官方库同名 |
| 加载官方库失败 | 依赖同目录其它 `.so` → 绝对路径 `dlopen` + `RTLD_GLOBAL` 依赖 |
| 结构体大小不匹配 | 官方含版本字段 / 对齐差异 → 按官方头文件布局，必要时 `static_assert(sizeof(...))` |
| 数值差一点点就失败 | 容差未按 dtype / 规模设定，误差随规模放大 |
| PyTorch 报 "no kernel image" | 目标架构 `sm_XX` 与 GPU 不匹配 → 编译时覆盖目标架构 |
| cuBLASLt heuristics 行为不同 | 需差分**记录 heuristics 选择**，而非只比结果 |
| 某个符号是进程第一个 CUDA 调用却返回 3 | 驱动未初始化（§6.2） |

### 11.4 遇到不确定时

按优先级自行判断，仍无法判定就**停下来提问，不要猜**：① README / AGENTS.md / `docs/adr/` 是否已有结论 ② 官方**公开文档**与头文件 ③ 差分测试的**实测行为** ④ 类比项目（如 ZLUDA）的**公开**做法。提问对象按角色定：Sub Agent 只问 PM（R3），PM 汇总后再决定要不要打断人类。**不要**用反编译、查看官方二进制、复制第三方闭源代码来消除不确定性。

### 11.5 为什么本项目不走 Spec Kit / SD-澄清流水线

**结论：不引入 Spec Kit（`/speckit.*`）与规格澄清流水线**，§11.1 的闭环就是全部流程；任何 Agent 不得擅自引入第二套框架。

① Spec Kit 适用于「需要大量讨论、Feature 模块众多」的场景，那里人类是路由与产品经理 —— 本项目人类**只读 `.harness/`**（R12），不参与逐个任务定义；② OpenCuda 是**逆向工程不是功能开发**，目标明确、无明显 Feature 边界，工作流简单、暴力、烧 Token，`README.md` §3 的蓝图已经是规格；③ 规模维度不同：本项目 Sub Agent 数量已超人类扁平化管理上限，必须由 PM 全权调度（R11）；④ 判据是「人自己都没想清楚」才需要 `speckit.clarify` —— 本项目**想清楚了**，缺的是**执行量**不是讨论。

「讨论」的需求已有去处：技术不确定性 → §11.4 + 停下来提问；人类想改方向 → `.harness/` 顶层（§1.11）；人类要拍板 → 周报「需要你决策」给选项 + 推荐项。**唯一例外**：某任务的**范围本身**有歧义（例如「这符号该转发还是该实现」），PM 就该符号单独澄清后再派单 —— 这是任务书【验收标准】该写清的事，不构成引入整套框架的理由。

---

## 12. 补充：文档、沟通与术语

### 12.1 文档分层

| 文档 | 面向 | 更新时机 |
| --- | --- | --- |
| `README.md` | 所有人 | 目标 / 范围 / 路线图变化 |
| `AGENTS.md`（本文件） | 智能体 / 协作者 | 规范与流程变化（**改 `main`，再同步各分支**） |
| `BASELINE.md` | 智能体 / 协作者 | 版本分支基线变化（各分支独立） |
| `docs/callgraph/coverage.csv` | 实现者 + 管理者 | **每次实现 PR 必更新**（SSOT-1） |
| `docs/callgraph/full_surface.csv` | 实现者 + 管理者 | **每次实现 PR 必更新**（SSOT-2，由 `tools/coverage/full_surface.py` 生成） |
| `docs/adr/` | 所有人 | 重要技术决策（背景 / 决策 / 后果） |
| `VERSIONS.md` | 所有人 | 版本锁定变化 |
| `.harness/` | 人类 ↔ PM | 人类写指令 / PM 写周报（§1.11） |

### 12.2 沟通原则

**结论先行**（能不能做 / 怎么做 / 风险在哪，再给细节）· **结论要有证据**（文件路径、命令输出、测试结果或公开文档章节）· **不确定就明说**（标「待验证」+ 验证方法）· **不夸大**（覆盖率、性能、兼容性都标测量条件）。

### 12.3 术语（与 README 附录 A 对齐）

`libcudart` / CUDA-X / Driver API / PTX / SASS / 转发 / ABI / soname / 调用图 / 差分测试 / 净室 / CUTLASS / Triton / CUPTI / ReAct / SDD / TDD。术语表以 `README.md` 附录 A 为准，本文件不重复展开。

---

## 13. 当前分支基线

> **版本事实不在本文件里。** 每个版本分支的基线（CUDA / GPU 架构 / Driver / 框架 / CUDA-X 版本）在同目录的 **`BASELINE.md`**（一份分支一份，随分支变化）。

| 要查什么 | 去哪儿 |
| --- | --- |
| 当前分支锁定的 CUDA / GPU / Driver / 框架版本 | **`BASELINE.md`** |
| 全部版本分支的横向矩阵 | `VERSIONS.md` |
| 当前里程碑与进度度量 | [§4](#4-项目里程碑与进度管理) · `docs/callgraph/coverage.csv` |

规则：① 本文件在所有分支完全一致，任何分支不得单独修改；② 分支特定事实一律写进 `BASELINE.md`；③ 新建版本分支只需填 `BASELINE.md`（§10.1）；④ `BASELINE.md` 文件名各分支相同，靠所在分支区分；⑤ **切换分支后必须重新核对 `BASELINE.md`**，不要凭上一分支的记忆行事。
