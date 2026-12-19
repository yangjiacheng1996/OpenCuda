# docs/understanding/compat/perf-variance.md

> **族**：独立基座兼容层（compat）· 性能方差 characterization（夯实方向 B）。**状态**：SA-0172 首稿（2026-12-19）。
> 前置 = `device-gemm-deepopt.md`（SA-0170：pipe kernel + 单 GEMM 残余 1.4-2.2× + 坑 7 热噪声纪律）
> + `2026-12-18-sa-0171-capstone.md`（最终验收 24 PASS / 3 REVIEW——REVIEW 全为性能波动类）。
> 六段式（目标边界 / 黑盒模型 / 差分验证记录 / 开放问题 / 坑 / 来源），每条结论标来源。
> PM 策展；SA 经 PM 提交发现。

---

## 1. 目标边界

**本单（SA-0172 / T-foundation-perf-variance）= 独立基座第十九单 · 性能方差钉死
（夯实方向 B）**。SA-0171 capstone 有 2-3 项性能 REVIEW（文本 prefill 1.26× / 视觉 tower
1.20× / prefill4 1.15-1.54× / 多页 0.92-1.23× 方向翻转）——代码 md5 恒排除回归，但
**运行间方差 vs 真实敏感未定死**。本单 = 严格统计 characterization：

- **方法**：交错（interleaved A/B，对序每轮翻转）+ 冷却（cooled：idle check + cooldown
  + 逐 run 环境记录）+ 多 run 统计（**N=15 run/轴/栈**，90 测量 run + 6 smoke 丢弃）
  + 显著性判定（合并 stddev 三档规则 + Welch t + Cohen's d）；
- **轴**：文本（Qwen2.5-1.5B prefill 121tok / decode / generate）+ 视觉（MinerU tower /
  prefill / prefill4 / 多页 / decode）+ 单 GEMM 微基准（7 形状族 × linear/mm × bf16，
  m=121 模型路径）+ 对照基线（decode/generate 已知平价 = 方法学校准）；
- **产出**：每轴统计表 + 钉死结论（真实敏感 vs 噪声）+ 单 GEMM 残余判定 + C 方向建议。

**不做**（bounded）：❌ 零产品代码改动（真实敏感轴 → 如实上报 PM 作 C 输入，本单不改）；
❌ 不下载 / 不实现 cudnn / 不碰系统库 / 不做 venv 替换；测量仪器 = **既有已证探针逐字复用**
（sa0166 文本吞吐 / sa0169 视觉电池 / sa0167 GEMM shapes）——与 SA-0166/0167/0169/0170
记录值同口径可比；新增仅 `tests/sa0172_*`（runner + 分析器 + 自检）+ 本档 + 报告。

**红线遵守**：净室 §2（纯黑盒计时，公开方法）；决策 3 绿地（零 src/forward/ 引用；对照官方
= TEST-ONLY 无 preload）；GPU 纪律（跑前 idle check + 全电池串行 + 逐 run 温度/时钟/功耗记录
+ 冷却间隔）；不自行 commit/push（PM 独立复跑后落盘）。

---

## 2. 黑盒模型（方法学 + 每轴统计表）

### 2.1 方法学（`sa0172_run_variance.sh` + `sa0172_analyze.py`）

- **交错**：每轴块内两栈逐 run 交替；**对序每轮翻转**（奇数轮 O→F，偶数轮 F→O）——
  两栈经历相同时间序列环境，热/时钟/宿主漂移在配对内抵消；
- **冷却**：每 run 后 = 等 GPU 空闲（无 compute apps，上限 90s）+ cooldown 12s；
  逐 run 记录 nvidia-smi 环境行（温度/SM 时钟/显存时钟/功耗/利用率/显存占用，pre+post）；
- **多 run 统计**：N=15 测量 run/轴/栈（+ 1 smoke/块/栈丢弃——吸收块级冷启动；探针内部
  自带 warmup：计时段前 generate 4 tok / warmup reps / 输入闭包外预建 = SA-0167 坑 2
  计时闭包纪律逐字继承）；
- **显著性**（任务书规则）：|Δ| > 2×合并sd → **SIGNAL**（真实）；合并sd < |Δ| ≤ 2×sd →
  **WEAK**（带内）；|Δ| ≤ 合并sd → **NOISE**（方差）。辅以 Welch t（t, df, 双侧 p——
  不完全贝塔自实现，venv 无 scipy）+ Cohen's d 效应量；
- **统计自检**（`sa0172_selftest.py`，无 GPU）：t 分布 p 值对照教科书值（t=2.048/df=28 →
  p≈0.05 ✓）+ 解析器逐探针格式 + 合成 run dir 端到端——**全绿后才发射电池**；
- **正确性锚**：90 测量 run 期间跨栈 token 门全 AGREE（MinerU REAL-TOKENS `[50712,1593,
  151645]` / S6a-TOKENS / 文本 GENERATE-TOKENS 64 tok 链）——测量未扰动正确性。

**环境记录**（run `20261219-124213`，2026-12-19 12:42–13:14，32.3 min，96/96 rc=0）：
温度 47-59°C · SM 时钟 1470-2565 MHz（81/96 post 样本 ≥2400 = boost 主导）· 双栈同序列
暴露。事后相关分析：r(温度,值) / r(时钟,值) 弱且混合（|r|≤0.6，n=15）——**会话内方差非
温度/时钟单因子主导**（post-hoc 采样分辨不了 run 内 P-state 动态 = 方法学边界，坑 3）。

### 2.2 TEXT 轴（Qwen2.5-1.5B，121tok prompt——探针 `[:, :128]` 切片实为 no-op，
真实 tokenize = 121 tok，与 SA-0167 m=121 几何同源）

| 指标 | 官方 mean±sd (CV) | FULL mean±sd (CV) | 比值 F/O | Δ | 合并sd | d | t (df) | p | 判定 |
|---|---|---|---|---|---|---|---|---|---|
| prefill (ms) | 32.04±2.80 (8.7%) | 39.51±2.75 (7.0%) | **1.233** | 7.47 | 2.77 | 2.69 | 7.38 (28.0) | <1e-4 | 🔴 **SIGNAL** |
| decode (tok/s) | 40.35±1.61 (4.0%) | 41.01±1.40 (3.4%) | 1.016 | 0.66 | 1.51 | 0.44 | 1.19 (27.4) | 0.243 | 🟢 NOISE |
| generate (tok/s) | 40.39±1.29 (3.2%) | 40.32±1.33 (3.3%) | 0.998 | -0.07 | 1.31 | -0.06 | -0.15 (28.0) | 0.878 | 🟢 NOISE |
| generate wall (ms) | 1585.97±52.33 | 1588.98±52.01 | 1.002 | 3.01 | 52.17 | 0.06 | 0.16 (28.0) | 0.876 | 🟢 NOISE |

分布（median/min/max 全表见 `variance_stats.md`）：prefill O 28.25-36.86 / F 35.72-45.48
（**分布不重叠**——SIGNAL 的直观证据）；decode/generate 双栈分布大幅重叠。

### 2.3 VISION 轴（MinerU2.5-Pro-1.2B qwen2_vl）

| 指标 | 官方 mean±sd (CV) | FULL mean±sd (CV) | 比值 F/O | Δ | 合并sd | d | t (df) | p | 判定 |
|---|---|---|---|---|---|---|---|---|---|
| tower (ms) | 41.06±4.19 (10.2%) | 47.65±3.03 (6.3%) | **1.161** | 6.59 | 3.66 | 1.80 | 4.94 (25.5) | <1e-4 | 🟡 WEAK* |
| prefill wall (ms) | 65.50±3.63 (5.5%) | 71.73±4.57 (6.4%) | **1.095** | 6.22 | 4.13 | 1.51 | 4.13 (26.6) | 0.0003 | 🟡 WEAK* |
| prefill4 (ms) | 133.94±9.52 (7.1%) | 179.43±13.01 (7.2%) | **1.340** | 45.49 | 11.40 | 3.99 | 10.93 (25.7) | <1e-4 | 🔴 **SIGNAL** |
| 多页 (pages/s) | 4.07±0.12 (2.9%) | 4.38±0.17 (3.8%) | 1.078 | 0.32 | 0.14 | 2.19 | 6.00 (25.2) | <1e-4 | 🔴 **SIGNAL**（我方快） |
| decode (tok/s) | 44.70±2.05 (4.6%) | 52.24±2.63 (5.0%) | 1.169 | 7.54 | 2.36 | 3.20 | 8.75 (26.4) | <1e-4 | 🔴 **SIGNAL**（我方快） |

\* tower / prefill wall = 合并 stddev 规则 WEAK 带（1.8σ / 1.5σ），但 Welch t 高度显著
（p<1e-3）且方向与 SA-0170/0171 记录恒（1.17-1.20× / 0.97-1.21×）——**真实但小**的 gap。
多页/decode 比值 >1 = **我方快**（throughput 方向）；两者把 capstone 的「方向翻转 REVIEW」
钉死为**我方快**（0.92×/0.95× 事件 = 电池尾部噪声，见 §3.2）。

### 2.4 单 GEMM 微基准（m=121 模型路径形状，bf16，dev_us，cuda events，N=15×2 栈）

**linear 路由（模型路由：Lt+bias）**：

| 形状族 | 官方 mean±sd (CV) | FULL mean±sd (CV) | 比值 F/O | d | t (df) | p | 判定 |
|---|---|---|---|---|---|---|---|
| q_proj | 33.8±2.1 (6.3%) | 71.8±8.7 (12.1%) | **2.126** | 6.02 | 16.48 (15.7) | <1e-4 | 🔴 SIGNAL |
| k_proj | 21.0±6.2 (**29.6%**) | 19.7±0.9 (4.4%) | 0.937 | -0.30 | -0.82 (14.5) | 0.428 | 🟢 NOISE |
| v_proj | 27.2±7.3 (**26.9%**) | 20.0±2.0 (10.1%) | 0.736 | -1.34 | -3.66 (16.1) | 0.002 | 🟡 WEAK（我方快） |
| o_proj | 36.8±8.0 (21.7%) | 71.0±7.8 (11.0%) | **1.931** | 4.34 | 11.87 (28.0) | <1e-4 | 🔴 SIGNAL |
| gate_up | 139.3±6.9 (4.9%) | 260.5±13.4 (5.1%) | **1.870** | 11.42 | 31.27 (20.9) | <1e-4 | 🔴 SIGNAL |
| down | 139.7±1.7 (**1.2%**) | 273.9±6.8 (2.5%) | **1.960** | **26.92** | 73.71 (15.8) | <1e-4 | 🔴 SIGNAL |
| lm_head | 2491.5±216.5 (8.7%) | 3902.1±353.4 (9.1%) | **1.566** | 4.81 | 13.18 (23.2) | <1e-4 | 🔴 SIGNAL |

**mm(x, w.t()) 路由（classic T/N）**：同模式（q 2.223 / o 2.171 / gate_up 1.898 /
down 1.904 / lm_head 1.519 全 SIGNAL；k 0.802 / v 0.799 WEAK 我方快）。fp32 行同采
（Kahan 轴 = OQ-58 独立决策，非本单方差问题，不入表）。

**关键观察**：① down = 本研究最显著效应（d=26.9；官方 CV 仅 1.2% = 极稳，我方 2.5%——
1.96× 是铁的真实，不是方差）；② 大形状族（gate_up/down/lm_head）CV 1-9% = 微基准本身
安静，gap 远超噪声带；③ **官方小 n 形状（k/v_proj）CV 20-30% = 双峰 dispatch**
（官方 min-max 13.3-38.8µs）——小 n 比值跨会话不稳（坑 4），我方侧反而稳（CV 4-10%）
且更快/平价。

---

## 3. 差分验证记录（钉死结论）

### 3.1 钉死结论总表（真实敏感 vs 噪声）

| 轴 | 今日实测比值 | 判定 | 记录带（SA-0170/0171） | 钉死结论 |
|---|---|---|---|---|
| 文本 prefill | **1.233×** | 🔴 SIGNAL (d=2.69) | 1.26-1.33× | **真实敏感**（GEMM 主导，C 靶 #1） |
| 文本 decode | 1.016× | 🟢 NOISE | 0.98 平价 | 平价确认（方法学校准 ✓） |
| 文本 generate | 0.998× | 🟢 NOISE | 96.1-99.9% | 平价确认（方法学校准 ✓） |
| 视觉 tower | 1.161× | 🟡 WEAK*（Welch 显著） | 1.17-1.20× | **真实但小**（C 靶 #3） |
| 视觉 prefill | 1.095× | 🟡 WEAK*（Welch 显著） | 0.97-1.21× | **真实但小** |
| 视觉 prefill4 | **1.340×** | 🔴 SIGNAL (d=3.99) | 1.15-1.54× | **真实敏感**（REVIEW 定死：真实 gap ~1.3× + 环境方差叠加；C 靶 #2） |
| 多页吞吐 | 1.078× 我方快 | 🔴 SIGNAL (d=2.19) | 0.92-1.23× 翻转 | **方向钉死 = 我方快**（capstone 0.92× = 电池尾部噪声事件；REVIEW 关闭） |
| 视觉 decode | 1.169× 我方快 | 🔴 SIGNAL (d=3.20) | 0.95-1.20× 翻转 | **方向钉死 = 我方快**（REVIEW 关闭） |
| 单 GEMM down/gate_up/q/o/lm_head | 1.57-2.13× | 🔴 SIGNAL (d=4.3-26.9) | 残余 1.4-2.2× | **真实，非方差**（见 §3.3 = C 关键输入） |
| 单 GEMM k_proj/v_proj | 0.74-0.94× | NOISE/WEAK 我方快或平价 | k 0.69-1.50× | 官方侧双峰 dispatch 主导比值不稳（坑 4）；我方无 gap |

### 3.2 REVIEW 项 + grounding 轴处置（SA-0171 三门 REVIEW = 两轴 → 本单定死）

1. **prefill4 1.15-1.54×**（REVIEW，方差最大嫌疑）→ **真实 gap ~1.3×**（今日 1.340×，
   d=3.99，分布不重叠）；历史 1.15-1.54 散布 = 真实 gap + 会话环境方差叠加。**非纯噪声**，
   亦非代码回归（md5 恒）——C 靶 #2；
2. **多页 0.92-1.23× 方向翻转**（REVIEW ×2 门：吞吐 + 方向门）→ **方向 = 我方快**
   （今日 1.078×，d=2.19，p<1e-4；与 SA-0170 记录 1.23× 我方快 + 复测 1.14× 一致）。
   capstone run 内 0.92× = **电池尾部热噪声事件**（SA-0170 坑 7 家族实证：S6b 在
   30+ min 连续电池尾部）——交错+冷却方法学下不复现。**REVIEW 关闭，非问题**；
3. **文本 prefill**（任务书 grounding 待钉死轴；capstone 1.33× 为带内 PASS，非 REVIEW 门）
   → **真实敏感**（今日 1.233×，d=2.69；记录带 1.26-1.33 同带）——不是方差。**C 靶 #1**。

### 3.3 单 GEMM 残余 1.4-2.2× 判定（C 的关键输入）

**判定：真实（SIGNAL），非方差。** 证据：① 五族（q/o/gate_up/down/lm_head）全 SIGNAL，
d=4.3-26.9（合并 stddev 规则的 4-27 倍）；② 微基准本身安静（大形状 CV 1-9%——比模型级
轴更干净）；③ down 官方 CV 1.2% + 我方 2.5%，1.96× 比值铁实；④ 两路由（linear/mm）同
模式互证；⑤ 与 SA-0170 记录带（1.46-2.18×）一致。**残余 = NVIDIA 深度调优壁垒**
（官方 18-44 TFLOPS vs 我方 pipe 9-23 TFLOPS；SA-0170 OQ-62：3 级流水线 / 256×128 tile /
MMA 指令排布），不是测量噪声。

**模型级传导估算**（诚实口径）：文本 prefill Δ = 7.47ms（实测）；按族 Δ×层数加权
（28 层，gate_up 按 gate+up 双 GEMM 计）≈ 13.7ms（微基准 boost 时钟口径，run 内混合会
略低）——**同量级且 GEMM 主导**：prefill gap 基本由 GEMM gap 构成（与 SA-0170 归因
down 37% + gate_up 25% + lm_head 11% 一致）。关单 GEMM gap 会直接缩文本 prefill /
prefill4；decode/generate/多页已平价或我方快，C 不触碰（GEMV 路径 SA-0170 未动）。

### 3.4 C 方向建议（SA-0172 → PM）

1. **C 前提成立**：单 GEMM 残余真实（§3.3）；模型级最后真实 gap = 文本 prefill 1.23× +
   视觉 prefill4 1.34×（+ tower/prefill 1.10-1.16× 小 gap），全为 GEMM 主导——**C 有明确
   靶**，非无的放矢；
2. **靶轴优先级**（加权 gap 贡献）：**down + gate_up**（最大，与 SA-0170 归因 37%+25%
   一致）> lm_head > q/o_proj > tower 形状类。**不追** k/v_proj（官方侧双峰 dispatch 主导
   比值，我方已快/平价）；**不追** (N,N) 存储（模型路径不经过，OQ-61）；
3. **收益上限诚实估算**：全关（→1.0×）→ 文本 prefill 可达平价（GEMM Δ ≈ prefill Δ 全量）；
   现实目标（→1.3×）→ 文本 prefill ~1.1× / prefill4 ~1.2×。**壁垒诚实**：SA-0170 已把
   4.5-13× 收到 1.4-2.2×，剩余 = 官方深度调优（3 级流水线 / 大 tile / MMA 排布）——
   深 kernel 工程，收益不确定（OQ-62）；
4. **与 SA-0170 A.2 的关系**（诚实修正）：SA-0170 建议「单 GEMM 不立项（边际收益小）」
   基于**视觉 prefill 1.01×**；本单数据显示**文本 prefill 1.23× + prefill4 1.34× 仍是
   真实 gap**（且 GEMM 主导）→ 修正为「**立项合理**，scope = down/gate_up pipe 深化，
   靶 = 文本 prefill / prefill4 收敛」。**PM 决策**；
5. **若 PM 目标是「全轴平价或偏优」——已达成**（本单：decode/generate/k_proj 平价 +
   多页/视觉 decode 我方快 + 其余真实 gap ≤1.34×）——C = 锦上添花（关最后真实 gap），
   非救火。

### 3.5 方法学校准（对照基线验证）

已知平价轴（文本 decode 0.98× / generate 96-99.9% 记录）本单测出 NOISE（1.016× /
0.998×，p>0.24）——**方法学不在平价轴上制造假信号**；已知真实轴（prefill/prefill4/
单 GEMM）测出 SIGNAL——**也不漏真实信号**。双向校准通过 = 判定规则可信。

### 3.6 产物完整性（本 run）

- 96/96 rc=0（90 测量 + 6 smoke）；git status before == after（零产品代码改动实证）；
  双 compat 四产物 md5 pre == post == SA-0170/0171 记录恒（`01d2ccba…` / `0ea54c9b…` /
  `37967259…` / `df4ba572…`）；
- token 门 3/3 AGREE（90 run 跨栈跨 run 恒同）；
- run dir = `$HOME/sa0172-work/variance/20261219-124213/`（manifest.tsv + env.csv +
  96 日志 + variance_stats.md + artifacts_pre/post.md5 + git_status_before/after）。

---

## 4. 开放问题

- **OQ-63（新，C 输入）**：prefill4 gap（45.5ms）≫ 单 prefill gap（6.2ms）+ tower gap
  （6.6ms）——4 图路径 GEMM gap **超线性放大**（patch 数 ×4 → m 更大 → 更 compute-bound
  → 比值更大）。本单微基准只覆盖 m=121（文本形状）；**C 应补大 m 形状类微基准**
  （视觉 tower/merger 类 m≈256-1024+），否则靶轴量化缺视觉侧输入。
- **OQ-64（新，记录）**：官方小 n GEMM（k/v_proj）双峰 dispatch（官方 CV 20-30%，
  SA-0170 e2「官方小形状 dispatch 也有差态」实证）——小 n 比值跨会话不稳；任何以
  k/v_proj 单点比值为据的结论都不可靠（本单已按 N-run 统计规避）。
- **OQ-65（新，方法学边界）**：post-hoc 环境采样（post-run nvidia-smi）分辨不了 run 内
  时钟动态 → 温度/时钟相关分析弱且混合；会话内方差残差归因（宿主/分配器/P-state 转换）
  超出本单能力（WSL 无 run 内高频采样手段）——如实记录，不装归因。
- **OQ-60/61/62/58/59（沿前单，不变）**：split-K（OQ-60，PM 数值语义）/ (N,N) 流水线
  （OQ-61，不行动）/ 单 GEMM 壁垒深钻（OQ-62，**本单 §3.4 修正为立项合理，PM 决策**）/
  fp32 Kahan（OQ-58）/ conv bias 病态（OQ-59）。

---

## 5. 坑（最贵的知识）

1. **运行中编辑 shell 脚本 = 语法错误**（本单首发电池实证）：bash **增量读取**脚本
   （维护文件偏移），运行中改文件尺寸 → 偏移错乱 → 「line 188 syntax error」（而 `bash -n`
   全绿、smoke 阶段正常跑完）。该 run 只产生 6 个 smoke（丢弃项），零测量数据污染，从头
   重跑。修法：**runner/analyzer 发射前定稿 + 自检**（本单照此：selftest 全绿后才发射，
   二发 96/96 rc=0）。教训：跑着的脚本不可编辑，改动进下一 run。
2. **PowerShell 吃 `$` 复发 ×2**：awk `$5` → `\,`、`$?` → `True`（rc 全变布尔）——状态
   检查命令一律避 `$` 或脚本文件化（沿前单坑④家族）。
3. **post-hoc 环境采样 ≠ run 内环境**：post-run 温度/时钟采样与测值相关弱且混合
   （|r|≤0.6）——不代表热/时钟无影响（run 内 P-state 动态采不到），代表**该协变量无法
   解释方差**。方法学边界如实记录（OQ-65），不硬归因。
4. **官方小 n GEMM 双峰（CV 20-30%）**：k/v_proj 官方侧 min-max 差 2-3 倍（dispatch
   不稳）——单点比值不可信，N-run 统计 + d/p 判定才可靠（本单判定规则的价值实证）。
5. **绝对值跨会话漂移、比值稳**：今日双栈绝对值较记录 +5-15%（机器状态：官方文本
   prefill 32.04 vs 记录 27.37-29.59），但**比值全落记录带内**——跨会话比较用比值口径；
   capstone 绝对值 ±15% 门跨会话脆弱（建议 PM 考虑比值带门，见报告 §4 PM 决策项）。
6. **探针复用 = 可比性红利**：仪器逐字复用已证探针（非新写测量代码）→ 与记录值同口径 +
   零新方法学 bug 面；本单新增代码全在编排/统计层（runner + analyzer + selftest）。

---

## 6. 来源

| 结论 | 来源 |
|------|------|
| 全部统计数字（mean/sd/CV/median/min/max/Δ/d/t/p/判定） | `sa0172_analyze.py` → `$HOME/sa0172-work/variance/20261219-124213/variance_stats.md`（90 测量 run 逐 run 原始值在附录） |
| 方法学（交错+冷却+N-run+显著性+自检） | `tests/sa0172_run_variance.sh` + `tests/sa0172_analyze.py` + `tests/sa0172_selftest.py`（t 值对照教科书 + 解析器 + 端到端合成） |
| 记录带对照（1.26-1.33× / 1.15-1.54× / 0.92-1.23× / 残余 1.4-2.2×） | 任务书 SA-0172 §〇 + `2026-12-18-sa-0171-capstone.md` §2.2 + `device-gemm-deepopt.md` §3.3 |
| GEMM 主导 prefill gap 传导估算 | 本单 §2.4 形状级 Δ×层数加权 + SA-0170 归因（`device-gemm-deepopt.md` §2.1：down 37.2% / gate_up 25.2%） |
| 环境记录（温度 47-59°C / 时钟 1470-2565 MHz / 96 rc=0 / md5 恒） | run dir `env.csv`（pre/post ×96 run + 冷却采样，post 样本 192）+ `manifest.tsv` + `artifacts_pre/post.md5` + `git_status_before/after.txt` |
| 首发电池崩溃事故（坑 1） | `~/sa0172-console.log`（line 188 syntax error）+ run dir `20261219-123859`（仅 6 smoke） |

> 净室声明：全部数据来自**黑盒计时**（复用已证探针跑 torch/transformers 真实模型 +
> cuda events + perf_counter）+ 公开 nvidia-smi 环境查询；零反编译/提取官方二进制；
> 对照官方 = TEST-ONLY（无 preload 链官方 wheel，探针内建 maps 断言）；零 src/forward/
> 引用（git status 门 + 绿地纪律沿前单）；venv + 模型只读；零下载（HF_HUB_OFFLINE=1）；
> 不碰系统库 / 不做 venv 替换（LD_PRELOAD 沿前单）；零产品代码改动（本单新增仅
> tests/sa0172_* + 2 文档）。PM 独立复跑核验后落盘——不伪造纪律沿全部前单。