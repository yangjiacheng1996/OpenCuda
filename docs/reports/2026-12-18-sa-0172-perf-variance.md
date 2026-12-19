# SA-0172 报告 · T-foundation-perf-variance · 性能方差钉死（夯实方向 B）

> **日期**：2026-12-19 · **分支**：`13_0`（开工 `git branch --show-current` 实证）· **SA**：SA-0172
> **任务书**：`docs/agents/taskbooks/SA-0172.md` · **理解文档**：`docs/understanding/compat/perf-variance.md`
> **治理**：不自行 commit/push；PM 独立复跑核验后落盘。本报告 = 交付说明主体（全文发回会话）。
> **性质**：纯测量 + 统计分析，**零产品代码改动**（新增仅 `tests/sa0172_*` ×3 + 2 文档；
> 测量仪器 = 既有已证探针**逐字复用**）。

---

## 0. 一句话结论

**方差钉死（90 测量 run，N=15/轴/栈，交错+冷却+显著性判定）——SA-0171 的 REVIEW 项全部
定死**：① **视觉 prefill4 1.340×（d=3.99）= 真实敏感**（REVIEW 定死：真实 gap ~1.3×，
非纯噪声非回归；连同任务书 grounding 轴**文本 prefill 1.233×（d=2.69）= 真实敏感**——
两者 = C 的靶）；② **多页 1.078× / 视觉 decode 1.169× = 我方快（SIGNAL 钉死方向）**
——capstone 多页 0.92× / 方向门 92% REVIEW = 电池尾部噪声事件，**关闭非问题**；
③ **单 GEMM 残余 1.4-2.2× = 真实非方差**（down 1.96× d=26.9 全研究最显著效应；
五族全 SIGNAL，CV 1-12%）——**C 前提成立**。对照基线校准通过（已知平价轴 decode/
generate 测出 NOISE p>0.24 = 方法学不造假信号；已知真实轴测出 SIGNAL = 不漏信号）。
**C 建议：立项合理**（靶 = down/gate_up pipe 深化，收益 = 文本 prefill/prefill4 收敛；
SA-0170「不立项」建议基于视觉 prefill 1.01× 口径，本单修正——诚实记录 §4.2）。全轴状态：
decode/generate/k_proj 平价 + 多页/视觉 decode 我方快 + 真实 gap ≤1.34× 且全为 GEMM 主导。
96/96 rc=0 · token 门 3/3 AGREE · md5 四产物记录恒 · git status 前后恒（零产品代码改动
双实证）。

---

## 1. 环境与产物（md5）

- WSL2 Ubuntu-24.04 · RTX 4070 Laptop（sm_89，8188 MiB；跑前 nvidia-smi idle check
  实证：2167 MiB used / 17% util / 48°C——桌面常驻，全电池串行）· PyTorch 2.14.1+cu130 ·
  transformers 5.27.0（venv 只读零改动）。
- **双 compat 本单重建**（build_compat162.sh --run + build_compat163_cublas.sh --run，
  SA-0163 33/33 ×3 栈 + funcattr 电池全绿），md5 = **SA-0170/0171 记录恒**：

| 产物 | md5 | vs 记录 |
|------|-----|---------|
| libocrt_compat.so | `01d2ccba931d60481b2357c9bc5df0f0` | 记录恒 |
| libcublas.so.13 | `0ea54c9be69d3167d9962295884af771` | 记录恒 |
| libcublasLt.so.13 | `37967259efaa35fb19db04e3d04b772d` | 记录恒 |
| gemm163_pipe.cubin | `df4ba5726b2b4ae1abba271954d2fa16` | 记录恒 |

  电池 pre == post md5（测量期间产物零变化）。
- 模型（只读，HF_HUB_OFFLINE=1 零下载）：Qwen2.5-1.5B-Instruct（sa0093）+
  MinerU2.5-Pro-2605-1.2B（phase23）。
- **本单新增**（git status 实证只增不改）：`tests/sa0172_run_variance.sh`（交错+冷却+
  N-run runner）+ `tests/sa0172_analyze.py`（统计分析器，纯 stdlib：Welch t 不完全贝塔
  p 值 + Cohen's d + 合并 stddev 三档规则）+ `tests/sa0172_selftest.py`（统计/解析/
  端到端自检，无 GPU）+ 本档 + 理解文档。
- **run 产物**：`$HOME/sa0172-work/variance/20261219-124213/`（manifest.tsv 96 行 +
  env.csv 192 环境样本 + 96 日志 + variance_stats.md 全统计表 + artifacts_pre/post.md5 +
  git_status_before/after.txt + runner_console.log）。

---

## 2. 方法学（统计严谨性 = 本单核心）

### 2.1 设计（任务书 §一 全要素）

| 要素 | 实现 |
|------|------|
| **交错** | 每轴块内 A/B 逐 run 交替；**对序每轮翻转**（奇数轮 O→F / 偶数轮 F→O）——两栈经历相同时间序列环境 |
| **冷却** | 每 run 后：等 GPU 空闲（无 compute apps，上限 90s）+ cooldown 12s；逐 run pre/post 记录温度/SM 时钟/显存时钟/功耗/利用率/显存（env.csv 192 样本） |
| **N≥15 run** | **N=15 测量 run/轴/栈**（90 测量 + 6 smoke 丢弃；96/96 rc=0） |
| **预热丢弃** | smoke run/块/栈（吸收块级冷启动）丢弃 + 探针内部 warmup 逐字继承（计时段前 generate 4 tok / warmup reps / 输入闭包外预建） |
| **计时闭包** | 探针逐字复用（sa0166/0167/0169 已证）——SA-0167 坑 2 闭包纪律 + SA-0170 坑 7 轻形状区纪律零偏离 |
| **显著性** | 合并 stddev 三档（\|Δ\|>2sd=SIGNAL / sd<\|Δ\|≤2sd=WEAK / ≤sd=NOISE）+ Welch t（t/df/双侧 p，不完全贝塔自实现——venv 无 scipy）+ Cohen's d |
| **方法学校准** | 已知平价轴（decode/generate）= 对照基线：测出 NOISE 才可信；已知真实轴测出 SIGNAL 才不漏 |
| **统计自检** | `sa0172_selftest.py`：t p 值对照教科书（t=2.048/df=28→p≈0.05 ✓）+ 解析器逐探针格式 + 合成 run dir 端到端——**全绿后才发射** |
| **GPU 纪律** | 跑前 idle check + 全电池串行 + 环境记录 + 冷却（热节流 = 方差源，SA-0170 坑 7 纪律） |

### 2.2 仪器复用（可比性红利）

测量轴全部由**既有已证探针逐字复用**（非新写测量代码）：文本 = `sa0166_probe_throughput.py`
（Qwen2.5-1.5B，prompt 实 tokenize 121 tok——任务书「121tok」正确，探针 `[:, :128]` 切片
为 no-op，与 SA-0167 m=121 几何同源）；视觉 = `sa0169_vision_perf.py`（MinerU tower/
prefill/prefill4/多页/decode + token 门）；GEMM = `sa0167_probe_prefill_gemm.py --suite
shapes`（7 族 × linear/mm × bf16+fp32，m=121）。→ 与 SA-0166/0167/0169/0170 记录值
**同口径可比** + 零新方法学 bug 面。本单新增代码全在编排/统计层。

### 2.3 诚实记录：首发电池事故（坑 1，零数据污染）

首发（12:38）在 smoke 阶段后崩溃：`line 188: syntax error`——**我在电池运行中编辑了
runner 文件**（121tok 注释），bash 增量读取脚本（维护文件偏移），文件尺寸变化 → 偏移
错乱（而 `bash -n` 全绿）。该 run 仅产生 6 个 smoke 日志（本属丢弃项），**零测量数据
污染**；runner/analyzer 定稿 + selftest 全绿后从头重跑（12:42），96/96 rc=0。教训入坑：
**跑着的 shell 脚本不可编辑**（理解文档 §5 坑 1）。

---

## 3. 统计结果（全表 = `variance_stats.md`；此处 = 判定表）

### 3.1 TEXT 轴（Qwen2.5-1.5B，121tok）

| 指标 | 官方 mean±sd (CV) | FULL mean±sd (CV) | 比值 F/O | d | t (df) | p | 判定 |
|---|---|---|---|---|---|---|---|
| prefill (ms) | 32.04±2.80 (8.7%) | 39.51±2.75 (7.0%) | **1.233** | 2.69 | 7.38 (28.0) | <1e-4 | 🔴 **SIGNAL** |
| decode (tok/s) | 40.35±1.61 (4.0%) | 41.01±1.40 (3.4%) | 1.016 | 0.44 | 1.19 (27.4) | 0.243 | 🟢 NOISE（平价 ✓） |
| generate (tok/s) | 40.39±1.29 (3.2%) | 40.32±1.33 (3.3%) | 0.998 | -0.06 | -0.15 (28.0) | 0.878 | 🟢 NOISE（平价 ✓） |

prefill 分布不重叠（O 28.25-36.86 / F 35.72-45.48）= SIGNAL 直观证据；decode/generate
双栈分布大幅重叠 = 平价实锤。

### 3.2 VISION 轴（MinerU qwen2_vl）

| 指标 | 官方 mean±sd (CV) | FULL mean±sd (CV) | 比值 F/O | d | t (df) | p | 判定 |
|---|---|---|---|---|---|---|---|
| tower (ms) | 41.06±4.19 (10.2%) | 47.65±3.03 (6.3%) | 1.161 | 1.80 | 4.94 (25.5) | <1e-4 | 🟡 WEAK*（真实但小） |
| prefill wall (ms) | 65.50±3.63 (5.5%) | 71.73±4.57 (6.4%) | 1.095 | 1.51 | 4.13 (26.6) | 0.0003 | 🟡 WEAK*（真实但小） |
| prefill4 (ms) | 133.94±9.52 (7.1%) | 179.43±13.01 (7.2%) | **1.340** | 3.99 | 10.93 (25.7) | <1e-4 | 🔴 **SIGNAL** |
| 多页 (pages/s) | 4.07±0.12 (2.9%) | 4.38±0.17 (3.8%) | 1.078 | 2.19 | 6.00 (25.2) | <1e-4 | 🔴 SIGNAL（**我方快**） |
| decode (tok/s) | 44.70±2.05 (4.6%) | 52.24±2.63 (5.0%) | 1.169 | 3.20 | 8.75 (26.4) | <1e-4 | 🔴 SIGNAL（**我方快**） |

\* WEAK = 合并 stddev 规则带内（1.8σ/1.5σ）但 Welch t 高度显著 + 方向与记录恒（1.17-1.20× /
0.97-1.21×）→ 判「真实但小」。throughput 比值 >1 = 我方快。

### 3.3 单 GEMM 微基准（bf16，m=121，linear 模型路由；mm 路由同模式互证）

| 形状族 | 官方 mean±sd (CV) | FULL mean±sd (CV) | 比值 F/O | d | t (df) | p | 判定 |
|---|---|---|---|---|---|---|---|
| q_proj | 33.8±2.1 (6.3%) | 71.8±8.7 (12.1%) | **2.126** | 6.02 | 16.48 (15.7) | <1e-4 | 🔴 SIGNAL |
| k_proj | 21.0±6.2 (**29.6%**) | 19.7±0.9 (4.4%) | 0.937 | -0.30 | -0.82 (14.5) | 0.428 | 🟢 NOISE |
| v_proj | 27.2±7.3 (**26.9%**) | 20.0±2.0 (10.1%) | 0.736 | -1.34 | -3.66 (16.1) | 0.002 | 🟡 WEAK（我方快） |
| o_proj | 36.8±8.0 (21.7%) | 71.0±7.8 (11.0%) | **1.931** | 4.34 | 11.87 (28.0) | <1e-4 | 🔴 SIGNAL |
| gate_up | 139.3±6.9 (4.9%) | 260.5±13.4 (5.1%) | **1.870** | 11.42 | 31.27 (20.9) | <1e-4 | 🔴 SIGNAL |
| down | 139.7±1.7 (**1.2%**) | 273.9±6.8 (2.5%) | **1.960** | **26.92** | 73.71 (15.8) | <1e-4 | 🔴 SIGNAL |
| lm_head | 2491.5±216.5 (8.7%) | 3902.1±353.4 (9.1%) | **1.566** | 4.81 | 13.18 (23.2) | <1e-4 | 🔴 SIGNAL |

**单 GEMM 残余 1.4-2.2× 判定 = 真实（SIGNAL），非方差**：五族 d=4.3-26.9；down = 全研究
最显著效应（官方 CV 1.2% 极稳）；微基准本身安静（CV 1-9%）；两路由互证；与 SA-0170
记录带一致。残余 = NVIDIA 深度调优壁垒（OQ-62），非噪声。k/v_proj = 官方侧双峰 dispatch
（CV 20-30%）主导比值不稳，我方已快/平价（OQ-64，不追）。

### 3.4 正确性锚 + 完整性

- token 门 3/3 **AGREE**（90 测量 run 跨栈跨 run 恒同：MinerU REAL-TOKENS
  `[50712,1593,151645]` / S6a-TOKENS / 文本 GENERATE-TOKENS 64 tok 链）；
- 96/96 rc=0 · git status before==after · md5 pre==post==记录恒；
- 环境：温度 47-59°C · SM 时钟 1470-2565 MHz（81/96 post 样本 ≥2400 boost 主导）·
  32.3 min；env.csv = pre/post ×96 run + 冷却采样（post 样本 192）；
  温度/时钟相关分析弱且混合（|r|≤0.6，n=15）——会话内方差非温度/时钟单因子主导
  （post-hoc 采样边界，OQ-65，不硬归因）。

---

## 4. 钉死结论 + C 方向建议 + PM 决策项

### 4.1 钉死结论（真实敏感 vs 噪声）

**真实敏感（C 的靶）**：
1. **文本 prefill 1.233×**（SIGNAL，d=2.69；记录带 1.26-1.33 同带）——GEMM 主导；
2. **视觉 prefill4 1.340×**（SIGNAL，d=3.99）——REVIEW 定死：真实 gap ~1.3× + 历史
   1.15-1.54 散布 = 真实 gap + 环境方差叠加；
3. **单 GEMM down/gate_up/q/o/lm_head 1.57-2.13×**（SIGNAL，d=4.3-26.9）——**真实非方差**
   （C 关键输入，§3.3）；
4. 视觉 tower 1.161× / prefill 1.095×（WEAK 带 + Welch 显著 = 真实但小）。

**噪声/平价（方差带归档，非问题）**：
1. 文本 decode 1.016× / generate 0.998×（NOISE——平价确认，方法学校准 ✓）；
2. k_proj GEMM 0.937×（NOISE 平价/微优）；v_proj 0.736×（我方快）；
3. **多页 0.92× / 视觉 decode 0.95× 历史事件 = 电池尾部噪声**——真实方向钉死 =
   **我方快**（今日 1.078× / 1.169×，SIGNAL；与 SA-0170 记录 + 复测一致）。**两项 REVIEW
   关闭，非问题**。

### 4.2 C 方向建议（SA-0172 → PM）

1. **C 前提成立**：单 GEMM 残余真实（非方差）；模型级最后真实 gap（文本 prefill 1.23× /
   prefill4 1.34× / tower 1.16×）全为 GEMM 主导（传导估算：文本 prefill Δ7.5ms ≈ GEMM
   Δ×层数加权 13.7ms 同量级，GEMM 主导——与 SA-0170 归因 down 37%+gate_up 25% 一致）；
2. **靶轴优先级**：**down + gate_up**（最大加权贡献）> lm_head > q/o > tower 形状类；
   **不追** k/v_proj（官方双峰主导 + 我方已快/平价）、**不追** (N,N)（模型不经过，OQ-61）；
   **C 应补大 m 形状类微基准**（OQ-63：prefill4 gap 超线性放大，本单微基准只有 m=121）；
3. **收益诚实估算**：全关 → 文本 prefill 平价；现实（→1.3×）→ 文本 prefill ~1.1× /
   prefill4 ~1.2×。**壁垒诚实**：SA-0170 已收 4.5-13×→1.4-2.2×，剩余 = 3 级流水线 /
   256×128 tile / MMA 排布（官方 18-44 vs 我方 9-23 TFLOPS）——深 kernel 工程，收益
   不确定；
4. **修正 SA-0170 A.2**（诚实）：其「单 GEMM 不立项（边际收益小）」基于**视觉 prefill
   1.01×** 口径；本单钉死文本 prefill 1.23× + prefill4 1.34× 仍真实且 GEMM 主导 →
   **修正为「立项合理」**（scope = down/gate_up pipe 深化）。**PM 决策**；
5. **若目标 = 全轴平价或偏优——已达成**（平价 + 我方快 + 真实 gap ≤1.34×）——C =
   关最后真实 gap 的锦上添花，非救火。

### 4.3 PM 决策项

1. **C（SA-0173）立项与否**：本单数据支持（§4.2）；SA 建议 = 立项，scope 见 §4.2-2/3；
2. **capstone 性能门方法学**：绝对值 ±15% 门跨会话脆弱（今日双栈绝对值较记录 +5-15%
   机器状态漂移，**比值全稳**）——建议改比值带门或放宽绝对值带（防再次假 REVIEW）；
3. **方差带归档**：CV 3-10% = 正常方差（双栈同量级）；单点 <3% 差异不应解读为信号
   （归档进 FOUNDATION.md 诚实边界候选）。

---

## 5. 红线遵守清单

1. **净室 §2**：✅ 零反编译/提取——纯黑盒计时（复用已证探针）+ 公开 nvidia-smi 查询；
2. **决策 3 绿地**：✅ 零 src/forward/ 引用；对照官方 = TEST-ONLY（无 preload，探针内建
   maps 断言：official 栈官方 cublas 在列 / FULL 栈官方家族零加载 + 我方在列）；
3. **不碰系统官方库 / 不做 venv 替换**：✅ LD_PRELOAD 沿前单；venv + 模型只读；
4. **不下载 / 不实现 cudnn**：✅ HF_HUB_OFFLINE=1 + local_files_only；零 cudnn 实现；
5. **不改产品代码**：✅ git status before==after + md5 pre==post 双实证；新增仅
   tests/sa0172_* ×3 + 2 文档；
6. **GPU 纪律**：✅ 跑前 idle check + 全电池串行 + 逐 run 环境记录 + 冷却间隔 +
   热噪声纪律（SA-0170 坑 7）方法学化（交错+冷却）；
7. **治理**：✅ 不自行 commit/push；PM 独立复跑核验后落盘。

---

## 6. 复跑命令

```bash
# ① 重建双 compat（可选——产物已在；~5 min）
wsl.exe -d Ubuntu-24.04 -- bash /mnt/d/workspace/github/OpenCuda/src/foundation/compat/build_compat162.sh --run
wsl.exe -d Ubuntu-24.04 -- bash /mnt/d/workspace/github/OpenCuda/src/foundation/compat/cublas/build_compat163_cublas.sh --run

# ② 统计自检（无 GPU；~5 s）——必须先绿
wsl.exe -d Ubuntu-24.04 -- python3 /mnt/d/workspace/github/OpenCuda/src/foundation/tests/sa0172_selftest.py

# ③ 主电池（~32 min：96 run = 6 smoke + 90 测量，交错+冷却+串行）
wsl.exe -d Ubuntu-24.04 -- bash /mnt/d/workspace/github/OpenCuda/src/foundation/tests/sa0172_run_variance.sh
#   env 可调：SA0172_N（默认 15）/ SA0172_COOLDOWN（默认 12s）/ SA0172_AXES（默认 "text vision gemm"）
#   产物：$HOME/sa0172-work/variance/<ts>/{manifest.tsv, env.csv, *_meas_*.log,
#          artifacts_pre/post.md5, git_status_before/after.txt, runner_console.log}

# ④ 统计分析（无 GPU；~2 s）→ variance_stats.md（全表 + 逐 run 附录）
wsl.exe -d Ubuntu-24.04 -- python3 /mnt/d/workspace/github/OpenCuda/src/foundation/tests/sa0172_analyze.py --rundir <run dir>
```

**本单 run**：`$HOME/sa0172-work/variance/20261219-124213/`（variance_stats.md = 全统计
表；env.csv = 192 环境样本；manifest.tsv = 96 run 清单）。