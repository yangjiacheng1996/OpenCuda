# docs/understanding/compat/gemm-deepopt2.md

> **族**：独立基座兼容层（compat）· 单 GEMM 深优化 II（夯实方向 C）。**状态**：SA-0173 首稿（2026-12-19）。
> 前置 = `device-gemm-deepopt.md`（SA-0170：pipe kernel 2 级流水线 + 残余 1.4-2.2× + 坑 7 热噪声纪律）
> + `perf-variance.md`（SA-0172：方差钉死 + C 靶轴 + 统计方法学）。
> 六段式（目标边界 / 黑盒模型 / 差分验证记录 / 开放问题 / 坑 / 来源），每条结论标来源。
> PM 策展；SA 经 PM 提交发现。

---

## 1. 目标边界

**本单（SA-0173 / T-foundation-gemm-deepopt2）= 独立基座第二十单 · 单 GEMM 深优化
（夯实方向 C）**。SA-0172 钉死：单 GEMM 残余 1.4-2.2× 真实非方差（down 1.960×
d=26.9 最显著 / 官方 CV 1.2% 极稳），文本 prefill 1.233× + 视觉 prefill4 1.340×
真实（GEMM 主导）。本单三阶段：

- **Stage 1（大 m 形状微基准，OQ-63）**：SA-0172 微基准仅 m=121（decode 形）；
  本单补 m=512/1024/2048/4096（prefill 形）× down/gate_up/q/o/lm_head 五族——
  钉死大 m 下我方 vs 官方 gap（本单优化的真实靶）。统计严谨沿 SA-0172
  （交错 + 冷却 + N=15 run + 显著性三档 + Welch t + Cohen's d）。
- **Stage 2（深优化，啃 NVIDIA 壁垒）**：深优化 SA-0170 pipe kernel——
  **3 级 cp.async 流水线**（STAGES=3 模板化）+ **大 tile**（128×64 / K16 /
  256 线程，算术强度 32→42.7 FLOP/B，B 重读次数减半）——全部**我方独立
  kernel 工程**（❌ 不从 NVIDIA 派生；公开 PTX ISA cp.async 语义 + WMMA API
  文档）；down + gate_up 优先（B 钉死最大加权靶）。
- **Stage 3（验证 + 回归）**：位一致（digest A/B 全模式）+ gap 降验证（大 m
  微基准 + 模型级文本 prefill / 视觉 prefill4）+ 全链回归（SA-0163/0170/0166/
  0165/0169）。

**结果概要（诚实，爱迪生）**：Stage 1 钉死大 m gap（全 25 格 SIGNAL；down 类
大 m 崩塌 4.13×@4096 = B 重读超 L2 的 HBM 流量墙，定量模型吻合）；Stage 2
两个独立假设（3 级流水线 / 128×64 大 tile）**均被 N=15 统计电池否决**（全族
变慢 5-20%）——SA-0170 工作点（64×64/K32/2 级/3 blocks/SM）在本 GPU + WMMA +
48KB 静态 smem 约束类内是**局部最优**；残余壁垒 = NVIDIA 协同调优工作点
（256×128 + 256 线程 + 3 级 + raw s16816 MMA + 动态 smem），超出约束类
（= OQ-67/68 记录边界）。位一致全模式实证（digest 5 模式 × 49 案例全同）。

**不做**（bounded）：MMA 指令级排布（raw mma.m16n8k16 PTX 替换 WMMA——WMMA
16×16×16 编译为 2× m16n8k16，指令本身相同；差异在 fragment load 开销，深度
工程收益不确定 → OQ-67 记录边界）；split-K（OQ-60，破坏位一致 = PM 数值
决策）；(N,N) 存储（OQ-61，模型路径不经过）；k/v_proj（SA-0172：官方侧双峰
dispatch 主导，我方已快/平价）；128×128 tile（fp32 stage 64KB 超 48KB 静态
smem 上限——半程 stage 方案复杂度/收益比低，OQ-68 记录边界）；动态 smem
（ocrt 扩展 = 大 host 改动，超本单 scope）。

**红线遵守**（任务书 §二）：净室 §2（新 kernel 变体 = **我方独立设计**——
流水线调度/TILE_K 参数化/大 tile 几何全部我方工程，公开 PTX ISA + WMMA API
语义 = 公开文档；❌ 反编译/提取官方二进制/SASS 逆向/从 NVIDIA 实现派生）；
决策 3 绿地（零 forward/OPENCUDA_FORWARD/转发体 host/官方句柄耦合；对照官方
= TEST-ONLY；构建红线检查 PASS 在案）；不碰系统官方库；不做 venv 替换
（LD_PRELOAD，venv + 模型只读）；不下载；不实现 cudnn；**改 compat cublas
kernel = 红线灰区**（沿 SA-0165/0167/0170 先例：全链验证 + 如实上报请 PM
决策，§3.5 灰区清单）；src/kernels/ 只读未动（git status 实证）；dlsym 纪律
（零新 dlsym——新符号经 ocrtGetFunction 从同一嵌入 cubin 取，沿 SA-0170 机制）；
GPU 跑前 nvidia-smi（全 runner 内建）；不自行 commit/push。

---

## 2. 黑盒模型

### 2.1 Stage 1 大 m 微基准（OQ-63，`sa0173_probe_bigm_gemm.py` + `sa0173_run_bigm.sh` + `sa0173_analyze.py`）

**方法**（SA-0172 方法学逐字继承）：仪器 = sa0167 dev_time 方法学复用
（cuda events / WARMUP=5 / REPS=30 / median）；交错 A/B（对序每轮翻转）+
冷却（idle check + 12s）+ **N=15 run/栈** + 显著性（合并 stddev 三档 +
Welch t + Cohen's d——`sa0173_analyze.py` **导入** `sa0172_analyze.welch`，
方法学同一性由构造保证）；分析器自检先绿后发射（`sa0173_selftest.py`）。
基线重建 = 逐字节恒（开工重建 4 产物 md5 = SA-0170/0172 记录恒——基线可信）。

**基线电池**（`bigm-base/20261219-133753`，32/32 rc=0，产物 md5 pre==post）
——比值 F/O（>1 = 我方慢），全 25 格 **SIGNAL**（d=3.8-44.9，p<1e-4）：

| 形状族 | m=121 | m=512 | m=1024 | m=2048 | m=4096 |
|---|---|---|---|---|---|
| q_proj | 1.940× | 1.902× | 1.774× | 1.964× | 2.048× |
| o_proj | 1.986× | 1.883× | 1.757× | 1.922× | 1.902× |
| gate_up | 1.664× | 1.731× | 1.784× | 1.934× | 1.883× |
| **down** | 2.027× | 1.593× | 1.798× | **2.846×** | **4.131×** |
| lm_head | 1.541× | 2.094× | 2.058× | 2.041× | 2.023× |

（全表含 mean±sd/CV/d/t/p 在 run dir `bigm_stats.md`。）

**Stage 1 结论（钉死）**：

1. **大 m gap 与 m=121 同量级（1.6-2.1×）且全 SIGNAL**——decode 形微基准
   的结论外推到 prefill 形成立（C 靶轴不变：down+gate_up > lm_head > q/o）；
2. **down 类大 m 崩塌 = 新钉死的真实机制**：2.03×(m=121) → 1.59×(512) →
   1.80×(1024) → **2.85×(2048) → 4.13×(4096)**（d=21.2 @4096；我方
   8.3 TFLOPS vs 官方 34.2）。时间随 m **超线性**（m×2 → 时间×3.3）=
   **B 矩阵重读流超 L2 的 HBM 流量墙**（定量模型见 §2.3）；
3. **官方 TFLOPS 随 m 增长（16→34）而我方平坦（8-22）**——每 block 效率
   壁垒（SA-0170 RC-2/RC-5 家族）在大 m 下依然成立，且 down 类叠加
   内存系统效应。**OQ-63 回答**：prefill4 1.34× 超线性放大的 micro 机制
   = 大 m 下 B 重读流量墙（视觉 tower 形状 k=1280-5120 中等，m=1024-4096
   时同类机制部分生效）。

### 2.2 Stage 2 深优化设计（我方独立 kernel 工程，❌ 不从 NVIDIA 派生）

**改造 = `cublas163_pipe_kernel.cu` 模板参数化**（OWN 文件，SA-0170 先例
延续）：`GemmPipeBody<T, TILE_M, TILE_N, WARPS_M, WARPS_N, TILE_K, STAGES,
BLOCK_THREADS>`——STAGES（流水线深度）/ TILE_K（K-tile 深度）/ BLOCK_THREADS
进模板；issue 循环泛化为带界跨步循环（支持 chunk 数不整除线程数）。

**变体 1 = pipe3（3 级 cp.async 流水线，64×64 / K32 / 128 线程）**：

```
调度（公开 PTX ISA cp.async 语义，我方设计）：
  prologue: tile 0..STAGES-2 各 issue + commit（超 nt 的空组合法）
  迭代 i:   issue tile i+STAGES-1 → 缓冲 (i+STAGES-1)%STAGES
            （安全：该缓冲持 tile i-1，上轮尾部 __syncthreads 后已读完）
            恒 commit（组数恒定 → tile t 恒在组 t）
            wait_group<STAGES-1>（→ tile i 落地）→ sync → 计算 → 尾部 sync
  smem = 3×(4KB+4KB) + 16KB = 40KB → 2 blocks/SM（94 regs 无 spill）
```

假设：2 级预取距离 = 1 tile 计算（~0.4-0.6µs）≈ HBM 延迟（边缘隐藏）；
3 级 = 2 tile 计算盖 1 次 HBM 延迟暴露。

**变体 2 = pipeL（大 tile 128×64 / K16 / 256 线程 / 2 级）**：

```
几何：TILE_M=128（B 列块重读 m/128 = 减半）/ TILE_N=64 / TILE_K=16 /
      8 warps 4×2（warp tile 32×32，2×2 frags——寄存器足迹与 64×64 同）
强度：每 K16-tile 载 6KB（A 4KB + B 2KB）算 262 KFLOP → 42.7 FLOP/B
      （vs 64×64/K32 的 32 FLOP/B）
smem = 2×(4KB+2KB) + 32KB(fp32 stage) = 44KB ≤ 48KB 静态上限 → 2 blocks/SM
      （78 regs 无 spill；512 线程/SM）
```

假设：down-4096 崩塌 = B 重读流量 → TILE_M=128 减半重读 + 提强度。

**位一致论证（两变体，digest A/B 五模式实证 §3.2）**：每输出元素仍由一个
warp 以**完全相同的 mma_sync 序列**累加——16 元素 K slab 升序、slab 内
fragment (i,j) 各一次：TILE_K 32→16 **不改变** slab 序列（K32 tile 的
kf=0/1 循环就是两个 K16 slab——同数据同序同指令）；TILE_M/N 只改变 warp
归属不改变每元素序列；cp.async 零填充 = 继承越界补 0 同值贡献；无原子/
无跨 block 归约/固定每元素线程映射 → **pipe3/pipeL 与继承 kernel 逐位相同**。

**host 接线**（追加式，沿 SA-0170 纪律）：
- `cublas163_internal.h`：+4 kernel 名宏（pipe3/pipeL × f16/bf16）+
  pipeL 几何常量（TILE_BIG_M/N、BLOCK_BIG）；
- `cublas163_core.c`：+4 函数槽（**逐槽非致命**——符号缺失只禁用对应 env
  模式回退 pipe64，基线路径不受影响）+ env 模式扩展（OCRT_C163_PIPE：
  0/1/2 语义不变；**3 = pipe3**（小形状 dispatch 规则同模式 1）；
  **4 = pipeL**（同小形状规则））+ dispatch 分支追加（默认路径逐字不变：
  模式 1 小形状判据 `pipe_mode == 1` → `pipe_mode != 2` 对模式 1/2 等价）；
- `build_compat163_cublas.sh`：**零改动**（pipe cubin 编译/嵌入/红线检查
  原样覆盖新变体——同一 .cu）。

**默认行为零变化**：unset/1/2 模式代码路径与 SA-0170 逐字等价（digest 五
模式实证）；新变体仅经显式 env 模式启用（A/B 探针开关，SA-0167/0170 先例）。

### 2.3 Stage 2 结果：两假设均被否决 + 机制定量（本单核心诚实结论）

**三电池对比**（同会话、各带官方对照——比值跨电池比较 drift-safe，SA-0172
坑 5 纪律；官方侧均值三电池一致：down@4096 官方 3298/3335/3296µs ✓）：

| 形状族 | m | base（2级） | pipe3（3级） | pipeL（128×64） |
|---|---|---|---|---|
| q_proj | 4096 | **2.048** | 2.398 | 2.222 |
| o_proj | 1024 | **1.757** | 2.113 | 1.863 |
| gate_up | 1024 | **1.784** | 2.173 | 2.035 |
| down | 1024 | **1.798** | 2.310 | 2.020 |
| down | 2048 | 2.846 | 2.706* | 3.165 |
| down | 4096 | **4.131** | 4.187 | 4.683 |
| lm_head | 2048 | **2.041** | 2.213 | 2.041 |

（*down@2048 pipe3 略优于 base = Δ137µs < 1×合并sd = NOISE 带内，非可发布
模式——非单调；全表在三个 run dir 的 `bigm_stats.md`。）

**判定：pipe3 全族变慢 5-20%（唯一近例外 = NOISE 带内）；pipeL 全族变慢
5-15% + down 小 m 灾难（2.6-2.9× vs 1.6-2.0×）；唯一「胜点」gate_up@121
pipeL 1.591 vs base 1.664 = 4%（噪声带边缘，不可发布）。两假设否决。**

**机制（否决的根因，数据支撑）**：

1. **pipe3 败因 = 占用损失 > 预取收益**：40KB smem → 2 blocks/SM（vs
   32KB → 3 blocks/SM）。延迟束缚形状（q/o，L2 驻留，B=4.7MB）损失最大
   （-10-20%：占用 3→2 = 潜伏期隐藏能力 -33%）；流量束缚形状（down@4096）
   几乎不受影响（+2.5%——HBM 墙主导，占用不是瓶颈）。**结论：在 64×64
   几何下，第 3 级流水线的占用代价（-1 block/SM）超过延迟隐藏收益**——
   NVIDIA stages_3 与之不矛盾：官方 256×128 tile + 256 线程 + 动态 smem
   ~72KB+ 是**另一工作点**（1 fat block/SM，占用哲学完全不同），其 3 级
   流水线服务于那个工作点，不能平移到我们的 3-blocks/SM 几何。
2. **pipeL 败因 = 复合**：(a) K16 → K-tile 迭代 ×2 → sync/commit 开销 ×2
   + 预取距离减半（6KB vs 8KB 在途）；(b) 占用 3→2 blocks/SM；(c) m=121
   时 TILE_M=128 使网格减半（48→24 blocks）→ 占用饥饿（down@121 2.62×
   vs 2.03× 灾难的直接原因）；(d) **预期的 B 重读减半收益未在实测中兑现**
   ——流量模型预测 down@4096 pipeL 应 ~10.5ms，实测 15.4ms（比 base 还慢）
   → L2 交互比「重读次数」模型复杂（K16  doubling L2 请求率 / 波内足迹
   变化 / bank pattern），(a)-(c) 的每 block 成本吃掉并超过流量收益。
3. **down-4096 崩塌的定量流量模型（钉死机制）**：base 几何（64×64）每调用
   HBM 流量（悲观无 L2 跨波复用界）= A 73.4MB×(n/64=24) + B 27.5MB×
   (m/64=64) = 1.76+1.76 = **3.5GB** @ ~256GB/s ≈ **13.7ms ≈ 实测
   13.6-15.4ms** ✓——崩塌 = tile 几何重读流量的 HBM 墙，非计算/流水线
   问题。官方 256×128：A×12 + B×16 = 1.32GB ≈ 5.3ms 界（实测 3.3ms =
   L2 跨波复用显著）——**官方壁垒的定量本质 = tile 几何（重读次数），
   不是流水线级数**。
4. **破墙路径全部超出约束类**：降重读需更大 tile（双维）→ 128×128 fp32
   stage 64KB / 256×128 更大 → 均超 48KB **静态** smem 上限 → 需动态 smem
   （ocrt 扩展 = 大 host 改动，超本单 scope）+ 半程 stage epilogue 复杂度
   + raw MMA（WMMA fragment 开销在 fat block 下占比上升）。= OQ-67/68
   记录边界（收益不确定的工程，非本单可关）。

**总判定（诚实边界）**：SA-0170 工作点 = 本约束类（WMMA + 静态 48KB smem +
128-256 线程）内的**局部最优**；单 GEMM 残余 1.6-2.1×（+ down 大 m 流量墙）
= NVIDIA 协同调优工作点（256×128 + 256t + 3 stages + s16816 raw MMA +
ldg8 + 动态 smem）——**本约束类内不可达**；关闭需要动态 smem ocrt 扩展 +
raw MMA kernel 工程 = 独立大单（收益不确定，任务书诚实 scope 明示不强求）。

---

## 3. 差分验证记录

**环境**（2026-12-19，与前十九单同机）：WSL2 Ubuntu-24.04.5 · RTX 4070
Laptop（sm_89，8188 MiB，跑前 nvidia-smi 实证 + runner 内建，全程串行；
36 SM）· nvcc 13.0.88 · PyTorch 2.14.1+cu130 · transformers 5.27.0（venv
只读）。**基线重建 = 逐字节恒**（开工重建：libcudart `01d2ccba…` +
libcublas `0ea54c9b…` + libcublasLt `37967259…` + pipe cubin `df4ba572…`
= SA-0170/0172 记录恒）；**Stage 2 构建**：libcublas `c420e02d…` +
libcublasLt `e452f2d9…` + pipe cubin `4ff3574b…`（8 符号：pipe/pipe3/
pipeL × f16/bf16 + 32 变体；fp32/bias/half/batched cubin md5 记录恒）。

### 3.1 Stage 1 大 m 基线（`bigm-base/20261219-133753`）

§2.1 表（全 25 格 SIGNAL；32/32 rc=0；产物 md5 pre==post；down m=4096
崩塌 4.131× d=21.2 = OQ-63 回答的核心数据）。

### 3.2 Stage 2 位一致（`deepab/20261219-135147`，VERDICT: SA0173-DEEPAB PASS）

| 门 | 结果 |
|----|------|
| **G1 sa0173 deep-AB digest**（17 案例：大 m 模型形 down/gate_up/q@4096 + TILE_M=128 边界 m=129/193 + TILE_K 边界 k=48/17/7 + n=65 + Lt-bias@2048 + addmm + fp16 + fp32 对照 + GEMV + 非对齐回退）× 模式 0/1/2/3/4 五进程 | **digest 全同**（mode0==mode1==mode2==mode3==mode4）+ 容差层全 OK |
| **G2 SA-0170 32 案例电池逐字复跑** × 五模式 | **32/32 OK × 5 模式 + digest 全同**（= 任务书「SA-0170 pipe A/B 32/32」回归门，扩展到新模式） |
| **G3 kernel census**（profiler 名） | mode0 → `gemm_bf16_f32acc`（继承）✓ / mode1,2 → `c163_gemm_pipe_bf16_64` ✓ / **mode3 → `c163_gemm_pipe3_bf16_64`** ✓ / **mode4 → `c163_gemm_pipeL_bf16_128x64`** ✓ / 小网格（blocks64=8<20）→ `pipe_bf16_32`（模式 1/3/4）✓ / 非对齐 → 继承回退 ✓ |

### 3.3 Stage 2 gap 电池（变体 vs base，同会话官方对照）

`bigm-pipe3/20261219-135612` + `bigm-pipeL/20261219-140718`（各 32/32
rc=0，产物 md5 pre==post）——§2.3 表（两变体全族变慢；判定依据 = 同会话
官方对照比值 + 三电池官方侧均值一致性）。

### 3.4 Stage 3 回归全绿（kernel 源码已改 → 任务书强制全链，默认栈）

`regression-20261219-141949`（rc_all=0；SA-0170 PIPEAB 门 = §3.2 G2 已覆盖）：

| 套件 | 结果 | 关键证据 |
|------|------|---------|
| SA-0163 build --run | **PASS** | 33/33 ×A/B/C 三栈 + 红线 PASS + A1 零加载（maps + LD_DEBUG）+ S161 repro s1/s1b IDENTICAL + byte-identical 子集 15/33（累加序类，记录恒） |
| SA-0166 五路 scaleup | **PASS** | tokens agree across runs + TEXT-LOAD FITS 1.882B |
| SA-0165 三方 real | **PASS** | REAL tokens 记录恒 + R1 digest official==FULL |
| SA-0169 视觉电池 | **BATTERY COMPLETE** | **S3 DIGEST R1 FULL `b110dea82a601997d362db2a1bd2aefd` = SA-0169/0170 记录恒**（端到端模型输出逐位不变 = 默认路径零变化最强锚）+ REAL-TOKENS AGREE `[50712,1593,151645]` + decode 43.7 tok/s 我方快 + 多页 4.10 pg/s 我方快 + tower 1.27× / prefill4 1.44×（会话内单跑，SA-0172 钉死带 1.16/1.34 内波动） |
| SA-0167 prefill 复跑 | **DATA CAPTURED** | down 2.30× / gate_up 1.93× / lm_head 1.86×（m=121 单跑，SA-0170/0172 记录带内） |

**模型级 gap 降验证的处置（诚实）**：两变体全败（§2.3）+ 默认路径行为零变化
（digest 5 模式 + S3 DIGEST 记录恒）→ 模型级 gap = SA-0172 钉死值不变
（文本 prefill 1.233× / prefill4 1.340×）；任务书「gap 降验证（若优化可行）」
条件不成立 → 走「诚实记录 NVIDIA 壁垒」分支（关不全 = 有效交付）。未跑变体
模型级电池（无胜者可验）。

### 3.5 red-line 灰区清单（改 compat cublas kernel = 触碰 SA-0163/0167/0170 既有 → 请 PM 决策）

沿 SA-0165 lt_admit + SA-0167 batched + SA-0170 pipe 先例（真优化属「gap
改进」精神，全链验证 + 上报，不擅自落盘）：

| 文件 | 变更 | 性质 |
|------|------|------|
| `cublas163_pipe_kernel.cu` | 模板参数化（STAGES/TILE_K/BLOCK_THREADS）+ 4 新入口（pipe3×2 / pipeL×2）+ issue 循环泛化 | OWN 文件演进（SA-0170 先例）；**仅派生自我方净室 GEMM 设计 + 公开 PTX ISA/WMMA API 文档**；src/kernels/ 零触达；**默认模式（0/1/2）代码路径与 SA-0170 逐字等价（digest 五模式实证）** |
| `cublas163_internal.h` | 追加：4 kernel 名宏 + pipeL 几何常量 | 纯追加，既有声明零改动 |
| `cublas163_core.c` | 追加：4 函数槽（逐槽非致命加载）+ env 模式 3/4 + dispatch 分支追加 | **默认 dispatch 本体零行为变化**（模式 1/2 判据等价重构；GEMV 分支不动；准入条件不动） |
| `build_compat163_cublas.sh` | **零改动** | 同一 .cu 原样覆盖 |

**未动**：src/kernels/（继承只读，git status 实证）· CMakeLists · carriers ·
src/forward/（零触达）· SA-0154~0172 其他逻辑 · batched kernel（md5 记录恒
`f358731f…`）· fp32/bias/half cubin（md5 记录恒）· Lt 面（无独立改动）·
fp32 路径（OQ-58 不动）· 既有测试脚本（sa0163/0165/0166/0167/0169/0170/
0172 全部逐字复用）。

**SA 建议（PM 决策）**：两变体**实测全败**（§2.3）——建议**回退到 SA-0170
状态**（死代码 = 负债；负结果已完整归档于本报告 + run dir + 理解文档；
回退后重建 md5 == SA-0170 记录恒即回退证明）。备选：保留（env 门控、默认
不变、位一致、回归绿——若 PM 想留 A/B 资产）。**工作树当前 = 保留态**
（变体在树内，PM 可检视后定夺）。

---

## 4. 开放问题

- **OQ-66（新，PM 决策）：变体去留**。两变体实测全败（§2.3）——SA 建议
  回退（理由同上）；若保留则本单回归链即其验证。
- **OQ-67（新，记录边界）：MMA 指令级排布**（raw mma.m16n8k16 PTX +
  ldmatrix 替换 WMMA）——WMMA 16×16×16 编译为 2× m16n8k16（指令相同），
  差异 = fragment load 开销；且在 64×64 几何下占用/流量墙主导（§2.3），
  MMA 排布收益被掩盖 → 记录不行动（若未来进 fat-block 工作点再议）。
- **OQ-68（新，记录边界）：大 tile 破墙 = 动态 smem + fat block 工作点**。
  down-4096 流量墙（§2.3 定量）只能靠双维大 tile 关；128×128/256×128 均
  超 48KB 静态 smem → 需 ocrt 动态 smem 扩展（cuFuncSetAttribute 类）+
  半程 stage epilogue + raw MMA——独立大单，收益不确定（官方工作点不可
  逐参数平移，§2.3 机制 1）→ 记录，PM 决策是否立项（SA 建议：不立项，
  端到端已平价/小 gap，边际收益小——沿 SA-0170 A.2 判断 + 本单强化数据）。
- **OQ-63（SA-0172 提出，本单回答 ✅）**：大 m 微基准已补（§2.1）——
  down 类崩塌机制 = B 重读超 L2 的 HBM 流量墙（定量 §2.3）；prefill4
  超线性放大 = 该机制的模型级表现。
- **OQ-60/61/62/58/59（沿前单）**：split-K（OQ-60，PM 数值语义；注：本单
  流量墙数据**强化** split-K 对 down 类无效——split-K 不降重读流量，只切
  K 维增占用）/ (N,N) 流水线（OQ-61，不行动）/ 单 GEMM 壁垒（OQ-62，
  **本单 = 其执行，结论 = 约束类内局部最优 + 壁垒定量**）/ fp32 Kahan
  （OQ-58）/ conv bias 病态（OQ-59）。

---

## 5. 坑（最贵的知识）

1. **PowerShell 吃 `$`/嵌套引号（坑④家族 ×2 再复发）**：`awk '$4'` 内联
   碎、`nohup bash -c '...'` 嵌套引号碎 → 一律脚本文件化。纪律不变。
2. **nohup 后台发射必须带存活确认**：`nohup ... & echo started` 裸发射
   一次静默失败（无日志无进程，rc 不可见）；带 `sleep 8; tail; ps | wc -l`
   的发射 100% 成功。教训：**后台发射 = 发射 + 存活证据，缺证据 = 未发射**。
3. **运行中脚本不可编辑（SA-0172 坑①沿验）**：deep-AB runner 的
   `xargs -I{} say` 误用（xargs 调不了 shell 函数）在运行中发现——不改
   运行中文件（bash 增量读取），跑完再修；门控逻辑不受影响（cosmetic 行
   缺失，门 = diff/grep 直算）。
4. **selftest 抓真边界**：单 run/栈合成数据 → welch 合并 sd 分母
   (n1+n2-2)=0 → ZeroDivisionError。真电池 N=15 不触发，但 selftest 必须
   先绿——修合成数据（≥2 run），而非改 sa0172_analyze（他人资产）。
5. **大 m 微基准的内存预算**：lm_head m=4096 工作集 ~1.7GB（w 466MB +
   out 1.24GB）——8GB 卡桌面常驻 ~2.2GB 下仍可跑（实测 rc=0），但族间
   empty_cache 纪律必须保持。
6. **变体电池必须同会话官方对照**：三电池（base/pipe3/pipeL）各带官方栈
   同电池跑——比值跨电池比较才 drift-safe（SA-0172 坑 5：绝对值跨会话
   漂移 +5-15%、比值稳）。本单官方侧均值三电池一致实证（down@4096
   3298/3335/3296µs）。
7. **假设被否决 = 数据资产，不是失败**：3 级流水线/大 tile 两假设全灭，
   但换来 (a) down 崩塌的定量流量模型、(b)「占用 vs 流水线深度」在 64×64
   几何下的权衡定论、(c) NVIDIA 工作点不可平移的机制证据——这些是后续
   任何 GEMM 立项的 grounding。爱迪生精神 = 假设→实验→否决→机制→边界。

---

## 6. 来源

| 结论 | 来源 |
|------|------|
| 大 m gap 全表（25 格 SIGNAL + down 崩塌 4.13×） | `sa0173_probe_bigm_gemm.py` + `sa0173_run_bigm.sh` → `bigm-base/20261219-133753/bigm_stats.md`（N=15×2 栈，32/32 rc=0） |
| down-4096 流量墙定量模型 | §2.3 机制 3（几何重读次数 × 矩阵字节 / HBM ~256GB/s ≈ 实测时间；模型输入 = 探针形状 + nvidia-smi 设备事实） |
| 两变体设计 + 位一致论证 | `cublas163_pipe_kernel.cu`（本单演进，头注释）+ DEEPAB digest 五模式全同（`deepab/20261219-135147/`） |
| 变体全败判定（pipe3 -5-20% / pipeL -5-15% + down 小 m 灾难） | `bigm-pipe3/20261219-135612/` + `bigm-pipeL/20261219-140718/`（各 N=15×2，同会话官方对照） |
| kernel census（变体确实上线） | DEEPAB G3（profiler 名：pipe3/pipeL/pipe32/继承回退四态全证） |
| 回归全绿 | §3.4（regression chain 日志目录） |
| 基线恒 + 新构建 md5 | `rebuild-20261219-133355/md5_pre/post.txt` + 各电池 artifacts_pre/post.md5 |
| 官方 kernel 工作点（256×128 + stages_3 + s16816） | profiler 公开 kernel 名（黑盒观测；SA-0166/0167/0169/0170 同法） |

> 净室声明：以上全部来自**黑盒实测**（跑 torch/transformers 看数据/计时/
> kernel 名 + digest A/B + 形状扫描）、**公开 PTX ISA cp.async 语义 + WMMA
> API 公开文档**（我方独立实现——流水线调度/TILE_K/大 tile 几何全我方设计，
> 零 NVIDIA 实现派生）、**继承自研净室资产**（src/kernels/ 只读——pipe
> kernel 仅派生自我方 GEMM 设计）、**SA-0163 trace 事实**（公开行为观测）。
> 未反编译、未提取官方二进制、未读官方 NVIDIA 实现、未读转发层代码
> （src/forward/ 零触达，构建红线检查 + grep 自检）。compat 构建不给 CUDA
> include 路径（结构排除官方头依赖）；PyTorch venv + 模型目录仅只读；系统
> 官方库目录未触碰；LD_PRELOAD 零 venv 替换；HF_HUB_OFFLINE=1 零下载。

---

## 附录：SA-0174 建议 / 收束建议

### A.1 性能轴最终状态（本单后）

- **模型级**（SA-0172 钉死，本单未动默认路径 → 数字不变）：文本 prefill
  1.233× / 视觉 prefill4 1.340× / 其余轴平价或我方快——**全轴平价或偏优
  或 ≤1.34× 真实 gap** 的格局不变；
- **单 GEMM**：残余 1.6-2.1×（大 m 全谱）+ down 类大 m 流量墙（至 4.1×）
  = **本约束类内不可达**（§2.3 定量）；SA-0170 工作点 = 局部最优（本单
  两假设否决强化）；
- **本单新增知识**：down 崩塌机制定量模型 / 占用-流水线深度权衡定论 /
  NVIDIA 工作点不可平移证据 / 大 m 全谱 gap 表（OQ-63 关闭）。

### A.2 建议（PM 决策）

1. **变体去留（OQ-66）**：SA 建议**回退到 SA-0170 状态**（两变体全败 =
   死代码负债；负结果归档完整；回退证明 = 重建 md5 == `df4ba572…`）。
   备选保留（env 门控默认不变，回归已绿）。
2. **收束建议（SA 推荐）**：性能轴**收束**——单 GEMM 壁垒已定量钉死为
   「约束类外工作点」问题（OQ-67/68），继续关的边际收益 ≈ 0 且需 ocrt
   动态 smem 大工程；**SA-0174 = 收束单**（数据归档 / OQ 清点关闭 / 理解
   文档策展）或**转实际使用**（OQ-56 全 MinerU 应用 / 文本收尾——SA-0169
   A.2 候选直接可用）。
3. **若 PM 仍要关单 GEMM 壁垒**（不推荐）：独立大单 = 动态 smem ocrt
   扩展 + fat-block 工作点（128×128+/256t/raw MMA）——先例风险：官方
   工作点不可逐参数平移（§2.3 机制 1），投入大、收益不确定。
4. **OQ-60 split-K**：本单流量墙数据强化「对 down 类无效」判断（split-K
   不降重读流量）——维持缓行/关闭建议。

### A.3 风险排序

① 变体去留决策（OQ-66，本单 compat 变更待 PM——全链验证已齐，风险低）>
② OQ-68 fat-block 立项与否（SA 建议不立项）> ③ OQ-59 conv bias 病态处置
路径（沿 SA-0169）> ④ 其余已实核面无已知缺口。
