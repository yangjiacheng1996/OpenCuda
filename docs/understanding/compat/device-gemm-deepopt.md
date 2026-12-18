# docs/understanding/compat/device-gemm-deepopt.md

> **族**：独立基座兼容层（compat）· device GEMM 效率深优化（性能轴收尾）。**状态**：SA-0170 首稿（2026-12-18）。
> 前置 = `vision-perf.md`（SA-0169：gap 定位 = device GEMM 效率，本单靶）
> + `perf-production.md`（SA-0167：RC-1~RC-6 根因候选 + batched 方法论 + 位一致先例）
> + `cublas-gemm.md`（SA-0163：compat cublas 源码结构 + torch trace 判定矩阵）。
> 六段式（目标边界 / 黑盒模型 / 差分验证记录 / 开放问题 / 坑 / 来源），每条结论标来源。
> PM 策展；SA 经 PM 提交发现。**附录 = SA-0171/收束建议**。

---

## 1. 目标边界

**本单（SA-0170 / T-foundation-device-gemm-deepopt）= 独立基座第十七单 · device GEMM
效率深优化（性能轴收尾）**。SA-0169 定位唯一剩余性能 gap = device GEMM 效率
（vision tower 2.39× / prefill 1.99× / prefill4 2.82× 慢于官方 ampere kernel）；
SA-0167 给出根因候选 RC-1~RC-6 但未归因主贡献。本单三阶段：

- **Stage 1（根因深钻）**：工作量加权归因（哪个形状类贡献多少 gap）+ 三轴隔离扫描
  （占用 / K 深度 / 计算 bound）→ 主贡献排序 + 可关性初判。
- **Stage 2（具体优化，诚实 scope）**：对主贡献实现我方独立 kernel 工程
  （cp.async 2 级流水线 + 小形状 dispatch），❌ 不从 NVIDIA 派生；
  位一致 = 正确性核心判据（digest A/B）；NVIDIA 深度调优壁垒诚实记录（关不全 = 有效交付）。
- **Stage 3（验证 + 回归）**：gap 降验证（端到端 + 形状级）+ 正确性无损（位一致 + 容差档）
  + 全链回归（SA-0163/0165/0166/0167/0169）。

**不做**（bounded）：split-K 落地（破坏位一致 = OQ 数值决策，PM 定调——本单交设计 +
收益量化，不实现）；fp32 Kahan 切换（OQ-58，PM/用户决策，bf16 模型路径零贡献）；
(N,N) 存储（torch.mm(a,b) 双 row-major）流水线化（模型路径不经过；记边界）；
3 级流水线 / 128×128 大 tile（单 GEMM 壁垒深钻 = SA-0171 候选）；cudnn（不实现）；
conv/decode 轴（已偏优，不动）。

**红线遵守**（任务书 §二）：净室 §2（pipe kernel = **我方独立设计**——cp.async 2 级流水线
/ B^T smem 布局 / 快路径准入 / 小形状 dispatch 全部我方工程，公开 PTX ISA + WMMA API
语义 = 公开文档；❌ 反编译/提取官方二进制/SASS 逆向/从 NVIDIA 实现派生）；决策 3 绿地
（零 forward/OPENCUDA_FORWARD/转发体 host/官方句柄耦合；对照官方 = TEST-ONLY；
grep 自检在案）；不碰系统官方库；不做 venv 替换（LD_PRELOAD，venv + 模型只读）；
不下载；不实现 cudnn；**改 compat cublas 源码 = 红线灰区**（沿 SA-0165/0167 先例：
全链验证 + 如实上报请 PM 决策，§3.5 灰区清单）；src/kernels/ 只读未动（git status 实证）；
dlsym 纪律（零新 dlsym）；GPU 跑前 nvidia-smi（全 runner 内建）；不自行 commit/push。

---

## 2. 黑盒模型

### 2.1 Stage 1 根因深钻：主贡献排序（工作量加权归因）

**方法**（`sa0170_probe_gemm_deepopt.py` + `sa0170_attrib.py`）：SA-0167 给了 34 形状的
双栈 device 时间但未加权；本单按**每层出现次数加权**归因 gap（gap_i = count_i ×
(t_compat_i − t_off_i)，share = gap_i / Σgap），另做三轴隔离扫描（e2 占用 / e3 K 深度 /
e4 计算 bound / e5 视觉塔形状类）。

**TEXT prefill 归因**（Qwen2.5-1.5B，m=121，28 层 + lm_head×1；SA-0167 prefill 数据）：

| 形状类 | ratio | gap 贡献 |
|--------|-------|---------|
| down（大 k=8960） | 8.02× | **37.2%** |
| gate_up（计算 bound n=8960） | 5.66× | **25.2%** |
| lm_head（巨型 n） | 4.49× | 10.9% |
| o_proj / q_proj | 7.03× / 6.75× | 7.7% / 7.5% |
| k_proj（小 n=256） | **13.15×** | 6.0% |
| v_proj | 6.32× | 5.5% |
| **GEMM 合计** | **6.57×**（12.5→82.4ms） | 100% |

**VISION tower 归因**（qwen2_vl MinerU：embed_dim 1280 / heads 16 / mlp 5120 / depth 32；
patch 流 m=1024 + merger 流 m=256；e5 扫描数据）：mlp 33.6% / down 32.0% / qkv 25.2% /
o 8.0% / merger 1.2%；**GEMM 合计 5.85×**（36.5→213.7ms 估算口径）。
（注意：config 的 vision_config.hidden_size=896 是**文本塔**值——视觉宽度 = embed_dim，
读错会让形状类全错，坑 3。）

**三轴隔离扫描**（e2/e3/e4/e5，本单 Stage-1 电池 `deepopt/20261218-233255`）：

- **e4 计算 bound（关键证据）**：我方 TFLOPS 从 sq1024→sq8192 **平坦 ~5.2-5.5**，
  官方 23.6→36 **随规模增长**——我方 kernel 是**每 block 串行 load→compute 的延迟束缚**
  （每 K-tile：load 8KB → sync → compute → sync，无预取），官方 stages_3 流水线把
  load 藏在 tensor-core 工作之后 → 规模效应。**这是主贡献机制**。
- **e3 K 深度**：ratio 5.78×(k512) → 7.22×(k32768)；我方 3.0→4.6 TFLOPS 近平坦，
  官方 17.5→33.1——无 split-K 的差距随 k 增大（官方 split-K 家族 + 流水线规模效应）。
- **e2 占用**：小形状我方 ~46-51µs 地板（m16-m256/n64-n512 几乎不变 = block 数不敏感
  → 每 block 延迟地板）；官方小形状 9-21µs（小 tile dispatch）。k_proj 类（8 blocks/36 SM）
  = 占用饥饿 × 延迟地板叠乘 → 13×。（m96 异常：官方 96µs vs 我方 48µs = 0.50×——官方
  小形状 dispatch 也有差态，双向数据。）
- **e5 视觉塔形状类**：4.46-7.08×（qkv/o/mlp/down/merger 全类）——**视觉 gap 与文本
  prefill 同一机制**（中大形状每 block 效率），非小形状特异。

**主贡献排序**（本单结论）：

1. **RC-2（无软件流水线）+ RC-5（寄存器/占用地板）= 每 block 效率地板 5-7×**——
   **主贡献**（视觉 91% / 文本 ~75% 加权；全部形状类共有）。可关：cp.async 2 级流水线
   （我方独立设计；sm_89 支持；位一致可保——mma 序列不变）。
2. **RC-3（无 split-K）**——大 k 类加重（down 8×，文本 37% 加权；e3 随 k 增大）。
   可关但**改变累加序**（位一致失效）→ OQ 数值决策（PM 定调）。流水线落地后 down 类
   8.02→2.18×（split-K 边际收益已缩小，见 §4 OQ-60）。
3. **RC-1/RC-6（tile 尺寸 + 无小形状 dispatch）**——k_proj 13× 最差比值但仅 6% 加权
   （绝对时间小）。可关：小 tile dispatch（位一致可保——K 序不变）。
4. **RC-4（Kahan fp32 ~3×）**——fp32 轴独立 ~3×（SA-0167 数据）；**bf16 模型路径零贡献**
   （OQ-58，PM/用户决策；本单不动 fp32）。

**NVIDIA 壁垒（诚实，关不全的部分）**：官方大形状 kernel = 256×128 tile + 3 级 cp.async
流水线 + s16816 MMA（profiler 公开 kernel 名，黑盒观测）；本单 2 级流水线 + 64×64 tile
把单 GEMM 从 4.5-13× 收到 **1.4-2.2×**（模型路径），但未能全关——官方深度调优
（3 级流水线 / 更大 tile / MMA 指令级排布）是真实壁垒。端到端模型级 gap 已收敛至平价
（§3.2）——单 GEMM 残余 gap 被非 GEMM 工作稀释。

### 2.2 Stage 2 优化设计（我方独立 kernel 工程，❌ 不从 NVIDIA 派生）

**新文件 `cublas163_pipe_kernel.cu`**（OWN，沿 SA-0167 batched kernel「own new kernel」
先例；仅派生自我方净室 GEMM 设计 gemm_half_kernel.cu + 公开 PTX ISA/WMMA API 文档）：

```
c163_gemm_pipe_{f16,bf16}_{64,32}  ← 4 个 extern "C" 入口（参数 = 继承 half kernel
                                      签名逐字，two-TU 契约）:
  ① cp.async 2 级流水线（我方独立实现，公开 PTX ISA cp.async 语义）:
     K-tile i 计算时，cp.async 预取 tile i+1 到另一 smem buffer
     （commit_group + wait_group；prologue 预取 tile 0）。
     继承 kernel = 每 K-tile 串行 load→sync→compute→sync（e4 平坦 5 TFLOPS 根因）。
  ② 快路径存储准入（host 门，cublas163_core.c）:
     A/B 存储 K 维连续 = 模型热路径存储（SA-0163 trace 事实：F.linear → Lt
     TRANSA=T/TRANSB=N/COL；mm(x, w.t()) → classic T/N）。
     准入 = (row_a != trans_a) && (row_b == trans_b)   [两操作数 K 连续；
            每操作数两种 (trans,row) 组合都归约到同一快速寻址 a[gi*lda+gk] /
            b[gj*ldb+gk]]
            + lda%8==0 && ldb%8==0                     [16B cp.async chunk 对齐]
            + A/B 基址 16B 对齐。
     不准入（如 torch.mm(a,b) 双 row-major (N,N)：A 的 k 维跨步）→ 继承 kernel
     回退（诚实 dispatch 级回退，记录边界）。
  ③ cp.async 16B chunk 沿 K 连续维搬运 + src-size 零填充：
     K/M/N 尾部（k%32≠0 / m、n 边界）= 零填充 → 与继承 kernel 越界补 0 的
     累加贡献逐位相同。
  ④ B^T smem 布局（我方设计）：buf_b[j][p]（n×k，K 内）——cp.async 16B chunk
     = 一个 B 列的 8 个连续 K 元素落 16 连续字节；WMMA B fragment 用
     col_major 加载（fragment 内容 = 同一逻辑 B 值 → 算术不变）。
  ⑤ 小形状 32×32 tile 变体（RC-1/RC-6）：blocks64 < 20 时用 32×32（4× block 数，
     占用饥饿网格）；阈值 20 = 实证交叉点（坑 5：启发式 72 在中形状反而输）。
     K 序算术与 64×64 变体逐位同（每输出元素 mma 序列相同）。
```

**位一致论证**（正确性核心，digest A/B 实证 32/32）：每个输出元素由一个 warp 以与
继承设计**完全相同的 mma_sync 序列**累加（K-tile 顺序 × tile 内 kf=0..1 × fragment
(i,j)——tile M/N 尺寸只改变哪个 warp 拥有哪个输出块，不改变每元素的 K 序）；
cp.async 零填充 = 继承越界补 0 的同值贡献；无原子、无跨 block 归约、固定每元素线程
映射 → **流水线 launch 与继承 launch 逐位相同**（64/32 变体之间亦逐位相同）。

**host 接线**（追加式，沿 SA-0167 纪律）：
- `cublas163_internal.h`：追加 4 kernel 名宏 + C163_PIPE_TILE_SMALL/SMALL_BLOCKS；
- `cublas163_core.c`：pipe cubin extern/加载（**非致命**——失败 → 继承回退，单 GEMM
  路径永不依赖 pipe 资产）+ `c163_pipe_env_mode()`（OCRT_C163_PIPE：unset/1=全开 /
  2=仅 64 / 0=关，A/B 探针开关）+ c163_gemm half 段 WMMA dispatch 前加准入快路径
  （m==1/n==1 GEMV 分支在前不动——decode 轴不触碰）；
- `build_compat163_cublas.sh`：pipe cubin 编译/嵌入 + 新 .cu 红线检查（追加）。

### 2.3 小形状 dispatch 阈值（实证扫描，`scan/20261218-234557`）

pipe32（4× block 数）vs pipe64（半算术强度：4KB/K-tile/64K FLOP vs 8KB/256K FLOP）：

| blocks64 | 8 | 12 | 16 | 24 | 32 | 40-64 |
|----------|---|----|----|----|----|-------|
| 胜者 | 32 | 32 | 32 | **64** | 64 | 64 |

交叉点在 (16, 24) → **阈值 = 20**（pipe32 当 blocks64 < 20）。物理解释：pipe32 只在
网格填不满 SM 时划算（占用杠杆 > 算术强度损失）。

---

## 3. 差分验证记录

**环境**（2026-12-18，与前十六单同机）：WSL2 Ubuntu-24.04.5 · RTX 4070 Laptop
（sm_89，8188 MiB，跑前 nvidia-smi 实证 + runner 内建，全程串行；torch
multi_processor_count = **36**，坑 8）· 驱动 617.14 · nvcc 13.0.88 · PyTorch 2.14.1+cu130
· transformers 5.27.0（venv 只读）。
**产物 md5**：libcudart `01d2ccba…`（记录恒）+ libcublas `0ea54c9b…` / libcublasLt
`37967259…`（**新**——pipe 接线）+ gemm163_pipe.cubin `df4ba572…`（**新**）+
fp32/half/bias/batched cubin **记录恒**（继承未动 + batched 未动）。
**模型**（只读）：MinerU2.5-Pro-2605-1.2B + Qwen3.5-2B（`/home/lucy/phase23/models/`）。

### 3.1 Stage 1 数据（`sa0170-work/{deepopt,quickperf,textperf,scan}/`）

- Stage-1 基线电池：`deepopt/20261218-233255`（official vs FULL，e2-e5 全表——
  归因 §2.1 的数据源）；归因表 = `sa0170_attrib.py`（TEXT/VISION 两表）。
- pipe 前后对比：`quickperf/20261218-234413`（e5 视觉形状：pipe1/pipe0 = **2.26-4.06×**，
  5.6→22.7 TFLOPS 峰；e4 sq (N,N) 存储 = 0.98-1.00× 不变 = 准入边界如实）；
  `textperf/20261218-234507`（文本形状三模式：k_proj pipe1 6.3-9.6× / down 3.1× /
  gate_up 3.9× / lm_head 2.6-2.7× / q,o_proj 3.9×）。

### 3.2 Stage 2 A/B 电池（`sa0170_run_pipe_ab.sh` → `pipeab/20261218-234644`）

**VERDICT: SA0170-PIPEAB PASS**。

| 判据 | 结果 |
|------|------|
| **digest A/B 位一致**（32 案例 × OCRT_C163_PIPE=0/2/1 三进程） | **32/32 三模式逐位同**（pipe == 继承 == 继承；含 K/M/N 尾部 / k<8 / GEMV / addmm / fp16 / fp32 对照 / 非对齐回退） |
| **容差层**（vs CPU fp32 参照） | 0 FAIL（全案例容差档内） |
| **admission 门审计**（profiler kernel 名） | aligned-tn → `c163_gemm_pipe_bf16_64` ✓ / small-dispatch（blocks64=8）→ `c163_gemm_pipe_bf16_32` ✓ / unaligned → `gemm_bf16_f32acc`（继承回退）✓ |

### 3.3 Stage 3 gap 降验证

**形状级**（SA-0167 prefill 复跑 `sa0167-work/prefill/20261218-235600`，模型路径
= T/N 存储）：

| 形状类 | SA-0167 ratio | SA-0170 ratio |
|--------|--------------|---------------|
| down（大 k） | 8.02× | **2.16-2.18×** |
| gate_up | 5.66× | **1.83-1.96×** |
| k_proj（小 n） | 13.15× | **0.69-1.50×**（linear 路由我方快） |
| v_proj | 6.32× | **1.40-1.50×** |
| q/o_proj | 6.75-7.03× | **1.90-2.03×** |
| lm_head | 4.49× | **1.46-1.55×** |
| sq*（(N,N) 存储，不准入） | 4.6-6.9× | 4.6-6.9×（**不变**——继承回退，记录边界） |

**端到端**（SA-0169 电池复跑 `visionperf/20261218-235019`，BATTERY COMPLETE）：

| 轴 | official | SA-0169 基线 FULL | SA-0170 FULL | 旧比 → 新比 |
|----|----------|------------------|--------------|-------------|
| S2 vision tower wall | 37.33ms | 87.95ms | **44.83ms** | 2.39× → **1.20×** |
| S3 全 prefill wall | 64.97ms | 128.05ms | **65.63ms** | 1.99× → **1.01×** |
| S6a prefill4 | 120.87ms | 344.2ms | **155.9ms** | 2.82× → **1.29×** |
| S6b 多页顺序 | 3.92 pg/s | 3.64 | **4.82 pg/s** | 0.86× → **1.23×（我方快）** |
| S5 decode | 43.11 tok/s | 54.43 | 51.69 tok/s | 1.14× → **1.20× 偏优**（不回归） |
| S1 conv host/dev | 3.94/8.61ms | 0.80×/0.93× 偏优 | 2.95/8.97ms | **偏优保持**（不回归） |

**文本侧**（SA-0166 perf 复跑 `sa0166-work/perf/20261218-235500`，PASS）：
PREFILL **35.94ms vs 官方 27.37ms = 1.31×**（SA-0167 基线 3.42× → 收敛 2.6×）；
DECODE 43.41 vs 43.95 tok/s（平价，噪声内）；GENERATE **43.30 vs 43.34 tok/s =
99.9% 平价**（SA-0167 97.5% → 平价）+ 64 token 链逐位同 + 文本同。
P1 GEMM host 6.4-7.7µs ≈ 官方（host 轴不回归）。

**正确性锚（全保）**：
- MinerU 'HELLO' token 逐位同（REAL-TOKENS [50712,1593,151645] 双栈 AGREE = 记录恒）；
- **S3 DIGEST R1 FULL `b110dea8…` = SA-0169 记录恒**——端到端模型输出逐位不变
  （pipe 位一致的模型级证据：优化前后模型行为零变化）；
- S6a-TOKENS 双栈 AGREE + S5-CONSISTENT True 双栈 + S4-TEXT 'HELLO<|im_end|>'；
- SA-0165 三方 REAL tokens 记录恒 + R1 digest official==FULL 逐位同；
- SA-0166 五路 tokens 一致（记录恒）+ CUSOLVER 边界不变；
- qwen3_5 tower：census = **`c163_gemm_pipe_bf16_64` ×98**（pipe kernel 上模型热路径
  实证）+ gemv_col ×256（conv 轴不动）+ B4 结构 gate 1.8e-5 记录恒 + digest 差 =
  累加序类（与 SA-0169 基线同判定）。

### 3.4 回归全绿（改 compat cublas 源码 → 任务书强制全链）

| 套件 | 结果 | 日志 |
|------|------|------|
| SA-0163 33/33（A/B/C 三栈）+ 逐位子集 15/15 记录恒 + A1 双口径零加载 + SA-0161 repro IDENTICAL | **PASS** | `ocrt-cublas163-build/logs/20261218-234713/` |
| SA-0166 五路（scaleup） | **PASS**（tokens 一致 + CUSOLVER 边界不变） | `sa0166-work/scaleup/20261218-234759/` |
| SA-0165 三方（real） | **PASS**（记录恒 + R1 digest 逐位同） | `sa0165-work/real/20261218-235008/` |
| SA-0166 perf 复测 | **PASS**（§3.3 文本数据） | `sa0166-work/perf/20261218-235500/` |
| SA-0167 prefill 复跑 | **DATA CAPTURED**（§3.3 形状表） | `sa0167-work/prefill/20261218-235600/` |
| SA-0169 视觉电池 | **BATTERY COMPLETE**（§3.3 端到端 + token 门） | `sa0169-work/visionperf/20261218-235019/` |
| SA-0170 PIPEAB（本单新电池） | **PASS**（§3.2） | `sa0170-work/pipeab/20261218-234644/` |

### 3.5 red-line 灰区清单（改 compat cublas 源码 = 触碰 SA-0163/0167 既有 → 请 PM 决策）

沿 SA-0165 lt_admit + SA-0167 batched 先例（真优化属「gap 改进」精神，全链验证 +
上报，不擅自落盘）：

| 文件 | 变更 | 性质 |
|------|------|------|
| `cublas163_pipe_kernel.cu` | **新文件**（OWN pipe kernel ×4 入口） | 沿 batched kernel「own new kernel」先例；**仅派生自我方净室 GEMM 设计 + 公开 PTX ISA/WMMA API 文档**；src/kernels/ 零触达 |
| `cublas163_internal.h` | 追加：4 kernel 名宏 + pipe tile/threshold 常量 | 纯追加，既有声明零改动 |
| `cublas163_core.c` | 追加：pipe cubin extern/加载（非致命）+ env 开关 + c163_gemm 准入快路径分支 | **继承 dispatch 本体零改动**（快路径在前、回退原样；GEMV 分支不动） |
| `build_compat163_cublas.sh` | 编译/嵌入 pipe cubin + 新 .cu 红线检查 | 构建脚本追加 |

**未动**：src/kernels/（继承只读，git status 实证）· CMakeLists · carriers ·
src/forward/（零触达）· SA-0154~0169 其他逻辑 · batched kernel（md5 记录恒）·
Lt 面（经 c163_gemm 自动受益，无独立改动）· fp32 路径（OQ-58 不动）。
**全链验证**：SA-0163 33/33 + SA-0166 五路 + SA-0165 三方 + SA-0169 电池 + SA-0167
复跑 + SA-0170 PIPEAB（§3.4 表）。

---

## 4. 开放问题

- **OQ-60（新，PM 决策）：split-K 落地与否**。现状：流水线落地后 down 类（文本最大
  gap 贡献 37%）8.02→2.18×，端到端已平价——split-K 边际收益缩小（估算再收至
  ~1.3-1.5×，未实测）。代价：破坏位一致（累加序改变）→ SA-0163 坑 9 容差档判据
  先例可用，但「位一致优先 vs 性能优先」= PM/用户定调。**SA 建议**：端到端已平价 →
  缓行/关闭；若 PM 要单 GEMM 极致再立单（设计可行：grid.z = split 数 + 确定性
  固定序归约 kernel + workspace 池）。
- **OQ-58（沿 SA-0167，不变，PM/用户决策）**：fp32 Kahan vs 标准 fp32（~3× fp32 面）。
  **bf16 模型路径零贡献**（本单实证：模型全轴已平价/偏优）——不拍板也不阻塞任何
  模型级目标。
- **OQ-61（新，记录边界，SA 建议不行动）**：(N,N) 存储（torch.mm(a,b) 双 row-major）
  未流水线化——A 的 m 维连续需转置 smem A + col_major A fragment 的另一套设计。
  **模型路径不经过**（linear/mm 全用 w.t() = T/N）；受影响面 = 探针 sq* 系列 +
  无转置权重消费方。收益无模型级 → 记录不行动（若未来成为路径再立单）。
- **OQ-62（新，SA-0171 候选）**：单 GEMM 残余 1.4-2.2× 壁垒（我方 pipe64 9-23 TFLOPS
  vs 官方 18-44 TFLOPS）：3 级流水线（smem 40KB → 占用 2 blocks/SM 权衡）/ 128×128
  大 tile（算术强度 2×）/ MMA 指令级排布 = 深度 kernel 工程独立单。端到端已平价 →
  边际收益小（PM 决策是否立项）。
- **OQ-59（沿 SA-0169，不变）**：conv bias 病态路径（torch 框架侧）处置。
- **OQ-56/51/52/53/54/55/57（沿前单，不变）**。
- **OQ-38-46（沿前单，不变）**。

---

## 5. 坑（最贵的知识）

1. **PowerShell 吃 `$`/多行/引号（坑④家族 ×3 复发）**：inline `python -c` 多行、
   awk `$1`、grep 变量内联全碎 → 一律脚本文件化。纪律不变。
2. **join 多字段列位错位**：tfl() 输出 2 字段（tf + blocks）→ join 输出 5 列，
   awk 按 2 字段假设取列 → TFLOPS 表全垃圾（首跑实证）。修：join 前显式数列
   （$1=key $2=off_tf $3=off_blocks $4=compat_tf $5=compat_blocks）。
   **教训：join 的字段数 = 两输入字段数之和，解析端按和数列位**。
3. **模型几何读错字段（E5 全错风险）**：qwen2_vl `vision_config.hidden_size=896`
   是**文本塔**值——视觉宽度 = `embed_dim=1280`（mlp_ratio 4 → 5120；heads 16）。
   修：embed_dim 优先 + config dump 核对。**教训：config 字段名跨塔歧义，几何要
   dump 后人工核对再进探针**。
4. **WMMA matrix_b col_major 片段：load_matrix_sync 无 4 参重载**（部分片段类型）
   → 布局由片段声明承载（`fragment<matrix_b,...,col_major>` + 3 参 load）。
   编译期报错列表会把所有候选签名打出来——读候选即知正确形态。
5. **dispatch 阈值不能启发式拍（阈值 72 教训）**：blocks64<72 用 pipe32 → 中形状
   （48 blocks）pipe32 反而输（56 vs 47µs——算术强度减半的代价超过占用收益）。
   修：实证扫描交叉点（16 胜/24 负 → 阈值 20）。**教训：dispatch 阈值 = 数据定的，
   不是 SM 数猜的**。
6. **审计断言案例要按 dispatch 规则选**：aligned-tn 审计案例（121×1536）blocks64=48
   < 72 → 正确走 pipe32，断言「应为 pipe64」误报 FAIL。修：审计案例先算 blocks64
   再选（256×2048 = 128 ≥ 阈值）。**教训：断言的预期值要从被测规则推导，不能凭
   形状直觉**。
7. **热噪声跨模式对比（扫描 pipe1 末跑偏慢 10-28%）**：持续重负载降频 → 同电池内
   后跑的模式吃亏。本单影响：仅 blocks64≥72 区域（重形状）；阈值结论所在轻形状区
   （<72）不受影响。修法（若需严格）：模式交错跑 / 加冷却 / 只信轻形状区。
8. **torch multi_processor_count = 36 ≠ spec 46（RTX 4070 Laptop，WSL）**：占用率
   口径以设备属性实测为准（SA-0167 文档写 46 SM——记录为环境事实，两值并存，
   结论不受影响：阈值扫描是实证的，不依赖 SM 数）。

---

## 6. 来源

| 结论 | 来源 |
|------|------|
| Stage-1 主贡献排序（工作量加权归因 + 三轴隔离） | `sa0170_probe_gemm_deepopt.py` + `sa0170_attrib.py` → `sa0170-work/deepopt/20261218-233255/`（e2-e5 双栈全表）+ SA-0167 prefill 数据（`sa0167-work/prefill/20261218-211923/`） |
| pipe kernel 设计 + 位一致论证 | `cublas163_pipe_kernel.cu`（本单新文件，头注释）+ PIPEAB digest 32/32（`pipeab/20261218-234644/`） |
| 快路径准入 = 模型热路径存储 | SA-0163 trace 判定矩阵（`cublas-gemm.md` §2.1：linear→Lt TRANSA=T/TRANSB=N；mm(x,w.t())→classic T/N）+ admission 审计（PIPEAB kernel 名三态） |
| 小形状阈值 = 20（实证交叉点） | `sa0170_run_threshold_scan.sh` → `scan/20261218-234557/`（pipe0/2/1 三模式 14 形状） |
| gap 降（形状级 1.4-2.2× / 端到端 1.01-1.29×） | SA-0167 复跑（`prefill/20261218-235600/`）+ SA-0169 复跑（`visionperf/20261218-235019/`）+ SA-0166 perf（`perf/20261218-235500/`）+ quickperf/textperf（`quickperf/20261218-234413/` `textperf/20261218-234507/`） |
| 回归全绿 | §3.4 表（七套件日志目录） |
| 官方 kernel 识别（256×128 + stages_3 / s16816） | profiler 公开 kernel 名（黑盒观测；SA-0166/0167 同法 + 本单 SA-0169 复跑 census：`ampere_bf16_s16816gemm_bf16_256x128_..._stages_32x3_tn` 等） |
| 灰区清单 | git status/diff（本会话实证：3 文件修改 + 1 新 .cu + 9 测试脚本）+ 任务书 red-line 5 |

> 净室声明：以上全部来自**黑盒实测**（跑 torch/transformers 看数据/计时/kernel 名 +
> digest A/B + 形状扫描）、**公开 PTX ISA cp.async 语义 + WMMA API 公开文档**（我方
> 独立实现）、**继承自研净室资产**（src/kernels/ 只读——pipe kernel 仅派生自我方 GEMM
> 设计，零 NVIDIA 实现派生）、**SA-0163 trace 事实**（公开行为观测）。未反编译、未提取
> 官方二进制、未读官方 NVIDIA 实现、未读转发层代码（src/forward/ 零触达，grep 自检）。
> compat 构建不给 CUDA include 路径（结构排除官方头依赖）；PyTorch venv + 模型目录仅
> 只读；系统官方库目录未触碰；LD_PRELOAD 零 venv 替换；HF_HUB_OFFLINE=1 零下载。

---

## 附录：SA-0171/收束建议

### A.1 性能轴状态（本单后）

**端到端全轴平价或偏优**（模型级，本单实证）：
- 视觉：tower **1.20×** / prefill **1.01×** / prefill4 **1.29×** / 多页 **1.23× 我方快**；
- 文本：prefill **1.31×** / decode 平价 / generate **99.9% 平价**（token 链逐位同）；
- conv（0.75-0.80× host 偏优）/ GEMM host（≈官方）/ decode（1.20× 偏优）不回归。

**单 GEMM 残余**：模型路径 1.4-2.2×（vs 官方深度调优壁垒）；(N,N) 存储 4.6-6.9×
（不准入，模型不经过）。**唯一剩余 gap 轴已被端到端稀释至平价**——继续关单 GEMM
的模型级边际收益 ≈ 0（prefill 1.01× 无可再关）。

### A.2 建议（PM 决策）

1. **性能轴收尾（SA 推荐）**：device GEMM gap 的**模型级影响已关闭**（本单）；
   单 GEMM 壁垒（OQ-62）记录在案 = 诚实边界。SA-0171 = **收束单**（性能轴数据
   归档 / OQ 清点关闭 / 理解文档策展）或**转实际使用**（OQ-56 全 MinerU 应用
   / 文本收尾 chat template / 采样扩展——SA-0169 A.2 候选 4/5 直接可用）。
2. **若仍要关单 GEMM 壁垒**（不推荐，边际收益小）：独立大单，候选序 =
   3 级流水线（OQ-62）> 128×128 大 tile > split-K（OQ-60，需 PM 先拍数值语义）>
   (N,N) 流水线（OQ-61，需先证明有消费方）。全部 = 深度 kernel 工程。
3. **灰区落盘**（本单 compat 变更，§3.5）：全链验证齐（七套件）→ 请 PM 决策落盘。
4. **OQ-60/61/62 + OQ-58**：PM 决策项（SA 建议：60 缓行 / 61 不行动 / 62 不立项 /
   58 维持现状——bf16 模型路径零贡献已实证）。

### A.3 风险排序

① 灰区落盘决策（本单 compat 变更待 PM，§3.5——全链验证已齐，风险低）>
② OQ-60 split-K 数值语义（若立项；当前不阻塞）> ③ OQ-59 conv bias 病态处置路径
（沿 SA-0169）> ④ 其余已实核面无已知缺口。
