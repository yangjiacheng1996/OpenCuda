# docs/understanding/compat/perf-production.md

> **族**：独立基座兼容层（compat）· 生产可用性性能轴。**状态**：SA-0167 首稿（2026-12-18）。
> 前置 = `large-model-scaleup.md`（SA-0166：性能基线第一手数据）+ `cublas-gemm.md`
> （SA-0163：GEMM 独立性 + compat cublas 源码结构）+ `real-model-scaleup.md`（SA-0165：真实模型模板）。
> 六段式（目标边界 / 黑盒模型 / 差分验证记录 / 开放问题 / 坑 / 来源），每条结论标来源。
> PM 策展；SA 经 PM 提交发现。**附录 = SA-0168 建议**。

---

## 1. 目标边界

**本单（SA-0167 / T-foundation-perf-production）= 独立基座第十四单 · 生产可用性性能轴**。
SA-0166 已证「单用户推理生产可用」（decode 平价 + generate() 97.5% 平价）并留下三个
性能靶：① batched 25× host 开销（OQ-39，具体）；② prefill 3.46×（设备侧 kernel 效率）；
③ 生成吞吐复测。本单三阶段：

- **Stage 1（具体修复，核心）**：batched GEMM 从 host 循环 N 次 launch → **单次
  strided-batched launch**（grid.z = batchCount）——OQ-39 host 25× → ~1×，正确性无损。
- **Stage 2（根因调研，bounded）**：prefill GEMM 3.46× 的根因证据链 + 优化计划
  （**不追求本单关差距**——NVIDIA ampere kernel 高度调优壁垒 = SA-0168）。
- **Stage 3（复测）**：Qwen2.5-1.5B 生成吞吐 vs SA-0166 基线 + 官方。

**不做**（bounded）：prefill GEMM 关差距（= SA-0168，本单只交根因 + 计划）；
cusolver 共存面（OQ-51，PM/用户决策）；视觉路径（OQ-55）；Lt batch>1 单次 launch
（现状循环；torch Lt = batch 1 → 非热路径，§4 OQ-57）；fp32 Kahan 数值取舍
（OQ-58，PM/用户决策）；GEMV（已平价，不动）。

**红线遵守**（任务书 §二）：净室 §2（batched kernel **仅派生自我方净室 GEMM 设计**
——src/kernels/gemm_kernel.cu Kahan + gemm_half_kernel.cu WMMA，均本基座自有资产；
公开签名/枚举 = cublas_api.h 只读转录 + 行号注源；❌ 反编译/提取官方二进制/SASS
逆向/从 NVIDIA 实现派生）；决策 3 绿地（零 forward/OPENCUDA_FORWARD/转发体 host/
官方句柄耦合；对照官方 = TEST-ONLY）；不碰系统官方库（nvcc 工具链 + 公开头只读）；
不做 venv 替换（LD_PRELOAD 零 venv 改动，venv + 模型目录只读）；不下载
（HF_HUB_OFFLINE=1）；不实现 cudnn；**改 compat cublas 源码 = 触碰 SA-0163 既有
（red-line 5 灰区）——沿 SA-0165 lt_admit 先例：全链验证 + 如实上报请 PM 决策，
不擅自落盘**（§3.5 灰区清单）；src/kernels/ 只读未动（git status 实证）；dlsym 纪律
（本单零新 dlsym——探针 ctypes = SA-0166 gemm_host 先例同类 TEST-ONLY）；GPU 跑前
nvidia-smi（全 runner 内建）；不自行 commit/push。

---

## 2. 黑盒模型

### 2.1 Stage 1 修复设计（OQ-39：batched 单次 strided-batched launch）

**根因**（SA-0166 §2.4.1 数据，本单复证）：我方 `gemm_batched_loop`（cublas163_classic.c）
逐 batch item launch（`gemm_sgemm_fp32`×N，host 311.1µs ≈ 64×4.9µs）vs 官方单
strided-batched kernel（`ampere_sgemm_128x128_nn`×1，host 12.2µs）= 25.5×。

**设计**（修法 = 任务书选项 a 的自研落地；继承 kernel 无 batch/stride 形参且
src/kernels/ 只读 → compat 层**新自研 kernel**，沿 SA-0163 `cublas163_bias_kernel.cu`
「own new kernel」先例）：

```
cublas163_batched_kernel.cu（OWN，仅派生自我方净室 GEMM 设计）:
  c163_gemm_sgemm_batched   ← gemm_kernel.cu 设计（Kahan fp32，tile 128×128，
                              block 16×16，thread 8×8）+ strideA/B/C（元素单位）
                              + blockIdx.z 选 slice
  c163_gemm_f16/bf16_batched ← gemm_half_kernel.cu GemmHalfBody 设计（WMMA
                              fp32-acc，tile 64×64，K 32，block 128）+ 同扩展
  z-slice = 基址指针 += z*stride（任何索引之前）——与 host 循环的逐项偏移指针
  逐元素等价；NULL 守卫（alpha==0/beta==0 时 A/B/C 可为 NULL——BLAS 不读约定；
  NULL 指针算术即使不解引用也是 UB，故守卫在偏移之前）
```

**位一致论证**（正确性核心）：每个输出元素恰由一个线程以与单 GEMM launch **完全
相同的算术**计算（同 tiling、同累加序、同 BLAS 不读规则、同 C/D 别名安全）→
batched launch 与逐项循环 **bit-identical**（确定性：无原子、无跨块归约、固定
per-element 线程映射）。**实证 14/14 形状逐位同**（§2.2，digest A/B）。

**host 接线**（cublas163_classic.c / cublas163_core.c，追加式）：
- `gemm_batched_loop` 顶部加 batched 快路径（`c163_gemm_batched`），回退循环保留：
  回退条件 = `OCRT_C163_BATCHED=0`（A/B 探针开关）/ batch==1 / batch>65535
  （driver grid.z 上限）/ **half 且 m==1||n==1**（逐项 GEMV 更快；batched GEMV
  非热路径——decode GEMV 非 batched）/ `c163_gemm_batched` 报 NOT_SUPPORTED。
- `c163_gemm_batched`（core）：验证镜像 `c163_gemm`（公共 BLAS 契约；并列而非
  重构进 c163_gemm——SA-0163 代码最小 diff 纪律）；grid=(⌈n/TILE_N⌉, ⌈m/TILE_M⌉,
  batchCount)；batched cubin 加载**非致命**（失败 → NOT_SUPPORTED → 循环回退 =
  SA-0163 行为：正确、较慢；单 GEMM 路径永不依赖 batched 资产）。
- `c163_launch` 加 gz 形参（既有三调用点传 1，行为不变）。
- **Lt batch>1 仍循环**（cublasLtMatmul 的 batch 循环未动——torch Lt = batch 1，
  SA-0163 trace 事实；非热路径，§4 OQ-57）。

### 2.2 Stage 1 验证结果（`sa0167_run_batched.sh`，`sa0167-work/batched/20261218-211540/`）

**VERDICT: SA0167-BATCHED PASS**。

| 判据 | 结果 |
|------|------|
| **A/B 位一致**（batched ON vs `OCRT_C163_BATCHED=0` 循环，14 形状 digest） | **14/14 逐位同**（含 SA-0166 OQ-39 形状 + SA-0163 形状 + 非方/转置/广播/退化） |
| **正确性**（vs 逐项 mm 参照，SA-0163 TOL 档） | compat **rel=0.00e+00 全 14 形状**（逐位同参照——同 kernel 算术）；官方 fp32 rel 1e-7~2e-6 / bf16 0~5.6e-3（累加序类，容差内） |
| **OQ-39 host**（bmm64×512³ fp32，SA-0166 探针同口径） | 官方 12.0µs / **compat-batched 10.0µs** / compat-loop 306.8µs → **25.5× → 0.83×（快于官方）** |
| kernel 审计（profiler） | compat-batched = **`c163_gemm_sgemm_batched`×1**（单 launch）；loop = `gemm_sgemm_fp32`×N；官方 = `ampere_sgemm_128x128_nn`×1 |
| ctypes 直接入口（公开签名 23 参数转录） | **6/6 双栈过**（normal/stride-0 广播/batch=1 × fp32/bf16）；**stride-0 广播 = 公开 API 允许、torch 可能物化——ctypes 强制 stride 0 验证 kernel 处理**；compat bf16 digest == 官方 bf16 digest（小形状逐位同） |
| device（如实记录，非本单判据） | bmm64×512³ fp32：官方 1789.2 / batched 6724.8 / loop 12079.6µs → 单 launch 较循环 **1.8×**（小 batch 尾部效应消除），仍慢官方 3.8× = **kernel 效率（§2.3 Stage 2 领域）**；32×1536³：batched 77543.9 ≈ loop 78932.4（GPU 吞吐 bound，序列化主导——单 launch 不改变总工作量） |

**bmm 全形状 host/device**（official / compat-batched / compat-loop，µs）：

| 形状 | host | device |
|------|------|--------|
| bmm64-512 fp32 | 12.0 / **10.0** / 306.8 | 1789.2 / **6724.8** / 12079.6 |
| bmm32-1536 fp32 | 12.6 / **10.6** / 155.4 | 23317.0 / **77543.9** / 78932.4 |
| bmm64-512 bf16 | 12.5 / **9.5** / 314.9 | 448.8 / **3486.9** / 4891.2 |
| bmm32-1536 bf16 | 13.8 / **9.7** / 149.0 | 6799.0 / **43593.3** / 46134.8 |

### 2.3 Stage 2 根因调研（prefill GEMM 3.46×，bounded）

**方法**：模型同形 GEMM（Qwen2.5-1.5B config 只读：hidden=1536 / intermediate=8960 /
heads=12×128 / kv=2×128 / vocab=151936 tied / bf16）× 双栈 device 计时（cuda events
median 30）+ profiler kernel 名 + TFLOPS 换算 + 规模序列归因。
`sa0167_run_prefill.sh` → `sa0167-work/prefill/20261218-211923/`。

**官方 kernel 识别**（profiler 实测，公开 kernel 名 = 黑盒观测）：
- bf16 大形状：`ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn`
  ——**256×128 tile + 3 级 cp.async 流水线（stages_3）+ s16816（16×8×16）MMA**；
- bf16 小形状（n=256 类）：`cutlass_75_wmma_tensorop_bf16_s161616gemm_bf16_32x32_32x1_nn_align1`
  ——**32×32 小 tile 回退 + align1**（形状专用 dispatch）；
- fp32：`ampere_sgemm_128x128_nn`（SA-0166 已识别；分层归约/split-K 家族——
  SA-0019 kernel 注释记录的官方行为观察）。

**我方**：`gemm_bf16_f32acc`（WMMA 64×64 / K32 / block 128，**单级串行** load→sync→
compute→sync）+ `gemm_sgemm_fp32`（128×128 Kahan）+ batched 面 `c163_gemm_*_batched`。

**每形状 device 比**（official | compat | ratio，bf16 = 模型路径）：

| 形状类 | 例子 | ratio | 官方 TFLOPS | 我方 TFLOPS |
|--------|------|-------|-------------|-------------|
| 小 n（block 饥饿） | k/v_proj n=256 | **13.1-13.6×** | 7.74 | 0.59 |
| 大 k（无 split-K） | down k=8960 | **8.0-8.3×** | 25-26 | 3.14 |
| 计算 bound | gate_up n=8960 | **5.7-5.9×** | 24.6-26.7 | 4.35-4.55 |
| 巨型 n | lm_head n=151936 | **4.5×** | 25.8 | 5.72-5.75 |
| 中形状 | q/o_proj | 6.7-7.0× | 18.0 | 2.56-2.69 |
| attn bmm（batched 面） | 12×121×128@128 | **1.22-1.24×** | 1.83-1.91 | 1.47-1.57 |
| fp32 全形状 | — | 2.9-21.6× | 2.7-10.7 | 0.20-3.23 |
| 规模序列 bf16 | sq512→sq4096 | 5.03→6.90× | 13.9→37.7 | 2.8→5.5 |
| 规模序列 fp32 | sq512→sq4096 | 4.69→3.62× | 7.3→9.7 | 1.6→2.7 |

**根因（RC，证据→结论）**：
- **RC-1 tile 尺寸/量化 + 小形状 dispatch**：我方 64×64（bf16）单 tile dispatch；
  官方 256×128（大形状）+ 32×32 回退（小形状）。k_proj（m=121,n=256）：我方
  grid = 4×2 = **8 blocks / 46 SM = 17% 占用**；官方 32×32 tile → 32+ blocks +
  可能的 split-K → 7.74 TFLOPS vs 我方 0.59。**证据**：小 n 形状 13× = 全表最大
  差距，且官方 kernel 名随形状切换（256x128 ↔ 32x32_align1）。
- **RC-2 无软件流水线**：我方 kernel 每 K-tile 串行 load→sync→compute→sync；
  官方 `stages_3` = cp.async 多级预取（计算当前 tile 时预取下一 tile）。
  **证据**：计算 bound 形状（gate_up/lm_head/sq4096）差距 4.5-6.9× 且随规模增大
  （官方 37.7 TFLOPS @sq4096 = 流水线+大 tile 的规模效应；我方 5.5 平坦）。
- **RC-3 无 split-K**：大 k 形状（down k=8960）我方每 block 串行 280 个 K-tile、
  仅 24 blocks（半 GPU 闲置）；官方 split-K 家族（SA-0019 注释记录的官方分层
  归约行为）。**证据**：down 8×（k 大）vs gate_up 5.7×（k 小）——同 tile 面积，
  k 维加深差距扩大。
- **RC-4 Kahan fp32（~3×）**：继承 kernel 文档记录「补偿求和实测比朴素累加慢约
  3 倍」+ 本单数据（fp32 sq4096 我方 2.69 TFLOPS ≈ fp32 FMA 峰值/3/流水线差；
  fp32 差距普遍大于 bf16 的规模端）。**这是精度特性非 bug**（SA-0163 OQ-38：
  Kahan = 更精确；SA-0164 OQ-41 家族取舍）；**模型路径 = bf16 → RC-4 不影响
  模型 prefill**（影响 fp32 GEMM 面）。
- **RC-5 寄存器压力/占用**：fp32 kernel 64 acc + 64 comp = 128+ 寄存器/线程 →
  占用受限；官方 kernel 寄存器调优。（与 RC-2 交互，单列记录。）
- **RC-6 无形状专用 dispatch**：官方按形状选 kernel（含小 tile/align1 回退）；
  我方单 kernel dispatch（仅 m==1/n==1 GEMV 分派）。**证据**：k_proj 13× vs
  官方小 tile 回退 kernel 名的出现。

**模型级换算（诚实记录）**：prefill wall 3.46×（92.84 vs 26.84ms）= 单 GEMM 差距
（4.5-13×）被非 GEMM 工作稀释（norm/rope/silu/flash attention/host）。**且 bmm
batched 不在模型热路径**（SA-0166 r10 审计：attention = SDPA→flash torch kernel）
——Stage 1 修复不改变 Qwen2.5 吞吐（Stage 3 实证，§2.4）；其价值 = bmm API 消费面
（eager attention / 用户 bmm / 未来路由）+ device 改善（§2.2）。

**attn bmm 1.22× 的正面数据**：新 batched kernel 在 attention 几何（12×121×128@128）
与官方同量级（官方此处也用 32×32 align1 小 kernel）——batched 修复后 bmm 面
decode-adjacent 形状已具竞争力。

### 2.4 Stage 3 生成吞吐复测（`sa0166_run_perf.sh` 原样复跑，
`sa0166-work/perf/20261218-212009/`）

| 指标 | 官方 | FULL compat（本单） | SA-0166 基线 | 判定 |
|------|------|--------------------|--------------|------|
| PREFILL median | 27.12 ms | **92.82 ms（3.42×）** | 26.84 / 92.84（3.46×） | **持平基线**（线性投影 kernel 效率 = §2.3 领域） |
| DECODE | 43.64 tok/s | **44.28 tok/s** | 43.23 / 44.70 | 持平（噪声内） |
| GENERATE（64-tok） | 41.86 tok/s（1528.8ms） | **42.11 tok/s（1519.8ms）** | 42.36 / 41.30 | 持平（噪声内） |
| GENERATE tokens | 64 链 | **逐 token 同官方** | 同 | 无回归 |
| 生成文本 | 连贯事实正确 | **同文本** | 同 | 生产可用级保持 |
| P1 GEMM host（ours） | 8.78-13.94µs | **6.58-10.32µs** | 6.83-8.10µs | ≈ 官方（gz 形参无可测影响） |

**读数（诚实）**：batched 修复**不改变** Qwen2.5-1.5B 吞吐——bmm 不在模型热路径
（§2.3 模型级换算）；prefill 3.4× 差距 = 线性投影单 GEMM kernel 效率（RC-1/2/3/6，
SA-0168）；decode/generate 平价保持。OQ-39 的 host 25× 已关（§2.2），device 端
bmm 效率归入 SA-0168（与 prefill GEMM 同一 kernel 工程）。

### 2.5 判据分层（沿 SA-0164/0166，本单全部复验）

| 层 | 判据 | 本单结果 |
|----|------|----------|
| L1 计算路径 | 真实模型全链经我方栈 | ✅ SA-0165 三方一致 + SA-0166 五路一致（记录恒）复跑过（§3） |
| L2 可去重库驻留 | 官方 cublas 族 + cudart 零映射 | ✅ r8 maps + A1 双口径（本单电池） |
| L3 不可去重库驻留 | cudnn | ⚠ mapped 但 never executor（沿 SA-0166，不变） |
| L3' 按需 dlopen 族 | cusolver | ✅ recurrent 路径零映射；chunked BLOCKED 边界不变（r6b） |

---

## 3. 差分验证记录

**环境**（2026-12-18，与前十三单同机）：WSL2 Ubuntu-24.04.5 · RTX 4070 Laptop
（sm_89，8188 MiB，跑前桌面常驻 ~2.7GB / 0% util，全 runner nvidia-smi 内建）·
驱动 617.14 · gcc 13.3.0 · nvcc 13.0.88 · PyTorch 2.14.1+cu130 · transformers 5.27.0
（venv 只读）。
**复跑命令**（全在 WSL Ubuntu-24.04，仓库根 = /mnt/d/workspace/github/OpenCuda）：

```bash
# 重建（双 compat）
bash src/foundation/compat/build_compat162.sh                 # cudart compat（md5 记录恒）
bash src/foundation/compat/cublas/build_compat163_cublas.sh   # cublas 对（含 batched kernel）
# Stage 1 验证（A/B 位一致 + ctypes + host 门）
bash src/foundation/tests/sa0167_run_batched.sh
# Stage 2 根因数据
bash src/foundation/tests/sa0167_run_prefill.sh
# Stage 3 吞吐复测（SA-0166 模板原样）
bash src/foundation/tests/sa0166_run_perf.sh
# 回归（改 cublas 源码的强制全链）
bash src/foundation/compat/cublas/build_compat163_cublas.sh --run   # SA-0163 33/33 + A1 + repro
bash src/foundation/tests/sa0166_run_scaleup.sh                        # SA-0166 五路
bash src/foundation/tests/sa0165_run_real.sh                           # SA-0165 三方
```

**产物 md5**（`$HOME/ocrt-cublas163-build/artifacts163.md5`）：

| 产物 | md5 | 备注 |
|------|-----|------|
| libocrt_compat.so | `01d2ccba931d60481b2357c9bc5df0f0` | **记录恒**（确定性重建；SA-0166 同值） |
| libcublas.so.13 | `0bb2c2fbc327179482ded259e578b1de` | 新（batched 接线） |
| libcublasLt.so.13 | `a122c41856d0d78a2dc4b02b9b900d53` | 新（同上链接） |
| gemm163_batched.cubin | `f358731fd4f2f10fe3139faea9db6650` | **新**（SA-0167） |
| gemm163_fp32/half/bias.cubin | `5585cb28…` / `31b4f812…` / `0602f476…` | **记录恒**（继承未动） |

**电池结果**（日志：`$HOME/sa0167-work/{batched,prefill}/<ts>/` +
`$HOME/ocrt-cublas163-build/logs/20261218-211614/` +
`$HOME/sa0166-work/{perf,scaleup}/<ts>/` + `$HOME/sa0165-work/real/<ts>/`）：

| 套件 | 结果 |
|------|------|
| SA-0167 batched（§2.2） | **PASS**：A/B 14/14 位一致 + ctypes 6/6 双栈 + host 门（10.0 ≤ 2×12.0） |
| SA-0163 回归（`--run`） | **33/33 A=B=C** + 逐位子集 15/15（记录恒）+ 容差层全过 + A1 双口径零加载 + SA-0161 repro IDENTICAL |
| SA-0166 五路（scaleup） | **PASS**：r6==r7==r7b==r8==r11 = `[[11751,13,198,32,13,2912,198,33],[220,17,198,17,478,220,17,283]]`（记录恒）+ 零 gate + A1 + CUSOLVER 边界不变 |
| SA-0165 回归（real） | **PASS**：三方 IDENTICAL = `[[12095,13,576,6722,315,15344],[220,17,198,59,2533,4416]]`（记录恒）+ 零 gate + R1 digest 逐位同 |
| SA-0166 perf 复测（§2.4） | **PASS**：吞吐持平基线 + tokens/文本同官方 |
| SA-0167 prefill（§2.3） | **DATA CAPTURED**：34 形状 × 双栈 + kernel 名 + TFLOPS |

**迭代史**（爱迪生记录，失败也是数据）：
- **ctypes v1 全灭**（官方 6/6 rc=15 NOT_SUPPORTED + compat 6/6 segfault）：
  argtypes 漏转录公开签名的 `strideA` 槽（cublas_api.h:4926——lda 之后）→ 23 参数
  错位 1 格 → 官方验证拒绝（rc=15）/ 我方越界写（段错误）。读公开头（只读，行号
  注源）后转录修正 → 6/6 双栈过。**教训 = 坑 1**（签名转录纪律 + 官方对照的价值：
  官方 rc=15 立即暴露错位，compat 段错误暴露我方验证面窄于官方）。
- **host 门 grep 多行匹配**：`^BMM bmm64-512 ` 同时命中 fp32+bf16 行 → 门输出
  乱码（判据仍对但不可读）。修：锚定含 dtype 的完整行。教训 = 坑 3。
- **attn 计时 v1 把 softmax 放进被计时闭包**（每次调用重算 randn+softmax）→
  测的是 softmax 不是 bmm。修：attn 矩阵预计算在计时区外。教训 = 坑 2
  （SA-0163 坑 7 家族：探针测它声称测的东西）。

### 3.5 red-line 5 灰区清单（改 compat cublas 源码 = 触碰 SA-0163 既有 → 请 PM 决策）

沿 SA-0165 lt_admit 先例（真优化属「gap 改进」精神，全链验证 + 上报，不擅自落盘）：

| 文件 | 变更 | 性质 |
|------|------|------|
| `cublas163_batched_kernel.cu` | **新文件**（OWN batched kernel ×3 入口） | 沿 `cublas163_bias_kernel.cu`「own new kernel」先例；**仅派生自我方净室 GEMM 设计**；src/kernels/ 零触达 |
| `cublas163_internal.h` | 追加：`c163_gemm_batched` 声明 + 3 kernel 名 + grid.z 上限 | 纯追加，既有声明零改动 |
| `cublas163_core.c` | 追加：batched cubin extern/加载（非致命）+ `c163_gemm_batched`；`c163_launch` 加 gz 形参（既有 3 调用点传 1） | **`c163_gemm` 本体零改动**；launch 形参扩展行为兼容 |
| `cublas163_classic.c` | `gemm_batched_loop` 顶部加 batched 快路径 + 回退条件 + `OCRT_C163_BATCHED` 开关 | **循环路径原样保留**（回退 = SA-0163 行为） |
| `build_compat163_cublas.sh` | 编译/嵌入 batched cubin + 新 .cu 红线检查 | 构建脚本追加 |

**未动**：src/kernels/（继承只读，git status 实证）· CMakeLists · carriers ·
src/forward/（零触达）· SA-0154~0166 其他逻辑 · Lt batch 循环（OQ-57 记录）。
**全链验证**：SA-0163 33/33 + SA-0166 五路 + SA-0165 三方 + SA-0167 电池（§3 表）。
**nvcc 内置头说明**：新 .cu 用 `cuda_fp16.h`/`cuda_bf16.h`/`mma.h` = 工具链语言头
（继承 gemm_half_kernel.cu 同类，SA-0094/0163 先例）；官方 cublas/cudart/driver
头零包含（构建红线检查专设模式覆盖）。

---

## 4. 开放问题

- **OQ-39 处置（部分关闭）**：host 25× → **0.83×（已关，§2.2）**；device 端 bmm
  效率（batched 6724.8 vs 官方 1789.2µs）= kernel 效率问题 → **并入 OQ-56 /
  SA-0168**（与 prefill GEMM 同一 kernel 工程：RC-1/2/3/6）。
- **OQ-54 关闭**：batched strided kernel 设计（SA-0166 候选）= 本单已落地
  （§2.1）；剩余 = device 效率（OQ-56）。
- **OQ-56（新，SA-0168 核心）**：prefill GEMM device 效率（3.46× wall / 4.5-13×
  单 GEMM）——根因 RC-1~RC-6（§2.3）+ 优化计划（附录 A.2）。NVIDIA ampere kernel
  调优壁垒如实记录：关差距 = 深度 kernel 工程（cp.async 流水线 / 大 tile / split-K /
  形状 dispatch），非本单 bounded 范围。
- **OQ-57（新）**：Lt batch>1 单次 launch（现状循环；torch Lt = batch 1 非热路径；
  与 classic batched 同构可复用 `c163_gemm_batched`——bias batch stride 边界仍在）。
- **OQ-58（新，PM/用户决策）**：fp32 Kahan vs 官方数值取舍（SA-0164 OQ-41 家族）：
  Kahan = 精度特性（更精确，SA-0163 OQ-38）但 fp32 面 ~3× 代价（RC-4）；
  「跟随官方数值（朴素累加 + 分层归约）」= 性能取向、需 PM/用户拍板精度语义。
  **本单不动**（模型路径 bf16 不受影响）。
- **OQ-51/52/53/55（沿 SA-0166，不变）**：cusolver 共存面 / recurrent 产品化 /
  WSL 显存记账 / 视觉路径。
- **OQ-38/40-46（沿前单，不变）**。

---

## 5. 坑（最贵的知识）

1. **ctypes 调公开 API = 签名逐字转录纪律（v1 全灭的根因）**：公开签名
   `cublasGemmStridedBatchedEx` 的 `strideA` 槽在 lda 之后（cublas_api.h:4926）——
   漏一个槽 → 23 参数错位 1 格 → **官方 rc=15（验证拒绝）/ compat 段错误（越界
   写）**。两个对照栈以不同方式暴露同一探针 bug（官方验证面宽 = 早拒；我方最小
   诚实检查 + 指针值当 int 的巨大正数「看似合法」→ 范围检查拦不住错位 → 越界）。
   修法 = 读公开头（只读）逐参数转录 + 行号注源。**教训：探针调公开 API 前，
   签名以公开头为准逐字核对参数个数；官方对照是探针 bug 的最快暴露器。**
2. **计时闭包不得包含辅助计算**：attn v1 把 softmax+randn 放进被计时 lambda →
   测的是 softmax。修：辅助计算移出计时区。**教训 = SA-0163 坑 7 家族（探针的
   数据通路/计量范围要先自证——「探针跑过」≠「探针测到了目标」）。**
3. **grep 锚定要唯一到行**：`^BMM bmm64-512 ` 命中 fp32+bf16 两行 → 门变量多行
   → 输出乱码（判据碰巧仍对）。修：锚定含 dtype 的完整前缀。**教训：解析型
   判据的匹配模式本身是被测物（SA-0162 坑 8 / SA-0166 坑 5 家族）。**
4. **PowerShell 吃 `$`/引号（坑④家族 ×2 复发）**：nvidia-smi 查询与 grep 模式
   内联即碎。修法不变：一律脚本文件化。
5. **nvidia-smi ≠ 分配器视角（SA-0166 坑 3 复证）**：device_free 3920MiB（分配器）
   vs nvidia-smi free ~5186MiB——容量口径以分配器为准（记录为环境事实，不变）。

---

## 6. 来源

| 结论 | 来源 |
|------|------|
| Stage 1 设计 + 位一致论证 | cublas163_batched_kernel.cu（本单新文件，头注释）+ digest A/B 电池 14/14（`sa0167-work/batched/20261218-211540/`） |
| OQ-39 host 25.5×→0.83× + kernel 审计 | `sa0167_run_batched.sh` bmm 时序段（SA-0166 探针同口径）+ profiler kernel 名 |
| ctypes 公开签名（strideA 槽） | cublas_api.h:4916-4938（只读，行号注源；`sa0167_read_public_sig.sh` 取证后清理） |
| Stage 2 根因 RC-1~RC-6 | `sa0167_run_prefill.sh` → `sa0167-work/prefill/20261218-211923/`（34 形状双栈 + kernel 名 + TFLOPS）+ 继承 kernel 文档记录（Kahan ~3×，gemm_kernel.cu 头注释）+ SA-0019 官方分层归约观察 |
| 官方 kernel 识别（256x128 stages_3 / 32x32 align1 / ampere_sgemm_128x128） | profiler 公开 kernel 名（黑盒观测；SA-0166 同法） |
| Qwen2.5-1.5B 几何 | config.json 只读（hidden 1536 / inter 8960 / heads 12 / kv 2 / vocab 151936 tied / bf16） |
| bmm 非模型热路径（flash SDPA） | SA-0166 r10 kernel 审计（large-model-scaleup.md §2.1/§3）+ 本单 scaleup 复跑 r10 同结果 |
| Stage 3 吞吐持平 | `sa0166_run_perf.sh` → `sa0166-work/perf/20261218-212009/`（vs SA-0166 基线 large-model-scaleup.md §2.4.3） |
| 回归全绿 | SA-0163 `logs/20261218-211614/` + SA-0166 `scaleup/20261218-212141/` + SA-0165 `real/20261218-212321/`（记录恒三组） |
| 灰区清单 | git status/diff（本会话实证）+ 任务书 red-line 5 |

> 净室声明：以上全部来自**黑盒实测**（跑 torch/transformers 看数据/计时/kernel 名 +
> ctypes 公开 API 对照 + profiler 公开 kernel 名）、**公开头只读转录**
> （cublas_api.h 签名 + 行号注源；枚举值沿 SA-0163 转录）、**继承自研净室资产**
> （src/kernels/ 只读——batched kernel 仅派生自我方 GEMM 设计，零 NVIDIA 实现派生）、
> **已安装开源框架源码只读**（transformers 5.27）。未反编译、未提取官方二进制、
> 未读官方实现、未读转发层代码（src/forward/ 零触达，grep 自检）。compat 构建
> 不给 CUDA include 路径（结构排除官方头依赖）；PyTorch venv + 模型目录仅只读；
> 系统官方库目录未触碰（仅公开头 + nvcc 工具链只读）；LD_PRELOAD 零 venv 替换；
> HF_HUB_OFFLINE=1 零下载；ocrt 零改动。

---

## 附录：SA-0168 建议

### A.1 本单已备（SA-0168 的起点）

1. **OQ-39 host 已关**（25.5×→0.83×，快于官方）+ batched kernel 资产落地
   （工作树，待 PM 落盘决策）——bmm API 面生产可用。
2. **prefill 根因证据链**（RC-1~RC-6，§2.3）：34 形状双栈数据 + 官方 kernel
   识别 + TFLOPS 表 + 规模序列归因——优化靶定量明确。
3. **回归基线**：SA-0163/0165/0166 三组记录恒复跑过（新 cublas 构建下）——
   SA-0168 的 kernel 工程有全链回归护栏。
4. **attn bmm 1.22× 正面数据**：batched 面 decode-adjacent 形状已具竞争力。

### A.2 SA-0168 候选序（按预期收益排，全部 = 我方独立 kernel 工程）

1. **cp.async 多级流水线**（RC-2，计算 bound 形状最大杠杆）：sm_80+ cp.async
   预取下一 K-tile（官方 stages_3 同类思想，我方独立实现）——预期 gate_up/
   lm_head/sq* 类 2-4× 改善空间（数据：官方 25-38 TFLOPS vs 我方 4.4-5.8）。
2. **bf16 大 tile + warp 级 tiling**（RC-1）：64×64 → 128×128/256×128（更多
   fragment/warp + 数据复用）——与 (1) 协同；小 n 形状配 (4)。
3. **split-K（小 m / 大 k 形状）**（RC-3）：down/k_proj 类——**数值注意**：
   split-K 改变累加序 → 与逐项循环的位一致失去（batched 位一致论证失效）→
   **PM 决策**：位一致 vs 性能（SA-0163 坑 9 容差档先例：判据用容差档）。
4. **形状专用 dispatch**（RC-6）：小 n → 小 tile 变体或 split-K 路由（官方
   256x128 ↔ 32x32_align1 切换的同构思想，我方独立 dispatch 表）。
5. **batched device 效率**（OQ-39 剩余）：bmm 32×1536 device 77.5ms（GPU 吞吐
   bound）= (1)-(3) 同一 kernel 工程自动受益（batched kernel 与单 GEMM 同体）。
6. **fp32 快速路径取舍**（RC-4/OQ-58）：Kahan → 朴素 + 分层归约 = 官方数值
   语义（~3× fp32 面收益）——**PM/用户决策精度语义**，非 SA 可单方定。

### A.3 风险排序

① SA-0168 kernel 工程的数值语义决策（split-K 位一致 / Kahan 取舍 = PM/用户）>
② cp.async 流水线工程量（sm_89 适配 + 多级缓冲正确性）> ③ 灰区落盘（本单
compat cublas 变更待 PM 决策，§3.5）> ④ 其余已实核面无已知缺口。
