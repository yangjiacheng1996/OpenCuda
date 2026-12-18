# docs/understanding/compat/real-model-scaleup.md

> **族**：独立基座兼容层（compat）· 真实模型架构 scale-up on 我方全栈。**状态**：SA-0165 首稿（2026-12-18）。
> 前置 = `llm-e2e-ownstack.md`（SA-0164：LLM 路径 E2E + §2.5 判据分层）+ `cublas-gemm.md`（SA-0163：GEMM 独立性）+
> `llm-feasibility-probe.md`（SA-0161）+ `func-attr-promote.md`（SA-0162）+ `compat-launch.md`（SA-0160）。
> 六段式（目标边界 / 黑盒模型 / 差分验证记录 / 开放问题 / 坑 / 来源），每条结论标来源。
> PM 策展；SA 经 PM 提交发现。**附录 = SA-0166 建议**。

---

## 1. 目标边界

**本单（SA-0165 / T-foundation-real-model-scaleup）= 独立基座第十二单 · scale-up**：
把 SA-0164 的「手工 transformer 机制实证」推向「**真实框架模型架构 + 生成链 + 真实权重**」——
为「真实大模型独立运行」铺路。分阶段去风险：

- **Stage 1（核心）**：transformers 5.27 `GPT2LMHeadModel` **random-weights**（config-only 初始化 =
  无需下载；真实 GPT-2 词表 50257 + 小深度/宽度 4 层 ×256 = 16.06M 参数）经我方全栈
  （双 compat preload + SDPA 路由 torch kernel，cudnn 禁用）：forward + shape + A1 双口径 +
  kernel 审计 + gate trace + SDPA 路由 + **random-weights 诚实标注**（输出垃圾 = 预期——
  本单验证架构 + 计算路径，非推理质量）。
- **Stage 2**：KV-cache 增量解码（`DynamicCache`，5.27 API）== 全量重算 == CPU（精确 token）。
- **Stage 3**：采样——greedy（argmax 无 RNG，核心必跑通）+ Philox（torch.rand/multinomial/
  generate-sampling；OQ-32 门候选触达点——探针确认）。
- **Stage 4（stretch）**：真实权重——**扫盘发现磁盘已有真实权重**（Qwen2.5-1.5B-Instruct 3.1GB +
  完整 HF 布局；另有 Qwen3.5-2B 4.55GB / MinerU2.5-Pro-1.2B——记录）→ **真实推理**：
  真实 prompt → 真实文本生成，== CPU/官方参考（token 级三方一致）。**不下载**（无需）。

**不做**（bounded）：cudnn 实现（SDPA 路由 torch kernel 绕开，沿 SA-0164）；下载权重（无网络授权；
盘上已有）；Qwen3.5-2B 加载（4.55GB bf16 > 8GB 卡扣桌面常驻 ~3.2GB 的可用 ~4.85GB——记录为资产，
更大卡/offload = SA-0166/用户）；性能优化（信息轴）；全 cublas surface；视觉模型（MinerU = conv
需 cudnn phase）。

**红线遵守**（任务书 §二）：净室 §2（官方符号名/签名 = 公开头 + 黑盒对照；继承自研 kernel = 净室
资产；❌ 反编译/提取官方二进制/SASS 逆向）；决策 3 绿地（零 forward/OPENCUDA_FORWARD/转发体 host/
官方句柄耦合；对照官方 = TEST-ONLY）；不碰系统官方库；不做 venv 文件级替换（LD_PRELOAD 零 venv
改动，venv + 模型目录均只读）；不实现 cudnn；不下载权重；**SA-0163 lt_admit bug 修复 = 红线灰区
判断（一处表达式修复，非纯追加）——已实证验证 + 显式上报 PM 决策（OQ-47）**；GPU 跑前 nvidia-smi
（串行）；不自行 commit/push。

---

## 2. 黑盒模型

### 2.1 transformers 5.27 分发模型 on 我方全栈（本单实证）

SA-0164 §2.1 分发模型的真实框架级更新（全部实测，非猜测）：

```
torch/transformers 路径                  → 库/路径                        → 本单实证状态
─────────────────────────────────────────────────────────────────────────────────────────
GPT2LMHeadModel(config) random-weights   → CPU 构造 + 种子确定（_init_    → ✅ 16.06M 参数，
  （config-only，无下载）                   weights 走全局 torch RNG）       跨副本/跨栈权重恒
Conv1D = torch.addmm(bias, x, W)         → cublasLt BIAS epilogue          → ✅ 真跑（修复后
  （GPT-2 全部线性层；非方形！）              （经典 GEMM + bias kernel；      融合路径零恢复告警）
attention matmul / embedding / LN /      → torch 原生 kernel → SA-0160      → ✅ 真跑（E1-E7 数据
  gelu / argmax / cat / index                stub 链 → O(1) 哈希 → ocrt      验证 + kernel 审计）
SDPA fp32（transformers 不 pin 后端 →    → torch 默认 dispatch =           → ✅ 真跑（kernel 审计
  torch 自选）                               mem_efficient（cutlass fp32      fmha_cutlassF_f32 在列）
                                             sm80 kernel）→ stub 链
SDPA fp16/bf16                           → torch 默认 dispatch = flash      → ✅ 真跑（flash_fwd_
                                             （pytorch_flash kernel）          kernel 在列）
SDPA cudnn                               → 禁用（PM 铁律）                  → ❌ 不路由（flag off +
                                                                                 审计零 cudnn kernel）
KV-cache（DynamicCache，5.27 forward(    → cache.update = torch.cat +       → ✅ 真跑（E3 增量 ==
  cache=...)，in-place update）             index_select 原生链                重算 == CPU 精确）
Philox RNG（torch.rand/multinomial/      → torch 原生 kernel → stub 链      → ✅ 真跑 + 零 gate
  generate-sampling）                                                （OQ-32 未触——§2.4）
generate()（5.27：采样参数走 **kwargs；   → 框架逻辑（CPU）+ 上述 GPU 链     → ✅ greedy/sampling
  past_key_values 弃用 → cache）                                           双跑通
```

**关键路由事实（kernel 审计实测）**：transformers **不 pin SDPA 后端**——GPT-2 直接调
`F.scaled_dot_product_attention`（无 `sdpa_kernel` 上下文）→ torch 默认 dispatch：
**fp32 → mem_efficient（cutlass fmha_cutlassF_f32_aligned sm80）；fp16/bf16 → flash
（pytorch_flash::flash_fwd_kernel）**。与 SA-0164 手工 transformer（显式 `[FLASH, MATH]` →
fp32 走 math）不同——**三种后端均在我方栈数据验证过**（SA-0164 矩阵 + 本单 E1/E2 + 审计），
cudnn 始终禁用。

### 2.2 SA-0163 lt_admit 维度检查 bug（本单核心发现，OQ-47）

**现象**：SA-0165 GPT-2 经 FULL compat 跑时，torch 发出恢复告警——
`gemm_and_bias error: CUBLAS_STATUS_INVALID_VALUE when calling cublasLtMatmul ...
m 768 n 17 k 256 ... abType 14`（= 我方 Lt 拒绝合法非方形 BIAS-epilogue 调用 →
torch 优雅恢复 unfused 路径（GemmEx + 独立 bias add——**仍全在我方栈**，数据仍正确）。
官方侧无告警（官方 Lt 接受）。

**根因（代码实核 + 黑盒实证）**：`cublas163_lt.c` `lt_admit` 的 k 一致性检查写成
`if (m_a != k_b)`（A 的 m 维 vs B 的 k 维；注释 `/* k mismatch */` 表明意图是 k 检查）。
正确契约 = `k_a == k_b`（op(A) m×k，op(B) k×n）。后果双向：
- **假拒绝**：所有合法非方形调用（m≠k）→ INVALID_VALUE。SA-0163 的 Lt 测试全为方形
  （m==k 巧合通过）或走 classic 路径 → bug 潜伏；SA-0163 `op_linear_prefill`
  （512×1024→4096 非方形）实际经 torch 恢复路径通过（数据对，但融合路径未验证）。
- **假接受**（理论上）：m==k 但 k_a≠k_b 的非法调用会被旧检查放过（torch 不会发，未实测）。

**黑盒探针（sa0165_probe_lt_dims.py，ctypes 直接重放 torch Lt 调用序列，无 torch 在环）**：

| case |  ours（修复前） | 官方（TEST-ONLY） | ours（修复后） |
|------|----------------|-------------------|----------------|
| NS 768×17×256 N/N bf16 BIAS（GPT-2 c_attn 模式） | **rc=7 拒绝** | **rc=0 接受** | **rc=0 接受** ✓ |
| SQ 256×17×256 N/N bf16 BIAS（方形对照） | rc=0（巧合） | rc=0 | rc=0 ✓ |
| TNS 4096×512×1024 T/N fp16 BIAS（我的 linear-prefill 重构） | rc=7 | **rc=7（官方也拒！）** | rc=0（见 OQ-48） |

TNS 行诚实记录：**官方也拒绝我的 TNS 重构** → 重构 ≠ torch 实际 transa=T 调用的 layout
约定（torch 实际 linear-prefill 调用在官方侧被接受 = 无告警）→ transa=T + BIAS epilogue 的
精确 layout 约定未映射（OQ-48）；修复后我方接受该重构（数学上合法：k 一致）——接受面在此
重构上宽于官方，非正确性问题（torch 不发此调用；计算合法）。

**修复**（一处表达式，`cublas163_lt.c` lt_admit）：`m_a != k_b` → `k_a != k_b`。
**严格展宽合法调用的接受面**（方形旧过新过；非方形合法旧拒新收）→ 无 SA-0163 回归可能
（实证：电池 33/33 恒绿）。**红线注记**：触碰 SA-0163 既有文件 = 红线 5 灰区
（「不动 SA-0154~0164 既有逻辑」 vs 「扩 compat 仅按需（gap 晋升）」）——本单判断 = 真 bug
修复属「gap 晋升」精神，已实证 + 显式上报 PM 决策（OQ-47：落盘 or 回退记边界）。

**修复后验证链**：探针 NS/SQ rc=0（NS == 官方）；SA-0163 电池 A=B=C **33/33 恒** + 逐位子集
15/33 恒 + A1 双口径 + SA-0161 stage1/1b IDENTICAL（`logs/20261218-195251`）；GPT-2 E2E
**零恢复告警**（融合路径承载全部 Conv1D addmm）；E6B（bf16）digest 修复前后**逐位恒**
（恢复路径 ≡ 融合路径在该负载逐位——双舍入 vs 单舍入在 random-weight 形状上一致，OQ-49
记录）；E1（fp32）digest 跨栈差 = 预期（官方 Lt vs 我方 kernel 累加序）。

**新 md5**：`libcublasLt.so.13 = 7093443702a326735088c950c6bfd56c`（修复前记录恒
`3d10b398…`；`libcublas.so.13 = 04338379…` 不变——修复在 Lt 面；cubin 三件不变）。
重建确定性恒（--run 重建 md5 同）。

### 2.3 真实权重供给状态（Stage 4 发现）

**扫盘（只读、bounded，sa0165_weight_scan.sh）**：

| 资产 | 路径 | 状态 |
|------|------|------|
| **Qwen2.5-1.5B-Instruct** | `/home/lucy/sa0093/models/Qwen2.5-1.5B-Instruct/` | **3.1GB bf16 safetensors + 完整 HF 布局（config/tokenizer.json/vocab/merges/generation_config）——本单实推理选用**（GPU 工作集 ~3.6GB < 可用 ~4.85GB） |
| Qwen3.5-2B（climb 时代，任务书提及） | `/home/lucy/phase23/models/Qwen3.5-2B/` | 4.55GB bf16 + 完整布局（含 chat_template）——**记录为资产**；8GB 卡扣桌面常驻太紧（4.55 + context + 激活 > 可用），未加载 |
| MinerU2.5-Pro-2605-1.2B | `/home/lucy/phase23/models/MinerU2.5-Pro-2605-1.2B/` | 记录（视觉 = conv 需 cudnn phase） |
| torchvision checkpoints | `~/.cache/torch/hub/checkpoints/`（resnet50/vit_b_16） | 记录（非 LLM 范围） |
| climb 时代脚本 | 仓库 `tests/integration/llm/{run,qwen35_smoke,compare_qwen35}.py` | 记录 |
| HF 缓存 | `~/.cache/huggingface/`（无 hub 模型）；venv 内无模型文件 | 无 |

**真实推理 on 我方全栈（Qwen2.5-1.5B-Instruct，bf16，local_files_only，零下载）**：
- prompt "The capital of France is" → greedy 6-token → **" Paris. The capital of Italy"**（真实文本）；
- prompt "1 + 1 =" → **" 2\n\\]\n\nSo"**（首 token " 2" = 真实正确答案；无 chat template 的
  base 式续写——诚实记录）；
- **三方 token 一致**：官方 GPU bf16 == FULL-compat GPU bf16 == CPU fp32 oracle（真实模型的
  高置信预测跨 dtype/栈不翻）；
- **R1 prefill digest 官方 == compat 逐位同**（bf16 宽舍入边界吸收 fp32 累加序噪声 ~1e-7 相对
  ——SA-0163 15/33 half 逐位子集现象在真实模型尺度复现）；
- R3 手动全量重算 greedy == generate（KV-cache）token（真实模型 cache 一致性）；
- **A1**：FULL compat 官方 cublas 族 + cudart 零加载（maps）；我方栈 + 驱动在列；
- **gate trace 零命中**（Qwen2 路径 = GPT-2 之外的新算子族：RoPE/RMSNorm/SiLU/GQA
  （12 头/2 kv 头）/SDPA——全在 compat 面内）。

### 2.4 OQ-32（Philox 门）判定：未触

SA-0161 预测「torch.rand Philox 按参数传递未触门」在**真实采样路径**（generate do_sample/
top-k/top-p + multinomial）复证：gate trace 零 GATE 命中（GPT-2 E5 + Qwen2 全路径）。
Philox = torch 原生 kernel → SA-0160 stub 链 → O(1) 哈希 → ocrt LaunchKernel——无 symbol/global
门触达。**OQ-32 无需晋升**（该门族对本负载不可达）。RNG 确定性：同种子 → 同流（rand/multinomial/
sampled-generate 三重）；**采样 token 跨栈逐位同**（A==B==C==D——RNG 流栈无关，bonus）。

### 2.5 判据分层（沿 SA-0164 §2.5，本单复证）

| 层 | 判据 | 本单结果 |
|----|------|----------|
| L1 计算路径 | GPT-2 + Qwen2 全经我方栈 | ✅ 数据验证（fp32 vs CPU ~1e-6；token 精确；真实模型三方一致；真实文本生成） |
| L2 可去重库驻留 | 官方 cublas 族 + cudart 零映射 | ✅ 零加载（maps + LD_DEBUG，四配置） |
| L3 不可去重库驻留 | cudnn | ⚠ mapped（DT_NEEDED 结构，官方对照同）but never executor（flag off + 审计零 cudnn kernel + 数据验证） |

---

## 3. 差分验证记录

**环境**（2026-12-18，与前十一单同机）：WSL2 Ubuntu-24.04.5 · RTX 4070 Laptop（sm_89，
8188 MiB，跑前 ~3200 MiB 桌面常驻/无计算任务）· 驱动 617.14 · gcc 13.3.0 · nvcc 13.0.88 ·
PyTorch 2.14.1+cu130 · **transformers 5.27.0**（venv 只读）。compat libcudart =
`$HOME/ocrt-compat-build/libocrt_compat.so`（`01d2ccba…` = 记录恒）；compat cublas 对 =
`$HOME/ocrt-cublas163-build/`（`libcublas.so.13 = 04338379…` 恒；**`libcublasLt.so.13 =
7093443702…` = 本单修复后新值**，§2.2）。
**复跑**：`bash src/foundation/tests/sa0165_run_scaleup.sh`（Stage 1-3 电池）+
`bash src/foundation/tests/sa0165_run_real.sh`（Stage 4 真实权重电池）+
`bash src/foundation/compat/cublas/build_compat163_cublas.sh --run`（SA-0163 回归）+
`bash src/foundation/tests/sa0164_run_e2e.sh`（SA-0164 回归）。
**日志**：`$HOME/sa0165-work/runs/<ts>/` + `$HOME/sa0165-work/real/<ts>/`（仓库外）。

**Stage 1-3 电池（终态，`runs/20261218-195501/`，VERDICT: SA0165-SCALEUP BATTERY PASS）**：

| 套件 | 结果 | 覆盖 |
|------|------|------|
| 双 compat 重建 | cudart md5 恒 + cublas md5 恒 + **Lt md5 新值（修复）** | 红线自检全 PASS（106 / 58+21 导出面） |
| **E2E × 四配置** | **A/B/C/D 全 9/9 PASS，rc=0** | E0 config（含 honesty banner）/ E1 fp32 prefill / E2 sdpa-vs-eager / E3 KV-cache / E4 greedy generate / E5 Philox / E6 fp16 / E6B bf16 / E7 溯源 |
| **E1 fp32 prefill** | shape (1,16,50257) + max_err=**9.39e-07** vs CPU | 真实框架 forward 数据验证 |
| **E2 路由独立** | sdpa-vs-eager max_err=**3.58e-07**（digest 异 = 累加序） | 同一模型两 attention 实现一致 |
| **E3 KV-cache（Stage 2）** | 增量 == 重算 == CPU（8-token 精确）；logit max_err=**0.00e+00**（Kahan fp32 小 k 近精确）；generate==手动；cache_seq=23 | OQ-C 关闭 |
| **E4 greedy（Stage 3 核心）** | generate == 手动 == CPU（8-token 精确） | 无 RNG 生成链 |
| **E5 Philox（Stage 3）** | rand/multinomial/sampled-generate 种子确定性；采样 token 跨栈逐位同（A==B==C==D） | OQ-32 未触（gate 零命中） |
| **E6/E6B half** | fp16 rel=**1.21e-03** / bf16 rel=**9.19e-03**（官方 1.09e-03/9.54e-03——同类）；token DATA 四配置同 | FLASH 路由（审计） |
| **A1 双口径（C = 目标）** | **官方 cublas 族 + cudart 全零** | maps（E7）+ LD_DEBUG（Part 2：零官方路径 + 我方三库 init 阳性 + cudnn 结构驻留报告制） |
| **kernel 审计（C 侧）** | `gemm_sgemm_fp32`（fp32 段）+ `gemm_f16_f32acc` + `pytorch_flash::flash_fwd_kernel`（fp16 段）+ `fmha_cutlassF_f32`（fp32 SDPA = mem_efficient！）+ KV-cache 链（`aten::cat`/`index_select`/`arange`）在列；**零 cudnn kernel 签名** | 谁计算了结果 = 我方栈正面目录 |
| **gate trace（C）** | **零 GATE 命中** | GPT-2 + KV-cache + 采样全路径 |
| SDPA 矩阵（FULL 侧，SA-0164 探针复用） | 8 格 OK + flash/fp32 UNAVAILABLE；**逐格 max_err 与 SA-0164 FULL 侧记录恒**（6.37e-04/4.69e-03/1.07e-06/5.66e-07/4.84e-04/3.89e-03） | torch dispatch 属性不变 |
| fp32 token 跨配置 | **IDENTICAL A/B/C/D** | E3/E4 |
| DIGEST 逐位子集 | A==C 0/5（跨栈累加序——bonus 指标，如实报告） | — |

**Stage 4 真实权重电池（`real/<ts>/`，VERDICT: SA0165-REAL-MODEL BATTERY PASS——数字见 §2.3；
官方/compat/CPU 三方 token 一致 + R1 digest 逐位同 + 零官方加载 + gate 零命中）**。

**回归**：

- **SA-0163 电池**（修复后，`build_compat163_cublas.sh --run` → `logs/20261218-195251/`）——
  **全绿**：红线 PASS；GEMM 差分 **A=B=C 33/33 PASS ×3**（= 记录恒）；逐位子集 **15/33 恒**；
  A1 `OFFICIAL-CUBLAS-LOADED: False` + LD_DEBUG 零命中；SA-0161 Stage 1/1b **IDENTICAL**。
- **SA-0164 电池**（`sa0164_run_e2e.sh`，修复后 Lt → `logs/20261218-200117/`）——**全绿**：
  VERDICT: SA0164-STAGE-A BATTERY PASS；E4/E5 token = 记录恒 [11,55,49,…]；E6/E7 四配置
  IDENTICAL；NEAR-TIE 0；DIGEST 子集 A==B 2/4 / A==C 2/4 = 记录恒；矩阵双侧逐格 = 记录恒。

**迭代史**（爱迪生记录，失败也是数据）：
- **E2E 探针 v1**（官方侧冒烟即捕获，SA-0161 坑 4 纪律）：E1/E2 ids 未 `.cuda()`（device mismatch）；
  E3 `model.new_tensor`（tensor 方法误用于 Module）；E5 multinomial 2D 输出未 flatten——三修后
  官方侧 9/9。**探针 bug 零污染基座信号**。
- **lt_admit bug 发现路径**：非断言失败（数据经恢复路径仍全对）——**恢复告警 = 信号**；
  SA-0163 电池 33/33 从未红过（bug 潜伏机制 = 方形测试形状 + torch 优雅恢复，§5 坑 1/2）。
- **ctypes 探针 TNS case**：官方也拒我的重构 → 探针自证不瞎（能看见参照行为），同时暴露
  OQ-48（transa=T layout 约定未映射）。
- **电池审计 grep 模式 v1**：`_scaled_dot_product_attention` 漏配 `_efficient_`/`_flash_` 变体
  → 误报 "marker not found"；修模式（`_scaled_dot_product` + 后端分列）→ 真实路由（mem_efficient
  fp32 / flash half）显影。

---

## 4. 开放问题

- **OQ-47（新，PM 决策）**：SA-0163 `lt_admit` bug 修复（§2.2）——工作树已修 + 全链验证
  （探针 + SA-0163 33/33 + GPT-2 零告警 + 确定性重建）。红线 5 灰区（bug 修复 vs 「不动
  SA-0163 既有逻辑」/「纯追加」）。**SA 建议 = 落盘**（一处表达式、严格展宽合法接受面、
  实证无回归）；回退 = 记边界（恢复路径仍全在我方栈，数据正确，但融合 epilogue 面在真实
  模型负载上持续未验证 + 每 addmm 付一次失败 Lt 调用）。
- **OQ-48（新）**：torch 实际 transa=T + BIAS epilogue 的 Lt layout 约定未映射（我的 TNS
  重构官方也拒 → 重构 ≠ torch 实际调用）。SA-0166 候选：SA-0163 trace shim 模式抓 torch
  实际 linear-prefill Lt 调用序列（公开行为观测，净室合规）。
- **OQ-49（新）**：恢复路径 ≡ 融合路径逐位（E6B bf16 负载）——双舍入 vs 单舍入在
  random-weight 形状上一致的观测记录；恢复路径是否会在某些形状被静默偏好（性能轴非正确性
  轴）= 信息记录。
- **OQ-50（新）**：transformers 不 pin SDPA 后端 → torch 默认 dispatch（fp32 → mem_efficient，
  half → flash；§2.1）。两者均我方栈数据验证。产品栈是否 pin 后端 = PM 决策（无需行动——
  现状已验证）。
- **OQ-C 关闭**（SA-0161/0164 遗留）：KV-cache 增量 / 采样 / 真实模型权重——**全部本单实证**
  （§2.1-2.3）。
- **OQ-32 关闭候选**：Philox 门对本负载不可达（零 gate 命中，§2.4）——无需晋升。
- **OQ-43（沿 SA-0163，不变）**：RELU/GELU epilogue 族仍未验证（GPT-2/Qwen2 用独立 gelu/
  silu kernel，不触融合 epilogue）——SA-0166 候选。
- **OQ-44/45/46（沿 SA-0164，不变）**：cudnn L3 判据 / 配置 B 拦截语义 / CUPTI 官方侧空捕获。
- **OQ-38/39/40/41/42（沿 SA-0163，不变）**：fp32 逐位形状限定 / batched 循环 launch / Lt
  heuristic / TF32 / stub 族按需晋升。
- **更大模型**：Qwen3.5-2B 权重在盘（§2.3）但 8GB 卡太紧——更大卡 / CPU-offload / 分片 =
  SA-0166/用户决策。

---

## 5. 坑（最贵的知识）

1. **恢复告警是信号，不是噪音**：torch 优雅恢复（gemm_and_bias → unfused）让数据始终正确——
   SA-0163 33/33 从未红过；只有告警（+ 本单 scale-up 到非方形真实负载）暴露了 lt_admit bug。
   教训：**「测试过」≠「目标路径被走到」**——恢复/fallback 路径会静默降级覆盖率。读告警；
   kernel 审计确认「谁计算了结果」。
2. **方形测试形状掩盖维度 bug**：SA-0163 Lt 测试全方形（m==k 巧合通过错误 k 检查）或走
   classic 路径。LLM 几何几乎全非方形。教训：差分形状必含非方形（m≠k）——本单 GPT-2
   （c_attn 768×256 等）一发即中。
3. **transformers 不 pin SDPA 后端**：真实框架靠 torch 默认 dispatch（fp32 → mem_efficient /
   half → flash），与手工显式上下文（SA-0164 `[FLASH, MATH]` → math）不同。审计显影真实
   路由；别假设 math。
4. **PowerShell 吃 `$`/多行/引号（坑④家族 ×2 复发）**：多行内联 `python -c` 直接 ParserError；
   一律脚本文件化。
5. **ctypes 探针的忠实性自检**：我的 TNS 重构被官方也拒 → 探针能看见参照行为（不瞎），同时
   暴露重构 ≠ torch 实际调用。教训：探针要先对「已知阳性/阴性」样本校准（SA-0164 坑 2 家族）。
6. **bf16 跨栈逐位同是预期不是可疑**：bf16 宽舍入边界（8 位尾数）吸收 fp32 累加序噪声
   （~1e-7 相对）——真实模型 R1 digest 官方 == compat 逐位同；SA-0163 15/33 half 子集现象
   在真实模型尺度复现。别「修」它；如实报告为 bonus。
7. **transformers 5.x API 漂移**（探针先行的价值）：`resid_p`/`attn_pdrop` 等 config 属性移除；
   `past_key_values` 弃用 → `cache`；generate 采样参数走 `**kwargs`（不在签名里）；
   `Cache.is_initialized` 是 property 非 method；`attn_implementation` 走 config kwarg 非
   构造参数。**写 E2E 前先探已安装版本的 API 面**（sa0165_probe_transformers_api.py /
   sa0165_probe2_cache_api.py）。
8. **Module 没有 new_tensor**（tensor 才有）——探针 bug，官方冒烟捕获。

---

## 6. 来源

| 结论 | 来源 |
|------|------|
| GPT-2 真实框架 E2E 全过（四配置 9/9 + 数据验证） | `sa0165_gpt2_e2e.py` → 电池 `sa0165_run_scaleup.sh` → 日志 `$HOME/sa0165-work/runs/20261218-195501/` |
| KV-cache 增量 == 重算 == CPU + generate==手动 | E3 断言 + 电池 Part 6（token 跨配置 IDENTICAL） |
| Philox 零 gate + RNG 确定性 + 采样 token 跨栈同 | E5 + 电池 Part 4（gate trace 零命中）+ Part 6（DATA tokens A==B==C==D） |
| SDPA 真实路由（fp32 mem_efficient / half flash） | `sa0165_kernel_audit.py` → 电池 Part 3（`fmha_cutlassF_f32` + `flash_fwd_kernel` 在列） |
| lt_admit bug（现象/根因/修复/验证） | torch 恢复告警（GPT-2 compat run stderr）+ `sa0165_probe_lt_dims.py`（ours rc=7 vs 官方 rc=0，NS case）+ `cublas163_lt.c:484` 代码实核 + 修复后 SA-0163 电池 `logs/20261218-195251/`（33/33 恒）+ GPT-2 零告警复跑 |
| 真实权重供给（Qwen2.5-1.5B 等） | `sa0165_weight_scan.sh`（只读扫盘，§3 迭代段） |
| 真实推理 == CPU/官方（三方 token + digest + 真实文本） | `sa0165_real_model.py` → 电池 `sa0165_run_real.sh` → 日志 `$HOME/sa0165-work/real/<ts>/` |
| Qwen2 路径零 gate（RoPE/RMSNorm/SiLU/GQA/SDPA） | 电池 real_full_gatetrace.log（零 GATE 行） |
| A1 双口径（四配置 + 真实模型） | E7/R4 maps + 电池 Part 2 LD_DEBUG（零官方 cublas/cudart 路径） |
| transformers 5.27 API 面（sdpa 默认/cache kwargs/generate） | `sa0165_probe_transformers_api.py` + `sa0165_probe2_cache_api.py`（已安装版本实探） |
| SA-0163 回归全绿（修复后） | `build_compat163_cublas.sh --run` → `logs/20261218-195251/` |
| SA-0164 回归（修复后） | `sa0164_run_e2e.sh` → `logs/20261218-200117/`（BATTERY PASS，记录恒） |

> 净室声明：以上全部来自**黑盒实测**（跑 torch/transformers 看报错/数据/文本 + maps/LD_DEBUG
> 溯源 + kernel 审计 + gate trace + ctypes 直接库边界对照）、**公开结构观测**（readelf DT_NEEDED /
> nm 只读）、**已安装开源框架源码只读**（transformers 5.27 = 开源框架公开代码，非 NVIDIA 专有
> 实现）、**继承自研净室资产**（src/kernels/ 只读重编）。未反编译、未提取官方二进制、未读官方
> NVIDIA 实现、未读转发层代码（src/forward/ 零触达）。compat 构建不给 CUDA include 路径；PyTorch
> venv + 模型目录仅只读；系统官方库目录未触碰；LD_PRELOAD 零 venv 替换；零产品代码改动
> （唯一源码改动 = SA-0163 lt_admit 一处 bug 修复，OQ-47 上报 PM）。

---

## 附录：SA-0166 建议（真实大模型续 / cudnn phase / 性能）

### A.1 本单已备（SA-0166 的起点）

1. **真实框架 + 真实权重 + 真实文本生成已通**：Qwen2.5-1.5B-Instruct 经我方全栈 == CPU/官方
   （三方 token 一致 + 真实文本 " Paris..."）——「真实大模型独立运行」的架构级 + 数据级证据链闭合。
2. **生成链全通**：KV-cache 增量（O(n²)→O(n)）+ greedy + Philox 采样（零 gate）。
3. **lt_admit bug 已修已验**（OQ-47 待 PM 落盘决策）——融合 epilogue 面在真实负载上验证。
4. **真实权重资产盘点在案**（Qwen3.5-2B / MinerU2.5-Pro-1.2B 在盘——供给不是瓶颈，GPU 容量是）。
5. **判据分层 + 探针先行 + 官方侧冒烟 + 恢复告警敏感**——方法论已固化（§5 坑 1/2/5/7）。

### A.2 SA-0166 候选序（按价值排）

1. **OQ-47 落盘决策**（PM，一行）：lt_admit 修复落盘 or 回退记边界。
2. **更大真实模型**：Qwen3.5-2B（权重在盘）——需更大 GPU 或 CPU-offload 或分片加载；
   MinerU2.5-Pro-1.2B（视觉）——需 conv 路径（cudnn phase 或 torch vision kernel 路由探测）。
3. **性能轴**（信息 → 优化）：batched 单次 launch（OQ-39——KV-cache decode 的 GEMV 已分流，
   prefill 仍循环）；GEMM host 开销计时；mem_efficient vs math 路由决策（OQ-50）。
4. **cudnn phase**（沿 SA-0164 A.2 不变）：生产栈性能平价 / conv / 字面 cudnn 零映射。
5. **epilogue 族**（OQ-43）+ **transa=T Lt 约定映射**（OQ-48——trace shim 抓 torch 实际调用）。
6. **采样扩展**：多 prompt / batch 生成 / chat template（Qwen3.5-2B 在盘有 chat_template.jinja）。

### A.3 风险排序

① OQ-47 PM 决策（一行，阻塞落盘整洁性）> ② 更大模型 GPU 容量（硬件约束，非基座缺口）>
③ 性能轴（正确性已闭合）> ④ cudnn phase（独立大单）> ⑤ 其余已实核面无已知缺口。
