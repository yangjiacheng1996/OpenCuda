# docs/understanding/compat/vision-perf.md

> **族**：独立基座兼容层（compat）· 视觉语言性能轴 + 生产可用。**状态**：SA-0169 首稿（2026-12-18）。
> 前置 = `vision-scaleup.md`（SA-0168：视觉正确性 + conv 执行体定位）
> + `perf-production.md`（SA-0167：性能轴方法论 batched/prefill 根因 RC-1~6）
> + `large-model-scaleup.md`（SA-0166：文本性能基线 + Qwen3.5 容量/ cusolver 边界）。
> 六段式（目标边界 / 黑盒模型 / 差分验证记录 / 开放问题 / 坑 / 来源），每条结论标来源。
> PM 策展；SA 经 PM 提交发现。**附录 = SA-0170 建议**。

---

## 1. 目标边界

**本单（SA-0169 / T-foundation-vision-perf）= 独立基座第十六单 · 视觉语言性能轴 + 生产可用**。
SA-0168 证视觉语言**正确性**（三探针跨栈 token 一致 + OCR 'HELLO'），但视觉**性能轴未计时**
（OQ-57）。本单三阶段：

- **Stage 1（测量核心）**：MinerU qwen2_vl 经我方全栈（LD_PRELOAD 双 compat）vs 官方 cudart
  的视觉性能第一手数据——① 视觉 prefill wall（image→vision tower→融合→首 token）
  ② conv 逐 patch GEMV host 成本（vol2col + gemv ×256）③ 多页吞吐（合成 4 页：
  单次多图调用 + 逐页顺序 = 文档 OCR 生产形态）④ decode 吞吐（text 塔）。
- **Stage 2（具体优化，bounded）**：测出瓶颈才优化——conv host batch 沿 SA-0167 先例
  评估可行性；device kernel 效率瓶颈记根因（RC 方法论，深优化 = SA-0170 输入）。
- **Stage 3（qwen3_5 视觉探索，OQ-55）**：探明 Qwen3.5-2B 是否有 vision tower 变体 →
  有则 SA-0168 探针模式复用验证（vision-tower-only，文本侧 cusolver 边界 = OQ-51 已知
  不重开）。

**不做**（bounded）：cudnn 实现（conv 走 aten 原生；cudnn-on 仅作对照数据）；视觉深 kernel
优化（= SA-0170，本单交根因 + 数据）；全 MinerU 应用 pipeline（OQ-56，PM/用户决策）；
qwen3_5 全多模态融合 on FULL compat（文本塔 chunked prefill = cusolver dlopen EXC，
SA-0166 OQ-51 已知边界——本单 vision-tower-only 隔离视觉面）。

**红线遵守**（任务书 §二）：净室 §2（全部黑盒实测 + 公开框架源码只读 + 继承自研 kernel
= profiler 捕获的设备符号名；❌ 反编译/提取官方二进制/SASS 逆向）；决策 3 绿地（零
forward/OPENCUDA_FORWARD/转发体 host/官方句柄耦合；对照官方 = TEST-ONLY；grep 自检在案）；
不碰系统官方库；不做 venv 替换（LD_PRELOAD 零 venv 改动，venv + 模型目录只读）；不下载
（HF_HUB_OFFLINE=1 + local_files_only + 测试图像/合成输入 PIL/torch 确定性生成）；不实现
cudnn；**零 compat/ocrt/src 源码改动**（本单纯测量 + 探针；双 compat 重建 md5 = 记录恒，
Stage 2 无源码改动触发——见 §2.4）；dlsym 纪律（零新 dlsym）；GPU 跑前 nvidia-smi
（全 runner 内建，串行）；不自行 commit/push。

---

## 2. 黑盒模型

### 2.1 视觉性能轴测量方法（沿 SA-0166/0167 模板 + 坑 2 计时闭包纪律）

- **计时口径**：wall = `perf_counter` + 前后 `torch.cuda.synchronize()`（SA-0166 P3 同口径）；
  device = cuda events；host enqueue = perf_counter 包调用（**sync 在闭包外**——SA-0167
  坑 2：计时闭包不得包含辅助计算/同步）；全部输入（pixel_values/ids/mm_token_type_ids）
  **预算在计时区外**；warmup 先行（JIT/caches/懒加载排除）；median-of-N（N=5 模型级 /
  N=20 conv 微 / N=3-5 generate）。
- **profiler census**：aten op-wrappers 目录 vs device-kernel 目录**分列**（SA-0168 审计
  模式；混合目录会藏执行体身份——本单 smoke 实证，§5 坑 2）。
- **栈对照**：official（TEST-ONLY，零 preload）vs FULL（LD_PRELOAD 双 compat）；
  cudnn 双栈均 **off**（zero-cudnn 目标配置，SA-0168 主口径）；SDPA cudnn off（PM 铁律）。
- **正确性锚**：OCR 'HELLO' token 跨栈一致（SA-0168 记录值对照）+ S5 手动 decode 环
  vs generate() 前缀一致校验 + qwen3_5 tower CPU fp32 oracle 相对误差。

### 2.2 conv3d 原生 fallback 的 bias 病态路径（本单头条发现，OQ-57 conv 轴）

**微基准**（`sa0169_probe_conv_micro.py`，official 栈，16 案例全表 = §3.1）：

| 配置类 | host enqueue | device | 判定 |
|--------|-------------|--------|------|
| bias=**0** + cudnn off | ~3.4-3.8ms | ~9-14ms | 正常（= 512 launches × ~7µs，与 SA-0167 GEMV host 口径互证） |
| bias=**1** + cudnn off | **1.8-2.3s** | **1.8-2.3s** | **torch 原生 fallback 病态**（host-bound；与几何/dtype 无关：q35-16 与 q2vl-14、bf16 与 fp32 全中） |
| 任意 + cudnn on | ~0.1ms | 0.2-1.2ms | 快（cudnn xmma executor；对照数据，非目标配置） |

- **指纹**：bias=1 时 host_med ≈ dev_med ≈ wall（GPU 时间轴被 host 慢速 dribble 拉长 =
  host-bound）；bias=0 时 host ~3.5ms（512 launch enqueue）+ dev ~9ms（vol2col + gemv
  设备侧）。
- **归属**：**torch 框架侧**（`aten::slow_conv_dilated3d` 的 bias 路径）——官方栈复现
  （零 preload；qwen3_5 tower wall official 1865.6ms vs FULL 2062.8ms =
  stack-independent）；核计数指纹正常（bias1 双栈 census 仍 vol2col×256 + gemv×256 =
  无额外设备 kernel → 慢在 **host 侧 C++ 逐 patch 病态工作**，GPU 时间轴被 dribble
  拉长）。**非我方 compat 面**（病态循环在 torch C++ 内）。
- **conv GEMV 执行体归属（本单双侧对照修正）**：conv fallback 的逐 patch GEMV
  **双栈都走 cublas 入口**（torch dispatch 编译期固定，LD_PRELOAD 不改 dispatch 只改
  executor）——official = 官方 cublas 内部 `internal::gemvx::kernel<__nv_bfloat16>`
  ×256；FULL = 我方 `gemv_col_bf16_f32acc` ×256（soname 拦截生效）。vol2col =
  torch 原生（双栈同）。SA-0168 只审计过 FULL 侧（gemv_col），本单补齐 official 侧
  （初判「torch 原生 gemvx」被双侧对照修正——**executor 随 cublas 而变**）。
- **对两模型的实际影响**（架构事实，源码只读核对）：
  - **MinerU qwen2_vl PatchEmbed = bias=False**（modeling_qwen2_vl.py:267
    `nn.Conv3d(..., bias=False)`）→ **不触发病态**（conv ≈ 9ms dev 级）；
  - **Qwen3.5-2B Qwen3_5VisionPatchEmbed = bias=True**（modeling_qwen3_5.py:1044
    `nn.Conv3d(..., bias=True)`）→ **命中**：qwen3_5 vision tower forward = 1.88s，
    其中 patch-embed = 1.85s = **98.7%**（相位计时 §3.2；24 blocks 仅 20.7ms）。
- **SA-0168 未计时的原因 hindsight**：SA-0168 只证正确性（generate 16 token 秒级完成
  无感）；本单计时才暴露。**失败是数据**：病态路径是 torch 的，不是基座的——但它决定
  「视觉 prefill wall 里 conv 占多少」的答案因模型而异（qwen2_vl = 小头；qwen3_5 = 几乎全部）。

### 2.3 MinerU qwen2_vl 视觉性能轴（OQ-57 主数据）

**数据表 = §3.3（A1 official vs A2 FULL 全轴 + 比值）**。结论速览：conv 非瓶颈
（我方 host 0.80× / dev 0.93× 偏优）；唯一 gap 轴 = device GEMM 效率（blocks+merger
2.84× / prefill 1.99×）；decode 平价偏优（1.14×）；多页生产吞吐 3.64 pages/s。

测量面（`sa0169_vision_perf.py`，official vs FULL 双栈）：
- S1 conv 微（模型真实权重 + 真实 pixel_values，host/device/wall + census）；
- S2 vision tower（`model.visual(pv, grid_thw)` = conv + 32 blocks + merger）；
- S3 全 prefill wall（= 首 token 延迟，GPU-resident 输入；S3b CPU 预处理单列）；
- S4 generate() 端到端（16 token，框架路径）；
- S5 decode 吞吐（手动 greedy 环 + DynamicCache，SA-0166 P3 模式 multimodal-aware）；
- S6a 单次 4 图调用（生产多页单请求形态）；S6b 逐页顺序 4 页（生产文档 OCR 形态）。

### 2.4 Stage 2 优化评估（bounded，测出瓶颈才优化）——**结论 = 零源码改动**

三条候选逐一诚实判定（数据 = §3.3 A 段对照）：

1. **conv 逐 patch GEMV host batch（SA-0167 先例评估）→ 无必要 + 不可行（双诚实）**：
   - **无必要**：conv 非瓶颈——FULL vs official host enqueue **0.80×**（2.74 vs
     3.44ms）/ device **0.93×**（8.19 vs 8.80ms）**偏优**；tower 内 conv 占比 24%
     （blocks+merger 76% 才是 gap 大头）；
   - **不可行**：逐 patch 循环在 **torch C++ 内**（`aten::slow_conv_dilated3d`），每次
     cublas 调用独立（不同指针/无 batch 语义）——compat 层无法合并 N 次独立调用为
     一次 launch（SA-0167 batched 修复的是 cublas API 自身 batch 入口；此处入口是
     torch 循环，非我方符号面）。
2. **视觉 prefill wall device GEMM 效率 → 记根因 = SA-0170（NVIDIA 壁垒如实）**：
   blocks+merger **2.84×** / 全 prefill **1.99×** / prefill4 **2.82×** = SA-0167
   RC-1~6 同一 kernel 工程（我方 64×64 单 tile 单级串行 vs 官方 256×128 + cp.async
   3 级流水线 + split-K + 形状 dispatch）。深优化 = 独立 kernel 工程单；本单 bounded
   条款不强求关差距。
3. **conv bias 病态路径（§2.2）→ torch 框架侧，compat 不可达**：选项 = 上游报告
   价值评估 / cudnn phase（红线边界）/ 记录不行动 → **PM 决策**（理解文档 §4 新 OQ）。

**decode 轴正面数据**：FULL **54.43 tok/s vs official 47.73（1.14× 我方快）**——
GEMV host 派发轻（SA-0167 P1 口径延伸）；多页顺序 0.86×（prefill-gap 被 decode 平价
+ 每页固定开销稀释），**绝对值 3.64 pages/s 单用户文档 OCR 生产可用**。

**红线灰区判定：零触发**——本单未改 compat/cublas/ocrt 任何源码（git status 只增
实证）；任务书回归条款不触发。

### 2.5 qwen3_5 视觉变体探索（OQ-55）

**变体存在性（源码 + config 只读，先行实证）**：
- `/home/lucy/phase23/models/Qwen3.5-2B` **是真视觉变体**：config.json 有完整
  `vision_config`（depth 24 / hidden 1024 / heads 16 / patch 16 / temporal 2 /
  spatial_merge 2 / out_hidden 2048 / num_position_embeddings 2304）+
  image_token_id 248056 / vision_start/end_token_id；preprocessor_config.json =
  `Qwen3VLProcessor` + `Qwen2VLImageProcessorFast`；shard 载 `model.visual.*` =
  **297 张量 / 0.617 GiB / 331.4M 参数**（本单 stats 模式复证 = SA-0166 r1 记录恒）；
- transformers 5.27 有 `Qwen3_5VisionModel`（modeling_qwen3_5.py:1198）：
  forward(hidden_states, grid_thw) → BaseModelOutputWithPooling；PatchEmbed =
  Conv3d(3,1024,k=s=(2,16,16),**bias=True**) + **learned pos-embed 双线性插值**
  （vs qwen2_vl axial-RoPE-only）+ 24 blocks（LayerNorm + flash varlen attention +
  gelu_pytorch_tanh MLP）+ PatchMerger（LN + 4096→4096→2048）；
- **SA-0166 的 nested.model_type=qwen3_5_text 只是文本子配置**（text_config.model_type）
  ——顶层 config 是完整多模态（OQ-55 的「文本-only」疑问 = 关闭：**有视觉变体**）。

**验证范围（bounded 判定）**：vision-tower-only on FULL compat（本单探针
`sa0169_qwen35_vision.py`）。**不做**全多模态融合 on FULL compat 的原因：qwen3_5 文本塔
= hybrid linear attention，chunked prefill（seq>1）→ `torch.linalg.solve_triangular` →
dlopen libcusolver → FULL compat 下 EXC（SA-0166 OQ-51 已证边界，非视觉面）；视觉塔
本身零 linear-attention/cusolver 面 → tower-only 隔离正好回答 OQ-55 的视觉问题。
全多模态 canonical 行为 = 官方栈已证族（SA-0166 text-load + 本单 tower）。

**验证结果（v2 电池，数据 = §3.4）**：tower compute path on FULL compat **跑通**——
我方 kernel 执行（gemm_bf16_f32acc×98 + gemv_col_bf16_f32acc×256）+ 零 cudnn +
零新符号 + digest 差 = bf16 累加序类 + **结构 gate 紧**（B4 tower2：GPU-fp32 vs
CPU-fp32 rel 1.8e-5；40-52% DATA rel = 随机 OOD 输入的 bf16 混沌放大，三分离判定
= dtype 而非结构/栈）。**OQ-55 关闭：qwen3_5 有视觉变体，tower 面零新 gap**；
全多模态融合 on FULL = 文本侧 cusolver 边界（OQ-51，不重开）。

---

## 3. 差分验证记录

**环境**（2026-12-18，与前三单同机）：WSL2 Ubuntu-24.04.5 · RTX 4070 Laptop（sm_89，
8188 MiB，桌面常驻 ~2765 MiB，跑前 nvidia-smi 实证 + runner 内建 idle check，全程串行）·
驱动 617.14 · PyTorch 2.14.1+cu130 · transformers 5.27.0（venv 只读）。
compat = 重建件（**零源码改动**）：libcudart `01d2ccba931d60481b2357c9bc5df0f0`（记录恒）+
libcublas `0bb2c2fbc327179482ded259e578b1de` / libcublasLt
`a122c41856d0d78a2dc4b02b9b900d53`（= SA-0167 记录恒——确定性重建交叉验证）+
gemm163_batched.cubin `f358731fd4f2f10fe3139faea9db6650`（记录恒）。
**模型**（只读）：MinerU2.5-Pro-2605-1.2B + Qwen3.5-2B（`/home/lucy/phase23/models/`）。
**复跑**：`bash src/foundation/tests/sa0169_run_visionperf.sh`（主电池 A1/A2 + B1-B4）+
`python src/foundation/tests/sa0169_probe_conv_micro.py <stack>`（conv 微基准）+
`python src/foundation/tests/sa0169_debug_q35_phases.py`（qwen3_5 相位计时）。
**日志**：`$HOME/sa0169-work/{visionperf,smoke}/<ts>/`（仓库外）：主数据集 v2
`visionperf/20261218-224921` + 终电池 v3 `visionperf/20261218-225955`（全绿
BATTERY COMPLETE）+ conv 微基准 `smoke/conv_micro_official_v3.log` + 相位
`smoke/`。
**回归**：本单**零 compat/ocrt 源码改动**（git status 只增实证；重建 md5 = 记录恒）
→ 任务书回归条款不触发；**环境回归已跑（SA-0168 先例）**：`sa0165_run_real.sh` →
**BATTERY PASS**——REAL tokens `[[12095,13,576,6722,315,15344],[220,17,198,59,2533,4416]]`
= 记录恒 + R1 digest official==FULL 逐位同（`sa0165-work/real/20261218-230911`）。

### 3.1 conv3d 微基准全表（official 栈，`smoke/conv_micro_official_v3.log`）

| 几何 | bias | dtype | cudnn | host_med | dev_med | wall_med |
|------|------|-------|-------|----------|---------|----------|
| q35-16 (256,3,2,16,16)→1024 | 0 | bf16 | off | 3.68ms | 9.01ms | 9.19ms |
| q35-16 | 0 | bf16 | on | 0.07ms | 1.17ms | 1.22ms |
| q35-16 | 0 | fp32 | off | 3.45ms | 14.20ms | 13.71ms |
| q35-16 | 0 | fp32 | on | 0.06ms | 0.24ms | 0.32ms |
| q35-16 | **1** | bf16 | off | **1845.1ms** | **1842.7ms** | **1800.9ms** |
| q35-16 | 1 | bf16 | on | 0.08ms | 1.23ms | 1.29ms |
| q35-16 | **1** | fp32 | off | **1899.0ms** | **1797.2ms** | **1797.5ms** |
| q35-16 | 1 | fp32 | on | 0.07ms | 0.31ms | 0.34ms |
| q2vl-14 (256,3,2,14,14)→1280 | 0 | bf16 | off | 3.40ms | 9.60ms | 9.15ms |
| q2vl-14 | 0 | bf16 | on | 0.10ms | 0.96ms | 1.02ms |
| q2vl-14 | 0 | fp32 | off | 3.84ms | 8.77ms | 9.03ms |
| q2vl-14 | 0 | fp32 | on | 0.06ms | 0.21ms | 0.26ms |
| q2vl-14 | **1** | bf16 | off | **2271.8ms** | **2276.2ms** | **2241.1ms** |
| q2vl-14 | 1 | bf16 | on | 0.09ms | 0.96ms | 0.99ms |
| q2vl-14 | **1** | fp32 | off | **2273.3ms** | **2241.8ms** | **2228.4ms** |
| q2vl-14 | 1 | fp32 | on | 0.07ms | 0.27ms | 0.31ms |

**读数**：bias=1 × cudnn-off = 1.8-2.3s 病态（host-bound：host≈dev≈wall）；bias=0 ×
cudnn-off = 正常（host ~3.5ms = 512 launch enqueue + dev ~9ms）；cudnn-on 全快
（对照数据）。**几何（14 vs 16）与 dtype（bf16 vs fp32）不是变量——bias 是**。

### 3.2 qwen3_5 vision tower 相位计时（official 栈，`smoke/` debug 探针）

| 相位 | med |
|------|-----|
| interp-indices / position-ids / cu-seqlens（helper 族） | 1.61 / 0.31 / 0.45ms |
| **patch-embed（conv3d bias=1 cudnn-off）** | **1853.79ms（98.7%）** |
| pos-embed-gather / hs+pos / rotary | 0.09 / 0.05 / 0.14ms |
| block-0 alone / all-24-blocks | 0.81 / **20.66ms** |
| full-forward | 1878.63ms |

**读数**：qwen3_5 tower 瓶颈 = conv bias 病态路径（§2.2）；24 blocks 本身仅 ~21ms
（bf16 flash + cutlass，SA-0167 kernel 效率域）。

### 3.3 MinerU qwen2_vl 主电池（OQ-57 数据表）

**主数据集 = v2 电池 `visionperf/20261218-224921`**（A1/A2 完整；下表）。
**v3 终电池 `visionperf/20261218-225955` 复证**（B4 入电池 + S5 前缀检查修复后
全绿 BATTERY COMPLETE）：结论逐轴成立——conv host **0.72×** / dev **0.90×**（我方偏优
复证）、tower 2.15×、prefill 2.15×、prefill4 2.84×、decode **1.17×**（59.0 vs 50.6
tok/s）、S6b 3.70 pages/s；**DIGEST R1 双电池逐位同**（official `0e5e46af…` /
FULL `b110dea8…`）+ token gates 全 AGREE + S5-CONSISTENT 双栈 True（前缀修复后）。
run 间噪声（如 S2 40.6 vs 36.9ms）在结论内不改变任何判定。

**A1（official，v2 电池 `visionperf/20261218-224921`，VERDICT OK）**：

| 轴 | 值 | 备注 |
|----|----|------|
| 加载 | FITS 2212.9 MiB / free 4686 | = SA-0168 记录恒 |
| S1 conv 微（模型权重+真实 pixel_values） | host 3.44ms（p90 3.94）/ dev 8.80ms / wall 9.04ms | 512 launch：host 6.71µs/次 + dev 17.2µs/次；**host 6.7µs ≈ SA-0167 P1 GEMM host 口径（6.6-10.3µs）互证** |
| S1b census | aten 15 / devk 4，零 cudnn | vol2col + gemv（official = internal::gemvx）|
| S2 vision tower | wall 36.87ms / dev 36.49ms | = conv 9ms（24%）+ 32 blocks+merger ~28ms（76%） |
| S3 全 prefill（首 token 延迟） | wall 64.24ms / dev 66.78ms | first_tok=50712；DIGEST R1 `0e5e46af…`（bonus 指标） |
| S3b CPU 预处理 | 1.31ms | 可忽略（生产 wall 主体在 GPU） |
| S4 generate（≤16 tok） | ~103ms；**REAL-TOKENS `[50712,1593,151645]`** | **'HELLO'+im_end = SA-0168 记录恒**（正确性锚）；EOS 早停 → tok/s 读数仅参考 |
| S5 decode（手动环 31 步） | **47.73 tok/s**（20.5ms/tok） | 对照 SA-0166 文本 decode 平价 43-44 tok/s（MinerU text 塔 494M/24 层更小 → 略快合理）；v2 电池 S5-CONSISTENT=False = EOS 早停伪影（前缀 3 token 逐位同）；**v3 电池前缀检查修复后 = True 双栈** |
| S6a 4 图单次 | prefill 122.2ms；generate 14 tok（EOS）~386-405ms | 多页单请求形态 |
| S6b 逐页顺序 4 页 | **4.25 pages/s / 37.2 tok/s**（page_wall 328ms） | 生产文档 OCR 形态第一手数 |

**A2（FULL，v2 电池同 LOGDIR）对照 + 比值**：

| 轴 | official | FULL | 比值 | 读数 |
|----|----------|------|------|------|
| S1 conv host enqueue | 3.44ms | **2.74ms** | **0.80×** | **我方快**（GEMV host 派发平价偏优；SA-0167 P1 口径 6.6-10.3µs 延伸） |
| S1 conv device | 8.80ms | **8.19ms** | **0.93×** | 我方快（gemv_col vs internal::gemvx 同量级偏优） |
| S1 conv wall | 9.04ms | 8.60ms | 0.95× | 平价偏优 |
| S2 vision tower | 36.87ms | 87.95ms | 2.39× | **blocks+merger 分解：79.3 vs 27.9ms = 2.84×**（conv 我方偏优稀释） |
| S3 全 prefill | 64.24ms | 128.05ms | **1.99×** | = SA-0167 文本 prefill 3.46× 同根因（device GEMM 效率）被非 GEMM/平价面稀释 |
| S3b CPU 预处理 | 1.31ms | 1.41ms | ~1× | 栈无关 ✓ |
| S4 generate | ~103ms | ~163-168ms | 1.6× | **tokens 逐位同** `[50712,1593,151645]`（'HELLO' 一致 = SA-0168 记录恒） |
| S5 decode | 47.73 tok/s | **54.43 tok/s** | **1.14× 我方快** | decode 轴平价偏优（GEMV host 派发轻；正面数据） |
| S6a prefill4 | 122.2ms | 344.2ms | 2.82× | 4 图 vision tower（1024 patch）GEMM 效率 |
| S6b 逐页顺序 | 4.25 pages/s | **3.64 pages/s** | 0.86× | prefill-gap 主导（decode 平价 + 每页固定开销稀释）；**绝对值 3.6 pages/s 单用户生产可用** |
| A1 maps | — | 官方 cublas/cudart 零加载 + 我方双库/驱动在列 | — | 栈纯净 ✓ |

**官方栈瓶颈定位**：prefill 64ms = vision tower 37ms（58%）+ text tower ~27ms（42%）；
tower = conv 9ms（24%）+ blocks 28ms（76%，= SA-0167 RC 链 device GEMM 效率域）；
conv host enqueue 3.4ms 与 dev 8.8ms 同量级（非主导）。

**FULL 栈瓶颈定位（本单结论）**：
- **唯一 gap 轴 = device GEMM 效率**（blocks+merger 2.84× / prefill 1.99× / prefill4
  2.82×）= SA-0167 RC-1~6 同一 kernel 工程（tile/流水线/split-K/dispatch）→
  **SA-0170**（NVIDIA ampere 调优壁垒如实记录，本单不强求关差距）；
- **conv 非瓶颈**（我方 host 0.80× / dev 0.93× 偏优）→ Stage 2 conv host batch
  **无必要**（且逐 patch 循环在 torch C++ 内，compat 层不可 batch——诚实记录）；
- **decode 平价偏优**（1.14×）；多页吞吐 0.86×（prefill-gap 稀释产物）；
- **正确性锚全保**：'HELLO' token 逐位同 + S6a/S6b tokens 跨栈一致（电池 gate）+
  零 cudnn + A1 栈纯净。

### 3.4 qwen3_5 vision tower 双栈验证（OQ-55 数据，v2 电池）

- **B1 stats**：`model.visual.*` = **297 张量 / 0.617 GiB**（= SA-0166 r1 记录恒；
  331.4M 参数）。
- **B2 official**：MODEL-DTYPE bf16 断言过；wall_med **1865.6ms**（= conv bias 病态
  98.7%，§3.2 相位计时同因）；shape last_hidden (256,1024) / pooled (64,2048)
  finite；DIGEST hs=`9d1008ba…` pooled=`40395524…`；census：vol2col\<BFloat16\>×256 +
  **internal::gemvx\<__nv_bfloat16\>×256（官方 cublas 内部 kernel）**+ cutlass bf16
  GEMM 族 + LN bf16×49 + Gelu×25 + flash×24；**零 cudnn 签名**；DATA vs CPU-fp32：
  hs rel 3.97e-1 / pooled rel 1.44e-1。
- **B3 FULL**：wall_med **2062.8ms**（病态 stack-independent）；DIGEST
  hs=`ccb11d05…` pooled=`3cbb8adb…`（≠ official = bf16 累加序类，SA-0165 坑 6 家族）；
  census：vol2col×256 + **gemv_col_bf16_f32acc×256（我方，拦截生效）** +
  gemm_bf16_f32acc×98（24 blocks×4 + merger 2 自洽）；**零 cudnn 签名**；DATA vs
  CPU-fp32：hs rel 5.15e-1 / pooled rel 2.33e-1。
- **确定性交叉验证**：v1↔v2 两电池 digest 逐位复现（9d1008…/ccb11d… 恒）。
- **DATA rel 40-52% 双栈同量级 = 共因信号**（非栈特异）——**B4 tower2 三分离判定
  （决定性，official 栈）**：

| 对比 | rel（hs / pooled） | 判定 |
|------|-------------------|------|
| **GPU-fp32 vs CPU-fp32** | **1.83e-5 / 2.20e-5** | **结构 gate 紧**——GPU/CPU 计算路径一致（flash-varlen/插值/RoPE/merger 全等价） |
| GPU-bf16 vs GPU-fp32 | 3.97e-1 / 1.44e-1 | 差异全源于 **dtype**（bf16 舍入 × 随机 OOD 输入 → 24 层塔混沌放大） |
| GPU-bf16 vs CPU-fp32 | 3.97e-1 / 1.44e-1 | 复合 = 电池值；共因确认 ✓ |

  **解读**：40-52% = 随机合成输入的 bf16 混沌放大（张量级 max-abs 严格度量 + OOD
  数据），非栈 bug、非结构分歧——结构正确性由 fp32 对照 gate（1.8e-5）锚定；栈间
  等价由 digest 类 + MinerU token 级锚（'HELLO' 逐位同）锚定。SA-0168 bf16 err
  8.9e-3 = 单层 conv 微（浅）vs 本单深塔张量级（严）——度量口径不同，如实记录。
  T2[gpu-bf16] DIGEST 与 B2 电池逐位复现 = 跨 run 确定性 ✓。
- **OQ-55 判定（关闭）**：qwen3_5 **有** vision tower 变体（§2.5）；tower
  compute path on FULL compat **跑通**（finite + shape 正确 + 我方 kernel 执行
  gemm×98/gemv_col×256 + 零 cudnn + 零新符号 + digest 差 = 累加序类 + 结构 gate
  1.8e-5）——**零视觉域新 gap**；全多模态融合 on FULL = 文本侧 cusolver 边界
  （OQ-51，不重开）。

---

## 4. 开放问题

- **OQ-57（本单关闭）**：视觉性能轴——MinerU 各轴双栈数据 + 瓶颈定位 = §3.3
  （唯一 gap 轴 = device GEMM 效率 2.84×/1.99×/2.82× = SA-0167 RC 链 → SA-0170；
  conv 非瓶颈我方偏优；decode 平价偏优 1.14×；多页 3.64 pages/s 生产可用）；
  conv bias 病态 = torch 框架侧发现（§2.2 → 下条新 OQ）。
- **OQ-55（本单关闭）**：qwen3_5 **有** vision tower 变体（§2.5 实证：vision_config
  + 297 张量 0.617 GiB + Qwen3_5VisionModel）；tower compute path on FULL compat
  **跑通零新 gap**（§3.4：我方 kernel 执行 + 结构 gate 1.8e-5 + 零 cudnn + digest
  类差）；全多模态融合 on FULL compat = 文本侧 cusolver 边界（OQ-51，不重开）。
- **新 OQ-59（本单发现，PM 决策）**：torch cudnn-off conv3d **bias 路径病态**
  （1.8-2.3s@256 patch，host-bound，几何/dtype 无关，16 案例指纹 §3.1）——影响面 =
  一切「cudnn off + bias conv」消费方；qwen3_5 vision（bias=True）直接命中
  （tower 98.7% = conv），MinerU（bias=False）不受影响。选项：(a) 上游报告
  （torch issue）；(b) cudnn phase 论据归档（红线边界）；(c) 记录不行动（现状，
  指纹已归档）。**SA 建议**：(c) + (a) 由 PM/用户定。
- **OQ-56（沿 SA-0168，不变）**：全 MinerU 应用路径三选项（PM/用户）。
- **OQ-51/52/53/54/58（沿 SA-0166/0167，不变）**。
- **OQ-48/49/50/43/38-42/44-46（沿前单，不变）**。

---

## 5. 坑（最贵的知识）

1. **PowerShell 吃 `$`/管道/多行（坑④家族 ×2 复发）**：本单两次（`$(...)` 内联、
   `| head` 外层管道被 PowerShell 解释）；一律脚本文件化/去外层管道。纪律不变。
2. **profiler 混合目录藏执行体身份（SA-0168 坑 4/5 家族复发）**：census v1 把 aten
   op-wrappers 与 device kernels 混打 → 「conv 执行体」不可读；修 = aten/devk 分列
   （SA-0168 审计模式）。**审计的过滤器/目录形态本身是被测物**。
3. **`nn.Module.to(dtype)` 原地突变 → 案例间别名（微探针 v2 全灭根因）**：同一 conv
   模块被 bf16/fp32 两案例共享引用，第二次 `.to()` 覆写第一次 → bench 时 weight dtype
   与 x 不符（"expected BFloat16 but found Float"）。修 = 每案例新建模块。教训：
   **torch 的 .to()/.cuda() 是 in-place 语义（对 module），探针案例构造要按值隔离**。
4. **有状态 Generator 跨调用消费（CPU oracle 94% "rel err" 虚惊根因）**：模块级
   `torch.Generator().manual_seed(...)` 第一次调用消费随机流，第二次调用（oracle）拿到
   **不同数据** → GPU/CPU 对比的是不同输入。修 = 函数内新建 generator。教训：
   **跨进程/跨调用「确定性」要按调用验证（两调用同 digest），不能按构造假设**。
5. **模型构造 dtype 默认 fp32 + load_state_dict 静默 cast（qwen3_5 tower 跑成 fp32）**：
   `Qwen3_5VisionModel(vcfg)` 默认 fp32 初始化，bf16 shard 权重被 cast 进 fp32 参数——
   spot-check「bit-equal」因 fp32==bf16 upcast 相等而**放行**，census（ampere_sgemm +
   gemvx\<float\>）才暴露。修 = 显式 `.to(dtype)` + MODEL-DTYPE 断言行。教训：
   **dtype 正确性要靠 census/断言双证据，相等性检查在跨 dtype 时会骗人**。
6. **计时前先看 census 的 op 计数指纹**：2s wall 的第一线索不是计时器而是
   `aten::fill_ ×262146`（= 256×1024+2）+ `as_strided ×525607` 的 per-element 风暴
   指纹 → 相位计时锁定 patch-embed → 微基准锁定 bias 变量。**教训：异常 wall 先用
   op-count 指纹分类（host-bound 风暴 vs device-bound），再计时分解**（SA-0167 坑 2
   家族的前置版：先问「测的是什么」再问「多少」）。
7. **nvidia-smi ≠ 分配器视角（沿 SA-0166 坑 3/SA-0167 坑 5，不变）**：容量口径以
   mem_get_info 为准。

---

## 6. 来源

| 结论 | 来源 |
|------|------|
| conv bias 病态路径 16 案例全表 | `sa0169_probe_conv_micro.py` → `smoke/conv_micro_official_v3.log`（official 栈；FULL 对照 = 电池） |
| qwen3_5 tower 相位分解（patch-embed 98.7%） | `sa0169_debug_q35_phases.py` → `smoke/`（相位计时） |
| qwen3_5 = 真视觉变体（config/vision_config/297 张量） | config.json + preprocessor_config.json 只读 + `sa0169_qwen35_vision.py stats`（shard header 只读）+ SA-0166 r1 记录恒 |
| qwen2_vl conv bias=False / qwen3_5 conv bias=True | modeling_qwen2_vl.py:267 + modeling_qwen3_5.py:1044（开源框架源码只读） |
| torch cudnn-off conv 执行体（vol2col torch 原生 + gemv 走 cublas 入口，executor 随 cublas 而变） | profiler census 双侧对照（`smoke/q35_tower_official_v2.log` + 电池 B2/B3 DEVK 目录 + SA-0168 W1 审计对照） |
| MinerU 性能轴数据表（A1/A2 全轴 + 比值 + 瓶颈定位） | 主电池 v2 `visionperf/20261218-224921`（A1 official / A2 FULL，VERDICT OK ×2；token 锚 'HELLO' 记录恒） |
| qwen3_5 tower 双栈验证 + tower2 结构隔离 | 主电池 v2 B1-B4（B4 = `B4_q35_tower2_v2.log`：结构 gate 1.8e-5 / dtype 39.7% / 复合 39.7%） |

> 净室声明：以上全部来自**黑盒实测**（跑 torch/transformers 看数据/计时/kernel 名/op
> 计数 + maps 溯源 + nvidia-smi/mem_get_info 读数）、**已安装开源框架源码只读**
> （transformers 5.27 modeling/vision_utils = 开源框架公开代码，非 NVIDIA 专有实现）、
> **公开结构观测**（safetensors header 只读解析）。未反编译、未提取官方二进制、未读官方
> NVIDIA 实现、未读转发层代码（src/forward/ 零触达，grep 自检）。零 compat/ocrt/src 源码
> 改动（纯测量单）；PyTorch venv + 模型目录仅只读；系统官方库目录未触碰；LD_PRELOAD 零
> venv 替换；HF_HUB_OFFLINE=1 零下载；测试输入 PIL/torch 确定性合成。

---

## 附录：SA-0170 建议

### A.1 本单已备（SA-0170 的起点）

1. **OQ-57 全轴数据表**（§3.3）：视觉 prefill wall / conv host+device / 多页吞吐
   （单次 + 逐页）/ decode——我方 vs 官方第一手，可复跑。
2. **瓶颈定位闭合**：唯一 gap 轴 = device GEMM 效率（blocks+merger 2.84× /
   prefill 1.99× / prefill4 2.82×）= SA-0167 RC-1~6 同一工程；conv 非瓶颈
   （我方偏优）；decode 平价偏优（1.14×）；**「视觉生产可用」主张的数据基础已
   完整**（3.6 pages/s 单用户 + token 正确性锚 SA-0168）。
3. **conv bias 病态路径指纹**（§2.2/§3.1，16 案例全表）：torch cudnn-off conv3d
   bias=1 = 1.8-2.3s host-bound（几何/dtype 无关）——上游报告价值 + cudnn phase
   论据已备。
4. **conv GEMV 执行体双侧对照**：official = 官方 cublas 内部 gemvx / FULL = 我方
   gemv_col（拦截生效）——SA-0168 单侧审计的对照补齐。
5. **qwen3_5 vision tower 双栈验证**（OQ-55 关闭数据）+ tower2 结构隔离方法。

### A.2 SA-0170 候选序（按价值排，全部 = 我方独立 kernel 工程或 PM/用户决策）

1. **GEMM device 深优化**（关 2.84×/1.99× gap）：SA-0167 附录 A.2 候选序直接适用
   （cp.async 多级流水线 > bf16 大 tile + warp tiling > split-K（数值语义 = PM 决策）
   > 形状 dispatch）——**同一工程同时改善视觉 prefill（2.0×）与文本 prefill
   （3.46×）**；收益最大杠杆。NVIDIA ampere 调优壁垒如实：关差距 = 深度 kernel
   工程，非 bounded 单可关。
2. **conv bias 病态处置**（PM/用户决策）：(a) 上游报告（torch issue，指纹已备）；
   (b) cudnn phase（红线边界，独立大单，SA-0164 A.2 沿）；(c) 记录不行动
   （MinerU 主路径 bias=False 不受影响；qwen3_5 vision 命中 = 若 qwen3_5 视觉成为
   目标再处置）。
3. **qwen3_5 全多模态**（若成为目标）：前置 = cusolver 共存面（OQ-51，SA-0166/0167
   已证边界）；tower 面本单已验证零 gap。
4. **文本 LLM 收尾**（chat template / 采样扩展 / 长上下文容量曲线，沿 SA-0166/0167）。
5. **全 MinerU 应用**（OQ-56 三选项，PM/用户；本单 S6b = 应用级吞吐数据基础）。

### A.3 风险排序

① GEMM 深优化的数值语义决策（split-K 位一致 / Kahan 取舍 = PM/用户，SA-0167 A.3
沿）> ② cp.async 流水线工程量（sm_89 适配 + 多级缓冲正确性）> ③ conv bias 病态
处置路径选择（PM/用户）> ④ 其余已实核面无已知缺口。