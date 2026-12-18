# docs/understanding/compat/large-model-scaleup.md

> **族**：独立基座兼容层（compat）· 真实大模型 scale-up + GPU 容量边界。**状态**：SA-0166 首稿（2026-12-18）。
> 前置 = `real-model-scaleup.md`（SA-0165：真实模型模板 + lt_admit 修复）+ `llm-e2e-ownstack.md`（SA-0164：判据分层）
> + `cublas-gemm.md`（SA-0163：GEMM 独立性）。
> 六段式（目标边界 / 黑盒模型 / 差分验证记录 / 开放问题 / 坑 / 来源），每条结论标来源。
> PM 策展；SA 经 PM 提交发现。**附录 = SA-0167 建议**。

---

## 1. 目标边界

**本单（SA-0166 / T-foundation-large-model-scaleup）= 独立基座第十三单 · scale-up**：
把 SA-0165 的「Qwen2.5-1.5B 三方一致」推向**更大真实模型（Qwen3.5-2B，在盘 4.55GB）**
+ 诚实记录 GPU 容量边界 + 补性能轴第一手数据。任务书预判「4.55GB weights + 工作集 >
可用 ~4.85GB → 大概率 OOM」——**实测推翻该预判**（§2.3：完整 checkpoint 在我方全栈
FITS，OOM 未发生；容量边界比 nvidia-smi 算术宽——WSL 显存记账差异，§5 坑 3）。

- **Stage 1**：GPU 容量评估（nvidia-smi + torch 分配器双视角）+ 模型资产扫盘（只读）。
- **Stage 2**：Qwen3.5-2B 真实推理 on 我方全栈——**结果 = 里程碑**：完整 checkpoint
  （含视觉塔 + MTP 头权重）与文本专用加载（语言权重 3.505 GiB）双双 FITS；官方全模型
  chunked 生成真实文本（" Paris."/" 2"）；**FULL compat recurrent 路径 == 官方 recurrent
  逐 token 一致**（r7b == r8）+ 零 gate 命中 + A1 官方 cublas/cudart 零加载；
  **cusolver 共存缺口 = 新边界**（chunked prefill 在 FULL compat 下被阻——132 个
  cublas 符号引用缺 104，§2.2；recurrent 路径不受影响 = 可用路径，等价性论证 §2.2.3）。
- **Stage 3**：性能轴第一手数据（bounded，不做深度优化）——OQ-39 batched launch 量化
  （§2.4.1）+ GEMM host 计时（§2.4.2：host 开销 ≈ 官方）+ 生成吞吐（§2.4.3：decode
  平价 / prefill 3.46× / generate 97.5% 平价）。

**不做**（bounded）：cusolver 符号面扩展（= SA-0167 决策，§4 OQ-51）；batched strided
kernel 实现（OQ-39 后续 = SA-0167+）；视觉路径（qwen3_5 vision / MinerU qwen2_vl = conv
路由问题，OQ-55）；量化模型（无授权资产 + bitsandbytes 不在 venv）；cudnn（SDPA 路由
torch kernel 绕开，沿 SA-0164/0165）；性能深度优化。

**红线遵守**（任务书 §二）：净室 §2（官方符号名/签名 = 公开头 + 黑盒对照；transformers
5.27 modeling 源码 = 开源框架公开代码只读；继承自研 kernel = 净室资产）；决策 3 绿地
（零 forward/OPENCUDA_FORWARD/转发体 host/官方句柄耦合；对照官方 = TEST-ONLY；
trace shim = SA-0160/0163 观测例外先例）；不碰系统官方库（wheel 库 = venv 内只读）；
不做 venv 文件级替换（LD_PRELOAD 零 venv 改动，venv + 模型目录均只读）；不实现 cudnn；
不下载权重（HF_HUB_OFFLINE=1 + local_files_only，资产全在盘）；**零 compat/ocrt/src 源码
改动**（本单全部 = 新增 tests/ 探针 + 文档；git status 实证只增不改）；dlsym 纪律
（本单零新 dlsym——探针 ctypes 绑定公开签名）；GPU 跑前 nvidia-smi（串行）；不自行
commit/push。

---

## 2. 黑盒模型

### 2.1 Qwen3.5-2B 架构 on 我方全栈（本单实证）

transformers 5.27 分发模型更新（SA-0165 §2.1 的 scale-up 版；全部实测/只读源码核对）：

```
Qwen3.5-2B（qwen3_5，24 层 hybrid）        → 路径                              → 本单实证状态
────────────────────────────────────────────────────────────────────────────────────────────
linear_attention ×18（gated delta rule）    → transformers 纯 torch 回退实现     → ✅ recurrent 路径真跑
   （chunk: UT-transform + solve_triangular    （fla 未安装 → fallback；          （r7b/r8 token 一致；
    或 recurrent 逐 token）                     hub kernels 未请求）               chunk 路径见 §2.2 缺口）
   causal conv1d（depthwise, K=4）          → aten::_conv_depthwise2d 原生       → ✅ 原生 kernel（非 cudnn！
                                               kernel（4 配置实测，fp32 vs CPU    四配置零 cudnn 签名；
                                               max_abs_err=0.0）                  causal_conv1d_update 同族）
full_attention ×6（RoPE + GQA 2kv + SDPA）  → torch kernel → stub 链             → ✅ flash 路由（r10 审计
                                               （bf16 → flash；SA-0162 属性门）    _scaled_dot_product_flash_
                                                                                   attention 在列）
RMSNormGated / q_norm / k_norm / SiLU-MLP   → torch 原生 elementwise/reduce     → ✅ 真跑（零 gate）
embedding / lm_head（tied，vocab 248320）   → 我方 cublas GemmEx/addmm          → ✅ 真跑（A1 零官方加载）
MTP 头（mtp.*，15 张量，0.113 GiB）         → 不在生成路径（checkpoint 附带）    → 记录（text-load 跳过）
视觉塔（model.visual.*，297 张量 0.617GiB）→ 不在文本生成路径                   → 记录（full-load 含之；
                                                                                   图像路径 = OQ-55）
```

**关键架构事实**（配置实核 + 权重头只读解析 + 运行日志）：
- `layer_types` = linear×3 + full×1 循环（`full_attention_interval=4`）；hidden 2048，
  vocab 248320，head_dim 256，full-attn kv_heads=2；linear-attn 内部
  key_dim=value_dim=2048、head 128×128、recurrent state (1,16,128,128) fp32/层。
- shard 4.236 GiB = language 3.505 + visual 0.617 + mtp 0.113（header 只读解析）；
  文本专用 = 1.882B 参数（tie_word_embeddings=True → 无 lm_head 键）。
- **gated delta rule = 纯 torch 回退**：transformers 运行日志明示「falling back to its
  reference PyTorch implementation because flash-linear-attention is not installed…
  This is correct but much slower」（r10 日志）——fla 未装 + hub kernels 未请求 →
  `use_kernel_func_from_hub_with_fallback` 第三优先级（torch-only）生效。
- **chunked 路径依赖 `torch.linalg.solve_triangular`**（UT-transform 求解，fp32，
  unitriangular-lower，chunk 64×64）→ torch 按需 dlopen `libcusolver.so.12`。

### 2.2 cusolver 共存缺口（本单核心新发现，OQ-51）

**现象链（三层实证）**：
1. **算子级**（微探针 full_solve）：`torch.linalg.solve_triangular`（batched
   unitriangular fp32，模型同形）——官方 PASS（vs CPU rel<1e-3）；FULL compat
   **EXC**：`Error in dlopen: …/libcusolver.so.12: undefined symbol:
   cublasSgemv_v2_64, version libcublas.so.13`。
2. **机制**（nm 只读结构观测）：官方 libcusolver.so.12 引用 **132 个 cublas 符号**
   （S/D/C/Z 四类型 + `_64` 64 位接口 + 新式配置族 SetAtomicsMode/SetEmulationStrategy/
   SetEnvironmentMode/SetMatrixAsync 等）；我方 compat 面（58+21 导出）已满足 **28**，
   **缺 104**。python dlopen = RTLD_NOW（SA-0163 stub 层同一事实）→ 全部引用须在
   dlopen 期解析 → cusolver 加载失败 → torch raise。
3. **模型级**（r6b）：FULL compat + 全模型 + chunked generate → prefill 第一步即
   `CHUNKED-BLOCKED`（同一 dlopen EXC）——边界在模型尺度复现。

**拦截模式 = SA-0164 结构事实 3 家族**：官方库（cusolver）的 cublas 引用被我方 preload
的 soname 拦截绑定到我方面 → 我方未导出的符号 = 加载失败。SA-0164 是官方 cublas 叠不上
我方 Lt（cublasLtCtxInit 缺）；本单是官方 cusolver 叠不上我方 cublas（cublasSgemv_v2_64
缺）——**同一拦截语义，新受害库**。配置 C 判据不受影响（cusolver 是按需 dlopen 族，
recurrent 路径下 CUSOLVER-MAPPED: False，r8 实证——连搜索尝试都没有）。

**recurrent 绕行的等价性论证（探针级，r7b/r8 采用）**：
- 路径选择机制（cache_utils.py 只读实核）：`GatedDeltaNet.forward` 当且仅当
  `recurrent_state is not None and seq_len == 1` 走 recurrent；fresh cache 的
  `get_recurrent_state` 返回 None（`has_previous_state=False`）→ 首 token 也走 chunked
  → 触 solve_triangular。
- 绕行 = 用框架自己的 API 预初始化零状态：`layer.lazy_initialization(recurrent_states=
  zeros, state_idx=0)`（cache_utils 1446 行：zeros_like + initialized 标志）+
  `layer.has_previous_state[0] = True`（= `update_conv_state` 首调所置的同一标志）。
- **等价性**：chunked 路径自身在 `initial_state=None` 时从
  `torch.zeros((B, num_v, k_dim, v_dim), fp32)` 起步（modeling 源码 447 行区域）——
  预初始化复现**同一初始条件**，仅实现路线不同（recurrent 逐 token vs chunked
  UT-transform；两者 fp32，运算次序差）。非近似、非替代计算——是同一数学递推的
  另一实现路线。
- **实证**：r7b（官方 recurrent）== r8（FULL compat recurrent）== r6/r7（chunked 规范
  generate）== r11（CPU fp32 oracle）**五路逐 token 一致**（电池 v2，§3）——off-by-one
  探针 bug 修复后，recurrent 绕行与规范路径 token 级对齐（等价性论证的经验证实）。

### 2.3 GPU 容量边界（任务书预判的实测修正）

**双视角记账（关键发现，§5 坑 3）**：

| 视角 | 读数（跑测时） | 含义 |
|------|----------------|------|
| nvidia-smi | total 8188 MiB；used 2720~3224（桌面波动）；free 4725~5244 | 系统级占用（含非 CUDA 可见/保留部分） |
| torch mem_get_info（context init 后） | **free 7054 MiB** / total 8187.5 | **分配器视角 = OOM 判定的真实口径** |

→ 任务书/OOM 预判基于 nvidia-smi 算术（可用 ~4.85GB < 4.55GB weights + 工作集）；
**分配器视角可用 7054 MiB > 全模型 4221 MiB allocated**——完整 checkpoint 富余加载。

**实测 footprint（r2/r3/r4/r5，官方与 compat 逐位同——栈无关）**：

| 加载形态 | GPU allocated | reserved | 加载后 device_free | 判定 |
|----------|---------------|----------|--------------------|------|
| 完整 checkpoint（ForConditionalGeneration bf16，含视觉+MTP 权重） | **4221.4 MiB** | 4318.0 | **2736.0 MiB** | **FITS**（官方 + FULL compat 同） |
| 文本专用（语言权重 remap，1.882B） | **3589.3 MiB** | 3650.0 | 3404.0 MiB | **FITS**（官方 + FULL compat 同） |
| CUDA context（init 后，无分配） | ~0 | ~0 | 7054（vs nvidia-smi free ~5200） | — |

**当前 GPU 最大可跑真实模型（修正答案）= Qwen3.5-2B 完整 checkpoint 本身**（在盘最大
资产，FITS + 真跑通）——任务书 OOM 分支的「最大可跑 = Qwen2.5-1.5B」前提不成立。
工作集余量 2736 MiB 对短 prompt 生成（KV-cache ~MiB 级 + logits 248320×seq×2B）充足；
长上下文（max_position 262144）仍需容量重估（KV 随 seq 线性；本单短 prompt，长上下文未测
= SA-0167 候选）。

**跑更大模型所需条件（诚实记录，供 PM/用户）**：本卡当前状态可容纳在盘全部资产；
更大模型（>4.5GB weights）= 分配器视角余量 ~2.7GB 内的工作集预算问题（KV/激活/视觉）
→ 长上下文或batch生成时重估；量化模型 = 未测（无资产）；释放桌面 = 非必要（本单实测
桌面常驻下完整加载成功）。

### 2.4 性能轴第一手数据（Stage 3，bounded）

#### 2.4.1 OQ-39 batched 单次 launch（微探针 A 量化，已有）

torch.bmm → **cublasGemmStridedBatchedEx**（classic 面，非 Lt——trace shim 官方侧实证，
fp32/bf16 皆然，Atype=14 compute=68 batch=64）。我方 = host 循环逐 item launch
（cublas163_classic.c `gemm_batched_loop`，源码在案「Recorded perf boundary」）：

| 形态 | 官方 host（µs/调用） | 我方 host | 官方 device（µs） | 我方 device | device 比 |
|------|---------------------|-----------|-------------------|-------------|-----------|
| bmm 64×512³ fp32 | 12.2 | **311.1（25.5×）** | 1720.8 | **12223.6** | **7.1×慢** |
| bmm 64×512³ bf16 | 12.6 | 317.8（25.2×） | 446.0 | 4852.2 | 10.9×慢 |
| bmm 32×1536³ fp32 | 12.7 | 149.5（11.8×） | 23252.9 | 78692.1 | 3.4×慢 |
| bmm 32×1536³ bf16 | 13.8 | 159.5（11.6×） | 6839.3 | 44456.6 | 6.5×慢 |

kernel 名对照（profiler 实测）：官方 = `ampere_sgemm_128x128_nn`（单 batched launch）；
我方 = `gemm_sgemm_fp32`（继承 kernel ×N launch）。host 311µs ≈ 64 × 4.9µs/launch
（自洽）。**正确性无损**：loop_equiv_rel fp32=1e-6（官方 batched 内累加序 vs 逐项 mm，
容差内）/ 我方 = 0.0（逐项 mm 逐位同参照）。**LLM 关联**：prefill attention QK^T/PV =
batched（heads×batch）→ 我方循环 launch；decode GEMV 非 batched 不受影响。
**优化方向 = SA-0167+**（继承 kernel 无 strided-batch 形参 → grid.z 扩展或新 kernel，
自研设计自由，SA-0164 A.2 已记）。

#### 2.4.2 GEMM host 计时（真实模型尺度，P1，`perf/20261218-204409/`）

ctypes 直接库边界（无 torch；sa0165_probe_lt_dims 模式），6 形状 × bf16/fp32，
host async 中位（10 批 × 10 调用，批间 device sync 防队列反压）：

| 面 | 我方 host_med | 官方 host_med | 判定 |
|----|---------------|---------------|------|
| classic GemmEx（12/12 形状 rc=0 双侧） | **6.83-8.10 µs** | 8.78-13.94 µs | **我方 ≈ 官方（部分形状更低）——SA-0163「host 开销 ≈ 0」在真实模型尺度复证** |
| Lt Matmul（我方 12/12 rc=0，6.25-7.05 µs） | 6.25-7.05 µs | rc=0 子集 7.34-8.35 µs | 同量级；**官方拒绝我方 5/12 重构（rc=7 INVALID_VALUE，host ~2µs = 快速拒绝非有效对比点）**——OQ-48 家族（合成重构 ≠ 官方接受的 layout 约定；SA-0165 TNS 现象在更多形状复现）；我方接受面宽于官方（记录，非正确性问题——torch 不发这些调用） |

**读数**：per-call host 开销两侧同量级（µs 级）；Qwen3.5 recurrent 路径全 GEMV 形
（seq=1）→ host 开销不主导；prefill 大 GEMM 的差距在**设备侧 kernel 效率**（§2.4.3）。

#### 2.4.3 生成吞吐（P3，Qwen2.5-1.5B，`perf/20261218-204409/`）

121-token prompt + 64-token 生成；Qwen2.5-1.5B-Instruct bf16（SA-0165 已证可跑）：

| 指标 | 官方 | FULL compat | 比 |
|------|------|-------------|-----|
| PREFILL（median 5） | 26.84 ms | 92.84 ms | **3.46×慢（设备侧 kernel 效率——prefill 大 GEMM）** |
| DECODE | 43.23 tok/s（22.49 ms/tok） | **44.70 tok/s（22.15 ms/tok）** | **平价（1.03×，我方略快——GEMV 形 host-bound）** |
| GENERATE wall（64-token） | 1510.7 ms（42.36 tok/s） | 1549.7 ms（41.30 tok/s） | **97.5% 平价（decode 主导总时长）** |
| GENERATE tokens | 64-token 链 | **逐 token 同** | 跨栈确定性（规范路径） |
| 生成文本 | 连贯事实正确（"Paris, the capital of France… Seine River… capital since 1790… Eiffel"） | **同文本** | 生产可用级 |

**手动 decode 环 vs generate() 的分歧（诚实记录，探针级非栈级）**：手动环纯 argmax，
generate() 应用模型 `generation_config.json`（**repetition_penalty=1.1** 在案）→ 重复文本
出现后（t8 起）logits 被惩罚修正 → 两栈的手动环**同步**在 t8 分歧（WARN 双侧同现 =
探针语义差非栈差）；手动环跨栈前缀 17/17 同（t18 起近平局翻转 = SA-0163 OQ-38 家族，
低置信重复链上的预期类）。**计时数字有效**（两栈同构工作量）；token 质量主张以规范
generate() 路径为准（64/64 同 + 同文本）。DIGEST 两侧异（bf16 累加序，预期）。

**读数**：decode（GEMV，host-bound）已平价；prefill 大 GEMM 差距 = 我方单 kernel
dispatch vs 官方 ampere tuned kernels → **SA-0167 优化排序：prefill GEMM kernel 效率 >
batched launch（OQ-39/54）> GEMV（已平价，不动）**。整体 41-43 tok/s @ 1.5B = 生产可用
第一手数据。

### 2.5 判据分层（沿 SA-0164 §2.5，本单更新）

| 层 | 判据 | 本单结果 |
|----|------|----------|
| L1 计算路径 | Qwen3.5 recurrent 全链经我方栈 | ✅ 五路 token 一致 + 真实文本 + kernel 审计（`gemv_row_bf16_f32acc` 我方 GEMV + aten 原生 conv + flash SDPA；零 cudnn kernel） |
| L2 可去重库驻留 | 官方 cublas 族 + cudart 零映射 | ✅ 零加载（r8 maps；recurrent 路径） |
| L3 不可去重库驻留 | cudnn | ⚠ mapped（DT_NEEDED 结构，同 SA-0164/0165）but never executor（conv 走 aten 原生，审计零 cudnn kernel） |
| **L3' 按需 dlopen 族（新）** | **cusolver** | **recurrent 路径下零映射（CUSOLVER-MAPPED: False）；chunked 路径下 dlopen 失败（缺口 §2.2）——「按需族」判据：不用不载，用则需面** |

---

## 3. 差分验证记录

**环境**（2026-12-18，与前十二单同机）：WSL2 Ubuntu-24.04.5 · RTX 4070 Laptop（sm_89，
8188 MiB）· 驱动 617.14 · PyTorch 2.14.1+cu130 · transformers 5.27.0（venv 只读）。
compat = `$HOME/ocrt-compat-build/libocrt_compat.so`（`01d2ccba…` 记录恒）+
`$HOME/ocrt-cublas163-build/`（`04338379…` / `7093443702…` = SA-0165 修复后记录恒；
本单**零源码改动**，md5 三件恒，电池 artifacts.md5 在案）。
**模型**（只读）：`/home/lucy/phase23/models/Qwen3.5-2B/`（4.57GB 目录）；
回归对照 `/home/lucy/sa0093/models/Qwen2.5-1.5B-Instruct/`。
**复跑**：`bash src/foundation/tests/sa0166_run_newops.sh`（微探针 A）+
`bash src/foundation/tests/sa0166_run_scaleup.sh`（Stage 2 电池）+
`bash src/foundation/tests/sa0166_run_perf.sh`（Stage 3）+
`bash src/foundation/tests/sa0165_run_real.sh`（SA-0165 环境回归）。
**日志**：`$HOME/sa0166-work/{newops,scaleup,perf}/<ts>/`（仓库外）。

**电池 v2（终态，`scaleup/20261218-203804/`，VERDICT: SA0166-SCALEUP BATTERY PASS）**：

| 运行 | 结果 | 覆盖 |
|------|------|------|
| r1 stats | language 3.505 / visual 0.617 / mtp 0.113 = 4.236 GiB | 权重预算（header 只读） |
| r2/r3 full-load 官方/compat | **双双 FITS**（4221.4 MiB allocated / 2736 free，逐位同） | 完整 checkpoint 容量边界 |
| r4/r5 text-load 官方/compat | **双双 FITS**（3589.3 MiB）+ 8/8 张量 bit-equal + missing=1(tied)/unexpected=0 | 文本专用加载 + remap 正确性校准 |
| r6 官方全模型 chunked | " Paris.\nA. True\nB" / " 2\n2 + 2 ="（真实文本 + 正确答案） | 规范路径基线（cusolver chunked 官方可用） |
| r6b FULL 全模型 chunked | **CHUNKED-BLOCKED**（cusolver dlopen EXC，边界记录） | §2.2 模型级复现 |
| r7 官方文本 chunked | == r6 逐 token | 类隔离（remap 不改结果） |
| r7b 官方文本 recurrent | == r6/r7 逐 token（off-by-one 修复后） | 路径隔离基线 |
| **r8 FULL 文本 recurrent** | **token == r6/r7/r7b/r11**；A1 官方 cublas/cublasLt/cudart 全零 + 我方栈/驱动在列 + **CUSOLVER-MAPPED: False** | **里程碑：更大真实模型 on 我方全栈** |
| r9 gate trace | **零 GATE 命中** | Qwen3.5 recurrent 路径新算子族全覆盖 |
| r10 kernel 审计 | **`gemv_row_bf16_f32acc`**（我方 GEMM 族 GEMV 变体——recurrent 路径全线性层 seq=1 → GEMV 形）+ `conv_depthwise2d_forward_kernel_generic`（aten 原生 conv）+ `pytorch_flash::flash_fwd_kernel`（full-attn SDPA）+ aten elementwise/reduce 族；**零 cudnn kernel** | 谁计算了结果（L1 正面目录） |
| r11 CPU fp32 oracle | == r6 逐 token | 高精度参照 |

**对比矩阵（v2 终态）**：**r6 == r7 == r7b == r8 == r11 五路逐 token 一致**：
P0 `[11751, 13, 198, 32, 13, 2912, 198, 33]`（" Paris.\nA. True\nB"）；
P1 `[220, 17, 198, 17, 478, 220, 17, 283]`（" 2\n2 + 2 ="）——官方 GPU chunked /
官方文本 chunked / 官方 recurrent / **FULL compat recurrent** / CPU fp32 oracle 全同。

**微探针 A（`newops/<ts>/`）**：solve 官方 PASS / compat EXC（§2.2）；conv 四配置零
cudnn 签名 + fp32 vs CPU err=0.0；bmm OQ-39 数据（§2.4.1）+ trace shim 入口实证。

**回归**：本单零 compat/ocrt 源码改动（git status 只增不改实证）→ SA-0163 33/33 /
SA-0165 电池非必需（任务书「若改 compat」条款不触发）；**环境回归 = `sa0165_run_real.sh`
复跑 PASS**（`$HOME/sa0165-work/real/20261218-204628/`：四 run OK + REAL tokens
IDENTICAL 记录恒 `[[12095,13,576,6722,315,15344],[220,17,198,59,2533,4416]]` + R1 digest
逐位同 + 零 gate + A1 干净）——Qwen2.5-1.5B 三方一致在本单全部 GPU 工作后复证。

**迭代史**（爱迪生记录，失败也是数据）：
- **meta-init 加载 v1/v2 两连败**（官方侧冒烟捕获，未污染 compat 信号）：
  v1 = persistent=False buffer（rotary inv_freq）留 meta → `.cuda()` EXC（且首版
  except 把非 OOM RuntimeError 误标 OOM——诚实标注修正：verdict 按消息分型）；
  v2 = tied weight 断裂（lm_head 持旧 meta embed）→ 重绑 + meta 残留自检后 FITS。
- **recurrent decode off-by-one**（v1 电池）：首生成 token 来自 prefill 末位 logits，
  循环内才 append → 全体 token 左移一位。两栈同 bug（r7b == r8 仍证栈无关一致），
  修复后 v2 与规范 generate() 对齐。教训：手动解码链先在参照栈对 generate() 差分校验。
- **审计截断**（v1 r10）：profiler 事件名 set 去重 + 排序截断前 30 → 设备 kernel
  （gemm_* 排序在 aten::* 之后）被截掉 → 误读「无 GEMM kernel」。修：aten/设备 kernel
  分列全打。教训：审计输出形态本身是被测物（SA-0165 坑审计 grep 模式家族）。

---

## 4. 开放问题

- **OQ-51（新，PM/用户决策）**：cusolver 共存面——104 缺失符号（§2.2）。选项：
  (a) **存在性 stub 扩展**（纯追加，SA-0163 stub 层模型；先决实验：stub 后 cusolver
  能否 dlopen + solve_triangular 是否成功——取决于 cusolver 内部是否回调 cublas 例程，
  未知，一次实验可判）；(b) 真实现三角求解族（kernel 工作量）；(c) 维持 recurrent
  绕行为 hybrid 模型产品路径（短 prompt 可用；长 prompt host-bound）。
  **SA 建议**：先做 (a) 的先决实验（便宜、判定点明确），结果定 (b)/(c)。
- **OQ-52（新）**：recurrent prefill 产品化——当前 = 探针级手动循环（探针代码持
  cache 逐 token 喂）；产品化需 generate() 路径的 cache 编排设计（或 OQ-51 解后
  chunked 为主路径）。长 prompt（≫64 token）recurrent = O(n) 次 forward，host-bound。
- **OQ-53（新）**：WSL2 显存记账（nvidia-smi used/free vs torch mem_get_info 差
  ~2.3GB，§2.3）——容量规划一律以分配器视角为准；nvidia-smi 读数的「桌面常驻」
  含非 CUDA 可见部分。记录为环境事实（影响未来容量预判的口径）。
- **OQ-54（新，OQ-39 后续）**：batched strided kernel 设计（grid.z 扩展或新 kernel；
  量化影响 §2.4.1：host 25×/device 3.4-10.9×）= SA-0167+ 优化候选。
- **OQ-55（新）**：视觉路径——qwen3_5 vision（checkpoint 含 297 视觉张量，未测图像
  输入）/ MinerU qwen2_vl（conv2d/conv3d patch embed——本单 conv1d 原生实证不覆盖
  2D/3D）；cudnn phase 或 torch vision kernel 路由探测 = 后续。
- **OQ-47 关闭**：lt_admit 修复已落盘（git log 540b436「landed」）——本单全电池在
  修复后 compat（md5 7093443702…）上跑，无回归。
- **OQ-48/49/50/43/38-42/44-46（沿前单，不变）**。
- **新资产事实**：Qwen3.5-2B 完整 checkpoint 可加载可推理（本单）；「8GB 卡扣桌面
  常驻太紧未加载」（SA-0165 §2.3 记录）**修正为可加载**（§2.3 口径差异）。

---

## 5. 坑（最贵的知识）

1. **meta-init + assign-load 两连坑**：(a) `persistent=False` buffer（rotary inv_freq）
   不在 state_dict → assign 不替换 → 留 meta → `.cuda()` EXC「Cannot copy out of meta
   tensor」；修法 = 重建 owner 模块（同类同 config = 框架自己的计算，bit-faithful）。
   (b) **tied weight 在 meta 构建时绑定旧 meta 对象**——assign 替换 embed 后 lm_head
   仍持 stale meta → 必修订重绑（`model.lm_head.weight = model.model.embed_tokens.weight`）
   + meta 残留自检（params+buffers 双查）。教训：**meta 构建的模型 = 对象图与真实构建
   不同构**；任何「绕过 from_pretrained 的加载」都要对对象图做完整性自检。
2. **手动解码链 off-by-one**：首生成 token 在 prefill 末位 logits 里——把它当循环
   输入再取 logits 会丢首 token（全体左移）。两栈同移 → 跨栈一致性仍成立，但与规范
   generate() 的对比全错。教训：**手动链先在参照栈对 generate() 差分校验**（本单
   v1 的「mismatch」其实是探针 bug——先归因再下结论，SA-0164 坑 3 家族）。
3. **nvidia-smi ≠ 分配器视角（WSL2）**：nvidia-smi used ~2.7-3.2GB 时 torch
   mem_get_info 仍报 free 7054 MiB——容量判定/OOM 预测必须用分配器口径；任务书基于
   nvidia-smi 算术的 OOM 预判被实测推翻。**教训：硬件边界断言先实测口径再下结论；
   预判错也是数据（本单 = 里程碑而非边界，比预判更好）**。
4. **verdict 分型要诚实**：except RuntimeError 一律标「OOM」= 假标注（meta tensor
   EXC 被标 OOM）；按消息分型（"out of memory" → OOM；其余 → LOAD-FAIL）。判绿/判红
   逻辑也是被测物（SA-0162 坑 8 家族）。
5. **profiler 审计的输出形态**：事件名 set 去重丢 launch 计数；sorted 截断前 30 丢
   设备 kernel（gemm_* 排在 aten::* 后）。修：aten/设备 kernel 分列、设备 kernel 全打。
   计数类证据用 host 计时 + 源码互证（311µs ≈ 64×4.9µs 自洽）。
6. **PowerShell 吃 `$`/`$(...)`/引号（坑④家族 ×N 复发）**：内联 wsl 命令含 `$TFM`/
   `$(ls …)` 即碎；一律脚本文件化（本单全部实验经脚本）。
7. **「官方侧先冒烟」纪律两次拦住探针 bug**（meta v1/v2 + off-by-one 都在官方栈或
   CPU 冒烟暴露）——compat 电池零探针污染。方法论继续有效（SA-0164/0165 沉淀）。

---

## 6. 来源

| 结论 | 来源 |
|------|------|
| Qwen3.5 架构/权重预算/算子族 | `sa0166_scan_assets.sh` + `sa0166_probe_qwen35_api.sh` + `sa0166_probe_qwen35_weights.sh`（只读扫盘/header 解析）+ transformers 5.27 modeling 源码只读 |
| cusolver 缺口（132/28/104 + dlopen EXC） | `sa0166_probe_cusolver_refs.sh`（nm 只读）+ `sa0166_probe_newops.py --suite solve`（微探针，官方 PASS/compat EXC）+ r6b（模型级） |
| conv1d 原生（非 cudnn）四配置 | `sa0166_probe_newops.py --suite conv` → `newops/<ts>/` 日志（kernel 名 + err=0.0） |
| 容量 FITS（4221/3589 MiB，双栈逐位同） | `sa0166_qwen35_scaleup.py --mode full-load/text-load` → 电池 r2-r5 MEM 行 |
| 文本加载正确性（8/8 bit-equal + missing/unexpected） | 电池 r4/r5 TEXT-LOAD verify 行 |
| recurrent 等价性论证 | cache_utils.py 1446/1475 区域 + modeling gated delta rule 源码只读（零初始条件）+ r7b==r8 token |
| 五路 token 一致 + 真实文本 | 电池 v2 r6/r7/r7b/r8/r11 REAL-TOKENS 对比矩阵（`scaleup/20261218-203804/`） |
| 零 gate + A1 零官方加载 + CUSOLVER-MAPPED False | r9 gatetrace + r8 maps |
| OQ-39 量化 | `sa0166_run_newops.sh` bmm 套件 + trace shim（`sa0163_trace_shim` 复用，官方侧 TEST-ONLY） |
| GEMM host 计时 / 生成吞吐 | `sa0166_run_perf.sh` → `perf/20261218-204409/`（P1/P3；OQ-39 数据 = `newops/20261218-202146/`） |
| 环境回归（Qwen2.5-1.5B 仍三方一致） | `sa0165_run_real.sh` 复跑 → `sa0165-work/real/20261218-204628/`（PASS，记录恒） |

> 净室声明：以上全部来自**黑盒实测**（跑 torch/transformers 看报错/数据/token + maps
> 溯源 + kernel 审计 + gate trace + ctypes 库边界对照 + nvidia-smi/mem_get_info 读数）、
> **公开结构观测**（nm/readelf 只读符号表/NEEDED）、**已安装开源框架源码只读**
> （transformers 5.27 = 开源框架公开代码，非 NVIDIA 专有实现）、**继承自研净室资产**
> （gemm kernel 名 = CUPTI 捕获的设备符号名）。未反编译、未提取官方二进制、未读官方
> NVIDIA 实现、未读转发层代码（src/forward/ 零触达，grep 自检）。compat 构建未改动
> （零源码 diff）；PyTorch venv + 模型目录仅只读；系统官方库目录未触碰；LD_PRELOAD
> 零 venv 替换；HF_HUB_OFFLINE=1 零下载。

---

## 附录：SA-0167 建议

### A.1 本单已备（SA-0167 的起点）

1. **更大真实模型已通**：Qwen3.5-2B（hybrid linear+full attention，全新算子族）on 我方
   全栈——recurrent 路径 token 四方一致 + 零 gate + A1 零官方加载。「独立运行大模型」
   的证据链从 1.5B 延伸到 2B hybrid 架构。
2. **cusolver 缺口精确定位**（132/28/104 + 拦截机制 + 先决实验设计）——OQ-51 决策包。
3. **recurrent 绕行方案 + 等价性论证**——hybrid 模型的可用产品路径候选（OQ-52）。
4. **容量边界修正**（分配器口径；完整 checkpoint FITS + 2736 MiB 余量）——OQ-53。
5. **OQ-39 量化**（host 25×/device 3.4-10.9×）+ GEMM host 计时（≈官方）/吞吐数据
   （decode 平价 / prefill 3.46× / generate 97.5%）——性能优化靶明确。

### A.2 SA-0167 候选序（按价值排）

1. **OQ-51 先决实验**（便宜）：104 存在性 stub（纯追加）→ solve_triangular 是否通 →
   定 chunked-prefill 路线可行性；不通则 recurrent 产品化（OQ-52）升优先。
2. **性能轴**（数据已半备）：batched strided kernel（OQ-54）；GEMM host 开销结论落地
   （P1 数据）；吞吐对标（P3 数据）→ 优化排序。
3. **chat template + 采样扩展**（Qwen3.5 chat_template.jinja 在盘；多 prompt/batch 生成）。
4. **视觉路径**（OQ-55）：qwen3_5 vision / MinerU——conv2d/3d 路由探测（cudnn phase
   入口候选）。
5. **长上下文容量曲线**（KV 随 seq；262144 max_position 的理论/实测边界）。

### A.3 风险排序

① OQ-51 决策（PM/用户；先决实验可 SA 代跑）> ② 性能轴优化排序（数据驱动）>
③ 视觉路径（独立方向）> ④ 其余已实核面无已知缺口。
