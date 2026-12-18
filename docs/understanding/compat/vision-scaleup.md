# docs/understanding/compat/vision-scaleup.md

> **族**：独立基座兼容层（compat）· 视觉语言 scale-up on 我方全栈。**状态**：SA-0168 首稿（2026-12-18）。
> 前置 = `large-model-scaleup.md`（SA-0166：Qwen3.5 五路一致 + conv1d aten 原生 + OQ-55 视觉路径）
> + `real-model-scaleup.md`（SA-0165：真实模型模板 + 三方一致）+ `llm-e2e-ownstack.md`（SA-0164：判据分层）。
> 六段式（目标边界 / 黑盒模型 / 差分验证记录 / 开放问题 / 坑 / 来源），每条结论标来源。
> PM 策展；SA 经 PM 提交发现。**附录 = SA-0169 建议**。

---

## 1. 目标边界

**本单（SA-0168 / T-foundation-vision-scaleup）= 独立基座第十五单 · 视觉语言扩展（新能力）**：
把「独立运行大模型（文本 LLM）」的证据链（Qwen2.5-1.5B 三方一致 + Qwen3.5-2B 五路一致）
扩展到**视觉语言**——MinerU2.5-Pro-2605-1.2B（qwen2_vl 文档 OCR 模型，在盘 2.153 GiB，
零下载）经我方全栈（LD_PRELOAD 双 compat + SDPA 路由 torch kernel + cudnn 禁用）跑通
image → vision tower → 多模态融合 → language model → text 全路径。**结果 = 里程碑**：
三探针（digit/shape/OCR-text）跨栈 token 全一致（digit 四路含 CPU fp32 oracle；OCR
'HELLO' 三路一致 = 我方全栈上的真实视觉语言识别输出）+ 零 gate 命中 + A1 双口径
官方零加载 + kernel 审计零 cudnn（conv 走 aten 原生 + 我方 GEMM/GEMV）+
**零 compat 源码改动**（视觉路径全在既有兼容面内——不需补任何符号）。

- **Stage 1**：合成测试图像（PIL 生成，不下载）+ 文本 prompt → forward + shape +
  A1 双口径（maps + LD_DEBUG）+ kernel 审计（aten conv 零 cudnn + conv 执行体定位）+
  gate trace + 数据对照（官方 cudnn-on/off + CPU fp32 oracle）。
- **Stage 2**：输出质量对照（token 一致）+ 文档 OCR 用例探针（bounded：模型推理层
  'HELLO' 文字图 → 模型输出 'HELLO'；非全 MinerU 应用 pipeline）。
- **Stage 3**：视觉域 gap 清单（= SA-0169 输入）+ 全 MinerU 应用路径评估（§2.5）。

**不做**（bounded）：cudnn 实现（conv 走 aten 原生；cudnn-on 配置仅作对照/边界数据）；
全 MinerU 应用 pipeline（mineru-vl-utils 不在 venv + 不下载红线 → §2.5 评估 = SA-0169/
用户决策）；torchvision 安装（不下载红线；手动组装 workaround 已证可行）；视频路径
（同 torchvision 依赖）；qwen3_5 vision tower（另一资产，OQ-55 剩余）；性能优化
（视觉 prefill wall 未计时 = OQ-57 候选）。

**红线遵守**（任务书 §二）：净室 §2（官方符号名/签名 = 公开头 + 黑盒对照；transformers
5.27 modeling/processing 源码 = 开源框架公开代码只读；继承自研 kernel = 净室资产）；
决策 3 绿地（零 forward/OPENCUDA_FORWARD/转发体 host/官方句柄耦合；对照官方 = TEST-ONLY；
grep 自检在案）；不碰系统官方库；不做 venv 文件级替换（LD_PRELOAD 零 venv 改动，
venv + 模型目录均只读）；不实现 cudnn；不下载（HF_HUB_OFFLINE=1 + local_files_only +
测试图像 PIL 合成）；**零 compat/ocrt/src 源码改动**（git status 实证：全部 = 新增
tests/ 探针 + 文档；compat 双库重建 = 确定性重建，cudart md5 `01d2ccba…` 记录恒 +
cublas 对 md5 `0bb2c2fb…`/`a122c418…` = SA-0167 记录恒）；dlsym 纪律（本单零新 dlsym）；
GPU 跑前 nvidia-smi（串行，电池内建 idle check）；不自行 commit/push。

---

## 2. 黑盒模型

### 2.1 MinerU2.5-Pro-2605-1.2B 架构 on 我方全栈（本单实证）

transformers 5.27 分发（全部实测/只读源码核对/probe-first）：

```
Qwen2VLForConditionalGeneration（qwen2_vl，1.156B = language 494M + visual 662M）
→ 路径                                                            → 本单实证状态
────────────────────────────────────────────────────────────────────────────────────
PatchEmbed Conv3d(3,1280,k=(2,14,14),s=(2,14,14),bias=False)     → aten::slow_conv_dilated3d → ✅ 原生
   （全模型唯一 conv；SA-0166 只证 conv1d-depthwise）                （cudnn off；stride==kernel    非 cudnn！
                                                                      bf16 几何 = 逐 patch          执行体定位：
                                                                      vol2col+GEMV 分解 ×256，     vol2col_kernel(torch 原生)
                                                                      §2.2 观测）                   + gemv_col_bf16_f32acc(我方)
VisionAttention ×32（axial RoPE + SDPA，head_dim 80）             → flash SDPA bf16              → ✅ flash 路由
                                                                        （<96,128,64> traits ×32/   （r8 + W1 审计）
                                                                        pass；SA-0162 属性门）
VisionMlp quick_gelu（sigmoid×1.702x elementwise）×32             → aten elementwise             → ✅ 真跑（sigmoid×32
                                                                        （零新符号）                  在列）
PatchMerger（LayerNorm 5120 + Linear/GELU/Linear → 896）          → aten layer_norm/GELU +       → ✅ 真跑（layer_norm×65
                                                                        我方 cublas GEMM            =32×2+1；GeluKernel×1）
文本塔 ×24（M-RoPE [8,12,12] + RMSNorm + GQA 14/2 + SiLU）        → SA-0165/0166 已证族          → ✅ 真跑（Qwen2 同族）
   + lm_head（tied，vocab 151936）                                → 我方 cublas GemmEx/GEMV      → ✅（gemm×298/
                                                                                                    gemv_row×2536 在列）
M-RoPE get_rope_index（3D position_ids 算术）                     → aten index/cat/arange（CPU   → ✅ 真跑（零 gate）
                                                                        侧为主 + GPU elementwise）
图像预处理（Qwen2VLImageProcessorPil：resize/rescale/normalize/   → CPU（PIL/numpy/torch-CPU）   → ✅ 真跑（GPU 无关；
patchify，224²→grid[1,16,16]→256 patches→64 img tokens）                                                        GAP-V1 workaround 见 §2.2）
```

**关键架构事实**（config 实核 + shard header 只读 + 运行日志）：
- shard 2.153 GiB = visual 1.233（57.3%，391 张量）+ language 0.920（42.7%，290 张量）；
  **视觉塔占大头**（文档 OCR 模型特性）。键前缀 = `visual.*` + `model.*`（≠ qwen3_5 的
  `model.language_model.*` 族——写分组前先读 shard 键，§5 坑 3）。
- 加载 footprint：**2212.9 MiB allocated / 4686 MiB device_free（双栈逐位同** = 栈无关；
  分配器口径，SA-0166 坑 3 纪律）——8GB 卡 FITS 富余。
- 模型行为 = MinerU 多任务文档解析：通用 chat prompt 下按训练分布回应——digit 图 →
  布局分类 `<|class_start|>text_image<|class_end|>`；文字图 → **OCR 输出 'HELLO'**；
  形状图 → LaTeX `\[\square\]`。任务定向 prompt 属应用层（mineru-vl-utils，§2.5）。
- generation_config 默认 do_sample=true/temp 0.01——探针显式 `do_sample=False`（greedy
  确定性，沿 SA-0165/0166 纪律）。
- generate() 5.27 多模态编排：mm_encoder_outputs 机制（视觉塔 prefill 一次，decode 步
  复用——W1 flash×32 = 单 pass 实证；generation/utils.py 只读核对）。

### 2.2 视觉域新 gap + 观测（SA-0169 输入，逐个记录）

**GAP-V1（框架加载面，torchvision 缺失；已 workaround）**：
- 现象①：`AutoProcessor.from_pretrained` → ImportError（Qwen2VLVideoProcessor requires
  torchvision——venv 无；不下载红线禁装）。
- 现象②：直构 `Qwen2VLProcessor(image_proc, tok)` 也败——ProcessorMixin 类检查触
  `VIDEO_PROCESSOR_MAPPING` lazy 属性 → AttributeError（同一缺失的另一形态）。
- **workaround（公开组件 + 框架自己文档化的规则，零 venv 改动）**：手动组装输入 =
  AutoImageProcessor（PIL 后端，无 torchvision 依赖）+ AutoTokenizer + 处理器自带的
  展开规则（processing_qwen2_vl.py `replace_image_token`：
  `n_image_tokens = prod(image_grid_thw) // merge_size²`）+ mm_token_type_ids 构造
  （见 GAP-V2）。展开错误 → 模型 merge 步响亮 shape error = 自校验。
- **实证**：四路 token 一致（§3）——workaround 输入与规范路径语义等价。
- 永久修法 = 装 torchvision（PM 决策，涉下载红线）；现状非阻塞。

**GAP-V2（框架 API 契约，5.27 新强制项；已 workaround）**：
- 现象：多模态数据 + `mm_token_type_ids=None` → `compute_3d_position_ids` raise
  ValueError（M-RoPE 需要逐 token 模态标识；processor  normally 随 input_ids 返回）。
- workaround：按处理器自己文档化规则构造（processing_utils.py
  `create_mm_token_type_ids`：0=text / 1=member(image_token_ids) / 2=video / 3=audio；
  图像单模态 = zeros + 展开 pad 段置 1）。实证同上。

**GAP-V3（告警噪音，实证非问题）**：加载告警「Unrecognized keys in rope_parameters:
{'mrope_section'}」——实测 **mrope_section [8,12,12] 存活**于 config.rope_parameters
（sa0168_probe_rope_config.py）；告警 = 5.27 校验白名单噪音，M-RoPE 用模型自己声明的
section（modeling 读 `.get("mrope_section", [16,24,24])` 不会触默认值）。无需行动。

**compat 层 gap = 零（本单头条）**：gate trace 零命中（r7）+ 零 symbol error + 零新增
符号需求——视觉路径全链（conv3d 原生 + vol2col + 我方 GEMM/GEMV + flash SDPA +
M-RoPE + LayerNorm + quick_gelu + merger + 多模态 merge）全在既有兼容面内。
**不改 compat/ocrt 一行源码即通**（任务书「补符号沿 SA-0163/0167 模式」条款未触发）。

**观测（非 gap，黑盒记录）**：
- **conv3d stride==kernel bf16 几何的 torch 内部分解**：单 conv 调用（aten op
  `slow_conv_dilated3d` ×1）→ 设备侧 `vol2col_kernel`（torch 原生 im2col）×256 +
  `gemv_col_bf16_f32acc`（**我方 cublas GEMV**，soname 拦截生效）×256 = 逐 patch
  (im2col + GEMV) 分解（256 = patch 数；W1 隔离实证）。fp32 几何同路径走
  `gemm_sgemm_fp32`（我方）。generic 形状（stride=1）fallback 亦走 cublas GEMM
  （plain = 官方 gemmSN_NN_kernel / FULL = 我方 gemm——微探针双栈对照）。
  正确性：fp32 vs CPU err 3.5e-6（微探针）；模型级四路 token 一致。
- **digest 分歧（r5 official-cudnnoff vs r6 FULL-cudnnoff，同 conv 算法）**：
  bf16 累加序噪声（我方 GEMM/GEMV vs 官方 kernel）在 32 层视觉塔 + 24 层文本塔的
  长链上未被子集吸收 → R1 logits digest 异（r4≠r5≠r6 三值）。**token 全一致 +
  零 NEAR-TIE**（预测高置信，翻转未发生）——容差层是 gate，digest = bonus 指标
  （SA-0165 坑 6 家族：bf16 逐位同是预期不是可疑；此处逐位异也是预期不是问题）。
- **cudnn-on under FULL compat**：conv 走 venv cudnn xmma kernel（结构驻留库成为
  executor——L3 边界数据；零 cudnn 目标配置 = cudnn off，本单主口径）。
- **profiler 目录噪音**：kineto 把 runtime/driver 事件（cuLaunchKernel ×17585、
  Buffer Flush、Lazy Function Loading、detach）混入设备 kernel 目录——cosmetic；
  聚焦探针已加排除列（§5 坑 5）。

### 2.3 conv 执行体定位（kernel 审计的「谁计算了结果」闭合）

**W1（视觉塔单 pass 隔离，FULL compat，cudnn off）**——`sa0168_audit_vision_conv.py`：

| 组件 | aten op / 设备 kernel | 计数分解（自洽核对） |
|------|----------------------|----------------------|
| PatchEmbed conv | `aten::slow_conv_dilated3d` ×1 → `vol2col_kernel`×256 + `gemv_col_bf16_f32acc`×256 | 256 = patch 数（逐 patch im2col+GEMV） |
| 塔 GEMM | `gemm_bf16_f32acc` ×130 | 32 blocks ×4（qkv/proj/fc1/fc2）+ merger 2 |
| 塔 attention | `pytorch_flash::flash_fwd_kernel<96,128,64,4,bf16>` ×32 | 32 blocks ×1 pass（head_dim 80→96 tile） |
| quick_gelu | `sigmoid_kernel` ×32 | 32 blocks ×1 |
| LayerNorm | `vectorized_layer_norm_kernel` ×65 | 32×2 + merger ln_q 1 |
| merger GELU | `GeluCUDAKernelImpl` ×1 | ×1 |
| cudnn 签名 | **NONE** | 零 cudnn kernel |

**W2（全 prefill）= W1 + 文本塔**：`gemm_bf16_f32acc` 130→299（+169 = 24 层×7 +
lm_head 1）+ 文本 flash/RMSNorm elementwise 族——分解逐位自洽。
**r8（generate 全程，97 设备 kernel 全目录零截断）**：文本 decode flash
`<64,128,128>`×360（15 步×24 层）+ prefill ×24（causal 两 instantiation 分列）+
`gemv_row_bf16_f32acc`×2536 + `gemv_col`×256（conv）+ `gemm`×298 + KV-cache
CatArrayBatchedCopy×816（16×24×2+48 自洽）——**零 cudnn 签名**。

### 2.4 判据分层（沿 SA-0164/0165/0166 §2.5，本单更新）

| 层 | 判据 | 本单结果 |
|----|------|----------|
| L1 计算路径 | qwen2_vl 视觉语言全链经我方栈 | ✅ 三探针跨栈 token 一致（digit 四路含 CPU oracle；OCR 'HELLO' 三路；shape 两路）+ kernel 审计正面目录（§2.3）+ 数据正确性（conv 微探针 fp32 err 3.5e-6 + 模型级 token） |
| L2 可去重库驻留 | 官方 cublas 族 + cudart 零映射 | ✅ 零加载（r6 maps 自校验 assert + LD_DEBUG trying-file 级零命中） |
| L3 不可去重库驻留 | cudnn | ⚠ mapped（DT_NEEDED 结构，init 行在 loader log）but never executor（cudnn off + 审计零 cudnn 签名 + conv 走 aten 原生）；cudnn-on 对照 = executor-when-on 边界数据 |
| L3' 按需 dlopen 族 | cusolver/cusparse | 本单视觉路径零触达（r6 maps：cusolver 未映；cusparse 结构驻留未 executor） |

### 2.5 全 MinerU 应用路径评估（SA-0169 / 用户决策输入）

**MinerU 完整应用**（模型卡 README 只读）= `mineru-vl-utils` 包
（`MinerUClient.two_step_extract`：布局检测 prompt → block 切分 → 逐 block 识别
（text/formula/table）→ JSON → `json2md` Markdown）+（可选）vLLM 引擎（生产 2.12 fps
/A100）+ PDF 渲染器。**三件均不在 venv；不下载红线 → 本单 bounded 在模型推理层**
（任务书口径：「验证视觉语言能力的正确性，非全 MinerU 应用 pipeline」）。

**我方栈已覆盖 vs 应用层还需**：
- ✅ **已覆盖（本单实证）**：模型推理层——image+text → 视觉塔 → 融合 → generate，
  token 级跨栈一致。应用层的每次模型调用 = 本单已证的同一 forward/generate 面。
- ⬜ 应用层增量（均 CPU 侧编排，无新 GPU 符号面）：① 任务 prompt 工程（布局检测/
  文字识别/公式/表格的精确 prompt 串——来源 = mineru-vl-utils 公开源码或模型卡；
  ❌ 不猜）；② 两步编排 + block 切分 + JSON 解析 + json2md；③ 多页循环（每页 =
  一次本单已证推理）；④ PDF→页图渲染（pypdfium2 类）。
- ⬜ 性能轴（多页吞吐相关）：prefill GEMM 效率（SA-0167 RC-1~6 链）+ 视觉 conv
  逐 patch GEMV host 成本（256 launch/pass × ~µs 级/次）+ 视觉 prefill wall
  （本单未计时 = OQ-57）。

**选项（PM/用户）**：(a) 授权装 mineru-vl-utils（涉下载红线豁免）→ 全应用 E2E on
我方栈；(b) 依公开源重建两步 prompt（需精确串来源，禁猜）→ bounded 应用探针；
(c) 维持现状（模型推理层已证 = 基座能力主张已闭合）。**SA 建议**：(c) 已满足基座
验收；(a) 为产品级目标时的下一步（决策在 PM/用户）。

---

## 3. 差分验证记录

**环境**（2026-12-18，与前十四单同机）：WSL2 Ubuntu-24.04.5 · RTX 4070 Laptop（sm_89，
8188 MiB，桌面常驻 ~2764 MiB，跑前 nvidia-smi 实证空闲 + 电池内建 idle check）·
驱动 617.14 · PyTorch 2.14.1+cu130 · transformers 5.27.0（venv 只读）。
compat = 重建件（零源码改动）：libcudart `01d2ccba931d60481b2357c9bc5df0f0`（记录恒）+
libcublas `0bb2c2fbc327179482ded259e578b1de` / libcublasLt
`a122c41856d0d78a2dc4b02b9b900d53`（= SA-0167 记录恒——确定性重建交叉验证）。
**模型**（只读）：`/home/lucy/phase23/models/MinerU2.5-Pro-2605-1.2B/`（2.153 GiB）。
**复跑**：`bash src/foundation/tests/sa0168_run_vision.sh`（主电池 r1-r14）+
`bash src/foundation/tests/sa0168_run_conv_audit.sh`（conv 执行体定位）+
`bash src/foundation/tests/sa0168_run_a1_lddebug.sh`（A1 口径 b）+
`bash src/foundation/tests/sa0168_run_conv3d_probe.sh`（conv 微探针）+
`bash src/foundation/tests/sa0165_run_real.sh`（环境回归）。
**日志**：`$HOME/sa0168-work/{vision,smoke,probe,convaudit,a1}/<ts>/`（仓库外）：
电池 `vision/20261218-215312` · 冒烟 `smoke/20261218-215256` · conv 微探针
`probe/20261218-214719` · conv 审计 `convaudit/20261218-215724` · A1 `a1/20261218-215822` ·
SA-0165 回归 `sa0165-work/real/20261218-215900`。

**主电池（r1-r14，VERDICT: SA0168-VISION BATTERY COMPLETE，全 14 run rc=0）**：

| 运行 | 结果 | 覆盖 |
|------|------|------|
| r1 stats | visual 1.233 GiB (57.3%) + language 0.920 (42.7%) = 2.153 | 权重预算（header 只读） |
| r2/r3 load 官方/FULL | **双双 FITS**（2212.9 MiB allocated / 4686 free，逐位同） | 容量边界（分配器口径） |
| r4 官方 cudnn-on | digit tokens `[27,91,1040,4906,…]` = 规范基线 | 对照（cudnn executor 允许） |
| r5 官方 cudnn-off | == r4 逐 token | 同算法族基线（conv 原生） |
| **r6 FULL cudnn-off** | **== r4/r5 逐 token** + A1 零官方 + 我方栈/驱动在列 | **里程碑：视觉语言 on 我方全栈** |
| r7 FULL + gate trace | **零 GATE 命中** | 视觉域新算子族全covered |
| r8 FULL + kernel 审计 | 97 设备 kernel 全目录，**零 cudnn 签名**（§2.3 分解） | 谁计算了结果 |
| r9 CPU fp32 oracle | == r4/r5/r6 逐 token | **digit 四路一致** |
| **r10/r11/r12 OCR 探针** | **'HELLO' 三路一致**（FULL/官方/CPU） | **Stage 2：我方全栈上的真实 OCR 输出** |
| r13/r14 shape 探针 | `\[\square\]` 两路一致 | 能力广度（形状→LaTeX） |
| R1 digest | r4≠r5≠r6（bf16 累加序；零 NEAR-TIE；token 全一致） | 诚实记录（§2.2 观测） |

**conv 微探针（`probe/20261218-214719`）**：patch-embed 几何 fp32/bf16 × cudnn
on/off × plain/FULL 四栈位——on→cudnn xmma（双栈同）；off→`slow_conv_dilated3d`
原生零 cudnn 签名，fp32 vs CPU err：plain 3.9e-6 / FULL 3.5e-6；bf16 err 8.9e-3/9.2e-3
（= bf16 精度界，与 cudnn-on 同量级）。generic 形状（stride=1）off→fallback GEMM：
plain = 官方 `gemmSN_NN_kernel` / FULL = **我方 `gemm_sgemm_fp32`**（拦截生效实证）。

**conv 执行体定位（`convaudit/20261218-215724`）**：W1/W2 目录 = §2.3 表。

**A1 双口径**：maps（r6 自校验 assert：官方 cublas/cublasLt/cudart 全 False + 我方
cudart/cublas/驱动 True + cudnn mapped/executor-off 报告制）+ LD_DEBUG
（`a1/20261218-215822`：官方 cublas/cudart 路径 **trying-file 级零命中** + cudnn
结构 init 行 + 我方三库 init 阳性 + 同 run workload token == 记录值）。**PASS**。

**回归**：本单**零 compat/ocrt 源码改动**（git status 实证只增不改；重建 md5 = 记录恒）
→ 任务书「若改 compat」回归条款不触发；**环境回归仍跑**（SA-0166 先例，重建件在
文本 LLM 路径复证）：`sa0165_run_real.sh` → **BATTERY PASS**——REAL tokens
`[[12095,13,576,6722,315,15344],[220,17,198,59,2533,4416]]` = 记录恒 + R1 digest
官方==FULL 逐位同 + 零 gate + A1 干净（`sa0165-work/real/20261218-215900`）。

**迭代史**（爱迪生记录，失败也是数据）：
- **GAP-V1/V2 在官方侧冒烟暴露**（SA-0164 坑 3/纪律「官方侧先冒烟」两次拦截）：
  torchvision 缺失（AutoProcessor + 直构双形态）+ mm_token_type_ids 强制——都在
  写电池前/官方 run 即捕获，compat 电池零污染。
- **conv3d 微探针 v1 全 EXC**（x 未 .cuda()——device mismatch）：官方侧冒烟捕获，
  修复后四栈位全过。探针 bug 零污染基座信号（SA-0165 坑 8 家族复发）。
- **stats 分组 v1 全落 other**（键前缀猜错：qwen2_vl = `visual.*`/`model.*` 而非
  qwen3_5 族前缀）：先读 shard 键结构（sa0168_probe_shard_keys.py）再修分组。
- **审计目录「conv 缺失」虚惊**：微探针 kernel 过滤子串含 "gemm" 不含 "gemv" →
  GEMV 执行体不可见；模型级全目录 + 聚焦探针（W1/W2）定位 vol2col+gemv_col ×256
  逐 patch 分解。「审计输出形态本身是被测物」（SA-0166 坑 5 家族）。

---

## 4. 开放问题

- **OQ-56（新，PM/用户决策）**：全 MinerU 应用路径——(a) 授权装 mineru-vl-utils
  （下载红线豁免）→ 全应用 E2E；(b) 依公开源重建两步 prompt → bounded 应用探针；
  (c) 维持模型推理层（基座能力主张已闭合）。§2.5 评估包。
- **OQ-57（新）**：视觉路径性能轴——视觉 prefill wall（本单未计时）+ conv 逐 patch
  GEMV ×256 launch host 成本 + 多页吞吐（= 应用级）与 SA-0167 prefill GEMM 效率
  链（RC-1~6）的叠加。bounded 测量 = SA-0169 候选。
- **OQ-55 部分关闭（SA-0166 遗留）**：MinerU qwen2_vl 视觉路径 = **本单已证**
  （conv3d 原生 + 全链 token 一致）；**qwen3_5 vision tower 仍未测**（297 视觉张量
  在盘，同探针模式可复用 = SA-0169 候选）。
- **GAP-V1 永久修法**：torchvision 安装（PM 决策，下载红线）；现状 workaround
  已证可行非阻塞。视频路径同依赖（未测）。
- **OQ-51/52/53/54（沿 SA-0166/0167，不变）**：cusolver 共存面 / recurrent 产品化 /
  WSL 显存记账口径 / batched strided（SA-0167 已关 host 轴，device 轴留）。
- **OQ-48/49/50/43/38-42/44-46（沿前单，不变）**。

---

## 5. 坑（最贵的知识）

1. **PowerShell 吃 `$`/多行/引号（坑④家族 ×3 复发）**：内联 wsl 命令含 `$L`/
   `$(...)`/多行 `python -c` 即碎（本单三次：conv3d preload 内联、evidence grep
   `$L`、shard 键探查 `python -c`）；一律脚本文件化。纪律不变。
2. **探针 device-mismatch（x 未 .cuda()）官方侧冒烟捕获**：conv3d 微探针 v1 六例
   全 EXC（Input type CPU vs weight CUDA）——修复一行。教训沿 SA-0165 坑 8：
   **探针先过官方侧/最小面冒烟**，compat 电池零污染。
3. **state_dict 键前缀族间不同**：qwen3_5 = `model.language_model.*`/`model.visual.*`/
   `mtp.*`；qwen2_vl = `model.*`（语言）/`visual.*`（塔）。写预算分组前先读 shard
   键结构（一个 20 行探针的事）。教训：**模型族资产的结构假设要先实证再写代码**。
4. **kernel 目录过滤子串漏 "gemv"**（g-e-m-v ≠ "gemm"）：微探针过滤表含 "gemm"
   → conv 的 GEMV 执行体不可见 → 「conv 缺失」虚惊。修 = 全目录打印（零截断）+
   聚焦探针（W1 单 pass 隔离）。教训：**审计的过滤器本身是被测物**——宁可全打
   再筛，不要先筛再打（SA-0166 坑 5「审计输出形态」家族 ×2）。
5. **profiler 目录混入 runtime/driver 事件**：cuLaunchKernel/Buffer Flush/Lazy
   Function Loading/detach 进了 DEVK 集（非 kernel）——cosmetic 噪音；聚焦探针
   加排除列。计数类证据要用分解自洽核对（gemm 130=32×4+2 / flash 32=32 blocks×1 /
   layer_norm 65=32×2+1 / cat 816=16×24×2+48——本单全对上）。
6. **torchvision 缺失的双形态**：AutoProcessor 解析 = ImportError（响亮）；直构
   Processor = AttributeError（lazy mapping 内部，晦涩）。同一缺失两种死法——
   **API 面探针要试「正常路径 + 绕过路径」两者**（SA-0165 坑 7「先探已安装版本
   API 面」扩展：还要探「最小依赖面」）。
7. **bf16 digest 逐位异在深链上是预期**：32 层视觉塔 + 24 层文本塔的长累加链上，
   我方 vs 官方 GEMM 累加序噪声未被 bf16 宽舍入全部吸收（r5≠r6 digest）——与
   SA-0165/0166 文本路径「digest 逐位同」不同结果、同原理。判据 = token + 容差层；
   digest 恒/bonus 非判据（SA-0165 坑 6 家族，双向适用）。

---

## 6. 来源

| 结论 | 来源 |
|------|------|
| 模型架构/权重预算/键结构 | `sa0168_probe_vision_api.py`（meta 构建对象图 + conv 清点）+ `sa0168_probe_shard_keys.py`（header 只读）+ config.json/preprocessor_config.json/README.md 只读 |
| GAP-V1（torchvision 双形态）+ GAP-V2（mm_token_type_ids）+ workaround | 官方侧冒烟 EXC/ValueError 实录（smoke 前）+ processing_qwen2_vl.py `replace_image_token` + processing_utils.py `create_mm_token_type_ids` 只读（公开框架源码） |
| mrope_section 存活（告警=噪音） | `sa0168_probe_rope_config.py`（config 加载实探） |
| conv3d 路由四栈位 + 数据正确性 | `sa0168_probe_conv3d.py` → `probe/20261218-214719`（kernel 名 + err + 双栈） |
| conv 执行体定位（vol2col+gemv_col ×256 逐 patch） | `sa0168_audit_vision_conv.py` → `convaudit/20261218-215724`（W1/W2 全目录 + 计数分解） |
| 三探针跨栈 token 一致 + FITS + 零 gate + 审计零 cudnn + A1 | 主电池 `vision/20261218-215312`（r1-r14，VERDICT 行）|
| A1 口径 b（loader log 零官方 + 我方 init 阳性） | `sa0168_run_a1_lddebug.sh` → `a1/20261218-215822`（PASS） |
| 环境回归（文本 LLM 路径复证） | `sa0165_run_real.sh` → `sa0165-work/real/20261218-215900`（BATTERY PASS，记录恒） |
| compat 零改动 + 重建确定性 | git status（只增不改）+ 双构建脚本红线 PASS + md5 = SA-0167/记录恒 |
| 全 MinerU 应用路径评估 | 模型卡 README 只读（mineru-vl-utils/vLLM/PDF 渲染三件不在 venv）+ venv site-packages 实查（只读） |

> 净室声明：以上全部来自**黑盒实测**（跑 torch/transformers 看报错/数据/token + maps/
> LD_DEBUG 溯源 + kernel 审计 + gate trace + nvidia-smi/mem_get_info 读数）、**公开结构
> 观测**（safetensors header 只读解析）、**已安装开源框架源码只读**（transformers 5.27
> = 开源框架公开代码，非 NVIDIA 专有实现）、**继承自研净室资产**（gemm/gemv kernel 名
> = profiler 捕获的设备符号名）。未反编译、未提取官方二进制、未读官方 NVIDIA 实现、
> 未读转发层代码（src/forward/ 零触达，grep 自检）。compat 构建零源码改动（重建 md5
> 恒）；PyTorch venv + 模型目录仅只读；系统官方库目录未触碰；LD_PRELOAD 零 venv 替换；
> HF_HUB_OFFLINE=1 零下载；测试图像 PIL 合成。

---

## 附录：SA-0169 建议

### A.1 本单已备（SA-0169 的起点）

1. **视觉语言已通**：MinerU qwen2_vl（1.156B，视觉塔 57.3% 权重）on 我方全栈——
   三探针跨栈 token 一致（含 CPU fp32 oracle 四路）+ 真实 OCR 输出 'HELLO' +
   形状识别 `\square` + 零 gate + A1 双口径 + kernel 审计零 cudnn。「独立运行大模型」
   的证据链从文本 LLM 扩展到**视觉语言**。
2. **conv 执行体定位闭合**：conv3d patch-embed = aten 原生（vol2col torch 原生 +
   GEMV/GEMM 我方，soname 拦截生效）——SA-0166 conv1d 结论扩展到 conv3d；OQ-55
   MinerU 部分关闭。
3. **零 compat 改动即通**：视觉域新算子族（conv3d/vol2col/axial RoPE/M-RoPE/
   quick_gelu/merger/LayerNorm/多模态 merge）全在既有兼容面——基座覆盖面比预期宽。
4. **框架加载面 gap 包**（GAP-V1/V2/V3 + workaround 实证）——应用层工作的输入。
5. **全应用路径评估**（§2.5）：已覆盖 vs 增量清单 + 三选项决策包。

### A.2 SA-0169 候选序（按价值排）

1. **OQ-56 决策**（PM/用户，一行）：全 MinerU 应用路径 (a)/(b)/(c)——(a) 需下载
   豁免 + mineru-vl-utils；(b) 需公开 prompt 源；(c) 零行动。
2. **视觉性能轴**（OQ-57，bounded 测量）：视觉 prefill wall + conv 逐 patch GEMV
   host 成本 + 与 SA-0167 prefill GEMM 链的叠加（多页吞吐 = 应用级价值）。
3. **qwen3_5 vision tower**（OQ-55 剩余）：297 视觉张量在盘；本单探针模式
   （API probe → 手动组装 → 电池）可直接复用——成本低。
4. **文本 LLM 收尾**（SA-0166/0167 遗留）：chat template + 采样扩展 + 长上下文
   容量曲线。
5. **cudnn phase**（独立大单，沿 SA-0164 A.2）：本单 L3 边界数据已备
   （executor-when-on 微探针 + 结构驻留判据）。

### A.3 风险排序

① OQ-56 PM/用户决策（阻塞应用级主张，非基座缺口）> ② 视觉性能轴（数据驱动，
测量便宜）> ③ qwen3_5 vision（模式已备，成本低）> ④ 文本收尾 > ⑤ cudnn phase
（独立方向）。**基座视觉语言能力无已知缺口**（零 gate + 零符号缺失 + 数据四路一致）。
