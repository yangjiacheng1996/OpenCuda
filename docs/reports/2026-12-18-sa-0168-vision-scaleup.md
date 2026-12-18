# SA-0168 报告 · T-foundation-vision-scaleup · 视觉语言 scale-up（MinerU qwen2_vl）

> **日期**：2026-12-18 · **分支**：`13_0`（开工 `git branch --show-current` 实证）· **SA**：SA-0168
> **任务书**：`docs/agents/taskbooks/SA-0168.md` · **理解文档**：`docs/understanding/compat/vision-scaleup.md`
> **治理**：不自行 commit/push；PM 独立复跑核验后落盘。本报告 = 交付说明主体（全文发回会话）。

---

## 0. 一句话结论

**视觉语言 MinerU qwen2_vl on 我方全栈已通（里程碑）**：MinerU2.5-Pro-2605-1.2B
（1.156B，视觉塔占权重 57.3%）经 LD_PRELOAD 双 compat + cudnn 禁用跑通
image → vision tower（Conv3d patch-embed **aten 原生**，SA-0166 conv1d 结论扩展到
conv3d）→ 多模态融合 → 文本塔 → generate——**三探针跨栈 token 全一致**（digit 四路：
官方 cudnn-on/off + FULL + CPU fp32 oracle；OCR 文字图 **'HELLO' 三路一致** = 我方全栈
上的真实视觉语言识别输出；形状图 `\[\square\]` 两路一致）+ **零 gate 命中** +
**A1 双口径**（maps 自校验 + LD_DEBUG trying-file 级零官方）+ **kernel 审计零 cudnn**
（97 设备 kernel 全目录：我方 gemm×298/gemv×2792 + torch 原生 vol2col×256 + flash
SDPA×416 + conv 执行体定位闭合）+ **零 compat 源码改动**（视觉域新算子族全在既有
兼容面——不需补任何符号；重建件 md5 = 记录恒）。**视觉域 gap = 框架加载面两项**
（GAP-V1 torchvision 缺失双形态 / GAP-V2 mm_token_type_ids 强制）——均已按公开框架
文档化规则 workaround 并实证等价，**= SA-0169 输入**；全 MinerU 应用路径评估 = 三选项
决策包（OQ-56，PM/用户）。**环境回归全绿**（SA-0165 三方记录恒复证；compat 零改动
→ 任务书回归条款不触发，环境回归仍跑）。

---

## 1. 环境与产物（md5）

- WSL2 Ubuntu-24.04.5 · RTX 4070 Laptop（sm_89，8188 MiB，桌面常驻 ~2764 MiB；
  跑前 nvidia-smi 实证空闲 + 电池/runner 内建 idle check，全程串行）· 驱动 617.14 ·
  PyTorch 2.14.1+cu130 · transformers 5.27.0（venv 只读零改动）。
- compat 产物（**本单零源码改动**；重建 = 确定性验证）：

| 产物 | md5 | 状态 |
|------|-----|------|
| libocrt_compat.so（libcudart 106 符号） | `01d2ccba931d60481b2357c9bc5df0f0` | = 记录恒 |
| libcublas.so.13（58 导出） | `0bb2c2fbc327179482ded259e578b1de` | = SA-0167 记录恒 |
| libcublasLt.so.13（21 导出） | `a122c41856d0d78a2dc4b02b9b900d53` | = SA-0167 记录恒 |

- 模型资产（只读，零下载，HF_HUB_OFFLINE=1）：MinerU2.5-Pro-2605-1.2B
  `/home/lucy/phase23/models/MinerU2.5-Pro-2605-1.2B/`（shard 2.153 GiB =
  visual 1.233 + language 0.920；681 张量 = `visual.*` 391 + `model.*` 290）。
- 测试图像 = **PIL 合成**（digit '7' / 蓝方块 / 'HELLO' 文字图，224×224，确定性；
  零下载）。
- 本单新增（`src/foundation/tests/`，git status 实证**只增不改**）：
  `sa0168_vision_scaleup.py`（主探针）+ `sa0168_run_vision.sh`（主电池 r1-r14）+
  `sa0168_probe_vision_api.py` / `sa0168_probe_rope_config.py` / `sa0168_probe_shard_keys.py`
  / `sa0168_probe_conv3d.py` + `sa0168_run_conv3d_probe.sh` / `sa0168_smoke_full.sh` /
  `sa0168_audit_vision_conv.py` + `sa0168_run_conv_audit.sh` / `sa0168_run_a1_lddebug.sh` /
  `sa0168_extract_evidence.sh` / `sa0168_dump_audit.sh`；文档 2 件（理解文档 + 本报告）。
  **src/ 现有/转发层/CMakeLists/carriers/SA-0154~0167 既有逻辑/src/kernels/ 零触达**
  （`.harness/` 与工作树内另一 docs 文件的既有改动非本单所触，留 PM）。

## 2. Stage 1：MinerU qwen2_vl 视觉语言推理 on 我方全栈

### 2.1 probe-first（官方侧冒烟先行，两次拦截）

- **API 面探针**（`sa0168_probe_vision_api.py`）：Qwen2VLImageProcessorPil +
  Qwen2Tokenizer 可用；224² 图 → grid [1,16,16] → 256 patches → 64 image tokens；
  pixel_values (256,1176) fp32；模型 1.156B = language 494M + visual 662M；
  **全模型唯一 conv = Conv3d(3,1280,k=(2,14,14),s=(2,14,14))**；forward kwargs 面
  （含 `mm_token_type_ids`）实探。
- **GAP-V1 捕获**：`AutoProcessor.from_pretrained` → ImportError（Qwen2VLVideoProcessor
  需 torchvision，venv 无 + 不下载红线）；直构 `Qwen2VLProcessor` 亦败（ProcessorMixin
  类检查触 `VIDEO_PROCESSOR_MAPPING` lazy 属性 → AttributeError）。**Workaround** =
  手动组装（AutoImageProcessor + AutoTokenizer + 处理器自己文档化的展开规则
  `prod(grid_thw)//merge_size²`，processing_qwen2_vl.py 只读核对；错误展开 → 模型
  merge 步响亮 shape error = 自校验）。
- **GAP-V2 捕获**（官方冒烟 ValueError）：5.27 M-RoPE 强制 `mm_token_type_ids`
  （0=text/1=image/2=video/3=audio，processing_utils.py `create_mm_token_type_ids`
  只读）——按同一规则构造，实证等价（四路 token 一致）。
- **GAP-V3 排除**：rope_scaling 告警（mrope_section "unrecognized"）= 校验噪音——
  实探 **[8,12,12] 存活**（`sa0168_probe_rope_config.py`）。
- **conv3d 微探针**（`sa0168_probe_conv3d.py`，四栈位）：cudnn on → xmma kernel
  （双栈同）；**off → `aten::slow_conv_dilated3d` 原生零 cudnn**，fp32 vs CPU err
  plain 3.9e-6 / FULL 3.5e-6，bf16 8.9e-3/9.2e-3（= bf16 精度界）；generic 形状
  fallback GEMM：plain = 官方 gemmSN_NN_kernel / **FULL = 我方 gemm_sgemm_fp32**
  （soname 拦截生效）。

### 2.2 主电池（r1-r14，`vision/20261218-215312`，全 rc=0）

| 判据 | 结果 |
|------|------|
| 加载（r2/r3 双栈） | **FITS**：2212.9 MiB allocated / 4686 free（**逐位同** = 栈无关；分配器口径） |
| **digit 四路 token** | r4 官方 cudnn-on == r5 官方 cudnn-off == **r6 FULL** == r9 CPU fp32：`[27,91,1040,4906,91,29,1318,4954,27,91,1040,6213,91,397,27,91]` |
| **OCR 探针三路** | r10 FULL == r11 官方 == r12 CPU：`[50712,1593,151645]` = **'HELLO'**（我方全栈上的真实 OCR 输出） |
| shape 两路 | r13 FULL == r14 官方：`\[\square\]`（形状→LaTeX） |
| **gate trace（r7）** | **零 GATE 命中**（视觉域新算子族全在既有兼容面） |
| **kernel 审计（r8）** | 97 设备 kernel 全目录零截断，**cudnn 签名 NONE**（§2.3） |
| **A1（r6 maps + LD_DEBUG）** | 官方 cublas/cublasLt/cudart **零加载**（trying-file 级）；我方 cudart+cublas+驱动在列；cudnn mapped/executor-off 报告制 |
| R1 digest | r4≠r5≠r6（bf16 累加序，深链未被子集吸收；**零 NEAR-TIE** + token 全一致 = 容差层 gate，digest = bonus 如实报告） |

模型行为诚实记录：通用 chat prompt 下模型按 MinerU 训练分布回应——digit 图 →
布局分类 `<|class_start|>text_image<|class_end|>`；文字图 → OCR 'HELLO'；形状图 →
LaTeX `\square`。任务定向 prompt 属应用层（§4）。

### 2.3 conv 执行体定位（审计闭合，`convaudit/20261218-215724`）

r8 目录初看「conv 缺失」→ 聚焦探针（W1 视觉塔单 pass 隔离 / W2 全 prefill）定位：

| 组件 | 执行体 | 计数自洽 |
|------|--------|----------|
| PatchEmbed conv3d | `aten::slow_conv_dilated3d` ×1 → `vol2col_kernel`(torch 原生)×256 + `gemv_col_bf16_f32acc`(**我方**)*256 | 256 = patch 数（stride==kernel bf16 几何 = torch 逐 patch im2col+GEMV 分解，黑盒观测） |
| 塔 GEMM | `gemm_bf16_f32acc` ×130 | 32 blocks×4 + merger 2 |
| 塔 attention | `pytorch_flash::flash_fwd_kernel<96,128,64,bf16>` ×32 | 32 blocks×1 pass（head_dim 80） |
| quick_gelu / LayerNorm / merger GELU | sigmoid×32 / layer_norm×65 / GeluKernel×1 | 32 / 32×2+1 / 1 |
| 文本塔（W2/r8） | gemm +169（24×7+lm_head）+ flash `<64,128,128>`×384（decode 360 + prefill 24）+ gemv_row×2536 + KV cat×816（16×24×2+48） | 全对上 |

**零 cudnn kernel**（双窗口）。conv = aten 原生 + 我方 GEMM/GEMV——SA-0166「conv 走
aten 原生零 cudnn」结论从 conv1d-depthwise 扩展到 conv3d-patch-embed。

## 3. 回归 + A1 口径 b + 红线自检

- **环境回归**（compat 零改动 → 任务书「若改 compat」条款不触发；仍按 SA-0166 先例
  复证重建件）：`sa0165_run_real.sh` → **BATTERY PASS**——REAL tokens
  `[[12095,13,576,6722,315,15344],[220,17,198,59,2533,4416]]` = 记录恒 + R1 digest
  官方==FULL 逐位同 + 零 gate + A1 干净（`sa0165-work/real/20261218-215900`）。
- **A1-LD_DEBUG**（`a1/20261218-215822`）：**PASS**——loader log 零官方 cublas/cudart
  路径（wide grep 含 trying-file 级）+ cudnn 结构 init 行（报告制）+ 我方三库 init
  阳性 + 同 run workload token == 记录值。
- **红线自检**：净室 §2（零反编译/零官方二进制提取/transformers 源码只读）✓；决策 3
  绿地（grep 自检：新文件零 forward/OPENCUDA_FORWARD/dlsym/系统库耦合——"forward"
  命中全为 transformers model.forward API 与 maps 观测串）✓；不碰系统官方库 ✓；
  零 venv 替换（LD_PRELOAD）✓；模型目录只读 ✓；零下载（HF_HUB_OFFLINE=1 +
  local_files_only + PIL 合成图）✓；未实现 cudnn（conv 走 aten 原生；cudnn-on 仅
  对照配置）✓；**compat/ocrt/src 零源码改动**（git status 只增不改 + 重建 md5 恒）✓；
  dlsym 纪律（零新 dlsym）✓；GPU 串行 + 跑前 idle check ✓；不自行 commit/push ✓；
  **无红线灰区**（本单零源码改动，SA-0165/0167 式上报条款未触发）。

## 4. Stage 3：视觉域 gap 清单 + 全 MinerU 应用路径评估（SA-0169 输入）

**gap 清单**（详见理解文档 §2.2）：

| # | gap | 谁调用/触发 | 现状 |
|---|-----|------------|------|
| GAP-V1 | torchvision 缺失 → AutoProcessor ImportError + 直构 Processor AttributeError（双形态） | 任何 processor 加载路径 | **workaround 已证**（手动组装 = 公开组件 + 文档化规则；四路 token 一致）；永久修法 = 装 torchvision（PM 决策，下载红线） |
| GAP-V2 | 5.27 M-RoPE 强制 mm_token_type_ids（ValueError） | compute_3d_position_ids | **workaround 已证**（按 create_mm_token_type_ids 语义构造） |
| GAP-V3 | rope_scaling 告警（mrope_section "unrecognized"） | config 加载校验 | **实证非问题**（值存活 [8,12,12]，告警 = 白名单噪音） |
| — | **compat 层 gap = 零** | gate trace + 全程零 symbol error | 视觉域新算子族全在既有兼容面；**零补符号需求** |

**全 MinerU 应用路径**（理解文档 §2.5）：应用 = mineru-vl-utils（MinerUClient
two_step_extract：布局检测→block 切分→逐 block 识别→JSON→json2md）+（可选）vLLM +
PDF 渲染——三件均不在 venv（不下载红线）。**我方栈已覆盖模型推理层**（本单实证，
token 级）；应用层增量全为 CPU 侧编排（prompt 工程/两步编排/解析/多页循环——每次
模型调用 = 本单已证的同一 forward/generate 面，无新 GPU 符号面）。选项：(a) 授权装
mineru-vl-utils → 全应用 E2E；(b) 依公开源重建两步 prompt（禁猜，需精确串来源）；
(c) 维持现状（基座主张已闭合）。**SA 建议 = (c) 已满足基座验收；(a) = 产品级目标时
的下一步（PM/用户决策）**。

## 5. 复跑命令（PM 独立核验入口）

```bash
# 环境：WSL Ubuntu-24.04；venv/模型/compat 路径均可 env 覆盖（脚本头注释）
cd /mnt/d/workspace/github/OpenCuda

# 0) compat 重建（可选——本单零源码改动，md5 应恒）
bash src/foundation/compat/build_compat162.sh
bash src/foundation/compat/cublas/build_compat163_cublas.sh

# 1) probe-first 微探针（官方侧）
bash src/foundation/tests/sa0168_run_conv3d_probe.sh          # conv3d 四栈位
~/opencuda-venv-manual/bin/python src/foundation/tests/sa0168_probe_vision_api.py
~/opencuda-venv-manual/bin/python src/foundation/tests/sa0168_probe_rope_config.py

# 2) 主电池（r1-r14：stats/load/infer×栈/gate/audit/CPU oracle/OCR/shape + 对比）
bash src/foundation/tests/sa0168_run_vision.sh

# 3) conv 执行体定位（W1/W2 全目录）
bash src/foundation/tests/sa0168_run_conv_audit.sh

# 4) A1 口径 b（LD_DEBUG loader log）
bash src/foundation/tests/sa0168_run_a1_lddebug.sh

# 5) 证据提取（日志目录为参数）
bash src/foundation/tests/sa0168_extract_evidence.sh ~/sa0168-work/vision/<ts>
bash src/foundation/tests/sa0168_dump_audit.sh ~/sa0168-work/vision/<ts>

# 6) 环境回归（文本 LLM 路径）
bash src/foundation/tests/sa0165_run_real.sh
```

预期记录恒：digit tokens `[27,91,1040,4906,91,29,1318,4954,27,91,1040,6213,91,397,27,91]`；
OCR `[50712,1593,151645]`='HELLO'；shape `[59,26056,37476,59,60,151645]`=`\[\square\]`；
FITS 2212.9 MiB；零 GATE；审计 cudnn NONE；SA-0165 tokens `[[12095,13,576,6722,315,15344],
[220,17,198,59,2533,4416]]`。

## 6. 交付说明（全文发回会话）

见理解文档 + 本报告；坑索引（理解文档 §5，7 条）+ PM 决策项（OQ-56 应用路径 /
torchvision 安装 / OQ-57 视觉性能轴 / qwen3_5 vision 复用）+ 复跑命令（§5）齐。
**不 commit/push；PM 独立复跑核验后落盘。**
