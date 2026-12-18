# tests/integration/llm —— LLM/VLM 命脉验证 harness（阶段 2.3 入库）

> **用途**：把「真实大模型跑在 OpenCuda 上」的端到端验证做成**可复跑资产**。
> 方法论对齐 SA-0093（`run_llm.py` 时代）：贪心 + 固定种子 + 预热 + 钩子快照差值 +
> lib_evidence（/proc/self/maps 实际加载路径 + sha256）+ 首步 logits 落盘 +
> **P0 替换周期（backup→replace→跑→finally restore+verify）**。
>
> **实测背书**（2026-12-11，周报 `.harness/weekly_reports/2026-W50.md` §7.46/§7.47）：
> 本目录脚本完成了 MinerU2.5-Pro-1.2B 与 Qwen3.5-2B  two 模型的全部 A/B 验证，
> P0 周期全绿 ×3，官方指纹每次净零还原。

## 命脉验证的三个模型形态（北极星进度）

| 形态 | 模型 | dtype | 结果 | 状态 |
| --- | --- | --- | --- | --- |
| 文本 causal LM | Qwen2.5-1.5B-Instruct | fp16 | token 9/10（SA-0093/0095/0097 时代，harness 在 `~/sa0093/run_llm.py`，未入库） | 历史 |
| **文档 VLM** | MinerU2.5-Pro-2605-1.2B（Qwen2VL） | **bf16** | **token 4/4 exact** + bf16 GEMM 114608 次全本地 + **cudnn conv 8 次**（视觉 patch embedding） | §7.46 ✅ |
| **Gated DeltaNet 混合** | Qwen3.5-2B（18 linear + 6 full attention，**248320 词表**） | **bf16** | **token 4/8 exact**（漂移深层归因 bf16 累积序差）+ **B2==B 逐位确定** + bf16 GEMM 83776 次全本地 0 拒绝 | §7.47 ✅ |

## 文件清单

| 文件 | 角色 |
| --- | --- |
| `run_mineru.py` | MinerU（Qwen2VL VLM）贪心运行器：手动构造输入（绕过 v5 Qwen2VLProcessor video bug，见「坑」）+ 钩子全景 + 首步 logits |
| `run_qwen35.py` | Qwen3.5（`Qwen3_5ForCausalLM` 纯文本，1.882B/3.76GB）贪心运行器：8 prompt 中英/长短/代码/数学 |
| `qwen35_smoke.py` | Qwen3.5 冒烟（加载 + 显存 + 16 token 生成，验 OOM/DeltaNet torch fallback）|
| `gen_test_images.py` | 生成 4 张合成文档页（文本/表格/公式/混合，PIL+DejaVu，A4@150dpi）—— MinerU 输入 |
| `p0_llm_cycle.sh` | **P0 替换周期通用包装器**（backup→replace→跑 runner→finally restore+verify；timeout 守卫；env 参数化）|
| `compare_mineru.py` | MinerU A/B 对照（token exact 主判据 + 首步 logits 借用档 + 钩子汇总）|
| `compare_qwen35.py` | Qwen3.5 A/B 对照（同上 + 逐 prompt argmax margin）|
| `logits_attribution.py` | logits 数值归因（bf16 ulp 量级 / argmax margin / 相对误差分布 → 噪声 vs bug 取证）|
| `check_logits_magnitude.py` | 任意两 run 的 logits 幅度对比（max_abs / bf16-ulp 单位 / bit_exact）|
| `check_q35_determinism.py` | B vs B2 确定性核查（token + logits sha256 + 钩子差值逐位一致）|

## 用法（完整 A/B 周期，WSL Ubuntu-24.04）

```bash
# 前提：副本 venv（venv-diff 复制品 + transformers 5.27.0 + pillow；venv-diff 本身只读无 transformers）
#       模型经 modelscope 下载并记 sha256；构建产物目录含四库 + cuda-real/
REPO=/mnt/d/workspace/github/OpenCuda
VM=$HOME/opencuda-venv-manual
MODEL=$HOME/phase23/models/MinerU2.5-Pro-2605-1.2B   # 或 Qwen3.5-2B
BUILD=$HOME/opencuda-build-sa0122-land

# ⓪ 生成测试图像（仅 MinerU 需要）
$VM/bin/python tests/integration/llm/gen_test_images.py ~/phase23/test_images

# ① 跑 A（官方基线；venv 当前必须是官方原件 —— 指纹对照 runbook §5 表）
$VM/bin/python tests/integration/llm/run_mineru.py --phase-tag A \
  --model-dir $MODEL --out-dir ~/phase23/runs/A --images-dir ~/phase23/test_images

# ② P0 周期跑 B（替换 → 跑 → finally 还原+校验，一条命令）
REPO=$REPO VM=$VM BUILD_DIR=$BUILD \
RUNNER=tests/integration/llm/run_mineru.py MODEL_DIR=$MODEL \
OUT_DIR=~/phase23/runs/B BAK_DIR=~/phase23/bak PHASE_TAG=A \
RUN_EXTRA_ARGS="--images-dir ~/phase23/test_images --max-new-tokens 256" \
  bash tests/integration/llm/p0_llm_cycle.sh
# （Qwen3.5：RUNNER=run_qwen35.py，RUN_EXTRA_ARGS="--max-new-tokens 64"，无 images-dir）

# ③ 对照 + 归因
$VM/bin/python tests/integration/llm/compare_mineru.py --a-dir ~/phase23/runs/A \
  --b-dir ~/phase23/runs/B --tolerance-json $REPO/tests/differential/tolerance.json \
  --out ~/phase23/runs/compare_mineru.json
$VM/bin/python tests/integration/llm/logits_attribution.py --a-dir ... --b-dir ... --out ...

# ④（可选）确定性复跑：再走一次 ② 得 B2，然后
$VM/bin/python tests/integration/llm/check_q35_determinism.py ~/phase23/runs/q35B ~/phase23/runs/q35B2
```

## 判定口径（与 tolerance.json 对齐）

- **主判据**：token 序列 exact（贪心 seed=0；漂移须逐步归因，范例 = SA-0095 §7.3 五环归因链）；
- **次判据**：首步 logits numeric —— **2026-12-18 起 = `models.llm_greedy_inference_bf16.logits` 正式档**
  （rtol=1e-2/atol=5e-1，E2E 数据驱动建档：MinerU max_abs ≤3.13e-1 + Qwen3.5 ≤3.09e-1，
  atol = 1.6× 实测最大 = fp16 档同比例余量；MinerU compare viol=0 全 PASS 实证）。
  历史：阶段 2.3 曾借用 fp16 档（atol=1e-1，对 bf16 过严 → 误报）；fp16 档 derivation
  明载「bf16 无数据不建条目」的触发条件已于 E2E 成熟。**token 漂移验收语义**：全等，
  或全部分歧步有量化归因（SA-0095 五环链 + E2E bf16 噪声三件套：B2==B 逐位 + argmax margin + ulp 量级）；
- **命脉激活判据**：B 侧钩子差值 > 0 且 `admit_local == launch_count`（0 拒绝）；
- **确定性判据**：B2 == B 逐位（token + logits sha256 + 钩子差值）。

## 已知坑（入库原因 —— 每条都真实踩过）

1. **transformers 5.27.0 的 `Qwen2VLProcessor` 撞 `video_processor=None` 校验 bug**
   （`VIDEO_PROCESSOR_MAPPING._extra_content` AttributeError），且 `Qwen2VLVideoProcessor` 硬依赖
   torchvision → `run_mineru.py` **绕过 processor**，用 `tokenizer.apply_chat_template` +
   `AutoImageProcessor`（PIL 回退）手动构造：image_pad 展开数 = `image_grid_thw[0].prod() // merge_size²`；
   **`mm_token_type_ids` 必须自供**（v5 M-RoPE 硬要求；复刻 `create_mm_token_type_ids`：Qwen2VL 不覆写
   `image_token_ids` → 仅标 `<|image_pad|>`=1）。
2. **不装 torchvision**：PyPI 默认构建非 cu130，有 CUDA 不匹配风险；上述手动构造完全绕开它。
3. **v5 `generate()` 不接受 `apply_chat_template(return_tensors="pt")` 的 BatchEncoding** → 一律
   `tok(text, return_tensors="pt").input_ids` 裸 tensor（4.x 时代 runbook 的写法在 v5 会 AttributeError）。
4. **确定性核查别比文件名**：`first_logits_bin` 带 phase_tag 前缀（B_ vs B2_），比 sha256 内容即可
   （第一版检查脚本因此误报 FAIL，`check_q35_determinism.py` 已修 + 注释警示）。
5. **bf16 开放生成漂移率天然高于 fp16/抽取任务**（Qwen2.5 fp16 9/10 · MinerU bf16 抽取 4/4 ·
   Qwen3.5 bf16 开放 4/8）：归因三件套 = B2==B 逐位 + 步骤 0 argmax margin + logits 的 bf16-ulp 量级。
   别拿 fp16 档直接判 bf16 FAIL（§9.2：先怀疑容差设置，再怀疑实现，两者都留证据）。
6. **Qwen3.5 纯文本加载**：`Qwen3_5ForCausalLM` 可直接吃 ConditionalGeneration checkpoint
   （transformers 自动映射 `model.language_model.*`→`model.*`，视觉塔权重忽略）= 3.76GB（全量 4.55GB）；
   Gated DeltaNet **无需 fla**（torch fallback，`@use_kernel_func_from_hub_with_fallback`）。
7. **P0 纪律不因「只是跑个模型」而放松**：`--allow-root` 必传、`--libfile` 定向（备份范围=替换范围）、
   restore 必须 finally 语义、verify 失败 = P0 事故、runner 必须带 timeout 守卫（防内核挂死导致无法还原）。

## 关联

- runbook：`docs/runbook-llm.md`（编译→替换→跑→验证→还原 全流程 + 官方指纹基准表）
- P0 工具：`tests/differential/lib/replace_libs.py` · 容差：`tests/differential/tolerance.json`
- 周报：`.harness/weekly_reports/2026-W50.md` §7.46（MinerU）/ §7.47（Qwen3.5）
- 历史 harness（fp16 时代，未入库）：`~/sa0093/run_llm.py` + `compare_llm.py`（SA-0093）