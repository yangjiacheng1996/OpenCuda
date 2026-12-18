# SA-0165 报告 · T-foundation-real-model-scaleup · 真实模型架构 scale-up on 我方全栈

> **日期**：2026-12-18 · **分支**：`13_0`（开工 `git branch --show-current` 实证）· **SA**：SA-0165
> **任务书**：`docs/agents/taskbooks/SA-0165.md` · **理解文档**：`docs/understanding/compat/real-model-scaleup.md`
> **治理**：不自行 commit/push；PM 独立复跑核验后落盘。本报告 = 交付说明主体（全文发回会话）。

---

## 0. 一句话结论

**真实框架模型架构（transformers GPT-2 random-weights）+ 生成链（KV-cache + greedy + Philox 采样）+
真实权重推理（Qwen2.5-1.5B-Instruct）全部经我方全栈跑通**：四配置 E2E 9/9 × 4 + 真实模型三方
（官方/compat/CPU）token 一致 + 真实文本生成（" Paris. The capital of Italy"）+ A1 双口径官方
cublas/cudart 零加载 + kernel 审计我方 kernel 在列零 cudnn + gate 零命中（含 Philox 采样路径与
Qwen2 新算子族）。**附带核心发现：SA-0163 `lt_admit` 维度检查 bug（一处表达式，已修已验，OQ-47
上报 PM 落盘决策）**。回归全绿（SA-0163 33/33 恒 + SA-0164 见 §6）。

---

## 1. 环境与产物（md5）

- WSL2 Ubuntu-24.04.5 · RTX 4070 Laptop（sm_89，8188 MiB，跑前 ~3.2GB 桌面常驻/无计算任务，
  每段跑前 nvidia-smi 实证）· 驱动 617.14 · gcc 13.3.0 · nvcc 13.0.88
- PyTorch 2.14.1+cu130 · **transformers 5.27.0**（venv 只读，零改动）
- compat 产物（`$HOME/ocrt-compat-build/` + `$HOME/ocrt-cublas163-build/`）：

| 产物 | md5 | 状态 |
|------|-----|------|
| libocrt_compat.so（libcudart 106 符号） | `01d2ccba931d60481b2357c9bc5df0f0` | = SA-0162/0163/0164 记录恒 |
| libcublas.so.13（58 导出） | `04338379d950640bffc9e2d20ce29ac8` | = 记录恒 |
| **libcublasLt.so.13（21 导出）** | **`7093443702a326735088c950c6bfd56c`** | **新值（lt_admit 修复，§4）**；修复前 `3d10b398…` |
| cubin ×3（bias/fp32/half） | `0602f476…` / `5585cb28…` / `31b4f812…` | = 记录恒 |

- 重建确定性：`--run` 重建后 md5 恒（Lt `7093443702…` 跨重建不变）。
- 红线自检：两构建全 PASS（106 / 58+21 精确导出面；零 CUDA NEEDED；零 forward/官方头/dl*）。

## 2. Stage 1-3：真实框架模型架构 + 生成链（电池 `runs/20261218-195501/`，**PASS**）

**模型**：transformers `GPT2LMHeadModel`，config-only random-weights（种子确定，16,058,112 参数，
真实 GPT-2 词表 50257 + 4 层 ×256 ×4 头；**honesty：输出垃圾 = 预期，本单验证架构 + 计算路径，
非推理质量**——E0 打印 honesty banner）。transformers 5.27 默认 `_attn_implementation='sdpa'`。

**电池**（`sa0165_run_scaleup.sh`，四配置 A 官方/B cublas 对/C FULL/D cudart）：

| 检查 | 结果 |
|------|------|
| E2E × 四配置 | **A/B/C/D 全 9/9 PASS，rc=0** |
| E1 fp32 prefill | shape (1,16,50257) + finite + max_err=**9.39e-07** vs CPU fp32 |
| E2 路由独立（sdpa vs eager，同权重） | max_err=**3.58e-07**（digest 异 = 累加序，预期） |
| **E3 KV-cache（Stage 2）** | 增量（DynamicCache）== 全量重算 == CPU（8-token **精确**）；末步 logit max_err=**0.00e+00**（Kahan fp32 小 k 近精确）；generate==手动；cache 就地更新（seq 16→23） |
| **E4 greedy（Stage 3 核心）** | generate(do_sample=False) == 手动重算 == CPU（8-token **精确**） |
| **E5 Philox（Stage 3）** | torch.rand/multinomial 种子确定；sampled generate（top_k=10/top_p=0.95）种子确定；**采样 token 跨 A/B/C/D 逐位同**（RNG 流栈无关，bonus） |
| E6/E6B half | fp16 rel=**1.21e-03** / bf16 rel=**9.19e-03**（官方 1.09e-03/9.54e-03 同类）；token DATA 四配置同 |
| **A1 双口径（C）** | **官方 cublas 族 + cudart 全零**（maps E7 + LD_DEBUG Part 2：零官方路径 + 我方三库 init 阳性；cudnn = DT_NEEDED 结构驻留报告制，区分 trying/init 行——SA-0164 坑 7 纪律） |
| **kernel 审计（C 侧）** | `gemm_sgemm_fp32` + `gemm_f16_f32acc` + `pytorch_flash::flash_fwd_kernel`（fp16 段）+ **`fmha_cutlassF_f32_aligned…sm80`（fp32 SDPA = mem_efficient——真实路由，§2.1）** + KV-cache 链（`aten::cat`/`index_select`/`arange`）在列；**零 cudnn kernel 签名** |
| **gate trace（C）** | **零 GATE 命中**（GPT-2 + KV-cache + 采样全路径——**OQ-32 Philox 门未触**） |
| SDPA 矩阵（FULL 侧） | 8 格 OK + flash/fp32 UNAVAILABLE；**逐格 max_err 与 SA-0164 FULL 侧记录恒** |
| fp32 token 跨配置 | **IDENTICAL A/B/C/D** |
| DIGEST 逐位子集 | A==C 0/5（跨栈累加序——bonus 如实报告） |

**§2.1 关键路由事实**：transformers **不 pin SDPA 后端** → torch 默认 dispatch：fp32 →
**mem_efficient**（cutlass fmha_cutlassF_f32 sm80 kernel）；fp16/bf16 → **flash**
（pytorch_flash kernel）。与 SA-0164 手工显式 `[FLASH, MATH]` → math 不同；三后端均我方栈
数据验证（矩阵 + E1/E2 + 审计）。cudnn 始终禁用（flag off + 审计零 cudnn kernel）。

## 3. Stage 4：真实权重推理（电池 `real/20261218-195933/`，**PASS**）

**扫盘发现（只读 bounded，`sa0165_weight_scan.sh`）——真实权重已在盘，无需下载**：

| 资产 | 路径 | 处置 |
|------|------|------|
| **Qwen2.5-1.5B-Instruct** | `/home/lucy/sa0093/models/Qwen2.5-1.5B-Instruct/`（3.1GB bf16 safetensors + 完整 HF 布局 + tokenizer） | **本单实推理**（GPU 工作集 ~3.6GB < 可用 ~4.85GB） |
| Qwen3.5-2B（climb 时代，任务书提及） | `/home/lucy/phase23/models/Qwen3.5-2B/`（4.55GB + chat_template） | 记录为资产；8GB 卡太紧未加载（SA-0166/用户） |
| MinerU2.5-Pro-1.2B | `/home/lucy/phase23/models/MinerU2.5-Pro-2605-1.2B/` | 记录（视觉 = conv 需 cudnn phase） |
| torchvision ckpts / 仓库 climb 脚本 | `~/.cache/torch/hub/checkpoints/`；`tests/integration/llm/*qwen35*.py` | 记录 |

**真实推理（Qwen2ForCausalLM 1,543,714,304 参数 bf16，local_files_only，零下载）**：

| 检查 | 结果 |
|------|------|
| R1 prefill | shape (1,5,151936) + finite（两 prompt） |
| **R2 greedy 生成（KV-cache）+ 真实文本** | "The capital of France is" → **" Paris. The capital of Italy"**；"1 + 1 =" → **" 2\n\\]\n\nSo"**（首 token " 2" = 真实正确答案；无 chat template 的 base 式续写——诚实记录） |
| **三方 token 一致** | 官方 GPU bf16 == FULL-compat GPU bf16 == CPU fp32 oracle（`[[12095,13,576,6722,315,15344],[220,17,198,59,2533,4416]]`） |
| **R1 digest 官方 == compat 逐位同** | bf16 宽舍入边界吸收 fp32 累加序噪声（SA-0163 15/33 half 子集现象在真实模型尺度复现） |
| R3 手动重算 == generate | 真实模型 cache 一致性 ✓ |
| **A1（FULL compat）** | 官方 cublas 族 + cudart **零加载**；我方栈 + 驱动在列 |
| **gate trace（FULL compat）** | **零 GATE 命中**——Qwen2 新算子族（RoPE/RMSNorm/SiLU/GQA 12 头/2 kv 头/SDPA）全在 compat 面内 |

## 4. 核心发现：SA-0163 `lt_admit` 维度检查 bug（已修已验，OQ-47 上报）

**现象**：GPT-2 经 FULL compat 跑时 torch 告警 `gemm_and_bias error:
CUBLAS_STATUS_INVALID_VALUE when calling cublasLtMatmul … m 768 n 17 k 256 … abType 14`
→ 我方 Lt 拒绝合法非方形 BIAS-epilogue 调用 → torch 优雅恢复 unfused 路径（仍全我方栈，
数据仍正确）。官方侧无告警。

**根因**：`cublas163_lt.c` `lt_admit` k 一致性检查误写 `m_a != k_b`（A 的 m 维 vs B 的 k 维；
注释 `/* k mismatch */` 表明意图为 k 检查；正确 = `k_a != k_b`）。方形（m==k）巧合通过 →
SA-0163 Lt 测试全方形/classic → 潜伏；`op_linear_prefill`（非方形）实际经恢复路径通过
（数据对，融合路径未验证）。GPT-2 Conv1D addmm 全非方形（c_attn 768×256 / c_fc 1024×256 /
c_proj 256×1024 / lm_head 50257×256）→ 一发即中。

**黑盒实证（`sa0165_probe_lt_dims.py`，ctypes 直接重放 Lt 调用序列）**：

| case | ours 修复前 | 官方 | ours 修复后 |
|------|------------|------|------------|
| NS 768×17×256 N/N bf16 BIAS（GPT-2 模式） | **rc=7 拒** | **rc=0 收** | **rc=0 收** ✓ |
| SQ 256×17×256（方形对照） | rc=0（巧合） | rc=0 | rc=0 ✓ |
| TNS 4096×512×1024 T/N fp16（我的重构） | rc=7 | **rc=7（官方也拒 → 重构 ≠ torch 实际调用，OQ-48）** | rc=0 |

**修复**：一处表达式（`m_a != k_b` → `k_a != k_b`），严格展宽合法调用接受面 → 无回归可能。
**验证链**：探针 NS/SQ rc=0（NS==官方）；**SA-0163 电池 A=B=C 33/33 恒 + 逐位 15/33 恒 + A1 +
SA-0161 IDENTICAL**（`logs/20261218-195251`）；GPT-2 E2E **零恢复告警**；E6B digest 修复前后
逐位恒（恢复 ≡ 融合 bf16 该负载——OQ-49 记录）。

**⚠ 红线灰区（PM 决策项 OQ-47）**：修复触碰 SA-0163 既有文件（红线 5「不动 SA-0154~0164 既有
逻辑」 vs 「扩 compat 按需（gap 晋升）」）。SA 判断 = 真 bug 修复属「gap 晋升」精神，已全链
验证；**PM 决策：落盘（SA 建议）or 回退记边界**（回退 = 恢复路径仍全我方栈、数据正确，但融合
epilogue 面在真实负载持续未验证 + 每 addmm 一次失败 Lt 调用开销）。

## 5. 交付物清单（工作树，不 commit/push）

**脚本（`src/foundation/tests/`，md5）**：

| 文件 | md5 | 用途 |
|------|-----|------|
| `sa0165_gpt2_e2e.py` | `bdf8f2490c8e3651ff90ea26b096e4c1` | Stage 1-3 E2E（E0-E7，四配置同跑） |
| `sa0165_run_scaleup.sh` | `70962363b88e141480481b3a74775390` | Stage 1-3 电池（四配置 + A1 + 审计 + gate + 矩阵 + 比对） |
| `sa0165_kernel_audit.py` | `031b5dacd199e39c6fca674742e29a22` | GPT-2 负载 kernel 审计（fp32/fp16/KV-cache 三段） |
| `sa0165_real_model.py` | `f0a0860ad72dd408d1aa774c81d1303b` | Stage 4 真实推理（--mode gpu/cpu） |
| `sa0165_run_real.sh` | `f6df663ba38feae89ab262832b3649e5` | Stage 4 电池（官方/compat/CPU/gate + 比对） |
| `sa0165_weight_scan.sh` | `536c88ef1b3dc49ada9100c94e8ad522` | Stage 4 只读扫盘 |
| `sa0165_probe_transformers_api.py` | `cf2d2e9ac03f1cefb9f2364b474ef601` | 探针 1：5.27 API 面 |
| `sa0165_probe2_cache_api.py` | `2dc764dce398e576c4f856fbf20699c9` | 探针 2：cache/增量解码面 |
| `sa0165_probe_lt_dims.py` | `f87f8a77e8cb7926134a556d0231187a` | 探针 3：Lt 维度检查黑盒对照（§4） |
| `sa0165_probe_real_load.py` | `7d4ffd4ab64d4a399d26dd765434c419` | 探针 4：真实权重加载面 |

**源码改动（唯一一处，OQ-47）**：`src/foundation/compat/cublas/cublas163_lt.c`
（md5 `e099b77ff0595398f0dbbb7681e0f21b`）——lt_admit 一行修复 + 注释。

**文档**：`docs/understanding/compat/real-model-scaleup.md`（六段式 + SA-0166 建议附录）+
本报告。

**日志（仓库外）**：`$HOME/sa0165-work/runs/20261218-195501/`（Stage 1-3）+
`$HOME/sa0165-work/real/20261218-195933/`（Stage 4）+
`$HOME/ocrt-cublas163-build/logs/20261218-195251/`（SA-0163 回归）。

## 6. 回归

- **SA-0163**（修复后，`build_compat163_cublas.sh --run` → `logs/20261218-195251/`）：
  红线 PASS；**GEMM 差分 A=B=C 33/33 PASS ×3（= 记录恒）**；逐位子集 **15/33 恒**；
  A1 `OFFICIAL-CUBLAS-LOADED: False` + LD_DEBUG 零命中；SA-0161 Stage 1/1b **IDENTICAL**。
- **SA-0164**（`sa0164_run_e2e.sh`，修复后 Lt → `logs/20261218-200117/`）：**全绿**——
  VERDICT: SA0164-STAGE-A BATTERY PASS；E4/E5 token = 记录恒 [11,55,49,…]（连续性）；
  E6/E7 token 四配置 IDENTICAL；NEAR-TIE 0 行；DIGEST 子集 A==B 2/4 / A==C 2/4 = 记录恒；
  SDPA 矩阵双侧逐格 = 记录恒。

## 7. 复跑命令（WSL Ubuntu-24.04，仓库根）

```bash
# 0) 重建双 compat（确定性；md5 须 = §1 表）
bash src/foundation/compat/build_compat162.sh
bash src/foundation/compat/cublas/build_compat163_cublas.sh

# 1) Stage 1-3 电池（GPT-2 四配置 + A1 + 审计 + gate + 矩阵）
bash src/foundation/tests/sa0165_run_scaleup.sh

# 2) Stage 4 真实权重电池（官方/compat/CPU/gate + 三方比对）
bash src/foundation/tests/sa0165_run_real.sh

# 3) 回归
bash src/foundation/compat/cublas/build_compat163_cublas.sh --run   # SA-0163 33/33
bash src/foundation/tests/sa0164_run_e2e.sh                          # SA-0164 E2E

# 4) 单点复跑（示例）
SA0165_STACK=full LD_PRELOAD=$HOME/ocrt-compat-build/libocrt_compat.so:$HOME/ocrt-cublas163-build/libcublas.so.13:$HOME/ocrt-cublas163-build/libcublasLt.so.13 \
  ~/opencuda-venv-manual/bin/python src/foundation/tests/sa0165_gpt2_e2e.py
~/opencuda-venv-manual/bin/python src/foundation/tests/sa0165_probe_lt_dims.py \
  --lt $HOME/ocrt-cublas163-build/libcublasLt.so.13 \
  --cudart $HOME/ocrt-compat-build/libocrt_compat.so --tag OURS   # 修复后 NS/SQ rc=0
```

## 8. 坑索引（详见理解文档 §5）

1. **恢复告警是信号不是噪音**——torch 优雅恢复让数据始终正确，SA-0163 33/33 从未红；只有告警
   + scale-up 非方形负载暴露 lt_admit bug。「测试过」≠「目标路径被走到」。
2. **方形测试形状掩盖维度 bug**——LLM 几何几乎全非方形；差分形状必含 m≠k。
3. **transformers 不 pin SDPA 后端**——torch 默认 dispatch（fp32 mem_efficient / half flash）；
   审计显影真实路由，别假设 math。
4. **PowerShell 吃 `$`/多行**（坑④家族 ×2 复发）——脚本文件化。
5. **ctypes 探针忠实性自检**——TNS 重构官方也拒 → 探针不瞎 + 暴露 OQ-48。
6. **bf16 跨栈逐位同是预期**——宽舍入边界吸收 fp32 累加序噪声；别「修」，如实报告。
7. **transformers 5.x API 漂移**——探针先行（config 属性移除/cache kwargs/generate **kwargs/
   is_initialized property）。
8. **Module 无 new_tensor**——探针 bug，官方冒烟捕获。

## 9. PM 决策项

1. **OQ-47（本单唯一源码改动）**：`lt_admit` 修复落盘（SA 建议）or 回退记边界——红线 5 灰区
   判断，已全链验证（§4）。
2. **理解文档/报告落盘**：PM 独立复跑核验后（§7 命令）。
3. **SA-0166 排期参考**（理解文档附录 A.2）：更大真实模型（Qwen3.5-2B 在盘，GPU 容量约束）/
   性能轴 / cudnn phase / epilogue 族 + transa=T Lt 约定（OQ-48）。

## 10. 红线自检

- 净室 §2：✅ 官方符号名/签名 = 公开头转录（既有）+ 黑盒对照（ctypes 探针）；继承自研 kernel =
  净室资产（src/kernels/ 只读重编）；transformers 源码 = 开源框架公开代码只读（非 NVIDIA 专有
  实现）；❌ 零反编译/提取官方二进制/SASS 逆向。
- 决策 3 绿地：✅ 零 forward/OPENCUDA_FORWARD/转发体 host/官方句柄耦合；对照官方 = TEST-ONLY
  （探针官方侧 + E2E 配置 A）。
- ✅ 不碰系统官方库（/usr/local/cuda-13.0 仅 nvcc 只读）；✅ 不做 venv 替换（LD_PRELOAD 零 venv
  改动；venv + 模型目录只读）；✅ 不实现 cudnn（SDPA 路由 torch kernel）；✅ 不下载权重（盘上
  已有）；✅ 不改现有核心（唯一改动 = OQ-47 一行修复；SA-0154~0164 其余逻辑零改动；
  src/kernels/ 只读）；✅ dlsym 纪律（本单零新 dlsym）；✅ GPU 串行（每段跑前 nvidia-smi）；
  ✅ 不自行 commit/push。
