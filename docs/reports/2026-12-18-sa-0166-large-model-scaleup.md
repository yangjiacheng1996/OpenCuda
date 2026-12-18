# SA-0166 报告 · T-foundation-large-model-scaleup · 真实大模型 scale-up + GPU 容量边界

> **日期**：2026-12-18 · **分支**：`13_0`（开工 `git branch --show-current` 实证）· **SA**：SA-0166
> **任务书**：`docs/agents/taskbooks/SA-0166.md` · **理解文档**：`docs/understanding/compat/large-model-scaleup.md`
> **治理**：不自行 commit/push；PM 独立复跑核验后落盘。本报告 = 交付说明主体（全文发回会话）。

---

## 0. 一句话结论

**Qwen3.5-2B（hybrid linear+full attention，全新算子族）在我方全栈真实推理跑通**：完整
checkpoint（4.236 GiB，含视觉塔+MTP 权重）与文本专用加载（1.882B/3.505 GiB）双双
**FITS**（任务书 OOM 预判被实测推翻——WSL 显存记账口径差异，分配器视角可用 7054 MiB）；
**五路 token 一致**（官方全模型 chunked == 官方文本 chunked == 官方 recurrent ==
**FULL compat recurrent** == CPU fp32 oracle）生成真实文本（" Paris."/" 2"）+ 零 gate 命中 +
A1 官方 cublas/cudart 零加载 + kernel 审计我方 `gemv_row_bf16_f32acc`/aten 原生 conv/flash
SDPA 在列零 cudnn。**核心新边界 = cusolver 共存缺口**（chunked prefill 的
`solve_triangular` → dlopen libcusolver → 132 个 cublas 引用缺 104 → FULL compat 下
CHUNKED-BLOCKED；recurrent 绕行 = 框架自身 API 零状态预初始化，等价性有源码论证 +
五路一致实证）= OQ-51 决策包。性能轴第一手数据：decode **44.70 vs 43.23 tok/s 平价**、
prefill 3.46× 差距（设备侧 kernel 效率）、bmm batched host 25×/device 3.4-10.9×（OQ-39
量化）、GEMM host 开销 ≈ 官方（SA-0163 结论真实尺度复证）。**零 compat/ocrt 源码改动**
（md5 三件恒）；回归 = SA-0165 环境复跑 **PASS**（`real/20261218-204628`，记录恒）。

---

## 1. 环境与产物（md5）

- WSL2 Ubuntu-24.04.5 · RTX 4070 Laptop（sm_89，8188 MiB，跑前 nvidia-smi 实证空闲，
  每 run 前记录）· 驱动 617.14 · PyTorch 2.14.1+cu130 · **transformers 5.27.0**
  （venv 只读零改动；fla 未安装 → gated delta rule 纯 torch 回退，运行日志明示）
- compat 产物（**本单零源码改动**，三件 md5 = 记录恒，电池 artifacts.md5 在案）：

| 产物 | md5 | 状态 |
|------|-----|------|
| libocrt_compat.so（libcudart 106 符号） | `01d2ccba931d60481b2357c9bc5df0f0` | = SA-0162~0165 记录恒 |
| libcublas.so.13（58 导出） | `04338379d950640bffc9e2d20ce29ac8` | = 记录恒 |
| libcublasLt.so.13（21 导出） | `7093443702a326735088c950c6bfd56c` | = SA-0165 lt_admit 修复后记录恒 |

- 模型资产（只读，零下载，HF_HUB_OFFLINE=1 + local_files_only）：
  `/home/lucy/phase23/models/Qwen3.5-2B/`（4.57GB 目录；shard 4.236 GiB = language
  3.505 + visual 0.617 + mtp 0.113）+ `/home/lucy/sa0093/models/Qwen2.5-1.5B-Instruct/`
  （3.1GB，回归/P3 用）+ MinerU2.5-Pro-1.2B（2.33GB，记录）。
- 本单新增脚本（`src/foundation/tests/sa0166_*`，17 件，md5 清单见 §8）——**只增不改**
  （git status 实证：零现有文件改动）。

## 2. Stage 1：GPU 容量评估 + 资产盘点

**双视角记账（关键发现）**：

| 视角 | 读数 | 含义 |
|------|------|------|
| nvidia-smi | total 8188；used 2717~3224（桌面波动）；free 4725~5244 | 系统级（含非 CUDA 可见/保留） |
| torch mem_get_info（context init 后） | **free 7054 MiB** | **分配器视角 = OOM 判定真实口径** |

→ 任务书 OOM 预判基于 nvidia-smi 算术（~4.85GB 可用 < 4.55GB weights + 工作集）；
分配器视角 **7054 MiB > 全模型 4221 MiB**——完整 checkpoint 富余加载（§3 实测）。

**footprint 实测（r2-r5，官方与 FULL compat 逐位同 = 栈无关）**：

| 形态 | allocated | reserved | 加载后 free | 判定 |
|------|-----------|----------|-------------|------|
| 完整 checkpoint（ForConditionalGeneration bf16） | **4221.4 MiB** | 4318.0 | **2736.0** | **FITS** ×2 栈 |
| 文本专用（语言权重 remap 1.882B） | **3589.3 MiB** | 3650.0 | 3404.0 | **FITS** ×2 栈 |

**当前 GPU 最大可跑真实模型（修正）= Qwen3.5-2B 完整 checkpoint 本身**（在盘最大资产，
FITS + 真跑通）——任务书 OOM 分支前提不成立；MinerU-1.2B（2.2GB）容量上更无疑问
（未跑——视觉路径 = OQ-55，非本单靶）。跑更大模型所需条件（诚实记录）：本卡当前状态
可容纳在盘全部资产；>4.5GB weights 模型 = 分配器余量 ~2.7GB 内的工作集预算问题
（长上下文 KV/激活/batch 时重估）；量化 = 未测（无资产）。

## 3. Stage 2：Qwen3.5-2B scale-up（电池 v2 `scaleup/20261218-203804/`，**PASS**）

**架构事实（探针先行，只读）**：`qwen3_5` = 24 层 hybrid（linear gated-delta-rule ×18 +
full RoPE/GQA/SDPA ×6，`full_attention_interval=4`）；hidden 2048 / vocab 248320 /
head_dim 256；linear-attn 内部 key=value_dim=2048、state (1,16,128,128) fp32/层；
shard 含视觉塔（297 张量）+ MTP 头（15 张量）；fla 未装 → transformers 纯 torch 回退
（运行日志："falling back to its reference PyTorch implementation… correct but much
slower"）。

| 运行 | 结果 |
|------|------|
| r2/r3 full-load（官方/compat） | **双双 FITS**（4221.4 MiB，逐位同） |
| r4/r5 text-load（官方/compat） | **双双 FITS**（3589.3 MiB）+ **8/8 张量 bit-equal**（remap 校准）+ missing=1(tied lm_head)/unexpected=0 |
| r6 官方全模型 chunked | **" Paris.\nA. True\nB" / " 2\n2 + 2 ="**（真实文本 + 正确答案） |
| r6b FULL 全模型 chunked | **CHUNKED-BLOCKED**（cusolver dlopen EXC——§4 边界） |
| r7 官方文本 chunked | == r6 逐 token（remap 类隔离） |
| r7b 官方文本 recurrent | == r6/r7 逐 token（路径隔离） |
| **r8 FULL 文本 recurrent** | **== r6/r7/r7b/r11 逐 token** + A1 官方 cublas/cublasLt/cudart **全零** + 我方栈/驱动在列 + **CUSOLVER-MAPPED: False** |
| r9 gate trace | **零 GATE 命中**（Qwen3.5 新算子族全在 compat 面内） |
| r10 kernel 审计 | **`gemv_row_bf16_f32acc`**（我方 GEMM 族 GEMV 变体——recurrent 全链 seq=1 → GEMV 形）+ `conv_depthwise2d_forward_kernel_generic`（aten 原生，**非 cudnn**）+ `pytorch_flash::flash_fwd_kernel`（full-attn SDPA）+ aten elementwise/reduce 族；**零 cudnn kernel** |
| r11 CPU fp32 oracle | == r6 逐 token |

**五路 token 一致（里程碑）**：P0 `[11751,13,198,32,13,2912,198,33]`（" Paris.\nA.
True\nB"）；P1 `[220,17,198,17,478,220,17,283]`（" 2\n2 + 2 ="）——官方 GPU chunked /
官方文本 chunked / 官方 recurrent / **FULL compat recurrent** / CPU fp32 全同。

**conv1d 微探针（四配置）**：depthwise conv1d = `aten::_conv_depthwise2d` 原生 kernel
（**cudnn on/off 均不走 cudnn**）；fp32 vs CPU max_abs_err=**0.0**（逐位）——Qwen3.5 的
causal conv 全在我方栈 territory，无 cudnn 边界问题。

### 3.1 cusolver 共存缺口（核心新发现，OQ-51）

**三层实证**：① 算子级——`solve_triangular`（batched unitriangular fp32 模型同形）官方
PASS / FULL compat **EXC**（`dlopen libcusolver.so.12: undefined symbol:
cublasSgemv_v2_64, version libcublas.so.13`）；② 机制——官方 cusolver 引用 **132** 个
cublas 符号（nm 只读），我方满足 **28**、缺 **104**（`_64` 64 位族 + level-1 族 +
SetAtomicsMode/SetEmulationStrategy 等新式配置族）；python dlopen = RTLD_NOW → 全引用
须解析 → 加载失败（= SA-0164 结构事实 3 拦截家族，新受害库）；③ 模型级——r6b
CHUNKED-BLOCKED 复现。

**recurrent 绕行（等价性论证 + 实证）**：框架 API `layer.lazy_initialization(recurrent
_states=zeros)` + `has_previous_state[0]=True`（= `update_conv_state` 首调所置同一标志）
→ seq=1 首 token 即走 recurrent 路径。等价性：chunked 路径自身 `initial_state=None` 时
从 `torch.zeros((B,num_v,k,v), fp32)` 起步（modeling 源码）——**同一初始条件，另一实现
路线**。实证：r7b == r8 == r6/r7/r11 五路一致。

**判据更新**：cusolver = **按需 dlopen 族（L3'）**——recurrent 路径下 CUSOLVER-MAPPED:
False（不用不载）；chunked 路径下 dlopen 失败（用则需面）。配置 C 判据不受影响。

## 4. Stage 3：性能轴第一手数据（bounded，不做深度优化）

### 4.1 OQ-39 batched 单次 launch（微探针 A + trace shim）

torch.bmm → **cublasGemmStridedBatchedEx**（classic 面，fp32/bf16 皆然，trace shim 官方
侧实证）。我方 = host 循环逐 item launch（源码在案）。

| 形态 | 官方 host µs | 我方 host µs | 官方 device µs | 我方 device µs | device 比 |
|------|-------------|--------------|----------------|----------------|-----------|
| bmm 64×512³ fp32 | 12.2 | **311.1（25.5×）** | 1720.8 | **12223.6** | **7.1×慢** |
| bmm 64×512³ bf16 | 12.6 | 317.8（25.2×） | 446.0 | 4852.2 | 10.9×慢 |
| bmm 32×1536³ fp32 | 12.7 | 149.5（11.8×） | 23252.9 | 78692.1 | 3.4×慢 |
| bmm 32×1536³ bf16 | 13.8 | 159.5（11.6×） | 6839.3 | 44456.6 | 6.5×慢 |

kernel 对照：官方 `ampere_sgemm_128x128_nn`（单 launch）vs 我方 `gemm_sgemm_fp32`（×N）。
host 311µs ≈ 64×4.9µs 自洽。**正确性无损**（loop_equiv fp32 1e-6 容差内 / 我方 0.0）。
LLM 关联：prefill attention QK^T/PV = batched → 我方循环；decode GEMV 不受影响。
→ SA-0167+ 优化靶（grid.z 扩展或新 kernel，自研设计自由）。

### 4.2 GEMM host 计时（P1，ctypes 无 torch，真实模型 6 形状，`perf/20261218-204409/`）

| 面 | 我方 | 官方 | 判定 |
|----|------|------|------|
| classic GemmEx（12/12 rc=0 双侧） | **6.83-8.10 µs** | 8.78-13.94 µs | **≈ 官方（部分更低）——SA-0163「host ≈ 0」真实尺度复证** |
| Lt Matmul | 6.25-7.05 µs（12/12 接受） | rc=0 子集 7.34-8.35 µs；**5/12 重构被官方拒（rc=7，~2µs 快速拒绝非对比点）** | 同量级；官方拒绝 = 我方合成重构 ≠ 官方 layout 约定（OQ-48 家族扩面）；我方接受面宽 = 记录 |

### 4.3 生成吞吐（P3，Qwen2.5-1.5B，121-token prompt + 64-token 生成，`perf/20261218-204409/`）

| 指标 | 官方 | FULL compat | 比 |
|------|------|-------------|-----|
| PREFILL（median 5） | 26.84 ms | 92.84 ms | **3.46×慢（设备侧 kernel 效率）** |
| DECODE tok/s | 43.23（22.49 ms/tok） | **44.70（22.15 ms/tok）** | **平价（1.03×，GEMV 形 host-bound）** |
| GENERATE wall（64-token） | 1510.7 ms（42.36 tok/s） | 1549.7 ms（41.30 tok/s） | **97.5% 平价（decode 主导）** |
| GENERATE tokens | 64-token 链 | **逐 token 同** | 跨栈确定性（规范路径） |
| 生成文本 | 连贯事实正确（"Paris, the capital of France… Seine River… capital since 1790… Eiffel"） | **同文本** | 生产可用级 |

**手动 decode 环 vs generate() 分歧（诚实记录）**：模型 `generation_config.json` 带
`repetition_penalty=1.1`——generate() 应用、手动环纯 argmax 不应用 → 重复文本出现后
（t8 起）**两栈同步**分歧（WARN 双侧同现 = 探针语义差非栈差）；手动环跨栈前缀 17/17
同（t18 起近平局翻转 = OQ-38 家族预期类）。计时数字有效（同构工作量）；token 主张以
规范 generate() 为准（64/64 同 + 同文本）。DIGEST 两侧异（bf16 累加序，预期）。

**读数**：decode 平价；prefill 差距 = 我方单 kernel dispatch vs 官方 ampere tuned
→ **SA-0167 优化排序：prefill GEMM kernel 效率 > batched launch（OQ-39）> GEMV（不动）**。
整体 41-43 tok/s @ 1.5B = 生产可用第一手数据。

## 5. 回归与红线自检

- **本单零 compat/ocrt/src 源码改动**（git status 只增不改实证；md5 三件恒）→ SA-0163
  33/33 / SA-0165 电池非必需（任务书「若改 compat」条款不触发）。
- **环境回归**：`sa0165_run_real.sh` 复跑 **PASS**（`$HOME/sa0165-work/real/20261218-204628/`）：
  四 run 全 OK + REAL tokens IDENTICAL（official/FULL-compat/CPU = `[[12095,13,576,6722,
  315,15344],[220,17,198,59,2533,4416]]` 记录恒）+ R1 digest 逐位同 + 零 gate + A1 干净
  ——Qwen2.5-1.5B 三方一致在本单全部 GPU 工作后复证（环境漂移防线）。
- **红线自检全 PASS**：净室 §2（零反编译/提取；transformers 源码 = 开源框架只读；
  nm/readelf = 公开结构观测）；决策 3 绿地（零 forward 引用 grep 自检；trace shim =
  SA-0160/0163 观测例外先例，TEST-ONLY）；不碰系统库（wheel = venv 内只读）；不做
  venv 替换（LD_PRELOAD）；模型目录只读；零下载（HF_HUB_OFFLINE=1 + local_files_only）；
  不实现 cudnn（conv 走 aten 原生，审计零 cudnn kernel）；dlsym 纪律（零新 dlsym）；
  GPU 串行 + 跑前 nvidia-smi；不自行 commit/push。

## 6. 坑与迭代史（爱迪生记录，失败也是数据）

1. **meta-init + assign-load 两连坑**（官方侧冒烟捕获，零 compat 污染）：
   (a) `persistent=False` buffer（rotary inv_freq）不在 state_dict → 留 meta → `.cuda()`
   EXC；修 = 重建 owner 模块（同类同 config = 框架自己的计算）。(b) **tied weight 在
   meta 构建时绑旧对象**——assign 替换 embed 后 lm_head 持 stale meta → 重绑 + meta
   残留自检。教训：meta 构建模型的对象图 ≠ 真实构建；绕过 from_pretrained 的加载必须
   做对象图完整性自检。
2. **手动解码链 off-by-one ×2**（scaleup v1 + throughput v1）：首生成 token 在 prefill
   末位 logits——当循环输入再取 logits 会丢首 token（全体左移）。两栈同移 → 跨栈一致
   仍证，但与规范 generate() 对比全错。修后五路一致。教训：手动链先对 generate()
   差分校验（参照栈冒烟）。
3. **nvidia-smi ≠ 分配器视角（WSL2）**：used ~2.7-3.2GB 时 mem_get_info 仍报 free
   7054 MiB——容量预判必须用分配器口径；**任务书 OOM 预判被实测推翻（更好：里程碑）**。
4. **verdict 分型诚实**：except RuntimeError 一律标 OOM = 假标注；按消息分型
   （"out of memory" → OOM / 其余 → LOAD-FAIL）。判绿逻辑也是被测物。
5. **profiler 审计输出形态**：set 去重丢 launch 计数；sorted 截断丢设备 kernel
   （gemv_* 排在 aten::* 后，且 `gemm_` 模式漏 `gemv_`——本单 kernel 名一度「消失」，
   全列表打印后显影）。计数证据用 host 计时 + 源码互证。
6. **官方 Lt 拒我的合成重构（5/12 形状 rc=7）**：探针校准样本（SA-0165 TNS 家族扩面）
   ——重构 ≠ torch 实际调用；对比只在 rc=0 子集做，如实报告。
7. **PowerShell 吃 `$`/`$(...)`（坑④家族 ×N）**：一律脚本文件化。

## 7. SA-0167 建议（按价值排）

1. **OQ-51 先决实验（便宜，SA 可代跑）**：104 存在性 stub（纯追加，SA-0163 stub 层
   模型）→ solve_triangular 是否通（判定点：cusolver 内部是否回调 cublas 例程）→ 定
   chunked-prefill 路线；不通 → recurrent 产品化（OQ-52）升优先。
2. **性能轴**：prefill GEMM kernel 效率（3.2× 差距，§4.3）> batched strided kernel
   （OQ-39/54，host 25×/device 3.4-10.9×）> GEMV 已平价（不动）。
3. **chat template + 采样扩展**（Qwen3.5 chat_template.jinja 在盘；多 prompt/batch）。
4. **视觉路径**（OQ-55）：qwen3_5 vision / MinerU——conv2d/3d 路由探测（cudnn phase
   入口候选）。
5. **长上下文容量曲线**（KV 随 seq；262144 max_position 边界）。

**PM 决策项**：① OQ-51 路线（stub 实验授权 / recurrent 产品化 / 双轨）；② 本单落盘
（理解文档 + 报告 + 17 脚本）；③ SA-0167 排期（建议序见上）。

## 8. 复跑命令（WSL Ubuntu-24.04，仓库根）

```bash
# Stage 1 资产盘点（只读）
bash src/foundation/tests/sa0166_scan_assets.sh
# 微探针 A（solve/conv/bmm + trace shim）
bash src/foundation/tests/sa0166_run_newops.sh
# Stage 2 电池（r1-r11 + r6b；~15 min；GPU 串行）
bash src/foundation/tests/sa0166_run_scaleup.sh
# Stage 3 性能（P1 + P3；~10 min）
bash src/foundation/tests/sa0166_run_perf.sh
# 环境回归（SA-0165 真实模型电池）
bash src/foundation/tests/sa0165_run_real.sh
```

日志：`$HOME/sa0166-work/{newops,scaleup,perf}/<ts>/`（仓库外）。
脚本 md5（17 件，`src/foundation/tests/`）：

```
9f105ade1fd4c3ce1fac1778af9cb43f  sa0166_probe_gemm_host.py
d430f22452cafdee044114eaac5b53c5  sa0166_probe_newops.py
0ce3d838a96c767ff163c8b185c24a9a  sa0166_probe_throughput.py   (decode-chain 修复后)
5007b805c0d9556bf2144d8f7ceb5084  sa0166_qwen35_scaleup.py
f72dd177e35ef686d69ad7bcb4c5a750  sa0166_probe_cache2.sh
db8bacad2f4cd61e2304a85bf2f4e6b2  sa0166_probe_cache3.sh
3ab3981d9868de52cc0657937c302b6b  sa0166_probe_cache4.sh
6108d614b67d273186211db784b93d5e  sa0166_probe_cache5.sh
c15fc33769900b54077efa4035f9bb03  sa0166_probe_cusolver_refs.sh
79d5d49f031af4fe4770a43205d7b1a5  sa0166_probe_exports_cache.sh
d08c4abf466dcbd6e6bb10a15abad71f  sa0166_probe_qwen35_api.sh
55191bc6990e88e3d7638e0781644a92  sa0166_probe_qwen35_weights.sh
a49842103c7042a6673d478c55b2bccc  sa0166_run_newops.sh
2f6caed2fc51d035624f9512293dffcb  sa0166_run_perf.sh
fbafe623e35b4a5436ee19f695dfd0af  sa0166_run_scaleup.sh
0cc628da5d4b9ae4db2689c21b145cdd  sa0166_scan_assets.sh
d7992d1e505033821258db3a91f124d0  sa0166_smoke.sh
```

> 净室声明：全部结论来自黑盒实测（报错/数据/token/maps/kernel 审计/gate trace/
> ctypes 库边界/nvidia-smi/mem_get_info）+ 公开结构观测（nm/readelf 只读）+ 已安装开源
> 框架源码只读（transformers 5.27）+ 继承自研净室资产（kernel 名 = CUPTI 设备符号）。
> 未反编译、未提取官方二进制、未读官方实现、未读转发层（grep 自检）。
