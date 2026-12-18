# 报告 · SA-0164 · T-foundation-llm-e2e-ownstack（LLM 路径 E2E on 我方全栈 · culmination）

> **日期**：2026-12-18 · **分支**：13_0 · **SA**：SA-0164（独立基座第十一单）
> **任务书**：docs/agents/taskbooks/SA-0164.md · **理解文档**：docs/understanding/compat/llm-e2e-ownstack.md
> **状态**：**完成**——Stage A/B/C 全过 + 独立性实锤（cublas 族/cudart 硬零 + cudnn 判据分层）
> + 回归全绿（SA-0163/0162 电池）+ 零产品代码改动。待 PM 独立复跑核验后落盘。
> **治理**：不自行 commit/push——PM 独立复跑核验后落盘。

---

## 0. 结果摘要

**LLM 路径 E2E on 我方全栈真跑通（culmination 达成）**：

1. **Stage A（核心）**：SA-0161 Stage 4 transformer 模板（块 → 2 层 prefill → 贪心解码）
   经我方全栈（compat libcudart + compat cublas 对双 preload + SDPA 路由 torch kernel，
   cudnn 禁用）——**四配置（official/cublas对/FULL/cudart）全 9/9 PASS**；
   **decode == CPU 精确**（3-token [11,55,49] == SA-0161 历史记录；8-token
   [11,55,49,55,49,55,49,49]）且四配置逐 token 相同；fp16/bf16 FLASH 端到端
   （rel 1.35e-03 / 1.21e-02）decode 同。
2. **独立性实锤（A1 双口径，配置 C = 目标）**：官方 **cublas 族（classic + Lt）+ cudart
   零加载**（/proc/maps E8 flags + LD_DEBUG 零命中 + 我方三库 init 阳性证据）；唯一下端 =
   WSL 驱动 libcuda.so.1。kernel 审计正面证据：`gemm_sgemm_fp32` / `gemm_f16_f32acc`
   （我方继承 kernel）+ `flash_fwd_kernel` / `_scaled_dot_product_attention_math`
   （torch kernel 路由）在列，**零 cudnn kernel**。
3. **cudnn 判据（如实分层，OQ-44 交 PM）**：libcudnn.so.9 ∈ libtorch_cuda **DT_NEEDED**
   （readelf 实核）→ import 即映射（官方对照同）——字面「cudnn 零映射」在此 torch 构建
   不可达（除非 cudnn stub soname 层 = cudnn phase 入口，超本单红线）。本单判据 =
   **「mapped but never executor」证据链**：flag off（E0 断言）+ attention 数据验证 +
   E2==E3 digest 逐位同 + kernel 审计零 cudnn kernel + LD_DEBUG 显示 cudnn 加载来自
   torch 自身 NEEDED 链（非我方栈引入）。
4. **Stage B（gap）**：**零 gap**——核心 LLM 路径无 symbol lookup error、零 gate 命中、
   四配置全过（SA-0163 的 17 真实现 + 41 stub + 106 cudart 符号全够用）。
5. **Stage C（stretch）**：手工 larger transformer（4 层 × DIM=256 × FFN=1024 × 8 头，
   ~3.3M 参数）**四配置全 6/6 PASS**；fp32 **24-token** decode == CPU 精确且四配置同；
   fp16/bf16 FLASH rel 1.74e-03 / 1.51e-02（== 官方量级）；零 gate 命中。
6. **新发现（交 PM 策展）**：配置 B 拦截实锤——官方 cudart lazy 伴生链在我方 cublas 对上
   叠加时官方 libcublas 加载失败（cublasLtCtxInit 绑定我方 Lt → undefined → fatal，
   LD_DEBUG 实锤）；soname 去重强到官方族无法叠加（OQ-45）。
7. **回归全绿**：SA-0163 电池（A=B=C **33/33** + 逐位 15/33 + A1 零加载 + Stage 1/1b
   IDENTICAL）+ SA-0162 电池（mem 86/0 + ext 224/0 + mt 4/0 + x159 140/0 + LOUD-WALL +
   E2E 逐字节 IDENTICAL + KERNELS-RUN + ROBUST-OK + SA-0161 四 Stage IDENTICAL + 六路由
   IDENTICAL + funcattr IDENTICAL + flash gate 零命中）——本单串联零破坏已证。
8. **治理**：零产品代码改动（仅 + tests/ 探针 + docs/）；venv/系统库零触碰；不自行
   commit/push；探针 bug 全部被「官方侧先冒烟」纪律当场捕获（3 个：tuple/cudnn 路径/
   子串混淆）+ 1 个判绿逻辑假红修到根（LD_DEBUG trying/init 行）。

## 1. 任务与完成度

| 任务书要求 | 状态 | 证据 |
|------------|------|------|
| Stage A：SA-0161 Stage 4 transformer 复跑经我方全栈（双 compat preload + SDPA torch kernel）→ decode == CPU/官方 | ✅ | §3：四配置 9/9；decode == CPU 精确（3/8-token）+ 四配置同；fp16/bf16 FLASH 端到端 |
| Stage A：A1 双口径官方 cublas AND cudnn 零加载 | ✅（cublas 族 + cudart 硬零；cudnn 判据分层如实报） | §3/§6.1：maps + LD_DEBUG 双口径零命中（cublas 族/cudart）；cudnn = DT_NEEDED 结构驻留 + mapped-but-never-executor 证据链（OQ-44 交 PM） |
| Stage B：gap 按需补符号 | ✅（实测零 gap） | 零 symbol lookup error + 零 gate 命中 + 四配置全过——SA-0163 符号面全够用，无需晋升 |
| Stage C：fuller LLM 负载（bounded） | ✅ | §4：4 层 × DIM=256（~3.3M 参数）+ fp32 24-token decode == CPU + fp16/bf16 FLASH；四配置 6/6 |
| 验证①：E2E 正确性 decode == CPU/官方 | ✅ | E4/E5/S2 断言 == CPU 精确；跨配置 token 全同；误差双侧容差内 |
| 验证②：独立性实锤（唯一下端 = 驱动） | ✅ | E8/S5：官方 cublas 族 + cudart 零 + 我方栈 + driver；kernel 审计正面目录 |
| 验证③：回归全绿 | ✅ | SA-0163 33/33 ×3 + 15/33 逐位 + A1 + Stage 1/1b IDENTICAL（§5）；SA-0162 电池全绿（86/0 + 224/0 + 4/0 + 140/0 + LOUD-WALL + E2E 逐字节 IDENTICAL + KERNELS-RUN + ROBUST-OK + 六路由 IDENTICAL + flash gate 零命中） |
| 交付：E2E 脚本 + 独立性实锤 + gap + 回归 + 理解文档 + SA-0165 建议 + 报告 + 交付说明 | ✅ | §7 清单；交付说明全文发回本会话 |
| 红线（净室/绿地/系统库/venv/cudnn/surface/现有核心/dlsym/GPU 串行/不 push） | ✅ | §8 自检表 |

## 2. 环境与产物

- WSL2 Ubuntu-24.04.5 · RTX 4070 Laptop（sm_89，8188 MiB；跑前 ~3202 MiB 桌面常驻/无计算任务，nvidia-smi 每电池头部实证）· 驱动 617.14 · gcc 13.3.0 · nvcc 13.0.88 · PyTorch 2.14.1+cu130（venv 只读）。
- 双 compat 重建（本单开工，build-only + 红线自检）：
  - `libocrt_compat.so` md5 `01d2ccba931d60481b2357c9bc5df0f0`（= SA-0162 记录恒，确定性重建）；
  - `libcublas.so.13` md5 `04338379d950640bffc9e2d20ce29ac8` + `libcublasLt.so.13` md5 `3d10b398910456e4e9b4deab040233ba`（= SA-0163 记录恒）；
  - 红线自检：106 / 58+21 精确导出面，零 CUDA NEEDED，零 forward/官方头/dl*。
- 日志：`$HOME/sa0164-work/runs/<ts>/` + `$HOME/sa0164-work/smoke/`（仓库外）。

## 3. Stage A 结果（核心——LLM 路径 E2E 全栈跑通）

电池：`bash src/foundation/tests/sa0164_run_e2e.sh` → `logs/20261218-191951/`，
**VERDICT: SA0164-STAGE-A BATTERY PASS**。

| 套件 | 结果 | 关键数据 |
|------|------|----------|
| SDPA 可用性矩阵（9 格 × 双侧，进程隔离） | 全记录 | flash/fp32 UNAVAILABLE（torch 需半精度）；余 8 格 OK；双侧 max_err 逐格同（math/fp32：官方 6.37e-07 / FULL 5.66e-07——我方 GEMM 序反更优） |
| E2E × 四配置 | **A/B/C/D 全 9/9，rc=0** | E1 块 3.58e-07 / E2 prefill 路由 1.43e-06 / E3 manual 1.43e-06 / E4-E5 decode == CPU / E6 fp16 1.35e-03 / E7 bf16 1.21e-02 |
| decode == CPU | **精确** | E4 [11,55,49]（== SA-0161 历史）/ E5 [11,55,49,55,49,55,49,49]；四配置逐 token 同；NEAR-TIE 0 |
| **A1 双口径（配置 C）** | **官方 cublas 族 + cudart 全零** | E8：CUBLAS=False/CUBLASLT=False/CUDART=False + OWN 全 True + driver True；LD_DEBUG：零命中 + 我方三库 init 阳性 |
| A1（对照自校验） | **探针不瞎** | 配置 A（官方）：全 True（必须看见——否则探针盲）；B：官方 classic cublas=False（拦截，§6.2）+ Lt 驻留报告；D：官方 cublas 族=True（预期） |
| cudnn 判据 | mapped-but-never-executor | DT_NEEDED 结构（四配置含对照皆映射）+ flag off + E2==E3 digest 逐位同 + 审计零 cudnn kernel |
| kernel 审计（C） | **我方 kernel 在列** | gemm_sgemm_fp32 / gemm_f16_f32acc / flash_fwd_kernel<…half_t…> / _scaled_dot_product_attention_math / _flash_attention_forward；零 cudnn kernel；官方侧 CUPTI 空捕获（OQ-46） |
| gate trace（C） | **零命中** | LLM 路径全在 compat 面内 |
| DIGEST 逐位子集 | A==B 2/4，A==C 2/4（bonus） | E6fp16/E7bf16 逐位同（SA-0163 中小 half 形状恒延续）；E2/E3 fp32 末位差（Kahan vs 官方序，容差档判据） |

## 4. Stage C 结果（fuller LLM 负载）

电池：`bash src/foundation/tests/sa0164_run_scale.sh` → `logs/20261218-192355/`，
**VERDICT: SA0164-STAGE-C BATTERY PASS**。几何：4 层 × DIM=256 × FFN=1024 × 8 头，
VOCAB=256，SEQ=16（~3.3M 参数；无 HF 缓存 → 手工模型 = 任务书允许路径，真实权重 =
SA-0165）。

| 检查 | 配置 C（FULL compat） | 对照 |
|------|------------------------|------|
| S1 fp32 prefill（16 token） | max_err=5.72e-06 | 官方 5.96e-06（容差内，量级同）；DIGEST 末位差（fp32 序） |
| S2 fp32 **24-token** decode | **== CPU 精确** [66,54,245,92,68,66,54,245,92,68,66×13] | 四配置逐 token 同 |
| S3 fp16 FLASH + 8-token | rel=1.74e-03；decode == fp32 前 8 token | 官方 rel 同值；DIGEST 末位差（大形状 half 序——SA-0163 逐位=形状限定再证） |
| S4 bf16 FLASH 同形 | rel=1.51e-02；decode 同 | 官方 1.50e-02 |
| S5 溯源（C） | 官方 cublas 族 + cudart 全零 + 我方 + driver | cudnn mapped（结构） |
| A1-LDDEBUG / gate trace | cublas/cudart 零命中 / **零 gate** | cudnn trying 行 = 搜索尝试（无害，报告制） |
| 四配置 | **A/B/C/D 全 6/6，rc=0** | — |

## 5. 回归结果

**SA-0163 电池**（`build_compat163_cublas.sh --run` → `logs/20261218-192445/`）——**全绿**：

| 套件 | 结果 |
|------|------|
| 红线自检 | PASS（源级零 forward/官方头/dl*；零 CUDA NEEDED；58+21 精确导出面） |
| GPU GEMM 差分 A=B=C | **33/33 PASS × 三配置**（A 官方 / B cublas 对 / C FULL） |
| 逐位一致子集 | A==B 15/33，A==C 15/33（= SA-0163 记录恒——中小 half 形状） |
| 容差层 | 全检查在精度类容差内（双侧） |
| A1 官方 cublas 零加载 | maps：`A1-OFFICIAL-CUBLAS-LOADED: False` + LD_DEBUG 零命中 |
| SA-0161 Stage 1/1b 复跑 | IDENTICAL（双侧 rc=0） |

**SA-0162 电池**（`build_compat162.sh --run` → `logs/20261218-192546/`）——**全绿**：

| 套件 | 结果 |
|------|------|
| 红线自检 | PASS（106 导出面） |
| SA-0157/0158 回归三连 | mem **86/0** + ext **224/0** + mt **4/0** |
| x159 探针 | legacy801 **140/0** + default **LOUD-WALL 确认** |
| SA-0159 E2E（内存路径） | **IDENTICAL（逐字节）** + A1 官方 cudart 零加载 |
| SA-0160 响墙数据验证 | **KERNELS-RUN**（真启动出正确数据） |
| SA-0160 stage3 自有 kernel 差分 | IDENTICAL |
| SA-0160 健壮性 | **ROBUST-OK 双侧，日志逐字节同** |
| SA-0161 Stage 1/1b/2/4 | 全 **IDENTICAL**（s4 含 E5 溯源过滤） |
| SA-0161 Stage 3 六路由 | 全 IDENTICAL（flash max_err=9.77e-04 == 官方记录值） |
| SA-0162 funcattr 差分 | IDENTICAL（官方 == compat 逐字节） |
| flash gate trace | **零命中** |
| timing2 | 完成（信息轴） |

## 6. 关键发现（交 PM 策展）

1. **cudnn DT_NEEDED 结构事实（OQ-44）**：libcudnn.so.9 ∈ libtorch_cuda DT_NEEDED →
   import 即映射（官方对照同）——字面「cudnn 零映射」在此 torch 构建不可达（除非 cudnn
   stub soname 层 = cudnn phase 入口，超本单红线）。本单判据 = 「mapped but never
   executor」证据链：flag off + attention 数据验证 + E2==E3 digest 逐位同 + kernel 审计
   零 cudnn kernel。
2. **配置 B 拦截实锤（OQ-45）**：官方 cudart lazy 伴生链在我方 cublas 对上叠加时，官方
   libcublasLt 驻留、官方 libcublas 加载失败（cublasLtCtxInit 绑定到我方 Lt → undefined
   → fatal，LD_DEBUG 实锤）——soname 去重强到官方族无法叠加；目标配置 C 无官方 cudart →
   全零，干净。
3. **判据分层方法论（§2.5 理解文档）**：L1 计算路径 / L2 可去重库驻留 / L3 不可去重库
   驻留——本单三个探针 bug（tuple/cudnn 路径/子串混淆）全是分层不清的变体，官方侧冒烟
   + 阳性对照自校验全部当场捕获。
4. **kernel 审计正面证据**：gemm_sgemm_fp32 / gemm_f16_f32acc（我方继承 kernel）+
   flash_fwd_kernel / _scaled_dot_product_attention_math（torch kernel 路由）在列；零
   cudnn kernel——「谁计算了结果」有了直接目录。

## 7. 交付物清单

- E2E 脚本：src/foundation/tests/sa0164_e2e_ownstack.py（Stage A）/ sa0164_e2e_scale.py（Stage C）
- 电池：sa0164_run_e2e.sh / sa0164_run_scale.sh（单命令全电池）
- 探针：sa0164_sdpa_matrix.py（路由可用性，进程隔离）/ sa0164_cudnn_trigger.py（映射触发点）/ sa0164_kernel_audit.py（kernel 审计）
- 文档：docs/understanding/compat/llm-e2e-ownstack.md（六段式 + SA-0165 建议附录）+ 本报告
- 零产品代码改动（仅新增 tests/ + docs/；SA-0154~0163 逻辑零改动；venv/系统库零触碰）

## 8. 红线自检

| 红线 | 状态 | 证据 |
|------|------|------|
| 净室 §2（无反编译/提取官方二进制/SASS 逆向） | ✅ | 全部结论来自黑盒实测（跑 torch + maps/LD_DEBUG/审计/gate trace）+ 公开结构观测（readelf/nm 只读）+ 继承净室资产（src/kernels/ 只读重编）；未读官方实现/转发层 |
| 决策 3 绿地（零 forward/OPENCUDA_FORWARD/转发体 host/官方句柄耦合） | ✅ | 本单零产品代码改动（仅 tests/ 探针 + docs/）；build_compat162/163 红线自检照跑全 PASS |
| 不碰系统官方库（/usr/local/cuda-13.0） | ✅ | 仅 nvcc 工具链只读（SA-0163 构建复用）；官方对照实体 = venv wheel |
| 不做 venv 文件级替换 | ✅ | LD_PRELOAD 双 compat；venv 全程只读（import + nm/readelf + 跑探针） |
| 不实现 cudnn | ✅ | SDPA 路由 torch kernel 绕开；cudnn 判据 = mapped-but-never-executor（OQ-44 交 PM）；零 cudnn 符号实现 |
| 不追全 cublas surface | ✅ | 最小 LLM 路径即止（Stage B 零 gap——无需补符号） |
| 不改现有核心 | ✅ | git status 实证：仅新增 7 个 tests/ 脚本 + 2 个 docs/；SA-0154~0163 逻辑零改动；src/kernels/ 只读 |
| dlsym 只绑显式版本化符号名 | ✅ | 本单零新 dlsym（驱动绑定全在 ocrt 既有表） |
| GPU 跑前 nvidia-smi（串行） | ✅ | 每电池头部 nvidia-smi（~3202 MiB 桌面常驻/无计算任务）；电池串行 |
| 不自行 commit/push | ✅ | 工作树交付，PM 核验后落盘 |

## 9. 复跑命令

```bash
# WSL Ubuntu-24.04 内（GPU 跑前 nvidia-smi 确认空闲；串行）：
# 1) 重建双 compat（build-only + 红线自检）
bash src/foundation/compat/build_compat162.sh
bash src/foundation/compat/cublas/build_compat163_cublas.sh
# 2) Stage A 全电池（四配置 + 矩阵 + A1 双口径 + kernel 审计 + gate trace + 跨 run 比对）
bash src/foundation/tests/sa0164_run_e2e.sh
# 3) Stage C 电池（larger transformer + 24-token decode）
bash src/foundation/tests/sa0164_run_scale.sh
# 4) 回归
bash src/foundation/compat/cublas/build_compat163_cublas.sh --run   # SA-0163 A=B=C 33/33 + A1 + stage1/1b
bash src/foundation/compat/build_compat162.sh --run                 # SA-0160/0161/0162 全回归
```

## 10. SA-0165 建议（摘要——全文见理解文档附录）

**候选序（按价值排）**：

1. **真实大模型 scale-up**：KV-cache 增量解码（OQ-C——当前全序列重算，O(n²)→O(n)）；
   采样（multinomial/top-k——Philox 全局状态轴 = OQ-32 门候选触达点，先探针）；离线真实
   权重供给（venv 有 transformers 5.27 无 HF 缓存；GPT-2 random-weights via transformers
   = 架构级验证候选，无需下载）；更大手工模型（Stage C 形态直接放大）。
2. **cudnn phase**（若 PM 决策要生产性能平价 / 视觉 conv / 字面 cudnn 零映射）：入口 1 =
   cudnn stub soname 层（83 符号存在性强制 + 响亮 NOT_SUPPORTED——解 OQ-44 字面零映射 +
   「cudnn 不用即响亮失败」强制机制）；入口 2 = cudnnBackend graph API 真实现。
3. **性能**：batched 单次 launch（OQ-39）；GEMM host 开销计时；TF32 决策（OQ-41）；
   epilogue 族（OQ-43——真实模型融合 addmm+激活会触）。
4. **stub 族按需晋升**（OQ-42——LLM 前向零触达；真实负载若触按族晋升，kernel 资产在库）。
5. **VMM 分配器**（可选——优雅降级零性能代价实证，非阻塞）。

**风险排序**：① 真实权重供给（离线环境）> ② 采样轴 Philox 门（先探针）> ③ KV-cache 链
（预期通，未探）> ④ cudnn phase（独立大单）> ⑤ 其余已实核面无已知缺口。

> 净室声明：同理解文档（黑盒实测 + 公开结构观测 + 继承净室资产；未反编译/未提取官方
> 二进制/未读官方实现/未读转发层；venv 只读；系统库未触碰；LD_PRELOAD 零 venv 替换）。
