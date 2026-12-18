# docs/understanding/compat/llm-e2e-ownstack.md

> **族**：独立基座兼容层（compat）· LLM 路径 E2E on 我方全栈（culmination）。**状态**：SA-0164 首稿（2026-12-18）。
> 前置 = `cublas-gemm.md`（SA-0163：GEMM 独立性 + 附录）+ `llm-feasibility-probe.md`（SA-0161：Stage 4 模板 + 分发模型 + 附录 A）+
> `func-attr-promote.md`（SA-0162：flash 解 + O(1) 哈希）+ `compat-launch.md`（SA-0160：真启动引擎）。
> 六段式（目标边界 / 黑盒模型 / 差分验证记录 / 开放问题 / 坑 / 来源），每条结论标来源。
> PM 策展；SA 经 PM 提交发现。**附录 = SA-0165 建议**。

---

## 1. 目标边界

**本单（SA-0164 / T-foundation-llm-e2e-ownstack）= 独立基座第十一单 · culmination**：
把前十单已证的三大件——内存路径（SA-0159）+ 基础计算 kernel（SA-0160/0162）+ GEMM 独立性
（SA-0163）——串成**完整 LLM 路径端到端**：transformer 全栈（compat libcudart + compat
libcublas 对双 preload + SDPA 路由 torch kernel）decode == CPU/官方。

- **SDPA 路由决策（PM 已定——本单铁律）**：SDPA 路由到 **torch kernel**（我方栈），绕开
  cudnn（官方 wheel）——flash 首选（SA-0162 解）；manual/math/mem_efficient 备选；
  **cudnn SDPA 禁用**（`torch.backends.cuda.enable_cudnn_sdp(False)`，进程级，cuda init 前）。
  理由：full independence = 内存 + kernel + GEMM + attention 全经我方栈；cudnn = 独立 phase。
- **Stage A（核心）**：SA-0161 Stage 4 模板复跑（transformer 块 → 2 层 prefill → 贪心解码）
  经我方全栈 + 四配置层隔离（official / cublas 对 / FULL / cudart）+ A1 双口径
  + kernel 审计 + gate trace + 跨 run token/digest 比对。
- **Stage B（gap 按需）**：核心 LLM 路径实测**零 gap**（SA-0163 的 17 真实现 + 41 stub +
  106 cudart 符号全够用；零 symbol lookup error、零 gate 命中）——无需补符号。
- **Stage C（stretch）**：手工 larger transformer（4 层 × DIM=256 × FFN=1024 × 8 头，
  ~3.3M 参数）+ 更长解码（fp32 24-token）+ fp16/bf16 FLASH 变体，经我方全栈 decode == CPU。
  venv 有 transformers 5.27 但无 HF 缓存/模型（bounded：不下载；真实模型权重 = SA-0165）。

**不做**（bounded）：cudnn 实现（独立 phase；本单只证「mapped but never executor」）；
全 cublas surface（最小 LLM 路径即止）；KV-cache 增量解码 / 采样 / 真实模型权重（SA-0165）；
性能优化（信息轴计时非本单靶）；系统库/venv 触碰（LD_PRELOAD 零 venv 改动）。

**红线遵守**（任务书 §二）：净室 §2（官方符号名/签名 = 公开头 + 黑盒对照；继承自研 kernel =
净室资产；❌ 反编译/提取官方二进制/SASS 逆向）；决策 3 绿地（零 forward/OPENCUDA_FORWARD/
转发体 host/官方句柄耦合；对照官方 = TEST-ONLY）；不碰系统官方库（/usr/local/cuda-13.0 仅
nvcc 工具链只读；官方对照实体 = venv wheel）；不做 venv 文件级替换（venv 只读）；不实现
cudnn；不追全 cublas surface；不改现有核心（仅新增 tests/ 探针脚本 + 文档；SA-0154~0163
逻辑零改动；src/kernels/ 只读）；dlsym 纪律（本单零新 dlsym）；GPU 跑前 nvidia-smi（串行）；
不自行 commit/push。

---

## 2. 黑盒模型

### 2.1 LLM 路径分发模型 on 我方全栈（本单实证更新）

SA-0161 §2.1 的分发模型中「GEMM → 官方 wheel」一行被本单翻转为我方实现：

```
torch op                          → 库/路径                         → 本单实证状态
─────────────────────────────────────────────────────────────────────────────────────
matmul/mm/bmm/addmm/linear        → 我方 compat cublas 对            → ✅ 真跑（SA-0163 链：
   (GEMM 族，LLM 大头)               (17 真实现；kernel 审计见        kernel 名 gemm_sgemm_fp32 /
                                     §2.4：gemm_sgemm_fp32 /         gemm_f16_f32acc 实测在列)
                                     gemm_f16_f32acc 实测在列)
softmax/layernorm/gelu/argmax/    → torch 自有 kernel → SA-0160      → ✅ 真跑（回归全绿 +
embedding/cat/index/fill           stub 链 → O(1) 哈希 → ocrt        本单 E1-E7 数据验证）
                                   LaunchKernel
SDPA math (fp32 主路由)           → 纯 torch op（matmul+softmax）    → ✅ 真跑（矩阵 fp32 OK；
                                     → 我方 cublas + 原生 softmax      E2==E3 digest 逐位同）
SDPA flash (fp16/bf16)            → torch fatbin flash kernel        → ✅ 真跑（SA-0162 属性门
                                     → SA-0160 stub 链（属性门已晋升） 晋升；本单 E6/E7 + 矩阵 OK）
SDPA mem_efficient                → torch cutlass kernel → stub 链   → ✅ 真跑（矩阵三 dtype OK）
SDPA cudnn                        → 禁用（PM 铁律）                  → ❌ 不路由（flag off；
                                                                        kernel 审计零 cudnn kernel）
内存（empty/to/copy_/cpu）        → 我方 compat cudart（SA-0159）    → ✅ 真跑（VMM 门优雅降级）
驱动（唯一 NVIDIA 下端）          → /usr/lib/wsl/lib/libcuda.so.1    → ✅（ocrt dlopen）
```

### 2.2 加载/溯源模型 + cudnn DT_NEEDED 结构事实（本单核心新发现）

**结构事实 1（readelf 实核）**：`libtorch_cuda.so` 的 DT_NEEDED =
`libcudart.so.13 / libcublas.so.13 / libcublasLt.so.13 / libcudnn.so.9 / libnvrtc.so.13`
（23 条 NEEDED 之一族）。→ **官方 cudnn wheel 在 `import torch` 时即被映射**——与 SDPA
flag、与我方栈、与是否使用 cudnn **全部无关**（触发探针 T1 实证：import 即映射；官方
对照 run 同样映射）。

**结构事实 2（soname 去重的能力边界）**：LD_PRELOAD 双 compat 以 soname 去重满足
libtorch_cuda 的 NEEDED → **官方 cublas 族 + cudart 零加载**（maps + LD_DEBUG 双口径，
§3）。但 **cudnn 无我方 soname 提供者 → 无法去重 → 必然驻留**。字面「cudnn 零映射」在
此 torch 构建下不可达，除非：(a) 建 cudnn stub soname 层（83 符号存在性强制——RTLD_NOW，
SA-0159/0163 模型；= cudnn phase 入口，超出本单红线「❌ 不实现 cudnn」→ PM 决策）；或
(b) 接受「mapped but never executor」判据（本单采用：flag off + attention 数据验证 +
E2==E3 digest 逐位同 + kernel 审计零 cudnn kernel——§2.4）。

**结构事实 3（配置 B 的官方 Lt 驻留 + 官方 cublas 加载失败 = 拦截实证）**：配置 B
（仅 cublas 对 preload，cudart 官方）下，官方 cudart 的 import 期 lazy 伴生链映射官方
`libcublasLt.so.13`（驻留），而官方 `libcublas.so.13` **加载失败**——LD_DEBUG 实锤：
`libcublas.so.13: error: symbol lookup error: undefined symbol: cublasLtCtxInit, version
libcublasLt.so.13 (fatal)`：官方 cublas 的内部 `cublasLtCtxInit@libcublasLt` 引用被
**绑定到我方 preload Lt**（soname 拦截；我方 Lt 只导出 torch 引用的 21 符号，无此官方
内部符号）→ 官方 cublas 无法在我方对上叠加加载。进程存活（dlopen 失败被容纳），torch
全部调用由我方对服务（B 配置 E1-E7 数据全过）。**配置 C（目标）无官方 cudart → 无此
lazy 链 → 官方 cublas 族（classic + Lt）+ cudart 全零**——目标配置干净。

**映射触发点矩阵**（sa0164_cudnn_trigger.py 实测，官方侧 + FULL 侧）：

| 阶段 | 官方侧 | FULL compat 侧 |
|------|--------|----------------|
| T1 import torch | 官方 cublas/cublasLt/cudart + **cudnn.so.9**（DT_NEEDED） | 我方 cublas 对 + libocrt_compat（soname 去重）+ **cudnn.so.9**（无法去重） |
| T2 cuda.init | 不变 | 不变 |
| T3 matmul | 不变 | 不变 |
| T4 SDPA（cudnn off） | + **cudnn_graph.so.9**（dispatch 探测加载，flag off 亦触发） | + cudnn_graph.so.9（同） |

### 2.3 SDPA 路由模型（可用性矩阵实测）

sa0164_sdpa_matrix.py（进程隔离，SA-0161 stage-3 范式）× 官方/FULL 双侧：

| backend \ dtype | fp32 | fp16 | bf16 |
|-----------------|------|------|------|
| flash | **UNAVAILABLE**（torch kernel 需半精度——实测，非猜测） | OK（max_err=6.37e-04） | OK（4.69e-03） |
| mem_efficient | OK（1.07e-06） | OK（6.37e-04） | OK（4.69e-03） |
| math | OK（6.37e-07 官方 / 5.66e-07 FULL） | OK（4.84e-04） | OK（3.89e-03） |
| cudnn | **禁用**（PM 铁律；flag off 实证 E0） | — | — |

**双侧 max_err 逐格相同**（flash/mem_efficient 全同；math/fp32 末位差 = 我方 GEMM 累加
顺序——容差档内）→ 路由可用性是 torch 属性（两侧同），数据正确性两侧同证。

**路由策略（本单 E2E 采用）**：fp32 → `[FLASH, MATH]` 优先列（flash fp32 不可用 →
MATH 服务；纯 torch op → 我方 cublas + 原生 softmax = 全实证链）；fp16/bf16 → `[FLASH]`
强制（PM 首选路由；SA-0162 属性门已晋升）。EFFICIENT/fp32 不入模型检查（compat 下未测
组合——矩阵探针隔离覆盖；Stage A 模型跑在已证ground）。

**E2==E3 digest 逐位同**（官方侧 + FULL 侧皆然）：SDPA 路由（math）attention 输出与
manual attention（matmul+softmax+matmul）**逐位一致**——同输入同路径同结果；若 cudnn
（不同 tiling/累加）服务过 attention，逐位同不可能（强路径同一性证据）。

### 2.4 kernel 审计模型（torch profiler，FULL compat 侧）

sa0164_kernel_audit.py 实测（FULL compat）：
- **我方 GEMM kernel 名在列**：`gemm_sgemm_fp32`（fp32 mm/bmm 段）+ `gemm_f16_f32acc`
  （fp16 段）——继承净室 kernel（src/kernels/，重编 sm_89 cubin 嵌入）经 compat cublas +
  ocrt 真跑的**正面证据**（kernel 名 = 设备符号名，CUPTI 捕获）。
- **SDPA 路由 aten 路径在列**：`aten::_scaled_dot_product_attention_math`（fp32 段）+
  `aten::_scaled_dot_product_flash_attention` / `aten::_flash_attention_forward` /
  `pytorch_flash::flash_fwd_kernel<...cutlass::half_t...>`（fp16 段）——attention 由
  torch kernel（flash/math）服务，**非 cudnn**。
- **torch 原生 kernel 在列**：softmax_warp_forward / vectorized_elementwise / reduce_kernel
  等（经我方 SA-0160 stub 链 launch）。
- **零 cudnn kernel 签名**（cudnn_generated/xmma 等 grep 零命中）。
- **官方侧捕获为空**（CUPTI 在官方栈未产出事件——实测记录；原因未深究 bounded，OQ-46）。
  审计的证据意义在 compat 侧（「谁计算了结果」的正面目录）；官方侧结果对照由 digest
  承担（§3）。

### 2.5 判据分层（本单方法论沉淀）

「独立性」判据必须分层，否则假红或假绿（本单三个探针 bug 都是分层不清的变体）：

| 层 | 判据 | 方法 | 本单结果 |
|----|------|------|----------|
| L1 计算路径 | GEMM/attention/内存全经我方栈 | 数据验证（== CPU）+ digest + kernel 审计 | ✅ 全过 |
| L2 库驻留（可去重族） | 官方 cublas 族 + cudart 零映射 | maps + LD_DEBUG 双口径（soname 去重） | ✅ 零加载（配置 C） |
| L3 库驻留（不可去重族） | cudnn 零映射 | **不可达**（DT_NEEDED 结构事实）→ 降级为「mapped but never executor」 | ⚠ 驻留；L1 证据链覆盖其不用 |

---

## 3. 差分验证记录

**环境**（2026-12-18，与前十单同机）：WSL2 Ubuntu-24.04.5 · RTX 4070 Laptop（sm_89，
8188 MiB，跑前 ~3200 MiB 桌面常驻/无计算任务）· 驱动 617.14 · gcc 13.3.0 · nvcc 13.0.88 ·
PyTorch 2.14.1+cu130（venv 只读）。compat libcudart = `$HOME/ocrt-compat-build/
libocrt_compat.so`（build_compat162.sh 重建，md5 `01d2ccba931d60481b2357c9bc5df0f0` =
SA-0162 记录恒，确定性重建）；compat cublas 对 = `$HOME/ocrt-cublas163-build/
libcublas.so.13`（`04338379d950640bffc9e2d20ce29ac8`）+ `libcublasLt.so.13`
（`3d10b398910456e4e9b4deab040233ba`）= SA-0163 记录恒（build_compat163_cublas.sh 重建，
红线自检全 PASS：106 / 58+21 精确导出面）。
**复跑**：`bash src/foundation/tests/sa0164_run_e2e.sh`（Stage A 全电池）+
`bash src/foundation/tests/sa0164_run_scale.sh`（Stage C）+
`bash src/foundation/compat/cublas/build_compat163_cublas.sh --run`（SA-0163 回归）+
`bash src/foundation/compat/build_compat162.sh --run`（SA-0160/0161/0162 回归）。
**日志**：`$HOME/sa0164-work/runs/<ts>/` + `$HOME/sa0164-work/smoke/`（仓库外）。

**Stage A 电池（终态，`logs/20261218-191951/`，VERDICT: PASS）**：

| 套件 | 结果 | 覆盖 |
|------|------|------|
| 双 compat 重建 | **md5 恒**（= SA-0162/0163 记录） | libcudart `01d2ccba…` + cublas 对 `04338379…`/`3d10b398…`；红线自检全 PASS（106 / 58+21 导出面） |
| SDPA 可用性矩阵 | **9 格 × 双侧全记录** | flash/fp32 UNAVAILABLE（torch 需半精度）；其余 8 格 OK；双侧 max_err 逐格同（math/fp32 末位差 = 我方 GEMM 序，FULL 侧 5.66e-07 反更优） |
| **E2E × 四配置** | **A/B/C/D 全 9/9 PASS，rc=0** | E0 flag（cudnn-sdp=False）/ E1 块 / E2 prefill 路由 / E3 manual / E4 3-token / E5 8-token / E6 fp16 FLASH / E7 bf16 FLASH / E8 溯源 |
| **decode == CPU** | **E4 [11,55,49] / E5 [11,55,49,55,49,55,49,49] 精确** | 且四配置逐 token 相同（Part 6）；E4 == SA-0161 历史记录 [11,55,49]（连续性） |
| fp16/bf16 端到端 | **E6 rel=1.35e-03 / E7 rel=1.21e-02；decode [11,55,49] 四配置同** | FLASH 强制路由（SA-0162 属性门链）；NEAR-TIE 诊断 0 行 |
| **A1 双口径（配置 C = 目标）** | **官方 cublas 族 + cudart 全零加载** | maps：E8-OFFICIAL-CUBLAS=False / CUBLASLT=False / CUDART=False + OWN 全 True + driver True；LD_DEBUG：`nvidia/cu13/lib/libcublas*`/`libcudart` 零命中 + 我方三库 init 阳性证据 |
| A1（对照/隔离配置） | **判据分层实证** | A（官方对照）：全 True（探针不瞎——自校验）；B：官方 classic cublas=**False**（加载失败=拦截，§2.2 事实 3）+ 官方 Lt 驻留（报告）；D：官方 cublas 族=True（预期，cudart 隔离配置） |
| cudnn 判据 | **mapped-but-never-executor** | cudnn.so.9 import 即映射（DT_NEEDED，四配置含官方对照皆然）+ cudnn_graph SDPA dispatch 探测加载；**零 cudnn kernel**（审计）+ flag off + E2==E3 digest 逐位同 |
| **kernel 审计（C 侧）** | **我方 kernel 名在列** | fp32：`gemm_sgemm_fp32`；fp16：`gemm_f16_f32acc` + `pytorch_flash::flash_fwd_kernel<…cutlass::half_t…>` + `aten::_scaled_dot_product_flash_attention`/`_math`；torch 原生 kernel（softmax_warp_forward 等）在列；**零 cudnn kernel 签名**；官方侧 CUPTI 空捕获（OQ-46，记录） |
| gate trace（C） | **零 GATE 命中** | LLM 路径全在 compat 面内（SA-0161 Stage 4 先例延续） |
| DIGEST 逐位子集 | **A==B 2/4，A==C 2/4**（bonus） | E6fp16/E7bf16 逐位同（WMMA vs 官方中小 half 形状恒——SA-0163 15/33 子集延续）；E2/E3 fp32 末位差（Kahan vs 官方序，双侧容差内，SA-0163 OQ-38 判据） |

**Stage C 电池（终态，`logs/20261218-192355/`，VERDICT: PASS）**：

手工 larger transformer（4 层 × DIM=256 × FFN=1024 × 8 头，VOCAB=256，SEQ=16，
~3.3M 参数——LLM-shaped 非 LLM-sized；venv 有 transformers 5.27 但无 HF 缓存/模型，
bounded：不下载，真实权重 = SA-0165）：

| 检查 | 结果（配置 C = FULL compat） | 对照 |
|------|------------------------------|------|
| S1 fp32 prefill（16 token，SDPA 路由） | max_err=**5.72e-06**（官方 5.96e-06——双侧容差内，量级同） | DIGEST 末位差（fp32 累加序——SA-0163 OQ-38 判据） |
| S2 fp32 贪心 **24-token** decode | **== CPU 精确**：[66,54,245,92,68,66,54,245,92,68,66×13] | 四配置（A/B/C/D）逐 token 相同 |
| S3 fp16 FLASH prefill + 8-token decode | rel_err=**1.74e-03**（== 官方值）；decode 前 8 token == fp32 decode | DIGEST 末位差（大形状 half 累加序——SA-0163 逐位=形状限定再证） |
| S4 bf16 FLASH 同形 | rel_err=**1.51e-02**（官方 1.50e-02）；decode 同 S3 | 同上 |
| S5 溯源（配置 C） | 官方 cublas 族 + cudart **全零** + 我方栈 + driver；cudnn mapped（DT_NEEDED 结构） | A/B/D 各按判据（§3 Stage A 表同构） |
| A1-LDDEBUG（C） | cublas/cudart 零命中；cudnn init 行在 nvidia/cudnn/lib（结构）+ cu13 下 "trying file" 搜索尝试行（无害——该处无文件；报告制，§5 坑 7） | — |
| gate trace（C） | **零 GATE 命中** | — |
| 四配置 | **A/B/C/D 全 6/6 PASS，rc=0** | — |

**回归**：

- **SA-0163 电池**（`build_compat163_cublas.sh --run` → `logs/20261218-192445/`）——**全绿**：
  红线 PASS；GEMM 差分 **A=B=C 33/33 PASS**；逐位子集 A==B/A==C 15/33（= SA-0163 记录恒）；
  容差层全过；A1 `OFFICIAL-CUBLAS-LOADED: False` + LD_DEBUG 零命中；SA-0161 Stage 1/1b
  复跑 IDENTICAL（双侧 rc=0）。
- **SA-0162 电池**（`build_compat162.sh --run` → `logs/20261218-192546/`）——**全绿**：
  红线 PASS；mem **86/0** + ext **224/0** + mt **4/0** + x159 legacy801 **140/0** +
  x159 default LOUD-WALL 确认；A1 官方 cudart 零加载（LD_DEBUG）；SA-0159 E2E
  **IDENTICAL（逐字节）**；wall compat **KERNELS-RUN**；stage3 自有 kernel 差分
  IDENTICAL；robust **ROBUST-OK 双侧逐字节同**；SA-0161 Stage 1/1b/2/4 全 IDENTICAL
  （s4 含 E5 溯源过滤）；Stage 3 六路由全 IDENTICAL（flash max_err=9.77e-04 == 官方
  记录值）；flash gate trace **零命中**；timing2 完成。

**产物 md5**（`$HOME/sa0164-work/deliverables_md5.txt`）：compat 库 = 环境段三 md5（恒）；
探针脚本（本单新增，稳定指纹）：sa0164_e2e_ownstack.py `79a5e6f9…` / sa0164_e2e_scale.py
`5b878bba…` / sa0164_run_e2e.sh `ae3579bc…` / sa0164_run_scale.sh `dfaefbcd…` /
sa0164_sdpa_matrix.py `edb23bf3…` / sa0164_cudnn_trigger.py `926510b2…` /
sa0164_kernel_audit.py `8eab33cd…`（文档为活文档，md5 以落盘时为准）。

**迭代史**（爱迪生记录，失败也是数据——全部被「官方侧先冒烟」纪律当场捕获，未污染基座信号）：
- **E2E v1**：sdpa_kernel 传 tuple → AssertionError（torch 要 list）——官方冒烟即捕获；
  同时发现 cudnn wheel 路径 = `nvidia/cudnn/lib`（非 cu13）→ E8 首版模式漏检已映射
  cudnn（假零加载风险）——官方冒烟的 E8 输出（cudnn 映射行 vs flag False）暴露；
  topk 索引错（values[0] vs values[0,0]）——E6/E7 冒烟捕获。三修后官方侧 9/9。
- **电池 v1**：配置 B 8/9——E8 子串混淆（"libcublas" ⊂ "libcublasLt"）把配置 B 的官方
  Lt 驻留误读为「官方 classic cublas 加载」→ 假红。修检测（classic/Lt 分列）+ 复跑 B
  9/9。**顺带挖出结构事实 3**（官方 cudart lazy 链 + 官方 cublas 加载失败 = 我方 Lt
  soname 拦截实锤，LD_DEBUG 第 187 行）——假红修到根反而产出新知识（§5 坑 3）。
- **kernel 审计 v1**：官方侧捕获为空（CUPTI）——记录为局限（OQ-46），审计证据以 compat
  侧为准（正面目录）+ digest 对照（结果层）。
- **Stage C 电池 v1**：唯一 FAIL = A1-LDDEBUG cudnn 硬检查假红——grep 命中 LD_DEBUG 的
  "trying file" 搜索尝试行（RUNPATH 候选，文件不存在）而非成功加载；且 cudnn 本属结构
  驻留族（DT_NEEDED）应报告制。修检测逻辑到根（trying/init 分行 + 硬检查限可去重族）→
  复跑全绿（§5 坑 7）。四配置 6/6 在 v1 即全过（假红仅在检查段）。

---

## 4. 开放问题

- **OQ-44（新，交 PM 策展）**：cudnn「零加载」判据分层——L2 字面零映射在此 torch 构建
  不可达（libcudnn.so.9 ∈ DT_NEEDED(libtorch_cuda)，import 即映射，官方对照同）；本单
  采用 L3「mapped but never executor」判据（flag off + 数据验证 + E2==E3 digest + kernel
  审计零 cudnn kernel）。若 PM/后续要求字面零映射：入口 = cudnn stub soname 层（83 符号
  存在性强制 + 响亮 NOT_SUPPORTED——SA-0159/0163 模型；= cudnn phase 第一步，超本单
  「❌ 不实现 cudnn」边界 → 需显式授权）。
- **OQ-45（新）**：配置 B 官方 Lt 驻留 + 官方 cublas 加载失败（拦截）——机制 = 官方 cudart
  import 期 lazy 伴生链（仅官方 cudart 在场时触发；配置 C 无官方 cudart → 全零）。对目标
  配置 C 无影响；对「混合栈」语义（我方 cublas + 官方 cudart 共存）是重要边界数据：官方
  cublas 无法在我方 Lt 上叠加加载（内部符号缺口）。是否值得产品化「拦截」语义 = PM 决策。
- **OQ-46（新）**：torch.profiler CUDA 捕获在官方侧为空（CUPTI 未产出事件；compat 侧正常）
  ——原因未深究（bounded：审计证据以 compat 侧为准）。若未来需要官方侧 kernel 目录对照，
  需先解 CUPTI 官方栈问题。
- **OQ-39/40/41/42/43（沿 SA-0163，不变）**：batched 单次 launch / Lt heuristic 真语义 /
  TF32 math mode / stub 族按需晋升 / epilogue 族（RELU/GELU 融合——本单 E2E 未触；真实
  模型若用融合 addmm+激活会触 → SA-0165 候选）。
- **OQ-C（沿 SA-0161，本单再证）**：解码 = 全序列重算（prefill 形态）+ 贪心 argmax；
  KV-cache 增量 / 采样（multinomial/top-k，Philox 全局状态轴 = OQ-32 门候选触达点）/
  真实模型权重未探 → SA-0165。
- **OQ-31/32/34/35/36/37（沿 SA-0160/0162，不变）**：本单 LLM 路径零门命中（gate trace
  实证）——均未触。
- **OQ-17/15/16/23/1/6/25/26/27/29/30（沿前单，不变）**。

---

## 5. 坑（最贵的知识）

1. **sdpa_kernel 只收 list（tuple → AssertionError）**：`sdpa_kernel([BE1, BE2])`；
   传 tuple 直接断言失败。官方侧冒烟一发即捕获（坑 4 纪律的价值：探针 bug 不污染基座
   信号——若直接上 compat，6 个 EXC 会被误读为基座缺口）。
2. **cudnn wheel 路径 = `site-packages/nvidia/cudnn/lib`（不是 nvidia/cu13/lib）**：
   E8 首版用 cu13 模式检 cudnn → 已映射的 cudnn 被漏检（**假零加载**——最危险方向的
   探针 bug：把「有」读成「无」）。修法：路径模式必须实测（本单 E8 输出映射行 + flag
   对照当场暴露）。教训：**零加载断言的检测模式要先用「已知阳性」样本校准**（官方对照
   run 就是阳性样本——E8 设计为对照侧必须看见官方库，否则探针瞎）。
3. **「libcublas」是「libcublasLt」的子串——classic/Lt 检测必须分列**：配置 B 的官方
   Lt 驻留被首版检测误读为「官方 classic cublas 加载」→ 假红（电池 v1 唯一 FAIL）。
   修法：`"libcublas.so"` / `"libcublasLt.so"` 精确分列。**假红修到根产出新知识**：
   排查过程中发现结构事实 3（官方 cudart lazy 链 + 官方 cublas 在我方 Lt 上加载失败 =
   soname 拦截实锤）——比原断言更有价值。教训：失败信号先归因（探针 or 基座 or 结构
   事实），再修。
4. **「零加载」判据必须分层（L2 可去重族 vs L3 不可去重族）**：soname 去重只对「我方有
   提供者」的 soname 有效（cublas 族/cudart）；cudnn 无提供者 → DT_NEEDED 必然驻留。
   把 L3 当 L2 断言 = 假红；把 L3 悄悄当 L2 报「全零」= 假绿/不诚信。正确形态 = 分层
   报告 + L3 用「mapped but never executor」证据链（flag + 数据 + digest + kernel 审计）。
5. **topk 索引**：`torch.topk(x[:, -1, :], 2)` 返回 shape (1, 2)——取 `values[0, 0]`
   /`values[0, 1]`，不是 `values[0]`/`values[1]`（后者 IndexError）。NEAR-TIE 诊断的
   小坑，官方冒烟捕获。
6. **torch.profiler CUDA 捕获官方侧为空**（CUPTI 在官方栈未产出；compat 侧正常）——
   如实记录为局限（OQ-46），不硬凑对照。审计的正面证据（我方 kernel 名在列）在 compat
   侧已足够；结果层对照由 digest 承担。
7. **LD_DEBUG 的 "trying file" 是搜索尝试，不是加载——判绿逻辑必须区分**：加载器对
   dlopen'd 库会沿 RUNPATH 逐目录 "trying file="（候选路径不存在也照打日志）；成功加载
   的信号是 "calling init:"。Stage C 电池首跑对 cudnn 硬失败检查 `grep 'nvidia/cu13/
   lib/libcudnn'` 命中了 `trying file=.../nvidia/cu13/lib/libcudnn_graph.so.9.24.0`
   （RUNPATH 搜索尝试——该处无此文件，成功 init 在 nvidia/cudnn/lib）→ **假红**
   （SA-0162 坑 8 家族：判绿逻辑也是被测物）。修法到根：cublas/cudart（可去重族，配置 C
   下连搜索尝试都为零——soname 去重在搜索前满足 NEEDED）保留宽 grep 硬检查（最强形态：
   零尝试）；cudnn（DT_NEEDED 结构驻留）改报告制 + 区分 trying/init 行。**教训：LD_DEBUG
   证据要按行类型解读（trying ≠ init）；硬检查只用于「可去重族」，结构驻留族报告制。**
8. **PowerShell 吃 `$`/管道/引号（坑④家族 ×N 复发）**：含 `$` 的命令一律脚本文件化或
   走无 `$` 形式（本单全部实验经 wsl bash -lc 无 `$` 命令或脚本文件）。

---

## 6. 来源

| 结论 | 来源 |
|------|------|
| LLM 路径 E2E 全过（Stage A 9/9 × 四配置 + Stage C） | `sa0164_e2e_ownstack.py` / `sa0164_e2e_scale.py` → 电池 `sa0164_run_e2e.sh` / `sa0164_run_scale.sh` → 日志 `$HOME/sa0164-work/runs/<ts>/` |
| SDPA 路由决策执行（cudnn flag off + 矩阵 + E2==E3 digest） | `sa0164_sdpa_matrix.py`（进程隔离矩阵）+ E0 flag 输出 + E2/E3 digest 对照（电池日志） |
| cudnn DT_NEEDED 结构事实 | `readelf -d libtorch_cuda.so`（NEEDED 族）+ `sa0164_cudnn_trigger.py`（T1-T4 触发点矩阵，官方/FULL 双侧） |
| 配置 B 官方 Lt 驻留 + 官方 cublas 加载失败（拦截） | 电池 B LD_DEBUG（`B_lddebug_import.log` 第 164-187 行：官方 Lt init + `cublasLtCtxInit` fatal）+ B.log E8 映射清单 |
| A1 双口径（cublas 族 + cudart 零加载；配置 C） | E8 maps（每 run）+ 电池 Part 3 LD_DEBUG=libs（`nvidia/cu13/lib/libcublas*` / `libcudart` 零命中 + 我方路径 init 阳性证据） |
| kernel 审计（我方 GEMM kernel 名 + flash/math aten 路径 + 零 cudnn kernel） | `sa0164_kernel_audit.py` → 电池 Part 4（`kernel_audit_compat.log`） |
| 零 gate 命中 | 电池 Part 5（OCRT_COMPAT_GATE_TRACE=1，`C_gatetrace.log` 零 GATE 行） |
| decode == CPU（3/8/24-token）+ 跨 run token 一致 | E4/E5/S2 断言 + 电池 Part 6 跨配置比对 |
| 回归全绿（SA-0163 A=B=C 33/33 + SA-0161 Stage 1/1b + SA-0160/0162） | `build_compat163_cublas.sh --run` → `logs/20261218-192445/` + `build_compat162.sh --run` → `logs/20261218-192546/`（§3 回归段） |
| 双 compat 重建确定性（md5 恒） | build_compat162.sh / build_compat163_cublas.sh 重建输出（§3 环境段） |

> 净室声明：以上全部来自**黑盒实测**（跑 torch 看报错/数据 + maps/LD_DEBUG 溯源 + kernel
> 审计 + gate trace）、**公开结构观测**（readelf DT_NEEDED / nm 只读）、**继承自研净室
> 资产**（src/kernels/ 只读重编——SA-0163 资产复用）。未反编译、未提取官方二进制、未读
> 官方实现、未读转发层代码（src/forward/ 零触达）。compat 构建不给 CUDA include 路径；
> PyTorch venv 仅只读；系统官方库目录未触碰；LD_PRELOAD 零 venv 替换；零产品代码改动
> （仅 + tests/ 探针脚本 + 文档）。

---

## 附录：SA-0165 建议（真实大模型 scale-up / cudnn phase / 性能）

### A.1 本单已备（SA-0165 的起点）

1. **LLM 路径 E2E 范式已固化**：四配置层隔离 + A1 双口径 + kernel 审计 + gate trace +
   跨 run token/digest 比对 + SDPA 可用性矩阵（进程隔离）——新负载（更大模型/真实权重/
   KV-cache/采样）直接复用此电池形态。
2. **判据分层方法论（§2.5）**：L1 计算路径 / L2 可去重库驻留 / L3 不可去重库驻留——
   后续任何「独立性」申报按此分层，防假红假绿。
3. **结构事实清单**：cudnn DT_NEEDED（OQ-44）/ 配置 B 拦截语义（OQ-45）/ CUPTI 官方侧
   空捕获（OQ-46）——都已实测在案，SA-0165 不必重探。
4. **已证能力面**：内存 + kernel（含 flash 属性门）+ GEMM（fp32/fp16/bf16）+ SDPA 三路由
   全经我方栈；零 gate 命中；decode == CPU（最长 24-token）。

### A.2 SA-0165 候选序（按价值排）

1. **真实大模型 scale-up**（本单 Stage C 只到手工 3.3M 参数）：
   - KV-cache 增量解码（OQ-C——当前全序列重算；KV-cache = index/copy/cat 原生链，预期
     通；解码提速 O(n²)→O(n)）；
   - 采样（multinomial/top-k——Philox 全局状态轴 = OQ-32 symbol/global 门候选触达点，
     先探针后实现）；
   - 离线真实权重（venv 有 transformers 5.27 但无 HF 缓存；需离线权重供给方案——
     GPT-2 random-weights via transformers = 架构级验证候选，无需下载）；
   - 更大手工模型（本单 Stage C 形态直接放大：层数/维度/序列——已证 kernel 资产支持）。
2. **cudnn phase**（若 PM 决策要生产栈性能平价 / 视觉编码器 conv / 字面 cudnn 零映射）：
   - 入口 1：cudnn stub soname 层（83 符号存在性强制 + 响亮 NOT_SUPPORTED——解 OQ-44
     字面零映射；同时是「cudnn 不用即响亮失败」的强制机制）；
   - 入口 2：cudnnBackend graph API 真实现（torch 引用 83 符号；SA-0161 A.3 结论：最小
     LLM 非必需，生产平价 + conv 需）。
3. **性能**（信息轴 → 优化轴）：
   - batched 单次 launch（OQ-39——继承 kernel 无 strided-batch 形参；grid.z 扩展或新
     kernel，自研设计自由）；
   - GEMM host 开销计时（本单未系统计时；SA-0162 计时范式可复用）；
   - TF32 math mode 决策（OQ-41——跟随官方数值 or 维持真 fp32）；
   - epilogue 族（OQ-43——真实模型融合 addmm+激活路径会触 RELU/GELU epilogue）。
4. **stub 族按需晋升**（OQ-42——linalg/trsm/gemv/dot；LLM 前向零触达，真实负载若触按族
   晋升；kernel 资产 gemv/matvec/trmm/trsm/syrk/her 在库）。
5. **VMM 分配器**（可选——SA-0161 实证优雅降级零性能代价；非阻塞）。

### A.3 风险排序

① 真实模型权重供给（离线环境无 HF 缓存——供给方案先行）> ② 采样轴 Philox 门（OQ-32
候选触达，先探针）> ③ KV-cache 链（预期通，未探）> ④ cudnn phase（独立大单，PM 排期）
> ⑤ 其余已实核面无已知缺口。
