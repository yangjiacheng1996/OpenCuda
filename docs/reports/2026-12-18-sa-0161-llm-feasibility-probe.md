# SA-0161 报告 · T-foundation-llm-feasibility-probe（最小 LLM 可行性探测）

> **日期**：2026-12-18 · **SA**：SA-0161 · **分支**：13_0（开工 `git branch --show-current` 实证）
> **性质**：战略探测单（纯探测 + 分析，**零产品代码改动**；❌ 不实现 cublas/cudnn = SA-0162+）
> **理解文档**：`docs/understanding/compat/llm-feasibility-probe.md`（六段式 + 附录 A = SA-0162 scope 建议）
> **治理**：❌ 未自行 commit/push（PM 独立复跑核验后落盘）；交付说明全文发回会话。

---

## 〇、执行摘要（战略结论）

**当前基座（SA-0159 内存 + SA-0160 launch + compat libcudart 106 符号）已能端到端
跑最小 LLM 类负载**：Stage 1/1b/2/4 全过且 **compat ≡ 官方逐字节一致**；Stage 3 六
路由五过。**唯一功能缺口 = flash attention 的 `cudaFuncSetAttribute` 门（801 →
AcceleratorError，响亮非静默）**。

| # | 结论 | 证据 |
|---|------|------|
| 1 | GEMM（LLM 大头）在基座上真跑且逐字节正确 | Stage 1（9 检查）+ 1b（LLM 形状 7 检查）双侧 IDENTICAL |
| 2 | GEMM 能跑的**结构原因**：cublas/cublasLt/cudnn（wheel）**零 cudart 引用、dlopen 驱动**——compat 结构上不在其路径 | F3a/F3b nm 实核 + E5 溯源 |
| 3 | torch 自有 kernel（softmax/layernorm/激活/index/embedding）经 SA-0160 引擎真跑 | Stage 2（9 检查）双侧 IDENTICAL |
| 4 | attention：manual/math/mem_efficient/cudnn/default 全过；**flash = 唯一缺口**（cudaFuncSetAttribute 门） | Stage 3 六路由进程隔离 + gate trace 一发定位 |
| 5 | 端到端：transformer 块 → 2 层 prefill（默认调度=cudnn）→ 贪心解码 == CPU | Stage 4（5 检查）双侧一致（E5 溯源行设计性差异外） |
| 6 | **climb T=1148 cublas = 继承资产（自研 T）非转发**：核心 GEMM 族纯 T + calls=28024 实调；kernel 资产 src/kernels/gemm_*.cu（132 文件）；驱动无 GEMM 原语（0/728）→ 独立 GEMM = 自有 kernel + ocrtLaunchKernel | full_surface.csv + dod 报告 + git ls-files + F4 nm |
| 7 | OQ-33 细化：扫描开销**位置相关**（fill +25.5µs / softmax +8.4 / add ≈0）；cublas ≈0；分配器 ≈0；LLM 解码 ~0.4-2.5ms/token（可修：哈希集 O(1)） | timing2 P0-P5 分解 + compat_launch/reg 代码实核 |
| 8 | libcudart 收尾（VMM/symbol-global）**非阻塞**：LLM op 路径零 T3 门命中 | Stage 4 gate trace = 0 |
| 9 | cudnn **非最小必需**（math/mem_efficient/manual 全过）但默认调度用之（生产性能平价需）| Stage 3 + E5 cudnn_graph 映射实证 |

**SA-0162 scope 建议**（详见理解文档附录 A）：① 前置 = func/attribute 门晋升（flash
解封，机械）+ OQ-33 哈希集（机械）；② cublas Phase 1 = LLM 热 subset ~20 符号
（GemmEx/LtMatmul+heuristic/句柄流工作区），**继承 climb kernel 资产 + host 重接线
ocrt**（非从零）；③ Phase 2 = torch 引用全 surface 87 符号；④ cudnn 独立 phase
（PM 决策）；⑤ 差分范式 = 同输入 compat vs 官方 + 本单电池复跑。

---

## 一、环境

- WSL2 Ubuntu-24.04.5（kernel 6.18.58.1）· RTX 4070 Laptop（sm_89，8188 MiB）·
  驱动 617.14 · **PyTorch 2.14.1+cu130**（venv `/home/lucy/opencuda-venv-manual/`
  只读）· gcc 13.3.0。
- compat .so = `$HOME/ocrt-compat-build/libocrt_compat.so`（build_compat160.sh
  重建；md5 `a32b0a7f5f284fb3ee950ca872701dbc` = SA-0160 记录一致，确定性重建）。
- GPU 跑前 nvidia-smi：2657 MiB 桌面常驻 / 利用率 7% / 无计算任务（空闲确认）。
- 官方对照 = 无 preload 跑同脚本（**venv wheel cudart**，非系统库——E5 实证）。

## 二、方法

- **LD_PRELOAD 路线**（沿 SA-0159/0160）：compat = `LD_PRELOAD=libocrt_compat.so`；
  官方 = 无 preload。零 venv 改动。
- **数据验证型探针**（坑 7）：每检查对照 CPU fp32 参照（新 cuda 内存读作全零 →
  只捕异常会假阴性）；fp16/bf16 大 D 用相对容差（双侧一致即非缺口，绝对阈值按
  精度类校准）。
- **进程隔离**（响墙 abort 不可捕获）：Stage 3 每后端独立进程，退出码 + 尾标记 =
  缺口精确钉到单路由。
- **取证**：OCRT_COMPAT_GATE_TRACE=1（门符号定位）+ /proc/self/maps（库溯源）+
  nm/readelf（库引用图 + 驱动导出）+ 计时分解（OQ-33）。
- **差分判据**：compat vs 官方日志逐字节 diff（E5 溯源行设计性差异过滤）。

## 三、分阶段结果（全文日志）

### Stage 1 — GEMM 缺口（compat 侧；官方侧 md5 相同 = 511a077eb883aee48e424c7f723e956c）

```
S1 torch=2.14.1+cu130 cuda=13.0
[G1] OK 64x64@64x64 max_err=0.00e+00
[G2] OK matmul 32x48@48x16 max_err=0.00e+00
[G3] OK bmm 8x32x32 max_err=0.00e+00
[G4] OK linear 16x64->32 max_err=0.00e+00
[G5] OK mm fp16 max_err=7.69e-03
[G6] OK mm bf16 max_err=6.20e-02
[G7] OK mm 512x512 max_err=0.00e+00
[G8] OK A^T@B max_err=0.00e+00
[G9] OK addmm beta=2 alpha=0.5 max_err=0.00e+00
VERDICT: STAGE1-GEMM 9/9 PASS, 0 FAIL
```

**结论**：GEMM 全surface（mm/matmul/bmm/linear/addmm × fp32/fp16/bf16 × 转置操作数
× 512²）**compat ≡ 官方逐字节一致**。fp32 max_err=0（逐位）；fp16/bf16 误差 = 精度
特性（双侧同）。

### Stage 1b — LLM 规模形状（compat 侧；官方侧 md5 相同 = da1619471a8c90968c50d82e0466932a）

```
S1b torch=2.14.1+cu130
[L1] OK (1, 768)@(768, 768) float32 rel_err=0.00e+00
[L2] OK (1, 4096)@(4096, 4096) float16 rel_err=2.62e-04
[L3] OK (1, 4096)@(4096, 4096) bfloat16 rel_err=2.06e-03
[L4] OK (1, 4096)@(4096, 16384) float16 rel_err=2.48e-04
[L5] OK (8, 11008)@(11008, 44032) bfloat16 rel_err=1.97e-03
[L6] OK (512, 1024)@(1024, 1024) float16 rel_err=3.90e-04
[L7] OK (1, 8192)@(8192, 8192) float16 rel_err=3.61e-04
VERDICT: STAGE1b-LLM-SHAPES 7/7 PASS, 0 FAIL
```

**结论**：LLM 解码热路径（matvec 1×D@D×D，D=768/4096/8192）+ FFN（D→4D，11008 级）
+ prefill（512×1024）**双侧逐字节一致**。相对容差（|ref|max 归一；Corruption →
rel≈1.0 仍决定性捕获）。

### Stage 2 — 后端分流（compat 侧；官方侧 md5 相同 = 688c810369dfa3085e85cc13ffc6fbc0）

```
S2 torch=2.14.1+cu130
[B1] OK add/mul exact
[B2] OK sum=14.4338
[B3] OK softmax max_err=0.00e+00 rowsum=1.000000
[B4] OK layer_norm max_err=0.00e+00
[B5] OK nn.LayerNorm max_err=4.77e-07
[B6] OK gelu max_err=0.00e+00 relu exact
[B7] OK mm max_err=0.00e+00 (cublas boundary control)
[B8] OK index_select exact
[B9] OK embedding exact (LLM token lookup path)
VERDICT: STAGE2-BACKEND 9/9 PASS, 0 FAIL
```

**结论**：torch 自有 kernel（逐元素/reduce/softmax/layernorm/activation/index/
embedding）全过（SA-0160 引擎链）；mm 边界对照过（cublas 链）。**分流模型实证**：
GEMM 族 → cublas（wheel→驱动）；其余 → torch 自有 kernel（stub→引擎→驱动）。

### Stage 3 — attention 六路由（进程隔离；逐后端 compat vs 官方）

| 路由 | 官方 | compat | 判定 |
|------|------|--------|------|
| manual（matmul+softmax+matmul，fp32） | OK max_err=0.00e+00 | 同（md5 对同 4446d7f7…） | ✅ IDENTICAL |
| default（SDPA 自动调度） | OK max_err=1.07e-06 | 同（413b27ba…） | ✅ IDENTICAL |
| math（强制，fp32） | OK max_err=6.37e-07 | 同（425fe111…） | ✅ IDENTICAL |
| **flash（强制，fp16）** | **OK max_err=9.77e-04**（49edda2f…） | **rc=1 AcceleratorError**（94dc370e…） | ❌ **唯一缺口** |
| mem_efficient（强制，fp16） | OK max_err=9.77e-04 | 同（510ee610…） | ✅ IDENTICAL |
| cudnn（强制，fp16） | OK max_err=9.77e-04 | 同（2d4ba690…） | ✅ IDENTICAL |

**flash 缺口取证**（gate trace，`sa0161_forensic_flash_gate.sh`）：

```
[ocrt-compat] GATE cudaFuncSetAttribute -> cudaErrorNotSupported(801) [unimplemented; SA-0160/0161 scope]
torch.AcceleratorError: CUDA error: operation not supported
```

**结论**：flash-attn kernel 需 >48KB 动态 smem → torch launch 前调
`cudaFuncSetAttribute` 抬升 → T3 门 801 → C10 检查返回值 → AcceleratorError（响亮，
非静默）。**晋升路径已实核**：驱动导出 cuFuncSetAttribute/cuFuncGetAttribute/
cuOccupancy\* 全族 + SA-0160 物化句柄已有 → 机械晋升（SA-0162 前置）。晋升后 flash
launch 是否成功 = OQ-A（须复跑实证，不猜）。

### Stage 4 — 端到端最小推理（compat 侧全文；官方侧除 E5 溯源行外逐字节一致）

```
S4 torch=2.14.1+cu130
[E1] OK block LN→QKV→attn→out→res max_err=3.28e-07
[E2] OK 2-layer prefill (SDPA default) max_err=1.67e-06 shape=(1, 8, 64)
[E3] OK 2-layer prefill (manual attn) max_err=1.64e-06
[E4] OK greedy 3-token decode [11, 55, 49] == CPU
[E5] mapped-lib provenance:
  libcublas -> .../nvidia/cu13/lib/libcublas.so.13
  libcublas -> .../nvidia/cu13/lib/libcublasLt.so.13
  libcuda.so -> /usr/lib/wsl/drivers/nvcvi.inf_amd64_.../libcuda.so.1.1
  libcuda.so -> /usr/lib/wsl/lib/libcuda.so.1
  libcudnn -> .../nvidia/cudnn/lib/libcudnn.so.9
  libcudnn -> .../nvidia/cudnn/lib/libcudnn_graph.so.9
  libocrt_compat -> /home/lucy/ocrt-compat-build/libocrt_compat.so
E5 compat_loaded=True system_cudart_loaded=False
[E5] OK 7 mapped lib lines (compat=True)
VERDICT: STAGE4-E2E 5/5 PASS, 0 FAIL
```

**结论**：transformer 块（LN→QKV→attn→out→res）→ 2 层 mini-GPT prefill（SDPA 默认
调度 = **cudnn attention**，E5 cudnn_graph 映射实证）→ manual attention prefill →
贪心 3-token 解码 == CPU，**全过且双侧一致**。E5 溯源：compat_loaded=True、**系统
cudart 零加载**、cublas/cudnn 仍来自 venv wheel（compat 不碰）。

**gate trace（Stage 4）**：**LLM op 路径零 T3 门命中**（mempool/graph/IPC/peer/
symbol-global 均未触；仅 init 期 entrypoint 35 查询干净通过 = 分配器优雅降级）。

## 四、取证汇总

### 4.1 库引用图（F3a/F3b/F3c，nm/readelf 只读实核）

- **libcublas.so.13 / libcublasLt.so.13 / libcudnn.so.9：cudart 类未决引用 = 0**；
  DT_NEEDED 无 libcuda（dlopen 驱动；cublas→cublasLt 唯一库间依赖）。
- **libtorch_cuda.so 引用：cublas\* = 71 + cublasLt\* = 16 + cudnn\* = 83**；
  libc10_cuda.so = 0；libtorch_cuda_linalg.so = cublas\* 156（惰性，eager 闭包外）。
- torch 引用的 cublasLt 全清单（16）：cublasLtMatmul / AlgoCheck / AlgoConfig{Get,
  Set}Attribute / AlgoGetHeuristic / AlgoInit / MatmulDesc{Create,Destroy,SetAttribute}
  / Preference{Create,Destroy,SetAttribute} / MatrixLayout{Create,Destroy,SetAttribute}
  / GetVersion。cublas 热清单：Create/Destroy/SetStream/SetWorkspace/Get-SetMathMode/
  Get-SetPointerMode/GemmEx/GemmStridedBatchedEx/SgemmEx/Sgemm_v2 + BLAS-2/3 族。

### 4.2 驱动原语（F4/F5，nm 只读）

- WSL 驱动 728 T 导出中 **gemm/matrix 匹配 = 0** → 无 GEMM 原语。
- **cuFuncSetAttribute / cuFuncGetAttribute / cuOccupancy\*（6 个）全族导出** →
  func/attribute 门晋升路径实核。

### 4.3 OQ-33 计时分解（timing2，双侧）

| 段 | 官方 µs/iter | compat µs/iter | Δ | 解读 |
|----|------|------|------|------|
| P0 empty（无 kernel） | 1.5 | 1.3 | ≈0 | 分配器零开销（VMM 门优雅降级） |
| P1 full（fill） | 9.8 | 35.3 | **+25.5** | O(n) 扫描（节点尾部） |
| P2 add（out-of-place） | 8.9 | 8.4 | ≈0 | 扫描（节点头部） |
| P3 add_（in-place） | 9.9 | 8.7 | ≈0 | 同上（无分配） |
| P4 softmax | 10.2 | 18.6 | **+8.4** | 扫描（节点中部） |
| P5 mm（cublas） | 25.9 | 30.5 | ≈0（噪声） | **cublas 绕过 compat** |

**模型**：每次 launch O(n)=23718 链表扫描（compat_launch.c:482/508 + compat_reg.c:
336-387 代码实核，无缓存）；开销 = 位置相关（0-25.5µs）。LLM 解码每 token 数十~百
次原生 launch → ~0.4-2.5ms/token。修法 = token→node 哈希集 O(1)（token 即 node
指针，扫描仅验成员资格）。

### 4.4 cublas/cublasLt API 日志（死路，诚实记录）

CUBLAS_LOGINFO_DBG / CUBLAS_LOGDEST_DBG 与 CUBLASLT_LOG_LEVEL/MASK/FILE 在此 wheel
构建**均空输出**（日志未启用）→ 动态 per-op trace 不可得。替代：静态 nm 引用映射
（4.1）+ climb 时代 calls 画像（full_surface.csv：GemmEx=28024 / LtMatmul=50 /
SetStream=17 / Sgemm_v2=13 / LtMatmulDescSetAttribute=200 / PreferenceSetAttribute=
250 …）。局限：per-op 精确归因未得（shape/dtype 启发式相关）——SA-0162 如需可用
torch profiler 补（本单 bounded 不做）。

## 五、缺口图谱（按库分类 + 谁调用）

### libcudart（compat 106 符号）

| 符号/族 | 状态 | LLM 路径触达 | 谁调用 |
|---------|------|--------------|--------|
| **cudaFuncSetAttribute** | 门 801 | **触达（flash）** | torch flash-attn（>48KB smem 抬升） |
| cudaFuncGetAttributes / cudaOccupancy×2 | 门 801 | 未触（flash 候选） | torch kernel launch 配置查询 |
| mempool 族（9）/ graph（11）/ capture（6）/ IPC（5）/ peer（2） | 门 801 | **零触达** | （Stage 4 gate trace = 0） |
| symbol/global 族（OQ-32） | 门 801 | 零触达（采样路径候选） | torch.rand Philox 按参数传递 |
| cudaMemcpy2DAsync / ExC / Coop / HostFunc | 门/响墙 | 零触达 | torch 原生走 stub 路径 |
| 内存/流/事件/设备/pinned/launch 族 | 已实现（SA-0157~0160） | 触达且正确 | torch 分配器/流/sync/launch |

### cublas / cublasLt（官方 wheel — 当前经驱动直连）

| 项 | 状态 |
|----|------|
| 当前可行性 | ✅ 真跑（wheel→驱动；compat 零干扰；Stage 1/1b 逐字节正确） |
| 战略缺口 | **独立性**（项目目标 = 不依赖官方用户态库；wheel cublas = 官方实现） |
| SA-0162 符号面 | torch 引用 cublas 71 + Lt 16（4.1 清单）；LLM 热 subset ~20（附录 A.1） |
| climb 资产 | 核心 GEMM 族纯 T（GemmEx calls=28024 等）+ kernel src/kernels/gemm_*.cu（132 文件）+ host src/libcudart/cublas/（72）+ cublaslt/（9）；⚠ 句柄符号「强定义+转发体」历史注记 + 准入面待 PM 核实（OQ-B） |

### cudnn（官方 wheel — 当前经驱动直连）

| 项 | 状态 |
|----|------|
| 当前可行性 | ✅ 真跑（cudnn attention 过；SDPA 默认调度用之） |
| 最小必需性 | **非必需**（math/mem_efficient/manual 全过）；生产性能平价 + conv（视觉编码器）需 |
| SA-0162+ 符号面 | torch 引用 cudnn 83（cudnnBackend\* graph API + attention_forward4call + conv/RNN/CTC/batchnorm 族）；climb 资产 src/libcudart/cudnn/（80 文件） |

### torch 自有 kernel（SA-0160 引擎）

| 项 | 状态 |
|----|------|
| 已证 | fill/sum/arange/rand（SA-0160）+ add/mul/softmax/layernorm/gelu/relu/index_select/embedding/argmax（本单） |
| flash fwd kernel | 仅属性门阻（launch 本身未达，OQ-A） |
| 体量 | 476 fatbin / 23718 函数注册；引擎按需物化；OQ-33 扫描 = 性能项（非功能） |

## 六、SA-0162 scope 建议（摘要；全文 = 理解文档附录 A）

1. **前置（机械小改）**：① func/attribute 门晋升（cudaFuncSetAttribute/GetAttributes/
   Occupancy×2 → 驱动 cuFunc\*/cuOccupancy\* + 物化句柄）→ 复跑 Stage 3 flash（OQ-A）；
   ② OQ-33 哈希集（token→node O(1)）。
2. **cublas Phase 1（LLM 热 subset ~20 符号）**：GemmEx（fp32/fp16/bf16）+ LtMatmul
   +heuristic/desc/layout/preference 族 + Create/Destroy/SetStream/SetWorkspace/
   MathMode/PointerMode + GemmStridedBatchedEx/Sgemm 族。**路线 = 继承 climb kernel
   资产（重编 sm_89 → ocrtModuleLoadData → ocrtLaunchKernel）+ host 包装重接线
   ocrt**（非从零写 kernel；驱动无 GEMM 原语已实核）。
3. **cublas Phase 2**：torch 引用全 surface 87 符号（多数 climb 已 T，增量重接线）。
4. **cudnn**：独立 phase（PM 决策）——最小 LLM 非必需，生产平价/conv 需。
5. **差分范式**：同输入 compat vs 官方 cublas 逐位/容差 + 本单电池复跑（Stage 1/1b/
   3/4 保持 IDENTICAL，flash 晋升后转 PASS）。
6. **工作量**：前置 = 小；Phase 1 = 中-大（kernel 继承是厚资产，新做 = ocrt 重接线
   + 句柄状态机 + 差分电池）；Phase 2 = 中；cudnn = 大。
7. **阻塞性**：libcudart 收尾非阻塞（后置成立）；OQ-33 非阻塞但建议前置；唯一功能
   阻塞 = flash 属性门（前置即解，不阻塞 cublas phase 本身）。

## 七、交付物 + md5 + 复跑命令

**新增文件（零产品代码改动——git diff 只 + 探测脚本/文档）**：
- 探测脚本：`src/foundation/tests/sa0161_stage{1,1b,2,3,4}*.py`、
  `sa0161_timing{,2}.py`、`sa0161_run_probes.sh`、`sa0161_run_stage1b.sh`、
  `sa0161_run_timing2.sh`、`sa0161_forensic_flash_gate.sh`、
  `sa0161_forensic_func_driver.sh`、`sa0161_forensics_libs.sh`、
  `sa0161_collect_evidence.sh`、`sa0161_smoke_*.sh`。
- 文档：`docs/understanding/compat/llm-feasibility-probe.md`（六段式 + 附录 A）、
  本报告。

**md5**（`$HOME/sa0161-work/evidence_summary.txt`）：
- compat .so = `a32b0a7f5f284fb3ee950ca872701dbc`（= SA-0160 记录，确定性重建）。
- 全电池日志：s1 双侧 `511a077e…` · s2 双侧 `688c8103…` · s3 五路由对同 +
  flash 官方 `49edda2f…` / compat `94dc370e…` · s4 官方 `11a78808…` / compat
  `f908f7a5…`（E5 溯源行设计性差异）· s1b 双侧 `da161947…`。

**PM 复跑命令**（WSL Ubuntu-24.04，GPU 跑前 nvidia-smi 确认空闲）：
```bash
cd /mnt/d/workspace/github/OpenCuda
# 0) 重建 compat .so（红线自检 + 确定性 md5）
bash src/foundation/compat/build_compat160.sh
# 1) 全电池（Stage 1/2/3 六路由/4 + timing + cublas trace + gate trace）
bash src/foundation/tests/sa0161_run_probes.sh
# 2) LLM 形状（Stage 1b）
bash src/foundation/tests/sa0161_run_stage1b.sh
# 3) OQ-33 计时分解
bash src/foundation/tests/sa0161_run_timing2.sh
# 4) flash 缺口取证（gate trace）
bash src/foundation/tests/sa0161_forensic_flash_gate.sh
# 5) 库取证（cudart 引用图 + 驱动原语）
bash src/foundation/tests/sa0161_forensics_libs.sh
# 6) 证据汇总（md5 + 关键摘录）
bash src/foundation/tests/sa0161_collect_evidence.sh
```
**预期**：Stage 1/1b/2/4 IDENTICAL + 全 PASS；Stage 3 五路由 IDENTICAL + flash
官方 OK / compat AcceleratorError（cudaFuncSetAttribute 门）；timing fill +25µs /
softmax +8µs / add ≈0 / cublas ≈0；库取证 cublas/cudnn cudart 引用 = 0 + 驱动
GEMM 原语 = 0。

## 八、红线遵守自检

- ✅ 净室 §2：黑盒观察（跑 torch 看报错/数据 + gate trace + 计时 + 溯源）+ 公开
  文档（cublas/cudnn 符号语义 + smem 48KB 规则 + 驱动 API 范围）+ nm/readelf 只读；
  ❌ 反编译/提取官方二进制/SASS 逆向 = 零。
- ✅ 决策 3 绿地：❌ 未引用 src/forward/、❌ OPENCUDA_FORWARD\*、❌ 官方用户态库
  实现；climb 资产调研 = 仓库元数据事实（full_surface.csv/dod 报告/git ls-files/
  registry 条目），❌ 未读转发层代码。
- ✅ 不碰系统官方库（/usr/local/cuda-13.0 全程未触——官方对照 = venv wheel cudart，
  E5 实证）；❌ 不做 venv 替换（LD_PRELOAD 零 venv 改动；venv 仅只读）。
- ✅ 不实现 cublas/cudnn（零产品代码改动——git diff 只 + 探测脚本/文档；compat/ocrt
  零改）；不改现有核心（探测脚本全新增 src/foundation/tests/sa0161_\*）。
- ✅ GPU 跑前 nvidia-smi 空闲确认（2657 MiB 桌面常驻 / 7% / 无计算任务）；串行。
- ✅ 不自行 commit/push；不伪造（PM 独立复跑；全部数字有可复跑落点 = §七命令）。
