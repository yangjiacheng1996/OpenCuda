# docs/understanding/compat/llm-feasibility-probe.md

> **族**：独立基座兼容层（compat）· 最小 LLM 可行性探测（战略探测单）。**状态**：SA-0161 首稿（2026-12-18）。
> 前置 = `pytorch-mem-e2e.md`（SA-0159：内存路径 + §2.1 加载器现实 + §2.5 行为矩阵）+
> `compat-launch.md`（SA-0160：响墙 + 真启动引擎 + 阶段 2 路径图 + OQ-31~35）。
> 六段式（目标边界 / 黑盒模型 / 差分验证记录 / 开放问题 / 坑 / 来源），每条结论标来源。
> PM 策展；SA 经 PM 提交发现。**附录 A = SA-0162（cublas phase）scope 建议**。

---

## 1. 目标边界

**本单（SA-0161 / T-foundation-llm-feasibility-probe）= 战略探测单**：为「独立运行
大模型」的 cublas/cudnn 大 phase 实证定 scope。SA-0159 证内存路径、SA-0160 证基础
计算路径（kernel launch），但 **LLM 推理的大头是 GEMM（matmul → cublas/cublasLt），
尚未验证**。本单 = 爱迪生式实证探测：在当前基座上跑分阶段最小 LLM 类负载，发现
确切缺口。**纯探测 + 分析，零产品代码改动**（❌ 不实现 cublas/cudnn = SA-0162+）。

- **探测方法**：LD_PRELOAD compat vs 官方对照（无 preload），每阶段数据验证型探针
  （对照 CPU fp32 参照——坑 7：新 cuda 内存读作全零，只捕异常会假阴性）+ 进程隔离
  （响墙 abort 不可捕获 → 每后端独立进程）+ gate trace / 库溯源 / 计时取证。
- **分阶段**：Stage 1 GEMM（mm/matmul/bmm/linear/addmm，fp32/fp16/bf16）→
  Stage 1b LLM 规模形状（matvec 1×D@D×D，D=768/4096/8192；FFN D→4D；prefill；
  fp16/bf16）→ Stage 2 后端分流（逐元素/reduce/softmax/layernorm/activation/
  index/embedding vs matmul 边界对照）→ Stage 3 attention（manual/default/math/
  flash/mem_efficient/cudnn 六路由，逐后端进程隔离）→ Stage 4 端到端（transformer
  块 → 2 层 mini-GPT prefill → 贪心 3-token 解码 → 库溯源）。
- **分析产出**：缺口图谱（按库分类 + 谁调用）+ SA-0162 scope 建议（符号清单 +
  独立 GEMM 实现路线 + 工作量）+ cudnn 必需性 + libcudart 收尾阻塞性 + OQ-33
  性能预警。

**战略结论先行**（§2/§3 实证支撑）：

1. **当前基座已能端到端跑最小 LLM 类负载**——Stage 1/1b/2/4 全过且 compat ≡ 官方
   逐字节一致；Stage 3 六路由中五过。**唯一功能缺口 = flash attention 的
   `cudaFuncSetAttribute` 门（801 → AcceleratorError，响亮非静默）**。
2. **GEMM 为何能跑（结构发现）**：cublas/cublasLt/cudnn（nvidia wheel）**零 cudart
   引用、无 libcuda DT_NEEDED（dlopen 驱动）**——它们直连官方驱动，compat libcudart
   结构上不在其路径上 → 无干扰。GEMM/attention 经 wheel 库 → 驱动真跑；torch 自有
   kernel（softmax/layernorm/激活/reduce/index/embedding）经 SA-0160 引擎真跑。
3. **climb 时代 T=1148 计算面 cublas 函数 = 继承资产（自研 T），非转发**：核心 GEMM
   族（cublasGemmEx calls=28024 / cublasLtMatmul calls=50 / Sgemm_v2 calls=13 等）
   binding=T、notes 空（无转发注记）、框架实调验证；kernel 资产 = src/kernels/
   gemm_*.cu（132 文件）；host 包装 = src/libcudart/cublas/（72 文件）+ cublaslt/
   （9 文件）。**驱动无 GEMM 原语（0/728 导出）→ 独立 GEMM = 自有 kernel +
   ocrtLaunchKernel（SA-0160 链已证）**。
4. **OQ-33 性能图景（细化）**：每次 launch 注册表 O(n) 扫描真实存在且**位置相关**
   （fill +25.5µs 尾部 / softmax +8.4µs 中部 / add ≈0 头部，无缓存）；cublas launch
   ≈0 开销（绕过 compat）；分配器 ≈0 开销（VMM 门优雅降级无性能代价）。LLM 解码
   每 token 数十~百次原生 launch → 扫描开销 ~0.4-2.5ms/token（可修：token→node
   哈希集 O(1)，token 即 node 指针，扫描仅验成员资格）。
5. **cudnn 非最小必需**（math/mem_efficient/manual attention 全过）；但 torch SDPA
   默认调度选 cudnn（Stage 4 E5 溯源实证）→ 生产栈性能平价需 cudnn phase（PM 决策）。
6. **libcudart 收尾（VMM/symbol-global）非阻塞**：LLM op 路径零 T3 门命中（Stage 4
   gate trace = 0）；仅 flash 路径触 cudaFuncSetAttribute。

**不做**（bounded）：cublas/cudnn 实现（= SA-0162+）；多卡/NCCL；量化模型；KV-cache
增量解码（Stage 4 = prefill 形态 + 全序列重算解码）；真实大模型权重/权重下载；
cublas API 动态 per-op trace（wheel 构建日志 env 失效 = 死路，§5 坑 6——静态 nm
映射 + climb 时代 calls 画像替代）。

**红线遵守**（任务书 §二）：净室 §2（黑盒观察 = 跑 torch 看报错/数据 + 公开文档
= cublas/cudnn 符号语义 + 公开头）；绿地（零 forward/OPENCUDA_FORWARD；climb 资产
调研 = 仓库元数据/registry/docs 事实，❌ 未读转发层代码、❌ 未读 src/forward/）；
venv 只读（import + nm/readelf 扫描 + 跑探针，零改动）；系统官方库不碰
（/usr/local/cuda-13.0 未触——官方对照 = venv wheel cudart，E5 溯源实证）；LD_PRELOAD
零 venv 替换；GPU 跑前 nvidia-smi 确认空闲（2657 MiB 桌面常驻，无计算任务）；
不自行 commit/push。

---

## 2. 黑盒模型

### 2.1 LLM 算子路径分发模型（本单核心观测成果）

```
torch op                     → 库            → 路径                         → 基座状态
─────────────────────────────────────────────────────────────────────────────────────
matmul/mm/bmm/addmm/linear   → cublas/cublasLt → wheel 库 dlopen 驱动        → ✅ 真跑
   (GEMM 族，LLM 大头)          (官方 wheel)      （零 cudart 引用，结构上
                                                  不在 compat 路径上）
softmax/layernorm/gelu/relu  → torch 自有 kernel → nvcc stub → __cudaLaunchKernel
   /add/mul/sum/argmax/          (torch fatbin)     → 注册表 → 物化 →
   index_select/embedding/fill                       ocrtLaunchKernel        → ✅ 真跑
                                                                       （SA-0160 引擎）
SDPA manual/math/mem_efficient→ cublas + torch 自有 → 上述两链组合            → ✅ 真跑
SDPA cudnn (默认调度选它)     → cudnn (官方 wheel)  → wheel 库 dlopen 驱动    → ✅ 真跑
SDPA flash                    → torch 自有 kernel   → 同上 stub 链，但 launch  → ❌ 缺口
                                                     前需 cudaFuncSetAttribute
                                                     (MaxDynamicSharedMem >48KB)
                                                     → T3 门 801 → AccelError
```

**关键结构事实**（F3a/F3b nm 实核，§6 来源）：
- libcublas.so.13 / libcublasLt.so.13 / libcudnn.so.9：**cudart 类未决引用 = 0**；
  DT_NEEDED = libcublasLt（仅 cublas）+ librt/pthread/dl/m/gcc_s/c——**无 libcuda**
  （dlopen 驱动，libdl 在 NEEDED）。
- libtorch_cuda.so 引用 **cublas\* = 71 + cublasLt\* = 16 + cudnn\* = 83** 符号
  （全清单 §6/报告）；libc10_cuda.so = 0；libtorch_cuda_linalg.so = cublas\* 156
  （惰性加载，eager 闭包外——LLM 前向不触）。
- **compat libcudart（106 符号）与 cublas/cudnn 无交集** → LD_PRELOAD 对 GEMM 路径
  零干扰（实证：Stage 1/1b/3 compat ≡ 官方逐字节一致）。

### 2.2 加载/溯源模型（E5 /proc/self/maps 实证）

- **官方对照（无 preload）**：libcudart 来自 **venv wheel**
  （nvidia/cu13/lib/libcudart.so.13），**非系统库**（/usr/local/cuda-13.0 零映射）；
  cublas/cublasLt/cudnn/cudnn_graph 来自 venv wheel；libcuda 来自 WSL 驱动。
- **compat（LD_PRELOAD）**：libocrt_compat.so（soname libcudart.so.13）顶替 wheel
  cudart；**系统 cudart 零加载**；cublas/cudnn/cudnn_graph 仍来自 wheel（不变——
  compat 不碰它们）；libcuda 仍 WSL 驱动。
- **含义**：venv 自带 cudart wheel（torch 2.14.1+cu130 打包）——「官方 cudart」的
  实体在 venv 内而非系统目录；compat 以 soname 顶替之（SA-0159 A1 证据同口径）。

### 2.3 flash attention 缺口模型（唯一功能缺口，gate trace 实证）

- flash-attn kernel 需 **>48KB 动态共享内存** → torch launch 前调
  `cudaFuncSetAttribute(flash_kernel, MaxDynamicSharedMemorySize, N)` 抬升上限
  （公开事实：CUDA smem 默认 48KB，超限须显式抬升）。
- compat 侧 `cudaFuncSetAttribute` = T3 门（106 符号中 func/attribute 族 5 个之一）
  → 返 801 → torch C10 检查返回值 → **AcceleratorError（响亮，非静默）**。
- gate trace 实证：`[ocrt-compat] GATE cudaFuncSetAttribute -> cudaErrorNotSupported(801)`。
- **晋升路径已实核**：WSL 驱动导出 `cuFuncSetAttribute` / `cuFuncGetAttribute` /
  `cuOccupancy*` 全族（nm 实核）；SA-0160 引擎已物化函数句柄（materialized
  CUfunction）→ 门晋升 = 物化句柄 + 驱动直通（机械工作，SA-0162 前置）。
- **未决**：晋升属性门后 flash launch 本身是否成功（stub 路径 = 引擎已覆盖；若走
  cudaLaunchKernelExC = OQ-35 响墙边界）——探针死于属性门，未达 launch（§4 OQ-A）。

### 2.4 OQ-33 发射开销模型（细化，计时分解实证）

- compat launch 路径**每次**走注册表 O(n) 线性扫描（compat_launch.c:
  `compat160_reg_lookup_token/stub`，23718 节点链表遍历，g_reg_mtx，**无缓存**——
  代码实核）；token = node 指针（SA-0160），扫描仅验「是否合法注册节点」
  （防伪造/过期）。
- **开销位置相关**（timing2 分解，§3）：fill +25.5µs（节点在链表尾部）/ softmax
  +8.4µs（中部）/ add ≈0（头部）——同一 O(n) 扫描，命中位置决定成本。
- **cublas launch ≈ 0 开销**（mm 23.8→24.5µs = 噪声；绕过 compat 直连驱动）。
- **分配器 ≈ 0 开销**（torch.empty 1.5→1.3µs；VMM 门 801 → torch 优雅降级默认
  分配器，SA-0159 §2.3 entrypoint 35 查询实证——能力发现干净通过）。
- **LLM 解码外推**：每 token 原生 launch 数十~百次（小模型：LN×4 + 注意力 +
  残差 + 激活 + index/copy + 最终 norm；cublas launch 不计）→ 扫描开销
  ~0.4-2.5ms/token（位置相关均值）；1000 token 生成 +0.4-2.5s。**非主导**（cublas
  launch 本身 ~24µs/次同量级）但重负载前应修：token→node **哈希集 O(1)**（机械
  小改，SA-0162 前置或并行）。

### 2.5 climb 时代资产事实（「继承资产 vs 转发」调研，任务书指定）

> 调研方法 = 仓库元数据事实（docs/callgraph/full_surface.csv registry +
> docs/reports/2026-12-18-dod-feasibility.md + git ls-files 结构 + registry.jsonl
> SA-0153 条目）；**❌ 未读 src/forward/ 任何代码、❌ 未引用转发层**（决策 3）。

- **T/W 语义**（dod-feasibility.md）：T = 自研（独立实现），W = 转发。当前
  T=1148/1594（72.0%）/ W=446 / missing=0。446 W = 388 结构性永久（无公开 ABI
  148 + 不透明生命周期 105+54+32 + runtime 内部/宿主 39 + EP 10）+ 51 cublasXt
  多 GPU（待人类范围决策）+ 7 cublas policy-forward（用户选项 A）。
- **核心 GEMM 族 = 纯 T（继承资产，非转发）**：full_surface.csv 实核——
  cublasGemmEx [T, observed=1, **calls=28024**]（notes 空 = 无转发注记）、
  cublasLtMatmul [T, calls=50]、cublasLtMatmulAlgoGetHeuristic [T, calls=50]、
  cublasSgemm_v2 [T, calls=13]、cublasSgemmStridedBatched [T, calls=4]、
  cublasCreate_v2 [T, calls=2]、cublasSetStream_v2 [T, calls=17]、
  cublasGemmStridedBatchedEx [T]；全 \*gemm/\*gemm_v2/\*gemmEx/\*gemm3m/
  \*Batched/\*StridedBatched/\*GroupedBatched（C/D/H/S/Z）= T。
- **kernel 资产**（git ls-files 结构）：src/kernels/ = 132 文件，含
  gemm_kernel.cu / gemm_half_kernel.cu（fp16）/ gemm_fp64 / gemm_complex /
  gemm_3m / gemv_mixed / matvec_std / matvec_packed / trmm / trsm / syrk / her /
  mha_kernel / rnn_fwd / rnn_bwd / ctc / conv / im2col / reduce 等（kernel +
  launcher 三件套模式）。
- **host 包装资产**：src/libcudart/cublas/ = 72 文件（cublas_gemm_ex.cc 主实现 /
  cublas_gemm_batched_family / cublas_gemv_family / cublas_handle_lifecycle /
  cublas_handle_state / cublas_config_state …）+ cublaslt/ = 9 文件
  （cublaslt_matmul_execute / _heuristic / _desc / matrix_layout / _preference /
  matrix_transform）+ cudnn/ = 80 文件。
- **⚠ 细节（交 PM 核实）**：句柄管理类符号（cublasCreate_v2 / SetStream_v2 /
  SetWorkspace_v2）notes 带「**强定义+转发体（SA-0014/M2 历史形态，e3982b6）；
  binding=T + coverage=forwarded 配对 = 旧 doctrine；d_d 只管增量**」历史注记——
  这些符号的当前真实独立程度（纯自研 vs 仍含转发体）需 PM 从 SA 报告核实后
  方可复用。**计算主力（GemmEx/LtMatmul/Sgemm 族）notes 空 = 纯 T，无此疑虑**。
- **准入面细节**：climb 时代 T 实现为「hybrid 准入」模式（SA-0153：cublasLt-
  MatrixTransform 准入面 = v1 fp32/{COL,ROW}/{N,T}/HOST/batch1/非别名）——各符号
  的准入面（哪些 shape/dtype 真自研覆盖）需 PM 从 docs/reports/surface/SA-*.md
  核实（§4 OQ-B）。
- **驱动无 GEMM 原语**（F4 nm 实核）：WSL 驱动 728 T 导出中 gemm/matrix 匹配 = 0
  → 独立 GEMM 只能 = 自有 CUDA kernel + cuLaunchKernel（ocrt 链已证，SA-0160）。
- **旧架构 vs 新基座**：climb 时代实现构建于旧架构（官方栈在下）；新基座 = ocrt
  （仅驱动）。**kernel 设备代码 = 架构无关资产**（重编 sm_89 → ocrtModuleLoadData
  → ocrtLaunchKernel，SA-0160 引擎已证此链）；**host 包装需重接线**（旧架构假设 →
  ocrt）。继承的是「算法 + kernel + 准入面知识」，非「可直接链接的二进制」。

---

## 3. 差分验证记录

**环境**（2026-12-18，与前七单同机）：WSL2 Ubuntu-24.04.5（kernel 6.18.58.1）·
RTX 4070 Laptop（sm_89，8188 MiB，跑前 2657 MiB 桌面常驻/无计算任务）· 驱动
617.14 · **PyTorch 2.14.1+cu130**（venv 只读）· compat .so =
`$HOME/ocrt-compat-build/libocrt_compat.so`（build_compat160.sh 重建，md5
`a32b0a7f5f284fb3ee950ca872701dbc` = SA-0160 记录一致，确定性重建）。
**复跑**：`bash src/foundation/tests/sa0161_run_probes.sh`（全电池）+
`sa0161_run_stage1b.sh`（LLM 形状）+ `sa0161_run_timing2.sh`（计时分解）+
`sa0161_forensic_flash_gate.sh`（flash 缺口取证）+ `sa0161_forensics_libs.sh`
（库取证）。日志 `$HOME/sa0161-work/runs/`（仓库外）。

| 套件 | 结果 | 覆盖 |
|------|------|------|
| **Stage 1 GEMM** | **compat ≡ 官方逐字节一致，9/9 PASS** | mm/matmul/bmm/linear/addmm，fp32/fp16/bf16，512²，转置操作数（md5 双侧同 = 511a077e…） |
| **Stage 1b LLM 形状** | **compat ≡ 官方逐字节一致，7/7 PASS** | matvec 1×768/1×4096/1×8192、FFN 1×4096→16384、8×11008→44032、prefill 512×1024；fp32/fp16/bf16（相对容差，md5 双侧同 = da161947…） |
| **Stage 2 后端分流** | **compat ≡ 官方逐字节一致，9/9 PASS** | add/mul/sum/softmax/layer_norm/nn.LayerNorm/gelu/relu/mm(边界对照)/index_select/embedding（md5 双侧同 = 688c8103…） |
| **Stage 3 attention（6 路由）** | **5/6 compat ≡ 官方一致；flash = 唯一缺口** | manual/default/math/mem_efficient/cudnn 全过（md5 对同）；**flash：官方 OK（max_err=9.77e-04）vs compat AcceleratorError（cudaFuncSetAttribute 门 801）** |
| **Stage 4 端到端** | **compat ≡ 官方（E5 溯源行设计性差异外）5/5 PASS** | transformer 块 / 2 层 prefill（SDPA 默认=cudnn）/ prefill manual / 贪心 3-token 解码 [11,55,49]==CPU / 库溯源（E5：compat_loaded=True，系统 cudart 零加载，cudnn_graph 映射=默认调度用 cudnn attention） |
| **gate trace（Stage 4）** | **LLM op 路径零 T3 门命中** | mempool/graph/IPC/peer/symbol-global 门均未触（仅 init 期 entrypoint 35 查询干净通过） |
| **gate trace（Stage 3 flash）** | **cudaFuncSetAttribute → 801**（唯一门命中） | flash 缺口精确定位（§2.3） |
| **计时分解（OQ-33）** | fill +25.5µs / softmax +8.4µs / add ≈0 / cublas ≈0 / 分配器 ≈0 | timing2 P0-P5 双侧（位置相关扫描，§2.4） |
| **库取证（F3a/F3b/F3c/F4/F5）** | cublas/cublasLt/cudnn cudart 引用 = 0；无 libcuda NEEDED；torch_cuda 引用 cublas 71 + Lt 16 + cudnn 83；驱动 GEMM 原语 = 0/728 | nm/readelf 只读实核 |
| **cublas/cublasLt API 日志** | **死路**（CUBLAS_LOGINFO_DBG / CUBLASLT_LOG_\* 均空输出——wheel 构建未启用） | §5 坑 6；替代 = 静态 nm 映射 + climb calls 画像 |

**产物 md5**（`$HOME/sa0161-work/evidence_summary.txt`）：compat .so =
`a32b0a7f5f284fb3ee950ca872701dbc`；全电池日志 md5 表 + stage1b + timing 同文件。
**日志**：`$HOME/sa0161-work/runs/20261218-163926/`（全电池）+
`20261218-164448/`（stage1b 终态）。

**迭代史**（爱迪生记录，失败也是数据）：
- **冒烟 v1**（官方侧）：Stage 2 B8 index_select 设备错配 / Stage 3 default 分支
  生成器不一致 + 设备比较错 / Stage 4 ones(generator=) 不存在 + toks 1D→2D 维度
  错——4 个探针脚本 bug，官方侧先修（探针自身 bug ≠ 基座缺口，先分清）。
- **Stage 1b 容差 v1**：fp16/bf16 大 D 绝对容差（0.05/0.5）误报 5 FAIL——**双侧
  IDENTICAL 揭示是精度特性非 compat 缺口**（fp16/bf16 大 D 累加误差 ~0.06-1.0，
  官方同）→ 改相对容差（|ref|max 归一； Corruption → rel≈1.0 仍决定性捕获）。
  **教训：双侧一致即非缺口——容差校准错误不是基座信号**（§5 坑 5）。
- **flash 缺口**：全电池唯一 DIVERGENCE → 进程隔离把 abort/异常钉到单后端 →
  gate trace 一发定位 cudaFuncSetAttribute（§2.3）。
- **cublas API trace**：CUBLAS_LOGINFO_DBG / CUBLASLT_LOG_\* 双死路（wheel 构建
  未启用日志）→ 静态 nm + climb calls 画像替代（诚实记录局限，§5 坑 6）。
- **timing v1 异常**：T1 fill +28.8µs 但 T2 add +1.0µs（矛盾）→ timing2 六段
  分解 → 位置相关扫描模型（§2.4）——异常本身是线索，不是噪声。

---

## 4. 开放问题

- **OQ-A（新，SA-0162 前置验证）**：flash 属性门晋升后，flash launch 本身是否成功？
  探针死于 cudaFuncSetAttribute（801），未达 launch。若 flash kernel 走 stub 路径
  （引擎已覆盖）→ 晋升即通；若走 cudaLaunchKernelExC（OQ-35 响墙边界）→ 需 ExC
  转录。**SA-0162 晋升属性门后须复跑 Stage 3 flash 实证**（不猜）。
- **OQ-B（新，交 PM 核实）**：climb 时代 T 实现的**准入面**（各符号真自研覆盖的
  shape/dtype 子集——SA-0153 hybrid 模式）+ 句柄管理符号（Create/SetStream/
  SetWorkspace）「强定义+转发体」历史注记的当前真实独立程度——SA-0162 复用前
  须从 docs/reports/surface/SA-*.md + registry 核实（本单仅结构事实，未深读）。
- **OQ-C（新）**：Stage 4 解码 = 全序列重算（prefill 形态）+ 贪心 argmax；**KV-cache
  增量解码 / 采样（multinomial/top-k）/ 真实模型权重**未探（bounded）——SA-0162+
  若做真实模型，此轴须补探（KV-cache = index/copy/cat 原生链，预期通；采样 =
  Philox 全局状态轴，OQ-32 symbol/global 门候选触达点）。
- **OQ-33（细化，本单）**：扫描开销位置相关（0-25.5µs/launch）；修法 = token→node
  哈希集（O(1)）；**非阻塞**（cublas 主导 + 分配器零开销），但重负载前应修。
  是否 SA-0162 前置 = PM 决策（本单建议：前置——机械小改，解除重负载顾虑）。
- **OQ-32（沿 SA-0160，本单更新）**：symbol/global 族门——LLM 前向路径**未触**
  （torch.rand Philox 按参数传递 + Stage 4 零门命中实证）；**采样路径候选触达**
  （OQ-C）——非阻塞，维持后置。
- **OQ-31/34/35（沿 SA-0160，不变）**：v2 包装 / module 生命周期 / ExC-Coop——
  本单 LLM 路径未触（Stage 4 零门命中 + 零响墙）。
- **cudnn 必需性（本单结论，交 PM 决策）**：最小 LLM **非必需**（math/mem_efficient/
  manual 全过）；但 torch SDPA 默认调度 = cudnn（E5 实证）→ 生产栈性能平价 +
  conv 类（视觉编码器）需 cudnn phase。SA-0162 scope 含不含 cudnn = PM 决策。
- **libcudart 收尾（本单结论）**：**非阻塞**（VMM 分配器优雅降级零开销 + symbol/
  global 未触 + LLM 路径零门命中）——SA-0162 后置成立。
- **OQ-17/15/16/23/1/6/25/26/27/29/30（沿前单，不变）**。

---

## 5. 坑（最贵的知识）

1. **双侧一致即非缺口**：Stage 1b 容差 v1 误报 5 FAIL——但 compat ≡ 官方逐字节
   一致揭示是**精度特性**（fp16/bf16 大 D 累加误差）非基座缺口。**差分探测的
   判据是「compat vs 官方差异」，不是「绝对阈值」**——绝对容差须按精度类校准
   （相对 |ref|max 归一，Corruption → rel≈1.0 仍决定性）。先修探针再读信号。
2. **响墙 abort 不可捕获 → 进程隔离是缺口定位的前提**：Stage 3 若单进程跑六后端，
   flash 的 AcceleratorError/abort 会吞掉后续路由。逐后端独立进程 + 退出码 +
   尾标记 = 缺口精确钉到单路由（本单 flash 定位范式）。
3. **gate trace 一发定位门符号**：OCRT_COMPAT_GATE_TRACE=1 把「801 是哪个符号」
   从猜测变实证（cudaFuncSetAttribute）——**响墙/门的诊断 env 是探测单的第一
   取证工具**，先于任何符号猜测。
4. **探针脚本 bug ≠ 基座缺口**：冒烟 v1 四错（设备错配/生成器/维度/不存在 API）
   全在探针自身——**官方侧先冒烟**（无 preload 跑通 = 探针正确），再上 compat
   差分；否则把探针 bug 读成基座缺口（假信号）。
5. **计时异常是线索不是噪声**：timing v1「fill 慢 add 不慢」矛盾 → 分解实验 →
   位置相关扫描模型（OQ-33 细化）。**异常数据指向隐藏机制**（此处 = 注册表链表
   顺序），直接丢弃 = 丢知识。
6. **wheel 构建可能禁用日志 env**：CUBLAS_LOGINFO_DBG / CUBLASLT_LOG_\* 全空输出
   ——公开文档记载的 cublas/cublasLt API 日志在此 wheel 构建未启用。**动态 per-op
   trace 死路** → 静态 nm 引用映射（谁引用）+ climb 时代 calls 画像（谁实调）
   替代，诚实记录局限。不要假设「文档有的 env 一定可用」。
7. **E5 溯源行是设计性差异**：compat/官方日志的库溯源行必然不同（libocrt_compat
   vs wheel cudart）——diff 须过滤溯源段（本单 grep 过滤；**注意 `[A-Za-z_]+`
   含下划线**——libocrt_compat 漏匹配 = 首版 diff 误报 DIVERGENCE 的原因）。
8. **PowerShell 吃 `$`/管道（坑④家族 ×4 复发）**：`wsl -- bash -lc "...$HOME..."`
   被 PowerShell 展开、内联 `|` 被吃 → 一律脚本文件化（本单全部实验走
   src/foundation/tests/sa0161_*.sh）。
9. **官方 cudart 实体在 venv 不在系统**：torch 2.14.1+cu130 wheel 自带
   libcudart.so.13（nvidia/cu13/lib/）——「官方对照」= venv wheel cudart，
   /usr/local/cuda-13.0 系统库全程未触（E5 溯源实证）。红线「不碰系统库」与
   「官方对照」在此环境天然不冲突（对照对象本就在 venv）。
10. **climb 资产调研守决策 3 边界**：「继承 vs 转发」事实全部来自仓库元数据
    （full_surface.csv registry notes / dod 报告 / git ls-files 结构 / registry
    条目）——**未读 src/forward/ 代码、未读旧时代 host 包装实现体**；结构事实
    （文件存在/计数/binding/notes）足够回答任务书问题，实现体细节留给 PM
    （OQ-B）。净室 + 绿地双守。

---

## 6. 来源

| 结论 | 来源 |
|------|------|
| LLM 路径分发模型（§2.1）+ 库溯源（§2.2） | Stage 1/1b/2/3/4 探针 compat vs 官方差分（`sa0161_run_probes.sh` 全电池，logs 20261218-163926/164448）+ E5 /proc/self/maps 溯源 + gate trace |
| cublas/cublasLt/cudnn 零 cudart 引用 + 无 libcuda NEEDED + torch_cuda 引用 71+16+83 | `sa0161_forensics_libs.sh`（nm -D --undefined-only + readelf -d，venv wheel 只读实核，F3a/F3b/F3c） |
| 驱动无 GEMM 原语（0/728）+ cuFunc/cuOccupancy 全族导出 | `sa0161_forensics_libs.sh` F4 + `sa0161_forensic_func_driver.sh`（nm -D /usr/lib/wsl/lib/libcuda.so.1 只读） |
| flash 缺口 = cudaFuncSetAttribute 门 801 | `sa0161_forensic_flash_gate.sh`（OCRT_COMPAT_GATE_TRACE=1 实证）+ compat_gate.c 门机制（foundation 代码，非转发层） |
| OQ-33 位置相关扫描模型（§2.4） | `sa0161_timing2.py` P0-P5 分解（双侧）+ compat_launch.c:482/508 + compat_reg.c:336-387 代码实核（每次 launch O(n) 扫描无缓存） |
| climb T=1148 = 继承资产（核心 GEMM 族纯 T + calls 画像） | docs/callgraph/full_surface.csv（binding/observed/calls/notes 列）+ docs/reports/2026-12-18-dod-feasibility.md（T/W 语义 + 446 W 拆解）+ git ls-files src/kernels（132 文件）/ src/libcudart/{cublas,cublaslt,cudnn}（72/9/80 文件）+ registry.jsonl SA-0153（hybrid 准入模式） |
| Stage 1-4 全过 + flash 唯一缺口 + Stage 4 零门命中 | 全电池日志（md5 表 `$HOME/sa0161-work/evidence_summary.txt`）+ s4_e2e_gatetrace.log（gate 命中 = 0） |
| 探针脚本（可复跑） | src/foundation/tests/sa0161_stage{1,1b,2,3,4}*.py + sa0161_timing{,2}.py + sa0161_run_probes.sh / sa0161_run_stage1b.sh / sa0161_run_timing2.sh / sa0161_forensic_*.sh / sa0161_forensics_libs.sh（本单新增，零产品代码改动） |

> 净室声明：以上全部来自**黑盒实测**（跑 torch 看报错/数据 + gate trace + 计时 +
> 溯源）、**公开文档语义**（cublas/cudnn 符号语义 + CUDA smem 48KB 规则 + 驱动 API
> 范围）、**nm/readelf 只读观测**（venv wheel + WSL 驱动 + 本基座产物）、**仓库
> 元数据事实**（registry/docs 结构）。未反编译、未提取官方二进制、未读官方实现、
> 未读转发层代码。compat 构建不给 CUDA include 路径；PyTorch venv 仅只读；系统
> 官方库目录未触碰；零产品代码改动（仅 + 探测脚本/文档）。

---

## 附录 A：SA-0162（cublas phase）scope 建议——本单实证输入

### A.1 必需符号清单（按实测优先级）

**前置（flash 解封，机械小改）**：
- `cudaFuncSetAttribute` / `cudaFuncGetAttributes` / `cudaOccupancyMaxActiveBlocks-
  PerMultiprocessor(+WithFlags)`（func/attribute 族 5 门）→ 驱动 cuFuncSetAttribute /
  cuFuncGetAttribute / cuOccupancy\*（导出实核）+ SA-0160 物化句柄。晋升后复跑
  Stage 3 flash（OQ-A）。

**cublas Phase 1（LLM 热subset，本单 Stage 1/1b/4 + climb calls 画像）**：
- 计算主力：`cublasGemmEx`（fp32/fp16/bf16，compute 32F/16F——calls=28024 最热）、
  `cublasLtMatmul` + `cublasLtMatmulAlgoGetHeuristic` + `MatmulDesc/Layout/Preference/
  AlgoInit/AlgoCheck/AlgoConfig{Get,Set}Attribute`（calls=50/200/250 画像）。
- 句柄/流/工作区：`cublasCreate_v2` / `Destroy_v2` / `SetStream_v2` /
  `SetWorkspace_v2` / `Get/SetMathMode` / `Get/SetPointerMode_v2`。
- 批量/legacy：`cublasGemmStridedBatchedEx` / `cublasSgemmStridedBatched` /
  `cublasSgemm_v2` / `Hgemm` 族（fp16）。
- （~20 符号 = LLM 前向真实触达面；climb 时代全部已有 T 实现 = 继承候选。）

**cublas Phase 2（torch 引用全surface，87 符号）**：libtorch_cuda 引用的 cublas\* 71
+ cublasLt\* 16（F3c 全清单，报告 §）——多数 climb 已 T；增量 = 重接线 + 差分。

**Phase 3（LLM 不触，后置/不做）**：linalg-only（gels/geqrf/getrf/getrs——惰性
linalg 闭包外）、cublasXt（多 GPU，W anyway）、policy-forward 7（用户选项 A）。

### A.2 实现路线分析（独立 GEMM 怎么做）

1. **驱动无 GEMM 原语**（0/728 实核）→ 独立 GEMM = **自有 CUDA kernel +
   cuLaunchKernel**（无捷径）。
2. **climb 时代 kernel 资产 = 继承主体**：src/kernels/gemm\*.cu（fp32/half/fp64/
   complex/3m）+ gemv/matvec/trmm/trsm/syrk/her + launcher 三件套——**设备代码
   架构无关**：重编 sm_89 → ocrtModuleLoadData（驱动解析 fatbin/cubin，SA-0160
   E2 实核）→ ocrtLaunchKernel（args ABI 实核）。**非从零写 kernel**。
3. **host 包装 = 重接线**（非直接复用）：src/libcudart/cublas/ 72 文件构建于旧
   架构（官方栈在下）；新基座 = ocrt（仅驱动）→ 句柄生命周期/工作区/流/数学模式
   状态机需重接到 ocrt + compat。**算法逻辑 + 准入面知识可继承，二进制不可直接
   链接**（OQ-B：准入面 + 句柄符号独立程度须 PM 核实）。
4. **cublasLt = 同一 kernel 资产的 desc/heuristic 包装层**（climb cublaslt/ 9 文件
   = 继承候选）：LtMatmul = desc/layout/preference 解析 → heuristic 选 algo →
   调 GEMM kernel。
5. **差分验证范式**（climb 模式继承）：同输入/shape/dtype → compat vs 官方 cublas
   逐位/容差对比 + 本单 LLM 探针电池复跑（Stage 1/1b/3/4 须保持 IDENTICAL，
   flash 晋升后应转 PASS）。

### A.3 cudnn 必需性（交 PM 决策）

- **最小 LLM 非必需**：math/mem_efficient/manual attention 全过（cublas + torch
  自有 kernel 链）；Stage 4 端到端过。
- **但**：torch SDPA 默认调度 = cudnn（E5 实证）→ 生产栈性能平价 + 视觉编码器
  conv 需 cudnn phase（torch 引用 cudnn\* 83 符号，F3c；核心 = cudnnBackend\*
  graph API + attention_forward4call + conv 族）。
- **建议**：SA-0162 先 cublas（GEMM = LLM 大头 + climb 资产最厚）；cudnn 独立
  phase（PM 决策排期）——cudnn 资产 = src/libcudart/cudnn/ 80 文件（继承候选）。

### A.4 工作量估计（粗排，交 PM 细化）

| 项 | 量级 | 依据 |
|----|------|------|
| func/attribute 门晋升（前置） | 小（5 符号驱动直通 + 物化句柄已有） | 机械；OQ-A 复验 |
| OQ-33 哈希集（前置，建议） | 小（token→node O(1)） | 机械小改 |
| cublas Phase 1（~20 符号，继承 kernel + 重接线） | 中-大（kernel 继承是厚资产；host 重接线 + 句柄状态机 + 差分电池） | climb 已做算法/kernel；新做 = ocrt 重接线 + 新基座差分 |
| cublas Phase 2（87 符号全surface） | 中（多数已 T，增量重接线） | climb T 资产覆盖 |
| cudnn phase（若做） | 大（80 文件资产 + graph API 面） | 独立 phase |

### A.5 阻塞性结论（本单实证）

- **libcudart 收尾（VMM/symbol-global）= 非阻塞**：LLM 路径零门命中 + 分配器
  优雅降级零开销 + symbol/global 未触 → SA-0162 后置成立。
- **OQ-33 = 非阻塞但建议前置**（重负载 ~0.4-2.5ms/token 扫描开销，机械可修）。
- **唯一功能阻塞 = flash 属性门**（前置晋升即解；不阻塞 cublas phase 本身——
  math/mem_efficient/cudnn attention 已通）。
