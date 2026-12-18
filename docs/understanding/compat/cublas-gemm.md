# docs/understanding/compat/cublas-gemm.md

> **族**：独立基座兼容层（compat）· cublas GEMM 独立性最小证明。**状态**：SA-0163 首稿（2026-12-18）。
> 前置 = `llm-feasibility-probe.md`（SA-0161：GEMM 经官方 wheel 的结构洞见 + 附录 A）+
> `compat-launch.md`（SA-0160：真启动引擎）+ `func-attr-promote.md`（SA-0162：O(1) 哈希 + 物化句柄）。
> 六段式（目标边界 / 黑盒模型 / 差分验证记录 / 开放问题 / 坑 / 来源），每条结论标来源。
> PM 策展；SA 经 PM 提交发现。**附录 = SA-0164（cublas 扩展 + transformer E2E）建议**。

---

## 1. 目标边界

**本单（SA-0163 / T-foundation-cublas-gemm-independence）= 战略大 phase 第一步**：
最小证明 torch.matmul 家族经**我方独立 cublas**（继承自研净室 kernel + 自研 host 栈经
ocrt）跑通 ≡ 官方。SA-0161 已证「当前基座能跑最小 LLM 类负载，但 GEMM 经官方 cublas
wheel 直连驱动」= 独立运行大模型的**最后战略缺口**；本单攻这个缺口。

三阶段（任务书 §一）：
- **Stage 1（trace）**：LD_PRELOAD 拦截 shim（TEST-ONLY，转发官方）实测 torch
  matmul/mm/bmm/linear/addmm 的 cublas 调用路径 → **classic vs Lt 判定**（不猜）。
- **Stage 2（最小证明）**：自研 cublas 句柄栈 + GEMM host 接线（经 ocrt，继承
  src/kernels/gemm_*.cu 重编 sm_89）+ compat libcublas.so.13 / libcublasLt.so.13
  双 soname + LD_PRELOAD 投递 → torch GEMM 家族 vs 官方差分 + A1 官方零加载。
- **Stage 3（边界记录）**：最小证明即止；SA-0164 扩展输入 = 本文档附录。

**OQ-B 处置（决策 3 净室铁律，PM 已核实 full_surface.csv）**：
- ✅ **继承**：自研 GEMM device kernel（src/kernels/gemm_kernel.cu fp32 Kahan +
  gemm_half_kernel.cu fp16/bf16 WMMA-fp32acc + GEMV row/col 四入口）→ 重编 sm_89
  cubin → 嵌入 .so → ocrtModuleLoadData → ocrtGetFunction → ocrtLaunchKernel
  （SA-0156 服务 + SA-0160 引擎范式）。
- ✅ **自研重实现**（经 ocrt，零 forward/零转发体 host/零官方句柄耦合/零官方 cublas
  链接）：cublas 句柄栈（Create/Destroy/SetStream/SetWorkspace = 自研 struct +
  ocrt context/stream）+ classic GEMM host（Sgemm_v2/SgemmStridedBatched/GemmEx/
  GemmStridedBatchedEx/SgemmEx）+ Lt host（desc/layout/pref/algo/heuristic/matmul
  全生命周期）+ 一个**自研新 kernel**（cublas163_bias_kernel.cu：fp32 bias 广播加——
  fp32 kernel 无 bias 形参；fp16/bf16 用 kernel 原生 bias）。
- ❌ **不继承**（climb 句柄/描述符 = 转发体）：cublasCreate/Destroy/SetStream/
  SetWorkspace 的「强定义+转发体」形态、cublasLtCreate 透传、algo/desc/preference
  名称级转发桩——全部自研重实现（本单 host 栈全新，经 ocrt）。
- ⚠ climb 自研 GEMM host 逻辑（gemm_launcher.cc / gemm_half_launcher.cc 的
  kernel 选择 + grid 规则）作**算法结构参考**（任务书明文允许），host 接线 fresh。

**不做**（bounded，= SA-0164）：全 cublas surface（756+184 符号）；Lt 全 heuristic/
desc/preference 族语义；TF32/仿真 math mode；RELU/GELU epilogue；fp64/complex/int GEMM
（kernel 资产在，接线未做）；device pointer mode；batched 单次 launch（现为循环）；
cudnn（最小 LLM 非必需，SA-0161 结论）；性能优化。

**红线遵守**（任务书 §二）：净室 §2（kernel = 继承自研净室资产；官方符号名/签名/
枚举 = 公开 cublas_api.h + cublasLt.h + library_types.h 转录，行号注源；❌ 反编译/
提取官方二进制/SASS 逆向）；决策 3 绿地（零 forward/OPENCUDA_FORWARD/转发体 host/
官方句柄耦合/官方 cublas 链接；对照官方 = TEST-ONLY）；不碰系统官方库（/usr/local/
cuda-13.0 仅公开头 + nvcc 只读）；不做 venv 替换（LD_PRELOAD 零 venv 改动，venv
只读）；不追全 surface；不实现 cudnn；不改现有核心（新增 compat/cublas/ 目录；
ocrt 零改动；SA-0154~0162 逻辑未动；src/kernels/ 只读）；dlsym 纪律（本层零 dlsym；
驱动绑定全在 ocrt 既有表）；GPU 跑前 nvidia-smi；不自行 commit/push。

---

## 2. 黑盒模型

### 2.1 Stage 1 trace：torch matmul 家族的 cublas 调用路径（实测，非猜）

**方法**：LD_PRELOAD 拦截 shim（sa0163_trace_shim.c，TEST-ONLY）——定义 torch 引用的
cublas/cublasLt 符号（版本节点 = soname 名，见坑 1），记录调用 + 关键参数，经
**wheel 全路径 dlopen** 转发官方实现（RTLD_NEXT 看不到 RTLD_LOCAL 组里的官方库——
坑 5）→ 负载照跑，trace 落 stderr。工作负载 = 9 op × 3 dtype（sa0163_trace_workload.py，
GPU 张量）。

**判定矩阵**（trace_stderr.log 实测；torch 2.14.1+cu130，allow_tf32=False）：

| torch op | fp32 | fp16 / bf16 |
|---|---|---|
| mm / matmul(2D) / matmul(转置操作数) / linear(无bias) / addmm(α,β≠1) / matmul(3D广播) | **cublasSgemm_v2**（classic） | **cublasGemmEx**（classic，compute=68=32F，algo=99=DEFAULT_TENSOR_OP，Atype=Btype=Ctype=2/14） |
| bmm | **cublasSgemmStridedBatched** | **cublasGemmStridedBatchedEx**（compute=68，algo=99） |
| linear(带bias) / addmm(β=1,α=1) | **cublasLtMatmul** | **cublasLtMatmul** |

**⇒ classic 与 Lt 双热路径**（任务书「以实测为准」的答案：mm/bmm 族走 classic
Sgemm/GemmEx 族；带 bias 融合 = cublasLt）。最小证明靶 = 两面都要。

**Lt 调用序列**（linear/addmm 每次）：PrefCreate → DescCreate(compute=68, scale=0) →
DescSet(TRANSA=1/TRANSB=0, EPILOGUE=4=BIAS, BIAS_POINTER) → LayoutCreate×3（COL 默认，
type=0/2/14；A=4096×4096 ld=4096，B/C/D=4096×1）→ PrefSet(MAX_WORKSPACE_BYTES +
4×MIN_ALIGNMENT) → AlgoGetHeuristic(requested=1)→1 结果（algo0=0xd 不透明，ws=0）→
LtMatmul(alpha=1, beta=0, ws=1MB, stream=nil) → destroy×5。

**句柄/状态模型**：
- **单句柄**：cublasCreate_v2 一次（进程期）；**torch 把 classic cublasHandle_t
  指针直接传给 cublasLt* 入口**（trace 实证：LtMatmul handle == Create handle
  0x…同值）→ 本实现单句柄 struct 服务两面（LtCreate 亦产同 struct）。
- 每 op guard：SetStream(nil) + SetWorkspace(8519680B) + SetMathMode(0) + 偶发
  GetMathMode（tf32 查询）。stream 全程 nil（默认流）；workspace 我方 kernel 不需
  （接受存储未用）。
- **cublasLtCreate/LtDestroy/LtGetVersion/PointerMode/SmCountTarget/GetVersion_v2/
  SgemmEx/Destroy/GetStream = 0 次调用**（torch 引用但此路径不触——lazy）。
- **RTLD_NOW 存在性强制**（坑 2）：CPython dlopen 扩展模块 flags=2（RTLD_NOW）→
  libtorch_cuda 引用的全部 71 cublas + 16 Lt 符号在 dlopen 时**必须存在**——即使
  从不调用（首跑死于 cublasSgetrfBatched undefined）。→ 存在性强制 + 行为分层
  （SA-0159 模型）：热集真实现；其余 41 个 classic 符号（linalg geqrf/getrf/getrs/
  gels、trsm、gemv、dot 族）= **响亮 NOT_SUPPORTED stub**（x86-64 ABI：callee 不读
  参数寄存器，任意签名安全）。

**列主序语义**（trace 实证）：torch 行主序世界经列主序交换表达——mm a(64,128)@
b(128,96) → cublas m=96 n=64 k=128（A=b, B=a）；linear → m=out n=batch k=E,
TRANSA=T。本实现 = 标准 cublas 列主序契约转录（继承 kernel 的 row/col flags 直接
承接；Lt 面把 CUBLASLT_ORDER_ROW 映射到 kernel row flags）。

### 2.2 实现链（决策 3 绿地形态）

```
torch（libtorch_cuda，版本化引用 @libcublas.so.13 / @libcublasLt.so.13）
  → LD_PRELOAD 双 soname 去重（官方 wheel cublas 族零加载——A1 实证）
  → compat libcublas.so.13（58 导出 = 17 真实现 + 41 stub）
    compat libcublasLt.so.13（21 导出）
      自研句柄 struct（magic 校验；stream/workspace/mathmode/pointermode 状态）
      → 自研 dispatch（cublas163_core.c）：
         类型/计算准入（R_32F/R_16F/R_16BF × COMPUTE_32F/32F_PEDANTIC；
         其余 NOT_SUPPORTED 响亮——不静默近似）
         fp32   → gemm_sgemm_fp32（继承，Kahan fp32；grid=⌈n/128⌉×⌈m/128⌉，block 16×16）
         fp16/ bf16 → gemm_f16/bf16_f32acc（继承 WMMA；m==1→gemv_col，n==1→gemv_row，
                      grid 规则镜像继承启动器文档；block 128 / GEMV 256）
         fp32+BIAS → GEMM(beta=0) + c163_bias_add（自研新 kernel；舍入序列 =
                      官方 epilogue 同款：acc 已 fp32，acc+bias 一次舍入）
         fp16/bf16+BIAS → kernel 原生 bias（fp32 累加器内加，输出前舍入）
         batch → 循环 launch（性能边界，SA-0164）
      → ocrt（SA-0156 服务）：ocrtInit / ocrtModuleLoadData（嵌入 cubin sm_89）/
         ocrtGetFunction / ocrtLaunchKernel / ocrtStreamBorrow（OQ-9 同一性）/
         ocrtThreadEnsureCtx
      → 驱动（唯一 NVIDIA 依赖；ocrt 的 dlopen）
```

**kernel 资产**（继承只读，重编产物出仓库 $HOME）：gemm163_fp32.cubin /
gemm163_half.cubin / gemm163_bias.cubin（自研）。flags 布局 / tiling 常数与继承
kernel 逐字一致（两翻译单元契约——gemm_launcher.h GemmFlag + GemmHalfFlag，
转录自源码注释）。

**版本节点**：libcublas.so.13 / libcublasLt.so.13（= soname 名 = torch 版本化引用
所需——坑 1）；导出面 = map 精确契约（红线自检 5）。

### 2.3 加载/溯源模型（A1 实证）

- **官方对照（无 preload）**：cublas/cublasLt 来自 venv wheel（nvidia/cu13/lib）。
- **compat（LD_PRELOAD 双 .so）**：libtorch_cuda 的 DT_NEEDED libcublas.so.13 /
  libcublasLt.so.13 被 preload 对 soname 去重满足 → **官方 wheel cublas 族零加载**
  （/proc/self/maps 实证：仅 libocrt_compat + 我方双 .so；LD_DEBUG=libs 无官方路径）。
- **配置 B（仅 cublas 对，cudart 官方）**：隔离 cublas 层——B==C 摘要全同 = cublas
  层与 cudart 层完全解耦。

---

## 3. 差分验证记录

**环境**（2026-12-18，与前九单同机）：WSL2 Ubuntu-24.04.5 · RTX 4070 Laptop（sm_89，
8188 MiB，跑前 3200 MiB 桌面常驻/无计算任务）· 驱动 617.14 · gcc 13.3.0 · nvcc
13.0.88 · PyTorch 2.14.1+cu130（venv 只读）。
**复跑**：`bash src/foundation/compat/cublas/build_compat163_cublas.sh --run`
（单命令全电池；日志 `$HOME/ocrt-cublas163-build/logs/<ts>/`）+
`bash src/foundation/tests/sa0163_run_trace.sh`（Stage 1 trace）。
**电池日志**：`logs/20261218-184237/`（终态 run5；run1-4 迭代史见 §3 末）。

| 套件 | 结果 | 覆盖 |
|------|------|------|
| 红线自检 | **PASS** | ①-③ 源级（compat/cublas 零 forward/官方头/dl*）④ 双 .so 零 CUDA NEEDED/链接 ⑤ **导出面 = 58（libcublas.so.13：17 真 + 41 stub）+ 21（libcublasLt.so.13）**，soname + 版本节点精确 ⑥ ocrt 干净；0 warning |
| **Stage 1 trace** | **判定矩阵产出**（§2.1） | 9 op × 3 dtype；classic（Sgemm_v2/SgemmStridedBatched/GemmEx/GemmStridedBatchedEx）+ Lt（LtMatmul+BIAS）双热路径实证；单句柄模型实证；RTLD_NOW 存在性强制实证 |
| **GPU GEMM 差分（本单主探针）** | **A=B=C 33/33 PASS** | mm/matmul(2D/转置/3D)/bmm/linear(bias/nobias/prefill)/addmm(β=1/αβ≠1) × fp32/fp16/bf16 × 11 形状（64²…4096²，LLM 几何）；数据验证型（CPU fp32 参照，坑 7） |
| 逐位一致子集 | **15/33 byte-identical**（A==B，A==C 同） | 全部为中小 half 形状（mm64/matmul2d/matmulT/bmm/matmul3d/addmm/addmmAB/linear/linearNb × fp16/bf16）；其余 18 个 = 累加顺序差异（Kahan/WMMA vs 官方自有顺序），rel_err 同量级且**双侧均在精度类容差内**（fp32 ~2-12e-7，fp16 ~2-6e-4，bf16 ~2-5e-3；B 常更优 = Kahan）——**判据 = SA-0161 坑 1「compat vs 官方差异」容差档，非逐位**（逐位是 bonus 指标，如实报告） |
| **A1 官方 cublas 零加载** | **双口径 PASS** | /proc/self/maps：仅 libocrt_compat + 我方双 .so（`A1-OFFICIAL-CUBLAS-LOADED: False`）；LD_DEBUG=libs：无 nvidia/cu13/lib/libcublas 路径（soname 去重实锤） |
| SA-0161 Stage 1/1b 复跑 | **IDENTICAL**（双侧 rc=0） |  their 脚本原样（**记录在案：这两个探针是 CPU-bound——其 mk() 未 .cuda()，见坑 8**；本单 GPU 差分补齐了此前缺的 GPU GEMM 判据） |
| 配置隔离 | **B==C 摘要全同** | cublas 层与 cudart 层完全解耦（B = 仅 cublas 对，cudart 官方） |
| 确定性重建 | **.so md5 跨构建恒**（run4==run5：04338379… / 3d10b398…） | cubin md5 同（0602f476… / 5585cb28… / 31b4f812…） |

**产物 md5**（`$HOME/ocrt-cublas163-build/artifacts163.md5`，终态）：
libcublas.so.13 = `04338379d950640bffc9e2d20ce29ac8` · libcublasLt.so.13 =
`3d10b398910456e4e9b4deab040233ba` · cubin：bias `0602f476…` / fp32 `5585cb28…` /
half `31b4f812…`。
**日志**：`$HOME/ocrt-cublas163-build/logs/20261218-184237/`（电池终态）+
`$HOME/sa0163-work/`（trace：trace_run5.log / trace_stderr.log / 取证日志）。

**迭代史**（爱迪生记录，失败也是数据）：
- **trace v1**：shim 零 interpose——torch 引用是**版本化**的，glibc 不用无版本定义
  匹配版本化引用（坑 1）→ 加版本脚本（节点 = soname 名）→ interpose 生效。
- **trace v2**：rec_dump 持锁调 trace()（同锁非递归）→ linear_fp32 段自死锁
  （进程挂起）→ 改快照后解锁再记（坑 6）。
- **trace v3**：RTLD_NEXT 看不到 RTLD_LOCAL 组里的官方库（首调 dlsym NULL → FATAL）
  → 改 wheel 全路径 dlopen（TEST-ONLY 例外；坑 5）。
- **工作负载 v1**：mk() 未放 CUDA（全 CPU 跑，零 cublas）+ dtype 转换丢失（fp16/bf16
  段跑成 fp32）→ 修（顺带发现 SA-0161 stage1/1b 同型缺陷，坑 8）。
- **compat v1**：构建过但**首调失败**（`CUDA error: <unknown>` = 驱动 400）——
  `c163_launch(g_k.f32, …)` 的实参在 callee 内 lazy init **之前**求值 → 首调传
  NULL（坑 7）→ ensure 前置到 c163_gemm 顶部 → 33/33。
- **compat v0（更早）**：import torch 即死（cublasSgetrfBatched undefined）——
  RTLD_NOW 存在性强制（坑 2）→ 41 stub 层（SA-0159 模型）→ 活。
- **导出面 v0**：-fvisibility=hidden 压过版本脚本 global:（符号全 local，坑 3）→
  去 hidden 靠 map 收敛（红线自检 5 兜底）→ 58+21 精确导出。
- **objcopy v0**：符号名含全路径（`_binary__home_lucy_…`）→ 目录内相对名（坑 4）。

---

## 4. 开放问题

- **OQ-38（新）**：fp32 逐位性——本单 11 个 fp32 形状全部与官方**非逐位**（Kahan
  补偿求和 = 更精确，rel ~1e-7 末位差）；climb 时代「逐位一致」声明是**形状限定**
  的（其 10 测试形状 + 官方顺序累加路径）。若未来要求 fp32 逐位 ≡ 官方，需逐形状
  对齐官方累加顺序（不现实）或接受容差档——**建议维持容差档为判据**（SA-0161 坑 1
  同款），PM 策展。
- **OQ-39（新）**：batched 循环 launch（SgemmStridedBatched/GemmStridedBatchedEx/
  Lt batch>1 = N 次 launch）——正确性已验（bmm 8×512³ 逐位/容差双过），性能 =
  SA-0164（继承 kernel 无 strided-batch 形参；单次 launch 需新 kernel 或 grid.z
  扩展——自研设计自由）。
- **OQ-40（新）**：Lt heuristic 真语义——本单返回单 algo（ws=0，waves=1.0 占位）；
  torch requested=1 取 results[0] → 功能闭合。若未来消费方要多候选/真 waves 排序
  → SA-0164（自研 heuristic 自由设计）。
- **OQ-41（新）**：math mode 语义——SetMathMode 存储+反射，但 fp32 kernel 恒真
  fp32（TF32/仿真模式不改变数值——比官方更精确方向）；torch 默认 allow_tf32=False
  → mode=0 无影响。若消费方开 TF32 并期望 TF32 数值（性能取向）→ 差异可见
  （本单数值 = 真 fp32）。SA-0164 决策：跟随官方数值 or 维持真 fp32。
- **OQ-42（新）**：stub 族晋升序——41 个 NOT_SUPPORTED stub（linalg/trsm/gemv/dot）
  在 torch.linalg / 三角求解路径被触达时响亮失败。LLM 前向不触（SA-0161 Stage 4
  零触达画像）；transformer E2E（SA-0164）若触 → 按族晋升（kernel 资产：gemv/
  matvec/trmm/trsm/syrk/her 在 src/kernels/ 继承清单内）。
- **OQ-43（新）**：epilogue 族——DEFAULT/BIAS 已实；RELU/GELU/RELU_BIAS（torch
  _addmm_activation / 融合激活路径）= NOT_SUPPORTED 边界。SA-0164 候选（继承 kernel
  无 epilogue 形参 → 需自研 epilogue kernel 或后处理）。
- **OQ-31/32/34/35/36/37（沿 SA-0160/0162，不变）**。

---

## 5. 坑（最贵的知识）

1. **版本化引用不匹配无版本定义（glibc 语义）**：torch 的 cublas 引用全部带版本
   （`cublasCreate_v2@libcublas.so.13`）；LD_PRELOAD shim 若不带版本节点 → **零
   interpose**（静默！trace v1 全空，rc=0 差点读成「torch 不走 cublas」）。修法 =
   版本脚本节点名 **精确 = soname 名**。与 SA-0158 OQ-19 同族，cublas 面复证。
2. **RTLD_NOW 存在性强制（SA-0159 模型在 cublas 面复证）**：CPython dlopen flags=2
   → libtorch_cuda 引用的全部 71+16 符号 dlopen 时必须存在（即使永不调用）——
   compat v0 死于 cublasSgetrfBatched undefined。**最小面 ≠ 引用面**；存在性强制 +
   行为分层（真实现/stub 响亮拒绝）是正确形态。
3. **-fvisibility=hidden 压过版本脚本 global:**：hidden 符号不因版本脚本变 global
   （maptest D 实证：全 local；SA-0162 用逐符号 visibility("default") 属性绕）。
   本单选择：去 hidden，靠 map `local: *` 收敛 + 红线自检 5（导出面精确）兜底。
4. **objcopy -I binary 符号名含输入全路径**：`objcopy … /abs/path/x.cubin x.o` →
   符号 `_binary__abs_path_x_cubin_start`（与声明不匹配 → 链接期静默 UND，dlopen
   期才炸）。修法：**目录内相对名**运行 objcopy。
5. **RTLD_NEXT 看不到 RTLD_LOCAL 组**：python dlopen torch（RTLD_LOCAL）→ 官方
   cublas 不在全局 scope → preload shim 的 dlsym(RTLD_NEXT) 返回 NULL（trace v2
   FATAL）。TEST-ONLY 观测 shim 修法 = wheel 全路径 dlopen；**产品 compat 无此
   问题**（自实现，不转发）。
6. **非递归锁 + 嵌套日志 = 自死锁**：trace shim rec_dump 持 g_mx 调 trace()（同
   锁）→ 挂起（linear_fp32 段）。修法：快照后解锁再记。**持锁不做 I/O**。
7. **lazy init 门必须在字段读取之前，不在 callee 内**：`launch(g_k.fn, …)` 实参在
   callee 执行 lazy init **之前**求值 → 首调传 NULL → 驱动 400（INVALID_HANDLE），
   次调正常——「首调失败、重试成功」的反直觉模式 = 求值序 bug 的指纹。修法：
   ensure 前置到调用方顶部。（OCRT_C163_DEBUG=1 取证：`LaunchKernel fn=(nil) rc=400`。）
8. **SA-0161 stage1/1b 探针是 CPU-bound（既有缺陷，本单发现）**：其 mk() 无
   `.cuda()` → 「GEMM 探针」实际全 CPU（compat≡官方逐字节 = 平凡成立；GEMM 结构
   结论的真实支撑 = Stage 4 E2E + 库取证，仍成立）。**本单 GPU 差分（sa0163_gemm_diff.
   py）补齐 GPU GEMM 判据**；其脚本原样未动（记录 md5 保真），是否修 = PM 决策。
   教训：**探针的数据通路要先自证**（打印 device/断言 .is_cuda）——「探针跑过」
   ≠「探针测到了目标路径」。
9. **fp32 逐位一致是形状限定的**：Kahan（本单/继承 kernel）vs 官方自有累加顺序 →
   末位差（rel ~1e-7）是**特性不是 bug**（双侧容差内 + B 常更优）；判据用容差档
   （SA-0161 坑 1），逐位只作 bonus 报告。
10. **PowerShell 吃 `$`/引号/管道（坑④家族 ×3 复发）**：`sed 's/…/$p/'`、内联
    awk 的 `$`、heredoc 内联 → 一律脚本文件化（本单全部实验走 sa0163_*.sh）。

---

## 6. 来源

| 结论 | 来源 |
|------|------|
| Stage 1 判定矩阵（classic+Lt 双热路径 / 单句柄 / RTLD_NOW 强制 / 列主序交换） | `sa0163_run_trace.sh` + `sa0163_trace_shim.c`（TEST-ONLY 拦截转发）+ `sa0163_trace_workload.py`（GPU 负载）→ `~/sa0163-work/trace_stderr.log`（run5）+ `sa0163_trace_extract.sh` / `sa0163_trace_init_check.sh`（参数模式提取） |
| torch 引用面（71 cublas + 16 Lt，版本化重定位，lazy，DT_NEEDED 双 soname） | `sa0163_forensic_libs.sh`（nm/readelf venv wheel 只读，F1-F7） |
| 官方符号名/签名/枚举 | 公开头转录（cublas_api.h:89-219/3368-3386/4916-4930、cublasLt.h:67-145/1011-1026/1108-1185/1268-1596/1933-2050/2082-2151/2222-2279/2312-2347/2518-2606、library_types.h:57-94；行号注源 cublas163_types.h） |
| 继承 kernel 语义/flags/tiling/GEMV 分派 | src/kernels/gemm_kernel.cu + gemm_half_kernel.cu + gemm_launcher.{h,cc} + gemm_half_launcher.{h,cc}（只读；算法结构参考 = 任务书明文允许） |
| GPU 差分 33/33 + 15/33 逐位 + 容差档 | `sa0163_gemm_diff.py`（A/B/C 三配置）→ 电池 `logs/20261218-184237/`（digest_*.txt / rel_table.txt / verdict） |
| A1 零加载（maps + LD_DEBUG 双口径） | 电池 A1 段（a1_maps.log / a1_lddebug.log） |
| SA-0161 stage1/1b 复跑 IDENTICAL + CPU-bound 发现 | 电池 repro 段 + `sa0161_stage1_gemm.py:60-63` / `sa0161_stage1b_llm_shapes.py:35-37`（mk() 无 .cuda() 实核） |
| 首调失败根因（求值序 → NULL → 驱动 400） | `sa0163_probe_first_call.sh`（retry/warm/only 三模式隔离）+ OCRT_C163_DEBUG 取证（`LaunchKernel fn=(nil) rc=400`） |
| -fvisibility=hidden vs 版本脚本 / objcopy 路径符号 | sa0163_maptest 系列（已清理；结论入坑 3/4，D/E/F 三组对照实证） |
| 产物 md5 / 确定性重建 | `$HOME/ocrt-cublas163-build/artifacts163.md5`（run4==run5） |

> 净室声明：以上全部来自**公开头文件声明与文档注释**（cublas_api.h / cublasLt.h /
> library_types.h，行号注源）、**黑盒实测**（trace 拦截观测官方公开行为 + GPU 差分
> 数据验证 + 加载溯源）、**nm/readelf 只读观测**（venv wheel + 本基座产物）、**继承
> 自研净室资产**（src/kernels/ 只读重编）。未反编译、未提取官方二进制、未读官方
> 实现、未读转发层代码（src/forward/ 零触达）。compat 构建不给 CUDA include 路径
> （结构排除官方头依赖）；PyTorch venv 仅只读；系统官方库目录未触碰（仅公开头 +
> nvcc 工具链只读）；LD_PRELOAD 零 venv 替换；ocrt 零改动（SA-0156 服务复用）。

---

## 附录：SA-0164（cublas 扩展 + transformer E2E on 独立 cublas）建议

### A.1 本单已备（SA-0164 的起点）

1. **双 soname 投递链已通**：LD_PRELOAD 对（soname+版本节点）→ 官方 cublas 族零
   加载（A1 双口径）→ torch GEMM 家族全跑在我方实现上。transformer E2E 可直接
   复用此投递形态。
2. **host 栈范式已固化**：自研句柄/desc/layout/pref/algo struct + magic 校验 +
   ocrt 接线（module/load+get+launch/borrow/ensureCtx）+ 存在性强制 stub 层 +
   版本脚本精确导出面 + 红线自检电池。新符号族 = 按此范式转录公开签名 + 接线。
3. **kernel 资产盘点**（继承在库，接线待做）：gemm_dgemm_fp64（fp64）、gemm_3m
   （3xTF32/复数 split）、gemm_complex（复数）、gemv_mixed、matvec_std/packed、
   trmm、trsm、syrk、her、mha_kernel——LLM/transformer 扩展的候选弹药。
4. **差分范式已固化**：sa0163_gemm_diff.py（数据验证 + 摘要 + 容差档）+ 电池模板
   （A/B/C 三配置 + A1 双口径 + 回归复跑）——SA-0164 直接扩展。

### A.2 SA-0164 候选序（按 transformer E2E 依赖排）

1. **transformer E2E on 独立 cublas**（本单直接续）：SA-0161 Stage 4 形态
   （transformer 块 → mini-GPT prefill → 贪心解码）在 full compat（cudart+cublas
   对）下复跑——预期：matmul 族已通；SDPA 默认 = cudnn（SA-0161 E5）→ 需
   manual/math 路由或 cudnn phase（PM 决策）。
2. **epilogue 族**（OQ-43）：RELU/GELU/RELU_BIAS（torch 融合激活路径）——自研
   epilogue kernel 或后处理（设计自由）。
3. **batched 单次 launch**（OQ-39）：strided-batch kernel（grid.z 或新 kernel）。
4. **stub 族按需晋升**（OQ-42）：transformer E2E 触达哪个晋升哪个（gemv/matvec/
   trsm 资产在库）。
5. **fp64/complex/3m 接线**（资产在库；LLM 推理非必需——优先级低）。
6. **TF32 math mode 决策**（OQ-41）：跟随官方数值 or 维持真 fp32（PM 策展）。
7. **cudnn phase**（独立大单，SA-0161 A.3 结论不变：生产栈性能平价 + 视觉编码器
   需；最小 LLM 非必需）。

### A.3 风险排序

① transformer E2E 的 SDPA 路由（cudnn 默认 → 路由决策或 cudnn phase）> ② epilogue
族（融合激活路径触达面未测）> ③ batched 性能 > ④ 其余已实核面无已知缺口。
