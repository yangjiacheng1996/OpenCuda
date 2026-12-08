# W→T 全量分诊路线图

> **SA-0103 交付报告** · 任务 `T-w-to-triage-roadmap`（非开发者型分析批 · 只读 · 零代码改动 · 不碰 GPU）
> 分支 `13_0` · 落盘 2026-12-08 · 分析脚本与中间数据：`~/sa0103/`（Windows 侧 `C:\Users\22909\sa0103\`；WSL 侧 `~/sa0103/` 存头文件取证脚本与 `families.json` 副本）
>
> **本报告回答什么**（任务书 §一 5 项）：① 1155 个 W 的库×家族全量盘点（名称级桩 148 单独成类）② 可实施性四分类 ③ 价值排序（SA-0102 在途 6 个已排除；`cudnnCreate` 单列）④ 切批计划（PM 派单依据）⑤ 类 (iv) 尾部的 DoD #5 成文理由草稿。
> **证据纪律**（AGENTS.md §7.2 / 任务书 §二）：只用 `full_surface.csv`（SSOT-2）/ `coverage.csv`（SSOT-1）/ 官方公开头文件**声明** / 既有报告。**未**反编译、**未**读官方二进制内部、**未**猜签名。

---

## 0. 结论先行

1. **现状**：T = 439/1594（**27.5%**）· W = 1155 · missing = 0（cublas 717 / cudnn 222 / cublasLt 177 / libcudart 39）。与任务书口径逐数一致。
2. **W 的三分天下**：**148 名称级桩**（无公开声明，类 iv 尾部）+ **39 libcudart 永久尾**（EGL/GL 29 + `__cuda*` 10，已档）+ **968 可爬坡**（全部有公开声明）。
3. **头文件取证与 notes 列完全吻合**：逐符号扫描官方公开头文件（CUDA 13.0 toolkit + cuDNN 9.24 pip 落位），**无声明符号集合 = 名称级桩集合，148/148 精确一致**（cublas 9/9 · cublasLt 135/135 · cudnn 4/4）；另有 libcudart `__cuda*` 10 个无声明（内部记账接口）。EGL/GL 29 个**有**声明，永久转发的理由是宿主依赖而非缺声明。
4. **观测面**：稳态观测 W = **7 个 cudnn 符号**（6 个 SA-0102 在途 —— 本报告已排除；`cudnnCreate` calls=2 单列为调查批）。另有**加载期观测 16 个**（observed=1 但稳态 calls=0：cublasLt 13 + cudnn 3）—— 这是 TF/JAX 加载/示踪阶段的唯一观测证据，其价值取决于 TF/JAX 是否纳入范围（§8 待 PM 决策）。
5. **分类**（逐符号机器核算，`~/sa0103/classify.py` → `classes.json`）：可爬坡 968 = 类 (i) 薄封装 **154**（T 形态 = 纯转发强壳，句柄/描述符是官方不透明对象，SA-0076/SA-0090 已实证）+ 类 (ii) 内核路由变体 **28**（现有 fp32/fp16/bf16 GEMM/GEMV 内核可接：GEMM Ex 泛型 7 + Hgemm 6 + V1 S 型 GEMM 9 + Sgemv 6）+ 类 (iii) 需新内核 **734**（cublas V1 长尾 623 + cudnn 算子面 111）+ **待议 52**（cublasXt 51 + MatrixTransform 算子 1）。验算 154+28+734+52 = 968 ✓。**任务书问题的答案**：Dgemm/Zgemm/Cgemm 全部归类 (iii)（fp64/复数数据无法用 fp32 内核在不改数值语义的前提下计算，容差不允许）；「fp32 可达」的部分 = S 型 GEMM 族与 Hgemm/GemmEx 变体（§3.3）。
6. **切批**：P1 `cudnnCreate` 句柄调查（2 符号）→ P2 cublasLt 描述符/状态族闭合（41 符号，全类 i）→ P3 cublas GEMM Ex/Hgemm 变体（13，类 ii）→ P4 cudnn legacy 描述符/algo 面补齐（72，类 i）→ P5 cublas V1 S 型 GEMM/GEMV（15，类 ii）→ P6 retrace（19 符号的排期 grounding）→ P7+/P8+ DoD 长尾（629 + 119，按族切批，类 iii 为主）。**不建议爬坡**：148 桩 + 39 libcudart（理由草稿 §6）+ cublasXt 51（**待议**，§3.4）。
7. **数据质量**（§7，供 PM）：coverage.csv 的 cublasLt 行库归属错记为 `cublas`（与 SSOT-2 join 不上）；若干行 status 滞后于 binding；**Create 族符号在 coverage.csv 缺席是 interposer 口径假象**（对应 Destroy/Set 被观测 150~200 次）—— 不得当作「框架不调用」的证据；SA-0080 的 dtype 码「VCVM」与导出表实名 `cublasLtVCVMatmul*`（码 = VCV）有一字之差。
8. **待 PM 决策 3 条**（§8，选项 + 推荐）：cublasXt 51 的归宿；TF/JAX 加载期观测 16 个是否纳入爬坡依据；P3/P6 之前的 retrace 是否排期。

---

## 1. 现状与口径

| 库 | 官方导出 | T | W | missing | T 占比 |
| --- | --- | --- | --- | --- | --- |
| cublas | 756 | 39 | 717 | 0 | 5.2% |
| cublasLt | 184 | 7 | 177 | 0 | 3.8% |
| cudnn | 232 | 10 | 222 | 0 | 4.3% |
| libcudart | 422 | 383 | 39 | 0 | 90.8% |
| **合计** | **1594** | **439** | **1155** | **0** | **27.5%** |

- **T/W/missing 判的是绑定形态**（`full_surface.csv`，SSOT-2）：T = 我们的强定义；W = 自动生成的弱桩（转发官方改名副本）；missing = 连兜底都没有（已清零）。
- **「T」不自动等于「自研了计算」**：既有先例里少数 T 是「强定义 + 内部转发官方」（如 `__cudaRegisterHostVar`、`cudaPointerGetAttributes`，notes 已记原因）。本报告的类 (i) 批次延续此口径 —— **binding T，notes 写明「T 但实际 = 内部转发」**，诚实优先（AGENTS.md §4.2「覆盖率纪律」）。
- **观测口径**：`coverage.csv` 的 calls = **稳态单次推理**（AGENTS.md §4.2）；加载/示踪阶段调用不计入。observed=1 但 calls=0 的符号 = 只在加载期被触碰（SA-0024 的 TF/JAX 记录口径）。

---

## 2. §一 产出 1 · W 全量盘点（库 × 家族）

### 2.1 聚类规则（方法，可复现）

- **cublas**：先按特殊前缀（`cublasXt*` / 混合精度 GEMV `HSH|HSS|TSS|TST` / `Hgemm*` / `Uint8gemmBias` / V1 生命周期 / V1 host 拷贝 / GEMM Ex 泛型），再剥类型前缀 S/C/D/Z 与变体后缀（`_v2` / `_64` / `Batched` / `StridedBatched` / `GroupedBatched` / `3m` / `Ex`），按 BLAS 官方层级（level-1 / level-2 / level-3 / batched LU-QR）归族。非类型 Ex 族（`AsumEx` 等）在类型前缀规则**之前**匹配（避免 `CopyEx` 的 C 被误读为类型）。
- **cublasLt**：先名称级桩（按 SA-0080 族谱：typed Matmul 17×6 / LegacyGemm / for_cublas / HeuristicsCache / 散件），再按声明族（生命周期 / 版本状态 / Logger / algo 管理 / 三种描述符 / MatrixTransform / EmulationDesc / 缓存容量）。
- **cudnn**：先桩，再按「对象/算子族」（BatchNorm / Pooling / Convolution ops+desc / Conv algo / Activation / Softmax / Dropout / LRN / OpTensor / ReduceTensor / Transform / Tensor desc / RNN / CTC / SpatialTransformer / MultiHeadAttn / Normalization / DivisiveNorm / CausalConv1d / FusedOps / Backend 非描述符 / 生命周期 / 版本错误串）。
- **libcudart**：W=39 全部为已档永久尾（EGL/GL 互操作 + `__cuda*` 内部接口），不再细分。
- **校验**：程序化聚类，**1155/1155 全落族、0 未解析**；逐符号声明核实见 §2.6。脚本 `~/sa0103/cluster2.py`，逐符号族归属 `~/sa0103/families.json`（机器可读附录；本报告不铺 1155 行表格，家族级清单 + JSON 附录满足「逐族清单」要求）。

### 2.2 cublas（W=717，声明 708 + 桩 9）

| 家族 | 符号数 | 声明 | 观测 | 备注 |
| --- | --- | --- | --- | --- |
| V1 level-2（gemv/gbmv/sbmv/hbmv/symv/spmv/tbmv/tpmv/trmv/tpsv/tbsv/trsv/hemv/ger{,u,c}/syr{,2}/spr{,2}/hpr{,2}/gemv{Batched,StridedBatched} × S/C/D/Z × 变体） | 207 | 207 | 0 | 含 Sgemv 子集 6（Sgemv_v2 已 T） |
| V1 level-1（axpy/copy/swap/scal/rot{,g,m,mg}/nrm2/asum{,c}/dot{,c,u}/zdscal 等 × 类型 × 变体） | 138 | 138 | 0 | |
| V1 level-1 索引族（I[scdz]a{max,min} × 变体 + IamaxEx/IaminEx） | 28 | 28 | 0 | |
| V1 level-3 非 GEMM（symm/hemm/trsm/trmm/syrk/syr2k/herk/her2k/her/her2/syrkx/herkx/dgmm/geam/tpttr/trttp × 类型；含裸 trsm 12） | 134 | 134 | 0 | |
| cublasXt（多 GPU BLAS） | 51 | 51 | 0 | **待议**（§3.4）；cublasXt.h 无 deprecation 标记 |
| V1 GEMM typed（S 9 / C 17 / D 9 / Z 9；含 3m/Batched/Strided/Grouped/Ex/_64 变体） | 44 | 44 | 0 | S 型 9 → 类 (ii)；C/D/Z 35 → 类 (iii)（§3.3） |
| V1 batched LU/QR（gels/getrf/getri/getrs/geqrf/matinv Batched × S/C/D/Z = 24 + trsmBatched{,_64} × 4 类型 = 8） | 32 | 32 | 0 | cusolver 的地盘，框架不经 cublas 用 |
| V1 Ex 非类型（Asum/Axpy/Copy/Dot/Dotc/Nrm2/Rot/Rotg/Rotm/Rotmg/Scal/Swap Ex{,_64}，Rotg/Rotmg 无 _64 → 22） | 22 | 22 | 0 | |
| 混合精度 GEMV batched（HSH/HSS/TSS/TST × {gemv, Batched, StridedBatched} × {,_64}） | 16 | 16 | 0 | nvjet 相关表面（SA-0080 §3.3 时代线）；torch fp16 gemv 实走 LtMatmul（SA-0095）→ 无观测价值 |
| V1 host↔device 拷贝助手（Get/Set Matrix/Vector{,Async}{,_64}） | 16 | 16 | 0 | 可由 cudaMemcpy（已 T）组合，无新内核 |
| GEMM Ex 泛型变体（GemmEx_64 / GemmBatchedEx{,_64} / GemmStridedBatchedEx{,_64} / GemmGroupedBatchedEx{,_64}） | 7 | 7 | 0 | **SA-0097 点名的已知缺口**；类 (ii) |
| Hgemm（fp16 GEMM：Hgemm/HgemmBatched{,_64}/HgemmStridedBatched{,_64}/Hgemm_64） | 6 | 6 | 0 | 类 (ii)：现有 WMMA fp16 内核（gemm_half，SA-0095/0097 在用） |
| V1 生命周期/错误（Init/Shutdown/Alloc/Free/GetError/Xerbla） | 6 | 6 | 0 | V1 全局状态，无句柄 |
| **名称级桩** | **9** | **0** | 0 | bdmm×4 / Backdoor×3 / EnvironmentMode×2（§2.6、§6） |
| Uint8gemmBias | 1 | 1 | 0 | int8+偏置 GEMM，无 int8 内核 |

cublas 已 T 的 39 个（对照系）：生命周期 2（Create_v2/Destroy_v2）+ GEMM 4（GemmEx/Sgemm_v2/SgemmStridedBatched/Sgemv_v2）+ Get/Set/状态族 33（SA-0076 纯转发强壳 + SA-0015/0021 计算）。

### 2.3 cublasLt（W=177，声明 42 + 桩 135）

| 家族 | 符号数 | 声明 | 观测（observed=1，稳态 calls=0） | 备注 |
| --- | --- | --- | --- | --- |
| **桩：typed Matmul**（17 dtype 码 × {Matmul, AlgoCapGetAttribute, AlgoCheck, AlgoGetHeuristic, AlgoGetIds, AlgoInit}） | 102 | 0 | 0 | dtype 码：ACC/BII/BSB/BSS/CCC/DDD/HHH/HSH/HSS/KCC/KCK/SSS/TSS/TST/VCC/**VCV**/ZZZ（SA-0080 记作「VCVM」，导出表实名为 `cublasLtVCVMatmul*` → 码 = VCV，§7）；性质 = nvjet 内部 GEMM 后端表面（SA-0080 §3.2/3.3） |
| **桩：LegacyGemm 桥**（12） | 12 | 0 | 0 | 经典 cublas GEMM 的 Lt 内部桥（SA-0080 §3.2） |
| **桩：for_cublas 桥**（9） | 9 | 0 | 0 | 名字自述「for cublas」（SA-0080 §3.2） |
| **桩：散件内部**（8：AlgoCharacteristicGetAttribute / CtxInit / ShutdownCtx / {Get,Set}EnvironmentMode / HeuristicLutSerializeEntry / MatmulAlgoConfigGetAttributeRange / ClearNvjetCache） | 8 | 0 | 0 | CtxInit/ShutdownCtx = cublas 句柄生命周期的 Lt 侧桥（SA-0080 §3.7）；EnvironmentMode 属 B 类豁免候选但有 cusolver 跨库引用实锤（§6） |
| **桩：HeuristicsCache**（Create/Destroy/Get/Put，4） | 4 | 0 | 0 | 跨版本改名 = 内部 API 特征（SA-0080 §3.8）；GetCapacity/SetCapacity 反而**有**声明（下表） |
| 生命周期（Create/Destroy） | 2 | 2 | **Create ✓** | Create 必须到达官方（句柄不透明，SA-0076 同构） |
| 版本/状态/错误（GetVersion/GetCudartVersion/GetProperty/GetStatusName/GetStatusString） | 5 | 5 | **GetVersion ✓** | |
| Logger（SetCallback/SetFile/SetLevel/SetMask/ForceDisable/OpenFile） | 6 | 6 | 0 | |
| Matmul algo 管理（AlgoCapGetAttribute/AlgoCheck/AlgoConfigGet{,Set}Attribute/AlgoGetIds/AlgoInit） | 6 | 6 | **5 ✓**（AlgoGetIds 外） | 官方算法库表面 → 转发为主 |
| MatmulDesc 生命周期（Create/GetAttribute/Init_internal） | 3 | 3 | **GetAttribute ✓** | Set/Destroy 已 T |
| MatmulPreference 生命周期（Create/GetAttribute/Init_internal） | 3 | 3 | 0 | Set/Destroy 已 T |
| MatrixLayout 生命周期（Create/GetAttribute/SetAttribute/Init_internal） | 4 | 4 | **Get ✓ Set ✓** | Destroy 已 T（观测 150 次） |
| MatrixTransform（MatrixTransform 算子 + Desc Create/Destroy/Get/Set/Init_internal） | 6 | 6 | **3 ✓**（Transform/DescDestroy/DescSetAttribute） | 算子本体归类**待议**（§3.4） |
| HeuristicsCache 容量（GetCapacity/SetCapacity） | 2 | 2 | 0 | |
| EmulationDesc（Create/Destroy/Get/Set/Init_internal） | 5 | 5 | 0 | CUDA 12.9+ 的 fp32 仿真特性表面 |

cublasLt 已 T 的 7 个 = **恰好是 PyTorch 稳态观测的 7 个**（Matmul 50 / AlgoGetHeuristic 50 / MatmulDescDestroy 50 / MatmulDescSetAttribute 200 / MatmulPreferenceDestroy 50 / MatmulPreferenceSetAttribute 250 / MatrixLayoutDestroy 150；SA-0015/SA-0095/SA-0097 准入在案）。

### 2.4 cudnn（W=222，声明 218 + 桩 4）

| 家族 | 符号数 | 声明 | 观测 | 备注 |
| --- | --- | --- | --- | --- |
| Convolution ops + desc（Forward/BackwardData/BackwardFilter/BiasActivation/BackwardBias + Conv/Filter desc 族 + GroupCount/MathType/ReorderType + FoldedConv + FilterSizeInBytes + ReorderFilterAndBias） | 29 | 29 | 0 | torch 的 conv 走 **Backend API**（own-conv 53/53，SA-0089）；legacy conv 入口观测 0 |
| RNN（v8/v9：Forward/BackwardData/BackwardWeights/BuildRNNDynamic + RNN/RNNData/SeqData desc 族 + TempSpace/WeightParams/WeightSpace + Clip v8/v9） | 23 | 23 | 0 | 重内核；torch 2.x 自有 RNN 内核 |
| Conv algo find/get/workspace（Find×6 / Get*Algorithm_v7×3 / MaxCount×3 / WorkspaceSize×3） | 15 | 15 | 0 | 官方启发式引擎表面 |
| 版本/错误/串/回调/流（GetVersion/GetProperty/GetCudartVersion/GetMaxDeviceVersion/GetErrorString/GetLastErrorString/QueryRuntimeError/Get{,Set}Callback/GetStream + VersionCheck×5） | 15 | 15 | **GetProperty / GraphVersionCheck / OpsVersionCheck ✓**（加载期）；GetVersion 稳态 3（SA-0102 在途） | |
| CTCLoss（Loss/Loss_v8 + desc 族 v8/v9/Ex + WorkspaceSize） | 14 | 14 | 0 | |
| FusedOps（ConstParamPack/VariantParamPack/Plan 的 Create/Destroy/Execute/MakePlan/Get{,Set}Attribute） | 12 | 12 | 0 | 框架型 API |
| Transform ops（TransformTensor{,Ex}/TransformFilter/ScaleTensor/AddTensor/Im2Col/InitTransformDest + TensorTransform desc 族） | 10 | 10 | 0 | |
| Pooling（Forward/Backward + Pooling2d/Nd desc 族 + ForwardOutputDim×2） | 10 | 10 | **4 ✓ 稳态**（Create/Destroy/SetNd/Forward —— SA-0102 在途） | ResNet 7×7 max pool |
| BatchNorm（ForwardInference/ForwardTraining{,Ex}/Backward{,Ex} + DeriveBNTensorDescriptor + Get*Workspace/Reserve×3） | 9 | 9 | **ForwardInference ✓ 稳态 53**（SA-0102 在途） | 推理无描述符（mean/var 直接入参）；训练族属 DoD 次阶段 |
| Dropout（Forward/Backward + desc 族 + ReserveSpace/StatesSize + Restore） | 9 | 9 | 0 | |
| MultiHeadAttn（Forward/BackwardData/BackwardWeights + Attn desc 族 + Buffers/Weights） | 9 | 9 | 0 | torch SDPA 走自有内核/Backend graph |
| Normalization（ForwardInference/ForwardTraining/Backward + Get*Workspace/Reserve×3 + DeriveNormTensorDescriptor） | 7 | 7 | 0 | LayerNorm/GroupNorm；torch 自有内核 |
| Softmax（Forward/Backward） | 2 | 2 | 0 | |
| Activation（Forward/Backward + desc 族 + SwishBeta×2） | 8 | 8 | 0 | |
| ReduceTensor（ReduceTensor + desc 族 + ReductionIndices/WorkspaceSize + ExecutionPlanWorkspaceSize） | 8 | 8 | 0 | |
| Tensor desc 剩余（SetTensor/SetTensor4d{,Ex}/SetTensorNdDescriptorEx/GetTensor4d/NdDescriptor/GetTensorSizeInBytes） | 7 | 7 | 0 | Create/Destroy/SetNd **已 T**（ResNet 观测 108 次，SA-0090） |
| SpatialTransformer（Sampler/GridGenerator ×Fwd/Bwd + desc 族） | 7 | 7 | 0 | |
| CausalConv1d（Fwd/Bwd ×2 + Nwh ×2 + B2B ×2） | 6 | 6 | 0 | |
| DivisiveNormalization（Forward/Backward） | 2 | 2 | 0 | 独立算子族（聚类时曾并入 Normalization，本报告已拆分） |
| LRN（LRNCrossChannel Fwd/Bwd + desc 族） | 6 | 6 | 0 | |
| OpTensor（OpTensor + desc 族） | 5 | 5 | 0 | |
| Backend API 非描述符（BackendInitialize/PopulateCudaGraph/UpdateCudaGraph） | 3 | 3 | 0 | 描述符 6 个已 T（SA-0090/SA-0027/SA-0028） |
| 生命周期（Create/Destroy） | 2 | 2 | **Create ✓ 稳态 2** | **单列调查批**（§5 P1；SA-0102 明确不含） |
| **名称级桩**（GetBackdoor/SetBackdoor/SetBackdoorEx/GetRNNDropoutLocationsInternal） | **4** | **0** | 0 | §2.6、§6 |

cudnn 已 T 的 10 个：Backend 6（CreateDescriptor 1478/DestroyDescriptor 1430/SetAttribute 1122/GetAttribute 452/Finalize 302/Execute 110 —— SA-0090 纯转发强壳 + SA-0027/SA-0028 自研 Execute）+ Tensor desc 3（Create/Destroy/SetNd 各 108）+ SetStream（107）。

### 2.5 libcudart（W=39，全部已档永久尾）

| 组 | 符号数 | 声明 | 归宿 |
| --- | --- | --- | --- |
| EGL/GL/Graphics 互操作（cudaEGLStream* 9 / cudaGL* 9 / cudaGraphics* 11） | 29 | 29（cuda_gl_interop.h / cuda_egl_interop.h） | **永久转发**：语义依赖宿主 EGL/OpenGL 上下文（stage2-batches §5 已档；理由草稿 §6.4） |
| `__cuda*` 内部接口（RegisterFatBinary/Function/Var/ManagedVar、InitModule、{Push,Pop}CallConfiguration、GetKernel、UnregisterFatBinary） | 10 | 0 | **永久转发**：runtime 内部注册/记账，复刻 = 复刻内部状态表（stage2-batches §5；§6.5） |

> 注：stage2-batches §5 的「永久只转发 45」中另有纹理对象 5 个，现已是 T（「T 但实际 = 内部转发官方」，notes 已记）—— 不在当前 W 尾里。libcudart T=383/422（90.8%），阶段 2 实质收官。

### 2.6 名称级转发桩 148（单独成类）

**识别**：`full_surface.csv` notes 列原文 = **「名称级转发桩（无公开声明；只用名称，不猜测签名）」**（route c 产物，防链接失败）。逐符号头文件取证（`~/sa0103/header_forensics.py`，扫 cublas_api.h/cublas.h/cublasXt.h/cublas_v2.h/cublasLt.h/cudnn 7 头/cuda_runtime_api.h 等）：**无声明集合与 notes 标记集合 148/148 精确一致** —— 两个独立证据源互证。

| 库 | 族 | 个数 | 名称级外部证据（SA-0080） | 性质（SA-0080 §3，公开证据） |
| --- | --- | --- | --- | --- |
| cublasLt | typed Matmul 17×6 | 102 | TF `cublasLt.symbols` ✓（17/17 族） | nvjet 内部 GEMM 后端表面（NVIDIA 官方论坛证实 nvjet = internal kernel backend） |
| cublasLt | LegacyGemm | 12 | TF ✓ | 经典 cublas GEMM 的 Lt 内部桥 |
| cublasLt | for_cublas | 9 | TF ✓ | 同上（名字自述） |
| cublasLt | HeuristicsCache Create/Destroy/Get/Put | 4 | ✗（TF 只有 GetCapacity/SetCapacity） | 内部对象管理，跨版本改名 = 内部 API 特征 |
| cublasLt | 散件（CtxInit/ShutdownCtx/EnvironmentMode×2/AlgoCharacteristic/HeuristicLut/ConfigGetAttributeRange/ClearNvjetCache） | 8 | 6 ✓ / EnvironmentMode×2 ✗ | CtxInit/ShutdownCtx = 句柄生命周期 Lt 侧桥；其余内部旋钮 |
| cublas | bdmm（S/D/C/Z） | 4 | TF ✓ | 性质无法证实（与 MAGMA 仅弱关联线索） |
| cublas | Backdoor（Get/Set/SetBackdoorEx） | 3 | TF ✓ | 内部调试/配置机制（非安全后门语义，SA-0080 §3.4） |
| cublas | EnvironmentMode（Get/Set） | 2 | ✗ | **B 类豁免候选，但 cusolver/cuOpt 跨库引用实锤**（公开报错 `undefined symbol: cublasSetEnvironmentMode, version libcublas.so.12`）→ 必须保留符号 |
| cudnn | Backdoor（Get/Set/SetBackdoorEx） | 3 | TF ✓ | 与 cublas Backdoor 同构 |
| cudnn | GetRNNDropoutLocationsInternal | 1 | TF ✓ | `Internal` 后缀自述，无法证实 |
| **合计** | | **148** | **139 ✓ / 9 ✗** | |

**任务书建议的处置**（本报告采纳）：归**类 (iv) 文档化尾部** —— 维持 W + 成文理由（§6），除非出现观测价值证据。当前证据：**SA-0089 结论 #5 实测 148 桩在 torch 工作负载（ResNet-50/ViT-B/16 全量推理）中命中 = 0**（NOT-EXPORTED-BY-US 全 0）；TF XLA 对它们的用法是**加载期按名 dlsym**（stub.bzl 蹦床），即「符号存在」本身就是价值（防链接失败）—— 这正是 W 桩已提供的。

### 2.7 观测状态交叉（三源汇总）

| 观测源 | 口径 | 对 W 的命中 |
| --- | --- | --- |
| `coverage.csv`（稳态单次推理，六模型） | calls>0 | **7 个 cudnn W**（BN 推理 53 / Create 2 / GetVersion 3 / Pooling desc 三件套 1+1+1 / PoolingForward 1）；其余 calls>0 行全为 T |
| `full_surface.csv` observed=1 且 calls=0 | 加载/示踪期触碰 | **16 个**：cublasLt 13（Create/GetVersion/algo 管理 5/MatmulDescGet/MatrixLayoutGet{,Set}/MatrixTransform 3）+ cudnn 3（GetProperty/GraphVersionCheck/OpsVersionCheck）—— SA-0024 的 TF/JAX 记录 |
| SA-0089（ResNet-50/ViT-B/16）/ SA-0093/0095/0097（Qwen2.5-1.5B fp16 LLM） | 模型实跑 + 准入计数 | 稳态热面全 T（cublasLtMatmul 20496 次准入本地 / cublasGemmEx 27572 次准入本地 / own-conv 53/53）；**148 桩命中 0**；SA-0097 点名未实现 Ex 变体（GemmEx_64/Strided/Batched）仍 W |

---

## 3. §一 产出 2 · 可实施性四分类

### 3.1 分类判据（含一个贯穿性事实）

| 类 | 判据 | T 的形态 |
| --- | --- | --- |
| **(i) 薄封装** | 描述符/句柄/状态的 get-set-create-destroy，语义 = 对象字段管理，无计算内核 | **纯转发强壳**（binding T + notes「T 但实际 = 内部转发官方」）或无状态函数的真本地实现 |
| **(ii) 内核路由变体** | 现有内核（fp32/fp16/bf16 GEMM/GEMV/WMMA）能接的组合，只是入口/签名/索引宽度不同 | 真本地计算：入口适配 → 现有内核 |
| **(iii) 需新内核的计算** | 真算子，要写 kernel（含「可由现有 T 原语组合但无现成内核」者，单独标注） | 真本地计算：新内核 + 差分 |
| **(iv) 文档化尾部** | 无公开声明 / 宿主依赖 / runtime 内部 —— 永久转发 + 成文理由（DoD #5） | 维持 W，不爬 |

**贯穿性事实（决定类 (i) 的 T 形态）**：cublas/cublasLt/cudnn 的句柄与描述符全是**官方不透明结构体**（`cudnnHandle_t = struct cudnnContext*`、`cublasLtMatmulDesc_t` 等，公开头转录）。SA-0076 实测：状态住在官方句柄里，Set/Destroy **必须**到达官方（否则后续计算用旧状态 = 静默行为分歧），Get 转发读在「测试世界（直接 dlopen 官方建句柄）」与「产物世界」都正确，影子方案被实测否决（失同步面 + 地址复用 + 收益仅纳秒级）。SA-0090 进一步：**创建一旦由我们接管，官方 Finalize/Execute 会解引用我们的对象 → 崩**。→ 类 (i) 的诚实 T 形态 = 纯转发强壳；「本地影子状态」是未来优化项，不是本批默认。

### 3.2 逐家族分类表

**cublas（717）**

| 家族 | 符号数 | 类 | 依据/备注 |
| --- | --- | --- | --- |
| GEMM Ex 泛型变体 | 7 | **(ii)** | GemmEx 已 T（dtype 分派 fp32/fp16/bf16 现成）；变体 = 64 位索引 + batched/strided/grouped 入口 |
| Hgemm（fp16） | 6 | **(ii)** | gemm_half WMMA 内核现成（SA-0095/0097 在用）；Hgemm 是其 legacy 入口 |
| V1 GEMM typed · S 型 | 9 | **(ii)** | Sgemm_v2/SgemmStridedBatched 已 T → 同内核入口变体 |
| V1 level-2 · Sgemv 子集 | 6 | **(ii)** | Sgemv_v2 已 T |
| V1 GEMM typed · C/D/Z 型 | 35 | **(iii)** | 复数/fp64 内核（§3.3） |
| V1 level-1（138+28）/ level-2 其余（201）/ level-3 非 GEMM（134）/ Ex 非类型（22） | 523 | **(iii)** | 新内核（L1/L2 多为 elementwise/reduce 小内核；工作量主体） |
| V1 batched LU/QR | 32 | **(iii)** | LU/QR 内核，重；框架不经此路径（cusolver 地盘） |
| V1 host↔device 拷贝助手 | 16 | **(iii)·平凡** | **无新内核** —— cudaMemcpy（已 T）组合；工作量≈薄封装 |
| V1 生命周期/错误 | 6 | **(i)** | V1 全局状态 → 纯转发强壳 |
| 混合精度 GEMV batched（HSH/HSS/TSS/TST） | 16 | **(iii)** | 类型组合内核；torch fp16 gemv 实走 LtMatmul → 无观测价值，低优先 |
| Uint8gemmBias | 1 | **(iii)** | 需 int8 内核；量化模型才用，当前无观测 |
| cublasXt | 51 | **待议** | 技术上可自研（多设备编排）；是否纳入终局范围是**范围决策**（§3.4-a） |
| 名称级桩 | 9 | **(iv)** | §2.6 |

**cublasLt（177）**

| 家族 | 符号数 | 类 | 依据/备注 |
| --- | --- | --- | --- |
| 生命周期 Create/Destroy | 2 | **(i)** | 句柄不透明 → 纯转发强壳（Create 必须到达官方） |
| 版本/状态/错误 | 5 | **(i)** | GetVersion 需 grounding（SA-0102 同款：返回值影响框架 API 路径选择）；GetProperty/StatusName/String 转发或本地表 |
| Logger | 6 | **(i)** | 官方日志器状态 → 转发 |
| Matmul algo 管理 | 6 | **(i)** | 官方算法库表面（algo ID 不透明）→ 转发；Config{Get,Set} 同 |
| MatmulDesc / MatmulPreference / MatrixLayout 生命周期 | 3+3+4 | **(i)** | 纯转发强壳（SA-0014/SA-0090 模式；Set/Destroy 已 T 的同族补齐） |
| MatrixTransform 描述符 | 5 | **(i)** | 同上 |
| MatrixTransform（算子本体） | 1 | **待议** | 布局转换计算：(ii) 拷贝/GEMM 组合 vs (iii) 新内核 —— 证据不足（§3.4-b） |
| HeuristicsCache 容量 | 2 | **(i)** | 官方缓存状态 → 转发 |
| EmulationDesc | 5 | **(i)** | 官方特性表面 → 转发 |
| 名称级桩（102+12+9+4+8） | 135 | **(iv)** | §2.6 |

**cudnn（222）**

| 家族 | 符号数 | 类 | 依据/备注 |
| --- | --- | --- | --- |
| 生命周期 Create/Destroy | 2 | **(i)·单列** | cudnnCreate 观测 2 次 + 横切面（全部 cudnn T 函数依赖句柄形态）→ 调查批 P1；**接管创建有崩溃红线**（SA-0090/ADR-005） |
| 版本/错误/串/回调/流 | 15 | **(i)** | 转发为主；GetErrorString 类可本地表；QueryRuntimeError 是官方线程局部状态 → 转发 |
| Tensor desc 剩余 | 7 | **(i)** | 官方对象读/写 → 转发（Create/Destroy/SetNd 已 T） |
| Pooling desc 剩余（Get2d/GetNd/Set2d/两个 ForwardOutputDim） | 5 | **(i)** | OutputDim 是描述符的纯函数，可本地算（先经官方 Get 读描述符）；其余转发 |
| BN desc 派生/工作区（DeriveBN + Get*×3） | 4 | **(i)** | 工作区尺寸 = 官方启发式 → 转发；DeriveBN 可本地（纯计算） |
| Backend 非描述符 | 3 | **(i)** | 官方状态/图捕获集成 → 转发 |
| BatchNorm 训练族（ForwardTraining{,Ex}/Backward{,Ex}） | 4 | **(iii)** | 归约+elementwise 新内核；DoD「先推理后训练」→ 次阶段 |
| Pooling Backward | 1 | **(iii)** | 需 max-index 反向内核（SA-0102 只做前向） |
| Convolution ops（Forward/BackwardData/BackwardFilter/BiasActivation/BackwardBias） | 5 | **(ii)/(iii) 边界** | Forward/BackwardFilter 可由 im2col+GEMM 组合（im2col_* 内核在案，SA-0102 红线提及）→ **(ii)·部分 T**（fp32、无 algo 选择，诚实标注限制）；BackwardData 需 col2grad scatter 内核 → **(iii)** |
| Convolution desc/config 族（Conv/Filter desc + GroupCount/MathType/ReorderType + FoldedConv + FilterSizeInBytes + ReorderFilterAndBias；= ops+desc 族 29 减 5 ops） | 24 | **(i)** | 官方对象/配置 → 转发 |
| Conv algo find/get/workspace（Find×6 / Get*Algorithm_v7×3 / MaxCount×3 / WorkspaceSize×3） | 15 | **(i)** | 官方启发式引擎表面 → 转发 |
| Activation/Softmax/Dropout（计算 + desc） | 8+2+9 | **(iii)·小** + (i) | elementwise/reduce/RNG 小内核；**当前 trace 观测 0** → 排期前先 retrace（§8-c） |
| LRN/OpTensor/ReduceTensor/Transform ops（计算 + desc） | 6+5+8+10 | **(iii)·小/中** + (i) | 同上，观测 0 |
| RNN/CTC/MHA/Normalization/DivisiveNorm/SpatialTransformer/CausalConv1d/FusedOps | 23+14+9+7+2+7+6+12 | **(iii)·重** | 重型新内核；DoD 终局长尾，观测 0 |
| 名称级桩 | 4 | **(iv)** | §2.6 |

> **脚注（SA-0102 在途 6 符号的归属）**：本表行计数为「家族全量」，SA-0102 在途符号含于其中但不重复规划 —— `cudnnGetVersion`（计入版本/错误行 15）；`cudnnBatchNormalizationForwardInference`（BN 族 9 = 训练 4 + desc 4 + 此 1）；`cudnnCreate/Destroy/SetNd/PoolingForward`（4 个，Pooling 族 10 = desc 剩余 5 + Backward 1 + 此 4）。其中 Create/Destroy/SetNd 为类 (i)、Forward/GetVersion 为类 (iii)。

**libcudart（39）**：全部 **(iv)**（§2.5、§6.4/§6.5）。

### 3.3 任务书问题的直接回答：Dgemm/Zgemm/Cgemm 归哪类？

**全部归类 (iii)**（需新内核），理由：

- `cublasDgemm*`（9 个）= **fp64** GEMM。现有内核是 fp32/fp16/bf16（WMMA/GEMV）。用 fp32 内核算 fp64 数据 = 改变数值语义（舍入/动态范围），差分容差（`rtol=1e-5` 档）不可能过 → **不是「入口变体」，是「另一种计算」** → 需 fp64 内核。
- `cublasCgemm*`（17，含 3m）/ `cublasZgemm*`（9）= **复数** fp32/fp64 GEMM。复数 GEMM = 实部/虚部组合算术 + 交错布局处理；「4× 实 GEMM 组合」路线仍需复数缩放/加法的新 kernel 代码与布局适配，且 3m 变体有专门的算术恒等式 → 归 (iii)（组合路线可作为实现手段，不改变分类）。
- **「fp32 可达的部分」= S 型 GEMM 族 9 个 + Sgemv 6 个 + Hgemm 6 个 + GEMM Ex 泛型 7 个**（共 28）—— 这些才是现有 fp32/fp16/bf16 内核能接的入口变体（类 ii）。其中 Sgemm_v2/SgemmStridedBatched/Sgemv_v2/GemmEx 已 T，W 侧余 28 个同机制。

### 3.4 待议项（不硬拍，给两种归类的影响分析）

**(a) cublasXt 51 个 —— (iii) 长尾批 vs 范围外尾部**

| 选项 | 含义 | 影响 |
| --- | --- | --- |
| A · 归 (iii) 长尾 | 最终自研（多设备编排 + 现有内核复用） | T 终局 +51 的可能；工作量大（多 GPU 编排、块划分、CPU 例程）；**无观测价值**（三框架推理不用；M0–M6 均单卡目标） |
| B · 范围外尾部 | 维持 W + 成文理由「多 GPU 超出当前单卡目标平台；三框架无观测调用方」 | T 占比终局少 51；理由属「暂不做 + 范围」而非「无法自研」→ **需要人类拍板范围**（DoD #5 的「为什么不能自研」字面上不覆盖它） |

**推荐**：短期按 B 记录理由（现在就把话写下来），终局归属留给范围决策；若人类把多 GPU 纳入终局 → 转 A 排最后一批。cublasXt.h 无 deprecation 标记（取证在案），不能以「已废弃」为由。

**(b) cublasLt MatrixTransform 算子本体（1 个）—— (ii) 组合 vs (iii) 新内核**

| 选项 | 含义 | 影响 |
| --- | --- | --- |
| A · (ii) | 视为拷贝/GEMM 可组合的布局转换 | 若官方语义含缩放/类型转换/任意 stride 组合，组合路线可能覆盖不全 → 部分 T 的诚实标注负担 |
| B · (iii) | 视为需专门内核的转换计算 | 工作量略大；语义边界清楚 |

**推荐**：B（(iii)·小），除非后续出现观测价值再升级。当前仅加载期观测（TF/JAX），无稳态调用。

**(c)（非分类待议，排期前置）cudnn Activation/Softmax/Dropout 等「观测 0」算子族**：分类明确（(iii)·小），但**排期依据**缺失 —— 六模型 trace 全部 0 调用（torch 对这些算子多用自有内核）。建议：排期前先做一次轻量 retrace（ResNet/ViT/LLM 三负载的 cudnn legacy 调用面确认），确认 0 则降为 DoD 长尾末批，避免「为爬而爬」（AGENTS.md §4.2：不要为了提高覆盖率而做事）。

---

## 4. §一 产出 3 · 价值排序

### 4.1 评分方法（透明可复算）

**价值分 V = 10·O + 3·C + L**

| 维 | 取值 | 含义 |
| --- | --- | --- |
| O 观测 | 3 = 稳态观测（calls>0）；2 = 加载期观测（observed=1，calls=0）；1 = 已知热面补齐（框架确定会调，观测缺席有口径解释）；0 = 无证据 | 任务书权重①「观测面」 |
| C 完整性 | 2 = 闭合一条观测路径的家族；1 = 框架邻接家族；0 = 纯长尾 | 权重②「家族完整性」 |
| L 长尾 | 1 = DoD 终局可自研；0 = 尾部（不爬） | 权重③ |

**排除声明**：SA-0102 在途 6 符号（`cudnnBatchNormalizationForwardInference` / `cudnnCreatePoolingDescriptor` / `cudnnDestroyPoolingDescriptor` / `cudnnSetPoolingNdDescriptor` / `cudnnPoolingForward` / `cudnnGetVersion`）**不在本计划重复规划**；`cudnnCreate` 单列 P1。

### 4.2 家族价值排序表（可爬坡部分）

| 排名 | 家族（库） | 符号数 | O | C | L | V | 一句话理由 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | cudnn 生命周期 Create/Destroy | 2 | 3 | 2 | 1 | **37** | 稳态观测（Create=2）+ 横切面：不解决它，cudnn 全族所有权无从谈起；有崩溃红线 → 调查批 |
| 2 | cublasLt 描述符/状态族（除 MatrixTransform 算子） | 41 | 2 | 2 | 1 | **27** | 加载期观测 13 + torch 每次 linear 的热面补齐（Create 族观测缺席是 interposer 口径假象，§7）；闭合观测最多的库 |
| 3 | cudnn 版本/错误/串/回调/流 | 15 | 2 | 2 | 1 | **27** | 加载期观测 3（GetProperty/GraphVersionCheck/OpsVersionCheck）+ legacy 面基础 |
| 4 | cublas GEMM Ex 泛型 + Hgemm | 13 | 1 | 2 | 1 | **17** | SA-0097 点名缺口；大张量/batched 路径（torch bmm）完整性；类 (ii) 便宜 |
| 5 | cudnn Tensor desc 剩余 | 7 | 1 | 2 | 1 | **17** | ResNet 路径已观测同族（Create/SetNd T，108 次）；补齐 Get/Set 即闭合 |
| 6 | cudnn Pooling desc 剩余（5）+ BN desc 派生/工作区（4） | 9 | 1 | 2 | 1 | **17** | SA-0102 同族延续（观测路径闭合）；复用其句柄/描述符方案 |
| 7 | cublas V1 GEMM S 型（9）+ Sgemv（6） | 15 | 0 | 1 | 1 | **4** | 类 (ii) 便宜（内核现成）；V1 legacy 无观测 → 完整性驱动 |
| 8 | cudnn Backend 非描述符（3） | 3 | 0 | 1 | 1 | **4** | torch frontend 邻接；转发即可 |
| 9 | cudnn Activation/Softmax/Dropout | 19 | 0 | 1 | 1 | **4** | 观测 0 → retrace 前置（§3.4-c） |
| 10 | cublas V1 host 拷贝助手 | 16 | 0 | 0 | 1 | **1** | cudaMemcpy 组合，平凡 |
| 11 | cublas V1 生命周期/错误 | 6 | 0 | 0 | 1 | **1** | 纯转发壳；V1 legacy |
| 12 | cublas V1 L1/L2/L3/Ex/LU/混合 GEMV/Uint8/C-D-Z GEMM（+ host 拷贝 16 平凡） | 623 | 0 | 0 | 1 | **1** | DoD 终局长尾主体（另 V1 生命周期 6 = 类 i，并入 P7 顺带）；按族切批，S 型先、复数/fp64 后 |
| 13 | cudnn 算子面（Conv legacy ops 5/BN 训练 4/Pooling Bwd/RNN/CTC/MHA/Norm/DivisiveNorm/SpatialTf/CausalConv1d/FusedOps/Transform/Reduce/OpTensor/LRN 及其 desc 部） | 119 | 0 | 0 | 1 | **1** | 重型内核；观测 0；DoD 末批 |
| 14 | cudnn Conv desc/config 24 + Conv algo 启发式 15 | 39 | 0 | 1 | 1 | **4** | legacy conv 的描述符/algo 面纯转发闭合（P4 的一部分；conv 本体观测 0，torch 走 Backend） |
| — | cublasXt | 51 | — | — | — | **待议** | §3.4-a |
| — | 名称级桩 148 + libcudart 尾 39 | 187 | — | — | 0 | **尾部** | §5.2 不爬清单 + §6 理由 |

---

## 5. §一 产出 4 · 切批计划（PM 派单依据）

> 粒度纪律：一批 = 一个函数族（R1）；单批 src ≤ ~1 万行（AGENTS.md §4.3）。工作量为规划级估算（S ≈ <500 行、M ≈ 0.5–2k、L ≈ 2–6k、XL > 6k，含单测与差分代码）。**SA-0102 在途批不重复规划。**

| 批 | 任务 ID（建议） | 内容 | 符号数 | 类 | 工作量 | 依赖/前置 | 观测价值 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **P1** | `T-cudnn-handle-lifecycle` | cudnnCreate/Destroy 句柄生命周期**调查批**：先出选项报告（a 纯转发强壳 / b 影子句柄全链差分 / c 长期 W + 理由），PM/人类拍板后再实现；崩溃红线照 SA-0090/ADR-005 | 2 | (i)·横切 | S（调查）+ M（实现） | 读 SA-0090 句柄方案（只读） | ★★★（观测 2 + 解锁 cudnn 全族） |
| **P2** | `T-cublaslt-desc-family` | cublasLt 声明族 41 符号纯转发强壳（生命周期 2 / 版本状态 5 / Logger 6 / algo 管理 6 / MatmulDesc 3 / MatmulPreference 3 / MatrixLayout 4 / MatrixTransformDesc 5 / 缓存容量 2 / EmulationDesc 5）；照 SA-0014/SA-0076/SA-0090 模式；MatrixTransform 算子除外 | 41 | (i) | M | 无（模式已确立） | ★★★（加载期 13 + 热面补齐） |
| **P3** | `T-cublas-gemm-ex-variants` | GEMM Ex 泛型 7 + Hgemm 6 → 路由现有 fp32/fp16/bf16 内核（GemmEx T 实现的 dtype 分派 + gemm_half WMMA）；64 位索引 + batched/strided/grouped 入口适配 | 13 | (ii) | M–L | GemmEx T（已）；**前置：轻量 retrace 确认 torch 实调变体**（bmm→StridedBatchedEx?） | ★★（SA-0097 缺口） |
| **P4** | `T-cudnn-legacy-desc-complete` | cudnn legacy 描述符/algo 面补齐 72：Tensor desc 7 + Pooling desc 5（Get2d/GetNd/Set2d/两 OutputDim）+ BN desc 4 + 版本/错误/串/回调/流 14（GetVersion 除外，SA-0102）+ Backend 非描述符 3 + Conv desc/config 24 + Conv algo 启发式 15 | 72 | (i) | M | SA-0102 交付（描述符方案复用） | ★★（观测路径闭合 + 加载期 3） |
| **P5** | `T-cublas-v1-sgemm-family` | V1 GEMM S 型 9 + Sgemv 6 → 现有 fp32 内核入口变体 | 15 | (ii) | M | Sgemm_v2/Sgemv_v2 T（已） | ★（完整性） |
| **P6** | `T-cudnn-legacy-ops-retrace` | **调研批**：ResNet/ViT/LLM 三负载 retrace，确认 torch 是否实调 cudnn legacy 算子（Activation/Softmax/Dropout/OpTensor/Transform/Reduce/LRN）；0 调用 → 降 DoD 末批并记录 | 0（调研；涉及 19 符号） | — | S | 无 | grounding |
| **P7+** | `T-cublas-v1-blas-*`（按族切） | DoD 长尾：V1 L1（166）→ L2（201，S 先）→ L3 非 GEMM（134）→ Ex 非类型（22）→ batched LU（32）→ host 拷贝（16，平凡）→ 生命周期（6，类 i 顺带）→ 混合 GEMV（16）→ Uint8（1）→ GEMM C/D/Z（35） | 629 | (iii) 为主 | 多批 | P5 模式 | 长尾 |
| **P8+** | `T-cudnn-ops-*`（按族切） | DoD 末批：Conv legacy ops（im2col+GEMM 组合先行）→ 小算子族（按 P6 结论）→ 重算子（RNN/CTC/MHA/Norm/...） | 119 | (iii) 重 | 多批 XL | P4/P6 | 长尾 |

**合计可爬坡 968**（= cublas 708 + cublasLt 42 + cudnn 218）= SA-0102 在途 **6** + P1–P5 **143**（2+41+13+72+15）+ P6 待 retrace **19** + P7 **629** + P8 **119** + MatrixTransform 算子 **1**（待议）+ cublasXt **51**（待议）。验算：6+143+19+629+119+1+51 = 968 ✓。

**尾部（不爬，187）**：名称级桩 148 + libcudart 39 —— 见 §5.2 与 §6。

### 5.2 不建议爬坡清单（DoD #5 素材索引）

| 组 | 符号数 | 归宿 | 理由草稿 |
| --- | --- | --- | --- |
| 名称级桩（cublasLt 135 / cublas 9 / cudnn 4） | 148 | 维持 W | §6.1–§6.3（无公开声明 + 内部 API 性质 + TF 名称级转发先例） |
| libcudart EGL/GL/Graphics | 29 | 维持 W | §6.4（宿主图形栈依赖；stage2-batches §5 已档） |
| libcudart `__cuda*` | 10 | 维持 W | §6.5（runtime 内部记账；stage2-batches §5 已档） |
| cublasXt | 51 | **待议** | §3.4-a（范围决策；推荐先记录「暂不做 + 单卡目标」理由） |

### 5.3 与既有台账的衔接

- **阶段 2（libcudart）**：W 尾 39 全为已档永久转发 → 阶段 2 实质收官（T 90.8%）；stage2-batches 的 E/A/F 批不再新增。
- **阶段 3（CUDA-X）**：本计划 = 阶段 3 的 W→T 爬坡主台账；P1–P5 为第一波（观测面 + 热面），P6 为 grounding，P7+/P8+ 为终局长尾。人类 2026-12-08「功能优先，T 占比爬坡」拍板 → 排序按 §4.2。
- **里程碑对照**：DoD #1（三大框架跑通）当前证据 = PyTorch 跑通（SA-0058/0089/0093/0095/0097）；TF 被 cu12 soname 阻断（SA-0058 §2.3）；JAX 未测。**P2/P4 的加载期观测族（16 个）是 TF/JAX 启动面的唯一现有证据** —— 是否为其投入取决于 §8-b 的范围决策。

---

## 6. §一 产出 5 · 类 (iv) 尾部的 DoD #5 成文理由草稿

> 供 PM 验收后回填 `full_surface.csv` notes 与 `registry.jsonl` pitfalls。每条只引用公开事实（官方头文件/公开文档/既有调研/实测记录），不引用任何非公开信息。

### 6.1 cublasLt 名称级桩（135 个）

**共同理由（全族适用）**：
1. **无带签名的公开声明** —— 四路独立阴性证据（SA-0080 §2.3）：本机 39 棵 include 树（apt + 4 venv pip，含 CUDA 13.0/13.1）0/148 命中；cuBLAS 13.5 官方文档全文 0/148；CUDA 10.2 旧版公开头 0 命中；公开 changelog 从未出现。净室纪律（AGENTS.md §7.2）禁止猜签名 → **没有 ABI 契约可供实现**，「自研」无从定义。
2. **性质 = 官方内部实现表面**（SA-0080 §3，公开证据）：typed Matmul 102 = nvjet 内部 GEMM 后端表面（NVIDIA 官方论坛证实 nvjet 为 internal kernel backend）；LegacyGemm 12 + for_cublas 9 + CtxInit/ShutdownCtx = cublas↔cublasLt 内部桥接；EnvironmentMode/HeuristicLut/AlgoCharacteristic/ConfigGetAttributeRange = 内部调试/配置旋钮；HeuristicsCache 4 = 内部对象管理（跨版本改名 = 内部 API 特征）；ClearNvjetCache = nvjet 缓存管理（≥12.6 新符号）。
3. **名称级转发是有开源先例的合法终态**：TF XLA 的 `xla/tsl/cuda/*.symbols` 白名单按名称覆盖 128/135（Apache-2.0），其 `stub.bzl` 生成汇编蹦床 + dlsym 按名转发 —— 「无签名也能做名称级转发桩」已是调用方开源的既成实践。我们的 W 桩与之同构。
4. **无观测计算价值**：SA-0089 实测 ResNet-50/ViT-B/16 全量推理命中 0；其唯一「观测」是加载期按名解析（符号存在即可）。
5. **B 类 9 个的特别注记**（EnvironmentMode×4 / HeuristicsCache×4 / ClearNvjetCache）：无外部名称证据、无已知调用方；但 `cublas{Get,Set}EnvironmentMode` 有 **cusolver/cuOpt 跨库引用实锤**（公开报错 `undefined symbol: cublasSetEnvironmentMode, version libcublas.so.12`，SA-0080 §3.5）→ 符号必须存在，**维持 W 正是保护**（dlsym 可解析）；cu13 导入表核验列为 SA-0080 §6 遗留项。

### 6.2 cublas 名称级桩（9 个）

- **bdmm×4**（`cublas{S,D,C,Z}bdmm`）：无公开声明（同上四路阴性）；性质无法证实（与 MAGMA bdmm 仅学术论文弱关联线索，SA-0080 §3.6）；TF 名称证据 ✓ → 维持 W。
- **Backdoor×3**（`cublas{Get,Set}Backdoor` + `SetBackdoorEx`）：无公开声明；性质证实为内部调试/配置机制（非安全后门语义，SA-0080 §3.4）；TF ✓ → 维持 W。
- **EnvironmentMode×2**：B 类，cusolver 跨库引用实锤 → 维持 W（同 §6.1 第 5 条）。

### 6.3 cudnn 名称级桩（4 个）

- **Backdoor×3**（`cudnn{Get,Set}Backdoor` + `SetBackdoorEx`）：与 cublas Backdoor 同构（SA-0080 §3.4）；TF ✓ → 维持 W。
- **GetRNNDropoutLocationsInternal**：`Internal` 后缀自述，性质无法证实（SA-0080 §3.9）；TF ✓ → 维持 W。

### 6.4 libcudart EGL/GL/Graphics 互操作（29 个）

**有公开声明**（cuda_gl_interop.h / cuda_egl_interop.h / cuda.h），但**语义依赖宿主图形栈**：`cudaGLSetGLDevice` 需要当前 OpenGL 上下文；EGL stream 生产者/消费者要与宿主 EGL 同步；Graphics 资源注册映射的是宿主 GL/EGL 对象。OpenCuda 不替换驱动、不拥有宿主图形栈（AGENTS.md §3.3 非目标）→ **无从复现其语义**，转发官方是唯一正确行为。（stage2-batches §5 已档；本报告维持并汇总。）

### 6.5 libcudart `__cuda*` 内部接口（10 个）

**无公开声明**（CUDA 13.0 公开头文件中不存在；头文件取证在案）。性质 = runtime **内部**注册/记账接口（fat binary 注册、模块初始化、调用配置栈）。复刻它 = 复刻 runtime 的内部状态表 → **静默改变行为（比转发更糟）**；只能按 ABI 规则原样转发。（stage2-batches §5 + full_surface notes 已档；本报告维持。）

### 6.6（待议）cublasXt（51 个）

若范围决策为「不纳入终局」，理由草稿：「多 GPU 编排超出当前单卡目标平台（BASELINE：Ampere RTX 30 系及后续，单卡）；三框架推理路径无观测调用方（六模型 trace + LLM trace 命中 0）；cublasXt.h 无 deprecation 标记，**不能以废弃为由** —— 属范围决策而非能力结论。」→ 需人类确认后方可作为长期 W 的成文理由（§8-a）。

---

## 7. 数据质量观察（供 PM，非本批改动范围）

1. **coverage.csv 的 cublasLt 行库归属错记**：7 个有稳态 calls 的 cublasLt 符号（MatmulPreferenceSetAttribute 250 / MatmulDescSetAttribute 200 / MatrixLayoutDestroy 150 / Matmul 50 / AlgoGetHeuristic 50 / MatmulDescDestroy 50 / MatmulPreferenceDestroy 50）+ 13 个加载期符号在 coverage.csv 里 `library=cublas`，而 SSOT-2 里是 `library=cublasLt` → 按 (library, symbol) join 全部失配。建议 PM 统一归属（影响「按库观测面」统计）。
2. **coverage.csv status 滞后于 binding**：如 cublasLtMatmulPreferenceSetAttribute 等 status=forwarded 但 SSOT-2 binding=T（SA-0058 已报 62 行脱节，此为其余波）。判定一律以 SSOT-2 为准（SA-0058 §5 口径）。
3. **Create 族在 coverage.csv 缺席是口径假象**：cublasLtMatmulDescCreate / MatmulPreferenceCreate / MatrixLayoutCreate 无任何 coverage 行，而对应的 Destroy/SetAttribute 被观测 150~250 次 —— torch 每次 linear 必然 Create（SA-0014 注释亦载）。**不得把「观测缺席」读作「框架不调用」**；这正是 P2 给描述符族 O=2（而非 0）的依据之一。建议 PM 决定是否补 interposer 口径。
4. **SA-0080 的 dtype 码「VCVM」与导出表实名有出入**：导出为 `cublasLtVCVMatmul*`（= 码 VCV + Matmul），SA-0080 §0 表记作「VCVM」。族计数（17 族 × 6 = 102）不受影响；建议回填时以导出表为准。
5. **observed=1 的语义**：full_surface 里 16 个 observed=1 且 calls=0 的符号是「加载期触碰」标记 —— 价值分层必须区分稳态/加载期（本报告 §2.7/§4.1 已区分）。

---

## 8. 待 PM 决策（选项 + 推荐）

**(a) cublasXt 51 个的终局归属** —— 选项 A（(iii) 长尾批，终局自研）/ B（范围外尾部 + 成文理由）。**推荐**：短期按 B 落理由（§6.6 草稿），终局归属待范围决策；若纳入多 GPU → 转 A 排末批。理由：无观测价值 + 多卡超出 M0–M6 范围 + 「已废弃」理由不成立（头文件无标记）。

**(b) TF/JAX 加载期观测 16 个是否作为爬坡依据** —— 选项 A（纳入：P2/P4 已覆盖其中 13+3，维持现计划即可）/ B（不纳入：P2/P4 降级，先把 PyTorch 热面爬完）。**推荐**：A —— P2/P4 的价值主张本就同时包含「PyTorch 热面补齐」与「TF/JAX 启动面」，即使 TF/JAX 永不纳入，P2/P4 对 PyTorch 仍成立（§7.3 的 Create 族论据）；TF 被 cu12 soname 阻断（SA-0058）不改变这一点。

**(c) P3/P6 之前的 retrace 是否排期** —— 选项 A（排：P3 前置轻量 retrace 确认 torch 实调 GEMM Ex 变体；P6 整批即 retrace）/ B（不排：直接按 SA-0097 点名清单实现）。**推荐**：A —— retrace 成本 S 级，能避免「为爬而爬」（AGENTS.md §4.2），且 P6 的结论直接决定 cudnn 小算子族 19 个是升是降。

---

## 9. 证据与可复现性

| 证据 | 位置 |
| --- | --- |
| binding SSOT / 观测 SSOT | `docs/callgraph/full_surface.csv` · `docs/callgraph/coverage.csv` |
| 承载清单 / 头文件扫描范围 | `docs/versions/carriers.toml`（cublas: cublas_api.h+cublas.h+cublasXt.h；cublasLt: cublasLt.h；cudnn: 7 头） |
| 头文件取证脚本与结果 | `~/sa0103/header_forensics.py`（WSL 侧 `~/sa0103/`）→ `headers.json`（1155 W 逐符号 declared_in/macro_in/is_stub） |
| 家族聚类脚本与结果 | `~/sa0103/cluster2.py` → `families.json`（1155/1155 落族，0 未解析）；`name_stubs.json`（148 桩清单） |
| 逐符号类别核算 | `~/sa0103/classify.py` → `classes.json`（类 i=154 / ii=28 / iii=734 / iv=187 / 待议=52，sum=1155 ✓） |
| 桩的 notes 原文 | 「名称级转发桩（无公开声明；只用名称，不猜测签名）」（full_surface notes 列） |
| 148 桩性质调研 | `docs/reports/surface/SA-0080.md`（A0/B9/C139；TF 名称证据 139/148；四路阴性） |
| 句柄/描述符不透明事实 | `docs/reports/surface/SA-0076.md`（cublas 状态族）· `SA-0090.md`（cudnn 纯转发强壳 + 崩溃红线）· 代码注释 `src/libcudart/cublas/cublas_handle_state.cc` / `src/libcudart/cublaslt/cublaslt_matmul_desc.cc` |
| 观测面记录 | SA-0089（ResNet/ViT，148 桩命中 0）· SA-0093/0095/0097（LLM：LtMatmul 20496 / GemmEx 27572 准入本地；Ex 变体缺口点名） |
| 永久尾已档记录 | `docs/reports/stage2-batches.md` §5（45 个永久转发 + 坑台账） |
| 官方头文件 | `/usr/local/cuda-13.0/include`（WSL）· `~/opencuda-venv-diff/.../nvidia/cudnn/include`（cuDNN 9.24，WSL）—— 只读声明 |

**红线自查**：本批零仓库改动（除本报告）；未碰 GPU / 未构建 / 未替换库；未做任何 git 操作；`~/sa00xx/**` 仅只读（SA-0093 shape table 一瞥）；无声明符号一律归 (iv)，未猜任何签名。

**交付物**：本报告（`docs/reports/w-to-triage.md`）+ 数据附录（`~/sa0103/`：脚本 ×8 + families.json / headers.json / name_stubs.json / observed_w.json 等中间数据）。无需 commit / push（任务书 §七）。