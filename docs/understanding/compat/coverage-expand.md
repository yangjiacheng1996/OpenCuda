# 理解文档 · compat/coverage-expand（SA-0174 · 覆盖扩展 · 夯实方向 D）

> **族级累积知识本体**（AGENTS.md §5 六段式）。SA-0174 = 独立基座第二十一单
> （覆盖扩展）。主靶 = cusolver chunked prefill 解锁（OQ-51）；次靶 = cudnn stub
> 层（OQ-44，本单**未做**——见 §4 收束建议）。
> **净室声明**：符号名 = 公开 cublas 头（cublas_api.h）+ nm/readelf 只读结构观测；
> 实现 = 我方净室设计（文本替换法 trsm kernel + 配置 setter no-op-record + 存在性
> stub）。❌ 未反编译 / 未提取官方二进制 / 未读官方实现 / 未触转发层。差分测试 =
> 观察公开行为（合法）。

---

## 1. 目标边界

**输入**：SA-0166 §2.2 grounding——官方 `libcusolver.so.12` 引用 cublas 符号，
SA-0163/0166 记录「132 引用 / 28 满足 / 104 缺」，首缺 `cublasSgemv_v2_64`，
RTLD_NOW dlopen 失败 → `torch.linalg.solve_triangular` raise → Qwen3.5 chunked
prefill 阻（`CHUNKED-BLOCKED`）。recurrent 绕行已通（五路一致 = SA-0166）。

**本单边界**（任务书 SA-0174）：
- ✅ 枚举缺失符号（nm 只读）+ 分类 + 策略性提供（核心真实 / 配置简单 / 其余谨慎
  stub，带 version node `libcublas.so.13`）。
- ✅ 验证解锁：算子级 `solve_triangular` diff + 模型级 Qwen3.5 chunked 五路一致。
- ✅ 回归全绿（扩展 = 追加符号，不改既有符号行为；默认路径逐字不变）。
- ❌ 不实现 cudnn（红线——次靶只建 stub 层符号存在性；本单未做，见 §4）。
- ❌ 不追 CUDA graphs / NCCL / 图形互操作（AGENTS.md §8 后置）。
- ⚠ 改 compat libcublas / stub 晋升 = 红线灰区 → 全链验证 + 如实上报请 PM 决策。

**关键 scope 修正（本单核心发现，grounding 未覆盖）**：SA-0166 把缺口归到
cusolver（104）。本单实证 **torch 的 solve_triangular 实际 dlopen 的是
`libtorch_cuda_linalg.so`**（torch 的 linalg 扩展，DT_NEEDED libcusolver +
libcublas + libcusparse），它有自己的 cublas 引用族。真实栈深度 = cusolver 引用
∪ libtorch_cuda_linalg 引用（cusparse 0 cublas 引用）。详见 §2。

---

## 2. 黑盒模型（观察行为，净室——非复制实现）

### 2.1 缺口枚举的修正（nm 只读结构观测）

**cusolver 引用真实数 = 130，非 132**：SA-0166 的「132」token 清单含 **2 个 nm
提取伪影**——裸 `cublas` 与 `cublasLt`，它们是 version 字符串
`@libcublas.so.13` / `@libcublasLt.so.13` 里的子串（`grep -oE
'cublas[A-Za-z0-9_]*'` 从 version tag 里抓出），**非真实符号引用**。
`readelf --dyn-syms` 确认无此二裸名符号。原始 nm：130 个 undefined cublas* 引用
带 version tag（128 `@libcublas.so.13` + 2 `@libcublasLt.so.13`）。

- **cusolver 真实 gap = 130 − 28（我方已满足）= 102**（非 104）。
- 我方 compat 面（SA-0163/0167/0170/0172 后）= 58 导出（classic）+ 21（Lt）。

**libtorch_cuda_linalg.so 引用族**（本单新发现，nm + readelf 只读）：
- 156 个 undefined 符号含 "cublas"，分两类：
  - **135 真 C cublas API**（`cublas<Name>@libcublas*.so.*`）——48 被我方 160 面
    （58+102）满足，**87 缺**。
  - **21 Itanium-mangled C++**（`_ZN2at4cuda4blas...` = torch 自有包装
    trsm/trsmBatched/gelsBatched/geqrfBatched/getrsBatched/_cublasGetErrorEnum）
    ——**无 libcublas version tag → 从 libtorch_cuda.so 解析（DT_NEEDED），非我方
    职责**（正确排除）。
- **libcusparse.so.12：0 个 cublas 引用**（DT_NEEDED 结构驻留，官方 wheel 提供）。

**真实总 gap（solve_triangular 解锁所需）= cusolver 102 + libtorch_cuda_linalg
87 = 189 符号**（均 @libcublas.so.13 version node）。

### 2.2 缺失符号分类（189 = 102 cusolver + 87 linalg）

**cusolver 102**（type letter × 操作族 × `_64` × 配置）：
- **配置族（4）**：`SetAtomicsMode` / `SetEmulationStrategy`（公开签名 → Tier A
  真实：validate + record + SUCCESS）；`SetMatrixAsync`（数据搬运 utility，非
  no-op 可——静默 no-op 会跳过拷贝 = 错数据 → Tier B stub）/ `SetEnvironmentMode`
  （**公开头无声明**，CUDA 13.0.88 headers 仅 nm 可见 → 无签名可转写 → Tier B
  stub，诚实边界）。
- **I 族 amax（4）**：`Icamax/Idamax/Isamax/Izamax_v2`。
- **S/D/C/Z 操作（94）**：S27（含 4 配置）/D25/C23/Z23，操作族 = gemm /
  gemmStridedBatched / gemv / gemvStridedBatched（`_64` 64 位接口）/ scal / swap /
  copy / axpy / trsm / trsv / trmm / trmv / symm / symv / syr / syr2k / syrk /
  syrkx / her / her2k / hemv / hemm / herk / rot / nrm2 / dgmm / geam / ger /
  geru / gerc 等。

**libtorch_cuda_linalg 87**：C23 / D16 / S19 / Z23 + I 族 amin（4）+ async
utility（GetMatrixAsync / GetVectorAsync / SetVectorAsync，3）+ 操作族（trmm /
trmv / syr / syr2 / syr2k / symm / symv / rot / rotg / rotm / rotmg / gemmBatched
/ copy / swap / scal / her / her2 / her2k / hemm / hemv / ger / gerc / geru /
asum / ...）。

**TIER 分配**（策略性提供，任务书 §一.2）：
- **Tier A（真实，2）**：`cublasSetAtomicsMode` / `cublasSetEmulationStrategy`
  ——公开签名（cublas_api.h:268/281），validate handle + record 标志 + SUCCESS。
  诚实注：我方 kernel 无 atomics/emulation 依赖路径（确定性 true-fp32 / WMMA），
  记录的 mode **行为上无意义**（同 `cublasSetSmCountTarget` 先例，stored+ignored）。
- **Tier B（存在性 stub，187）**：其余 100 cusolver-gap + 87 linalg-gap——返回
  `CUBLAS_STATUS_NOT_SUPPORTED`（15），响亮诚实（SA-0159/0163 tier 模型）。
  `(void)` stub = x86-64 SysV ABI 安全（读 NOTHING，返回 15 in eax）。
  **env-gated 发现 trace**：`OCRT_C163_STUB_TRACE=1` → 每 stub 首调用打一行 stderr
  点名（Edison 发现工具：stub → 暴露 cusolver/torch 实际调谁 → 晋升真实）。

### 2.3 solve 执行层：trsm 才是真正阻断（本单第二发现）

填 189 符号后，cusolver + libtorch_cuda_linalg **dlopen 全解析**（算子级 DLOPEN
OK）。但 solve **执行**时撞到 **`cublasStrsmBatched`**（SA-0163 既有 stub →
NOT_SUPPORTED）：
```
CUDA error: CUBLAS_STATUS_NOT_SUPPORTED when calling
  cublasStrsmBatched(handle, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb, batchCount)
```
调用链（黑盒观测）：`torch.linalg.solve_triangular` → `at::cuda::blas::trsmBatched`
（C++ 包装，libtorch_cuda.so）→ `cublasStrsmBatched`（C API）。torch 的
solve_triangular **直接用 cublas trsm**（非 cusolver getrs）做三角求解。

**trsm 参数（OCRT_C163_DEBUG 观测，模型同形 8×8 + 64×64×256batch 一致）**：
`side=LEFT(0) uplo=UPPER(1) trans=T(1) diag=UNIT(1) alpha=1(host) lda=ldb=m`
→ effUplo=LOWER（trans 翻转）、transA=1、unit=1。即：存储 A 上三角，op(A)=Aᵀ
下三角，unitriangular forward substitution。

### 2.4 torch 的 batched 指针数组约定 = DEVICE 数组（本单最贵坑）

**朴素 host 读 segfault**。cuPointerGetAttribute（MEMORY_TYPE）实测：torch 传给
`cublasStrsmBatched` 的 `A[]`/`B[]` 指针数组本身在 **DEVICE 内存**（type=2），
**非**经典 cublas 文档所述「host 数组 of device pointers」。host 解引用
`Aarr[0]` → segfault（rc=139）。官方 cublas（GPU 库）可读 device 数组；host 实现
必须先把数组搬回 host。

**修复（我方净室）**：`c163_mat_ptr_array()`——cuPointerGetAttribute 判定数组
memory type：DEVICE → `ocrtMemcpy` DtoH 拷到 host buffer（读完 free）；HOST →
直用（robust 双契约）。**stream 序注记**：DtoH 走 NULL stream（同步），指针值
（device 地址）在 torch 调 trsm 前已稳定（官方 cublas 同样需读它），实测正确
（rel 5.7e-07）。device-side kernel 直读数组（免 host 往返）= 后续候选（§4）。

### 2.5 trsm 真实实现（OWN 净室 kernel）

`cublas174_trsm_kernel.cu`（fp32， OWN——文本替换法，公开 BLAS/LAPACK trsm 规范，
非任何 NVIDIA 实现）：
- **side=LEFT**：op(A)·X = alpha·B（op(A) m×m，X/B m×n）——一线程一**列**，
  column-major 列连续（Bcol[i]=B[j*ldb+i]），right-looking in-place 替换。
- **side=RIGHT**：X·op(A) = alpha·B（op(A) n×n）——一线程一**行**，行内替换。
- **effUplo**（op(A) 三角方向 = trans 翻转 uplo）× **transA**（opA(R,C)=
  transA?A[R*lda+C]:A[C*lda+R]）× **unit**（unit 则跳除法、**不读存储对角**）
  ——全 2×2×2×... 组合由参数化索引覆盖（四情形 side×effUplo 逐一推导验证）。
- **in-place**：解覆盖 B（cublasStrsmBatched/v2 契约，B[] 是 float*）。
- host（`cublas174_trsm.c`）：validate（公开 BLAS 契约）+ host alpha（pointer
  mode HOST；DEVICE = NOT_SUPPORTED 边界，torch 用 host）+ 逐 batch loop launch
  （batchCount 次 launch——单次 strided-batched launch = 性能边界，指针数组无
  stride；correctness first）。kernel 经 ocrt 加载（自管 pthread_once cache，
  trsm cubin 只链 libcublas——libcublasLt 字节不变）。

---

## 3. 差分验证记录

### 3.1 算子级 solve_triangular（sa0174_probe_solve_gap.py，模型同形）

shape (2,8,16,64,64) unitriangular-lower fp32 × (2,8,16,64,256) RHS，batch=256：

| 配置 | DLOPEN | SOLVE | cuda-vs-cpu rel | 判定 |
|------|--------|-------|-----------------|------|
| g1 官方（无 preload） | OK | OK | 2.838e-07 | PASS |
| g2 FULL compat + trsm | OK | OK | **5.676e-07** | **PASS** |
| g3 FULL dlopen-only | OK | — | — | OK |

- g2 rel（5.7e-07）与官方（2.8e-07）同量级，均 ≪ 1e-3 容差；微差 = 我方 trsm
  累加次序 vs 官方（fp32 正常，非 bitwise 目标，AGENTS §7.3）。
- 小 case（8×8 batch=1）：rel=9.276e-08 PASS（kernel 正确性独立确认）。
- MAPS（g2）：official-cublas=**False** / own-cublas=True / cusolver=True /
  driver=True——我方栈全接管，官方 cublas 零加载。

### 3.2 SA-0163 回归（build_compat163_cublas.sh --run，GEMM 路径未损）

| 检查 | 结果 |
|------|------|
| tolerance layer（A 官方/B cublas-only/C FULL） | **33/33 OK，0 FAIL/CHECK（三配置全绿）** |
| digest byte-identical 子集（bonus） | 15/33（余 = 累加次序差，容差层判定） |
| A1 maps（FULL compat） | official-cublas **False**（soname 去重生效） |
| A1 LD_DEBUG | 无官方 cublas 路径（我方 pair 满足双 NEEDED） |
| SA-0161 stage1 / stage1b 复跑 | **IDENTICAL**（rc_official=rc_compat=0） |

**md5（确定性重建 + 最小偏离足迹；最终产物 = 清理 gated init 日志后重验证）**：
- `libcublas.so.13` = `dd39082f...`（**变**——189 追加 + trsm 晋升，预期；
  清理前 `bef5899f`，清理 = 纯移除 gated `OCRT_C163_DEBUG` fprintf 行，行为可证
  恒等，重建后全链复跑绿 §3.1/3.2/3.3——算子级 rel 5.676e-07 + 回归 33/33×3 +
  模型五路一致，**交付产物 = 已验证产物**）。
- `libcublasLt.so.13` = `37967259...`（**字节一致** SA-0173 记录——trsm cubin 只
  链 libcublas，Lt 零污染）。
- 继承 cubin（fp32/half/bias/batched/pipe）= f358731/0602f47/5585cb2/31b4f81/
  df4ba57（**全同**——src/kernels/ 未触）。
- 新 `gemm174_trsm.cubin` = 3c22b3ab。
- `libocrt_compat.so`（cudart）= 01d2ccba（**同** SA-0173 记录——未触）。

### 3.3 模型级 Qwen3.5 chunked 五路一致（SA-0166 电池，主靶达成）

Qwen3.5-2B（FULL 模型 4.2GB / text 1.882B），PROMPTS = "The capital of France
is" / "1 + 1 ="，GEN_N=8。**r6b = FULL compat + FULL 模型 + CHUNKED prefill**
（SA-0166 时 `CHUNKED-BLOCKED`，本单解锁）：

| run | 配置 | REAL-TOKENS | cusolver mapped |
|-----|------|-------------|-----------------|
| **r6b** | **FULL compat + chunked（解锁）** | **[[11751,13,198,32,13,2912,198,33],[220,17,198,17,478,220,17,283]]** | **True** |
| r8 | FULL compat + recurrent（回归） | 同上 | False（recurrent 绕开 solve） |
| r6 | 官方 + full chunked（参照） | 同上 | —（官方栈） |
| r7 / r7b | 官方 + text chunked / recurrent | 同上 | —（官方栈） |
| r11 | CPU fp32 oracle | 同上 | —（LAPACK） |

- **五路逐 token 一致**（r6b == r8 == r6 == r7 == r7b == r11）——SA-0166 等价性
  论证（chunked UT-transform == recurrent 逐 token，fp32 运算次序差）的**经验证实**，
  且 chunked 标准路径在 FULL compat 下打通（去 recurrent 绕行）。
- r6b 解码文本：`' Paris.\nA. True\nB'` / `' 2\n2 + 2 ='`（真实文本 + 正确答案，
  沿 SA-0166 r6 规范基线）。
- r6b MAPS：**R4-CUSOLVER-MAPPED: True**（chunked 路径确走 solve_triangular →
  cusolver → 我方 trsm）+ R4-OFFICIAL-CUBLAS-LOADED: **False** / R4-OWN-CUBLAS-
  LOADED: **True**（我方栈全接管）+ R4-DRIVER-LOADED: True。
- r6b kernel 审计（电池 r10 同栈）：我方 GEMM kernel + aten conv_depthwise +
  pytorch_flash::flash_fwd（14+14）——零 cudnn kernel（「mapped but never
  executor」判据不破坏）。
- 电池总判：**VERDICT: SA0166-SCALEUP BATTERY PASS**（tokens agree across runs）。

### 3.4 回归全绿汇总

| 套件 | 结果 |
|------|------|
| SA-0163 GEMM diff（A 官方/B cublas/C FULL） | **33/33 OK ×3 配置，0 FAIL/CHECK**（§3.2） |
| SA-0166 五路（chunked 解锁 + recurrent + CPU + 官方） | **一致**（§3.3，电池 PASS） |
| SA-0165 三方（Qwen2.5-1.5B real：official/compat/CPU） | **BATTERY PASS**——REAL tokens **IDENTICAL** `[[12095,13,576,6722,315,15344],[220,17,198,59,2533,4416]]` |
| SA-0169 vision（MinerU qwen2_vl + Qwen3.5 vision tower） | **COMPLETE**——token gates **AGREE**（OCR HELLO `[50712,1593,151645]` + S6a 4-image + S5-CONSISTENT True）；decode FULL 49.5 vs official 40.9 tok/s（我方快） |
| SA-0161 stage1 / stage1b 复跑 | **IDENTICAL**（rc 0/0） |
| SA-0171 capstone（综合验收 SA-0154~0170） | p03（=SA-0163 ✓）+ p04（=SA-0165 ✓）单跑覆盖；runtime/compat162 相未触（cudart 字节恒）；全跑 = 重（改动追加 + trsm-only，默认路径证未触） |
| A1 maps / LD_DEBUG（FULL compat） | official-cublas **False**（soname 去重） |
| 字节同一性 | libcublasLt + 继承 cubin ×5 + libocrt_compat **全同 SA-0173 记录**（§3.2 md5） |

**默认路径逐字不变**（扩展 = 追加 189 符号 + trsm 晋升；GEMM/Lt/cudart/vision/
attention/Qwen2.5 路径未触 → 回归数字恒，上表全套件绿实证）。trsm 晋升仅影响
cublasStrsmBatched/v2（原 NOT_SUPPORTED stub → 真实 fp32 三角求解，cusolver 路径），
GEMM/vision/Qwen2.5 电池不触 trsm → 回归绿。**全部针对最终产物 `dd39082f` 重验证**
（清理 gated init 日志后全链复跑，§3.2）。

---

## 4. 开放问题（交 PM 策展）

- **OQ-51（本单主靶，状态更新）**：cusolver chunked prefill 解锁——**算子级已通**
  （solve_triangular rel 5.7e-07 PASS）+ **dlopen 全解析**（189 符号）。模型级五路
  一致见 §3.3。**trsm 晋升（cublasStrsmBatched/v2 stub→real）= 红线灰区**（改既有
  stub 符号行为 + 触 cublas163_stubs.c），沿 SA-0165/0167/0170 先例全链验证 +
  上报请 PM 决策（落盘权在 PM）。
- **OQ-69（新）**：trsm **性能**——逐 batch loop（batchCount 次 launch）+ 每调用
  DtoH 指针数组拷贝。correctness-first；单次 strided-batched launch（device-side
  读指针数组，grid.z=batchCount，免 host 往返 + 免 DtoH）= 后续优化候选。模型级
  chunked 若可接受则不追（chunked = 性能优化，recurrent 已通）。
- **OQ-70（新）**：trsm **dtype 覆盖**——本单 fp32（模型 UT-transform dtype）。
  fp64/complex（cublasDtrsmBatched/Ctrsm/Ztrsm/*trsm_v2）仍 stub（NOT_SUPPORTED，
  诚实边界）；torch fp32 solve_triangular 不触。真实负载若触按族晋升（kernel 资产
  gemm_dgemm_fp64 / gemm_complex 继承在库，OQ-42 模型）。
- **OQ-44（次靶，本单未做）**：cudnn stub 层（83 符号存在性 + 响亮 NOT_SUPPORTED →
  字面零映射选项）。**边际价值**（conv 已通 via aten vol2col + own gemv_col，cudnn
  从来非 executor；「mapped but never executor」判据已立）。本单余量优先主靶 +
  回归 + 文档，未做——**收束建议见 §5**。
- **OQ-71（新，灰区决策包）**：189 符号 Tier B 中，`SetMatrixAsync`（数据搬运，
  真实实现需 strided device copy）/ `SetEnvironmentMode`（公开头无声明，无签名可
  转写）= 诚实边界（stub，非「关不尽」——是「不该静默 no-op」/「无公开契约可实
  现」）。若真实负载触达再晋升。
- **沿前单不变**：OQ-39（batched 单 launch——trsm 版见 OQ-69）/ OQ-41（TF32）/
  OQ-42（stub 按需晋升——trsm 即一例）/ OQ-43（epilogue 族）/ OQ-45/46 / OQ-67/68
  （单 GEMM 壁垒，SA-0173 收束）。

---

## 5. 坑（最贵的知识）

1. **nm version-tag 提取伪影**：`nm -D | grep ' U ' | grep -oE
   'cublas[A-Za-z0-9_]*'` 从 undefined 符号的 version tag（`@libcublas.so.13`）
   里抓出裸 `cublas` / `cublasLt` 子串 → SA-0166「132」含 2 伪影，真实 130。
   修法：readelf --dyn-syms 确认裸名非真实符号 + 按 version tag 分列。教训：**符号
   枚举要区分「符号名」与「version tag 子串」**；计数先去伪影。
2. **SA-0166 探针的导出提取 bug**：`nm -D --defined-only | awk '{print $3}'` 保留
   `@@libcublas.so.13` 后缀 → comm 匹配 0（假「132 全缺」）。修法：`sed 's/@.*//'`
   去后缀。教训：**判绿/判缺逻辑本身是被测物**（沿 SA-0162 坑 8 家族）——先用已知
   阳性样本校准。
3. **map 注释续行含 `;` 破坏 check_surface awk**：build 脚本的 map 解析 awk 跳过
   含 `/*`/`*/` 的行，但多行注释的**续行**（`* ...`）若含 `;` 被误读为符号 →
   RED-LINE VIOLATION（export surface != map）。修法：注释续行避免 `;`（改逗号）。
   教训：**版本脚本注释要适配解析器**（单行注释安全，多行续行勿含分隔符）。
4. **torch batched 指针数组 = DEVICE 数组**（§2.4，最贵）：朴素 host 读
   `Aarr[0]` segfault（rc=139）。cuPointerGetAttribute MEMORY_TYPE=2 实锤。修法：
   DtoH materialize（robust 双契约）。教训：**「文档契约」≠「框架实际行为」**——
   差分观测（cuPointerGetAttribute + 逐读日志 + NOOP 隔离）定位到根，不猜。
5. **定位法：NOOP 开关 + 逐读日志 + cuPointerGetAttribute**：rc=139 无 CUDA 错误
   信息 → NOOP（跳 launch）隔离出「host 路径崩溃」→ 逐读日志（fflush）锁定
   `Aarr[0]` → cuPointerGetAttribute 判定 device。教训：**崩溃定位用隔离开关二分**
   （NOOP / 逐段日志 / 属性查询），不盲改。
6. **cublasOperation_t C vs CONJG**：公开 CUBLAS_OP_C=2（conj-transpose），
   cublas163_types.h 另有 C163_OP_CONJG=3（内部额外，非公开）。trsm trans 校验
   须验 N/T/**C(2)**，误用 CONJG(3) 会拒 torch 的合法 trans=2。教训：**转写公开
   枚举要核对公开头值**，内部扩展值勿混入公开契约校验。
7. **trsm cubin 只链 libcublas**：共享 $OBJ 会把 trsm cubin 塞进 libcublasLt（死
   数据）→ Lt md5 变（37967259→974b4aae），偏离「不改既有」。修法：TRSM_OBJ 单独
   只链 libcublas → Lt 字节一致。教训：**新资产链接范围最小化**，保护未触产物的
   字节同一性（SA-0173 md5 四元组纪律）。
8. **PowerShell 吃 `$`/`<()`/`:`（坑④家族 ×N 复发）**：含 `$HOME`/进程替换
   `<()`/`$f:` 的命令一律脚本文件化（WSL 内 `$HOME` 正常）。本单多次复发（nm 变量、
   回归日志查询）。教训：**含 shell 元字符的命令零例外走脚本文件**。
9. **运行中脚本不可编辑 + 构建/枚举竞争**：compat163 重建期间跑 cusolver 枚举 →
   nm 读到正在重写的 .so（假「132 全缺」）。修法：重建完成后再枚举。教训：**读
   产物与写产物不可并发**。

---

## 6. 来源

| 结论 | 来源（可复跑） |
|------|----------------|
| cusolver 真实 130 引用 / 102 gap（2 伪影修正） | `sa0174_probe_cusolver_gap.sh`（nm/readelf 只读）→ `$HOME/sa0174-work/{refs_names,miss,have}.txt` |
| libtorch_cuda_linalg 135 catA / 87 gap + 21 mangled 排除 | `sa0174_linalg_stack_refs.sh` + `sa0174_linalg_raw.sh` → `$WORK/linalg_catA_gap.txt` |
| 符号分类（type × 操作族 × tier） | `sa0174_classify.sh`（本文 §2.2） |
| 算子级 solve diff（官方 2.8e-07 / FULL 5.7e-07 PASS） | `sa0174_probe_solve_gap.py` + `sa0174_run_solve_gap.sh` → `$HOME/sa0174-work/solvegap/<ts>/g{1,2,3}*.log` |
| trsm 参数（side/uplo/trans/diag）+ device 数组实锤 | OCRT_C163_DEBUG 日志（`$WORK/{trsm_diag,small_solve,instr_dbg}.log`）+ cuPointerGetAttribute memType=2 |
| trsm 正确性（8×8 rel 9.3e-08 / 64×64×256 rel 5.7e-07） | `sa0174_trsm_iso.sh` + solvegap g2 |
| SA-0163 回归 33/33×3 + A1 + stage1/1b IDENTICAL | `build_compat163_cublas.sh --run` → `$HOME/ocrt-cublas163-build/logs/<ts>/` + `sa0174_check_reg.sh` |
| md5（Lt 字节一致 / 继承 cubin 全同 / libcublas 变） | `artifacts163.md5`（build 输出） |
| 模型级五路一致 | SA-0166 电池 `sa0166_run_scaleup.sh` → `$HOME/sa0166-work/scaleup/<ts>/`（§3.3 待填） |

> 净室声明（续）：全部结论来自**黑盒实测**（跑 torch 看报错/数据 + cuPointerGetAttribute
> + 逐读日志 + NOOP 隔离 + maps/LD_DEBUG 溯源）、**公开结构观测**（nm/readelf 只读
> 符号名 + 公开 cublas_api.h 签名/枚举转写）、**继承自研净室资产**（src/kernels/
> 只读重编）。trsm kernel = 我方净室设计（文本替换法，公开 BLAS/LAPACK 规范）。
> 未反编译、未提取官方二进制、未读官方实现、未触转发层（src/forward/ 零触达）。
> compat 构建不给 CUDA include 路径；venv + 模型只读；系统官方库目录未触；
> LD_PRELOAD 零 venv 替换；src/kernels/ 未触。

---

## 收束建议 / 后续候选（交 PM）

**本单已闭合（算子级 + 模型级 + 五路一致——主靶 OQ-51 达成）**：
- cusolver + libtorch_cuda_linalg cublas 共存缺口 = 189 符号（102 + 87），全填
  （Tier A 2 真实配置 setter + Tier B 187 存在性 stub）+ trsm 晋升真实（fp32）。
- **solve_triangular 算子级解锁**（rel 5.7e-07 PASS，§3.1）+ SA-0163 回归全绿
  （33/33×3，§3.2）+ Lt/继承 cubin/cudart 字节一致。
- **Qwen3.5 chunked prefill 标准路径打通**（去 recurrent 绕行）——**模型级五路
  逐 token 一致**（r6b FULL chunked == r8 FULL recurrent == r6/r7/r7b 官方 ==
  r11 CPU，§3.3；电池 PASS）。

**PM 决策项**：
1. **trsm 晋升灰区**（cublasStrsmBatched/v2 stub→real + 触 cublas163_stubs.c）：
   沿 SA-0165/0167/0170 先例，全链验证齐（算子级 + 回归 + 字节同一性），请 PM
   决策落盘。
2. **次靶 cudnn stub（OQ-44）是否立项**：边际价值（conv 已通，cudnn 非 executor）；
   本单未做。若 PM/用户要「字面零映射」干净主张 → 独立小单（83 符号 stub，红线
   「不实现 cudnn」内）；否则建议**收束**（覆盖轴主靶已闭合）。
3. **trsm 性能（OQ-69）/ dtype（OQ-70）**：模型级若可接受则不追（correctness
   first 已达成）；真实大负载需求时再立项。

**B/C/D 三方向收束**（任务书 §七）：C（单 GEMM 壁垒）SA-0173 已收束（约束类外
工作点，OQ-67/68）；D（覆盖扩展）本单主靶算子级闭合 + 真实栈深度发现（189 非
104）+ trsm 解锁。**建议**：覆盖轴至此可收束（cusolver/linalg 共存面打通，stub
族按需晋升模型验证）；后续候选 = 实际使用轴（更大模型 / 长上下文 / cudnn 生产
平价若需）或 trsm 性能轴（若模型级 chunked 慢于预期）。
