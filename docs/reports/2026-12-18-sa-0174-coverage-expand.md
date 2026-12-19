# SA-0174 报告 · T-foundation-coverage-expand · 覆盖扩展（夯实方向 D）

> **日期**：2026-12-19 · **分支**：`13_0`（开工 `git branch --show-current` 实证）· **SA**：SA-0174
> **任务书**：`docs/agents/taskbooks/SA-0174.md` · **理解文档**：`docs/understanding/compat/coverage-expand.md`
> **治理**：不自行 commit/push；PM 独立复跑核验后落盘。本报告 = 交付说明主体（全文发回会话）。
> **性质**：覆盖扩展（compat cublas 符号面扩展 + stub 层 + trsm stub→real 晋升）。
> 灰区：compat libcublas 改（189 追加符号 + trsm 晋升 + 触 cublas163_stubs.c，§5，
> 全链验证齐，**请 PM 决策落盘**——沿 SA-0165/0167/0170 先例）。

---

## 0. 一句话结论

**主靶 OQ-51（cusolver chunked prefill 解锁）达成——算子级 + 模型级 + 五路一致；
真实栈深度比 grounding 深（189 符号非 104）+ trsm 才是执行层真正阻断（爱迪生：
逐层暴露，关得尽）**：

① **缺口枚举修正（nm/readelf 只读）**：SA-0166「132 引用 / 104 缺」含 **2 个 nm
提取伪影**（裸 `cublas`/`cublasLt` = version 字符串 `@libcublas.so.13`/
`@libcublasLt.so.13` 的子串，readelf dyn-syms 确认非真实符号）→ cusolver 真实
**130 引用 / 102 缺**。且 **torch solve_triangular 实际 dlopen 的是
`libtorch_cuda_linalg.so`**（torch linalg 扩展，非仅 cusolver），它有 **135 真 C
cublas 引用（87 缺）+ 21 mangled C++（torch 自有，从 libtorch_cuda 解析，排除）**；
cusparse 0 cublas 引用。**真实总 gap = 102 + 87 = 189 符号**（grounding 未覆盖此
栈深度）。

② **策略性提供 189 符号**（任务书 §一.2 tier 模型）：Tier A 真实 2（配置 setter
`SetAtomicsMode`/`SetEmulationStrategy`，公开签名，validate+record+SUCCESS，行为
上无意义——我方 kernel 无 atomics/emulation 依赖路径）+ Tier B 存在性 stub 187
（响亮 NOT_SUPPORTED，env-gated 发现 trace `OCRT_C163_STUB_TRACE=1`）。全部带
version node `libcublas.so.13`。

③ **执行层真正阻断 = trsm（第二发现）**：填 189 后 cusolver + libtorch_cuda_linalg
**dlopen 全解析**，但 solve 执行撞 `cublasStrsmBatched`（SA-0163 既有 stub →
NOT_SUPPORTED）。调用链 `solve_triangular → at::cuda::blas::trsmBatched →
cublasStrsmBatched`。**晋升 trsm 为真实**（OWN 净室 fp32 substitution kernel，
side L/R × uplo × trans × diag 全参数化）。**最贵坑**：torch 传的 batched 指针
数组 `A[]`/`B[]` 本身在 **DEVICE 内存**（cuPointerGetAttribute MEMORY_TYPE=2 实
锤，非经典 host 数组契约）→ 朴素 host 读 segfault（rc=139）；修复 = DtoH
materialize（robust 双契约）。

④ **验证解锁（全绿）**：
- **算子级**：`solve_triangular`（模型同形 256-batch 64×64 unitriangular fp32）
  FULL compat **rel=5.676e-07 PASS**（官方 2.838e-07，同量级 ≪1e-3）；小 case
  8×8 rel=9.276e-08 PASS。MAPS：official-cublas **False** / own-cublas True /
  cusolver True。
- **模型级（主靶）**：Qwen3.5-2B **chunked prefill（r6b，原 CHUNKED-BLOCKED）
  解锁**——REAL-TOKENS `[[11751,13,198,32,13,2912,198,33],[220,17,198,17,478,
  220,17,283]]`，文本 `' Paris.\nA. True\nB'` / `' 2\n2 + 2 ='`；**五路逐 token
  一致**（r6b FULL chunked == r8 FULL recurrent == r6/r7/r7b 官方 == r11 CPU）；
  r6b CUSOLVER-MAPPED **True**（确走 solve→cusolver→我方 trsm）。电池 **PASS**。
- **回归全绿**：SA-0163 GEMM diff **33/33 OK ×3 配置（A/B/C），0 FAIL** + SA-0161
  stage1/1b **IDENTICAL** + SA-0166 五路一致 + A1 official-cublas **False**。
- **字节同一性（最小偏离足迹）**：libcublasLt `37967259` + 继承 cubin ×5
  （fp32/half/bias/batched/pipe）+ libocrt_compat `01d2ccba` **全同 SA-0173 记录**
  （trsm cubin 只链 libcublas，零污染）；仅 libcublas 变（`dd39082f`，189 追加 +
  trsm 晋升，预期）。

⑤ **诚实边界（关不尽/不该关，记录）**：`SetMatrixAsync`（数据搬运，静默 no-op 会
跳过拷贝=错数据 → stub）/ `SetEnvironmentMode`（公开头无声明，无签名可转写 →
stub）/ trsm fp64+complex（D/C/Z trsm 仍 stub，torch fp32 不触）/ trsm 性能（逐
batch loop + DtoH，correctness-first）。**次靶 cudnn stub（OQ-44）本单未做**（余量
优先主靶+回归+文档；边际价值，§6 收束建议）。

⑥ **PM 决策**：trsm 晋升灰区（改既有 stub 符号行为 + 触 cublas163_stubs.c）落盘
去留；次靶 cudnn stub 是否立项；B/C/D 三方向收束（§6）。

---

## 1. 环境与产物（md5）

- WSL2 Ubuntu-24.04 · RTX 4070 Laptop（sm_89，8188 MiB；跑前 nvidia-smi idle check
  实证 + 全 runner 内建，全程串行）· nvcc 13.0.88 · PyTorch 2.14.1+cu130 ·
  transformers 5.27.0（venv 只读零改动）· 驱动 WSL `/usr/lib/wsl/lib/libcuda.so.1`。
- **基线重建（开工）= 逐字节恒**（沿 SA-0173 md5 四元组）：

| 产物 | md5 | vs SA-0173 记录 |
|------|-----|---------|
| libocrt_compat.so（cudart） | `01d2ccba931d60481b2357c9bc5df0f0` | 记录恒 |
| libcublas.so.13（基线） | `0ea54c9be69d3167d9962295884af771` | 记录恒 |
| libcublasLt.so.13（基线） | `37967259efaa35fb19db04e3d04b772d` | 记录恒 |
| gemm163_pipe.cubin（基线） | `df4ba5726b2b4ae1abba271954d2fa16` | 记录恒 |

- **本单最终构建**（189 追加 + trsm 晋升后）：
  - `libcublas.so.13` = `dd39082fa1b19112ad06b6f958f4caba`（**变**——247 导出 =
    58 + 189；红线检查 PASS：导出面 / soname / version node / 零 CUDA 链接 / ocrt
    clean / trsm kernel 零 #include）。
  - `libcublasLt.so.13` = `37967259efaa35fb19db04e3d04b772d`（**字节一致**——
    trsm cubin 只链 libcublas，Lt 零污染）。
  - 继承 cubin ×5 = `f358731f`（batched）/`0602f476`（bias）/`5585cb28`（fp32）/
    `31b4f812`（half）/`df4ba572`（pipe）——**全同记录**（src/kernels/ 零触达）。
  - 新 `gemm174_trsm.cubin` = `3c22b3abca24742f99d665e1cdc07c3e`（OWN 净室 trsm）。
- **最终产物重验证（端到端，cleaned build `dd39082f`）**：交付前清理了 trsm 的
  verbose crash-debug init 日志（纯移除 gated `OCRT_C163_DEBUG` fprintf 行——行为
  可证恒等，保留 param/materialize 诊断日志）→ 重建（md5 `dd39082f`，Lt/继承
  cubin/trsm cubin/cudart **全恒**）→ **全链复跑绿**：算子级 g2 rel=5.676e-07
  PASS + SA-0163 回归 **A=33 B=33 C=33 / TOLERANCE all within / stage1+1b
  IDENTICAL** + 模型级五路一致（r6b FULL chunked CUSOLVER-MAPPED True + 电池
  PASS）。**交付产物 = 已验证产物**（§4 全部数字对应 `dd39082f`）。
- 模型（只读，HF_HUB_OFFLINE=1 零下载）：Qwen3.5-2B（phase23，FULL 4.236 GiB /
  text 1.882B）。
- **本单新增**（git status 实证）：
  - 产品文件（compat，灰区 §5）：`cublas174_gap.c`（189 符号：2 Tier A + 187
    Tier B stub）/ `cublas174_trsm.c`（trsm host：validate + DtoH materialize +
    逐 batch launch）/ `cublas174_trsm_kernel.cu`（OWN 净室 fp32 substitution
    kernel）；改 `libcublas163.map`（+189 导出，追加）/ `cublas163_stubs.c`
    （-2 trsm stub 行，晋升移除）/ `build_compat163_cublas.sh`（+trsm kernel/host
    编译 + TRSM_OBJ 隔离链接 + 红线检查）。
  - 测试/文档：`tests/sa0174_probe_cusolver_gap.sh` / `sa0174_probe_solve_gap.py`
    / `sa0174_run_solve_gap.sh` + 理解文档 + 本报告。
  - src/kernels/ / CMakeLists / carriers / src/forward/ / SA-0154~0172 既有逻辑
    零触达（cublas163_stubs.c 仅移除 2 trsm stub 行 = 晋升，余零改）。
- **run 产物**（`$HOME/sa0174-work/`）：`refs_names.txt`/`miss.txt`/`have.txt`
  （cusolver 枚举）+ `linalg_catA_gap.txt`（linalg 枚举）+ `solvegap/<ts>/g{1,2,3}`
  （算子级）+ `trsm_diag.log`/`small_solve.log`（trsm 定位）；`$HOME/ocrt-cublas163-
  build/logs/<ts>/`（SA-0163 回归）；`$HOME/sa0166-work/scaleup/<ts>/`（模型级电池）。

---

## 2. 缺口枚举（nm/readelf 只读结构观测，净室）

### 2.1 cusolver 真实 gap = 102（非 104，2 伪影修正）

`sa0174_probe_cusolver_gap.sh`：官方 `libcusolver.so.12` 的 undefined cublas*
引用——原始 nm 130 个带 version tag（128 `@libcublas.so.13` + 2
`@libcublasLt.so.13`）。SA-0166「132」token 清单含 2 伪影：裸 `cublas` /
`cublasLt`（`grep -oE 'cublas[A-Za-z0-9_]*'` 从 version tag `@libcublas.so.13`
抓出的子串；`readelf --dyn-syms` 确认无此二裸名真实符号）。我方 58+21 面满足
28 → **真实缺 102**。

### 2.2 libtorch_cuda_linalg.so gap = 87（本单新发现栈层）

`sa0174_linalg_stack_refs.sh` + `sa0174_linalg_raw.sh`：torch solve_triangular
实际 dlopen `libtorch_cuda_linalg.so`（DT_NEEDED libcusolver + libcublas +
libcusparse + libtorch_cuda...）。其 156 个含 "cublas" undefined 符号分：
- **135 真 C cublas API**（`cublas<Name>@libcublas*.so.*`）：48 满足（我方 160
  面）+ **87 缺**。
- **21 Itanium-mangled C++**（`_ZN2at4cuda4blas::{trsm,trsmBatched,gelsBatched,
  geqrfBatched,getrsBatched,_cublasGetErrorEnum}` = torch 自有包装）：**无
  libcublas version tag → 从 libtorch_cuda.so 解析，非我方职责**（正确排除）。
- `libcusparse.so.12`：**0 cublas 引用**。

### 2.3 189 符号分类（详表见理解文档 §2.2）

- **cusolver 102**：配置族 4（SetAtomicsMode/SetEmulationStrategy → Tier A 真实；
  SetMatrixAsync/SetEnvironmentMode → Tier B stub）+ I 族 amax 4 + S/D/C/Z 操作
  94（gemm/gemv/gemmStridedBatched `_64`、scal/swap/copy/axpy、trsm/trsv/trmm/
  trmv、symm/symv/syr/syr2k/syrkx、her/hemv/hemm/herk/her2k、rot、nrm2、dgmm、
  geam、ger/geru/gerc 等）。
- **linalg 87**：C23/D16/S19/Z23 + I 族 amin 4 + async utility 3（GetMatrix/
  GetVector/SetVectorAsync）+ 操作族（trmm/trmv/syr/syr2/syr2k/symm/symv/rot/
  rotg/rotm/rotmg/gemmBatched/copy/swap/scal/her/her2/her2k/hemm/hemv/ger/gerc/
  geru/asum 等）。
- **Tier 分配**：Tier A 真实 2 + Tier B stub 187（100 cusolver + 87 linalg）。

---

## 3. trsm 晋升（执行层真正阻断，第二发现）

填 189 后 dlopen 全解析（算子级 DLOPEN OK），但 solve **执行**撞
`cublasStrsmBatched`（既有 stub → NOT_SUPPORTED）：
```
CUDA error: CUBLAS_STATUS_NOT_SUPPORTED when calling cublasStrsmBatched(...)
```
调用链（黑盒）：`torch.linalg.solve_triangular → at::cuda::blas::trsmBatched
（libtorch_cuda.so）→ cublasStrsmBatched`。torch 直接用 cublas trsm 做三角求解。

**trsm 参数（OCRT_C163_DEBUG 观测）**：`side=LEFT uplo=UPPER trans=T diag=UNIT
alpha=1(host) lda=ldb=m` → effUplo=LOWER（trans 翻转）、unit=1（unitriangular
forward substitution）。

**最贵坑——torch batched 指针数组 = DEVICE 数组**：朴素 host 读 `Aarr[0]`
segfault（rc=139，无 CUDA 错误信息）。定位法（理解文档 §5 坑 5）：NOOP 开关
（跳 launch）隔离出 host 路径崩溃 → 逐读日志（fflush）锁定 `Aarr[0]` →
cuPointerGetAttribute MEMORY_TYPE 实锤 **type=2（DEVICE）**。torch 传
`A[]`/`B[]` 指针数组本身在 device（非经典 host 数组契约）；官方 cublas（GPU 库）
可读 device，host 实现须先 DtoH。**修复**：`c163_mat_ptr_array()`（attribute
判定 → DEVICE 则 ocrtMemcpy DtoH 到 host buffer，HOST 则直用，robust 双契约）。

**trsm 真实实现（OWN 净室）**：`cublas174_trsm_kernel.cu`（fp32 substitution，
公开 BLAS/LAPACK trsm 规范，非任何 NVIDIA 实现）——side=LEFT 一线程一列 /
side=RIGHT 一线程一行，right-looking in-place 替换，effUplo×transA×unit 参数化
覆盖全组合（四情形逐一推导验证）。host `cublas174_trsm.c`：validate（公开契约）
+ host alpha（DEVICE pointer mode = NOT_SUPPORTED 边界）+ DtoH materialize +
逐 batch loop launch。kernel 经 ocrt 加载（自管 pthread_once cache；trsm cubin
只链 libcublas → Lt 字节一致）。

---

## 4. 验证（全绿）

### 4.1 算子级 solve_triangular（sa0174_probe_solve_gap.py）

| 配置 | DLOPEN | SOLVE rel | 判定 |
|------|--------|-----------|------|
| g1 官方 | OK | 2.838e-07 | PASS |
| g2 FULL compat + trsm | OK | **5.676e-07** | **PASS** |
| 小 case 8×8 batch=1 | OK | 9.276e-08 | PASS |

shape (2,8,16,64,64) unitriangular-lower fp32 × (2,8,16,64,256)，batch=256。
g2 rel 与官方同量级（≪1e-3）；微差 = 我方 trsm 累加次序（fp32 正常）。

### 4.2 模型级 Qwen3.5 chunked 五路一致（SA-0166 电池，主靶）

**r6b（FULL compat + FULL 模型 + chunked，原 CHUNKED-BLOCKED）解锁**：
REAL-TOKENS `[[11751,13,198,32,13,2912,198,33],[220,17,198,17,478,220,17,283]]`，
文本 `' Paris.\nA. True\nB'` / `' 2\n2 + 2 ='`。**五路逐 token 一致**：
r6b == r8（FULL recurrent）== r6/r7/r7b（官方）== r11（CPU oracle）。
r6b MAPS：CUSOLVER-MAPPED **True** + official-cublas **False** + own-cublas True
+ driver True。kernel 审计：我方 GEMM + aten conv_depthwise + pytorch_flash
（零 cudnn kernel，「mapped but never executor」不破坏）。电池 **PASS**。

### 4.3 回归全绿 + 字节同一性（任务书全套件，最终产物 `dd39082f` 重验证）

| 套件 | 结果 |
|------|------|
| SA-0163 GEMM diff（A 官方/B cublas/C FULL） | **33/33 OK ×3 配置，0 FAIL/CHECK** + TOLERANCE all within |
| SA-0166 五路（Qwen3.5 chunked 解锁 + recurrent + CPU + 官方） | **一致**（§4.2，电池 PASS） |
| SA-0165 三方（Qwen2.5-1.5B real：official/compat/CPU） | **BATTERY PASS**——REAL tokens **IDENTICAL** `[[12095,13,576,6722,315,15344],[220,17,198,59,2533,4416]]` + A1 官方未加载 |
| SA-0169 vision（MinerU qwen2_vl + Qwen3.5 vision tower） | **COMPLETE**——token gates **AGREE**（REAL-TOKENS OCR HELLO `[50712,1593,151645]` + S6a 4-image + S5-CONSISTENT True）；perf：decode FULL 49.5 vs official 40.9 tok/s（我方快，沿 SA-0169）|
| SA-0161 stage1/stage1b 复跑 | **IDENTICAL**（rc 0/0） |
| A1 maps/LD_DEBUG（FULL compat） | official-cublas **False**（soname 去重） |
| SA-0171 capstone | 综合验收（SA-0154~0170 全轴）——其 p03（=SA-0163 ✓）+ p04（=SA-0165 ✓）已单跑覆盖；runtime/compat162 相未触（cudart 字节恒 `01d2ccba`）；全 capstone 复跑 = 重（本单改动追加 + trsm-only，默认路径证未触，PM 若需可独立跑） |

- **字节同一性（最小偏离足迹）**：libcublasLt `37967259` + 继承 cubin ×5
  （fp32/half/bias/batched/pipe）+ libocrt_compat `01d2ccba` **全同 SA-0173 记录**；
  仅 libcublas 变 `dd39082f`（189 追加 + trsm 晋升，预期）。
- **默认路径逐字不变**：189 追加符号仅 cusolver/linalg dlopen 期解析；trsm 晋升仅
  影响三角求解调用（cusolver 路径）——GEMM/Lt/vision conv/attention/Qwen2.5/cudart
  路径零触 → 上述全套件绿实证。

---

## 5. 灰区（产品文件改动，请 PM 决策落盘）

沿 SA-0165/0167/0170 先例——改 compat libcublas = 红线灰区，全链验证齐 + 如实
上报：

1. **`cublas174_gap.c`（新）**：189 符号（2 Tier A 真实配置 setter + 187 Tier B
   存在性 stub）。纯追加——不改既有符号。
2. **`cublas174_trsm.c` + `cublas174_trsm_kernel.cu`（新）**：trsm host + OWN
   净室 kernel。
3. **`cublas163_stubs.c`（改，-2 行）**：移除 `C163_STUB(cublasStrsmBatched)` /
   `C163_STUB(cublasStrsm_v2)`（晋升到真实 → 避免重复定义）。**这 2 符号行为从
   NOT_SUPPORTED 变真实 fp32 三角求解** = 改既有 stub 符号行为（SA-0163 stub tier
   设计本为按需晋升，OQ-42；留审计注释）。**这是本单唯一触既有 SA-0163 逻辑处。**
4. **`libcublas163.map`（改，+189 行）**：追加 189 导出（version node
   `libcublas.so.13`）。纯追加。
5. **`build_compat163_cublas.sh`（改）**：+trsm kernel/host 编译 + TRSM_OBJ 隔离
   链接（只链 libcublas，保 Lt 字节一致）+ trsm kernel 红线检查（零 #include）。

**红线遵守**：净室（符号名 = 公开头 + nm 只读；实现 = 我方）；零反编译/提取；
src/kernels/ 零触达；src/forward/ 零触达；CMakeLists/carriers 零触达；系统库/venv
零触达；零下载；零 venv 替换；LD_PRELOAD 沿前单；dlsym 无（compat 不 dl*）；新
符号带 version node `libcublas.so.13`；扩展 = 追加（GEMM/Lt/cudart 既有符号行为
零改 → 回归绿 + 字节一致实证）。

---

## 6. 收束建议 / 后续候选（交 PM）

**本单闭合**：主靶 OQ-51（cusolver chunked prefill 解锁）算子级 + 模型级 + 五路
一致达成；真实栈深度发现（189 非 104，libtorch_cuda_linalg 层）；trsm 执行层解锁。

**PM 决策项**：
1. **trsm 晋升灰区落盘**（§5.3：cublasStrsmBatched/v2 stub→real + 触
   cublas163_stubs.c）：全链验证齐（算子级 rel 5.7e-07 + 模型级五路一致 + SA-0163
   回归 33/33×3 + 字节同一性），请 PM 决策落盘去留。SA 建议**保留**（这是 chunked
   解锁的关键，非死代码；净室 + 验证齐）。
2. **次靶 cudnn stub（OQ-44）是否立项**：边际价值（conv 已通 via aten vol2col +
   own gemv_col，cudnn 从来非 executor；「mapped but never executor」判据已立）。
   本单未做（余量优先主靶+回归+文档）。若 PM/用户要「字面零映射」干净主张 →
   独立小单（83 符号 stub，红线「不实现 cudnn」内）；否则建议**收束**。
3. **trsm 性能（OQ-69）/ dtype（OQ-70）**：模型级 chunked 已通且 tokens 一致
   （性能未系统计时——逐 batch loop + DtoH 是 correctness-first；若真实大负载需
   要单次 strided-batched launch / device-side 读指针数组，再立项）。fp64/complex
   trsm 仍 stub（torch fp32 不触；真实负载触达按 OQ-42 晋升）。

**B/C/D 三方向收束**（任务书 §七）：
- **C（单 GEMM 壁垒）**：SA-0173 已收束（约束类外工作点，OQ-67/68，边际 ROI≈0）。
- **B（方差钉死）**：SA-0172 已收束。
- **D（覆盖扩展，本单）**：主靶算子级+模型级闭合 + 真实栈深度发现 + trsm 解锁。
  **建议**：覆盖轴至此可收束——cusolver/libtorch_cuda_linalg 共存面打通（189
  符号），stub 族按需晋升模型验证（trsm = 首例），chunked 标准路径去 recurrent
  绕行。**后续候选**（非本单）：① 实际使用轴（更大模型/长上下文/KV-cache 增量
  解码 OQ-C）；② cudnn 生产平价（若需字面零映射或 conv 生产性能，OQ-44 入口 1/2）；
  ③ trsm 性能轴（OQ-69，若模型级 chunked 慢于预期）；④ stub 族按需晋升（OQ-42，
  真实负载触达 linalg/trsm/gemv/dot 族时）。

---

## 7. 复跑命令（PM 独立核验）

```bash
# 环境：WSL Ubuntu-24.04；GPU idle 先 nvidia-smi 确认
cd /mnt/d/workspace/github/OpenCuda

# ① 基线重建（逐字节恒验证：libcublasLt/继承cubin/cudart md5 == SA-0173 记录）
bash src/foundation/compat/build_compat162.sh
bash src/foundation/compat/cublas/build_compat163_cublas.sh   # 247+21 导出, 红线 PASS

# ② 缺口枚举（nm/readelf 只读）→ $HOME/sa0174-work/
bash src/foundation/tests/sa0174_probe_cusolver_gap.sh        # cusolver 130 refs / 102 gap
bash src/foundation/tests/sa0174_linalg_stack_refs.sh         # libtorch_cuda_linalg 栈枚举
bash src/foundation/tests/sa0174_linalg_raw.sh                # catA(135)/87 gap + 21 mangled 排除
bash src/foundation/tests/sa0174_classify.sh                  # 189 符号分类表（type × 操作族 × tier）

# ③ 算子级 solve diff（官方对照 + FULL compat + trsm）
bash src/foundation/tests/sa0174_run_solve_gap.sh             # g1/g2/g3, rel PASS

# ④ SA-0163 回归（GEMM 33/33×3 + A1 + stage1/1b）
bash src/foundation/compat/cublas/build_compat163_cublas.sh --run

# ⑤ 模型级五路一致（Qwen3.5 chunked 解锁 + recurrent + CPU + 官方）
bash src/foundation/tests/sa0166_run_scaleup.sh               # r6b 解锁, 电池 PASS

# trsm 定位/诊断（OCRT_C163_DEBUG=1 参数日志 + device 数组实锤）
#   OCRT_C163_STUB_TRACE=1 = Tier B stub 发现 trace
#   小 case: $HOME/sa0174-work/small_solve.py（8×8 rel 9.3e-08）
```

**关键 md5 核验点**：libcublasLt `37967259efaa35fb19db04e3d04b772d`（字节恒）·
libocrt_compat `01d2ccba931d60481b2357c9bc5df0f0`（恒）· 继承 cubin
`f358731f/0602f476/5585cb28/31b4f812/df4ba572`（恒）· libcublas `dd39082f...`
（变，预期）· gemm174_trsm.cubin `3c22b3ab...`（新）。

**关键数字核验点**：算子级 g2 rel=5.676e-07 PASS · 模型级 r6b REAL-TOKENS
`[[11751,13,198,32,13,2912,198,33],[220,17,198,17,478,220,17,283]]` 五路一致 ·
SA-0163 33/33×3 · A1 official-cublas False · r6b CUSOLVER-MAPPED True。

---

> **净室 + 诚信声明**：全部结论来自黑盒实测（跑 torch 看报错/数据 + cuPointerGetAttribute
> + 逐读日志 + NOOP 隔离 + maps/LD_DEBUG + kernel 审计）、公开结构观测（nm/readelf
> 只读符号名 + 公开 cublas_api.h 签名/枚举转写）、继承自研净室资产（src/kernels/
> 只读重编）。trsm kernel = 我方净室设计（文本替换法，公开 BLAS/LAPACK 规范）。
> 未反编译、未提取官方二进制、未读官方实现、未触转发层。compat 构建不给 CUDA
> include 路径；venv + 模型只读；系统官方库目录未触；LD_PRELOAD 零 venv 替换；
> 零下载；src/kernels/ 零触达。**不自行 commit/push；不伪造（PM 独立复跑）；落盘权
> 在 PM。** 爱迪生精神：逐层暴露（cusolver → libtorch_cuda_linalg → trsm → device
> 数组约定），关得尽则闭合（主靶达成），诚实边界记录（SetMatrixAsync/SetEnvironmentMode/
> fp64-complex trsm/性能）。
