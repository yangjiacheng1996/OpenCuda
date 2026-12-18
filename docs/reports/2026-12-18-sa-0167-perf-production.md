# SA-0167 报告 · T-foundation-perf-production · 生产可用性性能轴

> **日期**：2026-12-18 · **分支**：`13_0`（开工 `git branch --show-current` 实证）· **SA**：SA-0167
> **任务书**：`docs/agents/taskbooks/SA-0167.md` · **理解文档**：`docs/understanding/compat/perf-production.md`
> **治理**：不自行 commit/push；PM 独立复跑核验后落盘。本报告 = 交付说明主体（全文发回会话）。

---

## 0. 一句话结论

**OQ-39 batched 25× host 开销已关（25.5× → 0.83×，快于官方）**：compat 层新自研
strided-batched kernel（`cublas163_batched_kernel.cu`，仅派生自我方净室 GEMM 设计，
src/kernels/ 零触达）→ 单次 launch（grid.z = batchCount），**A/B 位一致 14/14**
（batched ≡ 逐项循环，逐位）+ ctypes 公开 API 直接入口 6/6 双栈过（含 stride-0 广播）
+ kernel 审计 `c163_gemm_sgemm_batched`×1。**prefill 3.46× 根因证据链已交**（34 形状
双栈 + 官方 kernel 识别 `ampere_bf16_s16816gemm_256x128_stages_3` / `cutlass 32x32_align1`
回退 + RC-1~RC-6 根因 + SA-0168 优化计划——bounded，不关差距）。**生成吞吐复测持平
SA-0166 基线**（prefill 92.82≈92.84 / decode 44.28≈44.70 / generate 42.11 vs 41.30
tok/s，tokens/文本同官方）——诚实记录：bmm 不在 Qwen2.5 模型热路径（attention =
flash SDPA），batched 修复价值 = API 消费面 + device 改善。**回归全绿**（SA-0163
33/33 + SA-0166 五路 + SA-0165 三方，三组记录恒）。**改 compat cublas 源码 = red-line 5
灰区**（§5 清单，沿 SA-0165 lt_admit 先例：全链验证 + 上报，不擅自落盘 → PM 决策）。

---

## 1. 环境与产物（md5）

- WSL2 Ubuntu-24.04.5 · RTX 4070 Laptop（sm_89，8188 MiB，跑前 nvidia-smi 实证空闲，
  全 runner 内建 idle check）· 驱动 617.14 · gcc 13.3.0 · nvcc 13.0.88 ·
  PyTorch 2.14.1+cu130 · transformers 5.27.0（venv 只读零改动）。
- compat 产物（**本单改 compat cublas 源码 → 灰区，§5**；cudart compat 零改动 = 记录恒）：

| 产物 | md5 | 状态 |
|------|-----|------|
| libocrt_compat.so（libcudart 106 符号） | `01d2ccba931d60481b2357c9bc5df0f0` | = 记录恒（确定性重建复证） |
| libcublas.so.13（58 导出） | `0bb2c2fbc327179482ded259e578b1de` | **新**（batched 接线） |
| libcublasLt.so.13（21 导出） | `a122c41856d0d78a2dc4b02b9b900d53` | **新**（同上链接） |
| gemm163_batched.cubin | `f358731fd4f2f10fe3139faea9db6650` | **新**（SA-0167 batched kernel） |
| gemm163_fp32.cubin | `5585cb28e17c1ee2d5cc2247138396ba` | = 记录恒（继承未动） |
| gemm163_half.cubin | `31b4f812ca85ee64201cd64b257fa510` | = 记录恒（继承未动） |
| gemm163_bias.cubin | `0602f4768ea1801734fcbda56b8a30fe` | = 记录恒（继承未动） |

- 模型资产（只读，零下载，HF_HUB_OFFLINE=1）：Qwen2.5-1.5B-Instruct（sa0093）+
  Qwen3.5-2B（phase23）。
- 本单新增（`src/foundation/`）：`compat/cublas/cublas163_batched_kernel.cu`（OWN
  kernel）+ `tests/sa0167_probe_batched_digest.py` + `tests/sa0167_run_batched.sh` +
  `tests/sa0167_probe_prefill_gemm.py` + `tests/sa0167_run_prefill.sh`；
  改动 4 件（`compat/cublas/`：internal.h / core.c / classic.c / build 脚本，§5 清单）。
  **git status 实证：src/kernels/ / CMakeLists / carriers / src/forward/ 零触达**
  （`.harness/` 与另一 docs 文件的既有工作树改动非本单所触，留 PM）。

## 2. Stage 1：batched strided-batched 单次 launch（OQ-39）

### 2.1 设计（修法 = 任务书选项 a 的自研落地）

继承 kernel 无 batch/stride 形参且 src/kernels/ 只读 → compat 层**新自研 kernel**
（沿 SA-0163 `cublas163_bias_kernel.cu`「own new kernel」先例）：
`cublas163_batched_kernel.cu` = 我方净室 GEMM 设计（gemm_kernel.cu Kahan fp32 +
gemm_half_kernel.cu WMMA）+ strideA/B/C（元素单位，公开 cublas 契约）+ blockIdx.z
选 slice（基址 += z*stride，任何索引之前；NULL 守卫 = BLAS 不读约定 + NULL 指针
算术 UB 防护）。**位一致论证**：每输出元素恰一线程、与单 GEMM launch 完全同算术
→ batched ≡ 循环 **bit-identical**（实证 14/14）。

host 接线（追加式，§5）：`gemm_batched_loop` 顶部快路径 + 回退（env 开关 / batch==1 /
grid.z>65535 / half GEMV 形 / NOT_SUPPORTED）；`c163_gemm_batched`（验证镜像
c163_gemm；batched cubin 加载非致命 → 失败回退循环 = SA-0163 行为）；`c163_launch`
加 gz 形参（既有调用点传 1）。**Lt batch>1 仍循环**（torch Lt = batch 1，OQ-57）。

### 2.2 验证（`sa0167_run_batched.sh` → `sa0167-work/batched/20261218-211540/`）

**VERDICT: SA0167-BATCHED PASS**：

| 判据 | 结果 |
|------|------|
| A/B 位一致（batched vs `OCRT_C163_BATCHED=0` 循环） | **14/14 形状逐位同** |
| 正确性（vs 逐项 mm，SA-0163 TOL） | compat rel=0.00e+00 全形状；官方 fp32 1e-7~2e-6 / bf16 0~5.6e-3（容差内） |
| **OQ-39 host**（bmm64×512³ fp32） | 官方 12.0 / **compat 10.0** / loop 306.8 µs → **25.5× → 0.83×** |
| kernel 审计 | `c163_gemm_sgemm_batched`×1（vs loop `gemm_sgemm_fp32`×N / 官方 `ampere_sgemm_128x128_nn`×1） |
| ctypes 公开 API（23 参数转录） | 6/6 双栈（normal/stride-0/batch1 × fp32/bf16）；compat bf16 digest == 官方 |
| device（如实，非判据） | 64×512³ fp32：1789.2 / **6724.8** / 12079.6µs（较循环 1.8×，仍慢官方 3.8× = kernel 效率 → OQ-56/SA-0168）；32×1536³：77543.9 ≈ loop 78932.4（吞吐 bound） |

### 2.3 迭代史（失败也是数据）

- **ctypes v1 全灭**（官方 6/6 rc=15 + compat 6/6 segfault）：argtypes 漏 `strideA`
  槽（cublas_api.h:4926）→ 23 参数错位 → 官方验证拒绝 / 我方越界写。读公开头转录
  修正 → 6/6。**教训 = 理解文档坑 1**（签名逐字转录 + 官方对照是探针 bug 最快
  暴露器；指针值当 int 的巨大正数「看似合法」→ 范围检查拦不住错位）。
- host 门 grep 多行匹配（fp32+bf16 同前缀）→ 输出乱码；attn 计时 v1 把 softmax
  放计时闭包内 → 测错对象。均修（理解文档坑 2/3）。

## 3. Stage 2：prefill GEMM 3.46× 根因调研（bounded）

**数据**（`sa0167_run_prefill.sh` → `sa0167-work/prefill/20261218-211923/`，34 形状
× 双栈 + kernel 名 + TFLOPS）；**官方 kernel 识别**（profiler 公开名）：
bf16 大形状 `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn`
（256×128 tile + 3 级 cp.async 流水线）+ 小形状 `cutlass_75_wmma…32x32_32x1_nn_align1`
回退；fp32 `ampere_sgemm_128x128_nn`。我方 = WMMA 64×64 单级串行 / Kahan 128×128。

**每形状比（bf16 = 模型路径）**：小 n（k/v_proj）13.1-13.6× / 大 k（down）8.0-8.3× /
计算 bound（gate_up）5.7-5.9× / 巨型 n（lm_head）4.5× / **attn bmm 1.22-1.24×**
（新 batched kernel 与官方同量级）；fp32 2.9-21.6×；规模序列 bf16 5.03→6.90×。

**根因 RC-1~RC-6**（证据链详见理解文档 §2.3）：RC-1 tile/量化 + 小形状 dispatch
（k_proj 我方 8 blocks/46 SM = 17% 占用 vs 官方 32×32 回退）· RC-2 无 cp.async
流水线（计算 bound 差距随规模增大）· RC-3 无 split-K（大 k 形状半 GPU 闲置）·
RC-4 Kahan fp32 ~3×（精度特性非 bug；模型 bf16 不受影响）· RC-5 寄存器压力 ·
RC-6 无形状专用 dispatch。

**模型级诚实记录**：prefill wall 3.46× = 单 GEMM 差距被非 GEMM 工作稀释；**bmm
batched 不在 Qwen2.5 热路径**（SA-0166 r10：attention = flash SDPA）→ Stage 1 不动
模型吞吐；OQ-39 host 已关，device 端 bmm/prefill 效率 = 同一 kernel 工程（SA-0168）。

## 4. Stage 3：生成吞吐复测（`sa0166_run_perf.sh` 原样 → `sa0166-work/perf/20261218-212009/`）

| 指标 | 官方 | compat（本单） | SA-0166 基线 | 判定 |
|------|------|----------------|--------------|------|
| PREFILL median | 27.12 ms | 92.82 ms（3.42×） | 26.84 / 92.84（3.46×） | 持平基线 |
| DECODE | 43.64 tok/s | 44.28 tok/s | 43.23 / 44.70 | 持平 |
| GENERATE | 41.86 tok/s | 42.11 tok/s | 42.36 / 41.30 | 持平 |
| tokens / 文本 | 64 链 / 连贯 | **逐 token 同 + 同文本** | 同 | 无回归 |
| P1 GEMM host（ours） | 8.78-13.94µs | 6.58-10.32µs | 6.83-8.10µs | ≈ 官方 |

## 5. red-line 5 灰区清单（改 compat cublas 源码 → 请 PM 决策）

沿 SA-0165 lt_admit 先例（真优化属「gap 改进」精神；全链验证 + 如实上报，不擅自落盘）：

| 文件 | 变更 | 性质 |
|------|------|------|
| `cublas163_batched_kernel.cu` | 新文件（OWN batched kernel ×3 入口） | 沿 bias kernel「own new kernel」先例；仅派生自我方净室设计；src/kernels/ 零触达 |
| `cublas163_internal.h` | 追加声明 + kernel 名 + grid.z 上限 | 纯追加 |
| `cublas163_core.c` | 追加 batched 加载（非致命）+ `c163_gemm_batched`；`c163_launch` 加 gz（既有 3 点传 1） | **c163_gemm 本体零改动** |
| `cublas163_classic.c` | batched 快路径 + 回退条件 + `OCRT_C163_BATCHED` 开关 | **循环路径原样保留** |
| `build_compat163_cublas.sh` | 编译/嵌入 batched cubin + 新 .cu 红线检查 | 构建追加 |

**未动**：src/kernels/（git status 实证）· CMakeLists · carriers · src/forward/ ·
SA-0154~0166 其他逻辑 · Lt batch 循环（OQ-57）。**全链验证**：SA-0163 33/33 +
SA-0166 五路 + SA-0165 三方 + SA-0167 电池（§6）。**nvcc 内置头**（cuda_fp16/
cuda_bf16/mma）= 工具链语言头（继承 half kernel 同类先例）；官方 cublas/cudart/driver
头零包含（构建红线检查专设模式）。其余红线：净室 §2 ✅（零 NVIDIA 派生）· 绿地 ✅
（零 forward/dl*/官方句柄）· 系统库只读 ✅ · venv 零改动 ✅ · 零下载 ✅ · 零 cudnn ✅ ·
零新 dlsym ✅（ctypes = TEST-ONLY 探针，SA-0166 先例）· GPU idle check ✅。

## 6. 回归全绿（改 cublas 源码的强制全链）

| 套件 | 结果 | 日志 |
|------|------|------|
| SA-0163（`build_compat163_cublas.sh --run`） | **33/33 A=B=C** + 逐位子集 15/15（记录恒）+ 容差层全过 + A1 双口径零加载 + SA-0161 repro IDENTICAL | `ocrt-cublas163-build/logs/20261218-211614/` |
| SA-0166 五路（scaleup） | **PASS**：r6==r7==r7b==r8==r11 = 记录恒 + 零 gate + A1 + CUSOLVER 边界不变 | `sa0166-work/scaleup/20261218-212141/` |
| SA-0165 三方（real） | **PASS**：IDENTICAL = 记录恒 + 零 gate + R1 digest 逐位同 | `sa0165-work/real/20261218-212321/` |
| SA-0167 batched | **PASS**（§2.2） | `sa0167-work/batched/20261218-211540/` |
| SA-0166 perf 复测 | **PASS**（§4） | `sa0166-work/perf/20261218-212009/` |
| SA-0167 prefill | DATA CAPTURED（§3） | `sa0167-work/prefill/20261218-211923/` |

## 7. 复跑命令（PM 独立核验）

```bash
# WSL Ubuntu-24.04，仓库根 /mnt/d/workspace/github/OpenCuda
bash src/foundation/compat/build_compat162.sh                 # cudart compat（md5 记录恒）
bash src/foundation/compat/cublas/build_compat163_cublas.sh   # cublas 对（含 batched）
bash src/foundation/tests/sa0167_run_batched.sh               # Stage 1（A/B + ctypes + host 门）
bash src/foundation/tests/sa0167_run_prefill.sh               # Stage 2 根因数据
bash src/foundation/tests/sa0166_run_perf.sh                  # Stage 3 吞吐复测
bash src/foundation/compat/cublas/build_compat163_cublas.sh --run  # SA-0163 回归
bash src/foundation/tests/sa0166_run_scaleup.sh               # SA-0166 五路
bash src/foundation/tests/sa0165_run_real.sh                  # SA-0165 三方
```

## 8. 坑索引（详见理解文档 §5）

1. ctypes 调公开 API = 签名逐字转录纪律（strideA 槽漏 → 官方 rc=15 / compat 段错误；
   公开头 cublas_api.h:4916-4938 行号注源修正）。
2. 计时闭包不得含辅助计算（attn softmax v1；SA-0163 坑 7 家族）。
3. grep 锚定唯一到行（BMM fp32/bf16 同前缀 → 门乱码；SA-0162 坑 8 家族）。
4. PowerShell 吃 `$`（坑④家族 ×2）→ 全脚本文件化。
5. nvidia-smi ≠ 分配器视角（SA-0166 坑 3 复证，环境事实）。

## 9. PM 决策项

1. **灰区落盘**（§5）：compat cublas 源码变更（5 文件）+ 新 kernel——全链验证绿，
   请 PM 决策落盘（沿 SA-0165 lt_admit 先例）。
2. **OQ-58（fp32 Kahan 取舍）**：Kahan = 精度特性（~3× fp32 面代价）；「跟随官方
   数值」= 性能取向——PM/用户拍板（本单未动；模型 bf16 不受影响）。
3. **split-K 位一致 vs 性能**（SA-0168 前置）：split-K 改变累加序 → batched 位一致
   失效 → 容差档判据（SA-0163 坑 9 先例）——SA-0168 开工前 PM 定调。
4. **SA-0168 派发**：prefill GEMM 深优化（理解文档附录 A.2 候选序：cp.async 流水线 >
   大 tile > split-K > 形状 dispatch > batched device > fp32 取舍）/ 或 OQ-51 cusolver
   先决实验（SA-0166 A.2 序）——按 PM 优先级。

## 10. 交付物清单

- 代码（工作树，待 PM 落盘）：`cublas163_batched_kernel.cu`（新）+ internal.h /
  core.c / classic.c / build 脚本（改，§5）。
- 测试（新）：`sa0167_probe_batched_digest.py` / `sa0167_run_batched.sh` /
  `sa0167_probe_prefill_gemm.py` / `sa0167_run_prefill.sh`。
- 文档：`docs/understanding/compat/perf-production.md`（六段式 + SA-0168 建议）+
  本报告。
- 日志：§6 表（仓库外 `$HOME/*-work/` + `$HOME/ocrt-cublas163-build/logs/`）。

> 净室声明：batched kernel 仅派生自我方净室 GEMM 设计（src/kernels/ 只读）；公开
> 签名/枚举 = cublas_api.h / library_types.h 只读转录（行号注源）；官方行为 = 黑盒
> 对照（TEST-ONLY）；零反编译/零二进制提取/零 SASS 逆向/零 NVIDIA 实现派生；
> src/forward/ 零触达。未 commit / 未 push。
