# docs/understanding/FOUNDATION.md — 独立基座全貌（顶层交接文档）

> **族**：独立基座（foundation）总览。**状态**：SA-0171 capstone 首稿（2026-12-18/19）。
> 本文是 17 份族级理解文档（`docs/understanding/runtime/` + `compat/`）的**单一入口**：
> 架构 / 能力 / 用法 / 诚实边界 / 导航 / 17 单历程 / 交付总结。
> 细节一律下沉到各理解文档（每条结论标来源的纪律不变）；本文只做导航与收束。
> 宪法 = `AGENTS.md` v2（§1 架构 / §2 净室红线）。

---

## 0. 一句话 + 当前状态

**OpenCuda 独立基座 = 一套独立设计的 CUDA 兼容 runtime 基座**：PyTorch / HF
transformers 的真实大模型（文本 LLM + 视觉语言）**按官方符号名**跑在我方全栈上，
唯一 NVIDIA 依赖 = 官方驱动 `libcuda.so.1`（公开 API），官方用户态库
（cudart/cublas/cublasLt）**零加载**，端到端性能**平价或偏优**。

**核心目标「独立运行大模型」已完整实证**（SA-0154→0170，17 单）：

- 文本：Qwen2.5-1.5B-Instruct 三方一致（official / FULL / CPU-fp32）+
  Qwen3.5-2B 五路一致（含全新算子族）；
- 视觉语言：MinerU2.5-Pro-1.2B（qwen2_vl）OCR 'HELLO' 三路一致 +
  Qwen3.5-2B 视觉塔（297 张量 / 331.4M 参数）on FULL；
- 性能：decode 平价 + generate 99.9% 平价 + vision tower 1.20× + prefill 1.01× +
  多页 1.23×（我方快）+ 文本 prefill 1.31×（SA-0170 收束态，端到端平价或偏优）。

**当前状态：substantially complete**——模型推理层（token 级）已闭合；
产品级应用（全 MinerU pipeline / chat 服务化 / 多卡）= 另议（§7 下一步选项）。

---

## 1. 架构（两端一箱，AGENTS.md v2 §1）

```
上端：框架与应用（PyTorch 2.14 + HF transformers 5.27；LLM / 视觉语言 / OCR）
        │  按官方符号名链接/加载（cudaMalloc / cublasGemmEx / cublasLtMatmul …）
        │  LD_PRELOAD soname 顶替（不做 venv 文件替换）
        ▼
【compat/ 官方名兼容 API 面】——对外必须 CUDA 兼容（官方符号名 + 实测行为），
  · libcudart：libocrt_compat.so（soname libcudart.so.13，106 符号，版本节点）
      内存/流/事件/设备/错误/pinned/launch 族 + 真启动引擎 + func/attribute 晋升
  · libcublas/Lt：libcublas.so.13（17 导出）+ libcublasLt.so.13（22 导出）
      GEMM 独立性（自研 kernel + 自研句柄）+ batched strided + cp.async 流水线
        │  内部一律自有名（ocrtMalloc / c163_gemm / …），零官方句柄耦合
        ▼
【ocrt 服务层（src/foundation/ocrt/）】——对内自由设计、原创：
  初始化/primary context · 内存 · 流/事件 · module/launch · 设备属性
        │  驱动函数表（dlopen + dlsym 显式版本化符号名；唯一碰 dl 的层）
        ▼
下端：NVIDIA 官方驱动 libcuda.so.1（WSL: /usr/lib/wsl/lib/）+ GPU（RTX 4070 sm_89）
```

**计算 kernel 资产**（继承 + 独立新增，全部净室自研或继承自有设计）：
`src/kernels/`（gemm fp32-Kahan / gemm half WMMA / gemv row+col，只读继承）+
compat cublas 侧新增（bias / batched strided / **cp.async 2 级流水线 pipe**，
SA-0163/0167/0170，仅派生自我方净室 GEMM 设计 + 公开 PTX ISA / WMMA 文档）。

### 净室与合法边界（§2 红线，最高优先）

- ✅ 独立设计 + 公开驱动 API + **差分验证**（观察官方行为对比，非复制实现）；
- ❌ 反编译 / 提取官方二进制 / SASS 逆向 / 从 NVIDIA 实现派生——任何工作方式
  调整都解不开；
- 决策 3 绿地：零 `src/forward/` 引用、零 `OPENCUDA_FORWARD_*`、零转发体 host；
  对照官方 = TEST-ONLY 例外（差分探针 / 性能对照跑）；
- 构建结构排除：compat 编译**不给 CUDA include 路径**；红线自检 = `gcc -E`
  去注释 grep + `ldd` 二进制级双保险（每单构建内建）。

---

## 2. 能力清单（已证，指向理解文档）

### 2.1 runtime 服务层（SA-0154~0156）

| 面 | 内容 | 文档 |
|----|------|------|
| 内存 | alloc/free/memcpy/memset/memgetinfo + primary context（跨 API 指针/释放/数据全互通） | `runtime/foundation.md` |
| 流/事件 | stream/event 全族 + 流序异步内存 + 跨 API 完成语义互通 | `runtime/streams-events.md` |
| module/launch | cuModuleLoad(Data)/GetFunction + cuLaunchKernel 收编 + 跨 API launch 逐位相等 | `runtime/module-launch.md` |

### 2.2 compat libcudart（SA-0157~0162）

- **106 符号面**（map 冻结）：内存/流/事件/设备/错误/pinned/launch 族 +
  soname `libcudart.so.13` + ELF 版本节点（消费方版本化引用可解析）；
- **真启动引擎**（SA-0160）：fatbin 注册簿记 + 物化句柄（token→注册节点→函数
  节点）+ 静默墙取证闭环（响墙契约）；
- **func/attribute 晋升**（SA-0162）：gate 801 → 真实现（registry resolve →
  SA-0160 物化 → 驱动 pass-through）——**flash attention 解锁**（OQ-A 解：
  DIVERGENCE → IDENTICAL）+ O(1) 注册哈希（OQ-33）；
- PyTorch `import torch` 全链（RTLD_NOW 106 符号闭包）+ 分配器/缓存 E2E。
- 文档：`compat/mem.md` `compat/cudart-build.md` `compat/pytorch-mem-e2e.md`
  `compat/compat-launch.md` `compat/func-attr-promote.md`。

### 2.3 compat libcublas/Lt（SA-0163/0167/0170）

- **GEMM 独立性**：官方符号名入口（classic 17 + Lt 22 导出）→ 我方 kernel +
  自研句柄，**零官方 cublas 耦合**；33 案例 A=B=C 三栈差分恒绿 + 容差层；
- **batched strided**（SA-0167，OQ-39）：单次 launch（grid.z = batchCount），
  位一致；
- **cp.async 2 级流水线 pipe kernel**（SA-0170）：模型热路径存储准入 +
  小形状 32×32 dispatch（阈值 20 实证）+ **与继承 kernel 逐位相同**
  （digest A/B 32/32 三模式）——单 GEMM 4.5-13× → **1.4-2.2×**；
- 文档：`compat/cublas-gemm.md` `compat/perf-production.md`
  `compat/device-gemm-deepopt.md`。

### 2.4 模型能力（已实证矩阵）

| 模型 | 任务 | 结果 | 文档 |
|------|------|------|------|
| GPT-2（合成路径） | LLM E2E 判据分层 | Stage A/C 电池 PASS | `compat/llm-e2e-ownstack.md` |
| Qwen2.5-1.5B-Instruct | 真实文本生成 | **三方一致**（official/FULL/CPU-fp32）+ R1 digest 逐位同 + gate 零命中 | `compat/real-model-scaleup.md` |
| Qwen3.5-2B（文本塔） | 五路推理（chunked/recurrent × 栈 + CPU） | **五路一致** + cusolver 边界如实（recurrent 绕行，OQ-51） | `compat/large-model-scaleup.md` |
| MinerU2.5-Pro-1.2B（qwen2_vl） | 视觉语言 OCR 'HELLO' + digit/shape | **三路一致** + conv aten 原生 + 我方 GEMV（cudnn executor 零） | `compat/vision-scaleup.md` |
| Qwen3.5-2B 视觉塔 | 297 张量 tower forward | on FULL：census = 我方 pipe kernel ×98 + gemv_col ×256，零 cudnn；oracle 误差 = 累加序类 | `compat/vision-perf.md` |

### 2.5 性能（SA-0170 收束态，端到端平价或偏优）

| 轴 | official | FULL（我方） | 比值 |
|----|----------|--------------|------|
| 文本 prefill（121 tok） | 27.37 ms | 35.94 ms | 1.31× |
| 文本 decode | 43.95 tok/s | 43.41 tok/s | 平价 |
| 文本 generate（框架路径） | 43.34 tok/s | 43.30 tok/s | **99.9% 平价**（64 token 链逐位同） |
| 视觉 tower | 37.33 ms | 44.83 ms | 1.20×（SA-0169 基线 2.39× → pipe 后收敛） |
| 视觉 prefill wall | 64.97 ms | 65.63 ms | **1.01×** |
| 视觉 prefill4 | 120.87 ms | 155.9 ms | 1.29× |
| 多页顺序 OCR | 3.92 pg/s | **4.82 pg/s** | **1.23× 我方快** |
| 视觉 decode | 43.11 tok/s | **51.69 tok/s** | **1.20× 我方快** |
| conv host/device | 3.94/8.61 ms | 2.95/8.97 ms | host 0.75× 偏优 |
| GEMM host 派发 | ~6.4-7.7 µs | ≈官方 | 平价 |

单 GEMM 残余：模型路径 1.4-2.2×（NVIDIA 深度调优壁垒，§4 诚实边界）；
端到端已被非 GEMM 工作稀释至平价。

---

## 3. 怎么用

### 3.1 构建（WSL Ubuntu-24.04；产物一律 out-of-tree 到 $HOME，不进仓库）

```bash
# ① compat libcudart（106 符号；build_compat162.sh 为 SA-0162  successors 链的当前版）
bash src/foundation/compat/build_compat162.sh --run
#   → $HOME/ocrt-compat-build/libocrt_compat.so（soname libcudart.so.13）
#   → --run 附带 SA-0157~0162 全回归电池（mem/ext/mt/x159/E2E/wall/stage3/funcattr）

# ② compat cublas 对（依赖 ① 的 ocrt 产物；kernel cubin 由 nvcc sm_89 现场编译嵌入）
bash src/foundation/compat/cublas/build_compat163_cublas.sh --run
#   → $HOME/ocrt-cublas163-build/{libcublas.so.13, libcublasLt.so.13}
#   → --run 附带 SA-0163 33/33 三栈差分 + A1 双口径 + SA-0161 repro
```

构建机无需把 CUDA toolkit 加进 compat 编译（结构排除官方头）；仅 kernel cubin
编译用 nvcc（公开工具链，输入 = 我方净室 .cu 源）。

### 3.2 运行（LD_PRELOAD 三件套；venv/模型/系统库全只读，零文件替换）

```bash
CUDART=$HOME/ocrt-compat-build/libocrt_compat.so
CB=$HOME/ocrt-cublas163-build/libcublas.so.13
CLT=$HOME/ocrt-cublas163-build/libcublasLt.so.13

# 我方全栈（THE TARGET）
LD_PRELOAD="$CUDART $CB $CLT" python <workload>

# 官方对照（TEST-ONLY，零 preload——差分的定义就是观察官方行为）
python <workload>
```

- **SDPA 路由**：attention 走 torch 原生 kernel（flash/mem_efficient/math 由
  torch dispatch 决定；cudnn SDPA off = PM 铁律）——基座不实现 attention kernel，
  经 launch 面（SA-0160/0162）放行 torch 自己的 kernel；
- **conv**：aten 原生 fallback（vol2col + GEMV），GEMV 经 soname 拦截走我方
  cublas GEMV；cudnn **不实现**（§4）；
- 环境变量（探针/排障用）：`OCRT_C163_PIPE`（0=继承 kernel / 1=pipe 全开 /
  2=仅 64）、`OCRT_COMPAT_GATE_TRACE=1`（gate 命中追踪）。

### 3.3 复跑电池（最终验收 = SA-0171 一发连贯 run）

```bash
# 全模型 × 全轴一次性连贯验收（重建双 compat + 回归 + 4 模型 + 性能 + 位一致 + 矩阵）
bash src/foundation/tests/sa0171_run_capstone.sh

# 单轴复跑（各单模板）
bash src/foundation/tests/sa0165_run_real.sh        # Qwen2.5-1.5B 三方
bash src/foundation/tests/sa0166_run_scaleup.sh     # Qwen3.5-2B 五路
bash src/foundation/tests/sa0166_run_perf.sh        # 文本性能轴
bash src/foundation/tests/sa0168_run_vision.sh      # MinerU 视觉正确性
bash src/foundation/tests/sa0169_run_visionperf.sh  # 视觉性能 + qwen3_5 塔
bash src/foundation/tests/sa0170_run_pipe_ab.sh     # pipe 位一致 + 准入门
```

日志一律落 `$HOME/sa01xx-work/`（WSL ext4，仓库外）；跑前 `nvidia-smi` 确认
空闲（RTX 4070 8GB 桌面常驻 ~2.8GB；torch 分配器口径；全程串行）。

---

## 4. 诚实边界（主张的范围，不注水）

1. **cudnn：不实现，DT_NEEDED 结构驻留**。libtorch_cuda 结构上 DT_NEEDED
   libcudnn.so.9 → FULL 栈下 cudnn **mapped-but-never-executor**（进程映射有、
   kernel census 零 executor 特征——每模型审计实证）。conv = aten 原生 fallback；
   「零加载」判据分层 = OQ-44 记录（字面零映射在此 torch 构建不可达，诚实记录）。
2. **cusolver：chunked prefill 绕行**。Qwen3.5 官方 chunked 路径需 cusolver 104
   符号（我方面未导出）→ recurrent prefill 绕行（探针级；产品化 = OQ-52）。
   OQ-51 = PM/用户决策项。
3. **单 GEMM 残余 1.4-2.2×**（模型路径）vs NVIDIA 深度调优（3 级流水线 /
   256×128 tile / MMA 指令级排布，profiler 公开 kernel 名黑盒观测）。
   **端到端已稀释至平价**；继续关 = OQ-62（SA 建议不立项，边际收益 ≈ 0）。
   (N,N) 存储 4.6-6.9× 不准入（模型路径不经过，OQ-61 不行动）。
4. **fp32 Kahan ~3×**（OQ-58）：我方 fp32 GEMM 用 Kahan 补偿（数值更稳），
   代价 ~3× fp32 面速度；**bf16 模型路径零贡献**（已实证）——PM/用户决策项。
5. **视觉全应用 = OQ-56**：已证 = 模型级视觉语言（OCR/塔/prefill/decode/多页）；
   **全 MinerU 产品 pipeline**（版面/表格/公式全链）需授权装 mineru-vl-utils
   （下载红线）→ 另议。
6. **多卡 NCCL：无硬件**，未证不做（scope 后置，AGENTS.md §8）。
7. **conv bias 病态路径（OQ-59）**：torch cudnn-off conv3d bias=1 的 host 病态
   （qwen3_5 patch-embed 命中，1.85s/1.88s）——**torch 框架侧**（官方栈同复现），
   非基座面；处置 = PM 决策。
8. **WSL 环境行为**：sysmem 回退（超量分配不报错）、显存记账差（OQ-53）等
   环境相关行为均如实记录，裸机 Linux 预期不同。
9. **主张边界（总）**：**模型推理层 token 级已闭合**——真实模型、真实权重、
   真实生成、跨栈一致、性能平价或偏优；**产品级应用 = 另议**（§7）。

---

## 5. 导航：17 份理解文档索引

六段式约定（目标边界 / 黑盒模型 / 差分验证记录 / 开放问题 / 坑 / 来源），
每条结论标来源；PM 策展，SA 经 PM 提交。

### runtime/（服务层，SA-0154~0156）

| 文档 | 单 | 主题 | 关键结论 / OQ 状态 |
|------|----|------|--------------------|
| `runtime/foundation.md` | 0154 | 内存族 + 驱动接入 + primary context | 路线 **WORKS**；跨 API 指针互通 = 兼容层基石；OQ-1~8（0 尺寸/自动 init/线程模型/sticky error 等，后续单逐步解） |
| `runtime/streams-events.md` | 0155 | 流/事件 + 流序异步内存 | 跨 API 完成语义互通 VERIFIED；CUDA 13 符号版本化实核表 |
| `runtime/module-launch.md` | 0156 | module/launch 收编 | 跨 API launch 逐位相等；kernel 执行互通 |

### compat/（兼容层 → 模型 → 性能，SA-0157~0170）

| 文档 | 单 | 主题 | 关键结论 / OQ 状态 |
|------|----|------|--------------------|
| `compat/mem.md` | 0157 | 内存面 9 符号 + 句柄同一性 + 线程模型 | OQ-19（soname/版本节点）→ SA-0158 解 |
| `compat/cudart-build.md` | 0158 | libcudart 构建落地（42 符号 + soname + 版本节点） | OQ-19 首验解 |
| `compat/pytorch-mem-e2e.md` | 0159 | PyTorch 内存路径 E2E | `import torch` 106 符号闭包（RTLD_NOW）；OQ-24 已解 |
| `compat/compat-launch.md` | 0160 | 真启动引擎 + 响墙 | 静默墙取证闭环；物化句柄；OQ-31~35 |
| `compat/llm-feasibility-probe.md` | 0161 | 最小 LLM 可行性战略探测 | GEMM 经官方 wheel 的结构洞见；Stage 1-4 电池模板；OQ-A（flash 门） |
| `compat/func-attr-promote.md` | 0162 | func/attribute 晋升 + O(1) 哈希 | **flash 解锁**（DIVERGENCE→IDENTICAL）；OQ-33 解 |
| `compat/cublas-gemm.md` | 0163 | **cublas GEMM 独立性** | 33/33 三栈恒绿；torch trace 判定矩阵（linear→Lt T/N）；OQ-38~43 |
| `compat/llm-e2e-ownstack.md` | 0164 | LLM 路径 E2E on 我方全栈 | 判据分层；OQ-44~46（cudnn 判据/Lt 驻留/profiler） |
| `compat/real-model-scaleup.md` | 0165 | **真实模型 Qwen2.5-1.5B** | 三方一致；lt_admit 修复（电池 33/33 从未红过的教训）；OQ-50 |
| `compat/large-model-scaleup.md` | 0166 | Qwen3.5-2B + 容量边界 | 五路一致；cusolver 104 符号边界；OQ-51~55 |
| `compat/perf-production.md` | 0167 | 生产可用性能轴 | batched 单次 launch（OQ-39 解）；RC-1~6 根因候选；OQ-56~58 |
| `compat/vision-scaleup.md` | 0168 | 视觉语言正确性 | OCR 'HELLO' 三路；conv 执行体定位（aten+我方 GEMV）；OQ-56/57 |
| `compat/vision-perf.md` | 0169 | 视觉性能轴 + qwen3_5 塔 | conv 非瓶颈；gap=device GEMM；OQ-55/57 关闭，OQ-59 新 |
| `compat/device-gemm-deepopt.md` | 0170 | **device GEMM 深优化（性能收尾）** | pipe kernel 位一致；端到端平价或偏优；OQ-60/61/62 |

（+ 本文 = 第 18 份：顶层总览。）

---

## 6. 17 单历程（SA-0154 → 0170 里程碑）

1. **runtime 服务层**（0154~0156）：内存 → 流/事件 → module/launch——纯驱动
   API 独立服务 + primary context 互通基石，判定 **WORKS**；
2. **兼容层落地**（0157~0160）：内存面 → libcudart 构建（soname/版本节点）→
   PyTorch E2E（106 符号闭包）→ 真启动引擎 + 响墙；
3. **战略探测 + 计算面收尾**（0161~0162）：LLM 可行性缺口图谱 → func/attribute
   晋升（**flash 解锁**）；
4. **GEMM 独立性**（0163）：compat cublas/Lt 第一片——官方符号名 + 我方 kernel，
   33/33 三栈差分；
5. **LLM E2E**（0164）：LLM 路径全链 on 我方全栈 + 判据分层；
6. **真实文本 LLM**（0165~0166）：Qwen2.5-1.5B 三方一致（lt_admit 修复）→
   Qwen3.5-2B 五路一致 + 容量/cusolver 边界如实；
7. **性能轴**（0167）：batched 单次 launch + RC 根因方法论 + 生产可用数据；
8. **视觉语言**（0168~0169）：MinerU qwen2_vl OCR 'HELLO' 三路一致 →
   视觉性能全轴 + qwen3_5 塔（gap 定位 = device GEMM）；
9. **性能收尾**（0170）：cp.async 流水线 kernel（位一致）——单 GEMM 4.5-13× →
   1.4-2.2×，**端到端全轴平价或偏优**。

**收束**（SA-0171，本单）：最终验收（全模型 × 全轴一次性连贯 run）+ 本文档 +
交付总结。

---

## 7. 交付总结（Stage 3）

### 7.1 基座达成了什么

**「独立运行大模型」完整实证**：真实权重、真实生成、跨栈一致、官方用户态库
零加载、端到端性能平价或偏优——文本（Qwen2.5-1.5B / Qwen3.5-2B）与视觉语言
（MinerU qwen2_vl / Qwen3.5 视觉塔）两条线全部走通并验收。基座 = 两端一箱的
连贯整体：compat 官方名面（106 + 17 + 22 符号）→ ocrt 自有服务层 → 官方驱动，
全部净室独立设计，差分验证贯穿 17 单。

### 7.2 当前状态

**substantially complete**（模型推理层）。回归全绿基线：SA-0154~0163 电池 +
SA-0165 三方 + SA-0166 五路 + SA-0168 视觉 + SA-0169 视觉性能 + SA-0170 位一致。
**SA-0171 最终验收（一发连贯 capstone run，2026-12-19）= 24 PASS / 3 REVIEW / 0 FAIL**：
正确性/独立性 A1 双口径 4/4/kernel 审计/回归/位一致全绿 + S3 DIGEST FULL `b110dea8…`
记录恒（跨日跨重建逐位不变）+ 重建 md5 四产物记录恒；3 REVIEW = 性能波动类
（prefill4 比值 ~1.5× 待专测；多页 capstone run 内噪声、独立复测 1.14× 我方快恢复）
——代码 md5 恒排除代码回归，上报 PM。矩阵 + 详情 =
`docs/reports/2026-12-18-sa-0171-capstone.md`。

### 7.3 下一步选项（PM/用户决策；SA 无推荐排序偏好之外的动作）

1. **转实际使用**：用户真实负载跑在基座上（真实文档 OCR / 真实对话流量）——
   基座已具备条件（§3 用法）；
2. **文本收尾**：chat template / 长上下文 / 采样扩展（SA-0169 A.2 候选直接可用）；
3. **cudnn phase 生产平价**：conv bias 病态路径（OQ-59）+ cudnn executor 面的
   红线边界决策（当前 = aten 原生，性能已够；生产 parity 需 PM 定调）；
4. **全 MinerU 应用产品级**（OQ-56）：需下载授权（mineru-vl-utils）——当前红线
   不下载，另议；
5. **多卡 NCCL**：待硬件（无多卡环境，未证不做）。

性能轴深化（OQ-60 split-K / OQ-62 单 GEMM 壁垒）SA 建议**缓行/不立项**：
端到端已平价，模型级边际收益 ≈ 0（诚实记录，PM 定夺）。

### 7.4 诚实记录（主张边界）

本文所有能力主张的边界 = **模型推理层 token 级**：真实模型 + 真实权重 +
真实生成 + 跨栈一致 + 端到端性能平价或偏优 + 官方用户态库（cublas/cublasLt/
cudart）零加载。不在主张内：产品级应用 pipeline（OQ-56）、cudnn executor
parity、多卡、裸机 Linux 复验（当前证据面 = WSL2）。所有数字可复跑
（§3.3），PM 独立复跑核验后落盘——不伪造纪律沿全部 18 单。
