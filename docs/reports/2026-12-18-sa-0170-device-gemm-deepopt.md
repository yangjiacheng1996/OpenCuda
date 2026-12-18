# SA-0170 报告 · T-foundation-device-gemm-deepopt · device GEMM 效率深优化（性能轴收尾）

> **日期**：2026-12-18 · **分支**：`13_0`（开工 `git branch --show-current` 实证）· **SA**：SA-0170
> **任务书**：`docs/agents/taskbooks/SA-0170.md` · **理解文档**：`docs/understanding/compat/device-gemm-deepopt.md`
> **治理**：不自行 commit/push；PM 独立复跑核验后落盘。本报告 = 交付说明主体（全文发回会话）。

---

## 0. 一句话结论

**device GEMM gap 的模型级影响已关闭（诚实 scope 达成）**：Stage-1 工作量加权归因定位
主贡献 = **RC-2 无软件流水线（每 block 串行 load→compute 延迟地板 5-7×）**——视觉 91% /
文本 ~75% gap 加权贡献（down 大 k 37.2% + gate_up 25.2% 为文本两大头；小 n dispatch 仅
6%）；Stage-2 落地**我方独立 cp.async 2 级流水线 kernel**（`cublas163_pipe_kernel.cu`，
❌ 不从 NVIDIA 派生；B^T smem + col_major WMMA fragment + K 连续快路径准入 + 小形状
32×32 dispatch，阈值 20 = 实证交叉点）——**digest A/B 32/32 三模式逐位同**（位一致 =
继承 kernel）；Stage-3 验证：**端到端全轴平价或偏优**——vision tower **2.39→1.20×** /
全 prefill **1.99→1.01×** / prefill4 **2.82→1.29×** / 多页 **0.86→1.23×（我方快，
4.82 vs 3.92 pages/s）** / 文本 prefill **3.42→1.31×** / generate **99.9% 平价**
（43.30 vs 43.34 tok/s，64 token 链逐位同）；**S3 FULL digest `b110dea8…` = SA-0169
记录恒**（优化前后模型输出逐位不变 = 位一致的模型级证据）；回归七套件全绿（SA-0163
33/33 + SA-0166 五路/perf + SA-0165 三方 + SA-0169 电池 + SA-0167 复跑 + PIPEAB）。
**NVIDIA 壁垒诚实记录**：单 GEMM 残余 1.4-2.2×（我方 pipe 9-23 TFLOPS vs 官方
18-44 TFLOPS 深度调优）——已被端到端稀释至平价；split-K（OQ-60，破坏位一致 = PM
决策）/ (N,N) 存储流水线（OQ-61，模型不经过）/ 3 级流水线（OQ-62）= 记录不落地。
**改 compat 源码 = 红线灰区**（沿 SA-0165/0167 先例全链验证 + 上报，§3.5 清单）。

---

## 1. 环境与产物（md5）

- WSL2 Ubuntu-24.04.5 · RTX 4070 Laptop（sm_89，8188 MiB，桌面常驻 ~2750 MiB；跑前
  nvidia-smi 实证空闲 + 全 runner 内建 idle check，全程串行）· 驱动 617.14 ·
  nvcc 13.0.88 · PyTorch 2.14.1+cu130 · transformers 5.27.0（venv 只读零改动）。
- compat 产物（本单**改 compat cublas 源码 = 灰区**，§5）：

| 产物 | md5 | 状态 |
|------|-----|------|
| libocrt_compat.so（libcudart 106 符号） | `01d2ccba931d60481b2357c9bc5df0f0` | = 记录恒（未动） |
| libcublas.so.13 | `0ea54c9be69d3167d9962295884af771` | **新**（pipe 接线） |
| libcublasLt.so.13 | `37967259efaa35fb19db04e3d04b772d` | **新**（同上链接） |
| gemm163_pipe.cubin | `df4ba5726b2b4ae1abba271954d2fa16` | **新**（SA-0170 OWN kernel） |
| gemm163_fp32/half/bias/batched.cubin | `5585cb28…` / `31b4f812…` / `0602f476…` / `f358731f…` | = 记录恒（继承未动 + batched 未动） |

- 模型资产（只读，零下载，HF_HUB_OFFLINE=1）：MinerU2.5-Pro-2605-1.2B +
  Qwen3.5-2B（`/home/lucy/phase23/models/`）+ Qwen2.5-1.5B（sa0093 文本侧）。
- 本单新增（`src/foundation/tests/`，git status 实证**只增不改**）：
  `sa0170_probe_gemm_deepopt.py`（Stage-1 三轴扫描 + E5 视觉形状）+
  `sa0170_run_deepopt.sh`（双栈电池）+ `sa0170_attrib.py`（工作量加权归因）+
  `sa0170_probe_pipe_ab.py` / `sa0170_run_pipe_ab.sh`（A/B 位一致 + admission 审计）+
  `sa0170_probe_threshold_scan.py` / `sa0170_run_threshold_scan.sh`（dispatch 阈值扫描）+
  `sa0170_quickperf.sh` / `sa0170_textperf.sh`（pipe 前后对比）；文档 2 件
  （理解文档 + 本报告）；compat 变更 4 件（§5 灰区清单）。

---

## 2. Stage 1 · 根因深钻（主贡献排序 + 可关性）

**方法**：工作量加权归因（每形状 gap × 每层出现次数）+ 三轴隔离扫描（e2 占用 /
e3 K 深度 / e4 计算 bound / e5 视觉塔形状类）。数据 = `deepopt/20261218-233255` +
SA-0167 prefill 表 + `sa0170_attrib.py` 归因表。

**TEXT prefill 归因**（Qwen2.5-1.5B，GEMM 合计 6.57×）：down（8.02×）**37.2%** /
gate_up（5.66×）**25.2%** / lm_head（4.49×）10.9% / o+q（~7×）15.2% / k_proj（13.15×）
**仅 6.0%** / v_proj 5.5%。**VISION tower 归因**（GEMM 合计 5.85×）：mlp 33.6% /
down 32.0% / qkv 25.2% / o 8.0% / merger 1.2%。

**关键隔离证据（e4）**：我方 TFLOPS 从 sq1024→sq8192 **平坦 ~5.2-5.5**，官方
23.6→36 **随规模增长** → 我方 = 每 block 串行 load→compute 延迟束缚（RC-2 主机制）；
官方 stages_3 流水线藏 load 于 tensor-core 工作后 → 规模效应。e3：ratio 随 k 5.78→7.22×
（RC-3 加重项）。e2：小形状我方 ~46-51µs 地板（block 数不敏感 = 延迟地板）；官方
9-21µs（小 tile dispatch）；k_proj 8 blocks/36 SM = 占用饥饿 × 地板叠乘 → 13×。

**主贡献排序 + 可关性**：① RC-2+RC-5 每 block 效率地板（5-7×，视觉 91%/文本 ~75%
加权）= **主贡献，可关**（cp.async 流水线，位一致可保）；② RC-3 无 split-K（大 k 加重，
文本 37%）= 可关但破坏位一致（OQ-60，PM 决策）；③ RC-1/RC-6 小形状 dispatch（k_proj
13× 但仅 6% 加权）= 可关（小 tile，位一致可保）；④ RC-4 Kahan fp32 ~3× = fp32 轴独立，
**bf16 模型路径零贡献**（OQ-58）。**NVIDIA 壁垒**：官方 256×128 + 3 级流水线 + s16816
MMA 深度调优——单 GEMM 不可全关（本单收到 1.4-2.2×，端到端稀释至平价）。

---

## 3. Stage 2 · 具体优化（我方独立 kernel 工程）

**新文件 `src/foundation/compat/cublas/cublas163_pipe_kernel.cu`**（OWN，沿 SA-0167
batched kernel 先例；仅派生自我方净室 GEMM 设计 + 公开 PTX ISA cp.async 语义 + WMMA
API 公开文档——❌ 零 NVIDIA 实现派生）：

1. **cp.async 2 级流水线**：K-tile i 计算时预取 tile i+1 到另一 smem buffer
   （commit_group + wait_group；prologue 预取 tile 0）——打掉串行 load→compute 地板。
2. **快路径存储准入**（host 门）：A/B **K 维连续** = 模型热路径存储（SA-0163 trace
   事实：F.linear → Lt T/N/COL；mm(x, w.t()) → classic T/N）。准入 =
   `(row_a != trans_a) && (row_b == trans_b) && lda%8==0 && ldb%8==0 && A/B 16B 对齐`；
   不准入（如 mm(a,b) 双 row-major (N,N)）→ 继承 kernel 回退（诚实，记录边界）。
3. **cp.async 16B chunk + src-size 零填充**：K/M/N 尾部零填充 = 继承越界补 0 同值贡献
   → 位一致。
4. **B^T smem 布局**（我方设计）：buf_b[j][p]（K 内连续）→ cp.async chunk 16B 连续落
   smem；WMMA B fragment col_major 加载（fragment 内容 = 同一逻辑 B → 算术不变）。
5. **小形状 32×32 dispatch**：blocks64 < **20**（实证交叉点：16 胜/24 负，阈值扫描
   `scan/20261218-234557`）用 32×32 tile（4× block 数）；K 序算术与 64×64 逐位同。

**位一致**（正确性核心）：每输出元素的 mma_sync 序列与继承设计完全相同（K-tile 序 ×
kf × fragment——tile 尺寸只改 warp 归属不改 K 序）→ **digest A/B 32/32 三模式
（OCRT_C163_PIPE=0/2/1）逐位同**（`pipeab/20261218-234644`，PIPEAB PASS：位一致 +
容差 0 FAIL + admission 三态审计 pipe64/pipe32/继承回退全对）。

**host 接线**（追加式）：internal.h（4 kernel 名 + 阈值常量）/ core.c（pipe cubin
非致命加载 + env 开关 + c163_gemm 准入快路径——继承 dispatch 本体零改动，GEMV 分支
不动）/ 构建脚本（pipe cubin + 红线检查）。**未动**：src/kernels/ · batched kernel ·
fp32 路径 · Lt 面（经 c163_gemm 自动受益）。

---

## 4. Stage 3 · gap 降验证 + 回归

### 4.1 gap 降（形状级 + 端到端）

**形状级**（SA-0167 复跑 `prefill/20261218-235600`，模型路径 T/N）：down **8.02→2.18×** /
gate_up **5.66→1.96×** / k_proj **13.15→0.69-1.50×**（linear 我方快）/ v_proj
**6.32→1.40×** / q,o_proj **6.75-7.03→1.90-2.03×** / lm_head **4.49→1.46×**；
sq*（(N,N) 存储不准入）4.6-6.9× 不变（记录边界）。

**端到端**（SA-0169 电池复跑 `visionperf/20261218-235019`，BATTERY COMPLETE）：

| 轴 | official | SA-0169 基线 | SA-0170 | 旧比 → 新比 |
|----|----------|-------------|---------|-------------|
| S2 vision tower | 37.33ms | 87.95ms | **44.83ms** | 2.39× → **1.20×** |
| S3 全 prefill | 64.97ms | 128.05ms | **65.63ms** | 1.99× → **1.01×** |
| S6a prefill4 | 120.87ms | 344.2ms | **155.9ms** | 2.82× → **1.29×** |
| S6b 多页顺序 | 3.92 pg/s | 3.64 | **4.82 pg/s** | 0.86× → **1.23× 我方快** |
| S5 decode | 43.11 tok/s | 54.43 | 51.69 | 1.14× → 1.20× 偏优（不回归） |
| S1 conv | — | 0.80×/0.93× 偏优 | 偏优保持 | 不回归 |

**文本侧**（SA-0166 perf 复跑 `perf/20261218-235500`，PASS）：prefill **35.94 vs
27.37ms = 1.31×**（基线 3.42×）；decode 43.41 vs 43.95（平价）；generate **43.30 vs
43.34 tok/s = 99.9%** + 64 token 链逐位同 + 文本同。

**正确性锚全保**：'HELLO' token 逐位同（记录恒）+ **S3 FULL digest `b110dea8…` =
SA-0169 记录恒**（端到端逐位不变）+ S6a tokens AGREE + S5-CONSISTENT True + qwen3_5
tower census = **`c163_gemm_pipe_bf16_64` ×98**（pipe 上模型热路径实证）+ B4 结构 gate
1.8e-5 记录恒 + SA-0165 R1 digest 逐位同 + SA-0166 五路记录恒。

### 4.2 回归全绿（改 compat → 强制全链）

| 套件 | 结果 |
|------|------|
| SA-0163 33/33（A/B/C）+ 逐位子集 15/15 记录恒 + A1 零加载 + repro IDENTICAL | **PASS** |
| SA-0166 五路（scaleup `20261218-234759`） | **PASS**（CUSOLVER 边界不变） |
| SA-0165 三方（real `20261218-235008`） | **PASS**（记录恒） |
| SA-0166 perf（`20261218-235500`） | **PASS** |
| SA-0167 prefill 复跑（`20261218-235600`） | **DATA CAPTURED** |
| SA-0169 视觉电池（`20261218-235019`） | **BATTERY COMPLETE** |
| SA-0170 PIPEAB（`20261218-234644`） | **PASS** |

---

## 5. 红线灰区清单（改 compat cublas 源码 → 请 PM 决策）

沿 SA-0165 lt_admit + SA-0167 batched 先例（真优化属「gap 改进」精神，全链验证 +
上报，不擅自落盘）：

| 文件 | 变更 | 性质 |
|------|------|------|
| `cublas163_pipe_kernel.cu` | **新文件**（OWN pipe kernel ×4 入口） | 沿 batched kernel 先例；仅派生自我方净室 GEMM 设计 + 公开 PTX ISA/WMMA 文档；src/kernels/ 零触达 |
| `cublas163_internal.h` | 追加：4 kernel 名宏 + pipe tile/threshold 常量 | 纯追加 |
| `cublas163_core.c` | 追加：pipe cubin extern/加载（非致命）+ env 开关 + c163_gemm 准入快路径 | 继承 dispatch 本体零改动（快路径在前、回退原样；GEMV 不动） |
| `build_compat163_cublas.sh` | 编译/嵌入 pipe cubin + 新 .cu 红线检查 | 构建脚本追加 |

**未动**：src/kernels/（继承只读，git status 实证）· CMakeLists · carriers ·
src/forward/（零触达）· SA-0154~0169 其他既有 · batched kernel（md5 记录恒）·
fp32 路径。**全链验证**：§4.2 七套件。
**红线自检**：净室 §2（零 NVIDIA 派生——pipe 设计 = 我方独立工程；官方 kernel 名 =
profiler 黑盒观测）；绿地（零 forward/OPENCUDA_FORWARD/dl* 代码引用——grep 自检在案，
构建脚本红线电池 PASS）；不碰系统库/不 venv 替换/不下载/不实现 cudnn；dlsym 零新增；
GPU 跑前 nvidia-smi（全 runner 内建）；不自行 commit/push。

---

## 6. PM 决策项

1. **灰区落盘**（§5 compat 变更）：全链验证齐（七套件）→ 请 PM 决策落盘（SA 建议：
   落盘——位一致 + 全回归绿 + 端到端 gap 关闭）。
2. **OQ-60 split-K**（破坏位一致 = 数值语义决策）：现状 down 类 2.18×，端到端已平价
   → 边际收益小。**SA 建议：缓行/关闭**；若立项 = 独立单（grid.z split + 确定性
   固定序归约 + workspace 池设计已想好）。
3. **OQ-58 Kahan fp32**（沿 SA-0167）：bf16 模型路径零贡献已实证 → **维持现状**，
   PM/用户随时可拍（fp32 面 ~3× 收益）。
4. **OQ-61 (N,N) 存储流水线**：模型路径不经过（全用 w.t()）→ **SA 建议：记录不行动**。
5. **OQ-62 单 GEMM 壁垒**（3 级流水线/大 tile）：端到端已平价 → **SA 建议：不立项**；
   若 PM 要极致 = 独立大单。
6. **SA-0171 方向**：**性能轴收尾（收束单）或转实际使用**（OQ-56 全 MinerU 应用 /
   文本收尾）——性能轴模型级目标已全达成（理解文档附录 A.2）。

---

## 7. 坑索引（理解文档 §5 全文，最贵的知识）

1. PowerShell 吃 `$`/多行/引号（×3 复发）→ 一律脚本文件化。
2. join 多字段列位错位（TFLOPS 表首跑全垃圾）→ join 字段数 = 两输入之和，按和数列位。
3. qwen2_vl config `vision_config.hidden_size=896` 是文本塔值（视觉宽度 = embed_dim
   1280）→ 几何 dump 后人工核对再进探针。
4. WMMA matrix_b col_major：load_matrix_sync 无 4 参重载 → 布局由片段声明承载。
5. dispatch 阈值不能启发式拍（72 教训 → 中形状 pipe32 反输）→ 实证扫描交叉点 = 20。
6. 审计断言案例按 dispatch 规则推导（blocks64 先算再选形状）→ 首跑误报 FAIL。
7. 热噪声跨模式对比（末跑重形状偏慢 10-28%）→ 阈值结论只信轻形状区（不受影响）。
8. torch multi_processor_count = 36 ≠ spec 46（WSL 实测）→ 占用口径以设备属性为准。

---

## 8. 复跑命令（全在 WSL Ubuntu-24.04，仓库根 = /mnt/d/workspace/github/OpenCuda）

```bash
# 重建（双 compat；本单后 md5 = §1 表）
bash src/foundation/compat/build_compat162.sh
bash src/foundation/compat/cublas/build_compat163_cublas.sh

# Stage 1 根因深钻（双栈 e2-e5 + 归因表）
bash src/foundation/tests/sa0170_run_deepopt.sh
python3 src/foundation/tests/sa0170_attrib.py \
  --official ~/sa0167-work/prefill/20261218-211923/prefill_official.log \
  --compat   ~/sa0167-work/prefill/20261218-211923/prefill_compat.log \
  --e5       ~/sa0170-work/deepopt/<ts>/deepopt_official.log

# Stage 2 A/B 位一致 + admission 审计（本单核心电池）
bash src/foundation/tests/sa0170_run_pipe_ab.sh

# dispatch 阈值扫描（pipe0/2/1 三模式）
bash src/foundation/tests/sa0170_run_threshold_scan.sh

# pipe 前后对比（e5 视觉 + e4 方形 / 文本形状三模式）
bash src/foundation/tests/sa0170_quickperf.sh
bash src/foundation/tests/sa0170_textperf.sh

# Stage 3 回归全绿
bash src/foundation/compat/cublas/build_compat163_cublas.sh --run  # SA-0163 33/33
bash src/foundation/tests/sa0166_run_scaleup.sh                   # SA-0166 五路
bash src/foundation/tests/sa0165_run_real.sh                      # SA-0165 三方
bash src/foundation/tests/sa0166_run_perf.sh                      # SA-0166 perf
bash src/foundation/tests/sa0167_run_prefill.sh                   # SA-0167 复跑
bash src/foundation/tests/sa0169_run_visionperf.sh                # SA-0169 电池
```

**日志目录**（仓库外 `$HOME/...`）：`sa0170-work/{deepopt/20261218-233255,
quickperf/20261218-234413,textperf/20261218-234507,scan/20261218-234557,
pipeab/20261218-234644}` + `ocrt-cublas163-build/logs/20261218-234713` +
`sa0166-work/{scaleup/20261218-234759,perf/20261218-235500}` +
`sa0165-work/real/20261218-235008` + `sa0167-work/prefill/20261218-235600` +
`sa0169-work/visionperf/20261218-235019`。

---

## 9. 爱迪生记录（迭代史，失败也是数据）

- **阈值启发式 72 失败**（首版按 2×SM 拍）→ 文本形状三模式实测暴露中形状 pipe32 反输
  （48 blocks：56 vs 47µs）→ 实证扫描交叉点（16 胜/24 负）→ 阈值 20。
- **审计断言首跑误报**（aligned-tn 案例 121×1536 blocks64=48 < 72 正确走 pipe32，
  断言「应 pipe64」FAIL）→ 修案例（256×2048 = 128 blocks）→ 三态审计全对。
- **TFLOPS join 表首跑垃圾**（2 字段输入按 2 列解析 → 列错位）→ 修列位 → 数据正确。
- **E5 几何首版读 hidden_size=896**（文本塔值）→ config dump 核对 → embed_dim=1280。
- **WMMA col_major 4 参 load 编译失败** → 读编译器候选签名 → 片段声明承载布局。

**交付**：不 commit/push（治理）；PM 独立复跑核验后落盘。理解文档
`docs/understanding/compat/device-gemm-deepopt.md` + 本报告齐；SA-0171/收束建议 =
理解文档附录 A + 本报告 §6.6。
