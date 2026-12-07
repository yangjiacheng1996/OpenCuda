# OpenCuda 人工 Runbook —— 编译 → 替换 → 跑 LLM → 验证 → 还原

> **面向**：人类亲手执行（北极星承诺交付物，W50 §7.10）。
> **基于已验证状态**：分支 `13_0` · commit ≥ `42256bc`（-O2 缺省落盘）· 单测基线 809/0/7。
> **纪律声明**：本文每一步都被 Agent/PM 实跑验证过；**若实际操作与文中不符，停下来报告，不要硬闯**。
> 替换官方库是 P0 级操作 —— **第 9 步（还原）永远不可跳过**。

---

## 0. 一页流

```
① 编译 ──→ ② 自检单测 ──→ ③ 准备 venv+权重 ──→ ④ 备份官方库
                                                        ↓
⑧ 验证「真是我们算」←── ⑦ 跑 LLM ←── ⑥ 替换 ←── ⑤ 设环境变量
        ↓
⑨ 还原官方库 + 校验（P0，不可跳过）
```

时间预算：编译 ~15 分钟 · 权重 ~3.5GB 下载 · 跑 LLM 每 prompt 秒级~分钟级。

---

## 1. 前置条件（逐项核对）

| 项 | 要求 |
| --- | --- |
| 系统 | WSL2 · **Ubuntu-24.04**（专用发行版；系统级改动只在这里） |
| GPU | RTX 4070 Laptop（8GB）· Windows 侧 NVIDIA 驱动（实测 617.14） |
| CUDA toolkit | `/usr/local/cuda-13.0`（提供 **nvcc** —— 构建期把内核编成 PTX） |
| 仓库 | `/mnt/d/workspace/github/OpenCuda` · 分支 `13_0` · commit ≥ `42256bc` |
| 磁盘 | 构建目录 ~2GB + 权重 ~3.5GB + venv 副本 ~数 GB |
| 官方参考 venv | `/home/lucy/opencuda-venv-diff`（torch 2.14.1+cu130 + 官方 CUDA 库 —— **只读，永不污染**） |

---

## 2. 第 1 步：编译

```bash
cd /mnt/d/workspace/github/OpenCuda
git checkout 13_0 && git pull
export BUILD_DIR=$HOME/opencuda-build-manual     # ⚠️ 必须在仓库外（仓库根出现 CMakeCache.txt = 事故）
BUILD_DIR="$BUILD_DIR" bash scripts/build.sh
```

**期望**：`rc=0`；构建日志 **0 warning**（零 warning 是门禁基线）；构建内部自动跑单测
（期望 `通过 809，失败 0，跳过 7`）。
**构建现在是 -O2 缺省**（SA-0100 评估 CONDITIONAL GO / SA-0101 审计清零后落盘；
`CXXFLAGS` env 可覆盖，如 `CXXFLAGS=-O0`；换优化级别需干净构建目录 —— CMake 缓存语义）。

**产物**（都在 `$BUILD_DIR`）：
- `libcudart.so.13` / `libcublas.so.13` / `libcublasLt.so.13` / `libcudnn.so.9` —— 我们的实现
- `cuda-real/` —— **官方库的改名副本**（运行时转发层要用：1155 个 W 符号转发到它们）
- `opencuda_unit_tests` —— 单测二进制

---

## 3. 第 2 步：单测自检（可选但推荐）

```bash
OPENCUDA_REAL_LIB_DIR=$BUILD_DIR/cuda-real $BUILD_DIR/opencuda_unit_tests
```

期望：`通过 809，失败 0，跳过 7`。
⚠️ 不设 `OPENCUDA_REAL_LIB_DIR` 会大量 SKIP（对照侧找不到官方副本）—— 那是假绿数字，别被骗。

---

## 4. 第 3 步：准备运行环境（venv 副本 + 权重）

**原则：副本 venv，官方参考 venv（opencuda-venv-diff）永不替换、永不装东西。**

### 4.1 venv 副本

```bash
cp -a /home/lucy/opencuda-venv-diff $HOME/opencuda-venv-manual
$HOME/opencuda-venv-manual/bin/pip install "transformers==4.57.6" \
    -i https://pypi.tuna.tsinghua.edu.cn/simple
```

（transformers 4.57.6 = SA-0093/0095 实跑验证过的版本；pip 走国内镜像源。）

### 4.2 权重（Qwen2.5-1.5B-Instruct，~3GB）

**若 `~/sa0093/` 还在**（SA-0093 的资产）：直接复用其中的权重目录与准备脚本。
否则重新下载（**ModelScope**；hf-mirror 曾 429 限流，SA-0093 实证 ModelScope 可用）：

```bash
$HOME/opencuda-venv-manual/bin/pip install modelscope -i https://pypi.tuna.tsinghua.edu.cn/simple
$HOME/opencuda-venv-manual/bin/python -c "
from modelscope import snapshot_download
print(snapshot_download('Qwen/Qwen2.5-1.5B-Instruct', cache_dir='$HOME/models'))"
```

下载后**核对 sha256**（基准值在 `docs/reports/surface/SA-0093.md` 的下载记录里；
SA-0093 当时 11/11 全 MATCH）。

---

## 5. 第 4 步：备份官方库（P0 纪律的第一环）

用仓库自带工具 `tests/differential/lib/replace_libs.py`（E4 出品：备份带 sha256 清单、
替换原子拷贝 + 事后校验、还原带 finally 语义、校验失败会打 **P0 事故横幅**）：

⚠️ **`--allow-root` 是必传参数**（红线设计：必须**显式声明**你要动哪个专用 venv 的
site-packages，防止误触其它目录 —— 漏传会被红线拦截，这是特性不是 bug）。
**永远指向你的副本 venv，绝不用缺省值。**

```bash
cd /mnt/d/workspace/github/OpenCuda
export BAK=$HOME/manual-backup
export SITE=$HOME/opencuda-venv-manual/lib/python3.12/site-packages
export V13=$SITE/nvidia/cu13/lib
export VD=$SITE/nvidia/cudnn/lib
python3 tests/differential/lib/replace_libs.py --allow-root "$SITE" backup \
  --libfile "$V13/libcudart.so.13" --libfile "$V13/libcublas.so.13" \
  --libfile "$V13/libcublasLt.so.13" --libfile "$VD/libcudnn.so.9" \
  --out $BAK
```

⚠️ **用 `--libfile` 定向备份这四件，不要用 `--libdir` 目录级**：目录级清单会包含
`libcufile_rdma.so.1` 等**本机固有 dlopen 失败**的文件（缺 libmlx5，官方 venv 里同样失败）——
第 9 步 verify 会对这些你从未碰过的文件误报 P0。**备份范围 = 替换范围（四件主库）**，
verify 才干净。

**期望**：输出「已备份 4 个文件」+ 每个文件的 sha256 前 16 位。
**对照已知好值**（前 16 位 hex，全项目多次交叉验证）：

| 库 | sha256 前 16 位 |
| --- | --- |
| libcudart.so.13 | `96c42e418cec1905` |
| libcublas.so.13 | `25cde43210854362` |
| libcublasLt.so.13 | `1489aeb75d55ee55` |
| libcudnn.so.9 | `0f43113ec6b171f9` |

对不上 → **停**，说明你备份的不是官方原件（查 venv 路径）。

（可选自检：`replace_libs.py drill --sandbox /tmp/drill --lib <任一官方库>` ——
工具会故意制造还原失败并确认自己能检出，退出码 0 = 工具正常。）

---

## 6. 第 5 步：设环境变量（转发层的命脉）

```bash
export OPENCUDA_REAL_LIB_DIR=$BUILD_DIR/cuda-real
```

**为什么必须**：我们的库替换官方后，1155 个 W 符号要**转发到官方改名副本**；
转发层按「`OPENCUDA_REAL_LIB_DIR` 环境变量 > manifest」找副本目录（SA-0078 起目录权威）。
不设或设错 → 转发失败（加载期/调用期错误）。

---

## 7. 第 6 步：替换

```bash
python3 tests/differential/lib/replace_libs.py --allow-root "$SITE" replace \
  --backup $BAK --source-dir $BUILD_DIR
```

**机制**：按 **soname** 匹配（`$BUILD_DIR` 里四个 soname 与备份清单一一对上）→ 原子拷贝 →
逐个 sha256 事后校验 → 写 `replace.log`。期望输出「共替换 4 个库」。

---

## 8. 第 7 步：跑 LLM + 第 8 步：验证「真是我们算」

把下面脚本存为 `~/run_llm_manual.py`（**一个脚本同时完成生成与钩子验证**）：

```python
import ctypes, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# —— 钩子句柄（与 torch 加载的是同一实例：dlopen 同路径语义）——
#    两个库各有一套钩子：Lt 侧 = 带 bias FC（SA-0095）；cublas 侧 = 无 bias GEMM（SA-0097）
import ctypes, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_v = __import__("os").path.expanduser(
    "~/opencuda-venv-manual/lib/python3.12/site-packages/nvidia/cu13/lib")
lib_lt = ctypes.CDLL(_v + "/libcublasLt.so.13")   # 带 bias 面
lib_cu = ctypes.CDLL(_v + "/libcublas.so.13")     # 无 bias 面
def count(lib, name):
    fn = getattr(lib, name); fn.restype = ctypes.c_uint64
    return fn()
HOOKS = (  # (库, 钩子名, 说明)
    (lib_lt, "opencuda_gemm_half_launch_count",   "带 bias FC · fp16 本地累计（cublasLt 面）"),
    (lib_lt, "opencuda_gemm_half_gemv_count",     "带 bias FC · 其中 decode GEMV"),
    (lib_cu, "opencuda_cublas_gemm_half_launch_count", "无 bias GEMM · fp16 本地累计（cublasGemmEx 面）"),
    (lib_cu, "opencuda_cublas_gemm_half_gemv_count",   "无 bias GEMM · 其中 decode GEMV"),
    (lib_cu, "opencuda_cublas_gemm_bf16_launch_count", "无 bias GEMM · bf16（本模型 fp16，预期 0）"),
    (lib_cu, "opencuda_cublas_gemmex_admit_local_count",  "无 bias 准入本地计数"),
    (lib_cu, "opencuda_cublas_gemmex_admit_reject_count", "无 bias 准入拒绝计数（预期 0）"),
)

MODEL = "<第 4.2 步打印的权重目录>"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda")
model.eval()

prompts = ["用一句话解释什么是 CUDA。",
           "Write a hello world function in Rust.",
           "1+1 等于几？"]
before = [(lib, count(lib, n)) for lib, n, _ in HOOKS]
torch.manual_seed(0)
for p in prompts:
    ids = tok.apply_chat_template([{"role": "user", "content": p}],
                                  add_generation_prompt=True, return_tensors="pt").to("cuda")
    t0 = time.perf_counter()
    out = model.generate(ids, max_new_tokens=64, do_sample=False,
                         pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"[{dt:.2f}s] {p!r}\n  -> {tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)[:100]}")

after = [(lib, count(lib, n)) for lib, n, _ in HOOKS]
print("\n=== 钩子计数（before -> after，差值 > 0 = 我们的内核真的在算）===")
for (lib, name, desc), (_, b), (_, a) in zip(HOOKS, before, after):
    print(f"  {name}: {b} -> {a}  (Δ={a-b})   [{desc}]")
```

```bash
export OPENCUDA_REAL_LIB_DIR=$BUILD_DIR/cuda-real    # 若还没设
$HOME/opencuda-venv-manual/bin/python ~/run_llm_manual.py
```

**期望**：
- 三个 prompt 正常出文本（贪心 seed=0，可复现）；
- **Lt 侧 `opencuda_gemm_half_launch_count` 差值 > 0**（带 bias FC 由我们算，SA-0095）；
- **cublas 侧 `opencuda_cublas_gemm_half_launch_count` 差值 > 0**（无 bias GEMM 由我们算，SA-0097）
  —— 两个面的钩子都该动；各自的 `gemv_count` 也该动（decode 走 GEMV）；
- `bf16` 差值 = 0（模型是 fp16，预期）；`admit_reject_count` 差值 = 0（torch 派发恰好全落在已验证放行面）。

---

## 9. 第 9 步：还原官方库 + 校验（P0 —— 永远不可跳过）

```bash
python3 tests/differential/lib/replace_libs.py --allow-root "$SITE" restore --backup $BAK
python3 tests/differential/lib/replace_libs.py --allow-root "$SITE" verify  --backup $BAK
```

**期望**：`校验通过：4 个文件 —— 存在 + sha256 匹配 + 可 dlopen`。
若 verify 失败 → **P0 事故**：立即停止一切后续操作并上报（工具会打横幅）。

---

## 10. 已知状态与限制（runbook 快照，commit `c77e5ef` · SA-0097 落盘后）

| 项 | 状态 |
| --- | --- |
| **自主边界** | **LLM 的全部 GEMM 面由我们算**：带 bias FC（q/k/v，cublasLt 面 local=20496/20496，SA-0095）+ **无 bias GEMM（o_proj / MLP gate·up·down / lm_head —— FLOPs 大头，cublasGemmEx 面 local=27572/27572=100%，SA-0097）**。attention flash / LayerNorm / softmax 等 = torch 原生 aten 内核，从不经替换层（范围外，W50 §7.10） |
| 覆盖 | 四承载库 **missing=0**（1594 个官方导出全有兜底）；**T=439（27.5%）**；W=1155（含 148 名称级桩） |
| LLM 数值 | Qwen2.5-1.5B fp16 贪心 seed=0：**token 9/10 与官方一致**（SA-0097 状态；唯一漂移 p06 step7 = 1-ulp margin close-call，全场 80 步唯一、同义级、完整归因 —— 非结构 bug；SA-0096 状态曾 10/10，本批累加序变化又翻回，机制已定性）。logits 在正式档内（max_abs 8.2e-2 < atol=1e-1；相对 ~1e-3–4e-3 = fp16 ulp 级 × 28 层累积 —— **设计内**，§7.3 不追求 bitwise；档 = `tolerance.json models.llm_greedy_inference_fp16`） |
| LLM 性能 | ⚠️ **回退已归因 + 已优化 + -O2 已落盘**：decode ≈ **0.9–1.1×** 官方栈（推导：SA-0099 后残余 1.1–1.3×（锚依赖）× SA-0100 同会话 -O2/-O0 = 0.849；**-O2 现为构建缺省**（commit `42256bc`，SA-0100 评估 CONDITIONAL GO / SA-0101 审计清零）；落盘 sanity 复测见周报 W50 §7.20）。优化链：SA-0098 归因（主因 = 转发层栈基线，**与 GEMM 本地化无关**）→ SA-0099（转发栈每调用 -91…-95%、FT -60%）→ SA-0100/0101（-O2 缺省）。**prefill 仍 ~1.7–2.1×**（WMMA tile 选型，SA-0094 §3 已知取舍 —— 独立候选批）。自主性目标已达成，延迟是「记录不验收」项 |
| bf16 | 路由有单测+GemmEx 直探背书（80/80 档位内含 bf16 40 跑），但 LLM 实跑是 fp16（bf16 计数 = 0 是预期，不是缺陷） |
| 已知慢点 | m=1 ROW 中小形状比官方慢 2.3–4.4×（**不在运行时路径**，记录在案） |

---

## 11. 故障排查

| 症状 | 排查 |
| --- | --- |
| 编译失败 | `nvcc` 在否（`/usr/local/cuda-13.0/bin/nvcc`）；`BUILD_DIR` 是否在仓库外；仓库根有无 `CMakeCache.txt`（有 = 事故，清掉） |
| 替换后行为没变 | 确认跑的是**副本 venv** 的 python；`sha256sum` 核对 venv 里四个库 = 构建产物 |
| 转发报错（找不到官方副本） | `OPENCUDA_REAL_LIB_DIR` 没设或指错 → 指到 `$BUILD_DIR/cuda-real` |
| 红线拦截「不在允许根内」 | `replace_libs.py` 漏了 `--allow-root "$SITE"`（必传 —— 见 §5）；补上即可 |
| 钩子差值 = 0 | LLM 没走到本地内核 → 查替换是否生效 / 查 `reject_summary`（准入拒绝原因：Lt 侧 `opencuda_cublaslt_admit_*`、cublas 侧 `opencuda_cublas_gemmex_admit_*`）/ 查模型 dtype（须 fp16） |
| GPU 排队 | `flock /tmp/opencuda-gpu.lock`（有 Agent 在跑时正常；纯手动跑时锁应空闲） |
| 权重下载失败 | hf-mirror 429 → 换 ModelScope（SA-0093 先例） |
| decode 慢得离谱 | 已知状态见 §10（~1.1–1.3× = SA-0099 优化后残余；-O2 评估 SA-0100 在途）；若比该基线再差一个量级 → 查两面钩子差值（=0 说明没走本地路径）+ `reject_summary` |

---

*本文档由 PM 撰写（2026-12-07），依据：SA-0093/0095/0096/0097 实跑验证的状态 + replace_libs.py/build.sh 源码核对；SA-0097 落盘后更新钩子脚本与状态快照。*
*状态快照过期时以 `docs/reports/surface/` 最新批次报告为准。*
