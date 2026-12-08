# OpenCuda 手动执行指南 —— 编译 → 替换 → 模型 → 执行 → 比较 → 还原

> **面向**：人类亲手执行（照着做即可）。
> **基于已验证状态**：分支 `13_0` · commit ≥ `1b4791f`（-O2 缺省落盘后）· 单测基线 809/0/7。
> **纪律**：每一步都有「期望」—— 对不上就**停下来**，不要硬闯；
> **第 8 步（还原）永远不可跳过**（替换官方库是 P0 级操作）。
> 仓库版规范文档 = `docs/runbook-llm.md`（本笔记 = 它的执行清单版 + 内建比较流程）。

---

## 0. 一页流

```
① 编译 ──→ ② 单测自检 ──→ ③ venv 副本 + 模型
                                  ↓
        ⑧ 还原+校验(P0) ←── ⑦ 相位 B：跑我们的栈（带钩子验证）
              ↓                      ↑
        ⑨ 比较两份 JSON ←── ⑥ 备份官方库 → 设环境变量 → 替换
                     ↑
        ⑤ 相位 A：跑官方基线（替换前，趁 venv 还是官方态）
```

**时间预算**：编译 ~15–20 分钟 · venv 复制 ~2–5 分钟 · 模型（本机已有 → 秒过；下载 ~3.5GB）·
相位 A/B 各 ~2–3 分钟 · 其余秒级。**总计 ~30–40 分钟**（不含模型下载）。

**比较的设计**：相位 A（替换前，官方栈）与相位 B（替换后，我们的栈）跑**同一脚本、同一
prompt、同一 seed**，各存一份 JSON → 第 9 步纯文件比较（不再需要任何库操作）。
**相位 B 跑完立即还原**（替换窗口最小化），比较是纯文件操作放还原后面。

---

## 1. 前置条件（逐项核对）

> ⚠️ **在哪里执行**：**WSL 的 Ubuntu-24.04 · lucy 用户 · bash**（开始菜单「Ubuntu-24.04」
> 或 `wsl -d Ubuntu-24.04`）。**不是** Windows cmd / git bash —— 全部工具链（nvcc/gcc/venv/
> python/GPU）都在 WSL 侧。**全程用同一个终端窗口**（export 的变量跨步骤复用；关窗口 = 丢）。
> 进去后第一句：`cd /mnt/d/workspace/github/OpenCuda`；`whoami` 应为 `lucy`。

| 项 | 要求 | 核对命令 |
| --- | --- | --- |
| 系统 | WSL2 · **Ubuntu-24.04** | `wsl -l -v` |
| GPU | RTX 4070 Laptop（8GB）· Windows 侧驱动 | `nvidia-smi`（WSL 内） |
| CUDA toolkit | `/usr/local/cuda-13.0`（nvcc —— 构建期编内核为 PTX） | `ls /usr/local/cuda-13.0/bin/nvcc` |
| 仓库 | `/mnt/d/workspace/github/OpenCuda` · 分支 `13_0` · commit ≥ `1b4791f` | `git log --oneline -1` |
| 磁盘 | 构建 ~2GB + venv 副本 ~数 GB | `df -h ~` |
| 模型 | `~/sa0093/models/Qwen2.5-1.5B-Instruct`（本机已有） | `ls ~/sa0093/models/` |
| 官方参考 venv | `/home/lucy/opencuda-venv-diff`（**只读，永不污染**） | —— |

---

## 2. 第 1 步：编译

```bash
cd /mnt/d/workspace/github/OpenCuda
git checkout 13_0 && git pull
export BUILD_DIR=$HOME/opencuda-build-manual     # ⚠️ 必须在仓库外（仓库根出现 CMakeCache.txt = 事故）
BUILD_DIR="$BUILD_DIR" bash scripts/build.sh
```

**期望**：`rc=0`；日志 **0 warning**；构建内部自动跑单测 → `通过 809，失败 0，跳过 7`。
**构建缺省 -O2**（`CXXFLAGS` 可覆盖；换优化级别需干净构建目录 —— CMake 缓存语义）。

**产物**（`$BUILD_DIR`）：四个 `.so`（我们的实现）+ `cuda-real/`（官方库改名副本 ——
转发层要用：1155 个 W 符号转发到它们）+ `lib/`（干净产物目录）+ `opencuda_unit_tests`。

---

## 3. 第 2 步：单测自检（可选 —— build.sh 已内部跑过）

```bash
OPENCUDA_REAL_LIB_DIR=$BUILD_DIR/cuda-real $BUILD_DIR/opencuda_unit_tests
```

**期望**：`通过 809，失败 0，跳过 7`。
⚠️ 不设 `OPENCUDA_REAL_LIB_DIR` 会大量 SKIP（对照侧找不到官方副本）—— 假绿数字，别被骗。

---

## 4. 第 3 步：venv 副本 + 模型

**原则：副本 venv 操刀，官方参考 venv（opencuda-venv-diff）永不替换、永不装东西。**

### 4.1 venv 副本

```bash
cp -a /home/lucy/opencuda-venv-diff $HOME/opencuda-venv-manual
$HOME/opencuda-venv-manual/bin/python -m pip install "transformers==4.57.6" \
    -i https://pypi.tuna.tsinghua.edu.cn/simple
# 装完立即验证（必须打印版本号，否则停下来）：
$HOME/opencuda-venv-manual/bin/python -c "import transformers, torch; \
print('transformers', transformers.__version__, '| torch', torch.__version__)"
```

⚠️ **必须用 `bin/python -m pip`，绝不能用 `~/opencuda-venv-manual/bin/pip`**：
`cp -a` 复制出来的 venv，`bin/pip` 的 shebang **仍指向旧 venv 的 python**
（`#!/home/lucy/opencuda-venv-diff/bin/python3`）→ 直接跑 `bin/pip` 会把包装进
**参考 venv（opencuda-venv-diff，那个永不安装的）**，而 manual venv 里什么都没有。
**真实事故（2026-12-08）**：本指南旧版写了 `bin/pip` → 15 个包（transformers+依赖闭包）
装进了 venv-diff。`bin/python -m pip` 由 python 自己解析 venv（凭 pyvenv.cfg），
是唯一正确形态。

（transformers 4.57.6 = 实跑验证过的版本；pip 走国内镜像源。）

### 4.2 模型

**本机已有**（SA-0093 资产，只读引用）：

```bash
ls ~/sa0093/models/Qwen2.5-1.5B-Instruct/    # 期望看到 config.json / *.safetensors 等
export MODEL=~/sa0093/models/Qwen2.5-1.5B-Instruct
```

若目录不存在才需要下载（**ModelScope**；hf-mirror 曾 429 限流，ModelScope 实证可用）：

```bash
$HOME/opencuda-venv-manual/bin/pip install modelscope -i https://pypi.tuna.tsinghua.edu.cn/simple
$HOME/opencuda-venv-manual/bin/python -c "
from modelscope import snapshot_download
print(snapshot_download('Qwen/Qwen2.5-1.5B-Instruct', cache_dir='$HOME/models'))"
export MODEL=$HOME/models/Qwen/Qwen2.5-1.5B-Instruct
```

---

## 5. 第 4 步：保存两个脚本（一次性）

把附录 A / 附录 B 的 heredoc 原样贴进终端（或存为 `~/llm_run.py` / `~/llm_diff.py`）：

```bash
# 附录 A → ~/llm_run.py（运行器：跑 4 prompt × N token，存 JSON，读钩子）
# 附录 B → ~/llm_diff.py（比较器：两份 JSON 逐 prompt 比较 + 钩子判读）
```

---

## 6. 第 5 步：【相位 A】跑官方基线（替换前！）

此刻 venv 副本还是**官方态** —— 趁现在跑基线：

```bash
export SITE=$HOME/opencuda-venv-manual/lib/python3.12/site-packages
$HOME/opencuda-venv-manual/bin/python ~/llm_run.py \
  --venv-lib "$SITE/nvidia/cu13/lib" \
  --model "$MODEL" \
  --out $HOME/compare_official.json \
  --tokens 64 --tag official
```

**期望**：4 个 prompt 正常出文本（语义正确）；**钩子 Δ 全为 `None`**（官方栈没有
`opencuda_*` 钩子 —— 这是预期，不是错误）。

---

## 7. 第 6 步：备份官方库 → 设环境变量 → 替换

### 7.1 备份（P0 纪律第一环）

⚠️ **`--allow-root` 必传**（红线设计：显式声明动哪个专用 venv —— 漏传会被拦截，是特性）；
⚠️ **用 `--libfile` 定向四件**（目录级备份会把 `libcufile_rdma.so.1` 等本机固有
dlopen 失败的文件写进清单 → 第 8 步 verify 误报 P0）：

```bash
cd /mnt/d/workspace/github/OpenCuda
export BAK=$HOME/manual-backup
export V13=$SITE/nvidia/cu13/lib
export VD=$SITE/nvidia/cudnn/lib
rm -rf $BAK
python3 tests/differential/lib/replace_libs.py --allow-root "$SITE" backup \
  --libfile "$V13/libcudart.so.13" --libfile "$V13/libcublas.so.13" \
  --libfile "$V13/libcublasLt.so.13" --libfile "$VD/libcudnn.so.9" \
  --out $BAK
```

**期望**：`已备份 4 个文件` + 每个 sha256 前 16 位。**对照已知好值**（多次交叉验证）：

| 库 | sha256 前 16 位 |
| --- | --- |
| libcudart.so.13 | `96c42e418cec1905` |
| libcublas.so.13 | `25cde43210854362` |
| libcublasLt.so.13 | `1489aeb75d55ee55` |
| libcudnn.so.9 | `0f43113ec6b171f9` |

对不上 → **停**（备份的不是官方原件，查 venv 路径）。

### 7.2 环境变量（转发层的命脉）

```bash
export OPENCUDA_REAL_LIB_DIR=$BUILD_DIR/cuda-real
```

我们的库替换官方后，1155 个 W 符号要转发到官方改名副本；转发层按此环境变量找副本目录。
不设/设错 → 转发失败。

### 7.3 替换

```bash
python3 tests/differential/lib/replace_libs.py --allow-root "$SITE" replace \
  --backup $BAK --source-dir $BUILD_DIR/lib
```

**实测输出（2026-12-08 · lucy@localhost · 人类手动验证存档）**：

```text
[replace] 已替换 /home/lucy/opencuda-venv-manual/lib/python3.12/site-packages/nvidia/cu13/lib/libcudart.so.13  sha256=936e49e2f31ca7d0…
[replace] 已替换 /home/lucy/opencuda-venv-manual/lib/python3.12/site-packages/nvidia/cu13/lib/libcublas.so.13  sha256=31411c8063a06e59…
[replace] 已替换 /home/lucy/opencuda-venv-manual/lib/python3.12/site-packages/nvidia/cu13/lib/libcublasLt.so.13  sha256=374e3fd9057621ae…
[replace] 已替换 /home/lucy/opencuda-venv-manual/lib/python3.12/site-packages/nvidia/cudnn/lib/libcudnn.so.9  sha256=eaa90c47f20b9a81…
[replace] 共替换 4 个库
```

**机制**：按 soname 匹配 → 原子拷贝 → 逐个 sha256 事后校验。**期望**：`共替换 4 个库`。

---

## 8. 第 7 步：【相位 B】跑我们的栈（带钩子验证）

```bash
$HOME/opencuda-venv-manual/bin/python ~/llm_run.py \
  --venv-lib "$SITE/nvidia/cu13/lib" \
  --model "$MODEL" \
  --out $HOME/compare_ours.json \
  --tokens 64 --tag ours
```

**期望**：
- 4 个 prompt 正常出文本；开头有 `已加载官方库改名副本` 日志（转发层工作）；
- **钩子 Δ**（= 我们的内核真的在算）：
  - `opencuda_gemm_half_launch_count` **> 0**（带 bias FC —— Lt 面）
  - `opencuda_cublas_gemm_half_launch_count` **> 0**（无 bias GEMM —— cublas 面）
  - 各自 `gemv_count` 也 > 0（decode 走 GEMV；Δ 大头）
  - `opencuda_cublas_gemmex_admit_reject_count` **= 0**（torch 派发 100% 落在已验证放行面）
- 性能预期：decode ≈ 0.9–1.1× 官方栈（-O2 后）；每 prompt 墙钟与相位 A 同量级。

---

## 9. 第 8 步：还原官方库 + 校验（P0 —— 永远不可跳过，相位 B 跑完立即做）

```bash
python3 tests/differential/lib/replace_libs.py --allow-root "$SITE" restore --backup $BAK
python3 tests/differential/lib/replace_libs.py --allow-root "$SITE" verify  --backup $BAK
```

**期望**：`校验通过：4 个文件 —— 存在 + sha256 匹配 + 可 dlopen`。
若 verify 失败 → **P0 事故**：立即停止一切后续操作并上报（工具会打横幅）。

---

## 10. 第 9 步：比较两相位结果（纯文件操作）

```bash
$HOME/opencuda-venv-manual/bin/python ~/llm_diff.py \
  $HOME/compare_official.json $HOME/compare_ours.json
```

**期望**：`一致率: 4/4`（贪心 seed=0，两相位同 prompt 同配置）。
**判读**：
- **全一致** = 正常终态；
- **个别 token 分歧** = 已知的 1-ulp margin close-call 机制（SA-0095/0097 归因先例：
  全场唯一 margin<diff 步、同义级 —— 非结构 bug），可接受；
- **大段分歧/乱码** = **停下来报告 PM，不要继续**；
- 比较器还会打印相位 B 的钩子判读（两面 Δ>0 + reject=0 → 「✓ 两面都由我们计算」）。

---

## 11. 已知状态与预期（commit `1b4791f` 快照）

| 项 | 状态 |
| --- | --- |
| 计算归属 | **LLM 全部 GEMM 由我们算**：带 bias FC（cublasLt 面，local=20496/20496）+ 无 bias GEMM（cublasGemmEx 面，local=27572/27572）。attention flash / LayerNorm / softmax = torch 原生 aten 内核，从不经替换层（范围外） |
| 覆盖 | 四承载库 **missing=0**（1594 官方导出全有兜底）；T=439（27.5%）；W=1155 |
| 数值 | token 与官方语义一致（内部 10-prompt 基准：9/10 逐位 + 1 条 1-ulp 完整归因）；logits 在正式档 `tolerance.json models.llm_greedy_inference_fp16` 内 |
| 性能 | decode ≈ 0.9–1.1× 官方（-O2 缺省）；prefill ~1.7–2.1×（WMMA tile 选型，已知取舍，独立候选批） |
| bf16 | 路由有单测+直探背书；LLM 实跑是 fp16（bf16 计数=0 是预期） |

---

## 12. 故障排查

| 症状 | 排查 |
| --- | --- |
| 编译失败 | `nvcc` 在否；`BUILD_DIR` 在仓库外否；仓库根有无 `CMakeCache.txt`（有=事故，清掉） |
| 单测大量 SKIP | 没设 `OPENCUDA_REAL_LIB_DIR`（假绿） |
| 红线拦截「不在允许根内」 | `replace_libs.py` 漏了 `--allow-root "$SITE"`（必传，见 §7.1） |
| verify 报某文件无法 dlopen | 若该文件**不在四件清单里**（如 libcufile_rdma）→ 你用了目录级备份；本机固有失败（缺 libmlx5），换 `--libfile` 定向四件重做 |
| 替换后行为没变 | 跑的是副本 venv 的 python 否；`sha256sum` 核对 venv 四件 = 构建产物 |
| 转发报错（找不到官方副本） | `OPENCUDA_REAL_LIB_DIR` 没设/指错 → `$BUILD_DIR/cuda-real` |
| 钩子 Δ 全 0 / 全 None | 替换没生效（查 sha256）/ 模型不是 fp16 / 跑的是相位 A（官方栈无钩子属预期） |
| 模型下载失败 | hf-mirror 429 → 换 ModelScope（§4.2） |
| `ModuleNotFoundError: No module named 'transformers'` | 你用了 `bin/pip`（复制的 venv shebang 坏 —— §4.1 警告）→ 改用 `bin/python -m pip install`；并检查参考 venv 是否被误装（`ls /home/lucy/opencuda-venv-diff/lib/python3.12/site-packages/ \| grep -i transformers`）→ 报告 PM |
| GPU 被占 | `nvidia-smi` 看有无其它进程；有 Agent 批次在跑时等它结束 |
| decode 慢得离谱 | §11 是正常基线；再差一个量级 → 查钩子 Δ（=0 说明没走本地路径）+ 报告 PM |

---

## 附录 A：`~/llm_run.py`（运行器 —— 官方/我们的栈通用）

```bash
cat > ~/llm_run.py <<'PYEOF'
#!/usr/bin/env python3
# llm_run.py —— OpenCuda 手动验证 · LLM 运行器（官方/我们的栈通用）
import argparse, ctypes, json, os, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--venv-lib", required=True,
                help="venv 的 nvidia/cu13 lib 目录（读钩子；官方栈下钩子不存在→自动记 null）")
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True, help="结果 JSON 输出路径")
ap.add_argument("--tokens", type=int, default=64, help="max_new_tokens（两相位必须相同）")
ap.add_argument("--tag", default="run")
args = ap.parse_args()

PROMPTS = [
    "用一句话解释什么是 CUDA。",
    "Write a hello world function in Rust.",
    "1+1 等于几？",
    "Explain the difference between CPU and GPU in one sentence.",
]

HOOKS = [
    ("libcublasLt.so.13", "opencuda_gemm_half_launch_count"),
    ("libcublasLt.so.13", "opencuda_gemm_half_gemv_count"),
    ("libcublas.so.13",   "opencuda_cublas_gemm_half_launch_count"),
    ("libcublas.so.13",   "opencuda_cublas_gemm_half_gemv_count"),
    ("libcublas.so.13",   "opencuda_cublas_gemmex_admit_reject_count"),
]

def read_hooks(libdir):
    out, libs = {}, {}
    for soname, hook in HOOKS:
        try:
            if soname not in libs:
                libs[soname] = ctypes.CDLL(os.path.join(libdir, soname))
            fn = getattr(libs[soname], hook)
            fn.restype = ctypes.c_uint64
            out[hook] = int(fn())
        except (OSError, AttributeError):
            out[hook] = None
    return out

print("== 加载模型 ==")
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16).to("cuda")
model.eval()

w = tok.apply_chat_template([{"role": "user", "content": "hi"}],
                            add_generation_prompt=True, return_tensors="pt").to("cuda")
with torch.no_grad():
    model.generate(w, max_new_tokens=4, do_sample=False, pad_token_id=tok.eos_token_id)
torch.cuda.synchronize()

h0 = read_hooks(args.venv_lib)
print("== 开跑（greedy seed=0，%d prompt × %d tok）==" % (len(PROMPTS), args.tokens))
torch.manual_seed(0)
results = []
for p in PROMPTS:
    ids = tok.apply_chat_template([{"role": "user", "content": p}],
                                  add_generation_prompt=True, return_tensors="pt").to("cuda")
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=args.tokens, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    text = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
    ntok = int(out.shape[1] - ids.shape[1])
    results.append({"prompt": p, "text": text, "n_tokens": ntok, "wall_s": round(dt, 3)})
    print("[%6.2fs / %3d tok] %r" % (dt, ntok, p[:28]))
    print("    -> %s" % text[:70].replace("\n", " "))
h1 = read_hooks(args.venv_lib)
hooks_delta = {k: (None if (h0[k] is None or h1[k] is None) else h1[k] - h0[k])
               for k in h0}

with open(args.out, "w", encoding="utf-8") as f:
    json.dump({"tag": args.tag, "tokens": args.tokens, "results": results,
               "hooks_before": h0, "hooks_after": h1, "hooks_delta": hooks_delta},
              f, ensure_ascii=False, indent=1)
print("\n== 钩子 Δ ==")
for k, v in hooks_delta.items():
    print("  %s: %s" % (k, v))
print("已保存 →", args.out)
PYEOF
```

## 附录 B：`~/llm_diff.py`（比较器）

```bash
cat > ~/llm_diff.py <<'PYEOF'
#!/usr/bin/env python3
# llm_diff.py —— OpenCuda 手动验证 · 两相位结果比较
# 用法: python3 llm_diff.py <相位A官方.json> <相位B我们.json>
import json, sys

if len(sys.argv) != 3:
    print("用法: python3 llm_diff.py <官方基线.json> <我们的.json>")
    sys.exit(1)
a = json.load(open(sys.argv[1], encoding="utf-8"))
b = json.load(open(sys.argv[2], encoding="utf-8"))

if a["tokens"] != b["tokens"]:
    print("!! tokens 配置不同（%s vs %s）—— 不可比" % (a["tokens"], b["tokens"]))
    sys.exit(1)
if len(a["results"]) != len(b["results"]):
    print("!! prompt 数不同 —— 不可比")
    sys.exit(1)

print("=== 逐 prompt 比较（A=%s 官方基线  vs  B=%s 我们）===" % (a["tag"], b["tag"]))
same = 0
for i, (ra, rb) in enumerate(zip(a["results"], b["results"])):
    ident = ra["text"] == rb["text"]
    same += ident
    print("[%d] %r  %s  (A %dtok/%.2fs · B %dtok/%.2fs)"
          % (i, ra["prompt"][:26], "✓ 一致" if ident else "✗ 分歧",
             ra["n_tokens"], ra["wall_s"], rb["n_tokens"], rb["wall_s"]))
    if not ident:
        ta, tb = ra["text"], rb["text"]
        pos = next((j for j in range(min(len(ta), len(tb))) if ta[j] != tb[j]),
                   min(len(ta), len(tb)))
        print("    首个分歧 @%d 字符:" % pos)
        print("      A=…%r" % ta[max(0, pos - 8):pos + 24])
        print("      B=…%r" % tb[max(0, pos - 8):pos + 24])
print("\n一致率: %d/%d" % (same, len(a["results"])))

hd = b.get("hooks_delta", {})
if any(v is not None for v in hd.values()):
    print("\n=== 钩子 Δ（我们的栈）—— 差值 > 0 = 我们的内核真的在算 ===")
    for k, v in hd.items():
        print("  %-46s %s" % (k + ":", v))
    lt = hd.get("opencuda_gemm_half_launch_count") or 0
    cu = hd.get("opencuda_cublas_gemm_half_launch_count") or 0
    rej = hd.get("opencuda_cublas_gemmex_admit_reject_count")
    print("\n判读: Lt 带 bias Δ=%s · cublas 无 bias Δ=%s · admit_reject=%s" % (lt, cu, rej))
    if lt > 0 and cu > 0 and rej == 0:
        print("  → ✓ 两面都由我们计算，且 torch 派发 100% 落在已验证放行面内")
    elif lt == 0 and cu == 0:
        print("  → ✗ 两面都是 0 —— 替换可能没生效（查 sha256 / OPENCUDA_REAL_LIB_DIR）")
else:
    print("\n（无钩子数据 —— 若这是相位 B，说明跑的不是我们的栈；相位 A（官方）无钩子属预期）")

print("\n期望管理: 全一致 = 正常；个别 token 分歧 = 已知的 1-ulp margin close-call 机制")
print("（SA-0095/0097 归因先例：全场唯一 margin<diff 步、同义级 —— 非结构 bug；")
print("  若分歧是大段文字/乱码 → 停下来报告 PM，不要继续）")
PYEOF
```

---

*本笔记由 PM 撰写（2026-12-08），依据：SA-0093–0101 实跑验证状态 + replace_libs.py/build.sh
源码核对。**脚本实跑核验**：`llm_run.py` 官方态 dry-run 通过（4 prompt 正常、钩子全 None
属预期、JSON 落盘）；`llm_diff.py` 双分支核验通过（自比较 4/4 一致；篡改检出精确到字符位置）。
状态快照过期时以 `docs/reports/surface/` 最新批次报告与 `docs/runbook-llm.md` 为准。*
