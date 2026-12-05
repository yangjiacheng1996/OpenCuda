# OpenCuda 差分测试框架（CUDA 13.0 · 分支 `13_0`）

> 产出方：**E4 · 差分测试框架 Agent**（`AGENTS.md` §1.13，非开发者型 Sub Agent）。
> 本目录同时交付「差分框架」与「替换 / 还原工具」—— 后者是本项目风险最高的一环。

---

## 0. 一句话

> 在**同一台机器、同一个 GPU、同一条调用序列**下，把「官方 CUDA」与「OpenCuda 本实现」
> 的**返回值 / 输出缓冲 / 错误码**逐项比对；数值走**容差**，错误码**完全一致**。

---

## 1. 接口契约（由 `scripts/run_all.sh` 固化，**不要改**）

```text
入口            tests/differential/run.sh          （必须可执行）
OPENCUDA_OUT_DIR      结果输出目录      默认 tests/differential/out
OPENCUDA_TOLERANCE    容差配置路径      默认 tests/differential/tolerance.json
退出码          0 = 全部通过；非 0 = 有失败
产出            out/results.tsv   每条用例一行的结果
                out/summary.json  机器可读汇总
                out/summary.md    人读汇总
```

额外可调（都有安全默认值，见 `run.sh --help`）：

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `OPENCUDA_VENV` | `/home/lucy/opencuda-venv-diff` | **差分专用 venv**；绝不指向 E3/E5 在用的 `opencuda-venv` |
| `OPENCUDA_IMPL_LIB_DIR` | `~/opencuda-build/lib` | 本实现产物目录（构建 Agent 的产物落点） |
| `OPENCUDA_WORK_DIR` | `${TMPDIR:-/tmp}/opencuda-diff` | 工作目录，**必须在 ext4 上**（备份 2 GB，别放 `/mnt/*`） |
| `OPENCUDA_MANIFEST` | `docs/versions/manifest.lock` | 可替换面清单 |
| `OPENCUDA_LOCK_FILE` | `/tmp/opencuda-differential.lock` | 排他锁（测试串行，`AGENTS.md` R7） |

---

## 2. 隔离模型（**本轮最重要的设计约束**）

```text
/home/lucy/opencuda-venv          ← E3/E5 在用，本框架【只读】，绝不在此替换
/home/lucy/opencuda-venv-diff     ← 本框架【唯一】可写的地方
        └── lib/python3.12/site-packages/nvidia/{cu13,cudnn,nccl,cusparselt,nvshmem}/lib/
                ↑ 替换目标（pip 落位，不是 apt、不是镜像里的）
```

`run.sh` 的前置检查会**硬拒绝**把 `OPENCUDA_VENV` 指向共享 venv。

**替换目标为什么是 pip 落位**：PyTorch 的 `libtorch_cuda.so` 的 RPATH 指向
`$ORIGIN/../../nvidia/*/lib`，即 `<venv>/.../site-packages/nvidia/cu13/lib/`
（见 `2026-W49` §13.2）。替换 apt 的 `/usr/local/cuda-13.0/...` 对框架**毫无效果**。

> ⚠️ `manifest.lock` 的 `replaceable_lib_sonames` 里 `libnvtx.so.13` 在 pip 落位
> **并不存在**（该 pip 包只提供 `libnvtx3interop.so.1`）；`libnvjitlink.so.13`
> 的真实文件名是 `libnvJitLink.so.13`（大小写不同，DT_SONAME 同）。
> `locate_libs.py` 会把这类差异**显式报告**，不静默忽略。

---

## 3. 目录结构

```text
tests/differential/
├── run.sh                     ★ 入口（可执行）；替换/还原/比对的全流程编排
├── tolerance.json             ★ 容差配置（唯一来源，被 compare.py 实际引用）
├── README.md                  本文件
├── .gitignore                 忽略 out/ 与 __pycache__/
├── cases/
│   ├── cudart_cases.json      用例目录（SSOT）：用例 id / 符号 / 期望错误码 / 检查项清单
│   ├── cublas_cases.json      同上（cuBLAS / cuBLASLt，M2）
│   └── cudnn_cases.json       同上（cuDNN，M3）
├── lib/
│   ├── probe_cudart.py        探针：按绝对路径加载一份 CUDA Runtime，跑固定调用序列
│   ├── probe_cublas.py        探针：同一进程内跑「基线」与「被测」两段（§14 · §16）
│   ├── probe_cudnn.py         探针：同一进程内跑「基线」与「被测」两段（§18）
│   ├── compare.py             比较器：按 tolerance.json 逐项判定
│   ├── selftest_compare.py    比较器自检：证明判定有判别力（不是橡皮图章）
│   ├── diff_driver.py         驱动器：同一进程内跑「基线」与「被测」两段
│   ├── replace_libs.py     ★ 替换/还原/校验工具 + 故意失败演练
│   ├── locate_libs.py         把 manifest 的可替换面解析成实际文件路径
│   └── elf_soname.py          DT_SONAME / DT_NEEDED 读取与改写
│                              （同进程双对象隔离 + 改名副本自洽集合，见 §5.1）
├── baselines/                官方基线资产（可入库的 JSON，不含绝对路径）
│   ├── cublas_lt_heuristics.json
│   └── cudnn_shell.json
└── out/                       结果输出（运行时生成，不入库）
```

---

## 4. 流程（对应 `AGENTS.md` §1.8）

```text
① 排他锁（flock）                      测试串行，R7
② 前置检查                            venv 隔离 / GPU / 红线 / 依赖文件
③ 比较器自检                          证明判定逻辑有判别力
④ 替换/还原工具演练                    故意制造还原失败 → 确认能检出
⑤ 定位可替换面                        manifest → 实际文件路径
⑥ 确定被测实现                        本实现产物；没有则进入 M0 自检模式
⑦ 备份官方 CUDA（清单 + sha256）       §1.8 ③
⑧ 同一进程内跑「基线」与「被测」两段    §9.2
⑨ 替换官方库                          §1.8 ④
⑩ 跑「替换后」那一侧（端到端）
⑪ 还原（finally 语义）                §1.8 ⑥
⑫ 校验还原（存在 + sha256 + dlopen）   §1.8 ⑦ —— 失败 = P0，立即停止
⑬ 比对 → results.tsv / summary.*
⑭ 最终完整性复核（官方库校验和 == 备份）
```

---

## 5. 「同一进程内的两段」与**防假阴性**

`AGENTS.md` §9.2 要求「基线与被测跑在同一个进程生命周期内的两段」。

**但 glibc 的 `dlopen()` 按 `DT_SONAME` 去重**：进程里已有
`DT_SONAME=libcudart.so.13` 的对象时，再 `dlopen()` 另一路径下同 soname 的文件，
拿到的是**第一个对象**。若不处理，「被测」那段其实又跑了一遍「基线」→
**差分永远全绿 → 假阴性**。这是差分框架最危险的失效模式。

本框架的处理：

1. 把两份库各复制一份到临时目录，用 `elf_soname.py` 把**副本**的 `DT_SONAME`
   改成唯一名字（`oc_base_0` / `oc_subj_0`）—— 只改字符串，不动代码段；
2. 在**同一个进程**里依次加载并执行两段；
3. 跑完用 `dladdr()` 反查两段**真正被加载**的文件路径；
   **若两者相同 → 判 P0，直接中止**，绝不产出「全绿」的假结果。

> 副本只落在临时目录，不回写 venv、不入库（`AGENTS.md` §7.2）。

### 5.1 改名副本必须是**自洽集合**（`DT_NEEDED` 修补）

> 产出方：**SA-0014**（E4 续作 · T-m2-real-libs）。这一节记录一个**只有在
> cuBLAS 上才暴露**的坑，以及修补机制。

上面的「改名」只做了 `DT_SONAME` 一件事。**只改 `DT_SONAME` 是不够的。**

官方库之间存在依赖（实测，CUDA 13.0 / pip 落位）：

```text
libcublas.so.13    NEEDED → libcublasLt.so.13
libcusolver.so.12  NEEDED → {libcusparse.so.12, libcublas.so.13,
                             libcublasLt.so.13}
```

改名副本的 `DT_NEEDED` 若仍写着**原名**，动态链接器就会在搜索路径里找到
**原版**并把它拉进进程 —— 于是进程里同时存在：

| 对象 | soname | 导出符号 |
| --- | --- | --- |
| 原版 `libcublasLt.so.13`（PM 实测：来自 **apt 路径** `/usr/local/cuda/...`） | `libcublasLt.so.13` | `cublasLtMatmul` … |
| 我们的改名副本 | `libcuBLt.so.13` | `cublasLtMatmul` … |

两者**符号名完全相同、代码不同**。框架一旦解析到原版那份，差分测试就变成
「官方 vs 官方」→ **永远全绿**（假绿，正是 `AGENTS.md` §5.3 / ADR-001 §3.1
警告的场景）。而且 cuBLASLt 有 541 MB，内存直接翻倍。

#### 修补机制

`tools/forward/prepare_real_libs.py` 对每个副本做**两件事**：

1. 改 `DT_SONAME` → 唯一的新名字（`libcublas.so.13` → `libcuBL.so.13`）；
2. 把 `DT_NEEDED` 里指向**同一批可替换库**的条目改成
   **对应副本的新 soname**（`libcublasLt.so.13` → `libcuBLt.so.13`）。

第 2 步的映射是**自动推导**的（`plan_library_set()`）：凡是指向「本轮同一批
可替换库」的 `DT_NEEDED` 条目一律改写。**不硬编码任何一对一的映射表** ——
加库、改库都不需要改脚本。

链接器按**文件名**在搜索路径里找依赖，所以每个副本旁还放一个符号链接：

```text
<out-dir>/libcublas.so.13.real          ← 副本本体（文件）
<out-dir>/libcuBL.so.13   → libcublas.so.13.real     ← 新 soname 同名链接
<out-dir>/libcuBLt.so.13  → libcublasLt.so.13.real    ← 新 soname 同名链接
```

副本的 `DT_RUNPATH` 是 `$ORIGIN`（= 副本所在目录），于是 `NEEDED libcuBLt.so.13`
被解析到 `<out-dir>/libcuBLt.so.13` → 我们的副本。新 soname **全局唯一**
（系统上不存在同名文件），因此**不可能**误命中原版。

#### 三个必须记住的坑

| # | 坑 | 后果 | 本仓库的处理 |
| --- | --- | --- | --- |
| 1 | **缩短 ELF 字符串必须用 NUL 补齐到原槽位长度**，不能直接缩短 | 直接缩短会让 `DT_STRTAB` 里后续字节**整体前移** → 文件结构损坏 → `readelf` 报 `Reading N bytes extends past end of file` → `dlopen` 时**段错误** | `elf_soname.py::_write_strtab_string()` **等长写入**：`新串 + NUL × (原长度 − 新串长度)` |
| 2 | **`DT_STRTAB` 不重定位** | 新串长度必须 **≤** 原串长度 | 长度检查在 `elf_soname.py` 里，**超长明确报错**，**绝不静默截断**（截断会产生「看起来改了、其实可能撞名」的名字，比不改更危险） |
| 3 | 官方原件**只读** | 改坏了就再也拿不到干净的基线 | 全流程只 `shutil.copyfile` + 改副本；副本长度与原件**逐字节一致**（已验证） |

#### 还有一个容易漏的：pip / apt 两份构建

副本的 `$ORIGIN` 指向改名区，而原件的 `$ORIGIN` 指向 pip 落位目录。改名区里
没有原件的同级依赖，链接器就会退到 `ld.so.cache` → 拿到 **apt 那份**。

实测（CUDA 13.0）：

| 文件 | 大小 | build-id |
| --- | --- | --- |
| pip `libnvJitLink.so.13` | 103,602,848 B | `1c916549…` |
| apt `libnvJitLink.so.13` | 98,806,736 B | `157d67e6…` |

**版本号都是 13.0.88，但是两个不同的构建。** 差分测试的「基线」与「被测」必须
加载**同一批**依赖文件，否则两边的差异里会掺进「换了一份 nvJitLink 构建」
这种与被测对象无关的噪声。

因此 `prepare_real_libs.py` 还会把**原件同目录里的非替换依赖**符号链接进改名区
（`--no-sibling-links` 可关），让副本的 `$ORIGIN` 解析到与原件**完全相同**的
那个文件。

#### 自洽性验证（有判别力，不是橡皮图章）

```bash
python3 tools/forward/prepare_real_libs.py --out-dir <改名区> --verify
python3 tools/forward/prepare_real_libs.py --verify-only --out-dir <改名区>
```

验证内容：`readelf -d` 无错 → `dlopen` 成功 → **`dlinfo(RTLD_DI_LINKMAP)` 遍历
进程里已加载的对象** → 任何 basename 等于被替换库**原名**的对象出现即判失败
（副本叫 `<soname>.real`、链接叫 `<新 soname>`，所以 basename 恰是原名
= 原版进了进程）→ `dlsym` 抽查公开符号并用 `dladdr` 反查归属。

**判别力已实测**：把 `DT_NEEDED` 改回原名（`--no-patch-needed`）后重跑，
验证会明确报出

```text
dlopen 之后进程里出现了**原版** libcublasLt.so.13
（路径 /usr/local/cuda/targets/x86_64-linux/lib/libcublasLt.so.13）
```

—— 与 PM 实测到的现象完全一致。

---

## 6. 判定规则（全部来自 `tolerance.json`）

| kind | 规则 | 说明 |
| --- | --- | --- |
| `error_code` | **完全一致** | 比较器会硬校验配置的 mode 必须是 `exact`；把错误码改成带容差 → 直接报错退出 |
| `numeric` | `\|subject-baseline\| <= atol + rtol*\|baseline\|` | 数值比较走容差，不追 bitwise |
| `bytes` | sha256 完全一致 | **仅用于「纯数据搬运」用例**（memcpy 往返）；搬运不含算术 |
| `string` | 逐字符一致 | 设备名、错误名/描述 |
| `informational` | 只记录不判定 | 如 event 计时（性能是 M6 的独立议题） |

容差解析顺序：**符号 → 库 → defaults → rules**。键名沿用
`manifest.lock` 的 `replaceable_lib_sonames`，逐符号给容差。

除了「被测 vs 基线」，比较器还做两项**自检**：

* **官方基线自检**：基线侧主检查项 `rc` 必须等于用例目录里的 `expect_error_code` ——
  基线自己都不符合文档 → 判 FAIL（说明目录已过期）；
* **对象互异自检**：两段的 `dladdr_fname` 必须不同。

### 6.1 容差与 `coverage.csv` 的关系

`tolerance.json` 是容差的**唯一来源**（`AGENTS.md` §9.2「不允许测试与矩阵漂移」）。
`coverage.csv` 的 `tolerance` 字段应当由 PM 从本文件取值
（E4 不写 `coverage.csv` —— 那是 PM 的白名单，`AGENTS.md` §1.5 第 9 步）。
本文件末尾的 `coverage` 段落已经给出了 `libcudart.so.13` 的建议取值。

### 6.2 模型级容差档位（`models` 段）

PM 决策 **Option ①**：模型级档位必须落在**这一份**文件里，
否则会出现「E5 规格文件一份 + E4 容差文件一份」两份真相，违反 `AGENTS.md` §9.2。

```json
"models": {
  "resnet50_imagenet1k_v1": {
    "logits":     { "rtol": 1e-5, "atol": 1e-3 },
    "features":   { "rtol": 1e-5, "atol": 1e-5 },
    "top1_class": { "exact": true },
    "top5_prob":  { "rtol": 1e-3, "atol": 1e-4 },
    "artifacts_index": { "logits": "numeric", "…": "…" },
    "numeric_rule": "abs<=atol+rtol*|reference|  （与 rules.numeric.mode 逐字一致）",
    "official_rerun": { "rtol": 0.0, "atol": 0.0, "exact": true },
    "derivation": { "source": "tests/models/resnet50_imagenet1k_v1.json",
                    "key": "tolerance.derivation" }
  }
}
```

语义：

| 要素 | 表达方式 |
| --- | --- |
| ① 模型级档位 | `models.<model_id>` 段 |
| ② 官方 ↔ 官方 复跑要求逐位一致 | `official_rerun: {rtol: 0, atol: 0, exact: true}` |
| ③ 各项 artifact 各自的容差 | 模型条目的**顶层键** = artifact 名 |
| ④ 推导依据的指向 | `derivation.source` + `derivation.key` → E5 规格文件里真实存在的键 |

> **推导只引用、不复制**：E5 的 `tolerance.derivation` 是推导原文；本文件只存指针。
> 若两者不一致 → **报告给 PM**（E4 不改 `tests/models/`，那是 E5 的白名单）。
> `selftest_compare.py` 会在每次运行时自动做这项交叉核对。

**数值规则与 `rules.numeric` 完全一致**（`abs<=atol+rtol*|reference|`）—— 不另起一套。
`{"exact": true}` 表示离散结果（类别判定）逐位一致，不设容差。

#### ⚠️ 为什么 artifact 必须是「模型条目的顶层键」

E5 的 `run_baseline.py::resolve_tolerance` 这样合并（**只读导入验证过**）：

```python
values = dict(spec.get("tolerance", {}).get("default", {}))   # E5 规格里的默认值
if isinstance(model_entry, dict):
    values.update(model_entry)                                    # ← 顶层键覆盖
```

因此 artifact 的档位**必须放在模型条目的顶层**，E5 才能自动优先采用本段。
若把 artifact 收进 `artifacts` 子对象，E5 会**静默退回它自己规格里的默认值** ——
数字恰好相同，所以**看不出任何异常**，但「两份真相」又回来了。
比较器本身两种形态都支持（平铺形态是规范形态，嵌套形态向前兼容）。

**已验证**：E5 的 `--check` 复跑后，其报告里
`tolerance_source` = 本文件的绝对路径，且 `tolerance_resolved.values` 里出现了
只有本文件才有的键（`artifacts_index` / `numeric_rule` / `official_rerun` / `derivation`）
→ 证明 `models` 段确实被合并进去，**E5 一行代码都没改**。

---

## 7. 替换 / 还原工具（`lib/replace_libs.py`）

```bash
# 备份（目录清单 + 每个文件的 sha256）
replace_libs.py --allow-root <site-packages> backup --libfile <abs> [...] --out <dir>
# 替换（用被测库覆盖原 soname）
replace_libs.py --allow-root <site-packages> replace --backup <dir> --source-dir <被测库目录>
# 还原
replace_libs.py --allow-root <site-packages> restore --backup <dir>
# 校验还原：文件存在 + sha256 匹配 + 可 dlopen
replace_libs.py --allow-root <site-packages> verify --backup <dir>
# 故意失败演练
replace_libs.py --allow-root <site-packages> drill --sandbox <dir> --lib <官方库>
```

### 7.1 硬红线（**不是警告，是直接失败**）

| # | 红线 | 实现 |
| --- | --- | --- |
| R1 | 绝不触碰 `/usr/lib/wsl/`（WSL loader + 真实 Driver API + PTX JIT + GSP 固件） | 禁止前缀 |
| R2 | 绝不触碰 `/usr/local/cuda*`（apt 落位，含 `compat/` 与 `stubs/`） | 禁止前缀 |
| R3 | 绝不触碰 `/usr/lib64/`、`/lib/x86_64-linux-gnu/` | 禁止前缀 |
| R4 | 路径含 `compat/` 或 `stubs/` 段 → 拒绝 | 禁止段名 |
| R5 | 目标必须落在 `--allow-root` 之内 | 白名单根 |
| R6 | 替换只发生在专用 venv；`opencuda-venv` 被显式拒绝 | `run.sh` 前置检查 |

### 7.2 还原校验 = 三件事

1. **文件存在**；
2. **sha256 与备份清单匹配**；
3. **能被 `dlopen`**（在子进程里做 —— 崩了也不拖垮工具）。

任一不过 → 打 P0 横幅 → `run.sh` **立即停止后续测试**并以退出码 6 结束。

### 7.3 演练模式（故意失败）

`drill` 子命令注入三种故障，确认工具**能检出并告警**，而不是静默通过：

| 故障 | 注入方式 | 靠哪一层检出 |
| --- | --- | --- |
| **F1** 还原后文件被静默篡改 | 追加 16 字节 | sha256 比对 |
| **F2** 还原后文件丢失 | 删除文件 | 文件存在性检查 |
| **F3** sha256 一致但不是共享对象 | 用 `/bin/true` 顶替 | **只有 dlopen 检查能抓到** |

F3 是专门为「dlopen 检查形同虚设」设计的。

> **退出码语义（重要）**：演练在**成功检出**注入故障时**以非 0 退出（3）**。
> 3 = 「检出成功」，4 = 「没能检出 → 工具不可信」。
> `run.sh` 把 3 当作成功、4 当作致命错误。

---

## 8. 用例覆盖（`cases/cudart_cases.json`，17 个用例）

| 类别 | 用例 |
| --- | --- |
| **数值（带容差）** | `runtime.version` `runtime.driver_version` `device.count` `device.properties` `device.attributes` `mem.malloc_memset_copy` `mem.roundtrip_f32` `mem.async_stream_copy` `stream.event_timing` `mem.malloc_zero_size` |
| **错误码（完全一致）** | 全部用例的 `rc` 检查项 |
| **失败用例** | `err.malloc_oversized` `err.set_invalid_device` `err.memcpy_invalid_direction` `err.memcpy_null_pointer` `err.last_error_propagation` `err.device_sync_after_invalid_device` |
| **字符串** | `device.properties`（设备名）`err.error_name_and_string`（错误名/描述） |
| **字节缓冲** | `mem.malloc_memset_copy` `mem.roundtrip_f32` `mem.async_stream_copy` |

### 8.1 两条**反直觉**的官方实测行为（用例目录已按实测记录）

* `cudaMalloc(&p, 0)` —— 官方 CUDA 13.0 **返回 `cudaSuccess`**，不是报错；
* `cudaSetDevice(9999)` 失败后**当前设备不变**，随后的 `cudaDeviceSynchronize()`
  仍然返回成功。

> 这两处最容易「按直觉」写错。行为以官方**实测**为准，不以直觉为准
> （`AGENTS.md` §6.1 第 5 条）。

### 8.2 ABI 常量与其实测方式

`probe_cudart.py` 里的 `struct cudaDeviceProp` 字段偏移来自**官方公开头文件**
（`/usr/local/cuda-13.0/include/driver_types.h`），偏移值由
`gcc -I/usr/local/cuda-13.0/include` + `offsetof()` 实测：

```text
sizeof(struct cudaDeviceProp) = 1008
name=0  totalGlobalMem=288  major=360  minor=364  multiProcessorCount=384
```

探针**不复制结构体定义**，而是用官方头文件实测出的偏移直接读字节 ——
结构体布局若变化，`major/minor/name` 的数值差异会立刻被差分抓到。

---

## 9. M0 自检模式

目前 `src/` 还没有本实现产物，所以 `run.sh` 会：

```text
[WARN] 没有找到本实现的 libcudart.so.13（~/opencuda-build/lib）
      → 进入 M0 自检模式：用官方库的字节副本当被测，跑通整条流水线
```

**这不是空跑**：备份 / 替换 / 还原 / 校验 / 同进程双对象隔离 / 逐项比对
全部真实执行。M1 的实现产物放好后，把 `OPENCUDA_IMPL_LIB_DIR` 指过去即可，
无需改动任何代码。

---

## 10. 已知限制

| # | 限制 | 影响 / 规避 |
| --- | --- | --- |
| 1 | 只覆盖 `libcudart` | `AGENTS.md` §1.13 的 M0 验收条件是「至少一个 libcudart 符号」；**cuBLAS（§14–§17）与 cuDNN（§18）已分别覆盖** |
| 2 | 探针用 `ctypes` 调 API，不含自编译 `.cu` kernel | M2 起需要加 kernel 级差分；届时用 `nvcc -cudart shared` 编译探针（**默认静态链接 cudart，必须显式加 `-cudart shared`**） |
| 3 | 数值容差是**按符号**给的粗粒度值 | M2 的 GEMM 需按 dtype/shape 细分（`AGENTS.md` §11.3：误差随规模放大） |
| 4 | 字节比对用 sha256（精确） | 仅限纯搬运用例；**计算结果**一律走数值容差（`AGENTS.md` §7.3 禁止把 bitwise 一致当验收标准） |
| 5 | 备份 14 个库约 1.9 GB | 工作目录必须放 ext4（默认 `/tmp`），不要放 `/mnt/*` |
| 6 | `manifest.lock` 的 `libnvtx.so.13` 在 pip 落位不存在 | `locate_libs.py` 显式报告；**归属 E1**，本框架不修改该文件 |
| 7 | 仓库在 Windows 盘，git 不记录可执行位 | `run.sh` 在 WSL 侧实际可执行（`/mnt/d` 挂载权限为 0777）；若 PM 需要 git 记录该位，请 `git update-index --chmod=+x tests/differential/run.sh` |
| 8 | 改名副本的**替换集合**由 `tools/forward/prepare_real_libs.py` 的 `_NEW_SONAMES` 表决定，与 `docs/versions/manifest.lock` 的 `replaceable_lib_sonames` **不是同一份**（前者含 `libcusolver.so.12`、后者含 `libcusparseLt.so.0`） | 归属 PM / E1；机制本身是通用的，往表里加一行即可自动纳入（§5.1） |
| 18 | **cuDNN 的隔离单元是「壳」而不是整个库**：官方 `libcudnn.so.9` 只是 129 KB 的调度壳，算子在 **9 个子库**里（运行时 dlopen）→ 差分判据只查壳，子库**必须**在进程里 | 见 §18.2；判据把「壳」与「子库」分开，否则会误判 |

---

## 11. 与其他 Agent 的接口

| 对方 | 本框架提供 / 需要 |
| --- | --- |
| **PM** | `tests/differential/run.sh`（退出码即判定）；替换/还原由本框架自带工具完成，PM 只需串行调度 |
| **构建 Agent** | 产物落点 `~/opencuda-build/lib`（或 `OPENCUDA_IMPL_LIB_DIR`）；必须是**同名同 soname** 的 `.so` |
| **E3** | 只读 `opencuda-venv`；本框架绝不写入那里 |
| **E5** | 只读 `opencuda-venv`；本框架绝不写入那里 |
| **E1** | `manifest.lock` 的 `replaceable_lib_sonames` 有 1 条与磁盘不符（见 §2），归属 E1 修正 |
| **E5** | **只读消费**本文件的 `models` 段（模型级容差档位）；E5 的 `--check` 已验证会自动优先采用（见 §6.2） |
| **M3 实现方** | cuDNN 差分的**判据**在 `cases/cudnn_cases.json`（用例 id / 符号 / 期望错误码 / 检查项清单）→ 实现 `src/libcudart/cudnn/**` 时**照着它对齐行为**；数值容差取 `tolerance.json` 的 `libraries.libcudnn.so.9`（rtol=1e-5, atol=1e-5） |

---

## 12. E4 的交付说明（`AGENTS.md` §1.7 模板）

```text
改了什么：
  tests/differential/run.sh              差分测试入口（接口契约与 run_all.sh 一致）
  tests/differential/tolerance.json      容差 SSOT：逐库逐符号 + models 模型级档位
  tests/differential/cases/cudart_cases.json  用例目录（SSOT）
  tests/differential/lib/probe_cudart.py      libcudart 探针
  tests/differential/lib/compare.py           比较器（含 models 段查找路径）
  tests/differential/lib/selftest_compare.py  比较器自检（含模型级档位交叉核对）
  tests/differential/lib/diff_driver.py       同进程双段驱动器
  tests/differential/lib/replace_libs.py      替换/还原/校验工具 + 故意失败演练
  tests/differential/lib/locate_libs.py        可替换面解析
  tests/differential/lib/elf_soname.py         DT_SONAME 隔离（同进程双对象）
  tests/differential/README.md  .gitignore

为什么这么改：
  - AGENTS.md §9.2 要求差分测试的容差有唯一来源、错误码完全一致、必须含失败用例；
    §1.8 要求替换/还原有备份、finally 语义、三重校验，失败即 P0。
  - PM 决策 Option ①：模型级容差档位必须落在 E4 的 tolerance.json，
    否则与 E5 的规格文件构成「两份容差真相」。

与官方的行为差异：
  - 框架本身不实现任何 CUDA API，因此**没有**与官方的行为差异可言。
  - 但记录了两处**反直觉的官方实测行为**（用例目录已按实测写死，不按直觉）：
      · cudaMalloc(&p, 0) 在 CUDA 13.0 返回 cudaSuccess（不是报错）
      · cudaSetDevice(9999) 失败后当前设备不变，随后的 cudaDeviceSynchronize 仍成功

已知限制：
  - 只覆盖 libcudart（M0 验收条件：至少一个 libcudart 符号）；
  - 无本实现产物时进入 M0 自检模式（用官方库的字节副本当被测，流水线全真跑但结果必然一致）；
  - manifest.lock 的 libnvtx.so.13 在 pip 落位不存在（归属 E1）；
  - 仓库在 Windows 盘，git 不记录可执行位（run.sh 在 WSL 侧实际可执行）；
  - 模型级用例（logits/features/top1/top5）目前只有**机制**与**自检**，
    真实模型级差分要等 M1 有本实现产物后接线。

请求 PM 验证：
  1. tests/differential/run.sh 存在、可执行、bash -n 通过；跑一次产出
     out/results.tsv（每条用例一行）+ out/summary.json + out/summary.md，退出码 0。
  2. tolerance.json 被测试代码实际引用（compare.py 的 _resolve_tolerance）。
  3. 覆盖：数值带容差 / 错误码完全一致 / 6 个失败用例 / 17 个 libcudart 符号用例。
  4. 替换-还原演练后，opencuda-venv-diff 里的官方 .so 校验和与替换前完全一致（可独立复核）。
  5. 「故意失败」演练以非 0 退出（3 = 检出成功，4 = 没检出 = 工具坏了）。
  6. opencuda-venv（E3/E5 在用）的校验和未变（我已核对：50 个文件、0 差异）。
  7. models 段：E5 的 --check 报告里 tolerance_source 指向本文件，
     且 tolerance_resolved.values 含只有本文件才有的键 → E5 已自动采用。
```

---

## 13. SA-0014 续作的交付说明（`T-m2-real-libs` · E4 延续）

```text
改了什么：
  tests/differential/lib/elf_soname.py
      新增 read_needed() / read_runpath() / patch_needed() / patch_copy()
      重构 patch_soname() 为 patch_copy() 的薄封装（签名与语义不变）
      新增 _write_strtab_string()：等长写入（缩短时 NUL 补齐）、超长报错
  tools/forward/prepare_real_libs.py
      两阶段：先「计划」（本轮哪些库、新 soname、NEEDED 怎么改），再「改写」
      DT_NEEDED 自动改写（plan_library_set()，不硬编码映射表）
      每个副本旁建「新 soname 同名」符号链接（链接器按文件名找依赖）
      原件同目录的非替换依赖符号链接进改名区（--no-sibling-links 可关）
      --verify / --verify-only：自洽性验证（readelf + dlopen + dlinfo + dladdr）
      --no-patch-needed：退回旧行为（只改 DT_SONAME），用于验证判别力
      修掉一个旧 bug：--dry-run 会真的去复制文件（目录不存在就报错）
  tests/differential/README.md
      新增 §5.1「改名副本必须是自洽集合（DT_NEEDED 修补）」
      §3 目录结构、§10 已知限制同步更新

为什么这么改：
  - M2 的第一步是差分测试，而差分测试的前提是「副本集合自洽」：
    只改 DT_SONAME 会让原版 cuBLASLt 被拉进进程 → 进程里两份同名符号、
    不同代码 → 差分变成「官方 vs 官方」→ 永远全绿（假绿）。
  - AGENTS.md §5.3「改名而非覆盖」+「绝对路径加载」+ ADR-001 §3.1 的要求，
    在 cuBLAS 这种「库依赖库」的场景下必须再补一条「改 DT_NEEDED」。

与官方的行为差异：
  - 本框架不实现任何 CUDA API，因此没有与官方的行为差异可言。
  - 但有一处**必须让 PM 知道的环境差异**：改名副本的 $ORIGIN 指向改名区，
    原件同级依赖（实测 libnvJitLink.so.13）在改名区不存在 → 会退到 ld.so.cache
    拿到 **apt 那份**（与 pip 那份 build-id 不同、版本号却都是 13.0.88）。
    本次用「同级依赖符号链接」消除了它；若 PM 想把 nvJitLink 也纳入替换集合，
    在 _NEW_SONAMES 加一行即可（机制是通用的）。

已知限制：
  - 替换集合由 _NEW_SONAMES 表决定，与 manifest.lock 的 replaceable_lib_sonames
    不是同一份（前者有 libcusolver.so.12，后者有 libcusparseLt.so.0）→ 归属 PM / E1。
  - 符号链接是「改名区」与「pip 落位」之间的桥：pip 落位若被整体搬家，
    链接会失效（重跑 prepare_real_libs.py 即可重建）。
  - 只改 DT_STRTAB 里的字符串；不碰代码段、不碰任何其他偏移。
  - 校验手段是「动态段 + dlopen + 链接器实际解析结果」，不解析任何 NVIDIA 私有结构。

踩到了什么坑（后人必读）：
  - 缩短 ELF 字符串**必须用 NUL 补齐到原槽位长度**。直接缩短会让 DT_STRTAB 里
    后续字节整体前移 → 文件结构损坏 → readelf 报
    "Reading N bytes extends past end of file" → dlopen 时段错误。
  - DT_STRTAB 不重定位 → 新串长度必须 ≤ 原串长度；超长要明确报错，不静默截断。
  - 链接器按**文件名**找依赖（不是按 soname），所以改完 DT_NEEDED 还必须
    提供「新 soname 同名」的文件/链接，否则 dlopen 直接失败。
  - 判「原版有没有被拉进进程」要看 **basename**，不能比绝对路径：
    原版来自 apt 路径，与 pip 落位那份根本不是同一个文件。
  - ctypes 的 CDLL 句柄不是裸指针，要用 ctypes.c_void_p(handle._handle) 传给
    dlinfo；dlinfo/dladdr 必须显式声明 argtypes（64 位句柄否则被截断）。
  - CPython 的 ctypes 不一定暴露 RTLD_NOW/RTLD_LOCAL → 用 getattr 带默认值。

请求 PM 验证：
  1. python3 tools/forward/prepare_real_libs.py --out-dir /tmp/x --verify
     → 11 个副本全绿；--verify-only 复跑也绿。
  2. 独立复核（不依赖本脚本的验证器）：
     dlopen <改名区>/libcublas.so.13.real 后用 dlinfo(RTLD_DI_LINKMAP) 遍历，
     进程里**不应**出现任何 basename 为 libcublasLt.so.13 的对象。
  3. 反证：加 --no-patch-needed 重跑，验证器必须报出
     「dlopen 之后进程里出现了原版 libcublasLt.so.13（/usr/local/cuda/...）」。
  4. readelf -d 对所有副本无错；副本长度与原件一致；官方原件 sha256 全程未变。
  5. tests/differential/lib/selftest_compare.py 仍然全绿；
     diff_driver.py two-segment 仍然跑通（它用 patch_soname）。
  6. real_libs.manifest 格式未变（仍是 3 列），src/forward/forward_manifest.cc 照常解析。
```

---

## 14. cuBLAS / cuBLASLt 差分（M2 · `T-m2-cublas-diff` · SA-0015）

> 产出方：**SA-0015**（E4 续作 · 差分框架的维护者）。
> 产出物：`lib/probe_cublas.py`、`cases/cublas_cases.json`、
> `baselines/cublas_lt_heuristics.json`、`tolerance.json` 的 cuBLAS 段、
> `run.sh --target cublas`。

### 14.1 为什么先做差分，而不是先写 GEMM

`AGENTS.md` §4.4 的风险表写着：

> cuBLASLt heuristics | 行为逼近比「实现一个 GEMM」更难 | 先转发 + **差分记录 heuristics 选择结果**

官方 `cublasLtMatmulAlgoGetHeuristic` 返回的 `heuristicResultsArray` 是
**「按估计计算时间升序」**的算法列表（官方文档原文），**index 0 就是最快的那个**，
PyTorch 实际就取 index 0。也就是说：**官方在这批形状上选了什么，是行为的一部分**。
数值能对上但选算法对不上，将来自己实现 GEMM 时既没有对照、也无从诊断。

所以本轮先把官方的选择**抓下来存成基线资产**，再谈实现。

### 14.2 入口

```bash
# 跑 cuBLAS 差分（不替换任何官方 .so）
tests/differential/run.sh --target cublas

# 列出用例与代表性配置
tests/differential/run.sh --target cublas --list-cases

# 重新生成 heuristics 基线资产（官方侧）
python3 tests/differential/lib/probe_cublas.py baseline \
    --lib    <官方 libcublas.so.13 绝对路径> \
    --lt-lib <官方 libcublasLt.so.13 绝对路径> \
    --cases  tests/differential/cases/cublas_cases.json \
    --out    tests/differential/baselines/cublas_lt_heuristics.json
```

结果落在 `tests/differential/out/cublas/`（`results.tsv` / `summary.json` / `summary.md`），
**与 libcudart 的结果分开**，不动 M1 的流程。

### 14.3 覆盖了什么（42 个用例 / 15 个代表性配置）

| 组 | 用例 | 覆盖 |
| --- | --- | --- |
| 隔离 | `iso.symbol_ownership` | **符号归属反查**（见 §14.5） |
| 隔离 | `iso.lt_version` | cuBLASLt 版本（拿错库 = 版本漂移） |
| 经典 API | `cublas.handle` | `cublasCreate_v2` / `GetVersion_v2` / `Destroy_v2` |
| 经典 API | `cublas.sgemm_256` | `cublasSgemm_v2` 的数值差分 |
| 数值 | `gemm.<config>` ×15 | 同一 GEMM 的输出缓冲（sha256 记录）+ 主机端归约 |
| 数值 | `gemm.cpu_ref_check` | 与**主机 CPU 参考实现**逐元素比对（64³） |
| heuristics | `heur.<config>` ×15 | 返回的**每一个**算法的全部公开字段 + index 0 逐字段 |
| 失败 | `err.*` ×4 | 尺寸不符 / 空 handle → 官方实测错误码 |
| 边界 | `edge.*` ×5 | 官方**不报错**的反直觉输入（见 §14.6） |

代表性配置（`cases/cublas_cases.json` 的 `configs` 段，是探针与基线资产**共用**的 SSOT）：

| 配置 | 形状 | dtype | 布局 | 为什么选它 |
| --- | --- | --- | --- | --- |
| `mlp_fp32_4096` | 4096³ | fp32 | ROW | 三层 MLP 的最大矩阵，`nn.Linear` 主力形状 |
| `mlp_fp16_4096` | 4096³ | fp16 | ROW | 推理主流 dtype，走 Tensor Core 路径（algoId 与 fp32 不同） |
| `mlp_bf16_4096` | 4096³ | bf16 | ROW | 训练主流 dtype，与 fp16 不是同一族 kernel |
| `decode_fp16_m1` | 1×4096×4096 | fp16 | ROW | LLM 自回归解码每步一次 GEMV（极端 skinny） |
| `batch128_fp16` | 128×4096×4096 | fp16 | ROW | 小 batch 推理，split-K 策略与大 m 完全不同 |
| `small_odd_fp32` | 17³ | fp32 | ROW | 奇数尺寸 → 走 split-K / 通用 kernel |
| `odd_n33_k65_fp32` | 17×33×65 | fp32 | ROW | 三边都不对齐 → 暴露对齐相关的 heuristics 差异 |
| `colmajor_fp32_1024` | 1024³ | fp32 | **COL** | cuBLAS 传统列主序；经典 API 的约定 |
| `transA_fp32_1024` | 1024³ | fp32 | ROW, transA=T | `op(A)=Aᵀ`，权重以转置形式存放 |
| `transB_fp32_1024` | 1024³ | fp32 | ROW, transB=T | `op(B)=Bᵀ` |
| `gemv_fp32_4096x1` | 4096×1×4096 | fp32 | ROW | N=1 → 退化成 GEMV（与 m=1 是不同方向） |
| `ws0_fp32_1024` | 1024³ | fp32 | ROW, **workspace=0** | workspace 上限会**过滤掉** split-K 算法 → 结果列表直接变 |
| `compute16f_fp16_1024` | 1024³ | fp16 | ROW, **COMPUTE_16F** | 半精度累加器，数值容差必须比 fp32 宽 |
| `cpu_ref_64` | 64³ | fp32 | ROW | 小到可以在主机上算参考值 |
| `sgemm_256` | 256³ | fp32 | ROW | 经典 `cublasSgemm_v2` 用 |

### 14.4 heuristics 基线资产

`baselines/cublas_lt_heuristics.json` 是 M2 最重要的产出。对每个配置记录：

* shape / layout / dtype / compute type / **max_workspace_bytes**（会改变结果列表）；
* `cublasLtMatmulAlgoGetHeuristic` 返回的**每一个**算法的完整字段：
  `algoId` / `tile_id` / `splitk_num` / `reduction_scheme` / `cta_swizzling` /
  `custom_option` / `stages_id` / `inner_shape_id` / `cluster_shape_id` /
  `workspaceSize` / `state` / `wavesCount` / 64 字节不透明描述的 sha256；
* **`pytorch_selected`**：明确标出 PyTorch 实际会取的那个（index 0）；
* 官方侧 `cublasLtMatmul` 的**输出 sha256** 与 sum/mean/max_abs/l2。

> ⚠️ 公开头文件里 `cublasLtMatmulAlgo_t` 是**不透明**的（`uint64_t data[8]`），
> 所以 `tileRows/tileCols/tileK` 这类字段**取不到**；
> 官方公开途径是 `cublasLtMatmulAlgoConfigGetAttribute` 的
> `CUBLASLT_ALGO_CONFIG_*`（本基线用的就是它），
> 其中 tile 表现为**枚举 id**（`CUBLASLT_MATMUL_TILE_*`）而不是三个尺寸。

### 14.5 防假绿：符号归属反查（**本轮的核心防线**）

差分框架最危险的失效模式：「被测段其实又跑了一遍官方」→ 永远全绿。
本探针把「符号实际归属哪个文件」做成**检查项**：

| 检查项 | 含义 |
| --- | --- |
| `own_lt_matmul` | `cublasLtMatmul` 是不是本侧加载的那个 Lt 文件提供的 |
| `own_lt_heuristic` | `cublasLtMatmulAlgoGetHeuristic` 同上 |
| `own_lt_algo_cfg` | `cublasLtMatmulAlgoConfigGetAttribute` 同上 |
| `own_cublas_create` | `cublasCreate_v2` 是不是本侧加载的那个 cuBLAS 文件提供的 |
| `lt_bound_via_cublas` | **cuBLAS 侧触达的 cuBLASLt 实现是不是官方原件**（1 = 不是） |
| `official_leak_count` | 进程里混进的**官方原件**个数（必须为 0） |
| `isolation_problem_count` | 隔离问题数（0 = 完好） |

> ⚠️ **本节已被 §16 修订**：`lt_bound_via_cublas` 的判据在 **M2 多产物模式**
> 下被**绝对化**（不再是「归属本侧准备好的 Lt 文件」，而是「不是官方原件」）。
> 旧判据在桩拓扑下与真问题脱钩 —— 详见 §16.2。

**行为**（实测）：

* `--isolation-mode strict`（默认）：只要归属错位 → **拒绝产出结果**（退出码 2/5），
  绝不给出假绿；
* `--isolation-mode warn`：继续跑，但把归属写进检查项 —— 比较器会看到
  基线 1 vs 被测 0 → **判 FAIL**。

> 实测反证：把被测侧 cuBLAS 的 `DT_NEEDED` 改回原名（= SA-0014 修之前的形态），
> 它的跨库绑定立刻落到**原版 Lt** → strict 模式报
> 「cuBLAS → cuBLASLt 的跨库绑定指向 …/libcublasLt.so.13，不是本侧的 cuBLASLt 副本」
> 并拒绝产出；warn 模式下 `lt_bound_via_cublas = 0`、`isolation_problem_count = 1`。
>
> 该反证在 §16.5 用 `--fault-inject leaked-original-lt` **固化**为可复跑的脚本。

### 14.6 官方**反直觉**的实测行为（用例目录已按实测记录）

差分测试的价值就在这里 —— 行为以**官方实测**为准，不以直觉为准：

| 输入 | 官方实测 | 直觉会以为 |
| --- | --- | --- |
| `cublasLtMatrixLayoutCreate(rows=0)` | **SUCCESS(0)** | 报错 |
| `cublasLtMatrixLayoutCreate(ld < cols)` | **SUCCESS(0)**（不校验 ld） | 报错 |
| `cublasLtMatmulDescCreate(computeType=9999)` | **SUCCESS(0)**（建描述符时不校验枚举） | 报错 |
| `*SetAttribute(sizeInBytes 不匹配)` | `INVALID_VALUE(7)` | — |
| `cublasLtMatmul(NULL handle)` | `NOT_INITIALIZED(1)` | 段错误 |
| `cublasLtMatmulAlgoGetHeuristic`（形状不匹配） | **SUCCESS(0)**，且照样返回 7 个算法 | 报错 |
| `cublasLtMatmulDescDestroy(NULL)` | **SUCCESS(0)** | 报错 |
| `cublasLtMatmul(desc=NULL)` | **段错误**（进程直接挂） | 报错 |
| `cublasSgemm`（无 `_v2` 后缀的遗留符号） | **SUCCESS(0) 但结果全 0** | 正常计算 |

> ⚠️ 最后两条是**静默错误**，比崩溃更危险：
> 官方 cuBLASLt 在描述符为 NULL 时**段错误** → 差分用例**不能**包含它
> （否则整个进程挂掉，后面的用例全跑不了）；
> 而 `.so` 里那个**无后缀**的 `cublasSgemm` 遗留符号（CUDA 13.0 的
> `cublas_api.h` **只声明**了 `cublasSgemm_v2`）会返回成功但**结果全 0** ——
> 转发层若绑到它，框架会拿到一份「全零的 GEMM」而不报任何错。

### 14.7 数值判定：容差而不是 bitwise

`AGENTS.md` §7.3：「所有数值测试必须声明容差；**禁止**把 bitwise 一致当作验收标准」。
因此：

* 输出缓冲的 **sha256 只记录不判定**（`kind=informational`）；
* 判定走**按 dtype 分档的容差**（`tolerance.json` → `models.cublas_lt_gemm`）：
  fp32 `rtol=1e-5, atol=1e-4`；fp16 `rtol=1e-3, atol=1e-2`；bf16 `rtol=1e-2, atol=1e-1`；
* 但**同一段内跑两次必须逐位一致**（`rerun_identical`，要求完全相等）——
  这是「同一实现的确定性」，与 `models.resnet50` 的 `official_rerun` 同理，
  **不是**「计算结果的 bitwise 验收」。

实测：官方 GEMM 在同 shape 下**逐位可复现**（同进程两次、跨进程两次都一致，
连 64 字节不透明算法描述都一样）；64³ 的结果与主机 fp64 参考实现**完全相等**
（max abs diff = 0.0）。

### 14.8 环境与坑

* **cuBLASLt 需要 primary context**：用 `cuDevicePrimaryCtxRetain` + `cuCtxSetCurrent`；
  若用 `cuCtxCreate` 建普通上下文，`cublasLtCreate` 直接返回
  `CUBLAS_STATUS_ALLOC_FAILED(3)`（实测）。
* **CUDA 13 的驱动 API 要用 `_v2` 变体**：`cuMemAlloc_v2` / `cuMemFree_v2` /
  `cuMemcpyHtoD_v2` / `cuMemcpyDtoH_v2`；直接调同名导出的旧符号会**段错误**。
* **不重定位 `DT_STRTAB`**：新名字长度必须 ≤ 原名。
* **符号版本**：`libcublas.so.13` 与 `libcublasLt.so.13` 的 `.dynstr` 里
  `"libcublasLt.so.13"` **各只出现一次**，却同时充当 SONAME / NEEDED /
  VERDEF / VERNEED 的名字 → 只改 SONAME 会改坏版本定义名 →
  **库直接加载失败**（`version '…' not found`）。
  必须**成对**改（子库 SONAME + 父库 NEEDED），且用**同一个**新名字。
  底层的等长写入由共享实现 `elf_soname.patch_copy()`（SA-0014）保证。

---

## 15. 多产物布局（M2 · `T-m2-multi-product` · SA-0017）

> 产出方：**SA-0017**（构建 / 打包 Agent）。
> 本节只描述**产物布局**对差分框架的影响；框架本身的机制（替换 / 还原 /
> 同进程双段隔离）一个字都没改。

### 15.1 三个产物，不再是一个

M1 阶段本项目只产出一个 `libcudart.so.13`。M2 起，框架的动态段要求**三个**
独立产物（实测，CUDA 13.0 / PyTorch 2.14.1+cu130 的 `libtorch_cuda.so`）：

```text
NEEDED   libcudart.so.13 · libcublas.so.13 · libcublasLt.so.13
VERNEED  libcudart.so.13(v15) · libcublasLt.so.13(v14) · libcublas.so.13(v3)
```

**为什么必须是三个 .so，而不是一个 .so 导出全部符号**：

框架对 cuBLASLt 的引用是**版本化**的 —— `cublasLtMatmul@libcublasLt.so.13`。
版本化引用要求提供方的**版本节点名**与引用方**逐字一致**。一个 `.so` 只能有
**一个**同名版本节点；节点若叫 `libcudart.so.13`，框架的
`cublasLtMatmul@libcublasLt.so.13` 就会直接 `symbol lookup error`。

### 15.2 产物的导出规则（**互不重叠**）

| 产物 | 源 | 版本脚本的 `global` 列表 | 版本节点 |
| --- | --- | --- | --- |
| `libcudart.so.13` | `src/libcudart/**`（除 cuBLAS 两目录） | `cuda*` `__cuda*` `opencuda_*` | `libcudart.so.13` |
| `libcublas.so.13` | `src/libcudart/cublas/**` | `cublas[!L]*` `cublasL[!t]*` `opencuda_*` | `libcublas.so.13` |
| `libcublasLt.so.13` | `src/libcudart/cublaslt/**` | `cublasLt*` `opencuda_*` | `libcublasLt.so.13` |

⚠️ **libcublas 的 `global` 列表不能只写 `cublas*`** —— 那会**同时**匹配
`cublasLt*` → 两个产物的导出符号集重叠 → 框架解析
`cublasLtMatmul@libcublasLt.so.13` 时可能命中错的那个。

官方两个 cuBLAS 库的导出集本来就**完全不重叠**（实测）：

| 官方库 | 导出符号数 | 其中 `cublasLt*` 前缀 |
| --- | --- | --- |
| `libcublas.so.13` | 756 | **0** |
| `libcublasLt.so.13` | 184 | **184**（全部） |

我们按同样的前缀切分，就与官方一致。GNU ld 的版本脚本 glob 支持**字符类**
（实测构建通过），所以 `cublas[!L]*` + `cublasL[!t]*` 两段合起来
**一个不多一个不少**地覆盖官方 libcublas 的 756 个符号。

> ⚠️ **不能**写成 `global: cublas*;` + `local: cublasLt*;` ——
> 实测 GNU ld 里 `global:` 优先于后面的 `local:`（同一节点内先匹配 global 的
> 即为 global），`local:` **减不掉**东西。

### 15.3 对差分框架的影响：替换流程**零**，隔离判据**一处**

| 框架机制 | 是否受影响 | 原因 |
| --- | --- | --- |
| 替换 / 还原 / 三重校验 | **否** | `replace_libs.py` 按**文件名**逐个替换，本实现侧三个文件各换各的 |
| 同进程双段隔离 | **否** | `diff_driver.py` 用 `elf_soname.patch_soname()` 给**副本**改唯一 soname，与产物数量无关 |
| `probe_cudart.py` | **否** | 探针按**绝对路径**加载指定的那一份库 |
| `probe_cublas.py` | **是** | 探针的**隔离判据**原来用「相对本侧的代理指标」，在桩拓扑下失效 → **必须绝对化**（见 §16） |
| 产物目录 `OPENCUDA_IMPL_LIB_DIR` | **是** | 现在必须同时放**三个**产物，见下 |

**要改的是两处**：

1. **产物目录里放什么**：`build.sh` 把三个产物摆到
   `$BUILD_DIR/lib/`（差分框架的默认 `OPENCUDA_IMPL_LIB_DIR`）：

```text
~/opencuda-build/lib/
├── libcudart.so.13
├── libcublas.so.13
└── libcublasLt.so.13
```

2. **隔离判据**：`probe_cublas.py` 的「cuBLAS → cuBLASLt 绑定」判据必须从
   「相对本侧的代理指标」改成**绝对判据**（§16）—— 否则用本实现当被测侧时
   会误判 P0（SA-0018 修的就是这个）。

`replace_libs.py` 的 `replace --source-dir <dir>` 会把该目录下的每个文件
按**同名**覆盖到 pip 落位 → 三个产物各就各位，**替换 / 还原流程无需改代码**。

### 15.4 改名副本：**三个必须一起造**

§5.1 的「改名副本必须自洽集合」在三个产物下**更强**：

* 官方 `libcublas.so.13` **NEEDED** `libcublasLt.so.13`；
* 若**分开**造副本，`libcuBL.so.13.real` 的 NEEDED 仍写着原名 →
  动态链接器把**原版** Lt 拉进进程 → 进程里两份 Lt 实现、符号名相同代码不同
  → 差分变成「官方 vs 官方」→ **永远全绿**（假绿）。

所以 `build.sh` / `scripts/integration.sh` 都是**一次调用、三个 `--lib`**：

```bash
python3 tools/forward/prepare_real_libs.py \
  --lib <官方 libcudart.so.13>   --new-soname libcuRT.so.13 \
  --lib <官方 libcublas.so.13>   --new-soname libcuBL.so.13 \
  --lib <官方 libcublasLt.so.13> --new-soname libcuBLt.so.13 \
  --out-dir <改名区> --verify
```

`plan_library_set()` 据**本轮处理的库集合**自动推导 NEEDED 改写表，
实测结果：`libcublas.so.13.real` 的 NEEDED 变成 `libcuBLt.so.13` ✓。

> ⚠️ **官方 cuBLASLt 有 541 MB**（实测）→ 每轮重拷一次要几十秒。
> 改名副本是官方原件的**确定性改写**，原件没变 → 副本也不用变。
> `build.sh` 默认**复用**已有的（`OPENCUDA_REPREPARE_REAL=1` 可强制重做）。

### 15.5 本节新增的已知限制

| # | 限制 | 影响 / 规避 |
| --- | --- | --- |
| 9 | 三个产物各自带**一份**转发层核心（`opencuda_core` 是 OBJECT 库，被三个目标各链接一份） | 每个产物有自己的一份**调用计数表**与**符号缓存** → 「转发层即探针」（`AGENTS.md` §6.2）的计数**按库分开**。这反而更清楚（能直接看出哪个库的转发层被调用得多），但跨库的聚合统计需要 PM 侧把三份加起来 |
| 10 | `cudaGL*` / `cudaEGL*` 两个系列**没有兜底桩** | 生成器要扫 `cuda_gl_interop.h` / `cuda_egl_interop.h`，而它们 `#include <GL/gl.h>` / `<EGL/egl.h>`，WSL 里没装 OpenGL / EGL 开发头 → 预处理器报 `No such file or directory` → 生成器**优雅跳过**该头文件。后果：框架若用到这两个系列 → 链接失败。修法是装 `libgl-dev` / `libegl-dev`（环境变更，需 PM 授权） |
| 11 | cuBLAS 的**经典 API**（`cublasCaxpy` / `cublasCgemm` 这类 `complex` 家族）在生成器里被跳过（无公开声明） | 实测框架 `libtorch_cuda.so` 的 UND 符号里**一个都没有**用到它们 → 对框架无影响。但它们**不在**我们的导出集里 → 直接调用这些 API 的用户代码会链接失败（属 M2 后续，不在本轮范围） |

### 15.6 框架需要符号的核对结论（实测）

SA-0017 交付前做了一次**独立核对**（不依赖框架的自述）：

```text
框架 UND 的 cuda*/cublas*/__cuda* 符号（去重）    : 156 个
  其中 cublasLt*                                   : 16 个
  其中 cublas*（非 Lt）                            : 55 个
  其中 cuda*                                       : 76 个（另 9 个 __cuda*）

我们三个产物里**缺**的框架需要符号              : 0 个
  cublasLt* 落在 libcublasLt.so.13 里却不在的     : 0 个
  cublas*（非 Lt）落在 libcublas.so.13 里却不在的 : 0 个
```

---

## 16. 隔离判据的**绝对化**（SA-0018 · `T-fix-isolation-model` · E4 续作）

> 产出方：**SA-0018**（E4 续作 · T-fix-isolation-model）。
> 本节记录：M2 多产物落地后，探针的隔离判据为什么必须改、改成什么、
> 以及**怎么证明改完的检查仍有分辨力**（三条反证的实测输出）。

### 16.1 现象：多产物模式下误判 P0

M2 的三个产物落地后，把**本实现**当被测侧跑差分，探针立刻报 P0：

```text
[ OK ] 被测侧：…/cublas-subject/libcublas.so.13（kind=opencuda）
[FAIL] 隔离失效：两段可能加载到同一个对象，或「cuBLAS 与 cuBLASLt」漏到了别处的 Lt 实现
[FAIL] cuBLAS 两段差分运行失败（退出码 5）
```

而**同一个探针**在 M0 自检模式（被测侧 = 官方副本）下是 PASS 的。

### 16.2 根因：判据用的是**代理指标**，不是真问题

真问题只有一个：

> **基线侧与被测侧会不会落到同一个实现上？**

旧判据问的是另一个问题 ——「`dlsym(cuBLAS 句柄, "cublasLtMatmul")` 命中的那个 Lt，
是不是**本侧准备好的 Lt 文件**」。这是个**相对**判据（相对于本侧），
在两种拓扑下含义完全不同：

| 拓扑 | 被测侧的 `libcublas.so.13` | `dlsym(它, "cublasLtMatmul")` 命中谁 | 旧判据 |
| --- | --- | --- | --- |
| **M0 自检模式** | 官方 cuBLAS 的**副本** | 顺着它的 `DT_NEEDED` → **本侧准备好的 Lt 副本** | 成立 ✅ |
| **M2 多产物模式** | 本项目的**转发桩** | **解析不到**（桩不导出 Lt 符号、也不 `NEEDED` Lt） | 失效 ❌ → 误判 P0 |

> 实测（`nm -D --defined-only`）：本项目的 `libcublas.so.13` 导出 **0** 个
> `cublasLt*` 符号；转发层是按**绝对路径** `dlopen` 改名副本
> （`libcuBL.so.13` → `NEEDED libcuBLt.so.13`）来转发 Lt 调用的，
> 所以 `dlsym(cuBLAS 句柄, "cublasLtMatmul")` 什么也解析不到
> → 归属是 `None` → 旧判据判「不是本侧的 Lt 副本」→ P0。

**代理指标与真问题脱钩了**：桩拓扑下「本侧准备好的 Lt 文件」就是桩自己，
拿它当「隔离完好」的证据毫无意义。

### 16.3 新的（绝对）判据

判据全部改成**绝对**的 —— 不再问「相对本侧是什么」，只问「是不是官方原件」：

| # | 判据 | 问的问题 | 落地方式 |
| --- | --- | --- | --- |
| 1 | **归属自洽** | 被调用的符号落在本侧加载的文件里吗？ | `dladdr(dlsym(句柄, 符号))` == 本侧文件（原有 `own_*`） |
| 2 | **执行对象不是官方原件** | 本侧**真正执行**的实现是官方原件吗？ | 执行文件与「官方原件」的 **inode** 比对 + 文件名比对 |
| 3 | **进程无官方原件** | 进程里混进官方原件了吗？ | `dl_iterate_phdr` 枚举已加载对象 → 文件名撞上官方 soname **或** inode 等于官方原件 即判 FAIL |
| 4 | **Lt 绑定不落原版** | cuBLAS 侧触达的 Lt 是官方原件吗？ | M0 拓扑：绑定必须是本侧 Lt 副本；桩拓扑：退回判据 3 |
| 5 | **两侧对象互异** | 两侧落到同一个实现了吗？ | 跨侧比较用 **inode（dev/ino）** —— 硬链接也算同一个文件 |
| 6 | **两侧源文件不同** | 被测侧与基线侧指向同一个文件吗？ | 被测侧源文件与基线侧源文件的 inode 比对 |

判据 3 的「文件名撞上官方 soname」这一条是关键：**官方原件、以及任何「按官方
名字被加载器找到」的副本，文件名必然等于官方 soname**（加载器就是按这个名字
找库的）；而隔离后的副本一律带**唯一的新名字**（`oc_*` 隔离副本 /
`libcuBL*` 改名副本 / `*.real` 实体文件），绝不会撞上官方名字。
→ 「文件名撞上官方 soname」≡「官方原件被拉进进程」≡ 假绿风险。

**这道防线正是 SA-0017 踩过的坑**：改名副本必须**成套**准备 ——
若 `libcuBL.so.13` 的 `DT_NEEDED` 仍写原名 `libcublasLt.so.13`，
加载器就把**原版 Lt** 拉进进程 → 两份 Lt 实现 → 差分变成「官方 vs 官方」→
永远全绿（假绿）。

### 16.4 拓扑差异与「复查」

| 拓扑 | cuBLAS → Lt 的绑定方式 | 探针怎么判 |
| --- | --- | --- |
| M0 自检模式 | `DT_NEEDED` 直连本侧 Lt 副本 | 绑定归属必须是本侧 Lt 副本 |
| M2 多产物模式 | 转发层按**绝对路径** `dlopen` 改名副本 | 绑定解析不到 → 退回「进程里没有官方原件」 |

> ⚠️ **必须复查一次**：转发层是**懒加载** —— 改名副本是**跑用例的过程中**
> 才被 `dlopen` 的，官方原件可能**这时**才被拉进进程。
> 所以 `run_probe()` 在跑完用例后会**再查一次**隔离（`IsolationError` 的
> 「P0·复查」分支）。只查一次会漏掉新拓扑下最典型的那个洞。

### 16.5 三条反证（**检查没有被削弱**的证据）

探针新增 `--fault-inject`（**仅**用于反证，生产路径永远是 `none`）：

| 开关 | 故意弄坏什么 | 预期 |
| --- | --- | --- |
| `leaked-original-lt` | 被测侧副本的 `DT_NEEDED` **不改名** → 加载器按官方原名找库 → **官方原件 Lt** 进进程 | FAIL |
| `shared-soname` | 被测侧副本沿用**基线侧**的 soname → glibc 按 soname 去重 → 被测段其实还是基线段 | FAIL |

实测输出（CUDA 13.0 / `13_0` 分支 / 2026-12-02）：

```text
# 反证 A（M0 拓扑）：被测侧 DT_NEEDED 改回原版 → 原版 Lt 进进程 → FAIL
  [退出码 5]
  [probe] 隔离失效（P0）——差分结果会是假绿，拒绝产出结果：
    - 进程里出现了官方原件 …/iso/isolated/subj/libcublasLt.so.13（soname=libcublasLt.so.13）
      —— 隔离被打破：官方实现与被测实现会落到同一份代码上
    - cuBLAS → cuBLASLt 的绑定落在了本侧世界之外（归属=…/subj/libcublasLt.so.13，
      绑定方式=dlsym(cuBLAS)）（DT_NEEDED 未跟着改名 → 进程里存在两份 Lt 实现 → 假绿）

# 反证 A（新拓扑）：改名副本的 NEEDED 没跟着改名 → 原版 Lt 进进程 → FAIL
  故障版副本的 NEEDED： Shared library: [libcublasLt.so.13]      ← 没跟着改名
  [退出码 5]
  [probe] 隔离失效（P0·复查）——差分结果会是假绿，拒绝产出结果：
    - 进程里出现了官方原件 /tmp/oc-fault-real/libcublasLt.so.13（soname=libcublasLt.so.13）
      —— 隔离被打破：官方实现与被测实现会落到同一份代码上
    - cuBLAS → cuBLASLt 的绑定落在了本侧世界之外（归属=None，绑定方式=forward-stub）

# 反证 B：被测侧与基线侧指向同一个文件（硬链接）→ FAIL
    …/nvidia/cu13/lib/libcublas.so.13 dev=2112 ino=149949
    /tmp/oc-fault/b1/libcublas.so.13            dev=2112 ino=149949   ← 同一个 inode
  [退出码 5]
  !! P0：被测侧与基线侧指向同一个文件 —— 差分必然全绿（假绿）

# 反证 B'：被测侧副本沿用基线侧 soname（glibc 去重）→ FAIL
  [退出码 5]
  [probe] 隔离失效（P0）——差分结果会是假绿，拒绝产出结果：
    - cuBLAS → cuBLASLt 的绑定落在了本侧世界之外（归属=…/base/oc_lt_base，
      绑定方式=dlsym(cuBLAS)）

# 对照 C：M0 自检模式（被测侧 = 官方副本）→ PASS
  [退出码 0]
```

复跑方式（不依赖仓库里的任何脚本，全部是 `probe_cublas.py` 的既有参数）：

```bash
V=~/opencuda-venv-diff
CULIB=$V/lib/python3.12/site-packages/nvidia/cu13/lib
W=/tmp/oc-fault; mkdir -p $W/a0/subject
cp $CULIB/libcublas.so.13 $CULIB/libcublasLt.so.13 $W/a0/subject/
python3 tests/differential/lib/probe_cublas.py two-segment \
  --baseline-lib $CULIB/libcublas.so.13 --baseline-lt-lib $CULIB/libcublasLt.so.13 \
  --subject-lib $W/a0/subject/libcublas.so.13 \
  --subject-lt-lib $W/a0/subject/libcublasLt.so.13 \
  --cases tests/differential/cases/cublas_cases.json \
  --out-dir $W/a0/out --work-dir $W/a0/iso \
  --isolation-mode strict --fault-inject leaked-original-lt   # 期望退出码 5
```

### 16.5.1 A'（新拓扑）的完整可复现步骤（**逐字**）

> 这条反证要在**改名副本区**上动手脚：造一份**故障版**改名区，
> 让转发层按**绝对路径** `dlopen` 它。
> 只拷 **54 MB**（cuBLAS），cuBLASLt 用软链借共享区那份 → **不需要**再拷 541 MB。

```bash
cd /mnt/d/workspace/github/OpenCuda

VENV=~/opencuda-venv-diff
CULIB="$VENV/lib/python3.12/site-packages/nvidia/cu13/lib"
IMPL=~/opencuda-build-multi/lib
SHARED=~/opencuda-build-multi/cuda-real
FAULT=/tmp/oc-fault-real
WORK=/tmp/oc-fault-a-new

rm -rf "$FAULT" "$WORK"; mkdir -p "$FAULT" "$WORK/subject"

# ① 造「故障版改名副本区」
#    ★ 关键：改 SONAME 但【不传 needed_map】⇒ 副本的 DT_NEEDED 与 VERNEED
#      仍然写着官方原名 libcublasLt.so.13
python3 - "$CULIB/libcublas.so.13" "$FAULT/libcublas.so.13.real" <<'PY'
import sys
sys.path.insert(0, "tests/differential/lib")
import elf_soname
info = elf_soname.patch_copy(sys.argv[1], sys.argv[2], "libcuBL.so.13")
print("  副本 SONAME :", info["old_soname"], "->", info["new_soname"])
print("  副本 NEEDED :", info["needed_after"])
PY
#    cuBLASLt 副本不参与本故障 → 软链借共享区那份正牌改名副本（省 541 MB）
ln -s "$SHARED/libcublasLt.so.13.real" "$FAULT/libcublasLt.so.13.real"
ln -s "libcublas.so.13.real"            "$FAULT/libcuBL.so.13"
ln -s "libcublasLt.so.13.real"          "$FAULT/libcuBLt.so.13"
#    ★ 故障本体：官方原名 libcublasLt.so.13 → 【官方原件】
ln -s "$CULIB/libcublasLt.so.13"        "$FAULT/libcublasLt.so.13"
cat > "$FAULT/real_libs.manifest" <<EOF
libcublas.so.13 $FAULT/libcublas.so.13.real libcuBL.so.13
libcublasLt.so.13 $FAULT/libcublasLt.so.13.real libcuBLt.so.13
EOF

# ② 被测侧 = 本项目的产物
cp -f "$IMPL/libcublas.so.13"   "$WORK/subject/libcublas.so.13"
cp -f "$IMPL/libcublasLt.so.13" "$WORK/subject/libcublasLt.so.13"

# ③ 跑探针（期望退出码 5 = P0 隔离失效）
OPENCUDA_REAL_LIB_DIR="$FAULT" "$VENV/bin/python" \
  tests/differential/lib/probe_cublas.py two-segment \
  --baseline-lib "$CULIB/libcublas.so.13" \
  --baseline-lt-lib "$CULIB/libcublasLt.so.13" \
  --subject-lib "$WORK/subject/libcublas.so.13" \
  --subject-lt-lib "$WORK/subject/libcublasLt.so.13" \
  --cases tests/differential/cases/cublas_cases.json \
  --out-dir "$WORK/out" --work-dir "$WORK/iso" \
  --isolation-mode strict
echo "退出码 $?"        # 期望 5
```

实测输出：

```text
  副本 SONAME : libcublas.so.13 -> libcuBL.so.13
  副本 NEEDED : ['libcublasLt.so.13', 'librt.so.1', ...]      ← ★ 没跟着改名
=== 退出码 5（期望 5）===
[probe] 隔离失效（P0·复查）——差分结果会是假绿，拒绝产出结果：
  - 进程里出现了官方原件 /tmp/oc-fault-real/libcublasLt.so.13（soname=libcublasLt.so.13）
    —— 隔离被打破：官方实现与被测实现会落到同一份代码上
  - cuBLAS → cuBLASLt 的绑定落在了本侧世界之外（归属=None，绑定方式=forward-stub）
```

**泄漏是真的**（不只是文件名撞车）—— 该场景下进程里实测到：

```text
  /tmp/oc-fault-real/libcublas.so.13.real   soname=libcuBL.so.13     dev=2112 ino=167959
  /tmp/oc-fault-real/libcublasLt.so.13       soname=libcublasLt.so.13 dev=2112 ino=152558  ★ 官方 soname
```

### 16.5.2 为什么「原版 Lt 泄漏」只能从 NEEDED 那条路发生（**版本节点给了硬保证**）

官方 `libcublas.so.13` 的 `VERNEED` 要求版本节点 **`libcublasLt.so.13`**；
改名副本把 `DT_NEEDED` 与 `VERNEED` 一起改名后，要求的版本节点变成
**`libcuBLt.so.13`** —— **只有正牌改名副本**提供它。
官方原件只提供 `libcublasLt.so.13` → 版本校验失败 → `dlopen` **直接失败**
（响亮失败，不是假绿）。

所以：

| 构造 | 结果 | 为什么 |
| --- | --- | --- |
| **NEEDED 没改名**（A'） | **静默泄漏 → 被判 FAIL** | 副本要求的版本节点仍是 `libcublasLt.so.13` → 官方原件**满足**它 → 版本校验通过 → 官方原件静默进进程；且它是以**官方原名**被加载的 → 文件名撞上官方 soname → 判据抓住 |
| NEEDED 已改名 + 把 `libcuBLt.so.13` 指向官方原件 | **完全无效（rc=0）** | 加载器**先按 soname 查已加载对象** → 转发层已经把正牌改名副本（soname `libcuBLt.so.13`）加载了 → 直接命中 → 官方原件**根本没被碰** |
| NEEDED 已改名 + 官方原件顶替改名副本（且改名副本尚未加载） | `dlopen` 失败（响亮） | 版本节点不匹配：`version 'libcuBLt.so.13' not found` |

> ⚠️ 另一个常见的「造错」：改名区里的实体文件叫 **`libcublasLt.so.13.real`**，
> **不是** `libcuBLt.so.13.real`（后者是旁边的**符号链接**）。
> 删错名字 → 什么都没删 → 自然 rc=0。

### 16.6 新拓扑下的运行方式（**多了 `OPENCUDA_REAL_LIB_DIR`**）

被测侧是本实现时，转发层要按**绝对路径** `dlopen` 改名副本，
所以必须告诉它**改名区**在哪（`scripts/integration.sh` 也是这么做的）：

```bash
OPENCUDA_REAL_LIB_DIR=~/opencuda-build-multi/cuda-real \
OPENCUDA_IMPL_LIB_DIR=~/opencuda-build-multi/lib \
  bash tests/differential/run.sh --target cublas
```

> ⚠️ **不设 `OPENCUDA_REAL_LIB_DIR` 会怎样**（实测）：转发层找不到改名副本 →
> 每个转发调用都返回错误码 500 → 差分**判 FAIL（0/42）**。
> 这是**响亮失败**，不是假绿 —— 但它会掩盖真正的差分结论，
> 所以跑新拓扑时**必须**设这个变量。

### 16.7 本节新增的已知限制

| # | 限制 | 影响 / 规避 |
| --- | --- | --- |
| 12 | ~~「内容相同但文件不同」判不出来~~ → **已闭合（§17）** | 「产物目录里误放官方库」这个洞由 §17 的 `subject_kind` 判据堵上：被测侧**源文件**与官方原件逐字节相同 → 在 `kind=opencuda` 下判 FAIL（退出码 5） |
| 13 | **判据 3 用「文件名 + inode」而不是 `DT_SONAME`** | 官方原件、以及任何「按官方名字被加载器找到」的副本，文件名必然等于官方 soname；官方原件被**软链接**成别的名字时由 **inode** 认出。仍有一种理论情形判不出：有人**手工**造出「NEEDED 已改名、但 VERNEED 版本名仍是官方名」的 ELF（官方库的这三个名字共用同一个 strtab 槽位，用本项目的工具造不出来）—— 那种情形要读 `DT_SONAME` 才能判，需要额外解析 541 MB 的 ELF（实测 0.72 s / 峰值 1.07 GB），性价比不划算 |
| 14 | **「复查」发生在跑完用例之后** | 严格模式下仍在产出结果**之前**中止（退出码 5），不会产出「全绿」的假结果；但那一次运行的用例耗时已经付出 |

---

## 17. 「产物放错」防线（SA-0018 第二轮 · `T-fix-isolation-model` 续作）

> 产出方：**SA-0018**（E4 续作）。
> 本节闭合 §16.7 限制 #12 留下的洞，并修一个**配置坑**（PM 踩过）。
> **核心原则不变：判据只加严，不放松；自检模式必须继续可用。**

### 17.1 洞：失败方式是「绿色」

| 场景 | 现象 |
| --- | --- |
| 产物目录里**误放**官方库 | 被测侧 = 官方原件 → 两侧**不同文件**（inode 不同）但**内容相同** → §16 的判据 2/3/5 **全过** → 差分**必然全绿**，却什么都没测 |
| 产物**构建错**、实际被官方原件顶替 | 同上 |

这是**最常见的人为失误**（产物目录是手抄的、CI 里拷错了、缓存了旧文件……），
而且它**不报错** —— 一份「全绿」的报告比一份「红色」的报告危险得多。

### 17.2 判据（有条件，**不是**「官方副本就 FAIL」）

判据只问一件事：**被测侧【源文件】与官方原件是否逐字节相同**（sha256）。

| `subject_kind` | 探针的动作 |
| --- | --- |
| `opencuda`（声明：被测侧是本实现产物） | 逐字节相同 → **判 FAIL**（退出码 5，P0）→「被测侧其实就是官方代码 → 差分必然全绿（假绿）」 |
| `official_copy`（M0 自检模式） | **绝不判 FAIL**。只记 `subject_is_official_copy=1` + 打印提示：「本次是**流水线自检**：被测侧是官方库的副本 —— 差分必然全绿，**不代表实现正确**」 |
| `auto`（未声明） | 无法区分「自检模式」与「产物放错」→ **不判 FAIL**，但把事实记进 JSON 并打印提示 |

> ⚠️ **判「源文件」而不是隔离副本**：隔离副本的 `DT_SONAME` 被**原地**等长改写过
> → 它的 sha256 **必然**与官方不同 → 判它永远判不出「放错」，没有意义。
> 真正会「放错」的是**产物目录**里那份文件 —— 它被原样拷进隔离流程。

> ⚠️ **这一步故意放在隔离副本准备之前**：隔离副本要拷 cuBLASLt（541 MB × 2）
> → 「放错」这种一眼可判的情况不该先付那 40 s 与 1 GB 磁盘。

### 17.3 `subject_kind` 从哪来

`run.sh` 本来就在算它（`opencuda` | `official_copy`），现在**传给探针**：

```text
run.sh  ──(--subject-kind)──▶  probe_cublas.py two-segment
                                  └─ 探针自己判「被测侧是不是官方原件」
```

探针的 JSON 里会多三个字段（`isolation.json`）：

```json
{
  "subject_kind": "official_copy",
  "subject_is_official_copy": true,
  "subject_identity_hits": [
    {"lib": "libcublas.so.13",   "official": "...", "subject": "...", "how": "sha256"},
    {"lib": "libcublasLt.so.13", "official": "...", "subject": "...", "how": "sha256"}
  ]
}
```

### 17.4 三层防线（各管一段）

| 层 | 位置 | 拦什么 |
| --- | --- | --- |
| 1 | `run.sh`（**cudart 流程**） | 产物里的 `libcudart.so.13` 就是官方原件 → P0 退出码 5 |
| 2 | `run.sh`（**cuBLAS 流程**） | 把 `subject_kind` 传给探针 |
| 3 | `probe_cublas.py`（**权威**） | 被测侧源文件 == 官方原件 → P0 退出码 5 |

> libcudart 流程走 `diff_driver.py`（**不在**本轮白名单）→ 防线只能放在 `run.sh`；
> cuBLAS 流程的防线在**探针**里 —— 它对「直接调用探针」的场景也有效（更权威）。

### 17.5 ⭐ 配置坑：`OPENCUDA_REAL_LIB_DIR` 必须自动推导

**现象**：新拓扑下不设 `OPENCUDA_REAL_LIB_DIR` → 转发层按**绝对路径**
`dlopen` 改名副本时找不到 → **每个转发调用返回 500** → 差分 **0/42 FAIL**，
**而且看不出是配置问题**（PM 踩过一次）。

**根因**：本实现的产物是**转发桩**（`AGENTS.md` §5.3「改名而非覆盖」）→
它要按绝对路径加载官方库的**改名副本**；副本由 `scripts/build.sh` 放在
**产物目录的同级**：

```text
$BUILD_DIR/cuda-real/     ← 改名副本（DT_SONAME 已改）
$BUILD_DIR/lib/           ← 差分框架的产物目录（OPENCUDA_IMPL_LIB_DIR）
```

**修法**：`run.sh` 自动推导 `OPENCUDA_REAL_LIB_DIR=$IMPL_LIB_DIR/../cuda-real`
（`OPENCUDA_REAL_LIB_DIR` 仍然可以覆盖），并在 `preflight` 里打印它。

```bash
# 现在这样就能跑（不需要手动设 OPENCUDA_REAL_LIB_DIR）
OPENCUDA_IMPL_LIB_DIR=~/opencuda-build-multi/lib \
  bash tests/differential/run.sh --target cublas
# [ OK ] 改名副本区：/home/lucy/opencuda-build-multi/cuda-real
# [compare] 判定=PASS 用例 42/42 通过 · 检查项 386/386 通过
```

### 17.6 验收（8 条 · 实测输出）

| # | 项 | 结果 |
| --- | --- | --- |
| 1 | 新拓扑（被测侧 = 我们的三个产物） | **PASS** 42/42 · 386/386 · 退出码 0 |
| 2 | M0 自检模式 | **PASS** 42/42 · 386/386；`subject_is_official_copy=1`；输出有「本次是**流水线自检** …**不代表实现正确**」 |
| 3 | 产物目录里的 `libcublas.so.13` 换成官方原件 | **FAIL** 退出码 5，报「被测侧其实就是官方代码」 |
| 3b | 产物目录里的 `libcudart.so.13` 换成官方原件 | **FAIL** 退出码 5，同一条判据（`run.sh` 层） |
| 4 | 反证 A / A' / B | 仍全部 **退出码 5** |
| 5 | `run.sh --target cublas`（**不带** `OPENCUDA_REAL_LIB_DIR`） | 自动找到改名副本 → **PASS** |
| 6 | `run.sh --target all` | cuBLAS 42/42 · 386/386 + cudart 34/34 · 134/134 + 官方库完全还原 · 退出码 0 |
| 7 | 比较器自检 | 22 项全过 |
| 8 | 官方原件 sha256 | `25cde432…` / `1489aeb7…` / `96c42e41…` 全程未变 |

### 17.7 本节新增的已知限制

| # | 限制 | 影响 / 规避 |
| --- | --- | --- |
| 15 | **「产物放错」只认「与基线侧官方原件逐字节相同」** | 若产物目录里放的是**另一个构建**的官方库（例如 apt 版 vs pip 版），sha256 不同 → 判不出来。规避：把基线侧的官方来源固定住（`docs/versions/manifest.lock` 已是 SSOT） |
| 16 | **`subject_kind` 未声明时（`auto`）不判 FAIL** | 直接调用探针时若忘了传 `--subject-kind`，「放错」只会被**记录 + 提示**，不会中止。规避：`run.sh` 总是传；手工调探针时显式传 `--subject-kind` |
| 17 | **M0 自检模式仍然会全绿** | 这是**声明式**的流水线自检（跑通整条链路，不是验实现）。提示行与 `subject_is_official_copy=1` 会明说「不代表实现正确」 |

---

## 18. cuDNN 差分（M3 · `T-cudnn-diff` · SA-0025）

> 产出方：**SA-0025**（E8 · 差分框架侧）。
> 产出物：`lib/probe_cudnn.py`、`cases/cudnn_cases.json`、
> `run.sh --target cudnn`。

### 18.1 为什么 cuDNN 比 cuBLAS 难得多

cuDNN 不是「一个普通的库」，它是**壳 + 9 个子库 + 弱符号 + 运行时 dlopen** 的组合。
下面每一条都是**实测**（CUDA 13.0 / pip `nvidia-cudnn-cu13` 9.24.0.43 / RTX 4070 Laptop sm_89）。

| # | 事实 | 实测证据 | 对差分框架的影响 |
| --- | --- | --- | --- |
| 1 | 官方 `libcudnn.so.9` 只有 **129 240 B**，是个**调度壳** | `stat -c %s` | 真正的算子不在这个文件里 |
| 2 | 壳导出 **232** 个 `T`（强）`cudnn*` 符号（另 1 个 `A`）；算子在 **9 个子库**里（`libcudnn_graph/ops/cnn/adv/ext/heuristic/engines_*.so.9`），**运行时 dlopen**（走 `$ORIGIN`） | `nm -D` + `LD_DEBUG=libs` | 改名副本必须把子库**符号链接**进隔离目录，否则壳**直接 `abort()`** |
| 3 | 子库的 `DT_RUNPATH` = `$ORIGIN:$ORIGIN/../../cublas/lib:$ORIGIN/../../cuda_nvrtc/lib:$ORIGIN/../../cu13/lib` | `readelf -d` | 隔离目录里的 `$ORIGIN` 变了 → 子库的依赖解析路径也变了 |
| 4 | **本项目的产物** `libcudnn.so.9` 导出 **228 个 W（弱）** 桩；**官方**壳导出的是 **232 个 T（强）** 符号 | `nm -D --defined-only` | 进程里同时有「我们的弱桩」与「官方的强符号」→ 归属反查必须用**句柄作用域**的 `dlsym` |
| 5 | 壳的 `DT_NEEDED` **只有系统库**（无任何 CUDA 库） | `readelf -d` | 与另外三个产物同形（ADR-002 的依赖面不变量） |
| 6 | **进程里必须有 `libcudart.so.13`** | 见 §18.5 | 缺了它，cuDNN 的 engine 全部 `isSupported()==false` |

> ⚠️ **对任务书的一处更正**：任务书写「官方 cuDNN 是唯一自己就导出弱符号的库（232 个 API 全部是 W）」。
> **实测相反**：官方壳导出的是 **232 个 T（强）** 符号；导出**弱**符号的是**我们自己的产物**
> （228 个 W 桩）。结论对差分的影响不变（两边都要用句柄作用域查找），
> 但**事实要按实测写**（`AGENTS.md` §6.1 第 5 条）。

### 18.2 隔离模型（与 cuBLAS 的关键差异）

```text
<work>/isolated/base/                        <work>/isolated/subj/
├── oc_cudnn_base   ← 官方壳的副本           ├── oc_cudnn_subj  ← 被测侧
│                     (DT_SONAME 改成         │                  (本实现产物时
│                      oc_cudnn_base)         │                   **不能**改 SONAME：
└── libcudnn_*.so.9 → 官方原件（符号链接）    └── libcudnn_*.so.9 → 官方原件（符号链接）
```

* **改名副本必须带子库链接**：壳按 `$ORIGIN` 找子库 → 隔离目录里没有就 `abort()`。
* **子库不改名、不替换** —— 它们**就是**官方原件，算子就在里面。
* → **判据必须区分「壳」与「子库」**：

| 判据 | 问的问题 | 落地 |
| --- | --- | --- |
| 归属自洽 | 被调用的符号落在本侧加载的文件里吗？ | `dladdr(dlsym(本侧句柄, 符号))` |
| 执行对象不是官方原件 | 本侧真正执行的实现是官方原件吗？ | inode 比对 + 文件名比对 |
| 进程里没有官方**壳** | 进程里混进官方壳了吗？ | `dl_iterate_phdr` 枚举 → **basename == `libcudnn.so.9`** 或 inode 相同 |
| 进程里有子库（**预期**） | 子库加载了几个？ | 只记录（`sublib_present_count`），**不判 FAIL** |
| 两侧对象互异 | 两侧落到同一个实现了吗？ | 跨侧比较用 **inode（dev/ino）** |
| 两侧源文件不同 | 被测侧与基线侧指向同一个文件吗？ | inode 比对 |

> ⚠️ **如果不把子库排除在「官方原件」检查之外，判据会永远误报** ——
> 子库**本来就该**在进程里（壳的算子在那里）。这是 cuDNN 与 cuBLAS 最容易踩的隔离坑。

### 18.3 覆盖了什么（14 个用例 / 185 个检查项）

| 组 | 用例 | 覆盖 |
| --- | --- | --- |
| 隔离 | `iso.symbol_ownership` | 6 个关键符号的归属反查 + 官方壳泄漏数 + 子库数 + 隔离问题数 + **3 个符号的绑定（强/弱）** |
| 隔离 | `iso.version` | `cudnnGetVersion` / `GetCudartVersion` / `GetProperty`×3 / 非法属性 / `GraphVersionCheck` / `OpsVersionCheck` / **错误名字×2** |
| 生命周期 | `life.handle` | create / get-stream / set-stream / destroy |
| 生命周期 | `life.handle_null` | `cudnnCreate(NULL)` / `cudnnDestroy(NULL)` |
| 描述符 | `desc.create_types` | 11 个合法类型 + 2 个非法类型的创建/销毁返回码 |
| 描述符 | `desc.tensor_attrs` | tensor 的 Set → Get → Finalize → Destroy 全链 |
| 描述符 | `desc.conv_attrs` | convolution 描述符的属性往返 |
| 错误 | `err.set_attr` | 空描述符 / 非法属性 id / 非法类型 / 空值 / count=0 / count 不符 |
| 错误 | `err.get_attr` | 未 Finalize 就 GetAttribute |
| 错误 | `err.finalize` | **8 种**描述符的空描述符 Finalize + `Finalize(NULL)` |
| 错误 | `err.destroy_null` | `DestroyDescriptor(NULL)` |
| 数值 | `num.conv_forward` | 最小卷积（1×2×3×4 ← 3×2×2×2）vs **CPU 参考** |
| 数值 | `num.conv_forward_small` | 带 padding 的小卷积（2×4×8×8 ← 8×4×3×3）vs **CPU 参考** |
| 数值 | `num.backend_graph` | backend graph 路线：搭图 + heuristics 引擎查询 |

**弱/强绑定被框架自己验出来了**（`iso.symbol_ownership` 的三个 `binding_*` 检查项，
`informational` —— 绑定不同**不是**行为差异，实现阶段会变）：

```text
baseline（官方壳）  binding_cudnnCreate = T   binding_cudnnBackendCreateDescriptor = T
subject（我们的产物）binding_cudnnCreate = W   binding_cudnnBackendCreateDescriptor = W
```

### 18.3.1 官方基线资产

`baselines/cudnn_shell.json`（格式照 `cublas_lt_heuristics.json`：
**只有可移植事实，没有绝对路径**）：

```bash
python3 tests/differential/lib/probe_cudnn.py baseline \
    --lib    <官方 libcudnn.so.9 绝对路径> \
    --sublib-dir <官方子库目录> \
    --out    tests/differential/baselines/cudnn_shell.json
```

内容：壳的 **build-id / 字节数 / SONAME / NEEDED / RUNPATH / 导出符号数（强 / 弱）**，
9 个子库各自的 **build-id / 字节数 / 导出符号数**，以及运行时的
**cudnn 版本 / cudart 版本 / major·minor·patch**。

### 18.4 官方**反直觉**的实测行为（用例目录已按实测写死）

| 输入 | 官方实测 | 直觉会以为 |
| --- | --- | --- |
| `cudnnDestroy(NULL)` | **SUCCESS(0)** | 报错 |
| `cudnnCreate(NULL)` | `BAD_PARAM(2000)` | 报错（对上了） |
| `cudnnBackendCreateDescriptor(9999)` | **`ALLOC_FAILED(4003)`** | `BAD_PARAM(2000)` |
| `cudnnBackendCreateDescriptor(-1)` | **`ALLOC_FAILED(4003)`** | `BAD_PARAM(2000)` |
| `SetAttribute(空描述符)` | `BAD_PARAM_NULL_POINTER(2002)` | `BAD_PARAM(2000)` |
| `SetAttribute(非法属性 id)` | `BAD_PARAM(2000)` | — |
| `SetAttribute(非法属性类型)` | `BAD_PARAM_ATTRIBUTE_TYPE(2010)` | `BAD_PARAM(2000)` |
| `SetAttribute(elementCount=0)` | `BAD_PARAM(2000)` | 成功（0 个元素也是合法的？） |
| `SetAttribute(elementCount 与属性不符)` | `BAD_PARAM(2000)` | — |
| `GetAttribute(未 Finalize)` | **`NOT_INITIALIZED(1001)`** | `BAD_PARAM(2000)` |
| `DestroyDescriptor(NULL)` | `BAD_PARAM_NULL_POINTER(2002)` | 成功（析构空指针无害？） |
| `Finalize(空描述符)` | **逐类型不同**（见下表） | 一律 BAD_PARAM |

**「空描述符 Finalize」的逐类型实测**（cuDNN 9.24）：

| 描述符类型 | Finalize(空) | 描述符类型 | Finalize(空) |
| --- | --- | --- | --- |
| POINTWISE (0) | `SUCCESS(0)` | OPERATIONGRAPH (15) | `BAD_PARAM(2000)` |
| VARIANT_PACK (16) | `SUCCESS(0)` | ENGINEHEUR (4) | `BAD_PARAM(2000)` |
| CONVOLUTION (1) | `BAD_PARAM(2000)` | ENGINE (2) | `BAD_PARAM_NULL_POINTER(2002)` |
| TENSOR (17) | `BAD_PARAM(2000)` | **ENGINECFG (3)** | **段错误（SIGSEGV）** ⚠️ |
| OP_CONV_FWD (10) | `BAD_PARAM(2000)` | **EXECUTION_PLAN (5)** | **段错误（SIGSEGV）** ⚠️ |

> ⚠️ **最后两行是「官方会崩」的调用** → **不能**进差分用例：
> 官方直接 **SIGSEGV**，整个进程挂掉，后面的用例全跑不了
> （与 §14.6 记的「官方 cuBLASLt 在 NULL 描述符上段错误」同一类问题）。
> 用例目录里只覆盖**不会崩**的那几种。

### 18.5 本机实测的限制：heuristics 返回 **0 个**可用 engine

`num.backend_graph` 这条用例在「搭图 → heuristics 查询」这一步就停了，原因**不是**用法错：

```text
# cuDNN 日志（CUDNN_LOGLEVEL_DBG=3）
W! function cudnnBackendGetAttribute_CUDNN_ATTR_ENGINEHEUR_RESULTS_engine_config_support_checks():
w!   Warning: No viable engine configs among (22) heuristics result(s).
w!   Warning: CUDNN_STATUS_NOT_SUPPORTED; Reason: core_engine.isSupported()
w!   Warning: CUDNN_STATUS_NOT_SUPPORTED; Reason: finalize_internal()
```

排查过程中**确认**的三件事（都写进用例目录的 `purpose`，免得后人重踩）：

| # | 事实 | 证据 |
| --- | --- | --- |
| 1 | `CUDNN_ATTR_OPERATIONGRAPH_HANDLE` 是**必填**属性 | 官方头文件文档；不设时 opgraph 仍能 finalize，但 heuristics 拿不到设备信息 |
| 2 | **进程里必须有 `libcudart.so.13`** | 缺它时日志里是 `No viable engine configs`；加上（`RTLD_GLOBAL`）后错误变成 `gkopqv > dp->maxGridSize[0]` |
| 3 | 四个 heur mode（INSTANT / B / FALLBACK / A）、三种 byteAlignment、多种形状 —— **全部**返回 0 个可用 engine | 本机实测 21 种组合 |

→ 因此 `cudnnBackendExecute` 这条路**在本机跑不到**。数值用例改走**经典 API**
（`cudnnGetConvolutionForwardAlgorithm_v7` + `cudnnGetConvolutionForwardWorkspaceSize`
+ `cudnnConvolutionForward`），实测**结果与 CPU 参考逐位相同**（max abs diff = 0.0）。

> 这**不是**差分框架的缺陷：差分比较的是「基线侧 vs 被测侧」，
> 官方在这个环境返回 0 个引擎，我们的实现也必须返回 0 个 —— 这本身就是一条判据。
> 等到「我们自己算卷积」落地、或者换一台能出 engine 的机器，这条用例会自然变深。

### 18.6 验收（6 条 · 实测输出，CUDA 13.0 / `13_0` / 2026-12-02）

| # | 项 | 结果 |
| --- | --- | --- |
| 1 | `--target cudnn` 能跑完并给出 PASS/FAIL | **PASS** · 用例 14/14 · 检查项 185/185 · 退出码 0 |
| 2 | **隔离判据有效**：把官方原件放进产物目录 | **拒绝产出** · 退出码 **5**（「被测侧其实就是官方代码」） |
| 2b | 反证 A：被测侧沿用基线侧 soname（glibc 去重） | **退出码 5** |
| 2c | 反证 B：把官方原件直接装进进程 | **退出码 5**（「进程里出现了官方原件 …/libcudnn.so.9」） |
| 3 | **注入误差 → 差分报红** | `out_sum: 0.0 → 1.0` → **FAIL** · 退出码 1（不是假绿） |
| 4 | 官方原件（壳 + 9 个子库）指纹 | **全程未变**（10 个文件 sha256 逐一比对） |
| 5 | 现有拓扑仍然 PASS | cuBLAS **47/47 · 411/411** · libcudart **34/34 · 134/134** · 均退出码 0 |
| 6 | `tolerance.json` | **未改动**（容差是它的 SSOT；`libcudnn.so.9` 档位直接引用） |
| 7 | `--target all`（cuBLAS → cuDNN → libcudart） | 退出码 0，三段依次 PASS |

反证的复跑方式（全部是 `probe_cudnn.py` 的既有参数，不依赖仓库里的任何脚本）：

```bash
V=~/opencuda-venv-diff
L="$V/lib/python3.12/site-packages/nvidia/cudnn/lib"
W=/tmp/oc-fault; mkdir -p "$W"

# 反证 A：soname 复用
"$V/bin/python" tests/differential/lib/probe_cudnn.py two-segment \
  --baseline-lib "$L/libcudnn.so.9" --subject-lib "$L/libcudnn.so.9" \
  --sublib-dir "$L" --cudart-lib "$V/lib/python3.12/site-packages/nvidia/cu13/lib/libcudart.so.13" \
  --cases tests/differential/cases/cudnn_cases.json \
  --out-dir "$W/a" --work-dir "$W/iso-a" --subject-kind official_copy \
  --isolation-mode strict --fault-inject shared-soname            # 期望退出码 5

# 反证 B：官方原件进进程
… --fault-inject leaked-original-shell                            # 期望退出码 5

# 注入误差（证明差分能报红）
… --fault-inject corrupt-subject-result                            # 期望 compare 退出码 1
```

### 18.7 本节新增的已知限制

| # | 限制 | 影响 / 规避 |
| --- | --- | --- |
| 19 | **本机 heuristics 返回 0 个可用 engine** → `cudnnBackendExecute` 跑不到 | 数值用例改走经典 API（实测逐位一致）；`num.backend_graph` 只记录到 heuristics 查询为止（§18.5） |
| 20 | **官方在「空 ENGINECFG / 空 EXECUTION_PLAN」的 Finalize 上段错误** | 这两种**不进**用例；用例目录只覆盖不会崩的那 8 种类型（§18.4） |
| 21 | **子库在进程里是「预期」状态**，但差分框架**无法**验证子库内部的行为 | 子库是官方原件，我们的产物不实现子库；M3 真正要实现的是**壳**里的那 232 个 API |
| 22 | 差分探针**必须**显式加载官方 `libcudart.so.13` | `probe_cudnn.py --cudart-lib`；`run.sh` 自动定位 pip 落位的那份 |
| 23 | 子库的 `DT_RUNPATH` 指向 `$ORIGIN/../../cu13/lib`（NVRTC / cuBLASLt） | 隔离目录里这些相对路径不存在 → 运行时编译引擎不可用；当前**只**用到预编译引擎，不影响结论 |

> 免责声明：CUDA、NVIDIA 驱动及相关商标、文档受其各自许可协议约束；
> 本项目与 NVIDIA 无任何隶属或授权关系。

---

## 19. 差分框架的**七条硬规矩**（SA-0034 / SA-0035 攒出来的，2026-12-04）

> 这些不是某一批的记录，而是**框架本身的规矩** —— 写用例的人**每次都要照着做**。
> 每一条背后都是一次「差分红了 → 回头查才发现是**用例写错了**」或「**实现写错了**」。

### 19.1 期望值必须以「**官方在同一输入下**的返回值」为准

差分的**基线自检**会先用**官方改名副本**跑一遍，把结果与用例目录里的 `expect_error_code` 对比；
对不上就报「用例目录与官方实测行为已漂移」。

⚠️ **不要照抄别人的实测表** —— 那张表可能是在**另一个入参组合**上量的。

> **真实案例（PM 栽过）**：SA-0034 的 Agent 交上来一张实测表，PM 直接照抄成差分期望值 →
> 差分红了 3 条：

  | 用例 | 照抄来的 | 官方实际 |
  | --- | --- | --- |
  | `cudaStreamGetFlags_ptsz(0)` | 0 | **1**（legacy 流没有 flags） |
  | `cudaStreamIsCapturing_ptsz(0)` | 0 | **1** |
  | `cudaEventRecord_ptsz(NULL, 0)` | 1 | **400**（空事件句柄） |

  根因：Agent 的表是在**新建的流**上量的，PM 的探针传的是**默认流** → 官方返回值不同。

→ **结论**：期望值只认「**官方在我们这个输入下的返回值**」。
基线自检**正确地拦住了 PM** —— 这就是它存在的意义。

### 19.2 ⚠️ **全部用例在同一个进程里跑** → 状态会互相污染

`probe_cudart.py` 只 `dlopen` 一次，然后在一个进程里顺序跑完所有用例。
→ **任何「开了某种状态没关」的用例会污染后面所有用例**。

> **真实案例（SA-0035 实测）**：一次没关掉的 **Global 捕获**让后面的场景全变：
> memcpy → **906**、instantiate → **900**、节点数 → **0**。

→ **每个会改变状态的用例必须自己开自己关**（建流 → 用 → 销毁；捕获 → 结束 → 销毁图）。
→ 本批 12 条捕获链用例**全部自清理**。

### 19.3 ⚠️ 官方会**段错误**的路径**不能进差分**

官方对某些非法入参**直接段错误**（驱动层解引用空指针）。
→ 写进差分 = **整个探针进程崩** → **所有用例的结果都没了**（不是只崩这一条）。

> **真实案例**：`cudaThreadExchangeStreamCaptureMode(NULL)` → 官方崩；
> `cudaLaunchKernelExC(nullptr, …)` → 官方**基名与 `_ptsz` 都崩**。

→ 这类路径**只由单元测试覆盖**（我们实现的行为在单元测试里断言），
差分目录里**不放**。

### 19.4 ⚠️ **不要用伪造句柄**探错误路径

官方对伪造的图 / 执行图 / 事件句柄会**段错误**。

→ 错误路径**只能用「合法句柄 + 非法状态」**去探：
先 `cudaStreamCreate` 拿流 → `cudaStreamBeginCapture` → `cudaStreamEndCapture` 拿图；
再用「**没在捕获**的流」「**已销毁**的图」去探错误码。

### 19.5 ⚠️ 多出参 API：**出参要「原样透传」**

官方在某些路径上**只写一部分出参**，其余**保持调用方的原值**。

> **真实案例（SA-0035）**：`cudaStreamGetCaptureInfo` 在**非捕获流**上**只写 `status`**，
> 其余 5 个出参（id / graph / deps / edgeData / numDependencies）**保持调用方原值**。
> 若实现用「局部变量中转再拷回」→ 会把官方**不写**的出参也覆盖成 0 → 与官方不一致。

→ 差分里为此专门加了一条 `runtime.graph_capture_info_keeps_outparams`：
**预置哨兵值**，调用后逐个断言「**没被改写**」。

**这条对任何多出参 API 都适用**。

### 19.6 计数口径：`cases` = 目录里的用例数 **× 两侧**

汇总里的 `cases=112` 对应目录里的 **56** 条用例 —— 因为**官方侧与我们的侧各跑一遍**。
`checks` 同理。

→ 看汇总时**先除以 2** 才是「我们写了多少条用例」。
→ 差分红了要同时看 `failed` 与 `rows[]` 里 `status != PASS` 的行。

### 19.7 差分与单元测试的**分工**

| | 差分（官方 vs 我们） | 单元测试（我们 vs 官方，同进程） |
| --- | --- | --- |
| **能测什么** | 返回码、**出参的值**、**数据的字节** | **排队语义 / 状态机 / 时序**、官方会崩的路径 |
| **怎么测** | 两侧各一个进程，逐项比对 | 同进程并排，或**每场景独立进程** |
| **测不了什么** | 排队语义（要「自旋内核标尺」）、官方会崩的路径 | — |

→ 「**流语义**」（哪个默认流、与谁排序）只能由单元测试覆盖 →
   自旋内核**必须带全局写副作用**（纯计数循环会被驱动 JIT 优化掉 → 耗时都是 ~1 ms），
   且**每个测量独立进程**（sticky error 只能取走不能还原）。

## 20. 图族用例的**逐用例子进程隔离**（ISSUE-0007 · SA-0068 · 2026-12-06）

### 20.1 背景：图生命周期链在「同进程双段」下会段错误

`two-segment` 把官方基线段与被测段放在**同一个进程**里依次跑（§5 的防假阴性设计）。
但**图生命周期链**（Create→AddEmptyNode→AddDependencies→Instantiate→Launch→Sync→
ExecDestroy→Destroy）跑**两遍**时会出现**段错误（rc=139）**：

- PM 实测：**official-vs-official / ours-vs-ours / official-vs-ours 三种组合都崩**
  → **与加载哪个库无关**，是 harness 双段机制与图生命周期的交互问题（ISSUE-0007）；
- **单载**（每侧独立进程）两侧都 OK；单测里同样的链是绿的（进程模型不同）；
- SA-0056 的两条全链差分用例因此被**撤出**差分（改由单测覆盖）。

⚠️ **SA-0068 的复核结论（如实记录）**：用 SA-0068 自己写的全链实现
（`runtime.graph_lifecycle_full_chain`）在**未修复**的 harness 上复现，
**没有**再触发段错误（官方vs官方 5 轮 + 完整 191 条目录均绿）。
PM 当时的崩溃实现（`runtime.graph_full_chain_ok`）未入库、无法逐字复现 →
崩溃与**具体操作序列 / 时序**相关（间歇性）。**无论能否稳定复现，隔离机制照做** ——
这类「偶发段错误」比稳定段错误更危险（它让「改了什么都会崩」变成薛定谔状态）。

### 20.2 机制：`--isolate-prefix`（默认 `runtime.graph_`）

`diff_driver.py two-segment` 现在按用例 id 前缀把目录分成两桶：

| 桶 | 执行方式 | 语义 |
| --- | --- | --- |
| 普通用例 | 同一进程双段（原样） | **完全不变** |
| 前缀匹配的用例 | **每条用例每个侧各起一个独立子进程**（复用 `probe_cudart.py` 的单段 CLI） | 新增 |

- 前缀可重复指定：`--isolate-prefix runtime.graph_ --isolate-prefix runtime.xxx_`；
  不传 → 默认 `("runtime.graph_",)`。**传一个匹配不到的前缀 = 完全回到旧行为**。
- 子进程**段错误 / 超时 / 探针异常** → 该用例记 `status=error` 并保留证据
  （rc、stderr 尾部），**不再带崩整个运行** —— 比对会把它判 FAIL，失败可见、可归因。
- 每个子进程同样做 **dladdr 归属反查**：加载的不是该侧的隔离副本 →
  隔离失败（退出码 5），绝不产出假结果（与 §5 的安全网同纪律）。
- 合并后的 `baseline.json` / `subject.json` **字段与顺序不变**（按目录原序），
  `results.tsv` / `summary.json` 的格式不变（验收标准 §五.3）。
- `isolation.json` 新增 `isolate_prefixes` 与 `isolated_cases.runs[]`
  （每条隔离运行的 side / case_id / rc / dladdr / dladdr_matches）—— 纯增字段。

### 20.3 计数口径不变

`cases` 仍是 **目录用例数 × 2**（`inproc` + `installed` 两对对照，§19.6）。
隔离只改变**图族用例的执行进程模型**，不改变对照结构与汇总口径。

⚠️ `probe` 子命令（「替换后」那一侧，run.sh 第 ⑦ 步）**不做**隔离：
它是单段单次执行，PM 实测单载不崩；保持原样是最小变更。
若未来某条积压用例在单载下也崩，再单独评估（那将是一个**新的、真实的**发现）。

### 20.4 本批新增的两条图族用例（SA-0068）

| 用例 | 覆盖 | 期望 |
| --- | --- | --- |
| `runtime.graph_lifecycle_full_chain` | ISSUE-0007 的**精确序列**：Create → AddEmptyNode×2 → AddDependencies → Instantiate → Launch → Sync → ExecDestroy → Destroy | 逐段全 0（与单测 `GraphLifecycle.FullChainMatchesOfficial` 一致） |
| `runtime.graph_get_edges_readback` | 拓扑读回：GetEdges（数量 + 内容 + **边数据哨兵被覆写为 0**）→ GetRootNodes / GetDependencies / GetDependentNodes | num_edges=1、边数据全零、num_roots=1、num_deps=1、num_dependents=1、from/to 与构造句柄一致 |

两条都**自清理**（§19.2：全链拆除前必须 Sync；图 / 执行图 / 流全部释放）。

