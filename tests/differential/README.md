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
│   └── cudart_cases.json      用例目录（SSOT）：用例 id / 符号 / 期望错误码 / 检查项清单
├── lib/
│   ├── probe_cudart.py        探针：按绝对路径加载一份 CUDA Runtime，跑固定调用序列
│   ├── compare.py             比较器：按 tolerance.json 逐项判定
│   ├── selftest_compare.py    比较器自检：证明判定有判别力（不是橡皮图章）
│   ├── diff_driver.py         驱动器：同一进程内跑「基线」与「被测」两段
│   ├── replace_libs.py     ★ 替换/还原/校验工具 + 故意失败演练
│   ├── locate_libs.py         把 manifest 的可替换面解析成实际文件路径
│   └── elf_soname.py          DT_SONAME 读取/改写（同进程双对象隔离用）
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
| 1 | 只覆盖 `libcudart` | `AGENTS.md` §1.13 的 M0 验收条件是「至少一个 libcudart 符号」；cuBLAS/cuDNN 差分随 M2/M3 扩展（`cases/` 与 `tolerance.json` 已按 soname 预留） |
| 2 | 探针用 `ctypes` 调 API，不含自编译 `.cu` kernel | M2 起需要加 kernel 级差分；届时用 `nvcc -cudart shared` 编译探针（**默认静态链接 cudart，必须显式加 `-cudart shared`**） |
| 3 | 数值容差是**按符号**给的粗粒度值 | M2 的 GEMM 需按 dtype/shape 细分（`AGENTS.md` §11.3：误差随规模放大） |
| 4 | 字节比对用 sha256（精确） | 仅限纯搬运用例；**计算结果**一律走数值容差（`AGENTS.md` §7.3 禁止把 bitwise 一致当验收标准） |
| 5 | 备份 14 个库约 1.9 GB | 工作目录必须放 ext4（默认 `/tmp`），不要放 `/mnt/*` |
| 6 | `manifest.lock` 的 `libnvtx.so.13` 在 pip 落位不存在 | `locate_libs.py` 显式报告；**归属 E1**，本框架不修改该文件 |
| 7 | 仓库在 Windows 盘，git 不记录可执行位 | `run.sh` 在 WSL 侧实际可执行（`/mnt/d` 挂载权限为 0777）；若 PM 需要 git 记录该位，请 `git update-index --chmod=+x tests/differential/run.sh` |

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

> 免责声明：CUDA、NVIDIA 驱动及相关商标、文档受其各自许可协议约束；
> 本项目与 NVIDIA 无任何隶属或授权关系。
