# 阶段 2 批次台账（libcudart 全量自研）

> **这份文档是索引**：每一批的**清单 / 状态 / 验收数据 / 任务书**在这里一行。
> 详细的实测结论在 `docs/runtime-surface.md`；进度与决策在 `.harness/weekly_reports/`。
>
> 口径（AGENTS.md §4.5）：阶段 2 = **把 `libcudart` 的全部导出函数变成我们的实现**；
> **硬指标 `missing = 0`**（已达成），**软指标 `T` 占比尽量高**。
>
> 最后更新：2026-12-04

## 0. 当前总览

| 指标 | 值 |
| --- | --- |
| libcudart | **T 129 / W 293 / missing 0**（官方导出 422） |
| 四库合计 | T **143** · W 1095 · missing 356 |
| 已实现率（官方导出里我们自己有实现的） | **9.0%** |
| 兜底覆盖率（含转发） | 77.7% |
| 单元测试 | **352 / 0 / 2** |
| 差分 | cudart **87 条用例（174/174）· 348/348** · cuBLAS 47/47·411 · cuDNN 14/14·185 |

> ⚠️ **「T」只表示「我们有强定义」**，**不表示「我们自研了算法」**。
> 少数 `T` 是「强定义 + 内部转发官方」（如 `__cudaRegisterHostVar`、10 个 `_ptds`）→
> 原因逐个记在 `full_surface.csv` 的 `notes` 列。

## 1. 批次清单

| 批次 | 内容 | 符号数 | 状态 | 任务书 | 登记 |
| --- | --- | --- | --- | --- | --- |
| **A1** | CUDA Graph「捕获 → 实例化 → 启动」必需链 | 8 | ✅ **done** | `docs/agents/taskbooks/SA-0035.md` | SA-0035 |
| **A2** | PyTorch 导入但本次捕获路径未调用的 7 个 | 7 | ⏳ 待派 | — | — |
| **B** | `_ptsz` / `_ptds` 默认流变体（第一批） | 26 | ✅ **done** | `docs/agents/taskbooks/SA-0034.md` | SA-0034 |
| **B2** | 剩余 42 个变体（**基名未自研 → 等基名**） | 42 | ⏳ 等基名 | — | — |
| **C** | stream / launch / dispatch / event | 19 | ✅ **done** | `docs/agents/taskbooks/SA-0036.md` | SA-0036 |
| **D** | IPC（跨进程句柄）+ P2P（多卡对等访问） | 10 | 🔄 **doing** | `docs/agents/taskbooks/SA-0037.md` | SA-0037 |

| **E** | mempool / array / 拷贝剩余 / device / 指针属性 / external / library | ≈100 | ⏳ 待派 | — | — |
| **F** | logs / profiler（只转发） | 7 | ⏳ 待派 | — | — |
| **永久转发** | `__cuda*`(10) + EGL/GL(29) + 纹理对象(8) | 47 | ⏳ **逐个记原因** | — | — |

**依据**：`docs/reports/cuda-graph-analysis.md` §8（SA-0033 的调研报告）。

## 2. 每批的**符号清单在哪**

| 批次 | 清单来源 |
| --- | --- |
| A1 | `docs/reports/cuda-graph-analysis.md` §8「批次 A1」 |
| B（26 个） | `docs/runtime-surface.md` §C8（**官方改名表** = 权威清单，PTDS 15 + PTSZ 53 = **68 个变体**） |
| C（19 个） | `docs/reports/batch-c-driver-mapping.md`（**含驱动映射与三个已知陷阱**） |
| D（10 个） | `docs/agents/taskbooks/SA-0037.md` §八（IPC 句柄宽度已用 nvcc 实测；**libcuda 里没有 `cuDeviceEnablePeerAccess`**） |

## 3. 已经踩过的坑（**别再踩**）

按「值不值钱」排序（完整的见 `docs/agents/registry.jsonl` 的 `pitfalls` 字段）：

| # | 坑 | 一句话 |
| --- | --- | --- |
| 1 | **驱动符号的版本后缀** | `cuStreamBeginCapture` 基名是 **v1（只有 1 个参数）** → 必须 `_v2`；`cuStreamGetCaptureInfo` 必须 `_v3`。**v1 与 v2/v3 在 libcuda 里共存** → 取错 = **静默的 ABI 错配** |
| 2 | **出参要「原样透传」** | 官方在某些路径上**只写一部分出参** → 用局部变量中转会把官方不写的也覆盖成 0 |
| 3 | **结构体不许 memcpy** | runtime 与驱动的结构体宽度可能不同（`cudaMemcpy3DParms` 160 B vs `CUDA_MEMCPY3D` 200 B；`cudaGraphAddKernelNode` 56 B vs `_v2` 72 B）→ 逐字段 + `static_assert` |
| 4 | **驱动符号必须 `dlsym`** | 直接链接会给产物新增 `NEEDED libcuda.so.1` → 依赖面不干净 |
| 5 | **`dlopen` 用库名** | `dlopen("libcuda.so.1")`。「绝对路径」是**转发层**加载官方改名副本的机制（AGENTS.md §5.3），与访问驱动是**两回事** |
| 6 | **捕获状态是进程级的** | 一次没关掉的 Global 捕获会污染后面所有场景 → 每场景隔离 |
| 7 | **自旋内核要带全局写副作用** | 纯计数循环被驱动 JIT 优化掉 → 耗时都是 ~1 ms → 标尺失效 |
| 8 | **array 内存不保证是零且会被复用** | 比对整个 array 前必须**分配后清零 + 释放前清零** |
| 9 | **官方对某些非法入参直接段错误** | **不要用伪造句柄**探错误路径；这类路径**不进差分**（会崩掉整个探针进程） |
| 10 | **差分的全部用例在同一个进程里跑** | 会改状态的用例**必须自清理** |
| 11 | **`cudaGetLastError()` 不反映驱动直通的失败** | 框架**必须看返回值** |
| 12 | **签名必须写在一行** | `gen_forwarders.py` 靠行扫描识别强定义 → 多行会被当成「没实现」→ 又生成一份弱桩 |
| 13 | **联合体出参要「按 attr 挑成员」搬** | `cudaStreamAttrValue` 的所有成员都从偏移 0 开始 → "
逐个赋值会**互相覆盖**；而且**官方只写 28 字节、驱动写 32** → 直接把调用方缓冲区交给驱动就**多写 4 字节** |
| 14 | **驱动符号要查 `libcuda` 的**真实导出表** | `cuDeviceEnablePeerAccess` / `cuDeviceDisablePeerAccess` **根本没导出**（只有 context 级的 `cuCtxEnablePeerAccess`）→ "
runtime 的 device 级语义 ↔ 驱动的 context 级语义**不对等** |
| 15 | **IPC 句柄内容是实现定义的** | 句柄是 64 字节不透明数组，但内容含 UUID / 随机量 → 官方 vs 我们的句柄字节**必然不同** → "
只能比**行为**（能开/能关）与长度 |
| 16 | **`cudaStreamAttachMemAsync` 只挂**托管内存** | 实测：托管内存 → 0；设备 / 固定页宿主 / 可分页宿主内存 → **1** |
| 17 | **排队（耗时）判据对「异步」符号根本不适用**（SA-0050 更正） | 「基名被 legacy 自旋拖住、`_ptsz` 不被拖住」这条判据只对**同步** API 成立；`cudaMallocAsync` / `cudaMemset*Async` / `cudaMemcpy*Async` **入队即返回**，mempool 首次分配那 ~12–28 ms 是**池/VA 初始化**。误读方法 = 拿「冷启动 vs 热」的差当排队语义的差。**判别 = 预热后再测**；替代判据 = **落点判据**（大操作后 `cudaStreamQuery(per-thread)`：`_ptsz`(0) → **600**，基名(0) → **0**）+ **计数钩子** + **与官方逐项同码** |
| 18 | **`cudaStreamQuery` 对 legacy 是上下文全局的、对 per-thread 是流局部的** | 实测：per-thread 上有活 → `query(legacy)` 也回 **600**；legacy 上有活 → `query(per-thread)` 仍 **0** → 落点判据**只能查 per-thread**，不能拿 legacy 的查询当反证 |
| 19 | ~~本机分配不了托管内存~~ → **⚠️ 已推翻（2026-12-05）：那是探针的 ABI 假象** | 原记录：`cudaMallocManaged` → rc=1。**真相**：官方签名是 **3 参**（`devPtr, size, flags`），`cudaMemAttachGlobal = 0x01`；**少传一个参数 → 第 3 参是垃圾 → rc=1 假象**。正确签名下**官方与我们的产物都 rc=0**（PM 2026-12-05 复测）。⚠️ 但**行为效果**在本机仍不可观测：`prefetch({Device,0})` 官方也回 **101**、`SET_READ_MOSTLY` 后 `READ_MOSTLY` 官方也回 **0**（`CONCURRENT_MANAGED_ACCESS(89)=0`）→ E2c 的行为验证上限是「**我们 == 官方**」，不是「效果真的发生」。
> **⚠️ 再更正一层（2026-12-05，SA-0059）**：官方 `cudaMallocManaged` 的成败还取决于**调用方二进制的优化级别** ——
> 同一份最小探针源码 **-O0→1、-O1→0、-O2→1**（3/3 确定性）。单测二进制是 -O0 → 托管内存单测**永远 SKIP**；
> 「本机没有 UVM」的措辞**两次都不准确**（第一次是 ABI 假象，第二次是 -O 级别）。
> **要真覆盖托管内存路径，单测/差分二进制需 -O1 构建**（CMakeLists 在 Agent 白名单外 → PM 待定） |
| 20 | **符号带版本后缀，检查脚本要允许 `@@libcudart.so.13`** | 用 `nm -D --defined-only \| grep -E " [TtWw] ${s}$"` 会**全部误报缺失**（PM 栽过）→ 正确模式 `grep -E " [TtWw] ${s}(@|$)"` |
| 21 | **行数一律用 WSL 的 `wc -l`** | PowerShell 的 `Get-Content \| Measure-Object -Line` 与 `wc -l` 差过 **257 行**（779 vs 1036）→ 交付说明里的行数别用 PowerShell 数 |
| 22 | **ctypes/typedef **少传一个参数** = 垃圾参数 = rc=1 假象**（2026-12-05，SA-0045 发现、PM 复核确认） | `cudaMallocManaged` 官方是 **3 参**、`cudaMallocArray` 是 **5 参**；探针/单测的 typedef 少一个 → 第 N 参是栈上垃圾 → **返回码全错**，进而得出「机器不支持某能力」的**错误结论**（第 19 条坑就是这么来的）。→ **核签名要数参数个数**，与 `cuda_runtime_api.h` 逐一对；「机器不支持 X」这种结论**必须先排除 ABI 假象**才能写进台账 |
| 23 | **PM 写的驱动导出表也会错**（第 6 次「记录不可全信」） | `cuDeviceFlushGPUDirectRDMAWrites` **不存在**，但 **`cuFlushGPUDirectRDMAWrites` 存在**（少一个 `Device`）；`cuDeviceRegister/UnregisterAsyncNotification` **存在**。→ **dlsym 前逐字核导出表**；实现里**每个驱动入口单独判空**（猜名字会静默拿到 `nullptr`） |
| 24 | **「驱动比 runtime 宽」的地方，透传会露馅** | `count > 13`：官方 **1** / 驱动 **0**；texture 的 desc 校验：驱动没有 desc 概念（3 通道 → 驱动 1 / 官方 20；全 0 desc → 驱动 **0** / 官方 20）→ **必须自挡**。且**校验顺序在不同符号上相反**（graph mem 是 device 先判；texture/atomic/NvSci/async 是指针·desc·callback 先判）→ **不能套同一模板** |
| 25 | **`EXPECT_EQ(f(), g())` 里不要放有副作用的调用** | 「对同一句柄注销第二次」官方与驱动**都段错误**；SA-0047 在两个 `EXPECT_EQ` 里各调了一次注销 → 第二次崩。→ **先存变量再比较** |
| 26 | **枚举名字必须从头文件原文抄；扫描类探针必须先确认枚举的完整值域**（2026-12-05，SA-0047 自查） | v1 把 `cudaChannelFormatKind` 的上界记成 **17**（实际 **31**，`driver_types.h:1129-1163`）→ 扫描只扫到 17 → 漏了 18..31 整族块压缩 → 得出「官方表与文档矛盾」的**错误结论**。→ **发现反常时先怀疑自己的前提**；这与第 23 条（PM 写的事实也要复核）**互为镜像** —— Agent 写的结论同样要复核 |
| 27 | **不要在持锁脚本里跑 `sudo` / `apt-get`**（2026-12-06，SA-0072 撞到的硬阻塞） | SA-0070 的 `run_gdb.sh` 在 `flock` 持有 GPU 锁时跑 `sudo apt-get install gdb` → 非交互环境下**永远等密码** → 锁变死锁 25+ 分钟，还顺带死锁了 SA-0070 自己的 probe。判定孤儿的办法：**进程树向上到 `/init`** = 没人会再管它。→ **缺工具就报告，不要装**；持锁脚本里禁止任何交互式命令 |
| 28 | **GPU 锁死锁的排查顺序**（2026-12-06） | ① `flock -n` 试探；② 遍历 `/proc/*/fd` 找持有者**与排队者**（fd 打开 ≠ 持有）；③ 看 `ppid` 是否 `/init`（孤儿）；④ **孤儿才杀，合法持有者不能动**（杀了等于破坏别人的串行纪律） |

## 4. 剩余的 `W` 按族分布（批次 E/F 排期用）

> 口径：`libcudart` 官方导出 422 个里还剩的 `W`（SA-0036 之后 = 293；**SA-0040 之后 = 254**）：
> **默认流变体 42**（等基名落地）· **图族 102**（批次 A）· **其它 157**（下面这张表）。
> ⚠️ 下表是 **SA-0036 之后**的快照，**没有**扣掉 E1/E2a 已做掉的（显存池 20 与 mem 族的 9 个）→
> **以 §4.1 的台账为准**。

| 族 | 个数 | 说明 |
| --- | --- | --- |
| mem / 拷贝 | 29 | `cudaMemset2D/3D`、数组拷贝、符号拷贝、`cudaMemAdvise`、`cudaMemPrefetch*`、`cudaMemDiscard*`、`cudaMalloc3D`、`cudaMallocPitch`、`cudaMemcpyBatchAsync` … |
| 其它 | 27 | 含 `__cuda*` 内部接口（**永久只转发**）、`cudaGetExportTable`（已转发）、`cudaGetDriverEntryPoint`（已转发）… |
| device | 22 | limits / cache config / flags / 属性查询 / `cudaDeviceGetGraphMemAttribute` … |
| **显存池** | 20 | `cudaMallocAsync` / `cudaFreeAsync` / `cudaMallocFromPoolAsync` + `cudaMemPool*` 14 + `cudaMemSet/GetMemPool` + `cudaDevice*MemPool` + `cudaMemPoolTrimTo` … |
| EGL / GL | 18 | **永久只转发**（依赖宿主的 EGL/GL 互操作） |
| 外部内存 / 信号量 | 8 | `cudaImportExternal*` / `cudaDestroyExternal*` / `cudaExternalMemoryGet*` / `cudaSignal/WaitExternalSemaphoresAsync` |
| library | 8 | `cudaLibrary*`（cuDNN / cuBLASLt 内部用） |
| array / 纹理 | 7 | `cudaArrayGet*` / `cudaMipmappedArrayGet*` / `cudaGetChannelDesc` |
| logs | 5 | `cudaLogs*`（CUDA 12.5+ 日志系统） |
| 指针属性 / 符号 | 4 | `cudaPointerGetAttributes` / `cudaGetSymbolAddress` / `cudaGetSymbolSize` / `cudaGetKernel` |
| host / 上下文 | 2 | `cudaHostGetDevicePointer` / `cudaHostGetFlags` |
| profiler | 2 | `cudaProfilerStart` / `cudaProfilerStop`（**驱动侧在另一个库** `libcupti`） |

> **建议的切法**（每批 10–15 个，按「同族 + 同实现难度」）：
> **E1** 显存池 20 → **E2** mem/拷贝 29（拆 2 批）→ **E3** device 22（拆 2 批）→
> **E4** 外部内存/信号量 8 + 指针属性 4 + host 2 → **E5** library 8 + array 7 →
> **F** logs 5 + profiler 2（只转发）→ **永久** EGL/GL 18 + `__cuda*`（只转发，逐个记原因）。

### 4.1 实际执行台账（**这一张才是当前事实**）

| 批次 | 任务书 | 符号数 | 状态 | 结果 |
| --- | --- | --- | --- | --- |
| **E1** 显存池 | `SA-0038` | 20 | ✅ 验收 | 全部自研；libcudart **T 148→159** |
| **E2a** 2D/3D memset + array 拷贝 | `SA-0040` | 9 | ✅ 验收 | 全部自研（3D memset 与 array 拷贝**自己拼**）；**T 159→168** |
| **E2b** array / mipmapped 对象 | `SA-0041` → **`SA-0048`** | 13 | ✅ 验收 | 全部自研（分配族**自己拼**：自建 channel↔`(format,channels)` 两张映射表，48 种 desc 无损 round-trip）；**T 194→207** |
| **E2c** UVM / 批量 | `SA-0042` → **`SA-0049`** | 13 | ✅ 验收 | 13 个全自研（驱动直通）；**T 168→181**；⚠️ 本机**无 UVM** → 行为验证只到返回码 |
| **E2d** `_ptsz` 收口 + 符号拷贝 + peer | `SA-0043` → **`SA-0050`** | 15 | ✅ 验收 | 13 个 `T`（B 组两个基名**显式转发 + 记录原因**）；**T 181→194** |
| **E2e** 修 `ISSUE-0002`（校验顺序） | `SA-0044` | 5（已 `T`） | 🟡 **在途** | 只改 5 个入口的校验顺序（官方 **21** / 我们 **400**） |
| **E3a** device 的 limit/cache/flags/PCI/指针属性 | `SA-0045` | 12 | 🟡 **在途** | `cudaDevice{Get,Set}Limit` `cudaDevice{Get,Set}CacheConfig` `cudaDevice{Get,Set}SharedMemConfig` `cudaGet/SetDeviceFlags` `cudaInitDevice` `cudaDeviceGetPCIBusId` `cudaDeviceGetByPCIBusId` `cudaPointerGetAttributes` |
| **E3p** `cudaGetDeviceProperties` + `cudaChooseDevice` | `SA-0046` | 2 | 🟡 **在途** | **工作量最大的一批**：`cudaDeviceProp` 上百字段逐个填 + 逐字段与官方比对；框架启动必读 |
| **E3m** device 零散能力 + 「驱动没导出」的那几个 | `SA-0047` | 11 | ⚪ **待发**（等 **`SA-0050`** 的 B 组结论） | 6 个自研（纹理宽度 / 图显存属性 / 原子能力 / NvSciSync）+ 5 个**显式转发并记录原因** |
| **E4** 外部内存/信号量 8 + 指针属性 4 + host 2 | 待发 | 14 | ⚪ | — |
| **E5** library 8 + array/纹理 7 | 待发 | 15 | ⚪ | — |
| **A** 图族 102 | 待发 | 102 | ⚪ | 拆 A1/A2/A3 |
| **F** logs 5 + profiler 2 | 待发 | 7 | ⚪ | 只转发（原因逐个记） |

> **E2 三批验收后的事实（2026-12-05）**：libcudart **T 207 / W 215 / missing 0**；
> 四库合计 T **221**、已实现率 **13.9%**；差分 **cudart 338/338 用例 · 574/574 检查项**、
> cublas 47/47、cudnn 14/14（全 PASS）；全量单测 **483 / 0 / 5**。
> 提交链：`98249aa`（E2c）→ `b400093`（E2d）→ `47120ef`（E2b + 差分 + 全量表）。

> **E2b/E2c/E2d 是本项目第一次三个 Agent 同时在途**（AGENTS.md §0.5 / R14 的上限）。
> 隔离手段：① 文件白名单互不重叠；② 实测表各写 `docs/reports/surface/SA-00XX.md`
> （**不共用** `docs/runtime-surface.md`，否则三个 Agent 改同一个文件必冲突）；
> ③ GPU 单测用 `flock /tmp/opencuda-gpu.lock` 串行化 —— **不靠 Agent 之间通信**（守住 R2），
> 也**不**替换官方库（守住 R5/R7/R8）。

**写 E3 任务书时取证到的驱动事实**（`nm -D /usr/lib/wsl/lib/libcuda.so.1` + `cuda.h` 行号）：

| 事实 | 影响 |
| --- | --- |
| **驱动侧没有 `cuDeviceGetLimit` / `cuDeviceSetLimit` / `cuDeviceGetCacheConfig` / `cuDeviceGetSharedMemConfig`** —— 只有 **context 级**的 `cuCtxGetLimit` / `cuCtxSetLimit` / `cuCtxGetCacheConfig` / `cuCtxSetCacheConfig` / `cuCtxGet|SetSharedMemConfig`（后两个驱动侧也标了 `__CUDA_DEPRECATED`） | runtime 是 **device 级**、驱动是 **context 级** → **语义不对等**，与 §3 第 14 条（peer）同一类坑 → 必须实测「查的是哪个 context」 |
| `cuCtxGetLimit(size_t*, CUlimit)` 与 `cuCtxSetLimit(CUlimit, size_t)` **参数顺序相反** | 抄错就是静默错位 → 单测要覆盖 |
| `CUlimit` 有 **10** 个成员（`0x00..0x09` + `CU_LIMIT_MAX`），**`cudaLimit` 只有 7 个**（`0x00..0x06`），且 `0x07/0x08/0x09`（`SHMEM_SIZE` / `CIG_ENABLED` / `CIG_SHMEM_FALLBACK_ENABLED`）**只能查不能设** | 越界与「只读 limit 去 set」的返回码必须实测 |
| **没有** `cuChooseDevice` | `cudaChooseDevice` 只能**自己按 `cudaDeviceProp` 比较** → 必须与 `cudaGetDeviceProperties` **同批**做 |
| ~~没有 `cuDeviceFlushGPUDirectRDMAWrites`、没有 `cuDeviceRegister/UnregisterAsyncNotification`~~ → **⚠️ 已推翻（2026-12-05，SA-0047 实测 + PM 复核）**：驱动导出的是 **`cuFlushGPUDirectRDMAWrites`**（**少一个 `Device`**）、**`cuDeviceRegisterAsyncNotification` / `cuDeviceUnregisterAsyncNotification` 都有** | → E3m 实际是 **9 自研 + 2 转发**（不是任务书写的 6+5）；只有 `cudaGetSymbol{Address,Size}` 维持转发（驱动确实没有等价物）。**教训：PM 写的导出表也要逐字核 —— 猜名字 `dlsym` 会静默拿到 `nullptr`** |
| `cuDeviceGetProperties` 存在但 **`__CUDA_DEPRECATED`** 且填的是老结构 `CUdevprop` | **不能**用它做 `cudaGetDeviceProperties` → 主路径是 **`cuDeviceGetAttribute`**（`cuda.h` 里 265 个 `CU_DEVICE_ATTRIBUTE_*`）+ `cuDeviceGetUuid_v2` + `cuDeviceGetName` |
| `struct cudaPointerAttributes` 在 **`cuda_runtime_api.h:8397`**（**不在** `driver_types.h`） | 布局靠 `static_assert` 钉死，别按 CUDA 11 的记忆写 |


### 4.5 路线图决策（2026-12-06，人类拍板）

> 原话要点：「**拆分并不能代表可靠，继续夯实**」→「**集成深化，把已有的 cuda-x 函数也夯实**，
> 否则 cuda-x 不靠谱而贸然进 stage-3 极大可能返工」→「**这两项夯实完成后自动进入 stage-3，无需授权**」
> →「我是一个喜欢**步步为营**的人」。

| 阶段 | 内容 | 状态 |
| --- | --- | --- |
| **A 夯实 runtime** | -O1 测试构建（解锁托管内存覆盖）；差分欠账清零；harness 继续修；libcudart 收尾（logs 族） | 🟡 在途 |
| **B 集成深化 + 夯实 CUDA-X** | 真实模型跑通（不只最小冒烟）；**cublas/cublasLt/cudnn 已实现的符号**用差分夯实（不靠谱就返工在 stage-3 之前） | ⚪ 待 A |
| **C stage-3** | cublas 217 missing / cublasLt 135 / cudnn 4 → **自动进入，无需授权** | ⚪ 待 B |

**纪律**：步步为营 —— 每个阶段验收全绿才进下一个；阶段 B 的「夯实 CUDA-X」指**已实现**的那批
（cublas 4 / cublasLt 7 / cudnn 3），不是 stage-3 的新符号。

### 4.4 集成冒烟（SA-0058，2026-12-05）的事实

> DoD 第 1 条（「让三大框架跑在 OpenCuda 上」）的**第一次真实检验**。报告：`docs/reports/surface/SA-0058.md`。

| 事实 | 值 |
| --- | --- |
| 框架 | **torch 2.14.1+cu130**（已装）；**TF 2.22 实测为 cu12**（`nvidia-cuda-runtime-cu12`）→ soname 不同，**无法纳入 cu13 栈** → 冒烟只覆盖 PyTorch |
| 冒烟 | 11 步 × 3 栈（官方基线 / 换 cudart / 换四件）**全 OK，零崩溃零错误码**；还原校验三阶段全过 |
| 自研被走到 | `graph_capture_local_count=3~4`、cublas GEMM 钩子=1、matmul 数值指纹与官方不同 → **不是碰巧全转发** |
| torch 调用图 | 105 行：**T=68（64.8%）/ W=34 / 非承载=3** |
| 定种子比对 | RNG 与 D2D 拷贝**逐位一致**；matmul 差**恰好 2 ulp**（相对 1.3e-7）= 自研 fp32 GEMM 累加顺序 → **在 `rtol=1e-5,atol=1e-4` 容差内 → 非缺陷** |
| 缺陷清单 | **0 个崩溃级**；3 条建议 ISSUE（coverage status 脱节 / 观测钩子盲区 / manifest 陈旧） |
| PM 后续 | coverage.csv status 53 行已用 SSOT-2 回填；manifest 加固**延后**到在途清零；图族 A1 落树后如需覆盖它要重跑冒烟 |

⚠️ **`local_count=0` ≠ 没走自研**：核心模块（malloc/memcpy/stream）没有计数钩子 →
判定要走四重证据链（`nm` T/W + `/proc/maps` + 转发日志 + 有钩子的模块）。

### 4.2 供应商与闸门（2026-12-04 起）

人类已把模型从 **MiniMax** 切到 **`strata/iq3_s`** → **§0.4 的额度闸门不适用**
（该节自己写明「仅当模型来自 MiniMax 供应商时适用」）。
**仍然生效的是 §0.5 / R14 的并发闸门**：同时在途 Sub Agent **≤ 3**。
→ 派单前不再跑 `tools/quota/minimax_quota.py`；**改派单前数在途会话**。

### 4.3 ⚠️ 换模型会**取消**在途 Sub Agent（2026-12-05 实测）

人类第二次换模型（`strata/iq3_s` → **`strata/qwen4-35b`**，上下文 **1M**，
目的是「Sub Agent 不用频繁压缩上下文」）时，**三个在途 Agent 全部被取消**。
盘上留下的东西：

| 批次 | 原会话 | 盘上残留 | 重派 |
| --- | --- | --- | --- |
| E2b | `SA-0041` | **零落盘** | **`SA-0048`**（从零开始） |
| E2c | `SA-0042` | `uvm_batch.cc` **767 行**（13 个符号全有定义，**从未编译/测试**）+ `uvm_batch.h` 60 行 | **`SA-0049`**（**先复核再收尾**，不许盲目相信既有实现） |
| E2d | `SA-0043` | `async_ptsz_peer.h` 54 行（9 个声明），**无 `.cc`** | **`SA-0050`**（从头实现，头文件可复用） |

**处置规则**（PM 已按此执行）：

1. 旧行**不删**：`status` → **`interrupted`**，加 `interrupt_reason`（「模型切换 → 会话被取消，非违规」）
   与 `interrupt_state`（盘上有什么）；
2. 重派**用新登记 ID**（`SA-0048/49/50`）+ `supersedes` 指向旧 ID，`task` 与任务书**不变** →
   任务台账与登记表都能追到「同一件事换了谁做」；
3. **有半成品时不重写成「干净的一批」** —— 半成品是**情报**（哪怕错），新 Agent 的任务是
   **先判它能不能用**，判据是「能不能通过新 Agent 自己写的单测」，不是「看着像不像」。

**教训（应写进 AGENTS.md 或至少写进派单习惯）**：
**不要在三个 Sub Agent 在途时换模型** —— 换模型等价于「取消 + 丢上下文」，
而且**被取消的 Agent 已经写了一半文件**（这正是 §0.5 里「静默排队比报错更难排查」的同一类代价）。
→ 换模型的正确时机：**在途为 0 时**，或者**先让 PM 把半成品状态记盘**再换。


---

## 5. 「**永久只转发**」的 45 个符号（原因已**逐个**记进 `full_surface.csv` 的 `notes`）

> AGENTS.md §3.3：「转发只保留给少数『无法自研』的符号 … 且**必须逐个记录原因**」。
> → 已全部落到 `docs/callgraph/full_surface.csv` 的 `notes` 列（**生成器会 carry-over，不会丢**）。

| 组 | 个数 | 为什么不能自研 |
| --- | --- | --- |
| `__cuda*` 内部接口 | 10 | runtime **内部**的注册/记账接口（fat binary 注册、模块初始化、调用配置栈）。复刻它 = 复刻 runtime 的内部状态表 → **静默改变行为**（比转发更糟）；且 CUDA 13.0 的公开头文件里**没有**这些声明 → 只能按 ABI 规则原样转发 |
| EGL / GL 互操作 | 29 | 依赖**宿主**的 EGL / OpenGL 上下文（如 `cudaGLSetGLDevice` 需要当前 GL 上下文；EGL 流消费者/生产者要与宿主 EGL 同步）→ 没有宿主的图形栈就**无从复现**其语义 |
| 纹理对象（已废弃） | 5 | **已废弃**的纹理对象 API（CUDA 12 起被纹理引用 API 取代）→ 自研无收益且要复刻一堆废弃语义 |

> ⚠️ 这 45 个符号在 `full_surface.csv` 里是 **`W`（转发）**，**不是** `T` ——
> 它们是**终局的合法归宿**（ADR-005 §3.3），不是「还没做」。
> 判据见 AGENTS.md §3.4 第 5 条：`missing = 0` 且**每个转发都有记录在案的原因**。

---

## 6. 下一批的**事实底稿**在哪（省得从零查）

| 要做的事 | 现成的底稿 |
| --- | --- |
| 查 runtime → 驱动的映射、版本后缀 | `tools/runtime_survey/gen_driver_mapping.py`（只读公开头文件 → 净室） |
| 查结构体宽度 | `tools/runtime_survey/struct_sizes.cu`（nvcc 实测） |
| 查官方导出了哪些变体 | `docs/runtime-surface.md` §C7/C8（官方改名表） |
| 查某个符号的实测行为 | `docs/runtime-surface.md` 各族的小节（每族都有实测表） |
| 查「这个符号该自研还是转发」 | `docs/callgraph/full_surface.csv` 的 `notes` 列 + `docs/agents/registry.jsonl` |
