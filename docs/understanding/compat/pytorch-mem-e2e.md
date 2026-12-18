# docs/understanding/compat/pytorch-mem-e2e.md

> **族**：独立基座兼容层（compat）· PyTorch 内存路径 E2E。**状态**：SA-0159 首稿（2026-12-18）。
> 前置 = `cudart-build.md`（SA-0158：42 符号 + soname + 版本节点 + 线程模型）+
> `mem.md`（SA-0157：内存面 + 句柄同一性 + 线程模型设计）。
> 六段式（目标边界 / 黑盒模型 / 差分验证记录 / 开放问题 / 坑 / 来源），每条结论标来源。
> PM 策展；SA 经 PM 提交发现。**附录 A = SA-0160（compat-launch）建议**。

---

## 1. 目标边界

**本单（SA-0159 / T-foundation-pytorch-mem-e2e）= 里程碑：第一次让真 PyTorch
跑在自己的基座上（内存路径）**：

- **加载器现实修正（本单最大发现）**：CPython 以 **RTLD_NOW** dlopen 扩展
  （`sys.getdlopenflags() == 2`，venv 实核）→ `import torch` 在**加载期**就要求
  依赖闭包内全部 cudart 符号存在——SA-0158 §2.1 结论 3「惰性绑定，缺失符号
  不阻塞加载」**只对 exec 直跑/RTLD_LAZY 消费方成立，对 Python 导入路径不成立**
  （§2.1 证据链）。torch._C  eager 闭包（32 库，readelf 遍历）引用 **104** 个
  cudart 符号；torch/lib 全域（含惰性加载的 libtorch_cuda_linalg.so）引用
  **106** = SA-0158 的 96 公开 + **10 个 `__cuda*` 内部符号**（SA-0158 盘点
  grep 模式 `(cuda|cu)[A-Z]` 匹配不了下划线前缀，整族漏计；另 `cudaMemcpy2DAsync`
  被含数字的 `[A-Za-z]*` 过滤漏掉——两处盘点缺口本单补正）。
- **导出面 42 → 106**（存在性由 RTLD_NOW 强制；行为按单内 bounded 原则分三层）：
  - **T1 真实现 ×6**（对照探针全过）：cudaPointerGetAttributes /
    cudaProfilerStart / cudaProfilerStop / cudaDeviceGetPCIBusId /
    cudaStreamGetCaptureInfo（迭代 2 晋升，torch init 实踩）/
    cudaGetDriverEntryPointByVersion（迭代 2 晋升，torch init 实踩）；
  - **T2 簿记 ×8**（纯宿主侧，无驱动调用——dlopen 构造器安全）：
    `__cudaRegisterFatBinary/End/Function/Var/UnregisterFatBinary`（nvcc fatbin
    注册族，官方惰性加载语义 = 宿主侧记录）+ `__cudaGetKernel`（注册表查找）+
    `__cudaPush/PopCallConfiguration`（per-thread 启动配置栈）；
  - **T3 能力门 ×50**（launch 4 + library/symbol 5 + func/occupancy 5 + graph 11
    + capture 6 + mempool 9 + IPC 5 + peer 2 + 2DAsync 1 + 内部 `__cudaLaunchKernel`
    /`__cudaInitModule` 2）：返回 `cudaErrorNotSupported(801)`，**不触 sticky /
    不触设备 / 不触驱动**——能力声明，SA-0160/0161 边界的具体化。
- **E2E 靶达成**：`import torch` + device_count + 属性 + memGetInfo +
  `torch.empty(cuda)` + `.to('cuda')` H2D + `.cpu()` D2H + `torch.equal` 数据对
  + D2D `copy_` + synchronize——**LD_PRELOAD compat 与官方 cudart 输出逐字节
  一致**（两遍复跑均 IDENTICAL）。
- **kernel 墙第一手数据**（§2.4）：墙在 `__cudaLaunchKernel`（gate 801），且
  **是静默的**——nvcc 启动宏 `(void)` 丢弃返回值 → 内核不跑、torch 无感、
  数据损坏。这是 SA-0160 的第一优先输入。

**不做**（bounded）：kernel 启动实现（SA-0160）；graph/capture/mempool/IPC/peer
真实现（SA-0161+）；venv 文件级替换（E2E 已通，PM 再议决策 3 终态）；全 96 符号
行为深度；多卡/图形/nvshmem-distributed 路径。

**红线遵守**（任务书 §二）：净室 §2（官方名/签名/枚举 = 公开头转录 + 黑盒实测，
行号逐条注源）；绿地（零 forward/OPENCUDA_FORWARD，compat 零 dl*——驱动接入唯一
经 ocrt）；venv 只读（import + nm/readelf 扫描，零改动）；系统官方库不碰
（/usr/local/cuda-13.0 只读链接 TEST-ONLY 探针 = 沿 SA-0157/0158 模式）；
dlsym 纪律（新增驱动符号 cuStreamGetCaptureInfo_v3 / cuGetProcAddress_v2 均
nm + cuda.h 双核，§2.5）；不自行 commit/push；GPU 跑前 nvidia-smi 确认空闲。

---

## 2. 黑盒模型

### 2.1 加载器现实：RTLD_NOW 强制全闭包存在（修正 SA-0158 §2.1 结论 3）

**证据链**（2026-12-18，全部只读实核）：

1. `sys.getdlopenflags() == 2`（= RTLD_NOW）——venv Python 3.12.3 实核；
2. 首次 LD_PRELOAD 冒烟：`import torch` 直接 **ImportError**
   `libtorch_nvshmem.so: undefined symbol: __cudaGetKernel, version libcudart.so.13`
   ——**加载期**失败（非调用期）= RTLD_NOW 全树解析的实证；
3. dlopen(3) 契约：RTLD_NOW 在返回前解析「库本身及其依赖」的全部未决符号。

**闭包扫描**（readelf NEEDED 遍历 + nm，脚本化）：

- torch._C eager 闭包 = **32 库**（torch/lib ×9 + nvidia wheel ×14 + 系统 ×9）；
  引用 cudart 的只有 5 个 torch 库：libtorch_cuda(85) / libc10_cuda(45) /
  libtorch_nvshmem(32) / libtorch_python(26) / libtorch_cpu(6)——nvidia wheel
  库（cublas/cudnn/nccl/...）**零 cudart 引用**（走驱动/dlopen）。
- eager 闭包引用并集 = **104**；torch/lib 全域 = **106**（差集 =
  `__cudaInitModule` + `cudaMemcpy2DAsync`，均只被 **libtorch_cuda_linalg.so**
  引用——该库不在 eager 闭包（惰性加载））。
- **SA-0158 盘点缺口补正**：`__cuda*` 内部族 10 个（`__cudaGetKernel/
  __cudaInitModule/__cudaLaunchKernel/__cudaPush(CallConfiguration)/
  __cudaPopCallConfiguration/__cudaRegisterFatBinary(+End)/__cudaRegisterFunction/
  __cudaRegisterVar/__cudaUnregisterFatBinary`）——SA-0158 grep 模式匹配不了
  下划线前缀；`cudaMemcpy2DAsync`——含数字名被字母类过滤漏掉。**教训入坑②**。
- 绑定模型结论：**「惰性 vs 急切」是消费方 dlopen 标志的属性，不是提供方的
  属性**——exec 直跑二进制（DT 无 BIND_NOW）= 惰性；CPython 扩展导入 = 急切。
  同一个 compat .so 对两类消费方行为不同。

**推论**：LD_PRELOAD 路线下 `import torch` 要过，106 符号必须全部存在。
「按首个报错逐个补」在急切绑定下 = 每次只暴露一个缺失符号的 ~30 轮重建——
nm 盘点一次到位是正确工程（本单照此执行，任务书 OQ-24 的「逐个补」前提被
RTLD_NOW 现实修正）。

### 2.2 三层行为设计（存在性强制，行为分档）

| 层 | 符号数 | 行为 | 依据 |
|----|--------|------|------|
| T1 真实现 | 6 | ocrt/驱动接线 + 对照探针 | 内存路径实踩（§2.3）或任务书预期热点 |
| T2 簿记 | 8 | 纯宿主侧记录（注册表 + TLS 配置栈），无驱动调用 | 官方惰性加载语义：注册 = 宿主侧记录，物化推迟（公开文档）；且必须在 dlopen 构造器期可用（早于任何 init） |
| T3 能力门 | 50 | 返回 801，不触 sticky/设备/驱动 | SA-0160/0161 边界；「能力声明不是设备错误」——sticky 污染会让 probe-and-ignore 消费方误判（设计决策，OQ-29 交 PM 复核） |

**T2 设计要点**：fatbin 镜像**不解析**（官方解析——已记录分歧：对调用方仅
句柄回环可观测）；`__cudaGetKernel` 命中 → 记录指针作不透明 token（**非**设备
kernel 句柄——launch 已门控，SA-0160 换真句柄）；未命中 → **98
cudaErrorInvalidDeviceFunction + 回写入参地址**（官方实测行为，§2.5）。
Push/Pop = per-thread 配置栈（深度帽 64，torch stub 实际深度 1）。

**T3 门控契约**（x159 X7 轴验证）：dlsym 全在、恒返 801、sticky 恒干净、
不崩。门 = 可观测的墙：内存路径若踩到，框架拿到干净的 801 而非静默损坏
（**但** nvcc stub 路径例外——宏丢返回值，见 §2.4）。

### 2.3 torch 初始化路径地图（E2E 阶段 × gate trace 实测）

```
stage 1  import torch        → 加载器解析 106 符号（RTLD_NOW）
                              → ELF 构造器跑 nvcc fatbin 注册
                                 （__cudaRegister* 簿记被真实调用——无 gate 行）
stage 2  device_count        → 基础 init（GetDeviceCount/Properties/Attribute/
                                 SetDevice——SA-0158 已对齐面，全过）
stage 3  get_device_properties → torch._C._cuda_init()：
                                 · cudaGetDriverEntryPointByVersion ×35 次查询
                                   （v12000-v12090：VMM 族 cuMemAddressReserve/
                                   Map/Create/SetAccess/Unmap/Release/...、
                                   multicast v12030、green-ctx v12080、
                                   logs v12090、cuDeviceGet/GetAttribute/
                                   cuMemGetAddressRange/cuMemsetD32Async/
                                   cuStreamWriteValue32/cuGetErrorString...）
                                 · cudaStreamGetCaptureInfo（迭代 1 的墙点）
stage 4-9  内存路径           → 全干净（cudaMalloc/Async memcpy/sync——
                                 SA-0157/0158 已对齐面，零 gate 命中）
stage 10 （取证门控）          → 内核墙（§2.4）
```

**entrypoint 35 查询 = torch 的分配器能力发现**（VMM/multicast/greenctx/logs）
——经驱动 `cuGetProcAddress_v2` 透传后 torch 拿到真指针或干净的 not-found →
优雅降级（E2E 全过证实）。SA-0161（mempool/async 单）注意：torch 2.14 的
分配器后端选择经此 API 探测。

### 2.4 kernel 墙（第一手数据，SA-0160 核心输入）

**墙位置**：`__cudaLaunchKernel`（T3 门，801）。torch 内核启动走 **nvcc stub
路径**：`__cudaGetKernel(stub)` → `__cudaPushCallConfiguration` →
`__cudaPopCallConfiguration` → `__cudaLaunchKernel`（crt/host_runtime.h:128-143
宏链，公开头可见）。

**墙是静默的（关键安全发现）**：宏对启动结果 `(void)` 强转丢弃 → 门的 801
**到不了 torch** → 内核不跑、torch 无感继续 → **数据损坏**。实测
（2026-12-18，compat 侧）：

```
torch.full((4,), 7.0, device='cuda') → x0=0.0 sum=0.0   （期望 7.0/28.0）
torch.arange(1., 9., device='cuda').sum() → 0.0          （期望 36.0）
官方对照：x0=7.0 sum=28.0 arange_sum=36.0                 （内核真跑）
```

**假阴性教训**：新 cudaMalloc 内存读作全零 → 用 `torch.zeros` + checksum 探墙
会得「WALL-NOT-HIT」假象（本单 stage-10 v1 探针即中招，已改数据验证型：
`full(7.0)` 非零常数 + 期望和判别）。**探墙必须验证数据，不能只捕异常。**

**未决**：墙时刻 `__cudaGetKernel` 是命中（torch 构造器真注册了 stub → 簿记
表有项）还是未命中（98+echo）——一次性 trace 不区分，SA-0160 需加计数插桩
（决定簿记表在启动链中的真实角色）。公开 `cudaLaunchKernel` 路径（torch C10
显式启动）应为**响墙**（C10_CUDA_CHECK 用返回值 → 801 会抛）——本单未观测到
（torch 内核走 stub 路径），SA-0160 验证。

### 2.5 官方行为矩阵（黑盒转录，2026-12-18，TEST-ONLY 探针）

#### 2.5.1 cudaPointerGetAttributes（OQ 级热点，真实现依据）
| 指针类 | ret | type | device | devicePointer | hostPointer |
|--------|-----|------|--------|---------------|-------------|
| cudaMalloc 设备 | 0 | 2 Device | 0 | ==ptr | **NULL** |
| cudaHostAlloc pinned | 0 | 1 Host | 0 | ==ptr | ==ptr |
| malloc 堆 / 栈数组 / NULL / 垃圾(0x10) | **0** | 0 Unregistered | **-2**（观测哨兵，无公开名） | NULL | ==ptr 回显（NULL 仍 NULL） |
| attributes==NULL | 1 | — | — | — | —（sticky 双侧 =1） |

- 公开文档注（cuda_runtime_api.h:8390-8392）：「CUDA 11.0 起传宿主指针 →
  Unregistered + cudaSuccess」——runtime 比驱动宽容（OQ-13 同款模式：驱动
  cuPointerGetAttribute 拒绝裸宿主，runtime 不拒绝）。
- **reserved[8] 官方覆写为内部值**（oq24c 字节 dump：[0..6] 进程内稳定的
  库/栈/堆指针、[7] 每调用变化——ASLR 依赖、本质不可复现；字段文档「Must be
  zero」，无消费方读它）。compat 选择**不触碰**（最小动作；调用方预零则保持
  零）——已记录分歧（OQ-30）。**设计探针 P1 的 `!=0` 检查分不清「0xAA 存活」
  与「写入非零」——必须按预填模式做类型正确的逐字节比较**（坑③）。
- managed（CU_MEMORYTYPE_UNIFIED→Managed）映射**本机不可观测**（WSL
  cudaMallocManaged 失败 ret=1）——按公开字段文档实现（UVA 同址），待可观测
  主机复核（OQ）。

#### 2.5.2 Profiler / PCIBusId
- cudaProfilerStart/Stop（无工具）= 0/0（公开文档 `\return cudaSuccess` 一致；
  本构建无 profiler 后端 → 观测即平价）。
- cudaDeviceGetPCIBusId：WSL 驱动**无 cuDeviceGetPciInfo\* 导出**（OQ-26 前提
  证实），但官方成功返回 `"0000:01:00.0"` = 属性 50/33/34（domain/bus/device）
  按 `%04x:%02x:%02x.0` 组装——**OQ-26 解**：官方 runtime 与本文同样从设备
  属性取值（SA-0158 E-D5 已平价）。function 位无属性可源 → 观测常量 0
  （多 function 设备注意项）。

#### 2.5.3 内部启动族
- `__cudaGetKernel` 未命中 = **98** + **回写入参地址到出参**（X4 实测：
  官方出参 == 输入 0x1234；compat 已对齐）。命中 = 0 + token。
- `__cudaPushCallConfiguration` = 0；`__cudaPopCallConfiguration` 回环精确
  （grid/block/sharedMem/stream 全写）；**空栈 pop = 52
  cudaErrorMissingConfiguration + 入 sticky**（双侧一致）。

#### 2.5.4 cudaStreamGetCaptureInfo（非捕获流）
- ret=0，**只写 status（=None）**；id/graph/deps/edgeData/numDeps **不写**
  （调用方哨兵存活）——官方与驱动 v3 透传同形（写奇偶一致，X8 验证）。
- **无效句柄（0x10）→ 官方直接段错误**（不校验，UB 契约）——compat 驱动
  透传会校验返错：**UB 轴上的有意分歧**，垃圾句柄轴从对照中剔除（无法对照
  崩溃）。

#### 2.5.5 cudaGetDriverEntryPointByVersion（= 驱动 cuGetProcAddress 透传）
- 已知符号：ret 0 + status 0 + fn = **驱动函数地址（与 compat 透传指针逐一
  相等**，X9 实核 0x750726e92e80）。
- 未知符号：ret **0** + status 1 + fn NULL（**不是错误返回**——官方归一化）。
- version < 符号引入版：ret 0 + status 2 + fn NULL。
- version > 驱动版本：ret **1**（InvalidValue），status/fn **不写**。
- **驱动 `cuGetProcAddress_v2`（5 参）归一化与官方 runtime 完全一致** →
  纯透传 = 平价（无需自建归一化层）。**基名 `cuGetProcAddress` 是旧 4 参
  血统（无 status 出参，cuda.h:25830）——绑错基名 → status 永不写**（X9 抓到，
  坑⑥第五次适用：nm 双导出还不够，须读 cuda.h 版本化 API 区选血统）。

### 2.6 线程/init 模型注记

- T2 簿记**永不 compat_ensure**（dlopen 构造器期必须可用——早于任何驱动
  init；官方注册同为宿主侧）；互斥锁 = 静态初始化 pthread_mutex。
- T1 真实现沿 SA-0158 模式：compat_ensure + 失败入 sticky。
- T3 门不触任何状态。
- torch 多线程工作负载：SA-0158 线程模型（M1-M4）经本单 106 符号构建回归
  （mt 4/0）未破坏；簿记表互斥 + TLS 配置栈与模型相容。

---

## 3. 差分验证记录

**环境**（2026-12-18，与前五单同机）：WSL2 Ubuntu-24.04.5（kernel 6.18.58.1）·
RTX 4070 Laptop（sm_89，8188 MiB）· 驱动 617.14（UMD 13040）· cudart 13.0.96 ·
gcc 13.3.0 · **PyTorch 2.14.1+cu130（venv /home/lucy/opencuda-venv-manual，
Python 3.12.3，只读）**。
**复跑**：`bash src/foundation/compat/build_compat159.sh --run`（跑前
nvidia-smi 确认空闲；日志 `$HOME/ocrt-compat-build/logs/`，仓库外；venv 路径
可用 `TORCH_E2E_PY` 覆盖）。

| 套件 | 结果 | 覆盖 |
|------|------|------|
| 红线自检 | **PASS** | ①-③ 源级（无 forward/官方头/dl*，含 3 个新 compat 文件）④ 零 CUDA NEEDED ⑤ **导出面 = 恰好 106**（libcudart159.map 对照）+ soname + 版本节点 ⑥ ocrt 零 cudart 引用 |
| compat-mem 回归（SA-0157 探针，对 106 .so） | **86 PASS / 0 FAIL** | 内存族无破坏 |
| compat-ext 回归（SA-0158 探针，对 106 .so） | **224 PASS / 0 FAIL** | 流/事件/设备/pinned/错误串无破坏 |
| compat-mt 回归（SA-0158 探针，对 106 .so） | **4 PASS / 0 FAIL** | 线程模型无破坏 |
| **x159 新探针** | **144 PASS / 0 FAIL** | X1 PGA 矩阵（6 指针类 × ret/type/device/别名/reserved + attrsNULL + sticky）/ X2 profiler / X3 PCIBusId（含字符串）/ X4 GetKernel miss（98+echo 对齐）/ X5 push/pop（回环+空栈 52+sticky）/ X6 簿记功能（注册→命中→注销→未命中）/ X7 门契约（49 门全 801 + sticky 净 + InitModule=1）/ X8 capture-info（写奇偶）/ X9 entrypoint（4 轴 + **fn 指针逐一相等**） |
| **PyTorch E2E（里程碑）** | **A2(compat) ≡ B(official) 逐字节一致 ×2 遍** | stage 1-9：import/count/属性/memGetInfo/empty/H2D/D2H+equal(checksum=549755289600)/D2D/sync |
| A1 LD_DEBUG 证据 | **官方 cudart 零加载** | soname 去重实锤：LD_DEBUG 日志无 nvidia/cu13 路径 |
| C 墙探针（取证） | **WALL-SILENT-SKIP** | §2.4：gate 801 + 宏丢返回值 → 内核静默不跑；entrypoint 35 查询捕获 |
| 稳定性 | **两遍全量复跑逐字节一致** | A2/B 日志跨 run 相同；.so md5 确定性重建相同 |
| 158 构建回归（隔离目录） | **PASS（42 导出）** | 共享源改动（ocrt×4 + ocrt_compat.h 纯追加）不破坏 SA-0158 构建；探针 md5 = SA-0158 记录 |

**产物 md5**（2026-12-18，`$HOME/ocrt-compat-build/artifacts159.md5`）：
`libocrt_compat.so` = `76728b7d1b146d35ba9e5e9aa217c4f1` ·
`ocrt_compat_x159_probe` = `30d66f8044dcadbd1cd5e73ea18273f5`。
**日志**：`$HOME/ocrt-compat-build/logs/20261218-152206/`（run D）+
`20261218-152318/`（run E，稳定性对照）。

**迭代史**（爱迪生记录，失败也是数据）：
- **run A（145313）**：闭包 v1（62 门 + 8 簿记 + 4 真）→ E2E 墙在 stage 3
  （entrypoint + capture-info 门，torch `_cuda_init` 实踩）；x159 105/7
  （探针哨兵比较 bug ×6 + GetKernel 命中 bug + reserved 比较 bug）；回归绿。
- **iter-2**：晋升 2 门为真实现（capture-info → 驱动 v3 透传；entrypoint →
  驱动透传）；修 GetKernel（命中记录指针 bug + 未命中 echo 对齐）；探针
  X8/X9 写奇偶化 + 无缓冲 stdout；墙探针改数据验证型。
- **run B（150737）**：**E2E IDENTICAL**（里程碑）；x159 崩溃（缓冲吞日志）；
  墙探针假阴性（zeros checksum=0 假象）→ E1/E2 判别实验证实**静默墙**。
- **iter-3**：探针崩溃定位（X8 垃圾句柄轴——官方段错误，剔除；X8/X9 写奇偶）；
  X9 暴露 **cuGetProcAddress 基名 = 4 参旧血统** → 改绑 `_v2`。
- **run C（151733）**：138/6（仅剩 X1 reserved——官方泄漏内部值，非 compat
  缺陷）→ oq24c 字节 dump 定案 → 探针语义修正（compat 契约断言 + 官方泄漏
  INFO 化）。
- **run D（152206）**：**全绿**（144/0 + IDENTICAL + 墙数据完整）。
- **run E（152318）**：稳定性复跑确认（逐字节一致 + md5 稳定）。

---

## 4. 开放问题

- **OQ-24（已解，本单）**：PyTorch 初始化触达面 = 106 符号存在性（RTLD_NOW
  强制）+ 6 真实现 + 8 簿记；矩阵见 §2.5。修正记录：SA-0158 §2.1 结论 3 的
  惰性前提对 CPython 导入路径不成立。
- **OQ-28（新，SA-0160 第一优先）**：**静默墙**——nvcc stub 宏丢弃启动返回值
  → 门 801 到不了 torch → 数据损坏无感。SA-0160 要么实现启动、要么把墙做响
  （gate abort？）。若 SA-0160 排期前有人用本构建跑计算 = 静默错数据风险
  （README/文档须警示）。**交 PM 决策**。
- **OQ-29（新，交 PM 复核）**：门**不入 sticky** 的设计决策（能力声明 ≠
  设备错误；避免污染 probe-and-ignore 消费方）——与官方「失败调用置
  last-error」契约的已记录分歧。
- **OQ-30（新）**：reserved 字段分歧——官方覆写为不可复现内部值，compat
  不触碰。无已知消费方（torch 不读）；若出现消费方再议。
- **OQ-26（已解）**：PCIBusId = 设备属性组装（§2.5.2）；WSL 驱动无 PciInfo
  导出不构成障碍；function 位常量 0（多 function 设备未观测）。
- **OQ-25（沿 SA-0158）**：primary-ctx 引用计数无回收；多卡未测（本机单卡）。
- **OQ-27（沿 SA-0158）**：uuid 老驱动环境未测。
- **managed 内存轴不可观测**（WSL cudaMallocManaged 失败）：UNIFIED→Managed
  映射按公开文档实现，待可观测主机复核。
- **无效句柄 UB 轴**：官方 capture-info 对垃圾句柄段错误（不校验）；compat
  驱动透传校验返错——UB 轴有意分歧，已记录。
- **`__cudaGetKernel` 墙时刻命中/未命中**：簿记表是否真被 torch 构造器填充
  未区分（一次性 trace 不计数）——SA-0160 插桩。
- **linalg 面（2 符号在 eager 闭包外）**：`__cudaInitModule`（char 门 (char)1，
  语义未公开不可探测）+ `cudaMemcpy2DAsync`（门；驱动 cuMemcpy2DAsync 存在 →
  SA-0161 晋升候选）。惰性加载 linalg 的完整性未实测轴。
- **OQ-17/15/16/23/1/6（沿前单，不变）**。

---

## 5. 坑（最贵的知识）

1. **RTLD_NOW 修正既有认知**：「惰性绑定，缺符号不阻塞加载」是**消费方
   dlopen 标志的属性**——CPython 扩展导入 = RTLD_NOW = 全闭包加载期解析。
   SA-0158 的结论对 exec 直跑成立、对 Python 导入不成立。**绑定模型必须对
   目标消费方实核，不能跨消费方外推**（坑 11「RPATH 代际」的同族教训：
   消费方属性决定替换/投递行为）。
2. **盘点 grep 双缺口**：`(cuda|cu)[A-Z]` 漏 `__` 前缀内部族（10 个）；
   `[A-Za-z]*` 漏含数字名（cudaMemcpy2DAsync）。**盘点模式用 `.*` 且显式
   含下划线前缀**；盘点结果与下游消费（map/红线）做闭环核对。
3. **reserved 类字段探针要按预填模式做类型正确比较**：`long` 数组与 int
   0xAA 比较恒不等（探针自身 bug，双侧「被改」假象）；`!=0` 检查分不清
   「预填存活」与「写入非零」——**官方实际覆写 reserved 为内部 ASLR 值**
   （字节 dump 定案）。对齐观测前先确认观测手段能分辨假设。
4. **出参对照用「写奇偶」而非裸值**：官方对错误路径/非捕获路径**不写出参**
   （哨兵存活）——裸比较把「双方都没写」判成 FAIL（X8/X9 两轮教训）。
   模式：哨兵预填 → 比较 wrote-or-not → 双方都写时才比值。
5. **探针 stdout 必须无缓冲**：段错误吞掉缓冲输出 = 整轮日志空白（run B
   崩溃无现场）。`setvbuf(stdout, NULL, _IONBF, 0)` 进探针 main 首行。
6. **坑⑥第五次适用（nm 不够，血统要读头）**：`cuGetProcAddress` 基名 = 旧
   4 参（无 status），`_v2` = 现行 5 参——nm 双导出，**绑错基名 → status
   永不写**（X9 抓到）。cuda.h 的 `__CUDA_API_VERSION_INTERNAL` 区藏着旧
   签名；版本化 API 的血统以公开头声明区为准。
7. **静默墙取证**：丢返回值的宏（nvcc stub `(void)` 强转）意味着「返回错误
   码」型门控在 stub 路径**不响**；探墙必须**验证数据**（非零常数 + 期望和），
   不能只捕异常、更不能信新分配内存的零（zeros checksum 假阴性）。
8. **官方 UB 轴无法对照**：无效句柄官方直接段错误（不校验）——对照探针剔除
   垃圾轴，compat 的校验行为记录为有意分歧。「官方崩溃」不是可平价目标。
9. **坑①复发 ×2（新变体）**：注释里 `CUgraph*/CUgraphNode**` 与
   `uint3*/dim3*` 的 `*/` 序列提前终止块注释——**行尾变体**
   （`...CUgraph*/` + 换行）绕过了「后跟字符」的 grep 模式。检测模式用
   `[a-zA-Z0-9_]\*/`（不限后随字符）；写作纪律沿 SA-0158：`xxx-star`。
10. **PowerShell 吃 `$?`/`$L`（坑④家族再确认）**：内联命令变量被展开 →
    一律脚本文件化（本单 27 个临时脚本全走文件）。

---

## 6. 来源

| 结论 | 来源 |
|------|------|
| RTLD_NOW + 闭包 32 库 + 104/106 并集 + linalg 闭包外 | `sys.getdlopenflags()` 实核 + readelf NEEDED 遍历/nm 扫描（脚本 `$HOME/sa0159-work/disc3-5.sh`，日志 `disc*.log`）；ImportError 首跑实证 |
| `__cuda*` 10 符号 + 公开声明/宏链 | 公开头 `/usr/local/cuda-13.0/include/crt/host_runtime.h:69-287` + `crt/device_functions.h:2924-2967` + `crt/device_functions.h:2930` |
| 64 新符号签名/枚举/结构 | 公开头 cuda_runtime_api.h（行号逐条注于 ocrt_compat.h SA-0159 段）+ driver_types.h（cudaMemoryType 1234-1240、cudaPointerAttributes 1618-1664、cudaIpc* 2567-2583、typedef 3023-3266、cudaHostFn_t 1397、captureMode 1429-1433、entrypoint 3668-3676）+ vector_types.h dim3 578-594 + cuda.h（CUpointer_attribute 900-921、CUmemorytype 1110-1115、cuStreamGetCaptureInfo_v3 25789、cuGetProcAddress 24347/25830-25841、CUdriverProcAddressQueryResult 2419-2423）+ cuda_profiler_api.h:102/123 |
| 官方行为矩阵（§2.5 全部） | TEST-ONLY 探针实测：`oq24_official`（P0-P6，设计期）+ `oq24c_reserved`（reserved 字节 dump）+ `ocrt_compat_x159_probe`（X1-X9，144 检查）；日志 `$HOME/sa0159-work/` + `$HOME/ocrt-compat-build/logs/20261218-15*/` |
| torch 初始化路径 + entrypoint 35 查询 + 静默墙 | `torch_mem_e2e.py` stage 1-10 + OCRT_COMPAT_GATE_TRACE 取证 run（e2e_C_wall_probe.log）+ E1/E2 判别实验（diag1）；墙数据 x0=0.0/sum=0.0 vs 官方 7.0/28.0/36.0 |
| E2E 逐字节一致 + A1 soname 去重证据 + 稳定性 | `build_compat159.sh --run` 两遍（logs 20261218-152206 / 152318；e2e_diff.txt = IDENTICAL；A1 cudart_lines = 无官方路径） |
| 驱动符号绑定（cuStreamGetCaptureInfo_v3 / cuGetProcAddress_v2） | `nm -D /usr/lib/wsl/lib/libcuda.so.1` + cuda.h 双核（2026-12-18；ocrt_driver.h/.c 注源） |
| 158 构建回归 | 隔离目录 `OCRT_COMPAT_BUILD=$HOME/ocrt-compat-build-158check` 重跑 build_compat158.sh（42 导出 PASS，探针 md5 = SA-0158 记录） |
| 运行日志与产物 md5 | `docs/reports/2026-12-18-sa-0159-pytorch-mem-e2e.md` |

> 净室声明：以上全部来自**公开头文件声明与文档注释、公开文档语义、black-box
> 实测**（含官方公开 API 输出与内部导出符号行为的观测转录）。未反编译、未提取
> 官方二进制、未读官方实现。compat 构建不给 CUDA include 路径（结构上排除官方
> 头依赖）；对照官方仅经 TEST-ONLY 探针；PyTorch venv 仅只读扫描与 import，
> 零改动；系统官方库目录未触碰。

---

## 附录 A：SA-0160（compat-launch）建议——还差什么（诚实清单）

**本单已备**：
- 106 符号存在面（RTLD_NOW 闭包完整）+ 注册簿记表（compat_reg.c：fatbin
  记录 + host stub → deviceName 映射 + token 机制）+ TLS 配置栈（Push/Pop 已
  平价）——**启动链的宿主侧半程已就位且被 torch 构造器真实走过**；
- 墙的精确定位：`__cudaLaunchKernel`（stub 路径）+ 公开 `cudaLaunchKernel`
  族（C10 路径，响墙待验证）；
- ocrtLaunchKernel 自 SA-0156 已在（驱动 cuLaunchKernel 接线 + 参数/extra
  双语义 + 0 维拒绝实测）——**设备侧半程的地基已有**；
- 门契约探针模板（x159 X7）= 各族晋升时的对照范式；
- entrypoint 35 查询捕获（torch 分配器能力发现面）= SA-0161 的输入。

**SA-0160 步骤建议**（按依赖序）：
1. **先把墙做响（OQ-28，第一优先）**：若启动实现不能立即落地，
   `__cudaLaunchKernel` 门应 abort + 明确消息（静默数据损坏 > 崩溃）。
   PM 决策项。
2. **注册物化**：簿记表现在只存指针——解析 fatbin 镜像（官方解析；本单已
   记录「不解析」分歧）→ 驱动 `cuLibraryLoadData`（WSL 驱动已实核导出）→
   `cuLibraryGetKernel`/`cuModuleGetFunction` → token 升级为真句柄。
   `__cudaGetKernel` 命中路径即启动链入口。
3. **GetKernel 命中/未命中插桩**（OQ：torch 构造器是否真填了簿记表——
   决定第 2 步的输入来源）。
4. **启动接线**：`__cudaLaunchKernel(kernel-token, grid, block, args, smem,
   stream)` → ocrtLaunchKernel（已有）；公开 `cudaLaunchKernel/ExC/
   CooperativeKernel` 同路由（ExC 需 cudaLaunchConfig_t 完整转录——本单门控
   用 void* 简写处即转录点）；`cudaLaunchHostFunc` → 驱动 cuLaunchHostFunc
   （已实核导出）。
5. **func/occupancy 族**（cudaFuncGetAttributes/SetAttribute/occupancy×2）：
   依赖真句柄注册表，随第 2 步落地。
6. **对照探针**：沿 x159 X7 模板逐族晋升（存在性 → 行为平价 → 数据路径）；
   启动数据正确性用「kernel 写图案 → D2H 校验」范式（mem.md P1 同款）。
7. **响墙验证**：公开 cudaLaunchKernel 路径（C10 显式启动）在门控下的实际
   表现（本单未观测到——torch 内核走 stub 路径）。

**风险排序**：① 静默墙（OQ-28，安全）；② fatbin 解析面（镜像格式 = 公开
文档 + 黑盒，工作量中等）；③ ExC/Config 结构转录（面广但机械）；④ 其余
已实核面无已知缺口。
