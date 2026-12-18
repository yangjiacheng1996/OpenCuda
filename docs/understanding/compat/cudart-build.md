# docs/understanding/compat/cudart-build.md

> **族**：独立基座兼容层（compat）· libcudart 构建落地。**状态**：SA-0158 首稿（2026-12-18）。
> 前置 = `compat/mem.md`（SA-0157：内存面 9 符号 + OQ-9/12/19 证据）+
> `runtime/foundation.md`（SA-0154：ocrt 基座）。
> 六段式（目标边界 / 黑盒模型 / 差分验证记录 / 开放问题 / 坑 / 来源），每条结论标来源。
> PM 策展；SA 经 PM 提交发现。**附录 A = SA-0159（PyTorch 内存路径 E2E）建议**。

---

## 1. 目标边界

**本单（SA-0158 / T-foundation-compat-cudart-build）= 把 SA-0157 的 9 符号
`libocrt_compat.so` 工程化成能真正接管 PyTorch 内存路径的 compat libcudart**：

- **符号覆盖盘点**（第一件事）：nm 只读扫 PyTorch venv 全部 .so → 96 个
  `cuda*` 强引用符号全清单 + 分批计划（§2.1）；
- **OQ-19 soname + 版本节点首验**：compat .so 加 `DT_SONAME=libcudart.so.13`
  + `libcudart.so.13` ELF 版本节点，最小 C 二进制（链官方 cudart，携带版本化
  引用）经 compat drop-in / LD_PRELOAD 加载+cudaMalloc 成功 → **SA-0159 路线
  定案 = V1 drop-in**（§2.2）；
- **线程模型工程化落地**（OQ-20，mem.md §2.3 设计定稿的工程化）：mutex+atomic
  懒 init + per-thread current context 懒绑定 + sticky TLS 保持（§2.3）；
- **按盘点补符号族**（每族 = 公开头转录 + ocrt 接线 + 对照探针）：流族 9 +
  事件族 8 + 设备族 8 + 错误字符串 2 + 版本 2 + pinned 4 = **导出面 9→42**
  （§2.4）；
- **理解文档 + SA-0159 建议**（本文件 + 附录 A）。

**不做**（bounded，出 scope 记录在 §2.1 分批表）：kernel 启动链
（cudaLaunchKernel/注册表 = compat-launch 单，OQ-15/16）、graph/library/mempool/
IPC/peer-enable/profiler/capture 族、cudaMemcpy2DAsync、cudaPointerGetAttributes、
cudaDeviceGetPCIBusId、sticky 异步源（OQ-17，随 launch）、**PyTorch venv 替换**
（= SA-0159，任务书红线 3：本单只在 $HOME 临时目录 + 自造最小二进制上验）。

**红线沿用**（任务书 §二）：净室 §2（官方名/签名/枚举 = 公开头转录 + 黑盒实测；
compat 构建不给 CUDA include 路径）；绿地（零 forward/OPENCUDA_FORWARD、compat
源码零 dl*——驱动接入唯一经 ocrt）；不碰 venv/官方库文件；dlsym 只绑显式版本化
符号名（坑⑥，本单新增 16 个驱动符号全部 nm + cuda.h 双核，§2.4.7）。

## 2. 黑盒模型

### 2.1 符号覆盖盘点（PyTorch 实际引用面——本单 scope 的事实基础）

**方法**（只读，不改 venv）：对 `~/opencuda-venv/.../torch/lib/*.so`（12 个）
逐个 `nm -D --undefined-only` + `readelf --dyn-syms/-d/-rW/-V`（2026-12-18）。
环境：PyTorch **2.14.1+cu130**，Python 3.12。

**关键实核事实**：

1. **7 个 .so NEEDED libcudart.so.13**：libc10_cuda / libtorch_cpu /
   libtorch_cuda / libtorch_cuda_linalg / libtorch_global_deps /
   libtorch_nvshmem / libtorch_python。
2. **消费方携带版本化未定义引用**（readelf 实核）：
   `R_X86_64_JUMP_SLOT cudaMalloc@libcudart.so.13` +
   `.gnu.version_r` 记录 `File: libcudart.so.13`——与 mem.md §2.8 推论一致，
   本单在 PyTorch 本体上证实。
3. **绑定模型 = 惰性**：libtorch_cuda.so **无 BIND_NOW/FLAGS**（有 RELRO 但
   9030 个 JUMP_SLOT 全部惰性）→ 未实现的符号**不阻塞加载**，只在被调用时
   解析失败。6221 个「非 JUMP_SLOT 且名字含 cuda」命中全部是 cutlass/c10
   内部 C++ 符号（假阳性，与 cudart 无关）。
4. **全部强引用（GLOBAL），0 个 weak**——不存在「缺失也能加载」的弱符号红利。
5. **`cuda*` 运行时符号并集 = 96 个**（下表）；`cu*` 驱动侧符号
   （cuModuleLoad/cuLaunchKernel/cuCtx* 等 29 个）来自 **libcaffe2_nvrtc.so
   （直接 NEEDED libcuda.so）与 libtorch_python（cuFile* GDS）——与 cudart
   drop-in 无关**（它们走驱动直连，不经 libcudart）。

**96 符号分批计划**（本单覆盖 42 = 批 0 + 批 1；余 54 留后续单）：

| 批 | 内容 | 符号 |
|----|------|------|
| 批 0（SA-0157 已落） | 内存面 | cudaMalloc, cudaFree, cudaMemcpy, cudaMemcpyAsync, cudaMemset, cudaMemsetAsync, cudaMemGetInfo, cudaGetLastError, cudaPeekAtLastError（9） |
| **批 1（本单落地）** | 错误字符串（OQ-22） | cudaGetErrorString, cudaGetErrorName（2） |
| | 版本查询 | cudaRuntimeGetVersion, cudaDriverGetVersion（2） |
| | 设备族 | cudaGetDevice, cudaSetDevice, cudaGetDeviceCount, cudaGetDeviceProperties, cudaDeviceGetAttribute, cudaDeviceSynchronize, cudaDeviceGetStreamPriorityRange, cudaDeviceCanAccessPeer（8） |
| | 流族 | cudaStreamCreate, cudaStreamCreateWithFlags, cudaStreamCreateWithPriority, cudaStreamDestroy, cudaStreamSynchronize, cudaStreamQuery, cudaStreamWaitEvent, cudaStreamGetPriority, cudaStreamIsCapturing（9） |
| | 事件族 | cudaEventCreate, cudaEventCreateWithFlags, cudaEventDestroy, cudaEventRecord, cudaEventRecordWithFlags, cudaEventSynchronize, cudaEventQuery, cudaEventElapsedTime（8） |
| | pinned（OQ-21） | cudaHostAlloc, cudaFreeHost, cudaHostRegister, cudaHostUnregister（4） |
| 批 2（compat-launch 单） | 启动/模块/库 | cudaLaunchKernel, cudaLaunchKernelExC, cudaLaunchCooperativeKernel, cudaLaunchHostFunc, cudaLibraryLoadData, cudaLibraryGetKernel, cudaLibraryUnload, cudaGetSymbolAddress, cudaMemcpyToSymbol, cudaFuncGetAttributes, cudaFuncSetAttribute, cudaKernelSetAttributeForDevice, cudaOccupancy*（2）, cudaGetDriverEntryPointByVersion（~16） |
| 批 3（compat-graph 单） | graph/capture/用户对象 | cudaGraph*（10）, cudaStreamBeginCapture*, cudaStreamEndCapture, cudaStreamGetCaptureInfo, cudaStreamUpdateCaptureDependencies, cudaThreadExchangeStreamCaptureMode, cudaUserObject*（2）, cudaStreamAddCallback（~17） |
| 批 4（mempool/async/p2p/ipc 单） | 池/异步分配/peer/IPC | cudaMallocAsync, cudaFreeAsync, cudaMemPool*（4）, cudaDeviceGetDefaultMemPool, cudaDeviceGet*GraphMemAttribute（2）, cudaDeviceSetGraphMemAttribute, cudaMemcpyPeerAsync, cudaDeviceEnablePeerAccess, cudaIpc*（5）, cudaMemcpy2DAsync（~15） |
| 批 5（杂项/按需） | profiler/杂 | cudaProfilerStart/Stop, cudaDeviceGetPCIBusId（无驱动导出名实核，见 §4 OQ-26）, cudaStreamIsCapturing 已提前（3→2） |

**PyTorch 内存路径是否纯 memcpy（任务书关注点）**：torch 的张量分配走
caching allocator（cudaMalloc 族）；`.to('cuda')` 的 H2D 在**非 pinned + 同
device** 路径是 async memcpy（legacy/default stream），**不触发 kernel**；但
`torch.zeros/empty(...).zero_()`、类型转换、elementwise 都会穿 launch——SA-0159
的 E2E 靶必须避开计算路径（`torch.empty` + `copy_` 同源 H2D/D2H 是安全面），
风险已记入附录 A。

### 2.2 OQ-19 soname + 版本节点（已解：V1 drop-in 干净，SA-0159 路线定案）

**实验**（`$HOME/sa0158-work/oq19/`，自造最小二进制，不碰 venv/系统库）：
`tests/oq19_mini.c` 链官方 cudart（一个 cudaMalloc + memset + D2H + free）→
readelf 实核其携带 `cudaMalloc@libcudart.so.13` 版本化引用 + `.gnu.version_r`
`Name: libcudart.so.13`。compat .so 三变体 × 两投递方式：

| 变体 | 构成 | drop-in（LD_LIBRARY_PATH 前置） | LD_PRELOAD |
|------|------|------|------|
| **V1** | soname=libcudart.so.13 + 版本节点 + 符号带版本 | ✅ 干净（LD_DEBUG 实核：只加载我方文件，零警告） | ✅ 干净 |
| V2 | 仅 soname，符号无版本 | ⚠️ 能跑但打印 `version lookup error: no version information available`（软错，continued） | ⚠️ 同左 |
| V3 | 版本节点，无 soname | ✅ 干净（NEEDED 按文件名解析，不查 soname 匹配） | —（preload 无 soname 需求） |

**glibc 行为结论**（实核，非推断）：消费方版本化引用遇到**无版本信息**的
提供方 = **软错**（打印后继续，符号按未版本化定义绑定成功）；遇到**同名版本
节点** = 精确匹配零警告。**soname 不是 NEEDED-by-name 解析的硬条件**，但保留
soname 是多 .so 进程内去重（多 torch .so NEEDED 同名库时只加载一份）的正确
姿势。

**定案**：**SA-0159 用 V1 = compat .so（soname + 版本节点）**——具体投递
通道见附录 A（关键增量实核：**torch 用老式 DT_RPATH，LD_LIBRARY_PATH 前置
对它无效**；正确通道 = LD_PRELOAD soname 去重 或 venv 文件级替换；本实验的
mini 是 RUNPATH 消费方，前置有效——**消费方的 RPATH 代际决定通道**，两者都
要记录）。决策 3「一次性切」的落点 = 替换后官方 cudart 对 PyTorch 不可见。
（产物已按 V1 构建：`build_compat158.sh` 内置 soname + `libcudart.map`。）

### 2.3 线程模型落地（OQ-20 已解：§2.3 设计工程化，多线程对照实核）

按 mem.md §2.3 定稿设计落地（`compat_core.c` + `ocrtThreadEnsureCtx`）：

1. **懒 init 并发安全**：`atomic_int` done 标志（acquire/release）+
   `pthread_mutex` 包裹 `ocrtInit`；失败不置位（下个入口重试——SA-0157 契约
   不变）。M1 轴实核：8 线程 barrier 同刻首调用 × 3 轮，0 违规。
2. **per-thread current context 懒绑定**：每个 compat 入口线程首次进入时
   `ocrtThreadEnsureCtx()`（cuCtxGetCurrent 为 NULL → retain primary +
   cuCtxSetCurrent，官方 12c 同构）；`_Thread_local` 已绑定标志使热路径零
   驱动调用。M2 轴实核：8 线程 × 3 轮完整 内存+流+事件 工作负载，数据全对。
3. **sticky per-thread 保持**：TLS 槽不动（官方 sticky-E5 语义）；M3 轴实核：
   工作线程置错，主线程 Peek 干净。
4. **官方对照**（M4）：同线程池同负载跑官方 cudart，0 违规——两侧行为一致。

**ocrt 侧配套（纯追加）**：`ocrtThreadEnsureCtx` + 驱动表新增
`cuCtxGetCurrent`；`ocrtSetDevice`（校验走 cuDeviceGet，无效序数 → 驱动 101
透传）等见 §2.4.7。**既有 ocrt 函数零改动**。

### 2.4 补的符号族——行为要点（全部差分实核，来源标注）

#### 2.4.1 流族（9 符号）
- **句柄模型 = OQ-9 直落**：`cudaStreamCreate*` 经 `ocrtStreamCreateRaw*`
  返回**裸驱动句柄**（无包装无注册表）；消费经 `ocrtStreamBorrow` 桥。跨 API
  互认实核：compat 建的流 → 官方 sync/destroy 都接受（E-S6）；官方建的流 →
  compat destroy 也接受（所有权语义同官方：谁拿到谁销毁）。
- `cudaStreamDestroy(NULL)` / `cudaEventDestroy(NULL)` /
  `cudaEventSync/Query(NULL)` → **400 InvalidResourceHandle**（双侧一致，
  E-E5——首版按直觉猜，探针证实猜对，但这是实核不是假设）。
- `cudaStreamIsCapturing` → 任何流（含 NULL）恒返回 `(0, None)`：本构建无
  capture 能力，与官方在非捕获流上的观测行为一致（E-S3）。
- `cudaStreamCreateWithPriority` / `GetPriority` /
  `DeviceGetStreamPriorityRange`：驱动透传，双侧 range 相等（E-S2）。
- flags 透传（未知 flag → 驱动 INVALID_VALUE，观察不编辑）。

#### 2.4.2 事件族（8 符号）
- **`cudaEventElapsedTime` 不等待**——本单最重要的行为实核（两轮修正）：
  首版假设「官方隐式同步」（因常见用法 record 后立即 elapsed 成功）→ 探针
  抓到两侧都 600；独立状态探针（`tests/oq_elapsed_states.c`）实测官方三态：
  - **A** record 后未 sync 立即 elapsed：**flaky**（8 次中 7 次 600 NOT_READY、
    1 次 0——record 还在飞）；
  - **B** sync 后：0 + 有效 ms（双侧一致）；
  - **C/D** 端点未 record：**400**（双侧一致，确定性）。
  结论：官方 = **驱动状态透传，无隐式等待**。compat 最终实现 = 纯透传
  （首版加的 pre-sync 已回退——那是把假设当行为的反面教材，坑⑤）。
- 探针 E-E3 因此重构为两个**确定性**轴（未 record→400 parity；sync 后→0 +
  有效 ms）——时序竞争轴一律断言 parity 或剔除（foundation 坑-4 纪律）。

#### 2.4.3 设备族（8 符号）
- `cudaSetDevice(无效序数)` → **101 InvalidDevice**（驱动 cuDeviceGet 透传；
  映射表新增 100/101 行，E-D3 双侧一致，含 -1）。
- `cudaGetDevice` = cuCtxGetDevice 基名（`_v2` 是显式 ctx 的**另一个函数**，
  不是签名变更——cuda.h 6476/6499 实核）。
- `cudaDeviceGetAttribute`：73 个属性码（含不支持码 0/999/-3）双侧码+值全对
  （E-D5）；运行时/驱动属性编号一致得证。
- `cudaGetDeviceProperties`：**91 字段严格逐字段对照 + luid/reserved 两轴
  诊断对照**（E-D7），首跑 90/93，两个实核修正后**全对齐**：
  - **luid/luidDeviceNodeMask**：官方在 Linux 上返回**全零**（公开文档「值在
    非 Windows 平台未定义」——观测到的填充是零；驱动 cuDeviceGetLuid 反而
    给非零 LUID）。compat 对齐**观测到的官方输出**（置零），不用驱动原始值。
  - **reserved[56]**：官方**不清零**——调用方字节原样保留（探针预填 0xAA
    实核）。compat 对齐 = `memset` 排除 reserved（offsetof）。
  - uuid：cuDeviceGetUuid_v2 填充，与官方一致；totalGlobalMem 等全部驱动
    查询源字段一致。

#### 2.4.4 错误字符串（OQ-22 已解）
- **`cudaGetErrorName` = 枚举名**（134 枚举子逐码对照 **0 mismatch**）；
- **`cudaGetErrorString` ≠ 名字**——是独立的可读描述文本。首版按「两函数同
  串」实现 → 探针抓到 **134/134 全错**。修正 = 官方输出黑盒转录表（134 条，
  公开 API 输出的观测记录，非二进制提取）；注意 200/300 共享同一描述串
  （照录不修）；
- **非枚举码 fallback = `"unrecognized error code"`**——`cudaGetErrorName`
  和 `cudaGetErrorString` **都**返回它（21 个非枚举值实核，含负数和 65535）。

#### 2.4.5 版本查询
- `cudaRuntimeGetVersion` = **本兼容面声明实现的 runtime API 版本 13000**
  （CUDA 13.0；契约声明值，非从官方二进制抄取——与官方 13.0.96 的 13000
  相等，E-V1）；`cudaDriverGetVersion` = 驱动值透传（双侧相等）。

#### 2.4.6 pinned（OQ-21 已解）
- `cudaHostAlloc` flags 与驱动 CU_MEMHOSTALLOC_* **数值恒等**
  （Portable 0x01 / Mapped 0x02 / WriteCombined 0x04，driver_types.h:87-90 vs
  cuda.h:3247-3262）→ 透传；4 flags × 2 尺寸分配+数据路径双侧全过（E-P1）。
  **hostAlloc 不清零**（驱动契约；探针首跑数据 FAIL 即此因——坑⑧）。
- `hostRegister` 双注册 → **712 HostMemoryAlreadyRegistered**；对未注册区
  unregister → **713 HostMemoryNotRegistered**（双侧一致，E-P3——映射表因此
  补 712/713 行，首版缺行导致 999，坑⑨）。跨侧注册/注销互通（primary ctx
  进程级语义）。
- `freeHost(NULL)` → 0（驱动 no-op，双侧一致）。

#### 2.4.7 ocrt 纯追加 + 驱动表新增 16 符号（坑⑥纪律）
新增服务：`ocrtThreadEnsureCtx / ocrtGetDevice / ocrtSetDevice /
ocrtDeviceCount / ocrtDeviceGetAttribute / ocrtDeviceSynchronize /
ocrtDeviceTotalMem / ocrtDeviceUuid / ocrtDeviceLuid /
ocrtDeviceCanAccessPeer / ocrtStreamCreateRaw(WithPriority) /
ocrtEventCreateRaw / ocrtStreamGetPriority / ocrtEventRecordWithFlags /
ocrtCtxGetStreamPriorityRange / ocrtHostAlloc / ocrtHostFree /
ocrtHostRegister / ocrtHostUnregister / ocrtEventBorrow / ocrtEventRelease`。
驱动表新增 16 项，**全部 nm -D libcuda.so.1 + cuda.h 双核**（2026-12-18）：
基名绑定 13 项（cuCtxGetCurrent/cuCtxGetDevice/cuCtxSynchronize/
cuStreamCreateWithPriority/cuStreamGetPriority/cuCtxGetStreamPriorityRange/
cuDeviceGetAttribute/cuMemHostAlloc/cuMemFreeHost/cuMemHostUnregister/
cuEventRecordWithFlags/cuDeviceGetLuid/cuDeviceCanAccessPeer）；
**`_v2` 显式绑定 2 项**（cuMemHostRegister_v2、cuDeviceGetUuid_v2——公开头
alias 指向 _v2）。特殊实核：cuCtxGetDevice_v2/cuCtxSynchronize_v2 存在但是
**显式 ctx 新函数**（非签名变更），基名才是 cudaGetDevice/cudaDeviceSynchronize
的对应物（cuda.h 6476/6621 doc）。

### 2.5 错误映射表增补（值映射纪律沿 mem.md §2.7）

本单实核新增行：**100**（NoDevice [H]）、**101**（InvalidDevice [D]，E-D3）、
**712/713**（HostMemory*Registered [D]，E-P3）、**801**（NotSupported [H]）。
教训入表：712 首版缺行 → default 折叠 999 → 探针抓到（坑⑨）。**任何新族可能
产出的码，先对照探针补行再上线**。

## 3. 差分验证记录

**环境**（2026-12-18，与前四单同机）：WSL2 Ubuntu-24.04.5 · RTX 4070 Laptop
（sm_89，8188 MiB）· 驱动 617.14（UMD 13040）· cudart 13.0.96 · gcc 13.3.0 ·
PyTorch 2.14.1+cu130（仅 nm 只读盘点）。
**复跑**：`bash src/foundation/compat/build_compat158.sh --run`（跑前
nvidia-smi 确认空闲；日志 `$HOME/ocrt-compat-build/logs/`，仓库外）。

| 套件 | 结果 | 覆盖 |
|------|------|------|
| compat-mem 回归（SA-0157 探针原样复跑） | **86 PASS / 0 FAIL** | compat_core 迁移 + 线程模型落地未破坏内存族行为 |
| compat-ext 探针（新） | **224 PASS / 0 FAIL** | E-S1..6 流 / E-E1..5 事件 / E-D1..7 设备+93 字段 props / E-X1 错误串 134+21 / E-P1..4 pinned / E-V1 版本 / E-T1 sticky |
| compat-mt 探针（新） | **4 PASS / 0 FAIL** | M1 init 竞争 / M2 per-thread 负载 / M3 sticky 隔离 / M4 官方对照 |
| OQ-19 drop-in 矩阵 | **三态全过** | baseline 官方 / drop-in compat / LD_PRELOAD compat，同一二进制 cudaMalloc 成功 |
| 红线自检 | **PASS** | ①-③ 源级（无 forward/官方头/dl*）④ 零 CUDA NEEDED ⑤ 导出面=恰好 42 符号（libcudart.map 对照）+ soname + 版本节点 ⑥ ocrt 零 cudart 引用 |

**产物 md5**（2026-12-18，`$HOME/ocrt-compat-build/artifacts158.md5`）：
`libocrt_compat.so` = `8689c14b44dcc9040d90c6d3567f018f` ·
`ocrt_compat_mem_probe` = `cc0bcbcf25721084977e2f75ae2a2f5e`（与 SA-0157 同
——探针源未动）· `ocrt_compat_ext_probe` = `38a9cf4fa0d24ad022663bc6a862e78e` ·
`ocrt_compat_mt_probe` = `a078ed5b44e8b036486ab4e9d8bb7f8a` ·
`oq19_mini` = `5241fbdd30facaab22f059604e37e0e0`。
**稳定性**：--run 全量复跑 × 2，结果逐位一致（ext 探针无 flaky 轴）。

## 4. 开放问题

- **OQ-24（SA-0159 前置）**：PyTorch 初始化路径实测会触达哪些「批 2+」符号？
  惰性绑定意味着缺失符号只在**被调用**时炸——SA-0159 跑 E2E 时按实际报错逐个
  补（预期热点：cudaPointerGetAttributes、cudaMemcpy2DAsync、
  cudaDeviceGetPCIBusId、mempool 探测族）。
- **OQ-25**：`cudaSetDevice` 非 0 序数的 primary-ctx 引用计数无回收
  （v1 契约：compat 进程级存活，同官方 runtime 实例）；多卡机器上的行为未测
  （本机单卡）。
- **OQ-26**：`cudaDeviceGetPCIBusId` 未落地——nm 实核无 cuDeviceGetPciInfo_v3
  导出（基名待核），且官方字符串格式需黑盒转录；torch 引用面 1 处，留批 5。
- **OQ-27**：`cudaGetDeviceProperties` 的 uuid 依赖 cuDeviceGetUuid_v2
  （CUDA 12.x+ 驱动）；老驱动环境该字段行为未测（本机 UMD 13040）。
- **OQ-17（沿 SA-0156/0157）**：sticky 异步源（坏 launch 后 cudaGetLastError
  的语义）随 compat-launch 单。
- **OQ-15/16（沿 SA-0156）**：kernel 启动链 / fatbin 注册表 = compat-launch 单。
- **OQ-23（沿 SA-0157）**：NO_DRIVER 哨兵的官方对应码（无驱动环境不可测）。
- **OQ-1（沿 SA-0154）**：0 尺寸 success+NULL 的跨版本稳定性（本单未新造输入）。

## 5. 坑（最贵的知识）

1. **C 注释里的 `*/` 会提前终止块注释**：`int*/size_t`、
   `cudaHostAlloc*/cudaHostRegister*` 这类写法直接编译爆炸（错误信息还指向
   注释后的正文，误导性强）。**修正**：注释里写 `int-star / size-t`。
2. **`typeof` 在 `-std=c11` 下不可用**（GNU 扩展）：compat .so 编译需
   `-std=gnu11`（探针仍 c11）。DEV_ATTR_INT 宏依赖它。
3. **awk 状态机 `/;/` 规则吞掉所有符号行**：从 map 文件提取导出清单时
   `ing==2&&/;/{next}` 把 `cudaMalloc;` 也跳过了 → 期望清单为空 → 红线检查
   「diff 全红」。**教训：提取脚本本身也要有最小正例自检**（本单靠「期望
   0 个 vs 实际 42 个」的荒谬 diff 才暴露）。
4. **PowerShell 吃 `$?`**：`wsl.exe -- bash -lc "...; echo RC=$?"` 里 `$?`
   被 PowerShell 先展开成 `True`（坑①家族新成员）。**修正**：含 `$` 的
   命令一律脚本文件化（本单 21 个临时脚本全走文件）。
5. **「常见用法成功」≠「实现有隐式行为」**：cudaEventElapsedTime 首版按
   「官方会等」实现 pre-sync——探针抓到两侧 600，独立状态探针证实官方就是
   **透传驱动状态**（record 在飞时 600，且 flaky：8 次 7 败 1 成）。**时序
   敏感行为必须多轮采样再下结论；假设要用状态矩阵实核，不能靠用法反推**。
6. **CHECK_EQ 宏参数顺序会带偏根因分析**：`CHECK_EQ(label, compat_rc,
   expected)` 打印成 `official=compat_rc compat=expected`——返工时 PM 被
   「official=400」误导了一轮（实际 400 是 compat 侧）。**修正**：对照宏
   永远 `(official, compat)` 顺序传参；打印标签跟参数走。
7. **cudaGetErrorString ≠ cudaGetErrorName**：首版按「同串」实现 → 134/134
   全错。官方 Name=枚举名、String=可读描述、非枚举码两者都回
   `"unrecognized error code"`。**描述文本入表 = 官方公开 API 输出的黑盒
   转录（134 条），不是从二进制提取**。
8. **hostAlloc 不清零**：探针数据路径首跑全 FAIL——不是 compat 错，是探针
   没写源数据。驱动契约「内容未定义」，测试要自己填。
9. **映射表缺行 → 999 折叠**：712/713 未入表时 hostRegister 双注册错码被
   default 臂吞成 999，探针码对照抓到。**新族上线前先列「本族可能产出的码」
   逐一入表**。
10. **luid/reserved 的「官方行为」只能观测**：luid 文档说「非 Windows 未
    定义」，实测官方给全零而驱动给非零——对齐观测值；reserved 官方不清
    （调用方字节存活）。**「未定义」字段的正确姿势 = 观测官方填什么就对
    齐什么，并记录观测日期/平台**。
11. **DT_RPATH 与 DT_RUNPATH 是两个时代**：Ubuntu gcc 默认发 RUNPATH
    （LD_LIBRARY_PATH 可前置override），但 **PyTorch 的 .so 用老式 RPATH**
    （实测：RPATH 优先于 LD_LIBRARY_PATH，前置目录被跳过）。同一条
    「LD_LIBRARY_PATH 前置替换」结论对两类消费方**相反**——替换通道判定
    必须对**目标二进制本身** readelf 实核，不能拿自造样本的结论外推
    （OQ-19 首验的 mini 恰是 RUNPATH，差点把错误通道写进 SA-0159 建议）。

## 6. 来源

| 结论 | 来源 |
|------|------|
| PyTorch 符号引用面（96 cuda* / 7 NEEDED / 惰性绑定 / 0 weak / 版本化引用） | nm/readelf 只读扫描 `~/opencuda-venv/.../torch/lib/*.so`（PyTorch 2.14.1+cu130，2026-12-18；脚本化可复跑，日志 `$HOME/sa0158-work/inventory/`） |
| OQ-19 三变体 × 两投递矩阵 + glibc 软错行为 | `$HOME/sa0158-work/oq19/` 实验（`tests/oq19_mini.c` 载体 + LD_DEBUG 日志） |
| 线程模型落地实核（M1-M4） | `tests/ocrt_compat_mt_probe.c` 实测（日志 `$HOME/ocrt-compat-build/logs/`） |
| 流/事件/设备/pinned/错误串行为（含 elapsed 三态矩阵、93 字段 props、134+21 错误码） | `tests/ocrt_compat_ext_probe.c` + `tests/oq_elapsed_states.c` 实测 |
| 官方名/签名/枚举/flag 值（转录依据） | 公开头 `/usr/local/cuda-13.0/include/`：cuda_runtime_api.h（decl 行号见 ocrt_compat.h 逐条注）、driver_types.h（cudaDeviceProp 2467-2562、cudaDeviceAttr 1918+、cudaError 199-1124、flags 87-129）、cuda.h（新驱动符号 6446/6476/6621/15002/15034/6968/5498/8906/8823/9541/9567/16039/5407 + alias 146/153 + CU_MEMHOSTALLOC 3247-3301 + CUuuid 317） |
| 驱动符号导出名（16 新增） | `nm -D /usr/lib/wsl/lib/libcuda.so.1` + cuda.h 双核（2026-12-18） |
| 错误描述文本 134 条 + fallback | 官方 cudaGetErrorString/Name 公开 API 输出黑盒转录（`$HOME/sa0158-work/errdump.tsv`，2026-12-18） |
| 回归（SA-0157 内存族无破坏） | `ocrt_compat_mem_probe` 原样复跑 86/0 |
| 运行日志与产物 md5 | `docs/reports/2026-12-18-sa-0158-compat-cudart-build.md` |

> 净室声明：以上全部来自**公开头文件声明与文档注释、公开文档语义、black-box
> 实测**（含官方公开 API 输出字符串的转录）。未反编译、未提取官方二进制、未读
> 官方实现。compat 构建不给 CUDA include 路径（结构上排除官方头依赖）；对照
> 官方仅经 TEST-ONLY 探针；PyTorch venv 仅 nm 只读扫描，未做任何修改。

---

## 附录 A：SA-0159（PyTorch 内存路径 E2E）建议——还差什么（诚实清单）

**本单已备**：
- 符号面 42（内存 9 + 本单 33），惰性绑定下加载不受缺符号影响（§2.1 实核）；
- **V1 drop-in 路线已验证**（§2.2）：soname + 版本节点 + 42 符号导出，
  最小二进制经 compat 加载 + cudaMalloc 成功；
- 线程模型落地（§2.3）：PyTorch 多线程工作负载模式（M2）已对照实核；
- 设备属性/错误串/pinned 全对齐（§2.4）——torch 初始化路径的高频面已覆盖。

**SA-0159 步骤建议**（任务书级授权后执行；venv 操作前备份）：
1. **替换面实核**（2026-12-18 readelf/ldd）：torch wheel **不自带** libcudart；
   `libtorch_cuda.so` 的依赖解析到 **venv 内 pip 包**
   `site-packages/nvidia/cu13/lib/libcudart.so.13`，走的是
   libtorch_cuda.so 的**老式 DT_RPATH**（`$ORIGIN/../../nvidia/cu13/lib:...`，
   非 RUNPATH）。
2. **路线判定（关键实核，两条一票否决/两条可行）**：
   - ❌ **LD_LIBRARY_PATH 前置：对 torch 无效**——实测（`--disable-new-dtags`
     造老式 RPATH 的同构二进制 + LD_DEBUG）：**DT_RPATH 优先于
     LD_LIBRARY_PATH**，前置目录被跳过、官方库照载。OQ-19 首验的 mini 是
     RUNPATH（新式，Ubuntu gcc 默认）所以前置有效——**torch 是 RPATH 消费方，
     结论不同**，此差异必须记录。
   - ✅ **LD_PRELOAD（推荐首选）**：compat .so 带
     `DT_SONAME=libcudart.so.13` → 加载器按 **soname 去重**：torch NEEDED
     libcudart.so.13 时命中已加载的 preload 对象，**官方 cudart 根本不会
     被加载**（与 RPATH 无关）。OQ-19 preload 态已验证加载+cudaMalloc 成功。
     零 venv 改动、删环境变量即回退。
   - ✅ **venv 文件级 drop-in（备选，决策 3「一次性切」的终态）**：备份后把
     compat .so 替换为 `nvidia/cu13/lib/libcudart.so.13`（RPATH 直达该文件）。
     回退 = 还原备份文件。
   - （patchelf 改 RPATH 也可行，但动 venv 二进制——不如上面两条干净。）
3. **E2E 靶（纯内存路径）**：`LD_PRELOAD=$COMPAT/libocrt_compat.so python
   -c "import torch; t=torch.empty(1024, device='cuda'); ..."` 系列——注意：
   - `torch.empty(...)` 本身可能不触发 kernel（无 zero_()）；`.to('cuda')`
     从 CPU tensor 走 async memcpy——**安全面**；
   - `torch.zeros/ones/rand` 会穿 kernel → **留 compat-launch**；
   - torch.cuda.init 路径会调 GetDeviceProperties/GetAttribute/SetDevice 等
     ——本单已对齐，预期可过；
   - **预期缺口 = OQ-24**：按首次 `symbol lookup error` 报错逐个补批 2+ 符号
     （候选热点：cudaPointerGetAttributes / cudaMemcpy2DAsync /
     cudaDeviceGetPCIBusId / mempool 探测）。
4. **风险清单**：① torch 初始化某路径调到未实现符号 → 运行时报错（非加载
   失败——惰性绑定，§2.1）；② caching allocator 行为（mallocAsync 族未实现
   → 若 torch 探测到 mempool 支持走了异步分配路径会穿——本单
   memoryPoolsSupported 属性如实透传驱动值，torch 据此分流）；③ nvshmem/
   distributed 路径不在 E2E 靶内；④ WSL 环境行为（OQ-6）沿差分基线注明；
   ⑤ preload 与 torch 自身 dlopen 路径（如 nvrtc 内部 dlopen cudart?）的
   交互未测——SA-0159 实测时观察。
5. **回退**：preload 法删环境变量即回退；文件替换法还原备份。
   **两种都不动系统官方库**（`/usr/local/cuda-13.0/lib64` 全程不碰）。
6. **验收建议**：E2E 脚本 + 报错→补符号迭代记录 + 差分（同脚本官方 cudart
   跑一遍对照输出）。

**风险排序**：① 初始化路径未实现符号（OQ-24，工作量确定：逐个 nm 报错即知）；
② allocator 异步路径分流（看 torch 版本行为）；③ 其余已实核面无已知缺口。
