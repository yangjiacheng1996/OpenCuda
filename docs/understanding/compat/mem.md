# docs/understanding/compat/mem.md

> **族**：独立基座兼容层（compat）· 内存面。**状态**：SA-0157 spike 首稿（2026-12-18）。
> 前置 = `runtime/foundation.md`（SA-0154：内存 + primary context）+
> `runtime/streams-events.md`（SA-0155：流/事件 + 跨 API 执行互通）+
> `runtime/module-launch.md`（SA-0156：module/launch + kernel 执行互通）。
> 六段式（目标边界 / 黑盒模型 / 差分验证记录 / 开放问题 / 坑 / 来源），每条结论标来源。
> PM 策展；SA 经 PM 提交发现。附录 A = **SA-0158（PyTorch 内存路径 E2E）建议**。

---

## 1. 目标边界

**本单（SA-0157 / T-foundation-compat-mem）= 兼容层第一片**：构建兼容 libcudart
（自有 .so，`src/foundation/compat/`），导出**官方内存符号名**经 ocrt 实现，
C 级对照官方（零 PyTorch）。前置实验 OQ-9（句柄同一性）+ OQ-12（线程模型）
+ 两个新增实测轴 OQ-13/OQ-14（Default 方向推断基础 / memGetInfo NULL 行为）。

**已做**：

- **9 个官方符号 on ocrt**（独立 .so `libocrt_compat.so`，导出面 = 恰好这 9 个，
  ocrt 内部全隐藏）：`cudaMalloc / cudaFree / cudaMemcpy / cudaMemcpyAsync /
  cudaMemset / cudaMemsetAsync / cudaMemGetInfo / cudaGetLastError /
  cudaPeekAtLastError`；
- **兼容语义四件套**：自动 init（OQ-2）+ 0 尺寸特判（OQ-1）+ 按值错误映射表首版
  （OQ-4，名称分歧入表）+ per-thread sticky last-error；
- **ocrt 纯追加扩展**（零现有函数改动，回归全绿）：`ocrtMemcpyDefault /
  ocrtMemcpyAsyncDefault`（Default 方向推断）、`ocrtStreamBorrow /
  ocrtStreamRelease`（外来句柄桥）、驱动表加 `cuPointerGetAttribute`；
- **C 级对照探针**（`tests/ocrt_oq_probe.c` + `tests/ocrt_compat_mem_probe.c`，
  均 TEST-ONLY 观察器）：14 轴 86 检查全过（§3）。

**不做**（bounded；SA-0158 及后续单）：流/事件/launch 的官方符号名（OQ-15/OQ-16
攻坚另立单）、pinned/managed 内存（OQ-7/10 遗留）、`cudaGetErrorString/Name`
（框架错误路径需要，见 OQ-22）、ocrt 线程安全化（OQ-3/20）、**PyTorch venv
替换 / soname 决策**（SA-0158，任务书红线 3）、多线程 compat 落地（本单定模型
不落地，§2.3）。

**红线沿用**（任务书 §二）：净室 §2（官方符号名/签名/错误码 = 公开头
cuda_runtime_api.h + driver_types.h 转录 + 公开文档 + 黑盒实测；compat 构建
**不给 CUDA include 路径**——结构上不可能偷用官方头）；绿地（零 forward 引用、
零 `OPENCUDA_FORWARD_*`、compat 源码零 `dlopen/dlsym`——驱动接入仍唯一经 ocrt）；
**不碰 venv/官方库**（对照官方 = 探针链 cudart，TEST-ONLY 例外）；dlsym 只绑
显式核过的符号名（本单新增 `cuPointerGetAttribute`/`cuCtxGetCurrent` 均 nm +
cuda.h 双核，§2.8）。

## 2. 黑盒模型（兼容层语义 + 前置实验结论——观察行为，非复制实现）

### 2.1 架构：官方符号名 → ocrt → 驱动（三层不变，兼容层是新增的"对外面"）

```
框架（未来 PyTorch）────官方符号名链接────▶ 兼容层 compat/（本单）
   ocrt_compat.h：官方名/签名/枚举转录            │  ocrtMalloc/Free/Memcpy/...
   （自动 init / 0 尺寸特判 / 错误映射 /           │  ocrtMemcpyDefault(推断)
    sticky error / 句柄桥）                       │  ocrtStreamBorrow/Release
                                                  ▼
                                     ocrt 服务层（自有名字，src/foundation/ocrt/）
                                                  │  dlopen+dlsym（唯一碰 dl 的层）
                                                  ▼
                                     libcuda.so.1（公开驱动接口）→ GPU
```

兼容层职责（从差分观察反推，全部有实测依据，§3）：官方符号名；ensure-init
（OQ-2，运行时懒初始化风格）；0 尺寸特判（OQ-1，runtime 比 driver 宽容）；
memset int→低字节截断（SA-0154 D5）；memcpy kind 语义（HtoH=宿主拷贝、
Default=方向推断、坏 kind=21）；按值错误映射 + sticky（OQ-4）；外来流句柄
原样消费（OQ-9 句柄同一性 → 桥 = `ocrtStreamBorrow`，零翻译）。

### 2.2 OQ-9 句柄同一性（已解：runtime 句柄**就是**驱动句柄）

**结论**：`cudaStream_t` / `cudaEvent_t` 与 `CUstream` / `CUevent` 是**同一类
句柄**，跨 API 直接互认，**兼容层无需句柄注册表**（透传 + borrow 桥即可）。

证据（两层，均 2026-12-18 实核）：

1. **公开头**：`driver_types.h:2998/3003` —— `typedef struct CUstream_st
   *cudaStream_t;` / `typedef struct CUevent_st *cudaEvent_t;`：runtime 句柄
   的 typedef 直接就是驱动结构指针（不是 runtime 私有的不透明包装类型）；
2. **运行时互认**（`ocrt_oq_probe.c` [OQ-9]，全部 ACCEPTED）：
   - runtime 建的流 → 驱动 `cuStreamSynchronize/cuStreamQuery` → 0；
   - 驱动建的流 → runtime `cudaStreamSynchronize` → 0，且 runtime
     `cudaStreamDestroy` 能销毁驱动建的流 → 0；
   - 事件双向：runtime 事件被 `cuEventQuery/Record/Synchronize` 接受（0）；
     驱动事件被 `cudaEventRecord/Synchronize` 接受（0）；
   - **混合 elapsed**（一个 runtime 事件 + 一个驱动事件）→ `cudaEventElapsedTime`
     ret=0（runtime 接受驱动句柄做时间戳运算）。**观察记录**：该次 ms=-0.058
     （微负）——两事件背靠背 record，GPU 时间戳采样噪声所致；ret=0 才是同一性
     判据，值的符号不作断言（坑-6）。

**对兼容层的意义**：`cudaMemcpyAsync/MemsetAsync` 收到的 `cudaStream_t` 就是
驱动 `CUstream`——ocrt 侧用 `ocrtStreamBorrow`（一字包装，不持有所有权，
配对 `ocrtStreamRelease`）桥进 ocrt 服务即可，P10b/P10d 端到端验证（官方建的
流 → compat 异步入队 → 官方 sync → 数据对）。SA-0158 的 compat 流族可让
`cudaStreamCreate` 直接返回兼容层自有包装句柄（其值对驱动透明），无需注册表。

### 2.3 OQ-12 线程模型（已解：per-thread current context + 懒绑定；模型定稿）

**官方行为实测**（`ocrt_oq_probe.c` [OQ-12]）：

| 轴 | 观察 | 结论 |
|----|------|------|
| 12a 主线程用过 runtime 后 `cuCtxGetCurrent` | 非 NULL，**且与 `cuDevicePrimaryCtxRetain` 拿到的句柄同一**（指针相等） | runtime 隐式用的就是 primary context |
| 12b 新线程、任何 CUDA 调用前 | `cuCtxGetCurrent` → **NULL** | current context 是 **per-thread 状态，不继承** |
| 12c 新线程首次 `cudaMalloc` | 成功；之后该线程 `cuCtxGetCurrent` 非 NULL | runtime **每线程懒绑定**（首次调用即绑 primary ctx） |
| 12d 纯驱动路径 | 线程内 retain primary + `cuCtxSetCurrent` → current 非 NULL；`cuCtxSetCurrent(NULL)` → 回 NULL | 兼容层可用的 per-thread 绑定原语存在且可逆 |
| sticky-E5 | 工作线程出错后主线程 Peek → 0 | sticky error 亦 per-thread（与公开文档 "in the host thread" 一致） |

**兼容层线程模型定稿**（本单定模型；落地 = SA-0158，与 ocrt 线程安全化同单，
OQ-20）：

1. **per-thread 懒绑定 current context**：每个线程首次进入 compat 入口时，
   `cuDevicePrimaryCtxRetain` + `cuCtxSetCurrent`（12d 验证的原语组合；或
   `cuCtxPushCurrent_v2`——nm 实核有 _v2，基础名是别名，绑 _v2 沿用坑⑥纪律）。
   与官方 runtime 行为同构（12c）：框架工作线程无需显式初始化。
2. **per-thread sticky error**：TLS（本单 compat v1 已用 `_Thread_local` 落地，
   P7 验证隔离性与官方一致）；官方文档另提示"多 runtime 实例"语义——compat
   是单实例，TLS 即等价。
3. **ocrt 核心线程安全化**（前置依赖）：`ocrtInit` 加锁（once 语义）；服务层
   调用在"当前线程已绑 ctx"前提下是驱动 API 的 per-thread 契约，天然可并行
   （驱动侧保证）；共享可变状态（如 compat 的 `g_ocrt_init_done`）改原子/锁。
4. **v1 现状（诚实记录）**：本单 compat .so 是**单线程契约**——sticky 已 TLS
   正确，但 ctx 绑定只发生在触发 init 的线程（其他线程进 compat 会因无 current
   ctx 而驱动报错）。多线程框架（PyTorch 必多线程）→ SA-0158 必须先落 1+3。

### 2.4 OQ-4 sticky last-error 语义（已解：官方实测矩阵）

官方 runtime 行为（`ocrt_oq_probe.c` [OQ-4]，2026-12-18 实测）：

| # | 场景 | 观察 | 语义 |
|---|------|------|------|
| E1 | `cudaFree(0x10)` → ret=1；随后 `cudaGetLastError` | **1** | **同步调用的错误也入 sticky**（不只异步/kernel） |
| E2 | E1 的 Get 之后 Peek | 0 | Get **重置** sticky |
| E3 | 置错后成功 `cudaMalloc` → ret=0；Peek | **1** | sticky **存活于成功调用**（成功不清除） |
| E4 | 再 Get → 1；Peek | 0 | Get 返回值 = 当时 sticky 并清除 |
| E5 | 工作线程置错；主线程 Peek | 0 | **per-thread 隔离** |
| E6 | `cudaMalloc(NULL,64)` → ret=1；GetLastError | 1 | 参数错误也入 sticky；出参未被写 |
| E7 | `cudaMemcpy(kind=99)` → ret=**21**；GetLastError | 21 | 坏方向 = `cudaErrorInvalidMemcpyDirection(21)`，入 sticky |
| E8 | `cudaMemGetInfo(NULL,NULL)` → **0** | 0 | **NULL 宽容**（见 OQ-14） |
| E9 | `cudaMalloc(&p,0)` → 0，p=NULL；Peek | 0 | 0 尺寸 = success（OQ-1 兑现），不入 sticky |

**compat v1 实现与之逐条对齐**（P6 八步序列两侧全同、P7 隔离一致）：任何非
success 结果写入 TLS sticky；Get 读+清；Peek 只读；成功调用不触碰 sticky。

### 2.5 OQ-13 指针属性接受性（已解：Default 推断的基础数据）

`cuPointerGetAttribute(MEMORY_TYPE)` 实测（`ocrt_oq_probe.c` [OQ-13]）：

| 指针 | 结果 |
|------|------|
| 普通 `malloc` 宿主指针 | **r=1（拒绝！）** |
| 栈数组宿主指针 | **r=1（拒绝）** |
| `cudaMalloc` 设备指针 | r=0，type=2（DEVICE） |
| `cudaHostAlloc` 固定内存 | r=0，type=1（HOST） |

而官方 runtime 的 `cudaMemcpyDefault` **接受普通宿主指针**（P9：栈数组 H2D/D2H
→ 0）。**推断设计（已实现并验证）**：设备侧决定——查询成功且 type=DEVICE →
设备；**查询被拒（INVALID_VALUE）→ 视为宿主**（普通宿主内存与垃圾指针无法
区分，但官方文档对方向不匹配对声明 UB，cuda_runtime_api.h:5926-5929，镜像该
契约而非超越它）。四方向组合 P9/P10e 全过。v1 边界：array/managed（UNIFIED/
ARRAY type）指针归入"非设备"，compat 内存族没有产出它们的入口，不会遇到
（OQ-21 落地时重审）。

### 2.6 OQ-14 `cudaMemGetInfo` NULL 宽容（已解）

官方实测矩阵（[OQ-14] + P14）：`(NULL,NULL)` → 0（no-op success）；
`(&f,NULL)` → 0 且 **f 被写**；`(NULL,&t)` → 0 且 t 被写。与直觉（及 ocrt
预检 → 1）**相反**——runtime 宽容。compat 实现 = scratch 查询 + 选择性拷贝
（P14 三组合两侧码同、值同）。**教训：宽容度也是行为，逐轴实测再写码**（坑-5）。

### 2.7 错误映射表首版（按值映射 + 名称分歧记录，OQ-4 首批全量）

驱动枚举（cuda.h CUresult 2517-3179）与 runtime 枚举（driver_types.h
cudaError）**常用码数值一致**，但部分名称分歧。compat `compat_map_error()`
按值映射，逐行标注出处：[D] = SA-0154/0155/0156/0157 差分实测双侧一致；
[H] = 仅公开头取值，**逐码差分前不许假设**（foundation OQ-4 纪律）。

| 值 | 驱动名 | runtime 名 | 分歧 | 证 |
|----|--------|-----------|------|----|
| 0 | CUDA_SUCCESS | cudaSuccess | — | [D] |
| 1 | CUDA_ERROR_INVALID_VALUE | cudaErrorInvalidValue | — | [D] |
| 2 | CUDA_ERROR_OUT_OF_MEMORY | cudaErrorMemoryAllocation | **名称分歧** | [D]* |
| 3 | CUDA_ERROR_NOT_INITIALIZED | cudaErrorInitializationError | **名称分歧** | [D]* |
| 4 | CUDA_ERROR_DEINITIALIZED | cudaErrorCudartUnloading | **名称分歧（差异大）** | [H] |
| 200 | CUDA_ERROR_INVALID_IMAGE | cudaErrorInvalidKernelImage | **名称分歧** | [D] |
| 201 | CUDA_ERROR_INVALID_CONTEXT | cudaErrorDeviceUninitialized | **名称分歧** | [H] |
| 209 | CUDA_ERROR_NO_BINARY_FOR_GPU | cudaErrorNoKernelImageForDevice | **名称分歧** | [H] |
| 218 | CUDA_ERROR_INVALID_PTX | cudaErrorInvalidPtx | — | [H] |
| 300/301/302/303/304 | INVALID_SOURCE / FILE_NOT_FOUND / SHARED_OBJECT_SYMBOL_NOT_FOUND / SHARED_OBJECT_INIT_FAILED / OPERATING_SYSTEM | InvalidSource / FileNotFound / SharedObjectSymbolNotFound / SharedObjectInitFailed / OperatingSystem | — | [H] |
| 400 | CUDA_ERROR_INVALID_HANDLE | cudaErrorInvalidResourceHandle | **名称分歧**（runtime 无 "InvalidHandle" 名） | [D] |
| 401 | CUDA_ERROR_ILLEGAL_STATE | cudaErrorIllegalState | — | [H] |
| 500 | CUDA_ERROR_NOT_FOUND | cudaErrorSymbolNotFound | **名称分歧** | [D] |
| 600 | CUDA_ERROR_NOT_READY | cudaErrorNotReady | — | [D] |
| 700/701/702 | ILLEGAL_ADDRESS / LAUNCH_OUT_OF_RESOURCES / LAUNCH_TIMEOUT | IllegalAddress / LaunchOutOfResources / LaunchTimeout | — | [H] |
| 719 | CUDA_ERROR_LAUNCH_FAILED | cudaErrorLaunchFailure | **名称分歧**（Failed vs Failure） | [H] |
| 800 | CUDA_ERROR_NOT_PERMITTED | cudaErrorNotPermitted | — | [H] |
| 999 | CUDA_ERROR_UNKNOWN | cudaErrorUnknown | — | [H] |

\* 2/3 的数值一致来自 SA-0154 D7 系（0/1 实核）+ 枚举头实核；2/3 本身未造
输入差分（OOM 造输入受环境限制，OQ-6）——标 [D]* 诚实记录。

未识别驱动码 / ocrt 内部哨兵（`OCRT_ERR_NO_DRIVER` -1001）→ **999**
（cudaErrorUnknown）。NO_DRIVER 的官方对应行为在无驱动环境不可测——不猜
（OQ-23）。

### 2.8 符号版本化实核（坑⑥纪律第四次适用 + SA-0158 关键输入）

- **驱动侧新增 2 符号**（nm -D + cuda.h 双核，2026-12-18）：
  `cuPointerGetAttribute`（cuda.h:14357，仅基础名导出，无 _v2）、
  `cuCtxGetCurrent`（cuda.h:6446，仅基础名）。顺带实核：
  `cuCtxPushCurrent/PopCurrent` 有基础名 + `_v2` 双导出（与 Destroy 族同款
  模式——将来用 Push/Pop 绑 `_v2`）。
- **官方 runtime 符号带 ELF 版本节点**：`nm -D libcudart.so.13` 显示
  `cudaMalloc@@libcudart.so.13` 等；`readelf -V` 实核版本定义节点
  `libcudart.so.13`（BASE + 普通节点各一）。**dlsym 绑平名即可**（解析到默认
  版本）——本单探针即如此。
- **消费方携带版本化未定义引用**（readelf -V 实核，SA-0158 关键）：任何链
  官方 cudart 的二进制（本单探针就是样本）的 `.gnu.version_r` 记录
  `File: libcudart.so.13, Name: libcudart.so.13` 的版本需求。**推论**：若
  SA-0158 要 drop-in 替换，compat .so 大概率需要 **DT_SONAME = libcudart.so.13
  + 版本脚本定义 `libcudart.so.13` 节点**（本单 .so 无 soname、无版本节点——
  dlopen/dlsym 场景不需要，替换场景需要）。glibc 对版本不匹配是硬错还是回退
  **未实测，SA-0158 首验**（OQ-19）。
- **compat .so 导出面卫生**：`-fvisibility=hidden` + 9 个符号显式
  `visibility("default")` → `nm -D --defined-only` 实核 = 恰好 9 个官方名，
  ocrt 内部零泄漏；`ldd`/`readelf -d` 实核无 libcuda/libcudart NEEDED。

## 3. 差分验证记录

**环境**（2026-12-18，与 SA-0154/0155/0156 同机）：WSL2 Ubuntu-24.04.5
（kernel 6.18.58.1）· RTX 4070 Laptop GPU（sm_89，8188 MiB）· 驱动 617.14
（UMD 13040）· cudart 13.0.96（13000）· gcc 13.3.0 · 驱动
`/usr/lib/wsl/lib/libcuda.so.1`。
**复跑**：`bash src/foundation/compat/build_compat.sh --run`（跑前
`nvidia-smi` 确认空闲；日志落 `$HOME/ocrt-compat-build/logs/`，仓库外）。
**方法**：compat 侧 = dlopen .so + dlsym 官方名（框架式接入）；参照侧 = 链
官方 cudart（TEST-ONLY 观察器）。同序列双侧各跑一遍，比码/比数据。

### 3.1 compat-mem 对照探针（`ocrt_compat_mem_probe.c`）：**86 PASS / 0 FAIL**

| # | 轴 | 官方 | compat | 判定 |
|---|----|------|--------|------|
| P1 | 往返完整性 {1,17,4096,1MiB}：alloc→H2D 图案→D2H→memcmp→free | 全对 | 全对 | ✅ |
| P2 | `cudaMalloc(0)` → 0+NULL；`cudaFree(NULL)` → 0 | 0/NULL/0 | 0/NULL/0 | ✅（OQ-1 兑现） |
| P3 | `cudaMalloc(NULL,64)` | 1 | 1 | ✅（出参不写） |
| P4 | 指针对齐 %512 | 0x…000 | 0x…000 | ✅ |
| P5 | `cudaFree(0x10)` | 1 | 1 | ✅ |
| P6 | sticky 八步序列（置错→Get→Peek→Peek→成功malloc→Peek→Get→Peek） | 1,1,0,0,0,0,0,0 | 全同 | ✅（§2.4 语义双侧一致） |
| P7 | sticky per-thread 隔离（工作线程置错） | 自身见错/主线程净 | 全同 | ✅ |
| P8 | memset 低字节截断 0x1A5→0xA5（64B 读回） | 全 0xA5 | 全 0xA5 | ✅ |
| P9 | memcpy 五方向：HtoD/DtoH/DtoD/HtoH/Default 数据 + 坏 kind=99 | 全 0 + 数据对 + 21 | 全同 | ✅（Default 推断 §2.5 兑现） |
| P10a | async H2D（NULL 流）→ 官方 legacy sync → D2H | — | 数据对 | ✅（跨 API 完成语义） |
| P10b | **async H2D（官方创建的流）→ 官方 sync → D2H** | — | 数据对 | ✅（**OQ-9 句柄桥端到端**） |
| P10c | async DtoD（NULL 流） | — | 数据对 | ✅ |
| P10d | async memset（NULL 流 + 官方流） | — | 数据对 | ✅（句柄桥 × memset） |
| P10e | async Default 双向（官方序列 vs compat 序列配对） | 0/0 + 数据对 | 0/0 + 数据对 | ✅ |
| P11 | memGetInfo：total>0、free≤total、**双侧 total 相等** | 8585216000 | 8585216000 | ✅（free 差 0） |
| P12 | 跨 API 释放：compat 分配→官方 free / 官方分配→compat free | 0 | 0 | ✅（primary ctx 地址空间） |
| P13 | 跨侧数据可见：compat 写→官方读 / 官方写→compat 读 | 数据对 | 数据对 | ✅ |
| P14 | memGetInfo NULL 三组合（OQ-14 目标） | 0/写 f/写 t | 码同、值同 | ✅ |

### 3.2 OQ 前置探针（`ocrt_oq_probe.c`）

[OQ-9] 句柄互认 9 轴全 ACCEPTED（§2.2）；[OQ-12] 5 轴（§2.3）；[OQ-4] E1-E9
（§2.4）；[OQ-13] 4 轴（§2.5）；[OQ-14] 4 组合（§2.6）。完整日志：
`docs/reports/2026-12-18-sa-0157-compat-mem.md`。

### 3.3 回归（ocrt 纯追加扩展后，SA-0154/0155/0156 既有套件原样复跑）

`bash src/foundation/tests/build_and_run.sh --run`（脚本未动）：
三套 selftest **PASS (0 failures)**；三套差分探针 mismatch axes = 1/0/0
（1 = SA-0154 已知 0 尺寸 D2 记录轴，非失败）。**追加未破坏已落盘逻辑。**

**产物 md5**（2026-12-18，`$HOME/ocrt-compat-build/artifacts.md5`）：
`libocrt_compat.so` = `601dec7f131291b4fedd395c4a0edc80` ·
`ocrt_oq_probe` = `a2f715f48b63a93d31682b3523d9e039` ·
`ocrt_compat_mem_probe` = `cc0bcbcf25721084977e2f75ae2a2f5e`。

## 4. 开放问题

- **OQ-15/16/17（沿 SA-0156，不变）**：框架 kernel 经 cudart 注册表启动
  （`cudaLaunchKernel` 拦截是独立硬骨头）；`CUDA_MODULE_LOADING` 惰性加载；
  launch 失败码族（701/719/异步错误）未实测。
- **OQ-19（新增，SA-0158 首验）**：compat .so 的 **soname + ELF 版本节点**
  策略——drop-in 替换 libcudart.so.13 需要 `DT_SONAME=libcudart.so.13` +
  版本脚本定义 `libcudart.so.13` 节点（§2.8 证据：消费方携带版本化未定义
  引用）；glibc 对缺失版本节点是硬错还是回退未实测。venv 替换 vs
  LD_PRELOAD vs LD_LIBRARY_PATH 前置的取舍同单定（决策 3「一次性切」的
  落点）。
- **OQ-20（新增，= OQ-3/OQ-12 落地）**：ocrt 线程安全化（init 锁）+ compat
  per-thread ctx 懒绑定实现（§2.3 设计）+ `g_ocrt_init_done` 原子化。
  多线程框架（PyTorch）前置。
- **OQ-21（新增，= OQ-7/10 汇流）**：pinned 宿主内存（`cudaMallocHost/
  cudaHostAlloc` → `cuMemHostAlloc`）——真异步重叠 + 框架 D2H 性能路径大概率
  必用；OQ-13 已证 pinned 内存被驱动查询识别（type=HOST），Default 推断对
  pinned 指针天然正确。
- **OQ-22（新增）**：`cudaGetErrorString/Name`——框架错误宏（PyTorch
  C10_CUDA_CHECK 等）必调；需要名称表（与官方字符串逐字对齐需黑盒转录，
  工作量小但面广）；compat-launch 单一并考虑。
- **OQ-23（新增）**：`OCRT_ERR_NO_DRIVER` 的官方对应码——无驱动环境不可测，
  不猜；有裸机环境时补。
- **OQ-1（沿 SA-0154）**：0 尺寸 success+NULL 的跨驱动版本稳定性仍只一次实测
  （本单 E9/P2 又添两例，同机同版本）；多版本确认仍开放。
- **OQ-6（沿 SA-0154）**：WSL sysmem 回退（超量分配不报错）——差分基线注明
  环境；P11 的 total=8585216000 含此环境因素。

## 5. 坑（最贵的知识）

1. **`cuPointerGetAttribute(MEMORY_TYPE)` 拒绝普通宿主指针**（OQ-13：r=1），
   但官方 runtime 的 Default 接受普通宿主指针——**推断不能假设双侧查询都
   成功**：设备侧决定 + 拒绝视为宿主。首版实现（双侧都要求查询成功且 type
   精确匹配）直接翻车（P9 Default 双侧 FAIL），数据驱动修正后全过。
2. **对照宏重复求值带副作用的实参**：`CHECK_EQ(label, cudaFree(p), 0)` 型宏
   把 `cudaFree(p)` 求值了三遍（比较一遍 + 打印两遍）→ 三重释放 + 打印值
   全错（P12 显示 official=1 实为二次释放的错码，首判 PASS 掩盖不了显示污染）。
   **修正**：do-while + 局部临时变量，实参只求值一次（SA-0156 坑-8「复用结果
   变量咬人」的宏版）。
3. **printf 实参求值顺序 unspecified**：`INFO("... ret=%d ms=%f", f(), ms)`
   里 gcc 可能先读 `ms` 再调 `f()`——混合 elapsed 首次运行打印出初始值 -1.0
   （实为 ret=0 成功）。**有副作用/有依赖的调用先取回局部变量再打印**。
4. **C 里枚举转换要带 `enum` 关键字**：`cudaMemcpyKind` 无平名 typedef
   （公开头签名也写 `enum cudaMemcpyKind`），`(cudaMemcpyKind)99` 编译错；
   另 `cudaEventCreate` 是**单参**（带 flags 的是 `cudaEventCreateWithFlags`
   ——SA-0155 坑-5 的 runtime 侧同款）。写转录签名前逐个核公开头声明行。
5. **宽容度也是行为**：官方 `cudaMemGetInfo(NULL,NULL)` → success（直觉是
   INVALID_VALUE，ocrt 预检也返回 1）——先实测（E8/OQ-14 矩阵）再写实现，
   否则 compat 会在"看起来更严谨"的方向上偏离官方（P14 修复后对齐）。
6. **混合 runtime+driver 事件的 elapsed 可为微负**（-0.058ms，时间戳采样
   噪声）——同一性判据是 ret=0，不是值的符号/大小；别把噪声钉成断言
   （foundation 坑-4「环境/时序行为不钉死」的本单版本）。
7. **红线 grep 会被注释命中（坑③再现）**：compat 源码注释里有 "dlopen+dlsym"
   字样 → 原始 grep 误报。**修正**：dl* 检查走 `gcc -E` 去注释；include 检查
   用 `#include` 锚定模式（注释里的路径不含该序列）。**双口径**（原始 grep
   查 include 锚定 + 去注释 grep 查代码）才是真红线。
8. **WSL 默认发行版 ≠ 工作发行版**：本机 `wsl.exe` 默认启 Ubuntu-26.04
   （无 CUDA toolkit），前三单环境在 **Ubuntu-24.04**——所有命令显式
   `wsl.exe -d Ubuntu-24.04`。开工先 `wsl -l -v` + 验 toolkit 路径。
9. **PowerShell 吃管道/引号**（坑①延伸）：`wsl.exe -- bash -c '...|...'`
   的内层引号/管道会被 PowerShell 撕碎——**含特殊字符的命令一律脚本文件化**
   （任务书 §五纪律，本单 9 个临时脚本全部文件化执行）。
10. **官方 .so 的符号版本节点是替换场景的暗礁**：`cudaMalloc@@libcudart.so.13`
    + 消费方 `.gnu.version_r` 版本需求（§2.8 实核）——dlopen 场景无感，
    drop-in 替换场景可能是硬错；SA-0158 首验项（OQ-19），别等 PyTorch 跑
    起来才发现加载失败。

## 6. 来源

| 结论 | 来源 |
|------|------|
| 官方符号名/签名/枚举/文档注释（转录依据） | 公开头 `/usr/local/cuda-13.0/include/cuda_runtime_api.h`（cudaMalloc 4554-4581、cudaFree 4725-4752、cudaMemcpy 5920-5957、cudaMemcpyAsync 6332、cudaMemset 6807、cudaMemsetAsync 6923、cudaMemGetInfo 5725-5752、cudaGetLastError 1105-1165、cudaPeekAtLastError 1167-1216）+ `driver_types.h`（cudaStream_t/cudaEvent_t 2998/3003、cudaMemcpyKind 1246-1252、cudaError 枚举体）+ `cuda.h`（CUresult 2517-3179、CUpointer_attribute 900-912、CUmemorytype 1110-1115、cuPointerGetAttribute 14357、cuCtxGetCurrent 6446） |
| OQ-9 句柄同一性（运行时互认 9 轴） | `ocrt_oq_probe.c` [OQ-9] 实测（SA-0157，2026-12-18） |
| OQ-12 线程模型（per-thread ctx + 懒绑定） | [OQ-12a-d] + sticky-E5 实测 |
| OQ-4 sticky 语义矩阵 E1-E9 | [OQ-4] 实测 |
| OQ-13 指针属性接受性 / OQ-14 memGetInfo NULL | [OQ-13]/[OQ-14] 实测 |
| 官方 runtime 符号版本节点 + 消费方版本化引用 | `nm -D` / `readelf -V` libcudart.so.13.0.96 + 本单探针二进制（2026-12-18 实核） |
| compat 行为平价 86 检查 | `ocrt_compat_mem_probe.c` P1-P14 实测（日志 `$HOME/ocrt-compat-build/logs/20261218-125419/`） |
| 回归（追加无破坏） | `tests/build_and_run.sh --run` 原样复跑（2026-12-18） |
| 运行日志与产物 md5 | `docs/reports/2026-12-18-sa-0157-compat-mem.md` |

> 净室声明：以上全部来自**公开头文件声明与文档注释、公开文档语义、black-box
> 实测**。未反编译、未提取官方二进制、未读官方实现。compat 构建不给 CUDA
> include 路径（结构上排除官方头依赖）；对照官方仅经 TEST-ONLY 探针。

---

## 附录 A：SA-0158（PyTorch 内存路径 E2E）建议——还差什么（诚实清单）

**本单已备**：内存族 9 符号平价（86 检查）；句柄桥模式（OQ-9 → borrow，
P10b/d 端到端）；sticky/错误映射/0 尺寸/截断等 runtime 语义；导出面卫生
（恰好 9 符号、零 CUDA NEEDED）；线程模型设计定稿（§2.3）。

**SA-0158 开工前还差（按依赖序）**：

1. **符号覆盖盘点（第一件事，便宜）**：`nm -D --undefined-only
   libtorch_cuda.so | grep -E ' (cuda|cu)[A-Z]'` 列全 PyTorch 实际引用的
   runtime 符号——本单 9 个大概率只是零头（流/事件/设备查询/属性/错误字符串/
   pinned 都在里面）。**先盘点再定 scope**，别边跑边补。
2. **soname + 版本节点 + 替换方式（OQ-19，加载成败的第一关）**：
   - 证据已在案（§2.8）：消费方携带 `libcudart.so.13` 版本化未定义引用；
   - 候选路径：(a) compat .so 加 `-Wl,-soname,libcudart.so.13` + 版本脚本
     定义 `libcudart.so.13` 节点，venv 内替换或 LD_LIBRARY_PATH 前置
     （决策 3「一次性切」的落点——替换后官方 cudart 对 PyTorch 不可见）；
     (b) LD_PRELOAD（不动 venv，但 preload 符号优先级需验证）；
   - **首验实验**：最小 C 程序链官方 cudart → 换成 compat .so 跑同一二进制
     （加载 + 一个 cudaMalloc），验 glibc 对版本节点缺失的行为（硬错 or
     回退）→ 定 soname/版本脚本方案。**这一步不过，PyTorch 免谈。**
3. **线程模型落地（OQ-20，多线程框架硬前置）**：§2.3 设计 → 实现：
   ocrt init 加锁 + compat per-thread ctx 懒绑定（retain+setCurrent 或
   PushCurrent_v2）+ compat 全局态原子化。PyTorch 工作线程必踩 12b/12c 路径。
4. **缺失符号族按盘点结果补**（每族 = 转录 + ocrt 接线 + 对照探针，本单模式
   复制）：预判必补 = 流族（cudaStreamCreate/Destroy/Synchronize/Query +
   cudaStreamCreateWithFlags——OQ-9 已证句柄可直接驱动）、事件族、设备族
   （cudaGetDevice/GetDeviceCount/GetDeviceProperties——primary ctx 路线下
   属性面要逐轴核）、错误字符串（OQ-22）、pinned（OQ-21，性能路径）。
5. **kernel 启动链不在本单验收**（沿 SA-0156 附录 A）：PyTorch 一算就穿到
   `cudaLaunchKernel`（OQ-15 fatbin/注册表硬骨头）——SA-0158 验收靶建议定在
   **纯内存路径 E2E**（tensor 分配/H2D/D2H/memset 经 compat，不触发计算），
   计算路径留给 compat-launch 单。`torch.empty(...).to('cuda')` 若触发
   kernel（如 zero_()）会穿——盘点时确认 PyTorch 内存路径是否纯 memcpy。
6. **sticky 的异步源**：本单 sticky 只收同步错误（E1 系）；launch 族落地后
   kernel 异步错误入 sticky 的路径（cudaGetLastError 在坏 launch 后）要进
   对照探针（OQ-17 联动）。
7. **治理沿用**：SA-0158 仍不自行 commit/push；venv 替换属"替换官方库"——
   任务书级授权 + PM 拍板后动（本单红线 3 的边界在 SA-0158 才打开）。

**风险排序**：① 版本节点/加载（2，可能硬错，先验）；② 符号面缺口（1/4，
工作量确定但面可能大）；③ 线程模型（3，设计已定稿，工程化）；④ kernel
链（明确出 scope，不押）。
