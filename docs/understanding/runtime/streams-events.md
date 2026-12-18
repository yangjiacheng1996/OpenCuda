# docs/understanding/runtime/streams-events.md

> **族**：独立基座 runtime 服务层 · streams/events 族。**状态**：SA-0155 spike 首稿（2026-12-18）。
> 前置 = `foundation.md`（SA-0154：内存族 + 驱动接入 + primary context，判定 WORKS）。
> 六段式（目标边界 / 黑盒模型 / 差分验证记录 / 开放问题 / 坑 / 来源），每条结论标来源。
> PM 策展；SA 经 PM 提交发现。附录 A = 可行性判定与第 ③ 单（module/launch）建议。

---

## 1. 目标边界

**本单（SA-0155 / T-foundation-rt-stream）**：在 ocrt 上加 **streams + events 服务**
（自有 API 名），纯驱动 API 实现，GPU 跑通 + 行为对照官方：

- **streams**：`ocrtStreamCreate / Destroy / Synchronize / Query`；
- **流序异步内存**：`ocrtMemcpyAsync`（H2D/D2H/D2D 方向化，经 `cuMemcpy*Async_v2`）+
  `ocrtMemsetAsync`（经 `cuMemsetD8Async`）；
- **events**：`ocrtEventCreate / Destroy / Record / Synchronize / Query / ElapsedTime`；
- 差分探针 `ocrt_se_diff_probe.c`（TEST-ONLY 观察器，链 cudart）+ selftest
  `ocrt_se_selftest.c`（零 cudart）。

**不做**（bounded，后续单）：kernel launch、stream priority / capture / callback、
`cuStreamWaitEvent`（流间事件等待）、pinned host memory（真异步重叠的前提，OQ-7 遗留）、
多流性能调优、线程模型（OQ-3 仍开放——流是 per-thread 语义的载体，生产层设计时处理）、
per-thread default stream（`__CUDA_API_PTSZ` 家族全部不碰，只绑基础/版本化符号）。

**红线沿用**（任务书 §二）：净室 §2（公开头 cuda.h 声明/文档注释 + black-box 观察）；
绿地（零 cudart/forward 引用，`build_and_run.sh` gcc -E grep + ldd 双自检过）；
dlsym 只绑显式版本化名（本单再次立功，见 §5 坑-1）；扩 `src/foundation/ocrt/` +
新增 tests，不改 SA-0154 已落盘逻辑（ocrt.c 纯追加；旧内存服务一字未动，回归全绿）。

## 2. 黑盒模型（驱动 API stream/event 模型——观察行为，非复制实现）

### 2.1 句柄模型

- `CUstream` / `CUevent` 都是**不透明结构指针**（公开头 cuda.h 291–292 行）。
- **NULL 句柄 = legacy NULL stream**，是合法参数（`cuStreamQuery/sync(0)` 实测 →0）；
  它与显式 stream 的同步语义不同（NULL 流与所有阻塞流同步——公开文档语义），
  兼容层必须原样保留这个语义（不能特判成错误）。
- ocrt 设计：`ocrt_stream` / `ocrt_event` 是**一字包装**（内含驱动句柄），不是裸别名。
  理由：① ocrt.h 保持零驱动类型（驱动词汇不上漏）；② 生产层有天然的 per-handle
  记账锚点（线程模型 OQ-3、未来句柄注册表）。spike 开销 = 一次 malloc/对象。

### 2.2 流语义（cuStream* 族，公开文档 + 实测）

- 创建：`cuStreamCreate(CUstream*, flags)`；flags = `CU_STREAM_DEFAULT(0)` /
  `CU_STREAM_NON_BLOCKING(1)`；**未知 flag → INVALID_VALUE(1)**（实测两侧一致，差分 §4）。
  基础名符号即当前版（无 _v2）。
- 销毁：`cuStreamDestroy_v2`（基础名是 _v2 的宏别名，公开头 140 行）。
- **流内序**：同一 stream 上的操作严格按入队顺序执行——实测验证（memset 全量 →
  async H2D 覆盖 → 部分 memset，终态 = 顺序执行结果，selftest [4] VERIFIED）。
  这是 stream-ordered memory 语义的核心，也是「异步内存不需要同步 API」的根据。
- **跨流无序**：不同 stream 之间无隐含顺序（各自独立，实测双流出数据各自正确）。
- `cuStreamQuery`：空流/已完成 → SUCCESS(0)；有未完成工作 → **NOT_READY(600)**
  （实测：32MiB pageable async H2D 入队后立即 query → 600）。
  **注意 pageable staging 竞态**：pageable 主存的 async 拷贝由驱动内部暂存，
  「入队后立刻 query」的 ready/not-ready **两侧都是时序相关的**（差分 §2 实测到
  ocrt=0/cuda=600 的反向竞态）——不能把某一侧的瞬时值钉死成断言（§5 坑-2）。
- `cuStreamSynchronize`：阻塞至流内全部完成；对空流/NULL 流均合法（实测 →0）。

### 2.3 事件语义（cuEvent* 族，公开文档 + 实测）

- 创建：`cuEventCreate(CUevent*, flags)`；flags = `CU_EVENT_DEFAULT(0)` /
  `CU_EVENT_BLOCKING_SYNC(1)` / `CU_EVENT_DISABLE_TIMING(2)`。基础名符号即当前版。
- `cuEventRecord(event, stream)`：把 stream 当前进度点记入 event（stream 可为 NULL）。
- `cuEventQuery`：**未 record 过的 event → SUCCESS(0)**（两侧实测一致；驱动文档
  列了 NOT_READY/INVALID_HANDLE 的可能返回，但「没记过 = 没有未完成工作」→ success
  与文档不矛盾——观察结果记录在案）。record 后未完成 → NOT_READY(600)（文档）。
- `cuEventSynchronize`：阻塞至捕获的工作完成。
- `cuEventElapsedTime_v2(float*, start, end)`：两个**计时使能且已 record** 的 event
  之间的毫秒数。**对 DISABLE_TIMING event → INVALID_HANDLE(400)**（两侧实测一致，
  不是 INVALID_VALUE——记录）。elapsed 是 **GPU 侧时间戳差**，可以大于宿主侧
  wall-clock（selftest 实测 0.505ms elapsed vs 0.127ms sync wall——record 点在
  驱动队列里，elapsed 包含入队到执行之间的排队时间；观察记录，兼容层照传即可）。
- 数值巧合（对兼容层错误映射重要）：`cudaErrorNotReady == CUDA_ERROR_NOT_READY == 600`、
  `cudaErrorInvalidHandle == CUDA_ERROR_INVALID_HANDLE == 400`、
  `cudaErrorInvalidValue == 1`、`cudaSuccess == 0`（差分 §4 实核）——但**全表逐码
  差分前不许假设**（沿用 foundation.md OQ-4 纪律）。

### 2.4 CUDA 13 符号版本化实核（本单新增证据，坑⑥纪律再次适用）

`nm -D /usr/lib/wsl/lib/libcuda.so.1` + 公开头 cuda.h 100–215 行别名表实核：

| 入口 | 绑定符号 | 依据 |
|------|----------|------|
| cuStreamCreate | 基础名 | 无 _v2 导出；头内无别名 |
| cuStreamDestroy | **cuStreamDestroy_v2** | 头 140 行 `#define cuStreamDestroy cuStreamDestroy_v2` |
| cuStreamQuery / cuStreamSynchronize | 基础名 | 无 _v2 导出（`_ptsz` 仅 per-thread-stream 构建） |
| cuEventCreate / cuEventRecord / cuEventSynchronize / cuEventQuery | 基础名 | 无 _v2 导出 |
| cuEventDestroy | **cuEventDestroy_v2** | 头 141 行别名 |
| cuEventElapsedTime | **cuEventElapsedTime_v2** | 头 172 行别名；**基础名符号是废弃的指针签名旧版**（`CUevent*` 参数），绑错即崩 |
| cuMemcpyHtoD/DtoH/DtoDAsync | **_v2** | 头 117–119 行 `__CUDA_API_PTSZ(..._v2)` 别名 |
| cuMemsetD8Async | 基础名 | **无 _v2 变体**（nm 实核：仅基础名 + _ptsz）——与直觉相反，别想当然加 _v2 |

### 2.5 与 SA-0154 primary context 的协同

- 流/事件创建要求**当前上下文**——ocrt 的 init 已 retain + set primary context，
  流事件直接继承，零额外接线。
- **跨 API 完成语义可见**（差分 §5 VERIFIED）：ocrt 流上的 async 写 + 官方同步读、
  官方流上的 async 写 + ocrt 同步读，数据全对——同一 primary context 下，
  「流完成」这一事实在两 API 间无壁垒。兼容层暴露官方 stream/event 符号名的
  行为基石成立（SA-0154 证了地址空间互通，本单证了**执行/完成语义**互通）。
- 未验证：官方 API 直接吃 ocrt 创建的 stream/event **句柄**（cudaStream_t 与 CUstream
  的句柄同一性）。spike 未测（ocrt 包装句柄故意不外露）；公开 driver_types.h 暗示
  `cudaStream_t` 即 `CUstream_st*`，若成立则兼容层可零成本透传——留给兼容层单验证
  （§4 OQ-2）。

## 3. 差分验证记录

**环境**（2026-12-18，与 SA-0154 同机同时段）：WSL2 Ubuntu-24.04（kernel 6.18.58.1）·
RTX 4070 Laptop GPU · 驱动 615.78.02（UMD 13040）· cudart 13.0.96（13000）· gcc 13.3.0。
**复跑**：`bash src/foundation/tests/build_and_run.sh --run`（跑前 nvidia-smi 确认空闲）。
完整日志：`docs/reports/2026-12-18-sa-0155-foundation-rt-stream.md` §五。
**方法**：同进程内 ocrt vs 官方 runtime，同输入序列比行为；pageable 竞态轴只记录
不硬断言（foundation.md §5 坑-4 教训的直接应用）。

| # | 轴 | 官方行为（实测） | ocrt 行为（实测） | 判定 |
|---|----|------------------|-------------------|------|
| S1 | 流序 async 往返完整性（stream 上 async H2D→sync→async D2H，尺寸 {1,17,4096,1MiB}） | 数据全对 | 数据全对 | ✅ 一致 |
| S2 | 入队 64MiB pageable async H2D 后立即 stream query | cuda=600 NOT_READY | ocrt=0 SUCCESS（**反向竞态**，另一次运行 ocrt=600/cuda=0） | ⚠️ 竞态轴：两侧都「可能 ready 可能 not-ready」，pageable staging 时序相关——记录，不判分歧 |
| S2b | 同步后 query | 0 | 0 | ✅ 一致 |
| S3 | event elapsed（同一段 async 工作夹在两个计时 event 间） | 0.490 ms | 1.451 ms（3.0x，同数量级；wall 亦不同） | ✅ 量级一致（elapsed 是 GPU 侧时间戳差，非性能承诺） |
| S4a | stream 创建坏 flags(0xFFFFFFFF) | cuda=1 INVALID_VALUE | ocrt=1 | ✅ 一致 |
| S4b | **未 record** 的 event 上 query | cuda=0 SUCCESS | ocrt=0 SUCCESS | ✅ 一致（文档允许 NOT_READY，实测两侧都 success——记录） |
| S4c | DISABLE_TIMING event 对上 elapsed | cuda=400 INVALID_HANDLE | ocrt=400 | ✅ 一致（注意是 400 不是 1） |
| S4d | 错误码数值域 | notReady=600 / invalidHandle=400 / invalidValue=1 / success=0 | NOT_READY=600 / INVALID_HANDLE=400 / 1 / 0 | ✅ 数值重合（全表逐码差分前仍不许假设） |
| S5 | 跨 API 流完成可见性：ocrt 流 async 写 + cuda 同步读；cuda 流 async 写 + ocrt 同步读 | VERIFIED | VERIFIED | ✅ 同一 primary context，完成语义互通 |
| S6 | legacy NULL stream async 往返 | cuda=OK | ocrt=OK（sync/query NULL → 0） | ✅ 一致 |

**selftest**（纯 ocrt，零 cudart）：pre-init 契约（stream/event 都 →3）+ 流生命周期
（default/non-blocking/destroy）+ 4 尺寸流序 async 往返 + 32MiB query 观察 +
**流内序 VERIFIED**（memset→copy→部分 memset 终态正确）+ 双流出 + event
record/query/sync/elapsed + DISABLE_TIMING elapsed 拒绝（→400）+ 边界记录 +
shutdown→re-init 生命周期 → **SELFTEST PASS (0 failures)**。

**结论**：streams/events 6+ 轴全部一致或已归因（唯一 ⚠️ 是 pageable 竞态的
物理性质，非实现分歧）。**独立基座 streams/events 路线 WORKS。**

## 4. 开放问题

- **OQ-9（句柄同一性）**：`cudaStream_t`/`cudaEvent_t` 与 `CUstream`/`CUevent` 是否
  就是同一句柄（公开 driver_types.h 暗示是）？若是，兼容层可零成本透传官方符号；
  若不是（runtime 有私有包装），兼容层需自建映射表。留给 compat 单首个实验。
- **OQ-10（pageable async 的真实语义）**：pageable 主存上的「async」H2D 由驱动
  staging，完成时机不保证与 host 重叠（S2 竞态即其表象）。真异步重叠需要
  **pinned memory**（`cudaHostAlloc`/`cuMemHostAlloc`，foundation OQ-7 遗留）——
  LLM 推理路径大概率必须；建议 pinned 族与 launch 单并行考虑。
- **OQ-11（流间同步原语）**：`cuStreamWaitEvent` / `cuStreamAddCallback` 未接。
  框架（PyTorch 等）大量用 event 做流间依赖；compat 单大概率需要，接线成本低
  （表加一行）。
- **OQ-12（线程模型 × 流）**：流是 per-thread 语义载体（哪个线程创建的流、哪个
  线程 sync）。spike 单线程回避了 OQ-3；compat 单开工前必须定 per-thread context
  方案（`cuCtxPushCurrent/PopCurrent` 或 TLS），流/事件服务可能需加句柄归属检查。
- **OQ-13（per-thread default stream）**：`__CUDA_API_PTSZ` 家族（cuStreamQuery_ptsz
  等）在 per-thread default stream 编译单元下语义不同。框架若以 PTDS 编译，
  兼容层需决定映射到基础符号还是 _ptsz 符号——查框架实际链接的符号名再定。
- **OQ-14（多设备）**：spike 固定 device 0。流/事件绑定创建时上下文；多卡时
  兼容层需 per-device 服务实例或调用前切 ctx。后置。

## 5. 坑（最贵的知识）

1. **`cuEventElapsedTime` 基础名符号是废弃的旧签名**（`float*` vs 旧
   `CUevent**` 指针版并存于驱动库），公开头 172 行 `#define` 到 `_v2`——绑基础名
   dlsym 会拿到旧符号，参数布局不同 → 未定义行为。**dlsym 前nm + 读头文件别名表
   双核**，本单 14 个新符号逐个核过（§2.4 表）。
2. **pageable async 的 query 结果是竞态，不是行为差异**：差分 [2] 实测到
   ocrt=ready/cuda=not-ready 和 ocrt=not-ready/cuda=ready 两个方向都出现过。
   断言只能钉「sync 后两侧都 0」；入队后瞬时时序只记录。（foundation 坑-4
   「环境行为不钉死」的流版本。）
3. **`-std=c11` 下 `clock_gettime/CLOCK_MONOTONIC` 不可见**：需
   `#define _POSIX_C_SOURCE 200809L`（在系统头 include 之前），否则
   implicit-declaration 警告 + 编译错误。测试代码也守红线构建口径。
4. **C 注释里的 `cudaStream*/cudaEvent*` 会终止块注释**（`*/` 提前闭合）→
   后面的文字变成代码，报错信息天书（unknown type name、stray UTF-8）。
   注释里写 family 名别带 `*/` 序列。
5. **runtime 的 `cudaStreamCreate` 不收 flags**（收 flags 的是
   `cudaStreamCreateWithFlags`）；驱动 `cuStreamCreate` 收。差分对照时别把
   flags 轴测到错误入口上。
6. **DISABLE_TIMING event 上 elapsed 返回 400 INVALID_HANDLE**（直觉是
   INVALID_VALUE）；「未 record 的 event 上 query」两侧都返回 0 而非文档列出的
   NOT_READY。文档列的是「可能返回集」，实测才是行为——记录，别按文档直觉写断言。
7. **`cuMemsetD8Async` 没有 _v2**（与 cuMemcpy*Async_v2 相反）；版本化不是
   「一律加 _v2」而是「逐个核」。

## 6. 来源

| 结论 | 来源 |
|------|------|
| stream/event 句柄/flags/返回码语义 | 公开头 `/usr/local/cuda-13.0/include/cuda.h`（cuStreamCreate 14949、cuStreamQuery 15766、cuStreamSynchronize 15795、cuEventCreate 15946、cuEventRecord 15989、cuEventQuery 16071、cuEventSynchronize 16102、cuEventElapsedTime_v2 16179、cuMemcpyAsync 10497、cuMemsetD8Async 11507；枚举 428–459、2799、2828 行）+ spike 实测 |
| CUDA 13 符号版本化表（§2.4） | `nm -D /usr/lib/wsl/lib/libcuda.so.1` + cuda.h 100–215 行别名表（2026-12-18 实核） |
| 流内序/跨流无序/完成语义互通 | selftest [4][5] + 差分 S1/S5 实测（SA-0155，2026-12-18） |
| pageable 竞态 | 差分 S2 两次运行观察（一正一反） |
| 错误码数值域 | 差分 S4 实测（cuda_runtime_api.h 枚举 + cuGetErrorString） |
| 运行日志与产物 md5 | `docs/reports/2026-12-18-sa-0155-foundation-rt-stream.md` |

> 净室声明：以上全部来自**公开头文件声明与文档注释、公开文档语义、black-box 实测**。
> 未反编译、未提取官方二进制、未读官方实现。

---

## 附录 A：可行性判定与第 ③ 单（module/launch）建议

**判定：streams/events 独立实现 WORKS。**

1. **功能**：流序 async 内存（H2D/D2H/D2D/memset）+ 流内序 + 双流出 + event
   record/sync/elapsed 全链路 GPU 真跑通（selftest 0 failures）；
2. **行为**：与官方 10 轴差分 0 分歧（唯一 ⚠️ 为 pageable 竞态物理性质，已归因）；
   错误码数值域与官方重合（600/400/1/0 实核）；
3. **架构**：与 SA-0154 primary context 协同零额外接线；跨 API **完成语义**互通
   验证（S5）——加上 SA-0154 的地址空间互通，兼容层两大行为基石（内存 + 执行）
   都已落地；
4. **净室/绿地**：红线双自检过；构建仍零 toolkit 依赖（签名自转录）。

**坑全在 §5，全部有解且已解；无未决阻塞项。**

**第 ③ 单（T-foundation-rt-modlaunch）切法建议**：

1. **面**：`ocrtModuleLoad / ocrtModuleLoadData / ocrtModuleGetFunction /
   ocrtLaunchKernel`（经 `cuModuleLoad`/`cuModuleLoadData`/`cuModuleGetFunction`/
   `cuLaunchKernel`——注意 cuLaunchKernel 有 _ptsz 别名，绑基础名，先 nm 核）；
   顺带接线 OQ-11（`cuStreamWaitEvent`，一行表项）让流事件族完整闭环。
2. **深度探针先行**（AGENTS.md §5 流程）：module 加载格式（PTX vs CUBIN、fatbin）、
   kernel 参数打包（kernelParams vs extra）、launch 与流的交互——先黑盒模型再实现。
   计算内核已直接用驱动侧（继承资产），本单是**收编进 ocrt 服务层**，风险低。
3. **验收靶**：launch 一个最小 kernel（如向量填充/axpy）到 ocrt stream，event
   elapsed 计时，D2H 校验——同时打通「流 + 事件 + launch」三件套，为 compat-mem
   单（第 ④ 单）铺路。
4. **兼容层单前置**：先解 OQ-9（句柄同一性）与 OQ-12（线程模型），再动官方符号名。
