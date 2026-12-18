# docs/understanding/runtime/foundation.md

> **族**：独立基座 runtime 服务层（foundation）。**状态**：SA-0154 spike 首稿（2026-12-18）。
> 本文是 `docs/understanding/` 的第一份文档，遵循 AGENTS.md §5 六段式约定
> （目标边界 / 黑盒模型 / 差分验证记录 / 开放问题 / 坑 / 来源），每条结论标来源。
> PM 策展；SA 经 PM 提交发现。附录 A/B 为任务书要求的**设计草图**与**可行性判定**。

---

## 1. 目标边界

**这一层是什么**：独立基座（AGENTS.md v2 §1「两端一箱」的中箱）的 runtime 服务层。
对外（上端）最终提供 **CUDA 兼容 API 面**（官方符号名，框架按名链接）；对内是
**自由设计的独立实现**，唯一 NVIDIA 依赖 = 官方驱动 `libcuda.so.1`（公开文档接口）。

**本单（SA-0154）边界**：可行性 spike，只做**内存族**（malloc/free/memcpy/memset/
memgetinfo）+ 驱动接入层 + 上下文接入（primary context）。**不做**：流/事件/模块/
launch（后续单，见附录 B 切单建议）、线程安全、异步变体、pinned memory、生产级错误
映射。spike 代码在 `src/foundation/`，**不进主构建**，不改任何现有文件。

**净室与绿地红线**（任务书 §二）：
- 只用公开驱动 API 规格（公开头 `cuda.h` 的声明与文档注释）+ 观察行为；不反编译、
  不提取官方二进制；
- 不引用 `src/forward/`、无 `OPENCUDA_FORWARD_*`、**foundation 代码零 cudart 引用**
  （`build_and_run.sh` 内置双重自检：`gcc -E` 去注释后 grep + `ldd` 二进制级验证）；
- 差分探针（`tests/ocrt_diff_probe.c`）是**测试专用观察器**，允许链 cudart——
  差分的定义就是观察官方行为（AGENTS.md §6），它不属于 foundation。

## 2. 黑盒模型（驱动 API 内存模型——观察行为，非复制实现）

以下为 spike 实测 + 公开文档观察所得的驱动 API 内存服务黑盒模型：

### 2.1 两层结构与唯一依赖

- 官方栈分两层：**runtime API**（libcudart 等官方用户态库，本项目禁触）与
  **driver API**（libcuda.so.1，公开、允许）。框架（PyTorch 等）按 runtime 符号名
  链接；计算内核（本项目已独立）直接用 driver API。
- 接入正道 = `dlopen("libcuda.so.1") + dlsym`。WSL 上 ldconfig 解析到
  `/usr/lib/wsl/lib/libcuda.so.1`（来源：spike 实测 + 任务书 §五）。
- **不 include 官方头、不链官方库也能干活**：spike 自带最小驱动函数表
  （`ocrt_driver.h`，签名照公开规格转录），构建机**无需装 CUDA toolkit**
  （来源：spike 构建实测——selftest 编译零 toolkit 依赖）。

### 2.2 上下文模型（本单最关键的发现）

- 驱动 API 的内存操作要求**当前上下文**；runtime API 把这件事藏起来——它隐式使用
  每设备的 **primary context**。
- 独立实现要获得与官方 runtime **同一地址空间**，正确姿势 =
  `cuDevicePrimaryCtxRetain(dev)` + `cuCtxSetCurrent(ctx)`（retain 而非新建 ctx）。
- **实测验证**（差分 §3 D6/D8）：ocrt 分配的指针，官方 `cudaFree` 能释放（→0）；
  官方 `cudaMalloc` 的指针，`cuMemFree_v2` 能释放（→0）；跨 API 读写数据一致。
  即：**primary context 路线下，驱动侧与 runtime 侧指针完全互通**。
  这是兼容层能安全暴露官方符号名的架构基石（来源：SA-0154 差分探针 §6/§8 实测）。
- CUDA 13 细节：`cuCtxCreate` 基础名签名已变（新增 `CUctxCreateParams`，公开头
  6275 行可见）；`cuDevicePrimaryCtxRelease` 基础名经宏别名指向 `_v2`。
  **教训：dlsym 一律绑显式版本化符号名**（如 `cuDevicePrimaryCtxRelease_v2`），
  不赌基础名稳定（来源：公开头 cuda.h CUDA 13.0 实核）。

### 2.3 内存语义（cuMemAlloc_v2 族，公开文档 + 实测）

- 线性设备内存；对齐满足任意变量类型（**实测两侧均 512B 对齐**，D5）；**不清零**。
- `bytes == 0` → 驱动返回 `CUDA_ERROR_INVALID_VALUE(1)`（公开文档明载）。
  **但官方 `cudaMalloc(0)` 实测返回 success(0) 且指针为 NULL**（D2，公开文档对
  size-0 沉默）——runtime 与 driver 在 0 尺寸上**行为不同**，兼容层必须特判（§4 OQ-1）。
- 超量分配：文档称返回 `CUDA_ERROR_OUT_OF_MEMORY(2)`；**WSL 实测 free+1GiB 仍成功**
  （WDDM sysmem 回退，D4）——环境相关行为，裸机 Linux 预期不同（§4 OQ-6）。
- `cuMemFree_v2(NULL)` 实测 **success（no-op）**，与 `cudaFree(NULL)` 的公开文档
  no-op 语义一致（D7）——意外但一致，兼容层无需特判。
- 错误模型：驱动 API **直接返回 CUresult**，没有 runtime 的 per-thread sticky
  last-error（`cudaGetLastError` 那套）。兼容层需自建（§4 OQ-4）。
- `CUdeviceptr` = 64-bit 句柄；64-bit 主机上可与 `void*` 互转（spike 实现如此）。

### 2.4 服务层独立实现的最小形态（spike 已验证）

```
框架/兼容层（未来） ──官方符号名──▶ ocrt 服务层（自有名字，本单）
                                      │  ocrtMalloc/Free/Memcpy/Memset/...
                                      ▼
                              驱动函数表（dlopen+dlsym，唯一碰 dl 的层）
                                      ▼
                         libcuda.so.1（公开驱动接口）──▶ GPU
```

生命周期：`ocrtInit`（幂等 + 引用计数）= 加载驱动 → `cuInit(0)` → 选设备 →
retain primary ctx → set current；`ocrtShutdown` = 解绑 current → release retain。
**与 runtime 不同：ocrt 不自动初始化**（未 init 调用服务 → `NOT_INITIALIZED(3)`，
驱动风格契约）；官方 runtime 是懒自动初始化的——兼容层要补自动 init（§4 OQ-2）。

## 3. 差分验证记录

**环境**（2026-12-18）：WSL2 Ubuntu-24.04 · RTX 4070 Laptop GPU ·
驱动 615.78.02（KMD 617.14，CUDA UMD 13.4，`cuDriverGetVersion=13040`）·
cudart 13.0.96（`cudaRuntimeGetVersion=13000`）· gcc 13.3.0 ·
复跑：`bash src/foundation/tests/build_and_run.sh --run`（跑前 `nvidia-smi` 确认空闲）。
**方法**：同一进程内，ocrt 与官方 runtime 对同一输入序列各跑一遍，比**行为**
（结果/错误码/指针性质），不比实现。完整日志：`docs/reports/2026-12-18-sa-0154-foundation-rt-mem.md`。

| # | 轴 | 官方行为（实测） | ocrt 行为（实测） | 判定 |
|---|----|------------------|-------------------|------|
| D1 | 往返完整性：alloc→H2D 图案→D2H→memcmp→free，尺寸 {1, 17, 4096, 1MiB} | 全 OK | 全 OK | ✅ 一致 |
| D2 | 0 尺寸分配 | `cudaMalloc(0)` → **0（success），ptr=NULL**；随后 `cudaFree(NULL)` → 0 | `ocrtMalloc(0)` → **1（INVALID_VALUE）**，ptr 不动 | ⚠️ **不同**（驱动文档明载 0→INVALID_VALUE；runtime 文档沉默）。兼容层需特判，见 OQ-1 |
| D3 | 超量分配（free+1GiB ≈ 8078MiB，free 7054MiB） | success（WDDM sysmem 回退） | success（同） | ✅ 一致（环境相关，OQ-6） |
| D4 | 返回指针对齐 | %512 == 0 | %512 == 0 | ✅ 一致 |
| D5 | memset 语义 | `cudaMemset(p, 0x1A5, n)` 每字节写**低 8 位** 0xA5（实测） | `ocrtMemset(p, 0xA5, n)` 内容逐字节相同 | ✅ 一致（runtime 收 int 写低字节；driver 收 unsigned char——兼容层截断即可） |
| D6 | 跨 API 数据互通 | ocrt H2D 写 a → ocrt D2D a→b → **cuda D2H 读 b：数据一致**；cudaMemset 写 a → ocrt D2H 读 a：一致 | — | ✅ VERIFIED（同一地址空间） |
| D7 | 错误码形态 | success=0；`cudaFree(0x10)`=1；`cudaFree(NULL)`=0 | 同轴：0 / 1 / 0 | ✅ 数值一致（cudaErrorInvalidValue==CUDA_ERROR_INVALID_VALUE==1；cudaSuccess==CUDA_SUCCESS==0） |
| D8 | 跨 API 释放（实验性） | `cudaFree(ocrt 分配的 ptr)` → **0** | `ocrtFree(cuda 分配的 ptr)` → **0** | ✅ 双方都接受对方指针（primary context 同一 VA 空间） |

**selftest**（纯 ocrt，零 cudart）：6 尺寸往返 + memset 全/局部 + DtoD + 边界
（0 尺寸/超量/bogus free/NULL free，记录式）+ shutdown→re-init 生命周期 →
**SELFTEST PASS (0 failures)**。

**结论**：内存族 8 轴中 7 轴行为一致；唯一差异（D2 零尺寸）是**可映射的语义点**
而非路线障碍——兼容层加一条特判即可（且该差异方向明确：runtime 比 driver 宽容）。

## 4. 开放问题

- **OQ-1（0 尺寸语义）**：`cudaMalloc(0)` → success + NULL 指针，是跨驱动版本的稳定
  行为吗？（文档沉默，仅一次实测。）兼容层拟特判：size==0 → `*devPtr=NULL` +
  success（对齐实测观察）。需后续差分单在多版本上确认；框架侧 0 字节分配
  （如空 tensor）是否真会走到 cudaMalloc 也需查。
- **OQ-2（自动初始化）**：官方 runtime 首个 API 调用隐式 init；ocrt 要求显式
  `ocrtInit`。兼容层每个入口要包一层「ensure init」。低风险，生产单处理。
- **OQ-3（线程安全 / per-thread context）**：spike 单线程。框架多线程 → 生产层需
  per-thread current context（`cuCtxPushCurrent/PopCurrent` 或 TLS）+ 服务层加锁/
  无锁设计。流事件族开工前必须定方案。
- **OQ-4（sticky last-error）**：runtime 有 per-thread sticky error
  （`cudaGetLastError/cudaPeekAtLastError`）；驱动直接返回码。兼容层需自建错误
  记录 + CUresult→cudaError_t 映射表（D7 显示常用码数值恰好一致，但全表需逐码
  差分，不能假设）。
- **OQ-5（异步变体）**：`cudaMemcpyAsync/cudaMemsetAsync` 依赖流；驱动侧对应
  `cuMemcpy*Async/cuMemset*Async` + `cuStreamCreate`。随流族单做。
- **OQ-6（环境相关行为）**：WSL/WDDM 的 sysmem 回退让超量分配成功；裸机 Linux
  预期 OOM。差分基线需注明环境；有条件时在裸机复测 D3。
- **OQ-7（pinned/managed/pitch/array 内存）**：`cudaMallocHost/cudaHostAlloc/
  cudaMallocPitch/cudaMallocArray/cudaMallocManaged` 的驱动对应面
  （`cuMemHostAlloc/cuMemAllocPitch/cuArrayCreate/cuMemAllocManaged`）未测；
  LLM 推理路径大概率要 pinned + async，列后续族。
- **OQ-8（内存池）**：`cudaMallocFromPoolAsync/cuMemAllocFromPoolAsync`（公开头
  13685 行可见）是否进 scope？PyTorch 缓存分配器在其下，预计框架不直接调；后置。

## 5. 坑（最贵的知识）

1. **PowerShell 吃 `$(...)`**：`wsl.exe -- bash -lc "...$(date)..."` 里 `$()` 会被
   PowerShell 先展开（报 Get-Date 错、日志名碎成 `run-.log`）。**含 `$` 的命令一律
   单引号包 bash -lc 参数**（任务书 §五「含 `$` 命令脚本文件化」同理）。
2. **未初始化语义别混**：spike 初版 `require_init` 先查「驱动已加载」再查「已
   init」，导致 init 前调用服务返回 `-1001(NO_DRIVER)` 而非驱动风格的
   `NOT_INITIALIZED(3)`，selftest [0] 直接 FAIL。**修正**：未 init 一律 3；
   NO_DRIVER 哨兵只由 `ocrtInit` 自己报（加载失败原因）。行为对照要对照**驱动
   API 的契约**，不是对照自己的直觉。
3. **红线 grep 自检会误报注释**：初版自检 `grep -r cudart src/foundation/ocrt/`
   被 ocrt.h 里「**不**链接 libcudart」这句注释 itself 命中（说啥反被啥抓）。
   **修正**：`gcc -E` 去注释后再 grep（只查真代码）+ `ldd` 二进制级验证
   （selftest 链接段无任何 CUDA 库）——双保险才是真红线。
4. **WSL 超量分配不报错**：OOM 测试想当然「free+1GiB 必失败」，实测两侧都成功
   （WDDM sysmem 回退）。**差分探针不能把环境行为钉死成断言**——改成记录四象限
   （都成/都败/败码同/败码异/分歧），分歧才计数。
5. **`cuMemFree_v2(NULL)` 成功**：直觉上驱动应该拒绝 NULL，实测 no-op success
   （恰好与 `cudaFree(NULL)` 文档语义一致）。**别「修」它**——它是行为，不是 bug。
6. **CUDA 13 基础符号名不可赌**：`cuCtxCreate` 基础名签名已变（多一个
   `CUctxCreateParams*` 参数），`cuDevicePrimaryCtxRelease` 基础名是 `_v2` 的宏
   别名。**dlsym 只绑显式版本化名**；用基础名前必须实核公开头。
7. **stubs 陷阱（预防性记录）**：`/usr/local/cuda-13.0/lib64/stubs/libcuda.so` 是
   链接期占位 stub，运行必失败。本 spike 用 dlopen 天然避开了；后续任何单若图省
   事 `-lcuda` 链 stub，会在运行时炸——**驱动接入只走 dlopen**。
8. **`*.log` 被 .gitignore 吞**：运行日志落仓库内不会入库。日志放
   `$HOME/ocrt-spike-build/`（WSL ext4，不污染仓库）+ 全文嵌进
   `docs/reports/2026-12-18-sa-0154-*.md`（可复跑 + 可审计）。

## 6. 来源

| 结论 | 来源 |
|------|------|
| 驱动 API 内存语义（对齐/不清零/0→INVALID_VALUE/OOM 码） | 公开头 `/usr/local/cuda-13.0/include/cuda.h` cuMemAlloc_v2 文档注释（8578–8609 行）+ spike 实测 |
| `cudaMalloc` size-0 文档沉默、实测 success+NULL | 公开头 `cuda_runtime_api.h` 4554–4581 行（文档无 size-0 条款）+ 差分探针 D2 实测 |
| primary context 互通性 | 差分探针 D6/D8 实测（SA-0154，2026-12-18） |
| CUDA 13 符号版本化（cuCtxCreate 变签名 / Release→_v2 别名） | 公开头 cuda.h 149/6275 行实核 + `nm -D libcuda.so.1` |
| WSL sysmem 回退 | 差分探针 D3 实测（环境：WSL2 + RTX 4070 Laptop）|
| dlopen 解析路径 | `ldconfig -p`（/usr/lib/wsl/lib/libcuda.so.1）+ spike 加载器实测 |
| 运行日志与产物 md5 | `docs/reports/2026-12-18-sa-0154-foundation-rt-mem.md` |

> 净室声明：以上全部来自**公开头文件文档注释、公开文档语义、black-box 实测**。
> 未反编译、未提取官方二进制、未读官方实现。

---

## 附录 A：设计草图——runtime 服务层 → 驱动 API 映射（一页纸）

**分层**（兼容层是「对外 CUDA 兼容」的唯一所在；ocrt 是对内独立服务；驱动表是唯一
NVIDIA 触点）：

```
┌─ 框架（PyTorch/TF/JAX + LLM/MinerU/OCR）────── 按官方符号名链接 ─┐
│  兼容层 compat/：官方符号名(cudaMalloc…) + 自动init + per-thread   │
│  sticky error + CUresult→cudaError_t 映射 + 语义特判(0尺寸等)      │
├─ ocrt 服务层（本层，自有名字）：ocrtMalloc/Free/Memcpy/Memset/…   │
│  （未来：ocrtStream*/Event*/Module*/Launch*；线程安全；异步变体）  │
├─ 驱动函数表（dlopen+dlsym，唯一碰 dl 的层；显式版本化符号名）      │
└─ libcuda.so.1（公开驱动接口）→ GPU                                │
```

**族映射表**（→ 后续单逐个细化；✅=本单已验证）：

| runtime 服务面 | ocrt 内部（拟） | 驱动 API | 状态 |
|----------------|-----------------|----------|------|
| 初始化/上下文 | ocrtInit/Shutdown（幂等+refcount；生产：per-thread ctx 栈） | cuInit, cuDeviceGetCount/Get, cuDevicePrimaryCtxRetain/Release_v2, cuCtxSetCurrent（生产+cuCtxPush/PopCurrent） | ✅ spike |
| 内存（同步） | ocrtMalloc/Free/Memcpy/Memset/MemGetInfo | cuMemAlloc_v2, cuMemFree_v2, cuMemcpy{HtoD,DtoH,DtoD}_v2, cuMemsetD8/D32_v2, cuMemGetInfo_v2 | ✅ spike（本单） |
| 内存（pinned/特殊） | ocrtMallocHost/FreeHost, ocrtMallocPitch, ocrtMallocManaged, ocrtMallocArray | cuMemHostAlloc, cuMemFreeHost, cuMemAllocPitch, cuMemAllocManaged, cuArrayCreate | 后续（OQ-7） |
| 内存（异步/池） | ocrtMemcpyAsync…, ocrtMallocFromPool | cuMemcpy*Async, cuMemset*Async, cuMemAllocFromPoolAsync | 随流族（OQ-5/8） |
| 流 | ocrtStreamCreate/Destroy/Synchronize/Query | cuStreamCreate, cuStreamDestroy_v2, cuStreamSynchronize, cuStreamQuery | 后续单 |
| 事件 | ocrtEventCreate/Record/Synchronize/ElapsedTime | cuEventCreate, cuEventRecord, cuEventSynchronize, cuEventElapsedTime | 后续单 |
| 模块 | ocrtModuleLoad/LoadData/GetFunction | cuModuleLoad, cuModuleLoadData, cuModuleGetFunction | 后续单（计算内核已直接用驱动侧，兼容层接线即可） |
| launch | ocrtLaunchKernel | cuLaunchKernel | 后续单（同上） |
| 设备属性 | ocrtDeviceGetAttribute/Name/Count | cuDeviceGetAttribute, cuDeviceGetName, cuDeviceGetCount | Name/Count ✅ spike；属性后续 |
| 错误处理 | 兼容层：per-thread sticky error + 映射表 | （驱动直接返回 CUresult，无 sticky） | 后续（OQ-4；D7 起始数据） |

**兼容层职责清单**（从差分观察反推，全部有实测依据）：官方符号名；ensure-init
（OQ-2）；0 尺寸特判（D2/OQ-1）；memset int→低字节截断（D5）；sticky last-error
（OQ-4）；错误码映射表（D7 显示常用码数值一致，但**逐码差分后才许上线**）。

## 附录 B：可行性判定与后续切单建议

**判定：独立基座路线 works。** 核心前提——「纯靠公开驱动 API 独立提供 runtime
内存服务，不碰官方用户态库、不转发」——已在真 GPU 上验证：

1. **功能**：分配→写→读→校验→释放全链路 PASS（selftest，6 尺寸 + 边界 + 生命周期）；
2. **行为**：与官方 cudaMalloc 族 8 轴差分 7 轴一致；唯一差异（0 尺寸）方向明确、
   可特判映射，不是路线障碍；
3. **架构**：primary context 路线让 ocrt 与官方 runtime 共享同一地址空间
   （跨 API 指针/释放/数据全互通，D6/D8）——兼容层暴露官方符号名的基石成立；
4. **净室/绿地**：foundation 代码零 cudart 引用（cpp 级 grep + ldd 双自检过）；
   驱动接入 = dlopen 公开正道；构建无需 toolkit。

**坑都在 §5，全部有解且已解**（spike 内修复或规避）；无未决阻塞项。

**风险与代价（诚实记录）**：spike 单线程、无错误映射表、WSL 环境行为（OQ-6）；
生产层工作量在 OQ-3/4/5（线程模型、sticky error、异步族），不在「能不能」而在
「工程化」。

**后续单切法建议**（每单 = 一族 + 差分扩展 + 理解文档更新；PM 定夺）：

1. **T-foundation-rt-streams**：流 + 事件族（cuStream*/cuEvent*）+ 异步 memcpy/
   memset——同时解 OQ-3 线程模型的前置（流本身是 per-thread 语义的载体）；
2. **T-foundation-rt-modlaunch**：模块 + launch 面接线（计算内核已独立，这单是
   把 cuModuleLoad/cuLaunchKernel 收编进 ocrt 服务层）；
3. **T-foundation-compat-mem**：兼容层第一片——cudaMalloc/Free/Memcpy/Memset/
   MemGetInfo 官方符号名 on ocrt（含自动 init、0 尺寸特判、错误映射表首版、
   sticky error）；验收靶 = 一个最小 PyTorch E2E（tensor 分配/拷贝走通）；
4. 每单开工先补该族**深度探针**（黑盒模型 → 理解文档 → 实现，AGENTS.md §5 流程）。
