# docs/understanding/runtime/module-launch.md

> **族**：独立基座 runtime 服务层 · module/launch 族。**状态**：SA-0156 spike 首稿（2026-12-18）。
> 前置 = `foundation.md`（SA-0154：内存 + primary context，WORKS）+
> `streams-events.md`（SA-0155：streams/events + 跨 API 执行/完成互通，WORKS）。
> 六段式（目标边界 / 黑盒模型 / 差分验证记录 / 开放问题 / 坑 / 来源），每条结论标来源。
> PM 策展；SA 经 PM 提交发现。附录 A = 可行性判定与第 ④ 单（compat-mem）建议。

---

## 1. 目标边界

**本单（SA-0156 / T-foundation-rt-launch）**：在 ocrt 上加 **module + launch 服务**
（自有 API 名），纯驱动 API 实现，自有最小 kernel（nvcc 编译成 CUBIN/PTX），
GPU 跑通 + 行为对照官方：

- **module**：`ocrtModuleLoad`（文件：cubin/PTX/fatbin）/ `ocrtModuleLoadData`
  （内存镜像）/ `ocrtModuleUnload`；
- **function**：`ocrtGetFunction`（模块内按名取 kernel 句柄；missing → 500）；
- **launch**：`ocrtLaunchKernel`（grid/block + shared + **ocrt stream** +
  kernelParams/extra——异步，语义与流序内存操作一致）；
- **streamWaitEvent 接线**（streams-events OQ-11 闭环）：`ocrtStreamWaitEvent`
  ——设备侧跨流依赖原语；
- **最小 kernel**：自有源 `tests/kernels/ocrt_ml_kernels.cu`（add1/dup 两个
  `extern "C" __global__`），nvcc 13.0 编译成 sm_89 CUBIN + PTX（**净室：
  自己写的源 + 公开工具链，镜像是我们产出的输入**）。

**不做**（bounded，后续单）：fatbin 专项（`cuModuleLoadFatBinary` 未接——
LoadData 实测吃 cubin/PTX，fatbin 留给框架侧需求出现时）、`cuModuleGetGlobal/
TexRef`（模块内全局变量/纹理——本 spike kernel 无全局状态）、launch 属性
（`cuLaunchKernelEx` / cluster / mem-sync domain）、CUDA graphs、stream capture、
per-thread default stream（`_ptsz` 家族全部不绑）、`cuLibrary*` 新式加载 API、
多设备（固定 device 0）、线程模型（OQ-3/12 仍开放——launch 是 per-thread
current-context 语义的最重用户，生产层设计时处理）。

**红线沿用**（任务书 §二）：净室 §2（公开头 cuda.h 声明/文档注释 + black-box
观察 + 自有 kernel 源）；绿地（零 cudart/forward 引用进 foundation，双自检过）；
dlsym 只绑显式核过的符号名（本单 6 个新符号逐个 nm + cuda.h 双核，§2.4）；
扩 `src/foundation/ocrt/` + tests，SA-0154/0155 已落盘逻辑一字未动（纯追加，
回归全绿）。

## 2. 黑盒模型（驱动 API module/launch 模型——观察行为，非复制实现）

### 2.1 模块模型（cuModule* 族，公开文档 + 实测）

- `CUmodule` / `CUfunction` 都是**不透明结构指针**（公开头 cuda.h 283–284 行）。
- **module = 加载进当前上下文的 kernel 镜像**；镜像三形态（公开文档明载 +
  实测两种）：**cubin**（架构锁定，sm_89 只跑 8.9 设备）、**PTX 文本**
  （驱动 JIT 到当前设备——实测加载+首launch 全通，跨架构可移植）、fatbin
  （未测，OQ-15）。
- **镜像必须含当前设备的码**，否则驱动拒绝：垃圾镜像实测 →
  `INVALID_IMAGE(200)`（ocrt 与官方驱动直连一致，差分 [4d]）。文档另列
  `NO_BINARY_FOR_GPU(209)`（错架构 cubin 的预期形态，本单未造该输入）。
- **kernel 按名查找**：`cuModuleGetFunction(module, name)`；missing name →
  `NOT_FOUND(500)`（实测 ocrt 与官方直连一致，差分 [4a]）。**名字 = 目标文件
  符号名**——C++ linkage 会 mangle（附参数编码），**kernel 源用 `extern "C"`
  得到稳定平名**（§5 坑-6）。一个 module 可含多个 kernel（实测双 kernel 模块）。
- **生命周期**：module 属于加载它的上下文；`cuModuleUnload` 后其 function
  句柄失效（UB 契约，未测——危险输入不测）；unload→reload→relaunch 循环实测
  OK（selftest [11]）。
- 驱动**不做惰性资源分配**：模块所需内存分配失败则 load 直接失败（公开文档）。

### 2.2 launch 模型（cuLaunchKernel，公开文档 + 实测）

- 签名：`cuLaunchKernel(f, gridX/Y/Z, blockX/Y/Z, sharedMemBytes, hStream,
  kernelParams, extra)`（公开头 17537 行）。
- **异步**：入队到 stream 即返回；完成经 stream sync/query 或 event 观察
  ——与流序内存操作语义完全一致（实测 launch 后 stream sync + D2H 校验全对）。
  `hStream = NULL` = legacy NULL stream（实测合法）。
- **参数打包两种形态**（公开文档）：`kernelParams` = 「每参数一个指针，指向
  参数值」的数组（本 spike 用这个：device ptr、float、int 直接取地址）；
  `extra` = `CU_LAUNCH_PARAM_BUFFER_POINTER/SIZE` 缓冲形态。**两者同时非 NULL
  → INVALID_VALUE(1)**（实测 ocrt=1，文档明载）。
- **边界拒绝**（实测三方一致：官方驱动直连 / ocrt / 官方 runtime）：
  grid 维为 0 → `INVALID_VALUE(1)`（差分 [4b]）。
- **上下文来源**：launch 的上下文取自 stream（或 NULL stream 时的 current
  context）（公开文档）。ocrt 的 init 已 set current primary context，
  零额外接线。
- 文档要求 kernel 含参数信息（toolchain ≥3.2）或无参数，否则
  `INVALID_IMAGE`——nvcc 13 产物天然满足（未造反例）。

### 2.3 streamWaitEvent（跨流依赖，公开文档 + 实测）

- `cuStreamWaitEvent(hStream, hEvent, flags)`：让 hStream 的**未来工作**等待
  event 捕获的工作；event 可来自不同上下文/设备（公开文档）。flags 日常用
  `CU_EVENT_WAIT_DEFAULT(0)`。
- **实测语义**（ocrt 与官方行为一致，差分 [5]）：A 流写 → record ev →
  B 流 waitEvent → B 流写：B 的结果严格基于 A 的写入（8192 元素逐位验证
  `c==(a+1)+2`）。这是框架（PyTorch 等）流间依赖的核心原语。
- **边界**（实测记录）：NULL event → `INVALID_HANDLE(400)`（文档「may not be
  NULL」兑现）；**从未 record 过的 event 上 wait → SUCCESS(0)**——与 SA-0155
  「未 record = 没有未完成工作」模型自洽（§5 坑-5：别按文档直觉写断言）。

### 2.4 CUDA 13 符号版本化实核（本单新增证据，坑⑥纪律第三次适用）

`nm -D /usr/lib/wsl/lib/libcuda.so.1` + 公开头 cuda.h 别名表实核
（2026-12-18，202 行完整日志 §六）：

| 入口 | 绑定符号 | 依据 |
|------|----------|------|
| cuModuleLoad | 基础名 | nm：仅基础名导出 |
| cuModuleLoadData | 基础名 | 同上 |
| cuModuleUnload | 基础名 | 同上 |
| cuModuleGetFunction | 基础名 | **无 _v2**（任务书预警「核 _v2」——实核结果：不存在，别加） |
| cuLaunchKernel | 基础名 | nm：基础名 + `_ptsz`；头 212 行 `__CUDA_API_PTSZ` 别名——绑基础名，`_ptsz` 不绑（PTDS 超纲，OQ-13） |
| cuStreamWaitEvent | 基础名 | nm：基础名 + `_ptsz`；头 203 行同上 |

**6/6 全基础名**——与前两单「有的 _v2 有的没有」相比本单更整齐，但**结论
不变：逐个核，不套规律**（`cuModuleGetFunction` 的 _v2 猜测被实核否决正是
纪律的价值）。

### 2.5 错误码数值域扩展 + 名称分歧发现（对兼容层映射表重要）

本单实测新触碰的码（ocrt 与官方直连/runtime 数值一致）：

| 值 | 驱动名（cuda.h） | runtime 名（driver_types.h） | 备注 |
|----|------------------|------------------------------|------|
| 1 | INVALID_VALUE | cudaErrorInvalidValue | 零维 launch / params+extra 双设 |
| 200 | INVALID_IMAGE | **cudaErrorInvalidKernelImage** | 垃圾镜像 |
| 400 | INVALID_HANDLE | **cudaErrorInvalidResourceHandle** | NULL event 上 wait |
| 500 | NOT_FOUND | **cudaErrorSymbolNotFound** | getFunction missing name |
| 600 | NOT_READY | cudaErrorNotReady | （SA-0155 已有） |

**关键发现**：200/400/500 三档 **runtime 与 driver 的枚举名不同、值相同**
（driver_types.h 561/738/759 行实核；`cudaErrorInvalidHandle` 这个名字在
CUDA 13 runtime 枚举里**根本不存在**，文档注释里提它是历史残留）。
**兼容层错误映射必须按值映射，且映射表要记录名称分歧**（foundation OQ-4
的第一批实数据）。701 LAUNCH_OUT_OF_RESOURCES / 719 LAUNCH_FAILED 等
launch 失败码未实测（需要造越资源输入，后续）。

### 2.6 与前两单基石的协同 + 第三根基石（kernel 执行互通）

- **地址空间互通**（SA-0154）之上，本单差分 [2] 直接验证了 **PyTorch 场景**：
  `cudaMalloc` 的 buffer + ocrt kernel launch → 结果正确；反向（ocrtMalloc +
  官方 launch）同样正确。
- **执行/完成语义互通**（SA-0155 S5）之上，本单差分 [3] 把它推进到
  **kernel 写**：ocrt 流上的 kernel 写 + 官方同步读 VERIFIED；官方 kernel 写
  + ocrt 同步读 VERIFIED。
- 三根兼容层基石至此齐了：**① 地址空间（内存）② 执行/完成（流/事件）
  ③ kernel 执行互通（launch）**——兼容层暴露官方符号名的行为地基全部实测在案。
- ocrt 设计延续：`ocrt_module` / `ocrt_function` 与 stream/event 同款**一字
  包装**（驱动词汇不上漏 + 生产层记账锚点）；错误一律透传（observe, don't
  editorialize）；`kernelParams` 语义原样转达驱动。

## 3. 差分验证记录

**环境**（2026-12-18，与 SA-0154/0155 同机同时段）：WSL2 Ubuntu-24.04
（kernel 6.18.58.1）· RTX 4070 Laptop GPU（sm_89）· 驱动 615.78.02
（UMD 13040）· cudart 13.0.96（13000）· nvcc 13.0.88 · gcc 13.3.0。
**复跑**：`bash src/foundation/tests/build_and_run.sh --run`（跑前 nvidia-smi
确认空闲；kernel 镜像由脚本用 nvcc 现场编译，arch 从 nvidia-smi compute_cap
推导）。完整日志：`docs/reports/2026-12-18-sa-0156-foundation-rt-launch.md` §五。
**方法**：同进程内 ocrt vs 官方双通道——官方 **runtime** `cudaLaunchKernel`
（探针自带 nvcc 编译的参考 `__global__` kernel）+ 官方 **driver** 直连
（探针内 dlopen libcuda 观察 `cuLaunchKernel`/`cuModule*`，TEST-ONLY）；比行为
不比实现。

| # | 轴 | 官方行为（实测） | ocrt 行为（实测） | 判定 |
|---|----|------------------|-------------------|------|
| M1 | launch 结果平价：同输入同数学，官方 `cudaLaunchKernel`（参考 kernel）vs ocrt（cubin）1Mi float | 结果对 | 结果对，**跨 API 逐位相等** | ✅ 一致 |
| M2 | 跨 API buffer（PyTorch 场景）：cudaMalloc+ocrt launch / ocrtMalloc+官方 launch | 双向正确 | — | ✅ VERIFIED |
| M3 | 跨 API 完成可见性（kernel 写）：ocrt 流 kernel 写+官方读 / 官方 kernel 写+ocrt 读 | 双向 VERIFIED | — | ✅ VERIFIED |
| M4a | getFunction missing name | 驱动直连=500 | ocrt=500 | ✅ 一致 |
| M4b | launch grid_x=0 | 驱动直连=1 / runtime=1 | ocrt=1 | ✅ 三方一致 |
| M4c | kernelParams+extra 双设 | （文档：INVALID_VALUE） | ocrt=1 | ✅ 文档兑现 |
| M4d | 垃圾镜像 loadData | 驱动直连=200 | ocrt=200 | ✅ 一致 |
| M5 | streamWaitEvent 跨流序（A→+1→ev→wait→B→+2） | 结果对 | 结果对，**跨 API 逐位相等** | ✅ 一致 |
| M6 | event elapsed 量级（4M 元素 launch） | 0.032–0.044 ms | 0.115–0.133 ms（2.6–4.2x，同数量级） | ✅ 量级一致 |
| M7 | 镜像格式：cubin 文件 / cubin 内存 / PTX 文件 | 驱动直连全 0 | ocrt 全 0（PTX 驱动 JIT） | ✅ 一致 |

**selftest**（纯 ocrt，零 cudart）：pre-init 契约（module/launch/wait 全 →3）+
cubin 文件加载 + 双 kernel getFunction + missing→500 + **4 尺寸 launch→stream
sync→D2H 逐位校验** + NULL 流 launch + 内存 cubin + PTX JIT + 垃圾镜像拒绝
(→200) + 4M 元素 event 计时 + **streamWaitEvent 跨流序 VERIFIED**（8192 元素
c==(a+1)+2）+ 边界记录（零维/双设/未record wait→0/NULL event→400）+
unload→reload→relaunch + shutdown→re-init → **SELFTEST PASS (0 failures)**。

**结论**：module/launch 差分 7 组 10+ 轴全部一致（0 mismatch）；跨 API
launch 结果逐位相等。**独立基座 module/launch 路线 WORKS。**

## 4. 开放问题

- **OQ-15（fatbin / 框架 kernel 从哪来）**：PyTorch 等的 kernel 藏在自家
  .so 的 fatbin 注册机制里，经 cudart 的 kernel 注册表 + `cudaLaunchKernel`
  启动，**不走 cuModuleLoad**。若兼容层要拦 `cudaLaunchKernel`，需要理解
  runtime 的 kernel stub 注册（fatbin 段）——这是**兼容层最大的未知数**，
  不在 ocrt 服务层能解决的范围内；④ 单建议先绕开（见附录 A）。
  `cuModuleLoadFatBinary` / `cuLibraryLoadData` 未测。
- **OQ-16（惰性加载）**：`CUDA_MODULE_LOADING` 环境变量控制 eager/lazy
  （公开头 7481 行枚举 + `cuModuleGetLoadingMode`）；lazy 下 kernel 首launch
  才真正加载。对本 spike 无影响（load 即成功），框架行为可能相关——兼容层
  单如需可查。
- **OQ-17（launch 失败码族）**：LAUNCH_OUT_OF_RESOURCES(701) /
  LAUNCH_FAILED(719) / 异步错误（kernel 内非法访问 → 后续调用才报）未实测
  ——需要造越资源/越界输入。错误映射表上线前补齐。
- **OQ-18（use-after-unload）**：UB 契约未测（危险输入不测）；兼容层若要
  提供 cudaFree(0)-like 的宽容语义需另行设计。
- **OQ-3/12（线程模型）依旧开放且更尖锐了**：launch/模块都吃 **current
  context**（per-thread 状态）；多线程框架下兼容层必须先定 per-thread ctx
  方案再暴露这些符号。
- **OQ-9（句柄同一性）未解**：`cudaFunction_t` 与 `CUfunction` 的关系未知；
  但 OQ-15 提示框架侧 kernel 句柄根本不是模块加载来的——兼容层单先查
  stream/event 句柄（OQ-9 原义），kernel 句柄另行。

## 5. 坑（最贵的知识）

1. **nvcc 前端 bug：同一 TU 里写两遍相同的匿名函数指针类型 → 拒绝赋值**，
   报错信息里两个类型**看起来一模一样**（"a value of type
   `int (*)(void*, unsigned, …)` cannot be assigned to an entity of type
   `int (*)(void*, unsigned, …)`"）。最小复现确认；**解法 = typedef**。
   凡在 .cu 里写 dlsym 函数表，一律 typedef。（本单差分探针首build 即栽。）
2. **nvcc 不认 `-Wl,-rpath,…`**：要写 `-Xlinker -rpath -Xlinker <dir>`。
3. **`cuModuleGetFunction` 没有 _v2**（任务书预警「核 _v2」——实核：不存在）；
   本单 6 符号全基础名。**逐个核的纪律第三次立功**：猜测（无论加不加 _v2）
   都不可信，nm + cuda.h 双核是唯一正道。
4. **runtime 与 driver 错误枚举「同值不同名」**：400 =
   `cudaErrorInvalidResourceHandle`（runtime）/ `CUDA_ERROR_INVALID_HANDLE`
   （driver）；500 = `cudaErrorSymbolNotFound` / `CUDA_ERROR_NOT_FOUND`；200 =
   `cudaErrorInvalidKernelImage` / `CUDA_ERROR_INVALID_IMAGE`。且
   `cudaErrorInvalidHandle` 这个名字在 CUDA 13 runtime 枚举中不存在。
   **兼容层映射表按值映射 + 记录名称分歧**（OQ-4 首批实数据）。
5. **从未 record 的 event 上 streamWaitEvent → SUCCESS(0)**，不是错误——
   与 SA-0155「未 record = 没有未完成工作」模型自洽。文档列的是「可能返回
   集」，实测才是行为（沿 SA-0155 坑-6 教训）。
6. **kernel 源必须 `extern "C"`**（或查 mangled 名）：C++ linkage 的
   `__global__` 符号名带参数编码，`cuModuleGetFunction` 按目标文件符号名查，
   平名猜不中。自有 kernel 源统一 extern "C"。
7. **cubin 架构锁定、PTX 可 JIT**：cubin 编译 arch 必须匹配设备（本单从
   `nvidia-smi --query-gpu=compute_cap` 推导，别硬编码 sm_89——换机就炸）；
   PTX 由驱动 JIT 到当前设备（跨架构可移植，首 launch 含 JIT 成本）。
   构建脚本要现场编译镜像，不能把镜像入库当资产。
8. **测试代码里复用的结果变量会咬人**：selftest 某节开头的守卫用了上一节
   遗留的 `r`（恰好是「预期失败」码）→ 静默提前退出。分段测试的守卫只用
   本段刚产生的值。（自己的 bug，记下来防再犯。）

## 6. 来源

| 结论 | 来源 |
|------|------|
| module/launch/waitEvent 签名与语义（镜像形态/参数打包/返回码集） | 公开头 `/usr/local/cuda-13.0/include/cuda.h`：cuModuleLoad 7329、cuModuleLoadData 7365、cuModuleUnload 7476、cuModuleGetFunction 7532、cuLaunchKernel 17537、cuStreamWaitEvent 15268、CUmodule/CUfunction 283–284、CUmoduleLoadingMode 7481 |
| 错误码值（驱动侧） | cuda.h 枚举 2523(1)/2615(200)/2627(201)/2665(209)/2717(218)/2733(221)/2778(301)/2820(500)/2848(701)/2974(719)/2996(800) 行 |
| 错误码值（runtime 侧，名称分歧发现） | 公开头 `driver_types.h` 561/738/759/767 行实核（cudaErrorInvalidKernelImage/InvalidResourceHandle/SymbolNotFound/NotReady）|
| 符号版本化表（§2.4） | `nm -D /usr/lib/wsl/lib/libcuda.so.1` + cuda.h 203/212 行 `__CUDA_API_PTSZ` 别名（2026-12-18 实核） |
| launch 结果平价 / 跨 API buffer / kernel 写互通 | 差分探针 M1/M2/M3 实测（SA-0156，2026-12-18） |
| streamWaitEvent 跨流序 / 边界语义 | selftest [9][10] + 差分 M5 实测 |
| kernel 镜像（cubin/PTX）| 自有源 `src/foundation/tests/kernels/ocrt_ml_kernels.cu` + nvcc 13.0.88（sm_89，arch 由 nvidia-smi 推导） |
| 运行日志与产物 md5 | `docs/reports/2026-12-18-sa-0156-foundation-rt-launch.md` |

> 净室声明：以上全部来自**公开头文件声明与文档注释、公开文档语义、black-box
> 实测、自有 kernel 源**。未反编译、未提取官方二进制、未读官方实现。

---

## 附录 A：可行性判定与第 ④ 单（compat-mem，PyTorch E2E）建议

**判定：module/launch 独立实现 WORKS。**

1. **功能**：cubin/PTX/内存镜像加载 → getFunction → launch 到 ocrt stream →
   event 计时 → D2H 逐位校验全链路 GPU 真跑通（selftest 0 failures，
   4 尺寸 + 4M 元素 + 双镜像格式 + 生命周期循环）；
2. **行为**：与官方双通道（runtime `cudaLaunchKernel` + driver 直连）差分
   **0 mismatch**；跨 API launch 结果**逐位相等**（M1/M5）；错误码形态三方
   一致（M4a/b/d）；
3. **架构**：第三根基石落地——**kernel 执行互通**（M2/M3：官方分配的内存
   上跑 ocrt kernel、ocrt 的内存上跑官方 kernel、kernel 写的完成语义跨 API
   可见）。加上 SA-0154 地址空间、SA-0155 执行/完成，兼容层行为地基全齐；
4. **净室/绿地**：红线双自检过；kernel 镜像 = 自有源 + 公开工具链现场编译；
   ocrt 本体仍零 toolkit 依赖（镜像编译只在测试脚本里）。

**坑全在 §5，全部有解且已解；无未决阻塞项。**

**第 ④ 单（T-foundation-compat-mem）切法建议**：

1. **面**：官方符号名 `cudaMalloc/cudaFree/cudaMemcpy*/cudaMemset/
   cudaMemGetInfo` on ocrt——**不含 launch**（OQ-15/OQ-16：框架 kernel 经
   cudart 注册表启动，`cudaLaunchKernel` 拦截是独立的硬骨头，单独立单）。
   含：自动 init（OQ-2）、0 尺寸特判（D2/OQ-1）、按值错误映射表首版
   （§2.5 首批数据：1/200/400/500/600 名称分歧入表）、sticky last-error
   （OQ-4）。
2. **前置实验**（开工先做，便宜）：OQ-9 句柄同一性（stream/event 一把）+
   OQ-12 线程模型方案定稿（compat 单多线程必踩）。
3. **验收靶**：最小 PyTorch E2E——`LD_PRELOAD`/替换链接下 tensor 分配/
   H2D/D2H/memset 走 ocrt。**PyTorch E2E 还差什么（诚实清单）**：
   ① cudaMalloc 族（本单④范围）；② kernel 启动链（OQ-15，④之后单独攻坚，
   否则 PyTorch 一算就穿）；③ per-thread current context + 多线程（OQ-12）；
   ④ sticky error + 完整错误映射（OQ-4）；⑤ pinned memory（性能与真异步，
   OQ-10）；⑥ cudaLaunchKernel 之下的 device 侧行为已通（M1–M3 证明地基在）。
   → ④ 单验收建议定在「tensor 内存操作 E2E + 一个不经 kernel 的纯内存
   PyTorch 路径」，kernel 计算路径留给第 ⑤ 单（compat-launch 攻坚）。
4. 每单开工先补该族深度探针（AGENTS.md §5 流程）。
