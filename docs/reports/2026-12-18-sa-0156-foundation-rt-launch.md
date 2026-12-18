# SA-0156 交付报告 · T-foundation-rt-launch（独立基座第三单 · module/launch）

> **日期**：2026-12-18 · **分支**：`13_0`（开工 `git branch --show-current` 实证）
> **性质**：spike（验证 + 学习优先，不要求生产质量）
> **判定**：**module/launch 独立实现 WORKS**（详见 `docs/understanding/runtime/module-launch.md` 附录 A）
> **治理**：未 commit/push——工作树文件 + 仓库外日志，待 PM 独立复跑后落盘。

## 一、交付物清单

| 交付物 | 路径 | 说明 |
|--------|------|------|
| 驱动表扩展 | `src/foundation/ocrt/ocrt_driver.h/.c` | +6 符号（cuModuleLoad/LoadData/Unload/GetFunction、cuLaunchKernel、cuStreamWaitEvent），全部基础名——nm + cuda.h 双核（`cuModuleGetFunction` 无 _v2，猜测被实核否决）；新增 CU 码 200/201/209/301/500 |
| ocrt 服务扩展 | `src/foundation/ocrt/ocrt.h/.c` | 自有 API：ocrtModule{Load,LoadData,Unload} / ocrtGetFunction / ocrtLaunchKernel / ocrtStreamWaitEvent（streams-events OQ-11 闭环）；**纯追加**（SA-0154/0155 逻辑一字未动，回归全绿） |
| 最小 kernel 源（净室：自有） | `src/foundation/tests/kernels/ocrt_ml_kernels.cu` | add1/dup 两个 `extern "C" __global__`；nvcc 13.0.88 现场编译 sm_89 CUBIN + PTX（arch 从 nvidia-smi compute_cap 推导；镜像出仓库） |
| GPU 测试（零 cudart） | `src/foundation/tests/ocrt_ml_selftest.c` | 13 节：pre-init 契约 + cubin 文件/内存/PTX JIT 三形态加载 + 双 kernel getFunction + 4 尺寸 launch→sync→D2H 逐位校验 + NULL 流 + 4M 元素 event 计时 + **streamWaitEvent 跨流序 VERIFIED** + 边界记录 + unload/reload + shutdown/re-init |
| 差分探针（TEST-ONLY 观察器） | `src/foundation/tests/ocrt_ml_diff_probe.cu` | ⚠ 唯一允许链 cudart 处；nvcc 编译（自带参考 `__global__` kernel 对照官方 `cudaLaunchKernel`）+ 探针内 dlopen libcuda 观察官方 driver 直连；7 组轴 |
| 构建脚本（追加） | `src/foundation/tests/build_and_run.sh` | +nvcc 镜像编译 + 2 构建目标 + ldd 自检扩展 + --run 增跑段（原 SA-0154/0155 目标不变） |
| 理解文档 | `docs/understanding/runtime/module-launch.md` | 六段式 + 附录 A 判定与第 ④ 单建议 |
| 本报告 | `docs/reports/2026-12-18-sa-0156-foundation-rt-launch.md` | 含完整可复跑日志 + 产物 md5 |

**未动任何 SA-0154/0155 已落盘逻辑**（ocrt.h/.c、ocrt_driver.h/.c、
build_and_run.sh 均为追加式扩展；旧 selftest/diff_probe 原样重跑全绿）；
未进主构建；未碰转发层/CMakeLists/carriers。

## 二、红线遵守

1. **净室 §2**：签名/枚举/别名全部转录自公开头 `/usr/local/cuda-13.0/include/cuda.h`
   （行号见理解文档 §6）+ `nm -D libcuda.so.1` 符号实核；kernel = **自有源**
   （tests/kernels/ocrt_ml_kernels.cu）+ 公开 nvcc 工具链；行为全部
   black-box 实测。ocrt 本体构建零 toolkit 依赖（镜像编译只在测试脚本里）。
2. **决策 3 绿地**：foundation 代码零 cudart/forward 引用——**双自检过**：
   - 源码级：`gcc -E`（去注释）后 grep → 0 命中（build_and_run.sh 内置，覆盖全部 ocrt/*.c）；
   - 二进制级：`ldd` 三个 selftest（含新 ocrt_ml_selftest）均无任何 CUDA 库。
   差分探针链 cudart + dlopen libcuda = 差分方法论本身（TEST-ONLY，文件头
   大字标注；官方 driver 直连仅用于**观察行为**，不进 foundation）。
3. **dlsym 版本化纪律**（坑⑥）：6 个新符号逐个核过 cuda.h 别名表 + nm 导出表
   （理解文档 §2.4 表）；本单实证：`cuModuleGetFunction` **没有** _v2（任务书
   预警的猜测被实核否决）；`cuLaunchKernel`/`cuStreamWaitEvent` 的 `_ptsz`
   变体存在但**故意不绑**（PTDS 超纲）。
4. **不改现有核心**：全部追加；旧目标回归全绿（本日志含 SA-0154/0155 全套重跑）。

## 三、环境与复跑方法

```
WSL2 Ubuntu-24.04（kernel 6.18.58.1）· RTX 4070 Laptop GPU（sm_89）·
驱动 615.78.02（UMD 13040）· cudart 13.0.96（13000）· nvcc 13.0.88 ·
gcc 13.3.0 · 跑测前 nvidia-smi 确认空闲（2049 MiB / 2%，桌面进程基线）
```

```bash
# WSL 内，仓库根：
bash src/foundation/tests/build_and_run.sh --run
# 产物/日志：$HOME/ocrt-spike-build/（ocrt_ml_selftest, ocrt_ml_diff_probe,
# ocrt_ml_kernels.cubin/.ptx 现场编译, run 日志）
```

产物 md5（本次运行）：
```
b8f973ed6cf88a8e1ada98a28b1e1fa2  ocrt_ml_selftest
96edea6e894d733c2e7145f7f5692595  ocrt_ml_diff_probe
393e8e8d49684fd231a7efb9b6646ef7  ocrt_ml_kernels.cubin
5ea95786644f4449e175fdcee1150a47  ocrt_ml_kernels.ptx
```
原始日志：`/home/lucy/ocrt-spike-build/run-sa0156-20261218-121714.log`（仓库外，
EXIT=0，全文嵌于本文件 §五）。

## 四、结果摘要

- **SA-0154/0155 回归**：双双全绿（mem selftest 0 failures / diff mismatch=1 =
  已知 D2 零尺寸轴；se selftest 0 failures / diff mismatch=0）。
- **SA-0156 selftest：SELFTEST PASS (0 failures)**——cubin 文件/内存镜像/
  PTX JIT 三形态加载、双 kernel getFunction、missing name→500、4 尺寸
  launch→D2H 逐位校验、NULL 流 launch、4M 元素 event 计时（0.187 ms）、
  **streamWaitEvent 跨流序 VERIFIED**（c==(a+1)+2 全 8192）、垃圾镜像拒绝
  （→200）、unload→reload→relaunch、shutdown→re-init。
- **SA-0156 差分探针：7 组轴，mismatch=0**：
  - M1 launch 结果平价：官方 `cudaLaunchKernel` vs ocrt，1Mi float **跨 API
    逐位相等**；
  - M2 跨 API buffer（PyTorch 场景）：cudaMalloc+ocrt launch / ocrtMalloc+
    官方 launch 双向正确 **VERIFIED**；
  - M3 kernel 写完成语义互通：双向 **VERIFIED**（第三根基石）；
  - M4 错误形态：missing name 500/500、零维 grid 1/1/1（runtime 同拒）、
    params+extra 双设 1、垃圾镜像 200/200；
  - M5 waitEvent 跨流序：双侧结果对且**逐位相等**；
  - M6 elapsed 量级一致（2.6–4.2x，同数量级）；
  - M7 镜像格式：cubin 文件/内存/PTX 全 0（双侧）。
- **新发现（入理解文档）**：runtime/driver 错误枚举**同值不同名**
  （400/500/200 三档；`cudaErrorInvalidHandle` 在 CUDA 13 runtime 枚举中
  不存在）→ 兼容层映射表按值映射 + 记录名称分歧；nvcc 前端「重复匿名函数
  指针类型拒绝赋值」bug（typedef 解）；nvcc 不认 `-Wl,-rpath`（-Xlinker）。

## 五、完整可复跑日志（run-sa0156-20261218-121714.log，EXIT=0）

```text
== build (out-of-tree → /home/lucy/ocrt-spike-build) ==
   kernel images: -arch=sm_89 (from nvidia-smi compute_cap)
built OK: /home/lucy/ocrt-spike-build/ocrt_selftest  /home/lucy/ocrt-spike-build/ocrt_diff_probe
built OK: /home/lucy/ocrt-spike-build/ocrt_se_selftest  /home/lucy/ocrt-spike-build/ocrt_se_diff_probe
built OK: /home/lucy/ocrt-spike-build/ocrt_ml_selftest  /home/lucy/ocrt-spike-build/ocrt_ml_diff_probe
built OK: /home/lucy/ocrt-spike-build/ocrt_ml_kernels.cubin  /home/lucy/ocrt-spike-build/ocrt_ml_kernels.ptx
red-line checks: PASS (no cudart/forward refs in foundation code; selftest binaries link no CUDA lib)
== nvidia-smi (confirm GPU idle before running) ==
name, memory.used [MiB], utilization.gpu [%]
NVIDIA GeForce RTX 4070 Laptop GPU, 2049 MiB, 2 %

== ocrt_selftest ==
== ocrt selftest (SA-0154 spike) ==
[0] pre-init contract
[1] init + device info
  driver version : 13040
  device 0       : NVIDIA GeForce RTX 4070 Laptop GPU
  memory         : free=7054 MiB / total=8187 MiB
[2] alloc → H2D pattern → D2H → verify → free
  size 1         ok
  size 17        ok
  size 256       ok
  size 4096      ok
  size 1048576   ok
  size 16777216  ok
[3] memset (byte semantics)
  memset full + partial overwrite ok
[4] DtoD copy
  DtoD 64KiB ok
[5] edge cases (recorded, driver semantics)
  ocrtMalloc(0 bytes)      → 1 (invalid argument)
  ocrtMalloc(total+1GiB)   → 0 (no error)
  WARN: oversized alloc SUCCEEDED (driver overcommit?) — freeing, recording as data
  ocrtFree(0x10)           → 1 (invalid argument)
  ocrtFree(NULL)           → 0 (no error)
[6] lifecycle cycle
  post-reinit round trip 4096 ok
== SELFTEST PASS (0 failures) ==

== ocrt_diff_probe ==
== ocrt vs official runtime — differential probe (SA-0154) ==
   (observer tool: links cudart ONLY to observe official behavior)
[0] environment
  cudart version=13000  driver(ocrt) version=13040  device=NVIDIA GeForce RTX 4070 Laptop GPU
[1] round-trip parity (alloc→H2D→D2H→verify→free)
  size 1        ocrt=OK cuda=OK
  size 17       ocrt=OK cuda=OK
  size 4096     ocrt=OK cuda=OK
  size 1048576  ocrt=OK cuda=OK
[2] zero-size alloc behavior
  cudaMalloc(0) → 0 (no error) ptr=(nil) | ocrtMalloc(0) → 1 ptr=(nil)
    (public cudaMalloc docs are silent on size 0; cuMemAlloc docs say INVALID_VALUE — observe, don't guess)
    cleanup: cudaFree(ptr returned by cudaMalloc(0)) → 0
    → codes DIFFER (record for compat-layer error mapping)
[3] oversized alloc (free+1GiB) behavior
  cudaMalloc → 0 (no error) SUCCEEDED | ocrtMalloc → 0 (no error) SUCCEEDED  [requested 8078 MiB, free was 7054 MiB]
    → both overcommit-succeed (WDDM sysmem fallback on WSL) — consistent
[4] returned pointer alignment (observation)
  ocrt ptr=0x707a00000  %256=0 %512=0
  cuda ptr=0x707a01000  %256=0 %512=0
[5] memset semantics
  cudaMemset(p,0x1A5,256): byte0=A5 byte255=A5 (truncation to low byte?)
  ocrtMemset(0xA5) content == cudaMemset(0x1A5) content : YES
[6] cross-API compatibility (same primary context)
  ocrt H2D(a) + ocrt D2D(a→b) + cuda D2H(b): VERIFIED
  cudaMemset(a,0x3C) + ocrt D2H(a): VERIFIED
[7] error-code shape (observed values)
  success:            cuda=0  ocrt=0
  zero-size alloc:    cuda=0  ocrt=1
  free(bogus 0x10):   cuda=1  ocrt=1
  free(NULL):         cuda=0  ocrt=0   (cudaFree(NULL) is documented no-op)
[8] EXPERIMENTAL: cross-API free
  cudaFree(ocrt ptr 0x707a00000) ... → 0 (no error)
  ocrtFree(cuda ptr 0x707a01000) ... → 0 (no error)
== DIFFPROBE DONE (mismatch axes recorded: 1) ==

== ocrt_se_selftest (SA-0155 streams/events) ==
== ocrt streams/events selftest (SA-0155 spike) ==
[0] pre-init contract
[1] init
[2] stream lifecycle (default + non-blocking + destroy)
  query(NULL legacy stream) → 0 (no error)
  sync(NULL legacy stream)  → 0 (no error)
[3] stream-ordered async H2D/D2H round trips
  size 1        async round trip ok
  size 17       async round trip ok
  size 4096     async round trip ok
  size 65536    async round trip ok
  query right after queuing 32MiB async H2D → 600 (device not ready)
[4] intra-stream ordering (memset → async copy → partial memset)
  sequential stream ordering VERIFIED over 65536 bytes
[5] two streams in parallel + event record
  parallel streams independent, data verified
[6] events (record/query/sync/elapsed)
  query on freshly created (never recorded) event → 0 (no error)
  event elapsed = 0.495 ms (wall around sync = 0.111 ms)
  elapsed on DISABLE_TIMING event → 400 (invalid resource handle)
[7] edge cases (recorded)
  ocrtMemcpyAsync(bad kind)      → 1 (invalid argument)
  ocrtStreamDestroy(NULL)        → 1 (invalid argument)
[8] cleanup + lifecycle
  post-reinit async round trip on NULL legacy stream ok
== SELFTEST PASS (0 failures) ==

== ocrt_se_diff_probe (SA-0155 streams/events) ==
== ocrt streams/events vs official runtime — differential probe (SA-0155) ==
   (observer tool: links cudart ONLY to observe official behavior)
[0] environment
  cudart version=13000  driver(ocrt) version=13040  device=NVIDIA GeForce RTX 4070 Laptop GPU
[1] streamed async round-trip parity
  size 1        ocrt=OK cuda=OK
  size 17       ocrt=OK cuda=OK
  size 4096     ocrt=OK cuda=OK
  size 1048576  ocrt=OK cuda=OK
[2] stream query right after queuing (large pageable async H2D)
  queue: ocrt=0 cuda=0 | query: ocrt=0 (no error) cuda=600 (device not ready)
    → ocrt ready / cuda NOT_READY: recorded (race the other way)
  after sync: ocrt=0 cuda=0
[3] event elapsed time (same work sandwiched)
  ocrt elapsed = 1.361 ms (wall 1.395) | cuda elapsed = 0.454 ms (wall 0.874)
    → magnitude ratio (bigger/smaller) = 3.0x — same order? yes
[4] error-code shape (observed)
  stream create bad flags:  ocrt=1 (invalid argument) cuda=1 (invalid argument)
  event query never-recorded: ocrt=0 (no error) cuda=0 (no error)
    (driver docs allow NOT_READY/INVALID_HANDLE; runtime docs say NOT_READY — observe, don't guess)
  elapsed on non-timing pair: ocrt=400 (invalid resource handle) cuda=400 (invalid resource handle)
  numeric: cudaSuccess=0 ocrt SUCCESS=0 | notReady=600 NOT_READY=600 | invalidValue=1 INVALID_VALUE=1
[5] cross-API stream completion visibility
  ocrt streamed H2D + cuda D2H read: VERIFIED
  cuda streamed H2D + ocrt D2H read: VERIFIED
[6] legacy NULL stream (recorded)
  NULL-stream async round trip: ocrt=OK cuda=OK
== DIFFPROBE DONE (mismatch axes recorded: 0) ==

== ocrt_ml_selftest (SA-0156 module/launch) ==
== ocrt module/launch selftest (SA-0156 spike) ==
[0] pre-init contract
[1] init + ocrtModuleLoad(cubin)
  device=NVIDIA GeForce RTX 4070 Laptop GPU driver=13040
  module loaded: /home/lucy/ocrt-spike-build/ocrt_ml_kernels.cubin
[2] ocrtGetFunction
  getFunction(missing name) → 500 (named symbol not found) [driver doc: NOT_FOUND=500]
[3] launch on stream + D2H verify (in→kernel→out)
  n=1      add1 on stream: OK
  n=17     add1 on stream: OK
  n=4096   add1 on stream: OK
  n=65536  add1 on stream: OK
[4] launch on legacy NULL stream
  NULL-stream launch add1(-3.5): OK
[5] ocrtModuleLoadData(cubin bytes)
  in-memory cubin module: OK
[6] PTX module load (driver JIT)
  PTX JIT module (first launch includes JIT): OK
[7] garbage image (recorded)
  loadData(garbage) → 200 (device kernel image is invalid) [driver rejection, recorded]
[8] event timing around launch
  4M-element launch: elapsed=0.187 ms (wall 0.298) verify=OK
[9] ocrtStreamWaitEvent cross-stream ordering
  A(→+1)→ev→wait→B(→+2): c==(a+1)+2 for all 8192: VERIFIED
[10] recorded edges
  launch grid_x=0 → 1 (invalid argument) [recorded]
  launch kernelParams AND extra both set → 1 (invalid argument) [recorded; public doc: INVALID_VALUE]
  waitEvent on never-recorded event → 0 (no error) [recorded]
  waitEvent with NULL event → 400 (invalid resource handle) [recorded; doc: may not be NULL]
[11] module unload → reload → relaunch
  unload→reload→relaunch: OK
[12] shutdown → re-init lifecycle
  shutdown→re-init→launch: OK
SELFTEST PASS (0 failures)

== ocrt_ml_diff_probe (SA-0156 module/launch) ==
== ocrt module/launch vs official — differential probe (SA-0156) ==
   (observer tool: links cudart + dlopens libcuda ONLY to observe
    official behavior; the foundation itself does neither)
[0] environment
  cudart version=13000  driver(ocrt) version=13040  device=NVIDIA GeForce RTX 4070 Laptop GPU
[1] launch result parity (cudaLaunchKernel vs ocrtLaunchKernel)
  cuda launch=0 verify=OK | ocrt launch=0 verify=OK
  bitwise equal across APIs: YES
[2] cross-API buffers (cudaMalloc + ocrt launch / reverse)
  cudaMalloc buffer + ocrt launch → 0
  ocrtMalloc buffer + cuda launch → 0
  a) cudaMalloc+ocrt kernel: OK | b) ocrtMalloc+cuda kernel: OK
[3] cross-API completion visibility (kernel writes)
  ocrt-stream kernel write + cuda D2H read: VERIFIED
  cuda kernel write + ocrt D2H read: VERIFIED
[4] error-code shape (observed)
  getFunction missing name: driver-direct=500 ocrt=500 (public doc: NOT_FOUND=500)
  launch grid_x=0: driver-direct=1 ocrt=1 runtime=1 (recorded; expect nonzero rejection on all sides)
  launch params+extra both set: ocrt=1 (invalid argument) [public doc: INVALID_VALUE=1]
  loadData(garbage): driver-direct=200 ocrt=200 [recorded]
  numeric: cudaSuccess=0 OCRT_SUCCESS=0 | invalidValue=1/1 | notReady=600/600 | invalidResourceHandle=400 INVALID_HANDLE=400
[5] cudaStreamWaitEvent vs ocrtStreamWaitEvent ordering
  official ordering verify: OK | ocrt ordering verify: OK | cross-bitwise equal: YES
[6] event elapsed magnitude around a large launch
  cuda elapsed=0.044 ms (wall 0.093) | ocrt elapsed=0.115 ms (wall 0.157)
    → magnitude ratio = 2.6x — same order? yes
[7] module image formats (recorded)
  cubin file: ocrtModuleLoad=0 driver-direct cuModuleLoad=0
  cubin in memory: ocrtModuleLoadData=0
  ptx file: ocrtModuleLoad=0 driver-direct=0 (driver JIT-compiles PTX for the current device)
== DIFFPROBE DONE (mismatch axes recorded: 0) ==
```

## 六、坑（交付说明，全文见理解文档 §5）

1. **nvcc 前端 bug**：同一 TU 写两遍相同匿名函数指针类型 → 拒绝赋值且报错
   两类型看起来一样；typedef 解（最小复现已确认）。
2. **nvcc 不认 `-Wl,-rpath`** → `-Xlinker -rpath -Xlinker <dir>`。
3. **`cuModuleGetFunction` 无 _v2**（任务书预警的猜测被实核否决）；6 符号
   全基础名，但纪律不变：逐个核，不套规律。
4. **runtime/driver 错误枚举同值不同名**（400/500/200；`cudaErrorInvalidHandle`
   在 CUDA 13 runtime 枚举中不存在）→ 兼容层按值映射 + 名称分歧入表。
5. **未 record 的 event 上 waitEvent → 0**（不是错误；文档「可能返回集」
   ≠ 行为）。
6. **kernel 源必须 extern "C"**（C++ mangle 名不可猜）。
7. **cubin 架构锁定 / PTX 可 JIT**：构建脚本从 nvidia-smi 推导 arch，镜像
   不入库。
8. **测试代码复用结果变量咬人**：跨节遗留 `r` 导致静默提前退出（已修，记录防再犯）。

## 七、判定与后续（详见理解文档附录 A）

**module/launch WORKS**：GPU 全链真跑通 + 官方双通道差分 0 mismatch +
跨 API launch 逐位相等 + **第三根基石（kernel 执行互通）落地**。

**第 ④ 单（compat-mem）建议**：官方符号名 cudaMalloc 族 on ocrt（含自动
init、0 尺寸特判、按值错误映射首版、sticky error）；**不含 launch**（框架
kernel 经 cudart 注册表启动，`cudaLaunchKernel` 拦截是独立硬骨头——OQ-15）；
验收靶 = tensor 内存操作的最小 PyTorch E2E（纯内存路径），kernel 计算路径
留给第 ⑤ 单攻坚。开工前置实验：OQ-9 句柄同一性 + OQ-12 线程模型定稿。
