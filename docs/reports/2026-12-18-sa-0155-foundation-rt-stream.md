# SA-0155 交付报告 · T-foundation-rt-stream（独立基座第二单 · streams/events）

> **日期**：2026-12-18 · **分支**：`13_0`（开工 `git branch --show-current` 实证）
> **性质**：spike（验证 + 学习优先，不要求生产质量）
> **判定**：**streams/events 独立实现 WORKS**（详见 `docs/understanding/runtime/streams-events.md` 附录 A）
> **治理**：未 commit/push——工作树文件 + 仓库外日志，待 PM 独立复跑后落盘。

## 一、交付物清单

| 交付物 | 路径 | 说明 |
|--------|------|------|
| 驱动表扩展 | `src/foundation/ocrt/ocrt_driver.h/.c` | +14 符号（stream×4 / event×6 / async 内存×4），dlsym 显式版本化名逐个 nm+cuda.h 双核；新增 CU 码 400/600 |
| ocrt 服务扩展 | `src/foundation/ocrt/ocrt.h/.c` | 自有 API：ocrtStream{Create,Destroy,Synchronize,Query} / ocrtEvent{Create,Destroy,Record,Synchronize,Query,ElapsedTime} / ocrtMemcpyAsync / ocrtMemsetAsync；**纯追加**（SA-0154 内存服务一字未动，回归全绿） |
| GPU 测试（零 cudart） | `src/foundation/tests/ocrt_se_selftest.c` | 流生命周期 + 4 尺寸流序 async 往返 + 流内序验证 + 双流出 + event record/sync/elapsed + 边界记录 + 生命周期 |
| 差分探针（TEST-ONLY 观察器） | `src/foundation/tests/ocrt_se_diff_probe.c` | ⚠ 唯一允许链 cudart 处；6 组 10 轴行为对照官方 |
| 构建脚本（追加） | `src/foundation/tests/build_and_run.sh` | +2 构建目标 + ldd 双自检扩展 + --run 增跑段（原 SA-0154 目标不变） |
| 理解文档 | `docs/understanding/runtime/streams-events.md` | 六段式 + 附录 A 判定与第 ③ 单建议 |
| 本报告 | `docs/reports/2026-12-18-sa-0155-foundation-rt-stream.md` | 含完整可复跑日志 + 产物 md5 |

**未动任何 SA-0154 已落盘逻辑**（ocrt.h/.c、ocrt_driver.h/.c、build_and_run.sh 均为
追加式扩展；旧 selftest/diff_probe 原样重跑全绿）；未进主构建；未碰转发层/
CMakeLists/carriers。

## 二、红线遵守

1. **净室 §2**：签名/枚举/别名全部转录自公开头 `/usr/local/cuda-13.0/include/cuda.h`
   （行号见理解文档 §6）+ `nm -D libcuda.so.1` 符号实核；行为全部 black-box 实测。
   构建零 toolkit 依赖（ocrt 本体签名自含）。
2. **决策 3 绿地**：foundation 代码零 cudart/forward 引用——**双自检过**：
   - 源码级：`gcc -E`（去注释）后 grep → 0 命中（build_and_run.sh 内置，覆盖全部 ocrt/*.c）；
   - 二进制级：`ldd ocrt_selftest` **与** `ocrt_se_selftest` 均无任何 CUDA 库。
   差分探针链 cudart = 差分方法论本身（TEST-ONLY，文件头大字标注）。
3. **dlsym 版本化纪律**（坑⑥）：14 个新符号逐个核过 cuda.h 别名表 + nm 导出表
   （理解文档 §2.4 表）。本单实证两例：`cuEventElapsedTime` 基础名符号是**废弃的
   旧指针签名**（必须绑 `_v2`）；`cuMemsetD8Async` **没有** `_v2`（别想当然加）。
4. **不改现有核心**：全部追加；旧目标回归全绿（本日志含 SA-0154 全套重跑）。

## 三、环境与复跑方法

```
WSL2 Ubuntu-24.04（kernel 6.18.58.1）· RTX 4070 Laptop GPU · 驱动 615.78.02（UMD 13040）
cudart 13.0.96（13000）· gcc 13.3.0 · 跑测前 nvidia-smi 确认空闲（2031 MiB / 2%，桌面进程）
```

```bash
# WSL 内，仓库根：
bash src/foundation/tests/build_and_run.sh --run
# 产物/日志：$HOME/ocrt-spike-build/（ocrt_se_selftest, ocrt_se_diff_probe, run 日志）
```

产物 md5（本次运行）：
```
fbb2c996f5df288a5a9ba51431250534  ocrt_selftest
cfbdbb0b9ff35c089f22ef7bc54c7588  ocrt_diff_probe
bfdeb6772a3773e7fada65123e8aeb1a  ocrt_se_selftest
61ace7088068a173e5fae520202fcdc9  ocrt_se_diff_probe
```
原始日志：`/home/lucy/ocrt-spike-build/sa0155-run-20261218-115555.log`（仓库外）。

## 四、结果摘要

- **SA-0154 回归**：SELFTEST PASS (0 failures) + DIFFPROBE mismatch=1（与原基线一致，
  即已知的 D2 零尺寸差异轴）。
- **SA-0155 selftest：SELFTEST PASS (0 failures)**——流生命周期、4 尺寸流序 async
  往返、**流内序 VERIFIED**（memset→async copy→部分 memset 终态正确 = 顺序执行）、
  双流出、event record/sync/elapsed（0.505 ms）、DISABLE_TIMING elapsed 拒绝（→400）、
  shutdown→re-init 生命周期。
- **SA-0155 差分探针：6 组 10 轴，mismatch=0**：
  - S1 流序 async 往返 4 尺寸双侧 OK；S2b 同步后 query 双侧 0；
  - S3 elapsed 量级一致（3.0x，同数量级）；S4a 坏 flags 双侧 1；S4b 未 record
    event query 双侧 0；S4c DISABLE_TIMING elapsed 双侧 400；S4d 错误码数值域
    重合（0/1/400/600）；S5 跨 API 流完成可见性双向 VERIFIED；S6 NULL legacy
    stream 双侧 OK。
  - ⚠ S2（唯一记录轴）：入队 64MiB pageable async H2D 后立刻 query——两侧时序
    相关（本次 ocrt=0/cuda=600；selftest 内 32MiB 观察到 ocrt=600；另一方向也
    出现过）。pageable staging 的物理竞态，非实现分歧；断言只钉「sync 后双侧 0」。
- **关键观察**（沉淀进理解文档）：`cuEventElapsedTime` 基础名符号 = 废弃旧签名；
  `cuMemsetD8Async` 无 _v2；elapsed 是 GPU 侧时间戳差（可 > host wall）；未 record
  event 上 query 返回 0（文档允许集 ≠ 实测行为）。

## 五、完整运行日志（sa0155-run-20261218-115555；逐字）

```text
== build (out-of-tree → /home/lucy/ocrt-spike-build) ==
built OK: /home/lucy/ocrt-spike-build/ocrt_selftest  /home/lucy/ocrt-spike-build/ocrt_diff_probe
built OK: /home/lucy/ocrt-spike-build/ocrt_se_selftest  /home/lucy/ocrt-spike-build/ocrt_se_diff_probe
red-line checks: PASS (no cudart/forward refs in foundation code; selftest binaries link no CUDA lib)
== nvidia-smi (confirm GPU idle before running) ==
name, memory.used [MiB], utilization.gpu [%]
NVIDIA GeForce RTX 4070 Laptop GPU, 2031 MiB, 2 %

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
  event elapsed = 0.505 ms (wall around sync = 0.127 ms)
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
    → ocrt ready / cuda NOT_READY: recorded (pageable staging race, not necessarily a semantic difference)
  after sync: ocrt=0 cuda=0
[3] event elapsed time (same work sandwiched)
  ocrt elapsed = 1.451 ms (wall 1.482) | cuda elapsed = 0.490 ms (wall 1.041)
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
```

（首轮构建曾因测试代码踩坑失败两次：`-std=c11` 下 clock_gettime 需
`_POSIX_C_SOURCE`、C 注释里 `cudaStream*/` 提前终止块注释、runtime
cudaStreamCreate 不收 flags——均为测试代码问题，修正后全绿；已记入理解文档 §5。）

## 六、坑（全文见理解文档 §5）

1. `cuEventElapsedTime` 基础名符号 = 废弃旧指针签名，必须绑 `_v2`；
   `cuMemsetD8Async` 无 `_v2`——版本化逐个核，别套规律。
2. pageable async 入队后立刻 query 是竞态轴（两个方向都实测到），断言只钉
   「sync 后双侧 0」。
3. `-std=c11` 需 `_POSIX_C_SOURCE 200809L` 才有 clock_gettime/CLOCK_MONOTONIC。
4. C 注释里写 `cudaStream*/cudaEvent*` 会终止块注释（`*/` 闭合）。
5. runtime `cudaStreamCreate` 不收 flags（收 flags 的是 `...WithFlags`）。
6. DISABLE_TIMING event 上 elapsed → 400 INVALID_HANDLE（非 1）；未 record event
   上 query 两侧都 0（文档「可能返回集」≠ 实测行为）。

## 七、请求 PM 验证/裁决的点

1. **复跑**：按 §三命令独立复跑（期望：SA-0154 回归全绿 + se_selftest PASS +
   se_diff_probe mismatch=0；elapsed 数值/指针地址因运行而异属正常；S2 竞态轴
   方向可能不同——已归因，不算分歧）。
2. **接口命名/形态**：ocrt 句柄采用「一字包装结构体」（ocrt.h 零驱动类型）——
   是否符合 PM 对基座分层的策展意向，请裁决。
3. **OQ-9（句柄同一性）与 OQ-12（线程模型）**：建议列入第 ③ 单前置实验或
   compat 单首项（理解文档附录 A）。
4. **切单顺序确认**：附录 A 建议 ③ modlaunch（含 cuStreamWaitEvent 接线）→
   ④ compat-mem；pinned memory（OQ-7/OQ-10）与 ③ 并行的取舍请 PM 定夺。
5. **台账回填素材**：files/symbols/pitfalls 见本报告 §一/§六 + 理解文档 §5。
