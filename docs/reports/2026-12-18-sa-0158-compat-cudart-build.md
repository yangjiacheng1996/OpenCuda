# SA-0158 报告 · T-foundation-compat-cudart-build（独立基座第五单 · compat libcudart 构建落地）

> **日期**：2026-12-18 · **SA**：SA-0158 · **分支**：13_0 · **状态**：待 PM 核验
> （未 commit/push——治理政策沿 SA-0155/0156/0157）。
> 理解文档：`docs/understanding/compat/cudart-build.md`（六段式 + 附录 A = SA-0159 建议）。
> 返工记录：首交 ext 探针 215/3 FAIL（E-E3 elapsed 段）——PM 复跑发现，根因 =
> 测试不对称（ce4 未 record）+ 官方 elapsed 立即态 flaky；本稿已修（§五.1）。

## 一、交付物清单（工作树，未提交）

| 文件 | 性质 |
|------|------|
| `src/foundation/compat/ocrt_compat.h` | **扩展**：SA-0158 新族转录（cudaDeviceProp 96 字段/cudaDeviceAttr 141 枚举/flags/新错误码/33 新函数声明；线程模型注释更新） |
| `src/foundation/compat/compat_internal.h` | 新增：共享核心内部头（映射表/ensure/record/错误串） |
| `src/foundation/compat/compat_core.c` | 新增：sticky TLS + 错误映射表（SA-0157 表**原样迁入**+712/713/100/101/801 增补）+ mutex/atomic 懒 init + per-thread ctx 绑定 + 错误名表 134 条 + 错误描述串表 134 条（黑盒转录） |
| `src/foundation/compat/compat_mem.c` | **手术式修改**（OQ-20 授权）：私有映射/sticky/init 三块删除 → 调共享核心；`compat_ensure_init()` → `compat_ensure()`（6 处）；其余逻辑零改动 |
| `src/foundation/compat/compat_stream.c` | 新增：流族 9 + 事件族 8 符号（OQ-9 裸句柄模型 + borrow 桥） |
| `src/foundation/compat/compat_dev.c` | 新增：设备族 8 + 错误串 2 + 版本 2 符号（props 驱动查询填充 + luid/reserved 观测对齐） |
| `src/foundation/compat/compat_pinned.c` | 新增：pinned 族 4 符号（flags 数值恒等透传） |
| `src/foundation/compat/libcudart.map` | 新增：ELF 版本脚本（libcudart.so.13 节点 + 42 符号导出面） |
| `src/foundation/compat/build_compat158.sh` | 新增：独立构建（soname+版本节点）+ 红线六重自检 + `--run`（回归/ext/mt/OQ-19 矩阵） |
| `src/foundation/ocrt/ocrt.h` / `ocrt.c` | **纯追加**：ocrtThreadEnsureCtx + 设备/优先级/pinned/raw 句柄/EventBorrow 等 21 个新服务（零现有函数改动） |
| `src/foundation/ocrt/ocrt_driver.h` / `ocrt_driver.c` | **纯追加**：驱动表 +16 符号（nm + cuda.h 双核；cuMemHostRegister_v2/cuDeviceGetUuid_v2 显式 _v2） |
| `src/foundation/tests/ocrt_compat_ext_probe.c` | TEST-ONLY：新族对照探针（E-S/E-E/E-D/E-X/E-P/E-V/E-T 轴） |
| `src/foundation/tests/ocrt_compat_mt_probe.c` | TEST-ONLY：多线程对照探针（M1-M4） |
| `src/foundation/tests/oq19_mini.c` | TEST-ONLY：OQ-19 版本节点载体（链官方 cudart 的最小二进制） |
| `src/foundation/tests/oq_elapsed_states.c` | TEST-ONLY：elapsed 三态根因探针（返工新增） |
| `docs/understanding/compat/cudart-build.md` | 理解文档（六段式 + 附录 A SA-0159 建议 + 符号盘点持久化） |

`build_compat.sh`（SA-0157）与 `ocrt_compat_mem_probe.c` **未动**（回归基准：
探针二进制 md5 与 SA-0157 相同 `cc0bcbcf...`）。

**产物**（仓库外 `$HOME/ocrt-compat-build/`，WSL ext4）：
`libocrt_compat.so`（md5 `8689c14b44dcc9040d90c6d3567f018f`）·
`ocrt_compat_mem_probe`（`cc0bcbcf25721084977e2f75ae2a2f5e`，与 SA-0157 同）·
`ocrt_compat_ext_probe`（`38a9cf4fa0d24ad022663bc6a862e78e`）·
`ocrt_compat_mt_probe`（`a078ed5b44e8b036486ab4e9d8bb7f8a`）·
`oq19_mini`（`5241fbdd30facaab22f059604e37e0e0`）·
`oq_elapsed_states`（`b03bd7f01dd704e31e9b5f335f693c82`，返工新增）。

## 二、复跑方法（PM 核验）

```bash
# WSL Ubuntu-24.04（本机 wsl 默认发行版是 26.04，必须显式 -d）
wsl.exe -d Ubuntu-24.04 -- bash -c 'cd /mnt/d/workspace/github/OpenCuda && nvidia-smi && bash src/foundation/compat/build_compat158.sh --run'

# 回归（SA-0154/0155/0156 既有套件 + SA-0157 compat 构建，脚本未动）
wsl.exe -d Ubuntu-24.04 -- bash -c 'cd /mnt/d/workspace/github/OpenCuda && bash src/foundation/tests/build_and_run.sh --run && bash src/foundation/compat/build_compat.sh'
```

跑前 `nvidia-smi` 确认空闲；日志落 `$HOME/ocrt-compat-build/logs/<ts>/`（仓库外）。
盘点/根因实验脚本在 `$HOME/sa0158-work/`（inventory/oq19/errdump/elapsed 状态）。

## 三、环境（2026-12-18）

```
Linux 6.18.58.1-microsoft-standard-WSL2 · Ubuntu 24.04.5 LTS
gcc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0
NVIDIA GeForce RTX 4070 Laptop GPU · 驱动 617.14（KMD）/ UMD 13040 · 8188 MiB
cudart 13.0.96（cudaRuntimeGetVersion=13000）· /usr/lib/wsl/lib/libcuda.so.1
PyTorch 2.14.1+cu130（~/opencuda-venv，仅 nm/readelf 只读盘点，零修改）
```

## 四、结果摘要

1. **符号盘点**：PyTorch 2.14.1+cu130 引用 `cuda*` 运行时符号并集 **96 个**
   （全部 GLOBAL 强引用、0 weak、全部 JUMP_SLOT 惰性 + `@libcudart.so.13`
   版本化引用；7 个 torch .so NEEDED libcudart）。分批计划：本单覆盖 42
   （批 0 内存 9 + 批 1 新 33），余 54 分四批留后续单（清单见理解文档 §2.1）。
2. **OQ-19 已解**：V1（soname + 版本节点）drop-in/preload 均干净；无版本
   节点 = 软错警告可继续。**SA-0159 路线修正**：torch 用老式 DT_RPATH →
   **LD_LIBRARY_PATH 前置对 torch 无效**（实测 RPATH 优先），正确通道 =
   **LD_PRELOAD（soname 去重）** 或 venv 文件级替换 `nvidia/cu13/lib/
   libcudart.so.13`。
3. **线程模型落地**（OQ-20）：mutex+atomic init + per-thread ctx 懒绑定 +
   sticky TLS；mt 探针 4/0（init 竞争 3 轮 × 8 线程 0 违规、per-thread 负载
   数据全对、sticky 隔离、官方对照一致）。
4. **新族全对齐**：ext 探针 **224 PASS / 0 FAIL**——含 props 91 字段严格 +
   luid/reserved 观测对齐、错误名/串 134+21 码全对、elapsed 三态矩阵、
   pinned 4 flags 数据路径、712/713 码 parity。
5. **回归**：SA-0157 内存探针原样复跑 **86 PASS / 0 FAIL**（compat_core 迁移
   无行为变化）；SA-0154/0155/0156 既有套件
   （`tests/build_and_run.sh --run`，脚本未动）：三套 selftest **PASS
   (0 failures)** + 三套差分探针 mismatch = **1/0/0**（1 = SA-0154 已知
   0 尺寸记录轴，与 SA-0157 基线一致）——ocrt 纯追加零破坏。
6. **红线六重自检 PASS**：①-③ 源级（零 forward/官方头/dl*）；④ .so 零 CUDA
   NEEDED；⑤ 导出面 = 恰好 42 符号（对照 libcudart.map）+ soname +
   libcudart.so.13 版本节点；⑥ ocrt 零 cudart 引用（cpp 级）。
7. **不碰 venv/官方库**：venv 仅 nm/readelf 只读；OQ-19/RPATH 实验全部
   `$HOME` 临时目录 + 自造二进制。

## 五、返工记录（首交 3 FAIL → 0 FAIL）

### 5.1 根因（PM 分析证实 + 实调复核）

首交 ext 探针 E-E3 段 3 FAIL。实调（`tests/oq_elapsed_states.c`，官方
cudart 直测 + compat dlopen 对照）：

```
== A: both recorded, immediate elapsed (x8, flakiness check) ==
  A[0] rc=0 ms=0.004        ← 官方立即态本身 flaky（8 次 1 成 7 败）
  A[1..7] rc=600 ms=-1.000  ← NOT_READY：record 还在飞
== B: both recorded, after stream sync (x4) ==
  B[0..3] rc=0 ms=0.003..0.029   ← 双侧确定性成功
== C: start recorded, end NEVER recorded (official x4) ==
  C[0..3] rc=400                  ← 确定性 INVALID_HANDLE
== D: neither recorded == rc=400
== C-compat（compat 同态）== rc=400   ← compat 透传与官方一致
== B-compat（compat 同态）== rc=0 ms=0.027
```

结论：① **测试 bug**——compat 结束事件 ce4 只 create 未 record（不对称）；
② **官方 elapsed 立即态 = flaky**（透传驱动状态，无隐式等待）——时序竞争
轴不能做断言；③ compat 实现（纯透传）**正确**，首版曾加的 pre-sync 已回退
（那是把「常见用法成功」误当「实现有隐式行为」）。另：CHECK_EQ 传参顺序
(compat, expected) 与打印标签 (official, compat) 错位，曾带偏根因分析一轮
——已统一 (official, compat) 顺序。

### 5.2 修法

E-E3 重构为两个**确定性**轴：(1) 端点未 record → 双侧 400 parity；
(2) 双侧 legacy sync 后 → 双侧 0 + 有效 ms。flaky 立即轴剔除（注释记录
原因 + 数据出处）。复跑 `--run` **× 2 全绿且逐位一致**：
mem 86/0 · ext **224/0** · mt 4/0 · OQ-19 三态 OK · 红线 PASS。

## 六、完整日志（2026-12-18-135116 终态全绿跑）

```text
== build (out-of-tree → /home/lucy/ocrt-compat-build) ==
built OK: /home/lucy/ocrt-compat-build/libocrt_compat.so (+ 3 probes + oq19_mini)
== red-line checks ==
red-line checks: PASS
  (1)-(3) source-level clean (no forward/official-header/dl* in compat);
  (4) .so links no CUDA lib; (5) exports exactly 42 official symbols
      under soname+version node libcudart.so.13; (6) ocrt clean.
8689c14b44dcc9040d90c6d3567f018f  /home/lucy/ocrt-compat-build/libocrt_compat.so
cc0bcbcf25721084977e2f75ae2a2f5e  /home/lucy/ocrt-compat-build/ocrt_compat_mem_probe
38a9cf4fa0d24ad022663bc6a862e78e  /home/lucy/ocrt-compat-build/ocrt_compat_ext_probe
a078ed5b44e8b036486ab4e9d8bb7f8a  /home/lucy/ocrt-compat-build/ocrt_compat_mt_probe
5241fbdd30facaab22f059604e37e0e0  /home/lucy/ocrt-compat-build/oq19_mini
== nvidia-smi (confirm GPU idle before running) ==
name, memory.used [MiB], utilization.gpu [%]
NVIDIA GeForce RTX 4070 Laptop GPU, 3370 MiB, 7 %

== compat_mem_probe_regression ==
== SA-0157 compat-mem differential probe (compat .so vs official cudart) ==
   compat side : /home/lucy/ocrt-compat-build/libocrt_compat.so
   (TEST-ONLY observer: official cudart linked for reference behavior)
  cudart version=13000 (reference side)

[P1] round-trip integrity (alloc→H2D→D2H→verify→free)
  PASS  P1 roundtrip @1: official=ok compat=ok
  PASS  P1 roundtrip @17: official=ok compat=ok
  PASS  P1 roundtrip @4096: official=ok compat=ok
  PASS  P1 roundtrip @1048576: official=ok compat=ok

[P2] cudaMalloc(0) + cudaFree(NULL)
  PASS  P2 cudaMalloc(0) code: official=0 compat=0
  PASS  P2 official ptr is NULL (yes)
  PASS  P2 compat ptr is NULL (yes)
  PASS  P2 cudaFree(NULL) code: official=0 compat=0

[P3] cudaMalloc(NULL, 64) — code parity, no dereference
  PASS  P3 cudaMalloc(NULL,64): official=1 compat=1

[P4] allocation alignment
  PASS  P4 official ptr %512==0 (0x707a00000)
  PASS  P4 compat ptr %512==0 (0x707a01000)

[P5] cudaFree(0x10) — code parity
  PASS  P5 cudaFree(0x10): official=1 compat=1

[P6] sticky last-error sequence (identical sequence, both sides)
  PASS  P6 sticky step[0]: official=1 compat=1
  PASS  P6 sticky step[1]: official=1 compat=1
  PASS  P6 sticky step[2]: official=0 compat=0
  PASS  P6 sticky step[3]: official=0 compat=0
  PASS  P6 sticky step[4]: official=0 compat=0
  PASS  P6 sticky step[5]: official=0 compat=0
  PASS  P6 sticky step[6]: official=0 compat=0
  PASS  P6 sticky step[7]: official=0 compat=0

[P7] sticky per-thread isolation
  PASS  P7 official: worker's own Peek sees error (1)
  PASS  P7 official: main Peek clean (0)
  PASS  P7 compat: worker's own Peek sees error (1)
  PASS  P7 compat: main Peek clean (0)

[P8] cudaMemset low-byte truncation (0x1A5 → 0xA5)
  PASS  P8 cudaMemset code: official=0 compat=0
  PASS  P8 official wrote 0xA5 to all 64 bytes
  PASS  P8 compat wrote 0xA5 to all 64 bytes

[P9] memcpy kinds (HtoD/DtoH/DtoD/HtoH/Default + bogus kind)
  PASS  P9 HtoD code: official=0 compat=0
  PASS  P9 DtoH code: official=0 compat=0
  PASS  P9 official HtoD→DtoH data
  PASS  P9 compat HtoD→DtoH data
  PASS  P9 DtoD code: official=0 compat=0
  PASS  P9 official DtoD data
  PASS  P9 compat DtoD data
  PASS  P9 HtoH code: official=0 compat=0
  PASS  P9 official HtoH data
  PASS  P9 compat HtoH data
  PASS  P9 Default H2D code: official=0 compat=0
  PASS  P9 Default D2H code: official=0 compat=0
  PASS  P9 official Default data
  PASS  P9 compat Default data
  PASS  P9 bogus kind=99: official=21 compat=21

[P10] async copies (NULL stream; official stream through compat)
  PASS  P10a compat async H2D (NULL stream): official=0 compat=0
  PASS  P10a official sync legacy stream: official=0 compat=0
  PASS  P10a compat sync D2H: official=0 compat=0
  PASS  P10a data (compat async → official sync)
  PASS  P10b compat async H2D (official stream): official=0 compat=0
  PASS  P10b official sync (official stream): official=0 compat=0
  PASS  P10b compat sync D2H: official=0 compat=0
  PASS  P10b data (compat async on official stream)
  PASS  P10c compat sync H2D fill po: official=0 compat=0
  PASS  P10c compat async DtoD: official=0 compat=0
  PASS  P10c official sync: official=0 compat=0
  PASS  P10c compat D2H: official=0 compat=0
  PASS  P10c data (async DtoD)
  PASS  P10d compat async memset (NULL): official=0 compat=0
  PASS  P10d official sync: official=0 compat=0
  PASS  P10d compat D2H: official=0 compat=0
  PASS  P10d data (async memset NULL stream)
  PASS  P10d compat async memset (official stream): official=0 compat=0
  PASS  P10d official sync (official stream): official=0 compat=0
  PASS  P10d compat D2H (2): official=0 compat=0
  PASS  P10d data (async memset official stream)
  PASS  P10e async Default H2D code: official=0 compat=0
  PASS  P10e async Default D2H code: official=0 compat=0
  PASS  P10e official async Default data
  PASS  P10e compat async Default data

[P11] cudaMemGetInfo sanity + cross-side totals
  PASS  P11 official code: official=0 compat=0
  PASS  P11 compat code: official=0 compat=0
  PASS  P11 official total=8585216000 free=7396655104 sane
  PASS  P11 compat total=8585216000 free=7396655104 sane
  PASS  P11 totals equal across sides (8585216000 vs 8585216000)
  P11 free delta (call-order skew): 0 bytes

[P12] cross-API free (primary-context address space)
  PASS  P12 official cudaFree(compat ptr): official=0 compat=0
  PASS  P12 compat cudaFree(official ptr): official=0 compat=0

[P13] cross-side data visibility
  PASS  P13 official D2H of compat-written buffer: code=0
  PASS  P13 data matches (compat write → official read)
  PASS  P13 data matches (official write → compat read)

[P14] cudaMemGetInfo NULL combinations (official lenient behavior)
  PASS  P14 (NULL,NULL): official=0 compat=0
  PASS  P14 (&f,NULL) code: official=0 compat=0
  PASS  P14 official wrote f (7394557952)
  PASS  P14 compat wrote f (7394557952)
  PASS  P14 f values equal across sides (7394557952 vs 7394557952)
  PASS  P14 (NULL,&t) code: official=0 compat=0
  PASS  P14 official wrote t (8585216000)
  PASS  P14 compat wrote t (8585216000)
  PASS  P14 t values equal across sides (8585216000 vs 8585216000)

== summary ==
  PASS=86  FAIL=0
COMPAT-MEM PROBE: ALL AXES AGREE

== compat_ext_probe ==
== SA-0158 compat ext probe vs official cudart ==
  E-S1 stream create/destroy/sync/query (codes both sides)
  PASS  official streamCreate(default): official=0 compat=0
  PASS  compat   streamCreate(default): official=0 compat=0
  PASS  handles non-NULL (official=0x5cb820400380 compat=0x5cb8204003f0)
  PASS  official streamCreate(nonBlocking): official=0 compat=0
  PASS  compat   streamCreateWithFlags(nonBlocking): official=0 compat=0
  PASS  official streamSync(legacy NULL): official=0 compat=0
  PASS  compat   streamSync(legacy NULL): official=0 compat=0
  PASS  official streamQuery(empty created): official=0 compat=0
  PASS  compat   streamQuery(empty created): official=0 compat=0
  PASS  official streamSync(created): official=0 compat=0
  PASS  compat   streamSync(created): official=0 compat=0
  E-S2 stream priorities
  PASS  official prioRange: official=0 compat=0
  PASS  compat   prioRange: official=0 compat=0
  PASS  range equal (official=[0,-5] compat=[0,-5])
  PASS  official createWithPriority(0): official=0 compat=0
  PASS  compat   createWithPriority(0): official=0 compat=0
  PASS  official getPriority: official=0 compat=0
  PASS  compat   getPriority: official=0 compat=0
  PASS  priority equal (official=0 compat=0)
  E-S3 isCapturing (never-capture build)
  PASS  official isCapturing(NULL): official=0 compat=0
  PASS  compat   isCapturing(NULL): official=0 compat=0
  PASS  official isCapturing(created): official=0 compat=0
  PASS  compat   isCapturing(created): official=0 compat=0
  PASS  status equal + None (official=0 compat=0)
  E-S4 waitEvent cross-side (compat stream waits official event)
  PASS  official eventCreate: official=0 compat=0
  PASS  official malloc: official=0 compat=0
  PASS  official H2D: official=0 compat=0
  PASS  official eventRecord: official=0 compat=0
  PASS  official eventSync: official=0 compat=0
  PASS  compat   waitEvent(compatStream, officialEvent): official=0 compat=0
  PASS  compat   D2H on compat stream (async): official=0 compat=0
  PASS  compat   sync(compat stream): official=0 compat=0
  PASS  E-S4 data path through wait+async
  PASS  official eventDestroy: official=0 compat=0
  PASS  official free: official=0 compat=0
  E-S5/E-S6 destroy + foreign-handle consumption
  PASS  official streamDestroy(official stream): official=0 compat=0
  PASS  compat   streamDestroy(compat stream): official=0 compat=0
  PASS  official streamSync(compat stream): official=0 compat=0
  PASS  official streamDestroy(compat stream): official=0 compat=0
  PASS  official streamCreate (for compat destroy): official=0 compat=0
  PASS  compat   streamDestroy(official stream): official=0 compat=0
  E-E1 event create/destroy + flags
  PASS  official eventCreate: official=0 compat=0
  PASS  compat   eventCreate: official=0 compat=0
  PASS  official eventCreateWithFlags(disableTiming): official=0 compat=0
  PASS  compat   eventCreateWithFlags(disableTiming): official=0 compat=0
  PASS  official eventCreateWithFlags(blockingSync): official=0 compat=0
  PASS  compat   eventCreateWithFlags(blockingSync): official=0 compat=0
  E-E2 record/sync/query on legacy stream
  PASS  official malloc: official=0 compat=0
  PASS  official record(NULL): official=0 compat=0
  PASS  compat   record(NULL): official=0 compat=0
  PASS  official sync: official=0 compat=0
  PASS  compat   sync: official=0 compat=0
  PASS  official query: official=0 compat=0
  PASS  compat   query: official=0 compat=0
  E-E3 elapsed between timing events (deterministic axes)
  PASS  official eventCreate (timing end): official=0 compat=0
  PASS  compat   eventCreate (timing end): official=0 compat=0
  PASS  official H2D: official=0 compat=0
  PASS  official record(start): official=0 compat=0
  PASS  compat   record(start): official=0 compat=0
  PASS  official D2H: official=0 compat=0
  PASS  official record(end): official=0 compat=0
  PASS  compat   record(end): official=0 compat=0
  PASS  official eventCreate (unrecorded): official=0 compat=0
  PASS  compat   eventCreate (unrecorded): official=0 compat=0
  PASS  official elapsed(unrecorded end): official=400 compat=400
  PASS  compat   elapsed(unrecorded end): official=400 compat=400
  PASS  official eventDestroy(unrecorded): official=0 compat=0
  PASS  compat   eventDestroy(unrecorded): official=0 compat=0
  PASS  official legacy sync: official=0 compat=0
  PASS  compat   legacy sync: official=0 compat=0
  PASS  official elapsed(after sync): official=0 compat=0
  PASS  compat   elapsed(after sync): official=0 compat=0
  PASS  official elapsed sane (0.376 ms)
  PASS  compat elapsed sane (0.291 ms)
  PASS  E-E3 data intact
  E-E4 elapsed on disable-timing events (error code parity)
  PASS  official record(disableTiming): official=0 compat=0
  PASS  compat   record(disableTiming): official=0 compat=0
  PASS  official elapsed(disableTiming): official=400 compat=400
  PASS  compat   elapsed(disableTiming): official=400 compat=400
  E-E5 NULL-argument codes
  PASS  official eventSync(NULL): official=400 compat=400
  PASS  compat   eventSync(NULL): official=400 compat=400
  PASS  official eventQuery(NULL): official=400 compat=400
  PASS  compat   eventQuery(NULL): official=400 compat=400
  PASS  official eventDestroy(NULL): official=400 compat=400
  PASS  compat   eventDestroy(NULL): official=400 compat=400
  PASS  official streamDestroy(NULL): official=400 compat=400
  PASS  compat   streamDestroy(NULL): official=400 compat=400
  cleanup
  PASS  cleanup: official=0 compat=0
  PASS  compat   eventDestroy x4: official=0 compat=0
  PASS  official free: official=0 compat=0
  E-D1/E-D2 getDevice / getDeviceCount
  PASS  official getDevice: official=0 compat=0
  PASS  compat   getDevice: official=0 compat=0
  PASS  device equal (official=0 compat=0)
  PASS  official getCount: official=0 compat=0
  PASS  compat   getCount: official=0 compat=0
  PASS  count equal (official=1 compat=1)
  E-D3 setDevice
  PASS  official setDevice(0): official=0 compat=0
  PASS  compat   setDevice(0): official=0 compat=0
  PASS  official setDevice(7) invalid: official=101 compat=101
  PASS  compat   setDevice(7) invalid: official=101 compat=101
  PASS  official setDevice(-1): official=101 compat=101
  PASS  compat   setDevice(-1): official=101 compat=101
  PASS  official getDevice after invalid set: official=0 compat=0
  PASS  compat   getDevice after invalid set: official=0 compat=0
  PASS  device still equal (official=0 compat=0)
  E-D4 deviceSynchronize
  PASS  official deviceSync: official=0 compat=0
  PASS  compat   deviceSync: official=0 compat=0
  E-D5 deviceGetAttribute spread
  PASS  E-D5 attribute spread: 75 attrs compared, 0 mismatches
  PASS  official attr dev=7: official=101 compat=101
  PASS  compat   attr dev=7: official=101 compat=101
  E-D6 canAccessPeer
  PASS  official canAccessPeer(0,0): official=0 compat=0
  PASS  compat   canAccessPeer(0,0): official=0 compat=0
  PASS  value equal (official=0 compat=0)
  PASS  official canAccessPeer(0,7): official=101 compat=101
  PASS  compat   canAccessPeer(0,7): official=101 compat=101
  E-D7 cudaGetDeviceProperties field-by-field
  PASS  official getDeviceProperties: official=0 compat=0
  PASS  compat   getDeviceProperties: official=0 compat=0
    diag luid official=[00 00 00 00 00 00 00 00] mask=0
    diag luid compat  =[00 00 00 00 00 00 00 00] mask=0
    diag reserved: official kept-caller-0xAA=1 official-zeroed=0 compat-kept-0xAA=1
  PASS  E-D7 cudaGetDeviceProperties field-by-field: 91/91 fields match
    (info) name='NVIDIA GeForce RTX 4070 Laptop GPU' major=8 minor=9 SMs=36 totalMem=8585216000
  PASS  official props dev=7: official=101 compat=101
  PASS  compat   props dev=7: official=101 compat=101
  PASS  E-X1 cudaGetErrorName: 134 enumerators, 0 mismatches
  PASS  E-X1 cudaGetErrorString: 134 enumerators, 0 mismatches
  PASS  E-X1 unknown codes: 21 probed, 0 mismatches (official fallback aligned)
  E-P1 hostAlloc flags + data path
  PASS  compat   hostAlloc(64,0x00): official=0 compat=0
  PASS  official malloc(dev): official=0 compat=0
  PASS  official async H2D from pinned: official=0 compat=0
  PASS  official sync: official=0 compat=0
  PASS  official D2H: official=0 compat=0
  PASS  pinned data path flag=0x00 size=64
  PASS  official free: official=0 compat=0
  PASS  official freeHost: official=0 compat=0
  PASS  compat   freeHost: official=0 compat=0
  PASS  compat   hostAlloc(64,0x01): official=0 compat=0
  PASS  official malloc(dev): official=0 compat=0
  PASS  official async H2D from pinned: official=0 compat=0
  PASS  official sync: official=0 compat=0
  PASS  official D2H: official=0 compat=0
  PASS  pinned data path flag=0x01 size=64
  PASS  official free: official=0 compat=0
  PASS  official freeHost: official=0 compat=0
  PASS  compat   freeHost: official=0 compat=0
  PASS  compat   hostAlloc(64,0x02): official=0 compat=0
  PASS  official malloc(dev): official=0 compat=0
  PASS  official async H2D from pinned: official=0 compat=0
  PASS  official sync: official=0 compat=0
  PASS  official D2H: official=0 compat=0
  PASS  pinned data path flag=0x02 size=64
  PASS  official free: official=0 compat=0
  PASS  official freeHost: official=0 compat=0
  PASS  compat   freeHost: official=0 compat=0
  PASS  compat   hostAlloc(64,0x04): official=0 compat=0
  PASS  official malloc(dev): official=0 compat=0
  PASS  official async H2D from pinned: official=0 compat=0
  PASS  official sync: official=0 compat=0
  PASS  official D2H: official=0 compat=0
  PASS  pinned data path flag=0x04 size=64
  PASS  official free: official=0 compat=0
  PASS  official freeHost: official=0 compat=0
  PASS  compat   freeHost: official=0 compat=0
  PASS  compat   hostAlloc(1048576,0x00): official=0 compat=0
  PASS  official malloc(dev): official=0 compat=0
  PASS  official async H2D from pinned: official=0 compat=0
  PASS  official sync: official=0 compat=0
  PASS  official D2H: official=0 compat=0
  PASS  pinned data path flag=0x00 size=1048576
  PASS  official free: official=0 compat=0
  PASS  official freeHost: official=0 compat=0
  PASS  compat   freeHost: official=0 compat=0
  PASS  compat   hostAlloc(1048576,0x01): official=0 compat=0
  PASS  official malloc(dev): official=0 compat=0
  PASS  official async H2D from pinned: official=0 compat=0
  PASS  official sync: official=0 compat=0
  PASS  official D2H: official=0 compat=0
  PASS  pinned data path flag=0x01 size=1048576
  PASS  official free: official=0 compat=0
  PASS  official freeHost: official=0 compat=0
  PASS  compat   freeHost: official=0 compat=0
  PASS  compat   hostAlloc(1048576,0x02): official=0 compat=0
  PASS  official malloc(dev): official=0 compat=0
  PASS  official async H2D from pinned: official=0 compat=0
  PASS  official sync: official=0 compat=0
  PASS  official D2H: official=0 compat=0
  PASS  pinned data path flag=0x02 size=1048576
  PASS  official free: official=0 compat=0
  PASS  official freeHost: official=0 compat=0
  PASS  compat   freeHost: official=0 compat=0
  PASS  compat   hostAlloc(1048576,0x04): official=0 compat=0
  PASS  official malloc(dev): official=0 compat=0
  PASS  official async H2D from pinned: official=0 compat=0
  PASS  official sync: official=0 compat=0
  PASS  official D2H: official=0 compat=0
  PASS  pinned data path flag=0x04 size=1048576
  PASS  official free: official=0 compat=0
  PASS  official freeHost: official=0 compat=0
  PASS  compat   freeHost: official=0 compat=0
  E-P2 freeHost(NULL) / hostAlloc(0) codes
  PASS  official freeHost(NULL): official=0 compat=0
  PASS  compat   freeHost(NULL): official=0 compat=0
  PASS  official hostAlloc(0): official=0 compat=0
  E-P3 hostRegister / unregister — side-local sequences (codes)
  PASS  official hostRegister: official=0 compat=0
  PASS  official hostRegister(again): official=712 compat=712
  PASS  official hostUnregister: official=0 compat=0
  PASS  official hostUnregister(again): official=713 compat=713
  PASS  compat   hostRegister: official=0 compat=0
  PASS  compat   hostRegister(again): official=712 compat=712
  PASS  compat   hostUnregister: official=0 compat=0
  PASS  compat   hostUnregister(again): official=713 compat=713
  PASS  compat hostRegister: official=0 compat=0
  PASS  official malloc(dev): official=0 compat=0
  PASS  official async H2D from registered: official=0 compat=0
  PASS  official sync: official=0 compat=0
  PASS  official D2H: official=0 compat=0
  PASS  registered-memory data path
  PASS  official hostUnregister: official=0 compat=0
  PASS  official free(dev): official=0 compat=0
  E-P4 hostRegister(NULL) code
  PASS  official hostRegister(NULL): official=1 compat=1
  PASS  compat   hostRegister(NULL): official=1 compat=1
  E-V1 version queries
  PASS  official runtimeGetVersion: official=0 compat=0
  PASS  compat   runtimeGetVersion: official=0 compat=0
  PASS  runtime version equal (official=13000 compat=13000)
  PASS  official driverGetVersion: official=0 compat=0
  PASS  compat   driverGetVersion: official=0 compat=0
  PASS  driver version equal (official=13040 compat=13040)
  E-T1 sticky parity (setDevice invalid → peek)
  PASS  peek equal + nonzero (official=101 compat=101)
  PASS  sticky survives success (peek=101)
== ext probe: 224 PASS / 0 FAIL ==

== compat_mt_probe ==
== SA-0158 compat multi-thread probe (8 threads x 3 rounds) ==
  PASS  M1 concurrent first-call init: 0 violations over 3 rounds x 8 threads
  PASS  M2 compat per-thread workload: 0 violations
  PASS  M4 official per-thread workload (parity): 0 violations
  PASS  M3 main-thread sticky untouched by worker errors (before=0 after=0)
== mt probe: 4 PASS / 0 FAIL ==

== oq19 drop-in matrix ==
== oq19_baseline_official ==
cudaMalloc      -> 0 ptr=0x707a00000
cudaMemset      -> 0
cudaMemcpy D2H  -> 0 byte0=A5
cudaFree        -> 0
lastError       -> 0
OQ19-MINI-OK

== oq19_dropin_compat ==
cudaMalloc      -> 0 ptr=0x707a00000
cudaMemset      -> 0
cudaMemcpy D2H  -> 0 byte0=A5
cudaFree        -> 0
lastError       -> 0
OQ19-MINI-OK

== oq19_preload_compat ==
cudaMalloc      -> 0 ptr=0x707a00000
cudaMemset      -> 0
cudaMemcpy D2H  -> 0 byte0=A5
cudaFree        -> 0
lastError       -> 0
OQ19-MINI-OK

logs: /home/lucy/ocrt-compat-build/logs/20261218-135116
artifacts md5: /home/lucy/ocrt-compat-build/artifacts158.md5
```

## 七、关键实验日志（仓库外脚本，摘要嵌入）

### 7.1 符号盘点（`$HOME/sa0158-work/inventory/`，只读扫描）

- torch 版本 2.14.1+cu130；12 个 .so；**7 个 NEEDED libcudart.so.13**
  （libc10_cuda / libtorch_cpu / libtorch_cuda / libtorch_cuda_linalg /
  libtorch_global_deps / libtorch_nvshmem / libtorch_python）。
- 版本化引用实核：`R_X86_64_JUMP_SLOT cudaMalloc@libcudart.so.13`；
  libtorch_cuda.so 无 BIND_NOW（9030 JUMP_SLOT 全惰性）；cuda*/cu* 引用
  **0 weak**（全 GLOBAL）。
- `cuda*` 并集 96 个（全清单持久化于理解文档 §2.1 分批表）；`cu*` 29 个来自
  libcaffe2_nvrtc（直接 NEEDED libcuda）与 libtorch_python（cuFile*）——
  与 cudart drop-in 无关。

### 7.2 OQ-19 矩阵（`$HOME/sa0158-work/oq19/`）

| 变体 | drop-in | preload | 备注 |
|------|---------|---------|------|
| V1 soname+版本节点 | ✅ 干净（LD_DEBUG：仅加载我方文件，零警告） | ✅ 干净 | **定案产物形态** |
| V2 仅 soname 无版本 | ⚠️ 跑通但打印 `version lookup error: no version information available`（软错 continued） | ⚠️ 同左 | glibc 对缺版本信息 = 软错 |
| V3 版本节点无 soname | ✅ 干净 | — | NEEDED 按文件名解析不查 soname |

### 7.3 RPATH 代际实核（SA-0159 路线修正依据）

```
== torch 实况（readelf/ldd）==
libtorch_cuda.so RPATH = $ORIGIN/../../nvidia/cudnn/lib:...:$ORIGIN/../../nvidia/cu13/lib:$ORIGIN
libcudart.so.13 => .../site-packages/nvidia/cu13/lib/libcudart.so.13   ← venv 内 pip 包，非系统
== 同构实验（--disable-new-dtags 造老式 RPATH + LD_LIBRARY_PATH 前置 compat）==
LD_DEBUG: calling init: /usr/local/cuda-13.0/lib64/libcudart.so.13
verdict: DT_RPATH BEATS LD_LIBRARY_PATH（前置被跳过）
```

→ **LD_LIBRARY_PATH 前置对 torch 无效**；SA-0159 通道 = LD_PRELOAD（soname
去重）或 venv 文件级替换（理解文档附录 A）。

### 7.4 elapsed 三态根因探针

见 §五.1（`tests/oq_elapsed_states.c` 输出全文嵌入）。

## 八、坑索引

11 条坑全文见 `docs/understanding/compat/cudart-build.md` §5（注释 `*/`
截断 / gnu11 typeof / awk 状态机 / PowerShell `$?` / elapsed 假设教训 /
CHECK_EQ 传参顺序 / ErrorString≠Name / hostAlloc 不清零 / 映射表缺行 999 /
luid·reserved 观测对齐 / **DT_RPATH vs RUNPATH 代际**）。

## 九、治理声明

- 未 commit/push（工作树交付，PM 独立复跑核验后落盘）；
- 未碰 PyTorch venv（仅 nm/readelf 只读）/ 未替换任何官方库文件
  （OQ-19 与 RPATH 实验全部 `$HOME` 临时目录 + 自造二进制）；
- 净室：官方名/签名/枚举/错误串 = 公开头转录 + 官方公开 API 输出黑盒转录；
  零反编译/零二进制提取；compat 构建零 CUDA include 路径（结构性证明）；
- 绿地：零 forward/OPENCUDA_FORWARD 引用；compat 源码零 dl*（驱动接入唯一
  经 ocrt）；ocrt 纯追加（既有函数零改动，回归 86/0 为证）。
