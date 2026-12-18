# SA-0154 交付报告 · T-foundation-rt-mem（独立基座第一单）

> **日期**：2026-12-18 · **分支**：`13_0`（开工 `git branch --show-current` 实证）
> **性质**：可行性 spike + 设计（验证 + 学习优先，不要求生产质量）
> **判定**：**独立基座路线 works**（详见 `docs/understanding/runtime/foundation.md` 附录 B）

## 一、交付物清单

| 交付物 | 路径 | 说明 |
|--------|------|------|
| 驱动接入层 | `src/foundation/ocrt/ocrt_driver.h/.c` | dlopen("libcuda.so.1")+dlsym 最小函数表（17 符号，显式版本化名）；唯一碰 dl 的层 |
| ocrt 内存服务 | `src/foundation/ocrt/ocrt.h/.c` | 自有 API：ocrtInit/Shutdown/Malloc/Free/Memcpy/Memset/MemGetInfo/DeviceName/ErrorString/DriverVersion |
| 最小 GPU 测试 | `src/foundation/tests/ocrt_selftest.c` | 分配→H2D 图案→D2H→校验→释放（6 尺寸）+ memset + DtoD + 边界 + 生命周期；**零 cudart** |
| 差分探针 | `src/foundation/tests/ocrt_diff_probe.c` | ⚠️ 测试专用观察器（唯一允许链 cudart 处）；8 轴行为对照官方 |
| 构建脚本 | `src/foundation/tests/build_and_run.sh` | 独立构建（产物出仓库到 `$HOME/ocrt-spike-build`）+ 红线双自检 + `--run` |
| 说明 | `src/foundation/README.md` | 目录/红线/构建运行/核心设计一句话 |
| 理解文档 | `docs/understanding/runtime/foundation.md` | docs/understanding/ 第一份；六段式 + 附录 A 设计草图 + 附录 B 可行性判定与切单建议 |
| 本报告 | `docs/reports/2026-12-18-sa-0154-foundation-rt-mem.md` | 含完整可复跑日志 + 产物 md5 |

**未动任何现有文件**（纯新增）；未进主构建；未碰转发层/CMakeLists/carriers。

## 二、红线遵守

1. **净室 §2**：只用公开驱动 API 规格（公开头 cuda.h 声明与文档注释）+ black-box
   实测；无二进制冷观察、无逆向。foundation 构建**无需 CUDA toolkit**（签名自含）。
2. **决策 3 绿地**：`src/foundation/ocrt/` 零 `src/forward/` 引用、零
   `OPENCUDA_FORWARD_*`、零 cudart/cublas/cudnn 引用——**双自检**过：
   - 源码级：`gcc -E`（去注释）后 grep 官方 runtime 符号/头/转发宏 → 0 命中；
   - 二进制级：`ldd ocrt_selftest` 无任何 CUDA 库（驱动是运行时 dlopen，链接期不可见）。
   差分探针链 cudart 是**差分方法论本身**（AGENTS.md §6：观察官方行为），文件头
   大字标注 TEST-ONLY OBSERVER，不在 foundation 树内。
3. **不改现有代码**：全部为新增文件；spike 独立编译，产物在 WSL ext4
   `$HOME/ocrt-spike-build/`，不污染仓库（`.gitignore` 亦吞 `*.log`，日志全文嵌本报告）。

## 三、环境与复跑方法

```
WSL2 Ubuntu-24.04 · RTX 4070 Laptop GPU · 驱动 615.78.02（KMD 617.14 / UMD 13.4）
cudart 13.0.96 · gcc 13.3.0 · 跑测前 nvidia-smi 确认空闲（仅 Xwayland 桌面进程）
```

```bash
# WSL 内，仓库根：
bash src/foundation/tests/build_and_run.sh --run
# 产物/日志：$HOME/ocrt-spike-build/（ocrt_selftest, ocrt_diff_probe, run*.log）
```

产物 md5（本次运行）：
```
d126ad9528ded9ebe993d389a5d60110  ocrt_selftest
939f4bacbd181ef2a88d89fc9bfc778c  ocrt_diff_probe
```

## 四、结果摘要

- **selftest：SELFTEST PASS (0 failures)** —— 纯 ocrt（驱动 API only）在真 GPU 上
  完成 分配→写图案→读回→校验→释放（1B/17B/256B/4KiB/1MiB/16MiB）+ memset 全/局部
  + DtoD + 边界记录 + shutdown→re-init 生命周期。
- **差分探针：8 轴，7 轴一致，1 轴差异（已记录、可映射）**：
  - ✅ D1 往返完整性（4 尺寸双侧 OK）；D3 超量分配双侧同果（WSL sysmem 回退）；
    D4 对齐（双侧 512B）；D5 memset 低字节截断语义一致；D6 跨 API 数据互通
    VERIFIED；D7 错误码形态（success=0/0，free(bogus)=1/1，free(NULL)=0/0）；
    D8 跨 API 释放双向 →0（primary context 同一 VA 空间——架构基石验证）。
  - ⚠️ D2 零尺寸：`cudaMalloc(0)`→success+NULL（文档沉默）vs `ocrtMalloc(0)`→1
    （驱动文档明载 INVALID_VALUE）。兼容层需特判（理解文档 OQ-1）。
- **关键架构发现**：`cuDevicePrimaryCtxRetain + cuCtxSetCurrent` 使 ocrt 与官方
  runtime 共享同一地址空间（指针互通、互释放、数据互见）——兼容层暴露官方符号名
  的基石成立。

## 五、完整运行日志（run2，最终权威运行；逐字）

```text
== build (out-of-tree → /home/lucy/ocrt-spike-build) ==
built OK: /home/lucy/ocrt-spike-build/ocrt_selftest  /home/lucy/ocrt-spike-build/ocrt_diff_probe
red-line checks: PASS (no cudart/forward refs in foundation code; selftest links no CUDA lib)
== nvidia-smi (confirm GPU idle before running) ==
name, memory.used [MiB], utilization.gpu [%]
NVIDIA GeForce RTX 4070 Laptop GPU, 2042 MiB, 2 %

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
```

（首轮日志 `run-20261218-113507.log`：selftest [0] 曾 FAIL——未初始化语义混淆，
已修复并复跑全绿；修复过程记入理解文档 §5 坑-2。失败是数据。）

## 六、坑（全文见理解文档 §5）

1. PowerShell 吃 `$(...)`——含 `$` 命令必须单引号包 bash -lc（或脚本文件化）。
2. 未初始化语义别混：init 前调用服务应返回驱动的 `NOT_INITIALIZED(3)`，不是自造
   NO_DRIVER 哨兵（spike 初版真踩了，selftest 抓出来）。
3. 红线 grep 自检被注释误报（「不链接 libcudart」这句话本身被 grep 抓）——
   改 `gcc -E` 去注释 + `ldd` 二进制级双自检。
4. WSL 超量分配不报错（WDDM sysmem 回退）——差分断言不能钉死环境行为，改四象限记录。
5. `cuMemFree_v2(NULL)` 成功（no-op）——是行为不是 bug，别「修」。
6. CUDA 13 基础符号名不可赌（cuCtxCreate 变签名 / Release→_v2 别名）——dlsym 只绑
   显式版本化名。
7. stubs 陷阱（预防）：`lib64/stubs/libcuda.so` 运行必炸——驱动接入只走 dlopen。
8. `*.log` 被 .gitignore 吞——日志放仓库外 + 全文嵌报告。

## 七、请求 PM 验证/裁决的点

1. **复跑**：按 §三命令独立复跑 selftest + diff probe（期望：SELFTEST PASS +
   DIFFPROBE DONE mismatch=1，数值轴一致；指针地址因运行而异属正常）。
2. **目录裁决**：spike 落在 `src/foundation/`（任务书建议名）——是否采纳为基座正式
   目录名（兼容层未来 `src/foundation/compat/`？请 PM 定）。
3. **OQ-1（0 尺寸特判方向）**：兼容层拟「size==0 → *devPtr=NULL + success」对齐
   实测观察——请 PM 确认或派后续差分单多版本验证。
4. **切单顺序**：理解文档附录 B 建议 streams → modlaunch → compat-mem（E2E 靶）——
   请 PM 定夺。
5. **台账回填素材**：files/symbols/pitfalls 见本报告 §一/§六 + 理解文档 §5。
