# SA-0159 报告 · T-foundation-pytorch-mem-e2e（独立基座第六单 · PyTorch 内存路径 E2E）

> **日期**：2026-12-18 · **SA**：SA-0159 · **分支**：13_0 · **状态**：待 PM 核验
> （未 commit/push——治理政策沿 SA-0155~0158）。
> 理解文档：`docs/understanding/compat/pytorch-mem-e2e.md`（六段式 + 附录 A = SA-0160 建议）。
> **里程碑达成**：真 PyTorch 2.14.1+cu130 经 LD_PRELOAD compat libcudart（106 符号）
> 跑通纯内存路径，**与官方 cudart 对照输出逐字节一致**（两遍全量复跑均 IDENTICAL）。

## 一、交付物清单（工作树，未提交）

| 文件 | 性质 |
|------|------|
| `src/foundation/compat/ocrt_compat.h` | **纯追加**（+472 行，零删改）：SA-0159 段 = 新类型转录（cudaMemoryType/cudaPointerAttributes/dim3/IPC 句柄/8 个不透明句柄 typedef/回调 typedef/2 枚举/3 错误码）+ 64 新符号声明（公开头行号逐条注源 + 门控简写策略注释） |
| `src/foundation/compat/compat_x159.c` | 新增：T1 真实现 ×6（cudaPointerGetAttributes 宽容矩阵 / Profiler×2 / PCIBusId 属性组装 / StreamGetCaptureInfo 驱动 v3 透传 / DriverEntryPointByVersion 驱动透传 + entrypoint 取证 trace） |
| `src/foundation/compat/compat_reg.c` | 新增：T2 簿记 ×8（`__cudaRegisterFatBinary/End/Function/Var/Unregister` 注册表 + `__cudaGetKernel` 查找（98+echo 对齐）+ Push/Pop TLS 配置栈）+ 内部门 ×2（`__cudaLaunchKernel` 801 / `__cudaInitModule` (char)1） |
| `src/foundation/compat/compat_gate.c` | 新增：T3 公开能力门 ×48（launch/library/func/occupancy/graph/capture/mempool/IPC/peer/2DAsync 族 → 801，不触 sticky/设备/驱动）+ gate trace（OCRT_COMPAT_GATE_TRACE 取证） |
| `src/foundation/compat/compat_gate_internal.h` | 新增：门控共享内部头（trace + COMPAT_GATE 宏 + no-sticky 决策注源） |
| `src/foundation/compat/libcudart159.map` | 新增：ELF 版本脚本（libcudart.so.13 节点 + **106 符号**导出面；SA-0158 的 libcudart.map **未动**） |
| `src/foundation/compat/build_compat159.sh` | 新增：独立构建（复用 158 模式）+ 红线六重自检（导出面 = 恰好 106）+ `--run`（回归三件套 + x159 探针 + torch E2E A1/A2/B/diff/C 墙取证）；**build_compat158.sh 未动** |
| `src/foundation/ocrt/ocrt.h` / `ocrt.c` | **纯追加**（+38/+36 行，零删改）：ocrtPointerGetAttribute + ocrtStreamGetCaptureInfo + ocrtDriverEntryPoint |
| `src/foundation/ocrt/ocrt_driver.h` / `ocrt_driver.c` | **纯追加**（+33/+15 行，零删改）：驱动表 +2（cuStreamGetCaptureInfo_v3 / **cuGetProcAddress_v2**——基名是 4 参旧血统，nm+cuda.h 双核，坑⑥第五次） |
| `src/foundation/tests/ocrt_compat_x159_probe.c` | TEST-ONLY：x159 对照探针（X1-X9 轴，**144 PASS / 0 FAIL**） |
| `src/foundation/tests/torch_mem_e2e.py` | E2E 脚本（stage 1-9 纯内存路径，确定性输出；stage 10 = env 门控数据验证型墙探针） |
| `docs/understanding/compat/pytorch-mem-e2e.md` | 理解文档（六段式 + 附录 A SA-0160 建议 + 10 条新坑） |

**git diff --stat（共享源 5 文件）= 594 insertions(+), 0 deletions(-)**——
「不改现有核心」红线结构性成立（纯追加，git 可证）。
工作树中 `.harness/*` 与 `docs/reports/OpenCuda自研独立卡全链路方案.md` 的
改动/未跟踪为**本单之前既有**，非本单产物。

**产物**（仓库外 `$HOME/ocrt-compat-build/`，WSL ext4）：
`libocrt_compat.so`（md5 `76728b7d1b146d35ba9e5e9aa217c4f1`，确定性重建两遍相同）·
`ocrt_compat_x159_probe`（`30d66f8044dcadbd1cd5e73ea18273f5`）。

## 二、复跑方法（PM 核验）

```bash
# WSL Ubuntu-24.04（本机 wsl 默认发行版是 26.04，必须显式 -d）
wsl.exe -d Ubuntu-24.04 -- bash -c 'cd /mnt/d/workspace/github/OpenCuda && nvidia-smi && bash src/foundation/compat/build_compat159.sh --run'

# 158 构建回归（隔离目录，验证共享源纯追加不破坏 42 符号构建）
wsl.exe -d Ubuntu-24.04 -- bash -c 'cd /mnt/d/workspace/github/OpenCuda && OCRT_COMPAT_BUILD=$HOME/ocrt-compat-build-158check bash src/foundation/compat/build_compat158.sh'
```

跑前 `nvidia-smi` 确认空闲（ComfyUI ~2-3GB 显存常驻为预期）；日志落
`$HOME/ocrt-compat-build/logs/<ts>/`（仓库外）。本单探索/诊断脚本在
`$HOME/sa0159-work/`（disc3-15 / oq24* / run159* / final_verify）。
venv 路径可经 `TORCH_E2E_PY` 覆盖（默认 `/home/lucy/opencuda-venv-manual/bin/python`）。
**注意**：158 与 159 两脚本写同一 `$BUILD/libocrt_compat.so`——最后构建者胜；
核验顺序建议 158 回归 → 159 构建+E2E（159 --run 自带三件套回归，独立完整）。

## 三、环境（2026-12-18）

```
Linux 6.18.58.1-microsoft-standard-WSL2 · Ubuntu 24.04.5 LTS
gcc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0
NVIDIA GeForce RTX 4070 Laptop GPU · 驱动 617.14（KMD）/ UMD 13040 · 8188 MiB
cudart 13.0.96 · /usr/lib/wsl/lib/libcuda.so.1
PyTorch 2.14.1+cu130 · Python 3.12.3 · venv /home/lucy/opencuda-venv-manual（只读）
```

## 四、关键结果

### 4.1 里程碑：E2E 逐字节一致（本单验收核心）

`torch_mem_e2e.py` stage 1-9（import → device_count → 属性 → memGetInfo →
`torch.empty(cuda)` → H2D `.to('cuda')` → D2H `.cpu()` + `torch.equal`
（equal=True, checksum=549755289600）→ D2D `copy_` → synchronize）：

- **A2（LD_PRELOAD compat）≡ B（官方 cudart）：byte-for-byte IDENTICAL**
  （run D 152206 + run E 152318 两遍均一致；A2/B 日志跨 run 亦逐字节相同）；
- **A1 LD_DEBUG 证据**：compat 运行中官方 cudart **零加载**（soname 去重实锤：
  LD_DEBUG 日志无 nvidia/cu13 路径）；
- 数据正确性：H2D/D2H 往返 equal=True + 确定性 checksum 双侧一致。

### 4.2 加载器现实（修正 SA-0158 §2.1 结论 3）

CPython `dlopenflags == 2`（RTLD_NOW）→ `import torch` **加载期**要求全闭包
符号存在。torch._C eager 闭包 = 32 库、104 个 cudart 引用；torch/lib 全域
（含惰性 linalg）= **106**（96 公开 + 10 个 `__cuda*` 内部——SA-0158 盘点
grep 漏掉下划线前缀整族；`cudaMemcpy2DAsync` 含数字名被字母类过滤漏掉——
两处缺口本单补正）。「惰性绑定不阻塞加载」只对 exec 直跑/RTLD_LAZY 消费方
成立。**存在性被强制 → 导出面 42 → 106；行为按 bounded 原则分三层**
（T1 真 ×6 / T2 簿记 ×8 / T3 门 ×50，见理解文档 §2.2）。

### 4.3 kernel 墙第一手数据（SA-0160 核心输入）

- **墙位置**：`__cudaLaunchKernel`（T3 门 801）。torch 内核启动走 nvcc stub
  路径（`__cudaGetKernel` + Push/Pop + `__cudaLaunchKernel`，crt/host_runtime.h
  宏链）。内存路径 stage 1-9 **零门命中**（墙在计算面，不在内存面）。
- **墙是静默的（关键安全发现，OQ-28）**：宏 `(void)` 丢弃启动返回值 → 801 到
  不了 torch → 内核不跑、torch 无感继续。实测（compat）：
  `torch.full((4,),7.0)` → x0=0.0 sum=0.0（期望 7.0/28.0）；官方对照
  7.0/28.0/36.0。**新 cudaMalloc 内存读作全零 → 朴素 zeros+checksum 探墙会
  假阴性**（本单 stage-10 v1 即中招；已改数据验证型探针，C 取证 run 正确报
  WALL-SILENT-SKIP）。
- **entrypoint 35 查询捕获**（torch `_cuda_init` 经
  cudaGetDriverEntryPointByVersion 探测）：VMM 族（cuMemAddressReserve/Map/
  Create/SetAccess/Unmap/Release/Granularity/Export/Import/Retain/Properties）
  + multicast（v12030）+ green-ctx（v12080）+ logs（v12090）+ 杂项
  （cuDeviceGet/GetAttribute/cuMemGetAddressRange/cuMemsetD32Async/
  cuStreamWriteValue32/cuGetErrorString）——全部经驱动 cuGetProcAddress_v2
  透传干净应答（found/not-found），torch 优雅降级（E2E 全过证实）。
  = SA-0161（mempool/async）的分配器后端探测面输入。

### 4.4 官方行为矩阵（黑盒转录，全入对照探针）

cudaPointerGetAttributes 宽容矩阵（裸宿主/栈/NULL/垃圾 → Unregistered+success+
device=-2 哨兵+hostPointer 回显；**官方覆写 reserved 为不可复现内部 ASLR 值**
——compat 不触碰，已记录分歧）· Profiler 0/0 · PCIBusId "0000:01:00.0"
（= 属性 50/33/34 组装，**OQ-26 解**：WSL 驱动无 PciInfo 导出不构成障碍）·
`__cudaGetKernel` miss = 98 + **回写入参** · Push=0 / Pop 回环精确 / 空栈 Pop
= 52+sticky · capture-info 非捕获流**只写 status**（其余出参不写；无效句柄
官方**段错误**=UB 轴，垃圾轴剔除）· entrypoint 归一化（未知符号 = 0+status1+
fn NULL；version>driver = 1 且不写出参；**驱动 _v2 透传与官方逐一平价，fn
指针相等实核**）。细节见理解文档 §2.5。

### 4.5 验证汇总（run D 152206 / run E 152318 全绿且逐字节一致）

| 套件 | 结果 |
|------|------|
| 红线自检（含 3 新 compat 文件 + 5 共享源纯追加） | PASS（导出面 = 恰好 106 + soname + 版本节点） |
| SA-0157 mem 回归（对 106 .so） | 86 PASS / 0 FAIL |
| SA-0158 ext 回归（对 106 .so） | 224 PASS / 0 FAIL |
| SA-0158 mt 回归（对 106 .so） | 4 PASS / 0 FAIL |
| x159 新探针（X1-X9） | **144 PASS / 0 FAIL** |
| torch E2E A2 vs B | **IDENTICAL（byte-for-byte）×2 遍** |
| A1 LD_DEBUG | 官方 cudart 零加载 |
| C 墙取证 | WALL-SILENT-SKIP + 35 entrypoint 查询 |
| 158 构建回归（隔离目录） | PASS（42 导出；探针 md5 = SA-0158 记录） |
| 稳定性 | 两遍全量复跑：A2/B/x159/结论逐字节一致；.so md5 确定性重建相同 |

## 五、迭代史（爱迪生记录——失败也是数据）

1. **run A（145313）**：闭包 v1 → E2E 墙 stage 3（`_cuda_init` 实踩
   entrypoint + capture-info 两门 = 晋升依据）；x159 105/7（探针哨兵比较 bug
   + compat_reg GetKernel 命中指针 bug + reserved 比较 bug——探针抓到自己的
   真 bug，对照探针价值实证）。
2. **iter-2**：晋升 2 门为真实现（驱动透传）；修 GetKernel（命中记录 + 98/echo
   对齐）；探针 X8/X9 写奇偶化 + 无缓冲 stdout；墙探针改数据验证型。
3. **run B（150737）**：E2E IDENTICAL（里程碑）；x159 崩溃（缓冲吞日志）；
   墙探针假阴性 → E1/E2 判别实验定案**静默墙**。
4. **iter-3**：崩溃定位（X8 垃圾句柄轴——官方段错误，剔除 + UB 分歧记录）；
   X9 暴露 **cuGetProcAddress 基名 = 4 参旧血统**（status 永不写）→ 改绑
   `_v2`（坑⑥第五次：nm 双导出还不够，血统要读 cuda.h 声明区）。
5. **run C（151733）**：138/6（仅剩 X1 reserved）→ oq24c 字节 dump 定案
   **官方覆写 reserved 为内部值**（P1 的 `!=0` 检查分辨不了「存活」与「写入
   非零」）→ 探针语义修正（compat 契约断言 + 官方泄漏 INFO 化）。
6. **run D（152206）**：全绿。**run E（152318）**：稳定性确认。

## 六、红线 / 治理遵守

- **净室 §2**：官方名/签名/枚举/结构 = 公开头转录（行号逐条注源）+ 黑盒实测
  （TEST-ONLY 探针）；compat 构建零 CUDA include 路径（结构排除）；未反编译/
  未提取官方二进制。`__cuda*` 内部符号行为 = 官方导出符号的黑盒观测转录。
- **绿地**：零 forward/OPENCUDA_FORWARD 引用；compat 源码零 dl*（驱动接入唯一
  经 ocrt；新增 2 驱动符号 nm+cuda.h 双核）。
- **venv 只读**：仅 import + nm/readelf 扫描，**零文件改动**（LD_PRELOAD 路线，
  删环境变量即回退）。**系统官方库未触碰**（/usr/local/cuda-13.0 仅 TEST-ONLY
  探针只读链接 = SA-0157/0158 既定模式）。
- **不改现有核心**：5 个共享源文件 git diff = **594 insertions(+), 0 deletions**
  （纯追加）；build_compat158.sh / libcudart.map / SA-0157/0158 探针源未动，
  158 构建回归 PASS。
- **dlsym 纪律**：compat 零 dl*；ocrt 新增绑定 2 符号均 nm + cuda.h 双核
  （cuStreamGetCaptureInfo_v3 / cuGetProcAddress_v2）。
- **GPU 串行**：每轮跑前 nvidia-smi 确认无 compute apps（ComfyUI 显存常驻为
  预期基线）。
- **不 commit/push**：全部改动在工作树，PM 独立复跑核验后落盘。

## 七、开放问题 / 交 PM

- **OQ-28（新，最高优先）**：静默墙——SA-0160 第一优先「把墙做响」（若启动
  实现未落地，`__cudaLaunchKernel` 门应 abort + 消息）；排期前本构建**不可
  用于任何计算路径**（数据损坏无感）。需 README/文档警示。
- **OQ-29（新）**：门不入 sticky 的设计决策（能力声明 ≠ 设备错误）——与官方
  「失败调用置 last-error」契约的已记录分歧，请 PM 复核。
- **OQ-30（新）**：reserved 字段分歧（官方覆写内部值 vs compat 不触碰）——
  无已知消费方，记录在案。
- **OQ-26 已解**（PCIBusId = 属性组装）；**OQ-24 已解**（闭包完整性 + 矩阵）；
  managed 轴 WSL 不可观测（cudaMallocManaged 失败）待复核；linalg 2 符号在
  eager 闭包外（已导出，惰性加载完整性未实测）。
- SA-0160 建议全文 = 理解文档附录 A（注册物化 → fatbin 解析 → 真句柄 →
  ocrtLaunchKernel 接线；GetKernel 命中/未命中插桩；响墙验证）。
