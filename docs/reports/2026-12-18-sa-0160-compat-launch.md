# SA-0160 报告 · T-foundation-compat-launch（独立基座第七单 · kernel 启动链 / 响墙 + 真启动）

> **日期**：2026-12-18 · **SA**：SA-0160 · **分支**：13_0 · **状态**：核心里程碑
> **已 PM 独立复跑确认通过**（2026-12-18 返工单前核验）；**返工已完成**——健壮性
> 测试按 PM 返工单持久化（原为探索性一次性跑，不可复现 → `sa0160_robust.py` +
> 电池 `robust_verify` 段，见 §五迭代史第 6 条）。未 commit/push（治理政策沿
> SA-0155~0159）。
> 理解文档：`docs/understanding/compat/compat-launch.md`（六段式 + 附录 A = SA-0161 建议）。
> **里程碑达成**：OQ-28 静默墙消除（响墙策略 + 真启动引擎）——**PyTorch 计算路径
> 实测跑通**：torch.full(7.0)/arange.sum()/rand 经 compat = 正确数据（与官方对照
> 一致）；自有三 kernel 完整注册→stub→launch 链 compat == 官方**逐字节一致**；
> SA-0159 内存路径 E2E stage 1-9 **仍逐字节一致**（响墙不破坏已验证面）。

## 一、交付物清单（工作树，未提交）

| 文件 | 性质 |
|------|------|
| `src/foundation/compat/compat_launch.c` | **新增（本单核心）**：launch 策略 + 响墙（OQ-28）+ 真启动引擎——模式契约（`OCRT_COMPAT_LAUNCH_MODE`：real/wall/legacy801）/ fatbin wrapper 解析（公开 fatbinary_section.h 布局转录）/ 物化两级缓存（模块按 wrapper、函数按节点）/ `ocrtLaunchKernel` 接线（args 原样转发 + stream 借用包装）/ 失败分类学（不能执行=响亮拒绝；驱动拒绝=错误码+sticky） |
| `src/foundation/compat/compat_reg.c` | **SA-0160 职责内最小改动 + 纯追加**：token 语义升级（记录指针→函数节点——本文件 SA-0159 注释自declare「SA-0160 replaces tokens with real kernel handles」）+ `reg_func.rec` 回溯指针 + `__cudaRegisterFunction` 一行赋值 + `__cudaLaunchKernel` 策略分发（legacy801 原行为逐字保留）+ 两个启动访问器（`compat160_reg_lookup_stub/token`，纯追加）。**其余 SA-0159 逻辑一字未动**（回归 144/0 为证） |
| `src/foundation/compat/compat_gate.c` | **SA-0160 职责内改动**：launch 族 4 入口策略分发（`cudaLaunchKernel`→真启动引擎；ExC/Coop→响亮拒绝；HostFunc 保持门——本文件 SA-0159 注释自declare「launch family — SA-0160 wall」）。**其余 46 门一字未动** |
| `src/foundation/compat/compat_gate_internal.h` | **纯追加**：SA-0160 模式枚举 + 响墙/入口点/访问器声明 |
| `src/foundation/compat/ocrt_compat.h` | **纯注释**：token 语义 / launch 策略 / T3 层级 SA-0160 UPDATE 注记（零代码改动） |
| `src/foundation/compat/build_compat160.sh` | **新增**：独立构建（复用 159 模式）+ 红线六重自检 + `--run` 全量电池（回归三连 + x159 双模式 + E2E A1/A2/B/diff + 响墙数据验证 + 阶段 3 自有 kernel 差分 + **健壮性 robust_verify（返工新增）** + C 取证）。**build_compat159.sh 未动** |
| `src/foundation/compat/README.md` | **刷新**：SA-0157-era 过时内容 → 当前状态（106 符号 + soname + 版本节点 + LD_PRELOAD + 线程模型 + 本单 launch 进展）+ **显著警示**（计算路径状态：真启动覆盖面 / 未覆盖响亮拒绝 / legacy801 风险） |
| `src/foundation/tests/sa0160_kernels.cu` | TEST-ONLY：自有三 kernel（extern "C" fill / C++ mangled scale / 动态 smem）——净室：自有源 + 公开工具链 |
| `src/foundation/tests/sa0160_launch_main.cu` | TEST-ONLY：E2 驱动接受面探针（容器三入口 × 名称双面 × 驱动 launch 数据）+ R 运行时启动差分 |
| `src/foundation/tests/sa0160_obs_shim.c` | TEST-ONLY：观测 shim（拦截注册/启动族 → 日志 → 转发官方；wrapper 解析 + args 安全 dump + 溢出计数） |
| `src/foundation/tests/torch_wall_data_verify.py` | 响墙数据验证探针（数据验证型，坑⑦：非零常数 + 期望和；三判词 KERNELS-RUN / LOUD-WALL / SILENT-CORRUPT） |
| `src/foundation/tests/sa0160_robust.py` | **返工新增（PM 返工单）**：健壮性测试持久化——R1 = 50 轮缓存命中压力（每轮数据断言 + 活张量内存 delta=0 无泄漏）/ R2 = 混合 kernel（fill/mul/add/arange/reduce）/ R3 = 非默认流 + 跨流有序性；判词 `VERDICT: ROBUST-OK/FAIL`；确定性输出（双侧日志可 diff）；已并入电池 `robust_verify` 段 |
| `docs/understanding/compat/compat-launch.md` | 理解文档（六段式：路径图 / 行为矩阵增补 / 差分记录 / 开放问题 OQ-31~35 / 10 条新坑 / 来源 + 附录 A SA-0161 建议） |

**git diff --stat（共享源 5 文件）= 340 insertions(+), 54 deletions(-)**——deletions
全部位于 SA-0160 职责内的 launch 族/门体/token 行（SA-0159 代码注释自declare 的
晋升点）；SA-0157/0158/0159 其余逻辑零删改（回归三连 86/224/4 + x159 144 全绿为证）。
工作树中 `.harness/*` 与 `docs/reports/OpenCuda自研独立卡全链路方案.md` 的
改动/未跟踪为**本单之前既有**，非本单产物。

**产物**（仓库外 `$HOME/ocrt-compat-build/`，WSL ext4）：
`libocrt_compat.so`（md5 `a32b0a7f5f284fb3ee950ca872701dbc`，**确定性重建两遍相同**——
注释级编辑后 md5 不变）· 探针 md5 = SA-0159 记录（源未动）。
阶段 1 墙构建的 .so md5 未单独留存（被引擎构建覆写；其验证结论已被引擎构建的
全量电池完整覆盖——x159 双模式 + E2E + 响墙验证；墙行为可经
`OCRT_COMPAT_LAUNCH_MODE=wall` 复现）。

## 二、复跑方法（PM 核验）

```bash
# WSL Ubuntu-24.04（本机 wsl 默认发行版不是 24.04，必须显式 -d）
wsl.exe -d Ubuntu-24.04 -- bash -c 'cd /mnt/d/workspace/github/OpenCuda && nvidia-smi && bash src/foundation/compat/build_compat160.sh --run'
```

跑前 `nvidia-smi` 确认空闲（ComfyUI ~2-3GB 显存常驻为预期）；日志落
`$HOME/ocrt-compat-build/logs/<ts>/`（仓库外）。本单探索/诊断脚本在
`$HOME/sa0160-work/`（exp_stage2/e3/robust 等）。venv 路径可经 `TORCH_E2E_PY`
覆盖（默认 `/home/lucy/opencuda-venv-manual/bin/python`）。
**注意**：158/159/160 三脚本写同一 `$BUILD/libocrt_compat.so`——最后构建者胜；
核验顺序建议 160 构建+电池（自带回归三连，独立完整）。

单点快速验证（响墙数据验证，~30s）：

```bash
wsl.exe -d Ubuntu-24.04 -- bash -c 'LD_PRELOAD=$HOME/ocrt-compat-build/libocrt_compat.so \
  $HOME/opencuda-venv-manual/bin/python /mnt/d/workspace/github/OpenCuda/src/foundation/tests/torch_wall_data_verify.py'
# 期望：WALL-PROBE-DATA x0=7.0 sum=28.0 arange_sum=36.0 / VERDICT: KERNELS-RUN
# （墙构建/OCRT_COMPAT_LAUNCH_MODE=wall 下：LOUD-WALL abort——两者皆安全，静默 0.0 绝不出现）
```

单点快速验证（健壮性，~20s；返工持久化项——电池 `robust_verify` 段的单点形态）：

```bash
wsl.exe -d Ubuntu-24.04 -- bash -c 'LD_PRELOAD=$HOME/ocrt-compat-build/libocrt_compat.so \
  $HOME/opencuda-venv-manual/bin/python /mnt/d/workspace/github/OpenCuda/src/foundation/tests/sa0160_robust.py'
# 期望：R1-OK / R2-OK / R3-OK / VERDICT: ROBUST-OK（去掉 LD_PRELOAD 跑官方对照——输出应逐字节一致）
```

## 三、环境（2026-12-18）

```
Linux 6.18.58.1-microsoft-standard-WSL2 · Ubuntu 24.04.5 LTS
gcc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0 · nvcc 13.0.88
NVIDIA GeForce RTX 4070 Laptop GPU · 驱动 617.14（KMD）/ UMD 13040 · 8188 MiB
cudart 13.0.96 · /usr/lib/wsl/lib/libcuda.so.1
PyTorch 2.14.1+cu130 · Python 3.12.3 · venv /home/lucy/opencuda-venv-manual（只读）
```

## 四、关键结果

### 4.1 阶段 1：响墙（OQ-28 安全收尾）——验证全过

- **策略**：kernel 启动入口无法真执行时 = stderr 诊断 + `abort()`（nvcc stub 宏
  `(void)` 丢弃返回值——错误码型防护在 stub 路径不响，SA-0159 §2.4 实测静默损坏）；
  模式契约 `OCRT_COMPAT_LAUNCH_MODE` = real（默认）/ wall / legacy801（回归专用）。
- **墙构建验证**（run 20261218-154829）：
  - SA-0159 内存路径 E2E stage 1-9 **仍 IDENTICAL**（内存路径不启动 kernel → 墙不命中）；
  - torch.full 数据验证型探针 = **LOUD-WALL abort**（不再 x0=0.0 静默）；
  - 回归三连 86/224/4 + x159 legacy801 144/0 全绿（SA-0159 契约逐字保留）。

### 4.2 阶段 2：kernel 启动链路径图（OQ-15）——全链在案

观测方法 = 自有 nvcc 产物（`--keep` 生成代码）+ TEST-ONLY obs shim 转发官方
（纯观测）+ 公开头（crt/host_runtime.h、crt/device_functions.h、
**fatbinary_section.h**、cuda.h）。核心事实（详图见理解文档 §2.1）：

1. **注册 blob = `__fatBinC_Wrapper_t`**（公开布局：magic 0x466243B1 + version +
   `data*` + `filename_or_fatbins*`），**不是** fatbin 容器；`data` → 原始容器
   （magic 0xBA55ED50）。torch 实测：475 个 v1（in-binary，fn=NULL，容器 ~472KB/TU）
   + 1 个 v2（libtorch_nvshmem，prelinked——边界，响亮拒绝）。
2. **注册名**：extern "C" = 平名；C++ = **mangled 名**（deviceFun=deviceName）→
   `cuModuleGetFunction` 直接命中（双面实测 =0）。
3. **stub args ABI** = 声明参数（指针→参数值数组，**无隐藏参数**——自有 3/4/2 参 +
   torch fill 槽值逐一吻合：N=4/fill=7.0f/设备指针）；原样转发 = cuLaunchKernel
   kernelParams 布局。
4. **官方 handle 不透明**（GetKernel 返回值与注册 token 无关）——token 仅在
   GetKernel→LaunchKernel 对内不透明，兼容层可自定义（本单 = 注册节点指针）。
5. **torch 注册体量**：476 fatbin / 23718 函数 / 12019 变量（import 即注册）；
   fill = `at::native::vectorized_elementwise_kernel<4,FillFunctor<float>,…>`、
   sum = `at::native::reduce_kernel<512,1,…>`，均走标准 stub 路径（GetKernel 每
   launch 点一次 static 缓存）。
6. **驱动接受面**（E2，自有容器）：cuModuleLoadData / cuModuleLoadFatBinary /
   cuLibraryLoadData 三入口全 =0；公开文档明载 cuModuleLoadData 接受 fatbin →
   **基座零容器解析**（驱动解析）。

### 4.3 阶段 3：真启动引擎——torch 计算路径实测跑通（里程碑）

- **自有三 kernel 差分**（完整注册→stub→launch 链）：compat == 官方**逐字节一致**
  （FILL/SCALE/SMEM 全 OK；E2 段含 mangled 名查找 =0）。
- **torch 计算路径**：`torch.full((4,),7.0)` + `arange(1,9).sum()` + `rand` 经
  compat = **x0=7.0 sum=28.0 arange_sum=36.0**（KERNELS-RUN）≡ 官方对照；
  C 取证 stage-10 = WALL-NOT-HIT kernels-run（墙消失）。
- **健壮性**：50 轮 fill+sum（物化缓存命中）+ 混合 kernel（mul/add/arange）+
  非默认流（借用包装）+ 终态 sync = **ROBUST-OK**（compat ≡ 官方双侧）。
- **失败分类学**：不能执行（引擎边界/物化失败/stale token）= 响亮拒绝；驱动拒绝
  launch = 映射错误码 + sticky（官方失败模型平价）。

### 4.4 全量电池（引擎构建，run 20261218-161229）

| 项 | 结果 |
|----|------|
| 红线自检 | PASS（①-⑥；导出面 = 恰好 106 + soname + 版本节点；0 warning） |
| 回归三连（SA-0157/0158 探针） | 86 / 224 / 4 PASS，0 FAIL |
| x159 legacy801 | 144 PASS / 0 FAIL（SA-0159 门契约逐字保留） |
| x159 默认模式 | LOUD-WALL 确认（新契约：X7 首 launch 门 → 响亮 abort） |
| A1 LD_DEBUG | 官方 cudart 零加载（soname 去重） |
| **E2E A2 vs B** | **IDENTICAL（逐字节）**——stage 1-9 内存路径不回归 |
| **响墙数据验证** | **KERNELS-RUN**（7.0/28.0/36.0 ≡ 官方） |
| **阶段 3 差分** | **IDENTICAL**（自有 kernel compat == 官方） |
| **健壮性（`sa0160_robust.py`，已持久化入电池 `robust_verify` 段）** | **ROBUST-OK（compat ≡ 官方，日志逐字节一致）**——R1 = 50 轮缓存命中（每轮数据断言 + 活张量内存 delta=0）/ R2 = 混合 kernel / R3 = 非默认流 + 有序性（run 20261218-162100） |
| 稳定性 | 确定性重建 md5 相同（a32b0a7f…）；三遍全量电池全绿（160546/161229/162100） |

## 五、迭代史（爱迪生记录，失败也是数据）

1. **阶段 1 墙一次落地**：响墙 + 模式契约 → 墙构建电池全绿（E2E IDENTICAL +
   torch.full LOUD-WALL abort）。
2. **obs v1 段错误**：args dump 直接解引用越界槽（栈垃圾）→ 崩（run2 exit 139）→
   改 `process_vm_readv(self)` 安全读 + 逐槽 fflush（坑④）。
3. **obs v2 名称溢出假象**：shim 名称表 8192 上限 vs torch 23718 注册 → fill/sum
   名称 "(unregistered)"，一度误读「torch 不走 GetKernel」→ 扩表 65536 + 溢出计数
   → 真相 GetKernel ret=0 正常（坑③——观测工具必须报告溢出）。
4. **E2 前置实验清零引擎不确定性**：容器接受面三入口 × 名称双面（平名/mangled）×
   驱动 launch 数据 → 全 0 + DATA-OK → 引擎 v1 一次跑通（坑⑩：快速失败在探针里）。
5. **wrapper 认知修正**：初看 blob hexdump（0x466243B1+指针）与 -fatbin 文件
   （0xBA55ED50）不符 → `nvcc --keep` 生成代码 + 公开 fatbinary_section.h 定案 =
   包装结构 → `data` 指向容器（坑②）。
6. **返工（PM 核验后，诚信缺口收尾）**：交付说明 §四声称的「健壮性 ROBUST-OK」
   原为 scratchpad 一次性探索跑（未入电池、无可复跑脚本——PM 无法复现申报数字）
   → 按 PM 返工单**持久化**：`src/foundation/tests/sa0160_robust.py`（R1 = 50 轮
   缓存命中 + 每轮数据断言 + 活张量内存 delta=0 无泄漏；R2 = 混合 kernel；
   R3 = 非默认流 + 跨流有序性；判词 VERDICT: ROBUST-OK/FAIL；确定性输出）+
   并入 `build_compat160.sh --run` 电池 `robust_verify` 段（compat 与官方对照
   双侧 VERDICT + 日志 diff 为空才判绿）→ 全量电池复跑 **ROBUST-OK 双侧逐字节
   一致**（run 20261218-162100，附录 H 全文）。**教训入档：验证申报的每一个
   数字必须在电池/脚本里有可复跑落点——探索性跑不得进验证矩阵**（诚信纪律：
   PM 独立复跑每个数字）。

## 六、红线自检（任务书 §二）

1. **净室 §2**：官方名/签名/枚举/`__fatBinC_Wrapper_t` 布局 = 公开头转录
   （cuda_runtime_api.h / crt/host_runtime.h / crt/device_functions.h /
   **fatbinary_section.h** / cuda.h）+ 黑盒实测 + **自有 nvcc 产物观测**；
   ❌ 反编译/提取官方二进制/SASS 逆向——零触碰；compat 构建不给 CUDA include
   路径（结构上排除官方头依赖）。
2. **绿地**：零 `src/forward/`、零 `OPENCUDA_FORWARD_*`；compat 源码零 dl*（红线
   自检①-③）；obs shim = TEST-ONLY 例外（任务书明允许）。
3. **不碰系统官方库**（/usr/local/cuda-13.0 只读链接 TEST-ONLY 探针 = 沿前单模式）；
   **不做 venv 文件替换**（LD_PRELOAD，零 venv 改动；venv 只读）。
4. **不改现有核心**：共享源 5 文件的改动全部位于 SA-0160 职责内（SA-0159 代码注释
   自declare 的晋升点：「SA-0160 replaces tokens」「SA-0160 wall」）；SA-0157/0158/0159
   其余逻辑零删改——回归三连 + x159 144/0 为证；ocrt **零改动**（本单零新驱动绑定，
   全部复用 SA-0156 已核服务面）；CMakeLists/carriers/转发层未触碰。
5. **dlsym 纪律**：本单零新 dlsym（compat 侧零 dl*；ocrt 零新增绑定）。
6. **GPU 串行**：每次跑测前 nvidia-smi 确认（ComfyUI ~2.6GB 常驻为预期）。

## 七、边界与 SA-0161 输入（诚实清单）

**本单覆盖**：stub 路径（`__cudaLaunchKernel`）+ 公开 `cudaLaunchKernel` 的真启动
（v1 包装 in-binary/离线文件）；实测面 = torch fill/sum/arange/rand + 自有三 kernel。

**响亮拒绝边界**（未覆盖面——绝不静默）：ExC/Coop launch（OQ-35）/ v2 包装
（OQ-31，nvshmem）/ 物化失败 / stale token / init 失败。

**门控边界**（801 可见失败，非静默）：symbol/global 族（OQ-32——torch 实测未触，
Philox 按参数传递）/ graph/capture/mempool/IPC/peer/HostFunc/2DAsync（SA-0161+）。

**性能边界**：launch 注册表线性查找 O(n)（torch n=23718）+ 互斥串行——功能正确
（50 轮实测），重负载需哈希/句柄表（OQ-33）。

**未测轴**：LTO 镜像 / 多卡 / module 卸载生命周期（OQ-34）/ stale token 官方行为
（UB 契约）/ CUDA graphs kernel node（SA-0161+）。

**SA-0161 建议**（详单见理解文档附录 A）：① 分配器后端（VMM 探测面 = torch 分配器
真实路径）；② symbol/global 族晋升（注册表簿记已在）；③ ExC/Coop（config 转录 +
cuLaunchKernelEx）；④ func/occupancy 族（物化句柄已在）；⑤ 性能哈希化；⑥ v2 包装
决策（黑盒观测或维持拒绝）；⑦ graph kernel node（依赖本单引擎）。

---

**诚信声明**：本报告全部数字来自本会话实跑（终态日志 `$HOME/ocrt-compat-build/logs/
20261218-162100/`——含 robust_verify 段；此前 `20261218-154829/`（墙）+ `160546/`
+ `161229/`（引擎）；探索日志 `$HOME/sa0160-work/`）；产物 md5 见上（确定性重建
多遍相同）。**返工说明**：原 §四「健壮性」行为探索性一次性跑（不可复现——PM 返工
单指出）→ 已持久化为 `src/foundation/tests/sa0160_robust.py` + 电池 `robust_verify`
段（§五第 6 条），本报告的健壮性数字现对应可复跑测试（附录 H 全文）。PM 可独立
复跑核验（§二）。未伪造、未注水；失败迭代如实记录（§五）。未 commit/push（落盘权
在 PM）。

## 附录：关键全文日志（短日志全文；长日志 = 日志目录全文）

**A. 响墙数据验证 · compat（wall_compat.log，引擎构建——全文）**：

```
WALL-PROBE-START
WALL-PROBE-DATA x0=7.0 sum=28.0 arange_sum=36.0
VERDICT: KERNELS-RUN
```

**B. 响墙数据验证 · 官方对照（wall_official.log——全文）**：

```
WALL-PROBE-START
WALL-PROBE-DATA x0=7.0 sum=28.0 arange_sum=36.0
VERDICT: KERNELS-RUN
```

（两侧判词与数据逐字相同 = 计算路径 parity。）

**C. 阶段 1 墙构建的响墙 abort 现场（wall_compat.log，run 154829——全文）**：

```
WALL-PROBE-START
[ocrt-compat] LOUD-WALL: kernel launch REFUSED (no silent data corruption)
[ocrt-compat]   entry point : __cudaLaunchKernel
[ocrt-compat]   detail      : kernel materialization not implemented in this build (SA-0160 stage-1 wall)
[ocrt-compat] Why: the nvcc launch-stub macro discards the launch
[ocrt-compat] return value ((void) cast, crt/host_runtime.h), so an
[ocrt-compat] error return on this path would be SILENT — the kernel
[ocrt-compat] would not run and downstream data would be corrupt.
[ocrt-compat] Failing loudly instead (abort). Escape hatch:
[ocrt-compat] OCRT_COMPAT_LAUNCH_MODE=legacy801 reinstates the silent
[ocrt-compat] 801 gate (NOT recommended — OQ-28 data-corruption risk).
```

（对照 SA-0159 同输入的静默损坏：`x0=0.0 sum=0.0` 无告警——本单后该路径要么
正确数据（A）要么响亮 abort（C），静默 0.0 不再可能。）

**D. 阶段 3 自有 kernel 差分（stage3_compat.log 关键行——全文摘录）**：

```
E2 cuModuleLoadData=0
E2 cuModuleGetFunction(e1_fill)=0
E2 cuModuleGetFunction(mangled _Z8e1_scalePfPKfif)=0
E2 cuModuleLoadFatBinary=0
E2 cuLibraryLoadData=0
E2 cuLibraryGetKernel(e1_fill)=0
E2 cuKernelGetFunction=0
E2 cuLaunchKernel=0
E2 VERDICT: DATA-OK (all 1024 floats == 7.0)
R FILL OK (all==7.0)
R SCALE OK (out==in*2)
R SMEM OK (out==1.5i+0.5)
SA0160-LAUNCH-PATH-DONE
```

stage3_diff.txt = diff 输出为空 + 判词行「stage3 differential: IDENTICAL (own kernels:
compat == official)」（official ≡ compat 逐字节）。

**E. E2E stage-10 取证（e2e_C_wall_probe.log 尾部——引擎构建）**：

```
[stage 10] kernel wall probe (env-gated, forensic only)
WALL-NOT-HIT kernels-run x0=7.0 sum=28.0
E2E-DONE
```

**F. 全量电池汇总（build_compat160.sh --run，终态 run 162100——汇总行全文）**：

```
PASS=86  FAIL=0            (compat_mem_probe_regression)
== ext probe: 224 PASS / 0 FAIL ==
== mt probe: 4 PASS / 0 FAIL ==
x159 probe: 144 PASS / 0 FAIL          (legacy801 模式)
x159 default-mode: LOUD-WALL observed (new contract confirmed)
A1 EVIDENCE: no official cudart path in LD_DEBUG log (soname dedup confirmed)
E2E DIFF: IDENTICAL (byte-for-byte)
wall compat: KERNELS-RUN (real launch produced correct data — OQ-28 resolved by execution)
stage3 differential: IDENTICAL (own kernels: compat == official)
robust: ROBUST-OK on both sides, logs byte-identical
```

全量逐行日志（含每条 PASS）：`$HOME/ocrt-compat-build/logs/20261218-162100/`
（终态电池，含 robust_verify 段）；此前 run：`20261218-154829/`（墙构建）、
`20261218-160546/`、`20261218-161229/`（引擎电池 ×2）；探索日志：
`$HOME/sa0160-work/`（run1_official / run2_obs / run3_compat / run4_torch_obs /
wall_* / stage3_*）。

**G. 产物 md5（artifacts160.md5——全文；终态 run 162100 复核相同）**：

```
a32b0a7f5f284fb3ee950ca872701dbc  /home/lucy/ocrt-compat-build/libocrt_compat.so
cc0bcbcf25721084977e2f75ae2a2f5e  /home/lucy/ocrt-compat-build/ocrt_compat_mem_probe
38a9cf4fa0d24ad022663bc6a862e78e  /home/lucy/ocrt-compat-build/ocrt_compat_ext_probe
a078ed5b44e8b036486ab4e9d8bb7f8a  /home/lucy/ocrt-compat-build/ocrt_compat_mt_probe
30d66f8044dcadbd1cd5e73ea18273f5  /home/lucy/ocrt-compat-build/ocrt_compat_x159_probe
```

**H. 健壮性测试日志（robust_compat.log ≡ robust_official.log，全文——双侧逐字节一致；返工持久化后 run 162100）**：

```
R1-OK 50 rounds cache-hit: data correct every iter, alloc delta=0
R2-OK mixed kernels (fill/mul/add/arange/reduce) correct
R3-OK non-default stream launch + cross-stream ordering correct
VERDICT: ROBUST-OK
```

robust_diff.txt = 「robust: ROBUST-OK on both sides, logs byte-identical」
（电池 `robust_verify` 段判绿条件 = 双侧 VERDICT: ROBUST-OK + 日志 diff 为空）。
单点复跑：`$VENV_PY src/foundation/tests/sa0160_robust.py`（LD_PRELOAD 可选；
官方对照无需 preload——两侧输出应逐字节一致）。