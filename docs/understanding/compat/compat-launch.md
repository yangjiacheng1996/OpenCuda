# docs/understanding/compat/compat-launch.md

> **族**：独立基座兼容层（compat）· kernel 启动链 / 响墙。**状态**：SA-0160 首稿（2026-12-18）。
> 前置 = `pytorch-mem-e2e.md`（SA-0159：§2.4 静默墙取证 + §2.5 行为矩阵 + 附录 A 建议）+
> `module-launch.md`（SA-0156：ocrt module/launch 服务 + 跨 API launch 逐位相等）。
> 六段式（目标边界 / 黑盒模型 / 差分验证记录 / 开放问题 / 坑 / 来源），每条结论标来源。
> PM 策展；SA 经 PM 提交发现。**附录 A = SA-0161（分配器后端/VMM + 完整计算路径）建议**。

---

## 1. 目标边界

**本单（SA-0160 / T-foundation-compat-launch）= 计算路径攻坚**：SA-0159 里程碑
（内存路径 E2E 逐字节一致）暴露的 **OQ-28 静默墙**安全收尾 + **OQ-15 kernel 启动链**
路径图 + **最简真启动证明**。三阶段全部达成：

- **阶段 1（响墙，OQ-28）**：kernel 启动入口（`__cudaLaunchKernel` / `cudaLaunchKernel` /
  `cudaLaunchKernelExC` / `cudaLaunchCooperativeKernel`）在无法真执行时**进程级响亮失败**
  （stderr 诊断 + abort），绝不静默跳过——nvcc stub 宏 `(void)` 丢弃返回值意味着
  「返回错误码」型防护在 stub 路径**不响**（SA-0159 §2.4 实测：torch.full → x0=0.0
  静默损坏）。模式契约（env `OCRT_COMPAT_LAUNCH_MODE`）：默认 `real`（真启动优先，
  未覆盖响亮拒绝）/ `wall`（全响亮拒绝，取证）/ `legacy801`（SA-0159 原门行为，
  仅供回归——重新引入已文档化的静默损坏风险）。**验证**：响墙构建下 SA-0159 内存路径
  E2E stage 1-9 仍逐字节一致（内存路径不启动 kernel → 墙不命中）；torch.full 数据
  验证型探针 = LOUD-WALL abort（不再 x0=0.0）。
- **阶段 2（路径图，OQ-15）**：kernel 注册→handle→启动全链第一手路径图（§2.1-2.3）：
  nvcc fatbin 容器（magic 0xBA55ED50）/ `__fatBinC_Wrapper_t` 注册包装（公开
  fatbinary_section.h，magic 0x466243B1）/ 注册名（extern "C"=平名，C++=mangled）/
  stub args ABI（=声明参数，无隐藏参数）/ torch 注册体量（476 fatbin、23718 函数、
  12019 变量）/ v2 包装（nvshmem 设备链接，边界）。
- **阶段 3（真启动，最简证明）**：注册物化引擎（compat_launch.c）：
  wrapper → `wrapper->data`（原始 fatbin 容器）→ `ocrtModuleLoadData`（公开文档：
  cuModuleLoadData 接受 cubin **或 fatbin**——驱动解析容器，基座零容器解析）→
  `ocrtGetFunction(device_name)` → `ocrtLaunchKernel`（args 原样转发，stream 借用
  包装）。**验证**：自有三 kernel（extern "C" fill / C++ mangled scale / 动态 smem）
  经完整 stub 链 compat == 官方**逐字节一致**；**torch 计算路径实测跑通**：
  torch.full(7.0)/arange.sum()/rand 等 = 正确数据（x0=7.0 sum=28.0 arange_sum=36.0），
  与官方对照一致；50 轮重复 launch + 混合 kernel + 非默认流 = ROBUST-OK。

**不做**（bounded，后续单）：`cudaLaunchKernelExC` / `cudaLaunchCooperativeKernel`
真启动（config 结构转录 + 语义 = SA-0161，当前响亮拒绝）；v2 包装（prelinked 数组
= 设备链接时代，布局不在公开头，SA-0161 决策）；symbol/global 族
（cudaGetSymbolAddress/cudaMemcpyToSymbol/cudaGetGlobalSymbol——仍 801 门，SA-0161）；
graph/capture 族（kernel node 启动依赖本单引擎，SA-0161+）；全 torch kernel 面
（本单 = 最简证明：fill/sum/arange/rand + 自有三 kernel）；性能优化（注册表线性
查找 → 哈希/句柄表，SA-0161）；module/function 卸载生命周期（进程期缓存不卸载）；
LTO 镜像轴（未观测到，未测）；多卡。

**红线遵守**（任务书 §二）：净室 §2（官方名/签名/枚举/`__fatBinC_Wrapper_t` 布局 =
公开头转录——cuda_runtime_api.h / crt/host_runtime.h / crt/device_functions.h /
**fatbinary_section.h** + 黑盒实测 + **自有 nvcc 产物观测**；❌ 反编译/提取官方二进制）；
绿地（零 forward/OPENCUDA_FORWARD；compat 零 dl*——驱动接入唯一经 ocrt；obs shim =
TEST-ONLY 例外）；venv 只读；系统官方库不碰（TEST-ONLY 探针只读链接）；dlsym 纪律
（本单零新驱动绑定——ocrt 服务全部复用 SA-0156 已核面）；不自行 commit/push；
GPU 跑前 nvidia-smi 确认空闲。

---

## 2. 黑盒模型

### 2.1 kernel 启动链路径图（OQ-15 核心观测成果）

```
[编译期] nvcc（每 device TU 产出三件）：
  .nv_fatbin 节          — 原始 fatbin 容器（magic 0xBA55ED50, version 1,
                           header 16B + 镜像区；含 per-arch cubin/PTX）
  .nvFatBinSegment 节    — __fatBinC_Wrapper_t 数组（PUBLIC fatbinary_section.h：
                           {int magic=0x466243B1; int version;
                            const unsigned long long *data;
                            void *filename_or_fatbins;}）
                           v1: data→内嵌容器（in-binary 模式，fn=NULL）
                               或 fn→离线 fatbin 文件名
                           v2: prelinked 数组（设备链接时代；torch 仅 nvshmem 1 个）
  stub 代码（.cudafe1.stub.c 生成）：
                           __device_stub__<mangled>(args...):
                             __cudaLaunchPrologue(N)          // void* __args_arr[N]
                             __cudaSetupArgSimple(par_i)×N    // __args_arr[i]=&par_i
                             __cudaLaunch((char*)公开符号地址, 0)
                           公开符号 e1_fill(...) { __device_stub__e1_fill(...); }
                           __sti____cudaRegisterAll __attribute__((constructor))
  注意：无 kernel 的 TU（如 probe main）也产出 v1 包装注册（空镜像——实测存在）

[加载期] ELF 构造器（dlopen 时）：
  __cudaRegisterFatBinary(&__fatDeviceText)   // 参数 = wrapper 指针（非容器！）
    → __cudaRegisterFunction(token, 公开符号地址, deviceName, deviceName, -1, 0…) ×N
         deviceName：extern "C" = 平名；C++ = mangled 名（两者 deviceFun=deviceName）
    → __cudaRegisterFatBinaryEnd(token)
    → atexit(__cudaUnregisterFatBinary)
  官方惰性加载语义 = 宿主侧簿记（SA-0159 已证：物化推迟）。

[启动期] <<<>>> 语法（或 C10 显式启动）：
  __cudaPushCallConfiguration(grid, block, smem, stream)   // per-thread TLS 栈
  → 公开符号 → __device_stub__ → args 数组（指针→参数值）
  → __cudaGetKernel(&handle, 公开符号地址)   // 每 launch 点仅一次（static 缓存）
  → __cudaPopCallConfiguration
  → (void)__cudaLaunchKernel(handle, grid, block, args, smem, stream)
       ↑↑↑ (void) 强转 = OQ-28 静默墙的确切位置（crt/host_runtime.h:140/142 公开宏）
  官方 handle = 内部不透明值（实测 0x2cdf57a0 量级——与注册 token 0x323e.... 无关；
  token 仅在 GetKernel→LaunchKernel 对内不透明，实现可自定义——compat 用注册节点指针）。

[物化——本单引擎（compat_launch.c）]
  token → 注册节点（compat_reg.c 访问器）→ wrapper 解析（公开布局）：
    v1 + fn==NULL：image = wrapper->data（内嵌容器，.rodata 进程期有效）
    v1 + fn!=NULL：读离线文件 → image（缓冲入物化表，进程期持有——驱动可惰性引用）
    v2：不支持 → 响亮拒绝（SA-0161 边界）
  → ocrtModuleLoadData(image)   // = 驱动 cuModuleLoadData；公开文档：镜像
       「may be a cubin or fatbin as output by nvcc」——驱动解析容器（E2 实测 DATA-OK）
  → ocrtGetFunction(module, device_name)   // 平名/mangled 名均直接命中（E2 实测 =0）
  → ocrtLaunchKernel(func, grid, block, smem, stream, args, NULL)
       args 原样转发 = cuLaunchKernel kernelParams 布局（§2.3 实测）；
       cudaStream_t IS 驱动 CUstream（OQ-9）→ 借用包装（compat_stream.c 同款）。
```

**确定面**（全部实测/公开头在案）：上图全链。
**不确定面**：v2 包装内部布局（公开头仅注释）；LTO 镜像轴（未观测）；官方 handle
内部结构（不透明，无需）；`__cudaRegisterLinkedBinary` 路径（torch 106 闭包不引用）。

### 2.2 fatbin 容器与包装（观测转录）

- **容器**（`nvcc -fatbin` 产物 ≡ 节内 `fatbinData` ≡ `wrapper->data` 目标，md5 相同）：
  头 16B = magic u32(0xBA55ED50) + version u16(1) + headerSize u16(0x10) + fatSize u32；
  随后镜像条目（自有产物观测：kind/version/size/offset 字段 + ELF 镜像体 `\x7fELF`
  + `.nv.info`/`.rel.nv_fatbin` 等节名字符串可见）。**基座不解析容器**（驱动解析——
  公开文档 + E2 实测）。
- **包装**（`__cudaRegisterFatBinary` 的实参指向它——**不是容器**）：magic 0x466243B1
  + version + data* + fn*。torch 实测：475 个 v1（data→容器，fn=NULL，容器 ~0x76128=
  483,624B 量级/TU）+ 1 个 v2（libtorch_nvshmem，data+fn 均非 NULL）。
- **空注册存在**：无 kernel TU 的 v1 包装（probe main 实测——物化引擎零函数记录
  天然不物化，无 launch 可引用它）。

### 2.3 启动参数 ABI（实测）

- stub `__args_arr[i] = &par_i`（指针→参数值，栈上连续/紧凑布局）；**数组无终止符**，
  声明数之外 = 栈残留（obs dump 实测：不可读/垃圾值——观测工具必须安全读，坑⑥）。
- **无隐藏参数**（自有 kernel 3/4/2 参 + torch fill 全实测：args 槽位数 = 声明参数数；
  torch fill 槽值逐一吻合：N=4(0x400)、fill=7.0f(0x40e00000)、设备指针 0x707a00000 域）。
- 原样转发 = cuLaunchKernel kernelParams 布局（E2 + 差分双证）。

### 2.4 官方行为矩阵增补（黑盒转录，2026-12-18）

| 轴 | 官方行为（实测） |
|----|------------------|
| `__cudaGetKernel`（已注册 stub） | ret=0 + 内部 handle（torch fill/sum stub 实测；每 launch 点一次，static 缓存） |
| torch 注册体量（import 即注册） | 476 fatbin（475 v1 + 1 v2）/ 23718 REG-FUNC / 12019 REG-VAR |
| torch.full 启动 | `__cudaLaunchKernel`，grid=(1,1,1) block=(128,1,1)（fill）；reduce_kernel grid=(1,1,1) block=(4,1,1)（sum）；stream=NULL（legacy） |
| torch.rand（设备全局轴） | **跑通**（Philox 状态按参数传递，未触 symbol/global 门） |
| 驱动镜像接受面（E2，自有容器） | cuModuleLoadData=0 / cuModuleLoadFatBinary=0 / cuLibraryLoadData=0 全接受；cuModuleGetFunction 平名=0 + mangled 名=0；cuLibraryGetKernel+cuKernelGetFunction=0；驱动 launch 数据正确 |
| 包装版本分布（torch） | v1 ×475（in-binary，fn=NULL）+ v2 ×1（nvshmem） |

### 2.5 响墙策略 + 模式契约（本单设计）

- **响亮拒绝**（默认 real 模式下未覆盖路径）：stderr 诊断（入口/detail/原因/逃生舱）
  + `abort()`。理由：stub 路径丢返回值 → 错误码型防护无效；静默数据损坏 > 进程崩溃。
- **失败分类学**（有意区分）：「不能执行」（引擎边界/物化失败/token 不可解析）→ 响亮
  拒绝；「驱动拒绝 launch」（真启动尝试失败）→ 映射错误码返回 + 入 sticky（官方失败
  模型平价：受检消费方见码，stub 路径消费方经 cudaGetLastError 见）。
- **legacy801 逃生舱**：SA-0159 原门行为逐字保留（x159 X7 回归契约）——重新引入
  静默损坏风险，仅限回归/取证。
- **非 launch 门不变**：cudaLaunchHostFunc（非 kernel，宿主回调）+ graph/capture/
  mempool/IPC/peer 族仍 801 门（SA-0161+ 边界）。

---

## 3. 差分验证记录

**环境**（2026-12-18，与前六单同机）：WSL2 Ubuntu-24.04.5（kernel 6.18.58.1）·
RTX 4070 Laptop（sm_89，8188 MiB）· 驱动 617.14（UMD 13040）· cudart 13.0.96 ·
gcc 13.3.0 · nvcc 13.0.88 · **PyTorch 2.14.1+cu130**（venv 只读）。
**复跑**：`bash src/foundation/compat/build_compat160.sh --run`（跑前 nvidia-smi；
日志 `$HOME/ocrt-compat-build/logs/`；阶段 2 探索脚本 `$HOME/sa0160-work/`）。

| 套件 | 结果 | 覆盖 |
|------|------|------|
| 红线自检 | **PASS** | ①-③ 源级（无 forward/官方头/dl*，含 compat_launch.c）④ 零 CUDA NEEDED ⑤ **导出面 = 恰好 106**（map 未动）+ soname + 版本节点 ⑥ ocrt 零 cudart 引用；0 warning |
| SA-0157/0158 回归三连 | **86 / 224 / 4 PASS，0 FAIL** | 内存/扩展/线程模型无破坏（launch 符号不在其面） |
| x159 探针（legacy801 模式） | **144 PASS / 0 FAIL** | SA-0159 门契约逐字保留（X7 全门 801 + sticky 净） |
| x159 探针（默认模式） | **LOUD-WALL 确认** | 新契约：X7 首 launch 门命中 → 响亮 abort（非静默 801） |
| **阶段 1 响墙验证**（墙构建，run 154829） | **E2E IDENTICAL + torch.full LOUD-WALL abort** | 内存路径 stage 1-9 逐字节一致（墙不命中）；数据验证型探针 = abort（不再 x0=0.0 静默） |
| **E2E（引擎构建，run 160546）** | **A2 ≡ B 逐字节一致** | stage 1-9 内存路径不回归；A1 = 官方 cudart 零加载 |
| **响墙数据验证（引擎）** | **KERNELS-RUN** | torch.full(7.0)/arange.sum() compat = 7.0/28.0/36.0 ≡ 官方对照 |
| **阶段 3 自有 kernel 差分** | **IDENTICAL（逐字节）** | extern "C" fill / C++ mangled scale / 动态 smem——完整注册→stub→launch 链 compat == 官方 |
| E2 驱动接受面 | **全 0 + DATA-OK** | 容器三入口（LoadData/LoadFatBinary/LibraryLoadData）× 名称双面（平名/mangled）× 驱动 launch 数据正确 |
| C 取证（stage-10） | **WALL-NOT-HIT kernels-run** | 引擎下 stage-10 探针 = 真跑（墙消失） |
| 健壮性（`sa0160_robust.py`，**已持久化**——PM 返工） | **ROBUST-OK（compat ≡ 官方，日志逐字节一致）** | R1 = 50 轮缓存命中压力（每轮数据断言 + 活张量内存 delta=0 无泄漏——探针实证 allocated 回基线）；R2 = 混合 kernel（fill/mul/add/arange/reduce，多 fatbin 记录物化）；R3 = 非默认流（借用包装）+ 跨流有序性。**已并入 `build_compat160.sh --run` 电池 `robust_verify` 段**（双侧 VERDICT: ROBUST-OK + 日志 diff 为空才绿）；单点复跑 = `$VENV_PY src/foundation/tests/sa0160_robust.py`（LD_PRELOAD 可选） |
| 稳定性 | 两遍全量复跑（阶段 1 墙 + 阶段 3 引擎）各自全绿 | — |

**产物 md5**（`$HOME/ocrt-compat-build/artifacts160.md5`，引擎构建）：
`libocrt_compat.so` = `a32b0a7f5f284fb3ee950ca872701dbc` ·
探针 md5 = SA-0159 记录（源未动，重建相同：mem `cc0bcbc…` / ext `38a9cf4…` /
mt `a078ed5…` / x159 `30d66f8…`）。
**日志**：`$HOME/ocrt-compat-build/logs/20261218-154829/`（阶段 1 墙构建）+
`20261218-160546/`、`20261218-161229/`（阶段 3 引擎全量电池 ×2——注释级编辑后
确定性重建 md5 相同）+ `20261218-162100/`（**返工后终态电池：含 robust_verify
段**）。阶段 1 构建的 .so md5 未单独留存
（被引擎构建覆写——其验证结论已被阶段 3 电池的 x159 双模式 + E2E + 响墙验证
完整覆盖；墙行为可经 `OCRT_COMPAT_LAUNCH_MODE=wall` 在引擎构建上复现）。

**迭代史**（爱迪生记录，失败也是数据）：
- **run 1（阶段 1 墙）**：响墙实现 → 回归全绿 + x159 legacy801 144/0 + E2E IDENTICAL
  + torch.full LOUD-WALL abort（OQ-28 闭环）。
- **obs v1**：args dump 直接解引用 → 段错误（数组越界槽 = 栈垃圾）→ 改
  process_vm_readv(self) 安全读（坑⑥）。
- **obs v2**：名称表 8192 上限 → torch 23718 注册溢出 → fill/sum 名称显示
  "(unregistered)"，一度误读「torch 不走 GetKernel」→ 扩表 65536 + 溢出计数 →
  真相：GetKernel ret=0 正常调用（坑⑤）。
- **阶段 3 引擎 v1**：物化链一次跑通（自有 kernel 差分 IDENTICAL + torch
  KERNELS-RUN + 健壮性 OK）——E2 前置实验（容器接受面/名称双面/无隐藏参数）
  把不确定性在写引擎前清零。
- **返工（PM 核验后，2026-12-18）**：健壮性测试原为 scratchpad 一次性探索跑
  （`$HOME/sa0160-work/` 外临时脚本，未入电池——PM 无法复现申报数字）→ 按 PM
  返工单**持久化**为 `src/foundation/tests/sa0160_robust.py` + 并入
  `build_compat160.sh --run` 电池 `robust_verify` 段（双侧 VERDICT + 日志 diff
  判绿）→ 全量电池复跑 ROBUST-OK（run 20261218-162100）。**教训入档：验证申报
  的每一个数字必须在电池/脚本里有可复跑落点——探索性跑不进验证矩阵**（诚信纪律）。

---

## 4. 开放问题

- **OQ-28（已解，本单）**：静默墙 → 响墙策略（默认响亮拒绝 + 真启动覆盖路径走真
  执行）+ 真启动引擎。torch fill/sum/arange/rand 实测正确数据。SA-0159 的
  「若 SA-0160 排期前有人用本构建跑计算 = 静默错数据风险」随之关闭（README 警示
  仍保留：未覆盖面 = 响亮拒绝，非静默）。
- **OQ-15（核心已解，余面后续）**：kernel 启动链路径图全链在案（§2.1）+ 最简真
  启动 WORKS。**余面**：全 torch kernel 面（本单 = fill/sum/arange/rand + 自有三
  kernel）；LTO 镜像轴（未观测未测）；graph kernel node（SA-0161+）；v2 包装
  （OQ-31）。
- **OQ-31（新）**：v2 包装（prelinked 数组，设备链接时代）——布局不在公开头
  （仅注释）；torch 仅 libtorch_nvshmem 1 个 v2 注册（单卡 torch.full/sum/rand
  不触）。当前 = 响亮拒绝边界。SA-0161 决策：若需 nvshmem/设备链接路径，布局
  只能经官方行为黑盒观测（不猜）。
- **OQ-32（新）**：symbol/global 族（cudaGetSymbolAddress / cudaMemcpyToSymbol /
  cudaGetGlobalSymbol*）仍 801 门。本单实测 torch 路径未触（torch.rand 的 Philox
  状态按参数传递）；触达方（设备全局写入的框架代码）= 801 可见失败（非静默）。
  SA-0161 候选（注册表已有 __cudaRegisterVar 簿记）。
- **OQ-33（新）**：launch 性能——每次 launch 注册表线性查找（O(n)，torch n=23718）
  + g_reg_mtx 串行化。实测功能正确（fill/sum/rand/50 轮），重负载需哈希/句柄表
  （SA-0161 优化项；官方 handle 表结构不透明，无需对齐）。
- **OQ-34（新）**：module/function 生命周期——物化缓存进程期不卸载（无 unload 路径）；
  `__cudaUnregisterFatBinary`（atexit）不失效化物化条目；stale token（注销后再
  launch）= 注册表查找 miss → 响亮拒绝（官方对 stale token 的行为未测——UB 契约）。
- **OQ-35（新）**：ExC/Coop launch = 响亮拒绝边界（cudaLaunchConfig_t 转录 +
  协作启动语义 = SA-0161）；cudaLaunchHostFunc 保持 801 门（非 kernel；驱动
  cuLaunchHostFunc 已实核存在，SA-0161 晋升候选）。
- **OQ-29（沿 SA-0159，部分更新）**：非 launch 门不入 sticky 的决策不变；launch
  族现行走响墙/真启动策略（不再适用）。
- **OQ-30 / OQ-25 / OQ-26 / OQ-27 / managed 轴 / UB 轴 / linalg 面 /
  `__cudaInitModule` / OQ-17 / OQ-16 / OQ-23 / OQ-1 / OQ-6（沿前单，不变）**。

---

## 5. 坑（最贵的知识）

1. **丢返回值的路径上，错误码型防护无效**：nvcc stub `(void)` 强转 = OQ-28 的根因。
   「返回 801」只在受检路径响亮；安全收尾必须进程级（abort）。推论：**防护机制必须
   匹配消费方的错误处理现实**（沿 SA-0159 坑⑦，本单升级为设计原则）。
2. **注册 blob ≠ fatbin 容器**：`__cudaRegisterFatBinary` 实参 = `__fatBinC_Wrapper_t`
   （magic 0x466243B1），`->data` 才是容器（0xBA55ED50）。直接 hexdump blob 当容器
   会被 magic 差异迷惑；物化 = 解包装（公开头布局）→ data → 驱动加载。
3. **观测表容量必须覆盖目标负载**：shim 名称表 8192 上限 vs torch 23718 注册 →
   溢出后名称全 "(unregistered)"，差点误读成「torch 不走 GetKernel 路径」的
   重大假象。**观测工具必须报告溢出**（本单已加溢出计数）。
4. **无终止符数组的越界观测会段错误**：stub args 数组声明数之外 = 栈垃圾，直接
   解引用 = 崩溃（obs v1 实踩）。安全读 = process_vm_readv(self)（不可读返回错误
   而非 fault）+ 逐槽 fflush。
5. **C++ kernel 注册名 = mangled 名**（deviceFun=deviceName=mangled）→
   cuModuleGetFunction 直接命中；extern "C" = 平名。名称双面都实测，物化引擎
   无需名称变换。
6. **空 fatbin 注册存在**：无 kernel 的 TU 也走 v1 包装注册（probe main 实测）。
   引擎必须容忍零函数记录（实际不物化——无 launch 引用）。
7. **v2 包装出现在真实负载里**（libtorch_nvshmem）：布局不在公开头 → 不猜，
   响亮拒绝 + 边界入档（净室纪律在「不确定面」的正确应用：宁拒勿猜）。
8. **官方 handle 不透明且与注册 token 无关**：GetKernel 返回内部值（0x2cdf....），
   注册返回另一族值（0x323e....）——token 只在 GetKernel→LaunchKernel 对内
   不透明，兼容层可自定义实现（本单 = 注册节点指针），无对齐义务。
9. **PowerShell 吃内联 Python/`$` 变量（坑④家族 ×3 复发）**：`wsl -- bash -lc "...$HOME..."`
   被 PowerShell 展开、内联 python -c 引号被吃 → 一律脚本文件化（本单全部实验
   走 scratchpad 脚本）。
10. **前置实验把引擎的不确定性清零再写代码**：E2（容器接受面三入口 × 名称双面 ×
    驱动 launch 数据）+ obs（wrapper 布局/args ABI/torch 体量）先行 → 引擎 v1
    一次跑通。爱迪生精神 = 快速失败在探针里，不是失败在产品代码里。

---

## 6. 来源

| 结论 | 来源 |
|------|------|
| 启动宏链 + (void) 丢弃 + 注册宏模式 | 公开头 `/usr/local/cuda-13.0/include/crt/host_runtime.h:66-145,189-256`（__cudaRegisterBinary/__cudaLaunch/__cudaLaunchPrologue/__cudaSetupArgSimple）+ `crt/device_functions.h:2924-2967`（__cudaGetKernel/__cudaLaunchKernel/_ptsz/__cudaLaunchKernel_helper） |
| `__fatBinC_Wrapper_t` 布局 + FATBINC_MAGIC/VERSION/LINK_VERSION | 公开头 `/usr/local/cuda-13.0/include/fatbinary_section.h:25-35`（FATBINC_MAGIC 0x466243B1 / v1 filename 语义 / v2 prelinked 数组语义） |
| cuModuleLoadData 接受 fatbin 容器 | 公开头 `cuda.h:7365` 区（"The image may be a cubin or fatbin as output by nvcc"）+ E2 实测（DATA-OK） |
| cuModuleLoadFatBinary / cuLibraryLoadData / cuLibraryGetKernel / cuKernelGetFunction 声明 | 公开头 cuda.h:7447 / 7938 / 8048（+ cuKernelGetFunction \sa 链）；WSL 驱动 nm 实核导出 |
| 注册 blob = wrapper（非容器）+ data→容器 + args ABI + 无隐藏参数 + 名称双面 | 自有 nvcc 产物观测（`nvcc --keep`：.fatbin.c 的 asm fatbinData + __fatDeviceText 定义；.cudafe1.stub.c 的 stub 生成）+ obs shim 实测（run2_obs.log：wrapper v1 data→50ed55ba…；e1_fill 3 槽 = N=0x400/fill=0x40e00000/ptr） |
| torch 注册体量 / v2 nvshmem / fill+sum kernel 名 + 启动配置 / rand 跑通 | obs shim over 官方 runtime（run4_torch_obs.log：476 fatbin = 475 v1 + 1 v2；23718 REG-FUNC；12019 REG-VAR；fill=_ZN2at6native29vectorized_elementwise_kernel…FillFunctorIf… grid=(1,1,1) block=(128,1,1)；sum=_ZN2at6native13reduce_kernelILi512E… block=(4,1,1)）+ torch_rand_boundary.py 实测 |
| 响墙 + 真启动全部验证数字 | `build_compat160.sh --run` 两遍（logs 20261218-154829 墙 / 160546 引擎）+ torch_wall_data_verify.py + sa0160_launch_path 差分 + torch_robust160 脚本 |
| 官方行为矩阵增补（§2.4） | TEST-ONLY obs shim（转发官方 = 纯观测）+ E2 探针（dlopen libcuda 直连，TEST-ONLY 例外） |

> 净室声明：以上全部来自**公开头文件声明与文档注释（含 fatbinary_section.h 的
> 包装结构）、公开文档语义、black-box 实测、自有 nvcc 工具链产物观测**。未反编译、
> 未提取官方二进制、未读官方实现。compat 构建不给 CUDA include 路径（结构上排除
> 官方头依赖）；对照官方仅经 TEST-ONLY 探针/obs shim；PyTorch venv 仅只读；系统
> 官方库目录未触碰；ocrt 零新增驱动绑定（复用 SA-0156 已核面）。

---

## 附录 A：SA-0161（分配器后端/VMM + 完整计算路径）建议——还差什么（诚实清单）

**本单已备**：
- 启动链全链路径图（§2.1）+ 物化引擎（wrapper→容器→驱动→handle→launch）实测 WORKS；
- 响墙策略 + 模式契约（未覆盖面响亮拒绝——SA-0161 每晋升一族，墙自动收窄）；
- 注册簿记表（476 fatbin / 23718 函数 / 12019 变量在案）+ token 机制（函数节点）；
- ocrt launch 服务（SA-0156）+ 本单差分范式（自有 kernel 逐字节 + torch 数据验证）；
- entrypoint 35 查询捕获（SA-0159）= VMM/分配器探测面输入。

**SA-0161 步骤建议**（按依赖序）：
1. **分配器后端**（torch 2.14 分配器经 cudaGetDriverEntryPointByVersion 探测 VMM 族）：
   compat 晋升 cudaMallocAsync/FreeAsync/mempool 族（9 门）——驱动 cuMemAsync* 族
   存在性需 nm 实核；torch 的优雅降级已观测（801 → 默认分配器）。
2. **symbol/global 族**（OQ-32）：注册表已有 __cudaRegisterVar 簿记 → cudaGetSymbolAddress/
   cudaMemcpyToSymbol 可物化（模块全局 = cuModuleGetGlobal——ocrt 纯追加）。
3. **ExC/Coop launch**（OQ-35）：cudaLaunchConfig_t 公开转录（cuda_runtime_api.h:3829/
   driver_types.h:4018）+ 驱动 cuLaunchKernelEx（nm 实核存在）；协作启动语义
   （grid 上限 = SM 数 × 块/SM）需 occupancy 轴。
4. **func/occupancy 族**（cudaFuncGetAttributes/SetAttribute/occupancy×2）：物化
   句柄已在（本单引擎）→ cuFuncGetAttribute/cuOccupancy* 直通。
5. **性能**（OQ-33）：注册表查找 O(n)→哈希/句柄表；物化缓存已有（模块/函数两级）。
6. **v2 包装**（OQ-31）：若需 nvshmem/设备链接路径——布局黑盒观测（不猜）或
   响亮拒绝维持。
7. **graph kernel node**（SA-0161+）：graph 族 11 门 + capture 6 门——kernel node
   依赖本单引擎（物化 handle）；capture 语义（stream capture → graph）独立硬骨头。
8. **对照探针**：沿 x159 X7 / 本单差分范式逐族晋升（存在性 → 行为平价 → 数据路径）。

**风险排序**：① 分配器后端（VMM 探测面 = torch 分配器真实路径，门 801 当前静默
降级——**非数据损坏**，优先级低于 launch 但影响性能/行为保真）；② ExC/Config 转录
（机械但面广）；③ graph/capture（独立大单）；④ 其余已实核面无已知缺口。