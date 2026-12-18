# src/foundation/compat/ — CUDA 兼容层（官方符号名 on ocrt）

> **族**：独立基座兼容层。**状态**：SA-0160（kernel 启动链 / 响墙 + 真启动引擎）。
> 理解文档：`docs/understanding/compat/compat-launch.md`（SA-0160 六段式 + 附录 A =
> SA-0161 建议）；前置 = `pytorch-mem-e2e.md`（SA-0159）/ `cudart-build.md`（SA-0158）/
> `mem.md`（SA-0157）。

## ⚠ 计算路径状态（显著警示，读代码前先看这里）

**内存路径**：已验证 —— PyTorch 2.14.1+cu130 经 LD_PRELOAD 跑通纯内存路径
（分配/H2D/D2H/D2D/sync），与官方 cudart 对照**逐字节一致**（SA-0159 里程碑）。

**kernel 计算路径**：SA-0160 起 = **真启动引擎 + 响墙**（OQ-28 静默墙已消除）：

- **真启动已覆盖**（实测正确数据）：nvcc stub 路径（`__cudaLaunchKernel`——torch
  fill/sum/arange/rand 实测跑通）+ 公开 `cudaLaunchKernel`（C10 显式启动/legacy
  stub）；机制 = 注册物化（fatbin wrapper → 驱动 `cuModuleLoadData` →
  `cuModuleGetFunction` → `ocrtLaunchKernel`，args 原样转发）。
- **未覆盖 = 响亮拒绝（abort），绝不静默**：`cudaLaunchKernelExC` /
  `cudaLaunchCooperativeKernel`（SA-0161）/ v2 包装（prelinked，nvshmem）/
  物化失败 / 不可解析 token——一律 stderr 诊断 + abort（nvcc stub 宏丢弃返回值，
  错误码型防护在 stub 路径不响——静默数据损坏是唯一不可接受的结果）。
- **其余能力门**（graph/capture/mempool/IPC/peer/symbol-global/2DAsync 族）仍返回
  801（不触 sticky/设备/驱动）——SA-0161+ 边界；触达 = 可见失败，非静默。
- **模式契约**（env `OCRT_COMPAT_LAUNCH_MODE`）：默认 `real`（真启动优先，未覆盖
  响亮拒绝）/ `wall`（全响亮拒绝，取证）/ `legacy801`（SA-0159 原门行为，**仅回归**
  ——重新引入静默损坏风险，勿用于生产）。
- **已知边界**（详见 compat-launch.md §4）：重负载性能（注册表线性查找 O(n)）/
  module 不卸载 / LTO 镜像轴未测 / 多卡未测。

## 这是什么

兼容层 = 「对外 CUDA 兼容」的唯一所在（AGENTS.md v2 §1）：导出**官方
runtime 符号名**（`cudaMalloc` & co.），实现经 ocrt 服务层
（`src/foundation/ocrt/`）→ 驱动 `libcuda.so.1`。框架按官方名链接，
底下完全独立——不转发、不链官方用户态库。

```
框架 ──官方符号名──▶ compat/（本目录：语义特判 + 错误映射 + sticky + 句柄桥
│                              + 注册簿记/物化 + launch 策略/响墙）
│  ocrt* 自有名
▼
ocrt 服务层 ──dlopen──▶ libcuda.so.1 → GPU
```

**加载现实**（SA-0159 §2.1）：CPython 以 RTLD_NOW dlopen 扩展 → `import torch`
在加载期要求依赖闭包内全部 cudart 符号存在。本目录导出面 = **恰好 106 符号**
（96 公开 + 10 个 `__cuda*` 内部族）+ **soname `libcudart.so.13`** + 版本节点
（消费方携带版本化引用）→ LD_PRELOAD 即可接管（零 venv 改动）。

**线程模型**（SA-0158，OQ-20/OQ-12）：懒 init = mutex + atomic 一次；每个进入
线程经 `ocrtThreadEnsureCtx` 绑定 primary context（官方 per-thread 语义平价）；
sticky last-error = per-thread TLS；注册表/物化表各自互斥（锁序：注册表先、
物化表后，不嵌套）；launch 配置栈 = per-thread TLS。

## 文件

| 文件 | 内容 |
|------|------|
| `ocrt_compat.h` | 公开头：官方名/签名/枚举**转录**（逐条注明公开头行号；净室：不 include 官方头，构建也不给 CUDA include 路径） |
| `compat_core.c` | 共享核心：sticky TLS + 按值错误映射表（名称分歧入表）+ 线程安全懒 init + 错误名/串表 |
| `compat_mem.c` | 内存面：cudaMalloc/Free/Memcpy*/Memset*/MemGetInfo + 自动 init + 0 尺寸特判 |
| `compat_stream.c` | 流/事件面（OQ-9：cudaStream_t/cudaEvent_t IS 驱动句柄；Borrow/Release 包装模式） |
| `compat_dev.c` / `compat_pinned.c` | 设备族 / pinned 宿主内存族 |
| `compat_x159.c` | SA-0159 T1 真实现：PGA 宽容矩阵 / Profiler / PCIBusId / capture-info 驱动 v3 透传 / entrypoint 驱动透传 |
| `compat_reg.c` | T2 注册簿记：`__cudaRegister*` 族（fatbin 记录 + 函数/变量表）+ `__cudaGetKernel`（SA-0160：token = 函数节点）+ Push/Pop TLS 配置栈 + SA-0160 启动访问器 |
| `compat_gate.c` | T3 能力门（graph/capture/mempool/IPC/peer/symbol-global/func-attr/occupancy/2DAsync/HostFunc → 801）+ **launch 族策略分发（SA-0160）** |
| `compat_launch.c` | **SA-0160：launch 策略 + 响墙 + 真启动引擎**（模式契约 / wrapper 解析（公开 fatbinary_section.h）/ 物化两级缓存 / ocrtLaunchKernel 接线 / 失败分类学） |
| `compat_gate_internal.h` | 门控 + SA-0160 launch 策略共享内部头 |
| `libcudart.map` / `libcudart159.map` | ELF 版本脚本（42 符号 / **106 符号**；soname + 版本节点） |
| `build_compat.sh` / `build_compat158.sh` / `build_compat159.sh` | 历史构建（SA-0157/0158/0159 产物电池；未动） |
| `build_compat160.sh` | **本单构建**：106 符号 + launch 策略；红线六重自检；`--run` = 回归三连 + x159 双模式 + E2E A1/A2/B/diff + 响墙数据验证 + 阶段 3 自有 kernel 差分 + **健壮性（sa0160_robust.py，PM 返工持久化）** + C 取证 |

## 构建 / 复跑（WSL Ubuntu-24.04）

```bash
# 构建 + 红线自检（产物出仓库 $HOME/ocrt-compat-build/）
bash src/foundation/compat/build_compat160.sh

# 构建 + GPU 全量电池（先 nvidia-smi 确认空闲；日志落 $HOME/ocrt-compat-build/logs/）
bash src/foundation/compat/build_compat160.sh --run
```

环境变量：`OCRT_REPO`（仓库 WSL 路径，默认 `/mnt/d/workspace/github/OpenCuda`）、
`OCRT_COMPAT_BUILD`（产物目录）、`CUDA_HOME`（仅测试探针链官方 cudart 用，
TEST-ONLY 观察器；compat .so 本身构建零 CUDA 依赖）、`TORCH_E2E_PY`（venv python）、
`OCRT_COMPAT_LAUNCH_MODE`（launch 策略，见上警示）、`OCRT_COMPAT_GATE_TRACE=1`
（门取证 trace）。

**注意**：158/159/160 三脚本写同一 `$BUILD/libocrt_compat.so`——最后构建者胜。

## 红线（任务书 §二，build_compat160.sh 内置自检）

1. 净室 §2：官方名/签名/枚举/包装布局 = 公开头转录（cuda_runtime_api.h / crt 头 /
   fatbinary_section.h）+ 黑盒对照 + 自有 nvcc 产物观测；不反编译/不提取官方二进制；
2. 绿地：零 `src/forward/`、零 `OPENCUDA_FORWARD_*` 引用；
3. compat 源码零 `dlopen/dlsym`（驱动接入唯一经 ocrt）；
4. .so 零 CUDA NEEDED（ldd + readelf 双核）；
5. 导出面 = 恰好 106 官方符号（`-fvisibility=hidden` + 版本脚本；ocrt 内部全隐藏）
   + soname + 版本节点；
6. **不碰 PyTorch venv / 不替换官方库**（LD_PRELOAD 路线，零 venv 改动）。

## 已知边界（详见 compat-launch.md §4）

- 重负载性能：launch 注册表线性查找（torch n=23718）——SA-0161 哈希化；
- 物化缓存进程期不卸载；stale token → 响亮拒绝（官方 stale 行为未测，UB 契约）；
- v2 包装（设备链接/prelinked）= 响亮拒绝（布局不在公开头，不猜）；
- ExC/Coop/HostFunc/graph/capture/mempool/IPC/peer/symbol-global/2DAsync = 门或墙
  （SA-0161+ 逐族晋升）；
- LTO 镜像轴 / 多卡 / managed 内存轴未测（沿前单）。