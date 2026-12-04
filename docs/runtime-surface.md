# OpenCuda · libcudart 的「导出面补齐」：8 个 `missing` 符号

> 任务：`T-m3-runtime-missing-8` · 登记 ID `SA-0030`
> 分支：`13_0` · 基线：CUDA 13.0（官方 `libcudart.so.13`，sha256 `96c42e41…`）
> 落点：`src/libcudart/runtime/`

## 0. 这一批在解决什么

`docs/callgraph/full_surface.csv` 里 `libcudart.so.13` 有 **8 个 `binding=missing`**：
官方导出、我们**连兜底都没有**。

这不是「还没做」，是**缺陷**：动态链接器在**加载期**就失败 →
任何用到它们的程序/框架**直接起不来**（不是优雅降级）。

ADR-006 把转发层降级成「脚手架」，阶段 2 的**硬指标**是 `missing = 0`。

| 库 | 官方导出 | T（我们实现） | W（转发桩） | missing |
| --- | --- | --- | --- | --- |
| libcudart.so.13（补之前） | 422 | 52 | 362 | **8** |
| libcudart.so.13（补之后） | 422 | **60** | 362 | **0** |

## 1. 8 个符号与「为什么它们会 missing」

| 符号 | 是什么 | missing 的根因 |
| --- | --- | --- |
| `__cudaGetProcAddress` | runtime 的符号查询入口 | **公开头文件里 0 处声明** → 兜底桩生成器解析不出签名 |
| `__cudaRegisterHostVar` | runtime 内部：把托管内存里的 host 变量登记进表 | 同上 |
| `__cudaRegisterUnifiedTable` | runtime 内部：登记统一内存表 | 同上 |
| `cudaCreateChannelDesc` | 旧版纹理 API：构造 `cudaChannelFormatDesc` | **按值返回结构体** → 兜底桩生成器判定「签名不适合 trampoline」而跳过 |
| `cudaVDPAUGetDevice` | VDPAU（已废弃的 Linux 显示 API） | 声明在 `cuda_vdpau_interop.h`，而它 `#include <vdpau/vdpau.h>` → **libvdpau 的头不在 CUDA toolkit 里**，生成器不扫它 |
| `cudaVDPAUSetVDPAUDevice` | 同上 | 同上 |
| `cudaGraphicsVDPAURegisterOutputSurface` | 同上 | 同上 |
| `cudaGraphicsVDPAURegisterVideoSurface` | 同上 | 同上 |

> 兜底桩生成器（`tools/forward/gen_forwarders.py`）**只能从公开头文件解析签名**。
> 解析不出来 → 既没有桩、也没有强定义 → `missing`。

## 2. 官方行为实测表

实测环境：WSL2 Ubuntu-24.04 · CUDA 13.0（`/usr/local/cuda-13.0`）·
GPU RTX 4070 Laptop（sm_89）· 官方库 = **改名副本**（`libcudart.so.13.real`，
DT_SONAME 已改）· **未替换任何官方文件**。

### 2.1 `cudaCreateChannelDesc`（纯结构体填充）

官方声明（`cuda_runtime_api.h:8888`）：

```c
extern __host__ struct cudaChannelFormatDesc CUDARTAPI
    cudaCreateChannelDesc(int x, int y, int z, int w, enum cudaChannelFormatKind f);
```

结构体布局（`driver_types.h:1169`）：`int x, y, z, w; enum cudaChannelFormatKind f;`
→ **sizeof = 20**，偏移 0/4/8/12/16。

| 调用 | 官方返回 | 官方副作用 |
| --- | --- | --- |
| `cudaCreateChannelDesc(8, 8, 0, 0, 0)` | `x=8, y=8, z=0, w=0, f=0` | 无 |
| `cudaCreateChannelDesc(0, 0, 0, 0, 0)` | `x=0, y=0, z=0, w=0, f=0` | 无 |
| `cudaCreateChannelDesc(31, 16, 8, 4, 31)` | `x=31, y=16, z=8, w=4, f=31` | 无 |
| `cudaCreateChannelDesc(-1, -2, -3, -4, 1)` | `x=-1, y=-2, z=-3, w=-4, f=1` | 无 |

**结论**：**纯参数透传** —— 5 个字段逐一等于对应入参；**不校验、不转换、无副作用**
（负数、超范围的 `f` 都照单全收）。

### 2.2 VDPAU 那 4 个（**错误码依赖运行时状态**）

| 调用 | 冷启动（运行时未初始化） | 运行时已在 device 0 上初始化 |
| --- | --- | --- |
| `cudaVDPAUGetDevice(&dev, NULL, NULL)` | **1**（`cudaErrorInvalidValue`），`*dev` 保持 -1 | **1**，`*dev` 保持 -1 |
| `cudaVDPAUSetVDPAUDevice(0, NULL, NULL)` | **46** | **708**（`cudaErrorSetOnActiveProcess`） |
| `cudaGraphicsVDPAURegisterOutputSurface(&res, NULL, 0)` | **46**，`*res` 不变 | **201**（`cudaErrorDeviceUninitialized`），`*res` 不变 |
| `cudaGraphicsVDPAURegisterVideoSurface(&res, NULL, 0)` | **46**，`*res` 不变 | **201**，`*res` 不变 |

> ⚠️ **同一个调用序列，两种前置状态 → 两套错误码。**
> 这决定了实现方式：**不能硬编码**，必须转发。
> 差分探针的调用序列落在「运行时已初始化」那一列（PM 实测：708 / 201 / 1）。

### 2.3 `__cudaGetProcAddress`（官方是个 3 字节的空桩）

| 观察项 | 结果 |
| --- | --- |
| ELF 符号表 `st_size` | **3 字节** → 只可能是「清零并返回」（`xor eax,eax; ret`） |
| `__cudaGetProcAddress()` | 返回 **0** |
| `__cudaGetProcAddress("cuInit")` | 返回 **0** |
| `__cudaGetProcAddress("cuInit", &p)` | 返回 **0**，`p` **未被写过**（哨兵保持 `0x1234`） |
| `__cudaGetProcAddress("cuInit", &p, 13000)` | 返回 **0**，`p` 未被写过 |
| `__cudaGetProcAddress(NULL, &p, 13000, 0, NULL)` | 返回 **0**，`p` 未被写过 |

**结论**：官方实现**恒返回 0、忽略全部实参、不写任何出参**。

### 2.4 `__cudaRegisterHostVar` / `__cudaRegisterUnifiedTable`

| 观察项 | 结果 |
| --- | --- |
| 用**伪造**参数直接调用官方（1~8 个参数） | **SIGSEGV**（官方会**解引用**参数） |
| 用**全 NULL** 的 8 个参数调用官方 | **正常返回**（唯一容忍的形态） |
| 调用后同进程里的 runtime | **被破坏**：后续 `cudaMalloc` / `cudaEventCreate` / `cudaGetDevice` 全部返回 **3**（`cudaErrorInitializationError`），设备不可用 |
| 返回值寄存器 `rax` | `__cudaRegisterHostVar` → 3；`__cudaRegisterUnifiedTable` → 一个栈地址 |
| 同族公开声明的 `__cudaRegisterVar` / `__cudaRegisterManagedVar` 的 `rax` | **同样都是 3** |

**结论**：
* 这两个是 runtime 的**内部记账**接口 → **不复刻**（复刻不了 = 静默改变行为，比转发更糟）→ **转发官方**；
* `rax` 与同族 `void` 返回的 `__cudaRegisterVar` / `__cudaRegisterManagedVar` **完全一致**
  → 与「返回类型是 `void`」相符。

### 2.5 「谁会调用这 3 个 `__cuda*`」的实测

| 检查 | 结果 |
| --- | --- |
| 官方 CUDA-X 库（libcublas / libcublasLt / libcusparse / libcurand / libcusolver / libnpp\*）的 `nm -D --undefined-only` | **没有**引用这三个符号 |
| nvcc 真实编译的公开示例（`cudaMallocManaged` + `__device__` 变量 + `cudaMemAdvise` + kernel 启动，`-cudart shared`）的 UND 列表 | **没有**引用这三个符号（只有 `__cudaRegisterVar` / `__cudaRegisterFunction` / `__cudaLaunchKernel` 等那一族） |
| CUPTI 的回调表（`cupti_runtime_cbid.h`） | 有 CBID（`__cudaRegisterHostVar`=498 / `__cudaRegisterUnifiedTable`=507 / `__cudaGetProcAddress`=508）→ CUPTI **能**追踪它们，但 CUPTI 按**名字** dlsym，不需要公开声明 |

**结论**：CUDA 13.0 的整条栈里**无人调用**这三个符号 —— 它们是 runtime 的历史内部入口。

## 3. 实现方式（逐个）

| 符号 | 实现方式 | 理由 |
| --- | --- | --- |
| `cudaCreateChannelDesc` | **原生实现** | 纯结构体填充；行为完全由公开头文件的声明决定；无隐藏状态、无错误码、无副作用；布局直接用官方头文件里的那个类型（`static_assert` 把布局钉死） |
| `__cudaGetProcAddress` | **原生实现** | 官方是 3 字节空桩，恒返回 0、无副作用（§2.3 实测）→ 原生实现与之逐位一致 |
| `__cudaRegisterHostVar` | **内部转发官方** | runtime 内部记账接口；不复刻它的表（= 静默改变行为） |
| `__cudaRegisterUnifiedTable` | **内部转发官方** | 同上 |
| `cudaVDPAUGetDevice` | **内部转发官方** | 错误码**依赖运行时状态**（§2.2），且依赖宿主的 libvdpau → 原生复刻必然与官方不一致 |
| `cudaVDPAUSetVDPAUDevice` | **内部转发官方** | 同上 |
| `cudaGraphicsVDPAURegisterOutputSurface` | **内部转发官方** | 同上 |
| `cudaGraphicsVDPAURegisterVideoSurface` | **内部转发官方** | 同上 |

### 3.1 那 3 个 `__cuda*` 的 ABI 怎么办（**本批最难的一处**）

任务书要求：**不许猜签名**（「猜错的签名会破坏调用方的栈，比 missing 更糟」）。

* `__cudaGetProcAddress` → **不需要猜**：官方恒返回 0 且忽略全部实参（§2.3），
  所以**参数表不影响 ABI**。我们声明成无参，返回 `cudaSuccess`。
* `__cudaRegisterHostVar` / `__cudaRegisterUnifiedTable` → **公开来源里没有签名**
  （头文件 0 处声明、CUPTI 只给名字、静态库里只有二进制）。
  但「转发」本身也需要一个签名。

**本项目的做法：用「最多 12 个整数/指针参数」原样转发。**

依据是 C/C++ 调用约定的一条硬事实：**被调方只读自己声明的那几个参数，
多传的参数一定被忽略** → **多传无害，少传才危险**（少传时被调方会读到未定义的
寄存器/栈槽）。

具体做法（`src/libcudart/runtime/runtime_internal_entries.cc`）：

1. 我们的入口是**变参**（`unsigned long a0, ...`）：第 1 个是具名参数（`rdi`），
   后面 11 个用 `va_arg` 取 —— SysV x86-64 下 `va_arg` 依次取
   `rsi/rdx/rcx/r8/r9`，再取**调用方压栈**的那几个（`va_list` 的溢出区）。
2. 收集齐之后，用**一个显式的 12 参数函数指针类型**转发给官方 ——
   于是第 7 个及以后的参数由我们**重新压栈**传给官方，位置与官方期望的完全一致。

12 这个上限的来由：同族的公开声明（`crt/host_runtime.h` 里的
`__cudaRegisterVar` / `__cudaRegisterManagedVar` / `__cudaRegisterFunction`）
都是 **8 个参数**；12 留了 4 个的余量。官方若实际参数少于 8，多传的由它自己忽略。

**已知限制（写在这里以便将来复查）**：

* 官方参数**多于 12** 个 → 第 13 个及以后的参数传不过去；
* 官方参数里有**浮点/向量**类型（在 xmm 寄存器里）→ 我们只转发整数寄存器。

两者都不可能发生于「登记一个 host 变量 / 一张统一内存表」这种接口，
但我们**不猜**：真出现时，正确做法是拿到公开声明后改回逐字对齐的原型。

### 3.2 VDPAU 的类型怎么来的（`cuda_vdpau_interop.h` 编译不了）

官方公开头文件 `cuda_vdpau_interop.h` 声明了那 4 个函数，但它第一行就
`#include <vdpau/vdpau.h>` —— 那是 **libvdpau**（已废弃的 X11 视频解码 API）的头：

* 不在 CUDA toolkit 里；
* 不是 CUDA 的依赖（装 `cuda-toolkit-13-0` 不会带它）；
* 本机**没装** `libvdpau-dev`（实测 `/usr/include/vdpau.h` 不存在）。

→ 我们**不能** `#include <cuda_vdpau_interop.h>`（会因缺 `vdpau/vdpau.h` 编译失败），
生成器也不能把它列进 `_HEADERS`（会让没装 libvdpau-dev 的机器**直接编译失败**）。

按 AGENTS.md §7.2「引用 NVIDIA 官方头文件时，只复制**声明**（API 签名）」，
我们在 `src/libcudart/runtime/runtime_vdpau.h` 里抄下那 4 条**原型**，
并为 4 个 libvdpau 类型提供**本项目的等价声明**：

| libvdpau 类型 | 本项目的等价声明 | 大小 |
| --- | --- | --- |
| `VdpDevice` | `void*` | 8 |
| `VdpVideoSurface` | `void*` | 8 |
| `VdpOutputSurface` | `void*` | 8 |
| `VdpGetProcAddress` | `int (*)(const char*, void**)` | 8 |

**全部是指针大小** → 在 x86-64 SysV 下与 `void*` 的传参方式完全相同
（都进整数寄存器）→ 即便 libvdpau 将来改了 typedef 的细节，**ABI 也不会漂移**。

## 4. 验证

| 验证项 | 结果 |
| --- | --- |
| 8 个符号在产物里的绑定 | **各有一条 `T`**（强定义，不是弱桩 `W`） |
| 生成的兜底桩文件里这 8 个符号 | **各 0 次** |
| `tools/coverage/full_surface.py` | libcudart：`missing = 0`（官方 422 / T 60 / W 362） |
| 单元测试 | **248 通过 / 0 失败 / 2 跳过**（基线 239/0/1 → **+9 通过 / +1 跳过**） |
| 官方 4 件 sha256 | **未变**（与 PM 基线逐字节一致） |

单元测试清单（`tests/unit/cudart/test_cudart_runtime_surface.cc`）：

| 用例 | 判据 |
| --- | --- |
| `ChannelDescMatchesOfficialFieldByField` | 5 组参数下与官方**逐字段**一致 + 「纯透传」 |
| `ChannelDescLayoutIsStable` | `sizeof == 20`、偏移 0/4/8/12/16 |
| `VdpauGetDeviceMatchesOfficial` | 错误码与 `*device` 与官方一致 |
| `VdpauSetDeviceMatchesOfficial` | 错误码与官方一致（**不硬编码**，因为它依赖状态） |
| `VdpauRegisterSurfacesMatchOfficial` | 两个 surface 的错误码与 `*resource` 与官方一致 |
| `GetProcAddressReturnsZeroAndDoesNotTouchOutParam` | 恒返回 0 且**从不写**出参（我们与官方都比） |
| `RegisterInternalEntriesForwardToOfficial` | 子进程里：官方与我们的调用都**不崩** + 转发计数 **+2** |
| `ProductExportsEightStrongDefinitions` | 产物里 8 个符号都是 **STB_GLOBAL**（强定义） |
| `ProductSymbolBelongsToUsNotToOfficialCopy` | dlsym(产物) 的归属是**我们**，不是官方那份 |

### 4.1 一个必须记下来的坑：官方的登记接口会**破坏进程内的 runtime**

`__cudaRegisterHostVar` / `__cudaRegisterUnifiedTable` 用全 NULL 参数调用时
虽然**不崩**，但**之后同一个进程里的 runtime 就坏了**（后续所有设备相关调用
返回 3，设备直接不可用）。

→ 探针必须跑在**一次性子进程**里（`fork + exec /proc/self/exe`，
用 `OPENCUDA_TEST_FILTER` 只跑目标用例）—— 与 `CudartDevice.DeviceReset*`
那一组用的是同一套手法。

这不是我们的实现的问题（我们只是忠实转发），但**必须隔离**。

## 5. 复现

```bash
wsl -d Ubuntu-24.04
cd /mnt/d/workspace/github/OpenCuda
export BUILD_DIR=$HOME/opencuda-build-sa0030
rm -f "$BUILD_DIR"/*.so.13        # ⚠️ ninja 不跟踪 --version-script，旧产物会让符号检查「假绿」
bash scripts/build.sh
```

## 6. 相关文件

| 文件 | 内容 |
| --- | --- |
| `src/libcudart/runtime/runtime_channel_desc.cc` | `cudaCreateChannelDesc`（原生） |
| `src/libcudart/runtime/runtime_internal_entries.cc` | `__cudaGetProcAddress`（原生）+ 2 个内部记账接口（转发） |
| `src/libcudart/runtime/runtime_vdpau.cc` / `.h` | VDPAU 4 个（转发）+ libvdpau 类型的本地声明 |
| `tests/unit/cudart/test_cudart_runtime_surface.cc` | 9 个用例 |
| `tests/unit/cudart/cudart_test_support.h` | 「官方那侧（改名副本）」与「我们那侧（产物）」的定位 |

---

# 附加一节 · 「占用率查询」这一族：从转发（W）变成自研（T）

> 任务：`T-m2-runtime-occupancy` · 登记 ID `SA-0031`
> 分支：`13_0` · 基线：CUDA 13.0（官方 `libcudart.so.13`，sha256 `96c42e41…`）
> 落点：`src/libcudart/runtime/runtime_occupancy.cc` / `.h`
> 实测环境：WSL2 Ubuntu-24.04 · CUDA 13.0（`/usr/local/cuda-13.0`）·
> GPU RTX 4070 Laptop（sm_89）· 官方库 = **改名副本**（`libcudart.so.13.real`，
> DT_SONAME 已改）· **未替换任何官方文件**。

## A0. 这一批在解决什么

`cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags` 是 libcudart 里
**最后一个**「框架真的在调、而我们还只是转发」的符号（实测 **540 次/稳态推理**，
三大框架合计）。这一批把它连同同族的另外 3 个符号一起变成**自研**。

| 符号 | 之前 | 之后 | 框架调用频次 |
| --- | --- | --- | --- |
| `cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags` | W（转发） | **T（自研）** | **540 次/稳态推理** |
| `cudaOccupancyAvailableDynamicSMemPerBlock` | W（转发） | **T（自研）** | 0 |
| `cudaOccupancyMaxActiveClusters` | W（转发） | **T（自研）** | 0 |
| `cudaOccupancyMaxPotentialClusterSize` | W（转发） | **T（自研）** | 0 |

（`cudaOccupancyMaxActiveBlocksPerMultiprocessor`（无 flags 版）**不在本批** ——
它早就是我们的强定义，在 `src/libcudart/launch/launch_func_attributes.cc`。）

## A1. 官方实测行为（不是推测）

官方的这 4 个函数是**驱动 API（cuOccupancy*）的薄封装**：
把输入的「函数指针」换成 CUfunction，然后交给驱动算。

### A1.1 「函数指针」有两种形态（都合法）

| 输入形态 | 官方 `cudaGetFuncBySymbol` | 官方 `cudaOccupancy*` |
| --- | --- | --- |
| **host stub**（`__cudaRegisterFunction` 登记的那个宿主侧桩） | **0（成功）**，给出 CUfunction | 成功 + 正确数值 |
| **已经是 CUfunction 的指针** | **98**（解析不了） | 成功 + 正确数值 |
| **NULL** | 98 | **98**（`cudaErrorInvalidDeviceFunction`），且**不写**出参 |
| 野指针（`0x1234`） | —— | **段错误**（官方直接解引用） |

host stub 是**框架的用法**（PyTorch 等拿 `&myKernel` 传进来）；
「已经是 CUfunction」是官方 C++ 模板把类型参数取成 `cudaFunction_t` 时的用法。

### A1.2 数值：官方 runtime 与驱动**逐位相同**

同一个内核、同一组参数（探针内核 = 一段手写的最小 PTX，无寄存器、无共享内存）：

| blockSize | 驱动 `cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags` | 官方 `cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags` |
| --- | --- | --- |
| 32 | 24 | **24** |
| 64 | 24 | **24** |
| 128 | 12 | **12** |
| 256 | 6 | **6** |
| 512 | 3 | **3** |
| 1024 | 1 | **1** |

`cudaOccupancyAvailableDynamicSMemPerBlock`（`numBlocks = 1`）：
6 个 blockSize 下**都是 49152 字节**，两侧相同。

> → 官方 runtime **没有**任何「自己的算法」：**它就是驱动的一个薄封装**。
>   这正是「走驱动就与官方逐位一致」的依据（不是「按公式重推」）。

### A1.3 错误码（官方 vs 驱动 —— **两边不一样**！）

| 输入 | 官方 runtime | 驱动 | 备注 |
| --- | --- | --- | --- |
| `func = NULL` | **98** | 400（`CUDA_ERROR_INVALID_HANDLE`） | ⚠ **驱动的错误码不是 runtime 的** |
| `blockSize = 0` | 1 | 1 | 一致 |
| `flags = 99` | 1 | 1 | 一致 |
| 出参指针 = NULL | 1 | 1 | 一致 |
| `numBlocks = 0`（AvailableSMem） | 1 | 1 | 一致 |
| 动态共享内存 1 MB（超出上限） | 0，`numBlocks = 0` | 0，`numBlocks = 0` | 一致 |
| cluster 两函数 + `func = NULL` | **98** | **0**（驱动**不校验**函数！） | ⚠ 差得远 |
| cluster 两函数 + `config = NULL` | **段错误** | 1 | ⚠ 官方直接解引用 |

> → **「驱动 = 官方」只在数值上成立，错误码上不成立**。
>   驱动的 `cuOccupancy*` 对无效句柄返回 400 / 0，而 runtime 返回 98。
>   → 我们的实现**必须自己**把「无效函数」翻译成 98（不能直接透传驱动的码）。

### A1.4 cluster 两个函数的参数形状（**任务书的前提有误**）

任务书 §3.2 写的是「runtime 收的是 `(clusterConfig, clusterSchedulingPolicy,
blockSize, dynamicSMemSize)` 那一组参数」—— **实测与事实不符**：

* CUDA 13.0 的官方声明里，这两个函数收的就是 `const cudaLaunchConfig_t *`
  （与驱动**同形**）；
* CUDA 13.0 的头文件里**根本不存在**任务书提到的那两个类型
  （`cudaOccupancyClusterMaxPotentialClusterSize` /
  `cudaOccupancyClusterSchedulingPolicy` 全文搜索 0 处）。

→ 所以「转换」**不是**「组装」，而是「同形结构的逐字段搬运」。实测两者的
布局**逐字段相同**（gcc + offsetof）：

| 字段 | runtime `cudaLaunchConfig_t` | 驱动 `CUlaunchConfig` | 偏移 |
| --- | --- | --- | --- |
| 网格维度 | `dim3 gridDim` | `gridDimX/Y/Z` | 0 |
| 块维度 | `dim3 blockDim` | `blockDimX/Y/Z` | 12 |
| 动态共享内存 | `size_t dynamicSmemBytes` | `unsigned sharedMemBytes` | 24 |
| 流 | `cudaStream_t stream` | `CUstream hStream` | 32 |
| 属性数组 | `cudaLaunchAttribute *attrs` | `CUlaunchAttribute *attrs` | 40 |
| 属性个数 | `unsigned numAttrs` | `unsigned numAttrs` | 48 |

两者 `sizeof` 都是 **56**；唯一的宽度差异是动态共享内存（8 字节 vs 4 字节），
而它的上限只有几百 KB（sm_89 上 227 KB）→ 截断安全。

→ 这些「布局一致」的事实被写成了 **`static_assert`**（换 CUDA 版本时布局一漂
就编译期报错，而不是运行时静默算错）。

## A2. 实现方式（逐个）

| 符号 | 实现方式 | 理由 |
| --- | --- | --- |
| `cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags` | **自研（驱动 API）** | 官方就是 `cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags` 的薄封装；flags 两边同值（0/1） |
| `cudaOccupancyAvailableDynamicSMemPerBlock` | **自研（驱动 API）** | 同上 |
| `cudaOccupancyMaxActiveClusters` | **自研（驱动 API）** | 参数同形、布局逐字段相同（§A1.4）；数值与官方实测一致 |
| `cudaOccupancyMaxPotentialClusterSize` | **自研（驱动 API）** | 同上 |

### A2.1 「函数指针」→ CUfunction 的解析（唯一有讲究的地方）

我们的解析顺序（**先驱动、后 runtime**）：

1. **问驱动**：`cuFuncGetAttribute` → 成功（0）就说明它**本来就是**一个有效的
   CUfunction → 直接用。**这一步完全不碰 runtime 的 sticky error**。
2. **问官方 runtime**：`cudaGetFuncBySymbol` → 成功就说明它是 **host stub**
   → 拿到 CUfunction（**与官方拿到的是同一个** → 结果逐位一致）。
   这一步成功时**也不产生** sticky error。
3. 都不是 → 返回 **98**（与官方一致；此时 runtime 的 sticky error 也正好是 98，
   官方同样如此）。

> ⚠ **顺序不能反过来**（实测）：先问 runtime 的话，「已经是 CUfunction」那条路
> 会被 runtime 那次**失败的**查询写入 sticky error（98）→ 与官方不一致
> （官方走这条路时 sticky error 保持不变）。

> ⚠ **host stub → CUfunction 的转换我们【不】自己实现**：runtime 内部那张
> 登记表是**官方自己的**状态，复刻不了（复刻不了 = 静默改变行为，比转发更糟）
> → 走转发层问官方那一份（AGENTS.md §5.3）。

### A2.2 驱动 API 全部 dlsym

构建期**绝不**引用 `cuOccupancy*` —— 那会给产物新增 `NEEDED libcuda.so.1`
→ 违反 ADR-002「产物不得 NEEDED 任何可被替换的库」。
做法与 `src/kernels/gemm_launcher.cc` 相同：运行时 `dlopen("libcuda.so.1")` +
`dlsym`，进程内只解析一次。

### A2.3 内部调用**不计入**转发层的调用计数

我们内部问官方的那一次 `cudaGetFuncBySymbol` 走 `ResolveAs`（**不**走
`ForwardCall`）—— 否则框架每调一次占用率就会在 `coverage.csv` 里多出一次
`cudaGetFuncBySymbol` 的「调用」→ **污染**调用图数据。

## A3. 验证

| 验证项 | 结果 |
| --- | --- |
| 4 个符号在产物里的绑定 | **各有一条 `T`**（`nm -D --defined-only` 实测） |
| 生成的兜底桩文件里这 4 个符号 | **各 0 次** |
| 产物里有没有 UND 的驱动符号 | **0 个**（`nm -D --undefined-only`） |
| 产物的 `DT_NEEDED` | 只有 `libstdc++` / `libgcc_s` / `libc` / `ld-linux` —— **没有 `libcuda.so.1`** |
| libcudart 的 T/W | T 61 → **66**，W 362 → **358**（4 个符号 W→T + 1 个观测钩子） |
| 单元测试 | **258 通过 / 0 失败 / 2 跳过**（基线 248/0/2 → **+10 通过**） |
| 官方 4 件 sha256 | **未变**（与 PM 基线逐字节一致） |

单元测试清单（`tests/unit/cudart/test_cudart_runtime_occupancy.cc`）：

| 用例 | 判据 |
| --- | --- |
| `ProductExportsFourStrongDefinitions` | 4 个符号都是 `STB_GLOBAL`（强定义，不是弱桩） |
| `ProductHasNoLinkTimeDriverDependency` | 产物的 `.dynsym` 里**没有**驱动符号的 UND 条目 |
| `BlocksPerMultiprocessorMatchOfficialExactly` | 6 个 blockSize 下 `numBlocks` 与返回码**完全相等** |
| `AvailableDynamicSmemMatchesOfficialExactly` | 6 个 blockSize 下出参 `dynamicSmemSize` **逐字节相等** |
| `NullFunctionMatchesOfficial` | `func = NULL` → 两侧都是 98，且都**不写**出参 |
| `InvalidParametersMatchOfficial` | `blockSize=0` / `flags=99` / 出参 NULL → 两侧都是 1 |
| `ClusterFunctionsMatchOfficial` | cluster 两函数：返回值与出参与官方**完全相等**；`func=NULL` 两侧都是 98 |
| `StickyErrorStaysCleanAfterSuccess` | 成功后 runtime 的 sticky error 两侧**都保持干净** |
| `LocalImplementationIsUsed` | 观测钩子计数 +1 → 证明走的是**本地路径**而不是转发 |
| `ProductSymbolBelongsToUsNotToOfficialCopy` | 产物里这 4 个符号的归属是**我们**，不是官方那份 |

## A4. 已知差异（**1 处**，如实记录）

| 场景 | 官方 | 我们 | 说明 |
| --- | --- | --- | --- |
| cluster 两函数 + **配置指针为 NULL** | **段错误**（直接解引用） | 返回 **1**（`cudaErrorInvalidValue`） | 我们**不复制崩溃行为** → 与驱动对 NULL 配置的返回值一致 |

> → 这是本批**唯一**的已知行为差异。差分探针不会写这种用例（官方那侧会崩，
> 基线根本跑不出来）。

> ⚠ **cluster 语义未在真实集群上验证**：线程块集群需要**计算能力 9.0+**，
> 本机是 sm_89（RTX 4070 Laptop）→ **不支持**集群 → 这两个函数的返回值是
> 退化值（0）。本批证明的是「**两侧行为一致**」，不是「集群语义正确」。
> 要真正验证集群语义，需要一台 CC 9.0+ 的机器（已列入交付说明的请求项）。

## A5. 相关文件

| 文件 | 内容 |
| --- | --- |
| `src/libcudart/runtime/runtime_occupancy.cc` | 4 个 occupancy 入口（自研）+ 驱动 API 的 dlsym + 解析逻辑 + 布局 static_assert |
| `src/libcudart/runtime/runtime_occupancy.h` | 内部接口（观测钩子） |
| `tests/unit/cudart/test_cudart_runtime_occupancy.cc` | 10 个用例（含与官方的逐位比对） |

---

# 附加二节 · 「2D/3D 拷贝」这一族：从转发（W）变成自研（T）

> 任务：`T-m7-runtime-memcpy-2d3d` · 登记 ID `SA-0032`
> 分支：`13_0` · 基线：CUDA 13.0（官方 `libcudart.so.13`，sha256 `96c42e41…`）
> 落点：`src/libcudart/runtime/runtime_memcpy_2d3d.cc` / `.h`
> 实测环境：WSL2 Ubuntu-24.04 · CUDA 13.0（`/usr/local/cuda-13.0`）·
> GPU RTX 4070 Laptop（sm_89）· 官方库 = **改名副本**（`libcudart.so.13.real`，
> DT_SONAME 已改）· **未替换任何官方文件**。

## B0. 这一批在解决什么

这一族**只搬字节**，没有数值误差 → 验收判据是**字节级相等（含 padding）**。
框架真的会用（PyTorch / TF 的 pinned-memory 传输、cuDNN / cuBLAS 的带步长拷贝）。

| 符号 | 之前 | 之后 |
| --- | --- | --- |
| `cudaMemcpy2D` / `cudaMemcpy2DAsync` | W（转发） | **T（自研）** |
| `cudaMemcpy2DFromArray` / `…Async` | W | **T** |
| `cudaMemcpy2DToArray` / `…Async` | W | **T** |
| `cudaMemcpy2DArrayToArray` | W | **T** |
| `cudaMemcpy3D` / `cudaMemcpy3DAsync` | W | **T** |
| `cudaMemcpy3DBatchAsync` | W | **T** |
| `cudaMemcpy3DPeer` / `cudaMemcpy3DPeerAsync` | W | **T** |

> ⚠️ **任务书写「13 个符号」，但它自己列出来的名字只有 12 个**；
> `docs/callgraph/full_surface.csv` 里 libcudart 的这一族**非 `_ptds`/`_ptsz`
> 变体**也正好是 12 个 → 以 **12** 为准。
> `_ptds` / `_ptsz` 变体（各 12 个）按任务书 §七留给下一批。

## B1. 官方实测行为（不是推测）

实测环境同上；每一条都用**官方改名副本**实测得到，探针程序跑在官方
`libcudart.so.13` 上（只链接，不替换任何文件）。

### B1.1 `kind` 的取值（**与任务书 §3.1 写的不一样**）

`cudaMemcpyKind`（`driver_types.h:1245`）：

| 值 | 名称 | 任务书 §3.1 的说法 | 实测 |
| --- | --- | --- | --- |
| 0 | `cudaMemcpyHostToHost` | （未提） | **0** |
| 1 | `cudaMemcpyHostToDevice` | 1 ✓ | 1 |
| 2 | `cudaMemcpyDeviceToHost` | 2 ✓ | 2 |
| 3 | `cudaMemcpyDeviceToDevice` | 3 ✓ | 3 |
| 4 | `cudaMemcpyDefault` | 「4=HostToHost」✗ | **4 = Default（按指针推断）** |

`kind` 越界（5 / 6 / 99 / -1）→ 官方返回 **21**（`cudaErrorInvalidMemcpyDirection`）。

`kind` → 两侧的内存类型：

| kind | 源 | 目的 |
| --- | --- | --- |
| HostToHost | HOST | HOST |
| HostToDevice | HOST | DEVICE |
| DeviceToHost | DEVICE | HOST |
| DeviceToDevice | DEVICE | DEVICE |
| Default | **按指针推断** | **按指针推断** |

- 「kind 说了源是 DEVICE、但指针其实是宿主内存」→ 官方返回 **1**
  （实测：kind=DeviceToHost 但 src 是宿主指针 → 1；kind=HostToDevice 但 dst 是宿主指针 → 1）
  → 官方**信任 kind**，由**驱动**校验后回 1。
- `Default` 的四种组合（host→host / host→dev / dev→host / dev→dev）官方**全部返回 0**。

### B1.2 array 变体对 kind 更严

| 调用 | 官方返回 |
| --- | --- |
| `cudaMemcpy2DToArray` kind=HostToDevice / DeviceToDevice / Default | 0 |
| `cudaMemcpy2DToArray` kind=**HostToHost** / **DeviceToHost** | **21** |
| `cudaMemcpy2DFromArray` kind=DeviceToHost / DeviceToDevice / Default | 0 |
| `cudaMemcpy2DFromArray` kind=**HostToDevice** | **21** |
| `cudaMemcpy2DArrayToArray` kind=DeviceToDevice / Default | 0 |
| `cudaMemcpy2DArrayToArray` kind=**HostToHost** | **21** |

→ 规则：**array 所在的那一侧必须是 device**。
（ToArray 要求 kind 让「目的」是 device；FromArray 要求 kind 让「源」是 device；
ArrayToArray 两边都是 device → 只接受 D2D / Default。）

### B1.3 数组变体的单位：**字节**（不是元素）

官方文档 `cuda_runtime_api.h:6023` 明确写 `width - Width of matrix transfer
(columns in bytes)`、`wOffset - … (columns in bytes)`；`hOffset` / `height` 的
单位是**行**。

实测（float 数组，元素 4 字节）：`cudaMemcpy2DToArray(arr, wOffset=4, hOffset=2, …)`
→ 标记落在 **row 2 / col 1**（= 4 字节 = 1 个 float）→ **wOffset 以字节计**。

### B1.4 3D 的 `extent` / `pos` 单位随参与者变

官方文档 `cuda_runtime_api.h:5499`：

- **有 array 参与** → `extent` 以**那个 array 的元素**为单位；
- **没有 array 参与** → `extent` 以 **unsigned char（字节）**为单位。

实测：float 数组 + `extent.width=16` → 写了 **16 个 float**（= 64 字节）
→ 运行时把「元素」换算成了字节再交给驱动（驱动的 `WidthInBytes` 是字节）。

`srcPos` / `dstPos` 同理：

- **指针侧** → 单位是字节；且**驱动拒绝非零的 `srcXInBytes` / `srcY`**
  （实测 `CUresult=1`）→ 官方同样返回 1；
- **array 侧** → 单位是该 array 的元素（要乘元素大小转成字节）；
- `srcPos.z`（深度方向）非零是**允许**的（实测返回 0）。

### B1.5 3D 的 `srcPtr.ysize` → 驱动的 `srcHeight`

| 条件 | 官方返回 |
| --- | --- |
| `ysize >= extent.height` | 0 |
| `ysize == 0` 且 `depth == 1` | 0（驱动文档：may be 0 if Depth==1） |
| `ysize == 0` 且 `depth > 1` | **12**（`cudaErrorInvalidPitchValue`） |
| `0 < ysize < extent.height` | **12** |

`srcPtr.xsize` **完全被忽略**（0 / 256 / 999 都不影响结果）。

### B1.6 3D 的字段互斥

官方文档 `cuda_runtime_api.h:5476`：「must specify one of `srcArray` or `srcPtr`
and one of `dstArray` or `dstPtr`. Passing more than one non-zero source or
destination will cause `cudaMemcpy3D()` to return an error.」

实测：两者同时非 0 → **1**；两者同时为 0 → 也是 **1**。

### B1.7 默认流语义：**legacy**（不是 per-thread）

> 这是本批**最容易做错**的一点（任务书 §3.4 / §4.1 第 2 条）。

做法：在一个**阻塞流**上跑一个长时间占用的内核（自旋，**带全局写副作用**），
再测「async 拷贝 + 事件同步」的耗时：

| 场景 | 耗时 | 结论 |
| --- | --- | --- |
| 自旋内核单独 | 405.6 ms | 标尺 |
| `stream = 0`（默认流） | **339.53 ms** | **被阻塞 → 串行 → legacy** |
| `stream = cudaStreamPerThread` | **0.07 ms** | 不被阻塞 → per-thread |
| `stream = cudaStreamLegacy` | **338.85 ms** | 被阻塞 → legacy |
| 普通阻塞流（对照） | 0.06 ms | 不被阻塞 |

交叉验证（确定性）：
`cudaStreamBeginCapture(0)` → **900**（`cudaErrorStreamCaptureUnsupported`，
legacy 流不允许被捕获）；`cudaStreamBeginCapture(cudaStreamPerThread)` → **0**。

→ **实现把 `stream == 0` 映射成 `CU_STREAM_LEGACY(0x1)`**（不能直接传 0）。

### B1.8 `cudaMemcpy3DBatchAsync` 的三条硬约束

| 场景 | 官方返回 |
| --- | --- |
| 真实流 / `cudaStreamPerThread` | 0 |
| **默认流（0）** | **1** |
| **`cudaStreamLegacy`** | **1** |
| 顶层 `flags != 0` | **1** |
| `numOps == 0` | **1** |
| `opList == NULL` | **1** |

（官方文档亦然：`hStream - The stream to enqueue the operations in.
Must not be default NULL stream.`）

### B1.9 `cudaMemcpy3DPeer`

`cudaMemcpy3DPeerParms` 里**没有 kind 字段** → 两侧的内存类型只能**按指针推断**。

| 场景 | 官方返回 |
| --- | --- |
| 参数为 NULL | 1 |
| `dstDevice = 7`（不存在） | **101**（`cudaErrorInvalidDevice`） |
| 源是**宿主**指针、目的设备指针、`srcDevice == dstDevice == 0` | **1** |
| 源与目的**都是设备**指针、`srcDevice == dstDevice == 0` | **0** |

→ **peer 路径要求指针是设备内存**（比 1D 的 `cudaMemcpyPeer` 严：后者同设备返回 0）。
→ 设备编号的校验**在**指针校验**之前**（`dstDevice=7` + 宿主源 → 101 而不是 1）。

### B1.10 2D 的 pitch 检查与 NULL 句柄

| 场景 | 官方返回 |
| --- | --- |
| `dpitch < width`（拷贝非空） | **12** |
| `spitch < width`（拷贝非空） | **12** |
| `dpitch < width` 但 `width == 0` 或 `height == 0` | 0（空拷贝不检查） |
| `cudaMemcpy2DToArray` dst = NULL | **400**（`cudaErrorInvalidResourceHandle`） |
| `cudaMemcpy2DFromArray` src = NULL | **400** |
| `cudaMemcpy2DArrayToArray` src = NULL | **400** |
| `cudaMemcpy2DArrayToArray` dst = NULL | **1**（不对称！实测如此） |
| `cudaMemcpy2D` dst / src = NULL | 1 |

## B2. CUDA 13.0 的驱动 API 形态（与老文档不同）

⚠️ **驱动侧不再是标量参数，而是结构体指针**；也**没有 `kind`**：

| runtime | 驱动（CUDA 13.0） |
| --- | --- |
| `cudaMemcpy2D(...)` | `cuMemcpy2D_v2(const CUDA_MEMCPY2D*)` |
| `cudaMemcpy2DAsync(...)` | `cuMemcpy2DAsync_v2(const CUDA_MEMCPY2D*, CUstream)` |
| `cudaMemcpy2DFromArray` / `ToArray` / `ArrayToArray` | **驱动没有这三个** → 用 `memorytype = ARRAY` + `srcArray`/`dstArray` 表达 |
| `cudaMemcpy3D(...)` | `cuMemcpy3D_v2(const CUDA_MEMCPY3D*)` |
| `cudaMemcpy3DAsync(...)` | `cuMemcpy3DAsync_v2(const CUDA_MEMCPY3D*, CUstream)` |
| `cudaMemcpy3DBatchAsync(...)` | `cuMemcpy3DBatchAsync_v2(size_t, CUDA_MEMCPY3D_BATCH_OP*, unsigned long long, CUstream)` |
| `cudaMemcpy3DPeer(...)` | `cuMemcpy3DPeer(const CUDA_MEMCPY3D_PEER*)` |

⚠️ **必须用 `_v2` 形态**：驱动同时导出 `cuMemcpy2D`（v1，字段是 `unsigned int`）
与 `cuMemcpy2D_v2`（字段是 `size_t`）→ **用错会静默读到错位的字段**。

驱动的 `CUmemorytype`（HOST=1 / DEVICE=2 / ARRAY=3 / UNIFIED=4）代替了
runtime 的 `kind`；`CUDA_MEMCPY2D` / `CUDA_MEMCPY3D` 的
`WidthInBytes` / `srcXInBytes` **一律是字节**。

## B3. 实现方式（逐个）

| 符号 | 实现方式 | 理由 |
| --- | --- | --- |
| `cudaMemcpy2D` | **自研（驱动 API）** | 官方就是 `cuMemcpy2D_v2` 的薄封装；字节级等价 |
| `cudaMemcpy2DAsync` | **自研（驱动 API）** | 同上；默认流映射成 legacy（§B1.7） |
| `cudaMemcpy2DFromArray` | **自研（驱动 API）** | 用 `memorytype = ARRAY` 表达 |
| `cudaMemcpy2DFromArrayAsync` | **自研（驱动 API）** | 同上 |
| `cudaMemcpy2DToArray` | **自研（驱动 API）** | 同上 |
| `cudaMemcpy2DToArrayAsync` | **自研（驱动 API）** | 同上 |
| `cudaMemcpy2DArrayToArray` | **自研（驱动 API）** | 两侧都是 ARRAY |
| `cudaMemcpy3D` | **自研（驱动 API）** | 结构体**逐字段搬运**（`cudaMemcpy3DParms` ↔ `CUDA_MEMCPY3D`） |
| `cudaMemcpy3DAsync` | **自研（驱动 API）** | 同上 |
| `cudaMemcpy3DBatchAsync` | **自研（驱动 API）** | 操作数列表**逐字段搬运**（布局用 `static_assert` 钉死） |
| `cudaMemcpy3DPeer` | **自研（驱动 API）** | device → primary context 用 `cuDevicePrimaryCtxRetain` 换算 |
| `cudaMemcpy3DPeerAsync` | **自研（驱动 API）** | 同上 |

### B3.1 驱动 API 全部 dlsym

构建期**绝不**引用 `cuMemcpy*` —— 那会给产物新增 `NEEDED libcuda.so.1`
→ 违反 ADR-002「产物不得 NEEDED 任何可被替换的库」。
做法与 `src/kernels/gemm_launcher.cc`、`runtime_occupancy.cc` 相同：
运行时 `dlopen("libcuda.so.1")` + `dlsym`，进程内只解析一次。

### B3.2 结构体逐字段搬运（不直接强转指针）

`cudaMemcpy3DParms` ↔ `CUDA_MEMCPY3D` 是「同一个东西的两种口味」，**字段宽度与
偏移都可能不同** → 一律**逐字段搬**，并用 `static_assert(sizeof + offsetof)`
把布局钉死（换 CUDA 版本时布局一漂就编译期报错）。

`cudaMemcpy3DBatchOp` ↔ `CUDA_MEMCPY3D_BATCH_OP` 的布局**逐字段相同**
（实测：gcc + `offsetof`），同样用 `static_assert` 钉死。

### B3.3 array 的元素大小

3D 的 `extent` / `pos` 在有 array 参与时以「array 元素」为单位 → 转成驱动的
字节数时要乘元素大小。元素大小用**转发层**问官方那一份 `cudaArrayGetInfo`
（`ResolveAs`，**不计入**转发层的调用计数）→ `x*y*z*w` 位（0 视为 1）。

## B4. 验证

| 验证 | 结果 |
| --- | --- |
| 12 个符号在产物里的绑定 | **各有一条 `T`**（`nm -D --defined-only` 实测） |
| 生成的兜底桩文件里这 12 个符号 | **各 0 次** |
| 产物里有没有 UND 的驱动符号 | **0 个**（`nm -D --undefined-only`） |
| 产物 `DT_NEEDED` | 只有 `libstdc++` / `libgcc_s` / `libc` / `ld-linux` —— **没有 `libcuda.so.1`** |
| libcudart 的 T/W | T **79**（原 66，+12 符号 +1 观测钩子）· W **346**（原 358，-12） |
| 单元测试 | **274 通过 / 0 失败 / 2 跳过**（基线 260/0/2 → **+14 通过**；本文件 16 个用例） |
| 官方 4 件 sha256 | **未变**（与 PM 基线逐字节一致） |

单元测试清单（`tests/unit/cudart/test_cudart_runtime_memcpy_2d3d.cc`）：

| 用例 | 判据 |
| --- | --- |
| `ProductExportsTwelveStrongDefinitions` | 12 个符号都 `STB_GLOBAL`（强定义，不是弱桩） |
| `ProductHasNoLinkTimeDriverDependency` | 产物 `.dynsym` 里没有驱动符号的 UND 条目 |
| `Memcpy2DBytesMatchOfficialExactly` | 9 组 (w/h/pitch/kind) 的目标缓冲区**逐字节相等**（含 padding） |
| `Memcpy2DErrorPathsMatchOfficial` | 12 条错误路径的返回码**完全相等**（NULL / pitch / kind 越界 / kind 与指针类型不符） |
| `Memcpy2DAsyncBytesMatchOfficialExactly` | async 版逐字节相等 |
| `Memcpy2DArrayVariantsMatchOfficialExactly` | ToArray / FromArray / ArrayToArray 逐字节相等 |
| `Memcpy2DArrayErrorPathsMatchOfficial` | array 变体的 kind 越界 / NULL 句柄 / 偏移越界：返回码完全相等 |
| `Memcpy3DBytesMatchOfficialExactly` | 3D 拷贝逐字节相等 |
| `Memcpy3DErrorPathsMatchOfficial` | NULL 参数 / kind 越界 / 字段互斥 / ysize 规则 / srcPos 偏移：返回码完全相等 |
| `Memcpy3DWithArrayOperandMatchesOfficial` | 3D + array 操作数逐字节相等；并验证「extent 以数组元素为单位」（float 数组写 16 个 float） |
| `Memcpy3DAsyncMatchesOfficial` | async 版逐字节相等 |
| `Memcpy3DBatchAsyncMatchesOfficial` | 批量拷贝逐字节相等 + 5 条硬约束的错误码 |
| `Memcpy3DPeerErrorPathsMatchOfficial` | peer 的 NULL 参数 / 不存在的设备 / 宿主指针 / 设备指针：返回码完全相等 |
| `DefaultStreamIsLegacyNotPerThread` | **默认流必须是 legacy**：被阻塞流拖住（> 50 ms），per-thread 不被拖住（< 50 ms） |
| `LocalImplementationIsUsed` | 观测钩子计数 +1 → 证明走的是**本地路径**而不是转发 |
| `ProductSymbolBelongsToUsNotToOfficialCopy` | 产物里这 12 个符号的归属是**我们**，不是官方那一份 |

## B5. 已知限制（如实记录）

| 场景 | 说明 |
| --- | --- |
| **peer 拷贝的成功路径** | 本机只有 **1 张卡**（RTX 4070 Laptop）→ 无法开 peer access → **成功路径无法在本机验证**。本批证明的是「错误路径两侧完全一致」+「同设备的设备→设备拷贝两侧一致」。真正的跨卡 peer 拷贝需要一台多 GPU 机器（已列入交付说明的请求项）。 |
| 3D + array 的元素大小 | 用官方 `cudaArrayGetInfo` 的 `x*y*z*w` 位数换算。对**压缩格式**（BC1/BC2/…）与 YUV 平面格式（NV12/P010/…），`cudaArrayGetInfo` 的 `x/y/z/w` 不代表真实的元素字节数 → 3D + 这类 array 的拷贝可能不正确（**未实测**）。 |

## B6. 相关文件

| 文件 | 内容 |
| --- | --- |
| `src/libcudart/runtime/runtime_memcpy_2d3d.cc` | 12 个入口（自研）+ 驱动 API 的 dlsym + kind/memorytype 翻译 + 结构体逐字段搬运 + 布局 static_assert |
| `src/libcudart/runtime/runtime_memcpy_2d3d.h` | 内部接口（观测钩子） |
| `tests/unit/cudart/test_cudart_runtime_memcpy_2d3d.cc` | 16 个用例（含与官方的**逐字节**比对） |

---

# 附加三节 · 「默认流变体」这一族：26 个 `_ptsz` / `_ptds`

> 任务：`T-m7-runtime-default-stream-variants` · 登记 ID `SA-0034`
> 分支：`13_0` · 基线：CUDA 13.0（官方 `libcudart.so.13`，sha256 `96c42e41…`）
> 落点：`src/libcudart/runtime/runtime_default_stream_variants.cc` / `.h`
> 实测环境：WSL2 Ubuntu-24.04 · CUDA 13.0（`/usr/local/cuda-13.0`）·
> GPU RTX 4070 Laptop（sm_89）· 官方库 = **改名副本**（`libcudart.so.13.real`，
> DT_SONAME 已改）· **未替换任何官方文件**。

## C0. 这一批在解决什么

CUDA 13.0 的 runtime 为每个「可能隐式用默认流」的函数导出了**两个额外变体**。
官方头文件（`cuda_runtime_api.h:158-236`）在 `CUDA_API_PER_THREAD_DEFAULT_STREAM`
打开时把它们展开出来：

| 后缀 | 覆盖的函数形态 | 官方头文件里的展开 |
| --- | --- | --- |
| `_ptsz` | **带 stream 参数**的 | `#define cudaMemcpyAsync __CUDART_API_PTSZ(cudaMemcpyAsync)` |
| `_ptds` | **不带 stream 参数**的同步函数 | `#define cudaMemcpy __CUDART_API_PTDS(cudaMemcpy)` |

基名（无后缀）用的是 **legacy 默认流**（SA-0031 实测）。变体改的是「默认流」的含义。

| 符号 | 之前 | 之后 |
| --- | --- | --- |
| 16 个 `_ptsz` | W（弱桩） | **T**（15 个自研 + 1 个转发） |
| 10 个 `_ptds` | W（弱桩） | **T**（转发官方的同名变体，见 §C2.3） |

> 另有 **42 个变体**（`cudaFreeAsync_ptsz` / `cudaMallocAsync_ptsz` /
> `cudaGraphLaunch_ptsz` / …）的**基名还没自研** → 不在本批，等基名落地后跟进。

## C1. 官方实测行为（不是推测）

> ⚠ 任务书 §二 问「`_ptds` 到底改了什么」「驱动常量是哪个？—— **要测，别猜**」。
> 下面每一条都是**实测**得到的（探针程序跑在官方**改名副本**上，只链接、不替换）。

### C1.1 测法（复用 SA-0031 的自旋内核标尺）

- **自旋内核必须带全局写副作用**（`st.global`）：纯计数循环会被驱动的 JIT
  **优化掉**（SA-0031 实测 3e8 次与 2e10 次耗时都是 ~1 ms → 循环根本没跑）。
- **标尺**：自旋内核约 **170 ms**；门槛取 **50 ms**（噪声约 1 ms → 区分度足够）。
- **每个测量独立进程**：sticky error 只能取走不能还原 → 一次污染毁掉后续测量。
- 测量程序用 `setvbuf(_IONBF)`：stdout 管道缓冲会在段错误时吞掉全部输出。

### C1.2 实测表（**PM 拿这张表做差分期望值**）

| 场景（自旋内核排在哪条流上） | 基名(stream=0) | `_ptsz`(stream=0) | `_ptds` |
| --- | --- | --- | --- |
| legacy 默认流 | **170 ms（被阻塞）** | 0.01 ms（不被阻塞） | — |
| 阻塞流（`cudaStreamCreate`） | **170 ms（被阻塞）** | 0.01 ms（不被阻塞） | — |
| per-thread 默认流 | 170 ms（被阻塞） | 170 ms（被阻塞） | — |
| non-blocking  | 0.00 ms | 0.00 ms | — |
| **别的线程**的 per-thread 流 | 219 ms（被阻塞） | — | **0.09 ms（不被阻塞）** |
| 查询 legacy 是否有活（`cudaStreamQuery`） | **600**（NotReady） | **0**（Success） | — |

`_ptds` 单独测（`cudaMemcpy_ptds`，**固定内存** / **可分页内存** 两条路径）：

| 场景 | 基名 `cudaMemcpy` | `_ptds` `cudaMemcpy_ptds` |
| --- | --- | --- |
| legacy 流上有活（**固定**内存） | 189 ms（被阻塞） | **165 ms（被阻塞）** |
| 阻塞流上有活（**固定**内存） | 190 ms（被阻塞） | **0.07 ms（不被阻塞）** |
| per-thread 流上有活（**固定**内存） | 172 ms（被阻塞） | 167 ms（被阻塞） |
| legacy 流上有活（**可分页**内存） | 227 ms（被阻塞） | **0.04 ms（不被阻塞）** |
| 阻塞流上有活（**可分页**内存） | 164 ms（被阻塞） | 0.03 ms（不被阻塞） |
| per-thread 流上有活（**可分页**内存） | 165 ms（被阻塞） | 165 ms（被阻塞） |
| **别的线程**的 per-thread 流 | 165 ms（被阻塞） | 0.03 ms（不被阻塞） |

**⇒ 三条结论：**

1. **`_ptsz` 的规则 = 「把 `stream == cudaStreamDefault(0)` 换成
   `cudaStreamPerThread(0x2)`，其余原样透传」。**
   四个场景逐项吻合「`_ptsz`(0) ≡ 基名 + `cudaStreamPerThread`」。
2. **`cudaStreamLegacy(0x1)` 被原样透传**：实测 `_ptsz`(stream=cudaStreamLegacy)
   仍被阻塞流拖住（165 ms）→ 与「基名 + `cudaStreamLegacy`」相同。
3. **`_ptds` 的排队语义 = 「与调用线程自己的 per-thread 默认流排序」**：
   等 legacy 上的活、等本线程 per-thread 上的活；**不等**阻塞流上的活、
   **不等**别的线程的 per-thread 流上的活。

### C1.3 CUDA 13.0 **没有**「per-device 默认流」的公开句柄

> 任务书问「驱动常量是哪个？」→ **答案是：不存在。**

实测 `grep -rn "PerDevice" /usr/local/cuda-13.0/targets/x86_64-linux/include/*.h`
→ **0 命中**。CUDA 13.0 只有：

| 头文件 | 常量 | 值 |
| --- | --- | --- |
| `driver_types.h` | `cudaStreamDefault` / `cudaStreamLegacy` / `cudaStreamPerThread` | `0x00` / `0x1` / `0x2` |
| `cuda.h` | `CU_STREAM_DEFAULT` / `CU_STREAM_LEGACY` / `CU_STREAM_PER_THREAD` | `0x0` / `0x1` / `0x2` |

→ **没有 `cudaStreamPerDevice`** → 「per-device 默认流」在用户程序里**无法命名**。

### C1.4 其它实测事实

| 事实 | 实测 |
| --- | --- |
| `cudaStreamGetFlags` 对三条特殊流 | 全是 `0x0`（`_ptsz` 与基名相同） |
| `cudaStreamBeginCapture(0)` | **900**（legacy 不可捕获） |
| `cudaStreamBeginCapture(cudaStreamPerThread)` | **0** |
| `cudaStreamIsCapturing_ptsz(0)` | `rc=0`，status=`0`（None） |
| `cudaGetDriverEntryPointByVersion` 与其 `_ptsz` 变体 | **逐项相同**（正常符号 `rc=0`/指针非空/status=0；不存在的符号 `rc=0`/指针为空/status=1） |
| `cudaMemcpy3DBatchAsync` 与其 `_ptsz` 变体（stream=0） | **都返回 1** → 官方的 `_ptsz` 变体**也拒绝默认流**（而基名接受 `cudaStreamPerThread`） |
| `cudaMemcpy_ptds` / `cudaMemcpyAsync` 的错误码 | 完全一致（NULL 目的 → 1；kind 越界 → 21；count=0 + NULL 指针 → 0；D2D 重叠 → 1） |
| `cudaLaunchKernelExC(nullptr, …)` | **直接段错误**（基名与 `_ptsz` 变体**都**段错误 → 官方没有空指针检查） |

## C2. 实现

### C2.1 `_ptsz`（15 个，自研）：**基名 + 换掉默认流的含义**

```
stream == cudaStreamDefault(0)  →  cudaStreamPerThread(0x2)
其余（含 cudaStreamLegacy(0x1)） →  原样透传
```

实现 = **翻译参数后调用我们自己的基名实现**（基名再转发给官方）。
这就是任务书 §3.2「每个变体 = 基名实现 + 换掉「默认流」的含义」的字面实现。

`cudaLaunchKernelExC_ptsz` 的流在 **`cudaLaunchConfig_t::stream`** 里面 →
翻译的是它；而且**不改调用方的结构体**（`config` 是 `const` 指针 → 复制一份改副本）。

### C2.2 `cudaMemcpy3DBatchAsync_ptsz`（1 个，转发）

官方对这个 API 的 `_ptsz` 变体**仍然拒绝默认流**（实测 stream=0 → 1，与基名一致）。
若按规则把 0 翻译成 per-thread → 会与官方**分道扬镳** → 这个符号**转发**官方的
`_ptsz`（保证逐位一致）。

### C2.3 `_ptds`（10 个，转发）——**为什么不能自研**

`_ptds` 的排队语义（§C1.2）要用**公开 API**复现，唯一能表达它的写法是
「在 `cudaStreamPerThread` 上下发 + 等它」。但实测这条路**与官方不同**：

| 场景 | 官方 `cudaMemcpy_ptds` | 公开写法（`cudaMemcpyAsync(…, cudaStreamPerThread)` + 同步） |
| --- | --- | --- |
| legacy 流上有活（**可分页**内存） | **0.04 ms（不等）** | **170 ms（要等）** |

原因：CUDA 对「**可分页**主机内存的异步拷贝」会先做一次**流同步**（公开文档口径：
"For transfers from pageable host memory to device memory, a stream sync is performed
before the copy is initiated"）→ 公开写法会等 legacy；而官方 `_ptds` 在可分页内存上
**不等**。

⇒ 自研会引入**可观测的排队语义差异**（任务书 §4.5 要求「与官方**完全一致**」）
⇒ 这一族**转发**官方的 `_ptds` 符号。

另有一条**独立**的理由：**「per-device 默认流」在 CUDA 13.0 没有公开句柄**
（§C1.3）→ 用户程序无法命名它，我们也就无法在公开 API 里表达「与它排序」。

### C2.4 ABI 守卫

变体的参数列表与对应基名**逐字相同**（官方只是 `#define api api##_ptsz` 改名），
但官方头文件**只在 `CUDA_API_PER_THREAD_DEFAULT_STREAM` 打开时**才声明它们，
而那个宏一旦打开**基名就被 `#define` 掉了** → 同一个 TU 里拿不到「基名 + 变体」
两套声明。

本项目的做法（`runtime_default_stream_variants.h`）：

- 变体的声明由我们**补**（参数列表 = 对应基名，逐字照抄）；
- `.cc` 里 **26 条 `static_assert`** 断言「变体类型 == 基名类型」
  → **抄错一个字段就是编译错误**，不会变成静默的 ABI 漂移。

## C3. 实现细节

| 事项 | 做法 |
| --- | --- |
| 签名**必须写在一行** | `gen_forwarders.py` 的 `discover_implemented()` 靠行扫描识别强定义；写成多行会被当成「没实现」→ 又生成一份弱桩 → 排查时极易误判（本项目已有三个 Agent 踩过）。实测：生成器已把这 26 个列入「已由本项目实现（不生成弱桩）」 |
| 计数 | 变体走**本地路径** → `RecordCall(..., forwarded=false)` + 观测钩子 `opencuda_cudart_default_stream_variant_local_count`；转发的那 11 个由转发层自动计数（`forwarded=true`） |
| 转发不自递归 | 转发一律走 `opencuda::forward::ForwardCallInLibrary` / `ResolveAs` |
| 错误码透传 | 不改写、不预填、不兜底；官方返回什么就返回什么 |

## C4. 验证

| 验证 | 结果 |
| --- | --- |
| 26 个符号在产物里的绑定 | **各有一条 `T`**（`nm -D --defined-only` 实测） |
| 生成的兜底桩文件里这 26 个符号 | **各 0 次** |
| 产物 `DT_NEEDED` | 只有 `libstdc++` / `libgcc_s` / `libc` / `ld-linux` —— **没有 `libcuda.so.1`** |
| libcudart 的 T/W | T **106**（原 79，+26 符号 +1 观测钩子）· W **320**（原 346，-26） |
| 单元测试 | **333 通过 / 0 失败 / 2 跳过**（基线 274/0/2 → **+59 通过**） |
| **官方 vs 我们**的 64 项测量对比（同一条件、同一探针） | **逐项一致**：返回码全部相同；「被阻塞 / 不被阻塞」的判定**全部相同**（绝对耗时有噪声，分类无差异） |
| 官方 4 件 sha256 | **未变**（与 PM 基线逐字节一致） |

单元测试清单（`tests/unit/cudart/test_cudart_runtime_default_stream_variants.cc`，59 个用例）：

| 用例 | 判据 |
| --- | --- |
| `ProductExportsTwentySixStrongDefinitions` | 26 个符号都 `STB_GLOBAL`（强定义，不是弱桩） |
| `ProductSymbolsBelongToUsNotToOfficialCopy` | 产物里这 26 个符号的归属是**我们**，不是官方那一份 |
| 每个变体的 `…NormalPath`（26 个） | 与官方**并排调用**：返回码完全相等；能比数据的**逐字节相等** |
| 每个变体的 `…ErrorPath`（26 个） | 错误路径的返回码**精确等于**官方（NULL 参数 / 非法 pitch / kind 越界 / NULL 句柄 / 越界偏移 …） |
| `PtszDefaultStreamIsPerThreadNotLegacy` | `_ptsz`(0) **不被**阻塞流拖住（< 50 ms），而基名(0) **被**拖住（> 50 ms）→ 证明「变体 ≠ 基名」 |
| `PtszLegacyStreamIsPassedThrough` | `_ptsz`(cudaStreamLegacy) **仍被**阻塞流拖住 → 证明 legacy 是原样透传 |
| `PtdsIsNotOrderedWithBlockingStreams` | `_ptds` 不被阻塞流拖住（与官方一致），基名被拖住（对照组） |
| `PtdsIsOrderedWithCallingThreadPerThreadStream` | `_ptds` **被**本线程 per-thread 流上的活拖住（与官方一致） |
| `LocalCounterProvesSelfImplementedPtszPath` | 观测钩子计数 +1 → 证明走的是**本地路径**（翻译 + 调基名）而不是转发官方的 `_ptsz` |

## C5. 已知限制（如实记录）

| 场景 | 说明 |
| --- | --- |
| **`_ptds` 这一族是转发** | 10 个符号里的排队语义**无法用公开 API 逐位复现**（§C2.3）→ 转发是当前唯一能保证「与官方逐位一致」的做法。ADR-006 要求终局「全部自研」→ **这一族需要后续专门处理**（可能的方向：驱动 API 层面自己实现 per-device 默认流 + 复刻官方的可分页内存暂存路径）。 |
| **launch 族的「成功路径」未验证** | 本项目是**纯 g++** 编译（CMake 刻意不 `enable_language(CUDA)`），拿不到合法的 **host 端 kernel 桩** → `cudaLaunchKernel_ptsz` / `cudaLaunchKernelExC_ptsz` 只能用 `nullptr` 探（两边都返回 98）。**流翻译本身**由共享的 `TranslateDefaultStream()` 保证，并由 stream 族的语义用例间接覆盖。 |
| **`cudaMemcpyToSymbol_ptds` / `cudaMemcpyFromSymbol_ptds` 只比了返回码** | 同样因为没有 `.cu` 通道 → 拿不到合法的 `__device__` 符号 → 只能比「同一个非法符号 → 同一个错误码」。 |
| **peer 族的成功路径** | 本机只有 **1 张卡** → 无法开 peer access → 只能比错误码（与 SA-0032 同一限制）。 |
| **`_ptds` 的「per-device」命名** | 官方头文件用 `_ptds` 这个名字，但**实测**它的排队语义 = 「与调用线程自己的 per-thread 默认流排序」（§C1.2）。本项目**按实测**实现，不按名字推断。 |
| **`cudaLaunchKernelExC(nullptr, …)` 会段错误** | 官方**没有**空指针检查（基名与 `_ptsz` 变体都段错误）→ 我们也**不**加检查（加了就会与官方不一致）。 |

## C6. 相关文件

| 文件 | 内容 |
| --- | --- |
| `src/libcudart/runtime/runtime_default_stream_variants.cc` | 26 个入口（15 自研 + 11 转发）+ 默认流翻译 + 26 条 ABI `static_assert` |
| `src/libcudart/runtime/runtime_default_stream_variants.h` | 变体声明（类型 = 对应基名）+ `TranslateDefaultStream()` + 观测钩子 |
| `tests/unit/cudart/test_cudart_runtime_default_stream_variants.cc` | 59 个用例（含与官方的**逐字节**比对 + **自旋内核标尺**的流语义用例） |

---

# 附加四节 · 「默认流变体」的**权威清单**（PM 补）

> 记录于 2026-12-04。来源：**CUDA 13.0 公开头文件**（`cuda_runtime_api.h` 第 158-165 行
> 的宏定义 + 后续逐个 `#define`）—— **公开信息，非逆向**。

## C7. 官方头文件里的改名机制

```c
#if defined(CUDA_API_PER_THREAD_DEFAULT_STREAM) || defined(__CUDA_API_VERSION_INTERNAL)
    #define __CUDART_API_PER_THREAD_DEFAULT_STREAM
    #define __CUDART_API_PTDS(api) api ## _ptds
    #define __CUDART_API_PTSZ(api) api ## _ptsz
#else
    #define __CUDART_API_PTDS(api) api
    #define __CUDART_API_PTSZ(api) api
#endif
```

随后逐个 `#define <基名> __CUDART_API_PTDS(<基名>)` / `__CUDART_API_PTSZ(<基名>)`。

**所以「官方导出了哪些变体」这件事，头文件里有权威答案** —— 不用靠数导出表来猜口径。

| 后缀 | 覆盖的函数形态 | 计数（去重） |
| --- | --- | --- |
| `_ptds` | **不带 stream 参数**的同步函数（内部用的「默认流」改成 per-device） | **15** |
| `_ptsz` | **带 stream 参数**的函数（`stream == cudaStreamDefault(0)` 解释成 per-thread） | **53** |
| **合计** | | **68** |

> ⚠️ `cudaLaunchKernel` 与 `cudaLaunchKernelExC` 在改名表里**各出现两次**
> （模板版 + C 版）→ 去重后是 **68 个变体**，不是 68。

## C8. 清单与当前进度

### C8.1 `_ptds`（15 个）

| 变体 | 当前 |
| --- | --- |
| `cudaMemcpy_ptds` | **T** |
| `cudaMemcpy2D_ptds` | **T** |
| `cudaMemcpy2DArrayToArray_ptds` | **T** |
| `cudaMemcpy2DFromArray_ptds` | **T** |
| `cudaMemcpy2DToArray_ptds` | **T** |
| `cudaMemcpy3D_ptds` | **T** |
| `cudaMemcpy3DPeer_ptds` | **T** |
| `cudaMemcpyArrayToArray_ptds` | — |
| `cudaMemcpyFromArray_ptds` | — |
| `cudaMemcpyFromSymbol_ptds` | **T** |
| `cudaMemcpyToArray_ptds` | — |
| `cudaMemcpyToSymbol_ptds` | **T** |
| `cudaMemset_ptds` | **T** |
| `cudaMemset2D_ptds` | — |
| `cudaMemset3D_ptds` | — |

### C8.2 `_ptsz`（53 个）

| 变体 | 当前 |
| --- | --- |
| `cudaEventRecord_ptsz` | **T** |
| `cudaEventRecordWithFlags_ptsz` | — |
| `cudaFreeAsync_ptsz` | — |
| `cudaGetDriverEntryPoint_ptsz` | — |
| `cudaGetDriverEntryPointByVersion_ptsz` | **T** |
| `cudaGraphInstantiateWithParams_ptsz` | — |
| `cudaGraphLaunch_ptsz` | — |
| `cudaGraphUpload_ptsz` | — |
| `cudaLaunchCooperativeKernel_ptsz` | — |
| `cudaLaunchHostFunc_ptsz` | — |
| `cudaLaunchKernel_ptsz` | **T** |
| `cudaLaunchKernelExC_ptsz` | **T** |
| `cudaMallocAsync_ptsz` | — |
| `cudaMallocFromPoolAsync_ptsz` | — |
| `cudaMemDiscardAndPrefetchBatchAsync_ptsz` | — |
| `cudaMemDiscardBatchAsync_ptsz` | — |
| `cudaMemPrefetchAsync_ptsz` | — |
| `cudaMemPrefetchBatchAsync_ptsz` | — |
| `cudaMemcpy2DAsync_ptsz` | **T** |
| `cudaMemcpy2DFromArrayAsync_ptsz` | **T** |
| `cudaMemcpy2DToArrayAsync_ptsz` | **T** |
| `cudaMemcpy3DAsync_ptsz` | **T** |
| `cudaMemcpy3DBatchAsync_ptsz` | **T** |
| `cudaMemcpy3DPeerAsync_ptsz` | **T** |
| `cudaMemcpyAsync_ptsz` | **T** |
| `cudaMemcpyBatchAsync_ptsz` | — |
| `cudaMemcpyFromArrayAsync_ptsz` | — |
| `cudaMemcpyFromSymbolAsync_ptsz` | — |
| `cudaMemcpyToArrayAsync_ptsz` | — |
| `cudaMemcpyToSymbolAsync_ptsz` | — |
| `cudaMemset2DAsync_ptsz` | — |
| `cudaMemset3DAsync_ptsz` | — |
| `cudaMemsetAsync_ptsz` | **T** |
| `cudaSignalExternalSemaphoresAsync_ptsz` | — |
| `cudaStreamAddCallback_ptsz` | — |
| `cudaStreamAttachMemAsync_ptsz` | — |
| `cudaStreamBeginCapture_ptsz` | — |
| `cudaStreamBeginCaptureToGraph_ptsz` | — |
| `cudaStreamCopyAttributes_ptsz` | — |
| `cudaStreamEndCapture_ptsz` | — |
| `cudaStreamGetAttribute_ptsz` | — |
| `cudaStreamGetCaptureInfo_ptsz` | — |
| `cudaStreamGetDevice_ptsz` | — |
| `cudaStreamGetFlags_ptsz` | **T** |
| `cudaStreamGetId_ptsz` | — |
| `cudaStreamGetPriority_ptsz` | — |
| `cudaStreamIsCapturing_ptsz` | **T** |
| `cudaStreamQuery_ptsz` | **T** |
| `cudaStreamSetAttribute_ptsz` | — |
| `cudaStreamSynchronize_ptsz` | **T** |
| `cudaStreamUpdateCaptureDependencies_ptsz` | — |
| `cudaStreamWaitEvent_ptsz` | — |
| `cudaWaitExternalSemaphoresAsync_ptsz` | — |

> **T** = 我们自己有强定义；**—** = 仍是转发（基名尚未自研，或本批未覆盖）。

## C9. 这份清单怎么用

1. **下一批的清单直接从这里取** —— 不再靠「数导出表里带 `_ptsz`/`_ptds` 的符号」来猜口径；
2. 每个变体的**基名**落地后，变体就是「翻译默认流 → 调我们的基名」；
3. **例外**：`cudaMemcpy3DBatchAsync_ptsz`（官方对它**仍拒绝**默认流 → 不能套用
   「`_ptsz` 一律把 0 翻译成 per-thread」这条规则，见 §C2.2）；
4. **`_ptds` 的 10 个符号无法自研**（CUDA 13.0 没有 per-device 默认流的公开句柄，
   且唯一可行的公开写法在「可分页主机内存」路径上排队语义不同）→ 见 §C2.3 与 §C5。

---

# 附加五节 · CUDA Graph「捕获 → 实例化 → 启动」必需链：从转发（W）变成自研（T）

> 任务：`T-m7-runtime-graph-capture-chain` · 登记 ID `SA-0035`
> 分支：`13_0` · 基线：CUDA 13.0（官方 `libcudart.so.13`，sha256 `96c42e41…`）
> 落点：`src/libcudart/graph/graph_capture_chain.cc` / `.h`
> 实测环境：WSL2 Ubuntu-24.04 · CUDA 13.0（`/usr/local/cuda-13.0`）·
> GPU RTX 4070 Laptop（sm_89）· 官方库 = **改名副本**（`libcudart.so.13.real`，
> DT_SONAME 已改）· **未替换任何官方文件**。

## D0. 这一批在解决什么

CUDA Graph 是「把一串 kernel / 拷贝先录制成图、再一次性启动」的能力。
框架侧（PyTorch 的 `torch.cuda.graphs`、TF/XLA、cuDNN 的 graph API）依赖
「**捕获 → 实例化 → 启动**」这条链上的几个入口。

| 符号 | 之前 | 之后 | 干什么 |
| --- | --- | --- | --- |
| `cudaStreamBeginCapture` | W（转发） | **T（自研）** | 让流进入捕获模式 |
| `cudaStreamEndCapture` | W | **T** | 结束捕获，把捕获到的图交出来 |
| `cudaStreamGetCaptureInfo` | W | **T** | 查捕获状态（**7 个出参**） |
| `cudaThreadExchangeStreamCaptureMode` | W | **T** | 交换本线程的捕获模式 |
| `cudaGraphGetNodes` | W | **T** | 取图里的节点 |
| `cudaGraphInstantiateWithFlags` | W | **T** | 把图实例化成可执行图 |
| `cudaGraphDestroy` | W | **T** | 销毁图 |
| `cudaGraphLaunch` | W | **T** | 在流上启动可执行图 |

> `cudaStreamIsCapturing` **已经是 `T`**（SA-0011 做的）→ 不在本批，
> 但它是「捕获是否成功」的事实来源。

产物的 T/W 变化（实测）：

| 指标 | 之前 | 之后 |
| --- | --- | --- |
| `libcudart.so.13` 导出符号 | 426 | **427** |
| 其中 **T**（我们的强实现） | 106 | **115**（+8 个符号 +1 个观测钩子） |
| 其中 **W**（转发兜底桩） | 320 | **312**（-8） |

## D1. 官方实测行为（不是推测）

### D1.1 捕获模式 / 捕获状态的枚举值（runtime 与 driver **逐值相同**）

| runtime（`driver_types.h`） | 值 | driver（`cuda.h`） | 值 |
| --- | --- | --- | --- |
| `cudaStreamCaptureModeGlobal` | 0 | `CU_STREAM_CAPTURE_MODE_GLOBAL` | 0 |
| `cudaStreamCaptureModeThreadLocal` | 1 | `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL` | 1 |
| `cudaStreamCaptureModeRelaxed` | 2 | `CU_STREAM_CAPTURE_MODE_RELAXED` | 2 |
| `cudaStreamCaptureStatusNone` | 0 | `CU_STREAM_CAPTURE_STATUS_NONE` | 0 |
| `cudaStreamCaptureStatusActive` | 1 | `CU_STREAM_CAPTURE_STATUS_ACTIVE` | 1 |
| `cudaStreamCaptureStatusInvalidated` | 2 | `CU_STREAM_CAPTURE_STATUS_INVALIDATED` | 2 |

### D1.2 错误路径的官方返回码（**实测**，不是文档措辞）

> 测法：官方件 = `cuda-real/libcudart.so.13.real`（改名副本）→ **只链接、不替换**。
> 每个场景在**独立的子进程**里跑（官方在某些输入下会段错误；
> 且**捕获状态是进程级的** → 不隔离会互相污染）。
> ⚠️ **不使用伪造句柄**（官方对伪造的图/执行句柄会段错误）→
> 错误路径只用「合法句柄 + 非法状态」。

| # | 场景 | 官方返回码 | 含义 | 我们返回 | 依据 |
| --- | --- | --- | --- | --- | --- |
| 1 | `cudaStreamBeginCapture(0 /*legacy 流*/, Global)` | **900** | `cudaErrorStreamCaptureUnsupported` | **900** | 驱动对 `CU_STREAM_LEGACY` 同样返回 900 |
| 2 | `cudaStreamBeginCapture(cudaStreamPerThread, Global)` | **0** | 成功 | **0** | 驱动对 `CU_STREAM_PER_THREAD` 返回 0 |
| 3 | `cudaStreamBeginCapture(普通流, mode=99 / 3 / -1)` | **1** | `cudaErrorInvalidValue` | **1** | **驱动自己校验 mode**（我们原样直传） |
| 4 | `cudaStreamEndCapture(不在捕获中的流, &graph)` | **401** | `cudaErrorIllegalState`，且 **pGraph 被写成 NULL** | **401** | 驱动的返回码与副作用都一致 |
| 5 | `cudaStreamEndCapture(捕获中的流, NULL)` | **0** | 允许 `pGraph` 为 NULL（图被泄漏，官方也一样） | **0** | 我们用局部变量接住再丢掉 |
| 6 | `cudaThreadExchangeStreamCaptureMode(&mode)` | **0** | 交换语义 | **0** | 见 §D1.3 |
| 7 | `cudaThreadExchangeStreamCaptureMode(NULL)` | **段错误！** | 官方与驱动都**没有**空指针检查 | **1**（不崩） | ⚠️ **本批唯一的差异**，见 §D4 |
| 8 | `cudaGraphGetNodes(NULL, NULL, &num)` | **1** | `cudaErrorInvalidValue`，**`num` 不被写** | **1** | 驱动返回 1 且不写 `num` |
| 9 | `cudaGraphGetNodes(g, NULL, NULL)` | **1** | `numNodes` 不能为 NULL | **1** | 同上 |
| 10 | `cudaGraphLaunch(NULL_exec, stream)` | **1** | `cudaErrorInvalidValue` | **1** | 驱动返回 1 |
| 11 | `cudaGraphDestroy(NULL)` | **1** | `cudaErrorInvalidValue` | **1** | 驱动返回 1 |
| 12 | `cudaGraphDestroy(已销毁的图)` | **1** | **不崩** | **1** | 驱动返回 1 |
| 13 | `cudaGraphInstantiateWithFlags(&exec, NULL, 0)` | **1** | `cudaErrorInvalidValue`，**`pGraphExec` 不被写** | **1** | 驱动返回 1 且不写 `pGraphExec` |
| 14 | `cudaGraphInstantiateWithFlags(&exec, g, 0)` | **0** | 成功 | **0** | |
| 15 | `cudaGraphInstantiateWithFlags(&exec, g, 1)` | **0** | flag 1 合法 | **0** | |
| 16 | `cudaGraphInstantiateWithFlags(&exec, g, 2)` | **1** | flag 2 非法 | **1** | 驱动自己校验 flag |
| 17 | `cudaGraphInstantiateWithFlags(&exec, g, 0xFFFF…FFFF)` | **1** | flag 越界 | **1** | 同上 |
| 18 | `cudaStreamGetCaptureInfo(非捕获流, 全出参)` | **0** | 只写 `status`；**其余出参一个都不写** | **0** | 见 §D1.4 |
| 19 | `cudaStreamGetCaptureInfo(非捕获流, 只有 status)` | **0** | 其余出参可为 NULL | **0** | 同上 |
| 20 | `cudaStreamGetCaptureInfo(非捕获流, 全 NULL 出参)` | **1** | `captureStatus_out` 不能为 NULL | **1** | 驱动返回 1 |
| 21 | `cudaStreamGetCaptureInfo(捕获中, 全出参)` | **0** | `status=1(Active)`、`id=<捕获号>`、`graph=<正在捕获的那张图>`、`dependencies=NULL`、`edgeData=NULL`、`numDependencies=0` | **0** | 同上 |
| 22 | 在**已经捕获中**的流上再 `cudaStreamBeginCapture` | **401** | `cudaErrorIllegalState` | **401** | 驱动返回 401 |

> ⚠️ **场景 21 的 `id`（捕获号）是进程内递增的** → 官方与我们各自的取值不同
> （实测官方 8、我们 9）→ 差分测试**不要**对 `id` 取等，只断言「非 0」。

### D1.3 `cudaThreadExchangeStreamCaptureMode` 的**交换**语义

实测（初始线程捕获模式 = **0 = Global**）：

| 调用 | `*mode` 被写成 | 线程捕获模式变成 |
| --- | --- | --- |
| 第 1 次（传入 `77`） | **0**（= 交换前的当前模式） | **77** |
| 第 2 次（传入 `88`） | **77**（= 第 1 次传进去的值） | **88** |

→ 语义是 **`*mode` ← 当前模式；当前模式 ← `*mode`**（**交换**，不是「设置」）。

### D1.4 `cudaStreamGetCaptureInfo` 的出参**写入语义**

出参顺序（**不能错**）：`status` → `id` → `graph` → `dependencies` → `edgeData` → `numDependencies`。

- **非捕获流**：只写 `captureStatus_out`（= 0 / None）；
  `id_out` / `graph_out` / `dependencies_out` / `edgeData_out` / `numDependencies_out`
  **一个都不写**（保持调用方的原值）。
- **捕获中**：`status` = 1（Active）、`id` = 捕获号、`graph` = 正在捕获的那张图、
  `dependencies` = NULL、`edgeData` = NULL、`numDependencies` = 0。

> ⚠️ **这一条决定了实现方式**：出参必须**原样透传给驱动**。
> 若用「局部变量中转再拷回」，非捕获流时会把官方**不写**的出参也覆盖成 0
> → 与官方不一致。

### D1.5 默认流语义

runtime 的 `stream == 0`（`cudaStreamDefault`）在**非 `_ptsz` 入口**里指的是
**legacy 默认流** → 映射成 `CU_STREAM_LEGACY(0x1)`（与 `runtime_memcpy_2d3d.cc`
的 `TranslateStream` 一致）。

实测：驱动对 `CU_STREAM_LEGACY(1)` 与 `NULL(0)` **都**返回 900 →
两种映射在 `cudaStreamBeginCapture` 上结果相同，但统一用 LEGACY
（避免同一进程里出现两种「默认流」语义）。

## D2. 捕获链的**节点比对**（§D1 的硬性验收点）

场景：`cudaStreamBeginCapture(stream, ThreadLocal)` →
下发一个 `cudaMemcpy2DAsync`（**我们自己实现的**，SA-0032 的 `T`）→
`cudaStreamEndCapture(stream, &graph)` → `cudaGraphGetNodes(graph, nodes, &num)`。

| 侧 | begin | memcpy | end | **节点数** | **节点类型序列** | instantiate | launch | sync |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **官方**（改名副本） | 0 | 0 | 0 | **1** | **[1]** | 0 | 0 | 0 |
| **我们**（产物） | 0 | 0 | 0 | **1** | **[1]** | 0 | 0 | 0 |

→ **节点数与节点类型序列逐项相同**。

- 节点类型 `1` = `cudaGraphNodeTypeMemcpy`（= `CU_GRAPH_NODE_TYPE_MEMCPY`）。
- 节点类型用**驱动**的 `cuGraphNodeGetType` 取（节点本来就是**驱动对象** →
  与「哪一份 runtime 建的图」无关）。

### D2.1 同步拷贝在捕获期间会**打断**捕获（官方行为）

| 调用（捕获期间） | 官方 | 我们 |
| --- | --- | --- |
| `cudaMemcpy2D`（**同步**） | **906**（`cudaErrorStreamCaptureImplicit`） | 906 |
| 随后的 `cudaStreamEndCapture` | **901**（`cudaErrorStreamCaptureInvalidated`） | 901 |

→ 捕获期间只能下发**异步**操作；同步拷贝会**隐式**打断捕获。
（这条由 SA-0032 的 `cudaMemcpy2D` 决定，本批只做观测。）

## D3. 实现方式（驱动 API 直通）

官方这一族是**驱动 API 的薄封装** → 我们走**同一条路**（同一个驱动函数）→
行为与官方**逐项一致**。

### D3.1 ⚠️ 驱动的**版本后缀**必须取对（本批最大的坑）

CUDA 13.0 的 `libcuda.so.1` **同时导出**多个版本形态，取错就是**静默的 ABI 错配**
（参数错位 → 读到垃圾值）：

| runtime | 驱动（**必须取这个**） | ⚠️ 为什么不能取基名 |
| --- | --- | --- |
| `cudaStreamBeginCapture` | **`cuStreamBeginCapture_v2`** | 基名 `cuStreamBeginCapture` 是 **v1，只有 1 个参数** |
| `cudaStreamGetCaptureInfo` | **`cuStreamGetCaptureInfo_v3`** | v1 只有 3 个参数、v2 也更少；runtime 侧是 **7 个** → 必须 v3 |
| `cudaStreamEndCapture` | `cuStreamEndCapture` | 无版本分叉 |
| `cudaThreadExchangeStreamCaptureMode` | `cuThreadExchangeStreamCaptureMode` | 无版本分叉 |
| `cudaGraphGetNodes` | `cuGraphGetNodes` | 无版本分叉 |
| `cudaGraphInstantiateWithFlags` | `cuGraphInstantiateWithFlags` | `cuda.h` 里 `#define cuGraphInstantiate cuGraphInstantiateWithFlags` → 头文件里**声明**的是后者（驱动同时导出两个，行为一致） |
| `cudaGraphDestroy` | `cuGraphDestroy` | 无版本分叉 |
| `cudaGraphLaunch` | `cuGraphLaunch` | 无版本分叉 |

### D3.2 驱动 API 全部 dlsym（硬约束）

构建期**绝不**引用 `cuStream*` / `cuGraph*` / `cuThread*` →
否则产物会新增 `NEEDED libcuda.so.1` → 违反 ADR-002
「产物不得 NEEDED 任何可被替换的库」。

→ 运行时 `dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL)` + `dlsym`，
进程内缓存一次（与 `runtime_memcpy_2d3d.cc` / `runtime_occupancy.cc` /
`gemm_launcher.cc` 同一套）。

> ⚠️ **不写绝对路径**：官方 Driver 由操作系统装在标准位置，
> 动态链接器按 `ld.so.cache` 就能找到（实测本机 `ldconfig` 里有
> `libcuda.so.1` → `/usr/lib/wsl/lib/libcuda.so.1`）。
> AGENTS.md §8.2 禁止在 `src/` 里出现硬编码的绝对路径与机器特定假设。

### D3.3 ABI 守卫（static_assert）

| 守卫 | 钉死的事实 |
| --- | --- |
| `std::is_same<cudaStream_t, CUstream>` 等 4 条 | runtime 与 driver 的不透明句柄是**同一个类型** → 可直接互传 |
| `sizeof` + 4 条 `offsetof` | `cudaGraphEdgeData` 与 `CUgraphEdgeData` **逐字段**一致（8 字节） |
| 6 条枚举值断言 | 捕获模式 / 捕获状态 runtime↔driver 逐值相同 |
| 22 条错误码断言 | 驱动 `CUresult` 与 runtime `cudaError_t` 的「同值」对变成**编译期事实** |
| 8 条 `decltype(&::cudaXxx)` 断言 | 我们的入口**参数类型**与官方声明**逐字一致**（抄错字段 = 编译错误） |

## D4. 与官方的**唯一**一处差异（如实记录）

`cudaThreadExchangeStreamCaptureMode(NULL)`：

| 侧 | 行为 |
| --- | --- |
| **官方**（runtime 与驱动都如此） | **段错误**（驱动的 `cuThreadExchangeStreamCaptureMode` 直接解引用空指针，没有检查） |
| **我们** | 返回 **`cudaErrorInvalidValue`(1)**，**不崩** |

**理由**：一个库因为参数为空就段错误是**内存安全缺陷**，不是值得复刻的「行为」。
差分测试若覆盖这条路径，期望值应写「官方崩 / 我们返回 1」。

其余 21 个场景与全部正常路径**逐项一致**（官方 runtime 与驱动的返回码 15/15 一致，
我们的实现与官方 13/13 场景一致 —— 见 §D2）。

## D5. 验证

### D5.1 单元测试

`tests/unit/cudart/test_cudart_graph_capture_chain.cc` —— **9 个用例**：

| 用例 | 验证什么 |
| --- | --- |
| `ProductExportsEightStrongDefinitions` | 产物里这 8 个符号是**强定义（T）**，不是弱桩（W） |
| `ProductHasNoLinkTimeDriverDependency` | 产物的 `.dynsym` 里**没有**任何 `cuStream*` / `cuGraph*` / `cuThread*` 的 UND 条目 |
| `LocalImplementationIsUsed` | 观测钩子计数 +1 → 走的是**本地路径（驱动 API）**而不是转发 |
| `ReturnCodesMatchOfficialExactly` | 7 个符号的返回码与官方**逐项相等**（含错误路径） |
| `CaptureInfoOutParamsMatchOfficial` | 出参的**写入语义**一致（哪些写、哪些保持原值） |
| `ThreadExchangeModeSemanticsMatchOfficial` | 交换语义一致（`*mode` ← 当前模式） |
| `NullModePointerReturnsErrorInsteadOfCrashing` | NULL 入参**不崩**，返回 1 |
| `CaptureChainNodeSequenceMatchesOfficial` | 捕获链的**节点数 + 节点类型序列**与官方逐项相同 |
| `CaptureChainHasOneMemcpyNode` | 把官方实测值钉死：1 个节点、类型 = Memcpy |

单测汇总：**通过 342 · 失败 0 · 跳过 2**（SA-0034 之后的基线是 333/0/2 → **只增不减**）。

### D5.2 产物符号面

```text
$ nm -D --defined-only $BUILD_DIR/libcudart.so.13 | grep -E 'cudaStreamBeginCapture|cudaStreamEndCapture|cudaStreamGetCaptureInfo|cudaThreadExchangeStreamCaptureMode|cudaGraphGetNodes|cudaGraphInstantiateWithFlags|cudaGraphDestroy|cudaGraphLaunch'
0000000000020ab9 T cudaStreamBeginCapture@@libcudart.so.13
0000000000020c94 T cudaStreamEndCapture@@libcudart.so.13
0000000000020e9f T cudaStreamGetCaptureInfo@@libcudart.so.13
000000000002111d T cudaThreadExchangeStreamCaptureMode@@libcudart.so.13
000000000002132a T cudaGraphGetNodes@@libcudart.so.13
000000000002150d T cudaGraphInstantiateWithFlags@@libcudart.so.13
00000000000216f0 T cudaGraphDestroy@@libcudart.so.13
00000000000218b3 T cudaGraphLaunch@@libcudart.so.13
```

> ✅ 这 8 个**各有一条 `T`**。
> （同一批输出里还有 `cudaStreamBeginCapture_ptsz` / `…ToGraph` / `cudaGraphLaunch_ptsz`
> 等**变体**，它们仍是 `W` —— 属于「默认流变体」那一族，见 §C8。）

### D5.3 转发兜底桩里**没有**这 8 个符号

```text
$ for s in cudaStreamBeginCapture cudaStreamEndCapture cudaStreamGetCaptureInfo \
           cudaThreadExchangeStreamCaptureMode cudaGraphGetNodes \
           cudaGraphInstantiateWithFlags cudaGraphDestroy cudaGraphLaunch; do
    grep -cE "\b${s}\b" $BUILD_DIR/generated/opencuda_forwarders_cudart.cc
  done
cudaStreamBeginCapture : 0
cudaStreamEndCapture : 0
cudaStreamGetCaptureInfo : 0
cudaThreadExchangeStreamCaptureMode : 0
cudaGraphGetNodes : 0
cudaGraphInstantiateWithFlags : 0
cudaGraphDestroy : 0
cudaGraphLaunch : 0
```

> ⚠️ **口径说明**：必须用**词边界**（`\b…\b`）grep。
> 用子串口径会命中 `cudaStreamBeginCapture_ptsz` / `cudaStreamBeginCaptureToGraph`
> / `cudaGraphDestroyNode` / `cudaGraphLaunch_ptsz` 这些**另外的符号** →
> 计数不是 0，但**不代表**这 8 个基名还在桩里。

### D5.4 依赖面

```text
$ readelf -d $BUILD_DIR/libcudart.so.13 | grep NEEDED
 (NEEDED) Shared library: [libstdc++.so.6]
 (NEEDED) Shared library: [libgcc_s.so.1]
 (NEEDED) Shared library: [libc.so.6]
 (NEEDED) Shared library: [ld-linux-x86-64.so.2]
```

→ ✅ **没有 `libcuda.so.1`**。

```text
$ nm -D --undefined-only $BUILD_DIR/libcudart.so.13 | grep -icE 'cuStream|cuGraph|cuThread'
0
```

→ ✅ **0 个**驱动符号的未定义引用。

## D6. 已知限制（如实记录）

1. **`cudaGetLastError()` 不反映本批的失败**：本批走**驱动 API 直通**，
   不经过 runtime 的错误状态机 → 驱动返回的错误码**不会**被 runtime 记进
   `cudaGetLastError()`（官方会）。这是「驱动直通」这一实现路线的**共性**
   （`runtime_memcpy_2d3d.cc` 同样如此），不是本批独有。
   → 框架**必须看返回值**，不能只看 `cudaGetLastError()`。
2. **`cudaThreadExchangeStreamCaptureMode(NULL)` 与官方不同**（§D4）—— 唯一一处。
3. **本批只覆盖基名**：`_ptsz` / `_ptds` 变体
   （`cudaStreamBeginCapture_ptsz` 等）**仍是 `W`** → 归「默认流变体」那一族
   （见 §C8 的清单）。
4. **图/执行图的句柄都是驱动对象** → 我们的实现不维护任何**自己的**图注册表
   （官方的 runtime 内部有一份）→ 通过我们创建的图，**可以**交给官方 runtime
   的 API 使用，反之亦然（实测：官方建的图，我们的 `cudaGraphGetNodes` 能读）。

## D7. 相关文件

| 文件 | 内容 |
| --- | --- |
| `src/libcudart/graph/graph_capture_chain.cc` | 8 个入口（自研）+ 驱动 API 的 dlsym + 错误码映射 + 布局 static_assert |
| `src/libcudart/graph/graph_capture_chain.h` | 内部接口（观测钩子） |
| `tests/unit/cudart/test_cudart_graph_capture_chain.cc` | 9 个用例（含与官方的逐项比对与捕获链节点比对） |

---

# 第四批 · stream / launch / dispatch / event：「流 / 启动 / 分派 / 事件」这一族（19 个符号）

> 任务：`T-m7-runtime-stream-launch-dispatch-event` · 登记 ID `SA-0036`
> 分支：`13_0` · 基线：CUDA 13.0 · 落点：`src/libcudart/stream/`
>
> **本批的清单是算出来的，不是估出来的** —— 从 `docs/callgraph/full_surface.csv`
> 按「libcudart 的 `W` ∧ 排除 `_ptsz`/`_ptds` 变体 ∧ 排除图族 ∧ 限这四个族」
> 精确筛出 **19 个**，且这四个族里**没有遗漏的 `W`**。

## E0. 这一批在解决什么

| 族 | 符号数 | 落点 |
| --- | --- | --- |
| stream | 11 | `src/libcudart/stream/stream_launch_dispatch_event.cc` |
| launch | 3 | 同上 |
| dispatch | 2 | 同上 |
| event | 3 | 同上 |

→ **16 个「驱动 API 直通」+ 3 个「转发官方」**（§E3 逐个列了理由）。

## E1. 官方行为实测（2026-12-04 · CUDA 13.0 · RTX 4070 Laptop sm_89）

官方那侧 = **改名副本** `libcudart.so.13.real`（DT_SONAME 已改），
驱动那侧 = `libcuda.so.1`（130.40）。**未替换任何官方文件。**

> ⚠ **每个场景都在独立子进程里量**（fork+exec）：CUDA 的 context **不跨 fork 继承**
> → 纯 fork 的话子进程里所有调用都返回 3 `cudaErrorInitializationError`（实测踩过）。
> ⚠ **printf 的实参求值顺序不确定** → 「出参有没有被写」这类结论必须**先存返回值再比对**
> （第一轮实测就是在这上面栽的：把 `printf("%d", fn(&out))` 写在一起 → 读到旧值）。

### E1.1 stream 族

| 场景 | 官方 runtime | 驱动 | 我们 |
| --- | --- | --- | --- |
| `cudaStreamCreateWithFlags(&s, 0)` | 0 | 0 | 0 |
| `cudaStreamCreateWithFlags(&s, 1)` | 0 | 0 | 0 |
| `cudaStreamCreateWithFlags(&s, 2 / 3 / 4 / 8 / 0xFFFFFFFF)` | 1 | 1 | 1 |
| `cudaStreamCreateWithFlags(NULL, 0)` | 1 | 1 | 1 |
| `cudaStreamCreateWithPriority(&s, 0, 0)` | 0 | 0 | 0 |
| `cudaStreamCreateWithPriority(&s, 0, -5)` | 0（优先级 -5） | 0（-5） | 同 |
| `cudaStreamCreateWithPriority(&s, 0, -100000)` | 0（**钳到 -5**） | 0（-5） | 同 |
| `cudaStreamCreateWithPriority(&s, 0, 100000)` | 0（**钳到 0**） | 0（0） | 同 |
| `cudaStreamCreateWithPriority(NULL, 0, 0)` | 1 | 1 | 1 |
| `cudaStreamGetAttribute(s, 1, &v)` | 0 | 0 | 0 |
| `cudaStreamGetAttribute(s, 3, &v)` | 0 | 0 | 0 |
| `cudaStreamGetAttribute(s, 8, &v)` | 0 | 0 | 0 |
| `cudaStreamGetAttribute(s, 9, &v)` | 0 | 0 | 0 |
| `cudaStreamGetAttribute(s, 10, &v)` | 0 | 0 | 0 |
| `cudaStreamGetAttribute(s, 0 / 2 / 4 / 5 / 11 / 12 / 13 / 9999, &v)` | 1 | 1 | 1 |
| `cudaStreamSetAttribute(s, 1, &v)`（正常窗口） | 0 | 0 | 0 |
| `cudaStreamSetAttribute(s, 1, &v)`（hitRatio=2.0 / -1.0） | 1 | 1 | 1 |
| `cudaStreamSetAttribute(s, 1, &v)`（missProp=Persisting） | 1 | 1 | 1 |
| `cudaStreamSetAttribute(s, 1, &v)`（num_bytes=0 / hitProp=5） | 0 | 0 | 0 |
| `cudaStreamSetAttribute(s, 9999, &v)` | 1 | 1 | 1 |
| `cudaStreamCopyAttributes(a, b)` | 0 | 0 | 0 |
| `cudaStreamCopyAttributes(a, a)` | 0 | 0 | 0 |
| `cudaStreamCopyAttributes(a, NULL)` | 0 | 0 | 0 |
| `cudaStreamCopyAttributes(NULL, b)` | 0 | 0 | 0 |
| `cudaStreamGetDevice(s, &d)` | 0（d=0） | 0（d=0） | 同 |
| `cudaStreamGetDevice(NULL, &d)`（legacy） | 0（d=0） | 0 | 同 |
| `cudaStreamGetId(s, &id)` | 0 | 0 | 同 |
| `cudaStreamGetId(NULL /*legacy*/, &id)` | 0（id=7） | 0（id=7） | 同 |
| `cudaStreamGetId(s, NULL)` | 1 | 1 | 1 |
| `cudaStreamGetPriority(s, &p)` | 0（p=0） | 0（p=0） | 同 |
| `cudaStreamGetPriority(s, NULL)` | 1 | 1 | 1 |
| `cudaStreamWaitEvent(s, e, 0)` | 0 | 0 | 0 |
| `cudaStreamWaitEvent(s, e, 1)` | 401 | 401 | 401 |
| `cudaStreamWaitEvent(s, NULL, 0)` | 400 | 400 | 400 |
| `cudaStreamWaitEvent(NULL, e, 0)` | 0 | 0 | 0 |
| `cudaStreamAddCallback(s, cb, ud, 0)` | 0（**回调被调用**） | 0（被调用） | 同 |
| `cudaStreamAddCallback(s, NULL, ud, 0)` | 1 | 1 | 1 |
| `cudaStreamAddCallback(s, cb, ud, 1)` | 1 | 1 | 1 |
| `cudaStreamAttachMemAsync(s, p, 4096, 1 / 2 / 4)` | 0 | 0 | 0 |
| `cudaStreamAttachMemAsync(s, p, 4096, 3 / 5 / 6 / 8 / 0xFFFFFFFF)` | 1 | 1 | 1 |
| `cudaStreamAttachMemAsync(s, NULL, 4096, 1)` | 1 | 1 | 1 |
| `cudaStreamAttachMemAsync(s, NULL, 4096, 0)` | 1（**先判 devPtr**） | 1 | 1 |
| `cudaStreamAttachMemAsync(s, p, 0, 1)` | 0 | 0 | 0 |

**优先级范围**：runtime 的 `cudaDeviceGetStreamPriorityRange` = least 0 / greatest -5；
驱动的 `cuCtxGetStreamPriorityRange` = least 0 / greatest -5 → **本机完全一致** → 直传。

### E1.2 launch 族

| 场景 | 官方 | 驱动 | 我们 |
| --- | --- | --- | --- |
| `cudaLaunchCooperativeKernel(NULL, …)` | **98** | **400** | 转发 → 98 |
| `cudaKernelSetAttributeForDevice(NULL, 8, 1024, 0)` | 400 | 400 | 400 |
| `cudaKernelSetAttributeForDevice(NULL, 99, 1, 0)` | **1** | 400 | **1** |
| `cudaKernelSetAttributeForDevice(NULL, 0, 0, 0)` | **1** | 400 | **1** |
| `cudaKernelSetAttributeForDevice(NULL, 8, 1024, 5)` | 400 | 400 | 400 |
| `cudaLaunchHostFunc(s, fn, ud)` | 0（**fn 被调用**） | 0（被调用） | 同 |
| `cudaLaunchHostFunc(s, NULL, ud)` | 0（**不校验**） | 0 | 0 |

> 98 = `cudaErrorInvalidDeviceFunction`；400 = `cudaErrorInvalidResourceHandle`；
> 401 = `cudaErrorIllegalState`；801 = `cudaErrorNotSupported`。
>
> ⚠ **`cudaKernelSetAttributeForDevice` 的校验顺序**：官方**先**校验 attr
> （合法范围 = `cudaFuncAttribute` 枚举的 8..15），**再**碰 kernel；
> 驱动是**先**碰 kernel → 我们**先**校验 attr → 与官方一致。

### E1.3 dispatch 族

| 场景 | 官方 | 驱动（`cuGetProcAddress_v2`, ver=13000） | 我们 |
| --- | --- | --- | --- |
| `cudaGetDriverEntryPoint("cuMemAlloc", &p, 0, &st)` | 0 / st=0 / p≠NULL | 0 / st=0 / **同一个 p** | 同 |
| `cudaGetDriverEntryPoint("cuMemAlloc_v2", …)` | 0 / st=1 / p=NULL | 0 / st=1 / p=NULL | 同 |
| `cudaGetDriverEntryPoint("cuNoSuchSymbolAtAll", …)` | 0 / st=1 / p=NULL | 0 / st=1 / p=NULL | 同 |
| flags = 0 / 1 / 2 | 三档结果**完全相同** | 同 | 同 |
| `driverStatus == NULL` | 0 | 0 | 0 |
| `cudaGetExportTable(&t, &零UUID)` | 1 | 1 | 转发 → 1 |

> ⚠ 驱动的 `cuGetProcAddress_v2` 与 runtime 的 `cudaGetDriverEntryPoint`
> **只差一个「版本号」参数** → 我们传 `CUDART_VERSION`（= 13000，与 runtime 的
> `cudaVersion` 同值）→ **连返回的函数指针都逐位相同**（实测：两侧给出同一个地址）。
> ⚠ 基名 `cuGetProcAddress` 是 **v1 ABI** → 必须取 `_v2`。

### E1.4 event 族

| 场景 | 官方 | 驱动 | 我们 |
| --- | --- | --- | --- |
| `cudaEventCreateWithFlags(&e, 0 / 1 / 2)` | 0 | 0 | 0 |
| `cudaEventCreateWithFlags(&e, 4 / 8 / 0xFFFFFFFF)` | 1 | 1 | 1 |
| `cudaEventCreateWithFlags(NULL, 0)` | 1 | 1 | 1 |
| `cudaEventRecordWithFlags(e, s, 0)` | 0 | 0 | 0 |
| `cudaEventRecordWithFlags(e, s, 1)` | 401 | 401 | 401 |
| `cudaEventRecordWithFlags(e, s, 2 / 4 / 0xFFFFFFFF)` | 1 | 1 | 1 |
| `cudaEventRecordWithFlags(NULL, s, 0)` | 400 | 400 | 400 |
| `cudaEventRecordWithFlags(e, NULL, 0)` | 0 | 0 | 0 |
| `cudaEventCreateFromEGLSync(&e, NULL, 0)` | 801 | — | 转发 → 801 |

> ⚠ **驱动建的事件与 runtime 建的事件可以互相用**（实测：驱动建的事件被官方
> `cudaEventRecord` 记录 → 0；runtime 建的事件被驱动记录 → 0）→
> 所以 `cudaEventCreateWithFlags` 走驱动**不会**产生「句柄不兼容」的问题。

## E2. 出参的**写入字节数**：runtime 与驱动**不一样**（唯一的一处字节级差异）

`cudaStreamGetAttribute` 的出参是**联合体** `cudaLaunchAttributeValue`
（= `cudaStreamAttrValue`），64 字节。实测（出参先填 0xAB，看前多少字节被改）：

| attr | 官方写入字节数 | 驱动写入字节数 |
| --- | --- | --- |
| 1（AccessPolicyWindow） | **28** | **32** |
| 3（SynchronizationPolicy） | 4 | 4 |
| 8（Priority） | 4 | 4 |
| 9（MemSyncDomainMap） | 2 | 2 |
| 10（MemSyncDomain） | 4 | 4 |

→ 官方写的是 `cudaAccessPolicyWindow` 的**内容**
（base_ptr 8 + num_bytes 8 + hitRatio 4 + hitProp 4 + missProp 4 = **28 字节**），
**不动**尾部 4 字节填充；驱动写的是 `CUaccessPolicyWindow`（32 字节，含填充）→ **多写 4 字节**。
Set→Get 回读实测：官方出参第 28..31 字节仍是调用方的 `0xAB`，驱动那里是 `05750000`。

→ **我们必须复刻官方的 28 字节**：**不能**把调用方的缓冲区直接交给驱动。
做法：用**局部** 64 字节缓冲接住驱动的结果，再**按 attr 逐字段搬**回去
（搬 5 个字段 = 恰好 28 字节）→ 与官方**逐字节一致**。

## E3. 三个**转发**的符号（**不是**偷懒，是技术上做不到自研）

| 符号 | 理由 |
| --- | --- |
| `cudaLaunchCooperativeKernel` | runtime 的 `func` 是**宿主侧符号**（nvcc 生成的 stub），驱动的 `cuLaunchCooperativeKernel` 要的是 **CUfunction**（设备侧句柄）。实测 `libcuda.so.1` **没有** `cuFuncGetHandle` / `cuKernelGetHandle` → **没有任何 driver API 能把前者转成后者**。而且错误码本来就不同（func==NULL → 官方 98 / 驱动 400）→ 直通**必然**产生行为差异。 |
| `cudaGetExportTable` | 导出表的 **UUID 与表布局都不是公开接口**。NVIDIA 官方论坛的答复（Robert Crovella，2023-07-07）明确说：*"cuGetExportTable is undocumented by NVIDIA"*。实测：官方与驱动在**零 UUID** 下都返回 1 → **没有公开途径**拿到那张表。复刻它 = 逆向（AGENTS.md §7.2 禁止）。 |
| `cudaEventCreateFromEGLSync` | 实测：`libcuda.so.1`（驱动 130.40）**根本不导出** `cuEventCreateFromEGLSync`（`nm -D` 0 个命中；只有 `cuda_egl_interop.h` 里有它的声明）→ **驱动侧没有可调用的等价物**。 |

> ⚠ 任务书 §8.1 写「`cudaEventCreateWithFlags` → **无驱动等价物**」→
> **不准确**：驱动的 `cuEventCreate(CUevent*, unsigned int Flags)` **是带 flags 的**
> （`CU_EVENT_DEFAULT=0` / `BLOCKING_SYNC=1` / `DISABLE_TIMING=2` 与 runtime 逐个同值）
> → 本批**走驱动直通**。
> 任务书 §8.1 写「`cudaLaunchCooperativeKernel` 的驱动版**多一个 `void** extra`**」→
> **不准确**：CUDA 13.0 的 `cuda.h:17913` 里 `cuLaunchCooperativeKernel` **没有** `extra`
> （`cuLaunchKernel` 才有）→ 本批按 `cuda.h` 的实际原型写。

## E4. 官方**会段错误**的 6 个路径 —— 我们返回错误码，**不崩**

一个库因为参数为空就段错误是**内存安全缺陷**，不是值得复刻的「行为」。
差分测试若覆盖这些路径，期望值应写「官方崩 / 我们返回 1」。

| 场景 | 官方 | 驱动 | 我们 |
| --- | --- | --- | --- |
| `cudaStreamGetAttribute(s, 1, NULL)` | **段错误** | — | 1 |
| `cudaStreamSetAttribute(s, 1, NULL)` | **段错误** | — | 1 |
| `cudaStreamGetDevice(s, NULL)` | **段错误** | — | 1 |
| `cudaStreamAttachMemAsync(s, p, 4096, 0)` | **段错误** | **段错误** | 1 |
| `cudaGetDriverEntryPoint(NULL, &p, 0, &st)` | **段错误** | — | 1 |
| `cudaGetDriverEntryPoint(sym, NULL, 0, &st)` | **段错误** | — | 1 |

> ⚠ `cudaStreamAttachMemAsync` 的 flags==0：**驱动也段错误** → 这一条**必须**
> 由我们挡（不能靠驱动兜底）。合法值只有 1 / 2 / 4。
> ⚠ `cudaStreamAttachMemAsync` 的**校验顺序**：官方**先**判 devPtr==NULL（返回 1，
> **不崩**），**再**用 flags 查表 → 我们按同样的顺序挡。

## E5. 默认流的映射（**实测**，不是按文档措辞推断）

runtime 的 stream == 0（`cudaStreamDefault`）在**非 _ptsz 入口**里指的是
**legacy 默认流** → 必须映射成 `CU_STREAM_LEGACY(0x1)`。
实测佐证：`cudaStreamGetId(NULL)` → id = **7**，驱动的 `cuStreamGetId(CU_STREAM_LEGACY)`
→ id = **7**（逐位相同）。
（与 SA-0032 / SA-0035 的 `TranslateStream` 保持一致。）

⚠ `cudaStreamGetId` 的具体数值（普通流 13 / legacy 7）是**实现定义**的，
官方与驱动一致，但**跨版本 / 跨进程不保证相同** → 差分测试只能比「两侧相等」，
不能钉死数值。

## E6. 实现方式：驱动 API 直通

### E6.1 驱动 API 全 dlsym

构建期**绝不**引用 `cuStream*` / `cuLaunch*` / `cuEvent*` / `cuKernel*` /
`cuGetProcAddress*` —— 那会给产物新增 `NEEDED libcuda.so.1` → 违反 ADR-002
「产物不得 NEEDED 任何可被替换的库」。
→ 运行时 `dlopen("libcuda.so.1")`（**库名**，不是绝对路径）+ `dlsym`，进程内只解析一次
（与 `graph_capture_chain.cc`、`runtime_memcpy_2d3d.cc` 同一套）。

⚠ **版本后缀**：`cuGetProcAddress` 的基名是 **v1 ABI** → 必须取 `cuGetProcAddress_v2`。

### E6.2 布局钉死

`cudaAccessPolicyWindow` ↔ `CUaccessPolicyWindow`、
`cudaLaunchMemSyncDomainMap` ↔ `CUlaunchMemSyncDomainMap` 是**两组不同的结构体类型**
→ **逐字段搬** + `static_assert(sizeof/offsetof)` 钉死；
`cudaLaunchAttributeValue` ↔ `CUlaunchAttributeValue` 是**两个不同的 union 类型**
→ 按 `attr` 决定搬哪个成员（union 的成员都从偏移 0 开始，逐个赋值会互相覆盖）。

### E6.3 ABI 守卫

19 个入口**逐个**配 `static_assert`：「参数类型 == 官方声明的类型」→
抄错字段就是**编译错误**，不会变成静默的 ABI 漂移。

⚠ `cudaEventCreateFromEGLSync` 的官方声明在 `cuda_egl_interop.h`，
但那个头会连带 `#include <EGL/egl.h>`（→ 没装 EGL 开发头的机器上**编译失败**）
与 `#include "cuda_runtime.h"`（→ C++ 函数模板让 `cudaLaunchCooperativeKernel` /
`cudaStreamAttachMemAsync` 变成**重载**，`decltype(&::…)` 解析不了）→
本批**自己声明**它（`EGLSyncKHR` 是 `void *`，见 `EGL/eglext.h:42`）。

## E7. 验证

| # | 观察点 | 结果 |
| --- | --- | --- |
| 1 | 单元测试 | **352 通过 / 0 失败 / 2 跳过**（基线 342/0/2 + 本批 10 个用例） |
| 2 | `nm -D --defined-only` 里这 19 个 | **各一条 `T`**（词边界匹配） |
| 3 | `generated/opencuda_forwarders_cudart.cc` 里这 19 个 | **各 0 次**（没有弱桩残留） |
| 4 | `readelf -d` 的 NEEDED | `libstdc++.so.6` / `libgcc_s.so.1` / `libc.so.6` / `ld-linux-x86-64.so.2` → **没有 `libcuda.so.1`** |
| 5 | `nm -D --undefined-only` 里的驱动符号 | **0 个** |
| 6 | 差分（PM 跑） | 待跑 |

## E8. 已知差异（**实测记录**）

1. **6 个官方会段错误的入参组合** → 我们返回 `cudaErrorInvalidValue(1)`（§E4）。
2. **`cudaLaunchCooperativeKernel`** → 转发官方 → 返回码与官方**逐位相同**
   （含 func==NULL 时的 98）。
3. **`cudaGetExportTable`** → 转发官方 → 返回码与官方**逐位相同**。
4. **`cudaEventCreateFromEGLSync`** → 转发官方 → 返回码与官方**逐位相同**。
5. **其余 16 个** → 驱动直通，**逐项**与官方一致（§E1 的每一行都有实测数据支撑）。

## E9. 相关文件

| 文件 | 内容 |
| --- | --- |
| `src/libcudart/stream/stream_launch_dispatch_event.cc` | 19 个入口（16 个驱动直通 + 3 个转发）+ 驱动 API 的 dlsym + 错误码映射 + 布局/ABI static_assert |
| `src/libcudart/stream/stream_launch_dispatch_event.h` | 内部接口（观测钩子） |
| `tests/unit/cudart/test_cudart_stream_launch_dispatch_event.cc` | 10 个用例（含与官方的逐项比对、出参逐字节比对、NULL 入参不崩） |
# 第五批 · IPC / P2P：「跨进程显存句柄」+「多卡对等访问」这一族（10 个符号）

> 任务：`T-m7-runtime-ipc-p2p` · 登记 ID `SA-0037`
> 分支：`13_0` · 基线：CUDA 13.0 · 落点：`src/libcudart/ipc/`
>
> **本批的清单是算出来的，不是估出来的** —— 从 `docs/callgraph/full_surface.csv`
> 按「libcudart 的 `W` ∧ 排除 `_ptsz`/`_ptds` 变体 ∧ 排除图族 ∧ 只留 IPC 族与 P2P 族」
> 精确筛出 **10 个**，且这两族里**没有遗漏的 `W`**。

## F0. 这一批在解决什么

| 族 | 符号数 | 落点 |
| --- | --- | --- |
| IPC | 5 | `src/libcudart/ipc/ipc_p2p.cc` |
| P2P | 5 | 同上 |

→ **10 个全部「驱动 API 直通」**，**0 个转发**（§F4 逐个列了理由）。

## F1. 官方行为实测（2026-12-04 · CUDA 13.0 · RTX 4070 Laptop sm_89 · **单卡**）

官方那侧 = **改名副本** `libcudart.so.13.real`（DT_SONAME 已改），
驱动那侧 = `libcuda.so.1`（130.40）。**未替换任何官方文件。**

> ⚠ **每个场景都在独立子进程里量**（fork+exec）：CUDA 的 context **不跨 fork 继承**
> → 纯 fork 的话子进程里所有调用都返回 3 `cudaErrorInitializationError`（实测踩过）。
> ⚠ **printf 的实参求值顺序不确定** → 「出参有没有被写」这类结论必须**先存返回值再比对**
> （第一轮实测就是在这上面栽的：把 `printf("%d", fn(&out))` 写在一起 → 读到旧值）。
> ⚠ **官方会段错误的路径单独量**：官方崩了 → 整个探针进程都没了 → 那些场景**必须**
>   单独跑、单独记录退出码（见 §F3）。

### F1.1 IPC 族

| 场景 | 官方 runtime | 驱动 | 我们 |
| --- | --- | --- | --- |
| `cudaIpcGetMemHandle(&h, NULL)` | 1 | 1 | 1 |
| `cudaIpcGetMemHandle(&h, 主机指针)` | 1 | 1 | 1 |
| `cudaIpcGetMemHandle(&h, 未分配的设备地址)` | 1 | 1 | 1 |
| `cudaIpcGetMemHandle(&h, 合法设备地址)` | 0（句柄被写） | 0 | 0 |
| `cudaIpcGetMemHandle(&h, 基址+256)` | 0（句柄与**基址**同一个） | 0（同） | 0（同） |
| `cudaIpcGetMemHandle(NULL, 合法设备地址)` | **段错误** | 1 | **1**（见 §F3） |
| `cudaIpcGetMemHandle(NULL, NULL)` | 1 | 1 | 1 |
| `cudaIpcOpenMemHandle(&p, 全零句柄, 0)` | 1（出参**不被写**） | 1（不被写） | 1（不被写） |
| `cudaIpcOpenMemHandle(&p, 全零句柄, 1)` | 1（出参不被写） | 1（不被写） | 1（不被写） |
| `cudaIpcOpenMemHandle(&p, 全零句柄, 2)` | 1 | 1 | 1 |
| `cudaIpcOpenMemHandle(&p, 全零句柄, 0xFFFFFFFF)` | 1 | 1 | 1 |
| `cudaIpcOpenMemHandle(NULL, 合法句柄, 0)` | 1 | 1 | 1 |
| `cudaIpcOpenMemHandle(&p, 本进程句柄, 0)` | 1（出参不被写） | 1 | 1 |
| `cudaIpcOpenMemHandle(&p, 本进程句柄, 1)` | 201 | 201 | 201 |
| `cudaIpcOpenMemHandle(&p, 本进程句柄, 2)` | 1 | 1 | 1 |
| `cudaIpcOpenMemHandle(&p, 本进程句柄, 0xFFFFFFFF)` | 201 | 201 | 201 |
| `cudaIpcCloseMemHandle(NULL)` | 1 | 1 | 1 |
| `cudaIpcCloseMemHandle(没开过的设备指针)` | 1 | 1 | 1 |
| `cudaIpcCloseMemHandle(主机指针)` | 1 | 1 | 1 |
| `cudaIpcGetEventHandle(&h, NULL)` | 1（句柄不被写） | 1（不被写） | 1（不被写） |
| `cudaIpcGetEventHandle(&h, 非 IPC 事件)` | **400** | 400 | 400 |
| `cudaIpcGetEventHandle(&h, 只带 DisableTiming 的事件)` | 400 | 400 | 400 |
| `cudaIpcGetEventHandle(&h, IPC 事件)` | 0（句柄被写） | 0 | 0 |
| `cudaIpcGetEventHandle(NULL, NULL)` | 1 | 1 | 1 |
| `cudaIpcGetEventHandle(NULL, 非 IPC 事件)` | 400 | 1 | **400**（见 §F4） |
| `cudaIpcGetEventHandle(NULL, IPC 事件)` | **段错误** | 1 | **1**（见 §F3） |
| `cudaIpcOpenEventHandle(&e, 全零句柄)` | **205**（出参不被写） | 205（不被写） | 205（不被写） |
| `cudaIpcOpenEventHandle(NULL, 全零句柄)` | 1 | 1 | 1 |
| `cudaIpcOpenEventHandle(NULL, 合法 IPC 句柄)` | 1 | 1 | 1 |
| `cudaIpcOpenEventHandle(&e, 本进程 IPC 句柄)` | 201（出参不被写） | 201（不被写） | 201（不被写） |

> ⚠ **「IPC 事件」的定义**（实测）：事件必须带
>   `cudaEventInterprocess(0x04)` **且** `cudaEventDisableTiming(0x02)`；
>   否则 `cudaIpcGetEventHandle` 返回 **400** `cudaErrorInvalidResourceHandle`。
>   （只带 `DisableTiming` → 也是 400。）

### F1.2 P2P 族（**单卡机**上多数只能测错误路径）

| 场景 | 官方 runtime | 驱动 | 我们 |
| --- | --- | --- | --- |
| `cudaDeviceCanAccessPeer(&x, 0, 0)` | 0，x=**0**（自己不能 P2P 自己） | 0，x=0 | 0，x=0 |
| `cudaDeviceCanAccessPeer(&x, 0, 1)` | **101**，x **不被写** | 101，不被写 | 101，不被写 |
| `cudaDeviceCanAccessPeer(&x, 1, 0)` | 101，x 不被写 | 101 | 101 |
| `cudaDeviceCanAccessPeer(&x, -1, 0)` | 101，x 不被写 | 101 | 101 |
| `cudaDeviceCanAccessPeer(NULL, 0, 0)` | 1 | 1 | 1 |
| `cudaDeviceCanAccessPeer(NULL, 0, 1)` | **101**（设备校验**先于**出参校验） | **1**（顺序相反） | **101**（见 §F4） |
| `cudaDeviceEnablePeerAccess(0, 0)` | **217**（cudaErrorPeerAccessUnsupported） | 217 | 217 |
| `cudaDeviceEnablePeerAccess(1, 0)` | **101**（设备不存在） | 101 | 101 |
| `cudaDeviceEnablePeerAccess(0, 1)` | **1**（flags 必须为 0） | 1 | 1 |
| `cudaDeviceEnablePeerAccess(-1, 0)` | 101 | 101 | 101 |
| `cudaDeviceEnablePeerAccess(1, 1)` | **101**（设备校验**先于** flags 校验） | — | 101 |
| `cudaDeviceDisablePeerAccess(0)` | **705**（cudaErrorPeerAccessNotEnabled） | 705 | 705 |
| `cudaDeviceDisablePeerAccess(1)` | 101 | — | 101 |
| `cudaDeviceDisablePeerAccess(-1)` | 101 | — | 101 |
| `cudaDeviceGetP2PAttribute(&v, attr, 0, 0)`（attr = 0..7） | **101**（src==dst 非法），v 不被写 | 101 | 101 |
| `cudaDeviceGetP2PAttribute(&v, attr, 0, 1)` | 101，v 不被写 | 101 | 101 |
| `cudaDeviceGetP2PAttribute(NULL, attr, …)` | 1 | 1 | 1 |
| `cudaDeviceGetP2PAtomicCapabilities(&c, ops, n, 0, 0)` | **101**（src==dst），c 不被写 | 101 | 101 |
| `cudaDeviceGetP2PAtomicCapabilities(NULL, ops, 1, …)` | 1 | 1 | 1 |
| `cudaDeviceGetP2PAtomicCapabilities(&c, NULL, 1, …)` | 1 | 1 | 1 |
| `cudaDeviceGetP2PAtomicCapabilities(&c, ops, 0, …)` | 1 | 1 | 1 |
| `cudaDeviceGetP2PAtomicCapabilities(&c, ops, 1000000, 0, 0)` | **101**，且**不读**数组 | 101 | 101 |

> ⚠ **官方先初始化驱动**：官方 runtime 是**惰性初始化**的 —— 任何 runtime API 第一次被
> 调用时它自己完成驱动初始化（实测：官方 `cudaDeviceCanAccessPeer` 作为进程内**第一个**
> CUDA 调用 → 返回 **0**，而不是 3 `cudaErrorInitializationError`）。
> → 我们直连驱动，**必须自己**完成这一步，否则返回值会与官方不同。
> `cuInit(0)` 是**幂等**的（实测：连续两次都返回 0），且官方 runtime 之后仍然正常工作
> （实测：cuInit 之后官方 `cudaMalloc` / `cudaSetDevice` / `cudaSetDeviceFlags` 全返回 0）。

## F2. §9.2 的结论：`cuIpcOpenMemHandle` 取 **v2**

任务书 §9.2 说「两个都导出、宽度相同 → 宽度测不出来」，要求实测分辨。**实测 + 头文件给出
了确定答案**：

| 证据 | 内容 |
| --- | --- |
| **头文件（决定性）** | `cuda.h:154` 有 `#define cuIpcOpenMemHandle cuIpcOpenMemHandle_v2` → CUDA 13.0 的**公开头文件**里，源码级的 `cuIpcOpenMemHandle` **就是** `cuIpcOpenMemHandle_v2` |
| **预处理实测** | `g++ -E` 展开：调用点 `cuIpcOpenMemHandle(&p, h, 0)` → `cuIpcOpenMemHandle_v2(&p, h, 0)`（**默认编译与 `-DCUDA_ENABLE_DEPRECATED` 都是 v2**） |
| **官方 runtime 的推理** | 官方 runtime 是拿同一份 `cuda.h` 编的 → 它调的就是 `_v2` |
| **导出表** | `libcuda.so.1` 两个都导出（`cuIpcOpenMemHandle` 与 `cuIpcOpenMemHandle_v2`，**地址不同**）；libcuda.so.1 里**没有** `cuDeviceEnablePeerAccess` / `cuDeviceDisablePeerAccess`（**只有 context 级**的 `cuCtxEnablePeerAccess` / `cuCtxDisablePeerAccess`） |
| **行为实测（v1 vs v2）** | **所有可测场景逐项相同**：全零句柄 → 1；本进程句柄 flags=0 → 1、flags=1 → 201、flags=2 → 1、flags=0xFFFFFFFF → 201；跨进程打开 → v1 与 v2 同码 |

→ **结论**：取 **`cuIpcOpenMemHandle_v2`**。
理由是「**按头文件办事**」，不是靠猜宽度；且 v1/v2 在本机所有可测路径上行为一致
→ 即使将来驱动只导出基名，退回基名也不会改变行为（实现里做了这个 fallback）。

### F2.1 跨进程实测的补充（fork+exec）

- 父进程导出句柄 → 子进程（**exec 后的全新进程**）分别用 v1 / v2 打开：
  **返回码逐项相同**（flags=0 → 1；flags=1 → 400）。
- 官方 runtime 的句柄 → 驱动 v1 / v2 打开：同上，逐项相同。
- 驱动产出的句柄 → 官方 runtime 打开：同上。

> ⚠ 跨进程在本机（WSL + 单卡）**打不开**（返回 1 / 400）—— 这是**环境**限制
> （IPC 需要可共享的地址空间与对端进程存活），**不是** v1/v2 的差别。

## F3. §9.3 的结论：device 级 ↔ context 级的映射

**任务书 §8.2 / §9.3 的前提有一处错误**（已按头文件与实测修正）：

> 任务书写的是 `cuCtxEnablePeerAccess(CUcontext ctx, CUdevice peerDevice, unsigned int flags)`
> —— **CUDA 13.0 的真实签名是 2 个参数**（cuda.h:23895 / 23922）：
>
> ```c
> CUresult CUDAAPI cuCtxEnablePeerAccess(CUcontext peerContext, unsigned int Flags);
> CUresult CUDAAPI cuCtxDisablePeerAccess(CUcontext peerContext);
> ```
>
> 第一个参数是 **peer 的 context**，**不是 device**；而且**没有** device 级版本
> （导出表实测：`cuDeviceEnablePeerAccess` / `cuDeviceDisablePeerAccess` **0 命中**）。

**映射（我们怎么落地 runtime 的 device 级语义）**：

| runtime 的 device 级语义 | 驱动的 context 级落地 |
| --- | --- |
| `peerDevice` | `cuDevicePrimaryCtxRetain(&peerCtx, peerDevice)` → **顺带**做设备号校验（设备不存在 → **101**，与官方同序） |
| 「当前设备」（runtime 隐含） | 驱动的**当前 context**（runtime 始终把「当前设备的主 context」设为 current；实测官方 `cudaSetDevice(0)` 之后 `cuCtxGetCurrent` 返回的就是设备 0 的主 context） |
| 整条调用 | `cuCtxEnablePeerAccess(peerCtx, flags)` / `cuCtxDisablePeerAccess(peerCtx)` |

**实测证据（这条映射能逐项复现官方的每一个码）**：

| 场景 | 官方 runtime | 我们的映射 | 一致 |
| --- | --- | --- | --- |
| `EnablePeerAccess(0, 0)` | 217 | retain(0) + `cuCtxEnablePeerAccess(primary0, 0)` → 217 | ✓ |
| `EnablePeerAccess(1, 0)` | 101 | retain(1) → **101** | ✓ |
| `EnablePeerAccess(0, 1)` | 1 | retain(0) + `cuCtxEnablePeerAccess(primary0, 1)` → 1 | ✓ |
| `EnablePeerAccess(1, 1)` | 101 | retain(1) → **101**（**先于** flags 校验） | ✓ |
| `DisablePeerAccess(0)` | 705 | retain(0) + `cuCtxDisablePeerAccess(primary0)` → 705 | ✓ |
| `DisablePeerAccess(1)` | 101 | retain(1) → **101** | ✓ |

> ⚠ **主 context 的引用故意不释放**：启用对等访问后该 context 必须**一直存活**
> （官方语义：「在显式关闭之前一直可访问」）→ 释放会破坏它。
> 每个设备最多多持有一份引用（有界，且与 runtime 自己的持有并存）。
> 这与 `src/libcudart/runtime/runtime_memcpy_2d3d.cc` 的既有做法一致。

## F4. 实现方式：驱动 API 直通（逐个符号）

| runtime 符号 | 驱动符号 | 说明 |
| --- | --- | --- |
| `cudaIpcGetMemHandle` | `cuIpcGetMemHandle` | 出参是 64 字节不透明数组 → **局部结构体接住**，成功后**逐字段**（`reserved`）搬回 |
| `cudaIpcOpenMemHandle` | **`cuIpcOpenMemHandle_v2`** | 见 §F2；句柄**按值**传递 → 逐字段搬成驱动侧结构体；出参用局部 `CUdeviceptr` 中转（runtime 侧是 `void**`） |
| `cudaIpcCloseMemHandle` | `cuIpcCloseMemHandle` | `void*` → `CUdeviceptr` 按位转 |
| `cudaIpcGetEventHandle` | `cuIpcGetEventHandle` | 同 GetMemHandle；**出参为 NULL 时官方段错误 → 我们返回 1**（§F5） |
| `cudaIpcOpenEventHandle` | `cuIpcOpenEventHandle` | 句柄按值传递 → 逐字段搬 |
| `cudaDeviceCanAccessPeer` | `cuDeviceCanAccessPeer` | **校验顺序**与驱动不同（官方：设备先；驱动：出参先）→ 用**局部出参**调驱动拿「设备是否合法」，再判出参是否为 NULL |
| `cudaDeviceEnablePeerAccess` | `cuDevicePrimaryCtxRetain` + `cuCtxEnablePeerAccess` | 见 §F3 |
| `cudaDeviceDisablePeerAccess` | `cuDevicePrimaryCtxRetain` + `cuCtxDisablePeerAccess` | 见 §F3 |
| `cudaDeviceGetP2PAttribute` | `cuDeviceGetP2PAttribute` | 枚举**逐值**核对（§F6）→ 直接转换 |
| `cudaDeviceGetP2PAtomicCapabilities` | `cuDeviceGetP2PAtomicCapabilities` | `operations` 是**数组** → 逐个翻译；**设备合法性先探一次**（官方在设备非法时**不读**数组） |

### F4.1 两处「校验顺序」必须手工还原（驱动的顺序与官方不同）

| API | 官方顺序 | 驱动顺序 | 我们的做法 |
| --- | --- | --- | --- |
| `cudaDeviceCanAccessPeer` | 设备号非法 → **101**；出参 NULL → **1** | 出参 NULL → **1**；设备号非法 → 101 | 先用**局部出参**调驱动拿设备合法性 → 再判出参 NULL |
| `cudaIpcGetEventHandle` | 事件非法 → **400**；出参 NULL → 段错误 | 出参 NULL → **1**；事件非法 → 400 | 事件交给驱动判（400 原样透传）→ 成功后才判出参 NULL → 返回 1 |

### F4.2 `cudaDeviceGetP2PAtomicCapabilities` 的「先探设备」

官方实测：`count = 1000000` 时官方返回 **101** 且**不读** `operations` 数组
→ 说明**设备合法性校验先于数组**。
→ 我们先用「合法的 op + `count=1`」探一次设备合法性；**只有通过**才把调用方的
`count` 个元素逐个翻译成驱动枚举再调驱动。
（探针用的是**驱动自己的**合法 op，不会引入额外的错误来源。）

## F5. 与官方的**唯一**一处差异（如实记录）

官方在**两个**入参组合上**段错误**（不是返回错误码）：

| 场景 | 官方 | 我们 |
| --- | --- | --- |
| `cudaIpcGetMemHandle(NULL, 合法设备地址)` | **段错误** | **1** `cudaErrorInvalidValue` |
| `cudaIpcGetEventHandle(NULL, 合法 IPC 事件)` | **段错误** | **1** `cudaErrorInvalidValue` |

**原因**：官方 runtime 先校验**事件/指针的合法性**，然后**无条件解引用出参**。
实测佐证：出参为 NULL、而事件/指针**也非法**时官方返回 1 / 400（**先判了前者**）；
出参为 NULL、而事件/指针**合法**时才崩。

一个库因为参数为空就段错误是**内存安全缺陷**，不是值得复刻的「行为」。
→ 我们返回 `cudaErrorInvalidValue(1)`，**不崩**。
（1 也正是**驱动自己**对「NULL 出参」给出的码 → 与驱动一致。）

差分测试若覆盖这两条路径，期望值应写「**官方崩 / 我们返回 1**」
（AGENTS.md §9.2.1 第 3 条：官方会段错误的路径**不进**差分）。

## F6. 两个枚举的逐值核对表

### F6.1 `cudaDeviceP2PAttr` ↔ `CUdevice_P2PAttribute`

| runtime（`driver_types.h`） | 值 | driver（`cuda.h`） | 值 |
| --- | --- | --- | --- |
| `cudaDevP2PAttrPerformanceRank` | 1 | `CU_DEVICE_P2P_ATTRIBUTE_PERFORMANCE_RANK` | 0x01 |
| `cudaDevP2PAttrAccessSupported` | 2 | `CU_DEVICE_P2P_ATTRIBUTE_ACCESS_SUPPORTED` | 0x02 |
| `cudaDevP2PAttrNativeAtomicSupported` | 3 | `CU_DEVICE_P2P_ATTRIBUTE_NATIVE_ATOMIC_SUPPORTED` | 0x03 |
| `cudaDevP2PAttrCudaArrayAccessSupported` | 4 | `CU_DEVICE_P2P_ATTRIBUTE_CUDA_ARRAY_ACCESS_SUPPORTED` | 0x04 |
| `cudaDevP2PAttrOnlyPartialNativeAtomicSupported` | 5 | `CU_DEVICE_P2P_ATTRIBUTE_ONLY_PARTIAL_NATIVE_ATOMIC_SUPPORTED` | 0x05 |

> ⚠ 驱动侧 0x04 有**两个**名字：`CU_DEVICE_P2P_ATTRIBUTE_ACCESS_ACCESS_SUPPORTED`（**已废弃**的别名）
> 与 `..._CUDA_ARRAY_ACCESS_SUPPORTED` —— **同值**，runtime 侧对应的是后者。
> ⚠ 任务书 §9.4 列的 `cudaDevP2PAttrHostNativeAtomicSupported` 在 **CUDA 13.0 的
> `cudaDeviceP2PAttr` 里不存在**（同名的是**设备属性**
> `cudaDevAttrHostNativeAtomicSupported = 86`，是另一个枚举）→ **不是** P2P 属性。

### F6.2 `cudaAtomicOperation` ↔ `CUatomicOperation`

| runtime（`driver_types.h`） | 值 | driver（`cuda.h`） | 值 |
| --- | --- | --- | --- |
| `cudaAtomicOperationIntegerAdd` | 0 | `CU_ATOMIC_OPERATION_INTEGER_ADD` | 0 |
| `cudaAtomicOperationIntegerMin` | 1 | `CU_ATOMIC_OPERATION_INTEGER_MIN` | 1 |
| `cudaAtomicOperationIntegerMax` | 2 | `CU_ATOMIC_OPERATION_INTEGER_MAX` | 2 |
| `cudaAtomicOperationIntegerIncrement` | 3 | `CU_ATOMIC_OPERATION_INTEGER_INCREMENT` | 3 |
| `cudaAtomicOperationIntegerDecrement` | 4 | `CU_ATOMIC_OPERATION_INTEGER_DECREMENT` | 4 |
| `cudaAtomicOperationAnd` | 5 | `CU_ATOMIC_OPERATION_AND` | 5 |
| `cudaAtomicOperationOr` | 6 | `CU_ATOMIC_OPERATION_OR` | 6 |
| `cudaAtomicOperationXOR` | 7 | `CU_ATOMIC_OPERATION_XOR` | 7 |
| `cudaAtomicOperationExchange` | 8 | `CU_ATOMIC_OPERATION_EXCHANGE` | 8 |
| `cudaAtomicOperationCAS` | 9 | `CU_ATOMIC_OPERATION_CAS` | 9 |
| `cudaAtomicOperationFloatAdd` | 10 | `CU_ATOMIC_OPERATION_FLOAT_ADD` | 10 |
| `cudaAtomicOperationFloatMin` | 11 | `CU_ATOMIC_OPERATION_FLOAT_MIN` | 11 |
| `cudaAtomicOperationFloatMax` | 12 | `CU_ATOMIC_OPERATION_FLOAT_MAX` | 12 |

> ⚠ 驱动侧多一个 `CU_ATOMIC_OPERATION_MAX = 13`（**上界哨兵**，不是合法操作）
> → runtime 侧**没有**对应值（runtime 的枚举到 12 结束）。
> ⚠ 任务书 §9.4 列的名字（`cudaAtomicAdd` / `cudaMin` / …）**不是** CUDA 13.0 的
> 真实名字 —— 真实名字是 `cudaAtomicOperationIntegerAdd` / `cudaAtomicOperationAnd` / …（见上表）。

### F6.3 `cudaAtomicOperationCapability` ↔ `CUatomicOperationCapability`（出参位掩码）

| runtime | 值 | driver | 值 |
| --- | --- | --- | --- |
| `cudaAtomicCapabilitySigned` | 1u<<0 | `CU_ATOMIC_CAPABILITY_SIGNED` | 1u<<0 |
| `cudaAtomicCapabilityUnsigned` | 1u<<1 | `CU_ATOMIC_CAPABILITY_UNSIGNED` | 1u<<1 |
| `cudaAtomicCapabilityReduction` | 1u<<2 | `CU_ATOMIC_CAPABILITY_REDUCTION` | 1u<<2 |
| `cudaAtomicCapabilityScalar32` | 1u<<3 | `CU_ATOMIC_CAPABILITY_SCALAR_32` | 1u<<3 |
| `cudaAtomicCapabilityScalar64` | 1u<<4 | `CU_ATOMIC_CAPABILITY_SCALAR_64` | 1u<<4 |
| `cudaAtomicCapabilityScalar128` | 1u<<5 | `CU_ATOMIC_CAPABILITY_SCALAR_128` | 1u<<5 |
| `cudaAtomicCapabilityVector32x4` | 1u<<6 | `CU_ATOMIC_CAPABILITY_VECTOR_32x4` | 1u<<6 |

→ 三张表**全部**编成 `static_assert`（编译期事实，换 CUDA 版本若数值漂了 → 编译期报错）。

## F7. IPC 句柄的**内容**能不能比？（§9.6 的更正）

任务书 §9.6 说「句柄内容是实现定义的 → 不能逐字节比」。**实测的结论更细**：

| 场景 | 能否逐字节比 |
| --- | --- |
| **同进程内**、对**同一分配**、官方 runtime vs 驱动 | **能** —— 实测**完全相同**（runtime 就是那次驱动调用本身） |
| **跨进程 / 跨运行** | **不能** —— 句柄编码了进程/分配的身份 |

→ 单元测试里比的是「**同进程、同一分配**」→ 逐字节相同（已断言）。
→ **差分测试**（官方 vs 我们跑在**不同进程**）→ **仍只能比返回码**，不能比句柄字节。
→ **调研报告的建议（「转发 + 差分比对句柄字节」）在不成立**：句柄字节跨进程本就不可比。

## F8. 验证

| # | 观察点 | 结果 |
| --- | --- | --- |
| 1 | 单元测试 | **359 通过 / 0 失败 / 2 跳过**（基线 352/0/2 + 本批 7 个用例） |
| 2 | `nm -D --defined-only` 里这 10 个（词边界） | **各一条 `T`**（`W` 均为 0） |
| 3 | `generated/opencuda_forwarders_cudart.cc` 里这 10 个 | **各 0 次**（没有弱桩残留） |
| 4 | `readelf -d` 的 NEEDED | `libstdc++.so.6` / `libgcc_s.so.1` / `libc.so.6` / `ld-linux-x86-64.so.2` → **没有 `libcuda.so.1`** |
| 5 | `nm -D --undefined-only` 里的 `cuIpc\|cuDevice\|cuCtx` | **0 个** |
| 6 | 差分（PM 跑） | 待跑 |

## F9. 已知限制（如实记录）

1. **官方会段错误的 2 条路径** → 我们返回 `cudaErrorInvalidValue(1)`（§F5）。
2. **单卡机**上的 P2P 只能测错误路径 —— 「两卡之间能真正启用对等访问」的**成功路径**
   本机**无法验证**（需要 ≥ 2 张可 P2P 的卡）。映射的正确性依据是**官方与驱动在
   同一输入下的返回码逐项一致**（§F1.2），以及 §F3 的**语义等价性**推导。
3. **跨进程 IPC** 在本机打不开（§F2.1）→ IPC 的**跨进程**路径本机**无法验证**。
4. **主 context 的引用**故意不释放（§F3 末）→ 每个被访问过的设备多持有一份引用（有界）。

## F10. 相关文件

| 文件 | 内容 |
| --- | --- |
| `src/libcudart/ipc/ipc_p2p.cc` | 10 个入口（全部驱动直通）+ 驱动 API 的 dlsym + 错误码映射 + 布局/枚举/ABI static_assert |
| `src/libcudart/ipc/ipc_p2p.h` | 内部接口（观测钩子） |
| `tests/unit/cudart/test_cudart_ipc_p2p.cc` | 7 个用例（与官方的逐项比对、出参写入语义、句柄逐字节比对、NULL 入参不崩、枚举逐值等价） |

---

# G. 跨批次修复：驱动直通路径的**驱动初始化**（ISSUE-0001 · SA-0039）

## G0. 这一批在解决什么

**缺陷**：若一个**驱动直通**符号是**进程的第一个 CUDA 调用**，我们返回 **3**
（`cudaErrorNotInitialized` / `CUDA_ERROR_NOT_INITIALIZED`），而**官方 runtime 会惰性初始化驱动**
→ 官方返回正常的业务错误码。

**根因**：官方 runtime **惰性初始化**驱动（`cuInit` + 当前设备的 primary context）；
我们的驱动直通实现**直接 `dlopen` + `dlsym` 调驱动** → 驱动还没初始化。

**为什么差分测不出来**：差分框架的**全部用例在同一个进程里跑** → 前面的用例（走转发层的
`cudaRuntimeGetVersion` / `cudaDriverGetVersion`）**已经把驱动初始化了** →
后面的驱动直通用例看不到「驱动未初始化」。
→ **必须**用「**独立进程 + 只调一个符号**」的探针验（AGENTS.md §6.2 新增的那条纪律）。

**修法**：所有驱动直通路径的**公开入口**先调共享工具
`::opencuda::common::EnsureDriverInitialized()`（`src/common/driver_init.h`）。

## G1. 修复前后的对照（PM 的 §二 那张表，**改完之后**的实测）

实测条件：CUDA 13.0 · RTX 4070 Laptop sm_89 · **每个符号独立进程** · 官方改名副本 vs 我们的产物。

| 符号 | 批次 | 官方 | 我们（改之前） | 我们（**改之后**） | 判定 |
| --- | --- | --- | --- | --- | --- |
| `cudaOccupancyMaxActiveBlocksPerMultiprocessor` | SA-0031 | 98 | 500 | **98** ✅ | 见 §G5（**不是**本缺陷） |
| `cudaMemcpy2D` | SA-0032 | 1 | 3 | **1** | 一致 |
| `cudaGraphGetNodes` | SA-0035 | 1 | 3 | **1** | 一致 |
| `cudaGraphDestroy` | SA-0035 | 1 | 3 | **1** | 一致 |
| `cudaStreamBeginCapture` | SA-0035 | 900 | 3 | **900** | 一致 |
| `cudaEventCreateWithFlags` | SA-0036 | 0 | 3 | **0** | 一致 |
| `cudaKernelSetAttributeForDevice` | SA-0036 | 400 | 3 | **400** | 一致 |
| `cudaStreamGetPriority` | SA-0036 | 0 | 3 | **0** | 一致 |

不受影响（未动）：SA-0030 的 `cudaCreateChannelDesc`（纯结构体填充，不碰驱动）；
SA-0037 的 `cudaDeviceCanAccessPeer` / `cudaIpcGetMemHandle`（**改之后仍然一致**）。

## G2. **只 `cuInit(0)` 不够**（本批实测 —— 与「照抄 SA-0037」的预期不同）

SA-0037 在 `ipc_p2p.cc` 里自己写的 `EnsureDriverInitialized()` **只做 `cuInit(0)`** ——
那对它那一族（device 级查询，**不需要 context**）是够的，但**对需要 context 的族不够**。

实测（直接对 `libcuda.so.1` 发调用，**独立进程**）：

| 驱动调用 | 只 `cuInit(0)` | 再 + primary context | 官方 runtime |
| --- | --- | --- | --- |
| `cuEventCreate(&e, 2)` | **201** | **0** | 0 |
| `cuStreamGetPriority(CU_STREAM_LEGACY, &p)` | **201** | **0** | 0 |
| `cuStreamBeginCapture_v2(LEGACY, 0)` | **201** | **900** | 900 |
| `cuMemcpy2D_v2(host/host, 两侧全 NULL)` | **201** | **1** | 1 |
| `cuGraphGetNodes(NULL, NULL, &n)` | 1 | 1 | 1 |
| `cuGraphDestroy(NULL)` | 1 | 1 | 1 |
| `cuKernelSetAttribute(8, 1024, NULL, 0)` | 400 | 400 | 400 |

→ 201 = `CUDA_ERROR_INVALID_CONTEXT`。**必须**再保证「有一个 current context」
（官方 runtime 惰性初始化做的就是这件事：当前设备 = 0 的 primary context）。

## G3. 共享工具的语义（`src/common/driver_init.h`）

1. `dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL)` —— 用**库名**（AGENTS.md §8.2 禁止硬编码绝对路径）；
2. `dlsym("cuInit")` → `cuInit(0)`。**幂等**（实测连续两次都返回 0）；
3. `cuCtxGetCurrent(&ctx)`：
   * **已经有** current context → **什么都不做**（可能是官方 runtime 或调用方自己建的，不覆盖别人的选择）；
   * **没有** → `cuDevicePrimaryCtxRetain(&ctx, 0)` + `cuCtxSetCurrent(ctx)`
     （引用**故意不释放** —— context 必须一直存活，与 SA-0037 同一理由）；
4. 进程内**只做一次**（函数内 `static`，C++11 起线程安全）。

**实测不扰动官方 runtime**：本工具跑完之后，官方改名副本的
`cudaRuntimeGetVersion` / `cudaGetDeviceCount` / `cudaSetDevice(0)` / `cudaMalloc(1024)` /
`cudaFree` / `cudaSetDeviceFlags(0)` / `cudaGetLastError` **全部返回 0**（2026-12-04 实测）。

**失败时**：返回 `false` → 调用方返回 `cudaErrorInitializationError(3)`（不自己编错误码）。
⚠️ **这一分支在本机无法实测**（本机驱动正常，造不出「驱动初始化失败」的场景）。

## G4. 接入的公开入口清单（**50 个**，5 个实现文件）

| 文件 | 批次 | 接入的公开入口 | 个数 |
| --- | --- | --- | --- |
| `src/libcudart/runtime/runtime_occupancy.cc` | SA-0031 | `cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags` · `cudaOccupancyAvailableDynamicSMemPerBlock` · `cudaOccupancyMaxActiveClusters` · `cudaOccupancyMaxPotentialClusterSize` | 4 |
| `src/libcudart/runtime/runtime_memcpy_2d3d.cc` | SA-0032 | `cudaMemcpy2D` · `cudaMemcpy2DAsync` · `cudaMemcpy2DFromArray` · `cudaMemcpy2DFromArrayAsync` · `cudaMemcpy2DToArray` · `cudaMemcpy2DToArrayAsync` · `cudaMemcpy2DArrayToArray` · `cudaMemcpy3D` · `cudaMemcpy3DAsync` · `cudaMemcpy3DPeer` · `cudaMemcpy3DPeerAsync` · `cudaMemcpy3DBatchAsync` | 12 |
| `src/libcudart/graph/graph_capture_chain.cc` | SA-0035 | `cudaStreamBeginCapture` · `cudaStreamEndCapture` · `cudaStreamGetCaptureInfo` · `cudaThreadExchangeStreamCaptureMode` · `cudaGraphGetNodes` · `cudaGraphInstantiateWithFlags` · `cudaGraphDestroy` · `cudaGraphLaunch` | 8 |
| `src/libcudart/stream/stream_launch_dispatch_event.cc` | SA-0036 | `cudaStreamCreateWithFlags` · `cudaStreamCreateWithPriority` · `cudaStreamGetAttribute` · `cudaStreamSetAttribute` · `cudaStreamCopyAttributes` · `cudaStreamGetDevice` · `cudaStreamGetId` · `cudaStreamGetPriority` · `cudaStreamWaitEvent` · `cudaStreamAddCallback` · `cudaStreamAttachMemAsync` · `cudaKernelSetAttributeForDevice` · `cudaLaunchHostFunc` · `cudaGetDriverEntryPoint` · `cudaEventCreateWithFlags` · `cudaEventRecordWithFlags` | 16 |
| `src/libcudart/ipc/ipc_p2p.cc` | SA-0037 | 10 个入口**改用共享工具**（删掉本文件原来那个只做 `cuInit(0)` 的本地版本） | 10 |

⚠️ SA-0036 的 3 个**转发**入口（`cudaLaunchCooperativeKernel` / `cudaGetExportTable` /
`cudaEventCreateFromEGLSync`）**故意不接** —— 它们走官方 runtime，官方自己会惰性初始化。

## G5. `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 的 500 **不是**本缺陷

PM 表里「我们 = 500」是**探针环境**造成的，不是驱动初始化问题：

* 该符号**不在** SA-0031 的文件里 —— 它是 `src/libcudart/launch/launch_func_attributes.cc`
  （SA-0011）的**转发**实现（`OPENCUDA_FORWARD_CUDA`）；
* 探针脚本**没有设** `OPENCUDA_REAL_LIB_DIR` → 转发层找不到官方改名副本
  → 返回 **500**（`cudaErrorSymbolNotFound`）；
* **设上** `OPENCUDA_REAL_LIB_DIR=<构建目录>/cuda-real` 之后，官方 98 / 我们 **98** → **一致**
  （改动前后都一样）。

→ 该符号**不需要**（也不应该）改：它走官方 runtime，官方自己会惰性初始化驱动。
→ ⚠️ 建议 PM 把探针脚本改成**显式设置** `OPENCUDA_REAL_LIB_DIR`，否则所有**转发**符号都会被误判成 500。

## G6. 验证

| # | 观察点 | 结果 |
| --- | --- | --- |
| 1 | 独立进程探针跑 §G1 那张表的符号 | **全部与官方一致**（不再出现 3） |
| 2 | 独立进程探针跑**全部 50 个接入入口**里的 48 个可测组合 | **43 个一致**；5 个不一致是**既有差异**（见 §G7），改动前后**完全相同** |
| 3 | 单元测试 | **361 通过 / 0 失败 / 3 跳过**（基线 359/0/2 → **只增不减**） |
| 4 | `readelf -d libcudart.so.13 \| grep NEEDED` | `libstdc++.so.6` / `libgcc_s.so.1` / `libc.so.6` / `ld-linux-x86-64.so.2` → **没有 `libcuda.so.1`** |
| 5 | `nm -D --undefined-only libcudart.so.13 \| grep -i cuInit` | **0 个**（`cu*` 未定义符号整体 **0 个**） |
| 6 | 导出符号集（改之前 vs 改之后） | **完全相同**（`T=146` / `W=283` / 合计 429；`diff` 为空） |
| 7 | 差分（PM 跑） | 待跑 |

## G7. 本批**顺带发现**的既有差异（**不属于** ISSUE-0001，未修）

`cudaMemcpy2D{From,To}Array[Async]` / `cudaMemcpy2DArrayToArray`（SA-0032）在
「**array 句柄为 NULL 且 `kind` 不合法**」这个组合上与官方不一致：

| 入参 | 官方 | 我们 |
| --- | --- | --- |
| `cudaMemcpy2DFromArray(NULL, 64, NULL, 0,0, 64,4, H2H)` | **21** | **400** |
| `cudaMemcpy2DFromArrayAsync(同上, NULL)` | **21** | **400** |
| `cudaMemcpy2DToArray(NULL, 0,0, NULL, 64, 64,4, H2H)` | **21** | **400** |
| `cudaMemcpy2DToArrayAsync(同上, NULL)` | **21** | **400** |
| `cudaMemcpy2DArrayToArray(NULL, 0,0, NULL, 0,0, 64,4, H2H)` | **21** | **400** |

原因：SA-0032 的实现**先**判 `array == NULL → 400`（`kNullArrayHandle`），
而官方**先**判 `kind`（array 变体的 kind 不合法 → `21` = `cudaErrorInvalidMemcpyDirection`）。
→ **校验顺序**问题，**改动前后完全相同**（已实测确认）→ 与驱动初始化无关。
→ **本批未修**（任务书 §六：不得改动那 5 个文件里与「驱动初始化」无关的逻辑）→ **建议 PM 单独派单**。

## G8. 已知限制（如实记录）

1. **「驱动初始化失败」这个分支本机无法实测**（本机驱动正常）→ 按「返回 3」处理（§G3）。
2. **primary context 用的是设备 0**：仅在「**完全没有** current context」时才建，
   且固定用 runtime 的默认当前设备（0）。若调用方在**没有** current context 的情况下
   已经通过官方 runtime 把当前设备切到了非 0（极端组合），我们看不到那个状态 → 会用设备 0。
   正常路径（官方 runtime 已初始化 → 有 current context）**不受影响**。
3. **primary context 的引用故意不释放**（有界：整个进程只多持有一份）。
4. `src/common/driver_init.cc` **目前不在构建里**（`opencuda_core` 用的是**显式源文件清单**，
   不是 GLOB；而本批白名单不含 `CMakeLists.txt`）→ `EnsureDriverInitialized()` 的定义以
   `inline` 放在 `driver_init.h` 里。`driver_init.cc` 是配套的**编译期自检 TU**
   （已单独用 `g++ -Wall -Wextra -c` 编过，退出码 0、产出 0 个符号）。
   PM 若把它加进 `opencuda_core`，**不会**产生重复符号，也**不需要**改调用方。

## G9. 相关文件

| 文件 | 内容 |
| --- | --- |
| `src/common/driver_init.h` | 共享的 `EnsureDriverInitialized()`（`inline`，含全部实测依据与语义说明） |
| `src/common/driver_init.cc` | 编译期自检 TU（数值契约的 `static_assert`；目前不在构建里，见 §G8.4） |
| `tests/unit/cudart/test_cudart_driver_init.cc` | 3 个用例：`FirstCallMatchesOfficial`（14 个符号 × 官方/我们各一个**独立进程**）· `ChildProbe`（子进程探针）· `ProductHasNoLinkTimeDriverDependency` |

---

# H. 第六批 · 显存池（memory pool）族（20 个符号 · SA-0038）

> 任务：`T-m7-runtime-mempool` · 登记 ID `SA-0038`
> 实现：`src/libcudart/memory/mempool.cc` + `.h`（**新建**，未覆盖 `memory/` 下任何既有文件）
> 单测：`tests/unit/cudart/test_cudart_mempool.cc`（**50 个用例**）
> 实测环境：2026-12-04 · CUDA 13.0（nvcc V13.0.88）· RTX 4070 Laptop sm_89 · **单卡** · WSL2 Ubuntu 24.04

## H0. 这一批在解决什么

阶段 2 第 5 批：**显存池这一族 20 个符号**，全部有驱动等价物。
PyTorch 的 caching allocator 在 `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync` 时切到它。

**20 个符号全部自研（驱动 API 直通），0 个转发。**
理由：官方这一族是**驱动 API 的薄封装**（runtime 的「池 / 属性 / 位置 / 句柄类型」翻译成
驱动的同款参数，出参再搬回来）→ 走同一条路就与官方逐项一致。

## H1. 驱动符号映射（⚠️ 不是「cu + 去掉 cuda」）

| runtime | 驱动 | ⚠️ |
| --- | --- | --- |
| `cudaMallocAsync` | **`cuMemAllocAsync`** | ⚠️ **不是** `cuMallocAsync`（驱动里没有这个名字） |
| `cudaFreeAsync` | **`cuMemFreeAsync`** | 同上 |
| `cudaMallocFromPoolAsync` | **`cuMemAllocFromPoolAsync`** | 同上 |
| 其余 17 个 | 同名（`cuMemPool*` / `cuMem*MemPool` / `cuDevice*MemPool`） | |

**已核对 `libcuda.so.1` 的导出表**：这 20 个驱动符号**各存在且恰好 1 个定义**，
且**没有** `_v2` / `_v3` 之类的版本后缀变体 → 直接用基名 `dlsym`。
（另外还导出 `cuMemAllocAsync_ptsz` / `cuMemFreeAsync_ptsz` / `cuMemAllocFromPoolAsync_ptsz`
—— 那是「默认流变体」族的，**本批不碰**。）

## H2. 布局与枚举核对（PM 任务书 §八.4 / §八.5 的复核结果）

### H2.1 结构体：两侧宽度与偏移**完全一致**（复核通过）

| runtime | sizeof | driver | sizeof | 关键偏移（两侧相同） |
| --- | --- | --- | --- | --- |
| `cudaMemPoolProps` | **88** | `CUmemPoolProps` | **88** | allocType@0 · handleTypes@4 · location@8 · win32SecurityAttributes@16 · maxSize@24 · usage@32 · reserved@34 |
| `cudaMemAccessDesc` | **12** | `CUmemAccessDesc` | **12** | location@0 · flags@8 |
| `cudaMemLocation` | **8** | `CUmemLocation` | **8** | type@0 · id@4 |
| `cudaMemPoolPtrExportData` | **64** | `CUmemPoolPtrExportData` | **64** | `unsigned char reserved[64]` |

→ 实现里**逐字段搬** + `static_assert(sizeof / offsetof)` 钉死（不 memcpy 整个结构体）。

### H2.2 ⚠️ 任务书 §八.5 的一处**对照表错误**（已纠正）

任务书把 `cudaMemAllocationType` 这一族对到了 `CU_MEM_LOCATION_TYPE_DEVICE / _HOST`
—— 那是**位置类型**枚举，不是**分配类型**枚举。正确的对应是：

| runtime | 值 | driver | 值 |
| --- | --- | --- | --- |
| `cudaMemAllocationTypeInvalid` | 0 | `CU_MEM_ALLOCATION_TYPE_INVALID` | 0 |
| `cudaMemAllocationTypePinned` | 1 | `CU_MEM_ALLOCATION_TYPE_PINNED` | 1 |
| `cudaMemAllocationTypeManaged` | 2 | `CU_MEM_ALLOCATION_TYPE_MANAGED` | 2 |

数值恰好都是 0/1/2，所以**结论（可直传）不变**，但代码里按
`CU_MEM_ALLOCATION_TYPE_*` 钉死。

### H2.3 枚举：数值逐个相同（复核通过）

* 访问标志 `ProtNone/Read/ReadWrite` = 0/1/3 ↔ `CU_MEM_ACCESS_FLAGS_PROT_*` = 0/1/3
* 句柄类型 `None/PosixFD/Win32/Win32Kmt/Fabric` = 0/1/2/4/8 ↔ `CU_MEM_HANDLE_TYPE_*`
* 位置类型 `Invalid/None/Device/Host/HostNuma/HostNumaCurrent` = 0/0/1/2/3/4
  ↔ `CU_MEM_LOCATION_TYPE_*`
* 池属性 `cudaMemPoolReuseFollowEventDependencies … cudaMemPoolAttrUsedMemHigh` = 1…8
  ↔ `CU_MEMPOOL_ATTR_*` = 1…8

### H2.4 唯一的宽度陷阱

`cudaMemPoolExportToShareableHandle` / `cudaMemPoolImportFromShareableHandle` 的 `flags`：
**runtime 是 `unsigned int`（4 字节）**，**驱动是 `unsigned long long`（8 字节）**
→ 转换时**零扩展**（`static_cast<unsigned long long>(flags)`）。

## H3. ⚠️ 官方与驱动**仅有的 2 处行为差异**（200+ 场景实测）

### H3.1 差异 1：`cudaMemPoolSetAccess(pool, NULL, 0)` —— **已显式修正**

| 调用 | 官方 | 驱动 | 我们的实现 |
| --- | --- | --- | --- |
| `cudaMemPoolSetAccess(合法池, NULL, 0)` | **0** | **1** | **0**（短路，不调驱动） |
| `cudaMemPoolSetAccess(NULL, NULL, 0)` | **1** | 1 | **1**（短路条件带 `memPool != NULL`） |
| `cudaMemPoolSetAccess(合法池, 非NULL desc, 0)` | 0 | 0 | 0 |

实测细节：官方对 `(合法池, NULL, 0)` 是**纯 no-op** —— 之后 `GetAccess` 仍是默认值 3
（ProtReadWrite），状态没被改动；再调一次正常的 `SetAccess` 也照常成功。
重复验证 2 次（独立进程），结论一致。

⚠️ **实现里踩到的一个坑**（已修，单测 `MempoolAccess.SetAccessMatrixMatches` 的
`count=0` 一行抓到的）：`std::vector` 在 `size()==0` 时 `data()` **可能返回 nullptr**
→ 会把「非 NULL descList + count 0」错变成「NULL + count 0」→ 落进上面那条短路路径
返回 0 是对的，但驱动会返回 1…… 实际上是把**该走驱动**的路径变成了**短路**路径。
更糟的是反过来：若不加 `memPool != NULL`，`pool==NULL` 也会被误判成成功。
→ 现在 `converted.resize(count > 0 ? count : 1)`，保证 `count == 0` 时给驱动的仍是非空指针。

### H3.2 差异 2：`cudaMemPoolSetAccess(pool, descList, SIZE_MAX)` —— **未处理，如实记录**

| 调用 | 官方 | 驱动 | 我们的实现 |
| --- | --- | --- | --- |
| `cudaMemPoolSetAccess(合法池, descList, SIZE_MAX)` | **2**（`cudaErrorMemoryAllocation`） | **801**（`cudaErrorNotSupported`） | **801** |

**为什么不修**：`count == SIZE_MAX` 是荒谬入参，而官方那个 `2` 的**触发边界没能测出来**
—— 实测 `count = 1<<20` 时官方会**越界读 `descList` 然后段错误**，边界落在「缓冲够大」的
前提上，没法安全地二分。按 AGENTS.md §11.4「不要猜」→ 保持驱动直通。
→ **请 PM 决定**是否要为这条路径写差分用例。

## H4. ⚠️ 官方（与驱动）会**段错误**的路径 —— 我们不崩

**逐侧单独跑**确认是谁崩（每个 case 一个独立进程）：

| 场景 | 官方 | 驱动 | 我们的返回 | 处理 |
| --- | --- | --- | --- | --- |
| `cudaMemPoolSetAttribute(合法池, 合法attr, value=NULL)` | **段错误** | **段错误** | **1** | 显式守卫 |
| `cudaMemPoolSetAttribute(合法池, attr=99, value=NULL)` | **段错误** | **段错误** | **1** | 显式守卫 |
| `cudaMemSetMemPool({Device,-1}, Pinned, 合法池)` | **段错误** | **段错误** | **1** | 显式守卫 |
| `cudaMemGetMemPool(&p, {Device,-1}, Pinned)` | **段错误** | **段错误** | **1** | 显式守卫 |
| `cudaMemGetDefaultMemPool(&p, {Device,-1}, Pinned)` | **段错误** | **段错误** | **1** | 显式守卫 |
| `cudaMemPoolSetAccess(合法池, NULL, 1)` | **段错误** | 1 | **1** | 纯直通（天然不崩） |
| `cudaMemPoolSetAccess(NULL, NULL, 1)` | **段错误** | 1 | **1** | 纯直通 |
| `cudaMemPoolGetAccess(NULL, 合法池, 合法location)` | **段错误** | 1 | **1** | 纯直通 |

理由与 SA-0035 对 `cudaThreadExchangeStreamCaptureMode(NULL)` 的处理同一原则：
**一个库因为参数为空就段错误是内存安全缺陷，不是值得复刻的「行为」。**

### H4.1 ⚠️ `location.id < 0` **只在 `location.type == Device` 时会崩**

| location | `cudaMemSet/Get/GetDefaultMemPool` | `cudaMemPoolSetAccess` | `cudaMemPoolGetAccess` |
| --- | --- | --- | --- |
| `{Device, -1}` | **段错误**（两侧都崩）→ 我们 1 | 101（不崩） | 1（不崩） |
| `{Device, 99}` | 1 | 101 | 1 |
| `{Host, -1 / 0 / 1 / 99 / INT_MAX}` | **0**（Host 的 id 被完全忽略） | 801 | 0 |
| `{HostNuma, -1}` | 1（不崩） | 801 | — |
| `{HostNuma, 0}` | 0 | 801 | — |
| `{HostNuma, 1 / 99}` | 1 | 801 | — |

→ 守卫 `IsCrashingLocation()` **只在 `type == Device && id < 0` 时**生效，
且**只**装在 `cudaMemSetMemPool` / `cudaMemGetMemPool` / `cudaMemGetDefaultMemPool` 三个入口。

## H5. 校验顺序（**每个符号都测了「两个参数同时非法」**）

> 本项目已因校验顺序错了 4 次（SA-0037 三处 + SA-0032 五处 = `ISSUE-0002`）→ 本批逐个实测。

| 符号 | 官方的校验顺序 | 「两个同时非法」的实测 |
| --- | --- | --- |
| `cudaMallocAsync` | **devPtr 先于 size** | `NULL + size=0` → 1；`NULL + SIZE_MAX` → 1 |
| `cudaFreeAsync` | ——（没有「必失败」的参数） | `NULL + legacy 流` → **0**（空指针是合法 no-op） |
| `cudaMallocFromPoolAsync` | **ptr / pool 都先于 size** | `ptr=NULL+size=0` → 1；`pool=NULL+size=0` → 1；`ptr=NULL+pool=NULL` → 1；三者同时 → 1 |
| `cudaMemPoolCreate` | `memPool` 与 `poolProps` 谁先都行（都返回 1）；`poolProps` 内部 `reserved[]` 必须全 0 | `memPool=NULL+poolProps=NULL` → 1；`memPool=NULL+allocType=99` → 1；`memPool=NULL+reserved[]脏` → 1 |
| `cudaMemPoolDestroy` | ——（单参数） | `pool=NULL` → 1；销毁默认池 → **1**；销毁设备当前池 → **1** |
| `cudaMemPoolSetAttribute` | **pool → value → attr** | `pool=NULL+value=NULL` → 1；`attr=99+value=NULL`（合法池）→ 官方**崩**（说明 value 先于 attr） |
| `cudaMemPoolGetAttribute` | **pool → value → attr** | `attr=99+value=NULL` → 1；三者同时 → 1 |
| `cudaMemPoolTrimTo` | —— | `pool=NULL` → 1 |
| `cudaMemPoolSetAccess` | **pool 先于 descList** | `pool=NULL+descList=NULL+count=0` → 1；`pool=NULL+descList=NULL+count=1` → 官方**崩**（说明它先解引用 descList） |
| `cudaMemPoolGetAccess` | **pool 先于 flags / location** | `flags=NULL+location=NULL` → 1；全 NULL → 1 |
| `cudaMemPoolExportPointer` | —— | `exportData=NULL+ptr=NULL` → 1 |
| `cudaMemPoolImportPointer` | —— | `ptr=NULL+exportData=NULL` → 1；`pool=NULL+exportData=NULL` → 1；全 NULL → 1 |
| `cudaMemPoolExportToShareableHandle` | —— | `handleType=99+handle=NULL` → 1；`pool=NULL+handleType=99` → 1；全非法 → 1 |
| `cudaMemPoolImportFromShareableHandle` | —— | `handle=NULL+handleType=99` → 1；`memPool=NULL+handle=NULL` → 1；全非法 → 1 |
| `cudaMemSetMemPool` | **location 先于 type** | `location=NULL+type=99` → 1；`location=NULL+pool=NULL` → 1；`loc.type=99+type=99` → 1 |
| `cudaMemGetMemPool` | **location 先于 memPool** | `memPool=NULL+location=NULL` → 1；全非法 → 1 |
| `cudaMemGetDefaultMemPool` | 同上 | 同上 |
| `cudaDeviceGetMemPool` | —— | `memPool=NULL+device=99` → 1；`memPool=NULL+device=-1` → 1 |
| `cudaDeviceSetMemPool` | —— | `device=99+pool=NULL` → 1；`device=-1+pool=NULL` → 1 |
| `cudaDeviceGetDefaultMemPool` | ⚠️ **device 先于 memPool** | `memPool=NULL+device=99` → **101**（而 `cudaDeviceGetMemPool(NULL,99)` → **1**） |

### H5.1 ⚠️ `cudaMemGetMemPool` / `cudaMemGetDefaultMemPool` 的 `memPool == NULL` → **官方返回 0**

官方**不校验出参**（实测 `cudaMemGetMemPool(NULL, {Device,0}, Pinned)` → **0**）。
→ 实现里**必须把 NULL 原样透传给驱动**（驱动也返回 0）。
**不要**加「出参为空就返回 1」的守卫 —— 那会与官方不一致。
（单测 `MempoolLocation.GetMemPoolMatches` 专门锁了这一条。）

## H6. 官方行为实测表（§九.1 的每一行）

| 符号 | 场景 | 官方 | 驱动 | 我们 | 依据 |
| --- | --- | --- | --- | --- | --- |
| `cudaMallocAsync` | `devPtr == NULL` | 1 | 1 | 1 | 显式守卫 |
| | `size == 0` | **0**，`*devPtr` 写成 **NULL** | 同 | 同 | 直通 + 成功后写回 |
| | 流为 legacy（0） | 0 | 0（`NULL` 与 `CU_STREAM_LEGACY` 都 0） | 0 | `TranslateStream` |
| | `size == SIZE_MAX` / 1TB | 2 | 2 | 2 | 直通 |
| `cudaFreeAsync` | `devPtr == NULL` | **0** | 0 | 0 | 直通（合法 no-op） |
| | 不是池分配的指针（`cudaMalloc`） | **0**（之后 `cudaFree` 会崩 → **不进差分**） | 0 | 0 | 直通 |
| | 主机栈指针 | 1 | 1 | 1 | 直通 |
| | 重复 free 同一池指针 | 1 | 1 | 1 | 直通 |
| | 池 ptr + legacy 流 | 0 | 0 | 0 | 10 种流组合全部 0 |
| `cudaMallocFromPoolAsync` | 池句柄 NULL | 1 | 1 | 1 | 直通 |
| | `ptr == NULL` | 1 | 1 | 1 | 显式守卫 |
| | `size == 0` | **0**，`*ptr` 写 NULL | 同 | 同 | 直通 + 成功后写回 |
| | `size == SIZE_MAX` | 2 | 2 | 2 | 直通 |
| `cudaMemPoolCreate` | `poolProps == NULL` | 1 | 1 | 1 | 显式守卫（不解引用） |
| | `memPool == NULL` | 1 | 1 | 1 | NULL 原样透传 |
| | `allocType` 非法（99 / -1 / 3 / MAX / Invalid(0)） | 1 | 1 | 1 | 直通 |
| | `allocType = Managed(2)` | **801** | 801 | 801 | 直通 |
| | `location.type` 非法（99 / None(0) / HostNumaCurrent(4)） | 1 | 1 | 1 | 直通 |
| | `location.type = Host(2)` / `HostNuma(3)` | **0** | 0 | 0 | 直通 |
| | `location.id = 1 / 99 / -1`（单卡） | 1 | 1 | 1 | 直通 |
| | `handleTypes` 任何非 0 | **1**（本机 `cudaDevAttrMemPoolSupportedHandleTypes == 0`） | 1 | 1 | 直通 |
| | `reserved[]` 非 0 | 1 | 1 | 1 | 逐字段搬 |
| | `usage` 任意值 | **0**（不校验） | 0 | 0 | 逐字段搬 |
| | `win32SecurityAttributes` 非 NULL | **0**（Linux 上忽略） | 0 | 0 | 逐字段搬 |
| | `maxSize = 0/1/1K/1M/1G/4G` | 0 | 0 | 0 | 直通 |
| | **`maxSize ≥ 1TB`** | **卡死**（100% CPU 不返回） | 卡死 | 卡死 | 见 §H9.1 |
| `cudaMemPoolDestroy` | 池句柄 NULL | 1 | 1 | 1 | 直通 |
| | 销毁**默认池** | **1**（会失败） | 1 | 1 | 直通 |
| | 销毁设备**当前**池 | **1** | 1 | 1 | 直通 |
| | 重复销毁（悬垂句柄） | 1（不崩） | 1 | 1 | ⚠ use-after-free，**不进差分** |
| `cudaMemPoolSetAttribute` | attr 非法（0 / 9..40 / 99 / -1） | 1 | 1 | 1 | 直通 |
| | `value == NULL` | **段错误** | 段错误 | **1** | 显式守卫（§H4） |
| | 只读 attr（5 / 7 / 9..40） | 1 | 1 | 1 | 直通 |
| | 可写 attr（1/2/3/4/**6**/**8**） | 0 | 0 | 0 | 直通 |
| `cudaMemPoolGetAttribute` | attr 非法（0 / ≥16 / 99 / -1） | 1 | 1 | 1 | 直通 |
| | **attr = 9..15** | **0**（写 **4** 字节） | 0 | 0 | 直通 |
| | `value == NULL` | 1（**不崩**） | 1 | 1 | 直通 |
| | `pool == NULL` | 1 | 1 | 1 | 直通 |
| `cudaMemPoolTrimTo` | 正常 / `SIZE_MAX` | 0 | 0 | 0 | 直通 |
| | `pool == NULL` | 1 | 1 | 1 | 直通 |
| | 默认池 trim | 0 | 0 | 0 | 直通 |
| `cudaMemPoolSetAccess` | `descList == NULL` + `count == 1` | **段错误** | 1 | **1** | 直通（§H4） |
| | `descList != NULL` + `count == 0` | 0 | 0 | 0 | 直通 |
| | `descList == NULL` + `count == 0` | **0** | **1** | **0** | **短路**（§H3.1） |
| | `flags` 非法（2/4/5/99/-1） | 1 | 1 | 1 | 逐字段搬 |
| | `flags = 0`（ProtNone） | **101** | 101 | 101 | 逐字段搬 |
| | `flags = 1`（ProtRead） | **801** | 801 | 801 | 逐字段搬 |
| | `flags = 3`（ReadWrite） | 0 | 0 | 0 | 逐字段搬 |
| | `location.type` = Host / None / 99 | **801** | 801 | 801 | 逐字段搬 |
| | `location.id` = 99 / -1 | **101** | 101 | 101 | 逐字段搬 |
| | `count` = 1/2/4/8 | 0 | 0 | 0 | 直通 |
| | `count` = 16…65536 | **801** | 801 | 801 | 直通 |
| | **`count ≥ 1<<20`** | **越界读后段错误** | 同 | 同 | ⚠ **不进差分** |
| | `count == SIZE_MAX` | **2** | **801** | **801** | §H3.2（**已知差异**） |
| `cudaMemPoolGetAccess` | 正常 | 0，`*flags=3`，`location` **不被改** | 同 | 同 | 成功后写回 |
| | 从未 `SetAccess` 过的池 | 0，`*flags=3`（默认 ReadWrite） | 同 | 同 | 成功后写回 |
| | `location.type = Host` | 0，`*flags=0` | 同 | 同 | 成功后写回 |
| | `location == NULL` | 1，`*flags` **保持原值** | 同 | 同 | 显式守卫 |
| | `flags == NULL` | **段错误** | 1 | **1** | 直通（§H4） |
| | `location.type=99` / `id=99` / `id=-1` | 1，两个出参都保持原值 | 同 | 同 | 失败不写出参 |
| `cudaMemPoolExportPointer` | 合法池指针 | **1**（本机无 handle type 支持） | 1 | 1 | 直通 |
| | `ptr == NULL` / `exportData == NULL` / 非池指针 / 主机指针 | 1 | 1 | 1 | 直通 |
| `cudaMemPoolImportPointer` | 全部场景 | 1 | 1 | 1 | 直通 |
| `cudaMemPoolExportToShareableHandle` | `handleType` 非法（99 / None / Win32 / Win32Kmt / Fabric / PosixFD） | **1**（本机全部失败），**写 0 字节** | 1 | 1 | 直通 |
| | `shareableHandle == NULL` / `pool == NULL` / `flags != 0` | 1 | 1 | 1 | 直通 |
| `cudaMemPoolImportFromShareableHandle` | `handle == NULL` / `handleType` = None / PosixFD / 99 / `memPool == NULL` / `flags != 0` | 1 | 1 | 1 | 直通 |
| | **`handleType = Win32(2)`** | **801** | 801 | 801 | 直通 |
| | **`handle = fd(-1)`** | **801** | 801 | 801 | 直通 |
| `cudaMemSetMemPool` | `location == NULL` / `type` 非法 / `pool == NULL` | 1 | 1 | 1 | 守卫 + 直通 |
| | `location.type` = 99 / Host / None / HostNuma | 1 | 1 | 1 | 直通 |
| | `location.id = 99` | 1 | 1 | 1 | 直通 |
| | **`location = {Device, -1}`** | **段错误** | 段错误 | **1** | 显式守卫（§H4） |
| `cudaMemGetMemPool` | 正常 | 0，出参 = 设备当前池 | 0 | 0 | 直通 |
| | `location == NULL` | 1，出参保持原值 | 同 | 同 | 显式守卫 |
| | **`memPool == NULL`** | **0**（不校验出参） | 0 | 0 | NULL 原样透传 |
| | `type = 99 / Invalid(0)` | 1 | 1 | 1 | 直通 |
| | **`type = Managed(2)`** | **801** | 801 | 801 | 直通 |
| | `location.type = 99 / None` | 1 | 1 | 1 | 直通 |
| | **`location.type = Host`** | **0** | 0 | 0 | 直通 |
| | `location.id = 99` | 1 | 1 | 1 | 直通 |
| | **`location = {Device, -1}`** | **段错误** | 段错误 | **1** | 显式守卫 |
| `cudaMemGetDefaultMemPool` | 与 `cudaMemGetMemPool` **逐项一致** | —— | —— | —— | 同上 |
| `cudaDeviceGetMemPool` | `device = 0` | 0 | 0 | 0 | 直通 |
| | `device = 99 / -1` | **1** | 1 | 1 | 直通 |
| | `memPool == NULL` | 1 | 1 | 1 | 直通 |
| `cudaDeviceSetMemPool` | 正常（设备 0 + 自建池） | 0 | 0 | 0 | 直通 |
| | `device = 99 / -1` / `pool == NULL` | 1 | 1 | 1 | 直通 |
| | **Host 位置的池** | 1 | 1 | 1 | 直通 |
| | 「池是别的设备的」 | **本机无法实测**（单卡） | —— | —— | 见 §H9.2 |
| `cudaDeviceGetDefaultMemPool` | `device = 0` | 0 | 0 | 0 | 直通 |
| | **`device = 99 / -1`** | **101**（与 `cudaDeviceGetMemPool` 的 1 **不同**） | 101 | 101 | 直通 |
| | `memPool == NULL` | 1 | 1 | 1 | 直通 |
| | `memPool == NULL + device == 99` | **101**（device 先被校验） | 101 | 101 | 直通 |

### H6.1 池句柄的等价性（实测）

* `cudaDeviceGetDefaultMemPool(0)` **==** `cudaDeviceGetMemPool(0)`（同一个句柄）
* 且 **==** `cudaMemGetDefaultMemPool({Device,0}, Pinned)`
* 且 **runtime 拿到的 == driver 拿到的**（`cudaMemPool_t` 就是 `CUmemoryPool`）

## H7. §九.2 的结论：`cudaMemPoolExportToShareableHandle` 的缓冲区该多大？

**本机无法回答。** 原因：`cudaDevAttrMemPoolSupportedHandleTypes == 0x0`
（实测：一个 handle type 都不支持）→ 官方对**任何** `handleType` 都返回 **1**，
且**一个字节都不写**。

实测细节（4096 字节哨兵缓冲 + 逐个尺寸 + 512 字节越界哨兵）：

| 缓冲大小 | 官方 rc | 被改写的最大下标 | 越界写 |
| --- | --- | --- | --- |
| 1 / 2 / 4 / 8 / 16 / 32 / 64 / 128 字节 | 1 | 0（= 写 0 字节） | **否** |
| 4096 字节 | 1 | 0 | **否** |

→ 我们与官方一致：**失败时不写任何字节、不越界**（单测
`MempoolShare.ExportToShareableHandleWritesNothingOnThisMachine` 专门锁了越界哨兵）。

**待验证**（需要一台支持 mempool IPC 的机器）：公开文档说缓冲区类型取决于 `handleType`
—— `POSIX_FILE_DESCRIPTOR` = 一个 `int`（4 字节）、`WIN32` = `HANDLE`、
`WIN32_KMT` = `D3DKMT_HANDLE`、`FABRIC` = `cudaMemFabricHandle_t`。
**本项目不做推测**（AGENTS.md §11.4）→ 记为「待验证」。

## H8. §九.3 / §九.4 的结论

### H8.1 §九.3：`cudaMemPoolCreate` 的 `poolProps` 哪些字段必填？

| 字段 | 必填？ | 官方行为 |
| --- | --- | --- |
| `allocType` | **必填**，且必须是 `Pinned(1)` | `Invalid(0)` / 3 / 99 / -1 / MAX → **1**；`Managed(2)` → **801** |
| `handleTypes` | **必须为 0**（本机） | 任何非 0 → **1**（`cudaDevAttrMemPoolSupportedHandleTypes == 0`） |
| `location.type` | **必填** | `Device(1)` / `Host(2)` / `HostNuma(3)` → 0；`None`/`Invalid(0)` / `HostNumaCurrent(4)` / 99 → **1** |
| `location.id` | `type=Device` 时**必须是存在的设备** | 0 → 0；1 / 99 / -1 → **1**（单卡）；`type=Host` 时**被完全忽略** |
| `maxSize` | 选填 | 0 / 1 / 1K / 1M / 1G / 4G → 0；**≥ 1TB → 卡死** |
| `usage` | 选填，**完全不校验** | 0x1 / 0x2 / 0x4 / 0xFFFF → 全 **0** |
| `win32SecurityAttributes` | 选填，**Linux 上忽略** | 非 NULL → **0** |
| `reserved[54]` | **必须全 0** | 任何非 0 → **1** |

### H8.2 §九.4：池属性的默认值（**实测**）

| attr | 名字 | 值类型 | 写入宽度 | 新建池默认值 | 默认池默认值 | 可写？ |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `ReuseFollowEventDependencies` | int | **4** 字节 | **1** | **1** | ✅ 0 |
| 2 | `ReuseAllowOpportunistic` | int | **4** 字节 | **1** | **1** | ✅ 0 |
| 3 | `ReuseAllowInternalDependencies` | int | **4** 字节 | **1** | **1** | ✅ 0 |
| 4 | `AttrReleaseThreshold` | cuuint64_t | **8** 字节 | **0** | **0** | ✅ 0 |
| 5 | `AttrReservedMemCurrent` | cuuint64_t | **8** 字节 | **0** | **0** | ❌ 1 |
| 6 | `AttrReservedMemHigh` | cuuint64_t | **8** 字节 | **0** | **0** | ✅ **0** |
| 7 | `AttrUsedMemCurrent` | cuuint64_t | **8** 字节 | **0** | **0** | ❌ 1 |
| 8 | `AttrUsedMemHigh` | cuuint64_t | **8** 字节 | **0** | **0** | ✅ **0** |
| 9..15 | （未在头文件枚举里） | int | **4** 字节 | 9→1 · 10→0 · 11→0 · 12→1 · 13..15→0 | 同 | ❌ 1 |

⚠️ **`Get` 的合法 attr 范围是 1..15**（0 与 ≥16 → 1），而**头文件只枚举到 8**
—— 9..15 官方返回 0 并写 4 字节。`Set` 的合法范围只有 1/2/3/4/6/8。
⚠️ **6（ReservedMemHigh）与 8（UsedMemHigh）可写**（头文件说「只能重置为 0」），
而 5 / 7 是只读 → 1。

**差分只比「两侧相等」，不钉死数值**（数值随运行时变化）——单测
`MempoolAttr.GetAttributeDefaultsMatch` 按这条写。

## H9. 已知限制（如实记录）

1. **`cudaMemPoolCreate` 的 `maxSize ≥ 1TB`（1<<40）会让官方与驱动都卡死**
   （实测 100% CPU、11 分钟不返回，只能用 `alarm()` / `timeout` 杀掉）。
   → 我们**保持驱动直通**（行为与官方一致），**不加守卫**。
   → 单测与差分**都不要覆盖** `maxSize ≥ 1TB`。
2. **「池是别的设备的」在 `cudaDeviceSetMemPool` 上无法实测**（本机单卡）。
3. **导入/导出那 4 个符号的成功路径本机无法验证**
   （`cudaDevAttrMemPoolSupportedHandleTypes == 0x0`）→ 只验证了失败码逐字一致。
4. **`cudaMemPoolSetAccess` 的 `count ≥ 1<<20` 会越界读后段错误**（官方与驱动都一样）
   → 单测与差分**都不要覆盖**。
5. **`cudaMemPoolSetAccess(pool, desc, SIZE_MAX)` 官方 2 / 我们 801**（§H3.2）→ 待 PM 决定。
6. **5 处官方段错误我们返回 1**（§H4）→ 若差分要覆盖这些路径，期望值应写
   「官方崩 / 我们返回 1」。
7. **`_ptsz` 变体不在本批**（`cudaMallocAsync_ptsz` / `cudaFreeAsync_ptsz` /
   `cudaMallocFromPoolAsync_ptsz` 归「默认流变体」族，等基名落地后再做）。

## H10. 实现方式：驱动 API 直通

* `dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL)`（**库名**，不是绝对路径）
  + `dlsym` 缓存（`std::call_once`）
* **每个公开入口都先调 `::opencuda::common::EnsureDriverInitialized()`**
  （SA-0039 立的规矩，修 `ISSUE-0001`）
* `CUresult` → `cudaError_t` 映射（12 条 `static_assert` 钉死数值）
* **结构体逐字段搬** + `static_assert(sizeof / offsetof)`（4 个结构体、17 个偏移）
* **枚举逐值 `static_assert`**（5 组、26 个值）
* **ABI 守卫**：20 个入口的 `decltype(&::cudaXxx)` 与官方声明逐字一致（20 条 `static_assert`）
* **出参只在成功时写**（`cudaMallocAsync` / `cudaMallocFromPoolAsync` /
  `cudaMemPoolGetAccess` / `cudaMemPoolExportPointer` / `cudaMemPoolImportPointer`）
* **观测钩子**：`opencuda_cudart_mempool_local_count()`（C 链接，`opencuda_*` 前缀被版本脚本导出）
  + `opencuda::cudart::MempoolLocalCallCount()`

## H11. ISSUE-0001 在本批的验证（驱动直通用例作为进程的第一个 CUDA 调用）

独立进程 + 只调一个符号（`DriverOnlyInit()` = 我们的 `EnsureDriverInitialized()`）：

| 驱动调用 | 无任何初始化 | `DriverOnlyInit()` 后 | 官方 runtime |
| --- | --- | --- | --- |
| `cuMemAllocAsync` | **3** | 0 | 0 |
| `cuMemPoolCreate` | —— | 0 | 0 |
| `cuDeviceGetDefaultMemPool` | —— | 0 | 0 |
| `cuDeviceGetMemPool` | —— | 0 | 0 |
| `cuMemPoolGetAttribute` | —— | 0（v=0） | 0 |
| `cuMemPoolTrimTo` | —— | 0 | 0 |
| `cuMemPoolSetAccess` | —— | 0 | 0 |
| `cuMemPoolGetAccess` | —— | 0（f=3） | 0 |
| `cuMemSetMemPool` / `cuMemGetMemPool` / `cuMemGetDefaultMemPool` | —— | 0 | 0 |
| `cuMemAllocFromPoolAsync` | —— | 0 | 0 |
| `cuDeviceSetMemPool` | —— | 0 | 0 |
| `cuMemPoolSetAttribute` | —— | 0 | 0 |
| `cuMemFreeAsync(0)` | —— | 0 | 0 |
| `cuMemPoolExportPointer` / `ImportPointer` / `ExportToShareableHandle` | —— | 1 | 1 |
| `cuMemPoolImportFromShareableHandle` | —— | 801 | 801 |

→ **不做初始化就会重犯 `ISSUE-0001`**（`cuMemAllocAsync` 返回 3 而官方返回 0）。
**本批 20 个入口全部接了 `EnsureDriverInitialized()`。**

## H12. 验证

| # | 观察点 | 结果 |
| --- | --- | --- |
| 1 | 单元测试 | **411 通过 / 0 失败 / 3 跳过**（基线 361/0/3 → **+50**，只增不减） |
| 2 | `nm -D --defined-only` 里这 20 个（词边界） | **各一条 `T`** ✅ |
| 3 | `grep -cE "\b<符号>\b" generated/opencuda_forwarders_cudart.cc` | **各 0 次** ✅ |
| 4 | `readelf -d \| grep NEEDED` | `libstdc++.so.6` / `libgcc_s.so.1` / `libc.so.6` / `ld-linux-x86-64.so.2` —— **没有 `libcuda.so.1`** ✅ |
| 5 | `nm -D --undefined-only \| grep -iE 'cuMem'` | **0 个** ✅ |
| 6 | 差分 | **PM 跑**（本 Agent 无差分权） |

单测覆盖（50 个用例，`tests/unit/cudart/test_cudart_mempool.cc`）：
`MempoolSurface`(3) · `MempoolLocalPath`(2) · `MempoolAbi`(4) · `MempoolAsync`(7) ·
`MempoolCreate`(4) · `MempoolDestroy`(3) · `MempoolAttr`(6) · `MempoolTrim`(2) ·
`MempoolAccess`(7) · `MempoolShare`(5) · `MempoolLocation`(4) · `MempoolDevice`(4)。

⚠️ **单测的「官方会段错误」路径只调我们那侧**（AGENTS.md §9.2.1 第 3 条：
官方会段错误的路径不进差分）—— 断言「不崩 + 返回 1」。

## H13. 相关文件

| 文件 | 内容 |
| --- | --- |
| `src/libcudart/memory/mempool.cc` | 20 个符号的驱动直通实现（含全部实测依据、布局钉死、ABI 守卫） |
| `src/libcudart/memory/mempool.h` | `MempoolLocalCallCount()` 声明 + 实现方式说明 |
| `tests/unit/cudart/test_cudart_mempool.cc` | 50 个用例：产物级 / 本地路径 / ABI / 20 个符号的并排比对 / 官方段错误路径的「我们不崩」 |

---

# I. 阶段 2 第 6 批 · 2D/3D memset + array 1D 拷贝（SA-0040）

> 任务：`T-m7-runtime-memset-array-copy` · 登记 ID `SA-0040` · 2026-12-04
> 实测环境：CUDA 13.0 · RTX 4070 Laptop（sm_89，**单卡**）· WSL2 Ubuntu-24.04
> **每个场景独立进程**（一个段错误会带走同进程后面全部结果）；GPU 行为**串行**测。

## I0. 这一批在解决什么

阶段 2 第 6 批：**2D/3D memset + array 的 1D 拷贝这一族 9 个符号**，
是 SA-0032（2D/3D 拷贝）的「memset 版」与「array 的 1D 版」。

**9 个符号全部自研（驱动 API 直通 / 自己拼），0 个转发。**

| 符号 | 路线 | 驱动入口 |
| --- | --- | --- |
| `cudaMemset2D` | 自研（**裸驱动直通**） | `cuMemsetD2D8_v2` |
| `cudaMemset2DAsync` | 自研（**裸驱动直通**） | `cuMemsetD2D8Async` |
| `cudaMemset3D` | **自己拼** | 逐层 `cuMemsetD2D8_v2` |
| `cudaMemset3DAsync` | **自己拼** | 逐层 `cuMemsetD2D8Async` |
| `cudaMemcpyToArray` | **自己拼** | 逐段 `cuMemcpy2D_v2` |
| `cudaMemcpyFromArray` | **自己拼** | 逐段 `cuMemcpy2D_v2` |
| `cudaMemcpyToArrayAsync` | **自己拼** | 逐段 `cuMemcpy2DAsync_v2` |
| `cudaMemcpyFromArrayAsync` | **自己拼** | 逐段 `cuMemcpy2DAsync_v2` |
| `cudaMemcpyArrayToArray` | **自己拼** | 逐段 `cuMemcpy2D_v2` |

## I1. ⚠️ 三个大坑（任务书 §8.2 / §8.3 / §8.4 的复核结果）

### I1.1 驱动侧**没有** 3D memset（复核通过）

`nm -D --defined-only libcuda.so.1 | grep cuMemset` 的全集：

```
cuMemsetD8 / D16 / D32          + _v2 + _v2_ptds + Async + Async_ptsz
cuMemsetD2D8 / D2D16 / D2D32    + _v2 + _v2_ptds + Async + Async_ptsz
```

**没有任何 `cuMemsetD3D*`** → `cudaMemset3D` / `cudaMemset3DAsync` **必须自己拼**
（按 depth 逐层调 2D memset），**不能**转发（任务书给的两条路里，
「自己拼」被实测证明可以做到**逐字节一致** → 选它）。

### I1.2 2D memset 的版本后缀**不对称**（复核通过）

| runtime | 驱动 | ⚠️ |
| --- | --- | --- |
| `cudaMemset2D` | **`cuMemsetD2D8_v2`** | 基名 `cuMemsetD2D8` 是 **v1**（`unsigned int` 字段）→ 必须 `_v2` |
| `cudaMemset2DAsync` | **`cuMemsetD2D8Async`** | ⚠️ **Async 没有 `_v2`**（只有基名 + `_ptsz`） |

驱动签名（`cuda.h:11388` / `cuda.h:11622`，只抄声明）：

```c
CUresult CUDAAPI cuMemsetD2D8(CUdeviceptr dstDevice, size_t dstPitch, unsigned char uc, size_t Width, size_t Height);
CUresult CUDAAPI cuMemsetD2D8Async(CUdeviceptr dstDevice, size_t dstPitch, unsigned char uc, size_t Width, size_t Height, CUstream hStream);
```

### I1.3 ⚠️ 驱动的专用 1D array 函数在 **2D array 上只认第一行**（**新发现**，任务书没写）

这是本批**最大的坑**，也是「为什么必须自己拼」的唯一理由。

实测（64×16 的 int8 array，rowBytes = 64）：

| 驱动调用 | CUresult |
| --- | --- |
| `cuMemcpyHtoA_v2(arr, 0, src, 16)` | 0 |
| `cuMemcpyHtoA_v2(arr, 1, src, 16)` | 0 |
| `cuMemcpyHtoA_v2(arr, 4, src, 16)` | 0 |
| `cuMemcpyHtoA_v2(arr, 63, src, 16)` | **1**（63+16 > 64） |
| `cuMemcpyHtoA_v2(arr, 64, src, 16)` | **1** |
| `cuMemcpyHtoA_v2(arr, 124, src, 16)` | **1** |
| `cuMemcpyHtoA_v2(arr, 0, src, 64)` | 0 |
| `cuMemcpyHtoA_v2(arr, 0, src, 1024)` | **1**（> rowBytes） |
| `cuMemcpyHtoA_v2(arr, 0, src, 2000)` | **1** |

`cuMemcpyAtoH_v2` / `cuMemcpyAtoA_v2` / `cuMemcpyDtoA_v2` / `cuMemcpyAtoD_v2`
**完全同规律**（`offset + count ≤ rowBytes` 才放行）。
**1D array（Height == 0）** 则是正常的线性偏移（`offset=124, count=16` → 0）。

而**官方 runtime 的语义是「跨行线性」**（实测）：

```
cudaMemcpyToArray(arr, wOffset=60, hOffset=1, src, count=16, H2D)
→ 写了线性 124..139（= 1×64 + 60 起，16 字节，跨到下一行），字节值 = src[0..15]
```

→ 专用 1D 函数**表达不了**这个语义 → 必须**按行分段**。

⚠️ **`cuMemcpy2D_v2` 本身也不会跨行**（实测）：

| 驱动调用 | CUresult |
| --- | --- |
| `cuMemcpy2D_v2(dst=ARRAY, dstX=0, dstY=0, W=64, H=1)` | 0 |
| `cuMemcpy2D_v2(dst=ARRAY, dstX=0, dstY=0, W=65, H=1)` | **1** |
| `cuMemcpy2D_v2(dst=ARRAY, dstX=60, dstY=1, W=16, H=1)` | **1** |
| `cuMemcpy2D_v2(dst=ARRAY, dstX=100, dstY=0, W=16, H=1)` | **1** |
| `cuMemcpy2D_v2(dst=ARRAY, dstX=0, dstY=16, W=16, H=1)` | **1**（dstY ≥ Height） |
| `cuMemcpy2D_v2(dst=ARRAY, dstX=0, dstY=15, W=64, H=1)`（3D array） | 0 |

→ **「分段」是我们自己做的**，驱动只提供「一段之内」的搬运。

## I2. 官方行为实测表 · `cudaMemset2D` / `cudaMemset2DAsync`

布局：pitch=96 / width=64 / height=4 / value=0xAB（先整块填 0xCD 哨兵）。

| 场景 | 官方 RC | 数据 | **驱动单独 RC** |
| --- | --- | --- | --- |
| 正常（pitch=96, w=64, h=4） | 0 | 行内 256 字节置位；**padding 128 字节未动** | 0（同） |
| `value = 0x1234` | 0 | 置的是 **0x34**（截断到低 8 位） | —— |
| `value = -1` | 0 | **0xFF** | —— |
| `value = 256` | 0 | **0x00** | —— |
| `devPtr == NULL` | **1** | —— | 1 |
| `pitch(8) < width(64)` | **1** | —— | 1 |
| `pitch == width`（64） | 0 | 4×64 = 256 字节全置位 | —— |
| `width == 0` | **0** | 什么都没写 | 0 |
| `height == 0` | **0** | 什么都没写 | 0 |
| `width == 0 && height == 0` | **0** | 什么都没写 | 0 |
| `pitch == 0`（w=64, h=4） | **1** | —— | 1 |
| `devPtr` 是宿主指针 | **1** | —— | 1 |
| **`height == 1` 且 `pitch(8) < width(64)`** | **0** | 64 字节置位 | 0 |
| **`height == 1` 且 `pitch == 0`** | **0** | 64 字节置位 | 0 |

→ **驱动单独就能复现官方的全部行为**（含 `width/height == 0` 短路），
所以我们**不加任何自己的校验**，参数原样交给驱动。

**校验顺序**（「两个参数同时非法」，每个符号都测了）：

| 两个同时非法 | 官方 RC | 结论 |
| --- | --- | --- |
| `devPtr == NULL` + `pitch < width` | 1 | 无法区分（都是 1） |
| `devPtr == NULL` + `width == 0` | **0** | **width == 0 短路在 devPtr 检查之前** |
| `devPtr == NULL` + `height == 0` | **0** | **height == 0 短路在 devPtr 检查之前** |
| `pitch < width` + `width == 0` | **0** | **width == 0 短路在 pitch 检查之前** |
| `devPtr == NULL` + `pitch == 0` | 1 | 都是 1 |
| `devPtr == NULL` + `pitch < width` + `height == 1` | 1 | height==1 时不查 pitch，但 devPtr 仍查 |

Async 与同步**逐条一致**；流取 legacy(0) / per-thread / 显式 legacy / 普通流
四种都返回 0 且数据相同。

## I3. 官方行为实测表 · `cudaMemset3D` / `cudaMemset3DAsync`

布局：`cudaMalloc3D(extent{64,4,2})` → pitch=512 / ysize=4 / xsize=64。

| 场景 | 官方 RC | 数据 / 结论 |
| --- | --- | --- |
| `extent{64,4,2}` | 0 | 覆盖 64×4×2 = **512** 字节；**padding 与层间空隙未动** |
| `extent{64,4,1}` | 0 | 256 字节 |
| `value = 0x1234` / `-1` | 0 | **0x34** / **0xFF**（截断到低 8 位） |
| `pitchedDevPtr.ptr == NULL` | **1** | —— |
| `pitchedDevPtr.ptr` 是宿主指针 | **1** | —— |
| `extent{0,0,0}` / `{0,4,2}` / `{64,0,2}` / `{64,4,0}` | **0** | 什么都没写 |
| **`width == 0` + `ysize == 0`** | **0** | **width == 0 短路在 ysize 检查之前** |
| `ysize == 0`（w=64,h=4,d=2） | **1** | —— |
| `ysize == 0`（w=64,h=4,**d=1**） | **1** | 与 `cudaMemcpy3D` 不同（那里 d==1 时 ysize==0 合法） |
| `ysize == 0`（w=64,**h=1**,**d=1**） | **1** | 即使 h==1&&d==1 也要查 ysize |
| `ysize(2) < height(4)` | **1** | —— |
| `ysize(8) > height(4)` | 0 | **层步进 = `pitch × ysize` = 4096**（**不是** pitch × height = 2048） |
| `ysize == 0 && height == 0` | **0** | `ysize >= height` 成立（0 >= 0）→ 循环里驱动回 0 |
| `pitch(8) < width(64)` | **1** | —— |
| `pitch == 0`（h=4, d=2） | **1** | —— |
| `pitch == 0`（**h=1, d=2**） | **1** | **depth>1 时 pitch 一定要查** |
| **`pitch == 0`（h=1, d=1）** | **0** | **h==1 && d==1 时 pitch 被忽略**（官方文档亦然） |
| **`pitch(8) < width(64)`（h=1, d=1）** | **0** | 同上 |
| `pitch(64) == width(64)` | 0 | —— |
| `pitch(64) < xsize(128)` | 0 | **xsize 完全不参与校验** |
| `pitch(32) >= width(16)`，xsize=128 | 0 | 判据是 `pitch >= extent.width` |
| `xsize == 0` | 0 | **xsize 被完全忽略** |
| `width(128) > xsize(64)` | 0 | **不校验 width ≤ xsize** |
| `depth == 3`（层 2 落在分配之外） | **1** | 驱动对越界设备指针回 **1**（**不崩**，实测） |

**校验顺序**：

| 两个同时非法 | 官方 RC | 结论 |
| --- | --- | --- |
| `ptr == NULL` + `extent{0,0,0}` | **0** | **width == 0 短路在 ptr 检查之前** |
| `ptr == NULL` + `pitch < width` | 1 | 无法区分 |
| `ptr == NULL` + `ysize == 0` | 1 | 无法区分 |
| `pitch < width` + `extent{0,0,0}` | **0** | **width == 0 短路在 pitch 检查之前** |

→ **实现**：`width == 0` → 立刻 0；`ysize < height` → 1；
`!(height == 1 && depth == 1) && pitch < width` → 1；然后逐层调驱动
（层步进 `pitch × ysize`）。

## I4. 2D 偏移换算（§九.4 的结论）

**官方是「跨行线性」**：

```
linear = hOffset × rowBytes + wOffset
rowBytes = arrayWidthInElements × elementSize
```

**`wOffset` 的单位是字节，`hOffset` 的单位是行。**

实测（64×16 int8 array，rowBytes=64，`src[i] = i+1`）：

| 调用 | 结果 |
| --- | --- |
| `(w=60, h=1, count=16)` | 线性 **124..139**，字节 = `src[0..15]` ✅ |
| `(w=8, h=3, count=16)` | 线性 **200..215** ✅ |
| `(w=60, h=0, count=68)` | 线性 **60..127**（跨两行）✅ |
| `(w=63, h=0, count=2)` | 线性 **63..64**（跨行）✅ |

实测（64×16 **float** array，rowBytes = **256**）：

| 调用 | 结果 |
| --- | --- |
| `(w=4, h=1, count=8)` | 线性 **260..267** ✅ |
| `(w=252, h=1, count=8)` | 线性 **508..515**（跨行）✅ |

实测（64×16 **双通道 int8** array，rowBytes = **128**）：

| 调用 | 结果 |
| --- | --- |
| `(w=4, h=1, count=8)` | 线性 **132..139** ✅ |

→ `rowBytes = Width × (desc.x+desc.y+desc.z+desc.w 位数 / 8)`，
位数为 0 的通道按 1 算（与 `cudaArrayGetInfo` 给的 `cudaChannelFormatDesc` 一致）。

**1D array（Height == 0）**：`rowBytes = Width × elemSize`，`rows = 1`
（实测 `hOffset = 1` → **1**）。

**3D array（Depth > 1）**：**depth 被完全忽略** —— 只有第 0 层可寻址
（实测 64×16×2 的 array：`count = 1024`（第 0 层整层）→ 0；
`count = 2048`（整块 3D）→ **1**）。

## I5. 边界（实测）

| 条件 | 官方 RC |
| --- | --- |
| `wOffset == rowBytes`（64 / 256 / 128） | **0**（等价于下一行第 0 列） |
| `wOffset == rowBytes + 1`（65 / 257 / 129） | **1** |
| `wOffset = 70 / 79 / 80 / 96 / 100 / 128 / 200`（> rowBytes） | **1** |
| `hOffset == height`（16） | **1** |
| `hOffset == height - 1`（15） | **0** |
| `hOffset = 100` | **1** |
| `linear + count == totalBytes`（刚好到末尾） | **0** |
| `linear + count == totalBytes + 1` | **1** |
| `(w=63, h=15, count=1)`（最后一个字节） | **0** |
| `(w=63, h=15, count=2)` | **1** |

→ **`wOffset > rowBytes` → 1**（注意是 `>`，`==` 允许）；
  **`hOffset >= rows` → 1**；**`linear + count > totalBytes` → 1**。

## I6. ⚠️ kind 的三条**不对称**规则（非常容易写错）

| 符号 | H2H(0) | H2D(1) | D2H(2) | D2D(3) | Default(4) | **未知（5/6/7/99/-1）** |
| --- | --- | --- | --- | --- | --- | --- |
| `cudaMemcpyToArray` | **21** | 继续 | **21** | 继续 | 继续 | **0（什么都不做！）** |
| `cudaMemcpyFromArray` | **21** | **21** | 继续 | 继续 | 继续 | **0（什么都不做！）** |
| `cudaMemcpyArrayToArray` | **21** | **21** | **21** | 继续 | 继续 | **21** |

⚠️ **未知 kind 在 ToArray / FromArray 上返回 0 且什么都不做**
（实测 `n_nonzero == 0` / `n_changed == 0`），在 ArrayToArray 上返回 21。
这不是「报错」，是**静默 no-op** —— 照抄 SA-0032 的「kind 越界 → 21」会错。

规则：**array 所在的那一侧必须是 device**
（ToArray 要求目的侧是 device → H2D / D2D / Default；
 FromArray 要求源侧是 device → D2H / D2D / Default；
 ArrayToArray 两侧都是 device → 只接受 D2D / Default）。

**kind 决定用哪个驱动函数（不能按指针推断，除非 kind == Default）**：

| 符号 | kind | 指针侧 | 实测（指针与 kind 不符时） |
| --- | --- | --- | --- |
| ToArray | H2D | 源 = **HOST**（`srcHost = src`） | 源是设备指针 → **0**（驱动接受 UVA 指针） |
| ToArray | D2D | 源 = **DEVICE**（`srcDevice = src`） | 源是宿主指针 → **1** |
| ToArray | Default | 按 `cuPointerGetAttribute` 推断 | 宿主 / 设备都 → 0 |
| FromArray | D2H | 目的 = **HOST**（`dstHost = dst`） | 目的是设备指针 → **0** |
| FromArray | D2D | 目的 = **DEVICE**（`dstDevice = dst`） | 目的是宿主指针 → **1** |
| FromArray | Default | 按指针推断 | 宿主 / 设备都 → 0 |
| ArrayToArray | D2D / Default | 两侧 ARRAY | —— |

⚠️ **「kind 说是 DEVICE 但指针其实是宿主内存」→ 1**（不是 21）；
  反过来「kind 说是 HOST 但指针其实是设备内存」→ **0**（驱动接受）。
  驱动侧实测：`cuMemcpy2D_v2(srcMemoryType=HOST, srcHost=设备指针)` → **0**；
  `cuMemcpy2D_v2(srcMemoryType=DEVICE, srcDevice=宿主指针)` → **1**（目的侧同理）。

## I7. 校验顺序（**每个符号都测了「两个参数同时非法」**）

| 符号 | 两个同时非法 | 官方 RC | 结论 |
| --- | --- | --- | --- |
| ToArray | `count == 0` + `kind = H2H` | **0** | **count == 0 最先** |
| ToArray | `count == 0` + `dst == NULL` | **0** | 同上 |
| ToArray | `dst == NULL` + `kind = H2H` | **21** | **kind 在 dst 之前** |
| ToArray | `dst == NULL` + `kind = D2D` | **400** | dst 在 kind 之后 |
| ToArray | `dst == NULL` + `kind = 99` | **0** | **未知 kind 直接 0（不查 dst）** |
| ToArray | `dst == NULL` + `src == NULL` | **400** | **dst 在 src 之前** |
| ToArray | `dst == NULL` + `wOffset` 越界 | **400** | dst 在边界之前 |
| ToArray | `src == NULL` + `wOffset` 越界 | **1** | src 在边界之前 |
| ToArray | `src == NULL` + `kind = D2D` | **1** | src → 1 |
| FromArray | `count == 0` + `kind = H2H` | **0** | **count == 0 最先** |
| FromArray | `src == NULL` + `kind = H2H` | **21** | **kind 在 src 之前** |
| FromArray | `src == NULL` + `kind = D2H` | **400** | src 在 kind 之后 |
| FromArray | `src == NULL` + `count == 0` | **0** | count == 0 最先 |
| FromArray | `src == NULL` + `dst == NULL` | **400** | **src 在 dst 之前** |
| FromArray | `src == NULL` + `wOffset` 越界 | **400** | src 在边界之前 |
| FromArray | `dst == NULL` + `wOffset` 越界 | **1** | dst → 1 |
| ArrayToArray | `count == 0` + `kind = H2H` / `kind = 99` | **0** | **count == 0 最先** |
| ArrayToArray | `dst == NULL` + `kind = 99` | **21** | **kind 在 dst 之前** |
| ArrayToArray | `dst == NULL` + `kind = D2D` | **400** | dst 在 kind 之后 |
| ArrayToArray | `src == NULL` + `kind = 99` | **21** | kind 在 src 之前 |
| ArrayToArray | `dst == NULL` + `count == 0` | **0** | count == 0 最先 |
| ArrayToArray | `dst == NULL` + `src == NULL` | **400** | 都是 400 |
| ArrayToArray | `src == NULL` + `wOffset` 越界 | **400** | src 在边界之前 |

→ **统一顺序**：`count == 0` → `kind` → **array 句柄 NULL(400)** →
  **指针 NULL(1)** → 边界(1)。

## I8. ArrayToArray 的两侧偏移是**各自独立的线性偏移**（实测）

| 调用（dst 偏移 / src 偏移 / count） | 结果 |
| --- | --- |
| `dst=(0,0)  src=(60,1)  64` | dst 线性 0..63 = src 线性 124..187 ✅ |
| `dst=(60,1) src=(0,0)   64` | dst 线性 124..187 ✅ |
| `dst=(60,1) src=(30,2)  64` | dst 线性 124..187 ✅ |
| `dst=(0,0)  src=(32,0)  64` | dst[0] = src[32] ✅ |
| `dst=(32,0) src=(32,0)  992` | dst 线性 32..1023 ✅ |
| `dst=(64,0) src=(0,0)   16` | dst 线性 64..79 ✅（wOffset == rowBytes） |
| `dst=(0,0)  src=(64,0)  16` | src 线性 64..79 ✅ |
| `srcW = 100` / `srcH = 16` / `dstW = 100` / `dstH = 16` | **1**（两侧各自校验） |

**两个 array 的宽度 / 高度可以不同**（实测 dst 64 宽 / src 128 宽 → 0，
dst 16 行 / src 8 行 → 0；两侧各用自己的 rowBytes）。

**dst == src（同一个 array）** → 0，且重叠拷贝的结果与线性语义一致
（`dst=(0,0) ← src=(32,0)` 同 array：dst[0] = 0x21 = src[32]）。

## I9. §九.2 的字节级数据比对结论（本批的**硬性**验收点）

| 观察点 | 结论 |
| --- | --- |
| `cudaMemset2D` 的 **pitch padding 区域** | 官方**不置** padding（padding 保持哨兵 0xCD）；我们逐字节一致 |
| `cudaMemset3D` 的 **padding 与层间空隙** | 官方**不置**；我们逐字节一致 |
| `cudaMemset3D` 的**层步进** | `pitch × ysize`（**不是** `pitch × height`）；实测 ysize=8 > height=4 时第 1 层在 4096 而非 2048 |
| array 的**未覆盖区域** | 官方不动；我们逐字节一致（测试前先清零，见 §I11 的坑） |
| array 的**跨行区域** | 官方按线性语义写到下一行；我们逐字节一致 |
| 5 个 array 符号的**全部 offset / count 组合** | 逐字节一致（含 `(60,1,16)` 跨行、`(63,0,2)` 跨行、`(0,0,1024)` 整块、`(63,15,1)` 末字节） |
| ArrayToArray 的**双偏移** | 逐字节一致（含两侧都跨行、两侧宽度不同、dst==src 重叠） |
| `value` 的**截断** | 见 §I10 |

## I10. §九.3 的结论：`value` 的截断语义

runtime 的 `value` 是 `int`，驱动的 `uc` 是 `unsigned char`。
**官方把 `value` 截断到低 8 位，不报错**（实测）：

| `value` | 官方置的字节 |
| --- | --- |
| `0x1234` | **0x34** |
| `-1` | **0xFF** |
| `256` | **0x00** |
| `0x1FF` | **0xFF** |
| `0xAB` | **0xAB** |

`cudaMemset3D` 同规律（实测 `0x1234` → 0x34；`-1` → 0xFF）。

## I11. 踩到的坑（pitfalls）

1. ⚠️ **驱动的专用 1D array 函数在 2D array 上只认第一行**（§I1.3）——
   任务书 §8.4 把它列为「路线 a」并说「换算公式要实测验证」，
   实测的结论是**路线 a 根本走不通**（不是公式错，是驱动的 offset 上界是
   `rowBytes`）。→ 必须走「逐行分段 + `cuMemcpy2D_v2`」。
2. ⚠️ **未知 `kind` 在 ToArray / FromArray 上是「静默 no-op 返回 0」**，
   在 ArrayToArray 上才是 21 —— 与 SA-0032 的「kind 越界 → 21」**不一致**，
   照抄会错。
3. ⚠️ **`wOffset == rowBytes` 是允许的**（等价于下一行第 0 列），
   而 **`hOffset == height` 不允许** —— 两侧的上界**不对称**。
   实测 `wOffset` 的上界是 `>`（`rowBytes + 1` → 1），不是 `>=`。
4. ⚠️ **3D array 的 depth 被完全忽略** —— 只有第 0 层可寻址
   （`count = 整块 3D` → 1）。`cudaArrayGetInfo` 会返回 depth，但**不能用**。
5. ⚠️ **`cudaMemset3D` 的 `ysize == 0` 在 `depth == 1` 时也非法** ——
   与 `cudaMemcpy3D` 相反（那里 `ysize == 0 && depth == 1` 合法，SA-0032 实测）。
6. ⚠️ **`cudaMemset3D` 的 pitch 检查在 `height == 1 && depth == 1` 时被跳过**，
   但 **`ysize` 检查不被跳过**（实测 `ysize == 0 && h == 1 && d == 1` → 1）。
7. ⚠️ **`width == 0` 在 `cudaMemset3D` 里短路在 `ysize` 检查之前**
   （实测 `width == 0 + ysize == 0` → 0，而 `ysize == 0` 单独出现是 1）。
8. ⚠️ **单测里「沿用 base 值」的哨兵不能用 0** —— `pitch == 0` / `ysize == 0`
   本身就是要测的非法输入；用 0 当哨兵会把这些用例悄悄变成「正常调用」
   （实测：5 条断言失败，`our_rc == official_rc` 全过，只有 `expected` 错）。
9. ⚠️ **`cudaArrayGetInfo` 的 `cudaChannelFormatDesc` 里位数为 0 的通道要按 1 算**
   （`desc.y/z/w == 0` 表示「该通道不存在」，直接乘会得到 0 元素大小）。
10. ⚠️ **array 必须先清零再测、释放前再清零**（SA-0034 已踩过）：
    array 内存不保证是零，且驱动会复用已释放的 array → 两个 array 拿到两份
    不同的旧数据 → 比对「未覆盖区域」时假失败。

## I12. 实现方式：驱动 API 直通 + 自己拼

* `dlopen("libcuda.so.1")`（**库名**）+ `dlsym` 缓存（进程内一次）
* `CUresult` → `cudaError_t` 映射（9 条 `static_assert` 钉死数值）
* 驱动结构体 `CUDA_MEMCPY2D` **逐字段搬** + 16 条 `offsetof` 的 `static_assert`
* 枚举逐值 `static_assert`（kind 5 个值 + `CUmemorytype` 4 个值）
* **每个公开入口都先调 `::opencuda::common::EnsureDriverInitialized()`**
* 观测钩子：`opencuda_cudart_memset_array_local_count()`（C 链接，`opencuda_*`
  前缀被版本脚本导出）+ `opencuda::cudart::MemsetArrayLocalCallCount()`

**分段算法**（array 侧用 `srcX/dstX + srcY/dstY` 定位；指针侧推进指针）：

```
pos = hOffset × rowBytes + wOffset;  remaining = count;  ptr_off = 0
while remaining > 0:
    seg = remaining
    若 src 是 array: seg = min(seg, src.rowBytes - pos % src.rowBytes)
    若 dst 是 array: seg = min(seg, dst.rowBytes - pos % dst.rowBytes)
    cuMemcpy2D_v2(..., WidthInBytes = seg, Height = 1)
    pos += seg;  ptr_off += seg;  remaining -= seg
```

⚠️ 指针侧用「**推进指针 + srcXInBytes/dstXInBytes = 0**」而不是
「srcXInBytes = 已推进字节」—— `Height == 1` 时 `srcPitch` 不参与寻址，
填 `seg` 即可满足驱动的 `pitch >= width` 校验（实测两种都对，前者更简单）。

## I13. ISSUE-0001 在本批的验证（每个符号作为**进程的第一个 CUDA 调用**）

独立进程 + 只调一个符号（不先调任何 CUDA API）：

| 符号 | 我们 | 官方 | 一致 |
| --- | --- | --- | --- |
| `cudaMemset2D(NULL, 96, 0xAB, 64, 4)` | **1** | 1 | ✅ |
| `cudaMemset2DAsync(NULL, …, NULL)` | **1** | 1 | ✅ |
| `cudaMemset3D({NULL,…}, 0xAB, {64,4,2})` | **1** | 1 | ✅ |
| `cudaMemset3DAsync({NULL,…}, …, NULL)` | **1** | 1 | ✅ |
| `cudaMemcpyToArray(NULL, 0, 0, src, 16, H2D)` | **400** | 400 | ✅ |
| `cudaMemcpyFromArray(dst, NULL, 0, 0, 16, D2H)` | **400** | 400 | ✅ |
| `cudaMemcpyToArrayAsync(NULL, …, NULL)` | **400** | 400 | ✅ |
| `cudaMemcpyFromArrayAsync(dst, NULL, …, NULL)` | **400** | 400 | ✅ |
| `cudaMemcpyArrayToArray(NULL, 0,0, NULL, 0,0, 16, D2D)` | **400** | 400 | ✅ |

→ **本批 9 个入口全部接了 `EnsureDriverInitialized()`，没有 3 / 201。**

## I14. 验证

| # | 观察点 | 结果 |
| --- | --- | --- |
| 1 | 单元测试 | **429 通过 / 0 失败 / 3 跳过**（基线 411/0/3 → **+18**，只增不减） |
| 2 | `nm -D --defined-only` 里这 9 个（词边界） | **各一条 `T`** ✅ |
| 3 | `grep -cE "\b<符号>\b" generated/opencuda_forwarders_cudart.cc` | **各 0 次** ✅ |
| 4 | `readelf -d \| grep NEEDED` | `libstdc++.so.6` / `libgcc_s.so.1` / `libc.so.6` / `ld-linux-x86-64.so.2` —— **没有 `libcuda.so.1`** ✅ |
| 5 | `nm -D --undefined-only \| grep -iE 'cuMem'` | **0 个** ✅ |
| 6 | 差分 | **PM 跑**（本 Agent 无差分权） |

单测覆盖（18 个用例，`tests/unit/cudart/test_cudart_runtime_memset_array.cc`）：
`ProductExportsNineStrongDefinitions` · `ProductHasNoLinkTimeDriverDependency` ·
`LocalPathIsUsedNotForwarded` · `Memset2DBytesMatchOfficialExactly` ·
`Memset2DValueIsTruncatedToLowEightBits` · `Memset2DErrorPathsAndValidationOrder` ·
`Memset2DAsyncMatchesOfficial` · `Memset3DBytesMatchOfficialExactly` ·
`Memset3DLayerStrideUsesYsize` · `Memset3DErrorPathsAndValidationOrder` ·
`Memset3DAsyncMatchesOfficial` · `MemcpyToArrayBytesMatchOfficialExactly` ·
`MemcpyToArrayFloatAndBoundaries` · `MemcpyToArray1DAnd3DArrays` ·
`MemcpyToArrayKindMatrixAndValidationOrder` · `MemcpyFromArrayMatchesOfficial` ·
`MemcpyArrayToArrayMatchesOfficial` · `MemcpyArrayAsyncVariantsMatchOfficial`。

**每个用例都是「同一进程、官方那侧 / 我们那侧、并排比对」**：返回值必须**完全
相等**，目标缓冲区 / array 的**每一个字节**（含 padding 与未覆盖区域）必须相等。

## I15. 已知限制（如实记录）

1. **array 的几何信息依赖官方 runtime 的 `cudaArrayGetInfo`**（经转发层
   `ResolveAs`，**不计入**转发层的调用计数）—— 与 SA-0032 同一套做法。
   若改名副本不可用（`OPENCUDA_REAL_LIB_DIR` 未设），5 个 array 符号会返回
   `cudaErrorInvalidValue(1)`。这是**部署状态**问题，不是代码缺陷
   （`cudaMallocArray` 本身就是 `W`，没有改名副本就拿不到 array 句柄）。
2. **`cudaMemset3D` 的层指针不做溢出保护** —— `z × pitch × ysize` 溢出时
   与官方一样把「野指针」交给驱动，由驱动校验（实测越界设备指针回 1，不崩）。
   这是**刻意**与官方保持一致（不是遗漏）。
3. **`cudaMemcpyArrayToArray` 两侧 array 的元素格式必须相同** —— 官方未测
   （本机只有 1 张卡，且这不是本批的验收点）；我们的实现让驱动自己去校验
   （`cuMemcpy2D_v2` 会拒绝不兼容的 array 对），不额外加校验。
4. **重叠的同 array 拷贝**（`dst == src` 且区间交叉）：官方返回 0 且结果符合
   线性语义；我们的分段实现实测与官方逐字节一致（`dst=(0,0) ← src=(32,0)`），
   但**更复杂的三向重叠**未逐一穷举。

## I16. 相关文件

| 文件 | 内容 |
| --- | --- |
| `src/libcudart/runtime/runtime_memset_array.cc` | 9 个符号的实现（含全部实测依据、布局钉死、错误码映射、分段算法） |
| `src/libcudart/runtime/runtime_memset_array.h` | `MemsetArrayLocalCallCount()` 声明 + 实现方式说明 |
| `tests/unit/cudart/test_cudart_runtime_memset_array.cc` | 18 个用例：产物级 / 本地路径 / 9 个符号的并排字节级比对 / kind 矩阵 / 校验顺序 |
