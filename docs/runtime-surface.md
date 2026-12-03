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
