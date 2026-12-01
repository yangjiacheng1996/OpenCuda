# OpenCuda · 转发层工具

> 产出方：**T-forward-core · SA-0007**（M1 首个任务）。
> 机制说明见 [`docs/adr/ADR-001-转发层机制.md`](../../docs/adr/ADR-001-转发层机制.md)。

本目录两个脚本，都是**准备期 / 构建期**工具，运行期不依赖它们。

| 脚本 | 作用 | 何时跑 |
| --- | --- | --- |
| `prepare_real_libs.py` | 把官方 CUDA 库**复制**一份并改掉副本的 `DT_SONAME`，产出改名区与清单 | 每次换 CUDA 版本 / 换机器后 |
| `gen_forwarders.py` | 从**官方公开头文件**派生「转发兜底桩」（弱符号），让未实现的符号也能被框架链接到 | 由 CMake 在构建时自动调用 |

---

## 1. `prepare_real_libs.py` —— 真实库改名隔离

### 为什么必须做

`AGENTS.md` §5.3 实测：只改文件名时，进程里会存在**两份同名 soname**
（`libcudart.so.13` 出现两次）→ 任何按 soname 的解析都可能命中官方那份 →
**我们的转发被静默绕过** → 框架行为毫无变化 = 最难排查的「假绿」。

而且 glibc 的 `dlopen()` **按 `DT_SONAME` 去重**：同 soname 的两个文件
在同一个进程里只能存在一个 → 差分测试的「被测」段其实又跑了一遍「基线」
→ **差分永远全绿 = 假阴性**。

### 用法

```bash
# 全部可替换的库（默认：脚本内的映射表）
python3 tools/forward/prepare_real_libs.py \
    --site-packages ~/opencuda-venv/lib/python3.12/site-packages \
    --out-dir /opt/opencuda/cuda-real

# 只处理一个库（指定路径 + 指定新 soname）
python3 tools/forward/prepare_real_libs.py \
    --lib /abs/path/libcudart.so.13 \
    --new-soname libcuRT.so.13 \
    --out-dir /opt/opencuda/cuda-real

# 只报告不写文件
python3 tools/forward/prepare_real_libs.py --dry-run
```

### 产出

```text
<out-dir>/libcudart.so.13.real     改名后的副本（DT_SONAME 已改）
<out-dir>/real_libs.manifest       清单
```

清单格式（一行一条，`#` 开头为注释）：

```text
<官方 soname> <改名副本的绝对路径> <副本的新 soname>
libcudart.so.13 /opt/opencuda/cuda-real/libcudart.so.13.real libcuRT.so.13
```

**运行期靠这份清单找到副本**，不猜文件名 —— 官方库在不同载体下文件名不同
（pip 落位 `libcudart.so.13`、apt 落位 `libcudart.so.13.0.96`）。

### 新 soname 的命名与长度约束

`DT_STRTAB` 不做重定位 → 新名字必须**塞进原字符串的位置**，
所以 **新 soname 长度必须 ≤ 原 soname 长度**。

- `libcudart.so.13` = 15 字节 + NUL = 16 字节槽位 → 最多 15 字节；
- 本项目取 `libcuRT.so.13`（13 字节）。

**长度超限时明确报错，不静默截断** —— 截断会产生一个「看起来改了、其实可能撞名」
的名字，比不改还危险。

### 复用 E4 的实现

`DT_SONAME` 的读取与改写**直接复用**
[`tests/differential/lib/elf_soname.py`](../../tests/differential/lib/elf_soname.py)
的 `patch_soname()`（E4 · SA-0005 产出）—— **不重写 ELF 解析**。

> 该文件是 E4 的白名单，本目录**未修改**它；耦合点只有一行 import 路径。
> PM 若要把它挪到公共位置，改那一行即可。

### 红线

- **只读**官方库，**从不**修改它（副本是 `shutil.copyfile` 出来的）；
- **从不**写回 venv / apt 落位 / 系统目录 —— 只写 `--out-dir`；
- 绝不触碰 `/usr/lib/wsl/`（宿主驱动栈）。

---

## 2. `gen_forwarders.py` —— 转发兜底桩

### 为什么需要

`AGENTS.md` §3.1：「未实现的函数转发给官方库，**保证框架不被单个缺失符号阻塞**」。

M1 只有 5 个 Agent 各自实现少数几个符号，而框架（实测 `libtorch_cuda.so` +
`libc10_cuda.so`）引用了 **97 个** libcudart 符号：

| 子集 | 数量 | 说明 |
| --- | ---: | --- |
| `cuda*` **公开 API** | 88 | `cudaMalloc` / `cudaGetDeviceProperties` / `cudaStreamSynchronize` 等 |
| `__cuda*` **内部入口** | 9 | `__cudaLaunchKernel` / `__cudaGetKernel` / `__cudaPopCallConfiguration` / `__cudaPushCallConfiguration` / `__cudaRegisterFatBinary` / `__cudaRegisterFatBinaryEnd` / `__cudaRegisterFunction` / `__cudaRegisterVar` / `__cudaUnregisterFatBinary` |

只导出已实现的几个 → 框架在**动态链接阶段**就找不到 `cudaGetDeviceProperties`
之类的符号 → **直接起不来**，连运行期都走不到。

所以：为**尚未被本项目实现**的官方公开符号各生成一个**弱符号**转发桩。

> **核对口径**：97 是 `cuda*` 与 `__cuda*` 的**并集**。只数 `cuda*` 会得到 88 ——
> 那是**公开 API 子集**，不含 9 个 `__cuda*` 内部入口。
> `__cuda*` 之所以要单独算：它们是 nvcc 生成的代码与框架进入 CUDA Runtime 的
> 内部入口（`__cudaLaunchKernel` 在 `coverage.csv` 里是 P0，实测一次模型运行 67 次），
> 且它们的声明在纯 g++ 下拿不到（见 `include/opencuda/cuda_runtime_internal.h`）。

### 弱符号是关键

```cpp
extern "C" __attribute__((weak)) cudaError_t cudaGetDeviceProperties(...) {
  using Fn = decltype(&::cudaGetDeviceProperties);
  return opencuda::forward::ForwardCudart<Fn>("cudaGetDeviceProperties", prop, device);
}
```

后续 Agent 在 `src/libcudart/` 里写自己的**强实现**时，链接器**自动选强实现**，
弱桩被覆盖 —— 两者共存，**不需要任何协调**，也不需要「谁先谁后」的顺序。

### 签名从哪来

**官方公开头文件**（`cuda_runtime_api.h` / `cuda_profiler_api.h` /
`cuda_gl_interop.h` / `cuda_egl_interop.h` / `cuda_runtime.h`）。
只解析**声明**，不反编译、不复制实现 —— 净室要求（`AGENTS.md` §7.2）。

`__cuda*` 那批内部入口的声明见
[`include/opencuda/cuda_runtime_internal.h`](../../include/opencuda/cuda_runtime_internal.h)
（纯 g++ 下官方头文件里的那些声明被条件编译挡住了）。

### 与 E3 的 `gen_interposer.py` 的关系

两者**共用同一套头文件解析入口**（E3 的 `parse_declaration` / `preprocess` /
`exported_symbols`），但产物用途不同：

| | E3 的拦截器 | 本脚本的兜底桩 |
| --- | --- | --- |
| 形态 | 独立 `.so`，`LD_PRELOAD` 注入 | 编进本项目的 `libcudart.so.13` |
| 解析符号 | `dlsym(RTLD_NEXT, ...)`（E3 已知此路在局部依赖下失效） | 本项目的转发层（绝对路径 + 缓存） |
| 用途 | 覆盖率采集（旁路观测） | 替换官方库时提供完整导出面 |

**本脚本不修改 E3 的文件**（那是 E3 的白名单，`AGENTS.md` §1.3 R1）：
它通过 `importlib` 按路径加载 E3 的模块。

### 「已实现符号」的自动发现

脚本扫描 `src/libcudart/**` 下实际定义的符号，**自动**排除它们。

> **为什么不用手写名单**（第一版踩过的坑）：名单会与代码漂移 ——
> 名单里有、代码里还没有的那个符号，就会**一个导出都没有** →
> 框架链接时找不到它 → 直接起不来。
> 实测：第一版把 `cudaMalloc` 等 40+ 个符号写进名单，而 `src/libcudart/` 还空着
> → 产物少导出 145 个官方符号，其中 **41 个被框架直接引用**。

### 未覆盖的符号（可见，不静默）

脚本会列出跳过的符号（EGL/GL/VDPAU 互操作等 31 个）。它们**框架不引用**
（实测：框架引用的 **97 个**符号 —— 88 个 `cuda*` 公开 API + 9 个 `__cuda*`
内部入口 —— **全部覆盖**），缺的是图形互操作类，
本基线（ResNet-50 推理）用不到。

### 前提：GL / EGL 开发包**不装**也能构建

这 31 个符号无桩的直接原因：**本机没有 GL/EGL 头文件**
（`GL/gl.h` / `EGL/egl.h`），所以 `cuda_gl_interop.h` / `cuda_egl_interop.h`
预处理失败，构建期会打两条 WARN：

```text
[gen_forwarders] 预处理 cuda_gl_interop.h 失败: … fatal error: GL/gl.h: No such file or directory
[gen_forwarders] 预处理 cuda_egl_interop.h 失败: … fatal error: EGL/egl.h: No such file or directory
```

**这是预期行为，不构建失败**：

* 脚本对每个头文件**独立**捕获预处理失败 → 打 WARN → **跳过该头文件**继续；
* 跳过的后果仅是「那批互操作符号没有兜底桩」，而**框架一个都不引用**；
* 装了 `libgl-dev` / `libegl-dev` 之后，WARN 消失、这 31 个符号自动补上 ——
  不需要改任何代码。

> 若将来某个模型真的用到 OpenGL/EGL 互操作，那时装上开发包重跑构建即可；
> 在那之前，图形互操作不是推理路径的一部分（ResNet-50 基线不涉及）。

---

## 3. 与构建系统的接线

```bash
# 不带任何 -D 也能 configure（自动探测 CUDA 头文件目录与官方 libcudart 路径）
cmake -S . -B ~/opencuda-build -G Ninja
cmake --build ~/opencuda-build
```

需要覆盖探测结果时再显式指定（`-D` 的值**优先于**自动探测）：

```bash
cmake -S . -B ~/opencuda-build -G Ninja \
    -DOPENCUDA_OFFICIAL_CUDART=/abs/path/libcudart.so.13 \
    -DOPENCUDA_CUDA_INCLUDE_DIR=/usr/local/cuda-13.0/targets/x86_64-linux/include \
    -DOPENCUDA_REAL_LIB_DIR=/opt/opencuda/cuda-real
```

`gen_forwarders.py` 由 CMake 的 `add_custom_command` 在构建时自动调用，
输出到 `${CMAKE_BINARY_DIR}/generated/opencuda_forwarders.cc`。

开关：

| 开关 | 默认 | 说明 |
| --- | --- | --- |
| `OPENCUDA_MODE` | `ours` | `ours` = 本实现；`official` = 只摆官方库（差分对照侧）。**互斥** |
| `OPENCUDA_SONAME` | `libcudart.so.13` | 产物的 `DT_SONAME` |
| `OPENCUDA_REAL_LIB_DIR` | `/opt/opencuda/cuda-real` | 改名区（运行期查找副本的根目录） |
| `OPENCUDA_CUDA_INCLUDE_DIR` | 自动探测 | CUDA 公开头文件目录 |
| `OPENCUDA_OFFICIAL_CUDART` | 自动探测 | 官方 `libcudart.so.13`（只读其公开导出符号表） |
| `OPENCUDA_GENERATE_FORWARDERS` | `ON` | 是否生成转发兜底桩 |

---

## 4. 差分阶段的前置顺序（**不可颠倒**）

> 本节与 `AGENTS.md` §5.3 新增的「注入方式」警告对应。

### 4.1 为什么 `LD_LIBRARY_PATH` 注入**无效**

实测（`readelf -d`）：

```text
$ readelf -d libtorch_cuda.so | grep -E 'RPATH|RUNPATH'
 0x000000000000000f (RPATH)  Library rpath: [$ORIGIN/../../nvidia/cudnn/lib:…:$ORIGIN/../../nvidia/cu13/lib:$ORIGIN]
```

是 **`DT_RPATH`**，而**不是** `DT_RUNPATH`。在 glibc 的搜索顺序里，
**`DT_RPATH` 优先于 `LD_LIBRARY_PATH`** —— 所以把我们的实现放到
`LD_LIBRARY_PATH` 前面，框架**仍然**会加载 pip 落位的官方那份。

> `DT_RUNPATH` 才会被 `LD_LIBRARY_PATH` 覆盖；`DT_RPATH` 不会。

正确做法是**原地替换** pip 落位的文件（备份 → 替换 → 还原 → 校验），
即差分框架 `tests/differential/lib/replace_libs.py` 那套流程（E4 · SA-0005）。

### 4.2 三步，顺序不可颠倒

```text
① prepare_real_libs.py   把官方原件【复制】成改名副本（libcuRT.so.13）
                         官方原件保持不动（sha256/inode/mtime/size 全部不变）
                              │
② 替换                   把 pip 落位的 libcudart.so.13 原地替换成我们的产物
                              │
③ 框架加载               框架按 RPATH 加载到我们的产物
                              │
                         我们的转发层按绝对路径加载 ① 的改名副本
```

**若颠倒（先替换、后准备）**：转发层会去加载**已被替换掉**的官方原件路径 ——
那个路径现在装的是我们的产物 → 转发层加载到自己 → 无限递归（或解析失败）。

> 顺序的根源：改名副本必须与「官方原件」是**两个不同的文件**。
> 替换动作改变了「官方原件路径」上的内容，所以它必须发生在**准备之后**。

---

> 免责声明：CUDA、NVIDIA 驱动及相关商标、文档受其各自许可协议约束；
> 本项目与 NVIDIA 无任何隶属或授权关系。
