#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OpenCuda · 转发层 · 兜底桩生成器

为什么需要它
------------
`AGENTS.md` §3.1：「未实现的函数转发给官方库，保证框架不被单个缺失符号阻塞」。

M1 只有 5 个 Agent 各自实现少数几个符号（cudaGetDevice / cudaMalloc /
cudaMemcpyAsync / cudaStreamSynchronize / __cudaLaunchKernel 等），
而框架（PyTorch 的 libtorch_cuda.so + libc10_cuda.so）实测引用了
**85 个** libcudart 符号（实测：readelf --dyn-syms 的 UND 列表）。
如果只导出已实现的 5 个，框架在**动态链接阶段**就会因为找不到
`cudaGetDeviceProperties` 之类的符号而直接起不来 ——
「框架不被单个缺失符号阻塞」这条要求就落空了。

所以本脚本为**尚未被本项目实现**的官方公开符号生成**弱符号**转发桩
（SA-0099 · O1 后的形态 —— 解析结果缓存进桩私有的 magic static，
后续调用不再走 Resolve 链）：

    extern "C" __attribute__((weak)) cudaError_t cudaGetDeviceProperties(
        struct cudaDeviceProp* prop, int device) {
      using Fn = decltype(&::cudaGetDeviceProperties);
      // 首次调用走完整 Resolve 链；此后 magic static 直接命中。
      static Fn oc_real = opencuda::forward::ResolveAs<Fn>(
          "cudaGetDeviceProperties", "libcudart");
      return opencuda::forward::ForwardCall(
          "libcudart", "cudaGetDeviceProperties", oc_real, prop, device);
    }

**弱符号（weak）** 是关键：后续 Agent 在 `src/libcudart/` 里写自己的
强实现时，同名强符号会**覆盖**弱符号（链接器规则），两者可以共存，
不需要任何协调、也不需要「谁先谁后」的顺序。

签名从哪来
----------
**官方公开头文件**（`cuda_runtime_api.h` / `crt/host_runtime.h`）。
只解析**声明**，不反编译、不复制实现 —— 净室要求（`AGENTS.md` §7.2）。

与 E3 的 `gen_interposer.py` 的关系
-----------------------------------
E3 的生成器（`tools/callgraph/gen_interposer.py`）从同一批官方头文件派生
`LD_PRELOAD` 拦截器。两者的**头文件解析**部分逻辑高度相似，但产物用途不同：

| | E3 的拦截器 | 本脚本的兜底桩 |
| --- | --- | --- |
| 形态 | 独立 `.so`，`LD_PRELOAD` 注入 | 编进本项目的 `libcudart.so.13` |
| 解析符号 | `dlsym(RTLD_NEXT, ...)`（E3 已知此路在局部依赖下失效） | 本项目的转发层（绝对路径 + 缓存） |
| 用途 | 覆盖率采集（旁路观测） | 替换官方库时提供完整导出面 |

**本脚本不修改 E3 的文件**（那是 E3 的白名单，`AGENTS.md` §1.3 R1）：
它复用 E3 暴露的解析入口（`import gen_interposer`），
把「解析」与「生成」分开。

多库支持（M2 · cuBLAS / cuBLASLt · M3 · cuDNN）
----------------------------------------------
M2 阶段本项目要产出**三个**共享库（libcudart.so.13 / libcublas.so.13 /
libcublasLt.so.13），M3 阶段加**第四个**（libcudnn.so.9），
每个库的兜底桩必须**分别生成**（见 AGENTS.md §5.3
「未实现就转发」与 §4.2 覆盖率矩阵的 library 列）。

因此本脚本按「库画像」组织：``--library`` 决定

* 扫哪些**官方公开头文件**（cudart / cublas_api.h / cublasLt.h / cudnn*.h）；
* 生成的桩**转发到哪个库**（ForwardCudart vs ForwardCallInLibrary）；
* 「已由本项目实现」的符号**按哪个前缀**判定（见 :func:`discover_implemented`）；
* 桩里 ``Fn`` 的写法（``decltype(&::sym)`` vs 按解析出的签名显式写出）；
* 头文件在**哪个 include 目录**下（CUDA toolkit 还是 pip 包里的 cuDNN）。

名称级转发桩（SA-0083 · 名单驱动的新机制）
-------------------------------------------
typed 桩需要一个前提：官方**公开头文件里有声明**（签名可抄）。但
`docs/callgraph/full_surface.csv`（SSOT-2）里有 148 个 `binding=missing`
符号：官方库导出它们、却**无任何 typed 公开声明**（SA-0080 调研：三层穷尽，
A=0）→ typed 路径对它们只能「跳过（无公开声明）」→ 产物导出面缺口 →
带版本化引用的消费者（实测 pip libcusolver 引用
`cublasSetEnvironmentMode@libcublas.so.13`）**加载期失败**。

名称级桩为这批符号补上导出面（先例：TF XLA `stub.bzl` 汇编蹦床、
cuda-for-intel `stubs.rs`，见 SA-0080 §1.3）：

* **名单驱动**：名单 = `full_surface.csv`（项目自有 SSOT，不需要新的
  main 拥有配置文件）的 `binding=missing` 行 **∪** `binding=W` 且 notes
  含 `_NAMESTUB_NOTES_MARKER` 标记的行。后一路径是**名单持久化**：
  本批落地后这些行变 W + 标记 notes，若名单只读 missing，下一次干净
  构建就会**静默丢掉全部名称级桩**（生成文件不入库、CMake 不 DEPENDS
  CSV → 无声回到 missing，cusolver 暗雷重埋）。W+标记 = 「这些 W 是
  名称级桩生成的」的持久自描述，重生成/重建后名单不变（SA-0085 验证
  过稳定性：对再生后的 CSV 重跑生成器，产物逐字节一致）；
* **净室红线**：只用**符号名称**（来源 = 官方导出表），**不猜测参数/返回
  类型** → 桩没有 C 签名，由 x86_64 汇编蹦床按名转发（参数寄存器/栈/返回值
  原样透传，见 `src/forward/forward_namestub.h`）；
* **零重名**：候选符号若已与 typed 桩/强实现重名 → **响亮失败**
  （full_surface.csv 陈旧的信号），绝不静默产出双定义；
* **弱符号（W 归类，PM 拍板 2026-12-06）**：名称级桩与 typed 桩同属
  「自动生成 + 只转发」→ 蹦床宏发 `.weak`（full_surface.csv 的 W 是诚实
  标签；T 保持「手写强定义」的含金量）。版本化引用 × 弱定义的绑定已
  实测闭环（SA-0083 报告 §7）；若未来解析失败 → 回退强定义（一行）。
* **范围**：SA-0083 试点 `cublasSetEnvironmentMode` 一个；SA-0085 起
  **全量**（`_NAMESTUB_PILOT_SCOPE = None`，名单即范围：四库 missing
  147 个 + 试点 1 个 = 148 个名称级桩）。
* **宏碰撞免疫**：蹦床的符号名经 `#sym` 字符串化进汇编、槽变量名是单个
  token、解析参数是字符串字面量 → SA-0077 的 V1→V2 兼容宏**改写不到**
  名称级桩（typed 路径的 `#undef` 探测逻辑原样保留，不受影响）。

用法
----
    python3 tools/forward/gen_forwarders.py \
        --official-lib /abs/path/libcudart.so.13 \
        --cuda-include /usr/local/cuda-13.0/targets/x86_64-linux/include \
        --out build/generated/opencuda_forwarders.cc

    # cuBLAS / cuBLASLt（M2）：每个库一份
    python3 tools/forward/gen_forwarders.py --library cublas \
        --official-lib /abs/path/libcublas.so.13 \
        --cuda-include /usr/local/cuda-13.0/targets/x86_64-linux/include \
        --out build/generated/opencuda_forwarders_cublas.cc

    # cuDNN（M3）：**头文件不在 CUDA toolkit 里** → 必须给 --cudnn-include
    python3 tools/forward/gen_forwarders.py --library cudnn \
        --official-lib /abs/path/libcudnn.so.9 \
        --cuda-include /usr/local/cuda-13.0/targets/x86_64-linux/include \
        --cudnn-include /abs/path/site-packages/nvidia/cudnn/include \
        --out build/generated/opencuda_forwarders_cudnn.cc
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Sequence, Set, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── 复用 E3 的头文件解析（不修改 E3 的文件）──────────────────────────────────
_INTERPOSER_PATH = os.path.join(_REPO_ROOT, "tools", "callgraph", "gen_interposer.py")

if not os.path.exists(_INTERPOSER_PATH):
    sys.stderr.write("[gen_forwarders] 找不到 %s —— 无法复用头文件解析。\n" % _INTERPOSER_PATH)
    raise SystemExit(2)

import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("opencuda_gen_interposer", _INTERPOSER_PATH)
_interposer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_interposer)  # type: ignore[union-attr]

parse_declaration = _interposer.parse_declaration
preprocess = _interposer.preprocess
exported_symbols = _interposer.exported_symbols

# ── 本项目自己实现的符号（这些不生成弱桩）────────────────────────────────────
#
# **自动发现**：扫描 `src/libcudart/**` 下的 .cc 文件，取出其中定义的
# `extern "C" <CUDA 符号名>(` 定义。
#
# 为什么必须**自动**而不是手写名单：
#   * 手写名单会与实际代码**漂移** —— 名单里有、代码里没有的那个符号，
#     就会**一个导出都没有** → 框架链接时找不到它 → 直接起不来
#     （实测：本文件第一版把 cudaMalloc 等列进名单，而 src/libcudart/ 还空着，
#      结果 libcudart.so.13 少导出 145 个官方符号，其中 41 个被框架直接引用）。
#   * 自动发现让「谁负责这个符号」始终等于「谁真的写了它」。
#
# 自动发现的判据：形如 `extern "C" <返回类型> <符号名>(` 的**定义**
# （后面紧跟 `{` 或换行 + `{`）。头文件里的声明不算。
#
# 补充：即使强实现与弱桩同名，链接器也是选强实现 —— 但我们仍然排除，
# 因为「一个符号由谁负责」应该是**可查的事实**，而不是靠链接顺序的巧合。
DEFAULT_IMPLEMENTED: Set[str] = set()

# 符号前缀 → 它属于哪个库。
#
# 为什么按**前缀**而不是按「库」判定：
#   * cuBLAS 的 8 个强实现（SA-0016 交付）住在 `src/libcudart/cublas/` 与
#     `src/libcudart/cublaslt/` 下 —— 目录在 `src/libcudart/` **里面**，
#     所以按目录区分不了「本库已实现」与「别的库已实现」；
#   * 符号名前缀是**跨目录稳定**的判据：`cuda*` / `__cuda*` 属于 libcudart，
#     `cublas*` 属于 libcublas / cublasLt。
#
# ⚠️ **实测过的坑**（SA-0016 报告）：过滤器只放行 `cuda` / `__cuda` 前缀时，
#    那 8 个 cuBLAS 符号会被**丢掉** → 生成器会为**已经强实现**的符号
#    再生成一份弱桩 → 强定义会赢（不报错），但「谁负责这个符号」从此不可查 ——
#    而这正是 `docs/agents/registry.jsonl` 与 `coverage.csv` 的 owner 列的依据。
#    → 过滤器必须**按库前缀**放宽。
#
# `cublasLt` 必须排在 `cublas` **之前**：`startswith` 是前缀匹配，
# `cublasLtMatmul` 同时以 `cublasLt` 和 `cublas` 开头，短路顺序决定归属。
#
# ⚠️ `cudnn` 与 `cuda` **不冲突**：`cudnn` 的第 4 个字符是 'n' 不是 'a'
#    → `cudnnCreate`.startswith("cuda") 为假 → 两个库的前缀判定互不干扰。
#    （实测官方 libcudnn.so.9 导出 232 个符号，**全部**是 `cudnn*`；
#      官方 libcudart.so.13 导出 0 个 `cudnn*` —— 官方两个库的导出集本就不重叠。）
_LIBRARY_PREFIXES: List[Tuple[str, str]] = [
    ("libcudart", "cuda"),
    ("libcudart", "__cuda"),
    ("cublasLt", "cublasLt"),
    ("cublas", "cublas"),
    ("cudnn", "cudnn"),
]


def library_of_symbol(sym: str) -> Optional[str]:
    """按前缀判定一个符号属于哪个库；不属于任何已知库则返回 None。"""
    for library, prefix in _LIBRARY_PREFIXES:
        if sym.startswith(prefix):
            return library
    return None


def discover_implemented(impl_dir: str) -> Set[str]:
    """扫描 src/libcudart/ 下已实现的 CUDA 符号。

    判据：`extern "C" <type> <name>(` 且**后面是定义**（不是分号）。

    过滤器按**库前缀**放宽（见 :data:`_LIBRARY_PREFIXES` 的说明）：
    cuBLAS / cuBLASLt 的强实现也必须被认出来，否则会重复生成弱桩。
    """
    found: Set[str] = set()
    if not os.path.isdir(impl_dir):
        return found

    # 定义形如：extern "C" cudaError_t cudaMalloc(void** p, size_t n) {
    # 也可能没有 extern "C"（C++ 里靠头文件的 extern "C" 块）。
    define_re = re.compile(
        r"^\s*(?:extern\s+\"C\"\s+)?"
        r"(?:[A-Za-z_][\w:<>,\s\*&]*?)\s+"      # 返回类型
        r"([A-Za-z_]\w*)\s*\([^;{]*\)\s*\{",      # 符号名 + 参数 + '{'
        re.MULTILINE)

    for root, _dirs, files in os.walk(impl_dir):
        for name in sorted(files):
            if not name.endswith((".cc", ".cu")):
                continue
            path = os.path.join(root, name)
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                text = fh.read()
            for match in define_re.finditer(text):
                sym = match.group(1)
                # 按**库前缀**放行（cuda / __cuda / cublas / cublasLt）。
                if library_of_symbol(sym) is not None:
                    found.add(sym)
    return found

# 官方头文件里我们需要的那些（按 include 分组）。
#
# 只用**公开** API 头。逐个说明为什么是它：
#
#   cuda_runtime_api.h     —— CUDA Runtime API 主体（300+ 个公开入口）
#   cuda_profiler_api.h    —— cudaProfilerStart / cudaProfilerStop
#   cuda_gl_interop.h      —— cudaGL* 系列（GL 互操作）
#   cuda_egl_interop.h     —— cudaEGL* 系列（EGL 互操作）
#   cuda_runtime.h         —— 补充 cudaVDPAU* 等在别处的声明
#
# 刻意**不**包含 `crt/device_functions.h` / `crt/host_runtime.h`：
#   * 它们是**内部头文件**，包含时会触发 NVIDIA 的 `#warning`；
#   * 在纯 g++ 下 `crt/device_functions.h` 会因 `__DEVICE_HOST_FUNCTIONS_STATIC_DECL__`
#     未定义而**编译失败**（实测）；
#   * 它们里的 `__cuda*` 声明被 `#if defined(__CUDACC__)` /
#     `#if !defined(__CUDA_INTERNAL_COMPILATION__)` 挡住，本来也解析不到。
#
# `__cuda*` 那批内部入口的签名由 `include/opencuda/cuda_runtime_internal.h`
# 提供（本项目自己抄写的**声明**，逐字对齐官方，见该文件的出处注释）。
# ── 每个库的「公开头文件清单」与「符号前缀」：**从承载清单读** ──────────────
#
# 承载清单（docs/versions/carriers.toml，**共享规范**，ADR-007）是这些事实的
# **单一来源**：每个承载写明扫哪些公开头文件、认哪些前缀、排除哪些前缀。
# → 加一个新承载库时**不用**改本文件。
#
# ⚠️ 头文件清单只列**公开**头文件（净室：只抄声明，不抄实现）：
#   * 刻意**不**包含 `crt/device_functions.h` / `crt/host_runtime.h`：
#     它们是**内部头文件**，包含时会触发 NVIDIA 的 `#warning`；
#     在纯 g++ 下 `crt/device_functions.h` 会因 `__DEVICE_HOST_FUNCTIONS_STATIC_DECL__`
#     未定义而**编译失败**（实测）；且里面的 `__cuda*` 声明被
#     `#if defined(__CUDACC__)` 挡住，本来也解析不到。
#   * `cuda_vdpau_interop.h` 同样**不**扫：它第一行就 include `vdpau/vdpau.h`
#     （libvdpau 的头，不在 CUDA toolkit 里）→ 扫它会让没装 libvdpau-dev 的机器
#     编译失败。VDPAU 那 4 个符号由 SA-0030 用**原生/转发**方式单独实现。
#   * cuBLAS 头文件里的 `static inline` 包装（cublasGemmEx 等 5 个）**必须处理**：
#     它们与 `extern "C"` 声明**同名但签名不同** → `decltype(&::cublasGemmEx)` 二义
#     → 编译失败（实测）→ 见 :func:`strip_static_inline_definitions`。
#   * cuDNN 的伞形头 `cudnn.h` 只 include graph/ops/adv/cnn/subquadratic 五个子库头；
#     清单里**逐个列出** → 「哪个子库提供哪个符号」在生成日志里可见，
#     且某个子库头被上游改名时失败是**局部的**。

# 每个「库画像」：头文件、转发目标、符号前缀、产物导出规则。
#
# M2 阶段本项目产出**三个**共享库，M3 加**第四个**（见 AGENTS.md §4 与 §5.3）：
#   libcudart.so.13   ← cuda* / __cuda* / opencuda_*
#   libcublas.so.13   ← cublas*（**不含** cublasLt*）/ opencuda_*
#   libcublasLt.so.13 ← cublasLt* / opencuda_*
#   libcudnn.so.9     ← cudnn* / opencuda_*
#
# ⚠️ **前缀必须按库拆开**，否则两个产物的导出符号集会重叠
#    （框架解析 `cublasLtMatmul@libcublasLt.so.13` 时可能命中错的那个）。
#    实测：官方 libcublas.so.13 导出 756 个符号，其中 `cublasLt*` 前缀的有 **0** 个；
#    官方 libcublasLt.so.13 导出 184 个，**全部**是 `cublasLt*`。
#    → 官方两个库的符号集本来就**完全不重叠**（实测 comm -12 为空），
#      我们只要按同样的前缀切分，就与官方一致。
#    cuDNN 同理：官方 libcudnn.so.9 导出 232 个，**全部**是 `cudnn*`。
class _LibraryProfile:
    """一个库的生成配置。"""

    def __init__(self, name: str, library_id: str, headers: List[Tuple[str, str]],
                 symbol_prefixes: Tuple[str, ...], symbol_excludes: Tuple[str, ...],
                 strip_static_inline: bool, use_decltype: bool,
                 extra_includes: List[str], header_include: str = "cuda"):
        self.name = name                    # 画像名（命令行参数 --library 的取值）
        self.library_id = library_id        # 转发层里的库标识（"libcudart"/"cublas"/"cublasLt"/"cudnn"）
        self.headers = headers              # 要扫的官方公开头文件
        self.symbol_prefixes = symbol_prefixes      # 本库的符号前缀
        self.symbol_excludes = symbol_excludes      # 本库**不**拥有的前缀（见 matches()）
        self.strip_static_inline = strip_static_inline  # 扫头文件前是否剥掉 static inline 定义
        self.use_decltype = use_decltype    # Fn 类型是否用 decltype(&::sym)
        self.extra_includes = extra_includes  # 生成的 .cc 额外要 include 的头文件
        # 头文件在**哪个 include 目录**下："cuda"（CUDA toolkit）或 "cudnn"（pip 包）。
        # cuDNN 的头不在 CUDA toolkit 里，必须分开探测（见 _CUDNN_HEADERS 的说明）。
        self.header_include = header_include

    def matches(self, symbol: str) -> bool:
        """符号是否属于本库。

        `symbol_excludes` 是**必需**的，不是锦上添花：
        `cublasLt*` 同时以 `cublas` 开头 → 若不排除，libcublas 产物会带上
        cublasLt 的符号 → 两个产物的导出符号集重叠 → 框架解析
        `cublasLtMatmul@libcublasLt.so.13` 时可能命中错的那个。
        （与 CMakeLists.txt 里的版本脚本用同一套切分规则。）
        """
        if symbol.startswith(self.symbol_excludes):
            return False
        return symbol.startswith(self.symbol_prefixes)


def _build_profiles_from_manifest() -> Dict[str, _LibraryProfile]:
    """从承载清单（docs/versions/carriers.toml）构造每个库的画像。

    清单是**单一来源**（ADR-007）：加一个新承载库时**不用**改本文件。
    每个承载在清单里写明：
      headers            要扫的**公开**头文件（净室：只抄声明）
      prefixes           本库的符号前缀
      excludes           本库**不**拥有的前缀（必须在 prefixes 之前排除）
      strip_static_inline 扫头文件前是否剥掉 static inline 定义
      use_decltype       Fn 类型用 decltype(&::sym) 还是手写原型
      extra_includes     生成的 .cc 要额外 include 的头文件（**顺序不能换**）
      header_include     头文件在哪：cuda = CUDA toolkit；cudnn = pip 包
    """
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    try:
        import carriers  # tools/forward/carriers.py（共享规范）
    except ImportError as exc:  # pragma: no cover - 清单/生成器缺失是环境问题
        raise SystemExit(
            "[gen_forwarders] 找不到 tools/forward/carriers.py —— 承载清单的读取器必须与本文件同目录"
        ) from exc

    profiles: Dict[str, _LibraryProfile] = {}
    for name, prof in carriers.load_carriers().items():
        headers: List[Tuple[str, str]] = [(h, h) for h in prof["headers"]]
        profiles[name] = _LibraryProfile(
            name=name,
            library_id=prof["library_id"],
            headers=headers,
            symbol_prefixes=tuple(prof["prefixes"]),
            symbol_excludes=tuple(prof["excludes"]),
            strip_static_inline=bool(prof["strip_static_inline"]),
            use_decltype=bool(prof["use_decltype"]),
            extra_includes=list(prof["extra_includes"]),
            header_include=prof["header_include"])
    return profiles


_LIBRARY_PROFILES: Dict[str, _LibraryProfile] = _build_profiles_from_manifest()


def strip_static_inline_definitions(text: str) -> Tuple[str, Set[str]]:
    """剥掉预处理文本里的 ``static inline ... { ... }`` **函数定义**。

    为什么必须做（实测，CUDA 13.0）：

    1. **解析层面**：``cublas_api.h`` 的 ``static inline cublasStatus_t
       cublasGemmEx(...) { ... }`` 里，函数体第一行就调用了同名的
       ``cublasGemmEx``（重载，参数类型不同）。这个**定义**不是我们要的
       *声明*，留着会让 ``decltype(&::cublasGemmEx)`` **二义** → 编译失败。
       剥掉定义后，头文件里只剩 ``extern "C"`` 声明 → 二义消失。
    2. **符号表层面**：官方 libcublas.so.13 导出 756 个符号，其中 5 个
       （cublasGemmEx / cublasGemmBatchedEx / cublasGemmStridedBatchedEx /
       cublasSetEmulationStrategy / cublasGetEmulationStrategy）**既有
       ``extern "C"`` 声明又有同名 ``static inline`` 定义**（签名不同）。
       我们要用的是 ``extern "C"`` 那份（官方 .so 导出的就是它）。

    返回 (剥掉后的文本, 被剥掉的函数名集合)。
    """
    out: List[str] = []
    removed: Set[str] = set()
    pos = 0
    length = len(text)
    while True:
        match = re.compile(r"\bstatic\s+inline\b").search(text, pos)
        if match is None:
            out.append(text[pos:])
            break
        brace = text.find("{", match.end())
        if brace < 0:
            out.append(text[pos:])
            break
        # 找到与 '{' 配对的 '}'（按花括号计数，跳过字符串字面量里的花括号）。
        depth = 0
        end = -1
        index = brace
        while index < length:
            ch = text[index]
            if ch == '"' or ch == "'":
                quote = ch
                index += 1
                while index < length and text[index] != quote:
                    if text[index] == "\\":
                        index += 1
                    index += 1
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = index
                    break
            index += 1
        if end < 0:
            out.append(text[pos:])
            break
        # 记下被剥掉的函数名（用于诊断）。
        name_match = re.search(r"([A-Za-z_]\w*)\s*\(", text[match.end():brace])
        if name_match:
            removed.add(name_match.group(1))
        out.append(text[pos:match.start()])
        pos = end + 1
    return "".join(out), removed

# 这些符号**必须用显式的函数指针类型**，不能用 `decltype(&::符号)`。
#
# 原因（实测，2026-12-02）：为了让 cudaGL* / cudaEGL* 有兜底桩，
# 生成的 .cc 里要 `#include <cuda_gl_interop.h>` 与 `<cuda_egl_interop.h>`
# （它们的签名用到 GLuint / EGLStreamKHR / cudaEglFrame 等类型）。
# 而 `cuda_egl_interop.h` 会连带 include `cuda_runtime.h` ——
# 那个头里有一批 `static __inline__` 的**旧原型**（为了源码兼容而保留），
# 与 `cuda_runtime_api.h` 里的**新原型同名但签名不同**
# → `decltype(&::符号)` **二义** → 编译失败（实测 14 个符号）。
#
# 处理办法与 cuBLAS 那批同名重载**完全一致**（见 build_forwarder 的说明）：
# 改用**显式类型**。类型仍然**从解析出的官方声明拼出**（不是手抄），
# 所以签名写错照样编译报错 → ABI 保真有保证。
#
# ⚠️ 这份名单是「当前 CUDA 13.0 的实测结果」：
#   换 CUDA 版本后若又出现新的同名重载 → 构建会**响亮地失败**
#   （二义报错，不是静默出错）→ 把新名字加进这里即可。
_EXPLICIT_TYPE_SYMBOLS = frozenset({
    "cudaGraphInstantiate",
    "cudaHostGetDevicePointer",
    "cudaLaunchCooperativeKernel",
    "cudaMallocAsync",
    "cudaMallocFromPoolAsync",
    "cudaMallocPitch",
    "cudaMemDiscardAndPrefetchBatchAsync",
    "cudaMemPrefetchBatchAsync",
    "cudaMemcpyBatchAsync",
    "cudaOccupancyAvailableDynamicSMemPerBlock",
    "cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags",
    "cudaOccupancyMaxActiveClusters",
    "cudaOccupancyMaxPotentialClusterSize",
    "cudaStreamAttachMemAsync",
})

# 这些符号的签名要**手写**：它们的声明不在可解析的头文件里，
# 或者用了数组形参/非常规签名。手写时必须逐字对齐官方声明。
#
# 取值与 `include/opencuda/cuda_runtime_internal.h` 一致 ——
# 那个头文件是「声明」的单一事实来源，这里只是把同样的签名再写一遍
# （生成器要在**不**包含项目头文件的前提下工作）。
_MANUAL_SIGNATURES: Dict[str, str] = {
    "__cudaGetKernel":
        "cudaError_t __cudaGetKernel(cudaKernel_t* kernel, const void* func)",
    "__cudaLaunchKernel":
        "cudaError_t __cudaLaunchKernel(cudaKernel_t kernel, dim3 gridDim, dim3 blockDim, "
        "void** args, size_t sharedMem, cudaStream_t stream)",
    "__cudaLaunchKernel_ptsz":
        "cudaError_t __cudaLaunchKernel_ptsz(cudaKernel_t kernel, dim3 gridDim, dim3 blockDim, "
        "void** args, size_t sharedMem, cudaStream_t stream)",
    "__cudaPopCallConfiguration":
        "cudaError_t __cudaPopCallConfiguration(dim3* gridDim, dim3* blockDim, "
        "size_t* sharedMem, void* stream)",
    "__cudaPushCallConfiguration":
        "unsigned __cudaPushCallConfiguration(dim3 gridDim, dim3 blockDim, size_t sharedMem, "
        "struct CUstream_st* stream)",
    "__cudaRegisterFatBinary":
        "void** __cudaRegisterFatBinary(void* fatCubin)",
    "__cudaRegisterFatBinaryEnd":
        "void __cudaRegisterFatBinaryEnd(void** fatCubinHandle)",
    "__cudaUnregisterFatBinary":
        "void __cudaUnregisterFatBinary(void** fatCubinHandle)",
    "__cudaRegisterVar":
        "void __cudaRegisterVar(void** fatCubinHandle, char* hostVar, char* deviceAddress, "
        "const char* deviceName, int ext, size_t size, int constant, int global)",
    "__cudaRegisterFunction":
        "void __cudaRegisterFunction(void** fatCubinHandle, const char* hostFun, char* deviceFun, "
        "const char* deviceName, int thread_limit, uint3* tid, uint3* bid, "
        "dim3* bDim, dim3* gDim, int* wSize)",
    "__cudaRegisterManagedVar":
        "void __cudaRegisterManagedVar(void** fatCubinHandle, void** hostVarPtrAddress, "
        "char* deviceAddress, const char* deviceName, int ext, size_t size, "
        "int constant, int global)",
    "__cudaInitModule":
        "char __cudaInitModule(void** fatCubinHandle)",
}

# 不能生成桩的符号：返回结构体/类（无法安全 trampoline）、变参、或本身是宏。
_SKIP_PATTERNS = [
    re.compile(r"\bstruct\b"), re.compile(r"\bclass\b"), re.compile(r"\bunion\b"),
]


def is_generatable(ret_type: str, params: Sequence) -> bool:
    """判断这个声明能否安全地生成转发桩。"""
    for pattern in _SKIP_PATTERNS:
        if pattern.search(ret_type):
            return False
    for p in params:
        if pattern.search(p.type):
            return False
        if "..." in p.type:
            return False
    return True


# `_ptsz` / `_ptds` 变体后缀。
#
# 官方头文件里 `__CUDART_API_PTSZ(api)` / `__CUDART_API_PTDS(api)` 会把
# `cudaMemcpy` 变成 `cudaMemcpy_ptds`（per-thread default stream 变体），
# **但只在 `CUDA_API_PER_THREAD_DEFAULT_STREAM` 被定义时**才生效 ——
# 而本项目编译时没定义它，所以预处理后的头文件里**只有基础名**的声明。
#
# 官方 .so 两种都导出（实测 nm -D：cudaMemcpy 与 cudaMemcpy_ptds 并存），
# 且签名**完全相同** —— 后缀只改变「默认流」的语义，参数列表不变。
# 所以这里按「基础名的签名」机械地生成变体桩。
_VARIANT_SUFFIXES = ("_ptsz", "_ptds")


def base_name_of_variant(symbol: str) -> Optional[str]:
    """若 symbol 是 `_ptsz`/`_ptds` 变体，返回基础名；否则返回 None。"""
    for suffix in _VARIANT_SUFFIXES:
        if symbol.endswith(suffix) and len(symbol) > len(suffix):
            return symbol[:-len(suffix)]
    return None


def normalize_type(type_text: str) -> str:
    """把头文件里的类型写法整理成能直接编译的形式。

    只做**机械**变换（去 `const` 冗余、空格规整、加指针间距），
    不改语义 —— 语义由编译器的类型检查兜底。
    """
    text = type_text.strip()
    # 头文件里常见 `void *p` / `void* p` 两种写法，统一成 `void*`。
    text = re.sub(r"\s*\*\s*", "* ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def build_signature(ret_type: str, name: str, params: Sequence) -> Optional[str]:
    """生成 C++ 函数签名文本。返回 None 表示不适合生成。"""
    ret = normalize_type(ret_type)
    if not ret:
        return None
    if params:
        args = ", ".join("%s %s" % (normalize_type(p.type), p.name) for p in params)
    else:
        args = "void"
    return "%s %s(%s)" % (ret, name, args)


def build_forwarder(symbol: str, ret_type: str, params: Sequence,
                    library_id: str = "libcudart",
                    use_decltype: bool = True) -> Optional[str]:
    """生成一个弱符号转发桩的完整文本。

    ``library_id`` 决定转发到**哪个库**：
      * ``libcudart`` → ``ForwardCudart``（在 libcudart 内解析符号）；
      * ``cublas`` / ``cublasLt`` → ``ForwardCallInLibrary``（在对应库内解析）。

    ``use_decltype=False`` 时改用**显式函数指针类型**（从解析出的签名拼出）。
    cuBLAS 需要它：``cublas_api.h`` 里 ``cublasGemmEx`` 等 5 个符号同时有
    ``extern "C"`` 声明与一个**同名但签名不同**的 ``static inline`` 重载
    → ``decltype(&::cublasGemmEx)`` **二义**，编译失败（实测）。
    改成显式类型后，编译器仍会拿我们的定义去核对官方头文件的声明
    → 签名写错照样编译报错，ABI 保真有保证。

    **SA-0099 · O1 指针缓存**：桩体不再每调用走 ``ForwardCudart`` /
    ``ForwardCallInLibrary``（每调用 = 完整 Resolve 链：库标识 strcmp 循环 +
    GetLibrary 锁+map + Resolve 锁+map，SA-0098 §4.4 实测 0.40–1.09µs/次），
    而是把解析结果缓存进**桩私有的函数级 static**（magic static，线程安全；
    每桩一份 static —— 缓存按桩隔离，天然不串符号）：

        static Fn oc_real = opencuda::forward::ResolveAs<Fn>("sym", "lib");
        return opencuda::forward::ForwardCall("lib", "sym", oc_real, args...);

    行为零变化（红线 B）：首次调用的解析路径与旧版完全相同；解析失败
    （nullptr）同样被缓存 —— 与转发层符号缓存的负缓存语义一致
    （forward_library.cc），后续调用照旧拿 ForwardFailure 错误码。
    计数语义不变（红线 A）：``ForwardCall`` 内部照旧 ``RecordCall``。
    """
    signature = build_signature(ret_type, symbol, params)
    if signature is None:
        return None

    # 拆出参数名列表（用于调用）。
    arg_names = ", ".join(p.name for p in params) if params else ""

    if use_decltype and symbol not in _EXPLICIT_TYPE_SYMBOLS:
        fn_type = "decltype(&::%s)" % symbol
    else:
        if params:
            fn_args = ", ".join(normalize_type(p.type) for p in params)
        else:
            fn_args = "void"
        fn_type = "%s (*)(%s)" % (normalize_type(ret_type), fn_args)

    lines = []
    lines.append("// 自动生成的兜底转发桩 —— 由 tools/forward/gen_forwarders.py 生成。")
    lines.append("// 弱符号：本项目在 src/libcudart/ 里的强实现会**自动覆盖**它。")
    lines.append("// 签名取自官方公开头文件，只抄声明（净室，AGENTS.md §7.2）。")
    lines.append('extern "C" __attribute__((weak)) %s {' % signature)
    lines.append("  using Fn = %s;" % fn_type)
    # SA-0099 · O1 指针缓存：首次调用走完整 Resolve 链，此后 magic static
    # 直接命中（线程安全初始化；负结果同样缓存 —— 与转发层符号缓存语义一致，
    # 见 forward_library.cc 的负缓存注释）。计数照旧在 ForwardCall 内打点。
    lines.append("  // SA-0099 · O1：指针缓存（magic static，每桩一份，线程安全）。")
    lines.append('  static Fn oc_real = opencuda::forward::ResolveAs<Fn>("%s", "%s");'
                 % (symbol, library_id))
    lines.append('  return opencuda::forward::ForwardCall("%s", "%s", oc_real%s);'
                 % (library_id, symbol, (", " + arg_names) if arg_names else ""))
    lines.append("}")
    return "\n".join(lines)


def _probe_visible_macros(include_lines: Sequence[str],
                          include_dirs: Sequence[str]) -> Set[str]:
    """用 `g++ -dM -E` 探测「include 这些头之后」预处理器可见的宏名集合。

    为什么需要（SA-0077 实测）：
    NVIDIA 的头文件里有**兼容宏** —— `cublas_v2.h`（被 `cublasXt.h` 拉进）
    带 317 条形如 ``#define cublasSaxpy cublasSaxpy_v2`` 的定义，宏名与官方
    libcublas 导出的 V1 符号名相同。生成的 .cc 一旦 include 这些头，
    预处理器就会**改写**我们 V1 弱桩定义里的符号名（标识符会被宏展开）→
    V1 桩变成 `_v2` 符号的**第二份弱定义** → 同名双弱定义，链接器任选其一
    → **静默损坏**（编译零报错、运行期行为随机）。调用方据此在生成文件里
    对这些宏发 `#undef`。

    为什么用 `-dM` 探测而不是手写名单：
    * 探测与真实编译走**同一条预处理管线**（同样的头、同样的 -I）→
      「可见宏」是实测事实，不是猜测；
    * 换 CUDA 版本后若兼容宏增减，探测结果自动跟随，无需人工维护。

    失败语义：探测跑不起来 = 生成文件的 include 列表也编不过 → **响亮退出**
    （与「官方库没有导出任何符号」同类的环境错误）。
    """
    with tempfile.TemporaryDirectory() as tmp:
        stub = os.path.join(tmp, "stub.cc")
        with open(stub, "w", encoding="utf-8") as fh:
            fh.write("\n".join(include_lines) + "\n")
        cmd = ["g++", "-dM", "-E", "-x", "c++"]
        for d in include_dirs:
            cmd += ["-I", d]
        # ⚠️ 不能加 -o：`-dM -E -o file` 会把宏dump写进**文件**，stdout 为空
        #    （第一版踩到：探测集合恒为空 → #undef 一条都不发 → 静默损坏照旧）。
        #    -dM 不带 -o 时宏 dump 走 stdout，且只含 #define 行。
        cmd += [stub]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise SystemExit(
                "[gen_forwarders] 兼容宏探测失败（g++ -dM -E）：\n%s\n"
                "探测的 include 列表 = 生成文件将要 include 的列表 → "
                "真实编译同样会失败，请先修复头文件环境。\n"
                % (res.stderr or "")[:4000])
        names: Set[str] = set()
        for line in res.stdout.splitlines():
            m = re.match(r"#define\s+([A-Za-z_]\w*)", line)
            if m:
                names.add(m.group(1))
        if not names:
            # g++ -dM 成功时**至少**会 dump 一批内建宏（__linux__ / __GNUC__ …）；
            # 空集合 = stdout 管道出了岔子 → 响亮失败，绝不静默跳过 #undef。
            raise SystemExit(
                "[gen_forwarders] 兼容宏探测返回空集合（g++ -dM 成功但 stdout 无 #define）"
                " —— 探测管线异常，拒绝继续（静默跳过 #undef = 静默损坏风险）。\n"
                "stderr: %s" % (res.stderr or "")[:2000])
        return names


# ── 名称级转发桩（SA-0083）：名单、范围、回退值、产出 ────────────────────────
#
# 背景与净室约束见模块 docstring「名称级转发桩」一节与
# src/forward/forward_namestub.h。这里只列**机制事实**：

# 名单来源 = full_surface.csv（SSOT-2）的 binding=missing 行。
# 相对仓库根（--repo-root）；文件缺失 = 环境不完整 → 响亮失败。
_NAMESTUB_SURFACE_REL = os.path.join("docs", "callgraph", "full_surface.csv")

# 回退值（真库缺符号 / 未解析时桩返回什么；**绝不返回 0 = 不伪造成功**）。
# ⚠️ 与 src/forward/forward_namestub.h 的 NameStubFallbackForLibrary
#    **必须保持同步** —— 这里的数值被烧进蹦床的 `mov $imm, %eax`。
#    依据：cublas/cublasLt → CUBLAS_STATUS_INTERNAL_ERROR=1（TF 先例）；
#    cudnn → CUDNN_STATUS_NOT_INITIALIZED=1；libcudart → cudaErrorSymbolNotFound=500
#    （与 typed 桩的 ForwardFailure 一致）。
_NAMESTUB_FALLBACK: Dict[str, int] = {
    "cublas": 1,
    "cublasLt": 1,
    "cudnn": 1,
    "libcudart": 500,
}

# 本批范围闸门：SA-0083 试点时 = {"cublas": {"cublasSetEnvironmentMode"}}；
# **SA-0085 起 = None（全量）**：名单（见 load_namestub_roster）即范围，
# 不再有人为收窄。保留此变量只为「将来某批需要临时收窄范围」时不再改代码
# 结构 —— 没有收窄需求时就让它一直是 None。
_NAMESTUB_PILOT_SCOPE: Optional[Dict[str, Set[str]]] = None

# 名称级桩的 notes 持久标记（SA-0085）。
# full_surface.csv 重生成的 carry-over 机制只**保留**旧表已有的 owner/notes，
# 不会替新 W 行写 notes → 标记由落盘流程预填进旧表（PM 侧一次动作），
# 之后每轮再生成都原样带过来。生成器只**读**它（名单第二路径），不写。
# ⚠️ 改这个字符串 = 改名单语义 → 必须与 full_surface.csv 里已落盘的
#    notes 文本同步改，否则下一轮构建名单会**静默变空**（守卫拦不住这种
#    漂移：missing 行没了只是「没得生成」，不是错误）。
_NAMESTUB_NOTES_MARKER = "名称级转发桩"


def load_namestub_roster(surface_csv: str) -> Dict[str, Set[str]]:
    """读 full_surface.csv（SSOT-2）→ {library: {名称级桩名单里的符号名}}。

    名单 = 两类行的并集（列：library,soname,symbol,binding,stage,observed,
    calls,owner,notes；notes 可能含逗号 → 只切前 8 刀）：

    1. `binding=missing` —— 官方导出、我们既没实现也没桩（本批的 147 个）；
    2. `binding=W` 且 notes 含 `_NAMESTUB_NOTES_MARKER` —— **名单持久化**：
       上一轮全量生成后这些行已变 W（名称级桩是弱符号），重生成 CSV 后
       若只读 missing，名单会变空 → 下一次干净构建静默丢掉全部名称级桩
       （生成文件不入库、CMake 不 DEPENDS 本 CSV → 无声回到 missing）。
       typed 弱桩的 notes 不含该标记（实测 0 命中）→ 不会误入名单；
       万一误入（有人手写了标记到 typed 桩行上），下面的重名守卫会
       **响亮失败**，不会静默产出双定义。

    文件缺失 = 环境不完整 → 响亮失败（缺桩 = 消费者加载期失败）。
    """
    if not os.path.exists(surface_csv):
        raise SystemExit(
            "[gen_forwarders] 找不到 %s —— 名称级转发桩的名单是它的 "
            "binding=missing 行 + W(notes=%s) 行（SSOT-2，项目自有）。"
            "文件缺失 = 环境不完整，拒绝静默跳过（缺桩 = 消费者加载期失败，"
            "AGENTS.md §4.2.1）。" % (surface_csv, _NAMESTUB_NOTES_MARKER))
    out: Dict[str, Set[str]] = {}
    with open(surface_csv, "r", encoding="utf-8") as fh:
        header = fh.readline().strip().split(",")
        try:
            i_lib = header.index("library")
            i_sym = header.index("symbol")
            i_bind = header.index("binding")
            i_notes = header.index("notes")
        except ValueError as exc:
            raise SystemExit(
                "[gen_forwarders] %s 表头不认识（缺 library/symbol/binding/notes 列）："
                "%s" % (surface_csv, exc)) from exc
        for line in fh:
            fields = line.rstrip("\n").split(",", 8)
            if len(fields) <= max(i_lib, i_sym, i_bind, i_notes):
                continue  # 残行：不猜
            binding = fields[i_bind]
            if binding == "missing":
                out.setdefault(fields[i_lib], set()).add(fields[i_sym])
            elif binding == "W" and _NAMESTUB_NOTES_MARKER in fields[i_notes]:
                out.setdefault(fields[i_lib], set()).add(fields[i_sym])
    return out


def build_namestub_block(symbol: str, library_id: str) -> Optional[Tuple[str, str]]:
    """生成一个名称级转发桩的 C++ 文本（指针槽 + 蹦床 + 条目所需的槽名）。

    返回 (代码文本, 槽变量名)；库的回退值未知时返回 None（调用方响亮失败）。
    """
    fallback = _NAMESTUB_FALLBACK.get(library_id)
    if fallback is None:
        return None
    slot = "opencuda_ns_slot_%s" % symbol
    lines = [
        "// ── 名称级转发桩：%s ──" % symbol,
        "// 名单来源：docs/callgraph/full_surface.csv（SSOT-2）的 binding=missing 行",
        "//   ∪ binding=W 且 notes 含「名称级转发桩」标记的行（名单持久化，见生成器）。",
        "// 净室（AGENTS.md §7.2）：只用符号名称（来源=官方导出表），不猜测签名 →",
        "// 桩无 C 签名；x86_64 汇编蹦床按名转发，参数寄存器/栈/返回值原样透传。",
        "// 解析：加载期构造器 eagerly 填槽（见文件尾）；失败 → 返回回退值 %d。" % fallback,
        "// 宏自带「槽声明 + 槽定义（.data .quad 0）+ 蹦床」—— 完全自包含。",
        "OPENCUDA_NAMESTUB_TRAMPOLINE_X86_64(%s, %s, %d);" % (symbol, slot, fallback),
    ]
    return "\n".join(lines), slot


def build_namestub_table(library_id: str, slots: Sequence[Tuple[str, str]]) -> str:
    """生成「加载期 eager 解析」的条目表 + 构造器（slots = [(symbol, 槽名)]）。"""
    lines = [
        "// ── 名称级桩的加载期解析（eager；机制与限制见 forward_namestub.h）──",
        "namespace {",
        "",
        "const ::opencuda::forward::NameStubEntry kOpencudaNameStubEntries[] = {",
    ]
    for symbol, slot in slots:
        lines.append('    {"%s", "%s", &%s},' % (library_id, symbol, slot))
    lines += [
        "};",
        "",
        "__attribute__((constructor))",
        "void opencuda_namestub_resolve_at_load() {",
        "  ::opencuda::forward::NameStubResolveAll(",
        "      kOpencudaNameStubEntries,",
        "      sizeof(kOpencudaNameStubEntries) / sizeof(kOpencudaNameStubEntries[0]));",
        "}",
        "",
        "}  // namespace",
    ]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="生成转发层的兜底转发桩")
    ap.add_argument("--official-lib", required=True,
                    help="官方 libcudart.so.13 的绝对路径（只读其公开导出符号表）")
    ap.add_argument("--cuda-include", required=True, help="CUDA 公开头文件目录")
    ap.add_argument("--cudnn-include", default="",
                    help="cuDNN 公开头文件目录（pip 包 nvidia/cudnn/include）。"
                         "cuDNN 的头【不在】CUDA toolkit 里 → 必须单独给。"
                         "只有 --library cudnn 时需要。")
    ap.add_argument("--repo-root", default=_REPO_ROOT, help="仓库根目录")
    ap.add_argument("--out", required=True, help="输出的 .cc 路径")
    ap.add_argument("--impl-dir", default="",
                    help="本项目自己的实现目录（用于自动发现已实现的符号）；"
                         "默认 <repo-root>/src/libcudart")
    ap.add_argument("--implemented", default="",
                    help="额外的「已由本项目实现」符号名（逗号分隔），与自动发现合并")
    ap.add_argument("--library", default="libcudart", choices=sorted(_LIBRARY_PROFILES),
                    help="要生成哪个库的兜底桩：libcudart | cublas | cublasLt | cudnn。"
                         "决定扫哪些官方头文件、转发到哪个库、以及本库的符号前缀。")
    args = ap.parse_args(argv)

    profile = _LIBRARY_PROFILES[args.library]

    if not args.impl_dir:
        args.impl_dir = os.path.join(args.repo_root, "src", "libcudart")

    implemented: Set[str] = set(DEFAULT_IMPLEMENTED)
    implemented |= discover_implemented(args.impl_dir)
    if args.implemented:
        implemented.update(s.strip() for s in args.implemented.split(",") if s.strip())

    # 预处理的 include 路径：**两个**目录都给。
    #
    # 为什么：cuDNN 的伞形头 `cudnn.h` 自己 `#include <cuda_runtime_api.h>`
    #（实测）→ 预处理 cuDNN 头时**也需要** CUDA 的头目录；
    # 反过来，CUDA 的头不需要 cuDNN 的目录。给全了最省事，也避免
    # 「哪个头在哪一边」的隐式约定。
    include_dirs = [os.path.abspath(args.cuda_include)]
    if args.cudnn_include:
        include_dirs.append(os.path.abspath(args.cudnn_include))

    # 本画像的头文件**根目录**：cuDNN 的头在 pip 包里，不在 CUDA toolkit 里。
    header_root = (os.path.abspath(args.cudnn_include)
                   if profile.header_include == "cudnn" else os.path.abspath(args.cuda_include))
    if profile.header_include == "cudnn" and not args.cudnn_include:
        sys.stderr.write("[gen_forwarders] --library cudnn 需要 --cudnn-include"
                         "（cuDNN 的头【不在】CUDA toolkit 里）\n")
        return 2

    # 官方 .so 真实导出的符号（公开符号表；不是逆向，只是 nm -D）。
    exported = exported_symbols(args.official_lib)
    if not exported:
        sys.stderr.write("[gen_forwarders] 官方库没有导出任何符号: %s\n" % args.official_lib)
        return 2

    # 只处理**属于本库**的符号。
    #
    # 为什么必须过滤：官方 libcublasLt.so.13 导出 184 个符号（全是 cublasLt*），
    # 官方 libcublas.so.13 导出 756 个（无一个是 cublasLt*）。但我们的兜底桩
    # 是按**官方 .so 的导出表**生成的 —— 若不按库过滤，一个产物就会带上
    # 另一个库的符号 → 两个产物的导出符号集重叠 → 框架解析时可能命中错的那个。
    exported = {s for s in exported if profile.matches(s)}
    if not exported:
        sys.stderr.write(
            "[gen_forwarders] 官方库 %s 里没有属于 %s 的符号（前缀 %s）\n"
            % (args.official_lib, profile.name, "/".join(profile.symbol_prefixes)))
        return 2

    # 解析头文件，拿声明。
    declarations: Dict[str, Tuple[str, list]] = {}
    # 本轮**真的解析成功**的头文件（生成文件要按需 include 它们，见下面的 include 段）。
    parsed_headers: Set[str] = set()
    for header, rel in profile.headers:
        header_path = os.path.join(header_root, rel)
        if not os.path.exists(header_path):
            sys.stderr.write("[gen_forwarders] 跳过缺失头文件: %s\n" % header_path)
            continue
        try:
            # preprocess 返回 (文本, 额外宏)：额外宏只为「自愈」时补 -D 用，
            # 返回的文本本身已经是**带那些宏预处理过**的结果 → 这里只要文本。
            # ⚠️ 曾经这里写成 `text = preprocess(...)`，上游改成返回二元组后
            #    就成了「把 tuple 当字符串用」——构建直接 TypeError。
            text, _extra_macros = preprocess(header, include_dirs)
        except RuntimeError as exc:
            sys.stderr.write("[gen_forwarders] 预处理 %s 失败: %s\n" % (header, exc))
            continue
        parsed_headers.add(rel)

        if profile.strip_static_inline:
            text, removed_inline = strip_static_inline_definitions(text)
            if removed_inline:
                sys.stderr.write(
                    "[gen_forwarders] %s：剥掉 %d 个 static inline 定义（%s）\n"
                    % (header, len(removed_inline), ", ".join(sorted(removed_inline))))

        for stmt in _interposer.iter_statements(_interposer.strip_linkage_braces(text)):
            parsed = parse_declaration(stmt)
            if parsed is None:
                continue
            ret_type, name, params = parsed
            if name in declarations:
                continue
            declarations[name] = (ret_type, params)

    # 生成桩。
    generated: List[str] = []
    skipped: List[str] = []
    # 实际产出桩的符号名（兼容宏碰撞探测用，见 _probe_visible_macros）。
    stub_names: List[str] = []

    for symbol in sorted(exported):
        if symbol in implemented:
            continue
        if symbol in _MANUAL_SIGNATURES:
            # 手写签名：参数名从我们自己写的声明里取。
            text = _MANUAL_SIGNATURES[symbol]
            m = re.match(r"(.+?)\s+([A-Za-z_]\w*)\((.*)\)$", text)
            if m is None:
                skipped.append(symbol)
                continue
            ret_type = m.group(1)
            raw_params = m.group(3)
            params = []
            if raw_params.strip():
                for idx, raw in enumerate(raw_params.split(",")):
                    raw = raw.strip()
                    parts = raw.rsplit(" ", 1)
                    if len(parts) == 2:
                        params.append(_Param(parts[0], parts[1]))
                    else:
                        params.append(_Param(raw, "a%d" % idx))
            forwarder = build_forwarder(symbol, ret_type, params,
                                       profile.library_id, profile.use_decltype)
            if forwarder is not None:
                generated.append(forwarder)
                stub_names.append(symbol)
            else:
                skipped.append(symbol)
            continue

        if symbol not in declarations:
            # 可能是 `_ptsz` / `_ptds` 变体：签名与基础名完全相同，
            # 按基础名的声明生成。
            base = base_name_of_variant(symbol)
            if base is not None and base in declarations:
                ret_type, params = declarations[base]
                forwarder = build_forwarder(symbol, ret_type, params,
                                           profile.library_id, profile.use_decltype)
                if forwarder is not None:
                    generated.append(forwarder)
                    stub_names.append(symbol)
                    continue
                skipped.append(symbol + " (变体签名构造失败)")
                continue
            skipped.append(symbol + " (无公开声明)")
            continue

        ret_type, params = declarations[symbol]
        if not is_generatable(ret_type, params):
            skipped.append(symbol + " (签名不适合 trampoline)")
            continue

        forwarder = build_forwarder(symbol, ret_type, params,
                                   profile.library_id, profile.use_decltype)
        if forwarder is None:
            skipped.append(symbol + " (签名构造失败)")
            continue
        generated.append(forwarder)
        stub_names.append(symbol)

    # ── 名称级转发桩（SA-0083 机制 / SA-0085 全量）───────────────────────────
    #
    # 名单 = full_surface.csv（本库）的 binding=missing 行 ∪ W(notes 含
    # _NAMESTUB_NOTES_MARKER) 行（见 load_namestub_roster 的 docstring：
    # 第二路径是名单持久化，防止 CSV 再生成后名单静默变空）。
    # _NAMESTUB_PILOT_SCOPE 现为 None（全量）；非 None 时按它收窄（临时闸门）。
    #
    # 两道守卫（都**响亮失败**，绝不静默）：
    #   ① 候选与强实现 / typed 弱桩重名 → full_surface.csv 陈旧（该符号已
    #      不再是 missing / 已是 typed 桩）→ 同一 TU 里会出现双定义，
    #      链接期才炸 → 提前炸；
    #   ② 候选不在官方导出表（本库前缀过滤后）→ CSV 漂移 → 跳过并明说。
    #
    # 宏碰撞：名称级桩对 SA-0077 的 V1→V2 兼容宏**天然免疫**（蹦床名经
    # #sym 字符串化、槽名是单 token、解析参数是字符串字面量）→ 不需要也不
    # 应该进下面的 #undef 探测（typed 路径的探测逻辑原样保留）。
    namestub_blocks: List[str] = []
    namestub_slots: List[Tuple[str, str]] = []  # [(symbol, slot 变量名)]
    _typed_names = set(stub_names)
    _roster_by_lib = load_namestub_roster(
        os.path.join(args.repo_root, _NAMESTUB_SURFACE_REL))
    _lib_roster = _roster_by_lib.get(profile.library_id, set())
    if _NAMESTUB_PILOT_SCOPE is not None:
        _candidates = _lib_roster & _NAMESTUB_PILOT_SCOPE.get(profile.library_id, set())
    else:
        _candidates = set(_lib_roster)
    for symbol in sorted(_candidates):
        if symbol in implemented:
            raise SystemExit(
                "[gen_forwarders] 名称级桩与**强实现**重名：%s —— full_surface.csv "
                "把它记为 missing，但 src/ 里已有实现（CSV 陈旧？）。拒绝产出双定义。"
                % symbol)
        if symbol in _typed_names:
            raise SystemExit(
                "[gen_forwarders] 名称级桩与**typed 弱桩**重名：%s —— full_surface.csv "
                "把它记为 missing，但本轮已为它产出 typed 桩（CSV 陈旧？）。"
                "拒绝产出双定义。" % symbol)
        if symbol not in exported:
            sys.stderr.write(
                "[gen_forwarders] 警告：%s 在 missing 名单里，但官方导出表"
                "（按 %s 前缀过滤后）没有它 → CSV 漂移？跳过名称级桩。\n"
                % (symbol, "/".join(profile.symbol_prefixes)))
            continue
        built = build_namestub_block(symbol, profile.library_id)
        if built is None:
            raise SystemExit(
                "[gen_forwarders] 库 %s 没有名称级桩回退值约定（_NAMESTUB_FALLBACK）"
                "—— 先补约定（并与 forward_namestub.h 同步），不要猜。" % profile.library_id)
        block, slot = built
        namestub_blocks.append(block)
        namestub_slots.append((symbol, slot))

    # ── 兼容宏碰撞探测（SA-0077）────────────────────────────────────────────
    #
    # 背景（实测，CUDA 13.0）：cublas_v2.h（被 cublasXt.h 拉进生成 TU）带
    # 317 条形如 ``#define cublasSaxpy cublasSaxpy_v2`` 的 V1→V2 兼容宏，
    # 其中 ~150 个宏名与官方导出的 V1 符号名相同。若生成的 .cc include 了
    # 这些头而不对宏 #undef，预处理器会**改写** V1 弱桩定义里的符号名 →
    # V1 桩变成 _v2 符号的第二份弱定义 → 同名双弱定义，链接器任选其一
    # → 静默损坏（编译零报错）。详见 _probe_visible_macros 的说明。
    #
    # 探测的 include 列表 = 下面 header 段**将要发出**的 include（逐一对应）；
    # 探测目录 = 真实编译的 include 目录（CUDA 头 + cuDNN 头 + 本项目 include/）。
    include_lines: List[str] = []
    if profile.library_id == "libcudart":
        include_lines.append("#include <cuda_runtime_api.h>")
        include_lines.append("#include \"opencuda/cuda_runtime_internal.h\"")
        for _h, _rel in profile.headers:
            if _rel in ("cuda_gl_interop.h", "cuda_egl_interop.h") and _rel in parsed_headers:
                include_lines.append("#include <%s>" % _rel)
    else:
        for include in profile.extra_includes:
            include_lines.append("#include <%s>" % include)

    probe_dirs = [os.path.abspath(args.cuda_include)]
    if args.cudnn_include:
        probe_dirs.append(os.path.abspath(args.cudnn_include))
    probe_dirs.append(os.path.join(os.path.abspath(args.repo_root), "include"))
    _visible_macros = _probe_visible_macros(include_lines, probe_dirs)
    _stub_name_set = set(stub_names)
    undef_macros = sorted(n for n in _visible_macros if n in _stub_name_set)

    # 写出。
    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    header = [
        "// OpenCuda · 转发兜底桩（自动生成，勿手工编辑）",
        "//",
        "// 生成器：tools/forward/gen_forwarders.py",
        "// 官方库：%s" % args.official_lib,
        "// 目标库：%s（转发到库标识 \"%s\"）" % (profile.name, profile.library_id),
        "//",
        "// 机制：每个未实现的官方公开符号都得到一个**弱符号**转发桩，",
        "//       调用时经转发层转发给官方改名副本。",
        "//       本项目在 src/libcudart/ 里的强实现会**自动覆盖**同名弱符号。",
        "//",
        "// 签名取自官方公开头文件，只抄声明（AGENTS.md §7.2 净室要求）。",
    ]
    if profile.library_id == "libcudart":
        header.append("// `__cuda*` 那批内部入口的声明见 opencuda/cuda_runtime_internal.h。")
    else:
        header.append("// 本文件的签名来自官方公开的 %s。"
                      % " / ".join(rel for _h, rel in profile.headers))
    header += [
        "//",
        "",
    ]
    if profile.library_id == "libcudart":
        header += [
            "#include <cuda_runtime_api.h>",
            "#include \"opencuda/cuda_runtime_internal.h\"",
            "",
        ]
        # GL / EGL 互操作头：**按需**include。
        #
        # 为什么需要：cudaGL* / cudaEGL* 的桩的签名里用到了 GLuint / GLenum /
        # EGLImageKHR / EGLStreamKHR / cudaEglStreamConnection 等类型 ——
        # 它们由 cuda_gl_interop.h / cuda_egl_interop.h 声明，而这两个头文件
        # **本身又 include <GL/gl.h> / <EGL/egl.h> / <EGL/eglext.h>**（系统头）。
        #
        # 为什么**按需**而不是无条件 include：
        #   那三个系统头是**可选安装**的（WSL 默认没装 → 本项目 Historically 的
        #   cudaGL*/cudaEGL* 符号没有兜底桩，见 scripts/build.sh 末尾的已知警告）。
        #   若无条件 include，没装系统头的机器会**直接编译失败**（而不是
        #   「没有 GL/EGL 桩」这种优雅降级）。
        #   → 只有当本轮**真的解析成功**了这两个 CUDA 头（= 系统头在、桩生成了）
        #     才 include 它们。
        #
        # 实测（CUDA 13.0 + 纯 g++）：这两个头在 g++ 下**能编过**
        # （cuda_egl_interop.h 连带 cuda_runtime.h，也没有内部头的问题）。
        for _h, _rel in profile.headers:
            if _rel in ("cuda_gl_interop.h", "cuda_egl_interop.h") and _rel in parsed_headers:
                header.append("#include <%s>" % _rel)
    else:
        for include in profile.extra_includes:
            header.append("#include <%s>" % include)
        header.append("")
    # 兼容宏 #undef（SA-0077；无碰撞时一行都不发 → 生成文件与从前逐字节一致）。
    if undef_macros:
        header.append("// 兼容宏碰撞防护（生成器用 g++ -dM -E 自动探测）：")
        header.append("//   上面的头文件定义了与下方弱桩**符号名相同**的宏（例如")
        header.append("//   cublas_v2.h 的 `#define cublasSaxpy cublasSaxpy_v2`）。")
        header.append("//   不 #undef 的话，预处理器会改写弱桩定义里的符号名 →")
        header.append("//   与同名的 _v2 桩撞成同名双弱定义（链接器任选其一）→ 静默损坏。")
        for _name in undef_macros:
            header.append("#undef %s" % _name)
        header.append("")
    if namestub_blocks:
        # 名称级桩的运行时支撑（回退值约定 + 条目表 + 解析 + 蹦床宏）。
        header.append("#include \"forward/forward_namestub.h\"")
    header += [
        "#include \"forward/forward_dispatch.h\"",
        "",
        "namespace {",
        "",
        "// 抑制「未使用的静态库目标」告警：本文件只提供弱符号定义。",
        "inline void opencuda_forwarders_keep() {}",
        "",
        "}  // namespace",
        "",
    ]
    body = "\n\n".join(generated)
    namestub_body = ""
    if namestub_blocks:
        namestub_body = "\n\n".join(
            ["// ══════════════════════════════════════════════════════════════════",
             "// 名称级转发桩（SA-0083 · 名单驱动；逐桩注释见下）",
             "// ══════════════════════════════════════════════════════════════════",
             ""] + namestub_blocks
            + ["", build_namestub_table(profile.library_id, namestub_slots)])
    footer = [
        "",
        "namespace {",
        "void (*const opencuda_forwarders_anchor)() = &opencuda_forwarders_keep;",
        "}  // namespace",
        "",
    ]

    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(header))
        if body:
            fh.write(body + "\n")
        if namestub_body:
            fh.write("\n" + namestub_body + "\n")
        fh.write("\n".join(footer))

    print("[gen_forwarders] 生成 %d 个兜底桩，跳过 %d 个 → %s"
          % (len(generated), len(skipped), out_path))
    if namestub_blocks:
        print("[gen_forwarders] 名称级转发桩：%d 个（名单驱动：%s）：%s"
              % (len(namestub_blocks),
                 "试点范围 _NAMESTUB_PILOT_SCOPE" if _NAMESTUB_PILOT_SCOPE is not None
                 else "missing 全量 + W(notes 标记) 持久名单",
                 ", ".join(s for s, _ in namestub_slots)))
    if undef_macros:
        print("[gen_forwarders] 兼容宏 #undef：%d 个（宏名与桩符号名相同，"
              "不 undef 会静默改写桩的符号名）：%s"
              % (len(undef_macros), ", ".join(undef_macros[:10])
                 + ("…" if len(undef_macros) > 10 else "")))
    if implemented:
        print("[gen_forwarders] 已由本项目实现（不生成弱桩）：%s"
              % ", ".join(sorted(implemented)))
    if skipped:
        # 跳过项要可见：它们是「框架可能引用、但我们没有导出」的符号，
        # 会导致动态链接失败。AGENTS.md §1.9：不隐藏失败。
        print("[gen_forwarders] 跳过的符号（可能造成链接失败）：")
        for item in skipped[:40]:
            print("  - %s" % item)
        if len(skipped) > 40:
            print("  ...（其余 %d 条省略）" % (len(skipped) - 40))
    return 0


class _Param:
    """最小参数记录（与 E3 的 Param 同形）。"""

    __slots__ = ("type", "name")

    def __init__(self, type_: str, name: str):
        self.type = type_
        self.name = name


if __name__ == "__main__":
    raise SystemExit(main())
