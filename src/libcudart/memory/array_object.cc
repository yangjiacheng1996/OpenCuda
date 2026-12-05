// OpenCuda · libcudart · memory · array / mipmapped array 对象族（13 个符号）
//
// 任务：T-m7-array-mipmapped-objects · SA-0048（重派自 SA-0041）
//
// 官方声明见 CUDA 13.0 的 `cuda_runtime_api.h`（只抄声明，不抄实现）。
// 本文件**不复写**那 13 条原型（理由见 array_object.h）。
//
// ════════════════════════════════════════════════════════════════════════════
// 一、13 个符号各走哪条路（+ 为什么）
// ════════════════════════════════════════════════════════════════════════════
//
// | 符号 | 路线 | 驱动入口 |
// | --- | --- | --- |
// | cudaMallocArray                    | **自己拼** | cuArray3DCreate_v2 |
// | cudaMalloc3DArray                  | **自己拼** | cuArray3DCreate_v2 |
// | cudaFreeArray                      | 自研（驱动直通） | cuArrayDestroy |
// | cudaMallocMipmappedArray           | **自己拼** | cuMipmappedArrayCreate |
// | cudaFreeMipmappedArray             | 自研（驱动直通） | cuMipmappedArrayDestroy |
// | cudaGetChannelDesc                 | 自研（驱动直通 + 反向映射表） | cuArrayGetDescriptor_v2 |
// | cudaArrayGetInfo                   | 自研（驱动直通 + 反向映射表） | cuArray3DGetDescriptor_v2 |
// | cudaArrayGetPlane                  | 自研（驱动直通） | cuArrayGetPlane |
// | cudaArrayGetMemoryRequirements     | 自研（驱动直通） | cuArrayGetMemoryRequirements |
// | cudaArrayGetSparseProperties       | 自研（驱动直通） | cuArrayGetSparseProperties |
// | cudaMipmappedArrayGetMemoryRequirements | 自研（驱动直通） | cuMipmappedArrayGetMemoryRequirements |
// | cudaMipmappedArrayGetSparseProperties   | 自研（驱动直通） | cuMipmappedArrayGetSparseProperties |
// | cudaGetMipmappedArrayLevel         | 自研（驱动直通） | cuMipmappedArrayGetLevel |
//
// **13 个全部自研，0 个转发。**
//
// ── 1.1 为什么分配族必须「自己拼」 ───────────────────────────────────────────
//
// runtime 的 `cudaChannelFormatDesc{x,y,z,w,f}` 与驱动只认的
// `(CUarray_format, NumChannels)` 之间**没有现成转换** —— 官方 runtime 内部
// 有一张双向表，我们必须自己建（§8.4 ① 的三张表，全部**实测**得出，
// 见 docs/reports/surface/SA-0041.md）：
//   * 正向（kMapChannelDescToDriver）：desc → (fmt, ch)。
//     kind 0/1/2（Signed/Unsigned/Float）按「前缀通道 + 统一位数」规则；
//     kind 5..31（Normalized/BC/1010102）是**固定组合**，desc 必须逐字段相等。
//   * 反向（kMapDriverToChannelDesc）：(fmt, ch) → desc。
//     官方重建规则实测：0x01/0x02/0x03 → Unsigned 8/16/32 位；
//     0x08/0x09/0x0a → Signed；0x10/0x20 → Float 16/32；
//     0xc0..0xcb → kind 5..16；0x91..0x9e → kind 17..30；0x50 → kind 31。
//   * round-trip 实测：cudaCreateChannelDesc 的 22 种常用 desc →
//     cudaMallocArray → cudaGetChannelDesc/cudaArrayGetInfo **逐字段等于输入**
//     （正向+反向表复合后无损）。
//
// ── 1.2 为什么查询族可以「裸驱动直通」 ───────────────────────────────────────
//
// 驱动句柄与 runtime 句柄**字节级相同**（SA-0040 已用字节级差分证明），
// 直接 reinterpret_cast 喂给驱动即可；驱动返回的描述符字段就是官方
// cudaArrayGetInfo / cudaGetChannelDesc 返回的字段（逐字段实测相等，
// 含 1D/2D/3D 三种 array 与 cubemap/layered）。
//
// ⚠️ **版本后缀逐个查过导出表**（nm -D 于 /usr/lib/wsl/lib/libcuda.so.1，
// 2026-12-05）：
//   * `cuArrayCreate` / `cuArrayGetDescriptor` / `cuArray3DCreate` /
//     `cuArray3DGetDescriptor` 有 `_v2` —— **必须用 `_v2`**（v1 结构体字段
//     类型不同；cuda.h:130-133 的宏也把基名改到 `_v2`）；
//   * `cuArrayDestroy` / `cuArrayGetPlane` / `cuArrayGetMemoryRequirements` /
//     `cuArrayGetSparseProperties` / 整个 `cuMipmappedArray*` 家族
//     **没有** `_v2`（SA-0040 栽过一次：写 `cuArrayDestroy_v2` → dlsym 失败）。
//
// ── 1.3 1D array 也走 cuArray3DCreate_v2（实测）─────────────────────────────
//
// `cudaMallocArray(desc, w, 0, flags)`（1D）实测：官方建出的 array 用
// `cuArray3DGetDescriptor_v2` 读回 `{Width=w, Height=0, Depth=0, Flags=f}`，
// 且 **flags 会被保留**（flags=2 → 读回 0x2）→ 官方内部走的必然是带 Flags
// 字段的 3D create（cuArrayCreate_v2 没有 Flags 字段）。驱动
// `cuArray3DCreate_v2{w, 0, 0, fmt, ch, flags}` 实测接受（rc=0）。
// → 本实现**一律**用 cuArray3DCreate_v2（1D = Height=0, Depth=0）。
//
// ════════════════════════════════════════════════════════════════════════════
// 二、官方行为实测摘要（2026-12-05 · CUDA 13.0 · RTX 4070 Laptop sm_89 · 单卡）
// ════════════════════════════════════════════════════════════════════════════
//
// 完整实测表（每个场景一行、独立进程）见 **docs/reports/surface/SA-0041.md**。
// 这里只列**决定实现分支**的结论。
//
// ── 2.1 校验顺序（每个符号都测了「两个参数同时非法」）───────────────────────
//
// | 符号 | 顺序（→ 返回码） |
// | --- | --- |
// | cudaMallocArray | 出参 NULL(1) → width==0(1) → desc NULL(1) → **flags 判定(1)** → desc 映射(20) → 驱动 |
// | cudaMalloc3DArray | 出参 NULL(1) → width==0(1) → height==0(1) → desc NULL(1) → **desc 映射(20)** → flags 判定(1) → 驱动 |
// | cudaMallocMipmappedArray | 出参 NULL(1) → width==0(1) → desc NULL(1) → **flags 判定(1)** → desc 映射(20) → 驱动 |
// | cudaFreeArray / cudaFreeMipmappedArray | NULL → **0**（不是错误！）→ 驱动 |
// | cudaGetChannelDesc | desc NULL(1) → array NULL(400) → 驱动 → 映射失败(20，**不出参**) |
// | cudaArrayGetInfo | array NULL(400，**出参全部写 0**) → 驱动 → 映射失败(20，出参写 {0,0,0,0,1}/{0,0,0}/0) → 成功写非 NULL 出参 |
// | cudaArrayGetPlane | array NULL(400) → 出参 NULL(1) → 驱动 |
// | cudaArrayGetMemoryRequirements | **出参 NULL(1)** → array NULL(400) → 出参写 0 → 驱动 |
// | cudaArrayGetSparseProperties | **出参 NULL(1)** → array NULL(400) → 出参写 0 → 驱动 |
// | cudaMipmappedArrayGetMemoryRequirements | **出参 NULL(1)** → mip NULL(400) → 出参写 0 → 驱动 |
// | cudaMipmappedArrayGetSparseProperties | **出参 NULL(1)** → mip NULL(400) → 出参写 0 → 驱动 |
// | cudaGetMipmappedArrayLevel | **mip NULL(400)** → 出参 NULL(1) → 驱动 |
//
// ⚠️ 三个 API 的「flags 判定 vs desc 校验」顺序**不一致**（实测）：
// 2D/mip 是 flags 先（flags=1 + kind=99 → 1），3D 是 desc 先
// （flags=8 + kind=99 → 20）。照抄任何一个都会错。
//
// ── 2.2 flags 的判定规则 = **驱动的判定规则**（341 点全比对，0 不一致）──────
//
// 实测方法（Q/W/V 三组场景）：
//   * Q 组：官方 runtime 对 31 种 flags × {1D, 2D, 3D d=1/4/6, mip d=0/1/2/3/6}
//     逐个建 array，记录 rc + 读回保留的 flags；
//   * W 组：同一批 flags 直接喂驱动 cuArray3DCreate_v2 / cuMipmappedArrayCreate；
//   * V 组：runtime 与驱动**并排**跑全网格（385 个 (几何, flags) 组合，含
//     0x3/0x5/0x6/0x7 扩展）→ **mismatches = 0**。
// → 官方 runtime 对 flags 的裁决与驱动**逐点一致**：runtime 把 flags 原样
//   交给驱动，由驱动裁决。
//
// ⚠️ 驱动的裁决**不是**简单位掩码（实测反例）：
//   * 2D（{64,16,0}）：0x42(=0x40|0x2) → **1**，但 0x48(=0x40|0x8) → **0**；
//     0x1c0(=0x40|0x80|0x100) → **1**，但 0x180(=0x80|0x100) → **0**；
//   * 0x80000000：2D → **0**（保留），1D / 3D d≥1 / mip d≥1 → **1**；
//   * 0x4（CUBEMAP）只认 depth==6；0x8（GATHER）3D/mip-d≥1 一律拒绝、
//     2D/mip-d0 接受；0x40（SPARSE）/0x80（DEFERRED）/0x100（VIDEO）
//     在 2D/3D/mip-d0 接受、1D 只收 0x80/0x100。
// → **本实现不自建 flags 表**（2^32 的空间表不出来，组合规则在驱动内部）：
//   flags 一律**原样透传**给驱动创建调用，由驱动裁决（= 官方裁决）；
//   唯一的例外是「2D/mip 的 flags 判定先于 desc 映射」这条顺序 ——
//   用**驱动探针**复现（见 ProbeArrayFlags）：desc 映射失败时，先用
//   「同几何 + 同 flags + SIGNED_INT8/1 通道」的临时创建问驱动一次，
//   驱动拒绝 → 返回驱动的 rc；驱动接受 → 返回 20。
//   flags==0 不探针（实测所有几何都接受 0）。
//
// ⚠️ **探针的已知边界**（写进交付说明）：探针用 SIGNED_INT8/1 通道 +
//    宽度钳到 64（高度/深度按请求值 —— 裁决只依赖后者）。若请求尺寸大到
//    连探针都分配失败，探针 rc 会混入 OOM 语义 —— 这只发生在「desc 非法 +
//    尺寸巨大 + flags≠0」的三重边缘输入上，实测官方对这类输入也回 1/20
//    之一，两种裁决都覆盖。
//
// ── 2.3 §8.5 的答案：depth>1 + flags=0，官方**不补** LAYERED ────────────────
//
// `cudaMalloc3DArray(desc, {64,16,4}, 0)` → **0**，读回 Flags=**0x0**
// （驱动 cuArray3DGetDescriptor_v2 直接读，不经过 runtime）→ 官方既不补位
// 也不报错；驱动 cuArray3DCreate_v2{64,16,4,flags=0} 同样 rc=0
// → **本实现原样透传 flags，不做任何补位**。
//
// ── 2.4 §8.6 的答案：numLevels 的边界 ───────────────────────────────────────
//
// 64×64 的 mip：numLevels ∈ {0, 1, 3, 7, 8, 64} **全部返回 0**；
// 可访问的层数 = min(numLevels, 几何上限)（64px → 上限 7 层：
// 64→32→16→8→4→2→1）；越界层 `cudaGetMipmappedArrayLevel` → 1。
// 驱动 cuMipmappedArrayCreate 对 0..64 全部 rc=0（越界层驱动也回 1）
// → **numLevels 原样透传，不做任何裁剪/校验**。
// numLevels=0 合法（行为等同 1 层：level 0 可用，level 1 → 1）。
//
// ── 2.5 几何（cudaArrayGetInfo 的 extent）────────────────────────────────────
//
// | array 形态 | extent 读回 |
// | --- | --- |
// | 1D（cudaMallocArray h=0） | {W, 0, 0} |
// | 2D（cudaMallocArray h>0） | {W, H, 0} |
// | 3D depth=0 | {W, H, 0} |
// | 3D depth=d | {W, H, d}（d=1/2/4/6 实测） |
// | cubemap（depth=6, flags=4） | {W, H, 6}，flags=0x4 |
// → extent **逐字段等于**驱动描述符的 {Width, Height, Depth}（含 0）。
//
// ── 2.6 本平台的两个「永远失败」查询（实测，必须一致）───────────────────────
//
// RTX 4070 Laptop（驱动 617.14）**不支持** sparse array / array 内存需求查询：
//   * cudaArrayGetSparseProperties(合法 array) → **1**（驱动也 1）；
//   * cudaArrayGetMemoryRequirements(合法 array, 任何 device) → **1**
//     （device=-1/1/9999 全部 1；驱动也 1）；
//   * 失败时官方**把出参写 0**（实测：哨兵 0x5a5a5a5a → 全 0）→ 本实现
//     先写出参 0 再调驱动。
//   → 成功路径在本平台**不可观测**；实现按「驱动成功则逐字段搬」写，
//     等平台变化后自动生效。
//
// ── 2.7 类型混用（mip 句柄喂给 array API）───────────────────────────────────
//
// 官方 cudaGetChannelDesc / cudaArrayGetInfo 收到 mipmapped 句柄 → **20**
// （cudaErrorInvalidChannelDescriptor；不崩）。驱动 cuArrayGetDescriptor_v2 /
// cuArray3DGetDescriptor_v2 收到同一句柄 → **rc=0 但字段是垃圾**
// （实测：{64,0,8,fmt=0x1,ch=0,flags=0x4fb6f690}）→ 反向映射表查不到
// (0x1, 0) → 本实现返回 20，**行为一致**。
// ⚠️ cudaGetChannelDesc 此路径**不出参**（实测 out 保持哨兵）；
// cudaArrayGetInfo 此路径出参写 {0,0,0,0,1}/{0,0,0}/0（flags 官方写的是
// 栈垃圾，不可复现 → 本实现写 0）。
//
// ── 2.8 二次释放 ─────────────────────────────────────────────────────────────
//
// cudaFreeArray / cudaFreeMipmappedArray 二次释放 → 官方**段错误**（实测
// core dump）→ 按 AGENTS.md §9.2.1 第 3 条，**不进单测/差分**，只记录。
//
// ════════════════════════════════════════════════════════════════════════════
// 三、错误码映射
// ════════════════════════════════════════════════════════════════════════════
//
// 驱动的 CUresult 与 runtime 的 cudaError_t 在数值上逐个相同（SA-0040 已
// static_assert 一批，本文件复用同一组断言）。**两个 runtime 专属码由我们
// 自己产生**（驱动里没有对应物）：
//   20  = cudaErrorInvalidChannelDescriptor ← desc 映射失败 / 类型混用
//   （400 = cudaErrorInvalidResourceHandle ← 句柄 NULL，驱动也会产生）

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <dlfcn.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>

#include "common/driver_init.h"
#include "common/last_error.h"
#include "libcudart/memory/array_object.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

// ── 驱动 API 的函数指针类型（自己写，不依赖 cuda.h 的宏）──────────────────
//
// ⚠️ cuda.h:130-133 把 cuArrayCreate / cuArrayGetDescriptor / cuArray3DCreate /
//    cuArray3DGetDescriptor 宏改名到 `_v2`。我们**自己写类型 + 字符串 dlsym**，
//    完全不受那些宏影响（与 runtime_memset_array.cc 同一做法）。
using DriverArray3DCreateFn = CUresult (*)(CUarray*, const CUDA_ARRAY3D_DESCRIPTOR*);
using DriverArray3DGetDescriptorFn = CUresult (*)(CUDA_ARRAY3D_DESCRIPTOR*, CUarray);
using DriverArrayGetDescriptorFn = CUresult (*)(CUDA_ARRAY_DESCRIPTOR*, CUarray);
using DriverArrayDestroyFn = CUresult (*)(CUarray);
using DriverArrayGetPlaneFn = CUresult (*)(CUarray*, CUarray, unsigned int);
using DriverArrayGetMemoryRequirementsFn =
    CUresult (*)(CUDA_ARRAY_MEMORY_REQUIREMENTS*, CUarray, CUdevice);
using DriverArrayGetSparsePropertiesFn =
    CUresult (*)(CUDA_ARRAY_SPARSE_PROPERTIES*, CUarray);
using DriverMipmappedArrayCreateFn =
    CUresult (*)(CUmipmappedArray*, const CUDA_ARRAY3D_DESCRIPTOR*, unsigned int);
using DriverMipmappedArrayGetLevelFn = CUresult (*)(CUarray*, CUmipmappedArray, unsigned int);
using DriverMipmappedArrayDestroyFn = CUresult (*)(CUmipmappedArray);
using DriverMipmappedArrayGetMemoryRequirementsFn =
    CUresult (*)(CUDA_ARRAY_MEMORY_REQUIREMENTS*, CUmipmappedArray, CUdevice);
using DriverMipmappedArrayGetSparsePropertiesFn =
    CUresult (*)(CUDA_ARRAY_SPARSE_PROPERTIES*, CUmipmappedArray);

struct DriverApi {
  DriverArray3DCreateFn array3d_create = nullptr;
  DriverArray3DGetDescriptorFn array3d_get_descriptor = nullptr;
  DriverArrayGetDescriptorFn array_get_descriptor = nullptr;
  DriverArrayDestroyFn array_destroy = nullptr;
  DriverArrayGetPlaneFn array_get_plane = nullptr;
  DriverArrayGetMemoryRequirementsFn array_get_memory_requirements = nullptr;
  DriverArrayGetSparsePropertiesFn array_get_sparse_properties = nullptr;
  DriverMipmappedArrayCreateFn mip_create = nullptr;
  DriverMipmappedArrayGetLevelFn mip_get_level = nullptr;
  DriverMipmappedArrayDestroyFn mip_destroy = nullptr;
  DriverMipmappedArrayGetMemoryRequirementsFn mip_get_memory_requirements = nullptr;
  DriverMipmappedArrayGetSparsePropertiesFn mip_get_sparse_properties = nullptr;
  bool ok = false;
};

// dlopen libcuda.so.1（进程内只做一次）。
//
// ⚠️ 用**库名**不是绝对路径（AGENTS.md §8.2 禁止在 src/ 里硬编码绝对路径）。
// ⚠️ RTLD_LOCAL：这一族不需要进全局作用域。
void* DriverHandle() {
  static void* handle = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  }
  return handle;
}

// 取驱动 API（进程内只解析一次）。
const DriverApi& GetDriverApi() {
  static DriverApi api;
  static std::once_flag once;
  std::call_once(once, []() {
    void* handle = DriverHandle();
    if (handle == nullptr) {
      return;
    }
    // ⚠️ 四个「有版本历史」的入口**必须 `_v2`**（v1 结构体字段类型不同）；
    //    其余入口（Destroy / GetPlane / Get* / 整个 mip 家族）**没有** `_v2`
    //    —— 逐个查过导出表（nm -D，2026-12-05），不按惯例猜。
    api.array3d_create =
        reinterpret_cast<DriverArray3DCreateFn>(dlsym(handle, "cuArray3DCreate_v2"));
    api.array3d_get_descriptor =
        reinterpret_cast<DriverArray3DGetDescriptorFn>(dlsym(handle, "cuArray3DGetDescriptor_v2"));
    api.array_get_descriptor =
        reinterpret_cast<DriverArrayGetDescriptorFn>(dlsym(handle, "cuArrayGetDescriptor_v2"));
    api.array_destroy = reinterpret_cast<DriverArrayDestroyFn>(dlsym(handle, "cuArrayDestroy"));
    api.array_get_plane = reinterpret_cast<DriverArrayGetPlaneFn>(dlsym(handle, "cuArrayGetPlane"));
    api.array_get_memory_requirements = reinterpret_cast<DriverArrayGetMemoryRequirementsFn>(
        dlsym(handle, "cuArrayGetMemoryRequirements"));
    api.array_get_sparse_properties =
        reinterpret_cast<DriverArrayGetSparsePropertiesFn>(dlsym(handle, "cuArrayGetSparseProperties"));
    api.mip_create =
        reinterpret_cast<DriverMipmappedArrayCreateFn>(dlsym(handle, "cuMipmappedArrayCreate"));
    api.mip_get_level =
        reinterpret_cast<DriverMipmappedArrayGetLevelFn>(dlsym(handle, "cuMipmappedArrayGetLevel"));
    api.mip_destroy =
        reinterpret_cast<DriverMipmappedArrayDestroyFn>(dlsym(handle, "cuMipmappedArrayDestroy"));
    api.mip_get_memory_requirements =
        reinterpret_cast<DriverMipmappedArrayGetMemoryRequirementsFn>(
            dlsym(handle, "cuMipmappedArrayGetMemoryRequirements"));
    api.mip_get_sparse_properties =
        reinterpret_cast<DriverMipmappedArrayGetSparsePropertiesFn>(
            dlsym(handle, "cuMipmappedArrayGetSparseProperties"));
    api.ok = api.array3d_create != nullptr && api.array3d_get_descriptor != nullptr &&
             api.array_get_descriptor != nullptr && api.array_destroy != nullptr &&
             api.array_get_plane != nullptr && api.array_get_memory_requirements != nullptr &&
             api.array_get_sparse_properties != nullptr && api.mip_create != nullptr &&
             api.mip_get_level != nullptr && api.mip_destroy != nullptr &&
             api.mip_get_memory_requirements != nullptr && api.mip_get_sparse_properties != nullptr;
  });
  return api;
}

// ── CUresult → cudaError_t ──────────────────────────────────────────────────
static_assert(static_cast<int>(CUDA_SUCCESS) == static_cast<int>(cudaSuccess),
              "CUDA_SUCCESS 必须与 cudaSuccess 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_VALUE) == static_cast<int>(cudaErrorInvalidValue),
              "CUDA_ERROR_INVALID_VALUE 必须与 cudaErrorInvalidValue 同值");
static_assert(static_cast<int>(CUDA_ERROR_OUT_OF_MEMORY) == static_cast<int>(cudaErrorMemoryAllocation),
              "CUDA_ERROR_OUT_OF_MEMORY 必须与 cudaErrorMemoryAllocation 同值");
static_assert(static_cast<int>(CUDA_ERROR_NOT_INITIALIZED) ==
                  static_cast<int>(cudaErrorInitializationError),
              "CUDA_ERROR_NOT_INITIALIZED 必须与 cudaErrorInitializationError 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_CONTEXT) ==
                  static_cast<int>(cudaErrorDeviceUninitialized),
              "CUDA_ERROR_INVALID_CONTEXT 必须与 cudaErrorDeviceUninitialized 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_HANDLE) ==
                  static_cast<int>(cudaErrorInvalidResourceHandle),
              "CUDA_ERROR_INVALID_HANDLE 必须与 cudaErrorInvalidResourceHandle 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_DEVICE) == static_cast<int>(cudaErrorInvalidDevice),
              "CUDA_ERROR_INVALID_DEVICE 必须与 cudaErrorInvalidDevice 同值");
static_assert(static_cast<int>(CUDA_ERROR_NOT_SUPPORTED) == static_cast<int>(cudaErrorNotSupported),
              "CUDA_ERROR_NOT_SUPPORTED 必须与 cudaErrorNotSupported 同值");
static_assert(static_cast<int>(CUDA_ERROR_UNKNOWN) == static_cast<int>(cudaErrorUnknown),
              "CUDA_ERROR_UNKNOWN 必须与 cudaErrorUnknown 同值");

// runtime 专属码（驱动里没有对应物），钉死实测值。
static_assert(static_cast<int>(cudaErrorInvalidChannelDescriptor) == 20,
              "cudaErrorInvalidChannelDescriptor 必须是 20（实测）");
static_assert(static_cast<int>(cudaErrorInvalidResourceHandle) == 400,
              "cudaErrorInvalidResourceHandle 必须是 400（实测）");
static_assert(static_cast<int>(cudaErrorInvalidValue) == 1, "cudaErrorInvalidValue 必须是 1");

cudaError_t ToCudaError(CUresult result) {
  // [SA-0055/0054b] last-error 写点（S2：一切同步失败都写；S3：成功 no-op）。
  // 映射逻辑本身一字未动（IIFE 原样保留各 case 的 return）；映射结果
  // 统一过 SetThreadLastError 再返回。
  const cudaError_t oc_mapped_ = [result] {
    switch (result) {
      case CUDA_SUCCESS:
        return cudaSuccess;
      case CUDA_ERROR_INVALID_VALUE:
        return cudaErrorInvalidValue;
      case CUDA_ERROR_OUT_OF_MEMORY:
        return cudaErrorMemoryAllocation;
      case CUDA_ERROR_NOT_INITIALIZED:
        return cudaErrorInitializationError;
      case CUDA_ERROR_INVALID_CONTEXT:
        return cudaErrorDeviceUninitialized;
      case CUDA_ERROR_INVALID_HANDLE:
        return cudaErrorInvalidResourceHandle;
      case CUDA_ERROR_INVALID_DEVICE:
        return cudaErrorInvalidDevice;
      case CUDA_ERROR_NOT_SUPPORTED:
        return cudaErrorNotSupported;
      default:
        // 其余的码：驱动的 CUresult 与 runtime 的 cudaError_t 数值逐个相同
        // （两套枚举是刻意对齐的）。
        return static_cast<cudaError_t>(static_cast<int>(result));
    }
  }();
  ::opencuda::error::SetThreadLastError(oc_mapped_);
  return oc_mapped_;
}

// ════════════════════════════════════════════════════════════════════════════
// 布局与枚举钉死（换 CUDA 版本时若漂了，编译期就报错）
// ════════════════════════════════════════════════════════════════════════════

// cudaChannelFormatDesc（driver_types.h:1169-1176）：5 个 int，20 字节。
static_assert(sizeof(cudaChannelFormatDesc) == 20, "cudaChannelFormatDesc 必须是 20 字节");
static_assert(offsetof(cudaChannelFormatDesc, x) == 0, "x 必须在偏移 0");
static_assert(offsetof(cudaChannelFormatDesc, y) == 4, "y 必须在偏移 4");
static_assert(offsetof(cudaChannelFormatDesc, z) == 8, "z 必须在偏移 8");
static_assert(offsetof(cudaChannelFormatDesc, w) == 12, "w 必须在偏移 12");
static_assert(offsetof(cudaChannelFormatDesc, f) == 16, "f 必须在偏移 16");

// cudaExtent（driver_types.h:1272-1277）：3 个 size_t。
static_assert(sizeof(cudaExtent) == 3 * sizeof(size_t), "cudaExtent 必须是 3 个 size_t");
static_assert(offsetof(cudaExtent, width) == 0, "width 必须在偏移 0");
static_assert(offsetof(cudaExtent, height) == 8, "height 必须在偏移 8");
static_assert(offsetof(cudaExtent, depth) == 16, "depth 必须在偏移 16");

// cudaArrayMemoryRequirements ↔ CUDA_ARRAY_MEMORY_REQUIREMENTS（cuda.h:3470-3475）：
// 逐字段相同（size_t size; size_t alignment; unsigned int reserved[4]）→ 可整体搬。
static_assert(sizeof(cudaArrayMemoryRequirements) == sizeof(CUDA_ARRAY_MEMORY_REQUIREMENTS),
              "cudaArrayMemoryRequirements 与 CUDA_ARRAY_MEMORY_REQUIREMENTS 必须同尺寸");
static_assert(offsetof(cudaArrayMemoryRequirements, size) ==
                  offsetof(CUDA_ARRAY_MEMORY_REQUIREMENTS, size),
              "size 偏移必须一致");
static_assert(offsetof(cudaArrayMemoryRequirements, alignment) ==
                  offsetof(CUDA_ARRAY_MEMORY_REQUIREMENTS, alignment),
              "alignment 偏移必须一致");
static_assert(offsetof(cudaArrayMemoryRequirements, reserved) ==
                  offsetof(CUDA_ARRAY_MEMORY_REQUIREMENTS, reserved),
              "reserved 偏移必须一致");

// cudaArraySparseProperties ↔ CUDA_ARRAY_SPARSE_PROPERTIES（cuda.h:3444-3465）：
// 含嵌套 tileExtent{width,height,depth} → 偏移全部钉死。
static_assert(sizeof(cudaArraySparseProperties) == sizeof(CUDA_ARRAY_SPARSE_PROPERTIES),
              "cudaArraySparseProperties 与 CUDA_ARRAY_SPARSE_PROPERTIES 必须同尺寸");
static_assert(offsetof(cudaArraySparseProperties, tileExtent) ==
                  offsetof(CUDA_ARRAY_SPARSE_PROPERTIES, tileExtent),
              "tileExtent 偏移必须一致");
static_assert(offsetof(cudaArraySparseProperties, tileExtent.width) ==
                  offsetof(CUDA_ARRAY_SPARSE_PROPERTIES, tileExtent.width),
              "tileExtent.width 偏移必须一致");
static_assert(offsetof(cudaArraySparseProperties, tileExtent.height) ==
                  offsetof(CUDA_ARRAY_SPARSE_PROPERTIES, tileExtent.height),
              "tileExtent.height 偏移必须一致");
static_assert(offsetof(cudaArraySparseProperties, tileExtent.depth) ==
                  offsetof(CUDA_ARRAY_SPARSE_PROPERTIES, tileExtent.depth),
              "tileExtent.depth 偏移必须一致");
static_assert(offsetof(cudaArraySparseProperties, miptailFirstLevel) ==
                  offsetof(CUDA_ARRAY_SPARSE_PROPERTIES, miptailFirstLevel),
              "miptailFirstLevel 偏移必须一致");
static_assert(offsetof(cudaArraySparseProperties, miptailSize) ==
                  offsetof(CUDA_ARRAY_SPARSE_PROPERTIES, miptailSize),
              "miptailSize 偏移必须一致");
static_assert(offsetof(cudaArraySparseProperties, flags) ==
                  offsetof(CUDA_ARRAY_SPARSE_PROPERTIES, flags),
              "flags 偏移必须一致");
static_assert(offsetof(cudaArraySparseProperties, reserved) ==
                  offsetof(CUDA_ARRAY_SPARSE_PROPERTIES, reserved),
              "reserved 偏移必须一致");

// 句柄类型：runtime 与驱动是同一指针（只换名字；SA-0040 已证字节级相同）。
static_assert(sizeof(cudaArray_t) == sizeof(CUarray), "cudaArray_t 与 CUarray 必须同尺寸");
static_assert(sizeof(cudaMipmappedArray_t) == sizeof(CUmipmappedArray),
              "cudaMipmappedArray_t 与 CUmipmappedArray 必须同尺寸");

// 驱动描述符结构的关键字段（我们逐字段读；这里钉死「字段存在且有序」）。
static_assert(offsetof(CUDA_ARRAY3D_DESCRIPTOR, Width) < sizeof(CUDA_ARRAY3D_DESCRIPTOR),
              "CUDA_ARRAY3D_DESCRIPTOR 必须有 Width");
static_assert(offsetof(CUDA_ARRAY3D_DESCRIPTOR, Depth) < sizeof(CUDA_ARRAY3D_DESCRIPTOR),
              "CUDA_ARRAY3D_DESCRIPTOR 必须有 Depth");
static_assert(offsetof(CUDA_ARRAY3D_DESCRIPTOR, Format) < sizeof(CUDA_ARRAY3D_DESCRIPTOR),
              "CUDA_ARRAY3D_DESCRIPTOR 必须有 Format");
static_assert(offsetof(CUDA_ARRAY3D_DESCRIPTOR, NumChannels) < sizeof(CUDA_ARRAY3D_DESCRIPTOR),
              "CUDA_ARRAY3D_DESCRIPTOR 必须有 NumChannels");
static_assert(offsetof(CUDA_ARRAY3D_DESCRIPTOR, Flags) < sizeof(CUDA_ARRAY3D_DESCRIPTOR),
              "CUDA_ARRAY3D_DESCRIPTOR 必须有 Flags");
static_assert(offsetof(CUDA_ARRAY_DESCRIPTOR, Width) < sizeof(CUDA_ARRAY_DESCRIPTOR),
              "CUDA_ARRAY_DESCRIPTOR 必须有 Width");
static_assert(offsetof(CUDA_ARRAY_DESCRIPTOR, Format) < sizeof(CUDA_ARRAY_DESCRIPTOR),
              "CUDA_ARRAY_DESCRIPTOR 必须有 Format");
static_assert(offsetof(CUDA_ARRAY_DESCRIPTOR, NumChannels) < sizeof(CUDA_ARRAY_DESCRIPTOR),
              "CUDA_ARRAY_DESCRIPTOR 必须有 NumChannels");

// cudaChannelFormatKind（driver_types.h:1129-1163）：本族用到的值。
static_assert(static_cast<int>(cudaChannelFormatKindSigned) == 0, "Signed 必须是 0");
static_assert(static_cast<int>(cudaChannelFormatKindUnsigned) == 1, "Unsigned 必须是 1");
static_assert(static_cast<int>(cudaChannelFormatKindFloat) == 2, "Float 必须是 2");
static_assert(static_cast<int>(cudaChannelFormatKindNone) == 3, "None 必须是 3");
static_assert(static_cast<int>(cudaChannelFormatKindNV12) == 4, "NV12 必须是 4");
static_assert(static_cast<int>(cudaChannelFormatKindUnsignedNormalized8X1) == 5,
              "UnsignedNormalized8X1 必须是 5");
static_assert(static_cast<int>(cudaChannelFormatKindSignedNormalized16X4) == 16,
              "SignedNormalized16X4 必须是 16");
static_assert(static_cast<int>(cudaChannelFormatKindUnsignedBlockCompressed1) == 17,
              "UnsignedBlockCompressed1 必须是 17");
static_assert(static_cast<int>(cudaChannelFormatKindUnsignedBlockCompressed7SRGB) == 30,
              "UnsignedBlockCompressed7SRGB 必须是 30");
static_assert(static_cast<int>(cudaChannelFormatKindUnsignedNormalized1010102) == 31,
              "UnsignedNormalized1010102 必须是 31");

// CU_AD_FORMAT_*（cuda.h:647-699）：本族用到的值。
static_assert(static_cast<int>(CU_AD_FORMAT_UNSIGNED_INT8) == 0x01, "UNSIGNED_INT8 必须是 0x01");
static_assert(static_cast<int>(CU_AD_FORMAT_UNSIGNED_INT16) == 0x02, "UNSIGNED_INT16 必须是 0x02");
static_assert(static_cast<int>(CU_AD_FORMAT_UNSIGNED_INT32) == 0x03, "UNSIGNED_INT32 必须是 0x03");
static_assert(static_cast<int>(CU_AD_FORMAT_SIGNED_INT8) == 0x08, "SIGNED_INT8 必须是 0x08");
static_assert(static_cast<int>(CU_AD_FORMAT_SIGNED_INT16) == 0x09, "SIGNED_INT16 必须是 0x09");
static_assert(static_cast<int>(CU_AD_FORMAT_SIGNED_INT32) == 0x0a, "SIGNED_INT32 必须是 0x0a");
static_assert(static_cast<int>(CU_AD_FORMAT_HALF) == 0x10, "HALF 必须是 0x10");
static_assert(static_cast<int>(CU_AD_FORMAT_FLOAT) == 0x20, "FLOAT 必须是 0x20");
static_assert(static_cast<int>(CU_AD_FORMAT_UNORM_INT8X1) == 0xc0, "UNORM_INT8X1 必须是 0xc0");
static_assert(static_cast<int>(CU_AD_FORMAT_UNORM_INT16X4) == 0xc5, "UNORM_INT16X4 必须是 0xc5");
static_assert(static_cast<int>(CU_AD_FORMAT_SNORM_INT8X1) == 0xc6, "SNORM_INT8X1 必须是 0xc6");
static_assert(static_cast<int>(CU_AD_FORMAT_SNORM_INT16X4) == 0xcb, "SNORM_INT16X4 必须是 0xcb");
static_assert(static_cast<int>(CU_AD_FORMAT_UNORM_INT_101010_2) == 0x50,
              "UNORM_INT_101010_2 必须是 0x50");
static_assert(static_cast<int>(CU_AD_FORMAT_BC1_UNORM) == 0x91, "BC1_UNORM 必须是 0x91");
static_assert(static_cast<int>(CU_AD_FORMAT_BC7_UNORM_SRGB) == 0x9e, "BC7_UNORM_SRGB 必须是 0x9e");

// flags 位：runtime 侧（driver_types.h:148-151）与驱动侧（cuda.h:4805-4830）
// 数值逐个相同（实测逐位比对：cudaMallocArray/3DArray/Mipmapped 的 flags
// 读回驱动描述符的 Flags 字段，值不变）。
static_assert(cudaArrayLayered == 0x01, "cudaArrayLayered 必须是 0x01");
static_assert(cudaArraySurfaceLoadStore == 0x02, "cudaArraySurfaceLoadStore 必须是 0x02");
static_assert(cudaArrayCubemap == 0x04, "cudaArrayCubemap 必须是 0x04");
static_assert(cudaArrayTextureGather == 0x08, "cudaArrayTextureGather 必须是 0x08");
static_assert(CUDA_ARRAY3D_LAYERED == 0x01, "CUDA_ARRAY3D_LAYERED 必须是 0x01");
static_assert(CUDA_ARRAY3D_SURFACE_LDST == 0x02, "CUDA_ARRAY3D_SURFACE_LDST 必须是 0x02");
static_assert(CUDA_ARRAY3D_CUBEMAP == 0x04, "CUDA_ARRAY3D_CUBEMAP 必须是 0x04");
static_assert(CUDA_ARRAY3D_TEXTURE_GATHER == 0x08, "CUDA_ARRAY3D_TEXTURE_GATHER 必须是 0x08");

// ════════════════════════════════════════════════════════════════════════════
// 映射表 ①：cudaChannelFormatDesc → (CUarray_format, NumChannels)（正向）
// ════════════════════════════════════════════════════════════════════════════
//
// 全部实测（docs/reports/surface/SA-0041.md §map-forward）：
//   * kind 0/1/2：非零通道必须是从 x 开始的**前缀**、个数 ∈ {1,2,4}、
//     非零位数**全部相等** ∈ {8,16,32}（Float 只有 {16,32}）；
//   * kind 5..31：**固定组合**，desc 必须逐字段相等（差一个字段 → 20）；
//   * kind 3（None）/ 4（NV12）/ ≥32 / <0 / 位数越界 / 前缀断裂 → 20。

// kind 5..31 的固定组合表（实测；(fmt, ch) 与 desc 字段一一对应）。
struct FixedFormatEntry {
  int kind;
  int x, y, z, w;
  CUarray_format fmt;
  unsigned channels;
};

const FixedFormatEntry kFixedFormats[] = {
    // Normalized 8 位（kind 5..7 / 11..13）
    {5, 8, 0, 0, 0, CU_AD_FORMAT_UNORM_INT8X1, 1},
    {6, 8, 8, 0, 0, CU_AD_FORMAT_UNORM_INT8X2, 2},
    {7, 8, 8, 8, 8, CU_AD_FORMAT_UNORM_INT8X4, 4},
    {11, 8, 0, 0, 0, CU_AD_FORMAT_SNORM_INT8X1, 1},
    {12, 8, 8, 0, 0, CU_AD_FORMAT_SNORM_INT8X2, 2},
    {13, 8, 8, 8, 8, CU_AD_FORMAT_SNORM_INT8X4, 4},
    // Normalized 16 位（kind 8..10 / 14..16）
    {8, 16, 0, 0, 0, CU_AD_FORMAT_UNORM_INT16X1, 1},
    {9, 16, 16, 0, 0, CU_AD_FORMAT_UNORM_INT16X2, 2},
    {10, 16, 16, 16, 16, CU_AD_FORMAT_UNORM_INT16X4, 4},
    {14, 16, 0, 0, 0, CU_AD_FORMAT_SNORM_INT16X1, 1},
    {15, 16, 16, 0, 0, CU_AD_FORMAT_SNORM_INT16X2, 2},
    {16, 16, 16, 16, 16, CU_AD_FORMAT_SNORM_INT16X4, 4},
    // 块压缩（kind 17..30）
    {17, 8, 8, 8, 8, CU_AD_FORMAT_BC1_UNORM, 4},
    {18, 8, 8, 8, 8, CU_AD_FORMAT_BC1_UNORM_SRGB, 4},
    {19, 8, 8, 8, 8, CU_AD_FORMAT_BC2_UNORM, 4},
    {20, 8, 8, 8, 8, CU_AD_FORMAT_BC2_UNORM_SRGB, 4},
    {21, 8, 8, 8, 8, CU_AD_FORMAT_BC3_UNORM, 4},
    {22, 8, 8, 8, 8, CU_AD_FORMAT_BC3_UNORM_SRGB, 4},
    {23, 8, 0, 0, 0, CU_AD_FORMAT_BC4_UNORM, 1},
    {24, 8, 0, 0, 0, CU_AD_FORMAT_BC4_SNORM, 1},
    {25, 8, 8, 0, 0, CU_AD_FORMAT_BC5_UNORM, 2},
    {26, 8, 8, 0, 0, CU_AD_FORMAT_BC5_SNORM, 2},
    {27, 16, 16, 16, 0, CU_AD_FORMAT_BC6H_UF16, 3},
    {28, 16, 16, 16, 0, CU_AD_FORMAT_BC6H_SF16, 3},
    {29, 8, 8, 8, 8, CU_AD_FORMAT_BC7_UNORM, 4},
    {30, 8, 8, 8, 8, CU_AD_FORMAT_BC7_UNORM_SRGB, 4},
    // 10-10-10-2（kind 31）
    {31, 10, 10, 10, 2, CU_AD_FORMAT_UNORM_INT_101010_2, 4},
};

// kind 0/1/2 的位数 → 驱动格式。
bool BasicKindFormat(int kind, int bits, CUarray_format* fmt) {
  switch (kind) {
    case 0:  // cudaChannelFormatKindSigned
      if (bits == 8) *fmt = CU_AD_FORMAT_SIGNED_INT8;
      else if (bits == 16) *fmt = CU_AD_FORMAT_SIGNED_INT16;
      else if (bits == 32) *fmt = CU_AD_FORMAT_SIGNED_INT32;
      else return false;
      return true;
    case 1:  // cudaChannelFormatKindUnsigned
      if (bits == 8) *fmt = CU_AD_FORMAT_UNSIGNED_INT8;
      else if (bits == 16) *fmt = CU_AD_FORMAT_UNSIGNED_INT16;
      else if (bits == 32) *fmt = CU_AD_FORMAT_UNSIGNED_INT32;
      else return false;
      return true;
    case 2:  // cudaChannelFormatKindFloat（实测：8 位 Float → 20）
      if (bits == 16) *fmt = CU_AD_FORMAT_HALF;
      else if (bits == 32) *fmt = CU_AD_FORMAT_FLOAT;
      else return false;
      return true;
    default:
      return false;
  }
}

// 正向映射：desc → (fmt, ch)。失败 → 官方语义是 20（cudaErrorInvalidChannelDescriptor）。
bool MapChannelDescToDriver(const cudaChannelFormatDesc& desc, CUarray_format* fmt,
                            unsigned* channels) {
  const int kind = static_cast<int>(desc.f);
  // kind 5..31：固定组合，逐字段相等才接受。
  if (kind >= 5 && kind <= 31) {
    for (const FixedFormatEntry& entry : kFixedFormats) {
      if (entry.kind != kind) {
        continue;
      }
      if (desc.x == entry.x && desc.y == entry.y && desc.z == entry.z && desc.w == entry.w) {
        *fmt = entry.fmt;
        *channels = entry.channels;
        return true;
      }
      return false;  // kind 命中但字段不符 → 20（实测：{16,0,0,0,5} → 20）
    }
    return false;
  }
  // kind 0/1/2：前缀通道 + 统一位数。
  if (kind < 0 || kind > 2) {
    return false;  // None(3) / NV12(4) / 越界 → 20（实测）
  }
  const int bits[4] = {desc.x, desc.y, desc.z, desc.w};
  unsigned count = 0;
  int bit_width = 0;
  for (int i = 0; i < 4; ++i) {
    if (bits[i] != 0) {
      if (i != static_cast<int>(count)) {
        return false;  // 前缀断裂（如 {8,0,8,0}）→ 20
      }
      if (bit_width == 0) {
        bit_width = bits[i];
      } else if (bits[i] != bit_width) {
        return false;  // 位数不一致（如 {8,16,0,0}）→ 20（实测）
      }
      ++count;
    }
  }
  if (count != 1 && count != 2 && count != 4) {
    return false;  // 3 通道 / 0 通道 → 20（实测 {8,8,8,0,1} → 20；{0,0,0,0,*} → 20）
  }
  if (!BasicKindFormat(kind, bit_width, fmt)) {
    return false;
  }
  *channels = count;
  return true;
}

// ════════════════════════════════════════════════════════════════════════════
// 映射表 ②：(CUarray_format, NumChannels) → cudaChannelFormatDesc（反向）
// ════════════════════════════════════════════════════════════════════════════
//
// 全部实测（docs/reports/surface/SA-0041.md §map-reverse）：官方
// cudaGetChannelDesc / cudaArrayGetInfo 的重建规则就是这张表。
// 查不到的组合（含 NV12 0xb0、垃圾句柄的 ch=0）→ 官方语义是 20。

struct ReverseFormatEntry {
  CUarray_format fmt;
  unsigned channels;
  int x, y, z, w;
  cudaChannelFormatKind kind;
};

const ReverseFormatEntry kReverseFormats[] = {
    // Unsigned 8/16/32（0x01/0x02/0x03）
    {CU_AD_FORMAT_UNSIGNED_INT8, 1, 8, 0, 0, 0, cudaChannelFormatKindUnsigned},
    {CU_AD_FORMAT_UNSIGNED_INT8, 2, 8, 8, 0, 0, cudaChannelFormatKindUnsigned},
    {CU_AD_FORMAT_UNSIGNED_INT8, 4, 8, 8, 8, 8, cudaChannelFormatKindUnsigned},
    {CU_AD_FORMAT_UNSIGNED_INT16, 1, 16, 0, 0, 0, cudaChannelFormatKindUnsigned},
    {CU_AD_FORMAT_UNSIGNED_INT16, 2, 16, 16, 0, 0, cudaChannelFormatKindUnsigned},
    {CU_AD_FORMAT_UNSIGNED_INT16, 4, 16, 16, 16, 16, cudaChannelFormatKindUnsigned},
    {CU_AD_FORMAT_UNSIGNED_INT32, 1, 32, 0, 0, 0, cudaChannelFormatKindUnsigned},
    {CU_AD_FORMAT_UNSIGNED_INT32, 2, 32, 32, 0, 0, cudaChannelFormatKindUnsigned},
    {CU_AD_FORMAT_UNSIGNED_INT32, 4, 32, 32, 32, 32, cudaChannelFormatKindUnsigned},
    // Signed 8/16/32（0x08/0x09/0x0a）
    {CU_AD_FORMAT_SIGNED_INT8, 1, 8, 0, 0, 0, cudaChannelFormatKindSigned},
    {CU_AD_FORMAT_SIGNED_INT8, 2, 8, 8, 0, 0, cudaChannelFormatKindSigned},
    {CU_AD_FORMAT_SIGNED_INT8, 4, 8, 8, 8, 8, cudaChannelFormatKindSigned},
    {CU_AD_FORMAT_SIGNED_INT16, 1, 16, 0, 0, 0, cudaChannelFormatKindSigned},
    {CU_AD_FORMAT_SIGNED_INT16, 2, 16, 16, 0, 0, cudaChannelFormatKindSigned},
    {CU_AD_FORMAT_SIGNED_INT16, 4, 16, 16, 16, 16, cudaChannelFormatKindSigned},
    {CU_AD_FORMAT_SIGNED_INT32, 1, 32, 0, 0, 0, cudaChannelFormatKindSigned},
    {CU_AD_FORMAT_SIGNED_INT32, 2, 32, 32, 0, 0, cudaChannelFormatKindSigned},
    {CU_AD_FORMAT_SIGNED_INT32, 4, 32, 32, 32, 32, cudaChannelFormatKindSigned},
    // Float 16/32（0x10/0x20）
    {CU_AD_FORMAT_HALF, 1, 16, 0, 0, 0, cudaChannelFormatKindFloat},
    {CU_AD_FORMAT_HALF, 2, 16, 16, 0, 0, cudaChannelFormatKindFloat},
    {CU_AD_FORMAT_HALF, 4, 16, 16, 16, 16, cudaChannelFormatKindFloat},
    {CU_AD_FORMAT_FLOAT, 1, 32, 0, 0, 0, cudaChannelFormatKindFloat},
    {CU_AD_FORMAT_FLOAT, 2, 32, 32, 0, 0, cudaChannelFormatKindFloat},
    {CU_AD_FORMAT_FLOAT, 4, 32, 32, 32, 32, cudaChannelFormatKindFloat},
    // Normalized（0xc0..0xcb → kind 5..16）
    {CU_AD_FORMAT_UNORM_INT8X1, 1, 8, 0, 0, 0, cudaChannelFormatKindUnsignedNormalized8X1},
    {CU_AD_FORMAT_UNORM_INT8X2, 2, 8, 8, 0, 0, cudaChannelFormatKindUnsignedNormalized8X2},
    {CU_AD_FORMAT_UNORM_INT8X4, 4, 8, 8, 8, 8, cudaChannelFormatKindUnsignedNormalized8X4},
    {CU_AD_FORMAT_UNORM_INT16X1, 1, 16, 0, 0, 0, cudaChannelFormatKindUnsignedNormalized16X1},
    {CU_AD_FORMAT_UNORM_INT16X2, 2, 16, 16, 0, 0, cudaChannelFormatKindUnsignedNormalized16X2},
    {CU_AD_FORMAT_UNORM_INT16X4, 4, 16, 16, 16, 16, cudaChannelFormatKindUnsignedNormalized16X4},
    {CU_AD_FORMAT_SNORM_INT8X1, 1, 8, 0, 0, 0, cudaChannelFormatKindSignedNormalized8X1},
    {CU_AD_FORMAT_SNORM_INT8X2, 2, 8, 8, 0, 0, cudaChannelFormatKindSignedNormalized8X2},
    {CU_AD_FORMAT_SNORM_INT8X4, 4, 8, 8, 8, 8, cudaChannelFormatKindSignedNormalized8X4},
    {CU_AD_FORMAT_SNORM_INT16X1, 1, 16, 0, 0, 0, cudaChannelFormatKindSignedNormalized16X1},
    {CU_AD_FORMAT_SNORM_INT16X2, 2, 16, 16, 0, 0, cudaChannelFormatKindSignedNormalized16X2},
    {CU_AD_FORMAT_SNORM_INT16X4, 4, 16, 16, 16, 16, cudaChannelFormatKindSignedNormalized16X4},
    // 块压缩（0x91..0x9e → kind 17..30）
    {CU_AD_FORMAT_BC1_UNORM, 4, 8, 8, 8, 8, cudaChannelFormatKindUnsignedBlockCompressed1},
    {CU_AD_FORMAT_BC1_UNORM_SRGB, 4, 8, 8, 8, 8, cudaChannelFormatKindUnsignedBlockCompressed1SRGB},
    {CU_AD_FORMAT_BC2_UNORM, 4, 8, 8, 8, 8, cudaChannelFormatKindUnsignedBlockCompressed2},
    {CU_AD_FORMAT_BC2_UNORM_SRGB, 4, 8, 8, 8, 8, cudaChannelFormatKindUnsignedBlockCompressed2SRGB},
    {CU_AD_FORMAT_BC3_UNORM, 4, 8, 8, 8, 8, cudaChannelFormatKindUnsignedBlockCompressed3},
    {CU_AD_FORMAT_BC3_UNORM_SRGB, 4, 8, 8, 8, 8, cudaChannelFormatKindUnsignedBlockCompressed3SRGB},
    {CU_AD_FORMAT_BC4_UNORM, 1, 8, 0, 0, 0, cudaChannelFormatKindUnsignedBlockCompressed4},
    {CU_AD_FORMAT_BC4_SNORM, 1, 8, 0, 0, 0, cudaChannelFormatKindSignedBlockCompressed4},
    {CU_AD_FORMAT_BC5_UNORM, 2, 8, 8, 0, 0, cudaChannelFormatKindUnsignedBlockCompressed5},
    {CU_AD_FORMAT_BC5_SNORM, 2, 8, 8, 0, 0, cudaChannelFormatKindSignedBlockCompressed5},
    {CU_AD_FORMAT_BC6H_UF16, 3, 16, 16, 16, 0, cudaChannelFormatKindUnsignedBlockCompressed6H},
    {CU_AD_FORMAT_BC6H_SF16, 3, 16, 16, 16, 0, cudaChannelFormatKindSignedBlockCompressed6H},
    {CU_AD_FORMAT_BC7_UNORM, 4, 8, 8, 8, 8, cudaChannelFormatKindUnsignedBlockCompressed7},
    {CU_AD_FORMAT_BC7_UNORM_SRGB, 4, 8, 8, 8, 8, cudaChannelFormatKindUnsignedBlockCompressed7SRGB},
    // 10-10-10-2（0x50 → kind 31）
    {CU_AD_FORMAT_UNORM_INT_101010_2, 4, 10, 10, 10, 2, cudaChannelFormatKindUnsignedNormalized1010102},
};

// 反向映射：(fmt, ch) → desc。失败 → 官方语义是 20。
bool MapDriverToChannelDesc(CUarray_format fmt, unsigned channels, cudaChannelFormatDesc* out) {
  for (const ReverseFormatEntry& entry : kReverseFormats) {
    if (entry.fmt != fmt || entry.channels != channels) {
      continue;
    }
    out->x = entry.x;
    out->y = entry.y;
    out->z = entry.z;
    out->w = entry.w;
    out->f = entry.kind;
    return true;
  }
  return false;
}

// ════════════════════════════════════════════════════════════════════════════
// flags 的判定：**驱动就是裁判**（不自建表）
// ════════════════════════════════════════════════════════════════════════════
//
// 实测（Q/W/V 三组场景，见文件头 §2.2 与 docs/reports/surface/SA-0041.md）：
// 官方 runtime 对 flags 的裁决与驱动 cuArray3DCreate_v2 / cuMipmappedArrayCreate
// 的裁决在 385 个 (几何, flags) 组合上**逐点一致** → runtime 是把 flags 原样
// 交给驱动、由驱动裁决的。驱动的裁决又**不是**简单位掩码（0x42 拒 / 0x48 收、
// 0x1c0 拒 / 0x180 收、0x80000000 只收在部分几何…）—— 组合规则在驱动内部，
// 2^32 的空间自建表建不出来。
//
// → 实现策略：
//   * **desc 合法** → 真实创建调用原样透传 flags，驱动裁决（= 官方裁决）；
//   * **desc 非法 + 2D/mip API** → 官方是「flags 判定先于 desc 映射」（实测：
//     flags=1 + kind=99 → 1 不是 20）→ 用 **ProbeArrayFlags** 问驱动一次
//     （同几何 + 同 flags + SIGNED_INT8/1 通道的临时创建，成功立刻销毁）：
//     驱动拒绝 → 返回驱动的 rc；驱动接受 → 返回 20；
//   * **desc 非法 + 3D API** → 官方是「desc 映射先于 flags」（实测：
//     flags=8 + kind=99 → 20）→ 直接 20，不用探针。
//
// ⚠️ 探针的几何：宽度钳到 64、高度 0→0 / >0→64（实测裁决只认 height==0 与
//    >0 之分：h=16 与 h=64 的 31 个 flags 逐点一致），**深度按请求值**
//    （裁决依赖精确深度：0x4 只认 depth==6、0x48 只认 depth==0 等）。
// ⚠️ 探针假设裁决与格式/通道数无关（探针用 SIGNED_INT8/1 通道；官方在 desc
//    非法时同样还没映射格式，它的裁决也不可能依赖格式）→ 自洽。
// ⚠️ 已知边界：请求**深度巨大**时，探针可能混入越界/OOM 语义 —— 只发生在
//    「desc 非法 + flags≠0 + 深度巨大」的三重边缘输入上。
cudaError_t ProbeArrayFlags(const DriverApi& api, bool is_mip, size_t height, size_t depth,
                            unsigned num_levels, unsigned flags) {
  if (flags == 0) {
    return cudaSuccess;  // 实测：所有几何都接受 0
  }
  CUDA_ARRAY3D_DESCRIPTOR probe_desc = {};
  probe_desc.Width = 64;
  probe_desc.Height = (height == 0) ? 0 : 64;
  probe_desc.Depth = depth;
  probe_desc.Format = CU_AD_FORMAT_SIGNED_INT8;
  probe_desc.NumChannels = 1;
  probe_desc.Flags = flags;
  if (!is_mip) {
    CUarray handle = nullptr;
    const CUresult result = api.array3d_create(&handle, &probe_desc);
    if (result == CUDA_SUCCESS) {
      api.array_destroy(handle);
    }
    return ToCudaError(result);
  }
  CUmipmappedArray handle = nullptr;
  const CUresult result = api.mip_create(&handle, &probe_desc, num_levels);
  if (result == CUDA_SUCCESS) {
    api.mip_destroy(handle);
  }
  return ToCudaError(result);
}

// ── 观测钩子的计数 ──────────────────────────────────────────────────────────
std::atomic<uint64_t>& LocalCallCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

}  // namespace

namespace opencuda {
namespace cudart {

uint64_t ArrayObjectLocalCallCount() {
  return LocalCallCounter().load(std::memory_order_relaxed);
}

}  // namespace cudart
}  // namespace opencuda

// C 链接的观测钩子（与 runtime_memset_array.cc 的
// opencuda_cudart_memset_array_local_count 同一做法）—— 单元测试用 dlsym
// 取它来证明「走的是本地路径」。⚠️ 名字不以 cuda/cublas 开头 →
// gen_forwarders.py 的库前缀过滤不会把它当成 CUDA 符号。
extern "C" unsigned long long opencuda_cudart_array_object_local_count(void) {
  return opencuda::cudart::ArrayObjectLocalCallCount();
}

// ════════════════════════════════════════════════════════════════════════════
// 13 个公开入口
// ════════════════════════════════════════════════════════════════════════════
//
// ⚠️ **签名必须写在一行里**（gen_forwarders.py 的自动扫描要认出它是「已实现的
//   强定义」；块注释里也不要出现完整签名形态）。

// ── cudaMallocArray ──────────────────────────────────────────────────────────
//
// 顺序（实测）：出参 NULL(1) → width==0(1) → desc NULL(1) → flags(1) →
// desc 映射(20) → 驱动 cuArray3DCreate_v2。
// 1D（height==0）与 2D 都走 3D create（Height=0 / Depth=0，§1.3）。
extern "C" cudaError_t cudaMallocArray(cudaArray_t* array, const struct cudaChannelFormatDesc* desc, size_t width, size_t height, unsigned int flags) {
  OPENCUDA_RECORD_LOCAL(cudaMallocArray);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // ① 出参 NULL（实测：+width0 / +kind99 都是 1，无法也无需区分先后）
  if (array == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // ② width == 0（实测：先于 desc 格式校验 —— kind99+width0 → 1 不是 20）
  if (width == 0) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // ③ desc NULL
  if (desc == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // ④ desc → (fmt, ch)。⚠️ 官方是「flags 判定先于 desc 映射」（实测：
  //    flags=1 + kind=99 → 1 不是 20）→ 映射失败时先用驱动探针对 flags
  //    做裁决（ProbeArrayFlags），再决定返回驱动的 rc 还是 20。
  CUarray_format fmt = CU_AD_FORMAT_UNSIGNED_INT8;
  unsigned channels = 1;
  if (!MapChannelDescToDriver(*desc, &fmt, &channels)) {
    const cudaError_t flags_rc =
        ProbeArrayFlags(api, /*is_mip=*/false, height, /*depth=*/0, /*num_levels=*/0, flags);
    if (flags_rc != cudaSuccess) {
      return flags_rc;
    }
    OC_RETURN_ERR(cudaErrorInvalidChannelDescriptor);
  }
  // ⑤ 驱动创建（1D = Height 0, Depth 0；2D = Depth 0；flags 原样透传，
  //    由驱动裁决 —— 实测与官方裁决逐点一致，见文件头 §2.2）
  CUDA_ARRAY3D_DESCRIPTOR allocate = {};
  allocate.Width = width;
  allocate.Height = height;
  allocate.Depth = 0;
  allocate.Format = fmt;
  allocate.NumChannels = channels;
  allocate.Flags = flags;
  CUarray handle = nullptr;
  const CUresult result = api.array3d_create(&handle, &allocate);
  if (result != CUDA_SUCCESS) {
    return ToCudaError(result);
  }
  *array = reinterpret_cast<cudaArray_t>(handle);
  return cudaSuccess;
}

// ── cudaMalloc3DArray ────────────────────────────────────────────────────────
//
// 顺序（实测）：出参 NULL(1) → width==0(1) → height==0(1) → desc NULL(1) →
// desc 映射(20) → flags(1) → 驱动。
// ⚠️ 与 cudaMallocArray **相反**：这里 desc 格式校验在 flags 之前
// （实测 flags=8 + kind=99 → 20）。
// ⚠️ depth==0 合法（建出 2D 形态的 array，实测）；depth>1 + flags=0 官方
// **不补** LAYERED（§2.3）→ flags 原样透传。
extern "C" cudaError_t cudaMalloc3DArray(cudaArray_t* array, const struct cudaChannelFormatDesc* desc, struct cudaExtent extent, unsigned int flags) {
  OPENCUDA_RECORD_LOCAL(cudaMalloc3DArray);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (array == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (extent.width == 0) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (extent.height == 0) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (desc == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // ⚠️ 3D API 是「desc 映射先于 flags」（实测：flags=8 + kind=99 → 20 不是 1）
  // → 映射失败直接 20；映射成功则 flags 原样透传、由驱动裁决。
  CUarray_format fmt = CU_AD_FORMAT_UNSIGNED_INT8;
  unsigned channels = 1;
  if (!MapChannelDescToDriver(*desc, &fmt, &channels)) {
    OC_RETURN_ERR(cudaErrorInvalidChannelDescriptor);
  }
  CUDA_ARRAY3D_DESCRIPTOR allocate = {};
  allocate.Width = extent.width;
  allocate.Height = extent.height;
  allocate.Depth = extent.depth;
  allocate.Format = fmt;
  allocate.NumChannels = channels;
  allocate.Flags = flags;
  CUarray handle = nullptr;
  const CUresult result = api.array3d_create(&handle, &allocate);
  if (result != CUDA_SUCCESS) {
    return ToCudaError(result);
  }
  *array = reinterpret_cast<cudaArray_t>(handle);
  return cudaSuccess;
}

// ── cudaFreeArray ────────────────────────────────────────────────────────────
//
// NULL → **0**（实测，不是错误）。二次释放官方段错误（§2.8）→ 不防、不测。
extern "C" cudaError_t cudaFreeArray(cudaArray_t array) {
  OPENCUDA_RECORD_LOCAL(cudaFreeArray);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (array == nullptr) {
    return cudaSuccess;
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.array_destroy(reinterpret_cast<CUarray>(array)));
}

// ── cudaMallocMipmappedArray ─────────────────────────────────────────────────
//
// 顺序（实测）：出参 NULL(1) → width==0(1) → desc NULL(1) → flags(1) →
// desc 映射(20) → 驱动。
// ⚠️ height==0 合法（1D mip，实测）；numLevels 不做任何校验/裁剪（§2.4）；
// depth==0 时 flags 集合 {0,2,8,0xa}，depth>=1 时另有规则（§2.2）。
extern "C" cudaError_t cudaMallocMipmappedArray(cudaMipmappedArray_t* mipmappedArray, const struct cudaChannelFormatDesc* desc, struct cudaExtent extent, unsigned int numLevels, unsigned int flags) {
  OPENCUDA_RECORD_LOCAL(cudaMallocMipmappedArray);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (mipmappedArray == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (extent.width == 0) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (desc == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // ⚠️ 官方是「flags 判定先于 desc 映射」（实测：flags=1 + kind=99 → 1 不是 20）
  // → 映射失败时先用驱动探针裁决 flags，再决定返回驱动的 rc 还是 20。
  CUarray_format fmt = CU_AD_FORMAT_UNSIGNED_INT8;
  unsigned channels = 1;
  if (!MapChannelDescToDriver(*desc, &fmt, &channels)) {
    const cudaError_t flags_rc = ProbeArrayFlags(api, /*is_mip=*/true, extent.height,
                                                 extent.depth, numLevels, flags);
    if (flags_rc != cudaSuccess) {
      return flags_rc;
    }
    OC_RETURN_ERR(cudaErrorInvalidChannelDescriptor);
  }
  CUDA_ARRAY3D_DESCRIPTOR allocate = {};
  allocate.Width = extent.width;
  allocate.Height = extent.height;
  allocate.Depth = extent.depth;
  allocate.Format = fmt;
  allocate.NumChannels = channels;
  allocate.Flags = flags;
  CUmipmappedArray handle = nullptr;
  const CUresult result = api.mip_create(&handle, &allocate, numLevels);
  if (result != CUDA_SUCCESS) {
    return ToCudaError(result);
  }
  *mipmappedArray = reinterpret_cast<cudaMipmappedArray_t>(handle);
  return cudaSuccess;
}

// ── cudaFreeMipmappedArray ───────────────────────────────────────────────────
extern "C" cudaError_t cudaFreeMipmappedArray(cudaMipmappedArray_t mipmappedArray) {
  OPENCUDA_RECORD_LOCAL(cudaFreeMipmappedArray);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (mipmappedArray == nullptr) {
    return cudaSuccess;
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.mip_destroy(reinterpret_cast<CUmipmappedArray>(mipmappedArray)));
}

// ── cudaGetChannelDesc ───────────────────────────────────────────────────────
//
// 顺序（实测）：desc NULL(1) → array NULL(400) → 驱动 cuArrayGetDescriptor_v2
// → 反向映射失败(20，**不出参**)。
// ⚠️ 两个 NULL 同时 → 1（desc 先查）。
// ⚠️ mip 句柄混用 → 驱动回垃圾 (0x1, 0) → 表查不到 → 20（与官方一致，§2.7）。
extern "C" cudaError_t cudaGetChannelDesc(struct cudaChannelFormatDesc* desc, cudaArray_const_t array) {
  OPENCUDA_RECORD_LOCAL(cudaGetChannelDesc);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (desc == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (array == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidResourceHandle);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  CUDA_ARRAY_DESCRIPTOR descriptor = {};
  const CUresult result = api.array_get_descriptor(
      &descriptor, reinterpret_cast<CUarray>(const_cast<cudaArray*>(array)));
  if (result != CUDA_SUCCESS) {
    return ToCudaError(result);
  }
  cudaChannelFormatDesc mapped = {};
  if (!MapDriverToChannelDesc(descriptor.Format, descriptor.NumChannels, &mapped)) {
    OC_RETURN_ERR(cudaErrorInvalidChannelDescriptor);
  }
  *desc = mapped;
  return cudaSuccess;
}

// ── cudaArrayGetInfo ─────────────────────────────────────────────────────────
//
// 顺序（实测）：array NULL(400，**出参全部写 0**) → 驱动
// cuArray3DGetDescriptor_v2 → 反向映射失败(20，出参写
// {0,0,0,0,1}/{0,0,0}/0) → 成功写**非 NULL** 的出参。
// ⚠️ 出参为 NULL 的项**跳过不写**（实测：desc NULL 时 extent/flags 照常写）。
// ⚠️ extent 逐字段 = 驱动 {Width, Height, Depth}（1D → {W,0,0}，§2.5）。
extern "C" cudaError_t cudaArrayGetInfo(struct cudaChannelFormatDesc* desc, struct cudaExtent* extent, unsigned int* flags, cudaArray_t array) {
  OPENCUDA_RECORD_LOCAL(cudaArrayGetInfo);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (array == nullptr) {
    // 实测：官方把三个出参**全部写 0** 再返回 400。
    if (desc != nullptr) {
      *desc = cudaChannelFormatDesc{0, 0, 0, 0, cudaChannelFormatKindSigned};
    }
    if (extent != nullptr) {
      *extent = cudaExtent{0, 0, 0};
    }
    if (flags != nullptr) {
      *flags = 0;
    }
    OC_RETURN_ERR(cudaErrorInvalidResourceHandle);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  CUDA_ARRAY3D_DESCRIPTOR descriptor = {};
  const CUresult result =
      api.array3d_get_descriptor(&descriptor, reinterpret_cast<CUarray>(array));
  if (result != CUDA_SUCCESS) {
    return ToCudaError(result);
  }
  cudaChannelFormatDesc mapped = {};
  if (!MapDriverToChannelDesc(descriptor.Format, descriptor.NumChannels, &mapped)) {
    // 实测（mip 句柄混用）：官方写 {0,0,0,0,1} / {0,0,0} / 0 后返回 20。
    // flags 官方写的是栈垃圾（不可复现）→ 本实现写 0（§2.7）。
    if (desc != nullptr) {
      *desc = cudaChannelFormatDesc{0, 0, 0, 0, cudaChannelFormatKindUnsigned};
    }
    if (extent != nullptr) {
      *extent = cudaExtent{0, 0, 0};
    }
    if (flags != nullptr) {
      *flags = 0;
    }
    OC_RETURN_ERR(cudaErrorInvalidChannelDescriptor);
  }
  if (desc != nullptr) {
    *desc = mapped;
  }
  if (extent != nullptr) {
    extent->width = descriptor.Width;
    extent->height = descriptor.Height;
    extent->depth = descriptor.Depth;
  }
  if (flags != nullptr) {
    *flags = descriptor.Flags;
  }
  return cudaSuccess;
}

// ── cudaArrayGetPlane ────────────────────────────────────────────────────────
//
// 顺序（实测）：array NULL(400) → 出参 NULL(1) → 驱动 cuArrayGetPlane。
// ⚠️ 非 multiplanar array → 驱动回 1（实测与官方一致）。
// ⚠️ 本平台建不出 multiplanar array（NV12：runtime 回 20、驱动回 1）→
//    成功路径不可观测（§2.6 同款）。
extern "C" cudaError_t cudaArrayGetPlane(cudaArray_t* pPlaneArray, cudaArray_t hArray, unsigned int planeIdx) {
  OPENCUDA_RECORD_LOCAL(cudaArrayGetPlane);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (hArray == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidResourceHandle);
  }
  if (pPlaneArray == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  CUarray plane = nullptr;
  const CUresult result =
      api.array_get_plane(&plane, reinterpret_cast<CUarray>(hArray), planeIdx);
  if (result != CUDA_SUCCESS) {
    return ToCudaError(result);
  }
  *pPlaneArray = reinterpret_cast<cudaArray_t>(plane);
  return cudaSuccess;
}

// ── cudaArrayGetMemoryRequirements ───────────────────────────────────────────
//
// 顺序（实测）：**出参 NULL(1)** → array NULL(400) → 出参写 0 → 驱动。
// ⚠️ 本平台对任何 array / 任何 device 都回 1（§2.6）→ 成功路径不可观测；
//    失败时官方把出参写 0（实测）→ 本实现先写 0 再调驱动。
extern "C" cudaError_t cudaArrayGetMemoryRequirements(struct cudaArrayMemoryRequirements* memoryRequirements, cudaArray_t array, int device) {
  OPENCUDA_RECORD_LOCAL(cudaArrayGetMemoryRequirements);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (memoryRequirements == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (array == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidResourceHandle);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // 官方失败时出参为全 0（实测）→ 先写 0。
  std::memset(memoryRequirements, 0, sizeof(*memoryRequirements));
  CUDA_ARRAY_MEMORY_REQUIREMENTS driver_req = {};
  const CUresult result = api.array_get_memory_requirements(
      &driver_req, reinterpret_cast<CUarray>(array), static_cast<CUdevice>(device));
  if (result != CUDA_SUCCESS) {
    return ToCudaError(result);
  }
  memoryRequirements->size = driver_req.size;
  memoryRequirements->alignment = driver_req.alignment;
  return cudaSuccess;
}

// ── cudaArrayGetSparseProperties ─────────────────────────────────────────────
//
// 顺序（实测）：**出参 NULL(1)** → array NULL(400) → 出参写 0 → 驱动。
// ⚠️ 本平台对非 sparse array 回 1（驱动也 1，§2.6）。
extern "C" cudaError_t cudaArrayGetSparseProperties(struct cudaArraySparseProperties* sparseProperties, cudaArray_t array) {
  OPENCUDA_RECORD_LOCAL(cudaArrayGetSparseProperties);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (sparseProperties == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (array == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidResourceHandle);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  std::memset(sparseProperties, 0, sizeof(*sparseProperties));
  CUDA_ARRAY_SPARSE_PROPERTIES driver_props = {};
  const CUresult result =
      api.array_get_sparse_properties(&driver_props, reinterpret_cast<CUarray>(array));
  if (result != CUDA_SUCCESS) {
    return ToCudaError(result);
  }
  sparseProperties->tileExtent.width = driver_props.tileExtent.width;
  sparseProperties->tileExtent.height = driver_props.tileExtent.height;
  sparseProperties->tileExtent.depth = driver_props.tileExtent.depth;
  sparseProperties->miptailFirstLevel = driver_props.miptailFirstLevel;
  sparseProperties->miptailSize = driver_props.miptailSize;
  sparseProperties->flags = driver_props.flags;
  return cudaSuccess;
}

// ── cudaMipmappedArrayGetMemoryRequirements ──────────────────────────────────
//
// 顺序（实测）：**出参 NULL(1)** → mip NULL(400) → 出参写 0 → 驱动。
extern "C" cudaError_t cudaMipmappedArrayGetMemoryRequirements(struct cudaArrayMemoryRequirements* memoryRequirements, cudaMipmappedArray_t mipmap, int device) {
  OPENCUDA_RECORD_LOCAL(cudaMipmappedArrayGetMemoryRequirements);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (memoryRequirements == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (mipmap == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidResourceHandle);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  std::memset(memoryRequirements, 0, sizeof(*memoryRequirements));
  CUDA_ARRAY_MEMORY_REQUIREMENTS driver_req = {};
  const CUresult result = api.mip_get_memory_requirements(
      &driver_req, reinterpret_cast<CUmipmappedArray>(mipmap), static_cast<CUdevice>(device));
  if (result != CUDA_SUCCESS) {
    return ToCudaError(result);
  }
  memoryRequirements->size = driver_req.size;
  memoryRequirements->alignment = driver_req.alignment;
  return cudaSuccess;
}

// ── cudaMipmappedArrayGetSparseProperties ────────────────────────────────────
//
// 顺序（实测）：**出参 NULL(1)** → mip NULL(400) → 出参写 0 → 驱动。
extern "C" cudaError_t cudaMipmappedArrayGetSparseProperties(struct cudaArraySparseProperties* sparseProperties, cudaMipmappedArray_t mipmap) {
  OPENCUDA_RECORD_LOCAL(cudaMipmappedArrayGetSparseProperties);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (sparseProperties == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (mipmap == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidResourceHandle);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  std::memset(sparseProperties, 0, sizeof(*sparseProperties));
  CUDA_ARRAY_SPARSE_PROPERTIES driver_props = {};
  const CUresult result = api.mip_get_sparse_properties(
      &driver_props, reinterpret_cast<CUmipmappedArray>(mipmap));
  if (result != CUDA_SUCCESS) {
    return ToCudaError(result);
  }
  sparseProperties->tileExtent.width = driver_props.tileExtent.width;
  sparseProperties->tileExtent.height = driver_props.tileExtent.height;
  sparseProperties->tileExtent.depth = driver_props.tileExtent.depth;
  sparseProperties->miptailFirstLevel = driver_props.miptailFirstLevel;
  sparseProperties->miptailSize = driver_props.miptailSize;
  sparseProperties->flags = driver_props.flags;
  return cudaSuccess;
}

// ── cudaGetMipmappedArrayLevel ───────────────────────────────────────────────
//
// 顺序（实测）：**mip NULL(400)** → 出参 NULL(1) → 驱动
// cuMipmappedArrayGetLevel（越界 level → 驱动回 1，与官方一致）。
// ⚠️ 返回的 level array **不需要也不应该**单独释放 —— 实测对它调
// cudaFreeArray 不会拆掉整个 mipmap（后续 level 仍可访问）。
extern "C" cudaError_t cudaGetMipmappedArrayLevel(cudaArray_t* levelArray, cudaMipmappedArray_const_t mipmappedArray, unsigned int level) {
  OPENCUDA_RECORD_LOCAL(cudaGetMipmappedArrayLevel);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (mipmappedArray == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidResourceHandle);
  }
  if (levelArray == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  CUarray level_array = nullptr;
  CUmipmappedArray driver_mip = reinterpret_cast<CUmipmappedArray>(
      const_cast<cudaMipmappedArray*>(mipmappedArray));
  const CUresult result = api.mip_get_level(&level_array, driver_mip, level);
  if (result != CUDA_SUCCESS) {
    return ToCudaError(result);
  }
  *levelArray = reinterpret_cast<cudaArray_t>(level_array);
  return cudaSuccess;
}