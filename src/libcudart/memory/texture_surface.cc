// OpenCuda · libcudart · memory · 纹理/表面对象 + user objects + profiler（13 个符号）
//
// 任务：T-m7-texture-surface-userobj-profiler · SA-0060（阶段 2 批次 E7）
//
// 官方声明见 CUDA 13.0 的 `cuda_runtime_api.h` / `cuda_profiler_api.h`
// （只抄声明，不抄实现）。本文件**不复写**那 13 条原型（理由见 texture_surface.h）。
//
// ════════════════════════════════════════════════════════════════════════════
// 一、13 个符号各走哪条路（+ 为什么；完整实测表见 docs/reports/surface/SA-0060.md）
// ════════════════════════════════════════════════════════════════════════════
//
// | 符号 | 路线 | 驱动入口 |
// | --- | --- | --- |
// | cudaCreateTextureObject              | **自己拼**（逐字段转换 + 实测校验序） | cuTexObjectCreate |
// | cudaDestroyTextureObject             | 自研（驱动直通） | cuTexObjectDestroy |
// | cudaGetTextureObjectResourceDesc     | 自研（驱动直通 + 反向映射） | cuTexObjectGetResourceDesc |
// | cudaGetTextureObjectTextureDesc      | 自研（驱动直通 + flags 反折） | cuTexObjectGetTextureDesc |
// | cudaGetTextureObjectResourceViewDesc | 自研（驱动直通 + 实测特例） | cuTexObjectGetResourceViewDesc |
// | cudaCreateSurfaceObject              | **自己拼**（逐字段转换 + 实测校验序） | cuSurfObjectCreate |
// | cudaDestroySurfaceObject             | 自研（驱动直通） | cuSurfObjectDestroy |
// | cudaGetSurfaceObjectResourceDesc     | 自研（驱动直通 + 反向映射） | cuSurfObjectGetResourceDesc |
// | cudaUserObjectCreate                 | 自研（纯直通；校验全在驱动） | cuUserObjectCreate |
// | cudaUserObjectRelease                | 自研（纯直通） | cuUserObjectRelease |
// | cudaUserObjectRetain                 | 自研（纯直通） | cuUserObjectRetain |
// | cudaProfilerStart                    | 自研（直通 + EnsureDriverInitialized） | cuProfilerStart |
// | cudaProfilerStop                     | 自研（直通 + EnsureDriverInitialized） | cuProfilerStop |
//
// **13 个全部自研，0 个转发。**
//
// ── 1.1 驱动导出表（nm -D 于 /usr/lib/wsl/lib/libcuda.so.1，2026-12-05）──────
//
//   cuTexObjectCreate / cuTexObjectDestroy / cuTexObjectGetResourceDesc /
//   cuTexObjectGetTextureDesc / cuTexObjectGetResourceViewDesc —— 全部**无**
//   版本后缀（与 cuArray* 家族不同，没有 _v2）。
//   cuSurfObjectCreate / cuSurfObjectDestroy / cuSurfObjectGetResourceDesc —— 无后缀。
//   cuUserObjectCreate / cuUserObjectRetain / cuUserObjectRelease —— 无后缀。
//   cuProfilerStart / cuProfilerStop —— 无后缀。
//   ⚠️ 任务书猜「profiler 在 libcupti」——**不成立**：libcupti 里只有
//   `cuptiProfiler*`（另一族）；`cuProfilerStart/Stop` 就在 libcuda.so.1。
//
// ── 1.2 句柄互通（实测）──────────────────────────────────────────────────────
//
// cudaTextureObject_t / cudaSurfaceObject_t / CUtexObject / CUsurfObject 都是
// **u64 小整数**（实测 create 回 0x1/0x2 这样的序号），运行时与驱动共用同一张
// 句柄表：驱动建的句柄官方能读能毁（interop_drv_create），官方建的句柄驱动
// 能读能毁（interop_rt_create_drv_read），rc 全 0。user object 句柄是
// `struct CUuserObject_st *`（runtime 与驱动同一指针类型），双向互通实测 rc 全 0。
// → 句柄一律**直接 cast**，不做任何包装。
//
// ── 1.3 runtime 与驱动的 desc 布局**不同**（必须逐字段转换）─────────────────
//
//   cudaResourceDesc（144B，含 reserved[32]）vs CUDA_RESOURCE_DESC（144B）：
//     linear/pitch2D 的通道描述符在 runtime 侧是 cudaChannelFormatDesc
//     {x,y,z,w,f}，驱动侧是 (CUarray_format, numChannels) —— 与 cudaMallocArray
//     同一对概念 → 复用 SA-0048 的结构表（本文件自带一份，见 §三）。
//   cudaTextureDesc（72B）    vs  CUDA_TEXTURE_DESC（104B）：
//     runtime 的 readMode/sRGB/normalizedCoords/disableTrilinear/seamless
//     五个字段折进驱动的 flags 位（实测映射，probe tex_toggle_* 系列）：
//       readMode==ElementType(0)      → CU_TRSF_READ_AS_INTEGER (0x01)
//       normalizedCoords != 0         → CU_TRSF_NORMALIZED_COORDINATES (0x02)
//       sRGB != 0                     → CU_TRSF_SRGB (0x10)
//       disableTrilinearOptimization!=0 → CU_TRSF_DISABLE_TRILINEAR_OPTIMIZATION (0x20)
//       seamlessCubemap != 0          → CU_TRSF_SEAMLESS_CUBEMAP (0x40)
//     （非 1 值实测：2 / -1 都按「非零 = true」；readMode 按 ==0 判位。）
//     borderColor：**驱动不存**（border_owner 实测：驱动建时给 border →
//     驱动读回全 0）→ 正反映射都原样透传（结果恒 0）。
//   cudaResourceViewDesc（112B）与 CUDA_RESOURCE_VIEW_DESC（112B）**布局相同**
//     （字段逐一对应，枚举值 0x00..0x22 逐一相同）→ 仍逐字段拷 + **reserved
//     清零**（实测：runtime 收垃圾 reserved（rc=0）而驱动拒（rc=1）→ 官方
//     必是把 reserved 清了再给驱动；view_reserved case）。
//
// ── 1.4 官方对 resource flags / view 的「裁判」分工（实测）───────────────────
//
//   * resDesc.flags：官方**丢弃**（create 收 flags=1 → rc=0；驱动收 flags=1
//     → rc=1；读回 flags=0）→ 本实现一律给驱动 **0**。
//   * view 的取舍（format 合法性 / w,h 是否匹配资源 / mip 层范围 / reserved）：
//     **驱动就是裁判** —— 全部 view case（含垃圾 reserved 除外）runtime 与
//     驱动的 rc 逐点一致（view_2d_whd 0/0 · view_2d_no_fmt 1/1 · view_layered
//     1/1 · view_cubemap 1/1 · view_mismatch 1/1 · mip_whd 1/1 · mip_lvl0 1/1
//     · mip_view_fmt 1/1 · viewfmt23 1/1）→ 本实现只清 reserved，其余原样透传。
//
// ── 1.5 linear/pitch2D 的格式表 = array 表；26/27 是统一的「格式类 × readMode」
//     规则（实测 44 点全拟合，probe8..13）────────────────────────────────────
//
//   **结构规则**与 cudaMallocArray 完全一致（SA-0048 的表）：基础 kind 0/1/2 要
//   「前缀通道 + 统一位数 + 个数 ∈ {1,2,4}」（Float 只有 16/32）；kind 5..31
//   是固定组合、逐字段相等。结构非法 → **20**（cudaErrorInvalidChannelDescriptor；
//   实测 linear_desc99 / linear_3ch / lf_kind8 错字段 / kind3 / kind4 /
//   kind2_8 全 20）。
//
//   **格式类 × readMode 规则**（CheckN/X/F，与 filterMode 的关系只有 CheckF
//   限定 Linear）：资源的格式类（array/mip 资源问驱动查格式；linear/pitch2D
//   资源从 desc 映射出的 kind 得）× pTexDesc->readMode：
//
//     | 类 | rm==0 (Element)      | rm==1 (NormFloat) | rm 其它 |
//     | --- | -------------------- | ----------------- | ------- |
//     | INT (kind 0/1)        | filter==Linear → 26 | 0                 | 0       |
//     | NORM (kind 5..30)     | 27                  | 0                 | 27      |
//     | FLOAT_LIKE (kind 2/31)| 0                   | 27                | 0       |
//
//   26 = cudaErrorInvalidFilterSetting · 27 = cudaErrorInvalidNormSetting。
//   实测代表点：u8+i8+u16+u32 × Linear × rm0 → 26（array/linear/mip/cubemap/
//   pitch2D 全测）；norm8/norm16x1/norm16x4/bc1 × rm0/rm2 → 27（**Point 下同样**，
//   p12_arr_norm8_point_rm0）；f32/half/k31 × rm1 → 27（**Point 下同样**，
//   p13_f32_point_rm1）；rm1 救活 INT/NORM（→ 0 或驱动裁决）；rm2 不救 INT
//   （fn_u8_readmode2_linear → 0）但救不了 NORM（fn_norm8_readmode2 → 27）。
//   ⚠️ 线性资源 + NORM 类 + rm==1：CheckN 不触发 → 透传 → **驱动拒** → 1
//   （ln_lin_norm8_rm1_linear / p12_lin_norm8_point_rm1）。
//   ⚠️ **surface 没有这套规则**（无 texDesc）→ 只做结构映射，其余驱动裁决
//   （实测 surf_linear_kind5 → 1）。
//
// ── 1.6 校验顺序（逐符号实测；「两个参数同时非法」的组合见 §二）─────────────
//
//   cudaCreateTextureObject：
//     ① pResDesc NULL(1) → ② pTexDesc NULL(400) → ③ 驱动初始化 →
//     ④ resType 分派：非法(1) / ARRAY 句柄 NULL(400) / MIPMAPPED 句柄 NULL(400)
//        （并查资源格式）/ LINEAR·PITCH2D：desc 结构映射(20) → devPtr NULL(1) →
//     ⑤ 格式类 × readMode 规则(27/27/26，§1.5) →
//     ⑥ filterMode∉0..1(1) → ⑦ addressMode[i]∉0..3(1)（readMode/aniso/sRGB 等
//        **不校验**，实测 readMode=2 与 aniso=0 都收）→
//     ⑧ pTexObject NULL(1) → ⑨ 转换 + 驱动。
//     ⚠️ ⑤ 在 ⑥⑦⑧ 之前（ord_addr4_linear → 26、ord_outnull_linear → 26、
//        ord_lin99_linear → 20、ord_filter2_linear → 1）；② 在 ④ 之前
//        （restype4+texDescNull → 400）。
//   cudaCreateSurfaceObject：
//     ① pSurfObject NULL(1) → ② pResDesc NULL(1) → ③ resType 分派（同 texture，
//        但**无** ⑤ 规则与格式查询）→ ④ 转换 + 驱动。
//     ⚠️ 与 texture **相反**：out NULL 在资源校验**之前**（实测
//        arrayNull+outNull → 1，而 texture 同组合 → 400）。
//   cudaGetTextureObjectResourceDesc：出参 NULL(1) → 驱动（句柄 0 → 驱动 1）。
//   cudaGetTextureObjectTextureDesc：**出参 NULL(400)** → 驱动（句柄 0 → 驱动 1）。
//   cudaGetTextureObjectResourceViewDesc：**句柄 0(1) → 出参 NULL(0！实测，
//        不写出参不调驱动)** → 驱动。
//   cudaGetSurfaceObjectResourceDesc：**出参 NULL(101 = cudaErrorInvalidDevice，
//        实测)** → 驱动（句柄 0 → 驱动 1）。
//   四个 Get 系失败时**都不写出参**（实测哨兵原样保留）→ 本实现只在成功时写。
//   destroy 系：句柄 0 → 驱动回 0（实测 no-op 成功）→ 直通。
//   user objects / profiler：校验全在驱动（user objects 逐点同码实测）→ 直通。
//
// ── 1.7 官方不可复现的读回（记录，不复现）──────────────────────────────────
//
//   * cudaGetTextureObjectTextureDesc 的 **borderColor**：官方读回在多次实测中
//     时而全 0、时而栈垃圾（1.4e-45 / 9.5e12 等，随几何/运行变化）→ 不可复现。
//     驱动侧恒 0（驱动不存 border）→ 本实现返回驱动值（恒 0）。
//   * cudaGetTextureObjectResourceViewDesc 对**没建过 view 的对象**：官方读回
//     format/尺寸是栈垃圾或 0（两次实测不同）→ 不可复现。驱动恒 0 → 本实现
//     返回驱动值（全 0）。与 SA-0048 对「flags 栈垃圾」的处理同一先例。
//
// ════════════════════════════════════════════════════════════════════════════
// 二、错误码映射
// ════════════════════════════════════════════════════════════════════════════
//
// 驱动的 CUresult 与 runtime 的 cudaError_t 数值逐个相同（SA-0040 已证，
// 本文件复用同一组断言）。**三个 runtime 专属码由我们自己产生**（驱动里没有
// 对应物或裁决不同）：
//   20  = cudaErrorInvalidChannelDescriptor   ← linear/pitch2D desc 结构非法
//   27  = cudaErrorInvalidNormSetting         ← linear/pitch2D 的 Normalized/BC
//   400 = cudaErrorInvalidResourceHandle      ← 句柄 NULL / texDesc NULL / GetTex 出参 NULL
//   101 = cudaErrorInvalidDevice              ← GetSurfRes 出参 NULL（实测官方如此）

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
#include "libcudart/memory/texture_surface.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

// ── 驱动 API 的函数指针类型（自己写，不依赖 cuda.h 的宏）──────────────────
using DriverTexObjectCreateFn =
    CUresult (*)(CUtexObject*, const CUDA_RESOURCE_DESC*, const CUDA_TEXTURE_DESC*,
                 const CUDA_RESOURCE_VIEW_DESC*);
using DriverTexObjectDestroyFn = CUresult (*)(CUtexObject);
using DriverTexObjectGetResourceDescFn = CUresult (*)(CUDA_RESOURCE_DESC*, CUtexObject);
using DriverTexObjectGetTextureDescFn = CUresult (*)(CUDA_TEXTURE_DESC*, CUtexObject);
using DriverTexObjectGetResourceViewDescFn = CUresult (*)(CUDA_RESOURCE_VIEW_DESC*, CUtexObject);
using DriverSurfObjectCreateFn = CUresult (*)(CUsurfObject*, const CUDA_RESOURCE_DESC*);
using DriverSurfObjectDestroyFn = CUresult (*)(CUsurfObject);
using DriverSurfObjectGetResourceDescFn = CUresult (*)(CUDA_RESOURCE_DESC*, CUsurfObject);
using DriverUserObjectCreateFn =
    CUresult (*)(CUuserObject*, void*, CUhostFn, unsigned int, unsigned int);
using DriverUserObjectRetainFn = CUresult (*)(CUuserObject, unsigned int);
using DriverUserObjectReleaseFn = CUresult (*)(CUuserObject, unsigned int);
using DriverProfilerFn = CUresult (*)(void);
// 查 array 格式用（「格式类 × readMode」规则需要知道资源的格式；array/mip 资源
// 的格式不在入参里 → 问驱动）。两个入口都无版本后缀之外的坑：
// cuArray3DGetDescriptor 有 _v2（必须用 _v2，SA-0040/0048 已证）；
// cuMipmappedArrayGetLevel 没有 _v2。
using DriverArray3DGetDescriptorFn = CUresult (*)(CUDA_ARRAY3D_DESCRIPTOR*, CUarray);
using DriverMipmappedArrayGetLevelFn = CUresult (*)(CUarray*, CUmipmappedArray, unsigned int);

struct DriverApi {
  DriverTexObjectCreateFn tex_create = nullptr;
  DriverTexObjectDestroyFn tex_destroy = nullptr;
  DriverTexObjectGetResourceDescFn tex_get_resource_desc = nullptr;
  DriverTexObjectGetTextureDescFn tex_get_texture_desc = nullptr;
  DriverTexObjectGetResourceViewDescFn tex_get_resource_view_desc = nullptr;
  DriverSurfObjectCreateFn surf_create = nullptr;
  DriverSurfObjectDestroyFn surf_destroy = nullptr;
  DriverSurfObjectGetResourceDescFn surf_get_resource_desc = nullptr;
  DriverUserObjectCreateFn user_object_create = nullptr;
  DriverUserObjectRetainFn user_object_retain = nullptr;
  DriverUserObjectReleaseFn user_object_release = nullptr;
  DriverProfilerFn profiler_start = nullptr;
  DriverProfilerFn profiler_stop = nullptr;
  DriverArray3DGetDescriptorFn array3d_get_descriptor = nullptr;
  DriverMipmappedArrayGetLevelFn mipmapped_get_level = nullptr;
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
// ⚠️ 全部入口**无版本后缀**（nm -D 逐个查过导出表，2026-12-05，见文件头 §1.1）。
const DriverApi& GetDriverApi() {
  static DriverApi api;
  static std::once_flag once;
  std::call_once(once, []() {
    void* handle = DriverHandle();
    if (handle == nullptr) {
      return;
    }
    api.tex_create =
        reinterpret_cast<DriverTexObjectCreateFn>(dlsym(handle, "cuTexObjectCreate"));
    api.tex_destroy =
        reinterpret_cast<DriverTexObjectDestroyFn>(dlsym(handle, "cuTexObjectDestroy"));
    api.tex_get_resource_desc = reinterpret_cast<DriverTexObjectGetResourceDescFn>(
        dlsym(handle, "cuTexObjectGetResourceDesc"));
    api.tex_get_texture_desc =
        reinterpret_cast<DriverTexObjectGetTextureDescFn>(dlsym(handle, "cuTexObjectGetTextureDesc"));
    api.tex_get_resource_view_desc = reinterpret_cast<DriverTexObjectGetResourceViewDescFn>(
        dlsym(handle, "cuTexObjectGetResourceViewDesc"));
    api.surf_create =
        reinterpret_cast<DriverSurfObjectCreateFn>(dlsym(handle, "cuSurfObjectCreate"));
    api.surf_destroy =
        reinterpret_cast<DriverSurfObjectDestroyFn>(dlsym(handle, "cuSurfObjectDestroy"));
    api.surf_get_resource_desc = reinterpret_cast<DriverSurfObjectGetResourceDescFn>(
        dlsym(handle, "cuSurfObjectGetResourceDesc"));
    api.user_object_create =
        reinterpret_cast<DriverUserObjectCreateFn>(dlsym(handle, "cuUserObjectCreate"));
    api.user_object_retain =
        reinterpret_cast<DriverUserObjectRetainFn>(dlsym(handle, "cuUserObjectRetain"));
    api.user_object_release =
        reinterpret_cast<DriverUserObjectReleaseFn>(dlsym(handle, "cuUserObjectRelease"));
    api.profiler_start = reinterpret_cast<DriverProfilerFn>(dlsym(handle, "cuProfilerStart"));
    api.profiler_stop = reinterpret_cast<DriverProfilerFn>(dlsym(handle, "cuProfilerStop"));
    // ⚠️ cuArray3DGetDescriptor 必须 _v2（v1 结构体字段类型不同；SA-0040/0048）；
    // cuMipmappedArrayGetLevel 无后缀（nm -D 逐个查过，2026-12-05）。
    api.array3d_get_descriptor = reinterpret_cast<DriverArray3DGetDescriptorFn>(
        dlsym(handle, "cuArray3DGetDescriptor_v2"));
    api.mipmapped_get_level = reinterpret_cast<DriverMipmappedArrayGetLevelFn>(
        dlsym(handle, "cuMipmappedArrayGetLevel"));
    api.ok = api.tex_create != nullptr && api.tex_destroy != nullptr &&
             api.tex_get_resource_desc != nullptr && api.tex_get_texture_desc != nullptr &&
             api.tex_get_resource_view_desc != nullptr && api.surf_create != nullptr &&
             api.surf_destroy != nullptr && api.surf_get_resource_desc != nullptr &&
             api.user_object_create != nullptr && api.user_object_retain != nullptr &&
             api.user_object_release != nullptr && api.profiler_start != nullptr &&
             api.profiler_stop != nullptr && api.array3d_get_descriptor != nullptr &&
             api.mipmapped_get_level != nullptr;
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
static_assert(static_cast<int>(cudaErrorInvalidFilterSetting) == 26,
              "cudaErrorInvalidFilterSetting 必须是 26（实测：INT 格式 + Element 读 + Linear 滤波）");
static_assert(static_cast<int>(cudaErrorInvalidNormSetting) == 27,
              "cudaErrorInvalidNormSetting 必须是 27（实测：格式类 × readMode 规则，SA-0060.md §1.5b）");
static_assert(static_cast<int>(cudaErrorInvalidResourceHandle) == 400,
              "cudaErrorInvalidResourceHandle 必须是 400（实测）");
static_assert(static_cast<int>(cudaErrorInvalidDevice) == 101,
              "cudaErrorInvalidDevice 必须是 101（实测：GetSurfRes 出参 NULL）");
static_assert(static_cast<int>(cudaErrorInvalidValue) == 1, "cudaErrorInvalidValue 必须是 1");

cudaError_t ToCudaError(CUresult result) {
  // [SA-0055/0054b] last-error 写点（S2：一切同步失败都写；S3：成功 no-op）。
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

// 句柄：runtime 与驱动同尺寸（u64 序号 / 同一指针类型；实测互通，§1.2）。
static_assert(sizeof(cudaTextureObject_t) == sizeof(CUtexObject),
              "cudaTextureObject_t 与 CUtexObject 必须同尺寸");
static_assert(sizeof(cudaSurfaceObject_t) == sizeof(CUsurfObject),
              "cudaSurfaceObject_t 与 CUsurfObject 必须同尺寸");
static_assert(sizeof(cudaUserObject_t) == sizeof(CUuserObject),
              "cudaUserObject_t 与 CUuserObject 必须同尺寸");
static_assert(sizeof(cudaHostFn_t) == sizeof(CUhostFn), "cudaHostFn_t 与 CUhostFn 必须同尺寸");

// cudaResourceDesc（driver_types.h:1569）：144 字节（联合体里有 reserved[32]
// = 128 字节 → 与 CUDA_RESOURCE_DESC 同尺寸，但**字段布局不同**）。
static_assert(sizeof(cudaResourceDesc) == 144, "cudaResourceDesc 必须是 144 字节");
static_assert(offsetof(cudaResourceDesc, resType) == 0, "resType 必须在偏移 0");
static_assert(offsetof(cudaResourceDesc, res) == 8, "res 联合体必须在偏移 8");
static_assert(offsetof(cudaResourceDesc, res.array.array) == 8, "res.array.array 必须在偏移 8");
static_assert(offsetof(cudaResourceDesc, res.mipmap.mipmap) == 8, "res.mipmap.mipmap 必须在偏移 8");
static_assert(offsetof(cudaResourceDesc, res.linear.devPtr) == 8, "res.linear.devPtr 必须在偏移 8");
static_assert(offsetof(cudaResourceDesc, res.linear.desc) == 16, "res.linear.desc 必须在偏移 16");
static_assert(offsetof(cudaResourceDesc, res.linear.sizeInBytes) == 40,
              "res.linear.sizeInBytes 必须在偏移 40");
static_assert(offsetof(cudaResourceDesc, res.pitch2D.devPtr) == 8,
              "res.pitch2D.devPtr 必须在偏移 8");
static_assert(offsetof(cudaResourceDesc, res.pitch2D.desc) == 16,
              "res.pitch2D.desc 必须在偏移 16");
static_assert(offsetof(cudaResourceDesc, res.pitch2D.width) == 40,
              "res.pitch2D.width 必须在偏移 40");
static_assert(offsetof(cudaResourceDesc, res.pitch2D.height) == 48,
              "res.pitch2D.height 必须在偏移 48");
static_assert(offsetof(cudaResourceDesc, res.pitch2D.pitchInBytes) == 56,
              "res.pitch2D.pitchInBytes 必须在偏移 56");
static_assert(offsetof(cudaResourceDesc, flags) == 136, "flags 必须在偏移 136");

// CUDA_RESOURCE_DESC（cuda.h:3480）：144 字节（与 runtime 侧**不同**，§1.3）。
static_assert(sizeof(CUDA_RESOURCE_DESC) == 144, "CUDA_RESOURCE_DESC 必须是 144 字节");
static_assert(offsetof(CUDA_RESOURCE_DESC, resType) == 0, "CUDA_RESOURCE_DESC.resType 必须在偏移 0");
static_assert(offsetof(CUDA_RESOURCE_DESC, res) == 8, "CUDA_RESOURCE_DESC.res 必须在偏移 8");
static_assert(offsetof(CUDA_RESOURCE_DESC, res.array.hArray) == 8, "hArray 必须在偏移 8");
static_assert(offsetof(CUDA_RESOURCE_DESC, res.mipmap.hMipmappedArray) == 8,
              "hMipmappedArray 必须在偏移 8");
static_assert(offsetof(CUDA_RESOURCE_DESC, res.linear.devPtr) == 8, "linear.devPtr 必须在偏移 8");
static_assert(offsetof(CUDA_RESOURCE_DESC, res.linear.format) == 16, "linear.format 必须在偏移 16");
static_assert(offsetof(CUDA_RESOURCE_DESC, res.linear.numChannels) == 20,
              "linear.numChannels 必须在偏移 20");
static_assert(offsetof(CUDA_RESOURCE_DESC, res.linear.sizeInBytes) == 24,
              "linear.sizeInBytes 必须在偏移 24");
static_assert(offsetof(CUDA_RESOURCE_DESC, res.pitch2D.devPtr) == 8, "pitch2D.devPtr 必须在偏移 8");
static_assert(offsetof(CUDA_RESOURCE_DESC, res.pitch2D.format) == 16, "pitch2D.format 必须在偏移 16");
static_assert(offsetof(CUDA_RESOURCE_DESC, res.pitch2D.numChannels) == 20,
              "pitch2D.numChannels 必须在偏移 20");
static_assert(offsetof(CUDA_RESOURCE_DESC, res.pitch2D.width) == 24, "pitch2D.width 必须在偏移 24");
static_assert(offsetof(CUDA_RESOURCE_DESC, res.pitch2D.height) == 32,
              "pitch2D.height 必须在偏移 32");
static_assert(offsetof(CUDA_RESOURCE_DESC, res.pitch2D.pitchInBytes) == 40,
              "pitch2D.pitchInBytes 必须在偏移 40");
static_assert(offsetof(CUDA_RESOURCE_DESC, flags) == 136, "CUDA_RESOURCE_DESC.flags 必须在偏移 136");

// cudaTextureDesc（texture_types.h:115）：72 字节。
static_assert(sizeof(cudaTextureDesc) == 72, "cudaTextureDesc 必须是 72 字节");
static_assert(offsetof(cudaTextureDesc, addressMode) == 0, "addressMode 必须在偏移 0");
static_assert(offsetof(cudaTextureDesc, filterMode) == 12, "filterMode 必须在偏移 12");
static_assert(offsetof(cudaTextureDesc, readMode) == 16, "readMode 必须在偏移 16");
static_assert(offsetof(cudaTextureDesc, sRGB) == 20, "sRGB 必须在偏移 20");
static_assert(offsetof(cudaTextureDesc, borderColor) == 24, "borderColor 必须在偏移 24");
static_assert(offsetof(cudaTextureDesc, normalizedCoords) == 40, "normalizedCoords 必须在偏移 40");
static_assert(offsetof(cudaTextureDesc, maxAnisotropy) == 44, "maxAnisotropy 必须在偏移 44");
static_assert(offsetof(cudaTextureDesc, mipmapFilterMode) == 48, "mipmapFilterMode 必须在偏移 48");
static_assert(offsetof(cudaTextureDesc, mipmapLevelBias) == 52, "mipmapLevelBias 必须在偏移 52");
static_assert(offsetof(cudaTextureDesc, minMipmapLevelClamp) == 56,
              "minMipmapLevelClamp 必须在偏移 56");
static_assert(offsetof(cudaTextureDesc, maxMipmapLevelClamp) == 60,
              "maxMipmapLevelClamp 必须在偏移 60");
static_assert(offsetof(cudaTextureDesc, disableTrilinearOptimization) == 64,
              "disableTrilinearOptimization 必须在偏移 64");
static_assert(offsetof(cudaTextureDesc, seamlessCubemap) == 68, "seamlessCubemap 必须在偏移 68");

// CUDA_TEXTURE_DESC（cuda.h:3517）：104 字节（与 runtime 侧**不同**，§1.3）。
static_assert(sizeof(CUDA_TEXTURE_DESC) == 104, "CUDA_TEXTURE_DESC 必须是 104 字节");
static_assert(offsetof(CUDA_TEXTURE_DESC, addressMode) == 0, "驱动 addressMode 必须在偏移 0");
static_assert(offsetof(CUDA_TEXTURE_DESC, filterMode) == 12, "驱动 filterMode 必须在偏移 12");
static_assert(offsetof(CUDA_TEXTURE_DESC, flags) == 16, "驱动 flags 必须在偏移 16");
static_assert(offsetof(CUDA_TEXTURE_DESC, maxAnisotropy) == 20, "驱动 maxAnisotropy 必须在偏移 20");
static_assert(offsetof(CUDA_TEXTURE_DESC, mipmapFilterMode) == 24,
              "驱动 mipmapFilterMode 必须在偏移 24");
static_assert(offsetof(CUDA_TEXTURE_DESC, mipmapLevelBias) == 28, "驱动 mipmapLevelBias 必须在偏移 28");
static_assert(offsetof(CUDA_TEXTURE_DESC, minMipmapLevelClamp) == 32,
              "驱动 minMipmapLevelClamp 必须在偏移 32");
static_assert(offsetof(CUDA_TEXTURE_DESC, maxMipmapLevelClamp) == 36,
              "驱动 maxMipmapLevelClamp 必须在偏移 36");
static_assert(offsetof(CUDA_TEXTURE_DESC, borderColor) == 40, "驱动 borderColor 必须在偏移 40");
static_assert(offsetof(CUDA_TEXTURE_DESC, reserved) == 56, "驱动 reserved 必须在偏移 56");

// cudaResourceViewDesc ↔ CUDA_RESOURCE_VIEW_DESC：布局**相同**（§1.3）。
static_assert(sizeof(cudaResourceViewDesc) == sizeof(CUDA_RESOURCE_VIEW_DESC),
              "cudaResourceViewDesc 与 CUDA_RESOURCE_VIEW_DESC 必须同尺寸");
static_assert(offsetof(cudaResourceViewDesc, format) == offsetof(CUDA_RESOURCE_VIEW_DESC, format),
              "format 偏移必须一致");
static_assert(offsetof(cudaResourceViewDesc, width) == offsetof(CUDA_RESOURCE_VIEW_DESC, width),
              "width 偏移必须一致");
static_assert(offsetof(cudaResourceViewDesc, height) == offsetof(CUDA_RESOURCE_VIEW_DESC, height),
              "height 偏移必须一致");
static_assert(offsetof(cudaResourceViewDesc, depth) == offsetof(CUDA_RESOURCE_VIEW_DESC, depth),
              "depth 偏移必须一致");
static_assert(offsetof(cudaResourceViewDesc, firstMipmapLevel) ==
                  offsetof(CUDA_RESOURCE_VIEW_DESC, firstMipmapLevel),
              "firstMipmapLevel 偏移必须一致");
static_assert(offsetof(cudaResourceViewDesc, lastMipmapLevel) ==
                  offsetof(CUDA_RESOURCE_VIEW_DESC, lastMipmapLevel),
              "lastMipmapLevel 偏移必须一致");
static_assert(offsetof(cudaResourceViewDesc, firstLayer) ==
                  offsetof(CUDA_RESOURCE_VIEW_DESC, firstLayer),
              "firstLayer 偏移必须一致");
static_assert(offsetof(cudaResourceViewDesc, lastLayer) ==
                  offsetof(CUDA_RESOURCE_VIEW_DESC, lastLayer),
              "lastLayer 偏移必须一致");
static_assert(offsetof(cudaResourceViewDesc, reserved) ==
                  offsetof(CUDA_RESOURCE_VIEW_DESC, reserved),
              "reserved 偏移必须一致");

// 枚举值：resource type / view format / address mode / filter mode / read mode
// 两侧逐一相同（实测 + 头文件逐值比对）。
static_assert(static_cast<int>(cudaResourceTypeArray) == static_cast<int>(CU_RESOURCE_TYPE_ARRAY),
              "cudaResourceTypeArray 必须等于 CU_RESOURCE_TYPE_ARRAY");
static_assert(static_cast<int>(cudaResourceTypeMipmappedArray) ==
                  static_cast<int>(CU_RESOURCE_TYPE_MIPMAPPED_ARRAY),
              "cudaResourceTypeMipmappedArray 必须等于 CU_RESOURCE_TYPE_MIPMAPPED_ARRAY");
static_assert(static_cast<int>(cudaResourceTypeLinear) == static_cast<int>(CU_RESOURCE_TYPE_LINEAR),
              "cudaResourceTypeLinear 必须等于 CU_RESOURCE_TYPE_LINEAR");
static_assert(static_cast<int>(cudaResourceTypePitch2D) == static_cast<int>(CU_RESOURCE_TYPE_PITCH2D),
              "cudaResourceTypePitch2D 必须等于 CU_RESOURCE_TYPE_PITCH2D");

static_assert(static_cast<int>(cudaResViewFormatNone) == static_cast<int>(CU_RES_VIEW_FORMAT_NONE),
              "cudaResViewFormatNone 必须等于 CU_RES_VIEW_FORMAT_NONE");
static_assert(static_cast<int>(cudaResViewFormatUnsignedChar1) ==
                  static_cast<int>(CU_RES_VIEW_FORMAT_UINT_1X8),
              "cudaResViewFormatUnsignedChar1 必须等于 CU_RES_VIEW_FORMAT_UINT_1X8");
static_assert(static_cast<int>(cudaResViewFormatUnsignedChar2) ==
                  static_cast<int>(CU_RES_VIEW_FORMAT_UINT_2X8),
              "cudaResViewFormatUnsignedChar2 必须等于 CU_RES_VIEW_FORMAT_UINT_2X8");
static_assert(static_cast<int>(cudaResViewFormatUnsignedChar4) ==
                  static_cast<int>(CU_RES_VIEW_FORMAT_UINT_4X8),
              "cudaResViewFormatUnsignedChar4 必须等于 CU_RES_VIEW_FORMAT_UINT_4X8");
static_assert(static_cast<int>(cudaResViewFormatFloat1) ==
                  static_cast<int>(CU_RES_VIEW_FORMAT_FLOAT_1X32),
              "cudaResViewFormatFloat1 必须等于 CU_RES_VIEW_FORMAT_FLOAT_1X32");
static_assert(static_cast<int>(cudaResViewFormatFloat4) ==
                  static_cast<int>(CU_RES_VIEW_FORMAT_FLOAT_4X32),
              "cudaResViewFormatFloat4 必须等于 CU_RES_VIEW_FORMAT_FLOAT_4X32");
static_assert(static_cast<int>(cudaResViewFormatUnsignedBlockCompressed7) ==
                  static_cast<int>(CU_RES_VIEW_FORMAT_UNSIGNED_BC7),
              "cudaResViewFormatUnsignedBlockCompressed7 必须等于 CU_RES_VIEW_FORMAT_UNSIGNED_BC7");

static_assert(static_cast<int>(cudaAddressModeWrap) == static_cast<int>(CU_TR_ADDRESS_MODE_WRAP),
              "cudaAddressModeWrap 必须等于 CU_TR_ADDRESS_MODE_WRAP");
static_assert(static_cast<int>(cudaAddressModeClamp) == static_cast<int>(CU_TR_ADDRESS_MODE_CLAMP),
              "cudaAddressModeClamp 必须等于 CU_TR_ADDRESS_MODE_CLAMP");
static_assert(static_cast<int>(cudaAddressModeMirror) == static_cast<int>(CU_TR_ADDRESS_MODE_MIRROR),
              "cudaAddressModeMirror 必须等于 CU_TR_ADDRESS_MODE_MIRROR");
static_assert(static_cast<int>(cudaAddressModeBorder) == static_cast<int>(CU_TR_ADDRESS_MODE_BORDER),
              "cudaAddressModeBorder 必须等于 CU_TR_ADDRESS_MODE_BORDER");

static_assert(static_cast<int>(cudaFilterModePoint) == static_cast<int>(CU_TR_FILTER_MODE_POINT),
              "cudaFilterModePoint 必须等于 CU_TR_FILTER_MODE_POINT");
static_assert(static_cast<int>(cudaFilterModeLinear) == static_cast<int>(CU_TR_FILTER_MODE_LINEAR),
              "cudaFilterModeLinear 必须等于 CU_TR_FILTER_MODE_LINEAR");

static_assert(static_cast<int>(cudaReadModeElementType) == 0, "cudaReadModeElementType 必须是 0");
static_assert(static_cast<int>(cudaReadModeNormalizedFloat) == 1,
              "cudaReadModeNormalizedFloat 必须是 1");

// 驱动 flags 位（cuda.h:4873-4897 的 #define；实测映射见 §1.3）。
static_assert(CU_TRSF_READ_AS_INTEGER == 0x01, "CU_TRSF_READ_AS_INTEGER 必须是 0x01");
static_assert(CU_TRSF_NORMALIZED_COORDINATES == 0x02, "CU_TRSF_NORMALIZED_COORDINATES 必须是 0x02");
static_assert(CU_TRSF_SRGB == 0x10, "CU_TRSF_SRGB 必须是 0x10");
static_assert(CU_TRSF_DISABLE_TRILINEAR_OPTIMIZATION == 0x20,
              "CU_TRSF_DISABLE_TRILINEAR_OPTIMIZATION 必须是 0x20");
static_assert(CU_TRSF_SEAMLESS_CUBEMAP == 0x40, "CU_TRSF_SEAMLESS_CUBEMAP 必须是 0x40");

// user object flags：两侧同值。
static_assert(static_cast<int>(cudaUserObjectNoDestructorSync) ==
                  static_cast<int>(CU_USER_OBJECT_NO_DESTRUCTOR_SYNC),
              "cudaUserObjectNoDestructorSync 必须等于 CU_USER_OBJECT_NO_DESTRUCTOR_SYNC");
static_assert(static_cast<int>(cudaUserObjectNoDestructorSync) == 1,
              "cudaUserObjectNoDestructorSync 必须是 1");

// 通道格式（与 array_object.cc 同一组；linear/pitch2D 映射要用）。
static_assert(static_cast<int>(cudaChannelFormatKindSigned) == 0, "Signed 必须是 0");
static_assert(static_cast<int>(cudaChannelFormatKindUnsigned) == 1, "Unsigned 必须是 1");
static_assert(static_cast<int>(cudaChannelFormatKindFloat) == 2, "Float 必须是 2");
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

// ════════════════════════════════════════════════════════════════════════════
// 映射表 ①：cudaChannelFormatDesc → (CUarray_format, NumChannels)
//            （linear / pitch2D 资源专用；= array 表 + 纹理 27 规则，§1.5）
// ════════════════════════════════════════════════════════════════════════════
//
// 结构部分与 array_object.cc 的 kFixedFormats / BasicKindFormat **同一套规则**
// （SA-0048 实测）；本文件自带一份（白名单不含那个文件，不能共享代码）。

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
    case 2:  // cudaChannelFormatKindFloat（8 位 Float 不存在 → false，SA-0048 实测）
      if (bits == 16) *fmt = CU_AD_FORMAT_HALF;
      else if (bits == 32) *fmt = CU_AD_FORMAT_FLOAT;
      else return false;
      return true;
    default:
      return false;
  }
}

// 结构映射（与 cudaMallocArray 同规则）：成功 → true + (fmt, ch)；失败 → false。
bool MapChannelDescStructural(const cudaChannelFormatDesc& desc, CUarray_format* fmt,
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
      return false;  // kind 命中但字段不符 → 结构非法（实测 lf_kind8 错字段 → 20）
    }
    return false;
  }
  // kind 0/1/2：前缀通道 + 统一位数。
  if (kind < 0 || kind > 2) {
    return false;  // None(3) / NV12(4) / 越界 → 结构非法（实测 kind3/kind4 → 20）
  }
  const int bits[4] = {desc.x, desc.y, desc.z, desc.w};
  unsigned count = 0;
  int bit_width = 0;
  for (int i = 0; i < 4; ++i) {
    if (bits[i] != 0) {
      if (i != static_cast<int>(count)) {
        return false;  // 前缀断裂
      }
      if (bit_width == 0) {
        bit_width = bits[i];
      } else if (bits[i] != bit_width) {
        return false;  // 位数不一致
      }
      ++count;
    }
  }
  if (count != 1 && count != 2 && count != 4) {
    return false;  // 3 通道 / 0 通道（实测 linear_3ch → 20）
  }
  if (!BasicKindFormat(kind, bit_width, fmt)) {
    return false;
  }
  *channels = count;
  return true;
}

// 纹理/表面专用：linear / pitch2D 的 desc → (fmt, ch)。
//   * 结构非法 → *err = 20（与 cudaMallocArray 同一张结构表）。
//   ⚠️ Normalized/BC 的 27 **不在这里**判 —— 它是统一的「格式类 × readMode」
//   规则（见下面的 CheckN/X/F），array 资源（格式从 array 查）与 linear/pitch2D
//   资源（格式从 desc 来）走同一条规则（实测 44 点全拟合，SA-0060.md §1.5b）。
bool MapLinearDescForTexture(const cudaChannelFormatDesc& desc,
                             CUarray_format* fmt, unsigned* channels, cudaError_t* err) {
  if (!MapChannelDescStructural(desc, fmt, channels)) {
    *err = cudaErrorInvalidChannelDescriptor;  // 20
    return false;
  }
  *err = cudaSuccess;
  return true;
}

// ── 「格式类 × readMode」规则（CheckN / CheckX / CheckF，实测 44 点全拟合）──
//
// 资源的格式类（array/mip 资源：驱动查 array 描述符；linear/pitch2D：desc 映射
// 出的 kind）× pTexDesc->readMode：
//
//   | 类 | rm==0 (Element)      | rm==1 (NormFloat)   | rm 其它 |
//   | --- | -------------------- | ------------------- | ------- |
//   | INT (kind 0/1)   | filter==Linear → 26  | 0                   | 0       |
//   | NORM (kind 5..30)| 27                   | 0                   | 27      |
//   | FLOAT (kind 2/31)| 0                    | 27                  | 0       |
//
//   * CheckN（→ 27 cudaErrorInvalidNormSetting）：NORM 类且 rm != 1；
//   * CheckX（→ 27）：FLOAT 类且 rm == 1；
//   * CheckF（→ 26 cudaErrorInvalidFilterSetting）：INT 类且 rm == 0 且
//     filterMode == Linear。
//   三条与 filterMode 的关系只有 CheckF 一条限定 Linear（实测：N/X 在 Point 下
//   同样触发 —— p12_arr_norm8_point_rm0 → 27、p13_f32_point_rm1 → 27）。
//   线性资源 + NORM 类 + rm==1：N 不触发 → 透传 → **驱动拒**（0xc0 等格式驱动
//   不收 linear 资源）→ 1（实测 ln_lin_norm8_rm1_linear / p12_lin_norm8_point_rm1）。
//
// 校验位置（实测顺序）：资源分派（20/400/1）**之后**、filterMode/addressMode
// 字段校验（1）**之前**、出参 NULL（1）**之前**（实测 ord_addr4_linear → 26、
// ord_outnull_linear → 26、ord_lin99_linear → 20）。
enum FormatClass {
  kFormatUnknown = 0,  // 表外格式 → 不做 N/X/F 检查（透传驱动；实测未覆盖）
  kFormatInt,          // kind 0/1（有符号/无符号 8/16/32）
  kFormatNorm,         // kind 5..30（Normalized 8/16 + 块压缩）
  kFormatFloatLike,    // kind 2（Float 16/32）+ kind 31（1010102）
};

// 驱动格式 → 类（值域逐个对过 cuda.h 的 CUarray_format 枚举与 SA-0048 的两张表）。
FormatClass ClassifyDriverFormat(CUarray_format fmt) {
  const int v = static_cast<int>(fmt);
  // INT：无符号/有符号 8/16/32。
  if (v == 0x01 || v == 0x02 || v == 0x03 || v == 0x08 || v == 0x09 || v == 0x0a) {
    return kFormatInt;
  }
  // FLOAT_LIKE：HALF / FLOAT / 1010102。
  if (v == 0x10 || v == 0x20 || v == 0x50) {
    return kFormatFloatLike;
  }
  // NORM：Normalized 8x1..16x4（0xc0..0xcb 连续 12 个）+ BC1..BC7sRGB
  // （0x91..0x9e 连续 14 个）。
  if ((v >= 0xc0 && v <= 0xcb) || (v >= 0x91 && v <= 0x9e)) {
    return kFormatNorm;
  }
  return kFormatUnknown;
}

// desc 的 kind → 类（结构映射已保证 kind 合法）。
FormatClass ClassifyDescKind(int kind) {
  if (kind == 0 || kind == 1) {
    return kFormatInt;
  }
  if (kind >= 5 && kind <= 30) {
    return kFormatNorm;
  }
  if (kind == 2 || kind == 31) {
    return kFormatFloatLike;
  }
  return kFormatUnknown;
}

// 三条检查。返回 cudaSuccess = 通过；否则返回要报给调用方的码。
cudaError_t CheckFormatReadMode(FormatClass cls, int read_mode, int filter_mode) {
  if (cls == kFormatNorm && read_mode != static_cast<int>(cudaReadModeNormalizedFloat)) {
    return cudaErrorInvalidNormSetting;  // CheckN（27）
  }
  if (cls == kFormatFloatLike &&
      read_mode == static_cast<int>(cudaReadModeNormalizedFloat)) {
    return cudaErrorInvalidNormSetting;  // CheckX（27）
  }
  if (cls == kFormatInt && read_mode == static_cast<int>(cudaReadModeElementType) &&
      filter_mode == static_cast<int>(cudaFilterModeLinear)) {
    return cudaErrorInvalidFilterSetting;  // CheckF（26）
  }
  return cudaSuccess;
}

// ════════════════════════════════════════════════════════════════════════════
// 映射表 ②：(CUarray_format, NumChannels) → cudaChannelFormatDesc（反向）
// ════════════════════════════════════════════════════════════════════════════
//
// 与 array_object.cc 的反向表同一套（SA-0048 实测）；Get 系读回 linear/pitch2D
// 时用。查不到的组合 → 20（与 SA-0048 先例一致；本族实测未触发——驱动对
// linear/pitch2D 只收结构表内的组合）。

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
    {CU_AD_FORMAT_UNORM_INT_101010_2, 4, 10, 10, 10, 2,
     cudaChannelFormatKindUnsignedNormalized1010102},
};

bool MapDriverToChannelDesc(CUarray_format fmt, unsigned channels,
                            cudaChannelFormatDesc* out) {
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

// ── 观测钩子的计数 ──────────────────────────────────────────────────────────
std::atomic<uint64_t>& LocalCallCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

}  // namespace

namespace opencuda {
namespace cudart {

uint64_t TextureSurfaceLocalCallCount() {
  return LocalCallCounter().load(std::memory_order_relaxed);
}

}  // namespace cudart
}  // namespace opencuda

// C 链接的观测钩子（与 array_object.cc 同一做法）—— 单元测试用 dlsym 取它来
// 证明「走的是本地路径」。⚠️ 名字不以 cuda/cublas 开头 → gen_forwarders.py
// 的库前缀过滤不会把它当成 CUDA 符号。
extern "C" unsigned long long opencuda_cudart_texture_surface_local_count(void) {
  return opencuda::cudart::TextureSurfaceLocalCallCount();
}

// ════════════════════════════════════════════════════════════════════════════
// 13 个公开入口
// ════════════════════════════════════════════════════════════════════════════
//
// ⚠️ **签名必须写在一行里**（gen_forwarders.py 的自动扫描要认出它是「已实现的
//   强定义」；块注释里也不要出现完整签名形态）。

// ── cudaCreateTextureObject ──────────────────────────────────────────────────
//
// 顺序（实测，SA-0060.md §1.6）：
//   ① pResDesc NULL(1) → ② pTexDesc NULL(400) → ③ 驱动初始化 →
//   ④ resType 分派：非法(1) / ARRAY·MIP 句柄 NULL(400)（并查资源格式）/
//      LINEAR·PITCH2D：desc 结构映射(20) → devPtr NULL(1) →
//   ⑤ 「格式类 × readMode」规则 CheckN/X/F(27/27/26) →
//   ⑥ filterMode 校验(1) → ⑦ addressMode 校验(1) →
//   ⑧ pTexObject NULL(1) → ⑨ 转换 + 驱动。
// ⚠️ ⑤ 在 ⑥⑦⑧ 之前（实测 ord_addr4_linear → 26、ord_outnull_linear → 26、
//    ord_lin99_linear → 20、ord_filter2_linear → 1）。
// res.flags 一律丢弃（给驱动 0；实测官方丢弃、驱动拒 1）。
extern "C" cudaError_t cudaCreateTextureObject(cudaTextureObject_t *pTexObject, const struct cudaResourceDesc *pResDesc, const struct cudaTextureDesc *pTexDesc, const struct cudaResourceViewDesc *pResViewDesc) {
  OPENCUDA_RECORD_LOCAL(cudaCreateTextureObject);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // ① pResDesc NULL
  if (pResDesc == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // ② pTexDesc NULL（实测：先于 resType/资源校验 —— restype4+texDescNull → 400）
  if (pTexDesc == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidResourceHandle);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }

  // ④ resType 分派 + 资源校验 + 资源格式分类
  CUDA_RESOURCE_DESC driver_res = {};
  driver_res.resType = static_cast<CUresourcetype>(static_cast<int>(pResDesc->resType));
  FormatClass fmt_class = kFormatUnknown;
  switch (pResDesc->resType) {
    case cudaResourceTypeArray: {
      if (pResDesc->res.array.array == nullptr) {
        OC_RETURN_ERR(cudaErrorInvalidResourceHandle);  // 实测 400
      }
      CUarray arr =
          reinterpret_cast<CUarray>(const_cast<cudaArray*>(pResDesc->res.array.array));
      driver_res.res.array.hArray = arr;
      // 查 array 格式（CheckN/X/F 需要）。查询失败 → 透传驱动码（合法句柄上
      // 不该发生；实测未覆盖的防御分支）。
      CUDA_ARRAY3D_DESCRIPTOR arr_desc = {};
      const CUresult qresult = api.array3d_get_descriptor(&arr_desc, arr);
      if (qresult != CUDA_SUCCESS) {
        return ToCudaError(qresult);
      }
      fmt_class = ClassifyDriverFormat(arr_desc.Format);
      break;
    }
    case cudaResourceTypeMipmappedArray: {
      if (pResDesc->res.mipmap.mipmap == nullptr) {
        OC_RETURN_ERR(cudaErrorInvalidResourceHandle);  // 实测 400
      }
      CUmipmappedArray mip = reinterpret_cast<CUmipmappedArray>(
          const_cast<cudaMipmappedArray*>(pResDesc->res.mipmap.mipmap));
      driver_res.res.mipmap.hMipmappedArray = mip;
      // mip 的格式 = level 0 的格式（先取 level 0 再查描述符）。
      CUarray level0 = nullptr;
      const CUresult lresult = api.mipmapped_get_level(&level0, mip, 0);
      if (lresult != CUDA_SUCCESS) {
        return ToCudaError(lresult);
      }
      CUDA_ARRAY3D_DESCRIPTOR arr_desc = {};
      const CUresult qresult = api.array3d_get_descriptor(&arr_desc, level0);
      if (qresult != CUDA_SUCCESS) {
        return ToCudaError(qresult);
      }
      fmt_class = ClassifyDriverFormat(arr_desc.Format);
      break;
    }
    case cudaResourceTypeLinear:
    case cudaResourceTypePitch2D: {
      // desc 结构映射（非法 → 20）先于 devPtr 校验（实测 linear99+devPtrNull → 20）。
      const cudaChannelFormatDesc& src =
          (pResDesc->resType == cudaResourceTypeLinear) ? pResDesc->res.linear.desc
                                                        : pResDesc->res.pitch2D.desc;
      CUarray_format fmt = CU_AD_FORMAT_UNSIGNED_INT8;
      unsigned channels = 1;
      cudaError_t map_err = cudaSuccess;
      if (!MapLinearDescForTexture(src, &fmt, &channels, &map_err)) {
        OC_RETURN_ERR(map_err);
      }
      void* dev_ptr = (pResDesc->resType == cudaResourceTypeLinear)
                          ? static_cast<void*>(pResDesc->res.linear.devPtr)
                          : static_cast<void*>(pResDesc->res.pitch2D.devPtr);
      if (dev_ptr == nullptr) {
        OC_RETURN_ERR(cudaErrorInvalidValue);  // 实测 1
      }
      if (pResDesc->resType == cudaResourceTypeLinear) {
        driver_res.resType = CU_RESOURCE_TYPE_LINEAR;
        driver_res.res.linear.devPtr =
            static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(dev_ptr));
        driver_res.res.linear.format = fmt;
        driver_res.res.linear.numChannels = channels;
        driver_res.res.linear.sizeInBytes = pResDesc->res.linear.sizeInBytes;
      } else {
        driver_res.resType = CU_RESOURCE_TYPE_PITCH2D;
        driver_res.res.pitch2D.devPtr =
            static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(dev_ptr));
        driver_res.res.pitch2D.format = fmt;
        driver_res.res.pitch2D.numChannels = channels;
        driver_res.res.pitch2D.width = pResDesc->res.pitch2D.width;
        driver_res.res.pitch2D.height = pResDesc->res.pitch2D.height;
        driver_res.res.pitch2D.pitchInBytes = pResDesc->res.pitch2D.pitchInBytes;
      }
      fmt_class = ClassifyDescKind(static_cast<int>(src.f));
      break;
    }
    default:
      OC_RETURN_ERR(cudaErrorInvalidValue);  // 实测：restype 4 / -1 → 1
  }
  // ⚠️ res.flags **丢弃**（实测官方丢弃：create 收 flags=1 → 0，驱动拒 1，
  // 读回 flags=0）→ driver_res.flags 保持 0。

  // ⑤ 「格式类 × readMode」规则（实测 44 点全拟合，见 CheckFormatReadMode 注释）。
  const cudaError_t fmt_rc = CheckFormatReadMode(
      fmt_class, static_cast<int>(pTexDesc->readMode), static_cast<int>(pTexDesc->filterMode));
  if (fmt_rc != cudaSuccess) {
    OC_RETURN_ERR(fmt_rc);
  }

  // ⑥ filterMode 校验（实测：filterMode=2 → 1；readMode/aniso/sRGB 等**不**校验）。
  const int filter = static_cast<int>(pTexDesc->filterMode);
  if (filter != 0 && filter != 1) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // ⑦ addressMode 校验（实测：addressMode=4 → 1）。
  for (int i = 0; i < 3; ++i) {
    const int mode = static_cast<int>(pTexDesc->addressMode[i]);
    if (mode < 0 || mode > 3) {
      OC_RETURN_ERR(cudaErrorInvalidValue);
    }
  }

  // ⑧ pTexObject NULL（实测在资源校验与 26/27 规则之后：linear99+outNull → 20、
  //    ord_outnull_linear → 26）。
  if (pTexObject == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }

  // ⑨ 转换 + 驱动
  CUDA_TEXTURE_DESC driver_tex = {};
  for (int i = 0; i < 3; ++i) {
    driver_tex.addressMode[i] =
        static_cast<CUaddress_mode>(static_cast<int>(pTexDesc->addressMode[i]));
  }
  driver_tex.filterMode = static_cast<CUfilter_mode>(filter);
  driver_tex.mipmapFilterMode =
      static_cast<CUfilter_mode>(static_cast<int>(pTexDesc->mipmapFilterMode));
  driver_tex.maxAnisotropy = pTexDesc->maxAnisotropy;
  driver_tex.mipmapLevelBias = pTexDesc->mipmapLevelBias;
  driver_tex.minMipmapLevelClamp = pTexDesc->minMipmapLevelClamp;
  driver_tex.maxMipmapLevelClamp = pTexDesc->maxMipmapLevelClamp;
  // borderColor 原样透传（驱动不存它，实测 border_owner → 读回恒 0）。
  for (int i = 0; i < 4; ++i) {
    driver_tex.borderColor[i] = pTexDesc->borderColor[i];
  }
  // 五个 runtime 字段折进 flags（实测映射，§1.3；非零 = true，readMode 按 ==0）。
  unsigned driver_flags = 0;
  if (pTexDesc->readMode == cudaReadModeElementType) {
    driver_flags |= CU_TRSF_READ_AS_INTEGER;
  }
  if (pTexDesc->normalizedCoords != 0) {
    driver_flags |= CU_TRSF_NORMALIZED_COORDINATES;
  }
  if (pTexDesc->sRGB != 0) {
    driver_flags |= CU_TRSF_SRGB;
  }
  if (pTexDesc->disableTrilinearOptimization != 0) {
    driver_flags |= CU_TRSF_DISABLE_TRILINEAR_OPTIMIZATION;
  }
  if (pTexDesc->seamlessCubemap != 0) {
    driver_flags |= CU_TRSF_SEAMLESS_CUBEMAP;
  }
  driver_tex.flags = driver_flags;

  CUDA_RESOURCE_VIEW_DESC driver_view = {};
  if (pResViewDesc != nullptr) {
    driver_view.format =
        static_cast<CUresourceViewFormat>(static_cast<int>(pResViewDesc->format));
    driver_view.width = pResViewDesc->width;
    driver_view.height = pResViewDesc->height;
    driver_view.depth = pResViewDesc->depth;
    driver_view.firstMipmapLevel = pResViewDesc->firstMipmapLevel;
    driver_view.lastMipmapLevel = pResViewDesc->lastMipmapLevel;
    driver_view.firstLayer = pResViewDesc->firstLayer;
    driver_view.lastLayer = pResViewDesc->lastLayer;
    // ⚠️ reserved **清零**（实测：runtime 收垃圾 reserved → 0，驱动拒 → 1
    // → 官方必是清了再给驱动；view_reserved case）。其余字段的取舍由驱动裁决
    // （实测全部 view case 两侧 rc 逐点一致，§1.4）。
  }

  CUtexObject handle = 0;
  const CUresult result = api.tex_create(&handle, &driver_res, &driver_tex,
                                         pResViewDesc != nullptr ? &driver_view : nullptr);
  if (result != CUDA_SUCCESS) {
    return ToCudaError(result);
  }
  *pTexObject = static_cast<cudaTextureObject_t>(handle);
  return cudaSuccess;
}

// ── cudaDestroyTextureObject ─────────────────────────────────────────────────
//
// 直通（句柄 0 → 驱动回 0，实测 no-op 成功；二次释放属 UB 边缘，不测不防）。
extern "C" cudaError_t cudaDestroyTextureObject(cudaTextureObject_t texObject) {
  OPENCUDA_RECORD_LOCAL(cudaDestroyTextureObject);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.tex_destroy(static_cast<CUtexObject>(texObject)));
}

// ── cudaGetTextureObjectResourceDesc ─────────────────────────────────────────
//
// 顺序（实测）：出参 NULL(1) → 驱动（句柄 0 → 驱动 1）。失败**不写出参**
// （实测哨兵原样保留）。linear/pitch2D 走反向映射；反向查不到 → 20（不写出参；
// 本族实测未触发——驱动只收结构表内的组合，防御性分支）。
extern "C" cudaError_t cudaGetTextureObjectResourceDesc(struct cudaResourceDesc *pResDesc, cudaTextureObject_t texObject) {
  OPENCUDA_RECORD_LOCAL(cudaGetTextureObjectResourceDesc);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (pResDesc == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);  // 实测 1（驱动也 1）
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  CUDA_RESOURCE_DESC driver_res = {};
  const CUresult result =
      api.tex_get_resource_desc(&driver_res, static_cast<CUtexObject>(texObject));
  if (result != CUDA_SUCCESS) {
    return ToCudaError(result);  // 不写出参（实测）
  }
  cudaResourceDesc out = {};
  out.resType = static_cast<cudaResourceType>(static_cast<int>(driver_res.resType));
  out.flags = driver_res.flags;  // 实测恒 0（create 丢弃了 flags）；原样透传
  switch (driver_res.resType) {
    case CU_RESOURCE_TYPE_ARRAY:
      out.res.array.array = reinterpret_cast<cudaArray_t>(driver_res.res.array.hArray);
      break;
    case CU_RESOURCE_TYPE_MIPMAPPED_ARRAY:
      out.res.mipmap.mipmap =
          reinterpret_cast<cudaMipmappedArray_t>(driver_res.res.mipmap.hMipmappedArray);
      break;
    case CU_RESOURCE_TYPE_LINEAR: {
      cudaChannelFormatDesc mapped = {};
      if (!MapDriverToChannelDesc(driver_res.res.linear.format,
                                  driver_res.res.linear.numChannels, &mapped)) {
        OC_RETURN_ERR(cudaErrorInvalidChannelDescriptor);  // 不写出参
      }
      out.res.linear.devPtr = reinterpret_cast<void*>(static_cast<uintptr_t>(driver_res.res.linear.devPtr));
      out.res.linear.desc = mapped;
      out.res.linear.sizeInBytes = driver_res.res.linear.sizeInBytes;
      break;
    }
    case CU_RESOURCE_TYPE_PITCH2D: {
      cudaChannelFormatDesc mapped = {};
      if (!MapDriverToChannelDesc(driver_res.res.pitch2D.format,
                                  driver_res.res.pitch2D.numChannels, &mapped)) {
        OC_RETURN_ERR(cudaErrorInvalidChannelDescriptor);  // 不写出参
      }
      out.res.pitch2D.devPtr = reinterpret_cast<void*>(static_cast<uintptr_t>(driver_res.res.pitch2D.devPtr));
      out.res.pitch2D.desc = mapped;
      out.res.pitch2D.width = driver_res.res.pitch2D.width;
      out.res.pitch2D.height = driver_res.res.pitch2D.height;
      out.res.pitch2D.pitchInBytes = driver_res.res.pitch2D.pitchInBytes;
      break;
    }
    default:
      // 驱动的 resType 越界（不该发生）→ 与「映射失败」同码，不写出参。
      OC_RETURN_ERR(cudaErrorInvalidChannelDescriptor);
  }
  *pResDesc = out;
  return cudaSuccess;
}

// ── cudaGetTextureObjectTextureDesc ──────────────────────────────────────────
//
// 顺序（实测）：**出参 NULL(400)** → 驱动（句柄 0 → 驱动 1）。失败不写出参。
// flags 反折：readMode = (flags&0x01) ? ElementType : NormalizedFloat；
// normalizedCoords/sRGB/disableTrilinear/seamless = 对应位 ? 1 : 0（实测读回
// 归一化为 0/1：norm2 → 读回 1）。borderColor = 驱动值（恒 0；官方读回是
// 不可复现的垃圾/0，§1.7 → 不复现）。
extern "C" cudaError_t cudaGetTextureObjectTextureDesc(struct cudaTextureDesc *pTexDesc, cudaTextureObject_t texObject) {
  OPENCUDA_RECORD_LOCAL(cudaGetTextureObjectTextureDesc);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (pTexDesc == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidResourceHandle);  // 实测 400（驱动是 1 → 必须自判）
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  CUDA_TEXTURE_DESC driver_tex = {};
  const CUresult result =
      api.tex_get_texture_desc(&driver_tex, static_cast<CUtexObject>(texObject));
  if (result != CUDA_SUCCESS) {
    return ToCudaError(result);  // 不写出参（实测）
  }
  cudaTextureDesc out = {};
  for (int i = 0; i < 3; ++i) {
    out.addressMode[i] = static_cast<cudaTextureAddressMode>(
        static_cast<int>(driver_tex.addressMode[i]));
  }
  out.filterMode = static_cast<cudaTextureFilterMode>(static_cast<int>(driver_tex.filterMode));
  out.mipmapFilterMode =
      static_cast<cudaTextureFilterMode>(static_cast<int>(driver_tex.mipmapFilterMode));
  out.maxAnisotropy = driver_tex.maxAnisotropy;
  out.mipmapLevelBias = driver_tex.mipmapLevelBias;
  out.minMipmapLevelClamp = driver_tex.minMipmapLevelClamp;
  out.maxMipmapLevelClamp = driver_tex.maxMipmapLevelClamp;
  for (int i = 0; i < 4; ++i) {
    out.borderColor[i] = driver_tex.borderColor[i];
  }
  out.readMode = (driver_tex.flags & CU_TRSF_READ_AS_INTEGER) != 0
                     ? cudaReadModeElementType
                     : cudaReadModeNormalizedFloat;
  out.normalizedCoords = (driver_tex.flags & CU_TRSF_NORMALIZED_COORDINATES) != 0 ? 1 : 0;
  out.sRGB = (driver_tex.flags & CU_TRSF_SRGB) != 0 ? 1 : 0;
  out.disableTrilinearOptimization =
      (driver_tex.flags & CU_TRSF_DISABLE_TRILINEAR_OPTIMIZATION) != 0 ? 1 : 0;
  out.seamlessCubemap = (driver_tex.flags & CU_TRSF_SEAMLESS_CUBEMAP) != 0 ? 1 : 0;
  *pTexDesc = out;
  return cudaSuccess;
}

// ── cudaGetTextureObjectResourceViewDesc ─────────────────────────────────────
//
// 顺序（实测，三个都测了）：**句柄 0(1) → 出参 NULL(0！不写出参不调驱动)**
// → 驱动。没建过 view 的对象：驱动读回全 0（官方是栈垃圾/0，不可复现，§1.7
// → 返回驱动值）。失败不写出参。
extern "C" cudaError_t cudaGetTextureObjectResourceViewDesc(struct cudaResourceViewDesc *pResViewDesc, cudaTextureObject_t texObject) {
  OPENCUDA_RECORD_LOCAL(cudaGetTextureObjectResourceViewDesc);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 句柄先查（实测：句柄 0 + 出参 NULL → 1，不是 0）。
  if (texObject == 0) {
    OC_RETURN_ERR(cudaErrorInvalidValue);  // 实测 1（驱动也 1）
  }
  // 出参 NULL → **0**（实测：官方直接回成功、不写出参；驱动对 NULL 出参回 1
  // → 官方必是自己短路的。复现之。）
  if (pResViewDesc == nullptr) {
    return cudaSuccess;
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  CUDA_RESOURCE_VIEW_DESC driver_view = {};
  const CUresult result =
      api.tex_get_resource_view_desc(&driver_view, static_cast<CUtexObject>(texObject));
  if (result != CUDA_SUCCESS) {
    return ToCudaError(result);  // 不写出参（实测）
  }
  cudaResourceViewDesc out = {};
  out.format = static_cast<cudaResourceViewFormat>(static_cast<int>(driver_view.format));
  out.width = driver_view.width;
  out.height = driver_view.height;
  out.depth = driver_view.depth;
  out.firstMipmapLevel = driver_view.firstMipmapLevel;
  out.lastMipmapLevel = driver_view.lastMipmapLevel;
  out.firstLayer = driver_view.firstLayer;
  out.lastLayer = driver_view.lastLayer;
  // reserved 原样透传驱动值（驱动读回恒 0 系列；官方该字段未定义 → 不复现）。
  for (int i = 0; i < 16; ++i) {
    out.reserved[i] = driver_view.reserved[i];
  }
  *pResViewDesc = out;
  return cudaSuccess;
}

// ── cudaCreateSurfaceObject ──────────────────────────────────────────────────
//
// 顺序（实测，§1.6）：① pSurfObject NULL(1) → ② pResDesc NULL(1) →
// ③ resType 分派（非法 1 / ARRAY·MIP 句柄 NULL 400 / LINEAR·PITCH2D：
// desc **结构**映射 20 → devPtr NULL 1）→ ④ 转换 + 驱动。
// ⚠️ **无** CheckN/X/F 规则（无 texDesc → 无 readMode/filterMode；实测
// surf_linear_kind5 → 1 = 驱动裁决，不是 27）。
// ⚠️ 与 texture **相反**：out NULL 在资源校验**之前**（实测 arrayNull+outNull
// → 1，而 texture 同组合 → 400）。res.flags 同样丢弃。
// linear/mip 资源驱动拒（rc=1）→ 透传（实测两侧同码）。
extern "C" cudaError_t cudaCreateSurfaceObject(cudaSurfaceObject_t *pSurfObject, const struct cudaResourceDesc *pResDesc) {
  OPENCUDA_RECORD_LOCAL(cudaCreateSurfaceObject);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // ① pSurfObject NULL（实测在资源校验之前）
  if (pSurfObject == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // ② pResDesc NULL
  if (pResDesc == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }

  // ③ resType 分派 + 资源校验
  CUDA_RESOURCE_DESC driver_res = {};
  driver_res.resType = static_cast<CUresourcetype>(static_cast<int>(pResDesc->resType));
  switch (pResDesc->resType) {
    case cudaResourceTypeArray:
      if (pResDesc->res.array.array == nullptr) {
        OC_RETURN_ERR(cudaErrorInvalidResourceHandle);  // 实测 400
      }
      driver_res.res.array.hArray =
          reinterpret_cast<CUarray>(const_cast<cudaArray*>(pResDesc->res.array.array));
      break;
    case cudaResourceTypeMipmappedArray:
      if (pResDesc->res.mipmap.mipmap == nullptr) {
        OC_RETURN_ERR(cudaErrorInvalidResourceHandle);  // 实测 400
      }
      driver_res.res.mipmap.hMipmappedArray = reinterpret_cast<CUmipmappedArray>(
          const_cast<cudaMipmappedArray*>(pResDesc->res.mipmap.mipmap));
      break;
    case cudaResourceTypeLinear:
    case cudaResourceTypePitch2D: {
      const cudaChannelFormatDesc& src =
          (pResDesc->resType == cudaResourceTypeLinear) ? pResDesc->res.linear.desc
                                                        : pResDesc->res.pitch2D.desc;
      CUarray_format fmt = CU_AD_FORMAT_UNSIGNED_INT8;
      unsigned channels = 1;
      cudaError_t map_err = cudaSuccess;
      // ⚠️ surface **没有** CheckN/X/F 规则（无 texDesc → 无 readMode/filterMode；
      // 实测 surf_linear_kind5 → 1 = 驱动的裁决）→ 只做结构映射（非法 → 20），
      // 其余交给驱动。
      if (!MapLinearDescForTexture(src, &fmt, &channels, &map_err)) {
        OC_RETURN_ERR(map_err);
      }
      void* dev_ptr = (pResDesc->resType == cudaResourceTypeLinear)
                          ? static_cast<void*>(pResDesc->res.linear.devPtr)
                          : static_cast<void*>(pResDesc->res.pitch2D.devPtr);
      if (dev_ptr == nullptr) {
        OC_RETURN_ERR(cudaErrorInvalidValue);  // 实测 1
      }
      if (pResDesc->resType == cudaResourceTypeLinear) {
        driver_res.resType = CU_RESOURCE_TYPE_LINEAR;
        driver_res.res.linear.devPtr = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(dev_ptr));
        driver_res.res.linear.format = fmt;
        driver_res.res.linear.numChannels = channels;
        driver_res.res.linear.sizeInBytes = pResDesc->res.linear.sizeInBytes;
      } else {
        driver_res.resType = CU_RESOURCE_TYPE_PITCH2D;
        driver_res.res.pitch2D.devPtr = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(dev_ptr));
        driver_res.res.pitch2D.format = fmt;
        driver_res.res.pitch2D.numChannels = channels;
        driver_res.res.pitch2D.width = pResDesc->res.pitch2D.width;
        driver_res.res.pitch2D.height = pResDesc->res.pitch2D.height;
        driver_res.res.pitch2D.pitchInBytes = pResDesc->res.pitch2D.pitchInBytes;
      }
      break;
    }
    default:
      OC_RETURN_ERR(cudaErrorInvalidValue);  // 实测：restype 4 → 1
  }
  // res.flags 丢弃（实测同 texture：官方收 flags=1 → 0，驱动拒 1）。

  CUsurfObject handle = 0;
  const CUresult result = api.surf_create(&handle, &driver_res);
  if (result != CUDA_SUCCESS) {
    return ToCudaError(result);
  }
  *pSurfObject = static_cast<cudaSurfaceObject_t>(handle);
  return cudaSuccess;
}

// ── cudaDestroySurfaceObject ─────────────────────────────────────────────────
extern "C" cudaError_t cudaDestroySurfaceObject(cudaSurfaceObject_t surfObject) {
  OPENCUDA_RECORD_LOCAL(cudaDestroySurfaceObject);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.surf_destroy(static_cast<CUsurfObject>(surfObject)));
}

// ── cudaGetSurfaceObjectResourceDesc ─────────────────────────────────────────
//
// 顺序（实测）：**出参 NULL(101 = cudaErrorInvalidDevice)** → 驱动（句柄 0 →
// 驱动 1）。失败不写出参。⚠️ 101 是官方自判的码（驱动对 NULL 出参回 1）——
// 实测两次一致，复现之。
extern "C" cudaError_t cudaGetSurfaceObjectResourceDesc(struct cudaResourceDesc *pResDesc, cudaSurfaceObject_t surfObject) {
  OPENCUDA_RECORD_LOCAL(cudaGetSurfaceObjectResourceDesc);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (pResDesc == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidDevice);  // 实测 101（驱动是 1 → 必须自判）
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  CUDA_RESOURCE_DESC driver_res = {};
  const CUresult result =
      api.surf_get_resource_desc(&driver_res, static_cast<CUsurfObject>(surfObject));
  if (result != CUDA_SUCCESS) {
    return ToCudaError(result);  // 不写出参（实测）
  }
  cudaResourceDesc out = {};
  out.resType = static_cast<cudaResourceType>(static_cast<int>(driver_res.resType));
  out.flags = driver_res.flags;
  switch (driver_res.resType) {
    case CU_RESOURCE_TYPE_ARRAY:
      out.res.array.array = reinterpret_cast<cudaArray_t>(driver_res.res.array.hArray);
      break;
    case CU_RESOURCE_TYPE_MIPMAPPED_ARRAY:
      out.res.mipmap.mipmap =
          reinterpret_cast<cudaMipmappedArray_t>(driver_res.res.mipmap.hMipmappedArray);
      break;
    case CU_RESOURCE_TYPE_LINEAR: {
      cudaChannelFormatDesc mapped = {};
      if (!MapDriverToChannelDesc(driver_res.res.linear.format,
                                  driver_res.res.linear.numChannels, &mapped)) {
        OC_RETURN_ERR(cudaErrorInvalidChannelDescriptor);  // 不写出参
      }
      out.res.linear.devPtr = reinterpret_cast<void*>(static_cast<uintptr_t>(driver_res.res.linear.devPtr));
      out.res.linear.desc = mapped;
      out.res.linear.sizeInBytes = driver_res.res.linear.sizeInBytes;
      break;
    }
    case CU_RESOURCE_TYPE_PITCH2D: {
      cudaChannelFormatDesc mapped = {};
      if (!MapDriverToChannelDesc(driver_res.res.pitch2D.format,
                                  driver_res.res.pitch2D.numChannels, &mapped)) {
        OC_RETURN_ERR(cudaErrorInvalidChannelDescriptor);  // 不写出参
      }
      out.res.pitch2D.devPtr = reinterpret_cast<void*>(static_cast<uintptr_t>(driver_res.res.pitch2D.devPtr));
      out.res.pitch2D.desc = mapped;
      out.res.pitch2D.width = driver_res.res.pitch2D.width;
      out.res.pitch2D.height = driver_res.res.pitch2D.height;
      out.res.pitch2D.pitchInBytes = driver_res.res.pitch2D.pitchInBytes;
      break;
    }
    default:
      OC_RETURN_ERR(cudaErrorInvalidChannelDescriptor);
  }
  *pResDesc = out;
  return cudaSuccess;
}

// ── cudaUserObjectCreate ─────────────────────────────────────────────────────
//
// **纯直通**（实测：全部校验点两侧逐点同码 —— flags=0 拒 1、refcount=0 拒 1、
// dtor NULL 拒 1、flags=2/99 拒 1、out NULL 拒 1、合法 → 0）。校验全在驱动，
// 我们不加任何检查（加了反而会漂）。
extern "C" cudaError_t cudaUserObjectCreate(cudaUserObject_t *object_out, void *ptr, cudaHostFn_t destroy, unsigned int initialRefcount, unsigned int flags) {
  OPENCUDA_RECORD_LOCAL(cudaUserObjectCreate);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.user_object_create(reinterpret_cast<CUuserObject*>(object_out), ptr,
                                            reinterpret_cast<CUhostFn>(destroy),
                                            initialRefcount, flags));
}

// ── cudaUserObjectRelease ────────────────────────────────────────────────────
//
// 纯直通（实测：NULL → 1、count=0 → 1、超释放 → 0 且**不崩**（refcount 饱和，
// 驱动裁决）、两侧同码）。⚠️ 析构回调在 NO_DESTRUCTOR_SYNC 下**异步**执行
// （实测 dtor 计数有竞态）→ 单测只断言 rc，不断言析构时序。
extern "C" cudaError_t cudaUserObjectRelease(cudaUserObject_t object, unsigned int count) {
  OPENCUDA_RECORD_LOCAL(cudaUserObjectRelease);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.user_object_release(reinterpret_cast<CUuserObject>(object), count));
}

// ── cudaUserObjectRetain ─────────────────────────────────────────────────────
//
// 纯直通（实测：NULL → 1、count=0 → 1、count=UINT_MAX（溢出）→ 1、两侧同码）。
extern "C" cudaError_t cudaUserObjectRetain(cudaUserObject_t object, unsigned int count) {
  OPENCUDA_RECORD_LOCAL(cudaUserObjectRetain);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.user_object_retain(reinterpret_cast<CUuserObject>(object), count));
}

// ── cudaProfilerStart ────────────────────────────────────────────────────────
//
// 直通 + **EnsureDriverInitialized**（实测：官方 cudaProfilerStart **惰性建
// context**（profside2_rt_start：调前无 ctx、调后有）；驱动 cuProfilerStart
// 未初始化时回 3（profside2_drv_start）→ 先 EnsureDriverInitialized（副作用
// 与官方一致：cuInit + primary context）再直通。rc 逐场景与官方一致（全 0：
// 有/无设备、重复 start/stop）。
// ⚠️ 任务书猜「profiler 在 libcupti」不成立：cuProfilerStart/Stop 就在
// libcuda.so.1（nm -D 实测）；libcupti 里只有 cuptiProfiler*（另一族）。
extern "C" cudaError_t cudaProfilerStart(void) {
  OPENCUDA_RECORD_LOCAL(cudaProfilerStart);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.profiler_start());
}

// ── cudaProfilerStop ─────────────────────────────────────────────────────────
extern "C" cudaError_t cudaProfilerStop(void) {
  OPENCUDA_RECORD_LOCAL(cudaProfilerStop);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.profiler_stop());
}
