// OpenCuda · libcudart · memory · 显存池（memory pool）族（20 个符号）
//
// 任务：T-m7-runtime-mempool · SA-0038
//
// ── 本文件负责的 20 个符号 ───────────────────────────────────────────────────
//
//   异步分配（3）：  cudaMallocAsync  cudaFreeAsync  cudaMallocFromPoolAsync
//   生命周期/属性（8）：cudaMemPoolCreate  cudaMemPoolDestroy
//                      cudaMemPoolSetAttribute  cudaMemPoolGetAttribute
//                      cudaMemPoolTrimTo
//                      cudaMemSetMemPool  cudaMemGetMemPool  cudaMemGetDefaultMemPool
//   访问/导入导出（6）：cudaMemPoolSetAccess  cudaMemPoolGetAccess
//                      cudaMemPoolExportPointer  cudaMemPoolImportPointer
//                      cudaMemPoolExportToShareableHandle
//                      cudaMemPoolImportFromShareableHandle
//   设备默认池（3）：cudaDeviceGetMemPool  cudaDeviceSetMemPool
//                   cudaDeviceGetDefaultMemPool
//
// 官方声明在 CUDA 13.0 的 `cuda_runtime_api.h` 里（只抄声明，不抄实现，AGENTS.md §7.2）。
// 本文件**不复写**那 20 条原型 —— 一来头文件已随 toolkit 提供，二来避免
// tools/forward/gen_forwarders.py 的行扫描把「注释里的完整签名」误判成
// 「已实现的强定义」（它不区分注释与代码，见 src/libcudart/runtime/runtime_vdpau.cc）。
//
// ════════════════════════════════════════════════════════════════════════════
// 一、为什么这 20 个能「自研」而不用转发
// ════════════════════════════════════════════════════════════════════════════
//
// 官方这一族是**驱动 API 的薄封装**：runtime 的「池 / 属性 / 位置 / 句柄类型」
// 翻译成驱动的同款参数交给驱动，出参再搬回来。
// → 我们走**同一条路**（同一个驱动函数、同样的参数）→ 行为与官方**逐项一致**。
//
// ⚠️ **本批实测（2026-12-04 · CUDA 13.0 · RTX 4070 Laptop sm_89 · 单卡）**：
//   逐个场景对比「官方 runtime 的返回码」与「驱动的返回码」，共 **200+ 个场景**。
//   → **只有 2 处官方与驱动不同**，其余全部一致（见下面 §三）。
//
// ════════════════════════════════════════════════════════════════════════════
// 二、驱动符号映射（⚠️ 不是「cu + 去掉 cuda」）
// ════════════════════════════════════════════════════════════════════════════
//
//   cudaMallocAsync           → cuMemAllocAsync          （**不是** cuMallocAsync）
//   cudaFreeAsync             → cuMemFreeAsync            （同上）
//   cudaMallocFromPoolAsync   → cuMemAllocFromPoolAsync   （同上）
//   其余 17 个                → 同名（cuMemPool* / cuMem*MemPool / cuDevice*MemPool）
//
// **已核对 `libcuda.so.1` 的导出表**：这 20 个驱动符号**各存在且只有 1 个定义**，
// 且**没有** `_v2` 之类的版本后缀变体（实测）。另外还导出
// `cuMemAllocAsync_ptsz` / `cuMemFreeAsync_ptsz` / `cuMemAllocFromPoolAsync_ptsz`
// —— 那是「默认流变体」族的，**本批不碰**。
//
// ════════════════════════════════════════════════════════════════════════════
// 三、⚠️ 官方与驱动**仅有的 2 处行为差异**（实测，本文件已显式处理）
// ════════════════════════════════════════════════════════════════════════════
//
// ── 差异 1：cudaMemPoolSetAccess(pool, NULL, 0) ────────────────────────────
//
//   官方 `cudaMemPoolSetAccess(合法池, NULL, 0)`          → **0**（纯 no-op）
//   驱动 `cuMemPoolSetAccess(合法池, NULL, 0)`            → **1**
//   实测：官方对这条路径是**直接返回成功**，连驱动都不调（之后 GetAccess 仍是
//   默认值 3 = ProtReadWrite，状态没被改动；再调一次正常的 SetAccess 也照常成功）。
//
//   → 本文件**显式短路**：`memPool != NULL && descList == NULL && count == 0`
//     → 返回 `cudaSuccess`，**不调驱动**。
//   ⚠️ **不能无条件短路**：`cudaMemPoolSetAccess(NULL, NULL, 0)` 官方返回 **1**
//     （池句柄先被校验）→ 所以短路条件里必须带 `memPool != NULL`。
//
// ── 差异 2：cudaMemPoolSetAccess(pool, descList, SIZE_MAX) ─────────────────
//
//   官方 → **2**（cudaErrorMemoryAllocation）
//   驱动 → **801**（cudaErrorNotSupported）
//
//   → **本文件不做处理**（保持驱动直通的 801）。理由：`count == SIZE_MAX` 是
//     荒谬入参，而官方那个 2 的**触发边界没能测出来**（实测 count = 1<<20 时
//     官方会**越界读 descList 然后段错误** → 边界落在「缓冲够大」的前提上，
//     没法安全地二分）。**不猜**（AGENTS.md §11.4）→ 如实记录在
//     docs/runtime-surface.md，请 PM 决定是否要覆盖这条路径。
//
// ════════════════════════════════════════════════════════════════════════════
// 四、⚠️ 官方（与驱动）会**段错误**的路径 —— 我们不崩
// ════════════════════════════════════════════════════════════════════════════
//
// 「一个库因为参数为空就段错误」是**内存安全缺陷**，不是值得复刻的「行为」
// （与 SA-0035 对 `cudaThreadExchangeStreamCaptureMode(NULL)` 的处理同一原则）。
// 实测（**逐侧单独跑**，确认是谁崩）：
//
//   场景                                                     官方        驱动      我们的返回
//   ───────────────────────────────────────────────────────  ─────────  ────────  ──────────
//   cudaMemPoolSetAttribute(合法池, 合法attr, value=NULL)     **段错误**  段错误    1（显式挡）
//   cudaMemPoolSetAttribute(合法池, attr=99,  value=NULL)     **段错误**  段错误    1（显式挡）
//   cudaMemSetMemPool({Device,-1}, Pinned, 合法池)            **段错误**  段错误    1（显式挡）
//   cudaMemGetMemPool(&p, {Device,-1}, Pinned)                **段错误**  段错误    1（显式挡）
//   cudaMemGetDefaultMemPool(&p, {Device,-1}, Pinned)         **段错误**  段错误    1（显式挡）
//   cudaMemPoolSetAccess(合法池, NULL, 1)                     **段错误**  1         1（直通）
//   cudaMemPoolSetAccess(NULL,   NULL, 1)                     **段错误**  1         1（直通）
//   cudaMemPoolGetAccess(NULL, 合法池, 合法location)          **段错误**  1         1（直通）
//
// → 前 5 条**两侧都崩** → 我们必须**显式挡一道**（否则我们的产物也会崩）。
// → 后 3 条**只有官方崩**、驱动返回 1 → 纯驱动直通天然就返回 1，**不用额外处理**。
//
// ⚠️ **`location.id < 0` 只在 `location.type == Device` 时会崩**（实测）：
//   * `{Device, -1}`     → 崩（三个 cudaMem*MemPool 入口）
//   * `{Host,   -1}`     → **0**（Host 的 id 被完全忽略；id=99 / INT_MAX 也是 0）
//   * `{HostNuma, -1}`   → **1**（不崩）
//   * `{Device, -1}` 在 `cudaMemPoolSetAccess` → **101**（不崩）
//   * `{Device, -1}` 在 `cudaMemPoolGetAccess` → **1**（不崩）
//   → 所以守卫**只在 `cudaMemSet/Get/GetDefaultMemPool` 里、且只在
//     `type == Device && id < 0` 时**生效。
//
// ════════════════════════════════════════════════════════════════════════════
// 五、官方实测行为速查（2026-12-04 · CUDA 13.0 · RTX 4070 Laptop sm_89 · 单卡）
// ════════════════════════════════════════════════════════════════════════════
//
// ⚠️ **本机 `cudaDevAttrMemPoolSupportedHandleTypes` = 0x0**（一个 handle type
//   都不支持）→ 导入/导出那 4 个符号在本机**全部失败**，正常路径无法实测：
//     * `cudaMemPoolCreate` 带任何非 0 `handleTypes`      → 1
//     * `cudaMemPoolExportToShareableHandle`（任何 type）  → 1，且**写 0 字节**
//     * `cudaMemPoolImportFromShareableHandle`            → 1（Win32 / fd=-1 → 801）
//     * `cudaMemPoolExportPointer` / `ImportPointer`      → 1（连合法池指针也是 1）
//   → 这 4 个符号我们**仍然自研**（驱动直通），只是本机无法验证成功路径。
//
// ── 校验顺序（每个符号都测了「两个参数同时非法」）────────────────────────────
//
//   cudaMallocAsync           devPtr 先于 size（NULL+0 → 1；NULL+SIZE_MAX → 1）
//   cudaFreeAsync             无「必失败」的参数组合（NULL 指针是**合法**的 → 0）
//   cudaMallocFromPoolAsync   ptr / pool 都先于 size（三者同时非法 → 1）
//   cudaMemPoolCreate         memPool 与 poolProps 谁先都行（两者都返回 1）；
//                             poolProps 内部：reserved[] 必须全 0（否则 1）
//   cudaMemPoolDestroy        ——（单参数）
//   cudaMemPoolSetAttribute   pool 先于 value（NULL pool + NULL value → 1）；
//                             value 先于 attr（attr=99 + value=NULL → 官方崩）
//   cudaMemPoolGetAttribute   pool 先于 value（NULL+NULL → 1）；value 先于 attr
//   cudaMemPoolTrimTo         ——（pool=NULL → 1）
//   cudaMemPoolSetAccess      pool 先于 descList（NULL pool + NULL desc + count=1 → 官方崩，
//                             说明它先解引用 descList；NULL pool + NULL desc + count=0 → 1）
//   cudaMemPoolGetAccess      pool 先于 flags/location（NULL+NULL+NULL → 1）
//   cudaMemPoolExportPointer  ——（两者同时 NULL → 1）
//   cudaMemPoolImportPointer  ——（三者同时 NULL → 1）
//   cudaMemPoolExportToShareableHandle  ——（三者同时非法 → 1）
//   cudaMemPoolImportFromShareableHandle ——（三者同时非法 → 1）
//   cudaMemSetMemPool         location 先于 type（NULL loc + type=99 → 1）
//   cudaMemGetMemPool         location 先于 memPool（NULL+NULL → 1；
//                             ⚠️ 但 **memPool=NULL 单参数非法时官方返回 0**！）
//   cudaMemGetDefaultMemPool  同上
//   cudaDeviceGetMemPool      ——（memPool=NULL + device=99 → 1）
//   cudaDeviceSetMemPool      ——（device=99 + pool=NULL → 1）
//   cudaDeviceGetDefaultMemPool  **device 先于 memPool**（NULL + 99 → **101**，
//                             而 `cudaDeviceGetMemPool(NULL, 99)` → 1）
//
// ⚠️ **`cudaMemGetMemPool` / `cudaMemGetDefaultMemPool` 的 `memPool == NULL`：
//   官方返回 0**（不校验出参）→ 我们**必须把 NULL 原样透传给驱动**（驱动也返回 0）。
//   **不要**加「出参为空就返回 1」的守卫 —— 那会与官方不一致。
//
// ── 其它关键实测点 ──────────────────────────────────────────────────────────
//
//   * `cudaMallocAsync(&p, 0, s)` → **0**，且 `*p` 被写成 **NULL**
//   * `cudaFreeAsync(NULL, s)` → **0**（空指针是合法的 no-op）
//   * `cudaFreeAsync(主机栈指针, s)` → 1；重复 free 同一池指针 → 1
//   * `cudaMallocAsync(&p, SIZE_MAX, s)` → 2（cudaErrorMemoryAllocation）
//   * 默认流：runtime 的 `0` 与驱动的 `NULL(0)` / `CU_STREAM_LEGACY(0x1)`
//     **三者行为完全一致**（10 种组合全部返回 0）→ 按 SA-0035/0036 的
//     `TranslateStream` 约定统一映射成 `CU_STREAM_LEGACY`。
//   * `cudaMemPoolGetAttribute` 的合法 attr 范围是 **1..15**（0 与 ≥16 → 1）；
//     写入宽度：attr 1/2/3/9..15 写 **4 字节**（int），attr 4..8 写 **8 字节**（cuuint64_t）。
//     → `value` **原样透传**给驱动（不中转），宽度自然与官方一致。
//   * `cudaMemPoolSetAttribute` 的可写 attr：1/2/3/4/6/8；只读：5/7/9..40 → 1。
//     （6 = ReservedMemHigh、8 = UsedMemHigh **可写** —— 头文件说「只能重置为 0」）
//   * `cudaMemPoolGetAccess` 成功时**只写 `*flags`**，`location` 不被改；
//     失败时**两个出参都保持调用方原值** → 我们只在成功时写回 `*flags`。
//   * `cudaMemPoolSetAccess` 的 flags：0 → **101**；1(ProtRead) → **801**；
//     2/4/5/99/-1 → 1；3(ReadWrite) → 0。
//   * `cudaMemPoolCreate` 的 `maxSize`：0 / 1 / 1K / 1M / 1G / 4G → 0；
//     **≥ 1TB（1<<40）→ 官方与驱动都卡死**（实测 100% CPU 不返回）。
//     → 我们**保持驱动直通**（行为与官方一致），不做守卫；记录在
//       docs/runtime-surface.md 的「已知限制」。
//
// ════════════════════════════════════════════════════════════════════════════
// 六、⚠️ 唯一的宽度陷阱
// ════════════════════════════════════════════════════════════════════════════
//
// `cudaMemPoolExportToShareableHandle` / `cudaMemPoolImportFromShareableHandle`
// 的 `flags`：**runtime 是 `unsigned int`（4 字节）**，**驱动是 `unsigned long long`（8 字节）**
// → 转换时必须**零扩展**（`static_cast<unsigned long long>(flags)`）。
//
// ════════════════════════════════════════════════════════════════════════════
// 七、`cudaMemAllocationType` 的名字是「runtime 视角」，值是「驱动视角」
// ════════════════════════════════════════════════════════════════════════════
//
// runtime 的 `cudaMemAllocationTypePinned`(1) ↔ 驱动的 `CU_MEM_ALLOCATION_TYPE_PINNED`(1)；
// runtime 的 `cudaMemAllocationTypeManaged`(2) ↔ 驱动的 `CU_MEM_ALLOCATION_TYPE_MANAGED`(2)。
// **数值逐个相同** → 可以直传（下面用 static_assert 钉死）。
//
// ⚠️ **任务书 §八.5 的对照表把这一族写成了 `CU_MEM_LOCATION_TYPE_DEVICE/HOST`
//   —— 那是「位置类型」枚举，不是「分配类型」枚举。** 数值恰好都是 1/2，但
//   **对应的驱动枚举名错了**。本文件按 `CU_MEM_ALLOCATION_TYPE_*` 钉死。
//
// ════════════════════════════════════════════════════════════════════════════
// 八、驱动 API 全部 dlsym（硬约束）
// ════════════════════════════════════════════════════════════════════════════
//
// 构建期**绝不**引用 cuMem* —— 那会给产物新增 `NEEDED libcuda.so.1`
// → 违反 ADR-002。→ 运行时 `dlopen("libcuda.so.1")`（**库名**，不是绝对路径）
// + `dlsym`，进程内只解析一次（与 graph_capture_chain.cc / stream_launch_dispatch_event.cc
// / runtime_memcpy_2d3d.cc 同一套）。
//
// ════════════════════════════════════════════════════════════════════════════
// 九、注释风格的一条硬约束（PM 已实测的坑）
// ════════════════════════════════════════════════════════════════════════════
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义。它**不区分注释与代码** —— 注释里独占一行的
// 完整签名（且以 `{` 结尾）会被误判成「已实现的强定义」→ 弱符号兜底桩不再生成
// → 产物里直接缺这个符号 → 框架链接期起不来。
// 所以本文件只用 `//` 行注释，且注释里绝不写「独占一行的完整签名 + `{`」。

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <dlfcn.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <vector>

#include "common/driver_init.h"
#include "common/last_error.h"
#include "libcudart/memory/mempool.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

// ── 驱动 API 的函数指针类型（自己写，不依赖 cuda.h 的宏）───────────────────
//
// ⚠ cuda.h 里 cuMem* 一批入口会被 __CUDA_API_PTSZ 改名（per-thread default
//    stream 编译开关）。我们**自己写类型 + 用字符串 dlsym**，就完全不受那些宏影响。
using DrvAllocAsyncFn = CUresult (*)(CUdeviceptr*, size_t, CUstream);
using DrvFreeAsyncFn = CUresult (*)(CUdeviceptr, CUstream);
using DrvAllocFromPoolAsyncFn = CUresult (*)(CUdeviceptr*, size_t, CUmemoryPool, CUstream);
using DrvPoolCreateFn = CUresult (*)(CUmemoryPool*, const CUmemPoolProps*);
using DrvPoolDestroyFn = CUresult (*)(CUmemoryPool);
using DrvPoolSetAttributeFn = CUresult (*)(CUmemoryPool, CUmemPool_attribute, void*);
using DrvPoolGetAttributeFn = CUresult (*)(CUmemoryPool, CUmemPool_attribute, void*);
using DrvPoolTrimToFn = CUresult (*)(CUmemoryPool, size_t);
using DrvPoolSetAccessFn = CUresult (*)(CUmemoryPool, const CUmemAccessDesc*, size_t);
using DrvPoolGetAccessFn = CUresult (*)(CUmemAccess_flags*, CUmemoryPool, CUmemLocation*);
using DrvPoolExportPointerFn = CUresult (*)(CUmemPoolPtrExportData*, CUdeviceptr);
using DrvPoolImportPointerFn = CUresult (*)(CUdeviceptr*, CUmemoryPool, CUmemPoolPtrExportData*);
using DrvPoolExportToShareableHandleFn = CUresult (*)(void*, CUmemoryPool,
                                                      CUmemAllocationHandleType,
                                                      unsigned long long);
using DrvPoolImportFromShareableHandleFn = CUresult (*)(CUmemoryPool*, void*,
                                                        CUmemAllocationHandleType,
                                                        unsigned long long);
using DrvMemSetMemPoolFn = CUresult (*)(CUmemLocation*, CUmemAllocationType, CUmemoryPool);
using DrvMemGetMemPoolFn = CUresult (*)(CUmemoryPool*, CUmemLocation*, CUmemAllocationType);
using DrvMemGetDefaultMemPoolFn = CUresult (*)(CUmemoryPool*, CUmemLocation*,
                                              CUmemAllocationType);
using DrvDeviceGetMemPoolFn = CUresult (*)(CUmemoryPool*, CUdevice);
using DrvDeviceSetMemPoolFn = CUresult (*)(CUdevice, CUmemoryPool);
using DrvDeviceGetDefaultMemPoolFn = CUresult (*)(CUmemoryPool*, CUdevice);

// 驱动 API 的入口集合（全部 dlsym，构建期不链接）。
struct DriverMempoolApi {
  DrvAllocAsyncFn alloc_async = nullptr;
  DrvFreeAsyncFn free_async = nullptr;
  DrvAllocFromPoolAsyncFn alloc_from_pool_async = nullptr;
  DrvPoolCreateFn pool_create = nullptr;
  DrvPoolDestroyFn pool_destroy = nullptr;
  DrvPoolSetAttributeFn pool_set_attr = nullptr;
  DrvPoolGetAttributeFn pool_get_attr = nullptr;
  DrvPoolTrimToFn pool_trim = nullptr;
  DrvPoolSetAccessFn pool_set_access = nullptr;
  DrvPoolGetAccessFn pool_get_access = nullptr;
  DrvPoolExportPointerFn pool_export_ptr = nullptr;
  DrvPoolImportPointerFn pool_import_ptr = nullptr;
  DrvPoolExportToShareableHandleFn pool_export_handle = nullptr;
  DrvPoolImportFromShareableHandleFn pool_import_handle = nullptr;
  DrvMemSetMemPoolFn mem_set_pool = nullptr;
  DrvMemGetMemPoolFn mem_get_pool = nullptr;
  DrvMemGetDefaultMemPoolFn mem_get_default_pool = nullptr;
  DrvDeviceGetMemPoolFn device_get_pool = nullptr;
  DrvDeviceSetMemPoolFn device_set_pool = nullptr;
  DrvDeviceGetDefaultMemPoolFn device_get_default_pool = nullptr;
  bool ok = false;
};

// dlopen libcuda.so.1（进程内只做一次）。
//
// ⚠ RTLD_LOCAL：这一族不需要进全局作用域。
// ⚠ **不写绝对路径**：官方 Driver 由操作系统装在标准位置，动态链接器按
//   ld.so.cache 就能找到（实测本机 ldconfig 里有 libcuda.so.1 →
//   /usr/lib/wsl/lib/libcuda.so.1）。AGENTS.md §8.2 禁止在 src/ 里出现
//   硬编码的绝对路径与机器特定假设 → 用**库名**让加载器去解析。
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
//
// ⚠ 这 20 个驱动符号**都没有版本后缀变体**（实测 libcuda.so.1 的导出表：
//   每个符号恰好 1 个定义，无 _v2 / _v3）→ 直接用基名 dlsym。
const DriverMempoolApi& GetDriverApi() {
  static DriverMempoolApi api;
  static std::once_flag once;
  std::call_once(once, []() {
    void* handle = DriverHandle();
    if (handle == nullptr) {
      return;
    }
    api.alloc_async = reinterpret_cast<DrvAllocAsyncFn>(dlsym(handle, "cuMemAllocAsync"));
    api.free_async = reinterpret_cast<DrvFreeAsyncFn>(dlsym(handle, "cuMemFreeAsync"));
    api.alloc_from_pool_async =
        reinterpret_cast<DrvAllocFromPoolAsyncFn>(dlsym(handle, "cuMemAllocFromPoolAsync"));
    api.pool_create = reinterpret_cast<DrvPoolCreateFn>(dlsym(handle, "cuMemPoolCreate"));
    api.pool_destroy = reinterpret_cast<DrvPoolDestroyFn>(dlsym(handle, "cuMemPoolDestroy"));
    api.pool_set_attr =
        reinterpret_cast<DrvPoolSetAttributeFn>(dlsym(handle, "cuMemPoolSetAttribute"));
    api.pool_get_attr =
        reinterpret_cast<DrvPoolGetAttributeFn>(dlsym(handle, "cuMemPoolGetAttribute"));
    api.pool_trim = reinterpret_cast<DrvPoolTrimToFn>(dlsym(handle, "cuMemPoolTrimTo"));
    api.pool_set_access =
        reinterpret_cast<DrvPoolSetAccessFn>(dlsym(handle, "cuMemPoolSetAccess"));
    api.pool_get_access =
        reinterpret_cast<DrvPoolGetAccessFn>(dlsym(handle, "cuMemPoolGetAccess"));
    api.pool_export_ptr =
        reinterpret_cast<DrvPoolExportPointerFn>(dlsym(handle, "cuMemPoolExportPointer"));
    api.pool_import_ptr =
        reinterpret_cast<DrvPoolImportPointerFn>(dlsym(handle, "cuMemPoolImportPointer"));
    api.pool_export_handle = reinterpret_cast<DrvPoolExportToShareableHandleFn>(
        dlsym(handle, "cuMemPoolExportToShareableHandle"));
    api.pool_import_handle = reinterpret_cast<DrvPoolImportFromShareableHandleFn>(
        dlsym(handle, "cuMemPoolImportFromShareableHandle"));
    api.mem_set_pool = reinterpret_cast<DrvMemSetMemPoolFn>(dlsym(handle, "cuMemSetMemPool"));
    api.mem_get_pool = reinterpret_cast<DrvMemGetMemPoolFn>(dlsym(handle, "cuMemGetMemPool"));
    api.mem_get_default_pool =
        reinterpret_cast<DrvMemGetDefaultMemPoolFn>(dlsym(handle, "cuMemGetDefaultMemPool"));
    api.device_get_pool =
        reinterpret_cast<DrvDeviceGetMemPoolFn>(dlsym(handle, "cuDeviceGetMemPool"));
    api.device_set_pool =
        reinterpret_cast<DrvDeviceSetMemPoolFn>(dlsym(handle, "cuDeviceSetMemPool"));
    api.device_get_default_pool = reinterpret_cast<DrvDeviceGetDefaultMemPoolFn>(
        dlsym(handle, "cuDeviceGetDefaultMemPool"));
    api.ok = api.alloc_async != nullptr && api.free_async != nullptr &&
             api.alloc_from_pool_async != nullptr && api.pool_create != nullptr &&
             api.pool_destroy != nullptr && api.pool_set_attr != nullptr &&
             api.pool_get_attr != nullptr && api.pool_trim != nullptr &&
             api.pool_set_access != nullptr && api.pool_get_access != nullptr &&
             api.pool_export_ptr != nullptr && api.pool_import_ptr != nullptr &&
             api.pool_export_handle != nullptr && api.pool_import_handle != nullptr &&
             api.mem_set_pool != nullptr && api.mem_get_pool != nullptr &&
             api.mem_get_default_pool != nullptr && api.device_get_pool != nullptr &&
             api.device_set_pool != nullptr && api.device_get_default_pool != nullptr;
  });
  return api;
}

// ── CUresult → cudaError_t ──────────────────────────────────────────────────
//
// 驱动的 CUresult 与 runtime 的 cudaError_t **不是一套码**，但**数值上**这一族
// 可能返回的那些是逐个相同的（实测：0 / 1 / 2 / 101 / 400 / 401 / 800 / 801 / 999
// 两侧完全一致）。→ 下面用 static_assert 把这件事变成**编译期事实**
//   （换 CUDA 版本时若数值漂了，编译期就会报错，而不是运行时静默返回错码）。
static_assert(static_cast<int>(CUDA_SUCCESS) == static_cast<int>(cudaSuccess),
              "CUDA_SUCCESS 必须与 cudaSuccess 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_VALUE) ==
                  static_cast<int>(cudaErrorInvalidValue),
              "CUDA_ERROR_INVALID_VALUE 必须与 cudaErrorInvalidValue 同值");
static_assert(static_cast<int>(CUDA_ERROR_OUT_OF_MEMORY) ==
                  static_cast<int>(cudaErrorMemoryAllocation),
              "CUDA_ERROR_OUT_OF_MEMORY 必须与 cudaErrorMemoryAllocation 同值");
static_assert(static_cast<int>(CUDA_ERROR_NOT_INITIALIZED) ==
                  static_cast<int>(cudaErrorInitializationError),
              "CUDA_ERROR_NOT_INITIALIZED 必须与 cudaErrorInitializationError 同值");
static_assert(static_cast<int>(CUDA_ERROR_NO_DEVICE) == static_cast<int>(cudaErrorNoDevice),
              "CUDA_ERROR_NO_DEVICE 必须与 cudaErrorNoDevice 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_DEVICE) ==
                  static_cast<int>(cudaErrorInvalidDevice),
              "CUDA_ERROR_INVALID_DEVICE 必须与 cudaErrorInvalidDevice 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_CONTEXT) ==
                  static_cast<int>(cudaErrorDeviceUninitialized),
              "CUDA_ERROR_INVALID_CONTEXT 必须与 cudaErrorDeviceUninitialized 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_HANDLE) ==
                  static_cast<int>(cudaErrorInvalidResourceHandle),
              "CUDA_ERROR_INVALID_HANDLE 必须与 cudaErrorInvalidResourceHandle 同值");
static_assert(static_cast<int>(CUDA_ERROR_ILLEGAL_STATE) == static_cast<int>(cudaErrorIllegalState),
              "CUDA_ERROR_ILLEGAL_STATE 必须与 cudaErrorIllegalState 同值");
static_assert(static_cast<int>(CUDA_ERROR_NOT_PERMITTED) ==
                  static_cast<int>(cudaErrorNotPermitted),
              "CUDA_ERROR_NOT_PERMITTED 必须与 cudaErrorNotPermitted 同值");
static_assert(static_cast<int>(CUDA_ERROR_NOT_SUPPORTED) ==
                  static_cast<int>(cudaErrorNotSupported),
              "CUDA_ERROR_NOT_SUPPORTED 必须与 cudaErrorNotSupported 同值");
static_assert(static_cast<int>(CUDA_ERROR_UNKNOWN) == static_cast<int>(cudaErrorUnknown),
              "CUDA_ERROR_UNKNOWN 必须与 cudaErrorUnknown 同值");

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
      case CUDA_ERROR_NO_DEVICE:
        return cudaErrorNoDevice;
      case CUDA_ERROR_INVALID_DEVICE:
        return cudaErrorInvalidDevice;
      case CUDA_ERROR_INVALID_CONTEXT:
        return cudaErrorDeviceUninitialized;
      case CUDA_ERROR_INVALID_HANDLE:
        return cudaErrorInvalidResourceHandle;
      case CUDA_ERROR_ILLEGAL_STATE:
        return cudaErrorIllegalState;
      case CUDA_ERROR_NOT_PERMITTED:
        return cudaErrorNotPermitted;
      case CUDA_ERROR_NOT_SUPPORTED:
        return cudaErrorNotSupported;
      case CUDA_ERROR_UNKNOWN:
        return cudaErrorUnknown;
      default:
        // 其余的码：驱动的 CUresult 与 runtime 的 cudaError_t 数值逐个相同
        // （两套枚举是刻意对齐的；本批实测 101 / 400 / 801 全部同值）。
        return static_cast<cudaError_t>(static_cast<int>(result));
    }
  }();
  ::opencuda::error::SetThreadLastError(oc_mapped_);
  return oc_mapped_;
}

// ════════════════════════════════════════════════════════════════════════════
// 布局钉死（换 CUDA 版本时若布局漂了，编译期就报错）
// ════════════════════════════════════════════════════════════════════════════

// 不透明句柄：runtime 与 driver 必须是**同一个类型** → 可以直接互传。
static_assert(std::is_same<cudaMemPool_t, CUmemoryPool>::value,
              "cudaMemPool_t 必须就是 CUmemoryPool（同一个不透明指针类型）");
static_assert(std::is_same<cudaStream_t, CUstream>::value,
              "cudaStream_t 必须就是 CUstream（同一个不透明指针类型）");
static_assert(sizeof(CUdeviceptr) == sizeof(void*),
              "CUdeviceptr 与 void* 必须同宽（否则出参转换会丢字节）");
static_assert(std::is_same<CUdevice, int>::value, "CUdevice 必须就是 int");

// 池属性：两侧宽度与偏移**完全一致**（PM 已用 nvcc 实测，本批复核通过）。
// → 仍然**逐字段搬**（不 memcpy 整个结构体）：换 CUDA 版本时它会变。
static_assert(sizeof(cudaMemPoolProps) == sizeof(CUmemPoolProps),
              "cudaMemPoolProps 与 CUmemPoolProps 必须同尺寸");
static_assert(offsetof(cudaMemPoolProps, allocType) == offsetof(CUmemPoolProps, allocType),
              "allocType 偏移必须一致");
static_assert(offsetof(cudaMemPoolProps, handleTypes) == offsetof(CUmemPoolProps, handleTypes),
              "handleTypes 偏移必须一致");
static_assert(offsetof(cudaMemPoolProps, location) == offsetof(CUmemPoolProps, location),
              "location 偏移必须一致");
static_assert(offsetof(cudaMemPoolProps, win32SecurityAttributes) ==
                  offsetof(CUmemPoolProps, win32SecurityAttributes),
              "win32SecurityAttributes 偏移必须一致");
static_assert(offsetof(cudaMemPoolProps, maxSize) == offsetof(CUmemPoolProps, maxSize),
              "maxSize 偏移必须一致");
static_assert(offsetof(cudaMemPoolProps, usage) == offsetof(CUmemPoolProps, usage),
              "usage 偏移必须一致");
static_assert(offsetof(cudaMemPoolProps, reserved) == offsetof(CUmemPoolProps, reserved),
              "reserved 偏移必须一致");
static_assert(sizeof(cudaMemPoolProps::reserved) == sizeof(CUmemPoolProps::reserved),
              "reserved 数组长度必须一致");

// 访问描述符
static_assert(sizeof(cudaMemAccessDesc) == sizeof(CUmemAccessDesc),
              "cudaMemAccessDesc 与 CUmemAccessDesc 必须同尺寸");
static_assert(offsetof(cudaMemAccessDesc, location) == offsetof(CUmemAccessDesc, location),
              "cudaMemAccessDesc.location 偏移必须一致");
static_assert(offsetof(cudaMemAccessDesc, flags) == offsetof(CUmemAccessDesc, flags),
              "cudaMemAccessDesc.flags 偏移必须一致");

// 位置
static_assert(sizeof(cudaMemLocation) == sizeof(CUmemLocation),
              "cudaMemLocation 与 CUmemLocation 必须同尺寸");
static_assert(offsetof(cudaMemLocation, type) == offsetof(CUmemLocation, type),
              "cudaMemLocation.type 偏移必须一致");
static_assert(offsetof(cudaMemLocation, id) == offsetof(CUmemLocation, id),
              "cudaMemLocation.id 偏移必须一致");

// 导出数据（两侧都是 `unsigned char reserved[64]` 的不透明块）
static_assert(sizeof(cudaMemPoolPtrExportData) == sizeof(CUmemPoolPtrExportData),
              "cudaMemPoolPtrExportData 与 CUmemPoolPtrExportData 必须同尺寸");
static_assert(offsetof(cudaMemPoolPtrExportData, reserved) ==
                  offsetof(CUmemPoolPtrExportData, reserved),
              "cudaMemPoolPtrExportData.reserved 偏移必须一致");
static_assert(sizeof(cudaMemPoolPtrExportData::reserved) ==
                  sizeof(CUmemPoolPtrExportData::reserved),
              "reserved 数组长度必须一致");

// ── 枚举：runtime 与 driver 的取值必须逐个相同 → 可以直传 ──────────────────
//
// ⚠ `cudaMemAllocationType` 的**名字是 runtime 视角**（Pinned / Managed），
//   对应驱动的 `CU_MEM_ALLOCATION_TYPE_PINNED / _MANAGED`（不是 LOCATION_TYPE！）。
static_assert(static_cast<int>(cudaMemAllocationTypeInvalid) ==
                  static_cast<int>(CU_MEM_ALLOCATION_TYPE_INVALID),
              "分配类型 Invalid 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemAllocationTypePinned) ==
                  static_cast<int>(CU_MEM_ALLOCATION_TYPE_PINNED),
              "分配类型 Pinned 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemAllocationTypeManaged) ==
                  static_cast<int>(CU_MEM_ALLOCATION_TYPE_MANAGED),
              "分配类型 Managed 的枚举值必须一致");

static_assert(static_cast<int>(cudaMemAccessFlagsProtNone) ==
                  static_cast<int>(CU_MEM_ACCESS_FLAGS_PROT_NONE),
              "访问标志 ProtNone 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemAccessFlagsProtRead) ==
                  static_cast<int>(CU_MEM_ACCESS_FLAGS_PROT_READ),
              "访问标志 ProtRead 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemAccessFlagsProtReadWrite) ==
                  static_cast<int>(CU_MEM_ACCESS_FLAGS_PROT_READWRITE),
              "访问标志 ProtReadWrite 的枚举值必须一致");

static_assert(static_cast<int>(cudaMemHandleTypeNone) == static_cast<int>(CU_MEM_HANDLE_TYPE_NONE),
              "句柄类型 None 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemHandleTypePosixFileDescriptor) ==
                  static_cast<int>(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR),
              "句柄类型 PosixFileDescriptor 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemHandleTypeWin32) ==
                  static_cast<int>(CU_MEM_HANDLE_TYPE_WIN32),
              "句柄类型 Win32 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemHandleTypeWin32Kmt) ==
                  static_cast<int>(CU_MEM_HANDLE_TYPE_WIN32_KMT),
              "句柄类型 Win32Kmt 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemHandleTypeFabric) ==
                  static_cast<int>(CU_MEM_HANDLE_TYPE_FABRIC),
              "句柄类型 Fabric 的枚举值必须一致");

static_assert(static_cast<int>(cudaMemLocationTypeInvalid) ==
                  static_cast<int>(CU_MEM_LOCATION_TYPE_INVALID),
              "位置类型 Invalid 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemLocationTypeNone) ==
                  static_cast<int>(CU_MEM_LOCATION_TYPE_NONE),
              "位置类型 None 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemLocationTypeDevice) ==
                  static_cast<int>(CU_MEM_LOCATION_TYPE_DEVICE),
              "位置类型 Device 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemLocationTypeHost) ==
                  static_cast<int>(CU_MEM_LOCATION_TYPE_HOST),
              "位置类型 Host 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemLocationTypeHostNuma) ==
                  static_cast<int>(CU_MEM_LOCATION_TYPE_HOST_NUMA),
              "位置类型 HostNuma 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemLocationTypeHostNumaCurrent) ==
                  static_cast<int>(CU_MEM_LOCATION_TYPE_HOST_NUMA_CURRENT),
              "位置类型 HostNumaCurrent 的枚举值必须一致");

static_assert(static_cast<int>(cudaMemPoolReuseFollowEventDependencies) ==
                  static_cast<int>(CU_MEMPOOL_ATTR_REUSE_FOLLOW_EVENT_DEPENDENCIES),
              "池属性 ReuseFollowEventDependencies 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemPoolReuseAllowOpportunistic) ==
                  static_cast<int>(CU_MEMPOOL_ATTR_REUSE_ALLOW_OPPORTUNISTIC),
              "池属性 ReuseAllowOpportunistic 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemPoolReuseAllowInternalDependencies) ==
                  static_cast<int>(CU_MEMPOOL_ATTR_REUSE_ALLOW_INTERNAL_DEPENDENCIES),
              "池属性 ReuseAllowInternalDependencies 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemPoolAttrReleaseThreshold) ==
                  static_cast<int>(CU_MEMPOOL_ATTR_RELEASE_THRESHOLD),
              "池属性 ReleaseThreshold 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemPoolAttrReservedMemCurrent) ==
                  static_cast<int>(CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT),
              "池属性 ReservedMemCurrent 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemPoolAttrReservedMemHigh) ==
                  static_cast<int>(CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH),
              "池属性 ReservedMemHigh 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemPoolAttrUsedMemCurrent) ==
                  static_cast<int>(CU_MEMPOOL_ATTR_USED_MEM_CURRENT),
              "池属性 UsedMemCurrent 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemPoolAttrUsedMemHigh) ==
                  static_cast<int>(CU_MEMPOOL_ATTR_USED_MEM_HIGH),
              "池属性 UsedMemHigh 的枚举值必须一致");

// ── ABI 守卫：我们的 20 个入口的**参数类型**必须与官方声明逐字一致 ─────────
//
// 「我们的参数类型 == 官方声明的参数类型」→ 抄错字段就是**编译错误**，
// 不会变成静默的 ABI 漂移。
static_assert(std::is_same<decltype(&::cudaMallocAsync),
                           cudaError_t (*)(void**, size_t, cudaStream_t)>::value,
              "cudaMallocAsync 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaFreeAsync),
                           cudaError_t (*)(void*, cudaStream_t)>::value,
              "cudaFreeAsync 的参数类型必须与官方声明逐字一致");
static_assert(
    std::is_same<decltype(&::cudaMallocFromPoolAsync),
                 cudaError_t (*)(void**, size_t, cudaMemPool_t, cudaStream_t)>::value,
    "cudaMallocFromPoolAsync 的参数类型必须与官方声明逐字一致");
static_assert(
    std::is_same<decltype(&::cudaMemPoolCreate),
                 cudaError_t (*)(cudaMemPool_t*, const struct cudaMemPoolProps*)>::value,
    "cudaMemPoolCreate 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaMemPoolDestroy), cudaError_t (*)(cudaMemPool_t)>::value,
              "cudaMemPoolDestroy 的参数类型必须与官方声明逐字一致");
static_assert(
    std::is_same<decltype(&::cudaMemPoolSetAttribute),
                 cudaError_t (*)(cudaMemPool_t, enum cudaMemPoolAttr, void*)>::value,
    "cudaMemPoolSetAttribute 的参数类型必须与官方声明逐字一致");
static_assert(
    std::is_same<decltype(&::cudaMemPoolGetAttribute),
                 cudaError_t (*)(cudaMemPool_t, enum cudaMemPoolAttr, void*)>::value,
    "cudaMemPoolGetAttribute 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaMemPoolTrimTo),
                           cudaError_t (*)(cudaMemPool_t, size_t)>::value,
              "cudaMemPoolTrimTo 的参数类型必须与官方声明逐字一致");
static_assert(
    std::is_same<decltype(&::cudaMemPoolSetAccess),
                 cudaError_t (*)(cudaMemPool_t, const struct cudaMemAccessDesc*, size_t)>::value,
    "cudaMemPoolSetAccess 的参数类型必须与官方声明逐字一致");
static_assert(
    std::is_same<decltype(&::cudaMemPoolGetAccess),
                 cudaError_t (*)(enum cudaMemAccessFlags*, cudaMemPool_t,
                                 struct cudaMemLocation*)>::value,
    "cudaMemPoolGetAccess 的参数类型必须与官方声明逐字一致");
static_assert(
    std::is_same<decltype(&::cudaMemPoolExportPointer),
                 cudaError_t (*)(struct cudaMemPoolPtrExportData*, void*)>::value,
    "cudaMemPoolExportPointer 的参数类型必须与官方声明逐字一致");
static_assert(
    std::is_same<decltype(&::cudaMemPoolImportPointer),
                 cudaError_t (*)(void**, cudaMemPool_t, struct cudaMemPoolPtrExportData*)>::value,
    "cudaMemPoolImportPointer 的参数类型必须与官方声明逐字一致");
static_assert(
    std::is_same<decltype(&::cudaMemPoolExportToShareableHandle),
                 cudaError_t (*)(void*, cudaMemPool_t, enum cudaMemAllocationHandleType,
                                 unsigned int)>::value,
    "cudaMemPoolExportToShareableHandle 的参数类型必须与官方声明逐字一致");
static_assert(
    std::is_same<decltype(&::cudaMemPoolImportFromShareableHandle),
                 cudaError_t (*)(cudaMemPool_t*, void*, enum cudaMemAllocationHandleType,
                                 unsigned int)>::value,
    "cudaMemPoolImportFromShareableHandle 的参数类型必须与官方声明逐字一致");
static_assert(
    std::is_same<decltype(&::cudaMemSetMemPool),
                 cudaError_t (*)(struct cudaMemLocation*, enum cudaMemAllocationType,
                                 cudaMemPool_t)>::value,
    "cudaMemSetMemPool 的参数类型必须与官方声明逐字一致");
static_assert(
    std::is_same<decltype(&::cudaMemGetMemPool),
                 cudaError_t (*)(cudaMemPool_t*, struct cudaMemLocation*,
                                 enum cudaMemAllocationType)>::value,
    "cudaMemGetMemPool 的参数类型必须与官方声明逐字一致");
static_assert(
    std::is_same<decltype(&::cudaMemGetDefaultMemPool),
                 cudaError_t (*)(cudaMemPool_t*, struct cudaMemLocation*,
                                 enum cudaMemAllocationType)>::value,
    "cudaMemGetDefaultMemPool 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaDeviceGetMemPool),
                           cudaError_t (*)(cudaMemPool_t*, int)>::value,
              "cudaDeviceGetMemPool 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaDeviceSetMemPool),
                           cudaError_t (*)(int, cudaMemPool_t)>::value,
              "cudaDeviceSetMemPool 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaDeviceGetDefaultMemPool),
                           cudaError_t (*)(cudaMemPool_t*, int)>::value,
              "cudaDeviceGetDefaultMemPool 的参数类型必须与官方声明逐字一致");

// ════════════════════════════════════════════════════════════════════════════
// 通用小工具
// ════════════════════════════════════════════════════════════════════════════

// runtime 的流句柄 → 驱动的流句柄。
//
// ⚠ **默认流的映射是实测出来的**（见文件头 §五）：runtime 的 stream == 0
//   （cudaStreamDefault）在**非 _ptsz 入口**里指的是 **legacy 默认流**
//   → 映射成 CU_STREAM_LEGACY(0x1)。
//   实测：驱动对 CU_STREAM_LEGACY(1) 与 NULL(0) 的行为**完全一致**
//   （cudaMallocAsync / cudaFreeAsync / cudaMallocFromPoolAsync 共 10 种组合
//    全部返回 0）→ 两种映射都对，但统一用 LEGACY（与 SA-0032/0035/0036 一致，
//   避免同一进程里出现两种语义）。
CUstream TranslateStream(cudaStream_t stream) {
  if (stream == nullptr) {
    return CU_STREAM_LEGACY;
  }
  if (stream == reinterpret_cast<cudaStream_t>(CU_STREAM_LEGACY)) {
    return CU_STREAM_LEGACY;
  }
  if (stream == reinterpret_cast<cudaStream_t>(CU_STREAM_PER_THREAD)) {
    return CU_STREAM_PER_THREAD;
  }
  return reinterpret_cast<CUstream>(stream);
}

// runtime 的位置 → 驱动的位置（**逐字段搬**）。
CUmemLocation ToDriverLocation(const struct cudaMemLocation& in) {
  CUmemLocation out;
  std::memset(&out, 0, sizeof(out));
  out.type = static_cast<CUmemLocationType>(static_cast<int>(in.type));
  out.id = in.id;
  return out;
}

// runtime 的池属性 → 驱动的池属性（**逐字段搬**，含 reserved[]）。
CUmemPoolProps ToDriverPoolProps(const struct cudaMemPoolProps& in) {
  CUmemPoolProps out;
  std::memset(&out, 0, sizeof(out));
  out.allocType = static_cast<CUmemAllocationType>(static_cast<int>(in.allocType));
  out.handleTypes = static_cast<CUmemAllocationHandleType>(static_cast<int>(in.handleTypes));
  out.location = ToDriverLocation(in.location);
  out.win32SecurityAttributes = in.win32SecurityAttributes;
  out.maxSize = in.maxSize;
  out.usage = in.usage;
  // reserved[] 逐字节搬（两侧都是 54 字节，见上面的 static_assert）。
  for (size_t i = 0; i < sizeof(out.reserved); ++i) {
    out.reserved[i] = in.reserved[i];
  }
  return out;
}

// runtime 的访问描述符 → 驱动的访问描述符（**逐字段搬**）。
CUmemAccessDesc ToDriverAccessDesc(const struct cudaMemAccessDesc& in) {
  CUmemAccessDesc out;
  std::memset(&out, 0, sizeof(out));
  out.location = ToDriverLocation(in.location);
  out.flags = static_cast<CUmemAccess_flags>(static_cast<int>(in.flags));
  return out;
}

// `location` 是否落在「官方与驱动都会段错误」的组合里。
//
// ⚠ **只有 `type == Device && id < 0` 会崩**（实测）：
//   {Host, 任意 id} → 0（Host 的 id 被完全忽略）
//   {HostNuma, -1}  → 1（不崩）
//   {Device, -1}    → **段错误**（cudaMemSet/Get/GetDefaultMemPool 三个入口）
bool IsCrashingLocation(const struct cudaMemLocation* location) {
  if (location == nullptr) {
    return false;  // NULL 由调用方自己按官方的 1 处理
  }
  return static_cast<int>(location->type) == static_cast<int>(cudaMemLocationTypeDevice) &&
         location->id < 0;
}

// ── 观测钩子的计数 ──────────────────────────────────────────────────────────
std::atomic<uint64_t>& LocalCallCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

}  // namespace

namespace opencuda {
namespace cudart {

uint64_t MempoolLocalCallCount() {
  return LocalCallCounter().load(std::memory_order_relaxed);
}

}  // namespace cudart
}  // namespace opencuda

// ── C 链接的观测钩子（版本脚本只导出 `cuda*` / `__cuda*` / `opencuda_*`）────
//
// ⚠ 与 `opencuda_cudart_graph_capture_local_count` /
//   `opencuda_cudart_ipc_p2p_local_count` /
//   `opencuda_cudart_stream_launch_dispatch_event_local_count` 同一套做法：
//   单元测试用它证明「走的是本地路径（驱动 API 直通）」而不是「转发给官方」
//   —— 这两条路径的**返回值完全一样**，光看结果无法区分。
//
// ⚠ 这个名字**不以 `cuda` / `__cuda` / `cublas` / `cublasLt` / `cudnn` 开头**
//   → `tools/forward/gen_forwarders.py` 的 `library_of_symbol()` 认不出它
//   → 不会被误当成「已实现的 CUDA 符号」。
extern "C" unsigned long long opencuda_cudart_mempool_local_count(void) {
  return static_cast<unsigned long long>(LocalCallCounter().load(std::memory_order_relaxed));
}

// ════════════════════════════════════════════════════════════════════════════
// 20 个公开入口
//
// ⚠️ **每个入口都先调 `::opencuda::common::EnsureDriverInitialized()`**
//    （SA-0039 立的规矩，修 ISSUE-0001）：
//    官方 runtime 会**惰性**初始化驱动；我们直连驱动 → 若某符号是进程的第一个
//    CUDA 调用，驱动还没初始化 → 返回 3/201，而官方返回业务错误码。
//    **本批实测**（独立进程 + 只调一个符号）：不初始化时 `cuMemAllocAsync` 返回 **3**；
//    初始化后本批 20 个驱动入口**全部**返回业务码（0/1/801），无一返回 3/201。
//
// ⚠️ 签名**写在一行**（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
// ════════════════════════════════════════════════════════════════════════════

// ── cudaMallocAsync ─────────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:7839）：从当前设备的默认池里按流序分配。
//
// 实测（见文件头 §五）：
//   devPtr == NULL                → 1
//   size == 0                     → **0**，且 `*devPtr` 被写成 **NULL**
//   size == SIZE_MAX / 1TB        → 2（cudaErrorMemoryAllocation）
//   devPtr=NULL + size=0          → 1  → **devPtr 先于 size 被校验**
//   stream == 0（legacy）         → 0
extern "C" cudaError_t cudaMallocAsync(void **devPtr, size_t size, cudaStream_t hStream) {
  OPENCUDA_RECORD_LOCAL(cudaMallocAsync);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // ⚠ 出参为空：官方返回 1（且**先于** size 被校验）→ 这里显式挡一道。
  //   不能把 nullptr 交给驱动之外再转换（我们需要一个局部 CUdeviceptr 中转）。
  if (devPtr == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  const DriverMempoolApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  CUdeviceptr dptr = 0;
  const cudaError_t rc = ToCudaError(api.alloc_async(&dptr, size, TranslateStream(hStream)));
  if (rc != cudaSuccess) {
    return rc;  // ⚠ 失败时**不写**出参（保持调用方原值）
  }
  // 成功才写回：size == 0 时官方写的是 NULL（实测），这里自然一致。
  *devPtr = reinterpret_cast<void*>(static_cast<uintptr_t>(dptr));
  return cudaSuccess;
}

// ── cudaFreeAsync ───────────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:7865）：把释放操作插进流里。
//
// 实测：
//   devPtr == NULL                        → **0**（空指针是合法 no-op）
//   devPtr == 主机栈指针                  → 1
//   devPtr == cudaMalloc 出来的（非池）   → 0（然后再 cudaFree 会崩 —— 不进差分）
//   重复 free 同一池指针                  → 1
//   池指针 + legacy 流                    → 0（10 种流组合全部 0）
// → **没有任何「必须自己挡」的参数** → 纯直通。
extern "C" cudaError_t cudaFreeAsync(void *devPtr, cudaStream_t hStream) {
  OPENCUDA_RECORD_LOCAL(cudaFreeAsync);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverMempoolApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.free_async(reinterpret_cast<CUdeviceptr>(devPtr),
                                    TranslateStream(hStream)));
}

// ── cudaMallocFromPoolAsync ─────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:8189）：从**指定**池里按流序分配。
//
// 实测：
//   ptr == NULL / pool == NULL  → 1
//   size == 0                   → **0**，`*ptr` 写成 NULL
//   size == SIZE_MAX            → 2
//   三者同时非法                → 1  → ptr / pool 都先于 size
extern "C" cudaError_t cudaMallocFromPoolAsync(void **ptr, size_t size, cudaMemPool_t memPool, cudaStream_t stream) {
  OPENCUDA_RECORD_LOCAL(cudaMallocFromPoolAsync);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (ptr == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  const DriverMempoolApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  CUdeviceptr dptr = 0;
  const cudaError_t rc = ToCudaError(api.alloc_from_pool_async(
      &dptr, size, reinterpret_cast<CUmemoryPool>(memPool), TranslateStream(stream)));
  if (rc != cudaSuccess) {
    return rc;
  }
  *ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(dptr));
  return cudaSuccess;
}

// ── cudaMemPoolCreate ───────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:8061）：建一个池。
//
// 实测（§九.3 的组合矩阵）：
//   allocType：Pinned(1) → 可用；Invalid(0)/3/99/-1/MAX → 1；**Managed(2) → 801**
//   handleTypes：本机**任何非 0 值都 → 1**（cudaDevAttrMemPoolSupportedHandleTypes = 0）
//   location.type：Device(1)/Host(2)/HostNuma(3) → 0；None/Invalid(0)/HostNumaCurrent(4)/99 → 1
//   location.id（type=Device）：0 → 0；1/99/-1 → 1（单卡）
//   maxSize：0/1/1K/1M/1G/4G → 0；**≥ 1TB → 卡死**（官方与驱动都一样）
//   usage：任意值都 → 0（**不校验**）
//   win32SecurityAttributes：非 NULL 也 → 0（Linux 上忽略）
//   reserved[]：非 0 → 1
//   poolProps == NULL / memPool == NULL → 1
extern "C" cudaError_t cudaMemPoolCreate(cudaMemPool_t *memPool, const struct cudaMemPoolProps *poolProps) {
  OPENCUDA_RECORD_LOCAL(cudaMemPoolCreate);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // ⚠ poolProps 为 NULL：官方返回 1（不解引用）→ 我们**不能**去转换它。
  //   （与 memPool 同时为 NULL 也是 1 —— 两者顺序无所谓。）
  if (poolProps == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  const DriverMempoolApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // ⚠ `memPool` 原样透传（NULL 也透传 → 驱动返回 1，与官方一致）。
  //   `cudaMemPool_t*` 与 `CUmemoryPool*` 是同一个类型（见上面的 is_same 断言）。
  const CUmemPoolProps props = ToDriverPoolProps(*poolProps);
  return ToCudaError(api.pool_create(reinterpret_cast<CUmemoryPool*>(memPool), &props));
}

// ── cudaMemPoolDestroy ──────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:8083）。
//
// 实测：
//   正常销毁自建池        → 0
//   pool == NULL          → 1
//   销毁**默认池**        → **1**（会失败 —— 默认池不归调用方所有）
//   销毁设备**当前**池    → **1**
//   重复销毁（悬垂句柄）  → 1（不崩；⚠ use-after-free，**不进差分**）
extern "C" cudaError_t cudaMemPoolDestroy(cudaMemPool_t memPool) {
  OPENCUDA_RECORD_LOCAL(cudaMemPoolDestroy);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverMempoolApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.pool_destroy(reinterpret_cast<CUmemoryPool>(memPool)));
}

// ── cudaMemPoolSetAttribute ─────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:7934）。
//
// 实测：
//   可写 attr：1/2/3（int）、4（u64）、**6**（ReservedMemHigh）、**8**（UsedMemHigh）
//   只读 attr：5（ReservedMemCurrent）、7（UsedMemCurrent）、9..40 → 1
//   attr 0 / 99 / -1 → 1
//   pool == NULL   → 1
//   **value == NULL → 官方与驱动都段错误** → 我们显式返回 1（不崩）。
//   校验顺序：pool → value → attr（`NULL pool + NULL value` → 1；
//             `合法 pool + attr=99 + NULL value` → 官方崩，说明 value 先于 attr）
extern "C" cudaError_t cudaMemPoolSetAttribute(cudaMemPool_t memPool, enum cudaMemPoolAttr attr, void *value) {
  OPENCUDA_RECORD_LOCAL(cudaMemPoolSetAttribute);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // ⚠ value 为 NULL：官方与驱动**都段错误**（实测）→ 显式挡一道，返回
  //   cudaErrorInvalidValue(1)。理由：一个库因为参数为空就崩是内存安全缺陷。
  //   （注意：pool 为 NULL 时官方也返回 1，所以这个守卫的**位置**不影响已观测到的
  //    任何一个官方返回码 —— 官方在 pool==NULL 时返回 1，在 value==NULL 时崩，
  //    我们统一返回 1。）
  if (value == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  const DriverMempoolApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // ⚠ `value` **原样透传**：驱动自己知道每个 attr 的值宽度（int 4 字节 /
  //   cuuint64_t 8 字节，实测官方与驱动写的字节数完全一致）。
  //   `attr` 越界值（0/99/-1）原样直传 → 驱动自己校验 → 返回 1（与官方一致）。
  return ToCudaError(api.pool_set_attr(reinterpret_cast<CUmemoryPool>(memPool),
                                       static_cast<CUmemPool_attribute>(static_cast<int>(attr)),
                                       value));
}

// ── cudaMemPoolGetAttribute ─────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:7982）。
//
// 实测：
//   合法 attr 范围 **1..15**（0 与 ≥16 → 1）
//   写入宽度：1/2/3/9..15 写 **4 字节**（int）；4..8 写 **8 字节**（cuuint64_t）
//   默认值（新建池 / 默认池）：1/2/3 = **1**；4..8 = **0**
//   pool == NULL / value == NULL → 1（**不崩**）
//   校验顺序：pool → value → attr
extern "C" cudaError_t cudaMemPoolGetAttribute(cudaMemPool_t memPool, enum cudaMemPoolAttr attr, void *value) {
  OPENCUDA_RECORD_LOCAL(cudaMemPoolGetAttribute);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverMempoolApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // ⚠ `value` **原样透传**（官方在 value==NULL 时返回 1，不崩 → 驱动也一样）。
  return ToCudaError(api.pool_get_attr(reinterpret_cast<CUmemoryPool>(memPool),
                                       static_cast<CUmemPool_attribute>(static_cast<int>(attr)),
                                       value));
}

// ── cudaMemPoolTrimTo ───────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:7890）：把池里多余的内存还给 OS。
//
// 实测：minBytesToKeep = 0 / SIZE_MAX → 0；pool == NULL → 1；默认池也能 trim → 0。
extern "C" cudaError_t cudaMemPoolTrimTo(cudaMemPool_t memPool, size_t minBytesToKeep) {
  OPENCUDA_RECORD_LOCAL(cudaMemPoolTrimTo);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverMempoolApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(
      api.pool_trim(reinterpret_cast<CUmemoryPool>(memPool), minBytesToKeep));
}

// ── cudaMemPoolSetAccess ────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:7997）：设置别的设备/主机对池的访问权限。
//
// ⚠️ **本批唯一一处「官方 ≠ 驱动」需要显式处理的地方**（见文件头 §三 差异 1）：
//   `cudaMemPoolSetAccess(合法池, NULL, 0)` → 官方 **0**，驱动 **1**。
//   → 必须短路返回 cudaSuccess，且**不能**无条件短路（pool==NULL 时官方是 1）。
//
// 实测（其余）：
//   count == 0 + 合法 descList           → 0
//   descList == NULL + count == 1        → 官方**段错误** / 驱动 1 → 我们 1（不崩）
//   pool == NULL + descList == NULL + 1  → 官方**段错误** / 驱动 1 → 我们 1（不崩）
//   pool == NULL + descList == NULL + 0  → **1**（池先被校验）
//   flags：0 → **101**；1(ProtRead) → **801**；2/4/5/99/-1 → 1；3 → 0
//   location.type：Device → 可用；Host/None/99 → **801**
//   location.id：0 → 0；99/-1 → **101**
//   count：1/2/4/8 → 0；16..65536 → **801**；1<<20 → 越界读后**段错误**（不进差分）
//   count == SIZE_MAX                     → 官方 2 / 驱动 801（**已知差异**，不处理）
extern "C" cudaError_t cudaMemPoolSetAccess(cudaMemPool_t memPool, const struct cudaMemAccessDesc *descList, size_t count) {
  OPENCUDA_RECORD_LOCAL(cudaMemPoolSetAccess);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // ⚠️ **官方与驱动的唯一差异**（实测，重复验证两次）：
  //   官方 `cudaMemPoolSetAccess(合法池, NULL, 0)` → **0**（纯 no-op，连驱动都不调）
  //   驱动 `cuMemPoolSetAccess(合法池, NULL, 0)`   → **1**
  //   → 短路返回成功。**必须带 `memPool != NULL`**：`cudaMemPoolSetAccess(NULL, NULL, 0)`
  //     官方返回 **1**（池句柄先被校验）。
  if (memPool != nullptr && descList == nullptr && count == 0) {
    return cudaSuccess;
  }
  const DriverMempoolApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // `descList == NULL` 且 count != 0：官方**段错误**，驱动返回 1。
  //   → 我们把 nullptr 原样交给驱动（驱动自己挡，返回 1，不崩）。
  if (descList == nullptr) {
    return ToCudaError(
        api.pool_set_access(reinterpret_cast<CUmemoryPool>(memPool), nullptr, count));
  }
  // ⚠ 描述符是**数组**（count 个）→ 逐元素搬进一个临时 vector（不 memcpy 整块）。
  //   count 可能非常大（实测官方会越界读后崩）→ 这里**不做**任何「count 上限」的
  //   猜测性裁剪（AGENTS.md §11.4「不要猜」）：官方在 count 很大时本来就会崩，
  //   我们与它保持一致的行为边界（见 docs/runtime-surface.md 的「已知限制」）。
  //
  // ⚠️ **`count == 0` 时必须仍然给驱动一个非空指针**：
  //   官方 `cudaMemPoolSetAccess(合法池, 非NULL descList, 0)` → **0**；
  //   驱动对 `(非NULL, 0)` 也返回 0，但对 `(NULL, 0)` 返回 **1**。
  //   而 `std::vector` 在 size==0 时 `data()` **可能返回 nullptr** → 会把
  //   「非 NULL + count 0」错变成「NULL + count 0」→ 误判成那条已短路的路径。
  //   （单测 MempoolAccess.SetAccessMatrixMatches 的 count=0 一行就是被这个坑到的。）
  std::vector<CUmemAccessDesc> converted;
  converted.resize(count > 0 ? count : 1);
  for (size_t i = 0; i < count; ++i) {
    converted[i] = ToDriverAccessDesc(descList[i]);
  }
  return ToCudaError(
      api.pool_set_access(reinterpret_cast<CUmemoryPool>(memPool), converted.data(), count));
}

// ── cudaMemPoolGetAccess ────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:8010）：查某个位置对池的访问权限。
//
// 实测：
//   正常（先 SetAccess 成 ReadWrite）→ 0，`*flags` = 3；`location` **不被改**
//   从未 SetAccess 过的池            → 0，`*flags` = 3（默认 ProtReadWrite）
//   location.type = Host             → 0，`*flags` = 0（ProtNone）
//   location == NULL                 → 1，`*flags` **保持原值**
//   flags == NULL                    → 官方**段错误** / 驱动 1 → 我们 1（不崩）
//   flags == NULL + location == NULL → 1
//   pool == NULL                     → 1
//   全 NULL                          → 1
//   location.type = 99 / id = 99 / id = -1 → 1，`*flags` 保持原值
// → **出参只在成功时写**（AGENTS.md §9.2.1 第 5 条：多出参 API 的出参要原样透传）。
extern "C" cudaError_t cudaMemPoolGetAccess(enum cudaMemAccessFlags *flags, cudaMemPool_t memPool, struct cudaMemLocation *location) {
  OPENCUDA_RECORD_LOCAL(cudaMemPoolGetAccess);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // `location == NULL`：官方返回 1（不解引用）→ 我们不能去转换它。
  if (location == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  const DriverMempoolApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // `flags == NULL`：官方**段错误**，驱动返回 1 → 把 nullptr 原样交给驱动（不崩）。
  CUmemAccess_flags driver_flags = CU_MEM_ACCESS_FLAGS_PROT_NONE;
  CUmemAccess_flags* out = (flags != nullptr) ? &driver_flags : nullptr;
  CUmemLocation driver_location = ToDriverLocation(*location);
  const cudaError_t rc = ToCudaError(api.pool_get_access(
      out, reinterpret_cast<CUmemoryPool>(memPool), &driver_location));
  if (rc != cudaSuccess) {
    return rc;  // ⚠ 失败时**不写** `*flags`（官方保持调用方原值）
  }
  if (flags != nullptr) {
    *flags = static_cast<enum cudaMemAccessFlags>(static_cast<int>(driver_flags));
  }
  return cudaSuccess;
}

// ── cudaMemPoolExportPointer ────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:8264）：把池里的一次分配导出成可跨进程共享的数据。
//
// ⚠️ **本机无法验证成功路径**：`cudaDevAttrMemPoolSupportedHandleTypes == 0`
//   → 官方对**任何**输入都返回 1（连合法池指针也是 1），且**写 0 字节**。
//
// 实测：ptr == NULL / exportData == NULL / 两者同时 NULL / 非池指针 / 主机指针 → 全 1。
extern "C" cudaError_t cudaMemPoolExportPointer(struct cudaMemPoolPtrExportData *exportData, void *ptr) {
  OPENCUDA_RECORD_LOCAL(cudaMemPoolExportPointer);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverMempoolApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // `exportData == NULL`：官方返回 1（不解引用）→ nullptr 原样交给驱动。
  if (exportData == nullptr) {
    return ToCudaError(
        api.pool_export_ptr(nullptr, reinterpret_cast<CUdeviceptr>(ptr)));
  }
  // ⚠ 导出数据是**不透明块**（两侧都是 `unsigned char reserved[64]`）：
  //   先接进局部变量，成功才搬回去 → 失败时调用方的原值保持不变
  //   （AGENTS.md §9.2.1 第 5 条）。
  CUmemPoolPtrExportData local;
  std::memset(&local, 0, sizeof(local));
  const cudaError_t rc =
      ToCudaError(api.pool_export_ptr(&local, reinterpret_cast<CUdeviceptr>(ptr)));
  if (rc != cudaSuccess) {
    return rc;
  }
  for (size_t i = 0; i < sizeof(exportData->reserved); ++i) {
    exportData->reserved[i] = local.reserved[i];
  }
  return cudaSuccess;
}

// ── cudaMemPoolImportPointer ────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:8293）：从别的进程导入一次池分配。
//
// ⚠️ **本机无法验证成功路径**（同 ExportPointer）。
//
// 实测：exportData == NULL / ptr == NULL / pool == NULL / 三者同时 NULL /
//       exportData 全 0 → 全 1。
extern "C" cudaError_t cudaMemPoolImportPointer(void **ptr, cudaMemPool_t memPool, struct cudaMemPoolPtrExportData *exportData) {
  OPENCUDA_RECORD_LOCAL(cudaMemPoolImportPointer);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverMempoolApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // `ptr == NULL` / `exportData == NULL`：官方都返回 1 → nullptr 原样交给驱动。
  CUmemPoolPtrExportData local;
  CUmemPoolPtrExportData* in = nullptr;
  if (exportData != nullptr) {
    std::memset(&local, 0, sizeof(local));
    for (size_t i = 0; i < sizeof(local.reserved); ++i) {
      local.reserved[i] = exportData->reserved[i];
    }
    in = &local;
  }
  CUdeviceptr dptr = 0;
  const cudaError_t rc = ToCudaError(
      api.pool_import_ptr(ptr != nullptr ? &dptr : nullptr,
                          reinterpret_cast<CUmemoryPool>(memPool), in));
  if (rc != cudaSuccess) {
    return rc;  // ⚠ 失败时**不写** `*ptr`
  }
  if (ptr != nullptr) {
    *ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(dptr));
  }
  return cudaSuccess;
}

// ── cudaMemPoolExportToShareableHandle ──────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:8214）。
//
// ⚠️ **宽度陷阱**：runtime 的 `flags` 是 `unsigned int`（4 字节），
//   驱动是 `unsigned long long`（8 字节）→ **零扩展**（不能直接 memcpy 4 字节）。
//
// ⚠️ **§九.2「缓冲区该多大」在本机无法回答**：
//   `cudaDevAttrMemPoolSupportedHandleTypes == 0x0` → 官方对**任何** handleType
//   都返回 1，且**一个字节都不写**（实测：4096 字节哨兵缓冲里被改写的最大下标 = 0，
//   1/2/4/8/16/32/64/128 字节的缓冲也都没有越界写）。
//   → 公开文档说缓冲区类型取决于 handleType（PosixFileDescriptor = 一个 int、
//     Win32 = HANDLE、Win32Kmt = D3DKMT_HANDLE、Fabric = cudaMemFabricHandle_t），
//     但**本机测不出来** → 记进 docs/runtime-surface.md 的「待验证」。
//
// 实测：handleType = None/PosixFD/Win32/Win32Kmt/Fabric/99 → 1；
//       shareableHandle == NULL → 1；pool == NULL → 1；
//       flags = 1 / 0xFFFFFFFF → 1；三者同时非法 → 1。
extern "C" cudaError_t cudaMemPoolExportToShareableHandle(void *shareableHandle, cudaMemPool_t memPool, enum cudaMemAllocationHandleType handleType, unsigned int flags) {
  OPENCUDA_RECORD_LOCAL(cudaMemPoolExportToShareableHandle);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverMempoolApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // ⚠ `flags` 零扩展：4 字节 → 8 字节。
  return ToCudaError(api.pool_export_handle(
      shareableHandle, reinterpret_cast<CUmemoryPool>(memPool),
      static_cast<CUmemAllocationHandleType>(static_cast<int>(handleType)),
      static_cast<unsigned long long>(flags)));
}

// ── cudaMemPoolImportFromShareableHandle ────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:8241）。
//
// ⚠️ 同样的**宽度陷阱**：`flags` 零扩展。
//
// 实测：handle == NULL / handleType = None/PosixFD/99 / memPool == NULL /
//       flags = 1 → 1；**handleType = Win32 → 801**；**handle = fd(-1) → 801**；
//       三者同时非法 → 1。
extern "C" cudaError_t cudaMemPoolImportFromShareableHandle(cudaMemPool_t *memPool, void *shareableHandle, enum cudaMemAllocationHandleType handleType, unsigned int flags) {
  OPENCUDA_RECORD_LOCAL(cudaMemPoolImportFromShareableHandle);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverMempoolApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // ⚠ `memPool` 原样透传（NULL 也透传 → 驱动返回 1，与官方一致）。
  return ToCudaError(api.pool_import_handle(
      reinterpret_cast<CUmemoryPool*>(memPool), shareableHandle,
      static_cast<CUmemAllocationHandleType>(static_cast<int>(handleType)),
      static_cast<unsigned long long>(flags)));
}

// ── cudaMemSetMemPool ───────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:8153）：把某个位置/分配类型的当前池换掉。
//
// 实测：
//   正常（{Device,0} + Pinned + 合法池）→ 0
//   location == NULL                    → 1
//   type = 99 / 3 / Invalid(0) / Managed(2) → 1
//   pool == NULL                        → 1
//   location.type = 99 / Host / None / HostNuma → 1
//   location.id = 99                    → 1
//   **location = {Device, -1} → 官方与驱动都段错误** → 我们显式返回 1（不崩）
//   校验顺序：location 先于 type（NULL loc + type=99 → 1）
extern "C" cudaError_t cudaMemSetMemPool(struct cudaMemLocation *location, enum cudaMemAllocationType type, cudaMemPool_t memPool) {
  OPENCUDA_RECORD_LOCAL(cudaMemSetMemPool);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // `location == NULL`：官方返回 1（不解引用）→ 显式挡。
  if (location == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // ⚠ `{Device, id<0}`：官方与驱动**都段错误**（实测）→ 显式返回 1。
  //   （`{Host, id<0}` 与 `{HostNuma, id<0}` 都**不会**崩 → 不挡。）
  if (IsCrashingLocation(location)) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  const DriverMempoolApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  CUmemLocation driver_location = ToDriverLocation(*location);
  return ToCudaError(api.mem_set_pool(&driver_location,
                                      static_cast<CUmemAllocationType>(static_cast<int>(type)),
                                      reinterpret_cast<CUmemoryPool>(memPool)));
}

// ── cudaMemGetMemPool ───────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:8125）。
//
// 实测：
//   正常（{Device,0} + Pinned）→ 0，出参 = 设备当前池
//   location == NULL           → 1，出参**保持原值**
//   ⚠️ **memPool == NULL → 0**（官方**不校验**出参！）→ 必须把 NULL 原样透传
//   memPool == NULL + location == NULL → 1（location 先被校验）
//   type = 99 / Invalid(0)     → 1；**type = Managed(2) → 801**
//   location.type = 99 / None  → 1；**location.type = Host → 0**
//   location.id = 99           → 1
//   **location = {Device,-1} → 官方与驱动都段错误** → 我们显式返回 1
extern "C" cudaError_t cudaMemGetMemPool(cudaMemPool_t *memPool, struct cudaMemLocation *location, enum cudaMemAllocationType type) {
  OPENCUDA_RECORD_LOCAL(cudaMemGetMemPool);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (location == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (IsCrashingLocation(location)) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  const DriverMempoolApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  CUmemLocation driver_location = ToDriverLocation(*location);
  // ⚠ `memPool` **原样透传**（含 NULL —— 官方返回 0）。
  return ToCudaError(api.mem_get_pool(reinterpret_cast<CUmemoryPool*>(memPool),
                                      &driver_location,
                                      static_cast<CUmemAllocationType>(static_cast<int>(type))));
}

// ── cudaMemGetDefaultMemPool ────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:8102）。
//
// 实测：与 `cudaMemGetMemPool` 逐项一致（含 **memPool == NULL → 0**、
//   type = Managed → 801、location.type = Host → 0、{Device,-1} → 段错误）。
extern "C" cudaError_t cudaMemGetDefaultMemPool(cudaMemPool_t *memPool, struct cudaMemLocation *location, enum cudaMemAllocationType type) {
  OPENCUDA_RECORD_LOCAL(cudaMemGetDefaultMemPool);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (location == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (IsCrashingLocation(location)) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  const DriverMempoolApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  CUmemLocation driver_location = ToDriverLocation(*location);
  return ToCudaError(
      api.mem_get_default_pool(reinterpret_cast<CUmemoryPool*>(memPool), &driver_location,
                               static_cast<CUmemAllocationType>(static_cast<int>(type))));
}

// ── cudaDeviceGetMemPool ────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:1419）。
//
// 实测：device = 0 → 0；99 / -1 → **1**；memPool == NULL → 1；
//       memPool == NULL + device == 99 → 1。
//   （对比：`cudaDeviceGetDefaultMemPool(NULL, 99)` → **101** → 那个是 device 先被校验。）
extern "C" cudaError_t cudaDeviceGetMemPool(cudaMemPool_t *memPool, int device) {
  OPENCUDA_RECORD_LOCAL(cudaDeviceGetMemPool);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverMempoolApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(
      api.device_get_pool(reinterpret_cast<CUmemoryPool*>(memPool), static_cast<CUdevice>(device)));
}

// ── cudaDeviceSetMemPool ────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:1399）。
//
// 实测：正常（设备 0 + 自建池）→ 0；device = 99 / -1 → 1；pool == NULL → 1；
//       device=99 + pool=NULL → 1；**Host 位置的池 → 1**。
//   ⚠️ 「池是别的设备的」这一条**本机无法实测**（单卡）。
extern "C" cudaError_t cudaDeviceSetMemPool(int device, cudaMemPool_t memPool) {
  OPENCUDA_RECORD_LOCAL(cudaDeviceSetMemPool);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverMempoolApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.device_set_pool(static_cast<CUdevice>(device),
                                         reinterpret_cast<CUmemoryPool>(memPool)));
}

// ── cudaDeviceGetDefaultMemPool ─────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:1375）。
//
// 实测：device = 0 → 0；**99 / -1 → 101**（cudaErrorInvalidDevice，与
//       `cudaDeviceGetMemPool` 的 1 **不同**！）；memPool == NULL → 1；
//       **memPool == NULL + device == 99 → 101** → device 先于 memPool 被校验。
//   实测：默认池与设备当前池是**同一个句柄**（`cudaDeviceGetDefaultMemPool(0)` ==
//         `cudaDeviceGetMemPool(0)`），且 runtime 与 driver 拿到的是同一个指针。
extern "C" cudaError_t cudaDeviceGetDefaultMemPool(cudaMemPool_t *memPool, int device) {
  OPENCUDA_RECORD_LOCAL(cudaDeviceGetDefaultMemPool);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverMempoolApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.device_get_default_pool(reinterpret_cast<CUmemoryPool*>(memPool),
                                                 static_cast<CUdevice>(device)));
}
