// OpenCuda · libcudart · stream · 「流 / 启动 / 分派 / 事件」这一族（19 个符号）
//
// 任务：T-m7-runtime-stream-launch-dispatch-event · SA-0036
//
// ── 本文件负责的 19 个符号 ──────────────────────────────────────────────────
//
//   stream   : cudaStreamCreateWithFlags    cudaStreamCreateWithPriority
//              cudaStreamGetAttribute        cudaStreamSetAttribute
//              cudaStreamCopyAttributes      cudaStreamGetDevice
//              cudaStreamGetId               cudaStreamGetPriority
//              cudaStreamWaitEvent           cudaStreamAddCallback
//              cudaStreamAttachMemAsync
//   launch   : cudaLaunchCooperativeKernel   cudaKernelSetAttributeForDevice
//              cudaLaunchHostFunc
//   dispatch : cudaGetDriverEntryPoint       cudaGetExportTable
//   event    : cudaEventCreateWithFlags      cudaEventCreateFromEGLSync
//              cudaEventRecordWithFlags
//
// 官方声明见 CUDA 13.0 的 `cuda_runtime_api.h`（runtime 侧）与
// `cuda_egl_interop.h`（EGL 侧）；只抄声明，不抄实现（AGENTS.md §7.2 净室要求）。
// 本文件**不复写**那 19 条原型：一来头文件已经随 toolkit 提供，二来避免
// tools/forward/gen_forwarders.py 的行扫描把「注释里的完整签名」误判成
// 「已实现的强定义」（它不区分注释与代码，见 runtime_vdpau.cc 的说明）。
//
// ════════════════════════════════════════════════════════════════════════════
// 一、实现方式：**16 个驱动 API 直通 + 3 个转发**
// ════════════════════════════════════════════════════════════════════════════
//
// 【A】驱动 API 直通（16 个）
//
//   官方这一族大部分是**驱动 API 的薄封装**：runtime 的「流 / 属性 / 事件」
//   翻译成驱动的同款参数，交给驱动去做；出参再原样搬回来。
//   → 我们走**同一条路**（同一个驱动函数、同样的参数）→ 行为与官方**逐项一致**。
//
// 【B】转发官方（3 个）—— **不是**「偷懒」，是**技术上做不到自研**
//
//   1) cudaLaunchCooperativeKernel
//      runtime 的 `func` 是**宿主侧符号**（nvcc 生成的 stub），
//      驱动的 `cuLaunchCooperativeKernel` 要的是 **CUfunction**（设备侧句柄）。
//      实测：libcuda.so.1 **没有** `cuFuncGetHandle` / `cuKernelGetHandle`
//      （能拿到 CUkernel 的 `cuLibraryGetKernel` 需要一个 CULibrary，
//      而 runtime 的宿主符号里没有库句柄）→ **没有任何 driver API 能把
//      runtime 的 func 转成 CUfunction**。
//      而且官方与驱动的错误码**本来就不一样**（实测：func==NULL 时
//      官方 = 98 `cudaErrorInvalidDeviceFunction`，驱动 = 400
//      `cudaErrorInvalidResourceHandle`）→ 直通**必然**产生行为差异。
//      → 转发是唯一能保证「返回值 / 错误码 / func 契约」逐位一致的做法。
//
//   2) cudaGetExportTable
//      导出表的 **UUID 与表布局都不是公开接口**。NVIDIA 官方论坛的答复
//      （Robert Crovella，2023-07-07）明确说：*"cuGetExportTable is
//      undocumented by NVIDIA"*。实测：官方与驱动在**零 UUID** 下都返回 1
//      `cudaErrorInvalidValue` —— 也就是说**没有公开途径**拿到那张表。
//      复刻它 = 逆向（AGENTS.md §7.2 禁止）→ 转发。
//
//   3) cudaEventCreateFromEGLSync
//      实测：libcuda.so.1（CUDA 13.0 / 驱动 130.40）**根本不导出**
//      `cuEventCreateFromEGLSync`（nm -D 实测：0 个命中；只有
//      `cuda_egl_interop.h` 里有它的声明）→ **驱动侧没有可调用的等价物**
//      → 转发。
//
// ════════════════════════════════════════════════════════════════════════════
// 二、官方行为实测（2026-12-04 · CUDA 13.0 · RTX 4070 Laptop sm_89）
// ════════════════════════════════════════════════════════════════════════════
//
// 官方那侧 = **改名副本** `libcudart.so.13.real`（DT_SONAME 已改），
// 驱动那侧 = `libcuda.so.1`（130.40）。**未替换任何官方文件。**
//
// ⚠ **每个场景都在独立子进程里量**（fork+exec）：CUDA 的 context 不跨 fork
//   继承 → 纯 fork 的话子进程里所有调用都返回 3（实测踩过）。
//
// ── 2.1 stream 族 ───────────────────────────────────────────────────────────
//
// | 场景                                   | 官方 runtime | 驱动        | 我们      |
// | -------------------------------------- | ------------ | ----------- | -------- |
// | cudaStreamCreateWithFlags(&s, 0)      | 0            | 0           | 0        |
// | cudaStreamCreateWithFlags(&s, 1)      | 0            | 0           | 0        |
// | cudaStreamCreateWithFlags(&s, 2)      | 1            | 1           | 1        |
// | cudaStreamCreateWithFlags(&s, 0xFFFFFFFF) | 1         | 1           | 1        |
// | cudaStreamCreateWithFlags(NULL, 0)    | 1            | 1           | 1        |
// | cudaStreamCreateWithPriority(&s,0,0)  | 0            | 0           | 0        |
// | cudaStreamCreateWithPriority(&s,0,-5) | 0（优先级 -5）| 0（-5）    | 同       |
// | cudaStreamCreateWithPriority(&s,0,-100000) | 0（**钳到 -5**）| 0（-5）| 同     |
// | cudaStreamCreateWithPriority(&s,0,100000) | 0（**钳到 0**）| 0（0）| 同      |
// | cudaStreamCreateWithPriority(NULL,0,0)| 1            | 1           | 1        |
// | cudaStreamGetAttribute(s, 1, &v)      | 0            | 0           | 0        |
// | cudaStreamGetAttribute(s, 3, &v)      | 0            | 0           | 0        |
// | cudaStreamGetAttribute(s, 8, &v)      | 0            | 0           | 0        |
// | cudaStreamGetAttribute(s, 9, &v)      | 0            | 0           | 0        |
// | cudaStreamGetAttribute(s, 10, &v)     | 0            | 0           | 0        |
// | cudaStreamGetAttribute(s, 9999, &v)   | 1            | 1           | 1        |
// | cudaStreamGetAttribute(s, 2/4/5/11/12/13, &v) | 1   | 1           | 1        |
// | cudaStreamSetAttribute(s, 1, &v)      | 0            | 0           | 0        |
// | cudaStreamSetAttribute(s, 9999, &v)   | 1            | 1           | 1        |
// | cudaStreamCopyAttributes(a, b)        | 0            | 0           | 0        |
// | cudaStreamCopyAttributes(a, a)        | 0            | 0           | 0        |
// | cudaStreamCopyAttributes(a, NULL)     | 0            | 0           | 0        |
// | cudaStreamCopyAttributes(NULL, b)     | 0            | 0           | 0        |
// | cudaStreamGetDevice(s, &d)            | 0（d=0）    | 0（d=0）    | 同       |
// | cudaStreamGetDevice(s, NULL)           | **段错误** | —           | 1        |
// | cudaStreamGetId(s, &id)               | 0（id=13）  | 0（id=13）  | 同       |
// | cudaStreamGetId(NULL /*legacy*/, &id) | 0（id=7）   | 0（id=7）   | 同       |
// | cudaStreamGetId(s, NULL)              | 1            | 1           | 1        |
// | cudaStreamGetPriority(s, &p)          | 0（p=0）    | 0（p=0）    | 同       |
// | cudaStreamGetPriority(s, NULL)        | 1            | 1           | 1        |
// | cudaStreamWaitEvent(s, e, 0)          | 0            | 0           | 0        |
// | cudaStreamWaitEvent(s, e, 1)          | 401          | 401         | 401      |
// | cudaStreamWaitEvent(s, NULL, 0)       | 400          | 400         | 400      |
// | cudaStreamAddCallback(s, cb, ud, 0)   | 0（**回调被调用**）| 0（被调用）| 同   |
// | cudaStreamAddCallback(s, NULL, ud, 0) | 1            | 1           | 1        |
// | cudaStreamAddCallback(s, cb, ud, 1)   | 1            | 1           | 1        |
// | cudaStreamAttachMemAsync(s,p,4096,1)  | 0            | 0           | 0        |
// | cudaStreamAttachMemAsync(s,p,4096,2)  | 0            | 0           | 0        |
// | cudaStreamAttachMemAsync(s,p,4096,4)  | 0            | 0           | 0        |
// | cudaStreamAttachMemAsync(s,p,4096,3/5/6/8/0xFFFFFFFF) | 1 | 1     | 1        |
// | cudaStreamAttachMemAsync(s,NULL,4096,1)| 1           | 1           | 1        |
// | cudaStreamAttachMemAsync(s,NULL,4096,0)| 1（**先判 devPtr**）| 1   | 1        |
// | cudaStreamAttachMemAsync(s,p,0,1)     | 0            | 0           | 0        |
//
// ── 2.2 launch 族 ───────────────────────────────────────────────────────────
//
// | 场景                                          | 官方 | 驱动 | 我们 |
// | --------------------------------------------- | ---- | ---- | ---- |
// | cudaLaunchCooperativeKernel(NULL, …)          | 98   | 400  | 转发（98）|
// | cudaKernelSetAttributeForDevice(NULL, 8, 1024, 0) | 400 | 400 | 400 |
// | cudaKernelSetAttributeForDevice(NULL, 99, 1, 0)    | **1** | 400 | **1** |
// | cudaKernelSetAttributeForDevice(NULL, 0, 0, 0)      | **1** | 400 | **1** |
// | cudaKernelSetAttributeForDevice(NULL, 8, 1024, 5)  | 400 | 400 | 400 |
// | cudaLaunchHostFunc(s, fn, ud)                 | 0（**fn 被调用**）| 0（被调用）| 同 |
// | cudaLaunchHostFunc(s, NULL, ud)               | 0    | 0    | 0   |
//
// ⚠ **cudaKernelSetAttributeForDevice 的校验顺序**：官方**先**校验 attr
//   （合法范围 = `cudaFuncAttribute` 枚举的 8..15），**再**碰 kernel；
//   驱动是**先**碰 kernel（NULL → 400），attr 非法它管不着。
//   → 我们**先**校验 attr（8..15）→ 返回 1，与官方一致。
//
// ── 2.3 dispatch 族 ─────────────────────────────────────────────────────────
//
// | 场景                                              | 官方 | 驱动（v2, ver=13000）| 我们 |
// | ------------------------------------------------- | ---- | ------------------- | ---- |
// | cudaGetDriverEntryPoint("cuMemAlloc", &p, 0, &st) | 0 / st=0 / p≠NULL | 0 / st=0 / **同一个 p** | 同 |
// | cudaGetDriverEntryPoint("cuMemAlloc_v2", …)        | 0 / st=1 / p=NULL | 0 / st=1 / p=NULL    | 同 |
// | cudaGetDriverEntryPoint("cuNoSuchSymbolAtAll", …)  | 0 / st=1 / p=NULL | 0 / st=1 / p=NULL    | 同 |
// | flags = 0 / 1 / 2（三档结果完全相同）               | 同上 | 同上                | 同上 |
// | driverStatus = NULL                                | 0    | 0                    | 0    |
// | cudaGetExportTable(&t, &零UUID)                    | 1    | 1                    | 转发（1）|
//
// ⚠ **驱动的 `cuGetProcAddress_v2` 与 runtime 的 `cudaGetDriverEntryPoint`
//   只差一个「版本号」参数** → 我们传 `CUDART_VERSION`（= 13000，
//   与 runtime 的 `cudaVersion` 同值）→ **连返回的函数指针都逐位相同**
//   （实测：两侧给出的是**同一个地址**）。
// ⚠ 基名 `cuGetProcAddress` 是 **v1 ABI** → 必须取 `_v2`。
//
// ── 2.4 event 族 ───────────────────────────────────────────────────────────
//
// | 场景                                   | 官方 | 驱动 | 我们 |
// | -------------------------------------- | ---- | ---- | ---- |
// | cudaEventCreateWithFlags(&e, 0)        | 0    | 0    | 0    |
// | cudaEventCreateWithFlags(&e, 1)        | 0    | 0    | 0    |
// | cudaEventCreateWithFlags(&e, 2)        | 0    | 0    | 0    |
// | cudaEventCreateWithFlags(&e, 4)        | 1    | 1    | 1    |
// | cudaEventCreateWithFlags(&e, 8)        | 1    | 1    | 1    |
// | cudaEventCreateWithFlags(&e, 0xFFFFFFFF)| 1    | 1    | 1    |
// | cudaEventCreateWithFlags(NULL, 0)      | 1    | 1    | 1    |
// | cudaEventRecordWithFlags(e, s, 0)      | 0    | 0    | 0    |
// | cudaEventRecordWithFlags(e, s, 1)      | 401  | 401  | 401  |
// | cudaEventRecordWithFlags(e, s, 2)      | 1    | 1    | 1    |
// | cudaEventRecordWithFlags(e, s, 4)      | 1    | 1    | 1    |
// | cudaEventRecordWithFlags(e, s, 0xFFFFFFFF) | 1 | 1    | 1    |
// | cudaEventRecordWithFlags(NULL, s, 0)   | 400  | 400  | 400  |
// | cudaEventRecordWithFlags(e, NULL, 0)   | 0    | 0    | 0    |
// | cudaEventCreateFromEGLSync(&e, NULL, 0)| 801  | —    | 转发（801）|
//
// ════════════════════════════════════════════════════════════════════════════
// 三、**出参的写入字节数**：runtime 与驱动**不一样**（唯一的一处字节级差异）
// ════════════════════════════════════════════════════════════════════════════
//
// `cudaStreamGetAttribute` 的出参是**联合体** `cudaLaunchAttributeValue`
// （= `cudaStreamAttrValue`），64 字节。实测（出参先填 0xAB，看前多少字节被改）：
//
// | attr | 官方写入字节数 | 驱动写入字节数 |
// | ---- | -------------- | -------------- |
// | 1（AccessPolicyWindow） | **28** | **32** |
// | 3（SynchronizationPolicy） | 4 | 4 |
// | 8（Priority） | 4 | 4 |
// | 9（MemSyncDomainMap） | 2 | 2 |
// | 10（MemSyncDomain） | 4 | 4 |
//
// → 官方写的是 `cudaAccessPolicyWindow` 的**内容**（base_ptr 8 + num_bytes 8 +
//   hitRatio 4 + hitProp 4 + missProp 4 = **28 字节**），**不动**尾部 4 字节填充；
//   驱动写的是 `CUaccessPolicyWindow`（32 字节，含填充）→ **多写 4 字节**。
//   Set→Get 回读实测：官方出参第 28..31 字节仍是调用方的 0xAB，驱动那里是 05750000。
//
// → **我们必须复刻官方的 28 字节**：不能把调用方的缓冲区直接交给驱动。
//   做法：用**局部** 64 字节缓冲接住驱动的结果，再**按 attr 逐字段搬**回去
//   （搬 5 个字段 = 恰好 28 字节）→ 与官方**逐字节一致**。
//
// ════════════════════════════════════════════════════════════════════════════
// 四、官方**会段错误**的 5 个入参组合 —— 我们返回错误码，**不崩**
// ════════════════════════════════════════════════════════════════════════════
//
// 一个库因为参数为空就段错误是**内存安全缺陷**，不是值得复刻的「行为」。
// 差分测试若覆盖这些路径，期望值应写「官方崩 / 我们返回 1」。
//
// | 场景                                        | 官方 | 驱动 | 我们 |
// | ------------------------------------------- | ---- | ---- | ---- |
// | cudaStreamGetAttribute(s, 1, NULL)          | **段错误** | — | 1 |
// | cudaStreamSetAttribute(s, 1, NULL)          | **段错误** | — | 1 |
// | cudaStreamGetDevice(s, NULL)                | **段错误** | — | 1 |
// | cudaStreamAttachMemAsync(s, p, 4096, **0**)  | **段错误** | **段错误** | 1 |
// | cudaGetDriverEntryPoint(NULL, &p, 0, &st)   | **段错误** | — | 1 |
// | cudaGetDriverEntryPoint(sym, **NULL**, 0, &st) | **段错误** | — | 1 |
//
// ⚠ `cudaStreamAttachMemAsync` 的 flags==0：**驱动也段错误** → 这一条**必须**
//   由我们挡（不能靠驱动兜底）。合法值只有 1 / 2 / 4（`cudaMemAttachGlobal` /
//   `cudaMemAttachHost` / `cudaMemAttachSingle`）。
//
// ════════════════════════════════════════════════════════════════════════════
// 五、默认流的映射（**实测**，不是按文档措辞推断）
// ════════════════════════════════════════════════════════════════════════════
//
// runtime 的 stream == 0（`cudaStreamDefault`）在**非 _ptsz 入口**里指的是
// **legacy 默认流** → 必须映射成 `CU_STREAM_LEGACY(0x1)`。
// 实测佐证：`cudaStreamGetId(NULL)` → id = **7**，驱动的
// `cuStreamGetId(CU_STREAM_LEGACY)` → id = **7**（逐位相同）。
// （与 SA-0032 / SA-0035 的 `TranslateStream` 保持一致。）
//
// ⚠ `cudaStreamGetId` 的具体数值（13 / 7）是**实现定义**的，官方与驱动一致，
//   但**跨版本 / 跨进程不保证相同** → 差分测试只能比「两侧相等」，不能钉死数值。

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <dlfcn.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <type_traits>

#include "common/driver_init.h"
#include "common/last_error.h"
#include "libcudart/stream/stream_launch_dispatch_event.h"
#include "opencuda/opencuda_forward_template.h"

// ── `cudaEventCreateFromEGLSync` 的官方原型（自己声明，见下）────────────────
//
// ⚠ **为什么自己声明而不 #include <cuda_egl_interop.h>**：
//   * `cuda_egl_interop.h` 会连带 `#include <EGL/egl.h>` / `<EGL/eglext.h>`
//     → 在**没装 EGL 开发头**的机器上直接编译失败（构建脚本的 WARN 段就是
//     为这件事准备的）。我们的产物**不该**依赖 EGL 头。
//   * 它还会 `#include "cuda_runtime.h"` → 引入 C++ API 的**函数模板**
//     → `cudaLaunchCooperativeKernel` / `cudaStreamAttachMemAsync` 变成
//     **重载** → `decltype(&::…)` 解析不了（实测报
//     "cannot resolve address of overloaded function"）。
//
// 官方原型（cuda_egl_interop.h:636，只抄声明）：
//   cudaError_t CUDARTAPI cudaEventCreateFromEGLSync(cudaEvent_t *phEvent,
//                                                     EGLSyncKHR eglSync,
//                                                     unsigned int flags);
// `EGLSyncKHR` 是 `void *`（EGL/eglext.h:42：`typedef void *EGLSyncKHR;`），
// 官方头文件自己的注释里也写明（cuda_egl_interop.h:618）。
// ⚠ **必须写在一行里**：tools/forward/gen_forwarders.py 的行扫描要认出
//   「已实现的强定义」；写成多行会被当成「没实现」→ 又生成一份弱桩。
extern "C" cudaError_t cudaEventCreateFromEGLSync(cudaEvent_t* phEvent, void* eglSync, unsigned int flags);

namespace {

// ── 驱动 API 的函数指针类型（自己写，不依赖 cuda.h 的宏）──────────────────
//
// ⚠ cuda.h 里 cuStream* 一批入口会被 __CUDA_API_PTSZ / __CUDA_API_PTDS
//    改名（per-thread default stream 编译开关）。我们**自己写类型 + 用字符串
//    dlsym**，就完全不受那些宏影响。
using DriverStreamCreateFn = CUresult (*)(CUstream*, unsigned int);
using DriverStreamCreateWithPriorityFn = CUresult (*)(CUstream*, unsigned int, int);
using DriverStreamGetAttributeFn = CUresult (*)(CUstream, CUstreamAttrID, CUstreamAttrValue*);
using DriverStreamSetAttributeFn = CUresult (*)(CUstream, CUstreamAttrID,
                                                const CUstreamAttrValue*);
using DriverStreamCopyAttributesFn = CUresult (*)(CUstream, CUstream);
using DriverStreamGetDeviceFn = CUresult (*)(CUstream, CUdevice*);
using DriverStreamGetIdFn = CUresult (*)(CUstream, unsigned long long*);
using DriverStreamGetPriorityFn = CUresult (*)(CUstream, int*);
using DriverStreamWaitEventFn = CUresult (*)(CUstream, CUevent, unsigned int);
using DriverStreamAddCallbackFn = CUresult (*)(CUstream, CUstreamCallback, void*, unsigned int);
using DriverStreamAttachMemAsyncFn = CUresult (*)(CUstream, CUdeviceptr, size_t, unsigned int);
using DriverLaunchHostFuncFn = CUresult (*)(CUstream, CUhostFn, void*);
using DriverKernelSetAttributeFn = CUresult (*)(CUfunction_attribute, int, CUkernel, CUdevice);
using DriverGetProcAddressFn = CUresult (*)(const char*, void**, int, cuuint64_t,
                                             CUdriverProcAddressQueryResult*);
using DriverEventCreateFn = CUresult (*)(CUevent*, unsigned int);
using DriverEventRecordWithFlagsFn = CUresult (*)(CUevent, CUstream, unsigned int);

// 驱动 API 的入口集合（全部 dlsym，构建期不链接）。
struct DriverStreamApi {
  DriverStreamCreateFn stream_create = nullptr;
  DriverStreamCreateWithPriorityFn stream_create_with_priority = nullptr;
  DriverStreamGetAttributeFn stream_get_attribute = nullptr;
  DriverStreamSetAttributeFn stream_set_attribute = nullptr;
  DriverStreamCopyAttributesFn stream_copy_attributes = nullptr;
  DriverStreamGetDeviceFn stream_get_device = nullptr;
  DriverStreamGetIdFn stream_get_id = nullptr;
  DriverStreamGetPriorityFn stream_get_priority = nullptr;
  DriverStreamWaitEventFn stream_wait_event = nullptr;
  DriverStreamAddCallbackFn stream_add_callback = nullptr;
  DriverStreamAttachMemAsyncFn stream_attach_mem_async = nullptr;
  DriverLaunchHostFuncFn launch_host_func = nullptr;
  DriverKernelSetAttributeFn kernel_set_attribute = nullptr;
  DriverGetProcAddressFn get_proc_address = nullptr;
  DriverEventCreateFn event_create = nullptr;
  DriverEventRecordWithFlagsFn event_record_with_flags = nullptr;
  bool ok = false;
};

// dlopen libcuda.so.1（进程内只做一次）。
//
// ⚠ RTLD_LOCAL：这一族不需要进全局作用域。
// ⚠ **不写绝对路径**：官方 Driver 由操作系统装在标准位置，动态链接器按
//   ld.so.cache 就能找到（实测本机 ldconfig 里有 libcuda.so.1 →
//   /usr/lib/wsl/lib/libcuda.so.1）。AGENTS.md §8.2 禁止在 src/ 里出现
//   硬编码的绝对路径与机器特定假设 → 这里与 graph_capture_chain.cc 保持一致，
//   用**库名**让加载器去解析。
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
const DriverStreamApi& GetDriverApi() {
  static DriverStreamApi api;
  static std::once_flag once;
  std::call_once(once, []() {
    void* handle = DriverHandle();
    if (handle == nullptr) {
      return;
    }
    api.stream_create =
        reinterpret_cast<DriverStreamCreateFn>(dlsym(handle, "cuStreamCreate"));
    api.stream_create_with_priority = reinterpret_cast<DriverStreamCreateWithPriorityFn>(
        dlsym(handle, "cuStreamCreateWithPriority"));
    api.stream_get_attribute = reinterpret_cast<DriverStreamGetAttributeFn>(
        dlsym(handle, "cuStreamGetAttribute"));
    api.stream_set_attribute = reinterpret_cast<DriverStreamSetAttributeFn>(
        dlsym(handle, "cuStreamSetAttribute"));
    api.stream_copy_attributes = reinterpret_cast<DriverStreamCopyAttributesFn>(
        dlsym(handle, "cuStreamCopyAttributes"));
    api.stream_get_device =
        reinterpret_cast<DriverStreamGetDeviceFn>(dlsym(handle, "cuStreamGetDevice"));
    api.stream_get_id =
        reinterpret_cast<DriverStreamGetIdFn>(dlsym(handle, "cuStreamGetId"));
    api.stream_get_priority = reinterpret_cast<DriverStreamGetPriorityFn>(
        dlsym(handle, "cuStreamGetPriority"));
    api.stream_wait_event =
        reinterpret_cast<DriverStreamWaitEventFn>(dlsym(handle, "cuStreamWaitEvent"));
    api.stream_add_callback = reinterpret_cast<DriverStreamAddCallbackFn>(
        dlsym(handle, "cuStreamAddCallback"));
    api.stream_attach_mem_async = reinterpret_cast<DriverStreamAttachMemAsyncFn>(
        dlsym(handle, "cuStreamAttachMemAsync"));
    api.launch_host_func =
        reinterpret_cast<DriverLaunchHostFuncFn>(dlsym(handle, "cuLaunchHostFunc"));
    api.kernel_set_attribute = reinterpret_cast<DriverKernelSetAttributeFn>(
        dlsym(handle, "cuKernelSetAttribute"));
    // ⚠ 基名 `cuGetProcAddress` 是 **v1 ABI** → 必须取 `_v2`（实测导出表里两个都有）。
    api.get_proc_address = reinterpret_cast<DriverGetProcAddressFn>(
        dlsym(handle, "cuGetProcAddress_v2"));
    api.event_create =
        reinterpret_cast<DriverEventCreateFn>(dlsym(handle, "cuEventCreate"));
    api.event_record_with_flags = reinterpret_cast<DriverEventRecordWithFlagsFn>(
        dlsym(handle, "cuEventRecordWithFlags"));
    api.ok = api.stream_create != nullptr && api.stream_create_with_priority != nullptr &&
             api.stream_get_attribute != nullptr && api.stream_set_attribute != nullptr &&
             api.stream_copy_attributes != nullptr && api.stream_get_device != nullptr &&
             api.stream_get_id != nullptr && api.stream_get_priority != nullptr &&
             api.stream_wait_event != nullptr && api.stream_add_callback != nullptr &&
             api.stream_attach_mem_async != nullptr && api.launch_host_func != nullptr &&
             api.kernel_set_attribute != nullptr && api.get_proc_address != nullptr &&
             api.event_create != nullptr && api.event_record_with_flags != nullptr;
  });
  return api;
}

// ── CUresult → cudaError_t ──────────────────────────────────────────────────
//
// 驱动的 CUresult 与 runtime 的 cudaError_t **不是一套码**，但**数值上**
// 这一族可能返回的那些是逐个相同的（实测：驱动 0 → 官方 0；驱动 1 → 官方 1；
// 驱动 400 → 官方 400；驱动 401 → 官方 401；驱动 801 → 官方 801）。
// → 下面用 static_assert 把这件事变成**编译期事实**（换 CUDA 版本时若数值
//   漂了，编译期就会报错，而不是运行时静默返回错码）。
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
static_assert(static_cast<int>(CUDA_ERROR_NOT_SUPPORTED) == static_cast<int>(cudaErrorNotSupported),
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
      case CUDA_ERROR_NOT_SUPPORTED:
        return cudaErrorNotSupported;
      case CUDA_ERROR_UNKNOWN:
        return cudaErrorUnknown;
      default:
        // 其余的码：驱动的 CUresult 与 runtime 的 cudaError_t 数值逐个相同
        // （两套枚举是刻意对齐的；实测 400 / 401 / 801 等也是同值）。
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
static_assert(std::is_same<cudaStream_t, CUstream>::value,
              "cudaStream_t 必须就是 CUstream（同一个不透明指针类型）");
static_assert(std::is_same<cudaEvent_t, CUevent>::value,
              "cudaEvent_t 必须就是 CUevent（同一个不透明指针类型）");
static_assert(std::is_same<cudaKernel_t, CUkernel>::value,
              "cudaKernel_t 必须就是 CUkernel（同一个不透明指针类型）");
static_assert(std::is_same<cudaUUID_t, CUuuid>::value,
              "cudaUUID_t 必须就是 CUuuid（同一个结构体标签）");
static_assert(std::is_same<int, CUdevice>::value,
              "CUdevice 必须就是 int（runtime 的 device 出参也是 int）");

// 流属性值：runtime 的 `cudaStreamAttrValue` 是 `cudaLaunchAttributeValue`
// 的别名，驱动侧是 `CUlaunchAttributeValue` —— **两个不同的 union 类型**。
static_assert(sizeof(cudaLaunchAttributeValue) == sizeof(CUlaunchAttributeValue),
              "cudaLaunchAttributeValue 与 CUlaunchAttributeValue 必须同尺寸");
static_assert(offsetof(cudaLaunchAttributeValue, accessPolicyWindow) ==
                  offsetof(CUlaunchAttributeValue, accessPolicyWindow),
              "accessPolicyWindow 偏移必须一致");

// 访问策略窗口：runtime 的 `cudaAccessPolicyWindow` 与驱动的
// `CUaccessPolicyWindow` 是**两个不同的结构体类型** → 只能逐字段搬。
static_assert(sizeof(cudaAccessPolicyWindow) == sizeof(CUaccessPolicyWindow),
              "cudaAccessPolicyWindow 与 CUaccessPolicyWindow 必须同尺寸");
static_assert(offsetof(cudaAccessPolicyWindow, base_ptr) ==
                  offsetof(CUaccessPolicyWindow, base_ptr),
              "base_ptr 偏移必须一致");
static_assert(offsetof(cudaAccessPolicyWindow, num_bytes) ==
                  offsetof(CUaccessPolicyWindow, num_bytes),
              "num_bytes 偏移必须一致");
static_assert(offsetof(cudaAccessPolicyWindow, hitRatio) ==
                  offsetof(CUaccessPolicyWindow, hitRatio),
              "hitRatio 偏移必须一致");
static_assert(offsetof(cudaAccessPolicyWindow, hitProp) ==
                  offsetof(CUaccessPolicyWindow, hitProp),
              "hitProp 偏移必须一致");
static_assert(offsetof(cudaAccessPolicyWindow, missProp) ==
                  offsetof(CUaccessPolicyWindow, missProp),
              "missProp 偏移必须一致");

// 内存同步域映射：两个不同的结构体类型 → 逐字段搬。
static_assert(sizeof(cudaLaunchMemSyncDomainMap) == sizeof(CUlaunchMemSyncDomainMap),
              "cudaLaunchMemSyncDomainMap 与 CUlaunchMemSyncDomainMap 必须同尺寸");
static_assert(offsetof(cudaLaunchMemSyncDomainMap, default_) ==
                  offsetof(CUlaunchMemSyncDomainMap, default_),
              "default_ 偏移必须一致");
static_assert(offsetof(cudaLaunchMemSyncDomainMap, remote) ==
                  offsetof(CUlaunchMemSyncDomainMap, remote),
              "remote 偏移必须一致");

// 枚举：runtime 与 driver 的取值必须逐个相同 → 可以直传。
static_assert(static_cast<int>(cudaStreamDefault) == static_cast<int>(CU_STREAM_DEFAULT),
              "cudaStreamDefault 必须与 CU_STREAM_DEFAULT 同值");
static_assert(static_cast<int>(cudaStreamNonBlocking) == static_cast<int>(CU_STREAM_NON_BLOCKING),
              "cudaStreamNonBlocking 必须与 CU_STREAM_NON_BLOCKING 同值");
static_assert(static_cast<int>(cudaMemAttachGlobal) == static_cast<int>(CU_MEM_ATTACH_GLOBAL),
              "cudaMemAttachGlobal 必须与 CU_MEM_ATTACH_GLOBAL 同值");
static_assert(static_cast<int>(cudaMemAttachHost) == static_cast<int>(CU_MEM_ATTACH_HOST),
              "cudaMemAttachHost 必须与 CU_MEM_ATTACH_HOST 同值");
static_assert(static_cast<int>(cudaMemAttachSingle) == static_cast<int>(CU_MEM_ATTACH_SINGLE),
              "cudaMemAttachSingle 必须与 CU_MEM_ATTACH_SINGLE 同值");
static_assert(static_cast<int>(cudaEventBlockingSync) == static_cast<int>(CU_EVENT_BLOCKING_SYNC),
              "cudaEventBlockingSync 必须与 CU_EVENT_BLOCKING_SYNC 同值");
static_assert(static_cast<int>(cudaEventDisableTiming) == static_cast<int>(CU_EVENT_DISABLE_TIMING),
              "cudaEventDisableTiming 必须与 CU_EVENT_DISABLE_TIMING 同值");
static_assert(static_cast<int>(cudaEventRecordDefault) == static_cast<int>(CU_EVENT_RECORD_DEFAULT),
              "cudaEventRecordDefault 必须与 CU_EVENT_RECORD_DEFAULT 同值");
static_assert(static_cast<int>(cudaEventRecordExternal) == static_cast<int>(CU_EVENT_RECORD_EXTERNAL),
              "cudaEventRecordExternal 必须与 CU_EVENT_RECORD_EXTERNAL 同值");
static_assert(static_cast<int>(cudaAccessPropertyNormal) == static_cast<int>(CU_ACCESS_PROPERTY_NORMAL),
              "cudaAccessPropertyNormal 必须与 CU_ACCESS_PROPERTY_NORMAL 同值");
static_assert(static_cast<int>(cudaAccessPropertyStreaming) ==
                  static_cast<int>(CU_ACCESS_PROPERTY_STREAMING),
              "cudaAccessPropertyStreaming 必须与 CU_ACCESS_PROPERTY_STREAMING 同值");
static_assert(static_cast<int>(cudaAccessPropertyPersisting) ==
                  static_cast<int>(CU_ACCESS_PROPERTY_PERSISTING),
              "cudaAccessPropertyPersisting 必须与 CU_ACCESS_PROPERTY_PERSISTING 同值");
static_assert(static_cast<int>(cudaSyncPolicyAuto) == static_cast<int>(CU_SYNC_POLICY_AUTO),
              "cudaSyncPolicyAuto 必须与 CU_SYNC_POLICY_AUTO 同值");
static_assert(static_cast<int>(cudaSyncPolicySpin) == static_cast<int>(CU_SYNC_POLICY_SPIN),
              "cudaSyncPolicySpin 必须与 CU_SYNC_POLICY_SPIN 同值");
static_assert(static_cast<int>(cudaSyncPolicyYield) == static_cast<int>(CU_SYNC_POLICY_YIELD),
              "cudaSyncPolicyYield 必须与 CU_SYNC_POLICY_YIELD 同值");
static_assert(static_cast<int>(cudaSyncPolicyBlockingSync) ==
                  static_cast<int>(CU_SYNC_POLICY_BLOCKING_SYNC),
              "cudaSyncPolicyBlockingSync 必须与 CU_SYNC_POLICY_BLOCKING_SYNC 同值");
static_assert(static_cast<int>(cudaLaunchMemSyncDomainDefault) ==
                  static_cast<int>(CU_LAUNCH_MEM_SYNC_DOMAIN_DEFAULT),
              "cudaLaunchMemSyncDomainDefault 必须与 CU_LAUNCH_MEM_SYNC_DOMAIN_DEFAULT 同值");
static_assert(static_cast<int>(cudaLaunchMemSyncDomainRemote) ==
                  static_cast<int>(CU_LAUNCH_MEM_SYNC_DOMAIN_REMOTE),
              "cudaLaunchMemSyncDomainRemote 必须与 CU_LAUNCH_MEM_SYNC_DOMAIN_REMOTE 同值");
static_assert(static_cast<int>(cudaDriverEntryPointSuccess) ==
                  static_cast<int>(CU_GET_PROC_ADDRESS_SUCCESS),
              "cudaDriverEntryPointSuccess 必须与 CU_GET_PROC_ADDRESS_SUCCESS 同值");
static_assert(static_cast<int>(cudaDriverEntryPointSymbolNotFound) ==
                  static_cast<int>(CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND),
              "cudaDriverEntryPointSymbolNotFound 必须与 CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND 同值");
static_assert(static_cast<int>(cudaDriverEntryPointVersionNotSufficent) ==
                  static_cast<int>(CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT),
              "cudaDriverEntryPointVersionNotSufficent 必须与 "
              "CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT 同值");

// 函数属性：runtime 的 `cudaFuncAttribute` 合法范围是 8..15，
// 驱动的 `CUfunction_attribute` 在这 8 个值上**逐个相同**
// （MAX_DYNAMIC_SHARED_SIZE_BYTES=8 / PREFERRED_SHARED_MEMORY_CARVEOUT=9 /
//  CLUSTER_SIZE_MUST_BE_SET=10 / REQUIRED_CLUSTER_WIDTH=11 / HEIGHT=12 /
//  DEPTH=13 / NON_PORTABLE_CLUSTER_SIZE_ALLOWED=14 /
//  CLUSTER_SCHEDULING_POLICY_PREFERENCE=15）。
static_assert(static_cast<int>(cudaFuncAttributeMaxDynamicSharedMemorySize) ==
                  static_cast<int>(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES),
              "MaxDynamicSharedMemorySize 必须与驱动同值");
static_assert(static_cast<int>(cudaFuncAttributePreferredSharedMemoryCarveout) ==
                  static_cast<int>(CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT),
              "PreferredSharedMemoryCarveout 必须与驱动同值");
static_assert(static_cast<int>(cudaFuncAttributeClusterDimMustBeSet) ==
                  static_cast<int>(CU_FUNC_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET),
              "ClusterDimMustBeSet 必须与驱动同值");
static_assert(static_cast<int>(cudaFuncAttributeRequiredClusterWidth) ==
                  static_cast<int>(CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH),
              "RequiredClusterWidth 必须与驱动同值");
static_assert(static_cast<int>(cudaFuncAttributeRequiredClusterHeight) ==
                  static_cast<int>(CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT),
              "RequiredClusterHeight 必须与驱动同值");
static_assert(static_cast<int>(cudaFuncAttributeRequiredClusterDepth) ==
                  static_cast<int>(CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH),
              "RequiredClusterDepth 必须与驱动同值");
static_assert(static_cast<int>(cudaFuncAttributeNonPortableClusterSizeAllowed) ==
                  static_cast<int>(CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED),
              "NonPortableClusterSizeAllowed 必须与驱动同值");
static_assert(static_cast<int>(cudaFuncAttributeClusterSchedulingPolicyPreference) ==
                  static_cast<int>(CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE),
              "ClusterSchedulingPolicyPreference 必须与驱动同值");

// 回调 / host 函数：runtime 与 driver 的**函数指针类型不同**
// （runtime 的第二参是 `cudaError_t` / 驱动的第二参是 `CUresult`；
//  runtime 的回调多一个 stream 参数）→ 只能按指针强转。
// ⚠ 两套枚举**数值逐个相同**（CUresult 与 cudaError_t 对齐）→ 强转是安全的。
static_assert(sizeof(cudaStreamCallback_t) == sizeof(CUstreamCallback),
              "cudaStreamCallback_t 与 CUstreamCallback 必须同尺寸");
static_assert(sizeof(cudaHostFn_t) == sizeof(CUhostFn),
              "cudaHostFn_t 与 CUhostFn 必须同尺寸");

// ── ABI 守卫：我们的 19 个入口的**参数类型**必须与官方声明逐字一致 ────────
//
// 「变体/包装函数的参数类型 == 官方基名的参数类型」→ 抄错字段就是**编译错误**，
// 不会变成静默的 ABI 漂移（任务书 §七.4）。
static_assert(std::is_same<decltype(&::cudaStreamCreateWithFlags),
                           cudaError_t (*)(cudaStream_t*, unsigned int)>::value,
              "cudaStreamCreateWithFlags 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaStreamCreateWithPriority),
                           cudaError_t (*)(cudaStream_t*, unsigned int, int)>::value,
              "cudaStreamCreateWithPriority 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaStreamGetAttribute),
                           cudaError_t (*)(cudaStream_t, cudaStreamAttrID,
                                           cudaStreamAttrValue*)>::value,
              "cudaStreamGetAttribute 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaStreamSetAttribute),
                           cudaError_t (*)(cudaStream_t, cudaStreamAttrID,
                                           const cudaStreamAttrValue*)>::value,
              "cudaStreamSetAttribute 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaStreamCopyAttributes),
                           cudaError_t (*)(cudaStream_t, cudaStream_t)>::value,
              "cudaStreamCopyAttributes 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaStreamGetDevice),
                           cudaError_t (*)(cudaStream_t, int*)>::value,
              "cudaStreamGetDevice 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaStreamGetId),
                           cudaError_t (*)(cudaStream_t, unsigned long long*)>::value,
              "cudaStreamGetId 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaStreamGetPriority),
                           cudaError_t (*)(cudaStream_t, int*)>::value,
              "cudaStreamGetPriority 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaStreamWaitEvent),
                           cudaError_t (*)(cudaStream_t, cudaEvent_t, unsigned int)>::value,
              "cudaStreamWaitEvent 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaStreamAddCallback),
                           cudaError_t (*)(cudaStream_t, cudaStreamCallback_t, void*,
                                           unsigned int)>::value,
              "cudaStreamAddCallback 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaStreamAttachMemAsync),
                           cudaError_t (*)(cudaStream_t, void*, size_t, unsigned int)>::value,
              "cudaStreamAttachMemAsync 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaLaunchCooperativeKernel),
                           cudaError_t (*)(const void*, dim3, dim3, void**, size_t,
                                           cudaStream_t)>::value,
              "cudaLaunchCooperativeKernel 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaKernelSetAttributeForDevice),
                           cudaError_t (*)(cudaKernel_t, enum cudaFuncAttribute, int,
                                           int)>::value,
              "cudaKernelSetAttributeForDevice 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaLaunchHostFunc),
                           cudaError_t (*)(cudaStream_t, cudaHostFn_t, void*)>::value,
              "cudaLaunchHostFunc 的参数类型必须与官方声明逐字一致");
// ⚠ 官方把 `cudaGetDriverEntryPoint` 标成 deprecated（建议改用
//   `cudaGetDriverEntryPointByVersion`）—— 但它**仍然工作**，而且本批要实现的
//   **就是它** → 这里局部关掉这一条告警（不是误用，是**刻意实现**它）。
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
static_assert(std::is_same<decltype(&::cudaGetDriverEntryPoint),
                           cudaError_t (*)(const char*, void**, unsigned long long,
                                           enum cudaDriverEntryPointQueryResult*)>::value,
              "cudaGetDriverEntryPoint 的参数类型必须与官方声明逐字一致");
#pragma GCC diagnostic pop
static_assert(std::is_same<decltype(&::cudaGetExportTable),
                           cudaError_t (*)(const void**, const cudaUUID_t*)>::value,
              "cudaGetExportTable 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaEventCreateWithFlags),
                           cudaError_t (*)(cudaEvent_t*, unsigned int)>::value,
              "cudaEventCreateWithFlags 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaEventCreateFromEGLSync),
                           cudaError_t (*)(cudaEvent_t*, void*, unsigned int)>::value,
              "cudaEventCreateFromEGLSync 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaEventRecordWithFlags),
                           cudaError_t (*)(cudaEvent_t, cudaStream_t, unsigned int)>::value,
              "cudaEventRecordWithFlags 的参数类型必须与官方声明逐字一致");

// ════════════════════════════════════════════════════════════════════════════
// 通用小工具
// ════════════════════════════════════════════════════════════════════════════

// runtime 的流句柄 → 驱动的流句柄。
//
// ⚠ **默认流的映射是实测出来的**（见文件头 §五）：runtime 的 stream == 0
//   （cudaStreamDefault）在**非 _ptsz 入口**里指的是 **legacy 默认流**
//   → 必须映射成 CU_STREAM_LEGACY(0x1)。
//   cudaStreamLegacy(0x1)   → CU_STREAM_LEGACY(0x1)
//   cudaStreamPerThread(0x2) → CU_STREAM_PER_THREAD(0x2)
//   普通流句柄              → 原样（runtime 的 cudaStream_t 与驱动的 CUstream
//                             是同一个类型，见上面的 is_same 断言）。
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

// 驱动的 `cudaStreamAttrValue`（= `CUlaunchAttributeValue`）→ runtime 的
// `cudaLaunchAttributeValue`。
//
// ⚠ **按 attr 决定搬哪个成员**：union 的成员都从偏移 0 开始 → 逐个赋值时
//   **后写的会覆盖先写的**。而驱动只写 attr 对应的那一个成员，所以我们就只
//   搬那一个 → 与官方**逐字节一致**（实测：attr=1 时官方写 28 字节，
//   驱动写 32 字节；见文件头 §三）。
void CopyDriverAttrValueToRuntime(cudaStreamAttrID attr, const CUstreamAttrValue& src,
                                  cudaStreamAttrValue* dst) {
  switch (attr) {
    case cudaLaunchAttributeAccessPolicyWindow: {
      // 5 个字段 = 8 + 8 + 4 + 4 + 4 = **28 字节**（官方写的正是这 28 字节；
      // 尾部 4 字节填充**不动**）。
      dst->accessPolicyWindow.base_ptr = src.accessPolicyWindow.base_ptr;
      dst->accessPolicyWindow.num_bytes = src.accessPolicyWindow.num_bytes;
      dst->accessPolicyWindow.hitRatio = src.accessPolicyWindow.hitRatio;
      dst->accessPolicyWindow.hitProp =
          static_cast<enum cudaAccessProperty>(src.accessPolicyWindow.hitProp);
      dst->accessPolicyWindow.missProp =
          static_cast<enum cudaAccessProperty>(src.accessPolicyWindow.missProp);
      break;
    }
    case cudaLaunchAttributeSynchronizationPolicy:
      dst->syncPolicy =
          static_cast<enum cudaSynchronizationPolicy>(src.syncPolicy);
      break;
    case cudaLaunchAttributePriority:
      dst->priority = src.priority;
      break;
    case cudaLaunchAttributeMemSyncDomainMap:
      dst->memSyncDomainMap.default_ = src.memSyncDomainMap.default_;
      dst->memSyncDomainMap.remote = src.memSyncDomainMap.remote;
      break;
    case cudaLaunchAttributeMemSyncDomain:
      dst->memSyncDomain = static_cast<cudaLaunchMemSyncDomain>(src.memSyncDomain);
      break;
    default:
      // 官方与驱动对**未知 attr 都返回 1**（实测）→ 正常走不到这里。
      // 保险起见：把 union 的 `pad` 成员**逐元素**搬过去（不是 memcpy 整个结构体）。
      for (size_t i = 0; i < sizeof(dst->pad); ++i) {
        dst->pad[i] = src.pad[i];
      }
      break;
  }
}

// runtime 的 `cudaLaunchAttributeValue` → 驱动的 `CUlaunchAttributeValue`。
//
// 与上面**对称**：按 attr 搬对应的那一个成员。
void CopyRuntimeAttrValueToDriver(cudaStreamAttrID attr, const cudaStreamAttrValue& src,
                                  CUstreamAttrValue* dst) {
  switch (attr) {
    case cudaLaunchAttributeAccessPolicyWindow:
      dst->accessPolicyWindow.base_ptr = src.accessPolicyWindow.base_ptr;
      dst->accessPolicyWindow.num_bytes = src.accessPolicyWindow.num_bytes;
      dst->accessPolicyWindow.hitRatio = src.accessPolicyWindow.hitRatio;
      dst->accessPolicyWindow.hitProp =
          static_cast<CUaccessProperty>(src.accessPolicyWindow.hitProp);
      dst->accessPolicyWindow.missProp =
          static_cast<CUaccessProperty>(src.accessPolicyWindow.missProp);
      break;
    case cudaLaunchAttributeSynchronizationPolicy:
      dst->syncPolicy = static_cast<CUsynchronizationPolicy>(src.syncPolicy);
      break;
    case cudaLaunchAttributePriority:
      dst->priority = src.priority;
      break;
    case cudaLaunchAttributeMemSyncDomainMap:
      dst->memSyncDomainMap.default_ = src.memSyncDomainMap.default_;
      dst->memSyncDomainMap.remote = src.memSyncDomainMap.remote;
      break;
    case cudaLaunchAttributeMemSyncDomain:
      dst->memSyncDomain = static_cast<CUlaunchMemSyncDomain>(src.memSyncDomain);
      break;
    default:
      for (size_t i = 0; i < sizeof(dst->pad); ++i) {
        dst->pad[i] = src.pad[i];
      }
      break;
  }
}

// ── 观测钩子的计数 ──────────────────────────────────────────────────────────
std::atomic<uint64_t>& LocalCallCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

}  // namespace

namespace opencuda {
namespace cudart {

uint64_t StreamLaunchDispatchEventLocalCallCount() {
  return LocalCallCounter().load(std::memory_order_relaxed);
}

}  // namespace cudart
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// 19 个公开入口
// ════════════════════════════════════════════════════════════════════════════

// ── stream 族 ───────────────────────────────────────────────────────────────

// 创建一条带标志位的流。
//
// 官方声明（cuda_runtime_api.h:1907）：flags 取 `cudaStreamDefault`(0) 或
// `cudaStreamNonBlocking`(1)；**其它值返回 1**（实测：2 / 0xFFFFFFFF → 1，
// 且出参**不被写**）。
// 驱动的 `cuStreamCreate` 用的是**同值**的 `CU_STREAM_DEFAULT`(0) /
// `CU_STREAM_NON_BLOCKING`(1) → 直传。
extern "C" cudaError_t cudaStreamCreateWithFlags(cudaStream_t* pStream, unsigned int flags) {
  OPENCUDA_RECORD_LOCAL(cudaStreamCreateWithFlags);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (pStream == nullptr) {
    // 官方实测：pStream == NULL → 1（不是段错误）。
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  const DriverStreamApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.stream_create(reinterpret_cast<CUstream*>(pStream), flags));
}

// 创建一条带优先级的流。
//
// 官方声明（cuda_runtime_api.h:1959）：优先级超出范围时官方**钳位**
// （实测：-100000 → -5、100000 → 0），驱动**同样钳位**（实测逐位相同）。
// ⚠ runtime 与驱动的优先级范围**在本机完全一致**（实测
//   `cudaDeviceGetStreamPriorityRange` = least 0 / greatest -5；
//   `cuCtxGetStreamPriorityRange` = least 0 / greatest -5）→ 直传。
extern "C" cudaError_t cudaStreamCreateWithPriority(cudaStream_t* pStream, unsigned int flags, int priority) {
  OPENCUDA_RECORD_LOCAL(cudaStreamCreateWithPriority);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (pStream == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  const DriverStreamApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(
      api.stream_create_with_priority(reinterpret_cast<CUstream*>(pStream), flags, priority));
}

// 读流的属性。
//
// 官方声明（cuda_runtime_api.h:2132）：出参是**联合体** `cudaStreamAttrValue`。
// ⚠ **出参的写入字节数必须与官方一致**（实测：attr=1 时官方写 **28** 字节，
//   驱动写 **32** 字节）→ 用局部缓冲接住驱动结果，再按 attr 逐字段搬。
// ⚠ value_out == NULL 时**官方会段错误** → 我们返回 1（见文件头 §四）。
extern "C" cudaError_t cudaStreamGetAttribute(cudaStream_t hStream, cudaStreamAttrID attr, cudaStreamAttrValue* value_out) {
  OPENCUDA_RECORD_LOCAL(cudaStreamGetAttribute);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (value_out == nullptr) {
    // 官方在这里**段错误**（驱动没有空指针检查，官方 runtime 也没挡）。
    // 我们不崩：返回 InvalidValue。
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  const DriverStreamApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  CUstreamAttrValue driver_value;
  const cudaError_t rc = ToCudaError(api.stream_get_attribute(
      TranslateStream(hStream), static_cast<CUstreamAttrID>(attr), &driver_value));
  if (rc != cudaSuccess) {
    return rc;
  }
  CopyDriverAttrValueToRuntime(attr, driver_value, value_out);
  return cudaSuccess;
}

// 设置流的属性。
//
// 官方声明（cuda_runtime_api.h:2156）：入参是**联合体** `cudaStreamAttrValue`。
// 驱动的校验与官方**逐项一致**（实测：hitRatio 越界 / missProp=Persisting
// 都返回 1；hitProp 越界、num_bytes=0 都返回 0）→ 直传。
// ⚠ value == NULL 时**官方会段错误** → 我们返回 1（见文件头 §四）。
extern "C" cudaError_t cudaStreamSetAttribute(cudaStream_t hStream, cudaStreamAttrID attr, const cudaStreamAttrValue* value) {
  OPENCUDA_RECORD_LOCAL(cudaStreamSetAttribute);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (value == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  const DriverStreamApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  CUstreamAttrValue driver_value;
  std::memset(&driver_value, 0, sizeof(driver_value));
  CopyRuntimeAttrValueToDriver(attr, *value, &driver_value);
  return ToCudaError(api.stream_set_attribute(TranslateStream(hStream),
                                              static_cast<CUstreamAttrID>(attr),
                                              &driver_value));
}

// 把 src 的属性拷到 dst。
//
// 官方声明（cuda_runtime_api.h:2111）。实测：dst==src / dst==NULL / src==NULL
// **都返回 0**（官方与驱动一致）→ 直传，不做额外校验。
extern "C" cudaError_t cudaStreamCopyAttributes(cudaStream_t dst, cudaStream_t src) {
  OPENCUDA_RECORD_LOCAL(cudaStreamCopyAttributes);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverStreamApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.stream_copy_attributes(TranslateStream(dst), TranslateStream(src)));
}

// 查流属于哪个设备。
//
// 官方声明（cuda_runtime_api.h:2076）：出参是 `int*`；驱动的 `CUdevice` 也是
// `int`（cuda.h:281）→ **同一个类型**，直接传。
// ⚠ device == NULL 时**官方会段错误** → 我们返回 1（见文件头 §四）。
extern "C" cudaError_t cudaStreamGetDevice(cudaStream_t hStream, int* device) {
  OPENCUDA_RECORD_LOCAL(cudaStreamGetDevice);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (device == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  const DriverStreamApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.stream_get_device(TranslateStream(hStream),
                                           reinterpret_cast<CUdevice*>(device)));
}

// 查流的 id。
//
// 官方声明（cuda_runtime_api.h:2050）：出参是 `unsigned long long*`；
// 驱动的出参类型**逐字相同**（cuda.h:15123）→ 直接传。
// ⚠ id 的具体数值是**实现定义**的（实测：普通流 13、legacy 流 7），
//   官方与驱动一致，但跨版本 / 跨进程不保证相同。
extern "C" cudaError_t cudaStreamGetId(cudaStream_t hStream, unsigned long long* streamId) {
  OPENCUDA_RECORD_LOCAL(cudaStreamGetId);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverStreamApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.stream_get_id(TranslateStream(hStream), streamId));
}

// 查流的优先级。
//
// 官方声明（cuda_runtime_api.h:1987）：出参是 `int*`；驱动逐字相同 → 直接传。
extern "C" cudaError_t cudaStreamGetPriority(cudaStream_t hStream, int* priority) {
  OPENCUDA_RECORD_LOCAL(cudaStreamGetPriority);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverStreamApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.stream_get_priority(TranslateStream(hStream), priority));
}

// 让流等待一个事件。
//
// 官方声明（cuda_runtime_api.h:2221）：flags 目前只有 0（`cudaEventWaitDefault`）。
// 实测：flags=1 → **401**（`cudaErrorIllegalState`，不在捕获中不能用
// external 事件）；event==NULL → **400**（`cudaErrorInvalidResourceHandle`）→
// 官方与驱动**逐项一致** → 直传。
extern "C" cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags) {
  OPENCUDA_RECORD_LOCAL(cudaStreamWaitEvent);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverStreamApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.stream_wait_event(TranslateStream(stream),
                                           reinterpret_cast<CUevent>(event), flags));
}

// 在流上注册一个回调。
//
// 官方声明（cuda_runtime_api.h:2296）。
// ⚠ **CUDA 12 起官方把它标成 deprecated，但 CUDA 13.0 仍然完整支持**
//   （实测：返回 0，且回调**确实被调用**；驱动同样）→ 直通即可。
// ⚠ 回调的函数指针类型不同（runtime 第二参是 `cudaError_t`，驱动是
//   `CUresult`；runtime 多一个 stream 参数）→ 按指针强转。
//   两套枚举数值逐个相同 → 行为一致。
extern "C" cudaError_t cudaStreamAddCallback(cudaStream_t stream, cudaStreamCallback_t callback, void* userData, unsigned int flags) {
  OPENCUDA_RECORD_LOCAL(cudaStreamAddCallback);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverStreamApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.stream_add_callback(
      TranslateStream(stream), reinterpret_cast<CUstreamCallback>(callback), userData, flags));
}

// 改变托管内存的流关联。
//
// 官方声明（cuda_runtime_api.h:2429）。
// ⚠ **校验顺序**（实测）：官方**先**判 devPtr == NULL（返回 1，**不崩**），
//   **再**用 flags 去查表 → flags == 0 时官方与驱动**都段错误**。
//   flags 的合法值只有 1 / 2 / 4（`cudaMemAttachGlobal` / `cudaMemAttachHost` /
//   `cudaMemAttachSingle`）；实测 3 / 5 / 6 / 8 / 0xFFFFFFFF 官方与驱动**都返回 1**。
//   → 我们按同样的顺序挡：**先** devPtr，再 flags → 行为与官方一致且不崩。
// ⚠ 驱动的入参是 `CUdeviceptr`（**整数**）→ 指针要按位转成整数再传。
extern "C" cudaError_t cudaStreamAttachMemAsync(cudaStream_t stream, void* devPtr, size_t length, unsigned int flags) {
  OPENCUDA_RECORD_LOCAL(cudaStreamAttachMemAsync);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (devPtr == nullptr) {
    // 官方实测：devPtr == NULL → 1（官方与驱动一致）。
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (flags != 1u && flags != 2u && flags != 4u) {
    // 官方在这里**段错误**（驱动也一样）→ 我们返回 InvalidValue，不崩。
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  const DriverStreamApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const CUdeviceptr dptr = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(devPtr));
  return ToCudaError(api.stream_attach_mem_async(TranslateStream(stream), dptr, length, flags));
}

// ── launch 族 ───────────────────────────────────────────────────────────────

// 合作式启动内核。
//
// ⚠ **转发官方**（理由见文件头 §一·B-1）：runtime 的 `func` 是**宿主侧符号**，
//   驱动要的是 **CUfunction**；libcuda.so.1 **没有**任何 API 能把前者转成
//   后者（实测 `cuFuncGetHandle` / `cuKernelGetHandle` **不存在**）。
//   而且错误码本来就不同（实测：func==NULL → 官方 98 / 驱动 400）。
extern "C" cudaError_t cudaLaunchCooperativeKernel(const void* func, dim3 gridDim, dim3 blockDim, void** args, size_t sharedMem, cudaStream_t stream) {
  return OPENCUDA_FORWARD_CUDA(cudaLaunchCooperativeKernel, func, gridDim, blockDim, args,
                                sharedMem, stream);
}

// 给「某个 device 上的某个 kernel」设函数属性。
//
// 官方声明（cuda_runtime_api.h:13566）。
// ⚠ **校验顺序**：官方**先**校验 attr（合法范围 = `cudaFuncAttribute` 的
//   8..15），**再**碰 kernel；驱动是**先**碰 kernel（NULL → 400）。
//   实测：kernel==NULL 且 attr 非法 → 官方 **1** / 驱动 **400**。
//   → 我们**先**校验 attr → 与官方一致。
// ⚠ `cudaKernel_t` 与 `CUkernel` 是**同一个类型** → 直接传。
extern "C" cudaError_t cudaKernelSetAttributeForDevice(cudaKernel_t kernel, enum cudaFuncAttribute attr, int value, int device) {
  OPENCUDA_RECORD_LOCAL(cudaKernelSetAttributeForDevice);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const int attr_value = static_cast<int>(attr);
  if (attr_value < static_cast<int>(cudaFuncAttributeMaxDynamicSharedMemorySize) ||
      attr_value > static_cast<int>(cudaFuncAttributeClusterSchedulingPolicyPreference)) {
    // 官方在这里就返回 1（**先于** kernel 的检查）→ 与官方一致。
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  const DriverStreamApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.kernel_set_attribute(static_cast<CUfunction_attribute>(attr_value),
                                              value, kernel, device));
}

// 在流上排一个 host 函数。
//
// 官方声明（cuda_runtime_api.h:4144）。
// ⚠ fn == NULL 时官方返回 **0**（不校验）→ 驱动同样返回 0 → 直传。
// ⚠ `cudaHostFn_t` 与 `CUhostFn` 是**不同的函数指针类型** → 按指针强转
//   （参数列表逐字相同：都是 `void (*)(void*)`）。
extern "C" cudaError_t cudaLaunchHostFunc(cudaStream_t stream, cudaHostFn_t fn, void* userData) {
  OPENCUDA_RECORD_LOCAL(cudaLaunchHostFunc);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverStreamApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.launch_host_func(TranslateStream(stream),
                                          reinterpret_cast<CUhostFn>(fn), userData));
}

// ── dispatch 族 ─────────────────────────────────────────────────────────────

// 取驱动 API 的入口点。
//
// 官方声明（cuda_runtime_api.h:13101，**已废弃** → 官方建议用
// `cudaGetDriverEntryPointByVersion`，但它**仍然工作**）。
// ⚠ 驱动的对应物是 `cuGetProcAddress_v2`（基名是 v1 ABI）。
//   驱动侧**多一个「版本号」参数** → 我们传 `CUDART_VERSION`（= 13000，
//   与 runtime 的 `cudaVersion` 同值）→ 实测两侧返回**同一个函数指针**。
// ⚠ symbol == NULL / funcPtr == NULL 时**官方会段错误** → 我们返回 1。
extern "C" cudaError_t cudaGetDriverEntryPoint(const char* symbol, void** funcPtr, unsigned long long flags, enum cudaDriverEntryPointQueryResult* driverStatus) {
  OPENCUDA_RECORD_LOCAL(cudaGetDriverEntryPoint);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (symbol == nullptr || funcPtr == nullptr) {
    // 官方在这里**段错误** → 我们不崩，返回 InvalidValue。
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  const DriverStreamApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  CUdriverProcAddressQueryResult status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
  const cudaError_t rc =
      ToCudaError(api.get_proc_address(symbol, funcPtr, CUDART_VERSION,
                                       static_cast<cuuint64_t>(flags), &status));
  if (rc != cudaSuccess) {
    return rc;
  }
  if (driverStatus != nullptr) {
    *driverStatus = static_cast<enum cudaDriverEntryPointQueryResult>(status);
  }
  return cudaSuccess;
}

// 取 runtime 的导出表。
//
// ⚠ **转发官方**（理由见文件头 §一·B-2）：导出表的 UUID 与布局**都不是公开
//   接口**（NVIDIA 官方论坛答复：*"cuGetExportTable is undocumented by
//   NVIDIA"*）；实测官方与驱动在零 UUID 下都返回 1 → 没有公开途径拿到表。
//   复刻它 = 逆向（AGENTS.md §7.2 禁止）。
extern "C" cudaError_t cudaGetExportTable(const void** ppExportTable, const cudaUUID_t* pExportTableId) {
  return OPENCUDA_FORWARD_CUDA(cudaGetExportTable, ppExportTable, pExportTableId);
}

// ── event 族 ────────────────────────────────────────────────────────────────

// 创建带标志位的事件。
//
// 官方声明（cuda_runtime_api.h:2798）：flags 取 `cudaEventDefault`(0) /
// `cudaEventBlockingSync`(1) / `cudaEventDisableTiming`(2)；**其它值返回 1**
// （实测：4 / 8 / 0xFFFFFFFF → 1，出参**不被写**）。
// ⚠ 驱动的 `cuEventCreate` **也带 flags**，且取值**逐个相同**
//   （CU_EVENT_DEFAULT=0 / BLOCKING_SYNC=1 / DISABLE_TIMING=2）→ 直传。
// ⚠ 驱动建的事件与 runtime 建的事件**可以互相用**（实测：驱动建的事件被
//   官方 `cudaEventRecord` 记录 → 0；runtime 建的事件被驱动记录 → 0）。
extern "C" cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags) {
  OPENCUDA_RECORD_LOCAL(cudaEventCreateWithFlags);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (event == nullptr) {
    // 官方实测：event == NULL → 1。
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  const DriverStreamApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.event_create(reinterpret_cast<CUevent*>(event), flags));
}

// 从一个 EGL sync 对象创建事件。
//
// ⚠ **转发官方**（理由见文件头 §一·B-3）：实测 libcuda.so.1 **不导出**
//   `cuEventCreateFromEGLSync` → 驱动侧**没有可调用的等价物**。
//   官方在 eglSync == NULL 时返回 **801**（`cudaErrorNotSupported`）。
extern "C" cudaError_t cudaEventCreateFromEGLSync(cudaEvent_t* phEvent, void* eglSync, unsigned int flags) {
  return OPENCUDA_FORWARD_CUDA(cudaEventCreateFromEGLSync, phEvent, eglSync, flags);
}

// 带标志位地记录一个事件。
//
// 官方声明（cuda_runtime_api.h:2887）。实测：flags=0 → 0；flags=1
// （`cudaEventRecordExternal`）→ **401**（`cudaErrorIllegalState`，不在捕获中
// 不能用 external 事件）；flags=2 / 4 / 0xFFFFFFFF → 1；event==NULL → **400**
// → 官方与驱动**逐项一致** → 直传。
extern "C" cudaError_t cudaEventRecordWithFlags(cudaEvent_t event, cudaStream_t stream, unsigned int flags) {
  OPENCUDA_RECORD_LOCAL(cudaEventRecordWithFlags);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverStreamApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.event_record_with_flags(reinterpret_cast<CUevent>(event),
                                                 TranslateStream(stream), flags));
}

// ── 观测钩子（只读计数，不改行为） ──────────────────────────────────────────
//
// 单元测试用它证明「走的是本地路径（驱动 API 直通）」而不是「转发给官方」——
// 这两条路径的**返回值完全一样**（本地路径必须与官方一致才有意义），
// 光看结果无法区分（与 graph_capture_chain.cc 同一思路）。
extern "C" unsigned long long opencuda_cudart_stream_launch_dispatch_event_local_count(void) {
  return ::opencuda::cudart::StreamLaunchDispatchEventLocalCallCount();
}
