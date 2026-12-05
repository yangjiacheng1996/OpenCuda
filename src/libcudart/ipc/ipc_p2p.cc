// OpenCuda · libcudart · ipc · 「IPC 句柄」+「P2P 对等访问」这一族（10 个符号）
//
// 任务：T-m7-runtime-ipc-p2p · SA-0037
//
// ── 本文件负责的 10 个符号 ───────────────────────────────────────────────────
//
//   ipc : cudaIpcGetMemHandle        cudaIpcOpenMemHandle
//         cudaIpcCloseMemHandle       cudaIpcGetEventHandle
//         cudaIpcOpenEventHandle
//   p2p : cudaDeviceCanAccessPeer    cudaDeviceEnablePeerAccess
//         cudaDeviceDisablePeerAccess cudaDeviceGetP2PAttribute
//         cudaDeviceGetP2PAtomicCapabilities
//
// 官方声明见 CUDA 13.0 的 `cuda_runtime_api.h`（runtime 侧）、`cuda.h` +
// `driver_types.h`（驱动侧）；**只抄声明，不抄实现**（AGENTS.md §7.2 净室）。
// 本文件**不复写**那 10 条原型：一来头文件已经随 toolkit 提供，二来避免
// tools/forward/gen_forwarders.py 的行扫描把「注释里的完整签名」误判成
// 「已实现的强定义」（它不区分注释与代码，见 runtime_vdpau.cc 的说明）。
//
// ════════════════════════════════════════════════════════════════════════════
// 一、为什么这 10 个能「自研」而不用转发
// ════════════════════════════════════════════════════════════════════════════
//
// 官方这一族是**驱动 API 的薄封装**：runtime 把参数翻译成驱动的同款参数，
// 交给驱动去做；出参再原样搬回来。
// → 我们走**同一条路**（同一个驱动函数、同样的参数）→ 行为与官方**逐项一致**。
//
// ⚠️ **本批实测（2026-12-04 · CUDA 13.0 · RTX 4070 Laptop sm_89 · 单卡）**：
//   对 40+ 个场景（含正常路径与全部错误路径）逐项对比
//   「官方 runtime 的返回码」与「驱动的返回码」→ **逐项一致**。
//   （逐项数据见 docs/runtime-surface.md 的「IPC / P2P」一节。）
//
// ════════════════════════════════════════════════════════════════════════════
// 二、**两处与任务书前提不同**的地方（已按头文件/实测修正）
// ════════════════════════════════════════════════════════════════════════════
//
// 【A】`cuIpcOpenMemHandle` 取 **v2**，不是基名
//
//   cuda.h:154 有 `#define cuIpcOpenMemHandle cuIpcOpenMemHandle_v2`
//   → CUDA 13.0 的**公开头文件**里，源码级的 `cuIpcOpenMemHandle`
//     **就是** `cuIpcOpenMemHandle_v2`（预处理实测：调用点展开成
//     `cuIpcOpenMemHandle_v2(&p, h, 0)`）。
//   → libcuda.so.1 里那个**基名** `cuIpcOpenMemHandle` 是**遗留 v1 ABI**。
//   → 官方 runtime 是拿同一份 cuda.h 编的 → 它调的就是 `_v2`。
//   ⚠️ 实测 v1 与 v2 在**所有可测场景**上返回码逐项相同（见
//      docs/runtime-surface.md）→ 选 v2 是「按头文件办事」，不是靠猜。
//
// 【B】`cuCtxEnablePeerAccess` 的**第一个参数是 peer 的 context，不是 device**
//
//   任务书写的是 `cuCtxEnablePeerAccess(CUcontext ctx, CUdevice peerDevice,
//   unsigned int flags)`（3 个参数）—— **CUDA 13.0 的真实签名是 2 个参数**：
//
//     CUresult cuCtxEnablePeerAccess(CUcontext peerContext, unsigned int Flags);
//     CUresult cuCtxDisablePeerAccess(CUcontext peerContext);
//
//   （cuda.h:23895 / 23922；实测 nm 的导出表里**没有** cuDeviceEnablePeerAccess
//     / cuDeviceDisablePeerAccess —— 驱动**只有 context 级**的这两个。）
//   → runtime 的 **device 级**语义只能这样落地：
//       peer 的 context ← cuDevicePrimaryCtxRetain(peerDevice)（**顺带校验设备号**）
//       当前 context  ← 驱动当前 context（runtime 语义 = 当前设备的主 context）
//     详见 §四 的实测表。
//
// ════════════════════════════════════════════════════════════════════════════
// 三、官方行为实测（2026-12-04 · CUDA 13.0 · RTX 4070 Laptop sm_89 · 单卡）
// ════════════════════════════════════════════════════════════════════════════
//
// ── 3.1 IPC 族的错误路径 ───────────────────────────────────────────────────
//
//   cudaIpcGetMemHandle(&h, NULL)          → **1**（cudaErrorInvalidValue）
//   cudaIpcGetMemHandle(&h, 主机指针)       → **1**（不是设备地址）
//   cudaIpcGetMemHandle(&h, 未分配的设备地址) → **1**
//   cudaIpcGetMemHandle(&h, 合法设备地址)   → **0**，句柄被写（64 字节）
//   cudaIpcGetMemHandle(&h, 基址+256)       → **0**，句柄与基址**同一个**
//   cudaIpcGetMemHandle(NULL, 合法设备地址) → **段错误**（官方崩！见 §五）
//   cudaIpcGetMemHandle(NULL, NULL)         → **1**
//
//   cudaIpcOpenMemHandle(&p, 全零句柄, 0)  → **1**，出参**不被写**
//   cudaIpcOpenMemHandle(&p, 全零句柄, 1)  → **1**，出参不被写
//   cudaIpcOpenMemHandle(NULL, 合法句柄, 0) → **1**
//   cudaIpcOpenMemHandle(&p, 本进程句柄, 0) → **1**（同进程不能开自己的）
//   cudaIpcOpenMemHandle(&p, 本进程句柄, 1) → **201**（cudaErrorDeviceUninitialized）
//   cudaIpcOpenMemHandle(&p, 本进程句柄, 2) → **1**
//   cudaIpcOpenMemHandle(&p, 本进程句柄, ~0) → **201**
//
//   cudaIpcCloseMemHandle(NULL)             → **1**
//   cudaIpcCloseMemHandle(没开过的设备指针) → **1**
//   cudaIpcCloseMemHandle(主机指针)         → **1**
//
//   cudaIpcGetEventHandle(&h, NULL)        → **1**，句柄不被写
//   cudaIpcGetEventHandle(&h, 非 IPC 事件)  → **400**（cudaErrorInvalidResourceHandle）
//   cudaIpcGetEventHandle(&h, IPC 事件)     → **0**，句柄被写
//   cudaIpcGetEventHandle(NULL, NULL)       → **1**
//   cudaIpcGetEventHandle(NULL, 非 IPC 事件) → **400**
//   cudaIpcGetEventHandle(NULL, IPC 事件)   → **段错误**（官方崩！见 §五）
//
//   ⚠️ **句柄内容不可跨进程比较**：它编码了进程/分配的身份。
//      （但**同进程内**官方 runtime 与驱动产出的句柄**逐字节相同** —— 因为
//        runtime 就是那次驱动调用本身。实测同进程比对：完全一致。）
//
// ── 3.2 P2P 族的错误路径（**单卡机**上多数只能测错误路径）────────────────
//
//   cudaDeviceCanAccessPeer(&x, 0, 0)      → **0**，x=**0**（自己不能 P2P 自己）
//   cudaDeviceCanAccessPeer(&x, 0, 1)      → **101**，x **不被写**
//   cudaDeviceCanAccessPeer(&x, 1, 0)      → **101**，x 不被写
//   cudaDeviceCanAccessPeer(&x, -1, 0)      → **101**，x 不被写
//   cudaDeviceCanAccessPeer(NULL, 0, 0)    → **1**
//   cudaDeviceCanAccessPeer(NULL, 0, 1)    → **101**  ← ⚠️ **设备校验在出参校验之前**
//
//   cudaDeviceEnablePeerAccess(0, 0)       → **217**（cudaErrorPeerAccessUnsupported）
//   cudaDeviceEnablePeerAccess(1, 0)       → **101**（设备不存在）
//   cudaDeviceEnablePeerAccess(0, 1)       → **1**（flags 必须为 0）
//   cudaDeviceEnablePeerAccess(-1, 0)      → **101**
//   cudaDeviceEnablePeerAccess(1, 1)       → **101**（**设备校验在 flags 校验之前**）
//   cudaDeviceDisablePeerAccess(0)         → **705**（cudaErrorPeerAccessNotEnabled）
//   cudaDeviceDisablePeerAccess(1)         → **101**
//   cudaDeviceDisablePeerAccess(-1)        → **101**
//
//   cudaDeviceGetP2PAttribute(&v, attr, 0, 0) → **101**（src==dst 非法），v 不被写
//   cudaDeviceGetP2PAttribute(&v, attr, 0, 1) → **101**，v 不被写
//   cudaDeviceGetP2PAttribute(NULL, attr, …)  → **1**
//
//   cudaDeviceGetP2PAtomicCapabilities(&c, ops, n, 0, 0) → **101**（src==dst）
//   cudaDeviceGetP2PAtomicCapabilities(NULL, …)          → **1**
//   cudaDeviceGetP2PAtomicCapabilities(&c, NULL, …)       → **1**
//   cudaDeviceGetP2PAtomicCapabilities(&c, ops, 0, …)    → **1**
//   ⚠️ count 极大（实测 1000000）时官方返回 **101** 且**不读** operations 数组
//      → **数组必须在设备校验之后才读**（见 §四 的实现说明）。
//
// ════════════════════════════════════════════════════════════════════════════
// 四、实现说明（逐个符号的「为什么这样写」）
// ════════════════════════════════════════════════════════════════════════════
//
// 【IPC 族】三个「出参是 64 字节不透明数组」的函数，
//   runtime 侧是 `struct { char reserved[64]; }`，驱动侧是**另一个**结构体标签。
//   → **不能**直接把 runtime 的指针当驱动指针用（不同类型）。
//   → 做法：驱动侧用**局部**结构体接住，成功后**逐字段**（reserved 数组）搬回去。
//
// 【cudaDeviceCanAccessPeer】**校验顺序**与驱动不同：
//   官方：设备号非法 → 101；出参为 NULL → 1。驱动：出参为 NULL → 1（**先**）。
//   → 做法：**先用合法的局部出参**调驱动拿到「设备是否合法」的判定，
//     再判出参是否为 NULL —— 与官方同序。
//
// 【cudaDeviceGetP2PAtomicCapabilities】operations 是**数组**且「设备校验先于
//   读数组」（官方实测 count=1000000 仍返回 101 且不崩）。
//   → 做法：先用「合法的 op + count=1」探一次设备合法性；通过后才把调用方的
//     count 个元素**逐个**翻译成驱动枚举，再调驱动。
//
// 【cudaDeviceEnable/DisablePeerAccess】驱动只有 context 级版本（见 §二【B】）。
//   → 做法：peer 的 context ← cuDevicePrimaryCtxRetain(peerDevice)
//     （**顺带**做设备号校验 → 101，与官方同序）；
//     当前 context ← 驱动的当前 context（runtime 语义 = 当前设备的主 context）；
//     然后 cuCtxEnablePeerAccess(peerCtx, flags) / cuCtxDisablePeerAccess(peerCtx)。
//   ⚠️ 主 context 的引用**故意不释放**：启用对等访问后该 context 必须一直存活
//     （官方语义：「在显式关闭之前一直可访问」）→ 释放会破坏它。
//     每个设备最多多持有一份引用（有界）。
//
// ════════════════════════════════════════════════════════════════════════════
// 五、**唯一**一处与官方不同的地方（如实记录）
// ════════════════════════════════════════════════════════════════════════════
//
// 官方在**两个**入参组合上**段错误**（不是返回错误码）：
//
//   cudaIpcGetMemHandle(NULL, 合法设备地址)      → 官方段错误
//   cudaIpcGetEventHandle(NULL, 合法 IPC 事件)   → 官方段错误
//
// 原因：官方 runtime 先校验**事件/指针的合法性**，然后**无条件解引用出参**。
//   实测：出参为 NULL、而事件/指针**也非法**时官方返回 1（先判了前者）；
//   出参为 NULL、而事件/指针**合法**时才崩。
//
// 一个库因为参数为空就段错误是**内存安全缺陷**，不是值得复刻的「行为」。
// → 我们返回 **cudaErrorInvalidValue(1)**，不崩。
//   （1 也正是**驱动自己**对「NULL 出参」给出的码 → 与驱动一致。）
// 差分测试若覆盖这两条路径，期望值应写「官方崩 / 我们返回 1」。
// 其余全部路径与官方**逐字一致**。
//
// ════════════════════════════════════════════════════════════════════════════
// 六、驱动 API 全部 dlsym（硬约束）
// ════════════════════════════════════════════════════════════════════════════
//
// 构建期**绝不**引用 cuIpc* / cuDevice* / cuCtx* —— 那会给产物新增
// `NEEDED libcuda.so.1` → 违反 ADR-002「产物不得 NEEDED 任何可被替换的库」。
// → 运行时 `dlopen("libcuda.so.1")`（**库名**，不是绝对路径）+ `dlsym`，
//   进程内只解析一次（与 graph_capture_chain.cc、stream_launch_dispatch_event.cc
//   同一套）。

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <dlfcn.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/driver_init.h"
#include "common/last_error.h"
#include "libcudart/ipc/ipc_p2p.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

// ── 驱动 API 的函数指针类型（自己写，不依赖 cuda.h 的宏）──────────────────
//
// ⚠ cuda.h 里 cuDevicePrimaryCtxRelease 被 #define 到 _v2；cuIpcOpenMemHandle
//   被 #define 到 _v2。本文件用**字符串** dlsym，绕开那些宏。
using DriverIpcGetMemHandleFn = CUresult (*)(CUipcMemHandle*, CUdeviceptr);
using DriverIpcOpenMemHandleFn = CUresult (*)(CUdeviceptr*, CUipcMemHandle, unsigned int);
using DriverIpcCloseMemHandleFn = CUresult (*)(CUdeviceptr);
using DriverIpcGetEventHandleFn = CUresult (*)(CUipcEventHandle*, CUevent);
using DriverIpcOpenEventHandleFn = CUresult (*)(CUevent*, CUipcEventHandle);
using DriverCanAccessPeerFn = CUresult (*)(int*, CUdevice, CUdevice);
using DriverCtxEnablePeerAccessFn = CUresult (*)(CUcontext, unsigned int);
using DriverCtxDisablePeerAccessFn = CUresult (*)(CUcontext);
using DriverGetP2PAttributeFn = CUresult (*)(int*, CUdevice_P2PAttribute, CUdevice, CUdevice);
using DriverGetP2PAtomicCapsFn = CUresult (*)(unsigned int*, const CUatomicOperation*, unsigned int,
                                             CUdevice, CUdevice);
using DriverPrimaryCtxRetainFn = CUresult (*)(CUcontext*, CUdevice);
using DriverCtxGetCurrentFn = CUresult (*)(CUcontext*);
using DriverCtxSetCurrentFn = CUresult (*)(CUcontext);
using DriverInitFn = CUresult (*)(unsigned int);

// 驱动 API 的入口集合（全部 dlsym，构建期不链接）。
struct DriverIpcP2PApi {
  DriverIpcGetMemHandleFn ipc_get_mem_handle = nullptr;
  DriverIpcOpenMemHandleFn ipc_open_mem_handle = nullptr;
  DriverIpcCloseMemHandleFn ipc_close_mem_handle = nullptr;
  DriverIpcGetEventHandleFn ipc_get_event_handle = nullptr;
  DriverIpcOpenEventHandleFn ipc_open_event_handle = nullptr;
  DriverCanAccessPeerFn device_can_access_peer = nullptr;
  DriverCtxEnablePeerAccessFn ctx_enable_peer_access = nullptr;
  DriverCtxDisablePeerAccessFn ctx_disable_peer_access = nullptr;
  DriverGetP2PAttributeFn device_get_p2p_attribute = nullptr;
  DriverGetP2PAtomicCapsFn device_get_p2p_atomic_caps = nullptr;
  DriverPrimaryCtxRetainFn device_primary_ctx_retain = nullptr;
  DriverCtxGetCurrentFn ctx_get_current = nullptr;
  DriverCtxSetCurrentFn ctx_set_current = nullptr;
  DriverInitFn init = nullptr;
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
const DriverIpcP2PApi& GetDriverApi() {
  static DriverIpcP2PApi api;
  static std::once_flag once;
  std::call_once(once, []() {
    void* handle = DriverHandle();
    if (handle == nullptr) {
      return;
    }
    api.ipc_get_mem_handle =
        reinterpret_cast<DriverIpcGetMemHandleFn>(dlsym(handle, "cuIpcGetMemHandle"));
    // ⚠ cuda.h:154 把 `cuIpcOpenMemHandle` #define 成 `cuIpcOpenMemHandle_v2`
    //   → CUDA 13.0 的公开 API 用的就是 _v2。基名是遗留 v1 ABI。
    //   （若某个驱动只导出基名，则退回基名 —— 两者实测行为逐项相同。）
    api.ipc_open_mem_handle =
        reinterpret_cast<DriverIpcOpenMemHandleFn>(dlsym(handle, "cuIpcOpenMemHandle_v2"));
    if (api.ipc_open_mem_handle == nullptr) {
      api.ipc_open_mem_handle =
          reinterpret_cast<DriverIpcOpenMemHandleFn>(dlsym(handle, "cuIpcOpenMemHandle"));
    }
    api.ipc_close_mem_handle =
        reinterpret_cast<DriverIpcCloseMemHandleFn>(dlsym(handle, "cuIpcCloseMemHandle"));
    api.ipc_get_event_handle =
        reinterpret_cast<DriverIpcGetEventHandleFn>(dlsym(handle, "cuIpcGetEventHandle"));
    api.ipc_open_event_handle =
        reinterpret_cast<DriverIpcOpenEventHandleFn>(dlsym(handle, "cuIpcOpenEventHandle"));
    api.device_can_access_peer =
        reinterpret_cast<DriverCanAccessPeerFn>(dlsym(handle, "cuDeviceCanAccessPeer"));
    api.ctx_enable_peer_access =
        reinterpret_cast<DriverCtxEnablePeerAccessFn>(dlsym(handle, "cuCtxEnablePeerAccess"));
    api.ctx_disable_peer_access =
        reinterpret_cast<DriverCtxDisablePeerAccessFn>(dlsym(handle, "cuCtxDisablePeerAccess"));
    api.device_get_p2p_attribute =
        reinterpret_cast<DriverGetP2PAttributeFn>(dlsym(handle, "cuDeviceGetP2PAttribute"));
    api.device_get_p2p_atomic_caps =
        reinterpret_cast<DriverGetP2PAtomicCapsFn>(dlsym(handle, "cuDeviceGetP2PAtomicCapabilities"));
    api.device_primary_ctx_retain =
        reinterpret_cast<DriverPrimaryCtxRetainFn>(dlsym(handle, "cuDevicePrimaryCtxRetain"));
    api.ctx_get_current = reinterpret_cast<DriverCtxGetCurrentFn>(dlsym(handle, "cuCtxGetCurrent"));
    api.ctx_set_current = reinterpret_cast<DriverCtxSetCurrentFn>(dlsym(handle, "cuCtxSetCurrent"));
    api.init = reinterpret_cast<DriverInitFn>(dlsym(handle, "cuInit"));
    api.ok = api.ipc_get_mem_handle != nullptr && api.ipc_open_mem_handle != nullptr &&
             api.ipc_close_mem_handle != nullptr && api.ipc_get_event_handle != nullptr &&
             api.ipc_open_event_handle != nullptr && api.device_can_access_peer != nullptr &&
             api.ctx_enable_peer_access != nullptr && api.ctx_disable_peer_access != nullptr &&
             api.device_get_p2p_attribute != nullptr && api.device_get_p2p_atomic_caps != nullptr &&
             api.device_primary_ctx_retain != nullptr && api.ctx_get_current != nullptr &&
             api.ctx_set_current != nullptr && api.init != nullptr;
  });
  return api;
}

// ── CUresult → cudaError_t ──────────────────────────────────────────────────
//
// 驱动的 CUresult 与 runtime 的 cudaError_t **不是一套码**，但**数值上**
// 这一族可能返回的那些是逐个相同的（实测：驱动 0 → 官方 0；驱动 1 → 官方 1；
// 驱动 101 → 官方 101；驱动 201/205/217/400/704/705/711 同值）。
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
static_assert(static_cast<int>(CUDA_ERROR_INVALID_DEVICE) ==
                  static_cast<int>(cudaErrorInvalidDevice),
              "CUDA_ERROR_INVALID_DEVICE 必须与 cudaErrorInvalidDevice 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_CONTEXT) ==
                  static_cast<int>(cudaErrorDeviceUninitialized),
              "CUDA_ERROR_INVALID_CONTEXT 必须与 cudaErrorDeviceUninitialized 同值");
static_assert(static_cast<int>(CUDA_ERROR_MAP_FAILED) ==
                  static_cast<int>(cudaErrorMapBufferObjectFailed),
              "CUDA_ERROR_MAP_FAILED 必须与 cudaErrorMapBufferObjectFailed 同值");
static_assert(static_cast<int>(CUDA_ERROR_PEER_ACCESS_UNSUPPORTED) ==
                  static_cast<int>(cudaErrorPeerAccessUnsupported),
              "CUDA_ERROR_PEER_ACCESS_UNSUPPORTED 必须与 cudaErrorPeerAccessUnsupported 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_HANDLE) ==
                  static_cast<int>(cudaErrorInvalidResourceHandle),
              "CUDA_ERROR_INVALID_HANDLE 必须与 cudaErrorInvalidResourceHandle 同值");
static_assert(static_cast<int>(CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED) ==
                  static_cast<int>(cudaErrorPeerAccessAlreadyEnabled),
              "CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED 必须与 cudaErrorPeerAccessAlreadyEnabled 同值");
static_assert(static_cast<int>(CUDA_ERROR_PEER_ACCESS_NOT_ENABLED) ==
                  static_cast<int>(cudaErrorPeerAccessNotEnabled),
              "CUDA_ERROR_PEER_ACCESS_NOT_ENABLED 必须与 cudaErrorPeerAccessNotEnabled 同值");
static_assert(static_cast<int>(CUDA_ERROR_TOO_MANY_PEERS) ==
                  static_cast<int>(cudaErrorTooManyPeers),
              "CUDA_ERROR_TOO_MANY_PEERS 必须与 cudaErrorTooManyPeers 同值");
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
      case CUDA_ERROR_INVALID_DEVICE:
        return cudaErrorInvalidDevice;
      case CUDA_ERROR_INVALID_CONTEXT:
        return cudaErrorDeviceUninitialized;
      case CUDA_ERROR_MAP_FAILED:
        return cudaErrorMapBufferObjectFailed;
      case CUDA_ERROR_PEER_ACCESS_UNSUPPORTED:
        return cudaErrorPeerAccessUnsupported;
      case CUDA_ERROR_INVALID_HANDLE:
        return cudaErrorInvalidResourceHandle;
      case CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED:
        return cudaErrorPeerAccessAlreadyEnabled;
      case CUDA_ERROR_PEER_ACCESS_NOT_ENABLED:
        return cudaErrorPeerAccessNotEnabled;
      case CUDA_ERROR_TOO_MANY_PEERS:
        return cudaErrorTooManyPeers;
      case CUDA_ERROR_NOT_SUPPORTED:
        return cudaErrorNotSupported;
      case CUDA_ERROR_UNKNOWN:
        return cudaErrorUnknown;
      default:
        // 其余的码：驱动的 CUresult 与 runtime 的 cudaError_t 数值逐个相同
        // （两套枚举是刻意对齐的；实测 101/201/205/217/400/704/705/711 等也是同值）。
        return static_cast<cudaError_t>(static_cast<int>(result));
    }
  }();
  ::opencuda::error::SetThreadLastError(oc_mapped_);
  return oc_mapped_;
}

// ════════════════════════════════════════════════════════════════════════════
// 布局钉死（换 CUDA 版本时若布局漂了，编译期就报错）
// ════════════════════════════════════════════════════════════════════════════

// IPC 句柄：两侧都是 64 字节的「不透明数组」，**只有 reserved 一个成员**。
static_assert(sizeof(cudaIpcMemHandle_t) == 64, "cudaIpcMemHandle_t 必须是 64 字节");
static_assert(sizeof(CUipcMemHandle) == 64, "CUipcMemHandle 必须是 64 字节");
static_assert(sizeof(cudaIpcMemHandle_t) == sizeof(CUipcMemHandle),
              "两侧 IPC 内存句柄必须同尺寸");
static_assert(offsetof(cudaIpcMemHandle_t, reserved) == 0,
              "cudaIpcMemHandle_t 的 reserved 必须在偏移 0");
static_assert(offsetof(CUipcMemHandle, reserved) == 0, "CUipcMemHandle 的 reserved 必须在偏移 0");
static_assert(sizeof(cudaIpcEventHandle_t) == 64, "cudaIpcEventHandle_t 必须是 64 字节");
static_assert(sizeof(CUipcEventHandle) == 64, "CUipcEventHandle 必须是 64 字节");
static_assert(sizeof(cudaIpcEventHandle_t) == sizeof(CUipcEventHandle),
              "两侧 IPC 事件句柄必须同尺寸");
static_assert(offsetof(cudaIpcEventHandle_t, reserved) == 0,
              "cudaIpcEventHandle_t 的 reserved 必须在偏移 0");
static_assert(offsetof(CUipcEventHandle, reserved) == 0,
              "CUipcEventHandle 的 reserved 必须在偏移 0");

// 事件句柄：runtime 与驱动是**同一个**不透明指针类型 → 可以直接传。
static_assert(std::is_same<cudaEvent_t, CUevent>::value,
              "cudaEvent_t 必须就是 CUevent（同一个不透明指针类型）");

// 设备号：runtime 用 int，驱动用 CUdevice（也是 int）→ 同类型。
static_assert(std::is_same<int, CUdevice>::value,
              "CUdevice 必须就是 int（runtime 的设备出参也是 int）");

// 设备指针：runtime 用 void*，驱动用 CUdeviceptr（unsigned long long）。
static_assert(sizeof(void*) == sizeof(CUdeviceptr), "设备指针宽度必须一致");

// ── 枚举逐值核对（**逐个**钉死，不是「大概一样」）────────────────────────
//
// cudaDeviceP2PAttr ↔ CUdevice_P2PAttribute：五个合法值**逐个相同**。
// ⚠ 驱动侧 0x04 有两个名字（ACCESS_ACCESS_SUPPORTED 是已废弃的别名，
//   与 CUDA_ARRAY_ACCESS_SUPPORTED 同值）→ runtime 侧对应的是后者。
static_assert(static_cast<int>(cudaDevP2PAttrPerformanceRank) ==
                  static_cast<int>(CU_DEVICE_P2P_ATTRIBUTE_PERFORMANCE_RANK),
              "cudaDevP2PAttrPerformanceRank 必须与驱动同值");
static_assert(static_cast<int>(cudaDevP2PAttrAccessSupported) ==
                  static_cast<int>(CU_DEVICE_P2P_ATTRIBUTE_ACCESS_SUPPORTED),
              "cudaDevP2PAttrAccessSupported 必须与驱动同值");
static_assert(static_cast<int>(cudaDevP2PAttrNativeAtomicSupported) ==
                  static_cast<int>(CU_DEVICE_P2P_ATTRIBUTE_NATIVE_ATOMIC_SUPPORTED),
              "cudaDevP2PAttrNativeAtomicSupported 必须与驱动同值");
static_assert(static_cast<int>(cudaDevP2PAttrCudaArrayAccessSupported) ==
                  static_cast<int>(CU_DEVICE_P2P_ATTRIBUTE_CUDA_ARRAY_ACCESS_SUPPORTED),
              "cudaDevP2PAttrCudaArrayAccessSupported 必须与驱动同值");
static_assert(static_cast<int>(cudaDevP2PAttrOnlyPartialNativeAtomicSupported) ==
                  static_cast<int>(CU_DEVICE_P2P_ATTRIBUTE_ONLY_PARTIAL_NATIVE_ATOMIC_SUPPORTED),
              "cudaDevP2PAttrOnlyPartialNativeAtomicSupported 必须与驱动同值");

// cudaAtomicOperation ↔ CUatomicOperation：十三个合法值**逐个相同**。
// ⚠ 驱动侧多一个 CU_ATOMIC_OPERATION_MAX（=13，**没有** runtime 对应值）——
//   它是「上界哨兵」，不是合法操作 → 调用方给不出 runtime 侧的值。
static_assert(static_cast<int>(cudaAtomicOperationIntegerAdd) ==
                  static_cast<int>(CU_ATOMIC_OPERATION_INTEGER_ADD),
              "cudaAtomicOperationIntegerAdd 必须与驱动同值");
static_assert(static_cast<int>(cudaAtomicOperationIntegerMin) ==
                  static_cast<int>(CU_ATOMIC_OPERATION_INTEGER_MIN),
              "cudaAtomicOperationIntegerMin 必须与驱动同值");
static_assert(static_cast<int>(cudaAtomicOperationIntegerMax) ==
                  static_cast<int>(CU_ATOMIC_OPERATION_INTEGER_MAX),
              "cudaAtomicOperationIntegerMax 必须与驱动同值");
static_assert(static_cast<int>(cudaAtomicOperationIntegerIncrement) ==
                  static_cast<int>(CU_ATOMIC_OPERATION_INTEGER_INCREMENT),
              "cudaAtomicOperationIntegerIncrement 必须与驱动同值");
static_assert(static_cast<int>(cudaAtomicOperationIntegerDecrement) ==
                  static_cast<int>(CU_ATOMIC_OPERATION_INTEGER_DECREMENT),
              "cudaAtomicOperationIntegerDecrement 必须与驱动同值");
static_assert(static_cast<int>(cudaAtomicOperationAnd) ==
                  static_cast<int>(CU_ATOMIC_OPERATION_AND),
              "cudaAtomicOperationAnd 必须与驱动同值");
static_assert(static_cast<int>(cudaAtomicOperationOr) == static_cast<int>(CU_ATOMIC_OPERATION_OR),
              "cudaAtomicOperationOr 必须与驱动同值");
static_assert(static_cast<int>(cudaAtomicOperationXOR) == static_cast<int>(CU_ATOMIC_OPERATION_XOR),
              "cudaAtomicOperationXOR 必须与驱动同值");
static_assert(static_cast<int>(cudaAtomicOperationExchange) ==
                  static_cast<int>(CU_ATOMIC_OPERATION_EXCHANGE),
              "cudaAtomicOperationExchange 必须与驱动同值");
static_assert(static_cast<int>(cudaAtomicOperationCAS) == static_cast<int>(CU_ATOMIC_OPERATION_CAS),
              "cudaAtomicOperationCAS 必须与驱动同值");
static_assert(static_cast<int>(cudaAtomicOperationFloatAdd) ==
                  static_cast<int>(CU_ATOMIC_OPERATION_FLOAT_ADD),
              "cudaAtomicOperationFloatAdd 必须与驱动同值");
static_assert(static_cast<int>(cudaAtomicOperationFloatMin) ==
                  static_cast<int>(CU_ATOMIC_OPERATION_FLOAT_MIN),
              "cudaAtomicOperationFloatMin 必须与驱动同值");
static_assert(static_cast<int>(cudaAtomicOperationFloatMax) ==
                  static_cast<int>(CU_ATOMIC_OPERATION_FLOAT_MAX),
              "cudaAtomicOperationFloatMax 必须与驱动同值");

// cudaAtomicOperationCapability ↔ CUatomicOperationCapability：
// 出参是**位掩码**，两侧的位含义必须一致（逐位钉死）。
static_assert(static_cast<int>(cudaAtomicCapabilitySigned) ==
                  static_cast<int>(CU_ATOMIC_CAPABILITY_SIGNED),
              "cudaAtomicCapabilitySigned 必须与驱动同值");
static_assert(static_cast<int>(cudaAtomicCapabilityUnsigned) ==
                  static_cast<int>(CU_ATOMIC_CAPABILITY_UNSIGNED),
              "cudaAtomicCapabilityUnsigned 必须与驱动同值");
static_assert(static_cast<int>(cudaAtomicCapabilityReduction) ==
                  static_cast<int>(CU_ATOMIC_CAPABILITY_REDUCTION),
              "cudaAtomicCapabilityReduction 必须与驱动同值");
static_assert(static_cast<int>(cudaAtomicCapabilityScalar32) ==
                  static_cast<int>(CU_ATOMIC_CAPABILITY_SCALAR_32),
              "cudaAtomicCapabilityScalar32 必须与驱动同值");
static_assert(static_cast<int>(cudaAtomicCapabilityScalar64) ==
                  static_cast<int>(CU_ATOMIC_CAPABILITY_SCALAR_64),
              "cudaAtomicCapabilityScalar64 必须与驱动同值");
static_assert(static_cast<int>(cudaAtomicCapabilityScalar128) ==
                  static_cast<int>(CU_ATOMIC_CAPABILITY_SCALAR_128),
              "cudaAtomicCapabilityScalar128 必须与驱动同值");
static_assert(static_cast<int>(cudaAtomicCapabilityVector32x4) ==
                  static_cast<int>(CU_ATOMIC_CAPABILITY_VECTOR_32x4),
              "cudaAtomicCapabilityVector32x4 必须与驱动同值");

// ── ABI 守卫：我们的 10 个入口的**参数类型**必须与官方声明逐字一致 ────────
//
// 「变体/包装函数的参数类型 == 官方基名的参数类型」→ 抄错字段就是**编译错误**，
// 不会变成静默的 ABI 漂移（任务书 §七.4）。
static_assert(std::is_same<decltype(&::cudaIpcGetMemHandle),
                           cudaError_t (*)(cudaIpcMemHandle_t*, void*)>::value,
              "cudaIpcGetMemHandle 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaIpcOpenMemHandle),
                           cudaError_t (*)(void**, cudaIpcMemHandle_t, unsigned int)>::value,
              "cudaIpcOpenMemHandle 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaIpcCloseMemHandle),
                           cudaError_t (*)(void*)>::value,
              "cudaIpcCloseMemHandle 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaIpcGetEventHandle),
                           cudaError_t (*)(cudaIpcEventHandle_t*, cudaEvent_t)>::value,
              "cudaIpcGetEventHandle 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaIpcOpenEventHandle),
                           cudaError_t (*)(cudaEvent_t*, cudaIpcEventHandle_t)>::value,
              "cudaIpcOpenEventHandle 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaDeviceCanAccessPeer),
                           cudaError_t (*)(int*, int, int)>::value,
              "cudaDeviceCanAccessPeer 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaDeviceEnablePeerAccess),
                           cudaError_t (*)(int, unsigned int)>::value,
              "cudaDeviceEnablePeerAccess 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaDeviceDisablePeerAccess),
                           cudaError_t (*)(int)>::value,
              "cudaDeviceDisablePeerAccess 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaDeviceGetP2PAttribute),
                           cudaError_t (*)(int*, enum cudaDeviceP2PAttr, int, int)>::value,
              "cudaDeviceGetP2PAttribute 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaDeviceGetP2PAtomicCapabilities),
                           cudaError_t (*)(unsigned int*, const enum cudaAtomicOperation*,
                                           unsigned int, int, int)>::value,
              "cudaDeviceGetP2PAtomicCapabilities 的参数类型必须与官方声明逐字一致");

// ════════════════════════════════════════════════════════════════════════════
// 通用小工具
// ════════════════════════════════════════════════════════════════════════════

// ── IPC 句柄的逐字段搬运（两侧都只有一个 char[64] 成员）──────────────────
//
// ⚠ **不** memcpy 整个结构体：只搬**那个成员数组**（这才是「逐字段」）。
void CopyMemHandle(const cudaIpcMemHandle_t& src, CUipcMemHandle* dst) {
  std::memcpy(dst->reserved, src.reserved, sizeof(dst->reserved));
}

void CopyMemHandle(const CUipcMemHandle& src, cudaIpcMemHandle_t* dst) {
  std::memcpy(dst->reserved, src.reserved, sizeof(dst->reserved));
}

void CopyEventHandle(const cudaIpcEventHandle_t& src, CUipcEventHandle* dst) {
  std::memcpy(dst->reserved, src.reserved, sizeof(dst->reserved));
}

void CopyEventHandle(const CUipcEventHandle& src, cudaIpcEventHandle_t* dst) {
  std::memcpy(dst->reserved, src.reserved, sizeof(dst->reserved));
}

// ── 驱动初始化（进程内一次）─────────────────────────────────────────────────
//
// 官方 runtime 是**惰性初始化**的：任何 runtime API 第一次被调用时，
// runtime 自己完成驱动初始化（实测：官方 cudaDeviceCanAccessPeer 作为进程内
// 第一个 CUDA 调用 → 返回 0，而不是 3 = cudaErrorInitializationError）。
// → 我们直连驱动，**必须自己**完成这一步，否则返回值会与官方不同。
//
// ⚠️ **本文件原来在这里有一个自己的 `EnsureDriverInitialized()`**（只做
//   `cuInit(0)`）。SA-0039（`T-fix-driver-init-ordering` · ISSUE-0001）把它
//   **提升成共享工具** `::opencuda::common::EnsureDriverInitialized()`
//   （`src/common/driver_init.h`）—— 因为实测发现「只 cuInit(0) 不够」：
//   需要 context 的族（event / stream / graph / memcpy）在只有 cuInit 时
//   返回 201（CUDA_ERROR_INVALID_CONTEXT），必须再建当前设备的 primary context。
//   → 逐项实测数据见 `docs/runtime-surface.md` §G。
//
// ⚠️ `api.init`（dlsym 出来的 `cuInit`）仍留在 `DriverIpcP2PApi` 里并参与
//   `api.ok` 的判定 —— **不删**：它保证「驱动连 cuInit 都没有」时我们直接
//   返回 3，而不是往下走。行为与本批之前**完全一致**。

// ── 设备的主 context（**带缓存**，引用故意不释放）─────────────────────────
//
// ⚠ 为什么缓存 + 不释放：
//   * 启用对等访问后，peer 的主 context 必须**一直存活**（官方语义：
//     「在显式关闭之前一直可访问」）→ 释放会破坏它。
//   * 反复调用 Enable/DisablePeerAccess 不应让引用计数无限增长。
//   → 每个设备最多多持有一份引用（有界，且与 runtime 自己的持有并存）。
//
// ⚠ **失败时把驱动的原始错误码带出去**：设备号非法时驱动返回
//   CUDA_ERROR_INVALID_DEVICE（101）→ 官方 runtime 也返回 101
//   （实测：cudaDeviceEnablePeerAccess(1,0) → 101）。
//   → 不能一律翻译成「设备非法」，否则会掩盖别的失败原因。
CUcontext RetainPrimaryContext(int device, CUresult* out_result) {
  static std::mutex mutex;
  static std::vector<std::pair<int, CUcontext>> cache;

  const DriverIpcP2PApi& api = GetDriverApi();
  if (!api.ok) {
    if (out_result != nullptr) {
      *out_result = CUDA_ERROR_NOT_INITIALIZED;
    }
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(mutex);
  for (const auto& entry : cache) {
    if (entry.first == device) {
      return entry.second;
    }
  }
  CUcontext ctx = nullptr;
  const CUresult rc = api.device_primary_ctx_retain(&ctx, device);
  if (rc != CUDA_SUCCESS) {
    if (out_result != nullptr) {
      *out_result = rc;
    }
    return nullptr;
  }
  cache.emplace_back(device, ctx);
  return ctx;
}

// ── 当前 context（runtime 语义 = 当前设备的主 context）────────────────────
//
// 官方 runtime 始终把「当前设备的主 context」设为 current（实测：官方
// cudaSetDevice(0) 之后，cuCtxGetCurrent 返回的就是设备 0 的主 context）。
// → 我们直接用驱动的当前 context；若**还没有**（runtime 从未初始化），
//   就按 runtime 的默认当前设备（0）建一个并设为 current。
CUcontext EnsureCurrentContext() {
  const DriverIpcP2PApi& api = GetDriverApi();
  if (!api.ok) {
    return nullptr;
  }
  CUcontext current = nullptr;
  if (api.ctx_get_current(&current) == CUDA_SUCCESS && current != nullptr) {
    return current;
  }
  CUcontext primary = RetainPrimaryContext(0, nullptr);
  if (primary == nullptr) {
    return nullptr;
  }
  if (api.ctx_set_current(primary) != CUDA_SUCCESS) {
    return nullptr;
  }
  return primary;
}

// ── 观测钩子的计数 ──────────────────────────────────────────────────────────
std::atomic<uint64_t>& LocalCallCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

}  // namespace

namespace opencuda {
namespace cudart {

uint64_t IpcP2PLocalCallCount() {
  return LocalCallCounter().load(std::memory_order_relaxed);
}

}  // namespace cudart
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// 10 个公开入口
// ════════════════════════════════════════════════════════════════════════════

// ── cudaIpcGetMemHandle ─────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:809）。
// 实测官方：devPtr 为 NULL / 主机指针 / 未分配的设备地址 → **1**；合法设备
// 地址 → **0** 并写出 64 字节句柄；基址+256 → **0** 且句柄与基址**同一个**。
// ⚠ 出参为 NULL 而 devPtr **合法**时官方**段错误** → 我们返回 1（见 §五）。
extern "C" cudaError_t cudaIpcGetMemHandle(cudaIpcMemHandle_t* handle, void* devPtr) {
  OPENCUDA_RECORD_LOCAL(cudaIpcGetMemHandle);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  const DriverIpcP2PApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // 驱动用**整数**地址；runtime 用 void* → 按位转（宽度已 static_assert）。
  const CUdeviceptr dptr = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(devPtr));
  CUipcMemHandle local;
  std::memset(&local, 0, sizeof(local));
  const CUresult rc = api.ipc_get_mem_handle(&local, dptr);
  if (rc != CUDA_SUCCESS) {
    // 失败时**不写**调用方的句柄（官方实测：失败时句柄保持原值）。
    return ToCudaError(rc);
  }
  if (handle == nullptr) {
    // 官方在这里段错误（见 §五）→ 我们不崩，返回 1（与驱动对 NULL 出参同码）。
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  CopyMemHandle(local, handle);
  return cudaSuccess;
}

// ── cudaIpcOpenMemHandle ────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:876）。
// 实测官方：全零句柄 → **1**；本进程自己的句柄 → flags=0 时 **1**、flags=1 时
// **201**；出参为 NULL → **1**；**出参在失败时不被写**。
// ⚠ 驱动侧取 **cuIpcOpenMemHandle_v2**（cuda.h:154 的 #define，见 §二【A】）。
extern "C" cudaError_t cudaIpcOpenMemHandle(void** devPtr, cudaIpcMemHandle_t handle, unsigned int flags) {
  OPENCUDA_RECORD_LOCAL(cudaIpcOpenMemHandle);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  const DriverIpcP2PApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (devPtr == nullptr) {
    // 官方实测：出参为 NULL → **1**（不崩）。这里先判，与官方同序。
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // 句柄**按值**传递 → 逐字段搬成驱动侧结构体。
  CUipcMemHandle driver_handle;
  std::memset(&driver_handle, 0, sizeof(driver_handle));
  CopyMemHandle(handle, &driver_handle);
  // 驱动的出参是「设备地址整数」，runtime 的是「设备指针」→ 用局部量中转。
  CUdeviceptr opened = 0;
  const CUresult rc = api.ipc_open_mem_handle(&opened, driver_handle, flags);
  if (rc != CUDA_SUCCESS) {
    // 失败时**不写**调用方的出参（官方实测：出参保持原值）。
    return ToCudaError(rc);
  }
  *devPtr = reinterpret_cast<void*>(static_cast<uintptr_t>(opened));
  return cudaSuccess;
}

// ── cudaIpcCloseMemHandle ───────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:915）。
// 实测官方：NULL / 没开过的设备指针 / 主机指针 → 一律 **1**。
extern "C" cudaError_t cudaIpcCloseMemHandle(void* devPtr) {
  OPENCUDA_RECORD_LOCAL(cudaIpcCloseMemHandle);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  const DriverIpcP2PApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const CUdeviceptr dptr = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(devPtr));
  return ToCudaError(api.ipc_close_mem_handle(dptr));
}

// ── cudaIpcGetEventHandle ───────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:720）。
// 实测官方：事件为 NULL → **1**；事件**不是** IPC 事件（没带
// cudaEventInterprocess）→ **400**（cudaErrorInvalidResourceHandle）；合法 IPC
// 事件 → **0** 并写出 64 字节句柄；失败时句柄**不被写**。
// ⚠ 出参为 NULL 而事件**合法**时官方**段错误** → 我们返回 1（见 §五）。
extern "C" cudaError_t cudaIpcGetEventHandle(cudaIpcEventHandle_t* handle, cudaEvent_t event) {
  OPENCUDA_RECORD_LOCAL(cudaIpcGetEventHandle);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  const DriverIpcP2PApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  CUipcEventHandle local;
  std::memset(&local, 0, sizeof(local));
  const CUresult rc = api.ipc_get_event_handle(&local, event);
  if (rc != CUDA_SUCCESS) {
    // 失败时**不写**调用方的句柄（官方实测：句柄保持原值）。
    return ToCudaError(rc);
  }
  if (handle == nullptr) {
    // 官方在这里段错误（见 §五）→ 我们不崩，返回 1。
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  CopyEventHandle(local, handle);
  return cudaSuccess;
}

// ── cudaIpcOpenEventHandle ──────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:764）。
// 实测官方：全零句柄 → **205**（cudaErrorMapBufferObjectFailed）；本进程自己的
// IPC 事件句柄 → **201**（cudaErrorDeviceUninitialized）；出参为 NULL → **1**；
// 失败时出参**不被写**。
extern "C" cudaError_t cudaIpcOpenEventHandle(cudaEvent_t* event, cudaIpcEventHandle_t handle) {
  OPENCUDA_RECORD_LOCAL(cudaIpcOpenEventHandle);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  const DriverIpcP2PApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (event == nullptr) {
    // 官方实测：出参为 NULL → **1**（不崩）。这里先判，与官方同序。
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  CUipcEventHandle driver_handle;
  std::memset(&driver_handle, 0, sizeof(driver_handle));
  CopyEventHandle(handle, &driver_handle);
  CUevent opened = nullptr;
  const CUresult rc = api.ipc_open_event_handle(&opened, driver_handle);
  if (rc != CUDA_SUCCESS) {
    // 失败时**不写**调用方的出参（官方实测：出参保持原值）。
    return ToCudaError(rc);
  }
  *event = opened;
  return cudaSuccess;
}

// ── cudaDeviceCanAccessPeer ─────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:8487）。
// 实测官方：(0,0) → **0** 且 canAccessPeer=**0**；设备号非法 → **101** 且出参
// **不被写**；出参为 NULL → **1**。
// ⚠ **校验顺序**：官方是「设备号非法 → 101」**先于**「出参为 NULL → 1」；
//   驱动恰好相反（驱动先看出参）。→ 做法：先用**合法的局部出参**调驱动拿到
//   「设备是否合法」的判定，再判出参是否为 NULL（与官方同序）。
extern "C" cudaError_t cudaDeviceCanAccessPeer(int* canAccessPeer, int device, int peerDevice) {
  OPENCUDA_RECORD_LOCAL(cudaDeviceCanAccessPeer);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  const DriverIpcP2PApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  int local = 0;
  const CUresult rc = api.device_can_access_peer(&local, device, peerDevice);
  if (rc != CUDA_SUCCESS) {
    // 设备号非法等 → 与官方同序返回（且**不写**调用方的出参）。
    return ToCudaError(rc);
  }
  if (canAccessPeer == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  *canAccessPeer = local;
  return cudaSuccess;
}

// ── cudaDeviceEnablePeerAccess ──────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:8529）。
// 实测官方：(0,0) → **217**（cudaErrorPeerAccessUnsupported）；设备号非法 →
// **101**（**先于** flags 校验）；flags != 0 → **1**。
// ⚠ 驱动**只有 context 级**的 cuCtxEnablePeerAccess(CUcontext, unsigned int)
//   （cuda.h:23895；导出表里没有 cuDeviceEnablePeerAccess）→ 见 §二【B】。
extern "C" cudaError_t cudaDeviceEnablePeerAccess(int peerDevice, unsigned int flags) {
  OPENCUDA_RECORD_LOCAL(cudaDeviceEnablePeerAccess);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  const DriverIpcP2PApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // ① peer 的 context：cuDevicePrimaryCtxRetain **顺带**做设备号校验
  //    （设备不存在 → 101，与官方同序：官方 (1,1) → 101 而不是 1）。
  CUresult retain_result = CUDA_SUCCESS;
  CUcontext peer_context = RetainPrimaryContext(peerDevice, &retain_result);
  if (peer_context == nullptr) {
    return ToCudaError(retain_result);
  }
  // ② 当前 context（runtime 语义 = 当前设备的主 context）。
  CUcontext current = EnsureCurrentContext();
  if (current == nullptr) {
    OC_RETURN_ERR(cudaErrorDeviceUninitialized);
  }
  // ③ flags 由驱动校验（实测：驱动对 flags != 0 返回 1，与官方一致）。
  return ToCudaError(api.ctx_enable_peer_access(peer_context, flags));
}

// ── cudaDeviceDisablePeerAccess ─────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:8551）。
// 实测官方：(0) → **705**（cudaErrorPeerAccessNotEnabled）；设备号非法 → **101**。
extern "C" cudaError_t cudaDeviceDisablePeerAccess(int peerDevice) {
  OPENCUDA_RECORD_LOCAL(cudaDeviceDisablePeerAccess);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  const DriverIpcP2PApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // ① peer 的 context（同时做设备号校验 → 101，与官方同序）。
  CUresult retain_result = CUDA_SUCCESS;
  CUcontext peer_context = RetainPrimaryContext(peerDevice, &retain_result);
  if (peer_context == nullptr) {
    return ToCudaError(retain_result);
  }
  // ② 当前 context（runtime 语义 = 当前设备的主 context）。
  CUcontext current = EnsureCurrentContext();
  if (current == nullptr) {
    OC_RETURN_ERR(cudaErrorDeviceUninitialized);
  }
  return ToCudaError(api.ctx_disable_peer_access(peer_context));
}

// ── cudaDeviceGetP2PAttribute ───────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:1525）。
// 实测官方：src == dst（或设备号非法）→ **101** 且出参**不被写**；出参为 NULL →
// **1**。→ 与驱动的**校验顺序逐项一致** → 直接直通。
extern "C" cudaError_t cudaDeviceGetP2PAttribute(int* value, enum cudaDeviceP2PAttr attr, int srcDevice, int dstDevice) {
  OPENCUDA_RECORD_LOCAL(cudaDeviceGetP2PAttribute);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  const DriverIpcP2PApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // 枚举**逐值**核对过（见上面的 static_assert）→ 直接转换。
  return ToCudaError(api.device_get_p2p_attribute(value, static_cast<CUdevice_P2PAttribute>(attr),
                                                  srcDevice, dstDevice));
}

// ── cudaDeviceGetP2PAtomicCapabilities ──────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:1561）。
// 实测官方：出参/数组为 NULL 或 count 为 0 → **1**；src == dst（或设备号非法）
// → **101**；⚠ **设备校验先于「读 operations 数组」**（实测 count=1000000 时
// 官方返回 101 且**不读**数组）。
// → 做法：① 先判三个 NULL/count；② 用「合法的 op + count=1」探一次设备合法性；
//   ③ 通过后才把调用方的 count 个元素**逐个**翻译成驱动枚举，再调驱动。
extern "C" cudaError_t cudaDeviceGetP2PAtomicCapabilities(unsigned int* capabilities, const enum cudaAtomicOperation* operations, unsigned int count, int srcDevice, int dstDevice) {
  OPENCUDA_RECORD_LOCAL(cudaDeviceGetP2PAtomicCapabilities);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  const DriverIpcP2PApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // ① 官方实测：这三个条件都返回 1，且**先于**设备校验。
  if (capabilities == nullptr || operations == nullptr || count == 0) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // ② 设备合法性：用一个**合法的** op 探一次（不碰调用方的数组）。
  //    官方在设备非法时**不读**调用方的数组 → 这里必须也不能读。
  {
    const CUatomicOperation probe_op = CU_ATOMIC_OPERATION_INTEGER_ADD;
    unsigned int probe_caps = 0;
    const CUresult probe =
        api.device_get_p2p_atomic_caps(&probe_caps, &probe_op, 1, srcDevice, dstDevice);
    if (probe == CUDA_ERROR_INVALID_DEVICE) {
      return ToCudaError(probe);
    }
  }
  // ③ operations 是**数组** → 逐个翻译（枚举值逐个核对过，见 static_assert）。
  //    ⚠ count 由调用方给，可能极大 → 分配失败时**不抛异常穿透 C 边界**
  //    （异常穿过 extern "C" 边界 = std::terminate）。
  std::vector<CUatomicOperation> driver_ops;
  try {
    driver_ops.resize(count);
  } catch (const std::exception&) {
    OC_RETURN_ERR(cudaErrorMemoryAllocation);
  }
  for (unsigned int i = 0; i < count; ++i) {
    driver_ops[i] = static_cast<CUatomicOperation>(static_cast<int>(operations[i]));
  }
  return ToCudaError(api.device_get_p2p_atomic_caps(capabilities, driver_ops.data(), count,
                                                    srcDevice, dstDevice));
}

// ── 观测钩子（只读计数，不改行为） ──────────────────────────────────────────
//
// 单元测试用它证明「走的是本地路径（驱动 API 直通）」而不是「转发给官方」——
// 这两条路径的**返回值完全一样**（本地路径必须与官方一致才有意义），
// 光看结果无法区分（与 graph_capture_chain.cc 的
// opencuda_cudart_graph_capture_local_count 同一思路）。
extern "C" unsigned long long opencuda_cudart_ipc_p2p_local_count(void) {
  return ::opencuda::cudart::IpcP2PLocalCallCount();
}
