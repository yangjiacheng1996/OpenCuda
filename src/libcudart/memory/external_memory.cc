// OpenCuda · libcudart · memory · 「外部内存 / 外部信号量」这一族（8 个符号）
//
// 任务：T-m7-external-memory-host-query · SA-0052（阶段 2 批次 E4）
//
// ════════════════════════════════════════════════════════════════════════════
// 一、本批最大的实测结论：**可观测性危机**（2026-12-05 · WSL · CUDA 13.0 ·
//    RTX 4070 Laptop sm_89 · 单卡 · 每场景独立进程）
// ════════════════════════════════════════════════════════════════════════════
//
// 【A】外部内存的「可导入句柄」**能造出来**，但驱动导入路径在本机是坏的：
//
//   ① cuMemCreate（PINNED + POSIX_FD）→ cuMemExportToShareableHandle → fd
//      **成功**（实测 create_rc=0 / export_rc=0 / fd>=0，粒度 2 MiB）。
//   ② 官方 runtime 的 cudaImportExternalMemory 对该 fd → **801**
//      （cudaErrorNotSupported，「operation not supported」）。
//   ③ 驱动直调 cuImportExternalMemory（同一个 fd）：
//        - 只 cuInit（无 current context）        → **201**（不崩）
//        - 裸驱动初始化（cuInit + primary ctx）    → **段错误**（2/2 复现）
//        - 官方 runtime 完整初始化（cudaFree(0)）后 → **801**（不崩）
//      → WSL 驱动的导入路径在「裸初始化」下崩溃；官方靠其**内部完整惰性
//        初始化**避开。该初始化做什么不公开（净室红线，不得查看官方二进制
//        内部）→ 我们无法安全复现「首调用即 import」的场景。
//
//   → **cudaImportExternalMemory 采用显式转发**（官方 runtime）。
//     转发 = 全机器行为与官方逐字一致（包括本机的 801 与未来机器的成功），
//     且不引入官方没有的崩溃。这是任务书 §十.1 允许的「转发」选项，
//     理由与证据完整记录在 docs/reports/surface/SA-0052.md。
//
//   → 连锁后果：本机**永远拿不到合法的 cudaExternalMemory_t**（import 全 801）
//     → 其余 3 个外部内存符号（GetMappedBuffer / GetMappedMipmappedArray /
//       DestroyExternalMemory）在本机的**成功路径不可观测**，只能测
//       NULL / 非法句柄路径（实测官方与驱动直调逐项一致，见 §三）。
//
// 【B】外部信号量：Linux 上**造不出可导入句柄**：
//
//   驱动 libcuda.so.1 的全部导出里**没有任何信号量导出 API**
//   （实测 nm -D | grep -iE 'semaphore' 只有 import/signal/wait/destroy/graph
//   节点类；*Export* 只有 cuMemExportToShareableHandle / cuMemPool* /
//   cuGetExportTable / cuLogicalEndpointExport）。NvSciSync 需要 NvSci 库
//   （本机未装）→ cudaImportExternalSemaphore 的**成功路径本机不可观测**。
//   但错误路径上「官方 == 驱动直调」逐项一致（含崩溃对称性，见 §三）
//   → 自研驱动直通是安全的。
//
// 【C】IPC 句柄**不能**当 POSIX fd 用（任务书候选路径②的实测答案）：
//   cudaIpcGetMemHandle 的 64 字节句柄前 4 字节按 int 读出是垃圾值
//   （实测 -1223590816），拿去 cudaImportExternalMemory → **801**（与合法
//   fd 同码 —— 本机 import 一律 801，见【A】②）。
//
// 【D】fabric 句柄本机不支持：CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED
//   = 0，/dev/nvidia-caps-imex-channels 不存在（实测）。
//
// ════════════════════════════════════════════════════════════════════════════
// 二、实现方式总表（逐符号）
// ════════════════════════════════════════════════════════════════════════════
//
//   cudaImportExternalMemory                  → **显式转发**（理由见【A】）
//   cudaExternalMemoryGetMappedBuffer         → 自研：驱动直通 + desc 逐字段搬
//   cudaExternalMemoryGetMappedMipmappedArray → 自研：驱动直通 + **desc 换算**
//                                                （两侧布局不同，见 §四【M】）
//   cudaDestroyExternalMemory                 → 自研：驱动直通（纯透传）
//   cudaImportExternalSemaphore               → 自研：驱动直通 + desc 逐字段搬
//   cudaSignalExternalSemaphoresAsync         → 自研：驱动直通 + params 逐元素搬
//   cudaWaitExternalSemaphoresAsync           → 自研：驱动直通 + params 逐元素搬
//   cudaDestroyExternalSemaphore              → 自研：驱动直通（纯透传）
//
// 驱动 API 全部 dlsym（dlopen("libcuda.so.1") 库名，进程内一次）——
// 构建期绝不链接 libcuda.so.1（ADR-002：产物不得 NEEDED 任何可被替换的库）。
//
// ════════════════════════════════════════════════════════════════════════════
// 三、官方行为实测表（官方 runtime vs 驱动直调，逐项对比）
// ════════════════════════════════════════════════════════════════════════════
//
// ── cudaImportExternalMemory（官方；本机 import 一律到不了驱动成功路径）──
//
//   出参 NULL + 合法 desc                → **1**
//   type=99（非法枚举）+ fd=-1           → **1**
//   type=0                               → **1**
//   OpaqueFd + fd=-1                     → **801**（fd 校验在平台检查之后）
//   OpaqueFd + 已关闭 fd                 → **801**
//   合法 fd + size=0                     → **1**（size 校验在平台检查之前）
//   合法 fd + size=1 / size=2x           → **801**
//   合法 fd + flags=Dedicated(0x1)       → **801**
//   OpaqueWin32（handle/name 全 NULL）   → **1**
//   NvSciBuf（对象 NULL）                → **1**
//   出参 NULL + type=99 + fd=-1          → **1**（出参检查最先）
//   runtime 完整初始化后 + 合法 fd       → **801**（确定性，非首调用竞态）
//
// ── 外部内存其余 3 个符号（本机只能测 NULL/非法句柄；官方 vs 驱动直调）──
//
//   GetMappedBuffer:
//     NULL extMem + 合法 desc            → 官方 **1**、出参**不写**；驱动 **1**、不写 ✓
//     出参 NULL + NULL extMem            → 官方 **1**；驱动 **1** ✓
//     NULL desc                          → 官方 **1**（不崩）；驱动 **1** ✓
//     伪造 extMem(0x1)                   → 官方**段错误**（不进差分，§9.2.1 第 3 条）
//   GetMappedMipmappedArray:
//     NULL extMem + 合法 desc            → 官方 **1**、出参不写；驱动 **1**、不写 ✓
//     NULL desc                          → 官方 **1**；驱动 **1** ✓
//     伪造 extMem(0x1)                   → 官方**段错误**
//   DestroyExternalMemory:
//     NULL                               → 官方 **1**；驱动 **1** ✓
//     伪造 extMem(0x1)                   → 官方**段错误**
//
// ── 信号量族（官方 vs 驱动直调）──
//
//   ImportExternalSemaphore:
//     出参 NULL + fd=-1                  → 官方 **1**；驱动 **1** ✓
//     type=99                            → 官方 **1**；驱动 **1** ✓
//     OpaqueFd + fd=-1                   → 官方 **801**；驱动 **801** ✓
//     OpaqueFd + 已关闭 fd               → 官方 **801**；驱动 **801** ✓
//     TimelineSemaphoreFd + fd=-1        → 官方 **1**；驱动 **1** ✓（与 OpaqueFd 不同码！）
//     NvSciSync（对象 NULL）             → 官方 **1**
//     OpaqueWin32                        → 官方 **1**
//   SignalExternalSemaphoresAsync:
//     count=0 + 数组 NULL                → 官方 **1**；驱动 **1** ✓
//     数组 NULL + count=1                → 官方 **1**
//     paramsArray NULL + 伪造句柄数组    → 官方 **1**；驱动 **1** ✓（params 先于句柄校验）
//     伪造句柄数组 + 合法 params         → 官方**段错误**；驱动**段错误** ✓（对称）
//     数组含 NULL 元素                   → 官方**段错误**；驱动**段错误** ✓（对称）
//     count=0 + 伪造 stream              → 官方 **1**（stream 不校验）
//   WaitExternalSemaphoresAsync:
//     count=0                            → 官方 **1**
//     数组 NULL + count=1                → 官方 **1**
//     数组含 NULL 元素                   → 官方 **1**；驱动 **1** ✓（与 signal 不同！不崩）
//   DestroyExternalSemaphore:
//     NULL                               → 官方 **1**；驱动 **1** ✓
//     伪造句柄(0x1)                      → 官方**段错误**；驱动**段错误** ✓（对称）
//
// ⚠ 崩溃路径（上表「段错误」）：官方与驱动**对称地崩** → 我们的直通实现
//   同样崩（无法校验不透明句柄，也不应该猜）。按 §9.2.1 第 3 条这些路径
//   **不进差分**；单测只测非崩溃路径。
//
// ════════════════════════════════════════════════════════════════════════════
// 四、结构体/枚举映射（任务书 §8.4 的 6 个结构体 + 2 组枚举）
// ════════════════════════════════════════════════════════════════════════════
//
// 5 个结构体两侧**布局逐字段相同**（runtime 定义在 driver_types.h:2671-2990，
// 驱动定义在 cuda.h:3794-4103）→ 逐字段搬 + sizeof/offsetof static_assert 钉死：
//   【H】cudaExternalMemoryHandleDesc      ↔ CUDA_EXTERNAL_MEMORY_HANDLE_DESC
//   【B】cudaExternalMemoryBufferDesc      ↔ CUDA_EXTERNAL_MEMORY_BUFFER_DESC
//   【SH】cudaExternalSemaphoreHandleDesc  ↔ CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC
//   【SP】cudaExternalSemaphoreSignalParams↔ CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS
//   【WP】cudaExternalSemaphoreWaitParams  ↔ CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS
//
// 1 个结构体两侧布局**不同**（unique）：
//   【M】cudaExternalMemoryMipmappedArrayDesc（runtime，driver_types.h:2754）
//        = offset + cudaChannelFormatDesc(20B) + cudaExtent(24B) + flags
//          + numLevels + reserved[16]                       → sizeof 128
//       CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC（驱动，cuda.h:3866）
//        = offset + CUDA_ARRAY3D_DESCRIPTOR(40B) + numLevels + reserved[16]
//                                                           → sizeof 120
//       → 必须**换算**（不能直搬）。换算依据 = 两侧公开头文件的字段语义：
//         extent.width/height/depth → arrayDesc.Width/Height/Depth
//         formatDesc（cudaChannelFormatKind + 位宽 x/y/z/w）→ arrayDesc.Format
//         （CUarray_format，逐值对应见 ConvertChannelFormat 的 switch）
//         flags → arrayDesc.Flags；numLevels → numLevels
//         NumChannels = x/y/z/w 中非零位宽的个数
//       ⚠ 该换算的**成功路径本机不可观测**（需要 dma-buf/NvSciBuf 导入，
//         本机造不出）→ 按公开头文件语义实现，PM 若造出可观测场景需复测。
//
// 枚举（逐值 static_assert 钉死）：
//   cudaExternalMemoryHandleType(1-8)   ↔ CUexternalMemoryHandleType(1-9)
//     1-8 逐个相等；驱动多一个 9=DMABUF_FD（runtime 无对应值，调用方给不出；
//     直通按底层整数值透传，不丢信息）。
//   cudaExternalSemaphoreHandleType(1-10) ↔ CUexternalSemaphoreHandleType(1-10)
//     10 个值逐个相等。
//
// 不透明句柄类型：
//   cudaExternalMemory_t   = struct CUexternalMemory_st*（driver_types.h:3013）
//   CUexternalMemory       = struct CUextMemory_st*（cuda.h:298）
//   → 两个**不同的**不完整结构体标签，都是不透明指针 → reinterpret_cast 互通
//     （官方 runtime 传的就是同一个指针对象；错误码逐项一致佐证）。
//   cudaExternalSemaphore_t / CUexternalSemaphore 同理。
//   cudaMipmappedArray_t = struct cudaMipmappedArray*（driver_types.h:1193）
//   CUmipmappedArray     = struct CUmipmappedArray_st*（cuda.h:288）→ 同理。
//   cudaStream_t = struct CUstream_st* = CUstream（cuda.h:292 / driver_types.h:2998）
//   → **同一个类型**（static_assert 钉死），直接透传。
//
// ════════════════════════════════════════════════════════════════════════════
// 五、reserved 字段：**官方忽略、驱动早校验** → 我们一律清零（2026-12-05 差分
//    抓到的真分歧 + 根因修复，证据如下）
// ════════════════════════════════════════════════════════════════════════════
//
// 差分现象：cudaImportExternalSemaphore(out, {OpaqueFd, fd=-1}) →
// 官方 801、我们 1（inproc 与 installed 两侧同）。
//
// 根因（实测，sem_garbage 探针 · 每场景独立进程）：
//
//   desc.reserved[5]=0xDEADBEEF（垃圾），type=OpaqueFd，fd=-1：
//     官方                → **801**（忽略 reserved，走平台检查）
//     驱动直调（垃圾 reserved）→ **1**  （reserved 校验在平台检查**之前**）
//     驱动直调（reserved 全 0） → **801**（与官方一致）
//   同 desc，type=Timeline，fd=-1：
//     官方 → 1；驱动（垃圾/全 0 reserved）→ 1（fd 校验，两侧一致）
//
//   即：**驱动在平台/fd 检查之前先校验 reserved（非零 → 1）；官方 runtime
//   完全忽略 reserved**。我们原先把调用方的 reserved 原样搬给驱动 → 只要
//   调用方 reserved 非零，就继承驱动的早校验 → 与官方分歧。
//
//   差分为何触发：差分探针的 ctypes _ExtSemDesc **没有 reserved 字段**
//   （只有 type/pad/handle/flags = 32 字节；真结构 96 字节）→ 被调方读到的
//   reserved 后半是**对象缓冲外的堆垃圾**（非零）→ 官方忽略 → 801；
//   我们照搬 → 驱动校验 → 1。
//
// 修复：本文件所有 desc/params 的 reserved **一律清零**（不搬调用方的）。
// 直接实测证据来自 import_sem；getbuf / mip / signal / wait 按**同族类比**
// 统一处理（reserved=0 永远是契约合法值，清零只会更接近官方，不会更远）。
//
// ⚠ 这不是「发明句柄/伪造校验」：reserved 的契约语义就是「必须为 0」
//   （两侧公开头文件原文），官方实测不校验它 → 清零 = 对齐官方。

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
#include "libcudart/memory/external_memory.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

// ── 驱动 API 的函数指针类型（自己写，不依赖 cuda.h 的宏）──────────────────
//
// ⚠ cuda.h 里 cuMemHostGetDevicePointer 被 #define 到 _v2（cuda.h:98）；
//   本文件用的 7 个驱动符号**没有**版本宏（实测 nm 导出表只有基名），
//   直接按基名 dlsym。
using GetMappedBufferFn = CUresult (*)(CUdeviceptr*, CUexternalMemory,
                                       const CUDA_EXTERNAL_MEMORY_BUFFER_DESC*);
using GetMappedMipFn = CUresult (*)(CUmipmappedArray*, CUexternalMemory,
                                    const CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC*);
using DestroyExternalMemoryFn = CUresult (*)(CUexternalMemory);
using ImportExternalSemaphoreFn =
    CUresult (*)(CUexternalSemaphore*, const CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC*);
using SignalExternalSemaphoresFn = CUresult (*)(const CUexternalSemaphore*,
                                                const CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS*,
                                                unsigned int, CUstream);
using WaitExternalSemaphoresFn = CUresult (*)(const CUexternalSemaphore*,
                                              const CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS*,
                                              unsigned int, CUstream);
using DestroyExternalSemaphoreFn = CUresult (*)(CUexternalSemaphore);

// 驱动 API 的入口集合（全部 dlsym，构建期不链接）。
struct DriverExternalApi {
  GetMappedBufferFn get_mapped_buffer = nullptr;
  GetMappedMipFn get_mapped_mip = nullptr;
  DestroyExternalMemoryFn destroy_external_memory = nullptr;
  ImportExternalSemaphoreFn import_external_semaphore = nullptr;
  SignalExternalSemaphoresFn signal_external_semaphores = nullptr;
  WaitExternalSemaphoresFn wait_external_semaphores = nullptr;
  DestroyExternalSemaphoreFn destroy_external_semaphore = nullptr;
  bool ok = false;
};

// dlopen libcuda.so.1（进程内只做一次；**库名**不是绝对路径 —— AGENTS.md §8.2）。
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
const DriverExternalApi& GetDriverApi() {
  static DriverExternalApi api;
  static std::once_flag once;
  std::call_once(once, []() {
    void* handle = DriverHandle();
    if (handle == nullptr) {
      return;
    }
    api.get_mapped_buffer =
        reinterpret_cast<GetMappedBufferFn>(dlsym(handle, "cuExternalMemoryGetMappedBuffer"));
    api.get_mapped_mip = reinterpret_cast<GetMappedMipFn>(
        dlsym(handle, "cuExternalMemoryGetMappedMipmappedArray"));
    api.destroy_external_memory =
        reinterpret_cast<DestroyExternalMemoryFn>(dlsym(handle, "cuDestroyExternalMemory"));
    api.import_external_semaphore = reinterpret_cast<ImportExternalSemaphoreFn>(
        dlsym(handle, "cuImportExternalSemaphore"));
    api.signal_external_semaphores = reinterpret_cast<SignalExternalSemaphoresFn>(
        dlsym(handle, "cuSignalExternalSemaphoresAsync"));
    api.wait_external_semaphores = reinterpret_cast<WaitExternalSemaphoresFn>(
        dlsym(handle, "cuWaitExternalSemaphoresAsync"));
    api.destroy_external_semaphore = reinterpret_cast<DestroyExternalSemaphoreFn>(
        dlsym(handle, "cuDestroyExternalSemaphore"));
    api.ok = api.get_mapped_buffer != nullptr && api.get_mapped_mip != nullptr &&
             api.destroy_external_memory != nullptr &&
             api.import_external_semaphore != nullptr &&
             api.signal_external_semaphores != nullptr &&
             api.wait_external_semaphores != nullptr &&
             api.destroy_external_semaphore != nullptr;
  });
  return api;
}

// ── CUresult → cudaError_t ──────────────────────────────────────────────────
//
// 与 ipc_p2p.cc 同一套：这一族可能返回的码两侧数值逐个相同（实测 0/1/101/
// 201/801 都一致）→ static_assert 钉死常用对，其余按数值透传。
static_assert(static_cast<int>(CUDA_SUCCESS) == static_cast<int>(cudaSuccess),
              "CUDA_SUCCESS 必须与 cudaSuccess 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_VALUE) ==
                  static_cast<int>(cudaErrorInvalidValue),
              "CUDA_ERROR_INVALID_VALUE 必须与 cudaErrorInvalidValue 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_DEVICE) ==
                  static_cast<int>(cudaErrorInvalidDevice),
              "CUDA_ERROR_INVALID_DEVICE 必须与 cudaErrorInvalidDevice 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_CONTEXT) ==
                  static_cast<int>(cudaErrorDeviceUninitialized),
              "CUDA_ERROR_INVALID_CONTEXT 必须与 cudaErrorDeviceUninitialized 同值");
static_assert(static_cast<int>(CUDA_ERROR_NOT_SUPPORTED) ==
                  static_cast<int>(cudaErrorNotSupported),
              "CUDA_ERROR_NOT_SUPPORTED 必须与 cudaErrorNotSupported 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_HANDLE) ==
                  static_cast<int>(cudaErrorInvalidResourceHandle),
              "CUDA_ERROR_INVALID_HANDLE 必须与 cudaErrorInvalidResourceHandle 同值");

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
      case CUDA_ERROR_INVALID_DEVICE:
        return cudaErrorInvalidDevice;
      case CUDA_ERROR_INVALID_CONTEXT:
        return cudaErrorDeviceUninitialized;
      case CUDA_ERROR_NOT_SUPPORTED:
        return cudaErrorNotSupported;
      case CUDA_ERROR_INVALID_HANDLE:
        return cudaErrorInvalidResourceHandle;
      default:
        // 其余码：两套枚举刻意对齐（实测 0/1/101/201/801 同值）→ 数值透传。
        return static_cast<cudaError_t>(static_cast<int>(result));
    }
  }();
  ::opencuda::error::SetThreadLastError(oc_mapped_);
  return oc_mapped_;
}

// ════════════════════════════════════════════════════════════════════════════
// 布局钉死（任务书 §8.4：换 CUDA 版本时若布局漂了，编译期就报错）
// ════════════════════════════════════════════════════════════════════════════

// ──【H】外部内存句柄描述符 ─────────────────────────────────────────────────
static_assert(sizeof(cudaExternalMemoryHandleDesc) ==
                  sizeof(CUDA_EXTERNAL_MEMORY_HANDLE_DESC),
              "cudaExternalMemoryHandleDesc 与驱动侧必须同尺寸");
static_assert(offsetof(cudaExternalMemoryHandleDesc, type) ==
                  offsetof(CUDA_EXTERNAL_MEMORY_HANDLE_DESC, type),
              "type 偏移必须一致");
static_assert(offsetof(cudaExternalMemoryHandleDesc, handle) ==
                  offsetof(CUDA_EXTERNAL_MEMORY_HANDLE_DESC, handle),
              "handle 联合偏移必须一致");
static_assert(offsetof(cudaExternalMemoryHandleDesc, size) ==
                  offsetof(CUDA_EXTERNAL_MEMORY_HANDLE_DESC, size),
              "size 偏移必须一致");
static_assert(offsetof(cudaExternalMemoryHandleDesc, flags) ==
                  offsetof(CUDA_EXTERNAL_MEMORY_HANDLE_DESC, flags),
              "flags 偏移必须一致");
static_assert(offsetof(cudaExternalMemoryHandleDesc, reserved) ==
                  offsetof(CUDA_EXTERNAL_MEMORY_HANDLE_DESC, reserved),
              "reserved 偏移必须一致");

// ──【B】外部内存缓冲描述符 ─────────────────────────────────────────────────
static_assert(sizeof(cudaExternalMemoryBufferDesc) ==
                  sizeof(CUDA_EXTERNAL_MEMORY_BUFFER_DESC),
              "cudaExternalMemoryBufferDesc 与驱动侧必须同尺寸");
static_assert(offsetof(cudaExternalMemoryBufferDesc, offset) ==
                  offsetof(CUDA_EXTERNAL_MEMORY_BUFFER_DESC, offset),
              "offset 偏移必须一致");
static_assert(offsetof(cudaExternalMemoryBufferDesc, size) ==
                  offsetof(CUDA_EXTERNAL_MEMORY_BUFFER_DESC, size),
              "size 偏移必须一致");
static_assert(offsetof(cudaExternalMemoryBufferDesc, flags) ==
                  offsetof(CUDA_EXTERNAL_MEMORY_BUFFER_DESC, flags),
              "flags 偏移必须一致");
static_assert(offsetof(cudaExternalMemoryBufferDesc, reserved) ==
                  offsetof(CUDA_EXTERNAL_MEMORY_BUFFER_DESC, reserved),
              "reserved 偏移必须一致");

// ──【SH】外部信号量句柄描述符 ──────────────────────────────────────────────
static_assert(sizeof(cudaExternalSemaphoreHandleDesc) ==
                  sizeof(CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC),
              "cudaExternalSemaphoreHandleDesc 与驱动侧必须同尺寸");
static_assert(offsetof(cudaExternalSemaphoreHandleDesc, type) ==
                  offsetof(CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC, type),
              "type 偏移必须一致");
static_assert(offsetof(cudaExternalSemaphoreHandleDesc, handle) ==
                  offsetof(CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC, handle),
              "handle 联合偏移必须一致");
static_assert(offsetof(cudaExternalSemaphoreHandleDesc, flags) ==
                  offsetof(CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC, flags),
              "flags 偏移必须一致");
static_assert(offsetof(cudaExternalSemaphoreHandleDesc, reserved) ==
                  offsetof(CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC, reserved),
              "reserved 偏移必须一致");

// ──【SP】信号量 signal 参数 ────────────────────────────────────────────────
static_assert(sizeof(cudaExternalSemaphoreSignalParams) ==
                  sizeof(CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS),
              "cudaExternalSemaphoreSignalParams 与驱动侧必须同尺寸");
static_assert(offsetof(cudaExternalSemaphoreSignalParams, params) ==
                  offsetof(CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS, params),
              "params 偏移必须一致");
static_assert(offsetof(cudaExternalSemaphoreSignalParams, flags) ==
                  offsetof(CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS, flags),
              "flags 偏移必须一致");
static_assert(offsetof(cudaExternalSemaphoreSignalParams, reserved) ==
                  offsetof(CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS, reserved),
              "reserved 偏移必须一致");

// ──【WP】信号量 wait 参数 ──────────────────────────────────────────────────
static_assert(sizeof(cudaExternalSemaphoreWaitParams) ==
                  sizeof(CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS),
              "cudaExternalSemaphoreWaitParams 与驱动侧必须同尺寸");
static_assert(offsetof(cudaExternalSemaphoreWaitParams, params) ==
                  offsetof(CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS, params),
              "params 偏移必须一致");
static_assert(offsetof(cudaExternalSemaphoreWaitParams, flags) ==
                  offsetof(CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS, flags),
              "flags 偏移必须一致");
static_assert(offsetof(cudaExternalSemaphoreWaitParams, reserved) ==
                  offsetof(CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS, reserved),
              "reserved 偏移必须一致");

// ──【M】mipmapped 描述符：两侧布局**不同** → 必须换算（见 §四【M】）────────
// 钉死「不同」这个事实：若未来 CUDA 把两侧改成同布局，这里编译报错 →
// 逼我们回来重审换算逻辑（而不是静默沿用）。
static_assert(sizeof(cudaExternalMemoryMipmappedArrayDesc) !=
                  sizeof(CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC),
              "mipmapped 描述符两侧布局必须不同（不同才需要换算；若变相同请重审）");
// runtime 侧布局钉死（driver_types.h:2754；实测偏移 2026-12-05）。
// ⚠ formatDesc(20B) 之后有 4 字节填充：extent 含 size_t（对齐 8）→ 落在 32。
static_assert(offsetof(cudaExternalMemoryMipmappedArrayDesc, offset) == 0,
              "mipmapped desc 的 offset 必须在偏移 0");
static_assert(offsetof(cudaExternalMemoryMipmappedArrayDesc, formatDesc) == 8,
              "mipmapped desc 的 formatDesc 必须在偏移 8");
static_assert(offsetof(cudaExternalMemoryMipmappedArrayDesc, extent) == 32,
              "mipmapped desc 的 extent 必须在偏移 32（formatDesc 后有 4 字节填充）");
static_assert(offsetof(cudaExternalMemoryMipmappedArrayDesc, flags) == 56,
              "mipmapped desc 的 flags 必须在偏移 56");
static_assert(offsetof(cudaExternalMemoryMipmappedArrayDesc, numLevels) == 60,
              "mipmapped desc 的 numLevels 必须在偏移 60");
static_assert(offsetof(cudaExternalMemoryMipmappedArrayDesc, reserved) == 64,
              "mipmapped desc 的 reserved 必须在偏移 64");
static_assert(sizeof(cudaExternalMemoryMipmappedArrayDesc) == 128,
              "mipmapped desc（runtime 侧）必须是 128 字节");
// 驱动侧布局钉死（cuda.h:3866；实测偏移 2026-12-05）。
static_assert(offsetof(CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC, offset) == 0,
              "驱动 mipmapped desc 的 offset 必须在偏移 0");
static_assert(offsetof(CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC, arrayDesc) == 8,
              "驱动 mipmapped desc 的 arrayDesc 必须在偏移 8");
static_assert(offsetof(CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC, numLevels) == 48,
              "驱动 mipmapped desc 的 numLevels 必须在偏移 48");
static_assert(offsetof(CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC, reserved) == 52,
              "驱动 mipmapped desc 的 reserved 必须在偏移 52");
static_assert(sizeof(CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC) == 120,
              "mipmapped desc（驱动侧）必须是 120 字节");

// ── 枚举逐值钉死 ───────────────────────────────────────────────────────────
// cudaExternalMemoryHandleType（1-8）↔ CUexternalMemoryHandleType（1-9）：
// 公共 8 个值逐个相等；驱动多 9=DMABUF_FD（runtime 无对应值）。
static_assert(static_cast<int>(cudaExternalMemoryHandleTypeOpaqueFd) ==
                  static_cast<int>(CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD),
              "OpaqueFd 必须与驱动同值");
static_assert(static_cast<int>(cudaExternalMemoryHandleTypeOpaqueWin32) ==
                  static_cast<int>(CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32),
              "OpaqueWin32 必须与驱动同值");
static_assert(static_cast<int>(cudaExternalMemoryHandleTypeOpaqueWin32Kmt) ==
                  static_cast<int>(CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT),
              "OpaqueWin32Kmt 必须与驱动同值");
static_assert(static_cast<int>(cudaExternalMemoryHandleTypeD3D12Heap) ==
                  static_cast<int>(CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_HEAP),
              "D3D12Heap 必须与驱动同值");
static_assert(static_cast<int>(cudaExternalMemoryHandleTypeD3D12Resource) ==
                  static_cast<int>(CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE),
              "D3D12Resource 必须与驱动同值");
static_assert(static_cast<int>(cudaExternalMemoryHandleTypeD3D11Resource) ==
                  static_cast<int>(CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_RESOURCE),
              "D3D11Resource 必须与驱动同值");
static_assert(static_cast<int>(cudaExternalMemoryHandleTypeD3D11ResourceKmt) ==
                  static_cast<int>(CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_RESOURCE_KMT),
              "D3D11ResourceKmt 必须与驱动同值");
static_assert(static_cast<int>(cudaExternalMemoryHandleTypeNvSciBuf) ==
                  static_cast<int>(CU_EXTERNAL_MEMORY_HANDLE_TYPE_NVSCIBUF),
              "NvSciBuf 必须与驱动同值");
// 驱动独有的 DMABUF_FD=9：钉死数值（直通透传时按整数搬，不丢信息）。
static_assert(static_cast<int>(CU_EXTERNAL_MEMORY_HANDLE_TYPE_DMABUF_FD) == 9,
              "DMABUF_FD 必须是 9");

// cudaExternalSemaphoreHandleType（1-10）↔ CUexternalSemaphoreHandleType（1-10）：
// 10 个值逐个相等。
static_assert(static_cast<int>(cudaExternalSemaphoreHandleTypeOpaqueFd) ==
                  static_cast<int>(CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD),
              "信号量 OpaqueFd 必须与驱动同值");
static_assert(static_cast<int>(cudaExternalSemaphoreHandleTypeOpaqueWin32) ==
                  static_cast<int>(CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32),
              "信号量 OpaqueWin32 必须与驱动同值");
static_assert(static_cast<int>(cudaExternalSemaphoreHandleTypeOpaqueWin32Kmt) ==
                  static_cast<int>(CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_KMT),
              "信号量 OpaqueWin32Kmt 必须与驱动同值");
static_assert(static_cast<int>(cudaExternalSemaphoreHandleTypeD3D12Fence) ==
                  static_cast<int>(CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE),
              "信号量 D3D12Fence 必须与驱动同值");
static_assert(static_cast<int>(cudaExternalSemaphoreHandleTypeD3D11Fence) ==
                  static_cast<int>(CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D11_FENCE),
              "信号量 D3D11Fence 必须与驱动同值");
static_assert(static_cast<int>(cudaExternalSemaphoreHandleTypeNvSciSync) ==
                  static_cast<int>(CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_NVSCISYNC),
              "信号量 NvSciSync 必须与驱动同值");
static_assert(static_cast<int>(cudaExternalSemaphoreHandleTypeKeyedMutex) ==
                  static_cast<int>(CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D11_KEYED_MUTEX),
              "信号量 KeyedMutex 必须与驱动同值");
static_assert(static_cast<int>(cudaExternalSemaphoreHandleTypeKeyedMutexKmt) ==
                  static_cast<int>(CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D11_KEYED_MUTEX_KMT),
              "信号量 KeyedMutexKmt 必须与驱动同值");
static_assert(static_cast<int>(cudaExternalSemaphoreHandleTypeTimelineSemaphoreFd) ==
                  static_cast<int>(CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD),
              "信号量 TimelineSemaphoreFd 必须与驱动同值");
static_assert(static_cast<int>(cudaExternalSemaphoreHandleTypeTimelineSemaphoreWin32) ==
                  static_cast<int>(CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_WIN32),
              "信号量 TimelineSemaphoreWin32 必须与驱动同值");

// ── 不透明句柄类型：都是指针 → reinterpret_cast 互通（§四）────────────────
static_assert(std::is_pointer<cudaExternalMemory_t>::value,
              "cudaExternalMemory_t 必须是指针");
static_assert(std::is_pointer<CUexternalMemory>::value, "CUexternalMemory 必须是指针");
static_assert(sizeof(cudaExternalMemory_t) == sizeof(CUexternalMemory),
              "两侧外部内存句柄必须同宽度");
static_assert(std::is_pointer<cudaExternalSemaphore_t>::value,
              "cudaExternalSemaphore_t 必须是指针");
static_assert(std::is_pointer<CUexternalSemaphore>::value, "CUexternalSemaphore 必须是指针");
static_assert(sizeof(cudaExternalSemaphore_t) == sizeof(CUexternalSemaphore),
              "两侧外部信号量句柄必须同宽度");
static_assert(std::is_pointer<cudaMipmappedArray_t>::value, "cudaMipmappedArray_t 必须是指针");
static_assert(std::is_pointer<CUmipmappedArray>::value, "CUmipmappedArray 必须是指针");
// stream：两侧是**同一个类型**（struct CUstream_st*）→ 直接透传。
static_assert(std::is_same<cudaStream_t, CUstream>::value,
              "cudaStream_t 必须就是 CUstream");

// ── ABI 守卫：8 个公开入口的参数类型必须与官方声明逐字一致 ────────────────
// （抄错字段 = 编译错误，不会变成静默 ABI 漂移。）
static_assert(
    std::is_same<decltype(&::cudaImportExternalMemory),
                 cudaError_t (*)(cudaExternalMemory_t*,
                                 const struct cudaExternalMemoryHandleDesc*)>::value,
    "cudaImportExternalMemory 的参数类型必须与官方声明逐字一致");
static_assert(
    std::is_same<decltype(&::cudaExternalMemoryGetMappedBuffer),
                 cudaError_t (*)(void**, cudaExternalMemory_t,
                                 const struct cudaExternalMemoryBufferDesc*)>::value,
    "cudaExternalMemoryGetMappedBuffer 的参数类型必须与官方声明逐字一致");
static_assert(
    std::is_same<decltype(&::cudaExternalMemoryGetMappedMipmappedArray),
                 cudaError_t (*)(cudaMipmappedArray_t*, cudaExternalMemory_t,
                                 const struct cudaExternalMemoryMipmappedArrayDesc*)>::value,
    "cudaExternalMemoryGetMappedMipmappedArray 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaDestroyExternalMemory),
                           cudaError_t (*)(cudaExternalMemory_t)>::value,
              "cudaDestroyExternalMemory 的参数类型必须与官方声明逐字一致");
static_assert(
    std::is_same<decltype(&::cudaImportExternalSemaphore),
                 cudaError_t (*)(cudaExternalSemaphore_t*,
                                 const struct cudaExternalSemaphoreHandleDesc*)>::value,
    "cudaImportExternalSemaphore 的参数类型必须与官方声明逐字一致");
static_assert(
    std::is_same<decltype(&::cudaSignalExternalSemaphoresAsync),
                 cudaError_t (*)(const cudaExternalSemaphore_t*,
                                 const struct cudaExternalSemaphoreSignalParams*, unsigned int,
                                 cudaStream_t)>::value,
    "cudaSignalExternalSemaphoresAsync 的参数类型必须与官方声明逐字一致");
static_assert(
    std::is_same<decltype(&::cudaWaitExternalSemaphoresAsync),
                 cudaError_t (*)(const cudaExternalSemaphore_t*,
                                 const struct cudaExternalSemaphoreWaitParams*, unsigned int,
                                 cudaStream_t)>::value,
    "cudaWaitExternalSemaphoresAsync 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaDestroyExternalSemaphore),
                           cudaError_t (*)(cudaExternalSemaphore_t)>::value,
              "cudaDestroyExternalSemaphore 的参数类型必须与官方声明逐字一致");

// ── 观测钩子的计数 ──────────────────────────────────────────────────────────
std::atomic<uint64_t>& LocalCallCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

// ── 句柄/数组的跨侧转换（不透明指针 + 同宽度 → reinterpret_cast）──────────
CUexternalMemory ToDriverMem(cudaExternalMemory_t ext) {
  return reinterpret_cast<CUexternalMemory>(ext);
}
CUexternalSemaphore ToDriverSem(cudaExternalSemaphore_t sem) {
  return reinterpret_cast<CUexternalSemaphore>(sem);
}
cudaMipmappedArray_t ToRuntimeMip(CUmipmappedArray mip) {
  return reinterpret_cast<cudaMipmappedArray_t>(mip);
}

// ──【M】formatDesc → CUarray_format 的换算（公开头文件语义，见 §四【M】）──
//
// ⚠ 成功路径本机不可观测（需要 dma-buf/NvSciBuf 导入）。换算按两侧公开
//   头文件的字段语义逐值对应（cuda.h:647-698 的 CUarray_format ↔
//   driver_types.h:1129-1163 的 cudaChannelFormatKind）。
CUarray_format ConvertChannelFormat(const cudaChannelFormatDesc& fmt) {
  // 位宽取 x 分量（cudaCreateChannelDesc<T> 的惯例：首通道位宽在 x）。
  const int bits = fmt.x;
  switch (fmt.f) {
    case cudaChannelFormatKindSigned:
      if (bits == 8) return CU_AD_FORMAT_SIGNED_INT8;
      if (bits == 16) return CU_AD_FORMAT_SIGNED_INT16;
      if (bits == 32) return CU_AD_FORMAT_SIGNED_INT32;
      return static_cast<CUarray_format>(0);
    case cudaChannelFormatKindUnsigned:
      if (bits == 8) return CU_AD_FORMAT_UNSIGNED_INT8;
      if (bits == 16) return CU_AD_FORMAT_UNSIGNED_INT16;
      if (bits == 32) return CU_AD_FORMAT_UNSIGNED_INT32;
      return static_cast<CUarray_format>(0);
    case cudaChannelFormatKindFloat:
      if (bits == 16) return CU_AD_FORMAT_HALF;
      if (bits == 32) return CU_AD_FORMAT_FLOAT;
      return static_cast<CUarray_format>(0);
    case cudaChannelFormatKindNone:
      return static_cast<CUarray_format>(0);
    case cudaChannelFormatKindNV12:
      return CU_AD_FORMAT_NV12;
    case cudaChannelFormatKindUnsignedNormalized8X1:
      return CU_AD_FORMAT_UNORM_INT8X1;
    case cudaChannelFormatKindUnsignedNormalized8X2:
      return CU_AD_FORMAT_UNORM_INT8X2;
    case cudaChannelFormatKindUnsignedNormalized8X4:
      return CU_AD_FORMAT_UNORM_INT8X4;
    case cudaChannelFormatKindUnsignedNormalized16X1:
      return CU_AD_FORMAT_UNORM_INT16X1;
    case cudaChannelFormatKindUnsignedNormalized16X2:
      return CU_AD_FORMAT_UNORM_INT16X2;
    case cudaChannelFormatKindUnsignedNormalized16X4:
      return CU_AD_FORMAT_UNORM_INT16X4;
    case cudaChannelFormatKindSignedNormalized8X1:
      return CU_AD_FORMAT_SNORM_INT8X1;
    case cudaChannelFormatKindSignedNormalized8X2:
      return CU_AD_FORMAT_SNORM_INT8X2;
    case cudaChannelFormatKindSignedNormalized8X4:
      return CU_AD_FORMAT_SNORM_INT8X4;
    case cudaChannelFormatKindSignedNormalized16X1:
      return CU_AD_FORMAT_SNORM_INT16X1;
    case cudaChannelFormatKindSignedNormalized16X2:
      return CU_AD_FORMAT_SNORM_INT16X2;
    case cudaChannelFormatKindSignedNormalized16X4:
      return CU_AD_FORMAT_SNORM_INT16X4;
    case cudaChannelFormatKindUnsignedBlockCompressed1:
      return CU_AD_FORMAT_BC1_UNORM;
    case cudaChannelFormatKindUnsignedBlockCompressed1SRGB:
      return CU_AD_FORMAT_BC1_UNORM_SRGB;
    case cudaChannelFormatKindUnsignedBlockCompressed2:
      return CU_AD_FORMAT_BC2_UNORM;
    case cudaChannelFormatKindUnsignedBlockCompressed2SRGB:
      return CU_AD_FORMAT_BC2_UNORM_SRGB;
    case cudaChannelFormatKindUnsignedBlockCompressed3:
      return CU_AD_FORMAT_BC3_UNORM;
    case cudaChannelFormatKindUnsignedBlockCompressed3SRGB:
      return CU_AD_FORMAT_BC3_UNORM_SRGB;
    case cudaChannelFormatKindUnsignedBlockCompressed4:
      return CU_AD_FORMAT_BC4_UNORM;
    case cudaChannelFormatKindSignedBlockCompressed4:
      return CU_AD_FORMAT_BC4_SNORM;
    case cudaChannelFormatKindUnsignedBlockCompressed5:
      return CU_AD_FORMAT_BC5_UNORM;
    case cudaChannelFormatKindSignedBlockCompressed5:
      return CU_AD_FORMAT_BC5_SNORM;
    case cudaChannelFormatKindUnsignedBlockCompressed6H:
      return CU_AD_FORMAT_BC6H_UF16;
    case cudaChannelFormatKindSignedBlockCompressed6H:
      return CU_AD_FORMAT_BC6H_SF16;
    case cudaChannelFormatKindUnsignedBlockCompressed7:
      return CU_AD_FORMAT_BC7_UNORM;
    case cudaChannelFormatKindUnsignedBlockCompressed7SRGB:
      return CU_AD_FORMAT_BC7_UNORM_SRGB;
    case cudaChannelFormatKindUnsignedNormalized1010102:
      return CU_AD_FORMAT_UNORM_INT_101010_2;
    default:
      // 头文件枚举之外的值 → 0（驱动会拒绝；不猜）。
      return static_cast<CUarray_format>(0);
  }
}

// NumChannels = x/y/z/w 中非零位宽的个数（公开头文件语义：每个非零分量
// 是一个通道）。⚠ 同样属于「成功路径不可观测」的换算部分。
unsigned int CountChannels(const cudaChannelFormatDesc& fmt) {
  unsigned int n = 0;
  if (fmt.x != 0) ++n;
  if (fmt.y != 0) ++n;
  if (fmt.z != 0) ++n;
  if (fmt.w != 0) ++n;
  return n;
}

}  // namespace

namespace opencuda {
namespace cudart {

uint64_t ExternalMemoryLocalCallCount() {
  return LocalCallCounter().load(std::memory_order_relaxed);
}

}  // namespace cudart
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// 8 个公开入口
// ════════════════════════════════════════════════════════════════════════════

// ── cudaImportExternalMemory —— **显式转发**（官方 runtime）────────────────
//
// 为什么不能自研直通（实测证据见文件头 §一【A】）：
//   * 驱动 cuImportExternalMemory 在「裸驱动初始化」下对合法 fd **段错误**
//     （2/2 复现）；官方 runtime 靠内部完整惰性初始化避开（返回 801）。
//   * 我们的 EnsureDriverInitialized() 只能做到 cuInit + primary context
//     （= 裸初始化）→ 直通会把官方没有的崩溃带进产物。
//   * 官方内部初始化做什么**不公开**（净室红线）→ 无法复现 → 不猜。
//   * 转发 = 全机器行为与官方逐字一致（本机 801；能成功的机器上成功）。
// 官方声明（cuda_runtime_api.h:3210）。
extern "C" cudaError_t cudaImportExternalMemory(cudaExternalMemory_t* extMem_out,
                                                const struct cudaExternalMemoryHandleDesc*
                                                    memHandleDesc) {
  return OPENCUDA_FORWARD_CUDA(cudaImportExternalMemory, extMem_out, memHandleDesc);
}

// ── cudaExternalMemoryGetMappedBuffer —— 自研：驱动直通 ────────────────────
//
// 官方声明（cuda_runtime_api.h:3265）。
// 实测（§三）：NULL extMem → 官方 1、出参不写；驱动 1、不写 ✓；
// 出参 NULL → 官方 1；驱动 1 ✓；NULL desc → 官方 1（不崩）；驱动 1 ✓。
// 伪造 extMem → 官方段错误 → 直通同样崩（无法校验不透明句柄；不进差分）。
// 成功路径本机不可观测（import 全 801 → 拿不到合法句柄）。
extern "C" cudaError_t cudaExternalMemoryGetMappedBuffer(
    void** devPtr, cudaExternalMemory_t extMem,
    const struct cudaExternalMemoryBufferDesc* bufferDesc) {
  OPENCUDA_RECORD_LOCAL(cudaExternalMemoryGetMappedBuffer);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  const DriverExternalApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // 实测：desc 为 NULL → 官方 1（不崩）、驱动 1 → 先判，与官方同序。
  if (bufferDesc == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // 实测：出参 NULL → 官方 1（不写任何出参）。
  if (devPtr == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // desc 逐字段搬（两侧布局相同，static_assert 钉死）。
  CUDA_EXTERNAL_MEMORY_BUFFER_DESC driver_desc;
  driver_desc.offset = bufferDesc->offset;
  driver_desc.size = bufferDesc->size;
  driver_desc.flags = bufferDesc->flags;
  // reserved 是「必须为 0」的填充字段 → **清零**（不搬调用方的）。
  // 实测依据见文件末尾「reserved 字段」一节：官方 runtime 忽略 reserved，
  // 驱动却在平台检查**之前**校验它（非零 → 1）→ 照搬会与官方分歧。
  std::memset(driver_desc.reserved, 0, sizeof(driver_desc.reserved));

  CUdeviceptr mapped = 0;
  const CUresult rc = api.get_mapped_buffer(&mapped, ToDriverMem(extMem), &driver_desc);
  if (rc != CUDA_SUCCESS) {
    // 实测：失败时官方与驱动都**不写**出参 → 我们不写。
    return ToCudaError(rc);
  }
  *devPtr = reinterpret_cast<void*>(static_cast<uintptr_t>(mapped));
  return cudaSuccess;
}

// ── cudaExternalMemoryGetMappedMipmappedArray —— 自研：驱动直通 + desc 换算 ──
//
// 官方声明（cuda_runtime_api.h:3325）。
// ⚠ 两侧 mipmapped 描述符**布局不同**（§四【M】）→ 必须换算，不能直搬。
//   换算按公开头文件语义；**成功路径本机不可观测**（需要 dma-buf/NvSciBuf，
//   本机造不出）→ PM 若造出可观测场景需复测换算。
// 实测（§三）：NULL extMem → 官方 1、出参不写；驱动 1、不写 ✓；
// NULL desc → 官方 1；驱动 1 ✓；伪造 extMem → 官方段错误（直通同样崩）。
extern "C" cudaError_t cudaExternalMemoryGetMappedMipmappedArray(
    cudaMipmappedArray_t* mipmap, cudaExternalMemory_t extMem,
    const struct cudaExternalMemoryMipmappedArrayDesc* mipmapDesc) {
  OPENCUDA_RECORD_LOCAL(cudaExternalMemoryGetMappedMipmappedArray);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  const DriverExternalApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // 实测：desc 为 NULL → 官方 1（不崩）、驱动 1。
  if (mipmapDesc == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // 实测：出参 NULL → 官方 1。
  if (mipmap == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // 换算（§四【M】）：两侧布局不同 → 逐字段映射。
  CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC driver_desc;
  std::memset(&driver_desc, 0, sizeof(driver_desc));
  driver_desc.offset = mipmapDesc->offset;
  driver_desc.arrayDesc.Width = mipmapDesc->extent.width;
  driver_desc.arrayDesc.Height = mipmapDesc->extent.height;
  driver_desc.arrayDesc.Depth = mipmapDesc->extent.depth;
  driver_desc.arrayDesc.Format = ConvertChannelFormat(mipmapDesc->formatDesc);
  driver_desc.arrayDesc.NumChannels = CountChannels(mipmapDesc->formatDesc);
  driver_desc.arrayDesc.Flags = mipmapDesc->flags;
  driver_desc.numLevels = mipmapDesc->numLevels;
  // reserved 清零（不搬调用方的）—— 理由同 GetMappedBuffer 处（文件末尾有实测依据）。
  std::memset(driver_desc.reserved, 0, sizeof(driver_desc.reserved));

  CUmipmappedArray mip = nullptr;
  const CUresult rc = api.get_mapped_mip(&mip, ToDriverMem(extMem), &driver_desc);
  if (rc != CUDA_SUCCESS) {
    // 实测：失败时两侧都不写出参。
    return ToCudaError(rc);
  }
  *mipmap = ToRuntimeMip(mip);
  return cudaSuccess;
}

// ── cudaDestroyExternalMemory —— 自研：驱动直通（纯透传）──────────────────
//
// 官方声明（cuda_runtime_api.h:3349）。
// 实测（§三）：NULL → 官方 1；驱动 1 ✓；伪造 extMem → 官方段错误（直通同样崩）。
extern "C" cudaError_t cudaDestroyExternalMemory(cudaExternalMemory_t extMem) {
  OPENCUDA_RECORD_LOCAL(cudaDestroyExternalMemory);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  const DriverExternalApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.destroy_external_memory(ToDriverMem(extMem)));
}

// ── cudaImportExternalSemaphore —— 自研：驱动直通 + desc 逐字段搬 ──────────
//
// 官方声明（cuda_runtime_api.h:3503）。
// 成功路径**本机不可观测**（Linux 驱动没有任何信号量导出 API，§一【B】）。
// 实测（§三）：错误路径上官方与驱动直调**逐项一致**：
//   出参 NULL → 1/1；type=99 → 1/1；OpaqueFd+fd=-1 → 801/801；
//   OpaqueFd+关闭 fd → 801/801；Timeline fd=-1 → 1/1。
// ⚠ 注意 Timeline 与 OpaqueFd 的错误码**不同**（1 vs 801）→ 必须透传给驱动
//   判定，不能自己统一（实测官方就是透传的行为）。
extern "C" cudaError_t cudaImportExternalSemaphore(
    cudaExternalSemaphore_t* extSem_out,
    const struct cudaExternalSemaphoreHandleDesc* semHandleDesc) {
  OPENCUDA_RECORD_LOCAL(cudaImportExternalSemaphore);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  const DriverExternalApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // 实测：出参 NULL → 官方 1；驱动 1 ✓。
  if (extSem_out == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // desc 为 NULL：官方/驱动都未实测 → 按本族「NULL → 1」的通用约定
  // （30+ 个实测点无一例外）。若 PM 差分发现不同，按差分修正。
  if (semHandleDesc == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // desc 逐字段搬（两侧布局相同，static_assert 钉死）。
  // handle 是联合 → 整段 memcpy（搬「活动成员」的全部字节；两侧联合布局一致）。
  CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC driver_desc;
  driver_desc.type = static_cast<CUexternalSemaphoreHandleType>(
      static_cast<int>(semHandleDesc->type));
  std::memcpy(&driver_desc.handle, &semHandleDesc->handle, sizeof(driver_desc.handle));
  driver_desc.flags = semHandleDesc->flags;
  // ⚠ reserved **清零**（不搬调用方的）—— 这是差分抓到真分歧后的修复点：
  //   驱动在平台检查**之前**校验 reserved（非零 → 1），官方 runtime 却**忽略**
  //   reserved（垃圾 reserved 下官方仍回平台/fd 检查码）。照搬调用方的 reserved
  //   就会继承驱动的早校验 → 与官方分歧。实测证据见文件末尾「reserved 字段」一节。
  std::memset(driver_desc.reserved, 0, sizeof(driver_desc.reserved));

  CUexternalSemaphore sem = nullptr;
  const CUresult rc = api.import_external_semaphore(&sem, &driver_desc);
  if (rc != CUDA_SUCCESS) {
    // 实测：失败时官方不写出参（全零句柄等场景）→ 我们不写。
    return ToCudaError(rc);
  }
  *extSem_out = reinterpret_cast<cudaExternalSemaphore_t>(sem);
  return cudaSuccess;
}

// ── cudaSignalExternalSemaphoresAsync —— 自研：驱动直通 + params 逐元素搬 ──
//
// 官方声明（cuda_runtime_api.h:3599）。
// 实测（§三）：count=0 → 官方 1、驱动 1 ✓；数组 NULL+count=1 → 官方 1；
// paramsArray NULL+伪造数组 → 官方 1、驱动 1 ✓；伪造句柄/NULL 元素 →
// 官方与驱动**对称段错误**（直通同样崩；不进差分）。
// stream：cudaStream_t 与 CUstream 是同一类型（static_assert）→ 直接透传。
extern "C" cudaError_t cudaSignalExternalSemaphoresAsync(
    const cudaExternalSemaphore_t* extSemArray,
    const struct cudaExternalSemaphoreSignalParams* paramsArray, unsigned int numExtSems,
    cudaStream_t stream) {
  OPENCUDA_RECORD_LOCAL(cudaSignalExternalSemaphoresAsync);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  const DriverExternalApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // 实测：count>0 而任一数组为 NULL → 官方 1（params 先于句柄校验）。
  // count==0 不在这里拦 → 交给驱动（实测驱动对 count=0 返回 1，与官方一致）。
  if (numExtSems > 0 && (extSemArray == nullptr || paramsArray == nullptr)) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // params 逐元素搬（两侧布局相同，static_assert 钉死）。
  std::vector<CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS> driver_params(numExtSems);
  for (unsigned int i = 0; i < numExtSems; ++i) {
    const cudaExternalSemaphoreSignalParams& src = paramsArray[i];
    CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS& dst = driver_params[i];
    dst.params.fence.value = src.params.fence.value;
    dst.params.nvSciSync.fence = src.params.nvSciSync.fence;
    dst.params.keyedMutex.key = src.params.keyedMutex.key;
    // reserved 清零（不搬调用方的）—— 理由同 import_sem 处（文件末尾有实测依据）。
    std::memset(dst.params.reserved, 0, sizeof(dst.params.reserved));
    dst.flags = src.flags;
    std::memset(dst.reserved, 0, sizeof(dst.reserved));
  }
  // 句柄数组：元素类型都是指针（同宽度，static_assert）→ 数组指针直通。
  const CUexternalSemaphore* driver_array =
      (extSemArray != nullptr)
          ? reinterpret_cast<const CUexternalSemaphore*>(extSemArray)
          : nullptr;
  const CUresult rc =
      api.signal_external_semaphores(driver_array,
                                     numExtSems > 0 ? driver_params.data() : nullptr, numExtSems,
                                     stream);
  return ToCudaError(rc);
}

// ── cudaWaitExternalSemaphoresAsync —— 自研：驱动直通 + params 逐元素搬 ────
//
// 官方声明（cuda_runtime_api.h:3675）。
// 实测（§三）：与 signal 同构，但**数组含 NULL 元素时官方返回 1（不崩）**、
// 驱动也 1（与 signal 的「对称段错误」不同！）→ 直通天然复现（透传给驱动）。
extern "C" cudaError_t cudaWaitExternalSemaphoresAsync(
    const cudaExternalSemaphore_t* extSemArray,
    const struct cudaExternalSemaphoreWaitParams* paramsArray, unsigned int numExtSems,
    cudaStream_t stream) {
  OPENCUDA_RECORD_LOCAL(cudaWaitExternalSemaphoresAsync);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  const DriverExternalApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (numExtSems > 0 && (extSemArray == nullptr || paramsArray == nullptr)) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  std::vector<CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS> driver_params(numExtSems);
  for (unsigned int i = 0; i < numExtSems; ++i) {
    const cudaExternalSemaphoreWaitParams& src = paramsArray[i];
    CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS& dst = driver_params[i];
    dst.params.fence.value = src.params.fence.value;
    dst.params.nvSciSync.fence = src.params.nvSciSync.fence;
    dst.params.keyedMutex.key = src.params.keyedMutex.key;
    dst.params.keyedMutex.timeoutMs = src.params.keyedMutex.timeoutMs;
    // reserved 清零（不搬调用方的）—— 理由同 import_sem 处（文件末尾有实测依据）。
    std::memset(dst.params.reserved, 0, sizeof(dst.params.reserved));
    dst.flags = src.flags;
    std::memset(dst.reserved, 0, sizeof(dst.reserved));
  }
  const CUexternalSemaphore* driver_array =
      (extSemArray != nullptr)
          ? reinterpret_cast<const CUexternalSemaphore*>(extSemArray)
          : nullptr;
  const CUresult rc =
      api.wait_external_semaphores(driver_array,
                                   numExtSems > 0 ? driver_params.data() : nullptr, numExtSems,
                                   stream);
  return ToCudaError(rc);
}

// ── cudaDestroyExternalSemaphore —— 自研：驱动直通（纯透传）────────────────
//
// 官方声明（cuda_runtime_api.h:3698）。
// 实测（§三）：NULL → 官方 1；驱动 1 ✓；伪造句柄 → 官方与驱动对称段错误。
extern "C" cudaError_t cudaDestroyExternalSemaphore(cudaExternalSemaphore_t extSem) {
  OPENCUDA_RECORD_LOCAL(cudaDestroyExternalSemaphore);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  const DriverExternalApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.destroy_external_semaphore(ToDriverSem(extSem)));
}
