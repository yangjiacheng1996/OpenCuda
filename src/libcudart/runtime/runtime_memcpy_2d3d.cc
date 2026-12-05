// OpenCuda · libcudart · runtime · 2D/3D 拷贝这一族（12 个符号）—— 自研实现
//
// 任务：T-m7-runtime-memcpy-2d3d · SA-0032
//
// ── 本文件负责的 12 个符号 ───────────────────────────────────────────────────
//
//   cudaMemcpy2D            cudaMemcpy2DAsync
//   cudaMemcpy2DFromArray   cudaMemcpy2DFromArrayAsync
//   cudaMemcpy2DToArray     cudaMemcpy2DToArrayAsync
//   cudaMemcpy2DArrayToArray
//   cudaMemcpy3D            cudaMemcpy3DAsync
//   cudaMemcpy3DBatchAsync  cudaMemcpy3DPeer  cudaMemcpy3DPeerAsync
//
// ⚠️ **任务书写的是「13 个符号」，但它自己列出来的名字只有 12 个**
//   （数一遍上面的清单）。本项目 `docs/callgraph/full_surface.csv` 里
//   libcudart 的这一族**非 _ptds/_ptsz 变体**也正好是 12 个 → 以 12 个为准。
//   `_ptds` / `_ptsz` 变体（各 12 个）按任务书 §七留给下一批。
//
// 官方声明见 CUDA 13.0 的 `cuda_runtime_api.h`（只抄声明，不抄实现）。
// 本文件**不复写**那 12 条原型：一来头文件已经随 toolkit 提供，
// 二来避免 tools/forward/gen_forwarders.py 的行扫描把「注释里的完整签名」
// 误判成「已实现的强定义」（它不区分注释与代码，见 runtime_vdpau.cc）。
//
// ════════════════════════════════════════════════════════════════════════════
// 一、为什么这 12 个能「自研」而不用转发
// ════════════════════════════════════════════════════════════════════════════
//
// 官方这一族是**驱动 API 的薄封装**：把 runtime 的「kind + 指针」翻译成驱动的
// 「memorytype + 指针」，然后交给驱动搬字节。
// → 我们走**同一条路**（同一个驱动函数、同样的搬运）→ 结果与官方**逐字节一致**
//   （这一族只搬字节，没有数值误差可言）。
//
// ⚠️ **CUDA 13.0 的驱动 API 形态与老文档不同**（实测，见下）：
//   * 驱动**不再**有 `cuMemcpy2D(dst, dpitch, src, spitch, w, h, kind)` 这种
//     标量形态；CUDA 13.0 的 `cuMemcpy2D` 收的是**结构体指针**
//     `const CUDA_MEMCPY2D *`（`cuMemcpy2D_v2`），`cuMemcpy3D` 同理
//     （`const CUDA_MEMCPY3D *` = `cuMemcpy3D_v2`）。
//   * 驱动**没有** `kind` 这个概念 —— 它用 `CUmemorytype`
//     （HOST/DEVICE/ARRAY/UNIFIED）描述每一侧的内存**在哪**。
//   * 驱动**没有** `cuMemcpy2DToArray` / `cuMemcpy2DFromArray` /
//     `cuMemcpy2DArrayToArray` —— array 变体靠 `memorytype = ARRAY` +
//     `srcArray` / `dstArray` 表达。
//   * 驱动**没有** `cuMemcpy2DPeer`（只有 3D 的 `cuMemcpy3DPeer`）。
//
//   ⚠️ **必须用 `_v2` 形态**：驱动同时导出 `cuMemcpy2D`（v1，字段是
//     `unsigned int`）与 `cuMemcpy2D_v2`（字段是 `size_t`）。**用错会静默
//     读到错位的字段** → 本文件一律 dlsym `*_v2`。
//
// ════════════════════════════════════════════════════════════════════════════
// 二、官方行为实测（2026-12-03 · CUDA 13.0 · RTX 4070 Laptop sm_89）
// ════════════════════════════════════════════════════════════════════════════
//
// ⚠️ **kind 的取值与任务书 §3.1 写的不一样**（实测为准）：
//   cudaMemcpyKind（driver_types.h:1245）：
//     0 = HostToHost    1 = HostToDevice    2 = DeviceToHost
//     3 = DeviceToDevice    4 = Default（按指针推断，需要 UVA）
//   任务书写的是「1=H2D、2=D2H、3=D2D、4=H2H」—— **H2H 是 0 不是 4，4 是 Default**。
//
//   kind 越界（5 / 6 / 99 / -1）→ 官方返回 **21**（cudaErrorInvalidMemcpyDirection）。
//
//   kind → 两侧的内存类型（runtime 的语义）：
//     H2H → 源 HOST、目的 HOST
//     H2D → 源 HOST、目的 DEVICE
//     D2H → 源 DEVICE、目的 HOST
//     D2D → 源 DEVICE、目的 DEVICE
//     Default → 两侧各自按指针推断（实测：host→host / host→dev / dev→host /
//              dev→dev 四种组合官方全部返回 0）
//
//   ⚠️ **「kind 说了源是 DEVICE、但指针其实是宿主内存」→ 官方返回 1**
//     （不是 21）。实测：kind=DeviceToHost 但 src 是宿主指针 → 1；
//     kind=HostToDevice 但 dst 是宿主指针 → 1。
//     → 说明官方**信任 kind**、把指针塞进驱动的 srcDevice/dstDevice 字段，
//       由**驱动**校验后回 1（实测：驱动收到「DEVICE 字段里放宿主指针」
//       返回 CUresult=1，不崩溃）。
//
//   ⚠️ **array 变体对 kind 更严**（实测）：
//     cudaMemcpy2DToArray   kind=H2H → **21**；kind=D2H → **21**
//     cudaMemcpy2DFromArray kind=H2D → **21**
//     cudaMemcpy2DArrayToArray kind=H2H → **21**
//     → 规则：**array 所在的那一侧必须是 device**，
//       ToArray 要求 kind 让「目的」是 device（H2D / D2D / Default）；
//       FromArray 要求 kind 让「源」是 device（D2H / D2D / Default）；
//       ArrayToArray 两边都是 device → 只接受 D2D / Default。
//       不满足 → cudaErrorInvalidMemcpyDirection(21)。
//
//   ⚠️ **array 变体的校验顺序**（SA-0044 实测，2026-12-05；修 ISSUE-0002）：
//     官方按 **pitch → kind → array 句柄** 的顺序查（ToArray/FromArray；
//     ArrayToArray 没有 pitch，是 **kind → src → dst**）。
//     两个参数同时非法时，**第一个查到的说了算**：
//       pitch 非法 + kind 非法 + array NULL → **12**（不是 21/400）；
//       kind 非法 + array NULL（pitch 合法）→ **21**（不是 400）；
//       kind 合法 + array NULL → **400**（A2A 的 dst=NULL 是 **1**）。
//     ⚠️ 唯一的例外：**width==0 或 height==0 → 官方直接 0**（静默 no-op，
//       连 kind / NULL / pitch 都不查；与 1D 族的「count==0 → 0」同构，
//       SA-0040 实测）。本实现已补这条早退（ISSUE-0004 / SA-0051：5 个
//       array 变体的入口在 EnsureDriverInitialized 之后、一切校验之前判
//       width==0 || height==0 → cudaSuccess；SA-0051 重新实测，
//       见 docs/reports/surface/SA-0051.md）。
//     完整四格 / 全 kind 矩阵见 docs/reports/surface/SA-0044.md。
//
//   ⚠️ **数组变体的 width / wOffset 单位是「字节」，不是「元素」**
//     （官方文档 cuda_runtime_api.h:6023 明确写 "columns in bytes"，
//      实测也一致：float 数组、wOffset=4 → 落在第 1 个 float）。
//     hOffset / height 的单位是「行」。
//
//   ⚠️ **3D 的 extent 单位随参与者变**（官方文档 cuda_runtime_api.h:5499）：
//     * 有 array 参与 → extent 的单位是**那个 array 的元素**；
//     * 没有 array 参与 → extent 的单位是 **unsigned char（字节）**。
//     实测：float 数组 + extent.width=16 → 写了 16 个 float（= 64 字节）。
//     → 转换到驱动的 `WidthInBytes` 时要乘 array 的元素大小。
//
//   ⚠️ **3D 的 srcPos / dstPos 单位随参与者变**：
//     * 指针侧 → 单位是字节（元素 = unsigned char），且**驱动拒绝非零的
//       srcXInBytes / srcY**（实测 CUresult=1）→ 官方同样返回 1；
//     * array 侧 → 单位是**该 array 的元素**，要乘元素大小转成字节。
//     srcPos.z（深度方向）非零是**允许**的（实测返回 0）。
//
//   ⚠️ **3D 的 srcPtr.ysize → 驱动的 srcHeight**，规则实测：
//     * ysize == 0 且 depth == 1 → 合法（驱动文档：may be 0 if Depth==1）
//     * ysize == 0 且 depth > 1 → 官方 **12**（cudaErrorInvalidPitchValue）
//     * 0 < ysize < extent.height → 官方 **12**
//     * ysize >= extent.height → 合法
//     （xsize **完全被忽略**：0 / 256 / 999 都不影响结果。）
//
//   ⚠️ **3D 的字段互斥**（官方文档 cuda_runtime_api.h:5476）：
//     srcArray 与 srcPtr.ptr **不能同时非零** → 官方返回 1；
//     同时为 0（既没有 array 也没有指针）→ 也是 1。
//
//   ⚠️ **默认流语义（任务书 §3.4 / §4.1 第 2 条）**：实测结论是
//     **legacy 默认流**（不是 per-thread）。做法：在一个阻塞流上跑一个
//     「自旋内核」（带全局写副作用，否则驱动 JIT 会把纯计数循环优化掉），
//     再测 async 拷贝 + 事件同步的耗时：
//         自旋内核单独耗时            = 405.6 ms
//         stream = 0                  → 339.53 ms（被阻塞 → 串行）
//         stream = cudaStreamPerThread →   0.07 ms（不被阻塞）
//         stream = cudaStreamLegacy   → 338.85 ms（被阻塞）
//         普通阻塞流（对照）          →   0.06 ms
//     交叉验证：`cudaStreamBeginCapture(0)` → **900**
//     （cudaErrorStreamCaptureUnsupported，legacy 流不允许被捕获），
//     而 `cudaStreamBeginCapture(cudaStreamPerThread)` → 0（可捕获）。
//     → **本实现把 stream == 0 映射成 CU_STREAM_LEGACY(0x1)**。
//
//   ⚠️ **cudaMemcpy3DBatchAsync 的三条硬约束**（实测）：
//     * 流**不能**是默认流 / legacy 流 → 否则 **1**（官方文档亦然：
//       "Must not be default NULL stream"）。cudaStreamPerThread 可以。
//     * 顶层 flags 必须为 0 → 否则 **1**。
//     * numOps == 0 → **1**；opList == NULL → **1**。
//
//   ⚠️ **cudaMemcpy3DPeer**：`cudaMemcpy3DPeerParms` 里**没有 kind 字段**
//     → 两侧的内存类型只能**按指针推断**。官方文档也说 peer 拷贝要求
//     「源设备 / 目的设备」的上下文。
//     实测（本机只有 1 张卡，无法开 peer access）：
//       srcDevice = dstDevice = 0 → 官方返回 **1**
//       dstDevice = 7（不存在）  → 官方返回 **101**（cudaErrorInvalidDevice）
//
// ════════════════════════════════════════════════════════════════════════════
// 三、驱动 API 全部 dlsym（硬约束）
// ════════════════════════════════════════════════════════════════════════════
//
// 构建期**绝不**引用 cuMemcpy* —— 那会给产物新增 `NEEDED libcuda.so.1`
// → 违反 ADR-002「产物不得 NEEDED 任何可被替换的库」。
// → 运行时 dlopen("libcuda.so.1") + dlsym，进程内只解析一次
//   （与 src/kernels/gemm_launcher.cc、runtime_occupancy.cc 同一套做法）。
//
// ⚠️ **注释风格的一条硬约束（PM 已实测的坑）** ───────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义。它**不区分注释与代码** —— 注释里独占一行的
// 完整签名会被误判成「已实现的强定义」→ 弱符号兜底桩不再生成 →
// 产物里直接缺这个符号 → 框架链接期起不来。
// 所以本文件只用 // 行注释，且注释里绝不写「独占一行的完整签名」。
//
// ── 错误码映射 ─────────────────────────────────────────────────────────────
//
// 驱动的 CUresult 与 runtime 的 cudaError_t **不是一套码**，但**数值上**
// 这一族可能返回的那些是逐个相同的（实测：驱动 1 → 官方 1；驱动 400 → 官方
// 400；驱动 101 → 官方 101；驱动 0 → 官方 0）。
// → 下面用 static_assert 把这件事变成**编译期事实**（换 CUDA 版本时若数值
//   漂了，编译期就会报错，而不是运行时静默返回错码）。
//
// ⚠️ **两个 runtime 专属的错误码由我们自己产生**（驱动里没有对应物）：
//   12 = cudaErrorInvalidPitchValue  ← 3D 的 ysize 不合法
//   21 = cudaErrorInvalidMemcpyDirection ← kind 越界 / array 变体的 kind 不合法

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <dlfcn.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

#include "common/driver_init.h"
#include "common/last_error.h"
#include "libcudart/runtime/runtime_memcpy_2d3d.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

// ── 驱动 API 的函数指针类型（自己写，不依赖 cuda.h 的宏）──────────────────
//
// ⚠ cuda.h 里 cuMemcpy* 一批入口会被 __CUDA_API_PTSZ / __CUDA_API_PTDS
//    改名（per-thread default stream 编译开关）。我们**自己写类型 + 用字符串
//    dlsym**，就完全不受那些宏影响。
using DriverMemcpy2DFn = CUresult (*)(const CUDA_MEMCPY2D*);
using DriverMemcpy2DAsyncFn = CUresult (*)(const CUDA_MEMCPY2D*, CUstream);
using DriverMemcpy3DFn = CUresult (*)(const CUDA_MEMCPY3D*);
using DriverMemcpy3DAsyncFn = CUresult (*)(const CUDA_MEMCPY3D*, CUstream);
using DriverMemcpy3DPeerFn = CUresult (*)(const CUDA_MEMCPY3D_PEER*);
using DriverMemcpy3DPeerAsyncFn = CUresult (*)(const CUDA_MEMCPY3D_PEER*, CUstream);
using DriverBatchAsyncFn = CUresult (*)(size_t, CUDA_MEMCPY3D_BATCH_OP*, unsigned long long, CUstream);
using DriverPointerAttrFn = CUresult (*)(void*, CUpointer_attribute, CUdeviceptr);
using DriverPrimaryCtxRetainFn = CUresult (*)(CUcontext*, CUdevice);

// 驱动 API 的入口集合（全部 dlsym，构建期不链接）。
struct DriverMemcpyApi {
  DriverMemcpy2DFn memcpy2d = nullptr;
  DriverMemcpy2DAsyncFn memcpy2d_async = nullptr;
  DriverMemcpy3DFn memcpy3d = nullptr;
  DriverMemcpy3DAsyncFn memcpy3d_async = nullptr;
  DriverMemcpy3DPeerFn memcpy3d_peer = nullptr;
  DriverMemcpy3DPeerAsyncFn memcpy3d_peer_async = nullptr;
  DriverBatchAsyncFn memcpy3d_batch_async = nullptr;
  DriverPointerAttrFn pointer_get_attribute = nullptr;
  DriverPrimaryCtxRetainFn device_primary_ctx_retain = nullptr;
  bool ok = false;
};

// dlopen libcuda.so.1（进程内只做一次）。
//
// ⚠ RTLD_LOCAL：这一族不需要进全局作用域。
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
const DriverMemcpyApi& GetDriverApi() {
  static DriverMemcpyApi api;
  static std::once_flag once;
  std::call_once(once, []() {
    void* handle = DriverHandle();
    if (handle == nullptr) {
      return;
    }
    // ⚠ 一律用 *_v2：驱动同时导出 v1（unsigned int 字段）与 v2（size_t 字段），
    //   用错会静默读到错位的字段。
    api.memcpy2d = reinterpret_cast<DriverMemcpy2DFn>(dlsym(handle, "cuMemcpy2D_v2"));
    api.memcpy2d_async =
        reinterpret_cast<DriverMemcpy2DAsyncFn>(dlsym(handle, "cuMemcpy2DAsync_v2"));
    api.memcpy3d = reinterpret_cast<DriverMemcpy3DFn>(dlsym(handle, "cuMemcpy3D_v2"));
    api.memcpy3d_async =
        reinterpret_cast<DriverMemcpy3DAsyncFn>(dlsym(handle, "cuMemcpy3DAsync_v2"));
    api.memcpy3d_peer = reinterpret_cast<DriverMemcpy3DPeerFn>(dlsym(handle, "cuMemcpy3DPeer"));
    api.memcpy3d_peer_async =
        reinterpret_cast<DriverMemcpy3DPeerAsyncFn>(dlsym(handle, "cuMemcpy3DPeerAsync"));
    api.memcpy3d_batch_async = reinterpret_cast<DriverBatchAsyncFn>(
        dlsym(handle, "cuMemcpy3DBatchAsync_v2"));
    api.pointer_get_attribute = reinterpret_cast<DriverPointerAttrFn>(
        dlsym(handle, "cuPointerGetAttribute"));
    api.device_primary_ctx_retain = reinterpret_cast<DriverPrimaryCtxRetainFn>(
        dlsym(handle, "cuDevicePrimaryCtxRetain"));
    api.ok = api.memcpy2d != nullptr && api.memcpy2d_async != nullptr &&
             api.memcpy3d != nullptr && api.memcpy3d_async != nullptr &&
             api.memcpy3d_peer != nullptr && api.memcpy3d_peer_async != nullptr &&
             api.memcpy3d_batch_async != nullptr && api.pointer_get_attribute != nullptr &&
             api.device_primary_ctx_retain != nullptr;
  });
  return api;
}

// ── CUresult → cudaError_t ──────────────────────────────────────────────────
//
// 官方 runtime 内部就是「数值直接对应」（实测：这一族可能返回的 CUresult 与
// 对应的 cudaError_t **数值逐个相同**）→ 下面用 static_assert 把这件事变成
// **编译期事实**。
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
static_assert(static_cast<int>(CUDA_ERROR_INVALID_CONTEXT) ==
                  static_cast<int>(cudaErrorDeviceUninitialized),
              "CUDA_ERROR_INVALID_CONTEXT 必须与 cudaErrorDeviceUninitialized 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_HANDLE) ==
                  static_cast<int>(cudaErrorInvalidResourceHandle),
              "CUDA_ERROR_INVALID_HANDLE 必须与 cudaErrorInvalidResourceHandle 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_DEVICE) ==
                  static_cast<int>(cudaErrorInvalidDevice),
              "CUDA_ERROR_INVALID_DEVICE 必须与 cudaErrorInvalidDevice 同值");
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
// 布局钉死（换 CUDA 版本时若布局漂了，编译期就报错）
// ════════════════════════════════════════════════════════════════════════════

// runtime 的 cudaMemcpyKind 与驱动的「方向」不是一回事（驱动用 memorytype），
// 但 kind 的**取值**要与官方一致（实测：0=H2H … 4=Default）。
static_assert(static_cast<int>(cudaMemcpyHostToHost) == 0, "cudaMemcpyHostToHost 必须是 0");
static_assert(static_cast<int>(cudaMemcpyHostToDevice) == 1, "cudaMemcpyHostToDevice 必须是 1");
static_assert(static_cast<int>(cudaMemcpyDeviceToHost) == 2, "cudaMemcpyDeviceToHost 必须是 2");
static_assert(static_cast<int>(cudaMemcpyDeviceToDevice) == 3,
              "cudaMemcpyDeviceToDevice 必须是 3");
static_assert(static_cast<int>(cudaMemcpyDefault) == 4, "cudaMemcpyDefault 必须是 4");

// 3D 的批量操作数：runtime 的 cudaMemcpy3DOperand ↔ 驱动的 CUmemcpy3DOperand
// 是「同一个东西的两种口味」，布局逐字段相同（实测：gcc + offsetof）。
static_assert(sizeof(cudaMemcpy3DOperand) == sizeof(CUmemcpy3DOperand),
              "cudaMemcpy3DOperand 与 CUmemcpy3DOperand 必须同尺寸");
static_assert(offsetof(cudaMemcpy3DOperand, type) == offsetof(CUmemcpy3DOperand, type),
              "operand 的 type 偏移必须一致");
static_assert(offsetof(cudaMemcpy3DOperand, op) == offsetof(CUmemcpy3DOperand, op),
              "operand 的 union 偏移必须一致");
static_assert(sizeof(cudaMemcpy3DBatchOp) == sizeof(CUDA_MEMCPY3D_BATCH_OP),
              "cudaMemcpy3DBatchOp 与 CUDA_MEMCPY3D_BATCH_OP 必须同尺寸");
static_assert(offsetof(cudaMemcpy3DBatchOp, src) == offsetof(CUDA_MEMCPY3D_BATCH_OP, src),
              "batch op 的 src 偏移必须一致");
static_assert(offsetof(cudaMemcpy3DBatchOp, dst) == offsetof(CUDA_MEMCPY3D_BATCH_OP, dst),
              "batch op 的 dst 偏移必须一致");
static_assert(offsetof(cudaMemcpy3DBatchOp, extent) == offsetof(CUDA_MEMCPY3D_BATCH_OP, extent),
              "batch op 的 extent 偏移必须一致");
static_assert(offsetof(cudaMemcpy3DBatchOp, srcAccessOrder) ==
                  offsetof(CUDA_MEMCPY3D_BATCH_OP, srcAccessOrder),
              "batch op 的 srcAccessOrder 偏移必须一致");
static_assert(offsetof(cudaMemcpy3DBatchOp, flags) == offsetof(CUDA_MEMCPY3D_BATCH_OP, flags),
              "batch op 的 flags 偏移必须一致");
static_assert(sizeof(cudaExtent) == sizeof(CUextent3D), "cudaExtent 与 CUextent3D 必须同尺寸");
static_assert(sizeof(cudaOffset3D) == sizeof(CUoffset3D), "cudaOffset3D 与 CUoffset3D 必须同尺寸");
static_assert(sizeof(cudaMemLocation) == sizeof(CUmemLocation),
              "cudaMemLocation 与 CUmemLocation 必须同尺寸");
static_assert(static_cast<int>(cudaMemcpyOperandTypePointer) ==
                  static_cast<int>(CU_MEMCPY_OPERAND_TYPE_POINTER),
              "指针操作数的枚举值必须一致");
static_assert(static_cast<int>(cudaMemcpyOperandTypeArray) ==
                  static_cast<int>(CU_MEMCPY_OPERAND_TYPE_ARRAY),
              "array 操作数的枚举值必须一致");
static_assert(static_cast<int>(cudaMemcpySrcAccessOrderStream) ==
                  static_cast<int>(CU_MEMCPY_SRC_ACCESS_ORDER_STREAM),
              "srcAccessOrder=Stream 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemcpySrcAccessOrderDuringApiCall) ==
                  static_cast<int>(CU_MEMCPY_SRC_ACCESS_ORDER_DURING_API_CALL),
              "srcAccessOrder=DuringApiCall 的枚举值必须一致");
static_assert(static_cast<int>(cudaMemcpySrcAccessOrderAny) ==
                  static_cast<int>(CU_MEMCPY_SRC_ACCESS_ORDER_ANY),
              "srcAccessOrder=Any 的枚举值必须一致");

// ════════════════════════════════════════════════════════════════════════════
// 通用小工具
// ════════════════════════════════════════════════════════════════════════════

// runtime 的流句柄 → 驱动的流句柄。
//
// ⚠ **默认流的映射是实测出来的**（见文件头 §二）：runtime 的 stream == 0
//   （cudaStreamDefault）在**非 _ptsz 入口**里指的是 **legacy 默认流**
//   → 必须映射成 CU_STREAM_LEGACY(0x1)，不能直接传 0。
//   cudaStreamLegacy(0x1) → CU_STREAM_LEGACY(0x1)
//   cudaStreamPerThread(0x2) → CU_STREAM_PER_THREAD(0x2)
//   普通流句柄 → 原样（runtime 的 cudaStream_t 与驱动的 CUstream 是同一个类型）。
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

// 这个流是不是「legacy 流」（默认流或显式 legacy）？
//
// cudaMemcpy3DBatchAsync 明确要求「不能是默认 NULL 流」（实测：stream=0 → 1，
// cudaStreamLegacy → 1，cudaStreamPerThread → 0，普通流 → 0）。
bool IsLegacyStream(cudaStream_t stream) {
  return stream == nullptr || stream == reinterpret_cast<cudaStream_t>(CU_STREAM_LEGACY);
}

// 指针是不是「设备指针」？
//
// 驱动的 cuPointerGetAttribute(CU_POINTER_ATTRIBUTE_MEMORY_TYPE)：
//   设备指针 → 0 且 memoryType = 2（DEVICE）
//   宿主指针 → 1（INVALID_VALUE），出参**不被写**
//   NULL     → 1
bool IsDevicePointer(const void* pointer) {
  const DriverMemcpyApi& api = GetDriverApi();
  if (!api.ok || pointer == nullptr) {
    return false;
  }
  int memory_type = 0;
  const CUresult result = api.pointer_get_attribute(
      &memory_type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
      reinterpret_cast<CUdeviceptr>(const_cast<void*>(pointer)));
  if (result != CUDA_SUCCESS) {
    return false;
  }
  return memory_type == static_cast<int>(CU_MEMORYTYPE_DEVICE) ||
         memory_type == static_cast<int>(CU_MEMORYTYPE_UNIFIED);
}

// kind → 两侧的内存类型。
//
// ⚠ kind == cudaMemcpyDefault 时**两侧各自按指针推断**（官方实测：四种组合
//   都返回 0）。
enum class MemSide { kHost, kDevice };

// 返回 false 表示 kind 越界（→ cudaErrorInvalidMemcpyDirection）。
bool KindToSides(cudaMemcpyKind kind, const void* src, const void* dst, MemSide* src_side,
                 MemSide* dst_side) {
  switch (kind) {
    case cudaMemcpyHostToHost:
      *src_side = MemSide::kHost;
      *dst_side = MemSide::kHost;
      return true;
    case cudaMemcpyHostToDevice:
      *src_side = MemSide::kHost;
      *dst_side = MemSide::kDevice;
      return true;
    case cudaMemcpyDeviceToHost:
      *src_side = MemSide::kDevice;
      *dst_side = MemSide::kHost;
      return true;
    case cudaMemcpyDeviceToDevice:
      *src_side = MemSide::kDevice;
      *dst_side = MemSide::kDevice;
      return true;
    case cudaMemcpyDefault:
      *src_side = IsDevicePointer(src) ? MemSide::kDevice : MemSide::kHost;
      *dst_side = IsDevicePointer(dst) ? MemSide::kDevice : MemSide::kHost;
      return true;
    default:
      return false;
  }
}

// ── array 的元素大小（字节）─────────────────────────────────────────────────
//
// 3D 的 extent / pos 在有 array 参与时以「array 元素」为单位 → 转成驱动的
// `WidthInBytes` / `srcXInBytes` 时要乘元素大小。
//
// ⚠ **怎么拿元素大小**：驱动只给 `CUarray_format` + NumChannels（要一张
//   格式 → 字节数的表）；runtime 的 `cudaArrayGetInfo` 直接给
//   `cudaChannelFormatDesc{x,y,z,w,f}` → 元素位数 = x*y*z*w → 更直接。
//   → 用**转发层**问官方那一份（ResolveAs，**不计入**转发层的调用计数）。
//
//   ⚠ 官方那一份 `cudaArrayGetInfo` 是 runtime 的内部 API 之外的公开查询，
//     它不产生 sticky error（实测：成功查询后 peek == 0）。
size_t ArrayElementSize(cudaArray_t array, bool* ok) {
  *ok = false;
  using OfficialArrayGetInfoFn = cudaError_t (*)(cudaChannelFormatDesc*, cudaExtent*,
                                                 unsigned int*, cudaArray_t);
  static OfficialArrayGetInfoFn fn =
      ::opencuda::forward::ResolveAs<OfficialArrayGetInfoFn>("cudaArrayGetInfo", "libcudart");
  if (fn == nullptr) {
    return 0;
  }
  cudaChannelFormatDesc desc = {};
  cudaExtent extent = {};
  unsigned int flags = 0;
  if (fn(&desc, &extent, &flags, array) != cudaSuccess) {
    return 0;
  }
  const unsigned long long bits = static_cast<unsigned long long>(desc.x == 0 ? 1 : desc.x) *
                                 static_cast<unsigned long long>(desc.y == 0 ? 1 : desc.y) *
                                 static_cast<unsigned long long>(desc.z == 0 ? 1 : desc.z) *
                                 static_cast<unsigned long long>(desc.w == 0 ? 1 : desc.w);
  if (bits == 0 || (bits % 8) != 0) {
    return 0;
  }
  *ok = true;
  return static_cast<size_t>(bits / 8);
}

// ── 2D 的 pitch 检查（官方实测：12 = cudaErrorInvalidPitchValue）──────────
//
// 官方实测（CUDA 13.0）：
//   dpitch < width → 12 ；spitch < width → 12
//   但 width == 0 或 height == 0（空拷贝）→ 0（不检查）
//   dpitch == 0 && spitch == 0（width > 0）→ 12
//
// ⚠ 官方**不是**把驱动的 INVALID_VALUE(1) 转成 12 —— 它自己先查 pitch
//   （实测：官方给 12，而驱动对同样的输入给 1）。
bool PitchIsValid(size_t width, size_t height, size_t dst_pitch, size_t src_pitch) {
  if (width == 0 || height == 0) {
    return true;
  }
  return dst_pitch >= width && src_pitch >= width;
}

// ── array 句柄为 NULL 的错误码 ─────────────────────────────────────────────
//
// 官方实测（CUDA 13.0）：
//   cudaMemcpy2DToArray      dst == NULL → 400（cudaErrorInvalidResourceHandle）
//   cudaMemcpy2DFromArray    src == NULL → 400
//   cudaMemcpy2DArrayToArray src == NULL → 400
//   cudaMemcpy2DArrayToArray dst == NULL → **1**（不对称！实测如此）
//
// ⚠ 校验顺序（SA-0044 实测，ISSUE-0002；明细见 docs/reports/surface/SA-0044.md）：
//   这两个 NULL 检查**都排在 kind 之后**（ToArray/FromArray 还排在 pitch 之后）：
//   「array NULL + kind 非法」官方给 kind 的码（21），**不是** 400。
//   唯一的例外是零维度：width==0 或 height==0 → 官方直接 0（连 NULL/kind 都不查，
//   SA-0044 实测）—— 本实现已按 SA-0051 补上这条早退（ISSUE-0004）。
constexpr cudaError_t kNullArrayHandle = cudaErrorInvalidResourceHandle;

// ── 观测钩子的计数 ──────────────────────────────────────────────────────────
std::atomic<uint64_t>& LocalCallCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

// ════════════════════════════════════════════════════════════════════════════
// 2D 拷贝的实现
// ════════════════════════════════════════════════════════════════════════════

// 构造 2D 的驱动参数。
//
// ⚠ **两侧的内存类型是「独立」决定的**：array 侧恒为 ARRAY，
//   指针侧按 kind（Default 则按指针推断）。
struct Copy2DPlan {
  CUmemorytype src_type = CU_MEMORYTYPE_HOST;
  CUmemorytype dst_type = CU_MEMORYTYPE_HOST;
  const void* src_host = nullptr;
  void* dst_host = nullptr;
  CUdeviceptr src_device = 0;
  CUdeviceptr dst_device = 0;
  CUarray src_array = nullptr;
  CUarray dst_array = nullptr;
  size_t src_pitch = 0;
  size_t dst_pitch = 0;
  size_t src_x_bytes = 0;
  size_t dst_x_bytes = 0;
  size_t src_y = 0;
  size_t dst_y = 0;
  size_t width_bytes = 0;
  size_t height = 0;
};

// 2D 拷贝的统一入口（同步 / 异步、指针 / array 变体都走这里）。
//
// side 的语义：
//   src_is_array / dst_is_array —— 那一侧是不是 array
//   array_kind_side              —— 「array 所在的那一侧」必须是 device
//     （ToArray → 目的侧；FromArray → 源侧；ArrayToArray → 两侧）
cudaError_t RunMemcpy2D(const Copy2DPlan& plan, cudaStream_t stream, bool async) {
  const DriverMemcpyApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  CUDA_MEMCPY2D copy = {};
  copy.srcXInBytes = plan.src_x_bytes;
  copy.srcY = plan.src_y;
  copy.srcMemoryType = plan.src_type;
  copy.srcHost = plan.src_host;
  copy.srcDevice = plan.src_device;
  copy.srcArray = plan.src_array;
  copy.srcPitch = plan.src_pitch;
  copy.dstXInBytes = plan.dst_x_bytes;
  copy.dstY = plan.dst_y;
  copy.dstMemoryType = plan.dst_type;
  copy.dstHost = plan.dst_host;
  copy.dstDevice = plan.dst_device;
  copy.dstArray = plan.dst_array;
  copy.dstPitch = plan.dst_pitch;
  copy.WidthInBytes = plan.width_bytes;
  copy.Height = plan.height;
  if (async) {
    return ToCudaError(api.memcpy2d_async(&copy, TranslateStream(stream)));
  }
  return ToCudaError(api.memcpy2d(&copy));
}

// ════════════════════════════════════════════════════════════════════════════
// 3D 拷贝的实现
// ════════════════════════════════════════════════════════════════════════════

// 3D 的一侧的参数。
struct Side3D {
  bool is_array = false;
  CUarray array = nullptr;
  CUmemorytype type = CU_MEMORYTYPE_HOST;
  const void* host = nullptr;
  CUdeviceptr device = 0;
  size_t pitch = 0;
  size_t height = 0;
  size_t x_bytes = 0;
  size_t y = 0;
  size_t z = 0;
};

// 从 runtime 的 cudaMemcpy3DParms 抽出「一侧」。
//
// ⚠ **array 的元素单位换算**：有 array 参与时，extent / pos 的单位是那个
//   array 的元素 → x_bytes = pos.x × 元素大小；width_bytes = extent.width ×
//   元素大小。
// ⚠ **指针侧的 pos**：单位是字节（元素 = unsigned char）→ 直接用 pos.x；
//   但**驱动会拒绝非零的 srcXInBytes / srcY**（实测 CUresult=1），
//   官方同样返回 1 → 直接透传即可（行为一致）。
Side3D BuildSide3D(const cudaArray_t array, const cudaPitchedPtr& pitched, const cudaPos& pos,
                   MemSide kind_side, bool is_array_side, size_t element_size,
                   size_t* width_bytes) {
  Side3D side;
  side.is_array = is_array_side;
  side.array = is_array_side ? reinterpret_cast<CUarray>(array) : nullptr;
  side.z = pos.z;
  if (is_array_side) {
    side.type = CU_MEMORYTYPE_ARRAY;
    side.pitch = 0;
    side.height = 0;
    side.x_bytes = pos.x * element_size;
    side.y = pos.y;
    *width_bytes *= element_size;
    return side;
  }
  side.type = (kind_side == MemSide::kDevice) ? CU_MEMORYTYPE_DEVICE : CU_MEMORYTYPE_HOST;
  side.host = pitched.ptr;
  side.device = reinterpret_cast<CUdeviceptr>(pitched.ptr);
  side.pitch = pitched.pitch;
  side.height = pitched.ysize;
  side.x_bytes = pos.x;
  side.y = pos.y;
  return side;
}

// 3D 拷贝的统一入口。
cudaError_t RunMemcpy3D(const cudaMemcpy3DParms* params, cudaStream_t stream, bool async) {
  const DriverMemcpyApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (params == nullptr) {
    // 官方实测：cudaMemcpy3D(NULL) → 1
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }

  // ── kind ──────────────────────────────────────────────────────────────────
  const bool src_is_array = params->srcArray != nullptr;
  const bool dst_is_array = params->dstArray != nullptr;
  MemSide src_side = MemSide::kHost;
  MemSide dst_side = MemSide::kHost;
  if (!KindToSides(params->kind, params->srcPtr.ptr, params->dstPtr.ptr, &src_side,
                    &dst_side)) {
    // 官方实测：kind 越界 → 21
    OC_RETURN_ERR(cudaErrorInvalidMemcpyDirection);
  }
  if (src_is_array) {
    src_side = MemSide::kDevice;
  }
  if (dst_is_array) {
    dst_side = MemSide::kDevice;
  }

  // ── 字段互斥（官方文档 cuda_runtime_api.h:5476） ─────────────────────────
  if (src_is_array == (params->srcPtr.ptr != nullptr)) {
    // 既没有 array 也没有指针，或两者都有 → 官方返回 1
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (dst_is_array == (params->dstPtr.ptr != nullptr)) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }

  // ── array 的元素大小 ─────────────────────────────────────────────────────
  size_t element_size = 1;
  if (src_is_array || dst_is_array) {
    bool ok = false;
    size_t size = 0;
    if (src_is_array) {
      size = ArrayElementSize(params->srcArray, &ok);
    } else {
      size = ArrayElementSize(params->dstArray, &ok);
    }
    if (!ok) {
      OC_RETURN_ERR(cudaErrorInvalidValue);
    }
    element_size = size;
    if (src_is_array && dst_is_array) {
      // 两个 array 的元素大小必须一致（官方文档；实测不同 → 1）
      bool dst_ok = false;
      const size_t dst_size = ArrayElementSize(params->dstArray, &dst_ok);
      if (!dst_ok || dst_size != element_size) {
        OC_RETURN_ERR(cudaErrorInvalidValue);
      }
    }
  }

  // ── ysize → srcHeight 的合法性（官方实测） ───────────────────────────────
  //   * ysize == 0 且 depth == 1 → 合法
  //   * ysize == 0 且 depth > 1  → 12
  //   * 0 < ysize < extent.height → 12
  if (!src_is_array) {
    const size_t ysize = params->srcPtr.ysize;
    if ((params->extent.depth > 1 && ysize == 0) ||
        (ysize != 0 && ysize < params->extent.height)) {
      OC_RETURN_ERR(cudaErrorInvalidPitchValue);
    }
  }
  if (!dst_is_array) {
    const size_t ysize = params->dstPtr.ysize;
    if ((params->extent.depth > 1 && ysize == 0) ||
        (ysize != 0 && ysize < params->extent.height)) {
      OC_RETURN_ERR(cudaErrorInvalidPitchValue);
    }
  }

  // ── 组装 ─────────────────────────────────────────────────────────────────
  size_t width_bytes = params->extent.width;
  Side3D src = BuildSide3D(params->srcArray, params->srcPtr, params->srcPos, src_side,
                            src_is_array, element_size, &width_bytes);
  size_t dst_width_bytes = width_bytes;
  Side3D dst = BuildSide3D(params->dstArray, params->dstPtr, params->dstPos, dst_side,
                            dst_is_array, element_size, &dst_width_bytes);

  CUDA_MEMCPY3D copy = {};
  copy.srcXInBytes = src.x_bytes;
  copy.srcY = src.y;
  copy.srcZ = src.z;
  copy.srcLOD = 0;
  copy.srcMemoryType = src.type;
  copy.srcHost = (src.type == CU_MEMORYTYPE_HOST) ? src.host : nullptr;
  copy.srcDevice = (src.type == CU_MEMORYTYPE_DEVICE) ? src.device : 0;
  copy.srcArray = src.array;
  copy.reserved0 = nullptr;
  copy.srcPitch = src.pitch;
  copy.srcHeight = src.height;
  copy.dstXInBytes = dst.x_bytes;
  copy.dstY = dst.y;
  copy.dstZ = dst.z;
  copy.dstLOD = 0;
  copy.dstMemoryType = dst.type;
  copy.dstHost = (dst.type == CU_MEMORYTYPE_HOST) ? const_cast<void*>(dst.host) : nullptr;
  copy.dstDevice = (dst.type == CU_MEMORYTYPE_DEVICE) ? dst.device : 0;
  copy.dstArray = dst.array;
  copy.reserved1 = nullptr;
  copy.dstPitch = dst.pitch;
  copy.dstHeight = dst.height;
  copy.WidthInBytes = dst_width_bytes;
  copy.Height = params->extent.height;
  copy.Depth = params->extent.depth;

  if (async) {
    return ToCudaError(api.memcpy3d_async(&copy, TranslateStream(stream)));
  }
  return ToCudaError(api.memcpy3d(&copy));
}

// ════════════════════════════════════════════════════════════════════════════
// 3D peer 拷贝的实现
// ════════════════════════════════════════════════════════════════════════════

// peer 拷贝：cudaMemcpy3DPeerParms 里**没有 kind** → 两侧按指针推断。
cudaError_t RunMemcpy3DPeer(const cudaMemcpy3DPeerParms* params, cudaStream_t stream,
                             bool async) {
  const DriverMemcpyApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (params == nullptr) {
    // 官方实测：cudaMemcpy3DPeer(NULL) → 1
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }

  const bool src_is_array = params->srcArray != nullptr;
  const bool dst_is_array = params->dstArray != nullptr;
  if (src_is_array == (params->srcPtr.ptr != nullptr)) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (dst_is_array == (params->dstPtr.ptr != nullptr)) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }

  // ⚠ **peer 拷贝的指针必须是设备内存**（官方实测，CUDA 13.0）：
  //   源是**宿主**指针、目的是设备指针、srcDevice == dstDevice == 0
  //     → 官方返回 **1**（cudaErrorInvalidValue）
  //   源与目的**都是设备**指针、srcDevice == dstDevice == 0
  //     → 官方返回 **0**（成功）
  //   （对照：1D 的 cudaMemcpyPeer 在同设备时返回 0 —— 3D peer 更严。）
  //   → 官方在 peer 路径上**自己先查**指针的内存类型，不合就回 1，
  //     **不是**驱动的 INVALID_VALUE（驱动对同样的输入回 0）。
  //
  // ⚠ **顺序**：设备编号的校验**在**指针校验**之前**（官方实测：dstDevice=7
  //   且源是宿主指针 → 官方给 101（设备无效），不是 1）。
  //   → 先 retain primary context（顺带校验设备编号），再查指针。

  // ── 两侧的 device 的 primary context ─────────────────────────────────────
  // 驱动侧要的是 **context**，runtime 侧给的是 **device 编号** → 要换算。
  // 运行时用的就是每个 device 的 primary context → cuDevicePrimaryCtxRetain。
  //   实测：device 7（不存在）→ 驱动 101 → 官方 101（cudaErrorInvalidDevice）。
  CUcontext src_context = nullptr;
  CUcontext dst_context = nullptr;
  CUresult retain = api.device_primary_ctx_retain(&src_context, params->srcDevice);
  if (retain != CUDA_SUCCESS) {
    return ToCudaError(retain);
  }
  retain = api.device_primary_ctx_retain(&dst_context, params->dstDevice);
  if (retain != CUDA_SUCCESS) {
    return ToCudaError(retain);
  }

  if (!src_is_array && !IsDevicePointer(params->srcPtr.ptr)) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (!dst_is_array && !IsDevicePointer(params->dstPtr.ptr)) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }

  // ── 元素大小（array 参与时） ─────────────────────────────────────────────
  size_t element_size = 1;
  if (src_is_array || dst_is_array) {
    bool ok = false;
    size_t size = 0;
    if (src_is_array) {
      size = ArrayElementSize(params->srcArray, &ok);
    } else {
      size = ArrayElementSize(params->dstArray, &ok);
    }
    if (!ok) {
      OC_RETURN_ERR(cudaErrorInvalidValue);
    }
    element_size = size;
  }

  // ── 组装 ─────────────────────────────────────────────────────────────────
  const MemSide src_side =
      src_is_array ? MemSide::kDevice
                   : (IsDevicePointer(params->srcPtr.ptr) ? MemSide::kDevice : MemSide::kHost);
  const MemSide dst_side =
      dst_is_array ? MemSide::kDevice
                   : (IsDevicePointer(params->dstPtr.ptr) ? MemSide::kDevice : MemSide::kHost);

  size_t width_bytes = params->extent.width * element_size;
  CUDA_MEMCPY3D_PEER copy = {};
  copy.srcXInBytes = params->srcPos.x * (src_is_array ? element_size : 1);
  copy.srcY = params->srcPos.y;
  copy.srcZ = params->srcPos.z;
  copy.srcLOD = 0;
  copy.srcMemoryType =
      src_is_array ? CU_MEMORYTYPE_ARRAY
                   : (src_side == MemSide::kDevice ? CU_MEMORYTYPE_DEVICE : CU_MEMORYTYPE_HOST);
  copy.srcHost = (copy.srcMemoryType == CU_MEMORYTYPE_HOST) ? params->srcPtr.ptr : nullptr;
  copy.srcDevice = (copy.srcMemoryType == CU_MEMORYTYPE_DEVICE)
                       ? reinterpret_cast<CUdeviceptr>(params->srcPtr.ptr)
                       : 0;
  copy.srcArray = src_is_array ? reinterpret_cast<CUarray>(params->srcArray) : nullptr;
  copy.srcContext = src_context;
  copy.srcPitch = src_is_array ? 0 : params->srcPtr.pitch;
  copy.srcHeight = src_is_array ? 0 : params->srcPtr.ysize;
  copy.dstXInBytes = params->dstPos.x * (dst_is_array ? element_size : 1);
  copy.dstY = params->dstPos.y;
  copy.dstZ = params->dstPos.z;
  copy.dstLOD = 0;
  copy.dstMemoryType =
      dst_is_array ? CU_MEMORYTYPE_ARRAY
                   : (dst_side == MemSide::kDevice ? CU_MEMORYTYPE_DEVICE : CU_MEMORYTYPE_HOST);
  copy.dstHost = (copy.dstMemoryType == CU_MEMORYTYPE_HOST)
                      ? const_cast<void*>(params->dstPtr.ptr)
                      : nullptr;
  copy.dstDevice = (copy.dstMemoryType == CU_MEMORYTYPE_DEVICE)
                       ? reinterpret_cast<CUdeviceptr>(params->dstPtr.ptr)
                       : 0;
  copy.dstArray = dst_is_array ? reinterpret_cast<CUarray>(params->dstArray) : nullptr;
  copy.dstContext = dst_context;
  copy.dstPitch = dst_is_array ? 0 : params->dstPtr.pitch;
  copy.dstHeight = dst_is_array ? 0 : params->dstPtr.ysize;
  copy.WidthInBytes = width_bytes;
  copy.Height = params->extent.height;
  copy.Depth = params->extent.depth;

  if (async) {
    return ToCudaError(api.memcpy3d_peer_async(&copy, TranslateStream(stream)));
  }
  return ToCudaError(api.memcpy3d_peer(&copy));
}

}  // namespace

namespace opencuda {
namespace cudart {

uint64_t Memcpy2D3DLocalCallCount() {
  return LocalCallCounter().load(std::memory_order_relaxed);
}

}  // namespace cudart
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// 12 个公开入口
// ════════════════════════════════════════════════════════════════════════════

// ── cudaMemcpy2D ────────────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:6041）：拷贝一个 height 行 × width 字节的矩阵。
// width / height 的单位是**字节 / 行**（实测）。
//
// ⚠ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cudaError_t cudaMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind) {
  OPENCUDA_RECORD_LOCAL(cudaMemcpy2D);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  MemSide src_side = MemSide::kHost;
  MemSide dst_side = MemSide::kHost;
  if (!KindToSides(kind, src, dst, &src_side, &dst_side)) {
    OC_RETURN_ERR(cudaErrorInvalidMemcpyDirection);
  }
  if (!PitchIsValid(width, height, dpitch, spitch)) {
    OC_RETURN_ERR(cudaErrorInvalidPitchValue);
  }
  Copy2DPlan plan;
  plan.src_type = (src_side == MemSide::kDevice) ? CU_MEMORYTYPE_DEVICE : CU_MEMORYTYPE_HOST;
  plan.dst_type = (dst_side == MemSide::kDevice) ? CU_MEMORYTYPE_DEVICE : CU_MEMORYTYPE_HOST;
  plan.src_host = (plan.src_type == CU_MEMORYTYPE_HOST) ? src : nullptr;
  plan.dst_host = (plan.dst_type == CU_MEMORYTYPE_HOST) ? dst : nullptr;
  plan.src_device = (plan.src_type == CU_MEMORYTYPE_DEVICE)
                        ? reinterpret_cast<CUdeviceptr>(const_cast<void*>(src))
                        : 0;
  plan.dst_device = (plan.dst_type == CU_MEMORYTYPE_DEVICE)
                        ? reinterpret_cast<CUdeviceptr>(dst)
                        : 0;
  plan.src_pitch = spitch;
  plan.dst_pitch = dpitch;
  plan.width_bytes = width;
  plan.height = height;
  return RunMemcpy2D(plan, nullptr, /*async=*/false);
}

// ── cudaMemcpy2DAsync ───────────────────────────────────────────────────────
//
// ⚠ **默认流的语义是 legacy**（实测，见文件头 §二）→ TranslateStream 把
//   stream == 0 映射成 CU_STREAM_LEGACY。
extern "C" cudaError_t cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind, cudaStream_t stream) {
  OPENCUDA_RECORD_LOCAL(cudaMemcpy2DAsync);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  MemSide src_side = MemSide::kHost;
  MemSide dst_side = MemSide::kHost;
  if (!KindToSides(kind, src, dst, &src_side, &dst_side)) {
    OC_RETURN_ERR(cudaErrorInvalidMemcpyDirection);
  }
  if (!PitchIsValid(width, height, dpitch, spitch)) {
    OC_RETURN_ERR(cudaErrorInvalidPitchValue);
  }
  Copy2DPlan plan;
  plan.src_type = (src_side == MemSide::kDevice) ? CU_MEMORYTYPE_DEVICE : CU_MEMORYTYPE_HOST;
  plan.dst_type = (dst_side == MemSide::kDevice) ? CU_MEMORYTYPE_DEVICE : CU_MEMORYTYPE_HOST;
  plan.src_host = (plan.src_type == CU_MEMORYTYPE_HOST) ? src : nullptr;
  plan.dst_host = (plan.dst_type == CU_MEMORYTYPE_HOST) ? dst : nullptr;
  plan.src_device = (plan.src_type == CU_MEMORYTYPE_DEVICE)
                        ? reinterpret_cast<CUdeviceptr>(const_cast<void*>(src))
                        : 0;
  plan.dst_device = (plan.dst_type == CU_MEMORYTYPE_DEVICE)
                        ? reinterpret_cast<CUdeviceptr>(dst)
                        : 0;
  plan.src_pitch = spitch;
  plan.dst_pitch = dpitch;
  plan.width_bytes = width;
  plan.height = height;
  return RunMemcpy2D(plan, stream, /*async=*/true);
}

// ── cudaMemcpy2DFromArray ───────────────────────────────────────────────────
//
// 源是 **array**（设备内存）→ kind 必须让「源」是 device（D2H / D2D / Default），
// 否则官方返回 21（实测）。
//
// ⚠ width / wOffset 的单位是**字节**（官方文档 "columns in bytes"，实测一致）。
extern "C" cudaError_t cudaMemcpy2DFromArray(void* dst, size_t dpitch, cudaArray_const_t src, size_t wOffset, size_t hOffset, size_t width, size_t height, enum cudaMemcpyKind kind) {
  OPENCUDA_RECORD_LOCAL(cudaMemcpy2DFromArray);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // 零维度静默 no-op（ISSUE-0004 / SA-0051 实测）：width==0 或 height==0 →
  // 官方直接 0，**连 pitch / kind / array 句柄都不查**（与 1D 族 count==0
  // 早退同构，SA-0040 实测）。位置：一切校验之前。
  if (width == 0 || height == 0) {
    return cudaSuccess;
  }
  // ⚠ 校验顺序（SA-0044 实测，ISSUE-0002）：官方的顺序是
  //   **pitch → kind → array 句柄**。两个参数同时非法时，第一个查到的说了算：
  //     dpitch<width + kind 非法 + array NULL → 官方 12（不是 400/21）；
  //     kind 非法 + array NULL（pitch 合法）  → 官方 21（不是 400）；
  //     kind 合法   + array NULL              → 官方 400。
  //   实测明细见 docs/reports/surface/SA-0044.md。
  if (width != 0 && height != 0 && dpitch < width) {
    // 官方实测：cudaMemcpy2DFromArray dpitch < width → 12
    OC_RETURN_ERR(cudaErrorInvalidPitchValue);
  }
  if (kind != cudaMemcpyDefault && kind != cudaMemcpyDeviceToHost &&
      kind != cudaMemcpyDeviceToDevice) {
    // 官方实测：cudaMemcpy2DFromArray kind=H2D → 21
    OC_RETURN_ERR(cudaErrorInvalidMemcpyDirection);
  }
  if (src == nullptr) {
    // 官方实测：cudaMemcpy2DFromArray src=NULL → 400
    OC_RETURN_ERR(kNullArrayHandle);
  }
  MemSide src_side = MemSide::kDevice;
  MemSide dst_side = MemSide::kHost;
  if (kind == cudaMemcpyDefault) {
    dst_side = IsDevicePointer(dst) ? MemSide::kDevice : MemSide::kHost;
  } else if (kind == cudaMemcpyDeviceToHost) {
    dst_side = MemSide::kHost;
  } else {
    dst_side = MemSide::kDevice;
  }
  Copy2DPlan plan;
  plan.src_type = CU_MEMORYTYPE_ARRAY;
  plan.src_array = reinterpret_cast<CUarray>(const_cast<cudaArray_t>(src));
  plan.src_pitch = 0;
  plan.src_x_bytes = wOffset;
  plan.src_y = hOffset;
  plan.dst_type = (dst_side == MemSide::kDevice) ? CU_MEMORYTYPE_DEVICE : CU_MEMORYTYPE_HOST;
  plan.dst_host = (plan.dst_type == CU_MEMORYTYPE_HOST) ? dst : nullptr;
  plan.dst_device = (plan.dst_type == CU_MEMORYTYPE_DEVICE)
                        ? reinterpret_cast<CUdeviceptr>(dst)
                        : 0;
  plan.dst_pitch = dpitch;
  plan.width_bytes = width;
  plan.height = height;
  (void)src_side;
  return RunMemcpy2D(plan, nullptr, /*async=*/false);
}

// ── cudaMemcpy2DFromArrayAsync ──────────────────────────────────────────────
extern "C" cudaError_t cudaMemcpy2DFromArrayAsync(void* dst, size_t dpitch, cudaArray_const_t src, size_t wOffset, size_t hOffset, size_t width, size_t height, enum cudaMemcpyKind kind, cudaStream_t stream) {
  OPENCUDA_RECORD_LOCAL(cudaMemcpy2DFromArrayAsync);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // 零维度静默 no-op（ISSUE-0004 / SA-0051 实测）：width==0 或 height==0 →
  // 官方直接 0，**连 pitch / kind / array 句柄都不查**（同 cudaMemcpy2DFromArray）。
  if (width == 0 || height == 0) {
    return cudaSuccess;
  }
  // ⚠ 校验顺序同 cudaMemcpy2DFromArray（SA-0044 实测）：pitch → kind → array 句柄。
  if (width != 0 && height != 0 && dpitch < width) {
    OC_RETURN_ERR(cudaErrorInvalidPitchValue);
  }
  if (kind != cudaMemcpyDefault && kind != cudaMemcpyDeviceToHost &&
      kind != cudaMemcpyDeviceToDevice) {
    OC_RETURN_ERR(cudaErrorInvalidMemcpyDirection);
  }
  if (src == nullptr) {
    OC_RETURN_ERR(kNullArrayHandle);
  }
  MemSide dst_side = MemSide::kHost;
  if (kind == cudaMemcpyDefault) {
    dst_side = IsDevicePointer(dst) ? MemSide::kDevice : MemSide::kHost;
  } else if (kind == cudaMemcpyDeviceToDevice) {
    dst_side = MemSide::kDevice;
  }
  Copy2DPlan plan;
  plan.src_type = CU_MEMORYTYPE_ARRAY;
  plan.src_array = reinterpret_cast<CUarray>(const_cast<cudaArray_t>(src));
  plan.src_pitch = 0;
  plan.src_x_bytes = wOffset;
  plan.src_y = hOffset;
  plan.dst_type = (dst_side == MemSide::kDevice) ? CU_MEMORYTYPE_DEVICE : CU_MEMORYTYPE_HOST;
  plan.dst_host = (plan.dst_type == CU_MEMORYTYPE_HOST) ? dst : nullptr;
  plan.dst_device = (plan.dst_type == CU_MEMORYTYPE_DEVICE)
                        ? reinterpret_cast<CUdeviceptr>(dst)
                        : 0;
  plan.dst_pitch = dpitch;
  plan.width_bytes = width;
  plan.height = height;
  return RunMemcpy2D(plan, stream, /*async=*/true);
}

// ── cudaMemcpy2DToArray ─────────────────────────────────────────────────────
//
// 目的侧是 **array** → kind 必须让「目的」是 device（H2D / D2D / Default）。
extern "C" cudaError_t cudaMemcpy2DToArray(cudaArray_t dst, size_t wOffset, size_t hOffset, const void* src, size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind) {
  OPENCUDA_RECORD_LOCAL(cudaMemcpy2DToArray);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // 零维度静默 no-op（ISSUE-0004 / SA-0051 实测）：width==0 或 height==0 →
  // 官方直接 0，**连 pitch / kind / array 句柄都不查**（与 1D 族 count==0
  // 早退同构，SA-0040 实测）。位置：一切校验之前。
  if (width == 0 || height == 0) {
    return cudaSuccess;
  }
  // ⚠ 校验顺序（SA-0044 实测，ISSUE-0002）：官方的顺序是
  //   **pitch → kind → array 句柄**（同 cudaMemcpy2DFromArray）。
  if (width != 0 && height != 0 && spitch < width) {
    // 官方实测：cudaMemcpy2DToArray spitch < width → 12
    OC_RETURN_ERR(cudaErrorInvalidPitchValue);
  }
  if (kind != cudaMemcpyDefault && kind != cudaMemcpyHostToDevice &&
      kind != cudaMemcpyDeviceToDevice) {
    // 官方实测：cudaMemcpy2DToArray kind=H2H / D2H → 21
    OC_RETURN_ERR(cudaErrorInvalidMemcpyDirection);
  }
  if (dst == nullptr) {
    // 官方实测：cudaMemcpy2DToArray dst=NULL → 400
    OC_RETURN_ERR(kNullArrayHandle);
  }
  MemSide src_side = MemSide::kHost;
  if (kind == cudaMemcpyDefault) {
    src_side = IsDevicePointer(src) ? MemSide::kDevice : MemSide::kHost;
  } else if (kind == cudaMemcpyDeviceToDevice) {
    src_side = MemSide::kDevice;
  }
  Copy2DPlan plan;
  plan.src_type = (src_side == MemSide::kDevice) ? CU_MEMORYTYPE_DEVICE : CU_MEMORYTYPE_HOST;
  plan.src_host = (plan.src_type == CU_MEMORYTYPE_HOST) ? src : nullptr;
  plan.src_device = (plan.src_type == CU_MEMORYTYPE_DEVICE)
                        ? reinterpret_cast<CUdeviceptr>(const_cast<void*>(src))
                        : 0;
  plan.src_pitch = spitch;
  plan.dst_type = CU_MEMORYTYPE_ARRAY;
  plan.dst_array = reinterpret_cast<CUarray>(dst);
  plan.dst_pitch = 0;
  plan.dst_x_bytes = wOffset;
  plan.dst_y = hOffset;
  plan.width_bytes = width;
  plan.height = height;
  return RunMemcpy2D(plan, nullptr, /*async=*/false);
}

// ── cudaMemcpy2DToArrayAsync ────────────────────────────────────────────────
extern "C" cudaError_t cudaMemcpy2DToArrayAsync(cudaArray_t dst, size_t wOffset, size_t hOffset, const void* src, size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind, cudaStream_t stream) {
  OPENCUDA_RECORD_LOCAL(cudaMemcpy2DToArrayAsync);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // 零维度静默 no-op（ISSUE-0004 / SA-0051 实测）：width==0 或 height==0 →
  // 官方直接 0，**连 pitch / kind / array 句柄都不查**（同 cudaMemcpy2DToArray）。
  if (width == 0 || height == 0) {
    return cudaSuccess;
  }
  // ⚠ 校验顺序同 cudaMemcpy2DToArray（SA-0044 实测）：pitch → kind → array 句柄。
  if (width != 0 && height != 0 && spitch < width) {
    OC_RETURN_ERR(cudaErrorInvalidPitchValue);
  }
  if (kind != cudaMemcpyDefault && kind != cudaMemcpyHostToDevice &&
      kind != cudaMemcpyDeviceToDevice) {
    OC_RETURN_ERR(cudaErrorInvalidMemcpyDirection);
  }
  if (dst == nullptr) {
    OC_RETURN_ERR(kNullArrayHandle);
  }
  MemSide src_side = MemSide::kHost;
  if (kind == cudaMemcpyDefault) {
    src_side = IsDevicePointer(src) ? MemSide::kDevice : MemSide::kHost;
  } else if (kind == cudaMemcpyDeviceToDevice) {
    src_side = MemSide::kDevice;
  }
  Copy2DPlan plan;
  plan.src_type = (src_side == MemSide::kDevice) ? CU_MEMORYTYPE_DEVICE : CU_MEMORYTYPE_HOST;
  plan.src_host = (plan.src_type == CU_MEMORYTYPE_HOST) ? src : nullptr;
  plan.src_device = (plan.src_type == CU_MEMORYTYPE_DEVICE)
                        ? reinterpret_cast<CUdeviceptr>(const_cast<void*>(src))
                        : 0;
  plan.src_pitch = spitch;
  plan.dst_type = CU_MEMORYTYPE_ARRAY;
  plan.dst_array = reinterpret_cast<CUarray>(dst);
  plan.dst_pitch = 0;
  plan.dst_x_bytes = wOffset;
  plan.dst_y = hOffset;
  plan.width_bytes = width;
  plan.height = height;
  return RunMemcpy2D(plan, stream, /*async=*/true);
}

// ── cudaMemcpy2DArrayToArray ────────────────────────────────────────────────
//
// 两边都是 array → kind 只接受 D2D / Default（实测 H2H → 21）。
extern "C" cudaError_t cudaMemcpy2DArrayToArray(cudaArray_t dst, size_t wOffsetDst, size_t hOffsetDst, cudaArray_const_t src, size_t wOffsetSrc, size_t hOffsetSrc, size_t width, size_t height, enum cudaMemcpyKind kind) {
  OPENCUDA_RECORD_LOCAL(cudaMemcpy2DArrayToArray);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // 零维度静默 no-op（ISSUE-0004 / SA-0051 实测）：width==0 或 height==0 →
  // 官方直接 0，**连 kind / 句柄都不查**（本符号没有 pitch 参数；与 1D 族
  // count==0 早退同构，SA-0040 实测）。位置：一切校验之前。
  if (width == 0 || height == 0) {
    return cudaSuccess;
  }
  // ⚠ 校验顺序（SA-0044 实测，ISSUE-0002）：官方的顺序是
  //   **kind → src 句柄 → dst 句柄**（本符号没有 pitch 参数）。
  //   两侧都 NULL + kind 非法 → 官方 21；两侧都 NULL + kind 合法 → 官方 400
  //   （src 在 dst 之前）；单独 dst=NULL（kind 合法）→ 官方 1（与 src 不对称）。
  //   实测明细见 docs/reports/surface/SA-0044.md。
  if (kind != cudaMemcpyDefault && kind != cudaMemcpyDeviceToDevice) {
    // 官方实测：cudaMemcpy2DArrayToArray kind=H2H → 21
    OC_RETURN_ERR(cudaErrorInvalidMemcpyDirection);
  }
  if (src == nullptr) {
    // 官方实测：cudaMemcpy2DArrayToArray src=NULL → 400
    OC_RETURN_ERR(kNullArrayHandle);
  }
  if (dst == nullptr) {
    // 官方实测：cudaMemcpy2DArrayToArray dst=NULL → 1（与上面不对称！）
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  Copy2DPlan plan;
  plan.src_type = CU_MEMORYTYPE_ARRAY;
  plan.src_array = reinterpret_cast<CUarray>(const_cast<cudaArray_t>(src));
  plan.src_pitch = 0;
  plan.src_x_bytes = wOffsetSrc;
  plan.src_y = hOffsetSrc;
  plan.dst_type = CU_MEMORYTYPE_ARRAY;
  plan.dst_array = reinterpret_cast<CUarray>(dst);
  plan.dst_pitch = 0;
  plan.dst_x_bytes = wOffsetDst;
  plan.dst_y = hOffsetDst;
  plan.width_bytes = width;
  plan.height = height;
  return RunMemcpy2D(plan, nullptr, /*async=*/false);
}

// ── cudaMemcpy3D ────────────────────────────────────────────────────────────
extern "C" cudaError_t cudaMemcpy3D(const struct cudaMemcpy3DParms* p) {
  OPENCUDA_RECORD_LOCAL(cudaMemcpy3D);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);
  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return RunMemcpy3D(p, nullptr, /*async=*/false);
}

// ── cudaMemcpy3DAsync ───────────────────────────────────────────────────────
extern "C" cudaError_t cudaMemcpy3DAsync(const struct cudaMemcpy3DParms* p, cudaStream_t stream) {
  OPENCUDA_RECORD_LOCAL(cudaMemcpy3DAsync);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);
  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return RunMemcpy3D(p, stream, /*async=*/true);
}

// ── cudaMemcpy3DPeer ────────────────────────────────────────────────────────
extern "C" cudaError_t cudaMemcpy3DPeer(const struct cudaMemcpy3DPeerParms* p) {
  OPENCUDA_RECORD_LOCAL(cudaMemcpy3DPeer);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);
  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return RunMemcpy3DPeer(p, nullptr, /*async=*/false);
}

// ── cudaMemcpy3DPeerAsync ───────────────────────────────────────────────────
extern "C" cudaError_t cudaMemcpy3DPeerAsync(const struct cudaMemcpy3DPeerParms* p, cudaStream_t stream) {
  OPENCUDA_RECORD_LOCAL(cudaMemcpy3DPeerAsync);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);
  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return RunMemcpy3DPeer(p, stream, /*async=*/true);
}

// ── cudaMemcpy3DBatchAsync ──────────────────────────────────────────────────
//
// ⚠ **三条硬约束**（实测 + 官方文档）：
//   * 流不能是默认流 / legacy 流 → 否则 1（官方文档："Must not be default
//     NULL stream"；cudaStreamPerThread 可以）。
//   * 顶层 flags 必须为 0 → 否则 1。
//   * numOps == 0 → 1；opList == NULL → 1。
//
// ⚠ 操作数列表的布局：runtime 的 cudaMemcpy3DBatchOp 与驱动的
//   CUDA_MEMCPY3D_BATCH_OP **逐字段同布局**（上面用 static_assert 钉死）。
extern "C" cudaError_t cudaMemcpy3DBatchAsync(size_t numOps, struct cudaMemcpy3DBatchOp* opList, unsigned long long flags, cudaStream_t stream) {
  OPENCUDA_RECORD_LOCAL(cudaMemcpy3DBatchAsync);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverMemcpyApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (flags != 0) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (numOps == 0 || opList == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  if (IsLegacyStream(stream)) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }

  // 逐个转换操作数（布局相同，只有指针 / array 句柄要换类型）。
  std::vector<CUDA_MEMCPY3D_BATCH_OP> converted(numOps);
  for (size_t i = 0; i < numOps; ++i) {
    const cudaMemcpy3DBatchOp& source = opList[i];
    CUDA_MEMCPY3D_BATCH_OP& target = converted[i];
    target.src.type = static_cast<CUmemcpy3DOperandType>(source.src.type);
    target.dst.type = static_cast<CUmemcpy3DOperandType>(source.dst.type);
    if (source.src.type == cudaMemcpyOperandTypeArray) {
      target.src.op.array.array = reinterpret_cast<CUarray>(source.src.op.array.array);
      target.src.op.array.offset.x = source.src.op.array.offset.x;
      target.src.op.array.offset.y = source.src.op.array.offset.y;
      target.src.op.array.offset.z = source.src.op.array.offset.z;
    } else {
      target.src.op.ptr.ptr = reinterpret_cast<CUdeviceptr>(source.src.op.ptr.ptr);
      target.src.op.ptr.rowLength = source.src.op.ptr.rowLength;
      target.src.op.ptr.layerHeight = source.src.op.ptr.layerHeight;
      target.src.op.ptr.locHint.type =
          static_cast<CUmemLocationType>(source.src.op.ptr.locHint.type);
      target.src.op.ptr.locHint.id = source.src.op.ptr.locHint.id;
    }
    if (source.dst.type == cudaMemcpyOperandTypeArray) {
      target.dst.op.array.array = reinterpret_cast<CUarray>(source.dst.op.array.array);
      target.dst.op.array.offset.x = source.dst.op.array.offset.x;
      target.dst.op.array.offset.y = source.dst.op.array.offset.y;
      target.dst.op.array.offset.z = source.dst.op.array.offset.z;
    } else {
      target.dst.op.ptr.ptr = reinterpret_cast<CUdeviceptr>(source.dst.op.ptr.ptr);
      target.dst.op.ptr.rowLength = source.dst.op.ptr.rowLength;
      target.dst.op.ptr.layerHeight = source.dst.op.ptr.layerHeight;
      target.dst.op.ptr.locHint.type =
          static_cast<CUmemLocationType>(source.dst.op.ptr.locHint.type);
      target.dst.op.ptr.locHint.id = source.dst.op.ptr.locHint.id;
    }
    target.extent.width = source.extent.width;
    target.extent.height = source.extent.height;
    target.extent.depth = source.extent.depth;
    target.srcAccessOrder =
        static_cast<CUmemcpySrcAccessOrder>(source.srcAccessOrder);
    target.flags = source.flags;
  }
  return ToCudaError(
      api.memcpy3d_batch_async(numOps, converted.data(), flags, TranslateStream(stream)));
}

// ── 观测钩子（只读计数，不改行为） ──────────────────────────────────────────
//
// 单元测试用它证明「走的是本地路径（驱动 API）」而不是「转发给官方」——
// 这两条路径的返回值与数值完全一样，光看结果无法区分。
extern "C" unsigned long long opencuda_cudart_memcpy_local_count(void) {
  return ::opencuda::cudart::Memcpy2D3DLocalCallCount();
}
