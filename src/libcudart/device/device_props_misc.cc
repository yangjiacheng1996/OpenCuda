// OpenCuda · libcudart · device · 零散设备能力（SA-0047 · 阶段 2 批次 E3m）
//
// 任务：T-m7-device-props-misc-and-symbol-lookup · SA-0047
//
// 11 个符号：**9 个自研（驱动直通）+ 2 个显式转发**。
// 设计依据、枚举对照、映射表、已知限制都写在 device_props_misc.h 的头部注释里；
// 这里只讲**实现**与**实测事实**。
//
// ════════════════════════════════════════════════════════════════════════════
// 一、官方行为实测（2026-12-05 · CUDA 13.0 · RTX 4070 Laptop sm_89 · 单卡 · WSL2）
// ════════════════════════════════════════════════════════════════════════════
//
// 用独立探针（dlopen 官方改名副本 libcudart.so.13.real + dlopen 驱动对照）实测，
// **每个场景独立进程**（AGENTS.md §9.2.1 第 2 条）。探针不是仓库代码。
// 完整数据表见 docs/reports/surface/SA-0047.md。
//
// ── 1.1 校验顺序（**每个符号都测了「两个参数同时非法」**，本项目已因校验顺序
//         错过 4 次 —— 这次逐个钉死）────────────────────────────────────────
//
//   cudaDeviceGetTexture1DLinearMaxWidth:
//     ① maxWidth==NULL            → 1     （**先于** desc 与 device）
//     ② desc==NULL                → 1     （**先于** device：dev99+nulldesc → 1）
//     ③ desc 非法                 → 20    （**先于** device：dev99+baddesc → 20）
//     ④ device 非法               → 101
//   cudaDeviceGetGraphMemAttribute / cudaDeviceSetGraphMemAttribute:
//     ① device 非法               → 101   （**先于** attr 与 value：
//                                           dev99+attr99+NULL → 101）
//     ② value==NULL 或 attr 越界  → 1
//   cudaDeviceGraphMemTrim:        device 非法 → 101（0 / 99 / -1 / INT_MIN 实测）
//   cudaDeviceGetHostAtomicCapabilities:
//     ① 指针 NULL / count==0 / count>13 → 1（**先于** device：
//                                             dev99+capsNULL → 1、dev99+cnt0 → 1）
//     ② device 非法               → 101
//   cudaDeviceGetNvSciSyncAttributes:
//     ① attrList==NULL            → 400   （**先于** device：NULL+dev99 → 400）
//     ② device 非法               → 101   （**先于** flags：dev99+flags99 → 101）
//     ③ flags 非 {1,2,3}          → 1
//     ④ flags ∈ {1,2,3}           → 801   （本机无 NvSci 栈 → NotSupported）
//   cudaDeviceFlushGPUDirectRDMAWrites:
//     scope 非 {100,200} 或 target 非 0 → 1；target=0 且 scope∈{100,200} → 801
//     （本机无 GPUDirect RDMA → NotSupported）
//   cudaDeviceRegisterAsyncNotification:
//     callback==NULL → 1（**先于** device：dev99+cbNULL → 1）；device 非法 → 101
//     ⚠ **出参 callback==NULL → 官方段错误**（实测 EXIT=139；驱动同样段错误）
//   cudaGetSymbolAddress / cudaGetSymbolSize: 一律 13（InvalidSymbol），
//     出参**不写**；symbol=NULL / 0x1234 / 普通主机变量地址都安全回 13，**不崩**。
//
// ── 1.2 写-读回语义（graph mem，任务书 §七.4）───────────────────────────────
//   设 4096：attr 0/1/2/3 **全部 rc=1**（runtime 与驱动一致）；
//   设 0   ：attr 0/2（CURRENT，只读）→ 1；attr 1/3（HIGH 水位）→ **0**。
//   → 「HIGH 水位只能清零、CURRENT 只读」这条规则**由驱动自己执行** →
//     我们直接透传，不自己判（少一层可能出错的复刻）。
//   读回：4 个 attr 在本机全为 0（没有 graph 用过显存）；Get 与驱动逐个相等。
//
// ── 1.3 A 组数值一致（任务书 §七.3）──────────────────────────────────────────
//   纹理宽度：见 §一.4 与下面的「normalized kind 错位表」。
//   图显存属性：attr 0..3 读回值 runtime == 驱动（都是 0）。
//   原子能力位图：13 个 op 逐个查，**bitmap diffs = 0 / 13**（本机全 0）。
//
// ── 1.4 ⚠️ kind ≥ 4 的「规范化 / 块压缩」格式表 —— **PM 决策 (b)：按实测复制** ──
//   完整扫描（kind **0..40**（枚举真实上界 31，多扫 9 个确认边界）× bits
//   **0..64 逐个整数**（不采样）× **全部 16 种**通道掩码）实测：
//   kind 4..30 的**每个** kind 恰好只接受**一格**，且**与 kind 名字完全对得上**
//   （X1→1 通道、X2→2、X4→4、BC4→1、BC5→2、BC6H→3、BC7→4、NV12→3）。
//   kind=3（None）与 kind≥31（含 UnsignedNormalized1010102）**一格都不接受**。
//
//   ⚠️ **更正**：我早先的报告把这张表说成「与公开文档矛盾 / 官方内部表下标错位」
//   —— **那是错的**，错因是**我把 `cudaChannelFormatKind` 的枚举名记错了**。
//   照 driver_types.h:1129-1163 原文重排后没有错位。详见报告 §八。
//
//   **为什么仍然照抄这张表**（PM 决策 (b)，2026-12-05）：
//     ① 本项目的契约是**行为兼容**（AGENTS.md §9.2「错误码要求完全一致」、
//        §5.4「差分测试逼近官方行为」）；
//     ② **净室（§7.2）禁的是复制实现，不是复制可观测行为**；
//     ③ 项目是**版本锁定**的（CUDA 13.0）；
//     ④ 不照抄会在差分里留不一致。
//   ⚠️ 更正后**理由①里的「疑似官方 bug」不成立** —— 这张表就是官方文档描述的
//      行为本身，我们照抄的是**正确行为**。PM 的决策 (b) 因此**更加成立**。
//
//   表 = `kNormalizedKindCells`（.cc 里，27 行）。每行的 `fmt`/`nch` 都**逐格
//   实测**过：喂给驱动后返回的宽度与官方**27/27 相同**。
//
// ════════════════════════════════════════════════════════════════════════════
// 二、⚠️ 任务书 §二.2 的 B 组前提**实测不成立**（本 Agent 独立复核的结论）
// ════════════════════════════════════════════════════════════════════════════
//
// 任务书说 flush / register / unregister 这三个「驱动没导出」。**实测**
// （`nm -D /usr/lib/wsl/lib/libcuda.so.1`）：
//
//     cuDeviceFlushGPUDirectRDMAWrites        <MISSING>   ← 名字不对！
//     cuFlushGPUDirectRDMAWrites              0x...  T    ← **有**（少一个 Device）
//     cuDeviceRegisterAsyncNotification       0x...  T    ← **有**（同名）
//     cuDeviceUnregisterAsyncNotification     0x...  T    ← **有**（同名）
//
// 而且**语义对等**（逐错误码对照，报告 §四）：
//   * flush：10/10 同码（含非法 target / 非法 scope）；枚举值两侧逐值相同；
//   * async 注册/注销：5/5 同码；**且两侧共用同一张登记表** ——
//     「驱动注册 → 官方注销」回 0、「官方注册 → 驱动注销」回 0（双向验证）；
//   * 出参 NULL 时**两侧都段错误**（EXIT=139，各自独立进程实测）→ 透传即等价。
// → 这三个**改成自研（驱动直通）**。详见报告 §三。
//
// 只有 cudaGetSymbol{Address,Size} 维持「显式转发」：驱动侧**确实没有**等价物
// （`cuModuleGetGlobal` 要「模块句柄 + 符号名」，而 runtime 只给一个**地址**；
//  公开 API 里没有「地址 → 名字」的反查）→ 理由见这两个函数的头注释。
//
// ════════════════════════════════════════════════════════════════════════════
// 三、实现要点
// ════════════════════════════════════════════════════════════════════════════
//
//   * 驱动符号全部 dlsym，缓存一次（构建期不链接 libcuda.so.1，ADR-002）；
//   * 每个入口先 `EnsureDriverInitialized()`（ISSUE-0001）；
//   * CUresult → cudaError_t 用 switch 显式列常用码，其余**原样转**
//     （两套枚举数值刻意对齐；关键几个用 static_assert 钉成编译期事实）；
//   * 只有两处**必须自己判**（驱动判不出来）：
//       ① texture 的 desc 校验（驱动没有 desc 概念）；
//       ② atomic 的 `count > 13`（驱动接受 14，runtime 拒绝 → 实测 DIFF）。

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
#include "libcudart/device/device_props_misc.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

// ── 驱动 API 的函数指针类型（自己写，不依赖 cuda.h 的宏）──────────────────
using CuGetTexture1DLinearMaxWidthFn =
    CUresult (*)(size_t*, CUarray_format, unsigned, CUdevice);
using CuGetGraphMemAttributeFn = CUresult (*)(CUdevice, CUgraphMem_attribute, void*);
using CuSetGraphMemAttributeFn = CUresult (*)(CUdevice, CUgraphMem_attribute, void*);
using CuGraphMemTrimFn = CUresult (*)(CUdevice);
using CuGetHostAtomicCapabilitiesFn =
    CUresult (*)(unsigned int*, const CUatomicOperation*, unsigned, CUdevice);
using CuGetNvSciSyncAttributesFn = CUresult (*)(void*, CUdevice, int);
using CuFlushGPUDirectRDMAWritesFn =
    CUresult (*)(CUflushGPUDirectRDMAWritesTarget, CUflushGPUDirectRDMAWritesScope);
using CuRegisterAsyncNotificationFn =
    CUresult (*)(CUdevice, CUasyncCallback, void*, CUasyncCallbackHandle*);
using CuUnregisterAsyncNotificationFn = CUresult (*)(CUdevice, CUasyncCallbackHandle);

// 驱动 API 的入口集合（全部 dlsym，构建期不链接）。
struct DriverMiscApi {
  CuGetTexture1DLinearMaxWidthFn texture_max_width = nullptr;
  CuGetGraphMemAttributeFn graph_mem_get = nullptr;
  CuSetGraphMemAttributeFn graph_mem_set = nullptr;
  CuGraphMemTrimFn graph_mem_trim = nullptr;
  CuGetHostAtomicCapabilitiesFn host_atomic_caps = nullptr;
  CuGetNvSciSyncAttributesFn nvsci_attrs = nullptr;
  CuFlushGPUDirectRDMAWritesFn flush_rdma = nullptr;
  CuRegisterAsyncNotificationFn register_async = nullptr;
  CuUnregisterAsyncNotificationFn unregister_async = nullptr;
};

// dlopen libcuda.so.1（进程内只做一次）。⚠ 用**库名**不是绝对路径（AGENTS.md §8.2）。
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
// ⚠ **不因某个符号缺失就整体失败**：11 个符号各自只用自己那一个驱动入口，
//   某一个 dlsym 失败只影响它自己（返回 cudaErrorSymbolNotFound 会让**所有**
//   符号一起挂，掩盖真实原因）。每个入口自己判空。
const DriverMiscApi& GetDriverMiscApi() {
  static DriverMiscApi api;
  static std::once_flag once;
  std::call_once(once, []() {
    void* handle = DriverHandle();
    if (handle == nullptr) {
      return;
    }
    api.texture_max_width = reinterpret_cast<CuGetTexture1DLinearMaxWidthFn>(
        dlsym(handle, "cuDeviceGetTexture1DLinearMaxWidth"));
    api.graph_mem_get = reinterpret_cast<CuGetGraphMemAttributeFn>(
        dlsym(handle, "cuDeviceGetGraphMemAttribute"));
    api.graph_mem_set = reinterpret_cast<CuSetGraphMemAttributeFn>(
        dlsym(handle, "cuDeviceSetGraphMemAttribute"));
    api.graph_mem_trim =
        reinterpret_cast<CuGraphMemTrimFn>(dlsym(handle, "cuDeviceGraphMemTrim"));
    api.host_atomic_caps = reinterpret_cast<CuGetHostAtomicCapabilitiesFn>(
        dlsym(handle, "cuDeviceGetHostAtomicCapabilities"));
    api.nvsci_attrs = reinterpret_cast<CuGetNvSciSyncAttributesFn>(
        dlsym(handle, "cuDeviceGetNvSciSyncAttributes"));
    // ⚠ 注意名字：驱动侧**没有** "Device" —— 是 cuFlushGPUDirectRDMAWrites。
    //   任务书 §八.1 写的是 cuDeviceFlushGPUDirectRDMAWrites（实测 <MISSING>）。
    api.flush_rdma = reinterpret_cast<CuFlushGPUDirectRDMAWritesFn>(
        dlsym(handle, "cuFlushGPUDirectRDMAWrites"));
    api.register_async = reinterpret_cast<CuRegisterAsyncNotificationFn>(
        dlsym(handle, "cuDeviceRegisterAsyncNotification"));
    api.unregister_async = reinterpret_cast<CuUnregisterAsyncNotificationFn>(
        dlsym(handle, "cuDeviceUnregisterAsyncNotification"));
  });
  return api;
}

// ── CUresult → cudaError_t ──────────────────────────────────────────────────
//
// 驱动的 CUresult 与 runtime 的 cudaError_t 数值上逐个对齐（本批实测同值的：
// 0 / 1 / 3 / 101 / 400 / 801）。下面用 static_assert 把关键的几个钉成
// **编译期事实**（换 CUDA 版本时若漂了，编译期报错，而不是运行时静默返回错码）。
static_assert(static_cast<int>(CUDA_SUCCESS) == static_cast<int>(cudaSuccess),
              "CUDA_SUCCESS 必须与 cudaSuccess 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_VALUE) ==
                  static_cast<int>(cudaErrorInvalidValue),
              "CUDA_ERROR_INVALID_VALUE 必须与 cudaErrorInvalidValue 同值");
static_assert(static_cast<int>(CUDA_ERROR_NOT_INITIALIZED) ==
                  static_cast<int>(cudaErrorInitializationError),
              "CUDA_ERROR_NOT_INITIALIZED 必须与 cudaErrorInitializationError 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_DEVICE) ==
                  static_cast<int>(cudaErrorInvalidDevice),
              "CUDA_ERROR_INVALID_DEVICE 必须与 cudaErrorInvalidDevice 同值");
// ⚠ **没有**给 CUDA_ERROR_INVALID_CONTEXT 钉断言：runtime 侧 201 叫
//   `cudaErrorDeviceUninitialized`（不是 "InvalidContext"）—— 数值巧合相同但
//   **名字不同**，钉成 static_assert 会误导后人以为两边一一对应。
//   这一支走下面的 default（原样转数值），结果相同。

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
      case CUDA_ERROR_NOT_INITIALIZED:
        return cudaErrorInitializationError;
      case CUDA_ERROR_INVALID_DEVICE:
        return cudaErrorInvalidDevice;
      default:
        // 其余码：两套枚举数值刻意对齐 → 原样转（与本批实测一致）。
        return static_cast<cudaError_t>(static_cast<int>(result));
    }
  }();
  ::opencuda::error::SetThreadLastError(oc_mapped_);
  return oc_mapped_;
}

// ── 设备号类型 ──────────────────────────────────────────────────────────────
// runtime 用 int，驱动用 CUdevice（也是 int）→ 同类型。
static_assert(std::is_same<int, CUdevice>::value, "CUdevice 必须就是 int");

// ── cudaChannelFormatDesc 的 ABI 守卫（抄自 CUDA 13.0 头文件 + 编译器实测）──
// 与 array_object.cc / runtime_channel_desc.cc 同一组断言（三处独立核对）。
static_assert(sizeof(cudaChannelFormatDesc) == 20, "cudaChannelFormatDesc 必须 20 字节");
static_assert(offsetof(cudaChannelFormatDesc, x) == 0, "x 必须在偏移 0");
static_assert(offsetof(cudaChannelFormatDesc, y) == 4, "y 必须在偏移 4");
static_assert(offsetof(cudaChannelFormatDesc, z) == 8, "z 必须在偏移 8");
static_assert(offsetof(cudaChannelFormatDesc, w) == 12, "w 必须在偏移 12");
static_assert(offsetof(cudaChannelFormatDesc, f) == 16, "f 必须在偏移 16");

// ── kind ≥ 4 的「规范化 / 块压缩」格式表 —— **PM 决策 (b)：按实测复制** ──────
//
// ⚠️⚠️ **重要更正（2026-12-05，本 Agent 复核）**：我早先的报告说这张表
// 「与公开文档矛盾 / 是官方内部表的下标错位」—— **那是错的**，错因是
// **我把 `cudaChannelFormatKind` 的枚举名记错了**（凭印象排的名）。
// 照 driver_types.h:1129-1163 的**原文**重排后：
//
//     4  NV12                       5  UnsignedNormalized8X1    6  UnsignedNormalized8X2
//     7  UnsignedNormalized8X4      8  UnsignedNormalized16X1   9  UnsignedNormalized16X2
//     10 UnsignedNormalized16X4     11 SignedNormalized8X1      12 SignedNormalized8X2
//     13 SignedNormalized8X4        14 SignedNormalized16X1     15 SignedNormalized16X2
//     16 SignedNormalized16X4       17 UnsignedBlockCompressed1（BC1）  …  30 BC7SRGB
//     31 UnsignedNormalized1010102
//
// → **kind 4..30 与名字完全对得上，没有错位**：X1→1 通道、X2→2 通道、X4→4 通道、
//   BC4→1 通道、BC5→2 通道、BC6H→3 通道、BC7→4 通道、NV12→3 通道（YUV 平面）。
//   **唯一的真异常是 kind=31**（名字说 4 通道，官方却**一格都不接受**；
//   驱动侧 `U1010102 + nch=4` 是有的 → 官方这张表大概停在 30，差一项）。
//
// **为什么仍然照抄这张表**（PM 决策 (b) 的理由，更正后**依然成立且更强**）：
//   ① 本项目的契约是**行为兼容**（AGENTS.md §9.2「错误码要求完全一致」、
//      §5.4「差分测试逼近官方行为」）；
//   ② **净室（§7.2）禁的是复制实现，不是复制可观测行为**；
//   ③ 项目是**版本锁定**的（CUDA 13.0）；
//   ④ 不照抄会在差分里留不一致。
//   ⚠️ 但**理由①里的「疑似官方 bug」这一条已经不成立** —— 这张表就是官方文档
//      描述的行为本身。我们照抄的是**正确行为**，不是 bug。
//
// **表的来源**：完整扫描（kind **0..40**（枚举真实上界是 31，多扫 9 个确认边界）
// × bits **0..64 逐个整数**（不采样）× **全部 16 种**通道掩码）→ 官方回 0 的格
// **全部**列出。见 docs/reports/surface/SA-0047.md §八。
// kind=3（None）与 kind≥31 **一格都不接受**。
//
// **`fmt` / `nch` 两列不是猜的，是「该 kind 对应的 CU_AD_FORMAT 及其天然通道数」**，
// 且**逐格实测**过：把 (fmt, nch) 喂给驱动 `cuDeviceGetTexture1DLinearMaxWidth`，
// 返回的宽度与官方**逐格相同**（27/27）。所以这不再是「标定」，而是
// 「官方 runtime 就是这么做映射的」这一事实的直接复刻。
struct NormalizedKindCell {
  int kind;               // cudaChannelFormatKind 的数值（4..30）
  int bits;               // 每个非零通道的位数（= 该格式的位宽）
  unsigned mask;          // 哪些通道非零：bit0=x bit1=y bit2=z bit3=w
  CUarray_format fmt;     // 该 kind 对应的 CU_AD_FORMAT
  unsigned num_channels;  // 该格式的天然通道数
};

// 顺序按 kind 升序；**每行就是官方接受的唯一一格**（扫描结果，非推导）。
const NormalizedKindCell kNormalizedKindCells[] = {
    {4, 8, 0x07, CU_AD_FORMAT_NV12, 3},                 // NV12（YUV 平面 → 3 通道）
    {5, 8, 0x01, CU_AD_FORMAT_UNORM_INT8X1, 1},         // UnsignedNormalized8X1
    {6, 8, 0x03, CU_AD_FORMAT_UNORM_INT8X2, 2},         // UnsignedNormalized8X2
    {7, 8, 0x0f, CU_AD_FORMAT_UNORM_INT8X4, 4},         // UnsignedNormalized8X4
    {8, 16, 0x01, CU_AD_FORMAT_UNORM_INT16X1, 1},       // UnsignedNormalized16X1
    {9, 16, 0x03, CU_AD_FORMAT_UNORM_INT16X2, 2},       // UnsignedNormalized16X2
    {10, 16, 0x0f, CU_AD_FORMAT_UNORM_INT16X4, 4},      // UnsignedNormalized16X4
    {11, 8, 0x01, CU_AD_FORMAT_SNORM_INT8X1, 1},        // SignedNormalized8X1
    {12, 8, 0x03, CU_AD_FORMAT_SNORM_INT8X2, 2},        // SignedNormalized8X2
    {13, 8, 0x0f, CU_AD_FORMAT_SNORM_INT8X4, 4},        // SignedNormalized8X4
    {14, 16, 0x01, CU_AD_FORMAT_SNORM_INT16X1, 1},      // SignedNormalized16X1
    {15, 16, 0x03, CU_AD_FORMAT_SNORM_INT16X2, 2},      // SignedNormalized16X2
    {16, 16, 0x0f, CU_AD_FORMAT_SNORM_INT16X4, 4},      // SignedNormalized16X4
    {17, 8, 0x0f, CU_AD_FORMAT_BC1_UNORM, 4},           // UnsignedBlockCompressed1
    {18, 8, 0x0f, CU_AD_FORMAT_BC1_UNORM_SRGB, 4},      // UnsignedBlockCompressed1SRGB
    {19, 8, 0x0f, CU_AD_FORMAT_BC2_UNORM, 4},           // UnsignedBlockCompressed2
    {20, 8, 0x0f, CU_AD_FORMAT_BC2_UNORM_SRGB, 4},      // UnsignedBlockCompressed2SRGB
    {21, 8, 0x0f, CU_AD_FORMAT_BC3_UNORM, 4},           // UnsignedBlockCompressed3
    {22, 8, 0x0f, CU_AD_FORMAT_BC3_UNORM_SRGB, 4},      // UnsignedBlockCompressed3SRGB
    {23, 8, 0x01, CU_AD_FORMAT_BC4_UNORM, 1},           // UnsignedBlockCompressed4
    {24, 8, 0x01, CU_AD_FORMAT_BC4_SNORM, 1},           // SignedBlockCompressed4
    {25, 8, 0x03, CU_AD_FORMAT_BC5_UNORM, 2},           // UnsignedBlockCompressed5
    {26, 8, 0x03, CU_AD_FORMAT_BC5_SNORM, 2},           // SignedBlockCompressed5
    {27, 16, 0x07, CU_AD_FORMAT_BC6H_UF16, 3},          // UnsignedBlockCompressed6H
    {28, 16, 0x07, CU_AD_FORMAT_BC6H_SF16, 3},          // SignedBlockCompressed6H
    {29, 8, 0x0f, CU_AD_FORMAT_BC7_UNORM, 4},           // UnsignedBlockCompressed7
    {30, 8, 0x0f, CU_AD_FORMAT_BC7_UNORM_SRGB, 4},      // UnsignedBlockCompressed7SRGB
    // ⚠️ **没有 31**：kind=31（UnsignedNormalized1010102）官方**一格都不接受**
    //    （实测；驱动侧 U1010102+nch=4 是有的）→ 落到下面的 return false。
};

// ── cudaDeviceGetTexture1DLinearMaxWidth 的 desc → (format, numChannels) ────
//
// 返回 false = desc 非法（官方回 20 = cudaErrorInvalidChannelDescriptor）。
// **不**在这里回错误码 —— 让调用方决定。
//
// 分三支：
//   * kind ∈ {0,1,2}（Signed / Unsigned / Float）—— 按公开文档映射；
//   * kind ∈ {4..30}（NV12 / Normalized / 块压缩）—— 查上面那张表；
//   * kind == 3（None）与 kind ≥ 31 —— 一律 false（官方实测一格都不接受）。
bool MapChannelDescToDriver(const cudaChannelFormatDesc& desc, CUarray_format* format,
                            unsigned* num_channels) {
  // ① 数非零通道；非零通道必须构成前缀（x 起、连续）。
  //    实测：{8,0,0,8} → 20、{0,8,0,0} → 20（对**所有** kind 都成立）。
  const int bits[4] = {desc.x, desc.y, desc.z, desc.w};
  int count = 0;
  bool seen_zero = false;
  for (int i = 0; i < 4; ++i) {
    if (bits[i] == 0) {
      seen_zero = true;
    } else if (seen_zero) {
      return false;
    } else {
      ++count;
    }
  }
  if (count < 1 || count > 4) {
    return false;
  }
  // ② 存在的通道位数必须全相等，且必须为正。
  const int first = bits[0];
  if (first <= 0) {
    return false;
  }
  for (int i = 1; i < count; ++i) {
    if (bits[i] != first) {
      return false;
    }
  }

  const int kind = static_cast<int>(desc.f);

  // ③ kind ∈ {0,1,2}：按公开文档映射。
  if (kind == 0 || kind == 1 || kind == 2) {
    // 通道数只能 1 / 2 / 4（**3 不行** —— 驱动的 CU_AD_FORMAT_*X1/X2/X4 没有
    // X3；实测 3 通道官方回 20 而驱动回 1，所以必须我们自己挡）。
    if (count != 1 && count != 2 && count != 4) {
      return false;
    }
    switch (kind) {
      case 0:  // cudaChannelFormatKindSigned
        if (first == 8) *format = CU_AD_FORMAT_SIGNED_INT8;
        else if (first == 16) *format = CU_AD_FORMAT_SIGNED_INT16;
        else if (first == 32) *format = CU_AD_FORMAT_SIGNED_INT32;
        else return false;
        break;
      case 1:  // cudaChannelFormatKindUnsigned
        if (first == 8) *format = CU_AD_FORMAT_UNSIGNED_INT8;
        else if (first == 16) *format = CU_AD_FORMAT_UNSIGNED_INT16;
        else if (first == 32) *format = CU_AD_FORMAT_UNSIGNED_INT32;
        else return false;
        break;
      default:  // kind == 2：cudaChannelFormatKindFloat
        // 8 位浮点无意义 → 官方回 20（实测 kind=2/bits=8 全组合都是 20）。
        if (first == 16) *format = CU_AD_FORMAT_HALF;
        else if (first == 32) *format = CU_AD_FORMAT_FLOAT;
        else return false;
        break;
    }
    *num_channels = static_cast<unsigned>(count);
    return true;
  }

  // ④ kind ∈ {4..30}：查表 —— desc 必须**逐字**等于表里那一格。
  for (const NormalizedKindCell& cell : kNormalizedKindCells) {
    if (cell.kind != kind) {
      continue;
    }
    if (first != cell.bits) {
      return false;  // 位数不对 → 官方也不接受（实测每个 kind 只有一格）
    }
    // 前缀已保证「非零通道就是最前面 count 个」→ 掩码 = 低 count 位全 1。
    const unsigned mask = (1u << static_cast<unsigned>(count)) - 1u;
    if (mask != cell.mask) {
      return false;
    }
    *format = cell.fmt;
    *num_channels = cell.num_channels;
    return true;
  }
  // kind == 3（None）、kind == 31、以及 > 31 的未知值 → 官方实测一格都不接受。
  return false;
}

// ── 观测钩子的计数 ──────────────────────────────────────────────────────────
std::atomic<uint64_t>& LocalCallCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

void CountLocal() {
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);
}

}  // namespace

extern "C" uint64_t opencuda_cudart_device_props_misc_local_count() {
  return LocalCallCounter().load(std::memory_order_relaxed);
}

// ════════════════════════════════════════════════════════════════════════════
// 公开入口 1：cudaDeviceGetTexture1DLinearMaxWidth —— 自研（驱动直通 + 自校验）
// ════════════════════════════════════════════════════════════════════════════
//
// 校验顺序（实测，§一.1）：maxWidth NULL → 1；desc NULL → 1；desc 非法 → 20；
// device 非法 → 101（由驱动回）。
//
// ⚠ 签名写在一行（gen_forwarders.py 的行扫描要认出它是「已实现的强定义」）。
extern "C" cudaError_t cudaDeviceGetTexture1DLinearMaxWidth(size_t* maxWidthInElements, const struct cudaChannelFormatDesc* fmtDesc, int device) {
  OPENCUDA_RECORD_LOCAL(cudaDeviceGetTexture1DLinearMaxWidth);
  CountLocal();

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // ① 出参先判（实测：两个都 NULL 时回 1，且**不写**出参）。
  if (maxWidthInElements == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // ② desc 再判（实测：desc NULL + device 非法 → 1，不是 101）。
  if (fmtDesc == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // ③ desc 合法性 + 映射（**必须自己判**：驱动没有 desc 概念，且对 3 通道 /
  //    全 0 等组合给出的码与官方不同 —— §一 / 报告 §五）。
  CUarray_format format = CU_AD_FORMAT_UNSIGNED_INT8;
  unsigned num_channels = 1;
  if (!MapChannelDescToDriver(*fmtDesc, &format, &num_channels)) {
    OC_RETURN_ERR(cudaErrorInvalidChannelDescriptor);
  }
  // ④ 交给驱动（device 非法由驱动回 101）。
  const DriverMiscApi& api = GetDriverMiscApi();
  if (api.texture_max_width == nullptr) {
    OC_RETURN_ERR(cudaErrorSymbolNotFound);
  }
  return ToCudaError(
      api.texture_max_width(maxWidthInElements, format, num_channels, device));
}

// ════════════════════════════════════════════════════════════════════════════
// 公开入口 2：cudaDeviceGetGraphMemAttribute —— 自研（驱动直通，纯透传）
// ════════════════════════════════════════════════════════════════════════════
//
// 逐错误码对照 7/7 一致（报告 §四）：device 非法 → 101（**先于** attr/value）；
// value NULL 或 attr 越界 → 1；正常 → 0 且读回值与驱动逐个相等。
// → **不在我们这侧加任何自己的校验**（加了反而可能不一致）。
//
// ⚠ 签名写在一行。
extern "C" cudaError_t cudaDeviceGetGraphMemAttribute(int device, enum cudaGraphMemAttributeType attr, void* value) {
  OPENCUDA_RECORD_LOCAL(cudaDeviceGetGraphMemAttribute);
  CountLocal();

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverMiscApi& api = GetDriverMiscApi();
  if (api.graph_mem_get == nullptr) {
    OC_RETURN_ERR(cudaErrorSymbolNotFound);
  }
  // 枚举值逐值相同（static_assert 见下）→ 直接透传。
  return ToCudaError(api.graph_mem_get(device, static_cast<CUgraphMem_attribute>(attr), value));
}

// ════════════════════════════════════════════════════════════════════════════
// 公开入口 3：cudaDeviceSetGraphMemAttribute —— 自研（驱动直通，纯透传）
// ════════════════════════════════════════════════════════════════════════════
//
// 「CURRENT 只读 / HIGH 只能清零」这条规则**由驱动执行**（实测：设 4096 四个
// attr 全 1；设 0 时 attr 0/2 → 1、attr 1/3 → 0；runtime 与驱动逐项相同）
// → 我们不自己判，少一层可能出错的复刻。
//
// ⚠ 签名写在一行。
extern "C" cudaError_t cudaDeviceSetGraphMemAttribute(int device, enum cudaGraphMemAttributeType attr, void* value) {
  OPENCUDA_RECORD_LOCAL(cudaDeviceSetGraphMemAttribute);
  CountLocal();

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverMiscApi& api = GetDriverMiscApi();
  if (api.graph_mem_set == nullptr) {
    OC_RETURN_ERR(cudaErrorSymbolNotFound);
  }
  return ToCudaError(api.graph_mem_set(device, static_cast<CUgraphMem_attribute>(attr), value));
}

// ════════════════════════════════════════════════════════════════════════════
// 公开入口 4：cudaDeviceGraphMemTrim —— 自研（驱动直通，纯透传）
// ════════════════════════════════════════════════════════════════════════════
//
// 实测：device 0 → 0；99 / -1 / INT_MIN → 101。runtime 与驱动逐项相同。
// 本机没有 graph 显存残留 → trim 前后 RESERVED_MEM_CURRENT 都是 0（**无法**
// 观测「trim 真的释放了东西」；已写进报告的已知限制）。
//
// ⚠ 签名写在一行。
extern "C" cudaError_t cudaDeviceGraphMemTrim(int device) {
  OPENCUDA_RECORD_LOCAL(cudaDeviceGraphMemTrim);
  CountLocal();

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverMiscApi& api = GetDriverMiscApi();
  if (api.graph_mem_trim == nullptr) {
    OC_RETURN_ERR(cudaErrorSymbolNotFound);
  }
  return ToCudaError(api.graph_mem_trim(device));
}

// ════════════════════════════════════════════════════════════════════════════
// 公开入口 5：cudaDeviceGetHostAtomicCapabilities —— 自研（驱动直通 + count 上限）
// ════════════════════════════════════════════════════════════════════════════
//
// ⚠ **唯一必须自己判的一处**：`count > 13`。实测 count=14 时官方回 1、
//   驱动回 **0**（DIFF）→ 驱动接受越界的 op 数组，runtime 不接受。
//   13 = CU_ATOMIC_OPERATION_MAX（cuda.h 实测）。
//   其余 12 格逐错误码一致（报告 §四）：指针 NULL / count==0 → 1（**先于**
//   device）；device 非法 → 101；op 数组里有非法枚举 → 1（驱动也回 1）。
//
// ⚠ 签名写在一行。
extern "C" cudaError_t cudaDeviceGetHostAtomicCapabilities(unsigned int* capabilities, const enum cudaAtomicOperation* operations, unsigned int count, int device) {
  OPENCUDA_RECORD_LOCAL(cudaDeviceGetHostAtomicCapabilities);
  CountLocal();

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverMiscApi& api = GetDriverMiscApi();
  if (api.host_atomic_caps == nullptr) {
    OC_RETURN_ERR(cudaErrorSymbolNotFound);
  }
  // ① 指针 / count 校验（**先于** device：实测 dev99+capsNULL → 1）。
  //    count == 0 也判非法（实测：ptrs ok + cnt0 → 1）。
  if (capabilities == nullptr || operations == nullptr || count == 0) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // ② count 上限：驱动不设上限（回 0），runtime 设 → 我们自己挡。
  if (count > static_cast<unsigned int>(CU_ATOMIC_OPERATION_MAX)) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // ③ 交给驱动（device 非法由驱动回 101；op 数组里的非法枚举由驱动回 1）。
  return ToCudaError(api.host_atomic_caps(
      capabilities, reinterpret_cast<const CUatomicOperation*>(operations), count, device));
}

// ════════════════════════════════════════════════════════════════════════════
// 公开入口 6：cudaDeviceGetNvSciSyncAttributes —— 自研（驱动直通，纯透传）
// ════════════════════════════════════════════════════════════════════════════
//
// 逐错误码对照 11/11 一致（报告 §四）：attrList NULL → 400（**先于** device）；
// device 非法 → 101（**先于** flags）；flags ∉ {1,2,3} → 1；flags ∈ {1,2,3}
// → 801（本机无 NvSci 栈 → NotSupported）。
// ⚠ 本机**没有 NvSci 栈** → 只能测到「不支持」这一支；有 NvSci 的机器上
//   官方会真的填属性，我们透传驱动 → 行为仍由驱动决定（一致）。已写进报告。
//
// ⚠ 签名写在一行。
extern "C" cudaError_t cudaDeviceGetNvSciSyncAttributes(void* nvSciSyncAttrList, int device, int flags) {
  OPENCUDA_RECORD_LOCAL(cudaDeviceGetNvSciSyncAttributes);
  CountLocal();

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverMiscApi& api = GetDriverMiscApi();
  if (api.nvsci_attrs == nullptr) {
    OC_RETURN_ERR(cudaErrorSymbolNotFound);
  }
  return ToCudaError(api.nvsci_attrs(nvSciSyncAttrList, device, flags));
}

// ════════════════════════════════════════════════════════════════════════════
// 公开入口 7：cudaDeviceFlushGPUDirectRDMAWrites —— 自研（驱动直通）
// ════════════════════════════════════════════════════════════════════════════
//
// ⚠️ **任务书把它归进「驱动没导出」—— 实测不成立**（§二）：驱动导出的是
//   `cuFlushGPUDirectRDMAWrites`（**少一个 "Device"**），名字不同但语义对等：
//   10/10 逐错误码一致（含非法 target / 非法 scope）；枚举值两侧逐值相同
//   （target 0 / scope 100 / 200）。
//
// 本机无 GPUDirect RDMA → target=0 且 scope∈{100,200} 时两侧都回 801
// （NotSupported）；scope 或 target 非法时两侧都回 1。
// ⚠ **已知限制**：有 GPUDirect RDMA 的机器上「真的 flush」这一支本机测不到；
//   我们透传驱动 → 行为由驱动决定，与官方同源。已写进报告。
//
// ⚠ 签名写在一行。
extern "C" cudaError_t cudaDeviceFlushGPUDirectRDMAWrites(enum cudaFlushGPUDirectRDMAWritesTarget target, enum cudaFlushGPUDirectRDMAWritesScope scope) {
  OPENCUDA_RECORD_LOCAL(cudaDeviceFlushGPUDirectRDMAWrites);
  CountLocal();

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverMiscApi& api = GetDriverMiscApi();
  if (api.flush_rdma == nullptr) {
    OC_RETURN_ERR(cudaErrorSymbolNotFound);
  }
  // 枚举值逐值相同 → 直接透传（scope 100/200、target 0 两侧一致）。
  return ToCudaError(api.flush_rdma(static_cast<CUflushGPUDirectRDMAWritesTarget>(target),
                                    static_cast<CUflushGPUDirectRDMAWritesScope>(scope)));
}

// ════════════════════════════════════════════════════════════════════════════
// 公开入口 8：cudaDeviceRegisterAsyncNotification —— 自研（驱动直通）
// ════════════════════════════════════════════════════════════════════════════
//
// ⚠️ **任务书的前提（「驱动没导出 + 依赖 runtime 内部回调登记表」）实测不成立**：
//
//   ① 驱动**有**同名导出 `cuDeviceRegisterAsyncNotification`（cuda.h:9133，
//      `nm -D` 显示 T）；
//   ② **两侧共用同一张登记表** —— 双向实测：
//        「驱动注册 → 官方 runtime 注销」→ 0
//        「官方 runtime 注册 → 驱动注销」→ 0
//      → runtime 的这个函数就是驱动的薄封装，**没有**自己的第二张表；
//   ③ 回调结构体 **ABI 相同**：sizeof(CUasyncNotificationInfo) ==
//      sizeof(cudaAsyncNotificationInfo_t) == 16，布局都是
//      {type; union { struct { unsigned long long bytesOverBudget; } overBudget; }}；
//      句柄都是 8 字节不透明指针 → 透传回调指针是安全的；
//   ④ 逐错误码对照 5/5 一致（callback NULL → 1，**先于** device；
//      device 非法 → 101；两者同时非法 → 1）。
//
// ⚠ **出参 callback == NULL 时官方段错误**（实测 EXIT=139）—— 驱动**同样**
//   段错误（各自独立进程实测）→ 透传即等价。这条路径**不进单测**
//   （AGENTS.md §9.2.1 第 3 条：官方会段错误的路径不进差分/单测）。
//
// ⚠ **已知限制**：「回调真的被触发」需要「进程超出设备显存预算」才会发生，
//   本机造不出这个条件 → 只验到注册/注销的句柄语义，没验到回调投递。
//
// ⚠ 签名写在一行。
extern "C" cudaError_t cudaDeviceRegisterAsyncNotification(int device, cudaAsyncCallback callbackFunc, void* userData, cudaAsyncCallbackHandle_t* callback) {
  OPENCUDA_RECORD_LOCAL(cudaDeviceRegisterAsyncNotification);
  CountLocal();

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverMiscApi& api = GetDriverMiscApi();
  if (api.register_async == nullptr) {
    OC_RETURN_ERR(cudaErrorSymbolNotFound);
  }
  // 回调指针与句柄都是 ABI 相同的（②③）→ 原样透传。
  // ⚠ 出参 NULL 时驱动会段错误 —— 与官方一致，**不**替它挡（挡了就不等价了）。
  return ToCudaError(api.register_async(
      device, reinterpret_cast<CUasyncCallback>(callbackFunc), userData,
      reinterpret_cast<CUasyncCallbackHandle*>(callback)));
}

// ════════════════════════════════════════════════════════════════════════════
// 公开入口 9：cudaDeviceUnregisterAsyncNotification —— 自研（驱动直通）
// ════════════════════════════════════════════════════════════════════════════
//
// 与入口 8 同一张登记表（②双向实测）→ 同一套判据。
// 实测：handle NULL → 1（device 0 与 99 都是 1）。
// ⚠ 注销一个**已注销过**的句柄 → 官方段错误（实测 EXIT=139）→ 不进单测。
//
// ⚠ 签名写在一行。
extern "C" cudaError_t cudaDeviceUnregisterAsyncNotification(int device, cudaAsyncCallbackHandle_t callback) {
  OPENCUDA_RECORD_LOCAL(cudaDeviceUnregisterAsyncNotification);
  CountLocal();

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverMiscApi& api = GetDriverMiscApi();
  if (api.unregister_async == nullptr) {
    OC_RETURN_ERR(cudaErrorSymbolNotFound);
  }
  return ToCudaError(api.unregister_async(
      device, reinterpret_cast<CUasyncCallbackHandle>(callback)));
}

// ════════════════════════════════════════════════════════════════════════════
// 公开入口 10：cudaGetSymbolAddress —— **显式转发**（不能自研）
// ════════════════════════════════════════════════════════════════════════════
//
// ── 为什么这个符号**不能自研**（复核了 SA-0050 / SA-0043 的 B 组结论）────────
//
//   `symbol` 是**主机侧的 device-global 变量桩地址**（nvcc 生成的 host stub 给）。
//   要回答「这个地址对应哪块设备显存、多大」，必须把「主机桩地址 → 设备全局
//   地址 + 大小」翻译出来，而这张表由 runtime **内部**的 fat binary 注册机制
//   建立：`__cudaRegisterFatBinary` / `__cudaRegisterFatBinaryEnd` /
//   `__cudaRegisterVar`（声明在内部头 crt/host_runtime.h，程序启动时由 host
//   stub 调用）。
//
//   三条路逐条判定，**全部走不通**（与 SA-0043 §三同一结论，本批重新核过）：
//     ① 复刻注册表 → ❌ 等于复刻 runtime 内部记账；注册时机 / 句柄归属 /
//        多模块共存任何一处对不上都是「静默改变行为」→ 比转发更糟
//        （AGENTS.md §3.4 第 5 条）；
//     ② 驱动侧反查 → ❌ `cuModuleGetGlobal` 需要「**模块句柄 + 符号名**」，
//        而 runtime 只给一个**地址**；公开 API 里**没有**「地址 → 名字」的反查，
//        模块句柄是 runtime 内部的 fat-binary 句柄，不公开；
//     ③ 用 cudaGetSymbolAddress 自己解 → ❌ 它自己也要先有注册表（同①）。
//
//   ⚠ **驱动导出表里确实没有等价物**（本批独立复核，`nm -D`）：
//     与「主机符号地址 → 设备地址」相关的驱动入口只有 cuModuleGetGlobal，
//     它要模块句柄；没有任何 `cu*GetGlobal*ByAddress` 之类的反查。
//
//   → **结论：不能自研，显式转发**。形态 = **强定义（T）+ 实现体 = 转发**
//     （与 cudaMemcpyToSymbol / SA-0046 的 cudaChooseDevice 同形），
//     **不是**自动弱桩 —— 强定义让我们能把「为什么只转发」留在头注释里。
//
// ── 实测（官方，每场景独立进程）────────────────────────────────────────────
//   devPtr=NULL, symbol=NULL      → 13（InvalidSymbol）
//   &p, symbol=NULL               → 13，**不写** p
//   NULL, &host_var               → 13
//   &p, symbol=0x1234             → 13，p 保持 0x1234
//   &p, symbol=&host_var（普通主机变量）→ 13，p 保持 0x1234
//   → **全部安全回 13，不段错误**（与 SA-0034 / SA-0043 同一行为）→ 可进单测。
//
// ⚠ 签名写在一行。
extern "C" cudaError_t cudaGetSymbolAddress(void** devPtr, const void* symbol) {
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return OPENCUDA_FORWARD_CUDA(cudaGetSymbolAddress, devPtr, symbol);
}

// ════════════════════════════════════════════════════════════════════════════
// 公开入口 11：cudaGetSymbolSize —— **显式转发**（不能自研）
// ════════════════════════════════════════════════════════════════════════════
//
// 与入口 10 **同一个依赖**（同一张 fat binary 登记表里的「大小」字段）→
// 同一套理由（见上），不重复展开。
//
// 实测（官方）：size=NULL / symbol=NULL / symbol=0x1234 / symbol=&host_var
//   → 全部 13，出参**不写**（预填 12345 调用后仍是 12345）→ 不段错误，可进单测。
//
// ⚠ 签名写在一行。
extern "C" cudaError_t cudaGetSymbolSize(size_t* size, const void* symbol) {
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return OPENCUDA_FORWARD_CUDA(cudaGetSymbolSize, size, symbol);
}

// ── 枚举值对照的编译期钉死（换 CUDA 版本若漂了，编译期就报错）──────────────
// runtime 枚举 vs 驱动枚举，逐值相同（本批实测同码；这里把数值也钉死）。
static_assert(static_cast<int>(cudaGraphMemAttrUsedMemCurrent) ==
                  static_cast<int>(CU_GRAPH_MEM_ATTR_USED_MEM_CURRENT),
              "cudaGraphMemAttrUsedMemCurrent 必须 == CU_GRAPH_MEM_ATTR_USED_MEM_CURRENT");
static_assert(static_cast<int>(cudaGraphMemAttrUsedMemHigh) ==
                  static_cast<int>(CU_GRAPH_MEM_ATTR_USED_MEM_HIGH),
              "cudaGraphMemAttrUsedMemHigh 必须 == CU_GRAPH_MEM_ATTR_USED_MEM_HIGH");
static_assert(static_cast<int>(cudaGraphMemAttrReservedMemCurrent) ==
                  static_cast<int>(CU_GRAPH_MEM_ATTR_RESERVED_MEM_CURRENT),
              "cudaGraphMemAttrReservedMemCurrent 必须 == CU_GRAPH_MEM_ATTR_RESERVED_MEM_CURRENT");
static_assert(static_cast<int>(cudaGraphMemAttrReservedMemHigh) ==
                  static_cast<int>(CU_GRAPH_MEM_ATTR_RESERVED_MEM_HIGH),
              "cudaGraphMemAttrReservedMemHigh 必须 == CU_GRAPH_MEM_ATTR_RESERVED_MEM_HIGH");
static_assert(static_cast<int>(cudaFlushGPUDirectRDMAWritesTargetCurrentDevice) ==
                  static_cast<int>(CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TARGET_CURRENT_CTX),
              "flush target 必须同值");
static_assert(static_cast<int>(cudaFlushGPUDirectRDMAWritesToOwner) ==
                  static_cast<int>(CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_OWNER),
              "flush scope TO_OWNER 必须同值");
static_assert(static_cast<int>(cudaFlushGPUDirectRDMAWritesToAllDevices) ==
                  static_cast<int>(CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_ALL_DEVICES),
              "flush scope TO_ALL_DEVICES 必须同值");
static_assert(static_cast<int>(cudaAtomicOperationIntegerAdd) ==
                  static_cast<int>(CU_ATOMIC_OPERATION_INTEGER_ADD),
              "atomic op 起始值必须同值");
static_assert(static_cast<int>(cudaAtomicOperationFloatMax) ==
                  static_cast<int>(CU_ATOMIC_OPERATION_FLOAT_MAX),
              "atomic op 末值必须同值");
static_assert(static_cast<int>(CU_ATOMIC_OPERATION_MAX) == 13,
              "CU_ATOMIC_OPERATION_MAX 必须是 13（count 上限的依据）");
static_assert(static_cast<int>(cudaNvSciSyncAttrSignal) == 1, "cudaNvSciSyncAttrSignal 必须是 1");
static_assert(static_cast<int>(cudaNvSciSyncAttrWait) == 2, "cudaNvSciSyncAttrWait 必须是 2");
