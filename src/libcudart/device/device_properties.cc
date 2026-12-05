// OpenCuda · libcudart · device · cudaGetDeviceProperties（自研·驱动直通）+ cudaChooseDevice（显式转发）
//
// 任务：T-m7-cuda-get-device-properties · SA-0046（阶段 2 批次 E3p）
//
// 本文件只负责 2 个符号，但**形态不同**：
//   * cudaGetDeviceProperties —— **自研**（驱动直通逐字段拼 cudaDeviceProp）；
//   * cudaChooseDevice       —— **显式转发**（PM 决策 (b)：官方打分算法单卡无法反推，
//     任何自研在多卡上都是猜、而「选错 GPU」是静默正确性 bug，比转发更糟；详见该函数
//     头注释）。它是**强定义（T）+ 实现体=转发**，与 cudaMemcpyToSymbol 同形，**不是**弱桩。
// 设计依据、字段来源分类、与任务书前提的出入都写在 device_properties.h 的头部注释里；
// 这里只讲**实现**与**实测事实**。
//
// ════════════════════════════════════════════════════════════════════════════
// 一、官方行为实测（2026-12-05 · CUDA 13.0 · RTX 4070 Laptop sm_89 · 单卡 · WSL2）
// ════════════════════════════════════════════════════════════════════════════
//
// 用独立探针（dlopen 官方改名副本 libcudart.so.13.real）实测，探针不是仓库代码：
//
// ── 1.1 错误路径（cudaGetDeviceProperties）──────────────────────────────────
//   prop=NULL, device=0      → 1   (cudaErrorInvalidValue)   ← **先判 prop**
//   prop=NULL, device=-1     → 1                          ← prop 校验在设备校验之前
//   &p, device=-1            → 101 (cudaErrorInvalidDevice)
//   &p, device=99            → 101
//   &p, device=count(=1)     → 101
//   &p, device=count-1(=0)   → 0   (合法)
//   &p, device=INT32_MIN     → 101
//   失败时（device=99）**不写** prop（预填 0x55 → 调用后仍全 0x55）
//
// ── 1.2 写入语义（决定我们要不要先清零）────────────────────────────────────
//   结构体预填 0xAA 后调官方：偏移 **0..783 全部被写**（含 name[256] 的尾部 → 全 0、
//   含字段间 padding），**只有 reserved[56]（偏移 784..1007）保持 0xAA 不变**。
//   → 官方**逐字段写**、**不写 reserved**、**不清整块**（reserved 保留调用方原值）。
//   → 我们的策略：`memset(prop, 0, offsetof(cudaDeviceProp, reserved))` 清零前缀
//     （= 与官方一样把 0..783 都写成确定值），再逐字段填；**reserved[56] 不写**
//     （与官方逐字节对齐：调用方给 0 则 reserved=0，给 0xAA 则 reserved 仍 0xAA）。
//   连续调用两次：第二次与第一次**逐字节相同**（diff_bytes=0）→ 幂等。
//
// ── 1.3 特殊 API 与官方逐值一致（探针实测 match=1）──────────────────────────
//   cuDeviceGetName(0)        == 官方 name      ('NVIDIA GeForce RTX 4070 Laptop GPU')
//   cuDeviceGetUuid(_v2)(0)   == 官方 uuid 16 字节（_v2 与基名同值）
//   cuDeviceTotalMem_v2(0)    == 官方 totalGlobalMem (8585216000，见报告)
//   cuDeviceGetAttribute(attr,dev) 与官方 cudaDeviceGetAttribute(attr,dev)
//                              在 attr=1..147 上 **147/147 同值**（cu_err=0）
//
// ── 1.4 cudaChooseDevice（单卡 → 匹配算法不可观测）──────────────────────────
//   device=NULL            → 1   (*device 不写)
//   prop=NULL              → 1   (*device 不写)
//   both=NULL              → 1
//   任意合法 prop（全 0 / 完整副本 / sm_70+4GB / mpCount=999 / …）→ 0, *device=0
//   ⚠ **单卡机无法反推官方的「最佳匹配」打分算法**（只有一个设备可挑，任何输入都
//     得到 0）→ **PM 决策 (b)：cudaChooseDevice 保持显式转发**（任何自研在多卡上都是
//     猜，「选错 GPU」是静默正确性 bug，比转发更糟）。详见 cudaChooseDevice 函数头注释
//     与 docs/reports/surface/SA-0046.md §7。
//
// ════════════════════════════════════════════════════════════════════════════
// 二、为什么走驱动直通（复核了任务书 §8.1/§8.2 的「复用 cudaDeviceGetAttribute」）
// ════════════════════════════════════════════════════════════════════════════
//
// 任务书把 cudaDeviceGetAttribute（已是 T）列为可复用前置。**cudaGetDeviceProperties**
// 改走驱动直通（dlsym cuDeviceGetAttribute），复核依据（全部实测 / 静态比对，非记忆）：
// （⚠ 本节只适用于 cudaGetDeviceProperties；cudaChooseDevice 按 PM 决策 (b) 保持转发、
//   **不**走驱动直通。）
//   * cudaDeviceAttr 的 **137** 个取值，在 CUdevice_attribute（cuda.h:723-878）里
//     **每一个都有同值项**（静态比对脚本）；运行时再核 attr=1..147 逐个
//     cuDeviceGetAttribute vs cudaDeviceGetAttribute → **147/147 同值**。
//     → 用驱动号查 == 用 runtime 号查，**结果完全一致**。
//   * 驱动直通**不依赖转发层**（OPENCUDA_REAL_LIB_DIR / 官方改名副本）→ 本符号在
//     「框架跑在我们上面」时**真的经过我们的代码**，而不是又转回官方（这正是本批
//     的意义：stage2-batches.md §4.1 E3p「让框架差分第一次真正经过我们的实现」）。
//   * 两条路结果相同（已实测），取**自洽**的那条。`device_query.cc` 未改动。
//
// ⚠ 驱动符号全部 dlsym；构建期不链接 libcuda.so.1（ADR-002）。cuDeviceGetUuid /
//   cuDeviceTotalMem 取 **_v2**（cuda.h 里基名可能被 #define 到 _v2；与 ipc_p2p.cc
//   同一套「_v2 优先、基名兜底」）。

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
#include "libcudart/device/device_properties.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

// ── 驱动 API 的函数指针类型（自己写，不依赖 cuda.h 的宏）──────────────────
using CuDeviceGetAttributeFn = CUresult (*)(int*, CUdevice_attribute, CUdevice);
using CuDeviceGetNameFn = CUresult (*)(char*, int, CUdevice);
using CuDeviceGetUuidFn = CUresult (*)(CUuuid*, CUdevice);
using CuDeviceTotalMemFn = CUresult (*)(size_t*, CUdevice);

// 驱动 API 的入口集合（全部 dlsym，构建期不链接）。
// ⚠ 只列 cudaGetDeviceProperties **真正用到**的四个（cuDeviceGetCount 曾给
//   cudaChooseDevice 的启发式用；该启发式已按 PM 决策 (b) 改为转发 → 不再需要）。
struct DriverDevicePropertiesApi {
  CuDeviceGetAttributeFn device_get_attribute = nullptr;
  CuDeviceGetNameFn device_get_name = nullptr;
  CuDeviceGetUuidFn device_get_uuid = nullptr;
  CuDeviceTotalMemFn device_total_mem = nullptr;
  bool ok = false;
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
const DriverDevicePropertiesApi& GetDriverApi() {
  static DriverDevicePropertiesApi api;
  static std::once_flag once;
  std::call_once(once, []() {
    void* handle = DriverHandle();
    if (handle == nullptr) {
      return;
    }
    api.device_get_attribute = reinterpret_cast<CuDeviceGetAttributeFn>(
        dlsym(handle, "cuDeviceGetAttribute"));
    api.device_get_name =
        reinterpret_cast<CuDeviceGetNameFn>(dlsym(handle, "cuDeviceGetName"));
    // ⚠ cuda.h 可能把 cuDeviceGetUuid #define 到 _v2 → 取 _v2 优先、基名兜底
    //   （与 ipc_p2p.cc 的 cuIpcOpenMemHandle 同一套做法）。实测两者同值。
    api.device_get_uuid =
        reinterpret_cast<CuDeviceGetUuidFn>(dlsym(handle, "cuDeviceGetUuid_v2"));
    if (api.device_get_uuid == nullptr) {
      api.device_get_uuid =
          reinterpret_cast<CuDeviceGetUuidFn>(dlsym(handle, "cuDeviceGetUuid"));
    }
    // 同理 cuDeviceTotalMem → _v2 优先、基名兜底。
    api.device_total_mem =
        reinterpret_cast<CuDeviceTotalMemFn>(dlsym(handle, "cuDeviceTotalMem_v2"));
    if (api.device_total_mem == nullptr) {
      api.device_total_mem =
          reinterpret_cast<CuDeviceTotalMemFn>(dlsym(handle, "cuDeviceTotalMem"));
    }
    api.ok = api.device_get_attribute != nullptr && api.device_get_name != nullptr &&
             api.device_get_uuid != nullptr && api.device_total_mem != nullptr;
  });
  return api;
}

// ── CUresult → cudaError_t ──────────────────────────────────────────────────
//
// 驱动的 CUresult 与 runtime 的 cudaError_t 数值上逐个对齐（这一族可能返回的
// 0/1/3/101 实测同值）。下面用 static_assert 把关键几个钉成**编译期事实**
// （换 CUDA 版本时若漂了，编译期报错，而不是运行时静默返回错码）。
static_assert(static_cast<int>(CUDA_SUCCESS) == static_cast<int>(cudaSuccess),
              "CUDA_SUCCESS 必须与 cudaSuccess 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_VALUE) ==
                  static_cast<int>(cudaErrorInvalidValue),
              "CUDA_ERROR_INVALID_VALUE 必须与 cudaErrorInvalidValue 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_DEVICE) ==
                  static_cast<int>(cudaErrorInvalidDevice),
              "CUDA_ERROR_INVALID_DEVICE 必须与 cudaErrorInvalidDevice 同值");
static_assert(static_cast<int>(CUDA_ERROR_NOT_INITIALIZED) ==
                  static_cast<int>(cudaErrorInitializationError),
              "CUDA_ERROR_NOT_INITIALIZED 必须与 cudaErrorInitializationError 同值");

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
// runtime 用 int，驱动用 CUdevice（也是 int）→ 同类型（与 ipc_p2p.cc 同一核对）。
static_assert(std::is_same<int, CUdevice>::value, "CUdevice 必须就是 int");

// ── cudaUUID_t 与 CUuuid 是同一种类型（都 = struct CUuuid_st，char bytes[16]）──
// 即便如此，下面仍走「驱动局部 CUuuid + memcpy 16 字节」而不是直接传 &prop->uuid，
// 以免依赖两个 typedef 的同一性（更稳）。
static_assert(sizeof(cudaUUID_t) == 16, "cudaUUID_t 必须 16 字节");
static_assert(sizeof(CUuuid) == 16, "CUuuid 必须 16 字节");
static_assert(std::is_same<cudaUUID_t, CUuuid>::value,
              "cudaUUID_t 必须就是 CUuuid（同一个 struct CUuuid_st）");

// ════════════════════════════════════════════════════════════════════════════
// ABI 守卫（任务书 §七.4）：sizeof + **≥30 个**关键字段的 offsetof。
// 偏移值**抄自 CUDA 13.0 头文件经编译器实测**（driver_types.h:2467-2562 的布局，
// 探针 offsetof 实测，见 docs/reports/surface/SA-0046.md）——**不许自己排**。
// 换 CUDA 版本若布局漂了，这里**编译期**就报错（而不是运行时静默错位）。
// ════════════════════════════════════════════════════════════════════════════
static_assert(sizeof(cudaDeviceProp) == 1008, "cudaDeviceProp 必须是 1008 字节（CUDA 13.0）");
static_assert(alignof(cudaDeviceProp) == 8, "cudaDeviceProp 对齐必须是 8");
static_assert(offsetof(cudaDeviceProp, name) == 0, "offsetof name");
static_assert(offsetof(cudaDeviceProp, uuid) == 256, "offsetof uuid");
static_assert(offsetof(cudaDeviceProp, luid) == 272, "offsetof luid");
static_assert(offsetof(cudaDeviceProp, luidDeviceNodeMask) == 280, "offsetof luidDeviceNodeMask");
static_assert(offsetof(cudaDeviceProp, totalGlobalMem) == 288, "offsetof totalGlobalMem");
static_assert(offsetof(cudaDeviceProp, sharedMemPerBlock) == 296, "offsetof sharedMemPerBlock");
static_assert(offsetof(cudaDeviceProp, regsPerBlock) == 304, "offsetof regsPerBlock");
static_assert(offsetof(cudaDeviceProp, warpSize) == 308, "offsetof warpSize");
static_assert(offsetof(cudaDeviceProp, memPitch) == 312, "offsetof memPitch");
static_assert(offsetof(cudaDeviceProp, maxThreadsPerBlock) == 320, "offsetof maxThreadsPerBlock");
static_assert(offsetof(cudaDeviceProp, maxThreadsDim) == 324, "offsetof maxThreadsDim");
static_assert(offsetof(cudaDeviceProp, maxGridSize) == 336, "offsetof maxGridSize");
static_assert(offsetof(cudaDeviceProp, totalConstMem) == 352, "offsetof totalConstMem");
static_assert(offsetof(cudaDeviceProp, major) == 360, "offsetof major");
static_assert(offsetof(cudaDeviceProp, minor) == 364, "offsetof minor");
static_assert(offsetof(cudaDeviceProp, textureAlignment) == 368, "offsetof textureAlignment");
static_assert(offsetof(cudaDeviceProp, texturePitchAlignment) == 376, "offsetof texturePitchAlignment");
static_assert(offsetof(cudaDeviceProp, multiProcessorCount) == 384, "offsetof multiProcessorCount");
static_assert(offsetof(cudaDeviceProp, integrated) == 388, "offsetof integrated");
static_assert(offsetof(cudaDeviceProp, canMapHostMemory) == 392, "offsetof canMapHostMemory");
static_assert(offsetof(cudaDeviceProp, maxTexture1D) == 396, "offsetof maxTexture1D");
static_assert(offsetof(cudaDeviceProp, maxTexture1DMipmap) == 400, "offsetof maxTexture1DMipmap");
static_assert(offsetof(cudaDeviceProp, maxTexture2D) == 404, "offsetof maxTexture2D");
static_assert(offsetof(cudaDeviceProp, maxTexture2DMipmap) == 412, "offsetof maxTexture2DMipmap");
static_assert(offsetof(cudaDeviceProp, maxTexture2DLinear) == 420, "offsetof maxTexture2DLinear");
static_assert(offsetof(cudaDeviceProp, maxTexture2DGather) == 432, "offsetof maxTexture2DGather");
static_assert(offsetof(cudaDeviceProp, maxTexture3D) == 440, "offsetof maxTexture3D");
static_assert(offsetof(cudaDeviceProp, maxTexture3DAlt) == 452, "offsetof maxTexture3DAlt");
static_assert(offsetof(cudaDeviceProp, maxTextureCubemap) == 464, "offsetof maxTextureCubemap");
static_assert(offsetof(cudaDeviceProp, maxTexture1DLayered) == 468, "offsetof maxTexture1DLayered");
static_assert(offsetof(cudaDeviceProp, maxTexture2DLayered) == 476, "offsetof maxTexture2DLayered");
static_assert(offsetof(cudaDeviceProp, maxTextureCubemapLayered) == 488, "offsetof maxTextureCubemapLayered");
static_assert(offsetof(cudaDeviceProp, maxSurface1D) == 496, "offsetof maxSurface1D");
static_assert(offsetof(cudaDeviceProp, maxSurface2D) == 500, "offsetof maxSurface2D");
static_assert(offsetof(cudaDeviceProp, maxSurface3D) == 508, "offsetof maxSurface3D");
static_assert(offsetof(cudaDeviceProp, surfaceAlignment) == 552, "offsetof surfaceAlignment");
static_assert(offsetof(cudaDeviceProp, concurrentKernels) == 560, "offsetof concurrentKernels");
static_assert(offsetof(cudaDeviceProp, ECCEnabled) == 564, "offsetof ECCEnabled");
static_assert(offsetof(cudaDeviceProp, pciBusID) == 568, "offsetof pciBusID");
static_assert(offsetof(cudaDeviceProp, pciDeviceID) == 572, "offsetof pciDeviceID");
static_assert(offsetof(cudaDeviceProp, pciDomainID) == 576, "offsetof pciDomainID");
static_assert(offsetof(cudaDeviceProp, tccDriver) == 580, "offsetof tccDriver");
static_assert(offsetof(cudaDeviceProp, asyncEngineCount) == 584, "offsetof asyncEngineCount");
static_assert(offsetof(cudaDeviceProp, unifiedAddressing) == 588, "offsetof unifiedAddressing");
static_assert(offsetof(cudaDeviceProp, memoryBusWidth) == 592, "offsetof memoryBusWidth");
static_assert(offsetof(cudaDeviceProp, l2CacheSize) == 596, "offsetof l2CacheSize");
static_assert(offsetof(cudaDeviceProp, persistingL2CacheMaxSize) == 600, "offsetof persistingL2CacheMaxSize");
static_assert(offsetof(cudaDeviceProp, maxThreadsPerMultiProcessor) == 604, "offsetof maxThreadsPerMultiProcessor");
static_assert(offsetof(cudaDeviceProp, sharedMemPerMultiprocessor) == 624, "offsetof sharedMemPerMultiprocessor");
static_assert(offsetof(cudaDeviceProp, regsPerMultiprocessor) == 632, "offsetof regsPerMultiprocessor");
static_assert(offsetof(cudaDeviceProp, managedMemory) == 636, "offsetof managedMemory");
static_assert(offsetof(cudaDeviceProp, cooperativeLaunch) == 668, "offsetof cooperativeLaunch");
static_assert(offsetof(cudaDeviceProp, sharedMemPerBlockOptin) == 672, "offsetof sharedMemPerBlockOptin");
static_assert(offsetof(cudaDeviceProp, maxBlocksPerMultiProcessor) == 688, "offsetof maxBlocksPerMultiProcessor");
static_assert(offsetof(cudaDeviceProp, accessPolicyMaxWindowSize) == 692, "offsetof accessPolicyMaxWindowSize");
static_assert(offsetof(cudaDeviceProp, reservedSharedMemPerBlock) == 696, "offsetof reservedSharedMemPerBlock");
static_assert(offsetof(cudaDeviceProp, memoryPoolsSupported) == 720, "offsetof memoryPoolsSupported");
static_assert(offsetof(cudaDeviceProp, clusterLaunch) == 748, "offsetof clusterLaunch");
static_assert(offsetof(cudaDeviceProp, unifiedFunctionPointers) == 752, "offsetof unifiedFunctionPointers");
static_assert(offsetof(cudaDeviceProp, deviceNumaConfig) == 756, "offsetof deviceNumaConfig");
static_assert(offsetof(cudaDeviceProp, deviceNumaId) == 760, "offsetof deviceNumaId");
static_assert(offsetof(cudaDeviceProp, hostNumaId) == 768, "offsetof hostNumaId");
static_assert(offsetof(cudaDeviceProp, gpuPciDeviceID) == 772, "offsetof gpuPciDeviceID");
static_assert(offsetof(cudaDeviceProp, gpuPciSubsystemID) == 776, "offsetof gpuPciSubsystemID");
static_assert(offsetof(cudaDeviceProp, hostNumaMultinodeIpcSupported) == 780, "offsetof hostNumaMultinodeIpcSupported");
static_assert(offsetof(cudaDeviceProp, reserved) == 784, "offsetof reserved");
// reserved[56] 占 784..1007（56*4=224，784+224=1008=sizeof）→ 前缀清零边界 = 784。

// ── 观测钩子的计数 ──────────────────────────────────────────────────────────
std::atomic<uint64_t>& LocalCallCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

// ── 字段填充宏：查一个设备属性并写进 prop 的某个标量 / 数组元素 ──────────────
//
// attr 传 **cudaDevAttr\* 枚举名**（其值与 CU_DEVICE_ATTRIBUTE_* 逐值相同，见 §二）。
// 双重 static_cast：cudaDeviceAttr → int → CUdevice_attribute（两枚举无继承关系，
// 经 int 中转是良定义的；值相同已实测）。失败即透传驱动错误码（设备已先校验过，
// 合法设备上这些查询都返回 0；此分支是「意外失败」的兜底）。
#define OC_FIELD_FROM_ATTR(field, attr)                                          \
  do {                                                                           \
    int oc_attr_val_ = 0;                                                        \
    const CUresult oc_attr_rc_ = api.device_get_attribute(                       \
        &oc_attr_val_, static_cast<CUdevice_attribute>(static_cast<int>(attr)),  \
        dev);                                                                    \
    if (oc_attr_rc_ != CUDA_SUCCESS) {                                           \
      return ToCudaError(oc_attr_rc_);                                           \
    }                                                                            \
    prop->field = static_cast<decltype(prop->field)>(oc_attr_val_);              \
  } while (0)

}  // namespace

namespace opencuda {
namespace cudart {

uint64_t DevicePropertiesLocalCallCount() {
  return LocalCallCounter().load(std::memory_order_relaxed);
}

}  // namespace cudart
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// 公开入口 1：cudaGetDeviceProperties
// ════════════════════════════════════════════════════════════════════════════
//
// 官方声明（cuda_runtime_api.h:1299）。校验顺序与官方实测一致（§一.1）：
//   ① 驱动初始化（ISSUE-0001：本符号可能是进程第一个 CUDA 调用）→ 失败 3；
//   ② prop==NULL → 1（**先判 prop**，即使 device 也非法）；
//   ③ 设备校验（用一个局部属性查询，**不写 prop**）→ 非法 101 且 prop 不动；
//   ④ 清零前缀 [0, offsetof(reserved)) + 逐字段填（name/uuid/totalMem/属性）；
//   ⑤ reserved[56] **不写**（与官方逐字节对齐）。
//
// ⚠ 签名写在一行（gen_forwarders.py 的行扫描要认出它是「已实现的强定义」）。
extern "C" cudaError_t cudaGetDeviceProperties(struct cudaDeviceProp* prop, int device) {
  OPENCUDA_RECORD_LOCAL(cudaGetDeviceProperties);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // ② prop 校验在**前**（官方实测：prop=NULL+device=-1 → 1，不是 101）。
  if (prop == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  const DriverDevicePropertiesApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const CUdevice dev = device;  // CUdevice == int（已 static_assert）

  // ③ 设备校验：**不写 prop**（官方实测：device 非法时 prop 保持原值）。
  //    用 warpSize(10) 探一次：非法设备 → 驱动回 CUDA_ERROR_INVALID_DEVICE(101)。
  {
    int probe = 0;
    const CUresult probe_rc = api.device_get_attribute(
        &probe, static_cast<CUdevice_attribute>(static_cast<int>(cudaDevAttrWarpSize)), dev);
    if (probe_rc != CUDA_SUCCESS) {
      return ToCudaError(probe_rc);
    }
  }

  // ④ 清零前缀：官方把 0..783 全写成确定值（含 name 尾部、padding），只留
  //    reserved[56]（784..1007）不动 → 我们对齐：清零 [0, offsetof(reserved))。
  std::memset(prop, 0, offsetof(cudaDeviceProp, reserved));

  // ── 特殊 API 字段 ────────────────────────────────────────────────────────
  // name：cuDeviceGetName 写「名字 + NUL」；前缀已清零 → NUL 之后保持 0
  //        （与官方实测一致：name 尾部 221 字节全 0）。
  {
    const CUresult rc =
        api.device_get_name(prop->name, static_cast<int>(sizeof(prop->name)), dev);
    if (rc != CUDA_SUCCESS) {
      return ToCudaError(rc);
    }
  }
  // uuid：驱动局部 CUuuid 接住 → memcpy 16 字节（不依赖 typedef 同一性）。
  {
    CUuuid u;
    std::memset(&u, 0, sizeof(u));
    const CUresult rc = api.device_get_uuid(&u, dev);
    if (rc != CUDA_SUCCESS) {
      return ToCudaError(rc);
    }
    std::memcpy(prop->uuid.bytes, u.bytes, sizeof(u.bytes));
  }
  // totalGlobalMem：cuDeviceTotalMem_v2（驱动侧没有对应的 cudaDevAttr）。
  {
    size_t total = 0;
    const CUresult rc = api.device_total_mem(&total, dev);
    if (rc != CUDA_SUCCESS) {
      return ToCudaError(rc);
    }
    prop->totalGlobalMem = total;
  }
  // luid[8] / luidDeviceNodeMask：非 Windows 平台未定义 → 官方填 0（实测）。
  //   前缀清零已使之为 0 → **不写**（与官方一致）。
  // unifiedFunctionPointers：**无对应属性**，官方本机实测填 0 → 前缀清零已使之为 0
  //   → **不写**（已知限制：无属性可查；若别机官方填非 0 会不一致，见报告）。

  // ── 直接查属性字段（cudaDevAttr 号 == CU_DEVICE_ATTRIBUTE 号，逐值相同）───
  // 顺序按 driver_types.h 结构体声明顺序，便于与头文件 / 报告逐行对照。
  OC_FIELD_FROM_ATTR(sharedMemPerBlock, cudaDevAttrMaxSharedMemoryPerBlock);          // 8
  OC_FIELD_FROM_ATTR(regsPerBlock, cudaDevAttrMaxRegistersPerBlock);                  // 12
  OC_FIELD_FROM_ATTR(warpSize, cudaDevAttrWarpSize);                                  // 10
  OC_FIELD_FROM_ATTR(memPitch, cudaDevAttrMaxPitch);                                  // 11
  OC_FIELD_FROM_ATTR(maxThreadsPerBlock, cudaDevAttrMaxThreadsPerBlock);              // 1
  OC_FIELD_FROM_ATTR(maxThreadsDim[0], cudaDevAttrMaxBlockDimX);                      // 2
  OC_FIELD_FROM_ATTR(maxThreadsDim[1], cudaDevAttrMaxBlockDimY);                      // 3
  OC_FIELD_FROM_ATTR(maxThreadsDim[2], cudaDevAttrMaxBlockDimZ);                      // 4
  OC_FIELD_FROM_ATTR(maxGridSize[0], cudaDevAttrMaxGridDimX);                         // 5
  OC_FIELD_FROM_ATTR(maxGridSize[1], cudaDevAttrMaxGridDimY);                         // 6
  OC_FIELD_FROM_ATTR(maxGridSize[2], cudaDevAttrMaxGridDimZ);                         // 7
  OC_FIELD_FROM_ATTR(totalConstMem, cudaDevAttrTotalConstantMemory);                  // 9
  OC_FIELD_FROM_ATTR(major, cudaDevAttrComputeCapabilityMajor);                       // 75
  OC_FIELD_FROM_ATTR(minor, cudaDevAttrComputeCapabilityMinor);                       // 76
  OC_FIELD_FROM_ATTR(textureAlignment, cudaDevAttrTextureAlignment);                  // 14
  OC_FIELD_FROM_ATTR(texturePitchAlignment, cudaDevAttrTexturePitchAlignment);        // 51
  OC_FIELD_FROM_ATTR(multiProcessorCount, cudaDevAttrMultiProcessorCount);            // 16
  OC_FIELD_FROM_ATTR(integrated, cudaDevAttrIntegrated);                              // 18
  OC_FIELD_FROM_ATTR(canMapHostMemory, cudaDevAttrCanMapHostMemory);                  // 19
  OC_FIELD_FROM_ATTR(maxTexture1D, cudaDevAttrMaxTexture1DWidth);                     // 21
  OC_FIELD_FROM_ATTR(maxTexture1DMipmap, cudaDevAttrMaxTexture1DMipmappedWidth);      // 77
  OC_FIELD_FROM_ATTR(maxTexture2D[0], cudaDevAttrMaxTexture2DWidth);                  // 22
  OC_FIELD_FROM_ATTR(maxTexture2D[1], cudaDevAttrMaxTexture2DHeight);                 // 23
  OC_FIELD_FROM_ATTR(maxTexture2DMipmap[0], cudaDevAttrMaxTexture2DMipmappedWidth);   // 73
  OC_FIELD_FROM_ATTR(maxTexture2DMipmap[1], cudaDevAttrMaxTexture2DMipmappedHeight);  // 74
  OC_FIELD_FROM_ATTR(maxTexture2DLinear[0], cudaDevAttrMaxTexture2DLinearWidth);      // 70
  OC_FIELD_FROM_ATTR(maxTexture2DLinear[1], cudaDevAttrMaxTexture2DLinearHeight);     // 71
  OC_FIELD_FROM_ATTR(maxTexture2DLinear[2], cudaDevAttrMaxTexture2DLinearPitch);      // 72
  OC_FIELD_FROM_ATTR(maxTexture2DGather[0], cudaDevAttrMaxTexture2DGatherWidth);      // 45
  OC_FIELD_FROM_ATTR(maxTexture2DGather[1], cudaDevAttrMaxTexture2DGatherHeight);     // 46
  OC_FIELD_FROM_ATTR(maxTexture3D[0], cudaDevAttrMaxTexture3DWidth);                  // 24
  OC_FIELD_FROM_ATTR(maxTexture3D[1], cudaDevAttrMaxTexture3DHeight);                 // 25
  OC_FIELD_FROM_ATTR(maxTexture3D[2], cudaDevAttrMaxTexture3DDepth);                  // 26
  OC_FIELD_FROM_ATTR(maxTexture3DAlt[0], cudaDevAttrMaxTexture3DWidthAlt);            // 47
  OC_FIELD_FROM_ATTR(maxTexture3DAlt[1], cudaDevAttrMaxTexture3DHeightAlt);           // 48
  OC_FIELD_FROM_ATTR(maxTexture3DAlt[2], cudaDevAttrMaxTexture3DDepthAlt);            // 49
  OC_FIELD_FROM_ATTR(maxTextureCubemap, cudaDevAttrMaxTextureCubemapWidth);           // 52
  OC_FIELD_FROM_ATTR(maxTexture1DLayered[0], cudaDevAttrMaxTexture1DLayeredWidth);    // 42
  OC_FIELD_FROM_ATTR(maxTexture1DLayered[1], cudaDevAttrMaxTexture1DLayeredLayers);   // 43
  OC_FIELD_FROM_ATTR(maxTexture2DLayered[0], cudaDevAttrMaxTexture2DLayeredWidth);    // 27
  OC_FIELD_FROM_ATTR(maxTexture2DLayered[1], cudaDevAttrMaxTexture2DLayeredHeight);   // 28
  OC_FIELD_FROM_ATTR(maxTexture2DLayered[2], cudaDevAttrMaxTexture2DLayeredLayers);   // 29
  OC_FIELD_FROM_ATTR(maxTextureCubemapLayered[0], cudaDevAttrMaxTextureCubemapLayeredWidth);   // 53
  OC_FIELD_FROM_ATTR(maxTextureCubemapLayered[1], cudaDevAttrMaxTextureCubemapLayeredLayers);  // 54
  OC_FIELD_FROM_ATTR(maxSurface1D, cudaDevAttrMaxSurface1DWidth);                     // 55
  OC_FIELD_FROM_ATTR(maxSurface2D[0], cudaDevAttrMaxSurface2DWidth);                  // 56
  OC_FIELD_FROM_ATTR(maxSurface2D[1], cudaDevAttrMaxSurface2DHeight);                 // 57
  OC_FIELD_FROM_ATTR(maxSurface3D[0], cudaDevAttrMaxSurface3DWidth);                  // 58
  OC_FIELD_FROM_ATTR(maxSurface3D[1], cudaDevAttrMaxSurface3DHeight);                 // 59
  OC_FIELD_FROM_ATTR(maxSurface3D[2], cudaDevAttrMaxSurface3DDepth);                  // 60
  OC_FIELD_FROM_ATTR(maxSurface1DLayered[0], cudaDevAttrMaxSurface1DLayeredWidth);    // 61
  OC_FIELD_FROM_ATTR(maxSurface1DLayered[1], cudaDevAttrMaxSurface1DLayeredLayers);   // 62
  OC_FIELD_FROM_ATTR(maxSurface2DLayered[0], cudaDevAttrMaxSurface2DLayeredWidth);    // 63
  OC_FIELD_FROM_ATTR(maxSurface2DLayered[1], cudaDevAttrMaxSurface2DLayeredHeight);   // 64
  OC_FIELD_FROM_ATTR(maxSurface2DLayered[2], cudaDevAttrMaxSurface2DLayeredLayers);   // 65
  OC_FIELD_FROM_ATTR(maxSurfaceCubemap, cudaDevAttrMaxSurfaceCubemapWidth);           // 66
  OC_FIELD_FROM_ATTR(maxSurfaceCubemapLayered[0], cudaDevAttrMaxSurfaceCubemapLayeredWidth);   // 67
  OC_FIELD_FROM_ATTR(maxSurfaceCubemapLayered[1], cudaDevAttrMaxSurfaceCubemapLayeredLayers);  // 68
  OC_FIELD_FROM_ATTR(surfaceAlignment, cudaDevAttrSurfaceAlignment);                  // 30
  OC_FIELD_FROM_ATTR(concurrentKernels, cudaDevAttrConcurrentKernels);                // 31
  OC_FIELD_FROM_ATTR(ECCEnabled, cudaDevAttrEccEnabled);                              // 32
  OC_FIELD_FROM_ATTR(pciBusID, cudaDevAttrPciBusId);                                  // 33
  OC_FIELD_FROM_ATTR(pciDeviceID, cudaDevAttrPciDeviceId);                            // 34
  OC_FIELD_FROM_ATTR(pciDomainID, cudaDevAttrPciDomainId);                            // 50
  OC_FIELD_FROM_ATTR(tccDriver, cudaDevAttrTccDriver);                                // 35
  OC_FIELD_FROM_ATTR(asyncEngineCount, cudaDevAttrAsyncEngineCount);                  // 40
  OC_FIELD_FROM_ATTR(unifiedAddressing, cudaDevAttrUnifiedAddressing);                // 41
  OC_FIELD_FROM_ATTR(memoryBusWidth, cudaDevAttrGlobalMemoryBusWidth);                // 37
  OC_FIELD_FROM_ATTR(l2CacheSize, cudaDevAttrL2CacheSize);                            // 38
  OC_FIELD_FROM_ATTR(persistingL2CacheMaxSize, cudaDevAttrMaxPersistingL2CacheSize);  // 108
  OC_FIELD_FROM_ATTR(maxThreadsPerMultiProcessor, cudaDevAttrMaxThreadsPerMultiProcessor);  // 39
  OC_FIELD_FROM_ATTR(streamPrioritiesSupported, cudaDevAttrStreamPrioritiesSupported); // 78
  OC_FIELD_FROM_ATTR(globalL1CacheSupported, cudaDevAttrGlobalL1CacheSupported);      // 79
  OC_FIELD_FROM_ATTR(localL1CacheSupported, cudaDevAttrLocalL1CacheSupported);        // 80
  OC_FIELD_FROM_ATTR(sharedMemPerMultiprocessor, cudaDevAttrMaxSharedMemoryPerMultiprocessor);  // 81
  OC_FIELD_FROM_ATTR(regsPerMultiprocessor, cudaDevAttrMaxRegistersPerMultiprocessor); // 82
  OC_FIELD_FROM_ATTR(managedMemory, cudaDevAttrManagedMemory);                        // 83
  OC_FIELD_FROM_ATTR(isMultiGpuBoard, cudaDevAttrIsMultiGpuBoard);                    // 84
  OC_FIELD_FROM_ATTR(multiGpuBoardGroupID, cudaDevAttrMultiGpuBoardGroupID);          // 85
  OC_FIELD_FROM_ATTR(hostNativeAtomicSupported, cudaDevAttrHostNativeAtomicSupported); // 86
  OC_FIELD_FROM_ATTR(pageableMemoryAccess, cudaDevAttrPageableMemoryAccess);          // 88
  OC_FIELD_FROM_ATTR(concurrentManagedAccess, cudaDevAttrConcurrentManagedAccess);    // 89
  OC_FIELD_FROM_ATTR(computePreemptionSupported, cudaDevAttrComputePreemptionSupported);  // 90
  OC_FIELD_FROM_ATTR(canUseHostPointerForRegisteredMem, cudaDevAttrCanUseHostPointerForRegisteredMem);  // 91
  OC_FIELD_FROM_ATTR(cooperativeLaunch, cudaDevAttrCooperativeLaunch);                // 95
  OC_FIELD_FROM_ATTR(sharedMemPerBlockOptin, cudaDevAttrMaxSharedMemoryPerBlockOptin); // 97
  OC_FIELD_FROM_ATTR(pageableMemoryAccessUsesHostPageTables, cudaDevAttrPageableMemoryAccessUsesHostPageTables);  // 100
  OC_FIELD_FROM_ATTR(directManagedMemAccessFromHost, cudaDevAttrDirectManagedMemAccessFromHost);  // 101
  OC_FIELD_FROM_ATTR(maxBlocksPerMultiProcessor, cudaDevAttrMaxBlocksPerMultiprocessor);  // 106
  OC_FIELD_FROM_ATTR(accessPolicyMaxWindowSize, cudaDevAttrMaxAccessPolicyWindowSize); // 109
  OC_FIELD_FROM_ATTR(reservedSharedMemPerBlock, cudaDevAttrReservedSharedMemoryPerBlock);  // 111
  OC_FIELD_FROM_ATTR(hostRegisterSupported, cudaDevAttrHostRegisterSupported);        // 99
  OC_FIELD_FROM_ATTR(sparseCudaArraySupported, cudaDevAttrSparseCudaArraySupported);  // 112
  OC_FIELD_FROM_ATTR(hostRegisterReadOnlySupported, cudaDevAttrHostRegisterReadOnlySupported);  // 113
  OC_FIELD_FROM_ATTR(timelineSemaphoreInteropSupported, cudaDevAttrTimelineSemaphoreInteropSupported);  // 114
  OC_FIELD_FROM_ATTR(memoryPoolsSupported, cudaDevAttrMemoryPoolsSupported);          // 115
  OC_FIELD_FROM_ATTR(gpuDirectRDMASupported, cudaDevAttrGPUDirectRDMASupported);      // 116
  OC_FIELD_FROM_ATTR(gpuDirectRDMAFlushWritesOptions, cudaDevAttrGPUDirectRDMAFlushWritesOptions);  // 117
  OC_FIELD_FROM_ATTR(gpuDirectRDMAWritesOrdering, cudaDevAttrGPUDirectRDMAWritesOrdering);  // 118
  OC_FIELD_FROM_ATTR(memoryPoolSupportedHandleTypes, cudaDevAttrMemoryPoolSupportedHandleTypes);  // 119
  OC_FIELD_FROM_ATTR(deferredMappingCudaArraySupported, cudaDevAttrDeferredMappingCudaArraySupported);  // 121
  OC_FIELD_FROM_ATTR(ipcEventSupported, cudaDevAttrIpcEventSupport);                  // 125
  OC_FIELD_FROM_ATTR(clusterLaunch, cudaDevAttrClusterLaunch);                        // 120
  // unifiedFunctionPointers：无属性 → 留 0（前缀清零），见上。
  OC_FIELD_FROM_ATTR(deviceNumaConfig, cudaDevAttrNumaConfig);                        // 130
  OC_FIELD_FROM_ATTR(deviceNumaId, cudaDevAttrNumaId);                                // 131
  OC_FIELD_FROM_ATTR(mpsEnabled, cudaDevAttrMpsEnabled);                              // 133
  OC_FIELD_FROM_ATTR(hostNumaId, cudaDevAttrHostNumaId);                              // 134
  OC_FIELD_FROM_ATTR(gpuPciDeviceID, cudaDevAttrGpuPciDeviceId);                      // 139
  OC_FIELD_FROM_ATTR(gpuPciSubsystemID, cudaDevAttrGpuPciSubsystemId);                // 140
  OC_FIELD_FROM_ATTR(hostNumaMultinodeIpcSupported, cudaDevAttrHostNumaMultinodeIpcSupported);  // 143

  // ⑤ reserved[56] **不写**（官方实测不写它；前缀清零只到 offsetof(reserved)=784）。

  return cudaSuccess;
}

// ════════════════════════════════════════════════════════════════════════════
// 公开入口 2：cudaChooseDevice —— **显式转发**（PM 决策 (b) · 2026-12-05）
// ════════════════════════════════════════════════════════════════════════════
//
// 官方声明（cuda_runtime_api.h:1584）。只返回 cudaSuccess / cudaErrorInvalidValue；
// 出参 *device = 「属性最匹配 *prop 的设备号」。
//
// ── 为什么这个符号**只能转发**、不自研（PM 决策 + 实测依据）──────────────────
//
//   ① 官方的「最佳匹配」**打分算法未公开**，且**单卡机无法反推**。本机
//      （RTX 4070 Laptop · 单卡 · 2026-12-05）实测：device=NULL→1、prop=NULL→1、
//      both=NULL→1；**任意**合法 prop（全 0 / 完整副本 / sm_70+4GB「别的卡」/
//      mpCount=999 / major=99 / name=本机 / uuid=本机 … 共 13 组）→ 0 且 *device=0。
//      因为**只有一个设备可挑**，「挑谁」的信息量为零 → **测不出打分规律**。
//   ② **任何**实现（包括本 Agent 一度写过的「保守启发式」）在**多卡**上都是**猜**；
//      而「选错 GPU」是**静默的正确性 bug**（框架会在错误的设备上跑、完全不报错）
//      → 比转发**更糟**（转发至少保证行为 == 官方）。
//   ③ 与本项目 **ISSUE-0003** 判例一致：**测不出来的行为不要发明**
//      （AGENTS.md §11.4「不要猜」）。
//   ④ AGENTS.md §3.4 第 5 条允许「转发 + 记录在案的原因」作为**合法终局**
//      → 原因记在这里（+ docs/reports/surface/SA-0046.md §7 的 13 组实测）。
//
// ── 形态：**强定义（T）+ 实现体 = 转发**（与 cudaMemcpyToSymbol / SA-0050 B 组同形）──
//
//   ⚠️ 这**不是**「自动弱桩（W）」（gen_forwarders.py 给「没实现的符号」生成的那种）。
//   这里是**我们自己写 extern "C" 强定义**、实现体调 OPENCUDA_FORWARD_CUDA 转发官方
//   → nm -D 里它仍是 **T（强定义）**，但**行为 == 官方**。与弱桩的区别：弱桩是自动
//   生成的、**没地方写「为什么只转发」**；强定义让我们能**把头注释里的原因留下**
//   （上面 ①~④）。→ 它**不进**「永久转发清单 W」，属「我们实现的、但实现就是转发」
//   这一类（同 __cudaRegisterHostVar / cudaMemcpyToSymbol）。
//
//   EnsureDriverInitialized() 按 PM 要求先调（与本文件 cudaGetDeviceProperties 同口径；
//   幂等。纯转发下官方 runtime 自会惰性初始化 → 这一步是**防御性冗余**，不改变任何
//   可测行为）。OPENCUDA_FORWARD_CUDA 自带「转发」打点（coverage 记 forwarded=true），
//   故**不**再调 OPENCUDA_RECORD_LOCAL（那是「本地实现」口径）。
//
// ⚠ 签名写在一行（gen_forwarders.py 的行扫描要认出它是「已实现的强定义」）。
extern "C" cudaError_t cudaChooseDevice(int* device, const struct cudaDeviceProp* prop) {
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return OPENCUDA_FORWARD_CUDA(cudaChooseDevice, device, prop);
}
