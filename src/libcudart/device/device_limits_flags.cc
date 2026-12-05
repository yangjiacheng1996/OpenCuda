// OpenCuda · libcudart · device · limit / cache / shared-mem / device-flags /
// 初始化 / PCI 总线 / 指针属性（12 个符号）的实现
//
// 任务：T-m7-device-limits-flags-pci-pointerattrs · SA-0045（阶段 2 · E3a）
//
// ════════════════════════════════════════════════════════════════════════════
// 一、官方声明的出处（只抄行号，不抄内容 —— AGENTS.md §7.2 净室）
// ════════════════════════════════════════════════════════════════════════════
//
// runtime 侧（/usr/local/cuda-13.0/include/cuda_runtime_api.h）：
//   cudaDeviceSetLimit            :438    cudaDeviceGetLimit           :474
//   cudaDeviceGetCacheConfig      :531    cudaDeviceSetCacheConfig     :612
//   cudaDeviceGetByPCIBusId       :639    cudaDeviceGetPCIBusId        :669
//   cudaDeviceGetSharedMemConfig  :1055（__CUDA_DEPRECATED）
//   cudaDeviceSetSharedMemConfig  :1101（__CUDA_DEPRECATED）
//   cudaInitDevice                :1613   cudaSetDeviceFlags           :1782
//   cudaGetDeviceFlags            :1827   cudaPointerGetAttributes     :8446
// 驱动侧（/usr/local/cuda-13.0/include/cuda.h）：
//   cuCtxSetLimit :6752（limit, value）  cuCtxGetLimit :6794（pvalue, limit）
//     ⚠ **两个的参数顺序相反**
//   cuCtxGetCacheConfig :6838   cuCtxSetCacheConfig :6890
//   cuCtxGetSharedMemConfig :7218 / cuCtxSetSharedMemConfig :7273（都 __CUDA_DEPRECATED）
//   cuCtxGetFlags :6528         cuCtxSetFlags :6558
//   cuDevicePrimaryCtxSetFlags :6033（:151 有 #define → _v2）
//   cuDeviceGetByPCIBusId :9185 cuDeviceGetPCIBusId :9217
//   cuPointerGetAttributes :14896
// 枚举（driver_types.h）：cudaLimit 0x00..0x06（7 个）；cudaFuncCache 0..3；
//   cudaSharedMemConfig 0..2；设备 flags 常量 :134-146；
//   cudaInitDeviceFlagsAreValid=0x01 :167；cudaInvalidDeviceId=-2。
// 枚举（cuda.h）：CUlimit 0x00..0x09 + CU_LIMIT_MAX（0x07/0x08/0x09 只能查）；
//   CUfunc_cache 0..3；CUsharedconfig 0..2；CUmemorytype HOST=1/DEVICE=2/ARRAY=3/UNIFIED=4。
// 结构体：cudaPointerAttributes 的**真实定义**在 driver_types.h:1618
//   （cuda_runtime_api.h:8397 那份是文档注释里的示例，不是定义！）：
//   type(4) + device(4) + devicePointer(8) + hostPointer(8) + reserved[8](64) = 88 字节。
//
// ════════════════════════════════════════════════════════════════════════════
// 二、为什么 limit/cache/shared-mem 是 context 级直通（§8.3 的实测结论）
// ════════════════════════════════════════════════════════════════════════════
//
// 驱动侧**没有** cuDeviceGetLimit / cuDeviceSetLimit / cuDeviceGetCacheConfig /
// cuDeviceGetSharedMemConfig（nm 实测 /usr/lib/wsl/lib/libcuda.so.1）—— 只有
// context 级的 cuCtx*。runtime 侧却是 device 级（无 device 参数）。实测
// （2026-12-05 · CUDA 13.0 · RTX 4070 Laptop sm_89 · 单卡 · 每场景独立进程）：
//
//   * 官方 cudaDeviceGetLimit / cudaDeviceSetLimit / cudaDeviceGetCacheConfig
//     读写的都是**当前 context**：cuCtxCreate_v2 建一个非 primary 的 ctx2 并
//     cuCtxPushCurrent_v2 后，在 ctx2 上用驱动直写一个 distinctive 值，官方
//     runtime 的 Get 立刻读回该值；官方 Set 也写进了 ctx2（rc=0，无 49）。
//   * cache/shared-mem 的 Set 在 ctx2-current 下同样 rc=0（无 49 检查）。
//   * 官方对这些符号的惰性初始化 = cuInit + retain(0) + setCurrent
//     （fresh 进程首调后：primary active=1、current 非 nil）
//     → 与共享工具 EnsureDriverInitialized() 的足迹一致 → 可以用它。
//
// → 直通 cuCtx*（当前 context 语义）即与官方逐项一致。
//
// ════════════════════════════════════════════════════════════════════════════
// 三、flags / InitDevice 的官方流程（全部实测反推，数据见 surface/SA-0045.md）
// ════════════════════════════════════════════════════════════════════════════
//
// 【cudaGetDeviceFlags(flags)】
//   ① cuInit（实测：fresh 进程首调后驱动已初始化，但 primary **active=0**、
//      current=**nil** → 官方只做 cuInit，不 retain、不 setCurrent）；
//   ② flags==NULL → 1（cuInit 之后才返回 1 —— 足迹实测）；
//   ③ 有 current context → cuCtxGetFlags 的值原样返回（实测：push 非 primary
//      ctx2 后读回 ctx2 的 flags）；
//   ④ 无 current context → (cuDevicePrimaryCtxGetState(0).saved & 0x9f) | 0x08。
//      0x9f = 调度位(0x07)+MapHost(0x08)+LmemResizeToMax(0x10)+SyncMemops(0x80)
//      —— 实测 saved=0x20/0x40 时读回 0x08（这两位被丢弃）、saved=0x4→0xc、
//      saved=0x84→0x8c、saved=0x90→0x98、saved=0x80→0x88、saved=0x0→0x8。
//      设备号取 0（单卡基线；无 current context 时官方没有可查的「当前设备」）。
//
// 【cudaSetDeviceFlags(X)】实测流程（顺序敏感，每一步都有足迹证据）：
//   ① cuInit（实测：fresh 调 X=0x9f（非法）后驱动已初始化但 active=0/cur=nil）；
//   ② **预校验 X**：调度位多于一（popcount(X&0x07)>1）或 X 有 0xff 以上的位
//      → 1，且**不做任何初始化副作用**（②在③前 —— X=0x100 fresh 调用后
//      active=0/cur=nil）。该规则与驱动 cuCtxSetFlags 的校验在全部 20+ 个
//      实测值上逐值一致（含 0x9f/0x05/0x03/0x06/0x07/0xff/0x100/0x80000000
//      拒绝，0x00..0x04/0x08/0x10/0x20/0x40/0x80/0x88/0x90/0x84/0x18/0x98/
//      0x09/0x11/0x82/0xa0 接受）。
//   ③ current==nil → retain(primary of 0) + setCurrent（实测：fresh Set(4)
//      与 InitDevice 后 Set(4) 都会把 primary 变成 current）；
//   ④ current≠nil 且 current≠primary(0) → **49**（cudaErrorIncompatibleDriver-
//      Context；实测：push 驱动建的 ctx2 后 Set(4) → 49，且任何状态都不变）；
//   ⑤ cuCtxSetFlags(X)：rc≠0 → 透传（X 的校验实际由驱动再做一遍，双保险）；
//   ⑥ cuDevicePrimaryCtxSetFlags_v2(0, X & ~0x08)，**返回码忽略**（实测：
//      X=0x88 时驱动 PSCSF 返回 1 但官方 Set 返回 0；X&~0x08 去掉 MapHost 位
//      —— PSCSF 拒收任何带 0x08 的值，实测 PSCSF(0x08)/PSCSF(0x88) → 1）。
//   最终状态（实测）：primary.saved = X & ~0x08（经⑥或⑤的副作用），
//   live flags = (X & 0x9f) | (old_live & 0x08)（⑤的效果，驱动内部规则）。
//
// 【cudaInitDevice(dev, df, flags)】实测流程：
//   ① cuInit；
//   ② cuDevicePrimaryCtxRetain(dev)：rc≠0 → 透传（dev 非法 → 101；**设备校验
//      在 df 校验之前** —— 实测 (99, 0xdeadbeef, 0xdead) → 101）；
//      retain 只激活 primary（active=1），**不** setCurrent（实测 cur=nil）；
//   ③ (flags & 0x01)（cudaInitDeviceFlagsAreValid）时：
//      先记住 old=current；setCurrent(primary)；
//      rc2 = cuDevicePrimaryCtxSetFlags_v2(dev, df & ~0x08)；
//      rc2==0 → setCurrent(old) 复位（old==nil 时 cuCtxSetCurrent(NULL)
//      实测能清除 current，rc=0）；rc2≠0 → **不复位**（实测失败路径后
//      cur=primary 非 nil —— 官方如此，本实现照做）；返回 map(rc2)。
//      df 的校验由 PSCSF 完成（0x100/0x07/0x9f/0x80000000 → 1；0x88→掩码后
//      0x80 → 0；0x20/0x84/0x90/0x04/0x08→0），flags 的其它位**不校验**
//      （实测 flags=0x2/0x100/0x80000000 + df=0 → 0）；flags&1==0 时 df
//      **整体忽略**（实测 df=0xdeadbeef + flags=0 → 0）。
//
// ════════════════════════════════════════════════════════════════════════════
// 四、PCI 两个符号：纯直通 + 只 cuInit（实测）
// ════════════════════════════════════════════════════════════════════════════
//
//   * 官方与驱动在**全部**边界输入上返回码与 buf 字节逐项相同：
//     len≥13 → 0 + "0000:01:00.0"+NUL；len=12/8/2/1 → 1 + 截断串+NUL
//     （写 min(len-1,11) 个字符）；len=0 → 1 + 不写；len=-5 → 1 + 写 12 字节；
//     dev 非法 → 101 + buf 不写；buf=NULL → 1（**先于** dev 校验）；
//     GetByPCIBusId：真实 id/小写/前导空格/坏尾巴 → 0 + dev 写出；
//     不存在 → 101；短串/空串/NULL id → 1；出参 dev=NULL → 1（官方不崩）；
//     失败时 dev 出参**不被写**。
//   * fresh 进程首调的足迹：只 cuInit（primary active=0、current=nil）
//     → **不用** EnsureDriverInitialized()（它会 retain+setCurrent，足迹不同）。
//
// ════════════════════════════════════════════════════════════════════════════
// 五、cudaPointerGetAttributes：为什么是「强定义 + 内部转发」
// ════════════════════════════════════════════════════════════════════════════
//
//   * 实测（本机制 = WSL2 · 驱动 617.14）：驱动的 cuPointerGetAttributes 是
//     **桩** —— 对合法 cuMemAlloc_v2 分配、cudaMalloc/cudaMallocHost/
//     cudaMallocManaged 分配、栈指针、0x1，**21 个属性逐个查 + 一次查 4 个**，
//     全部返回 1（CUDA_ERROR_INVALID_VALUE）。
//   * 而官方 runtime 对同样的指针返回完整正确的属性（设备指针 →
//     type=2/device=0/dp=ptr/hp=nil；cudaMallocHost → type=1/dp=hp=UVA 别名；
//     cudaMallocManaged → type=3；栈/0x1/已释放/NULL/cudaArray 句柄 →
//     type=0(Unregistered)/device=-2(cudaInvalidDeviceId)/dp=nil/hp=ptr）。
//     → 官方用的是 **runtime 内部登记表**，不是驱动 API。
//   * 自研复刻登记表不可行：登记表由 cudaMalloc / cudaMallocHost /
//     cudaMallocManaged / cudaHostRegister 等**分配族**维护，而那些文件不在本
//     任务白名单里（AGENTS.md §1.9：公共文件变更由 PM 统一处理）。
//   * 本项目的分配族（cudaMalloc 等）**全部是「强定义 + 内部转发官方」**
//     （memory_alloc.cc 用 OPENCUDA_FORWARD_CUDA）→ 所有分配都记在官方改名
//     副本的登记表里 → 本符号转发官方即对**任何**经本产物分配的指针给出与
//     官方逐字段一致的答案（含 reserved[8] 的官方栈垃圾行为 —— 官方不写
//     0、写自己的栈残留，实测同进程两次调用 64 字节里差 2 字节，**不可逐
//     字节复现**，转发是唯一能保持该行为一致的方式）。
//   * 依据：AGENTS.md §3.4 第 5 条 / §4.5「无法自研的符号长期转发并逐个记录
//     原因」；先例：__cudaRegisterHostVar、10 个 _ptds（full_surface.csv notes）。
//
// ════════════════════════════════════════════════════════════════════════════
// 六、与官方不同的地方（如实记录）
// ════════════════════════════════════════════════════════════════════════════
//
//   1. cudaPointerGetAttributes：内部转发（见 §五）—— 返回值与出参**逐字段
//      一致**（同一个官方实现在 answering），不算行为差异，但 binding 语义上
//      它是「T + 内部转发」而不是「T + 自研」。
//   2. 多 GPU 假设：Get/SetDeviceFlags 与 GetDeviceFlags 的 primary 查询固定
//      用设备 0（单卡基线；多卡时官方按「当前设备」查 —— 本机制只承诺锁定
//      组合，AGENTS.md §3.3）。
//   3. InitDevice 的 retain 引用**缓存不释放**（每设备至多一份引用，有界；
//      与 SA-0037 同一理由：官方是否每次调用都 retain 不可观测，缓存只影响
//      引用计数这一个不可见量）。
//
// 其余全部路径（返回码、出参写入语义、状态副作用）与官方**逐项一致**
// （实测表：docs/reports/surface/SA-0045.md）。

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <dlfcn.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/driver_init.h"
#include "common/last_error.h"
#include "libcudart/device/device_limits_flags.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

// ── 驱动 API 的函数指针类型（自己写，不依赖 cuda.h 的宏）──────────────────
//
// ⚠ cuda.h:151 把 cuDevicePrimaryCtxSetFlags #define 到 _v2；本文件用**字符串**
//   dlsym，绕开那些宏。
using DriverInitFn = CUresult (*)(unsigned int);
using DriverCtxGetCurrentFn = CUresult (*)(CUcontext*);
using DriverCtxSetCurrentFn = CUresult (*)(CUcontext);
using DriverPrimaryCtxRetainFn = CUresult (*)(CUcontext*, CUdevice);
using DriverPrimaryCtxGetStateFn = CUresult (*)(CUdevice, unsigned int*, int*);
using DriverPrimaryCtxSetFlagsFn = CUresult (*)(CUdevice, unsigned int);
using DriverCtxGetFlagsFn = CUresult (*)(unsigned int*);
using DriverCtxSetFlagsFn = CUresult (*)(unsigned int);
using DriverCtxGetLimitFn = CUresult (*)(size_t*, CUlimit);
using DriverCtxSetLimitFn = CUresult (*)(CUlimit, size_t);
using DriverCtxGetCacheConfigFn = CUresult (*)(CUfunc_cache*);
using DriverCtxSetCacheConfigFn = CUresult (*)(CUfunc_cache);
using DriverCtxGetSharedMemConfigFn = CUresult (*)(CUsharedconfig*);
using DriverCtxSetSharedMemConfigFn = CUresult (*)(CUsharedconfig);
using DriverGetPCIBusIdFn = CUresult (*)(char*, int, CUdevice);
using DriverGetByPCIBusIdFn = CUresult (*)(CUdevice*, const char*);

// 驱动 API 的入口集合（全部 dlsym，构建期不链接）。
struct DriverDeviceLimitsApi {
  DriverInitFn init = nullptr;
  DriverCtxGetCurrentFn ctx_get_current = nullptr;
  DriverCtxSetCurrentFn ctx_set_current = nullptr;
  DriverPrimaryCtxRetainFn primary_ctx_retain = nullptr;
  DriverPrimaryCtxGetStateFn primary_ctx_get_state = nullptr;
  DriverPrimaryCtxSetFlagsFn primary_ctx_set_flags = nullptr;
  DriverCtxGetFlagsFn ctx_get_flags = nullptr;
  DriverCtxSetFlagsFn ctx_set_flags = nullptr;
  DriverCtxGetLimitFn ctx_get_limit = nullptr;
  DriverCtxSetLimitFn ctx_set_limit = nullptr;
  DriverCtxGetCacheConfigFn ctx_get_cache_config = nullptr;
  DriverCtxSetCacheConfigFn ctx_set_cache_config = nullptr;
  DriverCtxGetSharedMemConfigFn ctx_get_shared_mem_config = nullptr;
  DriverCtxSetSharedMemConfigFn ctx_set_shared_mem_config = nullptr;
  DriverGetPCIBusIdFn device_get_pci_bus_id = nullptr;
  DriverGetByPCIBusIdFn device_get_by_pci_bus_id = nullptr;
  bool ok = false;
};

// dlopen libcuda.so.1（进程内只做一次）。
// ⚠ RTLD_LOCAL；⚠ 用**库名**不用绝对路径（与 ipc_p2p.cc / driver_init.h 同一套；
//   AGENTS.md §8.2 禁止 src/ 里出现硬编码绝对路径）。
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
const DriverDeviceLimitsApi& GetDriverApi() {
  static DriverDeviceLimitsApi api;
  static std::once_flag once;
  std::call_once(once, []() {
    void* handle = DriverHandle();
    if (handle == nullptr) {
      return;
    }
    api.init = reinterpret_cast<DriverInitFn>(dlsym(handle, "cuInit"));
    api.ctx_get_current =
        reinterpret_cast<DriverCtxGetCurrentFn>(dlsym(handle, "cuCtxGetCurrent"));
    api.ctx_set_current = reinterpret_cast<DriverCtxSetCurrentFn>(dlsym(handle, "cuCtxSetCurrent"));
    api.primary_ctx_retain =
        reinterpret_cast<DriverPrimaryCtxRetainFn>(dlsym(handle, "cuDevicePrimaryCtxRetain"));
    api.primary_ctx_get_state =
        reinterpret_cast<DriverPrimaryCtxGetStateFn>(dlsym(handle, "cuDevicePrimaryCtxGetState"));
    // cuda.h:151 的 #define 指向 _v2 → 优先 _v2；若某驱动只有基名则退回。
    api.primary_ctx_set_flags =
        reinterpret_cast<DriverPrimaryCtxSetFlagsFn>(dlsym(handle, "cuDevicePrimaryCtxSetFlags_v2"));
    if (api.primary_ctx_set_flags == nullptr) {
      api.primary_ctx_set_flags =
          reinterpret_cast<DriverPrimaryCtxSetFlagsFn>(dlsym(handle, "cuDevicePrimaryCtxSetFlags"));
    }
    api.ctx_get_flags = reinterpret_cast<DriverCtxGetFlagsFn>(dlsym(handle, "cuCtxGetFlags"));
    api.ctx_set_flags = reinterpret_cast<DriverCtxSetFlagsFn>(dlsym(handle, "cuCtxSetFlags"));
    api.ctx_get_limit = reinterpret_cast<DriverCtxGetLimitFn>(dlsym(handle, "cuCtxGetLimit"));
    api.ctx_set_limit = reinterpret_cast<DriverCtxSetLimitFn>(dlsym(handle, "cuCtxSetLimit"));
    api.ctx_get_cache_config =
        reinterpret_cast<DriverCtxGetCacheConfigFn>(dlsym(handle, "cuCtxGetCacheConfig"));
    api.ctx_set_cache_config =
        reinterpret_cast<DriverCtxSetCacheConfigFn>(dlsym(handle, "cuCtxSetCacheConfig"));
    api.ctx_get_shared_mem_config =
        reinterpret_cast<DriverCtxGetSharedMemConfigFn>(dlsym(handle, "cuCtxGetSharedMemConfig"));
    api.ctx_set_shared_mem_config =
        reinterpret_cast<DriverCtxSetSharedMemConfigFn>(dlsym(handle, "cuCtxSetSharedMemConfig"));
    api.device_get_pci_bus_id =
        reinterpret_cast<DriverGetPCIBusIdFn>(dlsym(handle, "cuDeviceGetPCIBusId"));
    api.device_get_by_pci_bus_id =
        reinterpret_cast<DriverGetByPCIBusIdFn>(dlsym(handle, "cuDeviceGetByPCIBusId"));
    api.ok = api.init != nullptr && api.ctx_get_current != nullptr &&
             api.ctx_set_current != nullptr && api.primary_ctx_retain != nullptr &&
             api.primary_ctx_get_state != nullptr && api.primary_ctx_set_flags != nullptr &&
             api.ctx_get_flags != nullptr && api.ctx_set_flags != nullptr &&
             api.ctx_get_limit != nullptr && api.ctx_set_limit != nullptr &&
             api.ctx_get_cache_config != nullptr && api.ctx_set_cache_config != nullptr &&
             api.ctx_get_shared_mem_config != nullptr && api.ctx_set_shared_mem_config != nullptr &&
             api.device_get_pci_bus_id != nullptr && api.device_get_by_pci_bus_id != nullptr;
  });
  return api;
}

// ── 只需 cuInit 的初始化（PCI 族 / flags 族 / InitDevice 用）───────────────
//
// ⚠ 与 ::opencuda::common::EnsureDriverInitialized() 的区别：那个还会
//   retain(primary of 0) + setCurrent；官方对 PCI 族 / GetDeviceFlags 的惰性
//   初始化**只到 cuInit**（实测足迹：active=0 / cur=nil）→ 这里不能多用。
//   cuInit(0) 幂等（driver_init.h §三 实测）。
bool DriverInitOnly() {
  const DriverDeviceLimitsApi& api = GetDriverApi();
  return api.ok && api.init != nullptr && api.init(0) == CUDA_SUCCESS;
}

// ── CUresult → cudaError_t ──────────────────────────────────────────────────
//
// 与 ipc_p2p.cc 同一套：具名码逐个 static_assert 钉死同值，其余走 default
// 透传（驱动的 215/800 等码在 runtime 枚举里同名同值，实测）。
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
// 本批实测会透传的三个码（驱动的 CUresult 枚举里没有具名，但数值与 runtime
// 枚举逐个相同 —— 实测：get(9)→215、set(7/8)→800、非 primary ctx 上 Set→49）。
static_assert(static_cast<int>(cudaErrorIncompatibleDriverContext) == 49,
              "cudaErrorIncompatibleDriverContext 必须是 49");
static_assert(static_cast<int>(cudaErrorUnsupportedLimit) == 215,
              "cudaErrorUnsupportedLimit 必须是 215");
static_assert(static_cast<int>(cudaErrorNotPermitted) == 800,
              "cudaErrorNotPermitted 必须是 800");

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
      default:
        // 215 / 800 / 49 等：两套枚举数值逐个相同（上面已 static_assert 钉死
        // 本批会用到的三个；其余按同一约定透传）。
        return static_cast<cudaError_t>(static_cast<int>(result));
    }
  }();
  ::opencuda::error::SetThreadLastError(oc_mapped_);
  return oc_mapped_;
}

// ── 常量（出处见文件头 §一）────────────────────────────────────────────────
constexpr unsigned kScheduleMask = 0x07u;         // cudaDeviceScheduleMask
constexpr unsigned kMapHostBit = 0x08u;           // cudaDeviceMapHost
constexpr unsigned kInitDeviceFlagsAreValid = 0x01u;  // driver_types.h:167
// 实测反推的「live flags 保留位」：调度(0x07)+MapHost(0x08)+Lmem(0x10)+
// SyncMemops(0x80)。0x20/0x40 会被驱动丢弃（实测 saved=0x20 → 读回 0x08）。
constexpr unsigned kLiveFlagMask = 0x9fu;
// 单卡基线：无 current context 时查 primary 状态用设备 0（§六.2）。
constexpr int kPrimaryStateDevice = 0;

// ── cudaSetDeviceFlags 的预校验规则（实测 R 规则，§三【cudaSetDeviceFlags】②）──
bool DeviceFlagsAcceptable(unsigned int x) {
  // 调度位多于一 → 拒绝（0x05/0x03/0x06/0x07/0x9f/0xff 实测全拒）。
  const unsigned sched = x & kScheduleMask;
  if ((sched & (sched - 1u)) != 0u) {
    return false;
  }
  // 0xff 以上的位 → 拒绝（0x100/0x80000000 实测全拒）。
  if ((x & ~0xffu) != 0u) {
    return false;
  }
  return true;
}

// ── 设备 primary context 句柄（**带缓存**，引用故意不释放）─────────────────
//
// 与 SA-0037 同一模式：每设备至多 retain 一次（有界）；失败时把驱动的原始
// 错误码带出去（设备非法 → 101，不能一律翻译成「设备非法」以外的码）。
CUcontext PrimaryHandle(int device, CUresult* out_result) {
  static std::mutex mutex;
  static std::vector<std::pair<int, CUcontext>> cache;

  const DriverDeviceLimitsApi& api = GetDriverApi();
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
  const CUresult rc = api.primary_ctx_retain(&ctx, device);
  if (rc != CUDA_SUCCESS) {
    if (out_result != nullptr) {
      *out_result = rc;
    }
    return nullptr;
  }
  cache.emplace_back(device, ctx);
  return ctx;
}

// ── 观测钩子的计数 ──────────────────────────────────────────────────────────
std::atomic<uint64_t>& LocalCallCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

// ── 枚举逐值核对（**逐个**钉死，不靠肉眼）──────────────────────────────────
//
// cudaLimit(0x00..0x06) ↔ CUlimit(0x00..0x06)：前 7 个逐个相同。
// ⚠ CUlimit 还有 0x07/0x08/0x09（SHMEM_SIZE / CIG_ENABLED /
//   CIG_SHMEM_FALLBACK_ENABLED）与 CU_LIMIT_MAX —— runtime 枚举没有对应值，
//   但实测官方 Get 对 7/8 直通驱动（rc=0）、对 9 透传 215 → 本实现同样
//   直通（调用方强转就能到达；不拦截）。
static_assert(static_cast<int>(cudaLimitStackSize) == static_cast<int>(CU_LIMIT_STACK_SIZE),
              "cudaLimitStackSize 必须与 CU_LIMIT_STACK_SIZE 同值");
static_assert(static_cast<int>(cudaLimitPrintfFifoSize) ==
                  static_cast<int>(CU_LIMIT_PRINTF_FIFO_SIZE),
              "cudaLimitPrintfFifoSize 必须与 CU_LIMIT_PRINTF_FIFO_SIZE 同值");
static_assert(static_cast<int>(cudaLimitMallocHeapSize) ==
                  static_cast<int>(CU_LIMIT_MALLOC_HEAP_SIZE),
              "cudaLimitMallocHeapSize 必须与 CU_LIMIT_MALLOC_HEAP_SIZE 同值");
static_assert(static_cast<int>(cudaLimitDevRuntimeSyncDepth) ==
                  static_cast<int>(CU_LIMIT_DEV_RUNTIME_SYNC_DEPTH),
              "cudaLimitDevRuntimeSyncDepth 必须与 CU_LIMIT_DEV_RUNTIME_SYNC_DEPTH 同值");
static_assert(static_cast<int>(cudaLimitDevRuntimePendingLaunchCount) ==
                  static_cast<int>(CU_LIMIT_DEV_RUNTIME_PENDING_LAUNCH_COUNT),
              "cudaLimitDevRuntimePendingLaunchCount 必须与 CU_LIMIT_DEV_RUNTIME_PENDING_LAUNCH_COUNT 同值");
static_assert(static_cast<int>(cudaLimitMaxL2FetchGranularity) ==
                  static_cast<int>(CU_LIMIT_MAX_L2_FETCH_GRANULARITY),
              "cudaLimitMaxL2FetchGranularity 必须与 CU_LIMIT_MAX_L2_FETCH_GRANULARITY 同值");
static_assert(static_cast<int>(cudaLimitPersistingL2CacheSize) ==
                  static_cast<int>(CU_LIMIT_PERSISTING_L2_CACHE_SIZE),
              "cudaLimitPersistingL2CacheSize 必须与 CU_LIMIT_PERSISTING_L2_CACHE_SIZE 同值");

// cudaFuncCache ↔ CUfunc_cache：四个值逐个相同。
static_assert(static_cast<int>(cudaFuncCachePreferNone) ==
                  static_cast<int>(CU_FUNC_CACHE_PREFER_NONE),
              "cudaFuncCachePreferNone 必须与 CU_FUNC_CACHE_PREFER_NONE 同值");
static_assert(static_cast<int>(cudaFuncCachePreferShared) ==
                  static_cast<int>(CU_FUNC_CACHE_PREFER_SHARED),
              "cudaFuncCachePreferShared 必须与 CU_FUNC_CACHE_PREFER_SHARED 同值");
static_assert(static_cast<int>(cudaFuncCachePreferL1) ==
                  static_cast<int>(CU_FUNC_CACHE_PREFER_L1),
              "cudaFuncCachePreferL1 必须与 CU_FUNC_CACHE_PREFER_L1 同值");
static_assert(static_cast<int>(cudaFuncCachePreferEqual) ==
                  static_cast<int>(CU_FUNC_CACHE_PREFER_EQUAL),
              "cudaFuncCachePreferEqual 必须与 CU_FUNC_CACHE_PREFER_EQUAL 同值");

// cudaSharedMemConfig ↔ CUsharedconfig：三个值逐个相同。
static_assert(static_cast<int>(cudaSharedMemBankSizeDefault) ==
                  static_cast<int>(CU_SHARED_MEM_CONFIG_DEFAULT_BANK_SIZE),
              "cudaSharedMemBankSizeDefault 必须与 CU_SHARED_MEM_CONFIG_DEFAULT_BANK_SIZE 同值");
static_assert(static_cast<int>(cudaSharedMemBankSizeFourByte) ==
                  static_cast<int>(CU_SHARED_MEM_CONFIG_FOUR_BYTE_BANK_SIZE),
              "cudaSharedMemBankSizeFourByte 必须与 CU_SHARED_MEM_CONFIG_FOUR_BYTE_BANK_SIZE 同值");
static_assert(static_cast<int>(cudaSharedMemBankSizeEightByte) ==
                  static_cast<int>(CU_SHARED_MEM_CONFIG_EIGHT_BYTE_BANK_SIZE),
              "cudaSharedMemBankSizeEightByte 必须与 CU_SHARED_MEM_CONFIG_EIGHT_BYTE_BANK_SIZE 同值");

// ── cudaPointerAttributes 布局钉死（driver_types.h:1618 的真实定义）────────
//
// ⚠ cuda_runtime_api.h:8397 那份是**文档注释里的示例**（4 个字段、没有
//   reserved），真实定义多了 reserved[8] → 88 字节。按 CUDA 11 的记忆写
//   布局是 ABI 事故（任务书 §8.6）。
static_assert(sizeof(cudaPointerAttributes) == 88, "cudaPointerAttributes 必须是 88 字节");
static_assert(offsetof(cudaPointerAttributes, type) == 0, "type 必须在偏移 0");
static_assert(offsetof(cudaPointerAttributes, device) == 4, "device 必须在偏移 4");
static_assert(offsetof(cudaPointerAttributes, devicePointer) == 8, "devicePointer 必须在偏移 8");
static_assert(offsetof(cudaPointerAttributes, hostPointer) == 16, "hostPointer 必须在偏移 16");
static_assert(offsetof(cudaPointerAttributes, reserved) == 24, "reserved 必须在偏移 24");
static_assert(sizeof(std::declval<cudaPointerAttributes&>().reserved) == 64,
              "reserved 必须是 8 个 long（64 字节）");

// 设备号：runtime 出参用 int*，驱动用 CUdevice*（也是 int）→ 可直接重解释。
static_assert(std::is_same<int, CUdevice>::value, "CUdevice 必须就是 int");

// ── ABI 守卫：12 个入口的参数类型必须与官方声明逐字一致 ────────────────────
static_assert(std::is_same<decltype(&::cudaDeviceGetLimit),
                           cudaError_t (*)(size_t*, enum cudaLimit)>::value,
              "cudaDeviceGetLimit 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaDeviceSetLimit),
                           cudaError_t (*)(enum cudaLimit, size_t)>::value,
              "cudaDeviceSetLimit 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaDeviceGetCacheConfig),
                           cudaError_t (*)(enum cudaFuncCache*)>::value,
              "cudaDeviceGetCacheConfig 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaDeviceSetCacheConfig),
                           cudaError_t (*)(enum cudaFuncCache)>::value,
              "cudaDeviceSetCacheConfig 的参数类型必须与官方声明逐字一致");
// ⚠ 这两个符号在官方头文件里标了 __CUDA_DEPRECATED（Linux GCC 下展开成
//   __attribute__((deprecated))）→ decltype 取地址会触发 -Wdeprecated-declarations
//   → 用 pragma 局部关掉（与 module_func_config.cc 同一做法）。
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
static_assert(std::is_same<decltype(&::cudaDeviceGetSharedMemConfig),
                           cudaError_t (*)(enum cudaSharedMemConfig*)>::value,
              "cudaDeviceGetSharedMemConfig 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaDeviceSetSharedMemConfig),
                           cudaError_t (*)(enum cudaSharedMemConfig)>::value,
              "cudaDeviceSetSharedMemConfig 的参数类型必须与官方声明逐字一致");
#pragma GCC diagnostic pop
static_assert(std::is_same<decltype(&::cudaGetDeviceFlags),
                           cudaError_t (*)(unsigned int*)>::value,
              "cudaGetDeviceFlags 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaSetDeviceFlags),
                           cudaError_t (*)(unsigned int)>::value,
              "cudaSetDeviceFlags 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaInitDevice),
                           cudaError_t (*)(int, unsigned int, unsigned int)>::value,
              "cudaInitDevice 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaDeviceGetPCIBusId),
                           cudaError_t (*)(char*, int, int)>::value,
              "cudaDeviceGetPCIBusId 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaDeviceGetByPCIBusId),
                           cudaError_t (*)(int*, const char*)>::value,
              "cudaDeviceGetByPCIBusId 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaPointerGetAttributes),
                           cudaError_t (*)(struct cudaPointerAttributes*, const void*)>::value,
              "cudaPointerGetAttributes 的参数类型必须与官方声明逐字一致");

}  // namespace

namespace opencuda {
namespace cudart {

uint64_t DeviceLimitsFlagsLocalCallCount() {
  return LocalCallCounter().load(std::memory_order_relaxed);
}

}  // namespace cudart
}  // namespace opencuda

// ── C 链接的观测钩子（版本脚本只导出 `cuda*` / `__cuda*` / `opencuda_*`）──
//
// ⚠ 这个名字不以 cuda / __cuda / cublas / cublasLt / cudnn 开头
//   → tools/forward/gen_forwarders.py 的 library_of_symbol() 认不出它
//   → 不会被误当成「已实现的 CUDA 符号」。
extern "C" unsigned long long opencuda_cudart_device_limits_flags_local_count(void) {
  return static_cast<unsigned long long>(LocalCallCounter().load(std::memory_order_relaxed));
}

// ════════════════════════════════════════════════════════════════════════════
// 12 个公开入口
// ════════════════════════════════════════════════════════════════════════════

// ── cudaDeviceGetLimit ─────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:474）。实测：limit 0..8 直通驱动（7/8 也能查，
// rc=0 + 值）；limit 9 → 215（驱动返回，透传）；99/-1 → 1；pValue=NULL → 1
// （**先于** limit 校验还是后于不可观测 —— 两者同码）；(NULL, 9) → 1。
// 出参在失败时**不被写**（实测 limit=99 时调用方的 777 保持）。
// 惰性初始化 = cuInit+retain+setCurrent（§二）→ 用共享工具。
extern "C" cudaError_t cudaDeviceGetLimit(size_t* pValue, cudaLimit limit) {
  OPENCUDA_RECORD_LOCAL(cudaDeviceGetLimit);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  const DriverDeviceLimitsApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.ctx_get_limit(pValue, static_cast<CUlimit>(limit)));
}

// ── cudaDeviceSetLimit ─────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:438）。⚠ 驱动侧 cuCtxSetLimit 的参数顺序是
// **(limit, value)**，与 cuCtxGetLimit(pvalue, limit) **相反**（cuda.h:6752/6794）。
// 实测：可设 limit（0..6）写-读回一致（值按驱动规则取整/钳制 —— 如 stack
// 上限 256KB、fifo 最小 384KB、heap 粒度 4MB、persisting-L2 粒度 2MB，全部
// 由驱动完成，直通即一致）；stack ≥512KB / SIZE_MAX → 1（驱动不崩）；
// 只读的 7/8 → 800；9 → 215；99/-1 → 1。
extern "C" cudaError_t cudaDeviceSetLimit(cudaLimit limit, size_t value) {
  OPENCUDA_RECORD_LOCAL(cudaDeviceSetLimit);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  const DriverDeviceLimitsApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // ⚠ 参数顺序：(limit, value) —— 与 Get 相反。
  return ToCudaError(api.ctx_set_limit(static_cast<CUlimit>(limit), value));
}

// ── cudaDeviceGetCacheConfig ───────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:531）。实测：默认 0（PREFER_NONE）；0..3 写-读回
// 一致；4/99/-1 → 1；出参 NULL → 1（出参失败时不被写）。读**当前 context**
// （push ctx2 后读回 ctx2 的值）。
extern "C" cudaError_t cudaDeviceGetCacheConfig(cudaFuncCache* pCacheConfig) {
  OPENCUDA_RECORD_LOCAL(cudaDeviceGetCacheConfig);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  const DriverDeviceLimitsApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.ctx_get_cache_config(reinterpret_cast<CUfunc_cache*>(pCacheConfig)));
}

// ── cudaDeviceSetCacheConfig ───────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:612）。实测：0..3 → 0 且写-读回一致；4/99/-1
// → 1；**写当前 context**（ctx2-current 下 rc=0，无 49 检查）。
extern "C" cudaError_t cudaDeviceSetCacheConfig(cudaFuncCache cacheConfig) {
  OPENCUDA_RECORD_LOCAL(cudaDeviceSetCacheConfig);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  const DriverDeviceLimitsApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.ctx_set_cache_config(static_cast<CUfunc_cache>(cacheConfig)));
}

// ── cudaDeviceGetSharedMemConfig（已废弃，官方仍导出且可用）───────────────
//
// 官方声明（cuda_runtime_api.h:1055，__CUDA_DEPRECATED）。实测（本机制
// RTX 4070 Laptop / Ada）：bank size 被硬件固定 —— 默认读回 **1**
// （FOUR_BYTE），set 0/1/2 全部 rc=0 但读回恒为 1（驱动与 runtime 一致）。
// 出参 NULL → 1。本实现直通驱动（驱动侧同样标了 __CUDA_DEPRECATED 但仍导出）。
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
extern "C" cudaError_t cudaDeviceGetSharedMemConfig(cudaSharedMemConfig* pConfig) {
  OPENCUDA_RECORD_LOCAL(cudaDeviceGetSharedMemConfig);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  const DriverDeviceLimitsApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.ctx_get_shared_mem_config(reinterpret_cast<CUsharedconfig*>(pConfig)));
}

// ── cudaDeviceSetSharedMemConfig（已废弃，官方仍导出且可用）───────────────
//
// 官方声明（cuda_runtime_api.h:1101，__CUDA_DEPRECATED）。实测：set 0/1/2 → 0
// （本机制上无实效，读回恒 1）；3/99/-1 → 1；写当前 context（无 49 检查）。
extern "C" cudaError_t cudaDeviceSetSharedMemConfig(cudaSharedMemConfig config) {
  OPENCUDA_RECORD_LOCAL(cudaDeviceSetSharedMemConfig);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  const DriverDeviceLimitsApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.ctx_set_shared_mem_config(static_cast<CUsharedconfig>(config)));
}
#pragma GCC diagnostic pop

// ── cudaGetDeviceFlags ─────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:1827）。实测流程见文件头 §三【cudaGetDeviceFlags】：
//   cuInit（**不** retain、**不** setCurrent —— fresh 首调后 active=0/cur=nil）
//   → NULL 出参 → 1 → 有 current 则 cuCtxGetFlags 原样返回 →
//   无 current 则 (primary.saved & 0x9f) | 0x08。
// 出参 NULL 的校验在 cuInit **之后**（实测足迹：fresh Get(NULL) 后驱动已初始化）。
extern "C" cudaError_t cudaGetDeviceFlags(unsigned int* flags) {
  OPENCUDA_RECORD_LOCAL(cudaGetDeviceFlags);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  const DriverDeviceLimitsApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (!DriverInitOnly()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (flags == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  CUcontext current = nullptr;
  const CUresult rc = api.ctx_get_current(&current);
  if (rc != CUDA_SUCCESS) {
    return ToCudaError(rc);
  }
  if (current != nullptr) {
    // 有 current context → 读它的 flags（实测：push 非 primary ctx2 后
    // 官方读回 ctx2 的 flags，不是 primary 的）。
    unsigned value = 0;
    const CUresult rc2 = api.ctx_get_flags(&value);
    if (rc2 != CUDA_SUCCESS) {
      return ToCudaError(rc2);
    }
    *flags = value;
    return cudaSuccess;
  }
  // 无 current context → primary 的 saved flags 折算成「激活后会有」的值。
  unsigned saved = 0;
  int active = 0;
  const CUresult rc3 = api.primary_ctx_get_state(kPrimaryStateDevice, &saved, &active);
  if (rc3 != CUDA_SUCCESS) {
    return ToCudaError(rc3);
  }
  *flags = (saved & kLiveFlagMask) | kMapHostBit;
  return cudaSuccess;
}

// ── cudaSetDeviceFlags ─────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:1782）。实测流程见文件头 §三【cudaSetDeviceFlags】：
//   cuInit → 预校验（调度位多于一 / 有 0xff 以上的位 → 1，且无初始化副作用）
//   → current==nil 时 retain(primary 0)+setCurrent → current≠primary → 49
//   → cuCtxSetFlags(X)（rc≠0 透传）→ PSCSF_v2(0, X & ~0x08)（rc 忽略）。
// 实测语义：调度位/MapHost/Lmem/SyncMemops 都可设；MapHost(0x08) 官方接受但
// **不存入 primary.saved**（saved = X & ~0x08）；0x20/0x40 接受但从 live
// flags 丢弃；读回 = (X & 0x9f) | (old_live & 0x08)。
extern "C" cudaError_t cudaSetDeviceFlags(unsigned int flags) {
  OPENCUDA_RECORD_LOCAL(cudaSetDeviceFlags);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  const DriverDeviceLimitsApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (!DriverInitOnly()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // ② 预校验：必须在任何初始化副作用**之前**（实测：fresh Set(0x9f)/Set(0x100)
  //    后 primary active=0 / cur=nil）。
  if (!DeviceFlagsAcceptable(flags)) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  CUcontext current = nullptr;
  CUresult rc = api.ctx_get_current(&current);
  if (rc != CUDA_SUCCESS) {
    return ToCudaError(rc);
  }
  CUresult retain_rc = CUDA_SUCCESS;
  CUcontext primary = PrimaryHandle(kPrimaryStateDevice, &retain_rc);
  if (primary == nullptr) {
    return ToCudaError(retain_rc);
  }
  if (current == nullptr) {
    // ③ current==nil → 把 primary 变成 current（实测：fresh Set(4) 与
    //    InitDevice 后 Set(4) 都会这样做）。
    rc = api.ctx_set_current(primary);
    if (rc != CUDA_SUCCESS) {
      return ToCudaError(rc);
    }
  } else if (current != primary) {
    // ④ 当前是**驱动建的**非 primary context → 49（实测：Set(4) → 49 且
    //    任何状态不变；但预校验仍先于它 —— Set(0x9f) on ctx2 → 1）。
    OC_RETURN_ERR(cudaErrorIncompatibleDriverContext);
  }
  // ⑤ 写当前（=primary）context 的 flags。
  rc = api.ctx_set_flags(flags);
  if (rc != CUDA_SUCCESS) {
    return ToCudaError(rc);
  }
  // ⑥ 同步 primary 的 saved flags（去掉 MapHost 位 —— PSCSF 拒收带 0x08 的
  //    值；实测 X=0x88 时这一步的驱动 rc=1 但官方 Set 返回 0 → 忽略其 rc）。
  (void)api.primary_ctx_set_flags(kPrimaryStateDevice, flags & ~kMapHostBit);
  return cudaSuccess;
}

// ── cudaInitDevice ─────────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:1613）。实测流程见文件头 §三【cudaInitDevice】：
//   cuInit → retain(dev)（非法设备 → 101，**先于** deviceFlags 校验）→
//   flags&1 时：记住 old current → setCurrent(primary) → PSCSF_v2(dev,
//   df & ~0x08) → 成功则 setCurrent(old) 复位（old==nil → SetCurrent(NULL)
//    实测能清除 current）；失败**不复位**（实测失败路径 cur=primary）。
//   只激活 primary（active=1），**不**把它留在 current（成功路径复位）。
extern "C" cudaError_t cudaInitDevice(int device, unsigned int deviceFlags, unsigned int flags) {
  OPENCUDA_RECORD_LOCAL(cudaInitDevice);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  const DriverDeviceLimitsApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (!DriverInitOnly()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // ② retain：设备校验在 deviceFlags 校验之前（实测 (99, 0xdeadbeef, 0xdead)
  //    → 101）。引用走缓存（每设备一份，有界 —— §六.3）。
  CUresult retain_rc = CUDA_SUCCESS;
  CUcontext primary = PrimaryHandle(device, &retain_rc);
  if (primary == nullptr) {
    return ToCudaError(retain_rc);
  }
  if ((flags & kInitDeviceFlagsAreValid) == 0u) {
    // deviceFlags 整体忽略（实测 df=0xdeadbeef + flags=0 → 0）。
    return cudaSuccess;
  }
  // ③ 应用 deviceFlags：先临时把 primary 设为 current，PSCSF 之后复位。
  CUcontext old = nullptr;
  CUresult rc = api.ctx_get_current(&old);
  if (rc != CUDA_SUCCESS) {
    return ToCudaError(rc);
  }
  rc = api.ctx_set_current(primary);
  if (rc != CUDA_SUCCESS) {
    return ToCudaError(rc);
  }
  const CUresult rc2 = api.primary_ctx_set_flags(device, deviceFlags & ~kMapHostBit);
  if (rc2 == CUDA_SUCCESS) {
    // 成功 → 复位 current（old==nil 时 cuCtxSetCurrent(NULL) 实测 rc=0 且
    // 确实清除 —— 这就是官方成功路径后 cur=nil 的原因）。
    (void)api.ctx_set_current(old);
  }
  // 失败 → **不复位**（实测：失败路径后 cur=primary 非 nil —— 官方如此）。
  return ToCudaError(rc2);
}

// ── cudaDeviceGetPCIBusId ─────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:669）。实测：纯直通 —— 官方与驱动在全部边界
// 输入上返回码与 buf 字节逐项相同（len≥13 → 0 + 完整串+NUL；len=12/8/2/1 →
// 1 + 截断串+NUL；len=0 → 1 + 不写；len=-5 → 1 + 写 12 字节；dev 非法 →
// 101 + buf 不写；buf=NULL → 1，**先于** dev 校验）。
// ⚠ 初始化足迹 = 只 cuInit（active=0/cur=nil）→ **不用** EnsureDriver-
//   Initialized()。
extern "C" cudaError_t cudaDeviceGetPCIBusId(char* pciBusId, int len, int device) {
  OPENCUDA_RECORD_LOCAL(cudaDeviceGetPCIBusId);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  const DriverDeviceLimitsApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (!DriverInitOnly()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.device_get_pci_bus_id(pciBusId, len, static_cast<CUdevice>(device)));
}

// ── cudaDeviceGetByPCIBusId ───────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:639）。实测：纯直通 —— 真实 id/小写/前导空格/
// 坏尾巴 → 0 + dev 写出；不存在 → 101；短串/空串/NULL id → 1；出参 dev=NULL
// → 1（官方不崩）；失败时 dev **不被写**。int* 与 CUdevice* 同类型（已
// static_assert）→ 直接重解释。初始化足迹 = 只 cuInit。
extern "C" cudaError_t cudaDeviceGetByPCIBusId(int* device, const char* pciBusId) {
  OPENCUDA_RECORD_LOCAL(cudaDeviceGetByPCIBusId);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  const DriverDeviceLimitsApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (!DriverInitOnly()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(
      api.device_get_by_pci_bus_id(reinterpret_cast<CUdevice*>(device), pciBusId));
}

// ── cudaPointerGetAttributes ───────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:8446）。⚠ **强定义 + 内部转发官方**，不是驱动
// 直通 —— 理由（实测）见文件头 §五：本机制上驱动的 cuPointerGetAttributes 是
// 桩（对任何指针一律 1），官方用的是 runtime 内部登记表；本项目的分配族全部
// 内部转发官方 → 登记表在官方改名副本里 → 转发即逐字段一致（含 reserved[8]
// 的官方栈垃圾行为）。出参原样透传（官方写什么就是什么，我们不碰）。
extern "C" cudaError_t cudaPointerGetAttributes(struct cudaPointerAttributes* attributes, const void* ptr) {
  return OPENCUDA_FORWARD_CUDA(cudaPointerGetAttributes, attributes, ptr);
}
