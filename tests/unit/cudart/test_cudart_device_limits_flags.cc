// OpenCuda · 单元测试 · libcudart「device limit / cache / shared-mem / device-flags /
// 初始化 / PCI 总线 / 指针属性」这一族（12 个符号）
//
// 任务：T-m7-device-limits-flags-pci-pointerattrs · SA-0045（阶段 2 · E3a）
//
// ── 这一批在验证什么 ─────────────────────────────────────────────────────────
//
// 验收判据（任务书 §七）：
//   * 返回码**逐字相等**（含全部错误路径）；
//   * 出参的**写入语义**一致（哪些出参被写、哪些保持原值）；
//   * **值一致**：GetLimit / GetCacheConfig / GetSharedMemConfig / GetDeviceFlags
//     两侧读出的值逐个相等；
//   * **写-读回**：每个 Set* 之后 Get* 读回我们设的值，并**复位**；
//   * cudaPointerGetAttributes：五类指针**逐字段**一致（reserved[8] 除外 ——
//     官方往里写自己的栈残留，同进程两次调用 64 字节里都差 2 字节，
//     **不可逐字节复现**，见 docs/reports/surface/SA-0045.md §6）。
//
// ── 验证策略：「同一进程、官方那侧 / 我们那侧、并排比对」 ────────────────────
//
// 与 SA-0037 相同：从改名副本（官方）与产物（我们）各 dlsym 一份，对同一类
// 输入各做一次 → 比对返回值与出参。两侧共享同一份驱动状态（同一进程、同一
// context）→ 「官方 set 后我们 get」「我们 set 后官方 get」都是合法判据。
//
// ⚠ **会改状态的用例必须复位**（AGENTS.md §9.2.1 第 2 条）：SetLimit /
//   SetCacheConfig / SetSharedMemConfig / SetDeviceFlags / InitDevice /
//   push 非 primary context 都会改进程状态 → 每个用例自己收尾。
// ⚠ **官方会段错误的输入不进本文件**（§9.2.1 第 3 条）：本批实测官方在
//   全部已测输入上都不崩（含 buf=NULL / attrs=NULL / SIZE_MAX），无需豁免。
// ⚠ **cuCtxPopCurrent_v2 在本机制（WSL2 · 驱动 617.14）上是 no-op**（返回 0
//   但不弹栈、出参不写，实测）→ 非 primary context 的用例用
//   cuCtxSetCurrent(旧 context) 复位 + cuCtxDestroy_v2 收尾，**不用 pop**。
//
// ── 前置条件 ────────────────────────────────────────────────────────────────
//
// 改名副本 / 产物没准备好 → SKIP（不是失败）；理由同 cudart_test_support.h。

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "cublaslt/cublas_test_support.h"  // QueryDynamicSymbol / SymbolBinding（通用 ELF 解析）
#include "cudart/cudart_test_support.h"
#include "test_framework.h"

namespace {

using opencuda::cudart_test::OfficialSymbol;
using opencuda::cudart_test::OwnerPathOf;
using opencuda::cudart_test::ProductSymbol;

// ── 这 12 个符号的函数指针类型（**显式**写，不用 decltype）────────────────
//
// ⚠ 这些类型必须与官方声明逐字一致（.cc 里另有 static_assert 钉死 ABI）。
using DeviceGetLimitFn = cudaError_t (*)(size_t*, enum cudaLimit);
using DeviceSetLimitFn = cudaError_t (*)(enum cudaLimit, size_t);
using DeviceGetCacheConfigFn = cudaError_t (*)(enum cudaFuncCache*);
using DeviceSetCacheConfigFn = cudaError_t (*)(enum cudaFuncCache);
using DeviceGetSharedMemConfigFn = cudaError_t (*)(enum cudaSharedMemConfig*);
using DeviceSetSharedMemConfigFn = cudaError_t (*)(enum cudaSharedMemConfig);
using GetDeviceFlagsFn = cudaError_t (*)(unsigned int*);
using SetDeviceFlagsFn = cudaError_t (*)(unsigned int);
using InitDeviceFn = cudaError_t (*)(int, unsigned int, unsigned int);
using DeviceGetPCIBusIdFn = cudaError_t (*)(char*, int, int);
using DeviceGetByPCIBusIdFn = cudaError_t (*)(int*, const char*);
using PointerGetAttributesFn = cudaError_t (*)(cudaPointerAttributes*, const void*);

// 辅助（只从官方那份取 —— 它才是「官方的行为」；我们那侧的分配族也是内部
// 转发官方，所以经两侧分配出来的指针都记在同一份官方登记表里）。
//
// ⚠ **参数个数以 cuda_runtime_api.h 为准逐个核对过**（SA-0051 转来的情报 +
//   2026-12-05 全量审计）：cudaMallocManaged 是 **3 参**（4548/4550：
//   `void**, size_t, unsigned flags`，C++ 下 flags 默认 cudaMemAttachGlobal）；
//   cudaMallocArray 是 **5 参**（4713：`cudaArray_t*, const desc*, size_t,
//   size_t, unsigned flags`，flags 默认 0）。**少一个参数 = ABI 错配**：
//   第 5/3 参是垃圾 → 驱动拒绝 → rc=1（本批实测踩过：曾把由此产生的 rc=1
//   误判成「dlopen 加载的进程里托管/数组分配必失败」—— 错，见
//   surface/SA-0045.md §7 的更正）。
using MallocFn = cudaError_t (*)(void**, size_t);
using FreeFn = cudaError_t (*)(void*);
using MallocHostFn = cudaError_t (*)(void**, size_t);
using FreeHostFn = cudaError_t (*)(void*);
using MallocManagedFn = cudaError_t (*)(void**, size_t, unsigned int);
using MallocArrayFn = cudaError_t (*)(cudaArray_t*, const cudaChannelFormatDesc*, size_t, size_t,
                                      unsigned int);
using FreeArrayFn = cudaError_t (*)(cudaArray_t);
using SetDeviceFn = cudaError_t (*)(int);
using LocalCountFn = unsigned long long (*)(void);

// 这 12 个符号（产物级检查）。
const char* const kTwelveSymbols[] = {
    "cudaDeviceGetLimit",        "cudaDeviceSetLimit",
    "cudaDeviceGetCacheConfig",  "cudaDeviceSetCacheConfig",
    "cudaDeviceGetSharedMemConfig", "cudaDeviceSetSharedMemConfig",
    "cudaGetDeviceFlags",        "cudaSetDeviceFlags",
    "cudaInitDevice",            "cudaDeviceGetPCIBusId",
    "cudaDeviceGetByPCIBusId",   "cudaPointerGetAttributes",
};

// 本族实现 dlsym 的驱动符号（产物**不得**在链接期引用它们 → 必须全部不出现）。
const char* const kDriverSymbols[] = {
    "cuInit",                     "cuCtxGetCurrent",
    "cuCtxSetCurrent",            "cuDevicePrimaryCtxRetain",
    "cuDevicePrimaryCtxGetState", "cuDevicePrimaryCtxSetFlags",
    "cuDevicePrimaryCtxSetFlags_v2", "cuCtxGetFlags",
    "cuCtxSetFlags",              "cuCtxGetLimit",
    "cuCtxSetLimit",              "cuCtxGetCacheConfig",
    "cuCtxSetCacheConfig",        "cuCtxGetSharedMemConfig",
    "cuCtxSetSharedMemConfig",    "cuDeviceGetPCIBusId",
    "cuDeviceGetByPCIBusId",      "cuPointerGetAttributes",
};

// 官方实测（2026-12-05 · CUDA 13.0 · RTX 4070 Laptop sm_89 · 单卡 · WSL2 ·
// 驱动 617.14）的行为常量。全部有独立探针证据，见 surface/SA-0045.md。
constexpr int kSuccess = 0;
constexpr int kInvalidValue = 1;          // cudaErrorInvalidValue
constexpr int kInitializationError = 3;   // cudaErrorInitializationError
constexpr int kIncompatibleDriverContext = 49;  // cudaErrorIncompatibleDriverContext
constexpr int kInvalidDevice = 101;       // cudaErrorInvalidDevice
constexpr int kDeviceUninitialized = 201; // cudaErrorDeviceUninitialized
constexpr int kUnsupportedLimit = 215;    // cudaErrorUnsupportedLimit
constexpr int kNotPermitted = 800;        // cudaErrorNotPermitted

// ── 「一侧」的完整符号集 ───────────────────────────────────────────────────
struct Side {
  const char* name = "";
  DeviceGetLimitFn device_get_limit = nullptr;
  DeviceSetLimitFn device_set_limit = nullptr;
  DeviceGetCacheConfigFn device_get_cache_config = nullptr;
  DeviceSetCacheConfigFn device_set_cache_config = nullptr;
  DeviceGetSharedMemConfigFn device_get_shared_mem_config = nullptr;
  DeviceSetSharedMemConfigFn device_set_shared_mem_config = nullptr;
  GetDeviceFlagsFn get_device_flags = nullptr;
  SetDeviceFlagsFn set_device_flags = nullptr;
  InitDeviceFn init_device = nullptr;
  DeviceGetPCIBusIdFn device_get_pci_bus_id = nullptr;
  DeviceGetByPCIBusIdFn device_get_by_pci_bus_id = nullptr;
  PointerGetAttributesFn pointer_get_attributes = nullptr;
  // 辅助。
  MallocFn malloc_fn = nullptr;
  FreeFn free_fn = nullptr;
  MallocHostFn malloc_host_fn = nullptr;
  FreeHostFn free_host_fn = nullptr;
  MallocManagedFn malloc_managed_fn = nullptr;
  MallocArrayFn malloc_array_fn = nullptr;
  FreeArrayFn free_array_fn = nullptr;
  SetDeviceFn set_device_fn = nullptr;
  bool ok = false;
};

Side LoadSide(const char* name, bool official) {
  Side s;
  s.name = name;
  if (official) {
    s.device_get_limit = OfficialSymbol<DeviceGetLimitFn>("cudaDeviceGetLimit");
    s.device_set_limit = OfficialSymbol<DeviceSetLimitFn>("cudaDeviceSetLimit");
    s.device_get_cache_config = OfficialSymbol<DeviceGetCacheConfigFn>("cudaDeviceGetCacheConfig");
    s.device_set_cache_config = OfficialSymbol<DeviceSetCacheConfigFn>("cudaDeviceSetCacheConfig");
    s.device_get_shared_mem_config =
        OfficialSymbol<DeviceGetSharedMemConfigFn>("cudaDeviceGetSharedMemConfig");
    s.device_set_shared_mem_config =
        OfficialSymbol<DeviceSetSharedMemConfigFn>("cudaDeviceSetSharedMemConfig");
    s.get_device_flags = OfficialSymbol<GetDeviceFlagsFn>("cudaGetDeviceFlags");
    s.set_device_flags = OfficialSymbol<SetDeviceFlagsFn>("cudaSetDeviceFlags");
    s.init_device = OfficialSymbol<InitDeviceFn>("cudaInitDevice");
    s.device_get_pci_bus_id = OfficialSymbol<DeviceGetPCIBusIdFn>("cudaDeviceGetPCIBusId");
    s.device_get_by_pci_bus_id = OfficialSymbol<DeviceGetByPCIBusIdFn>("cudaDeviceGetByPCIBusId");
    s.pointer_get_attributes =
        OfficialSymbol<PointerGetAttributesFn>("cudaPointerGetAttributes");
    s.malloc_fn = OfficialSymbol<MallocFn>("cudaMalloc");
    s.free_fn = OfficialSymbol<FreeFn>("cudaFree");
    s.malloc_host_fn = OfficialSymbol<MallocHostFn>("cudaMallocHost");
    s.free_host_fn = OfficialSymbol<FreeHostFn>("cudaFreeHost");
    s.malloc_managed_fn = OfficialSymbol<MallocManagedFn>("cudaMallocManaged");
    s.malloc_array_fn = OfficialSymbol<MallocArrayFn>("cudaMallocArray");
    s.free_array_fn = OfficialSymbol<FreeArrayFn>("cudaFreeArray");
    s.set_device_fn = OfficialSymbol<SetDeviceFn>("cudaSetDevice");
  } else {
    s.device_get_limit = ProductSymbol<DeviceGetLimitFn>("cudaDeviceGetLimit");
    s.device_set_limit = ProductSymbol<DeviceSetLimitFn>("cudaDeviceSetLimit");
    s.device_get_cache_config = ProductSymbol<DeviceGetCacheConfigFn>("cudaDeviceGetCacheConfig");
    s.device_set_cache_config = ProductSymbol<DeviceSetCacheConfigFn>("cudaDeviceSetCacheConfig");
    s.device_get_shared_mem_config =
        ProductSymbol<DeviceGetSharedMemConfigFn>("cudaDeviceGetSharedMemConfig");
    s.device_set_shared_mem_config =
        ProductSymbol<DeviceSetSharedMemConfigFn>("cudaDeviceSetSharedMemConfig");
    s.get_device_flags = ProductSymbol<GetDeviceFlagsFn>("cudaGetDeviceFlags");
    s.set_device_flags = ProductSymbol<SetDeviceFlagsFn>("cudaSetDeviceFlags");
    s.init_device = ProductSymbol<InitDeviceFn>("cudaInitDevice");
    s.device_get_pci_bus_id = ProductSymbol<DeviceGetPCIBusIdFn>("cudaDeviceGetPCIBusId");
    s.device_get_by_pci_bus_id = ProductSymbol<DeviceGetByPCIBusIdFn>("cudaDeviceGetByPCIBusId");
    s.pointer_get_attributes = ProductSymbol<PointerGetAttributesFn>("cudaPointerGetAttributes");
  }
  s.ok = s.device_get_limit && s.device_set_limit && s.device_get_cache_config &&
         s.device_set_cache_config && s.device_get_shared_mem_config &&
         s.device_set_shared_mem_config && s.get_device_flags && s.set_device_flags &&
         s.init_device && s.device_get_pci_bus_id && s.device_get_by_pci_bus_id &&
         s.pointer_get_attributes;
  return s;
}

Side LoadOfficial() {
  Side s = LoadSide("官方", true);
  s.ok = s.ok && s.malloc_fn && s.free_fn && s.malloc_host_fn && s.free_host_fn &&
         s.malloc_managed_fn && s.malloc_array_fn && s.free_array_fn && s.set_device_fn;
  return s;
}

Side LoadOurs() { return LoadSide("我们", false); }

// 两侧都准备好（产物 + 改名副本）。
bool EnsureBothSides(const Side** off, const Side** our_side) {
  static Side official;
  static Side ours_side;
  static bool loaded = false;
  if (!loaded) {
    official = LoadOfficial();
    ours_side = LoadOurs();
    loaded = true;
  }
  if (!official.ok || !ours_side.ok) {
    return false;
  }
  *off = &official;
  *our_side = &ours_side;
  return true;
}

// ── 测试侧直连驱动的少量工具（非 primary context 用例需要）────────────────
void* TestDriverHandle() {
  static void* h = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  }
  return h;
}

template <typename Fn>
Fn TestDriverSym(const char* name) {
  void* h = TestDriverHandle();
  if (h == nullptr) return nullptr;
  return reinterpret_cast<Fn>(dlsym(h, name));
}

using CtxCreateV2Fn = CUresult (*)(CUcontext*, unsigned int, CUdevice);
using CtxSetCurrentFn = CUresult (*)(CUcontext);
using CtxGetCurrentFn = CUresult (*)(CUcontext*);
using CtxDestroyV2Fn = CUresult (*)(CUcontext);
using CtxSetFlagsFn = CUresult (*)(unsigned int);

// ── cudaPointerAttributes 的逐字段比对（reserved 除外 —— 见文件头）────────
bool PtrAttrsMeaningfulEqual(const cudaPointerAttributes& a, const cudaPointerAttributes& b) {
  return a.type == b.type && a.device == b.device && a.devicePointer == b.devicePointer &&
         a.hostPointer == b.hostPointer;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 产物级：12 个符号必须是【强定义】（T），且产物不得链接期依赖驱动
// ════════════════════════════════════════════════════════════════════════════

TEST(DeviceLimitsFlags, ProductExportsTwelveStrongDefinitions) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  for (const char* symbol : kTwelveSymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == opencuda::cublas_test::SymbolBinding::kGlobal);
  }
}

TEST(DeviceLimitsFlags, ProductHasNoLinkTimeDriverDependency) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  for (const char* symbol : kDriverSymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_TRUE(info.binding == opencuda::cublas_test::SymbolBinding::kNotFound);
  }
}

// ── 观测钩子：11 个本地直通符号计数；cudaPointerGetAttributes（内部转发）
//    **不**计数 —— 证明两条路径的归属与任务书 §五 的处置一致。
TEST(DeviceLimitsFlags, LocalHookCountsOnlyLocalSymbols) {
  const Side* official = nullptr;
  const Side* ours = nullptr;
  if (!EnsureBothSides(&official, &ours)) {
    SKIP_TEST("产物或改名副本未就绪");
  }

  LocalCountFn count = ProductSymbol<LocalCountFn>("opencuda_cudart_device_limits_flags_local_count");
  ASSERT_TRUE(count != nullptr);

  // 先让 runtime 就绪（官方侧 setDevice → primary current）。
  ASSERT_EQ(static_cast<int>(official->set_device_fn(0)), kSuccess);

  // fifo 的当前默认值（复位用 —— 不硬编码，避免依赖本机具体值）。
  size_t fifo_default = 0;
  ASSERT_EQ(static_cast<int>(
                official->device_get_limit(&fifo_default, cudaLimitPrintfFifoSize)),
            kSuccess);

  const unsigned long long before = count();

  size_t v = 0;
  ASSERT_EQ(static_cast<int>(ours->device_get_limit(&v, cudaLimitStackSize)), kSuccess);
  EXPECT_EQ(count(), before + 1);

  ASSERT_EQ(static_cast<int>(
                ours->device_set_limit(cudaLimitPrintfFifoSize, fifo_default)),
            kSuccess);
  EXPECT_EQ(count(), before + 2);

  // cudaPointerGetAttributes 走内部转发 → 计数**不动**。
  int stack_var = 1;
  cudaPointerAttributes a;
  std::memset(&a, 0, sizeof(a));
  ASSERT_EQ(static_cast<int>(ours->pointer_get_attributes(&a, &stack_var)), kSuccess);
  EXPECT_EQ(count(), before + 2);
}

// ════════════════════════════════════════════════════════════════════════════
// limit 族（6 个符号中的 2 个；cache / shared-mem 各自有测试）
// ════════════════════════════════════════════════════════════════════════════

TEST(DeviceLimitsFlags, DeviceLimitGetMatchesOfficial) {
  const Side* official = nullptr;
  const Side* ours = nullptr;
  if (!EnsureBothSides(&official, &ours)) {
    SKIP_TEST("产物或改名副本未就绪");
  }
  ASSERT_EQ(static_cast<int>(official->set_device_fn(0)), kSuccess);

  // limit 0..8：两侧 rc 与值逐个相等（7/8 是驱动侧「只能查」的 limit ——
  // 官方 runtime 也直通，实测 rc=0）。limit 9 → 215（驱动返回，透传）。
  for (int lim = 0; lim <= 9; ++lim) {
    size_t v_off = 777;
    size_t v_ours = 777;
    const int rc_off = static_cast<int>(
        official->device_get_limit(&v_off, static_cast<cudaLimit>(lim)));
    const int rc_ours =
        static_cast<int>(ours->device_get_limit(&v_ours, static_cast<cudaLimit>(lim)));
    EXPECT_EQ(rc_off, rc_ours);
    if (rc_off == kSuccess) {
      EXPECT_EQ(v_off, v_ours);
    } else {
      // 失败时出参**不被写**（实测 limit=99 时调用方的 777 保持）。
      EXPECT_EQ(v_ours, static_cast<size_t>(777));
    }
    if (lim <= 8) {
      EXPECT_EQ(rc_off, kSuccess);
    } else {
      EXPECT_EQ(rc_off, kUnsupportedLimit);  // 实测：limit 9 → 215
    }
  }

  // 越界：99 / -1 → 两侧都 1，出参不写。
  for (int lim : {99, -1}) {
    size_t v_off = 777;
    size_t v_ours = 777;
    EXPECT_EQ(static_cast<int>(
                  official->device_get_limit(&v_off, static_cast<cudaLimit>(lim))),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(ours->device_get_limit(&v_ours, static_cast<cudaLimit>(lim))),
              kInvalidValue);
    EXPECT_EQ(v_off, static_cast<size_t>(777));
    EXPECT_EQ(v_ours, static_cast<size_t>(777));
  }

  // 出参 NULL → 1（合法 limit 与非法 limit 都是 1 —— 两参同非法时同码，
  // 顺序不可观测）。
  EXPECT_EQ(static_cast<int>(
                official->device_get_limit(nullptr, cudaLimitStackSize)),
            kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours->device_get_limit(nullptr, cudaLimitStackSize)),
            kInvalidValue);
  EXPECT_EQ(static_cast<int>(
                official->device_get_limit(nullptr, static_cast<cudaLimit>(9))),
            kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours->device_get_limit(nullptr, static_cast<cudaLimit>(9))),
            kInvalidValue);
}

TEST(DeviceLimitsFlags, DeviceLimitSetRoundTripAndReset) {
  const Side* official = nullptr;
  const Side* ours = nullptr;
  if (!EnsureBothSides(&official, &ours)) {
    SKIP_TEST("产物或改名副本未就绪");
  }
  ASSERT_EQ(static_cast<int>(official->set_device_fn(0)), kSuccess);

  // ── 写-读回（任务书 §七.6）：我们 set → 两侧 get 都读回我们设的值 → 复位。
  // 值按驱动规则取整（fifo 最小 384KB、heap 粒度 4MB、persisting-L2 粒度
  // 2MB）→ 用「整值」做标记，读回应等于取整后的值；**判据是两侧一致**。
  struct { int lim; size_t value; } cases[] = {
      {1, 8388608},   // printf fifo（8MB，整值）
      {2, 16777216},  // malloc heap（16MB，整值）
      {3, 4},         // dev runtime sync depth
      {4, 4096},      // pending launch count
      {5, 128},       // max L2 fetch granularity
      {6, 10485760},  // persisting L2 cache size（10MB，2MB 的整倍数）
  };
  for (const auto& c : cases) {
    // 记录默认值（复位用）。
    size_t def_off = 0;
    ASSERT_EQ(static_cast<int>(official->device_get_limit(&def_off, static_cast<cudaLimit>(c.lim))),
              kSuccess);
    // 我们 set → 两侧 get 一致且等于 set 的值（整值 cases）。
    EXPECT_EQ(static_cast<int>(
                  ours->device_set_limit(static_cast<cudaLimit>(c.lim), c.value)),
              kSuccess);
    size_t v_off = 0;
    size_t v_ours = 0;
    ASSERT_EQ(static_cast<int>(
                  official->device_get_limit(&v_off, static_cast<cudaLimit>(c.lim))),
              kSuccess);
    ASSERT_EQ(static_cast<int>(ours->device_get_limit(&v_ours, static_cast<cudaLimit>(c.lim))),
              kSuccess);
    EXPECT_EQ(v_off, v_ours);
    EXPECT_EQ(v_ours, c.value);  // 整值：驱动原样接受
    // 复位 → 两侧读回默认值。
    ASSERT_EQ(static_cast<int>(
                  ours->device_set_limit(static_cast<cudaLimit>(c.lim), def_off)),
              kSuccess);
    v_off = 0;
    v_ours = 0;
    official->device_get_limit(&v_off, static_cast<cudaLimit>(c.lim));
    ours->device_get_limit(&v_ours, static_cast<cudaLimit>(c.lim));
    EXPECT_EQ(v_off, def_off);
    EXPECT_EQ(v_ours, v_off);
  }

  // ── stack（limit 0）：256KB 以内可写-读回；≥512KB 拒绝（驱动规则）。
  {
    size_t def_off = 0;
    ASSERT_EQ(static_cast<int>(official->device_get_limit(&def_off, cudaLimitStackSize)),
              kSuccess);
    EXPECT_EQ(static_cast<int>(
                  ours->device_set_limit(cudaLimitStackSize, 262144)),
              kSuccess);  // 256KB：实测可设
    size_t v_off = 0;
    size_t v_ours = 0;
    official->device_get_limit(&v_off, cudaLimitStackSize);
    ours->device_get_limit(&v_ours, cudaLimitStackSize);
    EXPECT_EQ(v_off, static_cast<size_t>(262144));
    EXPECT_EQ(v_ours, v_off);
    // 复位（回默认值；rc 两侧一致即可 —— 实测官方回设默认值 rc=0）。
    const int rc_off = static_cast<int>(
        official->device_set_limit(cudaLimitStackSize, def_off));
    const int rc_ours = static_cast<int>(
        ours->device_set_limit(cudaLimitStackSize, def_off));
    EXPECT_EQ(rc_off, rc_ours);
  }

  // ── 参数顺序判据（cuCtxSetLimit 是 (limit, value)，与 Get 相反 ——
  //    抄反了会静默错位）：set(fifo, 8MB) 之后 **stack 必须没被动过**。
  {
    size_t stack_before = 0;
    size_t stack_after = 0;
    official->device_get_limit(&stack_before, cudaLimitStackSize);
    ASSERT_EQ(static_cast<int>(
                  ours->device_set_limit(cudaLimitPrintfFifoSize, 8388608)),
              kSuccess);
    official->device_get_limit(&stack_after, cudaLimitStackSize);
    EXPECT_EQ(stack_after, stack_before);
    size_t fifo = 0;
    ours->device_get_limit(&fifo, cudaLimitPrintfFifoSize);
    EXPECT_EQ(fifo, static_cast<size_t>(8388608));
    // 复位。
    size_t def_off = 0;
    official->device_get_limit(&def_off, cudaLimitPrintfFifoSize);
    ours->device_set_limit(cudaLimitPrintfFifoSize, def_off);
  }
}

TEST(DeviceLimitsFlags, DeviceLimitSetInvalidAndReadOnly) {
  const Side* official = nullptr;
  const Side* ours = nullptr;
  if (!EnsureBothSides(&official, &ours)) {
    SKIP_TEST("产物或改名副本未就绪");
  }
  ASSERT_EQ(static_cast<int>(official->set_device_fn(0)), kSuccess);

  // 只读 limit（CU_LIMIT_SHMEM_SIZE / CIG_ENABLED）→ 800（cudaErrorNotPermitted，
  // 驱动返回，透传）；CIG_SHMEM_FALLBACK_ENABLED（9）→ 215。
  for (int lim : {7, 8}) {
    EXPECT_EQ(static_cast<int>(
                  official->device_set_limit(static_cast<cudaLimit>(lim), 4096)),
              kNotPermitted);
    EXPECT_EQ(static_cast<int>(ours->device_set_limit(static_cast<cudaLimit>(lim), 4096)),
              kNotPermitted);
  }
  EXPECT_EQ(static_cast<int>(
                official->device_set_limit(static_cast<cudaLimit>(9), 4096)),
            kUnsupportedLimit);
  EXPECT_EQ(static_cast<int>(ours->device_set_limit(static_cast<cudaLimit>(9), 4096)),
            kUnsupportedLimit);

  // 越界 → 1。
  for (int lim : {99, -1}) {
    EXPECT_EQ(static_cast<int>(
                  official->device_set_limit(static_cast<cudaLimit>(lim), 4096)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(ours->device_set_limit(static_cast<cudaLimit>(lim), 4096)),
              kInvalidValue);
  }

  // stack 超限 / SIZE_MAX → 1（实测驱动不崩 —— 独立探针验证过）。
  EXPECT_EQ(static_cast<int>(
                official->device_set_limit(cudaLimitStackSize, 2 * 1024 * 1024)),
            kInvalidValue);
  EXPECT_EQ(static_cast<int>(
                ours->device_set_limit(cudaLimitStackSize, 2 * 1024 * 1024)),
            kInvalidValue);
  EXPECT_EQ(static_cast<int>(
                official->device_set_limit(cudaLimitStackSize, SIZE_MAX)),
            kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours->device_set_limit(cudaLimitStackSize, SIZE_MAX)),
            kInvalidValue);

  // 确认状态没被这些失败调用弄脏：stack 仍是默认（1024，实测值）。
  size_t v_off = 0;
  size_t v_ours = 0;
  official->device_get_limit(&v_off, cudaLimitStackSize);
  ours->device_get_limit(&v_ours, cudaLimitStackSize);
  EXPECT_EQ(v_off, v_ours);
}

// ════════════════════════════════════════════════════════════════════════════
// cache config / shared-mem config
// ════════════════════════════════════════════════════════════════════════════

TEST(DeviceLimitsFlags, CacheConfigMatchesOfficial) {
  const Side* official = nullptr;
  const Side* ours = nullptr;
  if (!EnsureBothSides(&official, &ours)) {
    SKIP_TEST("产物或改名副本未就绪");
  }
  ASSERT_EQ(static_cast<int>(official->set_device_fn(0)), kSuccess);

  // 默认值：两侧一致（实测 0 = PREFER_NONE）。
  cudaFuncCache d_off = (cudaFuncCache)77;
  cudaFuncCache d_ours = (cudaFuncCache)77;
  EXPECT_EQ(static_cast<int>(official->device_get_cache_config(&d_off)), kSuccess);
  EXPECT_EQ(static_cast<int>(ours->device_get_cache_config(&d_ours)), kSuccess);
  EXPECT_EQ(static_cast<int>(d_off), static_cast<int>(d_ours));
  const cudaFuncCache kDefault = d_off;

  // 写-读回：0..3 逐个（我们 set → 两侧 get 一致且等于所设）。
  for (int v = 0; v <= 3; ++v) {
    EXPECT_EQ(static_cast<int>(
                  ours->device_set_cache_config(static_cast<cudaFuncCache>(v))),
              kSuccess);
    cudaFuncCache g_off = (cudaFuncCache)77;
    cudaFuncCache g_ours = (cudaFuncCache)77;
    EXPECT_EQ(static_cast<int>(official->device_get_cache_config(&g_off)), kSuccess);
    EXPECT_EQ(static_cast<int>(ours->device_get_cache_config(&g_ours)), kSuccess);
    EXPECT_EQ(static_cast<int>(g_off), v);
    EXPECT_EQ(static_cast<int>(g_ours), v);
  }
  // 复位。
  ASSERT_EQ(static_cast<int>(ours->device_set_cache_config(kDefault)), kSuccess);

  // 越界 → 1（两侧）。
  for (int v : {4, 99, -1}) {
    EXPECT_EQ(static_cast<int>(
                  official->device_set_cache_config(static_cast<cudaFuncCache>(v))),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(ours->device_set_cache_config(static_cast<cudaFuncCache>(v))),
              kInvalidValue);
  }
  // 出参 NULL → 1（两侧）。
  EXPECT_EQ(static_cast<int>(official->device_get_cache_config(nullptr)), kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours->device_get_cache_config(nullptr)), kInvalidValue);
  // 确认越界 set 之后状态没变。
  cudaFuncCache g_off = (cudaFuncCache)77;
  cudaFuncCache g_ours = (cudaFuncCache)77;
  official->device_get_cache_config(&g_off);
  ours->device_get_cache_config(&g_ours);
  EXPECT_EQ(static_cast<int>(g_off), static_cast<int>(g_ours));
  EXPECT_EQ(static_cast<int>(g_off), static_cast<int>(kDefault));
}

TEST(DeviceLimitsFlags, SharedMemConfigMatchesOfficial) {
  const Side* official = nullptr;
  const Side* ours = nullptr;
  if (!EnsureBothSides(&official, &ours)) {
    SKIP_TEST("产物或改名副本未就绪");
  }
  ASSERT_EQ(static_cast<int>(official->set_device_fn(0)), kSuccess);

  // ⚠ 这两个符号官方与驱动都标了 __CUDA_DEPRECATED，但**仍导出且可用**
  //   （实测 rc=0）。本机制（Ada / RTX 4070 Laptop）上 bank size 被硬件
  //   固定：默认读回 1（FOUR_BYTE），set 0/1/2 全部 rc=0 但读回恒为 1。
  //   判据 = **两侧一致**（不硬编码 1 —— 那是本硬件的属性）。
  cudaSharedMemConfig d_off = (cudaSharedMemConfig)77;
  cudaSharedMemConfig d_ours = (cudaSharedMemConfig)77;
  EXPECT_EQ(static_cast<int>(official->device_get_shared_mem_config(&d_off)), kSuccess);
  EXPECT_EQ(static_cast<int>(ours->device_get_shared_mem_config(&d_ours)), kSuccess);
  EXPECT_EQ(static_cast<int>(d_off), static_cast<int>(d_ours));
  const cudaSharedMemConfig kDefault = d_off;

  for (int v = 0; v <= 2; ++v) {
    const int rc_off = static_cast<int>(
        official->device_set_shared_mem_config(static_cast<cudaSharedMemConfig>(v)));
    const int rc_ours = static_cast<int>(
        ours->device_set_shared_mem_config(static_cast<cudaSharedMemConfig>(v)));
    EXPECT_EQ(rc_off, rc_ours);
    cudaSharedMemConfig g_off = (cudaSharedMemConfig)77;
    cudaSharedMemConfig g_ours = (cudaSharedMemConfig)77;
    official->device_get_shared_mem_config(&g_off);
    ours->device_get_shared_mem_config(&g_ours);
    EXPECT_EQ(static_cast<int>(g_off), static_cast<int>(g_ours));
  }
  // 复位。
  ASSERT_EQ(static_cast<int>(ours->device_set_shared_mem_config(kDefault)), kSuccess);

  // 越界 → 1（两侧）。
  for (int v : {3, 99, -1}) {
    EXPECT_EQ(static_cast<int>(
                  official->device_set_shared_mem_config(static_cast<cudaSharedMemConfig>(v))),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(ours->device_set_shared_mem_config(static_cast<cudaSharedMemConfig>(v))),
              kInvalidValue);
  }
  // 出参 NULL → 1（两侧）。
  EXPECT_EQ(static_cast<int>(official->device_get_shared_mem_config(nullptr)), kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours->device_get_shared_mem_config(nullptr)), kInvalidValue);
}

// ════════════════════════════════════════════════════════════════════════════
// device flags（cudaGetDeviceFlags / cudaSetDeviceFlags）
// ════════════════════════════════════════════════════════════════════════════

TEST(DeviceLimitsFlags, DeviceFlagsGetAndSetMatchOfficial) {
  const Side* official = nullptr;
  const Side* ours = nullptr;
  if (!EnsureBothSides(&official, &ours)) {
    SKIP_TEST("产物或改名副本未就绪");
  }
  ASSERT_EQ(static_cast<int>(official->set_device_fn(0)), kSuccess);

  // 当前值：两侧一致。
  unsigned f_off = 0xdeadbeef;
  unsigned f_ours = 0xdeadbeef;
  EXPECT_EQ(static_cast<int>(official->get_device_flags(&f_off)), kSuccess);
  EXPECT_EQ(static_cast<int>(ours->get_device_flags(&f_ours)), kSuccess);
  EXPECT_EQ(f_off, f_ours);

  // 出参 NULL → 1（两侧）。
  EXPECT_EQ(static_cast<int>(official->get_device_flags(nullptr)), kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours->get_device_flags(nullptr)), kInvalidValue);

  // 写-读回：调度位 / MapHost / Lmem / SyncMemops 都可设（实测全部 rc=0）。
  const unsigned settable[] = {0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40,
                               0x80, 0x88, 0x90, 0x84, 0x18, 0x98, 0x09, 0x11,
                               0x82, 0xa0};
  for (unsigned x : settable) {
    const int rc_off = static_cast<int>(official->set_device_flags(x));
    const int rc_ours = static_cast<int>(ours->set_device_flags(x));
    EXPECT_EQ(rc_off, rc_ours);
    EXPECT_EQ(rc_off, kSuccess);  // 实测：这些值官方全部接受
    unsigned g_off = 0xdeadbeef;
    unsigned g_ours = 0xdeadbeef;
    ASSERT_EQ(static_cast<int>(official->get_device_flags(&g_off)), kSuccess);
    ASSERT_EQ(static_cast<int>(ours->get_device_flags(&g_ours)), kSuccess);
    EXPECT_EQ(g_off, g_ours);
    // 实测语义：读回 = (x & 0x9f) | (old_live & 0x08)；MapHost(0x08) 总在。
    EXPECT_EQ(g_ours & 0x08u, 0x08u);
  }

  // 复位到进入本用例时的值。
  ASSERT_EQ(static_cast<int>(official->set_device_flags(f_off)), kSuccess);
  unsigned g_off = 0xdeadbeef;
  unsigned g_ours = 0xdeadbeef;
  official->get_device_flags(&g_off);
  ours->get_device_flags(&g_ours);
  EXPECT_EQ(g_off, f_off);
  EXPECT_EQ(g_ours, f_off);
}

TEST(DeviceLimitsFlags, DeviceFlagsInvalidValuesRejected) {
  const Side* official = nullptr;
  const Side* ours = nullptr;
  if (!EnsureBothSides(&official, &ours)) {
    SKIP_TEST("产物或改名副本未就绪");
  }
  ASSERT_EQ(static_cast<int>(official->set_device_fn(0)), kSuccess);

  unsigned before_off = 0;
  unsigned before_ours = 0;
  official->get_device_flags(&before_off);
  ours->get_device_flags(&before_ours);
  EXPECT_EQ(before_off, before_ours);

  // 拒绝集（实测官方全部 → 1）：调度位多于一；0xff 以上的位。
  const unsigned rejectable[] = {0x03, 0x05, 0x06, 0x07, 0x9f, 0xff, 0x100, 0x80000000u};
  for (unsigned x : rejectable) {
    const int rc_off = static_cast<int>(official->set_device_flags(x));
    const int rc_ours = static_cast<int>(ours->set_device_flags(x));
    EXPECT_EQ(rc_off, kInvalidValue);
    EXPECT_EQ(rc_ours, kInvalidValue);
    // 状态不变（两侧）。
    unsigned g_off = 0xdeadbeef;
    unsigned g_ours = 0xdeadbeef;
    official->get_device_flags(&g_off);
    ours->get_device_flags(&g_ours);
    EXPECT_EQ(g_off, before_off);
    EXPECT_EQ(g_ours, before_ours);
  }
}

TEST(DeviceLimitsFlags, DeviceFlagsOnDriverCreatedContext) {
  const Side* official = nullptr;
  const Side* ours = nullptr;
  if (!EnsureBothSides(&official, &ours)) {
    SKIP_TEST("产物或改名副本未就绪");
  }
  ASSERT_EQ(static_cast<int>(official->set_device_fn(0)), kSuccess);

  // ⚠ 本机制（WSL2 · 驱动 617.14）实测（pstuck 探针 mode 0-12）：
  //   ① cuCtxPopCurrent_v2 是 **no-op**（返回 0 但不弹栈、出参不写）；
  //   ② 「SetCurrent(ctx2) → …观测… → SetCurrent(旧) → destroy(ctx2)」序列
  //     会让驱动进入「**cuCtxSetCurrent(NULL) 返回 0 但不清除**」的毒状态
  //     （mode 1/6/8/9/10 全 STUCK；**纯驱动调用即可触发**，与 runtime API /
  //     本实现无关）→ 毒状态连带弄挂同进程后续用例（实测：
  //     CudnnConvGpu/GemmKernel 的 NoCurrentContextIsReported 被弄挂）。
  //   ③ 安全收尾 = 「**destroy 时 ctx2 仍是 current**（不先 SetCurrent 恢复）
  //     → 再 cudaSetDevice(0) 恢复 current=primary」（mode 7/11/12 全 CLEAN，
  //     之后分配 / SetCurrent(NULL) / runtime 功能全部正常）。
  //   本用例按 ③ 收尾；**不要**改回 SetCurrent(旧) 恢复模式。
  auto ctx_create = TestDriverSym<CtxCreateV2Fn>("cuCtxCreate_v2");
  auto ctx_set_current = TestDriverSym<CtxSetCurrentFn>("cuCtxSetCurrent");
  auto ctx_destroy = TestDriverSym<CtxDestroyV2Fn>("cuCtxDestroy_v2");
  auto ctx_set_flags = TestDriverSym<CtxSetFlagsFn>("cuCtxSetFlags");
  if (ctx_create == nullptr || ctx_set_current == nullptr ||
      ctx_destroy == nullptr || ctx_set_flags == nullptr) {
    SKIP_TEST("驱动 API 缺失（cuCtxCreate_v2 等）");
  }

  CUcontext ctx2 = nullptr;
  // SCHED_YIELD=0x02（cuda.h:377）→ ctx2 的 live flags = 0x02（无 MapHost）。
  ASSERT_EQ(static_cast<int>(ctx_create(&ctx2, 0x02, 0)), 0);
  ASSERT_EQ(static_cast<int>(ctx_set_current(ctx2)), 0);

  // ① Get 读**当前 context**（实测：两侧都读回 ctx2 的 flags，不是 primary 的）。
  unsigned f_off = 0xdeadbeef;
  unsigned f_ours = 0xdeadbeef;
  ASSERT_EQ(static_cast<int>(official->get_device_flags(&f_off)), kSuccess);
  ASSERT_EQ(static_cast<int>(ours->get_device_flags(&f_ours)), kSuccess);
  EXPECT_EQ(f_off, f_ours);
  EXPECT_EQ(f_off, 0x02u);  // 实测：ctx2 的 SCHED_YIELD

  // ② Set 在非 primary context 上 → 49（IncompatibleDriverContext），
  //    且任何状态都不变（实测）。
  EXPECT_EQ(static_cast<int>(official->set_device_flags(0x04)),
            kIncompatibleDriverContext);
  EXPECT_EQ(static_cast<int>(ours->set_device_flags(0x04)),
            kIncompatibleDriverContext);
  f_off = 0xdeadbeef;
  f_ours = 0xdeadbeef;
  official->get_device_flags(&f_off);
  ours->get_device_flags(&f_ours);
  EXPECT_EQ(f_off, 0x02u);
  EXPECT_EQ(f_ours, 0x02u);

  // ③ 校验先于 49：Set(0x9f)（非法值）在 ctx2 上 → 1（不是 49，实测）。
  EXPECT_EQ(static_cast<int>(official->set_device_flags(0x9f)), kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours->set_device_flags(0x9f)), kInvalidValue);

  // ④ 驱动直写 ctx2 的 flags → 两侧 Get 都读得到（当前 context 语义）。
  ASSERT_EQ(static_cast<int>(ctx_set_flags(0x04)), 0);
  f_off = 0xdeadbeef;
  f_ours = 0xdeadbeef;
  official->get_device_flags(&f_off);
  ours->get_device_flags(&f_ours);
  EXPECT_EQ(f_off, f_ours);
  EXPECT_EQ(f_off, 0x04u);

  // 收尾（安全模式，见上方 ③）：destroy 时 ctx2 仍是 current → 再
  // cudaSetDevice(0) 恢复 current=primary。**不用 pop**（no-op）、
  // **不用 SetCurrent(旧) 恢复**（毒状态）。
  ASSERT_EQ(static_cast<int>(ctx_destroy(ctx2)), 0);
  ASSERT_EQ(static_cast<int>(official->set_device_fn(0)), kSuccess);
  f_off = 0xdeadbeef;
  f_ours = 0xdeadbeef;
  official->get_device_flags(&f_off);
  ours->get_device_flags(&f_ours);
  EXPECT_EQ(f_off, f_ours);
}

// ════════════════════════════════════════════════════════════════════════════
// cudaInitDevice
// ════════════════════════════════════════════════════════════════════════════

TEST(DeviceLimitsFlags, InitDeviceMatchesOfficial) {
  const Side* official = nullptr;
  const Side* ours = nullptr;
  if (!EnsureBothSides(&official, &ours)) {
    SKIP_TEST("产物或改名副本未就绪");
  }
  ASSERT_EQ(static_cast<int>(official->set_device_fn(0)), kSuccess);

  // 记录进入时的 flags（复位用）。
  unsigned base_off = 0;
  official->get_device_flags(&base_off);

  // 合法 + 幂等。
  EXPECT_EQ(static_cast<int>(official->init_device(0, 0, 0)), kSuccess);
  EXPECT_EQ(static_cast<int>(ours->init_device(0, 0, 0)), kSuccess);
  EXPECT_EQ(static_cast<int>(official->init_device(0, 0, 0)), kSuccess);
  EXPECT_EQ(static_cast<int>(ours->init_device(0, 0, 0)), kSuccess);

  // 非法设备 → 101（设备校验在 deviceFlags 校验之前 —— 实测
  // (99, 0xdeadbeef, 0xdead) → 101）。
  EXPECT_EQ(static_cast<int>(official->init_device(99, 0, 0)), kInvalidDevice);
  EXPECT_EQ(static_cast<int>(ours->init_device(99, 0, 0)), kInvalidDevice);
  EXPECT_EQ(static_cast<int>(official->init_device(-1, 0, 0)), kInvalidDevice);
  EXPECT_EQ(static_cast<int>(ours->init_device(-1, 0, 0)), kInvalidDevice);
  EXPECT_EQ(static_cast<int>(official->init_device(99, 0xdeadbeefu, 0xdead)),
            kInvalidDevice);
  EXPECT_EQ(static_cast<int>(ours->init_device(99, 0xdeadbeefu, 0xdead)),
            kInvalidDevice);

  // flags 的 bit0 未置位 → deviceFlags 整体忽略（实测 df=0xdeadbeef → 0）。
  EXPECT_EQ(static_cast<int>(official->init_device(0, 0xdeadbeefu, 0)), kSuccess);
  EXPECT_EQ(static_cast<int>(ours->init_device(0, 0xdeadbeefu, 0)), kSuccess);
  // flags 的其它位不校验（实测 flags=0x2 / 0x100 / 0x80000000 + df=0 → 0）。
  EXPECT_EQ(static_cast<int>(official->init_device(0, 0, 0x2)), kSuccess);
  EXPECT_EQ(static_cast<int>(ours->init_device(0, 0, 0x2)), kSuccess);

  // deviceFlags **成功**用例（bit0 置位）：在主进程跑 —— 实测成功路径
  // （retain + SetCurrent 舞蹈 + PSCSF 接受 + 复位）**不留毒状态**；
  // **失败**路径（PSCSF 拒绝）会毒化主进程 → 走隔离子进程，见
  // InitDeviceFailurePathsMatchOfficial / InitDeviceDfChildProbe。
  struct { unsigned df; const char* tag; } df_ok_cases[] = {
      {0x00, "zero"},
      {0x01, "Spin"},
      {0x04, "Blocking"},
      {0x08, "MapHost (masked out)"},
      {0x10, "Lmem"},
      {0x20, "0x20"},
      {0x40, "0x40"},
      {0x80, "SyncMemops"},
      {0x84, "0x84"},
      {0x88, "0x88 (masked to 0x80)"},
      {0x90, "0x90"},
  };
  for (const auto& c : df_ok_cases) {
    const int rc_off = static_cast<int>(official->init_device(0, c.df, 0x1));
    const int rc_ours = static_cast<int>(ours->init_device(0, c.df, 0x1));
    EXPECT_EQ(rc_off, kSuccess);
    EXPECT_EQ(rc_ours, kSuccess);
    // flags 读回：两侧一致（InitDevice 经 PSCSF 改了 primary 的 saved/live）。
    unsigned g_off = 0xdeadbeef;
    unsigned g_ours = 0xdeadbeef;
    ASSERT_EQ(static_cast<int>(official->get_device_flags(&g_off)), kSuccess);
    ASSERT_EQ(static_cast<int>(ours->get_device_flags(&g_ours)), kSuccess);
    EXPECT_EQ(g_off, g_ours);
    // 复位（Set(0) → live=0x8 / saved=0，实测）。
    ASSERT_EQ(static_cast<int>(official->set_device_flags(0x00)), kSuccess);
  }

  // 复位到进入时的值。
  ASSERT_EQ(static_cast<int>(official->set_device_flags(base_off)), kSuccess);
}

// ── InitDevice 失败路径：隔离子进程探针 ────────────────────────────────────
//
// ⚠ 实测（2026-12-05 · 独立进程 · pinit 探针 mode 2/6/9/10/11/12）：官方
//   cudaInitDevice 的 **PSCSF 失败路径**（deviceFlags 被驱动拒绝，如 0x100）
//   会让线程的当前 context 进入「**不可清除**」状态 —— 之后
//   cuCtxSetCurrent(NULL) 返回 0 但**不清除**（GetCurrent 仍返回旧 context）。
//   驱动层面的等价调用（retain + SetCurrent + PSCSF(失败)）**全部干净** →
//   这是官方 runtime 内部失败路径特有的状态；我们的实现（失败不复位 current）
//   **不复现**该 quirk（mode 9 干净）—— runtime API 层面不可观测（失败后
//   Get/Set/GetDeviceFlags 全部正常，mode 12），只在裸驱动 SetCurrent(NULL)
//   下可见 → 记录为已知差异（surface/SA-0045.md §5.3），不猜测复刻。
//   ⚠ 在主进程跑官方失败路径会**毒化后续用例**（实测：把
//   CudnnConvGpu/GemmKernel 的 NoCurrentContextIsReported 连带弄挂）→
//   按 DriverInit.ChildProbe 的模式：**每个 (side, df) 一个隔离子进程**。
//
// 子进程协议：父进程设 OPENCUDA_DLF_{CHILD,SIDE,DF,RESULT} 并
// setenv(OPENCUDA_TEST_FILTER, "DeviceLimitsFlags.InitDeviceDfChildProbe")
// 后 execl 自己；子进程跑一个失败用例，把「rc cur_is_nil」写进结果文件，
// 立刻 _exit(0)（跳过 CUDA teardown —— 探针故意留下毒状态，退出行为要确定）。

std::string DlfResultFile(long pid, const std::string& side, unsigned df) {
  char name[128];
  std::snprintf(name, sizeof(name), "/tmp/opencuda-dlf-%ld-%s-%x.result", pid, side.c_str(),
                df);
  return std::string(name);
}

// 起一个子进程跑**一个** (side, df) 失败用例。返回 true = 子进程正常退出。
bool SpawnDlfChild(const std::string& side, unsigned df) {
  const std::string result = DlfResultFile(::getpid(), side, df);
  ::unlink(result.c_str());
  std::fflush(stdout);
  std::fflush(stderr);
  const pid_t pid = ::fork();
  if (pid < 0) {
    return false;
  }
  if (pid == 0) {
    char df_hex[32];
    std::snprintf(df_hex, sizeof(df_hex), "0x%x", df);
    ::setenv("OPENCUDA_DLF_CHILD", "1", 1);
    ::setenv("OPENCUDA_DLF_SIDE", side.c_str(), 1);
    ::setenv("OPENCUDA_DLF_DF", df_hex, 1);
    ::setenv("OPENCUDA_DLF_RESULT", result.c_str(), 1);
    ::setenv("OPENCUDA_TEST_FILTER", "DeviceLimitsFlags.InitDeviceDfChildProbe", 1);
    ::execl("/proc/self/exe", "opencuda_unit_tests", static_cast<char*>(nullptr));
    ::_exit(127);  // exec 失败
  }
  int status = 0;
  return ::waitpid(pid, &status, 0) == pid;
}

// 读结果文件（"rc cur_nil"）；读不到返回 false（= 子进程崩了或没跑）。
bool ReadDlfResult(const std::string& path, int* rc, int* cur_nil) {
  std::FILE* file = std::fopen(path.c_str(), "r");
  if (file == nullptr) {
    return false;
  }
  int v_rc = -998;
  int v_nil = -998;
  const bool ok = std::fscanf(file, "%d %d", &v_rc, &v_nil) == 2;
  std::fclose(file);
  if (!ok) {
    return false;
  }
  *rc = v_rc;
  *cur_nil = v_nil;
  return true;
}

TEST(DeviceLimitsFlags, InitDeviceDfChildProbe) {
  if (std::getenv("OPENCUDA_DLF_CHILD") == nullptr) {
    SKIP_TEST("只在隔离子进程里执行（官方 InitDevice 失败路径会毒化主进程状态）");
  }
  const char* side_env = std::getenv("OPENCUDA_DLF_SIDE");
  const char* df_env = std::getenv("OPENCUDA_DLF_DF");
  const char* result_env = std::getenv("OPENCUDA_DLF_RESULT");
  if (side_env == nullptr || df_env == nullptr || result_env == nullptr) {
    SKIP_TEST("子进程缺少 OPENCUDA_DLF_{SIDE,DF,RESULT}");
  }
  const std::string side(side_env);
  const std::string path = (side == "official") ? opencuda::cudart_test::OfficialCopyPath()
                                                : opencuda::cudart_test::ProductPath();
  if (path.empty()) {
    SKIP_TEST("子进程找不到要测的库（" + side + "）");
  }
  void* handle = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    SKIP_TEST("子进程 dlopen 失败（" + side + "）");
  }
  auto set_device = reinterpret_cast<SetDeviceFn>(::dlsym(handle, "cudaSetDevice"));
  auto init_device = reinterpret_cast<InitDeviceFn>(::dlsym(handle, "cudaInitDevice"));
  if (set_device == nullptr || init_device == nullptr) {
    SKIP_TEST("子进程 dlsym 失败");
  }
  if (set_device(0) != cudaSuccess) {
    SKIP_TEST("子进程 cudaSetDevice(0) 失败");
  }
  const unsigned df = static_cast<unsigned>(std::strtoul(df_env, nullptr, 16));
  const int rc = static_cast<int>(init_device(0, df, 0x01));

  // 足迹：失败路径之后 current 是否为 nil（实测两侧都留 current=primary）。
  int cur_nil = -997;
  {
    void* dl = ::dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (dl != nullptr) {
      auto get_current =
          reinterpret_cast<CUresult (*)(CUcontext*)>(::dlsym(dl, "cuCtxGetCurrent"));
      if (get_current != nullptr) {
        CUcontext cur = reinterpret_cast<CUcontext>(0x1);
        if (get_current(&cur) == CUDA_SUCCESS) {
          cur_nil = (cur == nullptr) ? 1 : 0;
        }
      }
    }
  }

  std::FILE* file = std::fopen(result_env, "w");
  if (file != nullptr) {
    std::fprintf(file, "%d %d\n", rc, cur_nil);
    std::fclose(file);
  }
  std::fflush(nullptr);
  ::_exit(0);  // 立刻退出：跳过 CUDA teardown（毒状态是故意的）
}

TEST(DeviceLimitsFlags, InitDeviceFailurePathsMatchOfficial) {
  if (std::getenv("OPENCUDA_DLF_CHILD") != nullptr) {
    SKIP_TEST("本用例只在主进程里跑（子进程由 InitDeviceDfChildProbe 承担）");
  }
  if (opencuda::cudart_test::OfficialCopyPath().empty()) {
    SKIP_TEST("改名副本未准备（官方那侧跑不起来）");
  }
  if (opencuda::cudart_test::ProductPath().empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  // 失败 deviceFlags（PSCSF 拒绝）：每个值、每一侧各一个隔离子进程。
  // 实测期望：全部 rc=1；失败路径之后 current 都非 nil（= primary 被留在
  // current 上 —— 官方如此、我们也如此，见 §5.3 的差异说明）。
  const unsigned fail_dfs[] = {0x100, 0x07, 0x9f, 0x80000000u};
  for (unsigned df : fail_dfs) {
    int rc_off = -996;
    int nil_off = -996;
    int rc_ours = -996;
    int nil_ours = -996;
    EXPECT_TRUE(SpawnDlfChild("official", df));
    EXPECT_TRUE(ReadDlfResult(DlfResultFile(::getpid(), "official", df), &rc_off, &nil_off));
    EXPECT_TRUE(SpawnDlfChild("ours", df));
    EXPECT_TRUE(ReadDlfResult(DlfResultFile(::getpid(), "ours", df), &rc_ours, &nil_ours));
    EXPECT_EQ(rc_off, kInvalidValue);
    EXPECT_EQ(rc_ours, kInvalidValue);
    EXPECT_EQ(rc_off, rc_ours);
    EXPECT_EQ(nil_off, 0);  // current 非 nil（primary 被留在 current 上）
    EXPECT_EQ(nil_ours, nil_off);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// PCI 总线（cudaDeviceGetPCIBusId / cudaDeviceGetByPCIBusId）
// ════════════════════════════════════════════════════════════════════════════

TEST(DeviceLimitsFlags, PciBusIdMatchesOfficialByteExact) {
  const Side* official = nullptr;
  const Side* ours = nullptr;
  if (!EnsureBothSides(&official, &ours)) {
    SKIP_TEST("产物或改名副本未就绪");
  }
  ASSERT_EQ(static_cast<int>(official->set_device_fn(0)), kSuccess);

  // len 扫描：两侧 rc **与 buf 全部 80 字节**逐字节相同（含毒化区 ——
  // 证明越界写行为也一致）。实测：len≥13 → 0 + 完整串+NUL；len=12/8/2/1 →
  // 1 + 截断串+NUL；len=0 → 1 + 不写；len=-5 → 1 + 写 12 字节。
  const int lens[] = {64, 16, 13, 12, 8, 2, 1, 0, -5};
  for (int len : lens) {
    char buf_off[80];
    char buf_ours[80];
    std::memset(buf_off, 0xAB, sizeof(buf_off));
    std::memset(buf_ours, 0xAB, sizeof(buf_ours));
    const int rc_off =
        static_cast<int>(official->device_get_pci_bus_id(buf_off, len, 0));
    const int rc_ours = static_cast<int>(ours->device_get_pci_bus_id(buf_ours, len, 0));
    EXPECT_EQ(rc_off, rc_ours);
    EXPECT_TRUE(std::memcmp(buf_off, buf_ours, sizeof(buf_off)) == 0);
    if (len >= 13) {
      EXPECT_EQ(rc_off, kSuccess);  // 实测：完整串装得下 → 0
    } else {
      EXPECT_EQ(rc_off, kInvalidValue);
    }
  }

  // 非法设备 → 101，buf **不被写**（实测两侧都是）。
  for (int dev : {-1, 99}) {
    char buf_off[80];
    char buf_ours[80];
    std::memset(buf_off, 0xAB, sizeof(buf_off));
    std::memset(buf_ours, 0xAB, sizeof(buf_ours));
    EXPECT_EQ(static_cast<int>(official->device_get_pci_bus_id(buf_off, 64, dev)),
              kInvalidDevice);
    EXPECT_EQ(static_cast<int>(ours->device_get_pci_bus_id(buf_ours, 64, dev)),
              kInvalidDevice);
    EXPECT_TRUE(std::memcmp(buf_off, buf_ours, sizeof(buf_off)) == 0);
    EXPECT_EQ((unsigned char)buf_off[0], 0xABu);
    EXPECT_EQ((unsigned char)buf_ours[0], 0xABu);
  }

  // buf=NULL → 1（**先于**设备校验 —— 实测 (NULL, 64, 99) 也是 1）。
  EXPECT_EQ(static_cast<int>(official->device_get_pci_bus_id(nullptr, 64, 0)),
            kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours->device_get_pci_bus_id(nullptr, 64, 0)),
            kInvalidValue);
  EXPECT_EQ(static_cast<int>(official->device_get_pci_bus_id(nullptr, 0, 0)),
            kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours->device_get_pci_bus_id(nullptr, 0, 0)),
            kInvalidValue);
  EXPECT_EQ(static_cast<int>(official->device_get_pci_bus_id(nullptr, 64, 99)),
            kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours->device_get_pci_bus_id(nullptr, 64, 99)),
            kInvalidValue);
}

TEST(DeviceLimitsFlags, PciByBusIdMatchesOfficial) {
  const Side* official = nullptr;
  const Side* ours = nullptr;
  if (!EnsureBothSides(&official, &ours)) {
    SKIP_TEST("产物或改名副本未就绪");
  }
  ASSERT_EQ(static_cast<int>(official->set_device_fn(0)), kSuccess);

  // 先取真实 id（官方侧）。
  char id[64];
  std::memset(id, 0, sizeof(id));
  ASSERT_EQ(static_cast<int>(official->device_get_pci_bus_id(id, 64, 0)), kSuccess);

  // 小写化（实测：驱动接受小写）。
  char lower[64];
  std::memset(lower, 0, sizeof(lower));
  for (int i = 0; id[i] != '\0'; ++i) {
    lower[i] = (id[i] >= 'A' && id[i] <= 'Z') ? static_cast<char>(id[i] + 32) : id[i];
  }

  // 真实 id / 小写 / 前导空格 / 坏尾巴 → 0 + dev=0（实测）。
  const char* accepted[] = {id, lower, " 0000:01:00.0", "0000:01:00.0X"};
  for (const char* s : accepted) {
    int dev_off = -12345;
    int dev_ours = -12345;
    const int rc_off = static_cast<int>(official->device_get_by_pci_bus_id(&dev_off, s));
    const int rc_ours = static_cast<int>(ours->device_get_by_pci_bus_id(&dev_ours, s));
    EXPECT_EQ(rc_off, kSuccess);
    EXPECT_EQ(rc_ours, kSuccess);
    EXPECT_EQ(dev_off, 0);
    EXPECT_EQ(dev_ours, 0);
  }

  // 不存在 → 101；短串 / 空串 / NULL id → 1；**失败时 dev 出参不被写**。
  struct { const char* s; int expect; const char* tag; } rejected[] = {
      {"0000:00:00.0", kInvalidDevice, "nonexistent"},
      {"0", kInvalidValue, "short"},
      {"", kInvalidValue, "empty"},
      {"0000:01:00.0 ", kInvalidValue, "trailing-space"},
      {nullptr, kInvalidValue, "NULL-id"},
  };
  for (const auto& c : rejected) {
    int dev_off = -12345;
    int dev_ours = -12345;
    const int rc_off = static_cast<int>(official->device_get_by_pci_bus_id(&dev_off, c.s));
    const int rc_ours = static_cast<int>(ours->device_get_by_pci_bus_id(&dev_ours, c.s));
    EXPECT_EQ(rc_off, c.expect);
    EXPECT_EQ(rc_ours, c.expect);
    EXPECT_EQ(dev_off, -12345);  // 出参不被写
    EXPECT_EQ(dev_ours, -12345);
  }

  // 出参 dev=NULL → 1（官方**不崩**，实测）；NULL+NULL → 1。
  EXPECT_EQ(static_cast<int>(official->device_get_by_pci_bus_id(nullptr, id)),
            kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours->device_get_by_pci_bus_id(nullptr, id)),
            kInvalidValue);
  EXPECT_EQ(static_cast<int>(official->device_get_by_pci_bus_id(nullptr, nullptr)),
            kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours->device_get_by_pci_bus_id(nullptr, nullptr)),
            kInvalidValue);
}

// ════════════════════════════════════════════════════════════════════════════
// cudaPointerGetAttributes（强定义 + 内部转发官方 —— 判据 = 逐字段一致）
// ════════════════════════════════════════════════════════════════════════════

TEST(DeviceLimitsFlags, PointerGetAttributesMatchesOfficial) {
  const Side* official = nullptr;
  const Side* ours = nullptr;
  if (!EnsureBothSides(&official, &ours)) {
    SKIP_TEST("产物或改名副本未就绪");
  }
  ASSERT_EQ(static_cast<int>(official->set_device_fn(0)), kSuccess);

  // ── 类 1：cudaMalloc（设备内存）─────────────────────────────────────────
  {
    void* p = nullptr;
    ASSERT_EQ(static_cast<int>(official->malloc_fn(&p, 256)), kSuccess);
    cudaPointerAttributes a_off;
    cudaPointerAttributes a_ours;
    std::memset(&a_off, 0xCD, sizeof(a_off));
    std::memset(&a_ours, 0xCD, sizeof(a_ours));
    const int rc_off = static_cast<int>(official->pointer_get_attributes(&a_off, p));
    const int rc_ours = static_cast<int>(ours->pointer_get_attributes(&a_ours, p));
    EXPECT_EQ(rc_off, kSuccess);
    EXPECT_EQ(rc_ours, kSuccess);
    EXPECT_EQ(static_cast<int>(a_off.type), static_cast<int>(a_ours.type));
    EXPECT_EQ(a_off.device, a_ours.device);
    EXPECT_TRUE(a_off.devicePointer == a_ours.devicePointer);
    EXPECT_TRUE(a_off.hostPointer == a_ours.hostPointer);
    // 实测语义（2026-12-05）：type=Device(2)、device=0、dp=ptr、hp=nil。
    EXPECT_EQ(static_cast<int>(a_off.type), static_cast<int>(cudaMemoryTypeDevice));
    EXPECT_EQ(a_off.device, 0);
    EXPECT_TRUE(a_off.devicePointer == p);
    EXPECT_TRUE(a_off.hostPointer == nullptr);
    official->free_fn(p);
  }

  // ── 类 2：cudaMallocHost（锁页宿主内存）─────────────────────────────────
  {
    void* p = nullptr;
    ASSERT_EQ(static_cast<int>(official->malloc_host_fn(&p, 256)), kSuccess);
    cudaPointerAttributes a_off;
    cudaPointerAttributes a_ours;
    std::memset(&a_off, 0xCD, sizeof(a_off));
    std::memset(&a_ours, 0xCD, sizeof(a_ours));
    EXPECT_EQ(static_cast<int>(official->pointer_get_attributes(&a_off, p)), kSuccess);
    EXPECT_EQ(static_cast<int>(ours->pointer_get_attributes(&a_ours, p)), kSuccess);
    EXPECT_TRUE(PtrAttrsMeaningfulEqual(a_off, a_ours));
    // 实测语义：type=Host(1)、device=0、dp=hp=UVA 别名（=ptr）。
    EXPECT_EQ(static_cast<int>(a_off.type), static_cast<int>(cudaMemoryTypeHost));
    EXPECT_EQ(a_off.device, 0);
    EXPECT_TRUE(a_off.devicePointer == p);
    EXPECT_TRUE(a_off.hostPointer == p);
    official->free_host_fn(p);
  }

  // ── 类 3：cudaMallocManaged（托管内存）──────────────────────────────────
  // ⚠ 参数个数：**3 参**（cuda_runtime_api.h:4548/4550，flags 默认
  //   cudaMemAttachGlobal）—— 曾按 2 参 typedef 调用（ABI 错配 → 垃圾 flags
  //   → rc=1），一度误判成「dlopen 加载限制」。现按官方 3 参调用。
  //   若仍失败（本机托管分配的历史不确定性，坑 #19）→ 跳过本子用例。
  {
    void* p = nullptr;
    // flags = cudaMemAttachGlobal（0x01）= 官方 C++ 默认值（4548 的 __dv）。
    const int ar = static_cast<int>(official->malloc_managed_fn(&p, 256, cudaMemAttachGlobal));
    if (ar != kSuccess) {
      std::fprintf(stderr,
                   "    [note] cudaMallocManaged rc=%d —— 本机托管分配失败（非 ABI 问题："
                   "flags 已按官方 3 参传 cudaMemAttachGlobal），跳过托管子类\n",
                   ar);
    } else {
      cudaPointerAttributes a_off;
      cudaPointerAttributes a_ours;
      std::memset(&a_off, 0xCD, sizeof(a_off));
      std::memset(&a_ours, 0xCD, sizeof(a_ours));
      EXPECT_EQ(static_cast<int>(official->pointer_get_attributes(&a_off, p)), kSuccess);
      EXPECT_EQ(static_cast<int>(ours->pointer_get_attributes(&a_ours, p)), kSuccess);
      EXPECT_TRUE(PtrAttrsMeaningfulEqual(a_off, a_ours));
      // 实测语义：type=Managed(3)、device=0、dp=hp=ptr。
      EXPECT_EQ(static_cast<int>(a_off.type), static_cast<int>(cudaMemoryTypeManaged));
      EXPECT_EQ(a_off.device, 0);
      EXPECT_TRUE(a_off.devicePointer == p);
      EXPECT_TRUE(a_off.hostPointer == p);
      official->free_fn(p);
    }
  }

  // ── 类 4：栈变量（未注册宿主内存）───────────────────────────────────────
  {
    int stack_var = 42;
    void* p = static_cast<void*>(&stack_var);
    cudaPointerAttributes a_off;
    cudaPointerAttributes a_ours;
    std::memset(&a_off, 0xCD, sizeof(a_off));
    std::memset(&a_ours, 0xCD, sizeof(a_ours));
    EXPECT_EQ(static_cast<int>(official->pointer_get_attributes(&a_off, p)), kSuccess);
    EXPECT_EQ(static_cast<int>(ours->pointer_get_attributes(&a_ours, p)), kSuccess);
    EXPECT_TRUE(PtrAttrsMeaningfulEqual(a_off, a_ours));
    // 实测语义（CUDA 11+ 文档化行为）：type=Unregistered(0)、device=-2
    // （cudaInvalidDeviceId）、dp=nil、hp=ptr。
    EXPECT_EQ(static_cast<int>(a_off.type), static_cast<int>(cudaMemoryTypeUnregistered));
    EXPECT_EQ(a_off.device, -2);
    EXPECT_TRUE(a_off.devicePointer == nullptr);
    EXPECT_TRUE(a_off.hostPointer == p);
  }

  // ── 类 5：未分配地址（0x1）与 cudaFree 之后的地址 ───────────────────────
  {
    cudaPointerAttributes a_off;
    cudaPointerAttributes a_ours;
    std::memset(&a_off, 0xCD, sizeof(a_off));
    std::memset(&a_ours, 0xCD, sizeof(a_ours));
    EXPECT_EQ(static_cast<int>(
                  official->pointer_get_attributes(&a_off, reinterpret_cast<void*>(0x1))),
              kSuccess);  // 实测：0x1 → rc=0 + Unregistered（不是错误！）
    EXPECT_EQ(static_cast<int>(ours->pointer_get_attributes(&a_ours, reinterpret_cast<void*>(0x1))),
              kSuccess);
    EXPECT_TRUE(PtrAttrsMeaningfulEqual(a_off, a_ours));
    EXPECT_EQ(static_cast<int>(a_off.type), static_cast<int>(cudaMemoryTypeUnregistered));
    EXPECT_TRUE(a_off.hostPointer == reinterpret_cast<void*>(0x1));
  }
  {
    void* p = nullptr;
    ASSERT_EQ(static_cast<int>(official->malloc_fn(&p, 256)), kSuccess);
    official->free_fn(p);
    cudaPointerAttributes a_off;
    cudaPointerAttributes a_ours;
    std::memset(&a_off, 0xCD, sizeof(a_off));
    std::memset(&a_ours, 0xCD, sizeof(a_ours));
    EXPECT_EQ(static_cast<int>(official->pointer_get_attributes(&a_off, p)), kSuccess);
    EXPECT_EQ(static_cast<int>(ours->pointer_get_attributes(&a_ours, p)), kSuccess);
    EXPECT_TRUE(PtrAttrsMeaningfulEqual(a_off, a_ours));
    // 实测：释放后的地址 → Unregistered + hp=旧地址。
    EXPECT_EQ(static_cast<int>(a_off.type), static_cast<int>(cudaMemoryTypeUnregistered));
    EXPECT_TRUE(a_off.hostPointer == p);
  }

  // ── 附加：NULL 指针 → rc=0 + Unregistered + hp=nil（实测）───────────────
  {
    cudaPointerAttributes a_off;
    cudaPointerAttributes a_ours;
    std::memset(&a_off, 0xCD, sizeof(a_off));
    std::memset(&a_ours, 0xCD, sizeof(a_ours));
    EXPECT_EQ(static_cast<int>(official->pointer_get_attributes(&a_off, nullptr)), kSuccess);
    EXPECT_EQ(static_cast<int>(ours->pointer_get_attributes(&a_ours, nullptr)), kSuccess);
    EXPECT_TRUE(PtrAttrsMeaningfulEqual(a_off, a_ours));
    EXPECT_EQ(static_cast<int>(a_off.type), static_cast<int>(cudaMemoryTypeUnregistered));
    EXPECT_TRUE(a_off.hostPointer == nullptr);
  }

  // ── 附加：cudaArray 句柄 → 官方按「未注册宿主内存」处理（实测）──────────
  // ⚠ 参数个数：**5 参**（cuda_runtime_api.h:4713，flags 默认 0）—— 曾按
  //   4 参 typedef 调用（ABI 错配 → rc=1，误判成「dlopen 限制」）。现按 5 参。
  {
    cudaArray_t arr = nullptr;
    // ⚠ 不调 cudaCreateChannelDesc —— CUDA 13.0 里它是「声明在头文件、
    //   libcudart 不再导出」的 C API（链接期 undefined reference；探针轮
    //   实测过语义 = 直接填字段）。结构体布局：{int x,y,z,w; enum f;}
    //   （driver_types.h:1169）。
    cudaChannelFormatDesc desc = {};
    desc.x = 32;
    desc.y = 0;
    desc.z = 0;
    desc.w = 0;
    desc.f = cudaChannelFormatKindSigned;
    const int rar = static_cast<int>(
        official->malloc_array_fn(&arr, &desc, 16, 16, 0u));  // flags=0 = 官方默认（4713 __dv(0)）
    if (rar != kSuccess) {
      std::fprintf(stderr,
                   "    [note] cudaMallocArray rc=%d —— flags 已按官方 5 参传 0，仍失败 → "
                   "跳过 array 子类\n",
                   rar);
    } else {
      cudaPointerAttributes a_off;
      cudaPointerAttributes a_ours;
      std::memset(&a_off, 0xCD, sizeof(a_off));
      std::memset(&a_ours, 0xCD, sizeof(a_ours));
      EXPECT_EQ(static_cast<int>(official->pointer_get_attributes(&a_off, arr)), kSuccess);
      EXPECT_EQ(static_cast<int>(ours->pointer_get_attributes(&a_ours, arr)), kSuccess);
      EXPECT_TRUE(PtrAttrsMeaningfulEqual(a_off, a_ours));
      EXPECT_EQ(static_cast<int>(a_off.type), static_cast<int>(cudaMemoryTypeUnregistered));
      EXPECT_TRUE(a_off.hostPointer == arr);
      official->free_array_fn(arr);
    }
  }
}

TEST(DeviceLimitsFlags, PointerGetAttributesNullAttrs) {
  const Side* official = nullptr;
  const Side* ours = nullptr;
  if (!EnsureBothSides(&official, &ours)) {
    SKIP_TEST("产物或改名副本未就绪");
  }
  ASSERT_EQ(static_cast<int>(official->set_device_fn(0)), kSuccess);

  // attrs=NULL：合法指针与非法指针都 → 1（实测；官方**不崩**）。
  void* p = nullptr;
  ASSERT_EQ(static_cast<int>(official->malloc_fn(&p, 256)), kSuccess);
  EXPECT_EQ(static_cast<int>(official->pointer_get_attributes(nullptr, p)), kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours->pointer_get_attributes(nullptr, p)), kInvalidValue);
  EXPECT_EQ(static_cast<int>(official->pointer_get_attributes(nullptr, reinterpret_cast<void*>(0x1))),
            kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours->pointer_get_attributes(nullptr, reinterpret_cast<void*>(0x1))),
            kInvalidValue);
  official->free_fn(p);

  // ⚠ reserved[8] 的处置（任务书 §七.7 的「出参原样透传」边界）：
  //   官方会往 reserved 写**自己的栈残留**（实测：预置 0 后调用 → reserved
  //   非 0；同进程两次调用 → 64 字节里差 2 字节）→ **不可逐字节复现**。
  //   本符号是内部转发 → 官方写什么就是什么 → 与官方**天然一致**（连垃圾
  //   的「行为类」都一致：非确定性的栈残留）。此用例只钉住「转发路径不
  //   自己清 0 / 不自己编造」：两侧对同一指针的 4 个有效字段一致（上面
  //   已验），reserved 不参与比对（比对它没有意义 —— 官方自己也两次不同）。
  cudaPointerAttributes a_off;
  cudaPointerAttributes a_ours;
  std::memset(&a_off, 0, sizeof(a_off));
  std::memset(&a_ours, 0, sizeof(a_ours));
  int stack_var = 3;
  ASSERT_EQ(static_cast<int>(official->pointer_get_attributes(&a_off, &stack_var)), kSuccess);
  ASSERT_EQ(static_cast<int>(ours->pointer_get_attributes(&a_ours, &stack_var)), kSuccess);
  EXPECT_TRUE(PtrAttrsMeaningfulEqual(a_off, a_ours));
  // 官方确实写了非零的 reserved（栈残留）→ 我们（转发）也写了 → 两侧都非全零
  // 的概率极高，但**不断言**（栈残留理论上可能全零）—— 只记录。
}
