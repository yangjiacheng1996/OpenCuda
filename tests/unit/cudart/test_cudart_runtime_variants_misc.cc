// OpenCuda · 单元测试 · libcudart「默认流变体余量（19）+ 零散（7）」
//
// 任务：T-m7-variants-remainder-and-misc · SA-0059（阶段 2 批次 E6）
//
// ── 这一批在验证什么 ─────────────────────────────────────────────────────────
//
// 26 个符号 = 14 个 `_ptsz`（翻译默认流 → 调我们的基名）+ 5 个 `_ptds`
// （**保持转发**，SA-0034 已决）+ 5 个驱动直通零散符号 + 2 个显式转发零散
// 符号（cudaSetValidDevices / cudaGetKernel）。
//
// 判据分四层：
//
//   ① **产物级**：26 个符号在产物里各是一条**强定义（T）**，且归属我们
//      （dladdr 反查不是官方改名副本）。
//   ② **行为级**：同一个进程里，从**产物**与**改名副本**各取一份符号，
//      用**完全相同的输入**并排调用 → 返回值必须**完全相等**，出参逐字段
//      比对（错误路径含「出参写不写」）。
//   ③ **翻译判据**：`cudaStreamGetId` 的 id（`_ptsz`(0) == per-thread 的 id
//      ≠ legacy 的 id）+ `cudaStreamCopyAttributes` 的 **priority 落点**
//      （两个 stream 参数都被翻译 —— 确定性证据，见 SA-0059.md §四）。
//      ⚠ SA-0050 已证：排队（耗时）判据对异步符号**不成立** → 本批一律用
//      落点 / 计数钩子 / 同码。
//   ④ **计数钩子**：19 条自研路径 +1/次；7 条纯转发 +0/次。
//
// ── 不进单测的路径（AGENTS.md §9.2.1 第 3/4 条；实测依据 SA-0059.md）──────
//
//   * **已销毁的流**喂任何 `_ptsz` / 基名：官方**段错误**（8 个符号逐个
//     独立进程实测 exit=139）→ 不进单测/差分（我们的实现透传给驱动，
//     行为自然一致）。
//   * `cudaStreamGetDevice(…, NULL)` 出参：官方**段错误** → 不进单测。
//   * `cudaStreamAttachMemAsync(…, flags=0)`：官方与驱动**都段错误** →
//     不进单测。
//   * `cudaGetDriverEntryPoint(NULL/NULL 出参, …)`：官方**段错误** → 不进。
//   * `cudaStreamGetAttribute/SetAttribute` 的 value 出参 NULL：官方段错误
//     → 不进（基名实现已挡，本批不重复测）。
//
// ── 本机实测摘要（2026-12-05 · CUDA 13.0 · RTX 4070 Laptop · WSL）──────────
//
//   * `_ptsz`(stream=0) 与基名(stream=0) 在全部错误路径逐项同码（14 个 ×
//     default/legacy/per-thread 三形态，无例外）；
//   * `cudaStreamGetId`：`_ptsz`(0) 的 id == per-thread 的 id（本机 14），
//     基名(0) 的 id == legacy 的 id（本机 7）→ 翻译的确定性证据；
//   * `cudaStreamAttachMemAsync` 例外（基名层，**非本批引入**）：官方
//     基名(stream=0, flags=Single) → 1，而 `_ptsz`(0) → 0；我们的
//     `_ptsz` 翻译后 → 0，与官方 `_ptsz` 同码 ✓（基名的差异已记录，
//     属 stream_launch_dispatch_event.cc 的既有行为，白名单外不改）；
//   * `cudaMemGetInfo` 官方**不校验 NULL 出参**（rc=0，只写非 NULL 的）；
//   * `cudaMallocPitch` / `cudaMalloc3D` 的校验顺序与出参写入行为见
//     SA-0059.md §五（零 extent 短路写 NULL/0；驱动出错仍写出参）；
//   * `cudaCtxResetPersistingL2Cache`：有 context 时官方 == 驱动 == 0；
//   * `cudaSetValidDevices`：(NULL,0)→0 · (arr,0)→0 · (NULL,len≠0)→1 ·
//     len<0→1 · len>设备数→1（优先于设备号判定）· 设备号非法→101 · 合法→0；
//   * `cudaGetKernel`：(NULL,NULL)→1 · 未注册地址→98（不段错误）。
//
// ⚠ 每个测量独立进程的要求只针对**耗时/排队**类判据（SA-0034）；本批全部
//   是用返回码/出参/落点/计数 → 同进程并排调用即可（与 SA-0034/SA-0043
//   的单测同一做法）。

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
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

// ── 函数指针类型（**显式**写，不用 decltype —— 官方把 cudaMemcpyToArray 等
//    一族标成 deprecated，decltype(&::…) 会触发告警）─────────────────────────
using StreamGetIdFn = cudaError_t (*)(cudaStream_t, unsigned long long*);
using StreamGetPriorityFn = cudaError_t (*)(cudaStream_t, int*);
using StreamGetDeviceFn = cudaError_t (*)(cudaStream_t, int*);
using StreamGetAttributeFn = cudaError_t (*)(cudaStream_t, cudaStreamAttrID, cudaStreamAttrValue*);
using StreamSetAttributeFn = cudaError_t (*)(cudaStream_t, cudaStreamAttrID, const cudaStreamAttrValue*);
using StreamCopyAttributesFn = cudaError_t (*)(cudaStream_t, cudaStream_t);
using StreamWaitEventFn = cudaError_t (*)(cudaStream_t, cudaEvent_t, unsigned int);
using StreamAddCallbackFn = cudaError_t (*)(cudaStream_t, cudaStreamCallback_t, void*, unsigned int);
using StreamAttachMemAsyncFn = cudaError_t (*)(cudaStream_t, void*, size_t, unsigned int);
using LaunchHostFuncFn = cudaError_t (*)(cudaStream_t, cudaHostFn_t, void*);
using LaunchCoopKernelFn = cudaError_t (*)(const void*, dim3, dim3, void**, size_t, cudaStream_t);
using SignalExtSemFn = cudaError_t (*)(const cudaExternalSemaphore_t*, const cudaExternalSemaphoreSignalParams*, unsigned int, cudaStream_t);
using WaitExtSemFn = cudaError_t (*)(const cudaExternalSemaphore_t*, const cudaExternalSemaphoreWaitParams*, unsigned int, cudaStream_t);
using GetDriverEntryPointFn = cudaError_t (*)(const char*, void**, unsigned long long, enum cudaDriverEntryPointQueryResult*);
using MemcpyToArrayFn = cudaError_t (*)(cudaArray_t, size_t, size_t, const void*, size_t, cudaMemcpyKind);
using MemcpyFromArrayFn = cudaError_t (*)(void*, cudaArray_const_t, size_t, size_t, size_t, cudaMemcpyKind);
using MemcpyArrayToArrayFn = cudaError_t (*)(cudaArray_t, size_t, size_t, cudaArray_const_t, size_t, size_t, size_t, cudaMemcpyKind);
using Memset2DFn = cudaError_t (*)(void*, size_t, int, size_t, size_t);
using Memset3DFn = cudaError_t (*)(cudaPitchedPtr, int, cudaExtent);
using DriverGetVersionFn = cudaError_t (*)(int*);
using MemGetInfoFn = cudaError_t (*)(size_t*, size_t*);
using CtxResetL2Fn = cudaError_t (*)(void);
using SetValidDevicesFn = cudaError_t (*)(int*, int);
using MallocPitchFn = cudaError_t (*)(void**, size_t*, size_t, size_t);
using Malloc3DFn = cudaError_t (*)(cudaPitchedPtr*, cudaExtent);
using GetKernelFn = cudaError_t (*)(cudaKernel_t*, const void*);
using LocalCountFn = unsigned long long (*)(void);

// 官方侧辅助（都从改名副本取）。
using MallocFn = cudaError_t (*)(void**, size_t);
using FreeFn = cudaError_t (*)(void*);
// ⚠ cudaMallocManaged 的函数指针类型**不在 Official() 里急切解析** ——
//   实测（SA-0059.md §七，probe20/24）：官方 cudaMallocManaged 在**本单测
//   二进制（-O0 编译）里必返回 1**，同一探针源码 -O1 编译则返回 0（三轮
//   3/3 确定性，-O2 也失败）→ 托管内存用例在**前奏之后**现场 dlsym 并
//   容忍 SKIP（见 PtszAttachMemManagedAndException）。
using MallocManagedFn = cudaError_t (*)(void**, size_t);
using StreamCreateFn = cudaError_t (*)(cudaStream_t*);
using StreamDestroyFn = cudaError_t (*)(cudaStream_t);
using EventCreateFn = cudaError_t (*)(cudaEvent_t*);
using EventDestroyFn = cudaError_t (*)(cudaEvent_t);
using MallocArrayFn = cudaError_t (*)(cudaArray_t*, const cudaChannelFormatDesc*, size_t, size_t, unsigned int);
using FreeArrayFn = cudaError_t (*)(cudaArray_t);
using Memcpy2DFn = cudaError_t (*)(void*, size_t, const void*, size_t, size_t, size_t, cudaMemcpyKind);
using SetDeviceFn = cudaError_t (*)(int);

// ── 这 26 个符号（产物级检查用）─────────────────────────────────────────────
const char* const kTwentySixSymbols[] = {
    // 14 个 `_ptsz`
    "cudaGetDriverEntryPoint_ptsz",
    "cudaLaunchCooperativeKernel_ptsz",
    "cudaLaunchHostFunc_ptsz",
    "cudaStreamAddCallback_ptsz",
    "cudaStreamAttachMemAsync_ptsz",
    "cudaStreamCopyAttributes_ptsz",
    "cudaStreamGetAttribute_ptsz",
    "cudaStreamGetDevice_ptsz",
    "cudaStreamGetId_ptsz",
    "cudaStreamGetPriority_ptsz",
    "cudaStreamSetAttribute_ptsz",
    "cudaStreamWaitEvent_ptsz",
    "cudaSignalExternalSemaphoresAsync_ptsz",
    "cudaWaitExternalSemaphoresAsync_ptsz",
    // 5 个 `_ptds`
    "cudaMemcpyToArray_ptds",
    "cudaMemcpyFromArray_ptds",
    "cudaMemcpyArrayToArray_ptds",
    "cudaMemset2D_ptds",
    "cudaMemset3D_ptds",
    // 7 个零散
    "cudaDriverGetVersion",
    "cudaMemGetInfo",
    "cudaCtxResetPersistingL2Cache",
    "cudaSetValidDevices",
    "cudaMalloc3D",
    "cudaMallocPitch",
    "cudaGetKernel",
};

// 默认流的三种形态（实测：cudaStreamDefault=0 / cudaStreamLegacy=0x1 /
// cudaStreamPerThread=0x2）。
const cudaStream_t kDefault = nullptr;
const cudaStream_t kLegacy = reinterpret_cast<cudaStream_t>(uintptr_t(0x1));
const cudaStream_t kPerThread = reinterpret_cast<cudaStream_t>(uintptr_t(0x2));

// 官方实测的行为常量。
constexpr int kInvalidValue = 1;
constexpr int kMemoryAllocation = 2;
constexpr int kInvalidDeviceFunction = 98;
constexpr int kInvalidDevice = 101;
constexpr int kInvalidResourceHandle = 400;
constexpr int kInvalidPitch = 401;

void NoopStreamCallback(cudaStream_t, cudaError_t, void*) {}
void NoopHostFn(void*) {}

// ── 官方侧的辅助函数 ─────────────────────────────────────────────────────────
struct OfficialHelpers {
  MallocFn malloc_fn = nullptr;
  FreeFn free_fn = nullptr;
  StreamCreateFn stream_create_fn = nullptr;
  StreamDestroyFn stream_destroy_fn = nullptr;
  EventCreateFn event_create_fn = nullptr;
  EventDestroyFn event_destroy_fn = nullptr;
  MallocArrayFn malloc_array_fn = nullptr;
  FreeArrayFn free_array_fn = nullptr;
  Memcpy2DFn memcpy2d_fn = nullptr;
  SetDeviceFn set_device_fn = nullptr;
  bool ok = false;
};

const OfficialHelpers& Official() {
  static OfficialHelpers helpers;
  static bool tried = false;
  if (!tried) {
    tried = true;
    helpers.malloc_fn = OfficialSymbol<MallocFn>("cudaMalloc");
    helpers.free_fn = OfficialSymbol<FreeFn>("cudaFree");
    helpers.stream_create_fn = OfficialSymbol<StreamCreateFn>("cudaStreamCreate");
    helpers.stream_destroy_fn = OfficialSymbol<StreamDestroyFn>("cudaStreamDestroy");
    helpers.event_create_fn = OfficialSymbol<EventCreateFn>("cudaEventCreate");
    helpers.event_destroy_fn = OfficialSymbol<EventDestroyFn>("cudaEventDestroy");
    helpers.malloc_array_fn = OfficialSymbol<MallocArrayFn>("cudaMallocArray");
    helpers.free_array_fn = OfficialSymbol<FreeArrayFn>("cudaFreeArray");
    helpers.memcpy2d_fn = OfficialSymbol<Memcpy2DFn>("cudaMemcpy2D");
    helpers.set_device_fn = OfficialSymbol<SetDeviceFn>("cudaSetDevice");
    helpers.ok = helpers.malloc_fn != nullptr && helpers.free_fn != nullptr &&
                 helpers.stream_create_fn != nullptr &&
                 helpers.stream_destroy_fn != nullptr &&
                 helpers.event_create_fn != nullptr &&
                 helpers.event_destroy_fn != nullptr &&
                 helpers.malloc_array_fn != nullptr && helpers.free_array_fn != nullptr &&
                 helpers.memcpy2d_fn != nullptr && helpers.set_device_fn != nullptr;
  }
  return helpers;
}

// 官方 runtime 必须先初始化（建 primary context）→ 驱动 API 才能用。
bool EnsureRuntimeReady() {
  const OfficialHelpers& helpers = Official();
  if (!helpers.ok) {
    return false;
  }
  if (helpers.set_device_fn(0) != cudaSuccess) {
    return false;
  }
  void* probe = nullptr;
  if (helpers.malloc_fn(&probe, 16) != cudaSuccess) {
    return false;
  }
  helpers.free_fn(probe);
  return true;
}

// 释放「我们驱动直通」分配出来的指针（cuMemAllocPitch 的产物）——
// 用驱动 cuMemFree_v2（与分配侧同一套；官方 cudaFree 也认，但驱动侧更直白）。
void DriverFree(void* device) {
  if (device == nullptr) {
    return;
  }
  static void* handle = nullptr;
  if (handle == nullptr) {
    handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  }
  if (handle == nullptr) {
    return;
  }
  using CuMemFreeFn = CUresult (*)(CUdeviceptr);
  const CuMemFreeFn free_fn = reinterpret_cast<CuMemFreeFn>(dlsym(handle, "cuMemFree_v2"));
  if (free_fn != nullptr) {
    free_fn(static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(device)));
  }
}

// ── cudaExtent / cudaPitchedPtr 的手填构造 ───────────────────────────────────
// （官方 make_cudaExtent 在 cuda_runtime.h 里 → 会拉进内部头 → 手填，
//   与 SA-0034 的单测同一做法。）
cudaExtent MakeExtent(size_t width, size_t height, size_t depth) {
  cudaExtent extent = {};
  extent.width = width;
  extent.height = height;
  extent.depth = depth;
  return extent;
}

// 可辨识 pattern。
void FillPattern(unsigned char* buffer, size_t count, unsigned seed) {
  for (size_t i = 0; i < count; ++i) {
    buffer[i] = static_cast<unsigned char>(i * 31 + 7 + seed);
  }
}

// 垃圾预填的出参（验证「写不写」）。
constexpr uintptr_t kGarbagePointer = 0xDEADBEEF;
constexpr size_t kGarbageSize = 0x1234;

bool BothProductsReady() {
  return opencuda::cudart_test::OpenProduct() != nullptr &&
         opencuda::cudart_test::OpenOfficialCopy() != nullptr;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 产物级：26 个符号必须是【强定义】（T），且归属我们
// ════════════════════════════════════════════════════════════════════════════

TEST(RuntimeVariantsMisc, ProductExportsTwentySixStrongDefinitions) {
  const std::string product = opencuda::cudart_test::ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  for (const char* symbol : kTwentySixSymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == opencuda::cublas_test::SymbolBinding::kGlobal);
    EXPECT_TRUE(info.is_function);
  }
}

TEST(RuntimeVariantsMisc, ProductSymbolsBelongToUsNotToOfficialCopy) {
  if (!BothProductsReady()) {
    SKIP_TEST("产物或改名副本未就绪");
  }
  const std::string product = opencuda::cudart_test::ProductPath();
  for (const char* symbol : kTwentySixSymbols) {
    void* address = dlsym(opencuda::cudart_test::OpenProduct(), symbol);
    ASSERT_TRUE(address != nullptr);
    const std::string owner = OwnerPathOf(address);
    EXPECT_TRUE(owner.find("libcudart.so.13") != std::string::npos);
    EXPECT_TRUE(owner.find(product) != std::string::npos);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// `_ptsz` 族：同码矩阵（我们 vs 官方，三形态 × 错误用例）
// ════════════════════════════════════════════════════════════════════════════

TEST(RuntimeVariantsMisc, PtszStreamQueryFamilySameCode) {
  if (!BothProductsReady() || !EnsureRuntimeReady()) {
    SKIP_TEST("产物/改名副本/官方 runtime 未就绪");
  }
  for (cudaStream_t form : {kDefault, kLegacy, kPerThread}) {
    // GetId
    {
      StreamGetIdFn ours = ProductSymbol<StreamGetIdFn>("cudaStreamGetId_ptsz");
      StreamGetIdFn official = OfficialSymbol<StreamGetIdFn>("cudaStreamGetId_ptsz");
      ASSERT_TRUE(ours != nullptr && official != nullptr);
      unsigned long long a = 111, b = 222;
      EXPECT_EQ((int)ours(form, &a), (int)official(form, &b));
      EXPECT_EQ(a, b);
      EXPECT_EQ((int)ours(form, nullptr), (int)official(form, nullptr));
      EXPECT_EQ((int)ours(form, nullptr), kInvalidValue);
    }
    // GetPriority
    {
      StreamGetPriorityFn ours = ProductSymbol<StreamGetPriorityFn>("cudaStreamGetPriority_ptsz");
      StreamGetPriorityFn official = OfficialSymbol<StreamGetPriorityFn>("cudaStreamGetPriority_ptsz");
      ASSERT_TRUE(ours != nullptr && official != nullptr);
      int a = 111, b = 222;
      EXPECT_EQ((int)ours(form, &a), (int)official(form, &b));
      EXPECT_EQ(a, b);
      EXPECT_EQ((int)ours(form, nullptr), (int)official(form, nullptr));
    }
    // GetDevice
    {
      StreamGetDeviceFn ours = ProductSymbol<StreamGetDeviceFn>("cudaStreamGetDevice_ptsz");
      StreamGetDeviceFn official = OfficialSymbol<StreamGetDeviceFn>("cudaStreamGetDevice_ptsz");
      ASSERT_TRUE(ours != nullptr && official != nullptr);
      int a = 111, b = 222;
      EXPECT_EQ((int)ours(form, &a), (int)official(form, &b));
      EXPECT_EQ(a, b);
      // ⚠ 出参 NULL 的官方路径**段错误** → 不进单测（SA-0059.md §〇）。
    }
  }
}

TEST(RuntimeVariantsMisc, PtszStreamGetIdProvesDefaultStreamTranslation) {
  // 翻译的**确定性证据**（落点判据的 id 形态）：
  //   `_ptsz`(0) 的 id == per-thread 的 id ≠ legacy 的 id。
  // id 数值是实现定义的（本机 14 / 7）→ 只断言「两侧相等」与「不相等」，
  // 不钉死数值。
  if (!BothProductsReady() || !EnsureRuntimeReady()) {
    SKIP_TEST("产物/改名副本/官方 runtime 未就绪");
  }
  StreamGetIdFn ours_ptsz = ProductSymbol<StreamGetIdFn>("cudaStreamGetId_ptsz");
  StreamGetIdFn official_ptsz = OfficialSymbol<StreamGetIdFn>("cudaStreamGetId_ptsz");
  StreamGetIdFn official_base = OfficialSymbol<StreamGetIdFn>("cudaStreamGetId");
  ASSERT_TRUE(ours_ptsz != nullptr && official_ptsz != nullptr && official_base != nullptr);

  unsigned long long id_ptsz_default = 0;
  unsigned long long id_ptsz_official = 0;
  unsigned long long id_perthread = 0;
  unsigned long long id_legacy = 0;
  ASSERT_EQ((int)ours_ptsz(kDefault, &id_ptsz_default), 0);
  ASSERT_EQ((int)official_ptsz(kDefault, &id_ptsz_official), 0);
  ASSERT_EQ((int)official_base(kPerThread, &id_perthread), 0);
  ASSERT_EQ((int)official_base(kLegacy, &id_legacy), 0);

  EXPECT_EQ(id_ptsz_default, id_ptsz_official);       // 我们 == 官方
  EXPECT_EQ(id_ptsz_default, id_perthread);           // `_ptsz`(0) ≡ per-thread
  EXPECT_TRUE(id_ptsz_default != id_legacy);          // ≠ legacy（本机 14 ≠ 7）
}

TEST(RuntimeVariantsMisc, PtszAttributeFamilySameCode) {
  if (!BothProductsReady() || !EnsureRuntimeReady()) {
    SKIP_TEST("产物/改名副本/官方 runtime 未就绪");
  }
  for (cudaStream_t form : {kDefault, kLegacy, kPerThread}) {
    // GetAttribute：未知 attr → 1；合法 attr → 0。
    {
      StreamGetAttributeFn ours = ProductSymbol<StreamGetAttributeFn>("cudaStreamGetAttribute_ptsz");
      StreamGetAttributeFn official = OfficialSymbol<StreamGetAttributeFn>("cudaStreamGetAttribute_ptsz");
      ASSERT_TRUE(ours != nullptr && official != nullptr);
      cudaStreamAttrValue a;
      cudaStreamAttrValue b;
      std::memset(&a, 0, sizeof(a));
      std::memset(&b, 0, sizeof(b));
      EXPECT_EQ((int)ours(form, static_cast<cudaStreamAttrID>(9999), &a),
                (int)official(form, static_cast<cudaStreamAttrID>(9999), &b));
      EXPECT_EQ((int)ours(form, static_cast<cudaStreamAttrID>(9999), &a), kInvalidValue);
      std::memset(&a, 0, sizeof(a));
      std::memset(&b, 0, sizeof(b));
      EXPECT_EQ((int)ours(form, cudaLaunchAttributeAccessPolicyWindow, &a),
                (int)official(form, cudaLaunchAttributeAccessPolicyWindow, &b));
      EXPECT_EQ((int)ours(form, cudaLaunchAttributeAccessPolicyWindow, &a), 0);
      // 本机实测：accessPolicyWindow 读回恒 0（WSL 不支持该属性存储）→
      // 落点判据改用 priority（见下一个用例）。
    }
    // SetAttribute：未知 attr → 1。
    {
      StreamSetAttributeFn ours = ProductSymbol<StreamSetAttributeFn>("cudaStreamSetAttribute_ptsz");
      StreamSetAttributeFn official = OfficialSymbol<StreamSetAttributeFn>("cudaStreamSetAttribute_ptsz");
      ASSERT_TRUE(ours != nullptr && official != nullptr);
      cudaStreamAttrValue v;
      std::memset(&v, 0, sizeof(v));
      EXPECT_EQ((int)ours(form, static_cast<cudaStreamAttrID>(9999), &v),
                (int)official(form, static_cast<cudaStreamAttrID>(9999), &v));
      EXPECT_EQ((int)ours(form, static_cast<cudaStreamAttrID>(9999), &v), kInvalidValue);
    }
    // CopyAttributes：全部组合 → 0（含 NULL）。
    {
      StreamCopyAttributesFn ours = ProductSymbol<StreamCopyAttributesFn>("cudaStreamCopyAttributes_ptsz");
      StreamCopyAttributesFn official = OfficialSymbol<StreamCopyAttributesFn>("cudaStreamCopyAttributes_ptsz");
      ASSERT_TRUE(ours != nullptr && official != nullptr);
      struct { cudaStream_t a; cudaStream_t b; } combos[] = {
          {kDefault, kDefault}, {kLegacy, kLegacy}, {kPerThread, kPerThread},
          {kDefault, kLegacy},  {kLegacy, kDefault}, {kPerThread, kDefault},
          {kDefault, kPerThread}, {nullptr, nullptr}, {kDefault, nullptr},
          {nullptr, kDefault},
      };
      for (auto& cs : combos) {
        EXPECT_EQ((int)ours(cs.a, cs.b), (int)official(cs.a, cs.b));
        EXPECT_EQ((int)ours(cs.a, cs.b), 0);
      }
    }
  }
}

TEST(RuntimeVariantsMisc, PtszCopyAttributesTranslatesBothStreamArgs) {
  // **落点判据**（确定性）：priority 属性在本机可写可读（accessPolicyWindow /
  // syncPolicy 的读回恒 0 → 不可用）。设 per-thread=-5 / legacy=-4，然后：
  //   A) `_ptsz`(s4, 0)：若 src 被翻译 → s4 得到 -5（per-thread 的）；
  //      若不翻译 → s4 得到 -4（legacy 的）。
  //   B) `_ptsz`(0, s)：若 dst 被翻译 → per-thread 变成 s 的 -3（legacy 不变）；
  //      若不翻译 → legacy 变成 -3。
  if (!BothProductsReady() || !EnsureRuntimeReady()) {
    SKIP_TEST("产物/改名副本/官方 runtime 未就绪");
  }
  const OfficialHelpers& helpers = Official();
  StreamSetAttributeFn set_attr = OfficialSymbol<StreamSetAttributeFn>("cudaStreamSetAttribute");
  StreamGetPriorityFn get_priority = OfficialSymbol<StreamGetPriorityFn>("cudaStreamGetPriority");
  StreamCopyAttributesFn ours_ptsz = ProductSymbol<StreamCopyAttributesFn>("cudaStreamCopyAttributes_ptsz");
  ASSERT_TRUE(set_attr != nullptr && get_priority != nullptr && ours_ptsz != nullptr);

  auto set_priority = [&](cudaStream_t stream, int value) {
    cudaStreamAttrValue v = {};
    v.priority = value;
    return set_attr(stream, cudaLaunchAttributePriority, &v);
  };
  auto priority_of = [&](cudaStream_t stream) {
    int p = -999;
    if (get_priority(stream, &p) != cudaSuccess) {
      return -10000;
    }
    return p;
  };

  ASSERT_EQ((int)set_priority(kPerThread, -5), 0);
  ASSERT_EQ((int)set_priority(kLegacy, -4), 0);
  ASSERT_EQ(priority_of(kPerThread), -5);
  ASSERT_EQ(priority_of(kLegacy), -4);

  cudaStream_t s4 = nullptr;
  cudaStream_t s = nullptr;
  ASSERT_EQ((int)helpers.stream_create_fn(&s4), 0);
  ASSERT_EQ((int)helpers.stream_create_fn(&s), 0);
  ASSERT_EQ(priority_of(s4), 0);

  // A) src 翻译：s4 ← per-thread(-5)。
  ASSERT_EQ((int)ours_ptsz(s4, kDefault), 0);
  EXPECT_EQ(priority_of(s4), -5);

  // B) dst 翻译：per-thread ← s(-3)；legacy 保持 -4。
  ASSERT_EQ((int)set_priority(s, -3), 0);
  ASSERT_EQ((int)ours_ptsz(kDefault, s), 0);
  EXPECT_EQ(priority_of(kPerThread), -3);
  EXPECT_EQ(priority_of(kLegacy), -4);

  helpers.stream_destroy_fn(s4);
  helpers.stream_destroy_fn(s);
}

TEST(RuntimeVariantsMisc, PtszEventCallbackFamilySameCode) {
  if (!BothProductsReady() || !EnsureRuntimeReady()) {
    SKIP_TEST("产物/改名副本/官方 runtime 未就绪");
  }
  const OfficialHelpers& helpers = Official();
  cudaEvent_t event = nullptr;
  ASSERT_EQ((int)helpers.event_create_fn(&event), 0);

  for (cudaStream_t form : {kDefault, kLegacy, kPerThread}) {
    // WaitEvent：ok / 事件 NULL(400) / 非法 flags(401) / 双非法(400，事件先判)。
    {
      StreamWaitEventFn ours = ProductSymbol<StreamWaitEventFn>("cudaStreamWaitEvent_ptsz");
      StreamWaitEventFn official = OfficialSymbol<StreamWaitEventFn>("cudaStreamWaitEvent_ptsz");
      ASSERT_TRUE(ours != nullptr && official != nullptr);
      EXPECT_EQ((int)ours(form, event, 0), (int)official(form, event, 0));
      EXPECT_EQ((int)ours(form, event, 0), 0);
      EXPECT_EQ((int)ours(form, nullptr, 0), (int)official(form, nullptr, 0));
      EXPECT_EQ((int)ours(form, nullptr, 0), kInvalidResourceHandle);
      EXPECT_EQ((int)ours(form, event, 1), (int)official(form, event, 1));
      EXPECT_EQ((int)ours(form, event, 1), kInvalidPitch);
      EXPECT_EQ((int)ours(form, nullptr, 1), (int)official(form, nullptr, 1));
      EXPECT_EQ((int)ours(form, nullptr, 1), kInvalidResourceHandle);
    }
    // AddCallback：ok / 回调 NULL(1) / 非法 flags(1) / 双非法(1)。
    {
      StreamAddCallbackFn ours = ProductSymbol<StreamAddCallbackFn>("cudaStreamAddCallback_ptsz");
      StreamAddCallbackFn official = OfficialSymbol<StreamAddCallbackFn>("cudaStreamAddCallback_ptsz");
      ASSERT_TRUE(ours != nullptr && official != nullptr);
      int ud = 0;
      EXPECT_EQ((int)ours(form, NoopStreamCallback, &ud, 0),
                (int)official(form, NoopStreamCallback, &ud, 0));
      EXPECT_EQ((int)ours(form, NoopStreamCallback, &ud, 0), 0);
      EXPECT_EQ((int)ours(form, nullptr, &ud, 0), (int)official(form, nullptr, &ud, 0));
      EXPECT_EQ((int)ours(form, nullptr, &ud, 0), kInvalidValue);
      EXPECT_EQ((int)ours(form, NoopStreamCallback, &ud, 1),
                (int)official(form, NoopStreamCallback, &ud, 1));
      EXPECT_EQ((int)ours(form, NoopStreamCallback, &ud, 1), kInvalidValue);
      EXPECT_EQ((int)ours(form, nullptr, &ud, 1), (int)official(form, nullptr, &ud, 1));
    }
    // LaunchHostFunc：fn / fn=NULL 都 → 0（官方不校验 NULL）。
    {
      LaunchHostFuncFn ours = ProductSymbol<LaunchHostFuncFn>("cudaLaunchHostFunc_ptsz");
      LaunchHostFuncFn official = OfficialSymbol<LaunchHostFuncFn>("cudaLaunchHostFunc_ptsz");
      ASSERT_TRUE(ours != nullptr && official != nullptr);
      int ud = 0;
      EXPECT_EQ((int)ours(form, NoopHostFn, &ud), (int)official(form, NoopHostFn, &ud));
      EXPECT_EQ((int)ours(form, NoopHostFn, &ud), 0);
      EXPECT_EQ((int)ours(form, nullptr, &ud), (int)official(form, nullptr, &ud));
      EXPECT_EQ((int)ours(form, nullptr, &ud), 0);
    }
  }
  helpers.event_destroy_fn(event);
}

TEST(RuntimeVariantsMisc, PtszAttachMemSameCodeWithDeviceMemory) {
  // attach 的「同码契约」用**普通设备内存**就能验（不依赖 UVM）：
  // 官方对非托管内存一律返回 1（实测：三形态 × flags 1/2/4 全 1；驱动侧
  // cuStreamAttachMemAsync 同样回 1）→ 我们（驱动直通）也全 1 → 同码。
  // 托管内存的有效路径 + f=4 例外见下一个用例（环境依赖，可能 SKIP）。
  if (!BothProductsReady() || !EnsureRuntimeReady()) {
    SKIP_TEST("产物/改名副本/官方 runtime 未就绪");
  }
  const OfficialHelpers& helpers = Official();
  void* dev = nullptr;
  ASSERT_EQ((int)helpers.malloc_fn(&dev, 4096), 0);

  StreamAttachMemAsyncFn ours = ProductSymbol<StreamAttachMemAsyncFn>("cudaStreamAttachMemAsync_ptsz");
  StreamAttachMemAsyncFn official = OfficialSymbol<StreamAttachMemAsyncFn>("cudaStreamAttachMemAsync_ptsz");
  ASSERT_TRUE(ours != nullptr && official != nullptr);

  for (cudaStream_t form : {kDefault, kLegacy, kPerThread}) {
    for (unsigned flags : {1u, 2u, 4u}) {
      EXPECT_EQ((int)ours(form, dev, 4096, flags),
                (int)official(form, dev, 4096, flags));
      EXPECT_EQ((int)ours(form, dev, 4096, flags), kInvalidValue);
    }
    // 错误路径：devPtr NULL → 1；非法 flags(3) → 1；双非法 → 1（devPtr 先判）。
    EXPECT_EQ((int)ours(form, nullptr, 4096, 1), (int)official(form, nullptr, 4096, 1));
    EXPECT_EQ((int)ours(form, nullptr, 4096, 1), kInvalidValue);
    EXPECT_EQ((int)ours(form, dev, 4096, 3), (int)official(form, dev, 4096, 3));
    EXPECT_EQ((int)ours(form, dev, 4096, 3), kInvalidValue);
    EXPECT_EQ((int)ours(form, nullptr, 4096, 3), (int)official(form, nullptr, 4096, 3));
  }
  // ⚠ flags=0 官方与驱动都段错误 → 不进单测。

  helpers.free_fn(dev);
}

TEST(RuntimeVariantsMisc, PtszAttachMemManagedAndException) {
  // 托管内存的**有效路径** + 本批发现的例外（基名层，非本批引入）：
  //   官方基名(stream=cudaStreamDefault(0), flags=Single) → 1，
  //   而官方 `_ptsz`(0) → 0（0 被翻译成 per-thread，Single 在 per-thread 上
  //   合法）。我们的 `_ptsz` 翻译后 → 0，与官方 `_ptsz` 同码。
  // ⚠ 环境实测（SA-0059.md §七）：官方 cudaMallocManaged 的成败取决于
  //   **调用方二进制的优化级别**（-O0 → 1 / -O1 → 0 / -O2 → 1，三轮 3/3
  //   确定性；与调用序列 / dlsym 时机 / 库副本路径 / 时间窗均无关）。
  //   单测二进制是 -O0 → 本用例在这里**必然 SKIP**；UvmBatch 两个用例
  //   （SA-0049，同日）早已遇到同一现象。attach 的同码契约由
  //   PtszAttachMemSameCodeWithDeviceMemory（普通设备内存，不依赖 UVM）
  //   覆盖；托管内存侧的官方行为（含 f=4 例外）由独立探针捕获
  //   （~/sa0059/probe3-attach-rerun.log）。
  if (!BothProductsReady() || !EnsureRuntimeReady()) {
    SKIP_TEST("产物/改名副本/官方 runtime 未就绪");
  }
  const OfficialHelpers& helpers = Official();
  void* managed_sym =
      ::dlsym(opencuda::cudart_test::OpenOfficialCopy(), "cudaMallocManaged");
  ASSERT_TRUE(managed_sym != nullptr);
  const MallocManagedFn managed_fn = reinterpret_cast<MallocManagedFn>(managed_sym);
  void* managed = nullptr;
  const cudaError_t managed_rc = managed_fn(&managed, 4096);
  if (managed_rc != cudaSuccess) {
    // 实测规则（SA-0059.md §七，probe20/24 三轮 3/3 确定性）：官方
    //   cudaMallocManaged 的成败取决于**调用方二进制的优化级别** ——
    //   同一份最小探针源码：-O0 → 1、-O1 → 0、-O2 → 1（同一时间窗交错跑）。
    //   单测二进制是 -O0（CMAKE_BUILD_TYPE 为空）→ 本用例在单测里**永远
    //   SKIP**；UvmBatch 的两个用例（SA-0049，同日）早已遇到同一现象并以
    //   「本机没有 UVM」跳过（该表述不完整：独立 -O1 探针证明本机 UVM 可用）。
    //   attach 的同码契约由 PtszAttachMemSameCodeWithDeviceMemory 覆盖。
    SKIP_TEST("cudaMallocManaged 在 -O0 单测二进制里必失败（官方 runtime 行为，见 SA-0059.md §七）");
  }

  StreamAttachMemAsyncFn ours = ProductSymbol<StreamAttachMemAsyncFn>("cudaStreamAttachMemAsync_ptsz");
  StreamAttachMemAsyncFn official = OfficialSymbol<StreamAttachMemAsyncFn>("cudaStreamAttachMemAsync_ptsz");
  StreamAttachMemAsyncFn official_base = OfficialSymbol<StreamAttachMemAsyncFn>("cudaStreamAttachMemAsync");
  ASSERT_TRUE(ours != nullptr && official != nullptr && official_base != nullptr);

  for (cudaStream_t form : {kDefault, kLegacy, kPerThread}) {
    for (unsigned flags : {1u, 2u, 4u}) {
      EXPECT_EQ((int)ours(form, managed, 4096, flags),
                (int)official(form, managed, 4096, flags));
      EXPECT_EQ((int)ours(form, managed, 4096, flags), 0);
    }
  }
  // 例外本身（官方 vs 官方）：基名(default, Single) → 1；`_ptsz`(default, Single) → 0。
  EXPECT_EQ((int)official_base(kDefault, managed, 4096, 4), kInvalidValue);
  EXPECT_EQ((int)official(kDefault, managed, 4096, 4), 0);

  // 错误路径（托管内存）：devPtr NULL → 1；非法 flags(3) → 1。
  for (cudaStream_t form : {kDefault, kLegacy, kPerThread}) {
    EXPECT_EQ((int)ours(form, nullptr, 4096, 1), (int)official(form, nullptr, 4096, 1));
    EXPECT_EQ((int)ours(form, managed, 4096, 3), (int)official(form, managed, 4096, 3));
    EXPECT_EQ((int)ours(form, managed, 4096, 3), kInvalidValue);
  }

  helpers.free_fn(managed);
}

TEST(RuntimeVariantsMisc, PtszLaunchCoopAndSemaphoresSameCode) {
  if (!BothProductsReady() || !EnsureRuntimeReady()) {
    SKIP_TEST("产物/改名副本/官方 runtime 未就绪");
  }
  int x = 0;
  void* args[1] = {&x};
  for (cudaStream_t form : {kDefault, kLegacy, kPerThread}) {
    // LaunchCooperativeKernel：func=NULL → 98（三形态同码；我们的基名是转发，
    // 翻译流之后经基名转发官方）。
    {
      LaunchCoopKernelFn ours = ProductSymbol<LaunchCoopKernelFn>("cudaLaunchCooperativeKernel_ptsz");
      LaunchCoopKernelFn official = OfficialSymbol<LaunchCoopKernelFn>("cudaLaunchCooperativeKernel_ptsz");
      ASSERT_TRUE(ours != nullptr && official != nullptr);
      EXPECT_EQ((int)ours(nullptr, dim3(1, 1, 1), dim3(1, 1, 1), args, 0, form),
                (int)official(nullptr, dim3(1, 1, 1), dim3(1, 1, 1), args, 0, form));
      EXPECT_EQ((int)ours(nullptr, dim3(1, 1, 1), dim3(1, 1, 1), args, 0, form),
                kInvalidDeviceFunction);
    }
    // Signal / Wait ExternalSemaphores：NULL 数组（n=0 / n=1 / 带 params）→ 1。
    {
      SignalExtSemFn ours = ProductSymbol<SignalExtSemFn>("cudaSignalExternalSemaphoresAsync_ptsz");
      SignalExtSemFn official = OfficialSymbol<SignalExtSemFn>("cudaSignalExternalSemaphoresAsync_ptsz");
      ASSERT_TRUE(ours != nullptr && official != nullptr);
      cudaExternalSemaphoreSignalParams params;
      std::memset(&params, 0, sizeof(params));
      EXPECT_EQ((int)ours(nullptr, nullptr, 0, form), (int)official(nullptr, nullptr, 0, form));
      EXPECT_EQ((int)ours(nullptr, nullptr, 0, form), kInvalidValue);
      EXPECT_EQ((int)ours(nullptr, nullptr, 1, form), (int)official(nullptr, nullptr, 1, form));
      EXPECT_EQ((int)ours(nullptr, &params, 1, form), (int)official(nullptr, &params, 1, form));
      EXPECT_EQ((int)ours(nullptr, &params, 1, form), kInvalidValue);
    }
    {
      WaitExtSemFn ours = ProductSymbol<WaitExtSemFn>("cudaWaitExternalSemaphoresAsync_ptsz");
      WaitExtSemFn official = OfficialSymbol<WaitExtSemFn>("cudaWaitExternalSemaphoresAsync_ptsz");
      ASSERT_TRUE(ours != nullptr && official != nullptr);
      cudaExternalSemaphoreWaitParams params;
      std::memset(&params, 0, sizeof(params));
      EXPECT_EQ((int)ours(nullptr, nullptr, 0, form), (int)official(nullptr, nullptr, 0, form));
      EXPECT_EQ((int)ours(nullptr, nullptr, 0, form), kInvalidValue);
      EXPECT_EQ((int)ours(nullptr, nullptr, 1, form), (int)official(nullptr, nullptr, 1, form));
      EXPECT_EQ((int)ours(nullptr, &params, 1, form), (int)official(nullptr, &params, 1, form));
      EXPECT_EQ((int)ours(nullptr, &params, 1, form), kInvalidValue);
    }
  }
}

TEST(RuntimeVariantsMisc, PtszGetDriverEntryPointSameCode) {
  // 这个符号**没有** stream 参数 → 「默认流」无意义 → 直接调基名。
  // ⚠ symbol / funcPtr 为 NULL 时官方**段错误** → 不进单测。
  if (!BothProductsReady() || !EnsureRuntimeReady()) {
    SKIP_TEST("产物/改名副本/官方 runtime 未就绪");
  }
  GetDriverEntryPointFn ours = ProductSymbol<GetDriverEntryPointFn>("cudaGetDriverEntryPoint_ptsz");
  GetDriverEntryPointFn official = OfficialSymbol<GetDriverEntryPointFn>("cudaGetDriverEntryPoint_ptsz");
  ASSERT_TRUE(ours != nullptr && official != nullptr);

  // 正常符号：rc=0 / status=0 / 指针非空。
  {
    void* p1 = nullptr;
    void* p2 = nullptr;
    enum cudaDriverEntryPointQueryResult st1 = static_cast<enum cudaDriverEntryPointQueryResult>(99);
    enum cudaDriverEntryPointQueryResult st2 = static_cast<enum cudaDriverEntryPointQueryResult>(99);
    EXPECT_EQ((int)ours("cuMemAlloc", &p1, 0, &st1), (int)official("cuMemAlloc", &p2, 0, &st2));
    EXPECT_EQ((int)ours("cuMemAlloc", &p1, 0, &st1), 0);
    EXPECT_EQ((int)st1, (int)st2);
    EXPECT_TRUE(p1 != nullptr);
    EXPECT_TRUE(p2 != nullptr);
  }
  // 不存在的符号：rc=0 / status=1 / 指针为空。
  {
    void* p1 = reinterpret_cast<void*>(kGarbagePointer);
    void* p2 = reinterpret_cast<void*>(kGarbagePointer);
    enum cudaDriverEntryPointQueryResult st1 = static_cast<enum cudaDriverEntryPointQueryResult>(99);
    enum cudaDriverEntryPointQueryResult st2 = static_cast<enum cudaDriverEntryPointQueryResult>(99);
    EXPECT_EQ((int)ours("cuNoSuchSymbolAtAllXYZ", &p1, 0, &st1),
              (int)official("cuNoSuchSymbolAtAllXYZ", &p2, 0, &st2));
    EXPECT_EQ((int)ours("cuNoSuchSymbolAtAllXYZ", &p1, 0, &st1), 0);
    EXPECT_EQ((int)st1, (int)st2);
    EXPECT_TRUE(p1 == nullptr);
    EXPECT_TRUE(p2 == nullptr);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// `_ptds` 族：转发后与官方逐位一致（错误路径同码 + 有效路径数据一致）
// ════════════════════════════════════════════════════════════════════════════

TEST(RuntimeVariantsMisc, PtdsMemcpyArrayFamilyMatchOfficial) {
  if (!BothProductsReady() || !EnsureRuntimeReady()) {
    SKIP_TEST("产物/改名副本/官方 runtime 未就绪");
  }
  const OfficialHelpers& helpers = Official();
  std::vector<unsigned char> host(256, 0);
  FillPattern(host.data(), host.size(), 9);
  std::vector<unsigned char> back(256, 0);

  // cudaMemcpyToArray_ptds
  {
    MemcpyToArrayFn ours = ProductSymbol<MemcpyToArrayFn>("cudaMemcpyToArray_ptds");
    MemcpyToArrayFn official = OfficialSymbol<MemcpyToArrayFn>("cudaMemcpyToArray_ptds");
    ASSERT_TRUE(ours != nullptr && official != nullptr);
    // NULL array → 400（两侧同码）。
    EXPECT_EQ((int)ours(nullptr, 0, 0, host.data(), 16, cudaMemcpyHostToDevice),
              (int)official(nullptr, 0, 0, host.data(), 16, cudaMemcpyHostToDevice));
    EXPECT_EQ((int)ours(nullptr, 0, 0, host.data(), 16, cudaMemcpyHostToDevice),
              kInvalidResourceHandle);
    // 有效路径：_ptds 写入 → 基名读回 → 逐字节一致。
    cudaChannelFormatDesc desc = {};
    desc.f = cudaChannelFormatKindUnsigned;
    desc.x = 8;
    cudaArray_t array = nullptr;
    ASSERT_EQ((int)helpers.malloc_array_fn(&array, &desc, 64, 4, 0), 0);
    EXPECT_EQ((int)ours(array, 0, 0, host.data(), 256, cudaMemcpyHostToDevice), 0);
    MemcpyFromArrayFn from = OfficialSymbol<MemcpyFromArrayFn>("cudaMemcpyFromArray");
    ASSERT_TRUE(from != nullptr);
    EXPECT_EQ((int)from(back.data(), array, 0, 0, 256, cudaMemcpyDeviceToHost), 0);
    EXPECT_TRUE(std::memcmp(back.data(), host.data(), 256) == 0);
    helpers.free_array_fn(array);
  }

  // cudaMemcpyFromArray_ptds
  {
    MemcpyFromArrayFn ours = ProductSymbol<MemcpyFromArrayFn>("cudaMemcpyFromArray_ptds");
    MemcpyFromArrayFn official = OfficialSymbol<MemcpyFromArrayFn>("cudaMemcpyFromArray_ptds");
    ASSERT_TRUE(ours != nullptr && official != nullptr);
    std::vector<unsigned char> out1(256, 0);
    std::vector<unsigned char> out2(256, 0);
    EXPECT_EQ((int)ours(out1.data(), nullptr, 0, 0, 16, cudaMemcpyDeviceToHost),
              (int)official(out2.data(), nullptr, 0, 0, 16, cudaMemcpyDeviceToHost));
    EXPECT_EQ((int)ours(out1.data(), nullptr, 0, 0, 16, cudaMemcpyDeviceToHost),
              kInvalidResourceHandle);
    cudaChannelFormatDesc desc = {};
    desc.f = cudaChannelFormatKindUnsigned;
    desc.x = 8;
    cudaArray_t array = nullptr;
    ASSERT_EQ((int)helpers.malloc_array_fn(&array, &desc, 64, 4, 0), 0);
    MemcpyToArrayFn to = OfficialSymbol<MemcpyToArrayFn>("cudaMemcpyToArray");
    ASSERT_TRUE(to != nullptr);
    ASSERT_EQ((int)to(array, 0, 0, host.data(), 256, cudaMemcpyHostToDevice), 0);
    EXPECT_EQ((int)ours(out1.data(), array, 0, 0, 256, cudaMemcpyDeviceToHost), 0);
    EXPECT_EQ((int)official(out2.data(), array, 0, 0, 256, cudaMemcpyDeviceToHost), 0);
    EXPECT_TRUE(std::memcmp(out1.data(), out2.data(), 256) == 0);
    EXPECT_TRUE(std::memcmp(out1.data(), host.data(), 256) == 0);
    helpers.free_array_fn(array);
  }

  // cudaMemcpyArrayToArray_ptds
  {
    MemcpyArrayToArrayFn ours = ProductSymbol<MemcpyArrayToArrayFn>("cudaMemcpyArrayToArray_ptds");
    MemcpyArrayToArrayFn official = OfficialSymbol<MemcpyArrayToArrayFn>("cudaMemcpyArrayToArray_ptds");
    ASSERT_TRUE(ours != nullptr && official != nullptr);
    EXPECT_EQ((int)ours(nullptr, 0, 0, nullptr, 0, 0, 16, cudaMemcpyDeviceToDevice),
              (int)official(nullptr, 0, 0, nullptr, 0, 0, 16, cudaMemcpyDeviceToDevice));
    EXPECT_EQ((int)ours(nullptr, 0, 0, nullptr, 0, 0, 16, cudaMemcpyDeviceToDevice),
              kInvalidResourceHandle);
    cudaChannelFormatDesc desc = {};
    desc.f = cudaChannelFormatKindUnsigned;
    desc.x = 8;
    cudaArray_t a1 = nullptr;
    cudaArray_t a2 = nullptr;
    ASSERT_EQ((int)helpers.malloc_array_fn(&a1, &desc, 64, 4, 0), 0);
    ASSERT_EQ((int)helpers.malloc_array_fn(&a2, &desc, 64, 4, 0), 0);
    MemcpyToArrayFn to = OfficialSymbol<MemcpyToArrayFn>("cudaMemcpyToArray");
    ASSERT_TRUE(to != nullptr);
    ASSERT_EQ((int)to(a1, 0, 0, host.data(), 256, cudaMemcpyHostToDevice), 0);
    EXPECT_EQ((int)ours(a2, 0, 0, a1, 0, 0, 256, cudaMemcpyDeviceToDevice), 0);
    std::vector<unsigned char> back2(256, 0);
    MemcpyFromArrayFn from = OfficialSymbol<MemcpyFromArrayFn>("cudaMemcpyFromArray");
    ASSERT_TRUE(from != nullptr);
    EXPECT_EQ((int)from(back2.data(), a2, 0, 0, 256, cudaMemcpyDeviceToHost), 0);
    EXPECT_TRUE(std::memcmp(back2.data(), host.data(), 256) == 0);
    helpers.free_array_fn(a1);
    helpers.free_array_fn(a2);
  }
}

TEST(RuntimeVariantsMisc, PtdsMemsetFamilyMatchOfficial) {
  if (!BothProductsReady() || !EnsureRuntimeReady()) {
    SKIP_TEST("产物/改名副本/官方 runtime 未就绪");
  }
  const OfficialHelpers& helpers = Official();
  void* dev = nullptr;
  ASSERT_EQ((int)helpers.malloc_fn(&dev, 4096), 0);

  // cudaMemset2D_ptds
  {
    Memset2DFn ours = ProductSymbol<Memset2DFn>("cudaMemset2D_ptds");
    Memset2DFn official = OfficialSymbol<Memset2DFn>("cudaMemset2D_ptds");
    ASSERT_TRUE(ours != nullptr && official != nullptr);
    EXPECT_EQ((int)ours(nullptr, 256, 0, 64, 4), (int)official(nullptr, 256, 0, 64, 4));
    EXPECT_EQ((int)ours(nullptr, 256, 0, 64, 4), kInvalidValue);
    // 零 extent → 0（短路，官方与驱动一致）。
    EXPECT_EQ((int)ours(dev, 256, 0xCD, 0, 0), (int)official(dev, 256, 0xCD, 0, 0));
    EXPECT_EQ((int)ours(dev, 256, 0xCD, 0, 0), 0);
    // 有效路径：_ptds 填充 → 基名逐行读回。
    EXPECT_EQ((int)ours(dev, 256, 0xCD, 64, 4), 0);
    std::vector<unsigned char> row(256, 0);
    for (int r = 0; r < 4; ++r) {
      std::fill(row.begin(), row.end(), 0);
      EXPECT_EQ((int)helpers.memcpy2d_fn(row.data(), 256,
                                         reinterpret_cast<unsigned char*>(dev) + r * 256,
                                         256, 64, 1, cudaMemcpyDeviceToHost),
                0);
      for (int i = 0; i < 64; ++i) {
        EXPECT_EQ(row[i], 0xCD);
      }
    }
  }

  // cudaMemset3D_ptds
  {
    Memset3DFn ours = ProductSymbol<Memset3DFn>("cudaMemset3D_ptds");
    Memset3DFn official = OfficialSymbol<Memset3DFn>("cudaMemset3D_ptds");
    Malloc3DFn mp3 = OfficialSymbol<Malloc3DFn>("cudaMalloc3D");
    ASSERT_TRUE(ours != nullptr && official != nullptr && mp3 != nullptr);
    // ⚠ 必须用 cudaMalloc3D 建 pitchedDevPtr：cudaMemset3D 会用
    //   xsize/ysize 校验 extent（实测 extent 超出 xsize/ysize → 1），而
    //   cudaMallocPitch **不写** xsize/ysize（保持 0）→ 用 Pitch 建的 pp
    //   喂任何非零 extent 都会被拒。
    cudaPitchedPtr pp = {};
    ASSERT_EQ((int)mp3(&pp, MakeExtent(64, 4, 1)), 0);
    ASSERT_EQ(pp.xsize, 64u);
    ASSERT_EQ(pp.ysize, 4u);
    // 零 extent → 0。
    EXPECT_EQ((int)ours(pp, 0xCD, MakeExtent(0, 0, 0)),
              (int)official(pp, 0xCD, MakeExtent(0, 0, 0)));
    EXPECT_EQ((int)ours(pp, 0xCD, MakeExtent(0, 0, 0)), 0);
    // 有效路径。
    EXPECT_EQ((int)ours(pp, 0xCD, MakeExtent(64, 4, 1)), 0);
    std::vector<unsigned char> row(64, 0);
    for (int r = 0; r < 4; ++r) {
      std::fill(row.begin(), row.end(), 0);
      EXPECT_EQ((int)helpers.memcpy2d_fn(row.data(), 64,
                                         reinterpret_cast<unsigned char*>(pp.ptr) + r * pp.pitch,
                                         64, 64, 1, cudaMemcpyDeviceToHost),
                0);
      for (int i = 0; i < 64; ++i) {
        EXPECT_EQ(row[i], 0xCD);
      }
    }
    helpers.free_fn(pp.ptr);
  }
  helpers.free_fn(dev);
}

// ════════════════════════════════════════════════════════════════════════════
// 零散 7 个
// ════════════════════════════════════════════════════════════════════════════

TEST(RuntimeVariantsMisc, DriverGetVersionMatchesOfficial) {
  if (!BothProductsReady() || !EnsureRuntimeReady()) {
    SKIP_TEST("产物/改名副本/官方 runtime 未就绪");
  }
  DriverGetVersionFn ours = ProductSymbol<DriverGetVersionFn>("cudaDriverGetVersion");
  DriverGetVersionFn official = OfficialSymbol<DriverGetVersionFn>("cudaDriverGetVersion");
  ASSERT_TRUE(ours != nullptr && official != nullptr);
  // NULL 出参 → 1（官方实测）。
  EXPECT_EQ((int)ours(nullptr), (int)official(nullptr));
  EXPECT_EQ((int)ours(nullptr), kInvalidValue);
  // 正常：两侧同码且同值（本机实测都是 13040）。
  int a = -1;
  int b = -1;
  EXPECT_EQ((int)ours(&a), (int)official(&b));
  EXPECT_EQ((int)ours(&a), 0);
  EXPECT_EQ(a, b);
  EXPECT_TRUE(a > 0);
}

TEST(RuntimeVariantsMisc, MemGetInfoMatchesOfficial) {
  if (!BothProductsReady() || !EnsureRuntimeReady()) {
    SKIP_TEST("产物/改名副本/官方 runtime 未就绪");
  }
  MemGetInfoFn ours = ProductSymbol<MemGetInfoFn>("cudaMemGetInfo");
  MemGetInfoFn official = OfficialSymbol<MemGetInfoFn>("cudaMemGetInfo");
  ASSERT_TRUE(ours != nullptr && official != nullptr);
  // 官方**不校验 NULL 出参**（实测 rc=0，只写非 NULL 的）→ 我们同形。
  size_t of_t = 0, ot_t = 0;
  EXPECT_EQ((int)ours(nullptr, &of_t), (int)official(nullptr, &ot_t));
  EXPECT_EQ((int)ours(nullptr, &of_t), 0);
  EXPECT_EQ(of_t, ot_t);
  size_t of_f = 0, ot_f = 0;
  EXPECT_EQ((int)ours(&of_f, nullptr), (int)official(&ot_f, nullptr));
  EXPECT_EQ((int)ours(&of_f, nullptr), 0);
  EXPECT_EQ(of_f, ot_f);
  EXPECT_EQ((int)ours(nullptr, nullptr), (int)official(nullptr, nullptr));
  EXPECT_EQ((int)ours(nullptr, nullptr), 0);
  // 正常：total 严格相等；free 给 64MB 容差（两次调用之间理论上无分配，
  // 但 GPU 显存读数可能受其它进程影响 → 不钉死逐位）。
  size_t of_f2 = 0, of_t2 = 0, ot_f2 = 0, ot_t2 = 0;
  ASSERT_EQ((int)official(&ot_f2, &ot_t2), 0);
  ASSERT_EQ((int)ours(&of_f2, &of_t2), 0);
  EXPECT_EQ(of_t2, ot_t2);
  EXPECT_TRUE(of_t2 > 0);
  const size_t kFreeTolerance = 64ull * 1024 * 1024;
  EXPECT_TRUE(of_f2 > ot_f2 ? (of_f2 - ot_f2) <= kFreeTolerance
                            : (ot_f2 - of_f2) <= kFreeTolerance);
}

TEST(RuntimeVariantsMisc, ResetPersistingL2MatchesOfficial) {
  if (!BothProductsReady() || !EnsureRuntimeReady()) {
    SKIP_TEST("产物/改名副本/官方 runtime 未就绪");
  }
  CtxResetL2Fn ours = ProductSymbol<CtxResetL2Fn>("cudaCtxResetPersistingL2Cache");
  CtxResetL2Fn official = OfficialSymbol<CtxResetL2Fn>("cudaCtxResetPersistingL2Cache");
  ASSERT_TRUE(ours != nullptr && official != nullptr);
  // 本机实测：有 context 时两侧都是 0；无 context 时都是 201。
  // 断言「同码」这个契约（不钉死数值 —— 它随 context/驱动支持度变化）。
  const int official_rc = official();
  const int ours_rc = ours();
  EXPECT_EQ(ours_rc, official_rc);
}

TEST(RuntimeVariantsMisc, SetValidDevicesMatchesOfficial) {
  if (!BothProductsReady() || !EnsureRuntimeReady()) {
    SKIP_TEST("产物/改名副本/官方 runtime 未就绪");
  }
  SetValidDevicesFn ours = ProductSymbol<SetValidDevicesFn>("cudaSetValidDevices");
  SetValidDevicesFn official = OfficialSymbol<SetValidDevicesFn>("cudaSetValidDevices");
  ASSERT_TRUE(ours != nullptr && official != nullptr);
  int d0[1] = {0};
  int d99[1] = {99};
  int d01[2] = {0, 1};
  int d00[2] = {0, 0};
  // 错误路径先行（合法的 ({0},1) 会改官方内部状态 → 放最后）。
  EXPECT_EQ((int)ours(nullptr, 0), (int)official(nullptr, 0));
  EXPECT_EQ((int)ours(nullptr, 0), 0);
  EXPECT_EQ((int)ours(d0, 0), (int)official(d0, 0));
  EXPECT_EQ((int)ours(d0, 0), 0);
  EXPECT_EQ((int)ours(nullptr, 2), (int)official(nullptr, 2));
  EXPECT_EQ((int)ours(nullptr, 2), kInvalidValue);
  EXPECT_EQ((int)ours(d0, -1), (int)official(d0, -1));
  EXPECT_EQ((int)ours(d0, -1), kInvalidValue);
  EXPECT_EQ((int)ours(nullptr, -1), (int)official(nullptr, -1));
  EXPECT_EQ((int)ours(nullptr, -1), kInvalidValue);
  EXPECT_EQ((int)ours(d99, 1), (int)official(d99, 1));
  EXPECT_EQ((int)ours(d99, 1), kInvalidDevice);
  // len > 设备数 → 1（**优先于**设备号判定；本机单卡）。
  EXPECT_EQ((int)ours(d01, 2), (int)official(d01, 2));
  EXPECT_EQ((int)ours(d01, 2), kInvalidValue);
  EXPECT_EQ((int)ours(d00, 2), (int)official(d00, 2));
  EXPECT_EQ((int)ours(d00, 2), kInvalidValue);
  // 合法列表 → 0。
  EXPECT_EQ((int)ours(d0, 1), (int)official(d0, 1));
  EXPECT_EQ((int)ours(d0, 1), 0);
}

TEST(RuntimeVariantsMisc, MallocPitchMatchesOfficial) {
  if (!BothProductsReady() || !EnsureRuntimeReady()) {
    SKIP_TEST("产物/改名副本/官方 runtime 未就绪");
  }
  const OfficialHelpers& helpers = Official();
  MallocPitchFn ours = ProductSymbol<MallocPitchFn>("cudaMallocPitch");
  MallocPitchFn official = OfficialSymbol<MallocPitchFn>("cudaMallocPitch");
  ASSERT_TRUE(ours != nullptr && official != nullptr);

  // ① NULL 出参 → 1（**不写**任何出参）。
  {
    void* p1 = reinterpret_cast<void*>(kGarbagePointer);
    void* p2 = reinterpret_cast<void*>(kGarbagePointer);
    size_t pt1 = kGarbageSize, pt2 = kGarbageSize;
    EXPECT_EQ((int)ours(nullptr, &pt1, 256, 4), (int)official(nullptr, &pt2, 256, 4));
    EXPECT_EQ((int)ours(nullptr, &pt1, 256, 4), kInvalidValue);
    EXPECT_EQ((int)ours(&p1, nullptr, 256, 4), (int)official(&p2, nullptr, 256, 4));
    EXPECT_EQ((int)ours(&p1, nullptr, 256, 4), kInvalidValue);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(p1), kGarbagePointer);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(p2), kGarbagePointer);
    EXPECT_EQ(pt1, kGarbageSize);
    EXPECT_EQ(pt2, kGarbageSize);
    // 双非法 + 零 extent → 1（NULL 检查**先于**零 extent 短路）。
    EXPECT_EQ((int)ours(nullptr, nullptr, 0, 0), (int)official(nullptr, nullptr, 0, 0));
    EXPECT_EQ((int)ours(nullptr, nullptr, 0, 0), kInvalidValue);
  }

  // ② 零 extent → 0 且**写出参** NULL / 0（垃圾预填被覆写）。
  {
    struct { size_t w; size_t h; } cases[] = {{0, 4}, {256, 0}, {0, 0}};
    for (auto& cs : cases) {
      void* p1 = reinterpret_cast<void*>(kGarbagePointer);
      void* p2 = reinterpret_cast<void*>(kGarbagePointer);
      size_t pt1 = kGarbageSize, pt2 = kGarbageSize;
      EXPECT_EQ((int)ours(&p1, &pt1, cs.w, cs.h), (int)official(&p2, &pt2, cs.w, cs.h));
      EXPECT_EQ((int)ours(&p1, &pt1, cs.w, cs.h), 0);
      EXPECT_TRUE(p1 == nullptr);
      EXPECT_TRUE(p2 == nullptr);
      EXPECT_EQ(pt1, 0u);
      EXPECT_EQ(pt2, 0u);
    }
  }

  // ③ 形状扫描：pitch 逐位一致（本机实测 10 种形状官方 == 驱动 es=4）。
  {
    struct { size_t w; size_t h; } shapes[] = {
        {1, 1}, {3, 5}, {17, 3}, {255, 2}, {256, 4},
        {511, 2}, {512, 1}, {1024, 7}, {4096, 3}, {65536, 1},
    };
    for (auto& sh : shapes) {
      void* p1 = nullptr;
      void* p2 = nullptr;
      size_t pt1 = 0, pt2 = 0;
      EXPECT_EQ((int)ours(&p1, &pt1, sh.w, sh.h), (int)official(&p2, &pt2, sh.w, sh.h));
      EXPECT_EQ((int)ours(&p1, &pt1, sh.w, sh.h), 0);
      EXPECT_EQ(pt1, pt2);
      EXPECT_TRUE(p1 != nullptr);
      EXPECT_TRUE(p2 != nullptr);
      DriverFree(p1);
      helpers.free_fn(p2);
    }
  }

  // ④ 有效路径写-读回（用 (256,4)）。
  {
    void* p1 = nullptr;
    size_t pt1 = 0;
    ASSERT_EQ((int)ours(&p1, &pt1, 256, 4), 0);
    std::vector<unsigned char> src(256 * 4, 0);
    FillPattern(src.data(), src.size(), 3);
    std::vector<unsigned char> back(256 * 4, 0);
    EXPECT_EQ((int)helpers.memcpy2d_fn(p1, pt1, src.data(), 256, 256, 4,
                                       cudaMemcpyHostToDevice),
              0);
    EXPECT_EQ((int)helpers.memcpy2d_fn(back.data(), 256, p1, pt1, 256, 4,
                                       cudaMemcpyDeviceToHost),
              0);
    EXPECT_TRUE(std::memcmp(src.data(), back.data(), src.size()) == 0);
    DriverFree(p1);
  }

  // ⑤ 溢出 / 巨量 → 驱动错误码（1 / 2），且官方**仍写出参** → 两侧一致。
  {
    void* p1 = reinterpret_cast<void*>(kGarbagePointer);
    void* p2 = reinterpret_cast<void*>(kGarbagePointer);
    size_t pt1 = kGarbageSize, pt2 = kGarbageSize;
    EXPECT_EQ((int)ours(&p1, &pt1, SIZE_MAX, 2), (int)official(&p2, &pt2, SIZE_MAX, 2));
    EXPECT_EQ((int)ours(&p1, &pt1, SIZE_MAX, 2), kInvalidValue);
    EXPECT_EQ((int)ours(&p1, &pt1, 2, SIZE_MAX / 2), (int)official(&p2, &pt2, 2, SIZE_MAX / 2));
    EXPECT_EQ((int)ours(&p1, &pt1, 2, SIZE_MAX / 2), kMemoryAllocation);
    if (p1 != nullptr && reinterpret_cast<uintptr_t>(p1) != kGarbagePointer) {
      // 驱动若真分了内存（不应发生）→ 释放，防泄漏。
      DriverFree(p1);
    }
  }
}

TEST(RuntimeVariantsMisc, Malloc3DMatchesOfficial) {
  if (!BothProductsReady() || !EnsureRuntimeReady()) {
    SKIP_TEST("产物/改名副本/官方 runtime 未就绪");
  }
  const OfficialHelpers& helpers = Official();
  Malloc3DFn ours = ProductSymbol<Malloc3DFn>("cudaMalloc3D");
  Malloc3DFn official = OfficialSymbol<Malloc3DFn>("cudaMalloc3D");
  ASSERT_TRUE(ours != nullptr && official != nullptr);

  auto garbage_pp = []() {
    cudaPitchedPtr pp;
    pp.ptr = reinterpret_cast<void*>(kGarbagePointer);
    pp.pitch = kGarbageSize;
    pp.xsize = 0x1111;
    pp.ysize = 0x2222;
    return pp;
  };

  // ① NULL 出参 → 1（先于零 extent 短路）。
  {
    EXPECT_EQ((int)ours(nullptr, MakeExtent(256, 4, 1)),
              (int)official(nullptr, MakeExtent(256, 4, 1)));
    EXPECT_EQ((int)ours(nullptr, MakeExtent(256, 4, 1)), kInvalidValue);
    EXPECT_EQ((int)ours(nullptr, MakeExtent(0, 0, 0)),
              (int)official(nullptr, MakeExtent(0, 0, 0)));
    EXPECT_EQ((int)ours(nullptr, MakeExtent(0, 0, 0)), kInvalidValue);
  }

  // ② 零 extent（含部分零 / h*d 回绕成 0）→ 0 且**四个字段全写**。
  {
    struct { const char* n; size_t w; size_t h; size_t d; } cases[] = {
        {"zero", 0, 0, 0},
        {"w0", 0, 4, 1},
        {"h0", 256, 0, 1},
        {"d0", 256, 4, 0},
        {"hd_wrap", 2, SIZE_MAX / 4 + 1, 4},  // h*d 回绕成 0 → 官方短路（实测）
    };
    for (auto& cs : cases) {
      cudaPitchedPtr pp1 = garbage_pp();
      cudaPitchedPtr pp2 = garbage_pp();
      const cudaExtent ext = MakeExtent(cs.w, cs.h, cs.d);
      EXPECT_EQ((int)ours(&pp1, ext), (int)official(&pp2, ext));
      EXPECT_EQ((int)ours(&pp1, ext), 0);
      EXPECT_TRUE(pp1.ptr == nullptr);
      EXPECT_TRUE(pp2.ptr == nullptr);
      EXPECT_EQ(pp1.pitch, pp2.pitch);
      EXPECT_EQ(pp1.xsize, pp2.xsize);
      EXPECT_EQ(pp1.ysize, pp2.ysize);
      EXPECT_EQ(pp1.xsize, cs.w);
      EXPECT_EQ(pp1.ysize, cs.h);
    }
  }

  // ③ 正常路径：字段一致 + 写-读回。
  {
    cudaPitchedPtr pp1 = garbage_pp();
    cudaPitchedPtr pp2 = garbage_pp();
    const cudaExtent ext = MakeExtent(256, 4, 1);
    EXPECT_EQ((int)ours(&pp1, ext), (int)official(&pp2, ext));
    EXPECT_EQ((int)ours(&pp1, ext), 0);
    EXPECT_EQ(pp1.pitch, pp2.pitch);
    EXPECT_EQ(pp1.xsize, 256u);
    EXPECT_EQ(pp1.ysize, 4u);
    EXPECT_TRUE(pp1.ptr != nullptr);
    EXPECT_TRUE(pp2.ptr != nullptr);
    std::vector<unsigned char> src(256 * 4, 0);
    FillPattern(src.data(), src.size(), 5);
    std::vector<unsigned char> back(256 * 4, 0);
    EXPECT_EQ((int)helpers.memcpy2d_fn(pp1.ptr, pp1.pitch, src.data(), 256, 256, 4,
                                       cudaMemcpyHostToDevice),
              0);
    EXPECT_EQ((int)helpers.memcpy2d_fn(back.data(), 256, pp1.ptr, pp1.pitch, 256, 4,
                                       cudaMemcpyDeviceToHost),
              0);
    EXPECT_TRUE(std::memcmp(src.data(), back.data(), src.size()) == 0);
    DriverFree(pp1.ptr);
    helpers.free_fn(pp2.ptr);
  }

  // ④ depth=2：字段一致（xsize/ysize 不含 depth）。
  {
    cudaPitchedPtr pp1 = garbage_pp();
    cudaPitchedPtr pp2 = garbage_pp();
    const cudaExtent ext = MakeExtent(64, 4, 2);
    EXPECT_EQ((int)ours(&pp1, ext), (int)official(&pp2, ext));
    EXPECT_EQ((int)ours(&pp1, ext), 0);
    EXPECT_EQ(pp1.pitch, pp2.pitch);
    EXPECT_EQ(pp1.xsize, 64u);
    EXPECT_EQ(pp1.ysize, 4u);
    DriverFree(pp1.ptr);
    helpers.free_fn(pp2.ptr);
  }

  // ⑤ 驱动出错：rc 一致 + 出参写入行为一致（官方写 ptr/pitch、不写
    //    xsize/ysize → 垃圾预填保持）。
  {
    cudaPitchedPtr pp1 = garbage_pp();
    cudaPitchedPtr pp2 = garbage_pp();
    // width 巨量 → 1。
    EXPECT_EQ((int)ours(&pp1, MakeExtent(SIZE_MAX / 2, 2, 2)),
              (int)official(&pp2, MakeExtent(SIZE_MAX / 2, 2, 2)));
    EXPECT_EQ((int)ours(&pp1, MakeExtent(SIZE_MAX / 2, 2, 2)), kInvalidValue);
    EXPECT_EQ(pp1.pitch, pp2.pitch);
    EXPECT_EQ(pp1.xsize, 0x1111u);  // 两侧都没写（垃圾预填保持）
    EXPECT_EQ(pp1.ysize, 0x2222u);
    // 总量巨量 → 2（OOM）。
    pp1 = garbage_pp();
    pp2 = garbage_pp();
    EXPECT_EQ((int)ours(&pp1, MakeExtent(1 << 20, 1 << 20, 1)),
              (int)official(&pp2, MakeExtent(1 << 20, 1 << 20, 1)));
    EXPECT_EQ((int)ours(&pp1, MakeExtent(1 << 20, 1 << 20, 1)), kMemoryAllocation);
    EXPECT_EQ(pp1.pitch, pp2.pitch);
    EXPECT_EQ(pp1.xsize, 0x1111u);
    EXPECT_EQ(pp1.ysize, 0x2222u);
  }
}

TEST(RuntimeVariantsMisc, GetKernelMatchesOfficial) {
  // 判定：**显式转发**（fat-binary 登记表依赖，SA-0043 §三 同因）。
  // 实测：(NULL,NULL) → 1；未注册地址（NULL / 0x1234 / 栈地址）→ 98，
  // 出参不写、**不段错误** → 可以安全进单测。
  if (!BothProductsReady() || !EnsureRuntimeReady()) {
    SKIP_TEST("产物/改名副本/官方 runtime 未就绪");
  }
  GetKernelFn ours = ProductSymbol<GetKernelFn>("cudaGetKernel");
  GetKernelFn official = OfficialSymbol<GetKernelFn>("cudaGetKernel");
  ASSERT_TRUE(ours != nullptr && official != nullptr);

  cudaKernel_t k1 = reinterpret_cast<cudaKernel_t>(0xABCDEF);
  cudaKernel_t k2 = reinterpret_cast<cudaKernel_t>(0xABCDEF);
  EXPECT_EQ((int)ours(nullptr, nullptr), (int)official(nullptr, nullptr));
  EXPECT_EQ((int)ours(nullptr, nullptr), kInvalidValue);

  EXPECT_EQ((int)ours(&k1, nullptr), (int)official(&k2, nullptr));
  EXPECT_EQ((int)ours(&k1, nullptr), kInvalidDeviceFunction);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(k1), reinterpret_cast<uintptr_t>(k2));

  EXPECT_EQ((int)ours(&k1, reinterpret_cast<const void*>(0x1234)),
            (int)official(&k2, reinterpret_cast<const void*>(0x1234)));
  EXPECT_EQ((int)ours(&k1, reinterpret_cast<const void*>(0x1234)), kInvalidDeviceFunction);

  int stack_addr = 42;
  EXPECT_EQ((int)ours(&k1, &stack_addr), (int)official(&k2, &stack_addr));
  EXPECT_EQ((int)ours(&k1, &stack_addr), kInvalidDeviceFunction);
}

// ════════════════════════════════════════════════════════════════════════════
// 计数钩子：19 条自研路径 +1/次；7 条纯转发 +0/次
// ════════════════════════════════════════════════════════════════════════════

TEST(RuntimeVariantsMisc, LocalCounterCountsOnlySelfImplementedPaths) {
  if (!BothProductsReady() || !EnsureRuntimeReady()) {
    SKIP_TEST("产物/改名副本/官方 runtime 未就绪");
  }
  LocalCountFn counter =
      ProductSymbol<LocalCountFn>("opencuda_cudart_variants_misc_local_count");
  ASSERT_TRUE(counter != nullptr);
  const uint64_t base = counter();

  // ── 14 个 `_ptsz`（各 1 次；用错误输入也计数 —— 计数在入口）──────────────
  {
    unsigned long long id = 0;
    int iv = 0;
    cudaStreamAttrValue av;
    std::memset(&av, 0, sizeof(av));
    int ud = 0;
    void* fn_ptr = nullptr;
    enum cudaDriverEntryPointQueryResult st;
    int x = 0;
    void* args[1] = {&x};
    EXPECT_TRUE(ProductSymbol<StreamGetIdFn>("cudaStreamGetId_ptsz")(kDefault, &id) == cudaSuccess);
    EXPECT_TRUE(ProductSymbol<StreamGetPriorityFn>("cudaStreamGetPriority_ptsz")(kDefault, &iv) == cudaSuccess);
    EXPECT_TRUE(ProductSymbol<StreamGetDeviceFn>("cudaStreamGetDevice_ptsz")(kDefault, &iv) == cudaSuccess);
    EXPECT_TRUE(ProductSymbol<StreamGetAttributeFn>("cudaStreamGetAttribute_ptsz")(kDefault, static_cast<cudaStreamAttrID>(9999), &av) != cudaSuccess);
    EXPECT_TRUE(ProductSymbol<StreamSetAttributeFn>("cudaStreamSetAttribute_ptsz")(kDefault, static_cast<cudaStreamAttrID>(9999), &av) != cudaSuccess);
    EXPECT_TRUE(ProductSymbol<StreamCopyAttributesFn>("cudaStreamCopyAttributes_ptsz")(kDefault, kDefault) == cudaSuccess);
    EXPECT_TRUE(ProductSymbol<StreamWaitEventFn>("cudaStreamWaitEvent_ptsz")(kDefault, nullptr, 0) != cudaSuccess);
    EXPECT_TRUE(ProductSymbol<StreamAddCallbackFn>("cudaStreamAddCallback_ptsz")(kDefault, NoopStreamCallback, &ud, 0) == cudaSuccess);
    EXPECT_TRUE(ProductSymbol<StreamAttachMemAsyncFn>("cudaStreamAttachMemAsync_ptsz")(kDefault, nullptr, 4096, 1) != cudaSuccess);
    EXPECT_TRUE(ProductSymbol<LaunchHostFuncFn>("cudaLaunchHostFunc_ptsz")(kDefault, NoopHostFn, &ud) == cudaSuccess);
    EXPECT_TRUE(ProductSymbol<LaunchCoopKernelFn>("cudaLaunchCooperativeKernel_ptsz")(nullptr, dim3(1, 1, 1), dim3(1, 1, 1), args, 0, kDefault) != cudaSuccess);
    EXPECT_TRUE(ProductSymbol<SignalExtSemFn>("cudaSignalExternalSemaphoresAsync_ptsz")(nullptr, nullptr, 0, kDefault) != cudaSuccess);
    EXPECT_TRUE(ProductSymbol<WaitExtSemFn>("cudaWaitExternalSemaphoresAsync_ptsz")(nullptr, nullptr, 0, kDefault) != cudaSuccess);
    EXPECT_TRUE(ProductSymbol<GetDriverEntryPointFn>("cudaGetDriverEntryPoint_ptsz")("cuNoSuchSymbolXYZ", &fn_ptr, 0, &st) == cudaSuccess);
  }
  // ── 5 个驱动直通零散符号（各 1 次）────────────────────────────────────────
  {
    int version = 0;
    size_t free_bytes = 0, total_bytes = 0;
    EXPECT_TRUE(ProductSymbol<DriverGetVersionFn>("cudaDriverGetVersion")(&version) == cudaSuccess);
    EXPECT_TRUE(ProductSymbol<MemGetInfoFn>("cudaMemGetInfo")(&free_bytes, &total_bytes) == cudaSuccess);
    EXPECT_TRUE(ProductSymbol<CtxResetL2Fn>("cudaCtxResetPersistingL2Cache")() == cudaSuccess);
    void* pitched = nullptr;
    size_t pitch = 0;
    EXPECT_TRUE(ProductSymbol<MallocPitchFn>("cudaMallocPitch")(&pitched, &pitch, 16, 1) == cudaSuccess);
    if (pitched != nullptr) {
      DriverFree(pitched);
    }
    cudaPitchedPtr pp = {};
    EXPECT_TRUE(ProductSymbol<Malloc3DFn>("cudaMalloc3D")(&pp, MakeExtent(16, 1, 1)) == cudaSuccess);
    if (pp.ptr != nullptr) {
      DriverFree(pp.ptr);
    }
  }
  EXPECT_EQ(counter() - base, 19u);

  // ── 7 条纯转发（5 个 `_ptds` + SetValidDevices + GetKernel）→ +0 ─────────
  {
    std::vector<unsigned char> host(64, 0);
    EXPECT_TRUE(ProductSymbol<MemcpyToArrayFn>("cudaMemcpyToArray_ptds")(nullptr, 0, 0, host.data(), 16, cudaMemcpyHostToDevice) != cudaSuccess);
    EXPECT_TRUE(ProductSymbol<MemcpyFromArrayFn>("cudaMemcpyFromArray_ptds")(host.data(), nullptr, 0, 0, 16, cudaMemcpyDeviceToHost) != cudaSuccess);
    EXPECT_TRUE(ProductSymbol<MemcpyArrayToArrayFn>("cudaMemcpyArrayToArray_ptds")(nullptr, 0, 0, nullptr, 0, 0, 16, cudaMemcpyDeviceToDevice) != cudaSuccess);
    EXPECT_TRUE(ProductSymbol<Memset2DFn>("cudaMemset2D_ptds")(nullptr, 256, 0, 64, 4) != cudaSuccess);
    cudaPitchedPtr pp = {};
    EXPECT_TRUE(ProductSymbol<Memset3DFn>("cudaMemset3D_ptds")(pp, 0, MakeExtent(0, 0, 0)) == cudaSuccess);
    EXPECT_TRUE(ProductSymbol<SetValidDevicesFn>("cudaSetValidDevices")(nullptr, 0) == cudaSuccess);
    cudaKernel_t k = nullptr;
    EXPECT_TRUE(ProductSymbol<GetKernelFn>("cudaGetKernel")(&k, nullptr) != cudaSuccess);
  }
  EXPECT_EQ(counter() - base, 19u);
}
