// OpenCuda · 单元测试 · libcudart「流 / 启动 / 分派 / 事件」这一族（19 个符号）
//
// 任务：T-m7-runtime-stream-launch-dispatch-event · SA-0036
//
// ── 这一批在验证什么 ─────────────────────────────────────────────────────────
//
// 这一族**没有数值**（不搬字节、不算浮点）→ 验收判据是**行为完全一致**：
//   * 返回码**逐字相等**（含错误路径）；
//   * 出参的**写入语义**一致（写了哪些字节、哪些保持原值）。
//
// ── 验证策略：「同一进程、官方那侧 / 我们那侧、并排比对」 ────────────────────
//
// 对每一个场景：
//   * 从**产物**（我们那份）dlsym 取一份；
//   * 从**改名副本**（官方那份）dlsym 取一份；
//   * 在**同一个进程**里对**同一类输入**各做一次 → 比对返回值与出参。
//
// ⚠ **为什么必须用「改名副本」**：见 tests/unit/cudart/cudart_test_support.h
//   的说明（soname 去重会造成「假绿」）。
//
// ⚠ **官方在 5 个 NULL 入参组合上会段错误** —— 那些路径**不调用官方**
//   （会带崩整个测试进程），只断言「我们返回 1 且不崩」。
//   清单见本文件 §「官方会段错误的路径」。
//
// ⚠ **printf 的实参求值顺序是不确定的** —— 绝不能写成
//   `printf("%d", fn(&out))`（out 可能还没被写就被读）。
//   本文件一律**先把返回值存进变量**再比对（这是实测踩过的坑）。
//
// ── 前置条件 ────────────────────────────────────────────────────────────────
//
// 改名副本 / 产物没准备好 → SKIP（不是失败）；理由同 cudart_test_support.h。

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

// ── 这 19 个符号的函数指针类型（**显式**写，不用 decltype）────────────────
using CreateWithFlagsFn = cudaError_t (*)(cudaStream_t*, unsigned int);
using CreateWithPriorityFn = cudaError_t (*)(cudaStream_t*, unsigned int, int);
using GetAttributeFn = cudaError_t (*)(cudaStream_t, cudaStreamAttrID, cudaStreamAttrValue*);
using SetAttributeFn = cudaError_t (*)(cudaStream_t, cudaStreamAttrID, const cudaStreamAttrValue*);
using CopyAttributesFn = cudaError_t (*)(cudaStream_t, cudaStream_t);
using GetDeviceFn = cudaError_t (*)(cudaStream_t, int*);
using GetIdFn = cudaError_t (*)(cudaStream_t, unsigned long long*);
using GetPriorityFn = cudaError_t (*)(cudaStream_t, int*);
using WaitEventFn = cudaError_t (*)(cudaStream_t, cudaEvent_t, unsigned int);
using AddCallbackFn = cudaError_t (*)(cudaStream_t, cudaStreamCallback_t, void*, unsigned int);
using AttachMemAsyncFn = cudaError_t (*)(cudaStream_t, void*, size_t, unsigned int);
using LaunchCooperativeKernelFn = cudaError_t (*)(const void*, dim3, dim3, void**, size_t, cudaStream_t);
using KernelSetAttributeForDeviceFn = cudaError_t (*)(cudaKernel_t, enum cudaFuncAttribute, int, int);
using LaunchHostFuncFn = cudaError_t (*)(cudaStream_t, cudaHostFn_t, void*);
using GetDriverEntryPointFn = cudaError_t (*)(const char*, void**, unsigned long long,
                                              enum cudaDriverEntryPointQueryResult*);
using GetExportTableFn = cudaError_t (*)(const void**, const cudaUUID_t*);
using EventCreateWithFlagsFn = cudaError_t (*)(cudaEvent_t*, unsigned int);
using EventCreateFromEGLSyncFn = cudaError_t (*)(cudaEvent_t*, void*, unsigned int);
using EventRecordWithFlagsFn = cudaError_t (*)(cudaEvent_t, cudaStream_t, unsigned int);

// 两侧都用到的辅助。
using StreamCreateFn = cudaError_t (*)(cudaStream_t*);
using StreamDestroyFn = cudaError_t (*)(cudaStream_t);
using StreamSyncFn = cudaError_t (*)(cudaStream_t);
using EventCreateFn = cudaError_t (*)(cudaEvent_t*);
using EventDestroyFn = cudaError_t (*)(cudaEvent_t);
using MallocManagedFn = cudaError_t (*)(void**, size_t, unsigned int);
using FreeFn = cudaError_t (*)(void*);
using SetDeviceFn = cudaError_t (*)(int);
using MallocFn = cudaError_t (*)(void**, size_t);
using LocalCountFn = unsigned long long (*)(void);

// 这 19 个符号（产物级检查 + 计数口径）。
const char* const kNineteenSymbols[] = {
    "cudaStreamCreateWithFlags",
    "cudaStreamCreateWithPriority",
    "cudaStreamGetAttribute",
    "cudaStreamSetAttribute",
    "cudaStreamCopyAttributes",
    "cudaStreamGetDevice",
    "cudaStreamGetId",
    "cudaStreamGetPriority",
    "cudaStreamWaitEvent",
    "cudaStreamAddCallback",
    "cudaStreamAttachMemAsync",
    "cudaLaunchCooperativeKernel",
    "cudaKernelSetAttributeForDevice",
    "cudaLaunchHostFunc",
    "cudaGetDriverEntryPoint",
    "cudaGetExportTable",
    "cudaEventCreateWithFlags",
    "cudaEventCreateFromEGLSync",
    "cudaEventRecordWithFlags",
};

// 官方实测（2026-12-04，CUDA 13.0 · RTX 4070 Laptop sm_89）的行为常量。
constexpr int kSuccess = 0;
constexpr int kInvalidValue = 1;    // cudaErrorInvalidValue
constexpr int kNotSupported = 801;  // cudaErrorNotSupported
constexpr int kInvalidResourceHandle = 400;  // cudaErrorInvalidResourceHandle
constexpr int kIllegalState = 401;            // cudaErrorIllegalState
constexpr int kInvalidDeviceFunction = 98;    // cudaErrorInvalidDeviceFunction

// 回调 / host 函数的计数器（用来证明「回调确实被调用了」）。
int g_callback_hits = 0;
int g_hostfn_hits = 0;
void TestCallback(cudaStream_t, cudaError_t, void*) { ++g_callback_hits; }
void TestHostFn(void*) { ++g_hostfn_hits; }

// ── 「一侧」的完整符号集 ───────────────────────────────────────────────────
//
// 「官方那侧」= 改名副本；「我们那侧」= 本项目的产物。
struct Side {
  const char* name = "";
  CreateWithFlagsFn create_with_flags = nullptr;
  CreateWithPriorityFn create_with_priority = nullptr;
  GetAttributeFn get_attribute = nullptr;
  SetAttributeFn set_attribute = nullptr;
  CopyAttributesFn copy_attributes = nullptr;
  GetDeviceFn get_device = nullptr;
  GetIdFn get_id = nullptr;
  GetPriorityFn get_priority = nullptr;
  WaitEventFn wait_event = nullptr;
  AddCallbackFn add_callback = nullptr;
  AttachMemAsyncFn attach_mem_async = nullptr;
  LaunchCooperativeKernelFn launch_cooperative = nullptr;
  KernelSetAttributeForDeviceFn kernel_set_attribute = nullptr;
  LaunchHostFuncFn launch_host_func = nullptr;
  GetDriverEntryPointFn get_driver_entry_point = nullptr;
  GetExportTableFn get_export_table = nullptr;
  EventCreateWithFlagsFn event_create_with_flags = nullptr;
  EventCreateFromEGLSyncFn event_create_from_egl = nullptr;
  EventRecordWithFlagsFn event_record_with_flags = nullptr;
  // 辅助
  StreamCreateFn stream_create = nullptr;
  StreamDestroyFn stream_destroy = nullptr;
  StreamSyncFn stream_sync = nullptr;
  EventCreateFn event_create = nullptr;
  EventDestroyFn event_destroy = nullptr;
  MallocManagedFn malloc_managed = nullptr;
  FreeFn free_fn = nullptr;
  bool ok = false;
};

Side LoadOfficial() {
  Side s;
  s.name = "官方";
  s.create_with_flags = OfficialSymbol<CreateWithFlagsFn>("cudaStreamCreateWithFlags");
  s.create_with_priority = OfficialSymbol<CreateWithPriorityFn>("cudaStreamCreateWithPriority");
  s.get_attribute = OfficialSymbol<GetAttributeFn>("cudaStreamGetAttribute");
  s.set_attribute = OfficialSymbol<SetAttributeFn>("cudaStreamSetAttribute");
  s.copy_attributes = OfficialSymbol<CopyAttributesFn>("cudaStreamCopyAttributes");
  s.get_device = OfficialSymbol<GetDeviceFn>("cudaStreamGetDevice");
  s.get_id = OfficialSymbol<GetIdFn>("cudaStreamGetId");
  s.get_priority = OfficialSymbol<GetPriorityFn>("cudaStreamGetPriority");
  s.wait_event = OfficialSymbol<WaitEventFn>("cudaStreamWaitEvent");
  s.add_callback = OfficialSymbol<AddCallbackFn>("cudaStreamAddCallback");
  s.attach_mem_async = OfficialSymbol<AttachMemAsyncFn>("cudaStreamAttachMemAsync");
  s.launch_cooperative = OfficialSymbol<LaunchCooperativeKernelFn>("cudaLaunchCooperativeKernel");
  s.kernel_set_attribute =
      OfficialSymbol<KernelSetAttributeForDeviceFn>("cudaKernelSetAttributeForDevice");
  s.launch_host_func = OfficialSymbol<LaunchHostFuncFn>("cudaLaunchHostFunc");
  s.get_driver_entry_point =
      OfficialSymbol<GetDriverEntryPointFn>("cudaGetDriverEntryPoint");
  s.get_export_table = OfficialSymbol<GetExportTableFn>("cudaGetExportTable");
  s.event_create_with_flags = OfficialSymbol<EventCreateWithFlagsFn>("cudaEventCreateWithFlags");
  s.event_create_from_egl =
      OfficialSymbol<EventCreateFromEGLSyncFn>("cudaEventCreateFromEGLSync");
  s.event_record_with_flags = OfficialSymbol<EventRecordWithFlagsFn>("cudaEventRecordWithFlags");
  s.stream_create = OfficialSymbol<StreamCreateFn>("cudaStreamCreate");
  s.stream_destroy = OfficialSymbol<StreamDestroyFn>("cudaStreamDestroy");
  s.stream_sync = OfficialSymbol<StreamSyncFn>("cudaStreamSynchronize");
  s.event_create = OfficialSymbol<EventCreateFn>("cudaEventCreate");
  s.event_destroy = OfficialSymbol<EventDestroyFn>("cudaEventDestroy");
  s.malloc_managed = OfficialSymbol<MallocManagedFn>("cudaMallocManaged");
  s.free_fn = OfficialSymbol<FreeFn>("cudaFree");
  s.ok = s.create_with_flags && s.create_with_priority && s.get_attribute && s.set_attribute &&
         s.copy_attributes && s.get_device && s.get_id && s.get_priority && s.wait_event &&
         s.add_callback && s.attach_mem_async && s.launch_cooperative &&
         s.kernel_set_attribute && s.launch_host_func && s.get_driver_entry_point &&
         s.get_export_table && s.event_create_with_flags && s.event_create_from_egl &&
         s.event_record_with_flags && s.stream_create && s.stream_destroy && s.stream_sync &&
         s.event_create && s.event_destroy && s.malloc_managed && s.free_fn;
  return s;
}

Side LoadOurs() {
  Side s;
  s.name = "我们";
  s.create_with_flags = ProductSymbol<CreateWithFlagsFn>("cudaStreamCreateWithFlags");
  s.create_with_priority = ProductSymbol<CreateWithPriorityFn>("cudaStreamCreateWithPriority");
  s.get_attribute = ProductSymbol<GetAttributeFn>("cudaStreamGetAttribute");
  s.set_attribute = ProductSymbol<SetAttributeFn>("cudaStreamSetAttribute");
  s.copy_attributes = ProductSymbol<CopyAttributesFn>("cudaStreamCopyAttributes");
  s.get_device = ProductSymbol<GetDeviceFn>("cudaStreamGetDevice");
  s.get_id = ProductSymbol<GetIdFn>("cudaStreamGetId");
  s.get_priority = ProductSymbol<GetPriorityFn>("cudaStreamGetPriority");
  s.wait_event = ProductSymbol<WaitEventFn>("cudaStreamWaitEvent");
  s.add_callback = ProductSymbol<AddCallbackFn>("cudaStreamAddCallback");
  s.attach_mem_async = ProductSymbol<AttachMemAsyncFn>("cudaStreamAttachMemAsync");
  s.launch_cooperative = ProductSymbol<LaunchCooperativeKernelFn>("cudaLaunchCooperativeKernel");
  s.kernel_set_attribute =
      ProductSymbol<KernelSetAttributeForDeviceFn>("cudaKernelSetAttributeForDevice");
  s.launch_host_func = ProductSymbol<LaunchHostFuncFn>("cudaLaunchHostFunc");
  s.get_driver_entry_point = ProductSymbol<GetDriverEntryPointFn>("cudaGetDriverEntryPoint");
  s.get_export_table = ProductSymbol<GetExportTableFn>("cudaGetExportTable");
  s.event_create_with_flags = ProductSymbol<EventCreateWithFlagsFn>("cudaEventCreateWithFlags");
  s.event_create_from_egl =
      ProductSymbol<EventCreateFromEGLSyncFn>("cudaEventCreateFromEGLSync");
  s.event_record_with_flags = ProductSymbol<EventRecordWithFlagsFn>("cudaEventRecordWithFlags");
  s.stream_create = ProductSymbol<StreamCreateFn>("cudaStreamCreate");
  s.stream_destroy = ProductSymbol<StreamDestroyFn>("cudaStreamDestroy");
  s.stream_sync = ProductSymbol<StreamSyncFn>("cudaStreamSynchronize");
  s.event_create = ProductSymbol<EventCreateFn>("cudaEventCreate");
  s.event_destroy = ProductSymbol<EventDestroyFn>("cudaEventDestroy");
  s.malloc_managed = ProductSymbol<MallocManagedFn>("cudaMallocManaged");
  s.free_fn = ProductSymbol<FreeFn>("cudaFree");
  s.ok = s.create_with_flags && s.create_with_priority && s.get_attribute && s.set_attribute &&
         s.copy_attributes && s.get_device && s.get_id && s.get_priority && s.wait_event &&
         s.add_callback && s.attach_mem_async && s.launch_cooperative &&
         s.kernel_set_attribute && s.launch_host_func && s.get_driver_entry_point &&
         s.get_export_table && s.event_create_with_flags && s.event_create_from_egl &&
         s.event_record_with_flags && s.stream_create && s.stream_destroy && s.stream_sync &&
         s.event_create && s.event_destroy && s.malloc_managed && s.free_fn;
  return s;
}

// 官方 runtime 必须先初始化（建 primary context）→ 驱动 API 才能用。
bool EnsureRuntimeReady() {
  SetDeviceFn set_device = OfficialSymbol<SetDeviceFn>("cudaSetDevice");
  MallocFn malloc_fn = OfficialSymbol<MallocFn>("cudaMalloc");
  FreeFn free_fn = OfficialSymbol<FreeFn>("cudaFree");
  if (set_device == nullptr || malloc_fn == nullptr || free_fn == nullptr) {
    return false;
  }
  if (set_device(0) != cudaSuccess) {
    return false;
  }
  void* probe = nullptr;
  if (malloc_fn(&probe, 16) != cudaSuccess) {
    return false;
  }
  free_fn(probe);
  return true;
}

// 出参缓冲区：官方与我们都用**同样的 0xAB 填充** → 逐字节比对即可证明
// 「写了哪些字节」完全一致。
void FillPattern(cudaStreamAttrValue* v) {
  std::memset(v, 0xAB, sizeof(*v));
}

// 官方会段错误的路径（**不调用官方**，只测我们不崩）。
//   cudaStreamGetAttribute(s, 1, NULL)
//   cudaStreamSetAttribute(s, 1, NULL)
//   cudaStreamGetDevice(s, NULL)
//   cudaStreamAttachMemAsync(s, p, 4096, 0)   ← 驱动也崩
//   cudaGetDriverEntryPoint(NULL, &p, 0, &st)
//   cudaGetDriverEntryPoint(sym, NULL, 0, &st)

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 产物级：这 19 个符号必须是【强定义】（T），不是弱桩（W）
// ════════════════════════════════════════════════════════════════════════════

TEST(StreamLaunchDispatchEvent, ProductExportsNineteenStrongDefinitions) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  for (const char* symbol : kNineteenSymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == opencuda::cublas_test::SymbolBinding::kGlobal);
  }
}

// ── 产物**不得**在链接期引用驱动 API ───────────────────────────────────────
//
// 判据：产物的 .dynsym 里**不能**出现任何 cuStream* / cuLaunch* / cuEvent* /
// cuKernel* / cuGraph* / cuGetProcAddress* 的 UND（未定义）条目 → 驱动符号
// 必须走 dlsym。
TEST(StreamLaunchDispatchEvent, ProductHasNoLinkTimeDriverDependency) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  const char* const driver_symbols[] = {
      "cuStreamCreate",
      "cuStreamCreateWithPriority",
      "cuStreamGetAttribute",
      "cuStreamSetAttribute",
      "cuStreamCopyAttributes",
      "cuStreamGetDevice",
      "cuStreamGetId",
      "cuStreamGetPriority",
      "cuStreamWaitEvent",
      "cuStreamAddCallback",
      "cuStreamAttachMemAsync",
      "cuLaunchCooperativeKernel",
      "cuLaunchHostFunc",
      "cuKernelSetAttribute",
      "cuGetProcAddress",
      "cuGetProcAddress_v2",
      "cuGetExportTable",
      "cuEventCreate",
      "cuEventRecordWithFlags",
      "cuEventCreateFromEGLSync",
  };
  for (const char* symbol : driver_symbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_FALSE(info.defined);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 观测钩子：证明走的是本地路径（驱动 API 直通）而不是转发
// ════════════════════════════════════════════════════════════════════════════

TEST(StreamLaunchDispatchEvent, LocalImplementationIsUsed) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备（转发链路跑不起来）");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  LocalCountFn count =
      ProductSymbol<LocalCountFn>("opencuda_cudart_stream_launch_dispatch_event_local_count");
  ASSERT_TRUE(count != nullptr);

  GetPriorityFn ours = ProductSymbol<GetPriorityFn>("cudaStreamGetPriority");
  ASSERT_TRUE(ours != nullptr);

  const unsigned long long before = count();
  int priority = -1;
  ours(nullptr, &priority);
  const unsigned long long after = count();
  EXPECT_EQ(after, before + 1);
}

// ════════════════════════════════════════════════════════════════════════════
// stream 族：返回值与官方**逐项一致**
// ════════════════════════════════════════════════════════════════════════════

TEST(StreamLaunchDispatchEvent, StreamCreateReturnCodesMatchOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok);
  ASSERT_TRUE(ours.ok);

  // 归属反查：确认「官方那侧」拿到的确实是改名副本里的符号。
  EXPECT_TRUE(OwnerPathOf(reinterpret_cast<const void*>(official.create_with_flags))
                  .find("libcudart") != std::string::npos);

  // ── cudaStreamCreateWithFlags ────────────────────────────────────────────
  const unsigned int flag_cases[] = {0u, 1u, 2u, 3u, 4u, 8u, 0xFFFFFFFFu};
  for (unsigned int flags : flag_cases) {
    cudaStream_t official_stream = nullptr;
    cudaStream_t our_stream = nullptr;
    const int official_rc =
        static_cast<int>(official.create_with_flags(&official_stream, flags));
    const int our_rc = static_cast<int>(ours.create_with_flags(&our_stream, flags));
    EXPECT_EQ(our_rc, official_rc);
    EXPECT_EQ(our_rc, (flags == 0u || flags == 1u) ? kSuccess : kInvalidValue);
    if (official_rc == kSuccess) {
      official.stream_destroy(official_stream);
    }
    if (our_rc == kSuccess) {
      ours.stream_destroy(our_stream);
    }
  }
  // pStream == NULL
  {
    const int official_rc = static_cast<int>(official.create_with_flags(nullptr, 0));
    const int our_rc = static_cast<int>(ours.create_with_flags(nullptr, 0));
    EXPECT_EQ(official_rc, kInvalidValue);
    EXPECT_EQ(our_rc, official_rc);
  }

  // ── cudaStreamCreateWithPriority ─────────────────────────────────────────
  const int priority_cases[] = {0, -5, -100000, 100000};
  for (int priority : priority_cases) {
    cudaStream_t official_stream = nullptr;
    cudaStream_t our_stream = nullptr;
    const int official_rc =
        static_cast<int>(official.create_with_priority(&official_stream, 0, priority));
    const int our_rc = static_cast<int>(ours.create_with_priority(&our_stream, 0, priority));
    EXPECT_EQ(our_rc, official_rc);
    EXPECT_EQ(our_rc, kSuccess);
    // 优先级：官方与驱动**同样钳位** → 两侧读回来必须相同。
    if (official_rc == kSuccess && our_rc == kSuccess) {
      int official_priority = -12345;
      int our_priority = -12345;
      const int official_read = static_cast<int>(official.get_priority(official_stream,
                                                                      &official_priority));
      const int our_read = static_cast<int>(ours.get_priority(our_stream, &our_priority));
      EXPECT_EQ(our_read, official_read);
      EXPECT_EQ(our_priority, official_priority);
      official.stream_destroy(official_stream);
      ours.stream_destroy(our_stream);
    }
  }
  // pStream == NULL
  {
    const int official_rc = static_cast<int>(official.create_with_priority(nullptr, 0, 0));
    const int our_rc = static_cast<int>(ours.create_with_priority(nullptr, 0, 0));
    EXPECT_EQ(official_rc, kInvalidValue);
    EXPECT_EQ(our_rc, official_rc);
  }
}

TEST(StreamLaunchDispatchEvent, StreamAttributeReturnCodesMatchOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok);
  ASSERT_TRUE(ours.ok);

  cudaStream_t official_stream = nullptr;
  cudaStream_t our_stream = nullptr;
  ASSERT_TRUE(official.create_with_flags(&official_stream, 1) == kSuccess);
  ASSERT_TRUE(ours.create_with_flags(&our_stream, 1) == kSuccess);

  // ── cudaStreamGetAttribute ───────────────────────────────────────────────
  const cudaStreamAttrID attr_cases[] = {
      static_cast<cudaStreamAttrID>(0),
      static_cast<cudaStreamAttrID>(cudaStreamAttributeAccessPolicyWindow),
      static_cast<cudaStreamAttrID>(cudaStreamAttributeSynchronizationPolicy),
      static_cast<cudaStreamAttrID>(cudaStreamAttributePriority),
      static_cast<cudaStreamAttrID>(cudaStreamAttributeMemSyncDomainMap),
      static_cast<cudaStreamAttrID>(cudaStreamAttributeMemSyncDomain),
      static_cast<cudaStreamAttrID>(9999),
  };
  for (cudaStreamAttrID attr : attr_cases) {
    cudaStreamAttrValue official_value;
    cudaStreamAttrValue our_value;
    FillPattern(&official_value);
    FillPattern(&our_value);
    const int official_rc =
        static_cast<int>(official.get_attribute(official_stream, attr, &official_value));
    const int our_rc = static_cast<int>(ours.get_attribute(our_stream, attr, &our_value));
    EXPECT_EQ(our_rc, official_rc);
    // 出参的**写入字节**必须逐字节一致（官方 attr=1 写 28 字节，驱动写 32 → 
    // 这一条是「不能把调用方的缓冲区直接交给驱动」的回归护栏）。
    EXPECT_TRUE(std::memcmp(&official_value, &our_value, sizeof(official_value)) == 0);
  }

  // ── cudaStreamSetAttribute ───────────────────────────────────────────────
  {
    cudaStreamAttrValue value;
    FillPattern(&value);
    value.accessPolicyWindow.base_ptr = nullptr;
    value.accessPolicyWindow.num_bytes = 4096;
    value.accessPolicyWindow.hitRatio = 0.25f;
    value.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    value.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    const int official_rc = static_cast<int>(official.set_attribute(
        official_stream, static_cast<cudaStreamAttrID>(cudaStreamAttributeAccessPolicyWindow),
        &value));
    const int our_rc = static_cast<int>(ours.set_attribute(
        our_stream, static_cast<cudaStreamAttrID>(cudaStreamAttributeAccessPolicyWindow),
        &value));
    EXPECT_EQ(our_rc, official_rc);
    EXPECT_EQ(our_rc, kSuccess);
  }
  // hitRatio 越界 → 官方与驱动都返回 1
  {
    cudaStreamAttrValue value;
    FillPattern(&value);
    value.accessPolicyWindow.num_bytes = 4096;
    value.accessPolicyWindow.hitRatio = 2.0f;
    value.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    value.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    const int official_rc = static_cast<int>(official.set_attribute(
        official_stream, static_cast<cudaStreamAttrID>(cudaStreamAttributeAccessPolicyWindow),
        &value));
    const int our_rc = static_cast<int>(ours.set_attribute(
        our_stream, static_cast<cudaStreamAttrID>(cudaStreamAttributeAccessPolicyWindow),
        &value));
    EXPECT_EQ(official_rc, kInvalidValue);
    EXPECT_EQ(our_rc, official_rc);
  }
  // 非法 attr → 1
  {
    cudaStreamAttrValue value;
    FillPattern(&value);
    const int official_rc = static_cast<int>(
        official.set_attribute(official_stream, static_cast<cudaStreamAttrID>(9999), &value));
    const int our_rc = static_cast<int>(
        ours.set_attribute(our_stream, static_cast<cudaStreamAttrID>(9999), &value));
    EXPECT_EQ(official_rc, kInvalidValue);
    EXPECT_EQ(our_rc, official_rc);
  }

  // ── Set → Get 回读：出参逐字节一致 ──────────────────────────────────────
  {
    cudaStreamAttrValue value;
    std::memset(&value, 0, sizeof(value));
    value.accessPolicyWindow.base_ptr = nullptr;
    value.accessPolicyWindow.num_bytes = 4096;
    value.accessPolicyWindow.hitRatio = 0.25f;
    value.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    value.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    const int set_official = static_cast<int>(official.set_attribute(
        official_stream, static_cast<cudaStreamAttrID>(cudaStreamAttributeAccessPolicyWindow),
        &value));
    const int set_ours = static_cast<int>(ours.set_attribute(
        our_stream, static_cast<cudaStreamAttrID>(cudaStreamAttributeAccessPolicyWindow),
        &value));
    EXPECT_EQ(set_ours, set_official);

    cudaStreamAttrValue official_value;
    cudaStreamAttrValue our_value;
    FillPattern(&official_value);
    FillPattern(&our_value);
    const int get_official = static_cast<int>(official.get_attribute(
        official_stream, static_cast<cudaStreamAttrID>(cudaStreamAttributeAccessPolicyWindow),
        &official_value));
    const int get_ours = static_cast<int>(ours.get_attribute(
        our_stream, static_cast<cudaStreamAttrID>(cudaStreamAttributeAccessPolicyWindow),
        &our_value));
    EXPECT_EQ(get_ours, get_official);
    EXPECT_EQ(get_ours, kSuccess);
    EXPECT_TRUE(std::memcmp(&official_value, &our_value, sizeof(official_value)) == 0);
    EXPECT_EQ(our_value.accessPolicyWindow.num_bytes, static_cast<size_t>(4096));
  }

  official.stream_destroy(official_stream);
  ours.stream_destroy(our_stream);
}

TEST(StreamLaunchDispatchEvent, StreamQueryReturnCodesMatchOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok);
  ASSERT_TRUE(ours.ok);

  cudaStream_t official_stream = nullptr;
  cudaStream_t our_stream = nullptr;
  ASSERT_TRUE(official.create_with_flags(&official_stream, 1) == kSuccess);
  ASSERT_TRUE(ours.create_with_flags(&our_stream, 1) == kSuccess);

  // ── cudaStreamCopyAttributes ─────────────────────────────────────────────
  {
    cudaStream_t official_other = nullptr;
    cudaStream_t our_other = nullptr;
    official.create_with_flags(&official_other, 1);
    ours.create_with_flags(&our_other, 1);
    const int official_rc =
        static_cast<int>(official.copy_attributes(official_stream, official_other));
    const int our_rc = static_cast<int>(ours.copy_attributes(our_stream, our_other));
    EXPECT_EQ(our_rc, official_rc);
    EXPECT_EQ(our_rc, kSuccess);
    official.stream_destroy(official_other);
    ours.stream_destroy(our_other);
  }
  // dst == src
  {
    const int official_rc = static_cast<int>(official.copy_attributes(official_stream,
                                                                     official_stream));
    const int our_rc = static_cast<int>(ours.copy_attributes(our_stream, our_stream));
    EXPECT_EQ(our_rc, official_rc);
  }
  // src == NULL / dst == NULL
  {
    const int official_rc = static_cast<int>(official.copy_attributes(official_stream, nullptr));
    const int our_rc = static_cast<int>(ours.copy_attributes(our_stream, nullptr));
    EXPECT_EQ(our_rc, official_rc);
    const int official_rc2 = static_cast<int>(official.copy_attributes(nullptr, official_stream));
    const int our_rc2 = static_cast<int>(ours.copy_attributes(nullptr, our_stream));
    EXPECT_EQ(our_rc2, official_rc2);
  }

  // ── cudaStreamGetDevice ──────────────────────────────────────────────────
  {
    int official_device = -12345;
    int our_device = -12345;
    const int official_rc = static_cast<int>(official.get_device(official_stream,
                                                                 &official_device));
    const int our_rc = static_cast<int>(ours.get_device(our_stream, &our_device));
    EXPECT_EQ(our_rc, official_rc);
    EXPECT_EQ(our_rc, kSuccess);
    EXPECT_EQ(our_device, official_device);
    EXPECT_EQ(our_device, 0);
  }
  // legacy 默认流（stream == NULL）
  {
    int official_device = -12345;
    int our_device = -12345;
    const int official_rc = static_cast<int>(official.get_device(nullptr, &official_device));
    const int our_rc = static_cast<int>(ours.get_device(nullptr, &our_device));
    EXPECT_EQ(our_rc, official_rc);
    EXPECT_EQ(our_device, official_device);
  }

  // ── cudaStreamGetId ──────────────────────────────────────────────────────
  //
  // ⚠ **必须查同一条流**：id 是「每条流一个」的实现定义值 → 官方建的流与
  //   我们建的流是**两条不同的流** → id 本来就不同，不能拿来比。
  //   正确做法：拿**同一条流**（官方建的那条）分别问官方和我们 → 必须相同。
  {
    unsigned long long official_id = 0xAAAA;
    unsigned long long our_id = 0xAAAA;
    const int official_rc = static_cast<int>(official.get_id(official_stream, &official_id));
    const int our_rc = static_cast<int>(ours.get_id(official_stream, &our_id));
    EXPECT_EQ(our_rc, official_rc);
    EXPECT_EQ(our_rc, kSuccess);
    EXPECT_EQ(our_id, official_id);
  }
  // legacy 默认流：官方与驱动都返回 id = 7（实测）→ 两侧必须相同。
  {
    unsigned long long official_id = 0;
    unsigned long long our_id = 0;
    const int official_rc = static_cast<int>(official.get_id(nullptr, &official_id));
    const int our_rc = static_cast<int>(ours.get_id(nullptr, &our_id));
    EXPECT_EQ(our_rc, official_rc);
    EXPECT_EQ(our_id, official_id);
  }

  // ── cudaStreamGetPriority ────────────────────────────────────────────────
  {
    int official_priority = -12345;
    int our_priority = -12345;
    const int official_rc =
        static_cast<int>(official.get_priority(official_stream, &official_priority));
    const int our_rc = static_cast<int>(ours.get_priority(our_stream, &our_priority));
    EXPECT_EQ(our_rc, official_rc);
    EXPECT_EQ(our_rc, kSuccess);
    EXPECT_EQ(our_priority, official_priority);
  }
  // legacy 默认流
  {
    int official_priority = -12345;
    int our_priority = -12345;
    const int official_rc = static_cast<int>(official.get_priority(nullptr, &official_priority));
    const int our_rc = static_cast<int>(ours.get_priority(nullptr, &our_priority));
    EXPECT_EQ(our_rc, official_rc);
    EXPECT_EQ(our_priority, official_priority);
  }

  official.stream_destroy(official_stream);
  ours.stream_destroy(our_stream);
}

TEST(StreamLaunchDispatchEvent, StreamEventAndCallbackMatchOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok);
  ASSERT_TRUE(ours.ok);

  cudaStream_t official_stream = nullptr;
  cudaStream_t our_stream = nullptr;
  ASSERT_TRUE(official.create_with_flags(&official_stream, 1) == kSuccess);
  ASSERT_TRUE(ours.create_with_flags(&our_stream, 1) == kSuccess);

  cudaEvent_t official_event = nullptr;
  cudaEvent_t our_event = nullptr;
  ASSERT_TRUE(official.event_create(&official_event) == kSuccess);
  ASSERT_TRUE(ours.event_create(&our_event) == kSuccess);

  // ── cudaStreamWaitEvent ──────────────────────────────────────────────────
  {
    const int official_rc =
        static_cast<int>(official.wait_event(official_stream, official_event, 0));
    const int our_rc = static_cast<int>(ours.wait_event(our_stream, our_event, 0));
    EXPECT_EQ(our_rc, official_rc);
    EXPECT_EQ(our_rc, kSuccess);
  }
  // flags = 1 → 401（不在捕获中不能用 external 事件）
  {
    const int official_rc =
        static_cast<int>(official.wait_event(official_stream, official_event, 1));
    const int our_rc = static_cast<int>(ours.wait_event(our_stream, our_event, 1));
    EXPECT_EQ(official_rc, kIllegalState);
    EXPECT_EQ(our_rc, official_rc);
  }
  // event == NULL → 400
  {
    const int official_rc = static_cast<int>(official.wait_event(official_stream, nullptr, 0));
    const int our_rc = static_cast<int>(ours.wait_event(our_stream, nullptr, 0));
    EXPECT_EQ(official_rc, kInvalidResourceHandle);
    EXPECT_EQ(our_rc, official_rc);
  }
  // stream == NULL（legacy）→ 0
  {
    const int official_rc = static_cast<int>(official.wait_event(nullptr, official_event, 0));
    const int our_rc = static_cast<int>(ours.wait_event(nullptr, our_event, 0));
    EXPECT_EQ(our_rc, official_rc);
  }

  // ── cudaStreamAddCallback（CUDA 13.0 仍然支持：官方实测 rc=0 且回调被调用）──
  //
  // ⚠ 回调是**异步**执行的 → 必须先同步流，回调才跑过。
  {
    g_callback_hits = 0;
    const int official_rc =
        static_cast<int>(official.add_callback(official_stream, TestCallback, nullptr, 0));
    official.stream_sync(official_stream);
    const int official_hits = g_callback_hits;
    g_callback_hits = 0;
    const int our_rc = static_cast<int>(ours.add_callback(our_stream, TestCallback, nullptr, 0));
    ours.stream_sync(our_stream);
    const int our_hits = g_callback_hits;
    EXPECT_EQ(official_rc, kSuccess);
    EXPECT_EQ(our_rc, official_rc);
    EXPECT_EQ(our_hits, official_hits);
    EXPECT_TRUE(our_hits > 0);
  }
  // callback == NULL → 1
  {
    const int official_rc =
        static_cast<int>(official.add_callback(official_stream, nullptr, nullptr, 0));
    const int our_rc = static_cast<int>(ours.add_callback(our_stream, nullptr, nullptr, 0));
    EXPECT_EQ(official_rc, kInvalidValue);
    EXPECT_EQ(our_rc, official_rc);
  }
  // flags != 0 → 1
  {
    const int official_rc =
        static_cast<int>(official.add_callback(official_stream, TestCallback, nullptr, 1));
    const int our_rc = static_cast<int>(ours.add_callback(our_stream, TestCallback, nullptr, 1));
    EXPECT_EQ(official_rc, kInvalidValue);
    EXPECT_EQ(our_rc, official_rc);
  }

  // ── cudaStreamAttachMemAsync ─────────────────────────────────────────────
  {
    void* official_managed = nullptr;
    void* our_managed = nullptr;
    ASSERT_TRUE(official.malloc_managed(&official_managed, 4096, 1) == kSuccess);
    ASSERT_TRUE(ours.malloc_managed(&our_managed, 4096, 1) == kSuccess);
    const unsigned int attach_flags[] = {1u, 2u, 4u, 3u, 8u, 0xFFFFFFFFu};
    for (unsigned int flags : attach_flags) {
      const int official_rc =
          static_cast<int>(official.attach_mem_async(official_stream, official_managed, 4096, flags));
      const int our_rc =
          static_cast<int>(ours.attach_mem_async(our_stream, our_managed, 4096, flags));
      EXPECT_EQ(our_rc, official_rc);
    }
    // devPtr == NULL → 1
    {
      const int official_rc =
          static_cast<int>(official.attach_mem_async(official_stream, nullptr, 4096, 1));
      const int our_rc = static_cast<int>(ours.attach_mem_async(our_stream, nullptr, 4096, 1));
      EXPECT_EQ(official_rc, kInvalidValue);
      EXPECT_EQ(our_rc, official_rc);
    }
    // length == 0 → 0
    {
      const int official_rc =
          static_cast<int>(official.attach_mem_async(official_stream, official_managed, 0, 1));
      const int our_rc = static_cast<int>(ours.attach_mem_async(our_stream, our_managed, 0, 1));
      EXPECT_EQ(our_rc, official_rc);
    }
    official.free_fn(official_managed);
    ours.free_fn(our_managed);
  }

  official.event_destroy(official_event);
  ours.event_destroy(our_event);
  official.stream_destroy(official_stream);
  ours.stream_destroy(our_stream);
}

// ════════════════════════════════════════════════════════════════════════════
// launch / dispatch / event 族
// ════════════════════════════════════════════════════════════════════════════

TEST(StreamLaunchDispatchEvent, LaunchAndDispatchMatchOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok);
  ASSERT_TRUE(ours.ok);

  cudaStream_t official_stream = nullptr;
  cudaStream_t our_stream = nullptr;
  ASSERT_TRUE(official.create_with_flags(&official_stream, 1) == kSuccess);
  ASSERT_TRUE(ours.create_with_flags(&our_stream, 1) == kSuccess);

  // ── cudaLaunchCooperativeKernel（转发官方：func==NULL → 98）──────────────
  {
    dim3 grid(1, 1, 1);
    dim3 block(1, 1, 1);
    const int official_rc = static_cast<int>(official.launch_cooperative(
        nullptr, grid, block, nullptr, 0, official_stream));
    const int our_rc = static_cast<int>(
        ours.launch_cooperative(nullptr, grid, block, nullptr, 0, our_stream));
    EXPECT_EQ(official_rc, kInvalidDeviceFunction);
    EXPECT_EQ(our_rc, official_rc);
  }

  // ── cudaKernelSetAttributeForDevice ──────────────────────────────────────
  {
    // kernel == NULL、attr 合法 → 400（官方与驱动一致）
    const int official_rc = static_cast<int>(official.kernel_set_attribute(
        nullptr, static_cast<enum cudaFuncAttribute>(8), 1024, 0));
    const int our_rc = static_cast<int>(
        ours.kernel_set_attribute(nullptr, static_cast<enum cudaFuncAttribute>(8), 1024, 0));
    EXPECT_EQ(official_rc, kInvalidResourceHandle);
    EXPECT_EQ(our_rc, official_rc);
  }
  // attr 非法 → 官方**先**校验 attr → 1（不是 400）
  {
    const int official_rc = static_cast<int>(official.kernel_set_attribute(
        nullptr, static_cast<enum cudaFuncAttribute>(99), 1, 0));
    const int our_rc = static_cast<int>(
        ours.kernel_set_attribute(nullptr, static_cast<enum cudaFuncAttribute>(99), 1, 0));
    EXPECT_EQ(official_rc, kInvalidValue);
    EXPECT_EQ(our_rc, official_rc);
  }
  // attr == 0（不在 8..15）→ 1
  {
    const int official_rc = static_cast<int>(
        official.kernel_set_attribute(nullptr, static_cast<enum cudaFuncAttribute>(0), 0, 0));
    const int our_rc = static_cast<int>(
        ours.kernel_set_attribute(nullptr, static_cast<enum cudaFuncAttribute>(0), 0, 0));
    EXPECT_EQ(official_rc, kInvalidValue);
    EXPECT_EQ(our_rc, official_rc);
  }
  // device 越界 → 400
  {
    const int official_rc = static_cast<int>(official.kernel_set_attribute(
        nullptr, static_cast<enum cudaFuncAttribute>(8), 1024, 5));
    const int our_rc = static_cast<int>(
        ours.kernel_set_attribute(nullptr, static_cast<enum cudaFuncAttribute>(8), 1024, 5));
    EXPECT_EQ(official_rc, kInvalidResourceHandle);
    EXPECT_EQ(our_rc, official_rc);
  }

  // ── cudaLaunchHostFunc ───────────────────────────────────────────────────
  //
  // ⚠ host 函数是**异步**执行的 → 必须先同步流。
  {
    g_hostfn_hits = 0;
    const int official_rc =
        static_cast<int>(official.launch_host_func(official_stream, TestHostFn, nullptr));
    official.stream_sync(official_stream);
    const int official_hits = g_hostfn_hits;
    g_hostfn_hits = 0;
    const int our_rc = static_cast<int>(ours.launch_host_func(our_stream, TestHostFn, nullptr));
    ours.stream_sync(our_stream);
    const int our_hits = g_hostfn_hits;
    EXPECT_EQ(official_rc, kSuccess);
    EXPECT_EQ(our_rc, official_rc);
    EXPECT_EQ(our_hits, official_hits);
    EXPECT_TRUE(our_hits > 0);
  }
  // fn == NULL → 官方返回 0（**不校验**）
  {
    const int official_rc =
        static_cast<int>(official.launch_host_func(official_stream, nullptr, nullptr));
    const int our_rc = static_cast<int>(ours.launch_host_func(our_stream, nullptr, nullptr));
    EXPECT_EQ(official_rc, kSuccess);
    EXPECT_EQ(our_rc, official_rc);
  }

  // ── cudaGetDriverEntryPoint ──────────────────────────────────────────────
  {
    void* official_fn = reinterpret_cast<void*>(0xAAAA);
    void* our_fn = reinterpret_cast<void*>(0xAAAA);
    enum cudaDriverEntryPointQueryResult official_status =
        static_cast<enum cudaDriverEntryPointQueryResult>(99);
    enum cudaDriverEntryPointQueryResult our_status =
        static_cast<enum cudaDriverEntryPointQueryResult>(99);
    const int official_rc = static_cast<int>(
        official.get_driver_entry_point("cuMemAlloc", &official_fn, 0, &official_status));
    const int our_rc =
        static_cast<int>(ours.get_driver_entry_point("cuMemAlloc", &our_fn, 0, &our_status));
    EXPECT_EQ(our_rc, official_rc);
    EXPECT_EQ(our_rc, kSuccess);
    EXPECT_EQ(static_cast<int>(our_status), static_cast<int>(official_status));
    EXPECT_EQ(static_cast<int>(our_status), 0);  // cudaDriverEntryPointSuccess
    EXPECT_TRUE(our_fn != nullptr);
  }
  // 不存在的符号 → status = 1（SymbolNotFound），funcPtr 被写成 NULL
  {
    void* official_fn = reinterpret_cast<void*>(0xAAAA);
    void* our_fn = reinterpret_cast<void*>(0xAAAA);
    enum cudaDriverEntryPointQueryResult official_status =
        static_cast<enum cudaDriverEntryPointQueryResult>(99);
    enum cudaDriverEntryPointQueryResult our_status =
        static_cast<enum cudaDriverEntryPointQueryResult>(99);
    const int official_rc = static_cast<int>(official.get_driver_entry_point(
        "cuNoSuchSymbolAtAll", &official_fn, 0, &official_status));
    const int our_rc =
        static_cast<int>(ours.get_driver_entry_point("cuNoSuchSymbolAtAll", &our_fn, 0, &our_status));
    EXPECT_EQ(our_rc, official_rc);
    EXPECT_EQ(our_rc, kSuccess);
    EXPECT_EQ(static_cast<int>(our_status), static_cast<int>(official_status));
    EXPECT_EQ(static_cast<int>(our_status), 1);  // cudaDriverEntryPointSymbolNotFound
    EXPECT_TRUE(our_fn == nullptr);
  }
  // driverStatus == NULL 是**允许**的
  {
    void* official_fn = reinterpret_cast<void*>(0xAAAA);
    void* our_fn = reinterpret_cast<void*>(0xAAAA);
    const int official_rc =
        static_cast<int>(official.get_driver_entry_point("cuMemAlloc", &official_fn, 0, nullptr));
    const int our_rc = static_cast<int>(ours.get_driver_entry_point("cuMemAlloc", &our_fn, 0, nullptr));
    EXPECT_EQ(official_rc, kSuccess);
    EXPECT_EQ(our_rc, official_rc);
  }

  // ── cudaGetExportTable（转发官方：零 UUID → 1）───────────────────────────
  {
    cudaUUID_t uuid;
    std::memset(&uuid, 0, sizeof(uuid));
    const void* official_table = nullptr;
    const void* our_table = nullptr;
    const int official_rc = static_cast<int>(official.get_export_table(&official_table, &uuid));
    const int our_rc = static_cast<int>(ours.get_export_table(&our_table, &uuid));
    EXPECT_EQ(official_rc, kInvalidValue);
    EXPECT_EQ(our_rc, official_rc);
  }

  official.stream_destroy(official_stream);
  ours.stream_destroy(our_stream);
}

TEST(StreamLaunchDispatchEvent, EventReturnCodesMatchOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok);
  ASSERT_TRUE(ours.ok);

  // ── cudaEventCreateWithFlags ─────────────────────────────────────────────
  const unsigned int event_flags[] = {0u, 1u, 2u, 4u, 8u, 0xFFFFFFFFu};
  for (unsigned int flags : event_flags) {
    cudaEvent_t official_event = nullptr;
    cudaEvent_t our_event = nullptr;
    const int official_rc =
        static_cast<int>(official.event_create_with_flags(&official_event, flags));
    const int our_rc = static_cast<int>(ours.event_create_with_flags(&our_event, flags));
    EXPECT_EQ(our_rc, official_rc);
    EXPECT_EQ(our_rc, (flags <= 2u) ? kSuccess : kInvalidValue);
    if (official_rc == kSuccess) {
      official.event_destroy(official_event);
    }
    if (our_rc == kSuccess) {
      ours.event_destroy(our_event);
    }
  }
  // event == NULL → 1
  {
    const int official_rc = static_cast<int>(official.event_create_with_flags(nullptr, 0));
    const int our_rc = static_cast<int>(ours.event_create_with_flags(nullptr, 0));
    EXPECT_EQ(official_rc, kInvalidValue);
    EXPECT_EQ(our_rc, official_rc);
  }

  // ── cudaEventRecordWithFlags ─────────────────────────────────────────────
  {
    cudaStream_t official_stream = nullptr;
    cudaStream_t our_stream = nullptr;
    ASSERT_TRUE(official.create_with_flags(&official_stream, 1) == kSuccess);
    ASSERT_TRUE(ours.create_with_flags(&our_stream, 1) == kSuccess);
    cudaEvent_t official_event = nullptr;
    cudaEvent_t our_event = nullptr;
    ASSERT_TRUE(official.event_create_with_flags(&official_event, 0) == kSuccess);
    ASSERT_TRUE(ours.event_create_with_flags(&our_event, 0) == kSuccess);

    const unsigned int record_flags[] = {0u, 1u, 2u, 4u, 0xFFFFFFFFu};
    for (unsigned int flags : record_flags) {
      const int official_rc = static_cast<int>(
          official.event_record_with_flags(official_event, official_stream, flags));
      const int our_rc =
          static_cast<int>(ours.event_record_with_flags(our_event, our_stream, flags));
      EXPECT_EQ(our_rc, official_rc);
    }
    // event == NULL → 400
    {
      const int official_rc =
          static_cast<int>(official.event_record_with_flags(nullptr, official_stream, 0));
      const int our_rc = static_cast<int>(ours.event_record_with_flags(nullptr, our_stream, 0));
      EXPECT_EQ(official_rc, kInvalidResourceHandle);
      EXPECT_EQ(our_rc, official_rc);
    }
    // stream == NULL（legacy）→ 0
    {
      const int official_rc =
          static_cast<int>(official.event_record_with_flags(official_event, nullptr, 0));
      const int our_rc = static_cast<int>(ours.event_record_with_flags(our_event, nullptr, 0));
      EXPECT_EQ(our_rc, official_rc);
    }
    official.event_destroy(official_event);
    ours.event_destroy(our_event);
    official.stream_destroy(official_stream);
    ours.stream_destroy(our_stream);
  }

  // ── cudaEventCreateFromEGLSync（转发官方：eglSync == NULL → 801）──────────
  {
    cudaEvent_t official_event = nullptr;
    cudaEvent_t our_event = nullptr;
    const int official_rc =
        static_cast<int>(official.event_create_from_egl(&official_event, nullptr, 0));
    const int our_rc = static_cast<int>(ours.event_create_from_egl(&our_event, nullptr, 0));
    EXPECT_EQ(official_rc, kNotSupported);
    EXPECT_EQ(our_rc, official_rc);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 官方**会段错误**的路径：我们返回 1，**不崩**
// ════════════════════════════════════════════════════════════════════════════

TEST(StreamLaunchDispatchEvent, NullArgumentsReturnErrorInsteadOfCrashing) {
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  const Side ours = LoadOurs();
  if (!ours.ok) {
    SKIP_TEST("产物里的符号不完整");
  }

  cudaStream_t stream = nullptr;
  ASSERT_TRUE(ours.create_with_flags(&stream, 1) == kSuccess);

  // cudaStreamGetAttribute：出参为 NULL → 官方段错误，我们返回 1
  EXPECT_EQ(static_cast<int>(ours.get_attribute(stream, static_cast<cudaStreamAttrID>(1),
                                                nullptr)),
            kInvalidValue);
  // cudaStreamSetAttribute：入参为 NULL → 官方段错误，我们返回 1
  EXPECT_EQ(static_cast<int>(ours.set_attribute(stream, static_cast<cudaStreamAttrID>(1), nullptr)),
            kInvalidValue);
  // cudaStreamGetDevice：出参为 NULL → 官方段错误，我们返回 1
  EXPECT_EQ(static_cast<int>(ours.get_device(stream, nullptr)), kInvalidValue);
  // cudaGetDriverEntryPoint：symbol 为 NULL → 官方段错误，我们返回 1
  {
    void* fn = nullptr;
    EXPECT_EQ(static_cast<int>(ours.get_driver_entry_point(nullptr, &fn, 0, nullptr)),
              kInvalidValue);
  }
  // cudaGetDriverEntryPoint：funcPtr 为 NULL → 官方段错误，我们返回 1
  EXPECT_EQ(static_cast<int>(ours.get_driver_entry_point("cuMemAlloc", nullptr, 0, nullptr)),
            kInvalidValue);
  // cudaStreamAttachMemAsync：flags == 0（官方与驱动都段错误）→ 我们返回 1
  {
    void* managed = nullptr;
    ASSERT_TRUE(ours.malloc_managed(&managed, 4096, 1) == kSuccess);
    EXPECT_EQ(static_cast<int>(ours.attach_mem_async(stream, managed, 4096, 0)), kInvalidValue);
    ours.free_fn(managed);
  }

  ours.stream_destroy(stream);
}
