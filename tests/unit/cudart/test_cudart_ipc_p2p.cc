// OpenCuda · 单元测试 · libcudart「IPC 句柄 + P2P 对等访问」这一族（10 个符号）
//
// 任务：T-m7-runtime-ipc-p2p · SA-0037
//
// ── 这一批在验证什么 ─────────────────────────────────────────────────────────
//
// 这一族**没有数值**（不搬字节、不算浮点）→ 验收判据是**行为完全一致**：
//   * 返回码**逐字相等**（含错误路径）；
//   * 出参的**写入语义**一致（哪些出参被写、哪些保持原值）；
//   * IPC 句柄的**内容**一致（同进程内对同一分配产出的句柄逐字节相同）。
//
// ── 验证策略：「同一进程、官方那侧 / 我们那侧、并排比对」 ────────────────────
//
// 对每一个场景：
//   * 从**改名副本**（官方那份）dlsym 取一份；
//   * 从**产物**（我们这份）dlsym 取一份；
//   * 在**同一个进程**里对**同一类输入**各做一次 → 比对返回值与出参。
//
// ⚠ **为什么必须用「改名副本」**：见 tests/unit/cudart/cudart_test_support.h
//   的说明（soname 去重会造成「假绿」）。
//
// ⚠ **官方会段错误的路径不进本文件**（AGENTS.md §9.2.1 第 3 条）：
//   官方在 `cudaIpcGetMemHandle(NULL, 合法设备地址)` 与
//   `cudaIpcGetEventHandle(NULL, 合法 IPC 事件)` 上**段错误** →
//   本文件只测**我们那侧**（返回 1、不崩），**不碰**官方那侧。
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

// ── 这 10 个符号的函数指针类型（**显式**写，不用 decltype）────────────────
//
// ⚠ 这些类型必须与官方声明**逐字一致**（.cc 里另有 static_assert 钉死 ABI）。
using IpcGetMemHandleFn = cudaError_t (*)(cudaIpcMemHandle_t*, void*);
using IpcOpenMemHandleFn = cudaError_t (*)(void**, cudaIpcMemHandle_t, unsigned int);
using IpcCloseMemHandleFn = cudaError_t (*)(void*);
using IpcGetEventHandleFn = cudaError_t (*)(cudaIpcEventHandle_t*, cudaEvent_t);
using IpcOpenEventHandleFn = cudaError_t (*)(cudaEvent_t*, cudaIpcEventHandle_t);
using CanAccessPeerFn = cudaError_t (*)(int*, int, int);
using EnablePeerAccessFn = cudaError_t (*)(int, unsigned int);
using DisablePeerAccessFn = cudaError_t (*)(int);
using GetP2PAttributeFn = cudaError_t (*)(int*, enum cudaDeviceP2PAttr, int, int);
using GetP2PAtomicCapsFn = cudaError_t (*)(unsigned int*, const enum cudaAtomicOperation*,
                                         unsigned int, int, int);

// 两侧都用到的辅助（从官方那份取 —— 它才是「官方的行为」）。
using MallocFn = cudaError_t (*)(void**, size_t);
using FreeFn = cudaError_t (*)(void*);
using EventCreateWithFlagsFn = cudaError_t (*)(cudaEvent_t*, unsigned int);
using EventDestroyFn = cudaError_t (*)(cudaEvent_t);
using SetDeviceFn = cudaError_t (*)(int);
using LocalCountFn = unsigned long long (*)(void);

// 这 10 个符号（产物级检查）。
const char* const kTenSymbols[] = {
    "cudaIpcGetMemHandle",       "cudaIpcOpenMemHandle",
    "cudaIpcCloseMemHandle",      "cudaIpcGetEventHandle",
    "cudaIpcOpenEventHandle",     "cudaDeviceCanAccessPeer",
    "cudaDeviceEnablePeerAccess", "cudaDeviceDisablePeerAccess",
    "cudaDeviceGetP2PAttribute",  "cudaDeviceGetP2PAtomicCapabilities",
};

// 驱动侧符号（产物**不得**在链接期引用它们 → 必须全部不出现）。
const char* const kDriverSymbols[] = {
    "cuIpcGetMemHandle",     "cuIpcOpenMemHandle",   "cuIpcOpenMemHandle_v2",
    "cuIpcCloseMemHandle",    "cuIpcGetEventHandle",  "cuIpcOpenEventHandle",
    "cuDeviceCanAccessPeer", "cuCtxEnablePeerAccess", "cuCtxDisablePeerAccess",
    "cuDeviceGetP2PAttribute", "cuDeviceGetP2PAtomicCapabilities",
    "cuDevicePrimaryCtxRetain", "cuCtxGetCurrent", "cuCtxSetCurrent", "cuInit",
};

// 官方实测（2026-12-04，CUDA 13.0 · RTX 4070 Laptop sm_89 · 单卡）的行为常量。
constexpr int kSuccess = 0;
constexpr int kInvalidValue = 1;                // cudaErrorInvalidValue
constexpr int kInvalidDevice = 101;             // cudaErrorInvalidDevice
constexpr int kMapBufferObjectFailed = 205;      // cudaErrorMapBufferObjectFailed
constexpr int kPeerAccessUnsupported = 217;      // cudaErrorPeerAccessUnsupported
constexpr int kInvalidResourceHandle = 400;      // cudaErrorInvalidResourceHandle
constexpr int kDeviceUninitialized = 201;        // cudaErrorDeviceUninitialized
constexpr int kPeerAccessNotEnabled = 705;       // cudaErrorPeerAccessNotEnabled

// ── 「一侧」的完整符号集 ───────────────────────────────────────────────────
//
// 「官方那侧」= 改名副本；「我们那侧」= 本项目的产物。
struct Side {
  const char* name = "";
  IpcGetMemHandleFn ipc_get_mem_handle = nullptr;
  IpcOpenMemHandleFn ipc_open_mem_handle = nullptr;
  IpcCloseMemHandleFn ipc_close_mem_handle = nullptr;
  IpcGetEventHandleFn ipc_get_event_handle = nullptr;
  IpcOpenEventHandleFn ipc_open_event_handle = nullptr;
  CanAccessPeerFn can_access_peer = nullptr;
  EnablePeerAccessFn enable_peer_access = nullptr;
  DisablePeerAccessFn disable_peer_access = nullptr;
  GetP2PAttributeFn get_p2p_attribute = nullptr;
  GetP2PAtomicCapsFn get_p2p_atomic_caps = nullptr;
  // 辅助（只从官方那份取）。
  MallocFn malloc_fn = nullptr;
  FreeFn free_fn = nullptr;
  EventCreateWithFlagsFn event_create = nullptr;
  EventDestroyFn event_destroy = nullptr;
  bool ok = false;
};

Side LoadOfficial() {
  Side s;
  s.name = "官方";
  s.ipc_get_mem_handle = OfficialSymbol<IpcGetMemHandleFn>("cudaIpcGetMemHandle");
  s.ipc_open_mem_handle = OfficialSymbol<IpcOpenMemHandleFn>("cudaIpcOpenMemHandle");
  s.ipc_close_mem_handle = OfficialSymbol<IpcCloseMemHandleFn>("cudaIpcCloseMemHandle");
  s.ipc_get_event_handle = OfficialSymbol<IpcGetEventHandleFn>("cudaIpcGetEventHandle");
  s.ipc_open_event_handle = OfficialSymbol<IpcOpenEventHandleFn>("cudaIpcOpenEventHandle");
  s.can_access_peer = OfficialSymbol<CanAccessPeerFn>("cudaDeviceCanAccessPeer");
  s.enable_peer_access = OfficialSymbol<EnablePeerAccessFn>("cudaDeviceEnablePeerAccess");
  s.disable_peer_access = OfficialSymbol<DisablePeerAccessFn>("cudaDeviceDisablePeerAccess");
  s.get_p2p_attribute = OfficialSymbol<GetP2PAttributeFn>("cudaDeviceGetP2PAttribute");
  s.get_p2p_atomic_caps = OfficialSymbol<GetP2PAtomicCapsFn>("cudaDeviceGetP2PAtomicCapabilities");
  s.malloc_fn = OfficialSymbol<MallocFn>("cudaMalloc");
  s.free_fn = OfficialSymbol<FreeFn>("cudaFree");
  s.event_create = OfficialSymbol<EventCreateWithFlagsFn>("cudaEventCreateWithFlags");
  s.event_destroy = OfficialSymbol<EventDestroyFn>("cudaEventDestroy");
  s.ok = s.ipc_get_mem_handle && s.ipc_open_mem_handle && s.ipc_close_mem_handle &&
         s.ipc_get_event_handle && s.ipc_open_event_handle && s.can_access_peer &&
         s.enable_peer_access && s.disable_peer_access && s.get_p2p_attribute &&
         s.get_p2p_atomic_caps && s.malloc_fn && s.free_fn && s.event_create && s.event_destroy;
  return s;
}

Side LoadOurs() {
  Side s;
  s.name = "我们";
  s.ipc_get_mem_handle = ProductSymbol<IpcGetMemHandleFn>("cudaIpcGetMemHandle");
  s.ipc_open_mem_handle = ProductSymbol<IpcOpenMemHandleFn>("cudaIpcOpenMemHandle");
  s.ipc_close_mem_handle = ProductSymbol<IpcCloseMemHandleFn>("cudaIpcCloseMemHandle");
  s.ipc_get_event_handle = ProductSymbol<IpcGetEventHandleFn>("cudaIpcGetEventHandle");
  s.ipc_open_event_handle = ProductSymbol<IpcOpenEventHandleFn>("cudaIpcOpenEventHandle");
  s.can_access_peer = ProductSymbol<CanAccessPeerFn>("cudaDeviceCanAccessPeer");
  s.enable_peer_access = ProductSymbol<EnablePeerAccessFn>("cudaDeviceEnablePeerAccess");
  s.disable_peer_access = ProductSymbol<DisablePeerAccessFn>("cudaDeviceDisablePeerAccess");
  s.get_p2p_attribute = ProductSymbol<GetP2PAttributeFn>("cudaDeviceGetP2PAttribute");
  s.get_p2p_atomic_caps = ProductSymbol<GetP2PAtomicCapsFn>("cudaDeviceGetP2PAtomicCapabilities");
  s.ok = s.ipc_get_mem_handle && s.ipc_open_mem_handle && s.ipc_close_mem_handle &&
         s.ipc_get_event_handle && s.ipc_open_event_handle && s.can_access_peer &&
         s.enable_peer_access && s.disable_peer_access && s.get_p2p_attribute &&
         s.get_p2p_atomic_caps;
  return s;
}

// 官方 runtime 侧准备好（建 primary context + 分配一点设备内存）。
bool EnsureOfficialRuntimeReady(const Side& official) {
  SetDeviceFn set_device = OfficialSymbol<SetDeviceFn>("cudaSetDevice");
  if (set_device == nullptr || official.malloc_fn == nullptr || official.free_fn == nullptr) {
    return false;
  }
  if (set_device(0) != cudaSuccess) {
    return false;
  }
  void* probe = nullptr;
  if (official.malloc_fn(&probe, 16) != cudaSuccess) {
    return false;
  }
  official.free_fn(probe);
  return true;
}

// 句柄是否**全零**（用来判断「出参有没有被写」）。
bool HandleIsAllZero(const cudaIpcMemHandle_t& h) {
  const unsigned char* bytes = reinterpret_cast<const unsigned char*>(&h);
  for (size_t i = 0; i < sizeof(h); ++i) {
    if (bytes[i] != 0) {
      return false;
    }
  }
  return true;
}

bool HandleIsAllZero(const cudaIpcEventHandle_t& h) {
  const unsigned char* bytes = reinterpret_cast<const unsigned char*>(&h);
  for (size_t i = 0; i < sizeof(h); ++i) {
    if (bytes[i] != 0) {
      return false;
    }
  }
  return true;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 产物级：这 10 个符号必须是【强定义】（T），不是弱桩（W）
// ════════════════════════════════════════════════════════════════════════════

TEST(IpcP2p, ProductExportsTenStrongDefinitions) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  for (const char* symbol : kTenSymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == opencuda::cublas_test::SymbolBinding::kGlobal);
  }
}

// ── 产物**不得**在链接期引用驱动 API ───────────────────────────────────────
//
// 判据：产物的 .dynsym 里**不能**出现任何 cuIpc* / cuDevice* / cuCtx* / cuInit
// 的条目（既不能定义，也不能是未定义引用）→ 驱动符号必须走 dlsym。
TEST(IpcP2p, ProductHasNoLinkTimeDriverDependency) {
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

// ════════════════════════════════════════════════════════════════════════════
// 观测钩子：证明走的是本地路径（驱动 API 直通）而不是转发
// ════════════════════════════════════════════════════════════════════════════

TEST(IpcP2p, LocalImplementationIsUsed) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备（转发链路跑不起来）");
  }

  LocalCountFn count = ProductSymbol<LocalCountFn>("opencuda_cudart_ipc_p2p_local_count");
  ASSERT_TRUE(count != nullptr);

  CanAccessPeerFn ours = ProductSymbol<CanAccessPeerFn>("cudaDeviceCanAccessPeer");
  ASSERT_TRUE(ours != nullptr);

  const unsigned long long before = count();
  // 官方实测：对 (0, 0) 返回 0、canAccessPeer=0（自己不能 P2P 自己）。
  int value = -777;
  ours(&value, 0, 0);
  const unsigned long long after = count();
  EXPECT_EQ(after, before + 1);
}

// ════════════════════════════════════════════════════════════════════════════
// IPC 族：返回值与官方**逐项一致**
// ════════════════════════════════════════════════════════════════════════════

TEST(IpcP2p, IpcReturnCodesMatchOfficialExactly) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok);
  ASSERT_TRUE(ours.ok);

  // 归属反查：确认「官方那侧」拿到的确实是改名副本里的符号。
  EXPECT_TRUE(OwnerPathOf(reinterpret_cast<const void*>(official.ipc_get_mem_handle))
                  .find("libcudart") != std::string::npos);

  void* device_ptr = nullptr;
  ASSERT_TRUE(official.malloc_fn(&device_ptr, 4096) == cudaSuccess);

  // ── cudaIpcGetMemHandle ──────────────────────────────────────────────────
  //  devPtr = NULL → 1，句柄**不被写**
  {
    cudaIpcMemHandle_t h;
    std::memset(&h, 0xAB, sizeof(h));
    EXPECT_EQ(static_cast<int>(official.ipc_get_mem_handle(&h, nullptr)), kInvalidValue);
    EXPECT_TRUE(!HandleIsAllZero(h));

    cudaIpcMemHandle_t h2;
    std::memset(&h2, 0xAB, sizeof(h2));
    EXPECT_EQ(static_cast<int>(ours.ipc_get_mem_handle(&h2, nullptr)), kInvalidValue);
    EXPECT_TRUE(!HandleIsAllZero(h2));
  }
  //  devPtr = 主机指针 → 1（不是设备地址）
  {
    void* host = std::malloc(4096);
    cudaIpcMemHandle_t h;
    std::memset(&h, 0xAB, sizeof(h));
    EXPECT_EQ(static_cast<int>(official.ipc_get_mem_handle(&h, host)), kInvalidValue);

    cudaIpcMemHandle_t h2;
    std::memset(&h2, 0xAB, sizeof(h2));
    EXPECT_EQ(static_cast<int>(ours.ipc_get_mem_handle(&h2, host)), kInvalidValue);
    std::free(host);
  }
  //  devPtr = 未分配的设备地址 → 1
  {
    cudaIpcMemHandle_t h;
    std::memset(&h, 0xAB, sizeof(h));
    EXPECT_EQ(static_cast<int>(official.ipc_get_mem_handle(&h, reinterpret_cast<void*>(0x1000000))),
              kInvalidValue);

    cudaIpcMemHandle_t h2;
    std::memset(&h2, 0xAB, sizeof(h2));
    EXPECT_EQ(static_cast<int>(ours.ipc_get_mem_handle(&h2, reinterpret_cast<void*>(0x1000000))),
              kInvalidValue);
  }
  //  devPtr = 合法设备地址 → 0，句柄被写；**两侧的句柄内容逐字节相同**
  {
    cudaIpcMemHandle_t h_official;
    std::memset(&h_official, 0xAB, sizeof(h_official));
    EXPECT_EQ(static_cast<int>(official.ipc_get_mem_handle(&h_official, device_ptr)), kSuccess);
    EXPECT_TRUE(!HandleIsAllZero(h_official));

    cudaIpcMemHandle_t h_ours;
    std::memset(&h_ours, 0xAB, sizeof(h_ours));
    EXPECT_EQ(static_cast<int>(ours.ipc_get_mem_handle(&h_ours, device_ptr)), kSuccess);
    EXPECT_TRUE(!HandleIsAllZero(h_ours));

    // ⚠ 同进程内、对**同一分配**产出的句柄是**逐字节相同**的
    //   （runtime 与驱动走的是同一次驱动调用）。
    EXPECT_TRUE(std::memcmp(&h_official, &h_ours, sizeof(h_official)) == 0);
  }
  //  devPtr = 基址 + 256 → 0，且句柄与**基址**的句柄相同
  {
    cudaIpcMemHandle_t h_base;
    std::memset(&h_base, 0xAB, sizeof(h_base));
    EXPECT_EQ(static_cast<int>(official.ipc_get_mem_handle(&h_base, device_ptr)), kSuccess);
    cudaIpcMemHandle_t h_offset;
    std::memset(&h_offset, 0xAB, sizeof(h_offset));
    EXPECT_EQ(static_cast<int>(official.ipc_get_mem_handle(&h_offset,
                                                           static_cast<char*>(device_ptr) + 256)),
              kSuccess);
    EXPECT_TRUE(std::memcmp(&h_base, &h_offset, sizeof(h_base)) == 0);
  }

  // ── cudaIpcOpenMemHandle ────────────────────────────────────────────────
  //  全零句柄 → 1，出参**不被写**
  {
    cudaIpcMemHandle_t zero;
    std::memset(&zero, 0, sizeof(zero));
    void* out_official = reinterpret_cast<void*>(0x1234);
    EXPECT_EQ(static_cast<int>(official.ipc_open_mem_handle(&out_official, zero, 0)), kInvalidValue);
    EXPECT_TRUE(out_official == reinterpret_cast<void*>(0x1234));

    void* out_ours = reinterpret_cast<void*>(0x1234);
    EXPECT_EQ(static_cast<int>(ours.ipc_open_mem_handle(&out_ours, zero, 0)), kInvalidValue);
    EXPECT_TRUE(out_ours == reinterpret_cast<void*>(0x1234));
  }
  //  全零句柄 + flags=1 → 1，出参不被写
  {
    cudaIpcMemHandle_t zero;
    std::memset(&zero, 0, sizeof(zero));
    void* out_official = reinterpret_cast<void*>(0x1234);
    EXPECT_EQ(static_cast<int>(official.ipc_open_mem_handle(&out_official, zero, 1)), kInvalidValue);
    EXPECT_TRUE(out_official == reinterpret_cast<void*>(0x1234));

    void* out_ours = reinterpret_cast<void*>(0x1234);
    EXPECT_EQ(static_cast<int>(ours.ipc_open_mem_handle(&out_ours, zero, 1)), kInvalidValue);
    EXPECT_TRUE(out_ours == reinterpret_cast<void*>(0x1234));
  }
  //  出参为 NULL → 1
  {
    cudaIpcMemHandle_t h;
    std::memset(&h, 0, sizeof(h));
    EXPECT_EQ(static_cast<int>(official.ipc_open_mem_handle(nullptr, h, 0)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(ours.ipc_open_mem_handle(nullptr, h, 0)), kInvalidValue);
  }
  //  本进程自己的句柄：flags=0 → 1；flags=1 → 201；flags=2 → 1；flags=~0 → 201
  {
    cudaIpcMemHandle_t own;
    std::memset(&own, 0xAB, sizeof(own));
    EXPECT_EQ(static_cast<int>(official.ipc_get_mem_handle(&own, device_ptr)), kSuccess);

    const unsigned int flags[] = {0u, 1u, 2u, 0xFFFFFFFFu};
    const int expect[] = {kInvalidValue, kDeviceUninitialized, kInvalidValue, kDeviceUninitialized};
    for (size_t i = 0; i < sizeof(flags) / sizeof(flags[0]); ++i) {
      void* out_official = reinterpret_cast<void*>(0x1234);
      const int rc_official =
          static_cast<int>(official.ipc_open_mem_handle(&out_official, own, flags[i]));
      void* out_ours = reinterpret_cast<void*>(0x1234);
      const int rc_ours = static_cast<int>(ours.ipc_open_mem_handle(&out_ours, own, flags[i]));
      EXPECT_EQ(rc_official, expect[i]);
      EXPECT_EQ(rc_ours, expect[i]);
      // 失败时出参保持原值
      EXPECT_TRUE(out_official == reinterpret_cast<void*>(0x1234));
      EXPECT_TRUE(out_ours == reinterpret_cast<void*>(0x1234));
    }
  }

  // ── cudaIpcCloseMemHandle ───────────────────────────────────────────────
  //  NULL → 1；没开过的设备指针 → 1；主机指针 → 1
  {
    EXPECT_EQ(static_cast<int>(official.ipc_close_mem_handle(nullptr)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(ours.ipc_close_mem_handle(nullptr)), kInvalidValue);

    EXPECT_EQ(static_cast<int>(official.ipc_close_mem_handle(device_ptr)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(ours.ipc_close_mem_handle(device_ptr)), kInvalidValue);

    void* host = std::malloc(4096);
    EXPECT_EQ(static_cast<int>(official.ipc_close_mem_handle(host)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(ours.ipc_close_mem_handle(host)), kInvalidValue);
    std::free(host);
  }

  // ── cudaIpcGetEventHandle ──────────────────────────────────────────────
  //  event = NULL → 1，句柄不被写
  {
    cudaIpcEventHandle_t h;
    std::memset(&h, 0xAB, sizeof(h));
    EXPECT_EQ(static_cast<int>(official.ipc_get_event_handle(&h, nullptr)), kInvalidValue);
    EXPECT_TRUE(!HandleIsAllZero(h));

    cudaIpcEventHandle_t h2;
    std::memset(&h2, 0xAB, sizeof(h2));
    EXPECT_EQ(static_cast<int>(ours.ipc_get_event_handle(&h2, nullptr)), kInvalidValue);
    EXPECT_TRUE(!HandleIsAllZero(h2));
  }
  //  非 IPC 事件（没带 cudaEventInterprocess）→ 400，句柄不被写
  {
    cudaEvent_t plain = nullptr;
    ASSERT_TRUE(official.event_create(&plain, 0) == cudaSuccess);
    cudaIpcEventHandle_t h;
    std::memset(&h, 0xAB, sizeof(h));
    EXPECT_EQ(static_cast<int>(official.ipc_get_event_handle(&h, plain)), kInvalidResourceHandle);
    EXPECT_TRUE(!HandleIsAllZero(h));

    cudaIpcEventHandle_t h2;
    std::memset(&h2, 0xAB, sizeof(h2));
    EXPECT_EQ(static_cast<int>(ours.ipc_get_event_handle(&h2, plain)), kInvalidResourceHandle);
    EXPECT_TRUE(!HandleIsAllZero(h2));
    official.event_destroy(plain);
  }
  //  合法 IPC 事件 → 0，句柄被写；两侧内容逐字节相同
  {
    cudaEvent_t ipc_event = nullptr;
    ASSERT_TRUE(official.event_create(&ipc_event, cudaEventDisableTiming | cudaEventInterprocess) ==
                cudaSuccess);
    cudaIpcEventHandle_t h_official;
    std::memset(&h_official, 0xAB, sizeof(h_official));
    EXPECT_EQ(static_cast<int>(official.ipc_get_event_handle(&h_official, ipc_event)), kSuccess);
    EXPECT_TRUE(!HandleIsAllZero(h_official));

    cudaIpcEventHandle_t h_ours;
    std::memset(&h_ours, 0xAB, sizeof(h_ours));
    EXPECT_EQ(static_cast<int>(ours.ipc_get_event_handle(&h_ours, ipc_event)), kSuccess);
    EXPECT_TRUE(!HandleIsAllZero(h_ours));
    EXPECT_TRUE(std::memcmp(&h_official, &h_ours, sizeof(h_official)) == 0);

    // ── cudaIpcOpenEventHandle ───────────────────────────────────────────
    //  全零句柄 → 205，出参不被写
    {
      cudaIpcEventHandle_t zero;
      std::memset(&zero, 0, sizeof(zero));
      cudaEvent_t out_official = reinterpret_cast<cudaEvent_t>(0x1234);
      EXPECT_EQ(static_cast<int>(official.ipc_open_event_handle(&out_official, zero)),
                kMapBufferObjectFailed);
      EXPECT_TRUE(out_official == reinterpret_cast<cudaEvent_t>(0x1234));

      cudaEvent_t out_ours = reinterpret_cast<cudaEvent_t>(0x1234);
      EXPECT_EQ(static_cast<int>(ours.ipc_open_event_handle(&out_ours, zero)),
                kMapBufferObjectFailed);
      EXPECT_TRUE(out_ours == reinterpret_cast<cudaEvent_t>(0x1234));
    }
    //  出参为 NULL → 1
    {
      EXPECT_EQ(static_cast<int>(official.ipc_open_event_handle(nullptr, h_official)), kInvalidValue);
      EXPECT_EQ(static_cast<int>(ours.ipc_open_event_handle(nullptr, h_official)), kInvalidValue);
    }
    //  本进程自己的 IPC 句柄 → 201，出参不被写
    {
      cudaEvent_t out_official = reinterpret_cast<cudaEvent_t>(0x1234);
      EXPECT_EQ(static_cast<int>(official.ipc_open_event_handle(&out_official, h_official)),
                kDeviceUninitialized);
      EXPECT_TRUE(out_official == reinterpret_cast<cudaEvent_t>(0x1234));

      cudaEvent_t out_ours = reinterpret_cast<cudaEvent_t>(0x1234);
      EXPECT_EQ(static_cast<int>(ours.ipc_open_event_handle(&out_ours, h_official)),
                kDeviceUninitialized);
      EXPECT_TRUE(out_ours == reinterpret_cast<cudaEvent_t>(0x1234));
    }
    official.event_destroy(ipc_event);
  }

  official.free_fn(device_ptr);
}

// ── 官方会**段错误**的两条路径：我们**不崩**，返回 1 ────────────────────────
//
// ⚠ 这两条**只测我们那侧**（官方那侧一调就崩 → 整个测试进程都没了）。
//    差分测试若覆盖它们，期望值应写「官方崩 / 我们返回 1」。
TEST(IpcP2p, NullOutParamsReturnErrorInsteadOfCrashing) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok);
  ASSERT_TRUE(ours.ok);
  if (!EnsureOfficialRuntimeReady(official)) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  void* device_ptr = nullptr;
  ASSERT_TRUE(official.malloc_fn(&device_ptr, 4096) == cudaSuccess);

  //  cudaIpcGetMemHandle(NULL, 合法设备地址) → 官方段错误；我们返回 1
  EXPECT_EQ(static_cast<int>(ours.ipc_get_mem_handle(nullptr, device_ptr)), kInvalidValue);

  //  cudaIpcGetEventHandle(NULL, 合法 IPC 事件) → 官方段错误；我们返回 1
  cudaEvent_t ipc_event = nullptr;
  ASSERT_TRUE(official.event_create(&ipc_event, cudaEventDisableTiming | cudaEventInterprocess) ==
              cudaSuccess);
  EXPECT_EQ(static_cast<int>(ours.ipc_get_event_handle(nullptr, ipc_event)), kInvalidValue);
  official.event_destroy(ipc_event);

  official.free_fn(device_ptr);
}

// ════════════════════════════════════════════════════════════════════════════
// P2P 族：返回值与官方**逐项一致**
// ════════════════════════════════════════════════════════════════════════════

TEST(IpcP2p, P2pReturnCodesMatchOfficialExactly) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok);
  ASSERT_TRUE(ours.ok);
  if (!EnsureOfficialRuntimeReady(official)) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  // ── cudaDeviceCanAccessPeer ─────────────────────────────────────────────
  //  (0,0) → 0，值 = 0（自己不能 P2P 自己）
  {
    int v_official = -777;
    EXPECT_EQ(static_cast<int>(official.can_access_peer(&v_official, 0, 0)), kSuccess);
    EXPECT_EQ(v_official, 0);

    int v_ours = -777;
    EXPECT_EQ(static_cast<int>(ours.can_access_peer(&v_ours, 0, 0)), kSuccess);
    EXPECT_EQ(v_ours, v_official);
  }
  //  设备号非法 → 101，出参**不被写**
  {
    const int pairs[][2] = {{0, 1}, {1, 0}, {-1, 0}};
    for (size_t i = 0; i < sizeof(pairs) / sizeof(pairs[0]); ++i) {
      int v_official = -777;
      EXPECT_EQ(static_cast<int>(official.can_access_peer(&v_official, pairs[i][0], pairs[i][1])),
                kInvalidDevice);
      EXPECT_EQ(v_official, -777);

      int v_ours = -777;
      EXPECT_EQ(static_cast<int>(ours.can_access_peer(&v_ours, pairs[i][0], pairs[i][1])),
                kInvalidDevice);
      EXPECT_EQ(v_ours, -777);
    }
  }
  //  出参为 NULL：设备合法 → 1；设备非法 → **101**（官方是**先**判设备）
  {
    EXPECT_EQ(static_cast<int>(official.can_access_peer(nullptr, 0, 0)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(ours.can_access_peer(nullptr, 0, 0)), kInvalidValue);

    // ⚠ 官方实测：这里返回 101（设备校验**先于**出参校验）→ 我们必须一致。
    EXPECT_EQ(static_cast<int>(official.can_access_peer(nullptr, 0, 1)), kInvalidDevice);
    EXPECT_EQ(static_cast<int>(ours.can_access_peer(nullptr, 0, 1)), kInvalidDevice);
  }

  // ── cudaDeviceEnablePeerAccess ──────────────────────────────────────────
  //  单卡机上 peer=自己 → 217（cudaErrorPeerAccessUnsupported）
  {
    EXPECT_EQ(static_cast<int>(official.enable_peer_access(0, 0)), kPeerAccessUnsupported);
    EXPECT_EQ(static_cast<int>(ours.enable_peer_access(0, 0)), kPeerAccessUnsupported);
  }
  //  设备号非法 → 101（**先于** flags 校验）
  {
    EXPECT_EQ(static_cast<int>(official.enable_peer_access(1, 0)), kInvalidDevice);
    EXPECT_EQ(static_cast<int>(ours.enable_peer_access(1, 0)), kInvalidDevice);

    EXPECT_EQ(static_cast<int>(official.enable_peer_access(-1, 0)), kInvalidDevice);
    EXPECT_EQ(static_cast<int>(ours.enable_peer_access(-1, 0)), kInvalidDevice);

    // ⚠ 官方实测：(1,1) → 101 而不是 1 → **设备校验先于 flags 校验**。
    EXPECT_EQ(static_cast<int>(official.enable_peer_access(1, 1)), kInvalidDevice);
    EXPECT_EQ(static_cast<int>(ours.enable_peer_access(1, 1)), kInvalidDevice);
  }
  //  flags != 0（设备合法）→ 1
  {
    const unsigned int flags[] = {1u, 2u, 0xFFFFFFFFu};
    for (size_t i = 0; i < sizeof(flags) / sizeof(flags[0]); ++i) {
      EXPECT_EQ(static_cast<int>(official.enable_peer_access(0, flags[i])), kInvalidValue);
      EXPECT_EQ(static_cast<int>(ours.enable_peer_access(0, flags[i])), kInvalidValue);
    }
  }

  // ── cudaDeviceDisablePeerAccess ─────────────────────────────────────────
  //  (0) → 705（没启用过）；设备号非法 → 101
  {
    EXPECT_EQ(static_cast<int>(official.disable_peer_access(0)), kPeerAccessNotEnabled);
    EXPECT_EQ(static_cast<int>(ours.disable_peer_access(0)), kPeerAccessNotEnabled);

    EXPECT_EQ(static_cast<int>(official.disable_peer_access(1)), kInvalidDevice);
    EXPECT_EQ(static_cast<int>(ours.disable_peer_access(1)), kInvalidDevice);

    EXPECT_EQ(static_cast<int>(official.disable_peer_access(-1)), kInvalidDevice);
    EXPECT_EQ(static_cast<int>(ours.disable_peer_access(-1)), kInvalidDevice);
  }

  // ── cudaDeviceGetP2PAttribute ──────────────────────────────────────────
  //  src == dst（单卡机上就是同一张卡）→ 101，出参不被写
  {
    for (int attr = 0; attr <= 7; ++attr) {
      int v_official = -777;
      EXPECT_EQ(static_cast<int>(official.get_p2p_attribute(
                    &v_official, static_cast<enum cudaDeviceP2PAttr>(attr), 0, 0)),
                kInvalidDevice);
      EXPECT_EQ(v_official, -777);

      int v_ours = -777;
      EXPECT_EQ(static_cast<int>(ours.get_p2p_attribute(
                    &v_ours, static_cast<enum cudaDeviceP2PAttr>(attr), 0, 0)),
                kInvalidDevice);
      EXPECT_EQ(v_ours, -777);
    }
  }
  //  dst 非法 → 101，出参不被写
  {
    int v_official = -777;
    EXPECT_EQ(static_cast<int>(official.get_p2p_attribute(&v_official,
                                                         cudaDevP2PAttrPerformanceRank, 0, 1)),
              kInvalidDevice);
    EXPECT_EQ(v_official, -777);

    int v_ours = -777;
    EXPECT_EQ(static_cast<int>(ours.get_p2p_attribute(&v_ours, cudaDevP2PAttrPerformanceRank, 0, 1)),
              kInvalidDevice);
    EXPECT_EQ(v_ours, -777);
  }
  //  出参为 NULL → 1
  {
    EXPECT_EQ(static_cast<int>(official.get_p2p_attribute(nullptr, cudaDevP2PAttrPerformanceRank, 0, 0)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(ours.get_p2p_attribute(nullptr, cudaDevP2PAttrPerformanceRank, 0, 0)),
              kInvalidValue);
  }

  // ── cudaDeviceGetP2PAtomicCapabilities ──────────────────────────────────
  //  src == dst → 101，出参不被写（**所有** op 都一样）
  {
    const enum cudaAtomicOperation ops[] = {
        cudaAtomicOperationIntegerAdd, cudaAtomicOperationIntegerMin,
        cudaAtomicOperationIntegerMax, cudaAtomicOperationIntegerIncrement,
        cudaAtomicOperationIntegerDecrement, cudaAtomicOperationAnd,
        cudaAtomicOperationOr, cudaAtomicOperationXOR, cudaAtomicOperationExchange,
        cudaAtomicOperationCAS, cudaAtomicOperationFloatAdd, cudaAtomicOperationFloatMin,
        cudaAtomicOperationFloatMax};
    for (size_t i = 0; i < sizeof(ops) / sizeof(ops[0]); ++i) {
      unsigned int caps_official = 0xDEADBEEF;
      EXPECT_EQ(static_cast<int>(
                    official.get_p2p_atomic_caps(&caps_official, &ops[i], 1, 0, 0)),
                kInvalidDevice);
      EXPECT_EQ(caps_official, 0xDEADBEEFu);

      unsigned int caps_ours = 0xDEADBEEF;
      EXPECT_EQ(static_cast<int>(ours.get_p2p_atomic_caps(&caps_ours, &ops[i], 1, 0, 0)),
                kInvalidDevice);
      EXPECT_EQ(caps_ours, 0xDEADBEEFu);
    }
  }
  //  出参为 NULL / 数组为 NULL / count = 0 → 1
  {
    const enum cudaAtomicOperation op = cudaAtomicOperationIntegerAdd;
    unsigned int caps = 0xDEADBEEF;
    EXPECT_EQ(static_cast<int>(official.get_p2p_atomic_caps(nullptr, &op, 1, 0, 0)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(ours.get_p2p_atomic_caps(nullptr, &op, 1, 0, 0)), kInvalidValue);

    EXPECT_EQ(static_cast<int>(official.get_p2p_atomic_caps(&caps, nullptr, 1, 0, 0)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(ours.get_p2p_atomic_caps(&caps, nullptr, 1, 0, 0)), kInvalidValue);

    EXPECT_EQ(static_cast<int>(official.get_p2p_atomic_caps(&caps, &op, 0, 0, 0)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(ours.get_p2p_atomic_caps(&caps, &op, 0, 0, 0)), kInvalidValue);
    EXPECT_EQ(caps, 0xDEADBEEFu);
  }
}

// ── 枚举的**逐值**映射：runtime 侧与驱动侧必须同值 ────────────────────────
//
// 这一条把「枚举翻译」从静态断言变成**运行时**可观测的等价性：
// 对每一个合法的 attr / op，两侧必须给出**完全相同**的返回码。
TEST(IpcP2p, EnumMappingsAgreeWithOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok);
  ASSERT_TRUE(ours.ok);
  if (!EnsureOfficialRuntimeReady(official)) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  // cudaDeviceP2PAttr 的 5 个合法值（1..5）逐个比对。
  for (int attr = 1; attr <= 5; ++attr) {
    int v_official = -777;
    int v_ours = -777;
    const int rc_official = static_cast<int>(official.get_p2p_attribute(
        &v_official, static_cast<enum cudaDeviceP2PAttr>(attr), 0, 0));
    const int rc_ours = static_cast<int>(
        ours.get_p2p_attribute(&v_ours, static_cast<enum cudaDeviceP2PAttr>(attr), 0, 0));
    EXPECT_EQ(rc_ours, rc_official);
    EXPECT_EQ(v_ours, v_official);
  }

  // cudaAtomicOperation 的 13 个合法值（0..12）逐个比对。
  for (int op = 0; op <= 12; ++op) {
    const enum cudaAtomicOperation operation = static_cast<enum cudaAtomicOperation>(op);
    unsigned int caps_official = 0xDEADBEEF;
    unsigned int caps_ours = 0xDEADBEEF;
    const int rc_official = static_cast<int>(
        official.get_p2p_atomic_caps(&caps_official, &operation, 1, 0, 0));
    const int rc_ours = static_cast<int>(
        ours.get_p2p_atomic_caps(&caps_ours, &operation, 1, 0, 0));
    EXPECT_EQ(rc_ours, rc_official);
    EXPECT_EQ(caps_ours, caps_official);
  }
}
