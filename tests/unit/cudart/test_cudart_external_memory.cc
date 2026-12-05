// OpenCuda · 单元测试 · libcudart「外部内存 / 外部信号量 + host 指针查询」
//
// 任务：T-m7-external-memory-host-query · SA-0052（阶段 2 批次 E4）
//
// ── 这一批在验证什么 ─────────────────────────────────────────────────────────
//
// 这一族**没有数值** → 验收判据是**行为完全一致**：
//   * 返回码**逐字相等**（含错误路径）；
//   * 出参的**写入语义**一致（哪些出参被写、哪些保持原值）。
//
// ── 验证策略：「同一进程、官方那侧 / 我们那侧、并排比对」 ────────────────────
//
// 对每一个场景：从**改名副本**（官方那份）与**产物**（我们这份）各 dlsym 一份，
// 在同一进程里对同一类输入各做一次 → 比对返回值与出参（与 test_cudart_ipc_p2p.cc
// 同一套；改名副本的理由见 cudart_test_support.h）。
//
// ── ⚠ 哪些路径**不进**本文件（AGENTS.md §9.2.1 第 3/4 条）──────────────────
//
// 实测（docs/reports/surface/SA-0052.md §三）官方会**段错误**的路径：
//   * GetMappedBuffer / GetMappedMipmappedArray / DestroyExternalMemory /
//     DestroyExternalSemaphore 收到**伪造句柄**（如 0x1）；
//   * SignalExternalSemaphoresAsync 的句柄数组含**伪造/NULL 元素**且 params 合法。
// → 本文件**不碰**这些路径（探针进程崩 = 整批结果没了）。
//   注意：signal 的「paramsArray=NULL + 句柄数组」路径**可以测**（实测官方在
//   params 校验时就返回 1，**不会**解引用句柄数组 —— 见 SA-0052.md §三）。
//
// ── 前置条件不满足就「跳过」而不是「失败」────────────────────────────────────
//
// 改名副本 / 产物没准备好 / 驱动 VMM 不可用 → SKIP（不是失败）。

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "cublaslt/cublas_test_support.h"  // QueryDynamicSymbol / SymbolBinding（通用 ELF 解析）
#include "cudart/cudart_test_support.h"
#include "test_framework.h"

namespace {

using opencuda::cudart_test::OfficialSymbol;
using opencuda::cudart_test::ProductPath;
using opencuda::cudart_test::ProductSymbol;

// ── 这 10 个符号的函数指针类型（**显式**写，不用 decltype）────────────────
//
// ⚠ 这些类型必须与官方声明**逐字一致**（.cc 里另有 static_assert 钉死 ABI）。
using ImportExternalMemoryFn = cudaError_t (*)(cudaExternalMemory_t*,
                                               const struct cudaExternalMemoryHandleDesc*);
using GetMappedBufferFn = cudaError_t (*)(void**, cudaExternalMemory_t,
                                          const struct cudaExternalMemoryBufferDesc*);
using GetMappedMipFn = cudaError_t (*)(cudaMipmappedArray_t*, cudaExternalMemory_t,
                                       const struct cudaExternalMemoryMipmappedArrayDesc*);
using DestroyExternalMemoryFn = cudaError_t (*)(cudaExternalMemory_t);
using ImportExternalSemaphoreFn = cudaError_t (*)(cudaExternalSemaphore_t*,
                                                  const struct cudaExternalSemaphoreHandleDesc*);
using SignalExternalFn = cudaError_t (*)(const cudaExternalSemaphore_t*,
                                         const struct cudaExternalSemaphoreSignalParams*,
                                         unsigned int, cudaStream_t);
using WaitExternalFn = cudaError_t (*)(const cudaExternalSemaphore_t*,
                                       const struct cudaExternalSemaphoreWaitParams*,
                                       unsigned int, cudaStream_t);
using DestroyExternalSemaphoreFn = cudaError_t (*)(cudaExternalSemaphore_t);
using HostGetDevicePointerFn = cudaError_t (*)(void**, void*, unsigned int);
using HostGetFlagsFn = cudaError_t (*)(unsigned int*, void*);

// 辅助符号（造测试输入用 —— 一律走**官方**那侧，保证两侧查的是同一块内存）。
using HostAllocFn = cudaError_t (*)(void**, size_t, unsigned int);
using HostRegisterFn = cudaError_t (*)(void*, size_t, unsigned int);
using HostUnregisterFn = cudaError_t (*)(void*);
using FreeHostFn = cudaError_t (*)(void*);
using MallocFn = cudaError_t (*)(void**, size_t);
using FreeFn = cudaError_t (*)(void*);

// 指针出参的哨兵（「没被写」的判据）。
constexpr uintptr_t kPtrSentinel = 0xDEADBEEFDEADBEEFULL;
constexpr unsigned int kUintSentinel = 0xFFFFFFFFu;

// ── 造「可导出 fd 的物理内存」（与探针同一套：cuMemCreate + export）────────
//
// 失败返回 false → 调用方 SKIP（驱动 VMM 不可用是**环境**问题，不是代码缺陷）。
struct ExportedFd {
  int fd = -1;
  size_t size = 0;
};

bool MakeExportedFd(ExportedFd* out) {
  void* libcuda = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  if (libcuda == nullptr) {
    return false;
  }
  using InitFn = CUresult (*)(unsigned);
  using PrimaryRetainFn = CUresult (*)(CUcontext*, CUdevice);
  using CtxSetCurrentFn = CUresult (*)(CUcontext);
  using GranularityFn = CUresult (*)(size_t*, const CUmemAllocationProp*,
                                     CUmemAllocationGranularity_flags);
  using MemCreateFn = CUresult (*)(CUmemGenericAllocationHandle*, size_t,
                                   const CUmemAllocationProp*, unsigned long long);
  using MemExportFn = CUresult (*)(void*, CUmemGenericAllocationHandle,
                                   CUmemAllocationHandleType, unsigned long long);
  auto init = reinterpret_cast<InitFn>(dlsym(libcuda, "cuInit"));
  auto retain = reinterpret_cast<PrimaryRetainFn>(dlsym(libcuda, "cuDevicePrimaryCtxRetain"));
  auto set_current = reinterpret_cast<CtxSetCurrentFn>(dlsym(libcuda, "cuCtxSetCurrent"));
  auto granularity =
      reinterpret_cast<GranularityFn>(dlsym(libcuda, "cuMemGetAllocationGranularity"));
  auto mem_create = reinterpret_cast<MemCreateFn>(dlsym(libcuda, "cuMemCreate"));
  auto mem_export =
      reinterpret_cast<MemExportFn>(dlsym(libcuda, "cuMemExportToShareableHandle"));
  if (!init || !retain || !set_current || !granularity || !mem_create || !mem_export) {
    return false;
  }
  if (init(0) != CUDA_SUCCESS) {
    return false;
  }
  CUcontext ctx = nullptr;
  if (retain(&ctx, 0) != CUDA_SUCCESS || ctx == nullptr) {
    return false;
  }
  if (set_current(ctx) != CUDA_SUCCESS) {
    return false;
  }
  CUmemAllocationProp prop;
  std::memset(&prop, 0, sizeof(prop));
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = 0;
  size_t gran = 0;
  if (granularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS) {
    return false;
  }
  CUmemGenericAllocationHandle mem = 0;
  if (mem_create(&mem, gran, &prop, 0) != CUDA_SUCCESS) {
    return false;
  }
  int fd = -1;
  if (mem_export(&fd, mem, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0) != CUDA_SUCCESS) {
    return false;
  }
  out->fd = fd;
  out->size = gran;
  return true;
}

// 已关闭的 fd 号（open 后立刻 close）→ 测「fd 非法」用。
int ClosedFd() {
  int fd = open("/dev/null", 0);
  if (fd < 0) {
    return -1;
  }
  close(fd);
  return fd;
}

cudaExternalMemoryHandleDesc MemDesc(int fd, size_t size,
                                     cudaExternalMemoryHandleType type =
                                         cudaExternalMemoryHandleTypeOpaqueFd) {
  cudaExternalMemoryHandleDesc d;
  std::memset(&d, 0, sizeof(d));
  d.type = type;
  d.handle.fd = fd;
  d.size = size;
  return d;
}

cudaExternalMemoryBufferDesc BufDesc(unsigned long long offset, unsigned long long size) {
  cudaExternalMemoryBufferDesc d;
  std::memset(&d, 0, sizeof(d));
  d.offset = offset;
  d.size = size;
  return d;
}

cudaExternalMemoryMipmappedArrayDesc MipDesc(unsigned int num_levels) {
  cudaExternalMemoryMipmappedArrayDesc d;
  std::memset(&d, 0, sizeof(d));
  d.formatDesc.x = 32;
  d.formatDesc.f = cudaChannelFormatKindFloat;
  d.extent.width = 64;
  d.extent.height = 64;
  d.extent.depth = 1;
  d.numLevels = num_levels;
  return d;
}

cudaExternalSemaphoreHandleDesc SemDesc(int fd,
                                        cudaExternalSemaphoreHandleType type =
                                            cudaExternalSemaphoreHandleTypeOpaqueFd) {
  cudaExternalSemaphoreHandleDesc d;
  std::memset(&d, 0, sizeof(d));
  d.type = type;
  d.handle.fd = fd;
  return d;
}

cudaExternalSemaphoreSignalParams SignalParams() {
  cudaExternalSemaphoreSignalParams sp;
  std::memset(&sp, 0, sizeof(sp));
  sp.params.fence.value = 1;
  return sp;
}

cudaExternalSemaphoreWaitParams WaitParams() {
  cudaExternalSemaphoreWaitParams wp;
  std::memset(&wp, 0, sizeof(wp));
  wp.params.fence.value = 1;
  return wp;
}

// 前置条件：两侧符号都取到了。取不到 → SKIP。
template <typename OfficialFn, typename ProductFn>
bool RequireBoth(const char* name, OfficialFn* official, ProductFn* product) {
  *official = OfficialSymbol<OfficialFn>(name);
  *product = ProductSymbol<ProductFn>(name);
  if (*official == nullptr || *product == nullptr) {
    opencuda::test::MarkSkipped(std::string(name) + " 两侧符号不可用（改名副本/产物未就绪）");
    return false;
  }
  return true;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 外部内存（4 个符号）
// ════════════════════════════════════════════════════════════════════════════

TEST(ExternalMemory, ImportMemory_InvalidDescMatchesOfficial) {
  ImportExternalMemoryFn off = nullptr, ours = nullptr;
  if (!RequireBoth("cudaImportExternalMemory", &off, &ours)) return;

  // 场景 1：type=99（非法枚举）+ fd=-1 → 实测官方 1。
  {
    cudaExternalMemoryHandleDesc d =
        MemDesc(-1, 4096, static_cast<cudaExternalMemoryHandleType>(99));
    cudaExternalMemory_t e1 = nullptr, e2 = nullptr;
    EXPECT_EQ(static_cast<int>(off(&e1, &d)), static_cast<int>(ours(&e2, &d)));
    EXPECT_EQ(static_cast<int>(ours(&e2, &d)), 1);
  }
  // 场景 2：type=0 → 实测官方 1。
  {
    cudaExternalMemoryHandleDesc d =
        MemDesc(-1, 4096, static_cast<cudaExternalMemoryHandleType>(0));
    cudaExternalMemory_t e1 = nullptr, e2 = nullptr;
    EXPECT_EQ(static_cast<int>(off(&e1, &d)), static_cast<int>(ours(&e2, &d)));
    EXPECT_EQ(static_cast<int>(ours(&e2, &d)), 1);
  }
  // 场景 3：出参 NULL + desc 全非法（两个参数同时非法）→ 实测官方 1。
  {
    cudaExternalMemoryHandleDesc d =
        MemDesc(-1, 0, static_cast<cudaExternalMemoryHandleType>(99));
    EXPECT_EQ(static_cast<int>(off(nullptr, &d)), static_cast<int>(ours(nullptr, &d)));
    EXPECT_EQ(static_cast<int>(ours(nullptr, &d)), 1);
  }
}

TEST(ExternalMemory, ImportMemory_ValidFdMatchesOfficial) {
  ImportExternalMemoryFn off = nullptr, ours = nullptr;
  if (!RequireBoth("cudaImportExternalMemory", &off, &ours)) return;

  // 造两个**独立**的可导出 fd（fd 所有权在成功导入时转移；虽然本机导入
  // 必失败，仍各用各的，避免共享状态）。驱动 VMM 不可用 → SKIP。
  ExportedFd fd1;
  ExportedFd fd2;
  if (!MakeExportedFd(&fd1) || !MakeExportedFd(&fd2)) {
    opencuda::test::MarkSkipped("驱动 VMM / POSIX fd 导出不可用");
    return;
  }
  // 实测（SA-0052.md §一【A】）：本机（WSL）官方 import 对合法 fd 一律 801；
  // 我们这一侧是**显式转发** → 必然与官方逐字一致。本用例同时证明转发链路通。
  cudaExternalMemory_t e1 = nullptr, e2 = nullptr;
  cudaExternalMemoryHandleDesc d1 = MemDesc(fd1.fd, fd1.size);
  cudaExternalMemoryHandleDesc d2 = MemDesc(fd2.fd, fd2.size);
  const int r_off = static_cast<int>(off(&e1, &d1));
  const int r_ours = static_cast<int>(ours(&e2, &d2));
  EXPECT_EQ(r_ours, r_off);
  // 本机期望 801（cudaErrorNotSupported）；若未来驱动支持了，两侧仍应相等。
  EXPECT_TRUE(r_off == 801 || r_off == 0);
}

TEST(ExternalMemory, GetMappedBuffer_NullPathsMatchOfficial) {
  GetMappedBufferFn off = nullptr, ours = nullptr;
  if (!RequireBoth("cudaExternalMemoryGetMappedBuffer", &off, &ours)) return;

  // 场景 1：NULL extMem + 合法 desc → 实测官方 1、出参不写；驱动 1、不写。
  {
    cudaExternalMemoryBufferDesc bd = BufDesc(0, 64);
    void* o1 = reinterpret_cast<void*>(kPtrSentinel);
    void* o2 = reinterpret_cast<void*>(kPtrSentinel);
    const int r1 = static_cast<int>(off(&o1, nullptr, &bd));
    const int r2 = static_cast<int>(ours(&o2, nullptr, &bd));
    EXPECT_EQ(r2, r1);
    EXPECT_EQ(r2, 1);
    // 出参写入语义一致（本机实测：两侧都不写）。
    EXPECT_EQ(reinterpret_cast<uintptr_t>(o2) != kPtrSentinel,
              reinterpret_cast<uintptr_t>(o1) != kPtrSentinel);
  }
  // 场景 2：出参 NULL + NULL extMem（两个同时非法）→ 实测官方 1。
  {
    cudaExternalMemoryBufferDesc bd = BufDesc(0, 64);
    EXPECT_EQ(static_cast<int>(off(nullptr, nullptr, &bd)),
              static_cast<int>(ours(nullptr, nullptr, &bd)));
    EXPECT_EQ(static_cast<int>(ours(nullptr, nullptr, &bd)), 1);
  }
  // 场景 3：NULL desc → 实测官方 1（不崩）、驱动 1。
  {
    void* o1 = reinterpret_cast<void*>(kPtrSentinel);
    void* o2 = reinterpret_cast<void*>(kPtrSentinel);
    EXPECT_EQ(static_cast<int>(off(&o1, nullptr, nullptr)),
              static_cast<int>(ours(&o2, nullptr, nullptr)));
    EXPECT_EQ(static_cast<int>(ours(&o2, nullptr, nullptr)), 1);
  }
}

TEST(ExternalMemory, GetMappedMipmappedArray_NullPathsMatchOfficial) {
  GetMappedMipFn off = nullptr, ours = nullptr;
  if (!RequireBoth("cudaExternalMemoryGetMappedMipmappedArray", &off, &ours)) return;

  // 场景 1：NULL extMem + 合法 desc → 实测官方 1、出参不写；驱动 1、不写。
  {
    cudaExternalMemoryMipmappedArrayDesc md = MipDesc(1);
    cudaMipmappedArray_t o1 = reinterpret_cast<cudaMipmappedArray_t>(kPtrSentinel);
    cudaMipmappedArray_t o2 = reinterpret_cast<cudaMipmappedArray_t>(kPtrSentinel);
    const int r1 = static_cast<int>(off(&o1, nullptr, &md));
    const int r2 = static_cast<int>(ours(&o2, nullptr, &md));
    EXPECT_EQ(r2, r1);
    EXPECT_EQ(r2, 1);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(o2) != kPtrSentinel,
              reinterpret_cast<uintptr_t>(o1) != kPtrSentinel);
  }
  // 场景 2：出参 NULL + NULL extMem → 实测官方 1。
  {
    cudaExternalMemoryMipmappedArrayDesc md = MipDesc(1);
    EXPECT_EQ(static_cast<int>(off(nullptr, nullptr, &md)),
              static_cast<int>(ours(nullptr, nullptr, &md)));
    EXPECT_EQ(static_cast<int>(ours(nullptr, nullptr, &md)), 1);
  }
  // 场景 3：NULL desc → 实测官方 1（不崩）、驱动 1。
  {
    cudaMipmappedArray_t o1 = reinterpret_cast<cudaMipmappedArray_t>(kPtrSentinel);
    EXPECT_EQ(static_cast<int>(off(&o1, nullptr, nullptr)),
              static_cast<int>(ours(nullptr, nullptr, nullptr)));
    EXPECT_EQ(static_cast<int>(ours(nullptr, nullptr, nullptr)), 1);
  }
}

TEST(ExternalMemory, DestroyExternalMemory_NullMatchesOfficial) {
  DestroyExternalMemoryFn off = nullptr, ours = nullptr;
  if (!RequireBoth("cudaDestroyExternalMemory", &off, &ours)) return;
  // 实测：NULL → 官方 1；驱动 1。（伪造句柄路径官方段错误 → 不进本文件。）
  EXPECT_EQ(static_cast<int>(off(nullptr)), static_cast<int>(ours(nullptr)));
  EXPECT_EQ(static_cast<int>(ours(nullptr)), 1);
}

// ════════════════════════════════════════════════════════════════════════════
// 外部信号量（4 个符号）
// ════════════════════════════════════════════════════════════════════════════

TEST(ExternalMemory, ImportSemaphore_ErrorPathsMatchOfficial) {
  ImportExternalSemaphoreFn off = nullptr, ours = nullptr;
  if (!RequireBoth("cudaImportExternalSemaphore", &off, &ours)) return;

  // 场景 1：出参 NULL + OpaqueFd + fd=-1 → 实测官方 1；驱动 1。
  {
    cudaExternalSemaphoreHandleDesc d = SemDesc(-1);
    EXPECT_EQ(static_cast<int>(off(nullptr, &d)), static_cast<int>(ours(nullptr, &d)));
    EXPECT_EQ(static_cast<int>(ours(nullptr, &d)), 1);
  }
  // 场景 2：type=99 → 实测官方 1；驱动 1。
  {
    cudaExternalSemaphoreHandleDesc d =
        SemDesc(-1, static_cast<cudaExternalSemaphoreHandleType>(99));
    cudaExternalSemaphore_t s1 = nullptr, s2 = nullptr;
    EXPECT_EQ(static_cast<int>(off(&s1, &d)), static_cast<int>(ours(&s2, &d)));
    EXPECT_EQ(static_cast<int>(ours(&s2, &d)), 1);
  }
  // 场景 3：OpaqueFd + fd=-1 → 实测官方 801；驱动 801。
  {
    cudaExternalSemaphoreHandleDesc d = SemDesc(-1);
    cudaExternalSemaphore_t s1 = nullptr, s2 = nullptr;
    EXPECT_EQ(static_cast<int>(off(&s1, &d)), static_cast<int>(ours(&s2, &d)));
    EXPECT_EQ(static_cast<int>(ours(&s2, &d)), 801);
  }
  // 场景 4：OpaqueFd + 已关闭 fd → 实测官方 801；驱动 801。
  {
    const int cfd = ClosedFd();
    if (cfd >= 0) {
      cudaExternalSemaphoreHandleDesc d = SemDesc(cfd);
      cudaExternalSemaphore_t s1 = nullptr, s2 = nullptr;
      EXPECT_EQ(static_cast<int>(off(&s1, &d)), static_cast<int>(ours(&s2, &d)));
      EXPECT_EQ(static_cast<int>(ours(&s2, &d)), 801);
    }
  }
  // 场景 5：TimelineSemaphoreFd + fd=-1 → 实测官方 1；驱动 1。
  // ⚠ 与 OpaqueFd 的 801 **不同码** → 必须透传给驱动判定（实测官方如此）。
  {
    cudaExternalSemaphoreHandleDesc d =
        SemDesc(-1, cudaExternalSemaphoreHandleTypeTimelineSemaphoreFd);
    cudaExternalSemaphore_t s1 = nullptr, s2 = nullptr;
    EXPECT_EQ(static_cast<int>(off(&s1, &d)), static_cast<int>(ours(&s2, &d)));
    EXPECT_EQ(static_cast<int>(ours(&s2, &d)), 1);
  }
}

// ── 差分修复的专项回归（SA-0052 第二轮）────────────────────────────────────
//
// 差分曾抓到：cudaImportExternalSemaphore(out, {OpaqueFd, fd=-1}) →
// 官方 801、我们 1。根因（实测，见 docs/reports/surface/SA-0052.md §五）：
//   * 驱动在平台检查**之前**校验 desc.reserved（非零 → 1）；
//   * 官方 runtime **忽略** reserved（垃圾 reserved 下官方仍回平台/fd 检查码）；
//   * 我们原先照搬调用方的 reserved → 继承驱动的早校验 → 分歧。
// 修复：驱动侧 desc/params 的 reserved 一律**清零**。
// 本用例用「显式垃圾 reserved」复现差分的触发条件（差分的 ctypes 结构体没有
// reserved 字段 → 被调方读到缓冲外堆垃圾，与本用例等价），并钉死修复后的码。
TEST(ExternalMemory, ImportSemaphore_ReservedGarbageMatchesOfficial) {
  ImportExternalSemaphoreFn off = nullptr, ours = nullptr;
  if (!RequireBoth("cudaImportExternalSemaphore", &off, &ours)) return;

  // 场景 1：OpaqueFd + fd=-1 + 垃圾 reserved → 官方忽略 reserved → **801**；
  // 我们清零 reserved → 驱动平台检查 → **801**（与官方一致）。
  {
    cudaExternalSemaphoreHandleDesc d = SemDesc(-1);
    d.reserved[5] = 0xDEADBEEFu;
    cudaExternalSemaphore_t s1 = nullptr, s2 = nullptr;
    EXPECT_EQ(static_cast<int>(off(&s1, &d)), static_cast<int>(ours(&s2, &d)));
    EXPECT_EQ(static_cast<int>(ours(&s2, &d)), 801);
  }
  // 场景 2：Timeline + fd=-1 + 垃圾 reserved → 两侧都 **1**（fd 校验，
  // reserved 不参与；清零修复不影响这一支）。
  {
    cudaExternalSemaphoreHandleDesc d =
        SemDesc(-1, cudaExternalSemaphoreHandleTypeTimelineSemaphoreFd);
    d.reserved[5] = 0xDEADBEEFu;
    cudaExternalSemaphore_t s1 = nullptr, s2 = nullptr;
    EXPECT_EQ(static_cast<int>(off(&s1, &d)), static_cast<int>(ours(&s2, &d)));
    EXPECT_EQ(static_cast<int>(ours(&s2, &d)), 1);
  }
  // 场景 3：OpaqueFd + fd=-1 + reserved 全 0（正确布局基线，PM 要求的那一条）
  // → 两侧都 **801**。布局自检：fd 在 @8（不是 @4 的 padding）。
  {
    static_assert(offsetof(cudaExternalSemaphoreHandleDesc, handle) == 8,
                  "handle(union: fd) 必须在偏移 8");
    cudaExternalSemaphoreHandleDesc d = SemDesc(-1);
    cudaExternalSemaphore_t s1 = nullptr, s2 = nullptr;
    EXPECT_EQ(static_cast<int>(off(&s1, &d)), static_cast<int>(ours(&s2, &d)));
    EXPECT_EQ(static_cast<int>(ours(&s2, &d)), 801);
  }
}

TEST(ExternalMemory, SignalWait_NullPathsMatchOfficial) {
  SignalExternalFn signal_off = nullptr, signal_ours = nullptr;
  WaitExternalFn wait_off = nullptr, wait_ours = nullptr;
  DestroyExternalSemaphoreFn destroy_off = nullptr, destroy_ours = nullptr;
  if (!RequireBoth("cudaSignalExternalSemaphoresAsync", &signal_off, &signal_ours)) return;
  if (!RequireBoth("cudaWaitExternalSemaphoresAsync", &wait_off, &wait_ours)) return;
  if (!RequireBoth("cudaDestroyExternalSemaphore", &destroy_off, &destroy_ours)) return;

  const cudaExternalSemaphoreSignalParams sp = SignalParams();
  const cudaExternalSemaphoreWaitParams wp = WaitParams();

  // signal 场景 1：count=0 + 数组 NULL → 实测官方 1；驱动 1。
  EXPECT_EQ(static_cast<int>(signal_off(nullptr, nullptr, 0, nullptr)),
            static_cast<int>(signal_ours(nullptr, nullptr, 0, nullptr)));
  EXPECT_EQ(static_cast<int>(signal_ours(nullptr, nullptr, 0, nullptr)), 1);

  // signal 场景 2：句柄数组 NULL + count=1 + params 合法 → 实测官方 1。
  EXPECT_EQ(static_cast<int>(signal_off(nullptr, &sp, 1, nullptr)),
            static_cast<int>(signal_ours(nullptr, &sp, 1, nullptr)));
  EXPECT_EQ(static_cast<int>(signal_ours(nullptr, &sp, 1, nullptr)), 1);

  // signal 场景 3：paramsArray=NULL + count=1 + 句柄数组 → 实测官方 1
  // （params 校验先于句柄解引用 → **不会**段错误，句柄数组用什么都安全）。
  {
    cudaExternalSemaphore_t arr[1] = {reinterpret_cast<cudaExternalSemaphore_t>(0x1)};
    EXPECT_EQ(static_cast<int>(signal_off(arr, nullptr, 1, nullptr)),
              static_cast<int>(signal_ours(arr, nullptr, 1, nullptr)));
    EXPECT_EQ(static_cast<int>(signal_ours(arr, nullptr, 1, nullptr)), 1);
  }

  // wait 场景 1：count=0 → 实测官方 1。
  EXPECT_EQ(static_cast<int>(wait_off(nullptr, nullptr, 0, nullptr)),
            static_cast<int>(wait_ours(nullptr, nullptr, 0, nullptr)));
  EXPECT_EQ(static_cast<int>(wait_ours(nullptr, nullptr, 0, nullptr)), 1);

  // wait 场景 2：句柄数组 NULL + count=1 → 实测官方 1。
  EXPECT_EQ(static_cast<int>(wait_off(nullptr, &wp, 1, nullptr)),
            static_cast<int>(wait_ours(nullptr, &wp, 1, nullptr)));
  EXPECT_EQ(static_cast<int>(wait_ours(nullptr, &wp, 1, nullptr)), 1);

  // wait 场景 3：句柄数组含 NULL 元素 + params 合法 → 实测官方 1（**不崩**，
  // 与 signal 不同）；驱动 1 → 透传一致。
  {
    cudaExternalSemaphore_t arr[1] = {nullptr};
    EXPECT_EQ(static_cast<int>(wait_off(arr, &wp, 1, nullptr)),
              static_cast<int>(wait_ours(arr, &wp, 1, nullptr)));
    EXPECT_EQ(static_cast<int>(wait_ours(arr, &wp, 1, nullptr)), 1);
  }

  // destroy：NULL → 实测官方 1；驱动 1。（伪造句柄官方段错误 → 不进本文件。）
  EXPECT_EQ(static_cast<int>(destroy_off(nullptr)), static_cast<int>(destroy_ours(nullptr)));
  EXPECT_EQ(static_cast<int>(destroy_ours(nullptr)), 1);
}

// ════════════════════════════════════════════════════════════════════════════
// 产物级：这 10 个符号必须是【强定义】（T），不是弱桩（W）；
// 且本批用到的驱动符号不得链接期引用（全部 dlsym，ADR-002）。
//
// ⚠ 「本地路径」的证明**不靠** ExternalMemoryLocalCallCount /
//   HostQueryLocalCallCount 钩子 —— 它们是 C++ mangled 名，产物的版本脚本
//   （只导出 cuda* / __cuda* / opencuda_*）**不导出**它们 → 测试二进制既链接
//   不到、dlsym 也取不到（与 test_cudart_device_properties.cc 末尾的说明同一
//   事实）。本地路径由两条判据证明：① 下面的强定义检查（弱桩 = 转发，
//   强定义 = 我们自己的实现）；② 各比对用例里官方/我们两侧返回**同码同出参**
//   （若我们那侧其实是弱桩转发，比对就变成「官方 vs 官方」—— 但 ① 已排除
//   弱桩，故比对的有效两侧是「官方 vs 我们的驱动直通实现」）。
// ════════════════════════════════════════════════════════════════════════════

TEST(ExternalMemory, ProductExportsStrongDefinitions) {
  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  const char* const symbols[] = {
      "cudaImportExternalMemory",
      "cudaExternalMemoryGetMappedBuffer",
      "cudaExternalMemoryGetMappedMipmappedArray",
      "cudaDestroyExternalMemory",
      "cudaImportExternalSemaphore",
      "cudaSignalExternalSemaphoresAsync",
      "cudaWaitExternalSemaphoresAsync",
      "cudaDestroyExternalSemaphore",
      "cudaHostGetDevicePointer",
      "cudaHostGetFlags",
  };
  for (const char* symbol : symbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == opencuda::cublas_test::SymbolBinding::kGlobal);
  }
}

TEST(ExternalMemory, ProductHasNoLinkTimeDriverDependency) {
  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  // 本批 7 个自研符号用到的驱动 API 必须全部 dlsym（ADR-002）：
  // 产物的 .dynsym 里不能出现这些 cu* 符号（defined 或 UND 都不行）。
  const char* const driver_symbols[] = {
      "cuExternalMemoryGetMappedBuffer",
      "cuExternalMemoryGetMappedMipmappedArray",
      "cuDestroyExternalMemory",
      "cuImportExternalSemaphore",
      "cuSignalExternalSemaphoresAsync",
      "cuWaitExternalSemaphoresAsync",
      "cuDestroyExternalSemaphore",
      "cuMemHostGetDevicePointer",
      "cuMemHostGetDevicePointer_v2",
      "cuMemHostGetFlags",
  };
  for (const char* symbol : driver_symbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_FALSE(info.defined);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// host 指针查询（2 个符号）
// ════════════════════════════════════════════════════════════════════════════

namespace {

// 造五类输入（一律走官方那侧分配，保证两侧查同一块内存）。
struct HostQueryInputs {
  void* pinned = nullptr;       // cudaHostAlloc
  void* registered = nullptr;   // cudaHostRegister
  void* plain = nullptr;        // 普通 malloc
  void* device = nullptr;       // cudaMalloc
  bool ok = false;
};

HostQueryInputs MakeHostInputs() {
  HostQueryInputs in;
  HostAllocFn host_alloc = OfficialSymbol<HostAllocFn>("cudaHostAlloc");
  HostRegisterFn host_register = OfficialSymbol<HostRegisterFn>("cudaHostRegister");
  MallocFn cuda_malloc = OfficialSymbol<MallocFn>("cudaMalloc");
  if (!host_alloc || !host_register || !cuda_malloc) {
    return in;
  }
  if (host_alloc(&in.pinned, 4096, 0) != cudaSuccess) return in;
  in.plain = std::malloc(4096);
  if (in.plain == nullptr) return in;
  if (host_register(in.plain, 4096, 0) == cudaSuccess) {
    in.registered = in.plain;
    // 再单独要一块普通 malloc 用于「非页锁定」场景。
    in.plain = std::malloc(4096);
    if (in.plain == nullptr) return in;
  }
  // 注册失败 → in.registered 保持 nullptr（对应用例自动跳过该场景）。
  if (cuda_malloc(&in.device, 4096) != cudaSuccess) return in;
  in.ok = true;
  return in;
}

void FreeHostInputs(const HostQueryInputs& in) {
  HostUnregisterFn host_unregister = OfficialSymbol<HostUnregisterFn>("cudaHostUnregister");
  FreeHostFn free_host = OfficialSymbol<FreeHostFn>("cudaFreeHost");
  FreeFn cuda_free = OfficialSymbol<FreeFn>("cudaFree");
  if (in.pinned != nullptr && free_host != nullptr) free_host(in.pinned);
  if (in.registered != nullptr) {
    if (host_unregister != nullptr) host_unregister(in.registered);
    std::free(in.registered);
  }
  if (in.plain != nullptr) std::free(in.plain);
  if (in.device != nullptr && cuda_free != nullptr) cuda_free(in.device);
}

}  // namespace

TEST(HostQuery, DevicePointer_MatchesOfficial) {
  HostGetDevicePointerFn off = nullptr, ours = nullptr;
  if (!RequireBoth("cudaHostGetDevicePointer", &off, &ours)) return;
  const HostQueryInputs in = MakeHostInputs();
  if (!in.ok) {
    FreeHostInputs(in);
    opencuda::test::MarkSkipped("host 输入准备失败（官方辅助符号不可用）");
    return;
  }

  // 场景 1：cudaHostAlloc 指针 → 实测两侧 0、写出参、且地址相同。
  {
    void* o1 = reinterpret_cast<void*>(kPtrSentinel);
    void* o2 = reinterpret_cast<void*>(kPtrSentinel);
    const int r1 = static_cast<int>(off(&o1, in.pinned, 0));
    const int r2 = static_cast<int>(ours(&o2, in.pinned, 0));
    EXPECT_EQ(r2, r1);
    EXPECT_EQ(r2, 0);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(o2), reinterpret_cast<uintptr_t>(o1));
  }
  // 场景 2：cudaHostRegister 指针 → 实测两侧 0。
  if (in.registered != nullptr) {
    void* o1 = reinterpret_cast<void*>(kPtrSentinel);
    void* o2 = reinterpret_cast<void*>(kPtrSentinel);
    const int r1 = static_cast<int>(off(&o1, in.registered, 0));
    const int r2 = static_cast<int>(ours(&o2, in.registered, 0));
    EXPECT_EQ(r2, r1);
    EXPECT_EQ(r2, 0);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(o2), reinterpret_cast<uintptr_t>(o1));
  }
  // 场景 3：普通 malloc → 实测两侧 1、都写 NULL。
  {
    void* o1 = reinterpret_cast<void*>(kPtrSentinel);
    void* o2 = reinterpret_cast<void*>(kPtrSentinel);
    const int r1 = static_cast<int>(off(&o1, in.plain, 0));
    const int r2 = static_cast<int>(ours(&o2, in.plain, 0));
    EXPECT_EQ(r2, r1);
    EXPECT_EQ(r2, 1);
    // 失败时**写 NULL**（官方与驱动都写 —— 实测；与「失败不写」的惯例不同）。
    EXPECT_EQ(reinterpret_cast<uintptr_t>(o2), 0ULL);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(o1), 0ULL);
  }
  // 场景 4：设备指针 → 实测两侧 1、都写 NULL。
  {
    void* o1 = reinterpret_cast<void*>(kPtrSentinel);
    void* o2 = reinterpret_cast<void*>(kPtrSentinel);
    const int r1 = static_cast<int>(off(&o1, in.device, 0));
    const int r2 = static_cast<int>(ours(&o2, in.device, 0));
    EXPECT_EQ(r2, r1);
    EXPECT_EQ(r2, 1);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(o2), 0ULL);
  }
  // 场景 5：NULL → 实测官方 1 且**不写**出参；驱动会写 0（唯一差异）→
  // 我们前置检查拦住 → 两侧都「不写」。
  {
    void* o1 = reinterpret_cast<void*>(kPtrSentinel);
    void* o2 = reinterpret_cast<void*>(kPtrSentinel);
    const int r1 = static_cast<int>(off(&o1, nullptr, 0));
    const int r2 = static_cast<int>(ours(&o2, nullptr, 0));
    EXPECT_EQ(r2, r1);
    EXPECT_EQ(r2, 1);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(o2), kPtrSentinel);  // 不写
    EXPECT_EQ(reinterpret_cast<uintptr_t>(o1), kPtrSentinel);  // 不写
  }
  // 场景 6：出参 NULL + 合法指针 → 实测两侧 1。
  EXPECT_EQ(static_cast<int>(off(nullptr, in.pinned, 0)),
            static_cast<int>(ours(nullptr, in.pinned, 0)));
  EXPECT_EQ(static_cast<int>(ours(nullptr, in.pinned, 0)), 1);
  // 场景 7：出参 NULL + 普通 malloc（两个同时非法）→ 实测两侧 1。
  EXPECT_EQ(static_cast<int>(off(nullptr, in.plain, 0)),
            static_cast<int>(ours(nullptr, in.plain, 0)));
  EXPECT_EQ(static_cast<int>(ours(nullptr, in.plain, 0)), 1);
  // 场景 8：flags=99（非法）→ 实测两侧 1。
  {
    void* o1 = reinterpret_cast<void*>(kPtrSentinel);
    void* o2 = reinterpret_cast<void*>(kPtrSentinel);
    EXPECT_EQ(static_cast<int>(off(&o1, in.pinned, 99)),
              static_cast<int>(ours(&o2, in.pinned, 99)));
    EXPECT_EQ(static_cast<int>(ours(&o2, in.pinned, 99)), 1);
  }

  FreeHostInputs(in);
}

TEST(HostQuery, Flags_MatchesOfficial) {
  HostGetFlagsFn off = nullptr, ours = nullptr;
  if (!RequireBoth("cudaHostGetFlags", &off, &ours)) return;
  const HostQueryInputs in = MakeHostInputs();
  if (!in.ok) {
    FreeHostInputs(in);
    opencuda::test::MarkSkipped("host 输入准备失败（官方辅助符号不可用）");
    return;
  }

  // 场景 1：cudaHostAlloc 指针 → 实测两侧 0、flags 相同（本机均为 0x2，
  // 但**不**硬编码 —— 比的是两侧相等）。
  {
    unsigned int f1 = kUintSentinel, f2 = kUintSentinel;
    const int r1 = static_cast<int>(off(&f1, in.pinned));
    const int r2 = static_cast<int>(ours(&f2, in.pinned));
    EXPECT_EQ(r2, r1);
    EXPECT_EQ(r2, 0);
    EXPECT_EQ(f2, f1);
  }
  // 场景 2：cudaHostRegister 指针 → 实测两侧 0、flags 相同。
  if (in.registered != nullptr) {
    unsigned int f1 = kUintSentinel, f2 = kUintSentinel;
    const int r1 = static_cast<int>(off(&f1, in.registered));
    const int r2 = static_cast<int>(ours(&f2, in.registered));
    EXPECT_EQ(r2, r1);
    EXPECT_EQ(r2, 0);
    EXPECT_EQ(f2, f1);
  }
  // 场景 3：普通 malloc → 实测两侧 1、都不写出参。
  {
    unsigned int f1 = kUintSentinel, f2 = kUintSentinel;
    const int r1 = static_cast<int>(off(&f1, in.plain));
    const int r2 = static_cast<int>(ours(&f2, in.plain));
    EXPECT_EQ(r2, r1);
    EXPECT_EQ(r2, 1);
    EXPECT_EQ(f2, kUintSentinel);  // 不写
    EXPECT_EQ(f1, kUintSentinel);
  }
  // 场景 4：设备指针 → 实测两侧 1、不写。
  {
    unsigned int f1 = kUintSentinel, f2 = kUintSentinel;
    EXPECT_EQ(static_cast<int>(off(&f1, in.device)),
              static_cast<int>(ours(&f2, in.device)));
    EXPECT_EQ(static_cast<int>(ours(&f2, in.device)), 1);
    EXPECT_EQ(f2, kUintSentinel);
  }
  // 场景 5：NULL → 实测两侧 1、不写。
  {
    unsigned int f1 = kUintSentinel, f2 = kUintSentinel;
    EXPECT_EQ(static_cast<int>(off(&f1, nullptr)), static_cast<int>(ours(&f2, nullptr)));
    EXPECT_EQ(static_cast<int>(ours(&f2, nullptr)), 1);
    EXPECT_EQ(f2, kUintSentinel);
  }
  // 场景 6：pFlags=NULL + 合法指针 → 实测两侧 1（不崩）。
  EXPECT_EQ(static_cast<int>(off(nullptr, in.pinned)),
            static_cast<int>(ours(nullptr, in.pinned)));
  EXPECT_EQ(static_cast<int>(ours(nullptr, in.pinned)), 1);
  // 场景 7：pFlags=NULL + 普通 malloc（两个同时非法）→ 实测两侧 1。
  EXPECT_EQ(static_cast<int>(off(nullptr, in.plain)),
            static_cast<int>(ours(nullptr, in.plain)));
  EXPECT_EQ(static_cast<int>(ours(nullptr, in.plain)), 1);

  FreeHostInputs(in);
}

TEST(HostQuery, ProductExportsStrongDefinitions) {
  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  const char* const symbols[] = {
      "cudaHostGetDevicePointer",
      "cudaHostGetFlags",
  };
  for (const char* symbol : symbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == opencuda::cublas_test::SymbolBinding::kGlobal);
  }
}
