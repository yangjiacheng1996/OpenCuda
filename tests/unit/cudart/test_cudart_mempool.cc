// OpenCuda · 单元测试 · libcudart「显存池（memory pool）族」（20 个符号）
//
// 任务：T-m7-runtime-mempool · SA-0038
//
// ── 这一批在验证什么 ─────────────────────────────────────────────────────────
//
// 这一族**没有数值**（不搬字节、不算浮点）→ 验收判据是**行为完全一致**：
//   * 返回码**逐字相等**（含全部错误路径）；
//   * 出参的**写入语义**一致（哪些出参被写、哪些保持原值、失败时一个都不写）；
//   * **校验顺序**一致（每个符号都测了「两个参数同时非法」）；
//   * 官方会**段错误**的路径 → 我们**不崩**（返回 cudaErrorInvalidValue）。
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
// ── ⚠️ 官方会段错误的路径**不进并排比对**（AGENTS.md §9.2.1 第 3 条）────────
//
// 实测（逐侧单独跑，确认是谁崩）：
//
//   场景                                                     官方        驱动      我们
//   ───────────────────────────────────────────────────────  ─────────  ────────  ──────
//   cudaMemPoolSetAttribute(合法池, 合法attr, value=NULL)     **段错误**  段错误    1
//   cudaMemPoolSetAttribute(合法池, attr=99,  value=NULL)     **段错误**  段错误    1
//   cudaMemSetMemPool({Device,-1}, Pinned, 合法池)            **段错误**  段错误    1
//   cudaMemGetMemPool(&p, {Device,-1}, Pinned)                **段错误**  段错误    1
//   cudaMemGetDefaultMemPool(&p, {Device,-1}, Pinned)         **段错误**  段错误    1
//   cudaMemPoolSetAccess(合法池, NULL, 1)                     **段错误**  1         1
//   cudaMemPoolSetAccess(NULL,   NULL, 1)                     **段错误**  1         1
//   cudaMemPoolGetAccess(NULL, 合法池, 合法location)          **段错误**  1         1
//
// → 这些场景本文件**只调我们那侧**，断言「不崩 + 返回 1」。
//   （一个库因为参数为空就段错误是**内存安全缺陷**，不是值得复刻的行为。）

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#include "cublaslt/cublas_test_support.h"  // QueryDynamicSymbol / SymbolBinding（通用 ELF 解析）
#include "cudart/cudart_test_support.h"
#include "test_framework.h"

namespace {

using opencuda::cudart_test::OfficialSymbol;
using opencuda::cudart_test::OwnerPathOf;
using opencuda::cudart_test::ProductPath;
using opencuda::cudart_test::ProductSymbol;

// ── 这 20 个符号的函数指针类型（**显式**写，不用 decltype）────────────────
using MallocAsyncFn = cudaError_t (*)(void**, size_t, cudaStream_t);
using FreeAsyncFn = cudaError_t (*)(void*, cudaStream_t);
using MallocFromPoolAsyncFn = cudaError_t (*)(void**, size_t, cudaMemPool_t, cudaStream_t);
using MemPoolCreateFn = cudaError_t (*)(cudaMemPool_t*, const struct cudaMemPoolProps*);
using MemPoolDestroyFn = cudaError_t (*)(cudaMemPool_t);
using MemPoolSetAttributeFn = cudaError_t (*)(cudaMemPool_t, enum cudaMemPoolAttr, void*);
using MemPoolGetAttributeFn = cudaError_t (*)(cudaMemPool_t, enum cudaMemPoolAttr, void*);
using MemPoolTrimToFn = cudaError_t (*)(cudaMemPool_t, size_t);
using MemPoolSetAccessFn = cudaError_t (*)(cudaMemPool_t, const struct cudaMemAccessDesc*,
                                           size_t);
using MemPoolGetAccessFn = cudaError_t (*)(enum cudaMemAccessFlags*, cudaMemPool_t,
                                           struct cudaMemLocation*);
using MemPoolExportPointerFn = cudaError_t (*)(struct cudaMemPoolPtrExportData*, void*);
using MemPoolImportPointerFn = cudaError_t (*)(void**, cudaMemPool_t,
                                              struct cudaMemPoolPtrExportData*);
using MemPoolExportToShareableHandleFn = cudaError_t (*)(void*, cudaMemPool_t,
                                                         enum cudaMemAllocationHandleType,
                                                         unsigned int);
using MemPoolImportFromShareableHandleFn = cudaError_t (*)(cudaMemPool_t*, void*,
                                                           enum cudaMemAllocationHandleType,
                                                           unsigned int);
using MemSetMemPoolFn = cudaError_t (*)(struct cudaMemLocation*, enum cudaMemAllocationType,
                                        cudaMemPool_t);
using MemGetMemPoolFn = cudaError_t (*)(cudaMemPool_t*, struct cudaMemLocation*,
                                        enum cudaMemAllocationType);
using MemGetDefaultMemPoolFn = cudaError_t (*)(cudaMemPool_t*, struct cudaMemLocation*,
                                               enum cudaMemAllocationType);
using DeviceGetMemPoolFn = cudaError_t (*)(cudaMemPool_t*, int);
using DeviceSetMemPoolFn = cudaError_t (*)(int, cudaMemPool_t);
using DeviceGetDefaultMemPoolFn = cudaError_t (*)(cudaMemPool_t*, int);

// 两侧都用到的辅助。
using StreamCreateFn = cudaError_t (*)(cudaStream_t*);
using StreamDestroyFn = cudaError_t (*)(cudaStream_t);
using StreamSyncFn = cudaError_t (*)(cudaStream_t);
using MallocFn = cudaError_t (*)(void**, size_t);
using FreeFn = cudaError_t (*)(void*);
using SetDeviceFn = cudaError_t (*)(int);
using LocalCountFn = unsigned long long (*)(void);

// 这 20 个符号（产物级检查）。
const char* const kTwentySymbols[] = {
    "cudaMallocAsync",
    "cudaFreeAsync",
    "cudaMallocFromPoolAsync",
    "cudaMemPoolCreate",
    "cudaMemPoolDestroy",
    "cudaMemPoolSetAttribute",
    "cudaMemPoolGetAttribute",
    "cudaMemPoolTrimTo",
    "cudaMemSetMemPool",
    "cudaMemGetMemPool",
    "cudaMemGetDefaultMemPool",
    "cudaMemPoolSetAccess",
    "cudaMemPoolGetAccess",
    "cudaMemPoolExportPointer",
    "cudaMemPoolImportPointer",
    "cudaMemPoolExportToShareableHandle",
    "cudaMemPoolImportFromShareableHandle",
    "cudaDeviceGetMemPool",
    "cudaDeviceSetMemPool",
    "cudaDeviceGetDefaultMemPool",
};

// 官方实测（2026-12-04，CUDA 13.0 · RTX 4070 Laptop sm_89 · **单卡**）的行为常量。
constexpr int kSuccess = 0;
constexpr int kInvalidValue = 1;         // cudaErrorInvalidValue
constexpr int kMemoryAllocation = 2;     // cudaErrorMemoryAllocation
constexpr int kInvalidDevice = 101;      // cudaErrorInvalidDevice
constexpr int kNotSupported = 801;       // cudaErrorNotSupported

// ── 「一侧」的完整符号集 ───────────────────────────────────────────────────
//
// 「官方那侧」= 改名副本；「我们那侧」= 本项目的产物。
struct Side {
  const char* name = "";
  MallocAsyncFn malloc_async = nullptr;
  FreeAsyncFn free_async = nullptr;
  MallocFromPoolAsyncFn malloc_from_pool = nullptr;
  MemPoolCreateFn pool_create = nullptr;
  MemPoolDestroyFn pool_destroy = nullptr;
  MemPoolSetAttributeFn pool_set_attr = nullptr;
  MemPoolGetAttributeFn pool_get_attr = nullptr;
  MemPoolTrimToFn pool_trim = nullptr;
  MemPoolSetAccessFn pool_set_access = nullptr;
  MemPoolGetAccessFn pool_get_access = nullptr;
  MemPoolExportPointerFn pool_export_ptr = nullptr;
  MemPoolImportPointerFn pool_import_ptr = nullptr;
  MemPoolExportToShareableHandleFn pool_export_handle = nullptr;
  MemPoolImportFromShareableHandleFn pool_import_handle = nullptr;
  MemSetMemPoolFn mem_set_pool = nullptr;
  MemGetMemPoolFn mem_get_pool = nullptr;
  MemGetDefaultMemPoolFn mem_get_default_pool = nullptr;
  DeviceGetMemPoolFn device_get_pool = nullptr;
  DeviceSetMemPoolFn device_set_pool = nullptr;
  DeviceGetDefaultMemPoolFn device_get_default_pool = nullptr;
  StreamCreateFn stream_create = nullptr;
  StreamDestroyFn stream_destroy = nullptr;
  StreamSyncFn stream_sync = nullptr;
  MallocFn malloc_fn = nullptr;
  FreeFn free_fn = nullptr;
  bool ok = false;
};

template <typename Loader>
Side LoadSide(const char* name, Loader loader) {
  Side s;
  s.name = name;
  s.malloc_async = loader.template operator()<MallocAsyncFn>("cudaMallocAsync");
  s.free_async = loader.template operator()<FreeAsyncFn>("cudaFreeAsync");
  s.malloc_from_pool =
      loader.template operator()<MallocFromPoolAsyncFn>("cudaMallocFromPoolAsync");
  s.pool_create = loader.template operator()<MemPoolCreateFn>("cudaMemPoolCreate");
  s.pool_destroy = loader.template operator()<MemPoolDestroyFn>("cudaMemPoolDestroy");
  s.pool_set_attr =
      loader.template operator()<MemPoolSetAttributeFn>("cudaMemPoolSetAttribute");
  s.pool_get_attr =
      loader.template operator()<MemPoolGetAttributeFn>("cudaMemPoolGetAttribute");
  s.pool_trim = loader.template operator()<MemPoolTrimToFn>("cudaMemPoolTrimTo");
  s.pool_set_access =
      loader.template operator()<MemPoolSetAccessFn>("cudaMemPoolSetAccess");
  s.pool_get_access =
      loader.template operator()<MemPoolGetAccessFn>("cudaMemPoolGetAccess");
  s.pool_export_ptr =
      loader.template operator()<MemPoolExportPointerFn>("cudaMemPoolExportPointer");
  s.pool_import_ptr =
      loader.template operator()<MemPoolImportPointerFn>("cudaMemPoolImportPointer");
  s.pool_export_handle = loader.template operator()<MemPoolExportToShareableHandleFn>(
      "cudaMemPoolExportToShareableHandle");
  s.pool_import_handle = loader.template operator()<MemPoolImportFromShareableHandleFn>(
      "cudaMemPoolImportFromShareableHandle");
  s.mem_set_pool = loader.template operator()<MemSetMemPoolFn>("cudaMemSetMemPool");
  s.mem_get_pool = loader.template operator()<MemGetMemPoolFn>("cudaMemGetMemPool");
  s.mem_get_default_pool =
      loader.template operator()<MemGetDefaultMemPoolFn>("cudaMemGetDefaultMemPool");
  s.device_get_pool =
      loader.template operator()<DeviceGetMemPoolFn>("cudaDeviceGetMemPool");
  s.device_set_pool =
      loader.template operator()<DeviceSetMemPoolFn>("cudaDeviceSetMemPool");
  s.device_get_default_pool =
      loader.template operator()<DeviceGetDefaultMemPoolFn>("cudaDeviceGetDefaultMemPool");
  s.stream_create = loader.template operator()<StreamCreateFn>("cudaStreamCreate");
  s.stream_destroy = loader.template operator()<StreamDestroyFn>("cudaStreamDestroy");
  s.stream_sync = loader.template operator()<StreamSyncFn>("cudaStreamSynchronize");
  s.malloc_fn = loader.template operator()<MallocFn>("cudaMalloc");
  s.free_fn = loader.template operator()<FreeFn>("cudaFree");
  s.ok = s.malloc_async && s.free_async && s.malloc_from_pool && s.pool_create &&
         s.pool_destroy && s.pool_set_attr && s.pool_get_attr && s.pool_trim &&
         s.pool_set_access && s.pool_get_access && s.pool_export_ptr && s.pool_import_ptr &&
         s.pool_export_handle && s.pool_import_handle && s.mem_set_pool && s.mem_get_pool &&
         s.mem_get_default_pool && s.device_get_pool && s.device_set_pool &&
         s.device_get_default_pool && s.stream_create && s.stream_destroy && s.stream_sync &&
         s.malloc_fn && s.free_fn;
  return s;
}

struct OfficialLoader {
  template <typename Fn>
  Fn operator()(const char* symbol) const {
    return OfficialSymbol<Fn>(symbol);
  }
};
struct ProductLoader {
  template <typename Fn>
  Fn operator()(const char* symbol) const {
    return ProductSymbol<Fn>(symbol);
  }
};

Side LoadOfficial() { return LoadSide("官方", OfficialLoader{}); }
Side LoadOurs() { return LoadSide("我们", ProductLoader{}); }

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

// ── 前置条件：两侧都能取到 + runtime 已就绪 ───────────────────────────────
struct Ready {
  Side official;
  Side ours;
  bool ok = false;
};

Ready GetReady() {
  Ready r;
  r.official = LoadOfficial();
  r.ours = LoadOurs();
  if (!r.official.ok || !r.ours.ok) {
    return r;
  }
  if (!EnsureRuntimeReady()) {
    return r;
  }
  r.ok = true;
  return r;
}

// ── 建一个合法池（本机 handleTypes 必须为 0，否则官方返回 1）───────────────
cudaMemPoolProps MakeProps(int alloc_type, int handle_types, int loc_type, int loc_id,
                           size_t max_size = 0, unsigned short usage = 0) {
  cudaMemPoolProps p;
  std::memset(&p, 0, sizeof(p));
  p.allocType = static_cast<enum cudaMemAllocationType>(alloc_type);
  p.handleTypes = static_cast<enum cudaMemAllocationHandleType>(handle_types);
  p.location.type = static_cast<enum cudaMemLocationType>(loc_type);
  p.location.id = loc_id;
  p.maxSize = max_size;
  p.usage = usage;
  return p;
}

cudaMemPool_t MakePool(const Side& s) {
  cudaMemPool_t pool = nullptr;
  const cudaMemPoolProps props = MakeProps(1 /*Pinned*/, 0 /*None*/, 1 /*Device*/, 0);
  if (s.pool_create(&pool, &props) != cudaSuccess) {
    return nullptr;
  }
  return pool;
}

cudaMemAccessDesc MakeDesc(int loc_type, int loc_id, int flags) {
  cudaMemAccessDesc d;
  std::memset(&d, 0, sizeof(d));
  d.location.type = static_cast<enum cudaMemLocationType>(loc_type);
  d.location.id = loc_id;
  d.flags = static_cast<enum cudaMemAccessFlags>(flags);
  return d;
}

cudaMemLocation MakeLoc(int loc_type, int loc_id) {
  cudaMemLocation l;
  std::memset(&l, 0, sizeof(l));
  l.type = static_cast<enum cudaMemLocationType>(loc_type);
  l.id = loc_id;
  return l;
}

// 并排比对「一次调用」的返回码。
//
// ⚠ 两侧各自建自己的池（`MakePool`），不共享句柄 —— 避免一侧的失败污染另一侧。
#define EXPECT_SAME_RC(what, official_expr, ours_expr)                          \
  do {                                                                          \
    const int oc_official = static_cast<int>(official_expr);                    \
    const int oc_ours = static_cast<int>(ours_expr);                            \
    if (oc_official != oc_ours) {                                               \
      ::opencuda::test::ReportFailure(                                          \
          __FILE__, __LINE__,                                                   \
          std::string("两侧返回码不同 [") + (what) + "]: 官方=" +                \
              std::to_string(oc_official) + " 我们=" + std::to_string(oc_ours)); \
    }                                                                           \
  } while (0)

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 一、产物级检查（不依赖 GPU 行为）
// ════════════════════════════════════════════════════════════════════════════

TEST(MempoolSurface, AllTwentySymbolsAreStrongDefinitions) {
  const std::string path = ProductPath();
  if (path.empty()) {
    SKIP_TEST("产物 libcudart.so.13 没找到（构建目录问题，不是代码缺陷）");
  }
  for (const char* symbol : kTwentySymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(path, symbol);
    if (info.binding != opencuda::cublas_test::SymbolBinding::kGlobal || !info.defined) {
      ::opencuda::test::ReportFailure(
          __FILE__, __LINE__,
          std::string(symbol) + " 在产物里不是强定义（binding=" +
              std::to_string(static_cast<int>(info.binding)) +
              " defined=" + std::to_string(static_cast<int>(info.defined)) + "）");
    }
  }
}

TEST(MempoolSurface, AllTwentySymbolsResolveFromBothSides) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("改名副本 / 产物 / runtime 未就绪（部署状态，不是代码缺陷）");
  }
  EXPECT_TRUE(r.official.ok);
  EXPECT_TRUE(r.ours.ok);
}

TEST(MempoolSurface, ProductSymbolsComeFromOurLibrary) {
  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("产物没找到");
  }
  const void* address = reinterpret_cast<const void*>(
      reinterpret_cast<uintptr_t>(ProductSymbol<MallocAsyncFn>("cudaMallocAsync")));
  if (address == nullptr) {
    SKIP_TEST("产物里取不到 cudaMallocAsync");
  }
  const std::string owner = OwnerPathOf(address);
  EXPECT_STR_EQ(owner, product);
}

// ════════════════════════════════════════════════════════════════════════════
// 二、本地路径证明（不是转发）
// ════════════════════════════════════════════════════════════════════════════

TEST(MempoolLocalPath, CallCounterProvesLocalImplementation) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  LocalCountFn count = ProductSymbol<LocalCountFn>("opencuda_cudart_mempool_local_count");
  if (count == nullptr) {
    ::opencuda::test::ReportFailure(__FILE__, __LINE__,
                                    "产物里没有 opencuda_cudart_mempool_local_count");
    return;
  }
  const unsigned long long before = count();
  cudaMemPool_t pool = nullptr;
  const cudaMemPoolProps props = MakeProps(1, 0, 1, 0);
  EXPECT_EQ(static_cast<int>(r.ours.pool_create(&pool, &props)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.pool_trim(pool, 0)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.pool_destroy(pool)), kSuccess);
  const unsigned long long after = count();
  // 3 次调用 → 计数至少 +3（证明走的是本地实现，不是转发层的弱桩）。
  EXPECT_TRUE(after >= before + 3);
}

TEST(MempoolLocalPath, ForwardCounterDoesNotMove) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  LocalCountFn fwd = ProductSymbol<LocalCountFn>("opencuda_cudart_runtime_forward_count");
  if (fwd == nullptr) {
    SKIP_TEST("产物里没有 opencuda_cudart_runtime_forward_count");
  }
  const unsigned long long before = fwd();
  cudaMemPool_t pool = nullptr;
  const cudaMemPoolProps props = MakeProps(1, 0, 1, 0);
  EXPECT_EQ(static_cast<int>(r.ours.pool_create(&pool, &props)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.pool_destroy(pool)), kSuccess);
  const unsigned long long after = fwd();
  // 我们的实现是**驱动直通**，不经过转发层 → 转发计数不应增加。
  EXPECT_EQ(after, before);
}

// ════════════════════════════════════════════════════════════════════════════
// 三、ABI / 布局（与官方头文件逐项一致）
// ════════════════════════════════════════════════════════════════════════════

TEST(MempoolAbi, StructSizesMatchDriverSide) {
  EXPECT_EQ(sizeof(cudaMemPoolProps), sizeof(CUmemPoolProps));
  EXPECT_EQ(sizeof(cudaMemAccessDesc), sizeof(CUmemAccessDesc));
  EXPECT_EQ(sizeof(cudaMemLocation), sizeof(CUmemLocation));
  EXPECT_EQ(sizeof(cudaMemPoolPtrExportData), sizeof(CUmemPoolPtrExportData));
  // PM 任务书 §八.4 的实测值（nvcc 实测，本批复核通过）。
  EXPECT_EQ(sizeof(cudaMemPoolProps), static_cast<size_t>(88));
  EXPECT_EQ(sizeof(cudaMemAccessDesc), static_cast<size_t>(12));
  EXPECT_EQ(sizeof(cudaMemLocation), static_cast<size_t>(8));
  EXPECT_EQ(sizeof(cudaMemPoolPtrExportData), static_cast<size_t>(64));
}

TEST(MempoolAbi, StructOffsetsMatchDriverSide) {
  EXPECT_EQ(offsetof(cudaMemPoolProps, allocType), offsetof(CUmemPoolProps, allocType));
  EXPECT_EQ(offsetof(cudaMemPoolProps, handleTypes), offsetof(CUmemPoolProps, handleTypes));
  EXPECT_EQ(offsetof(cudaMemPoolProps, location), offsetof(CUmemPoolProps, location));
  EXPECT_EQ(offsetof(cudaMemPoolProps, win32SecurityAttributes),
            offsetof(CUmemPoolProps, win32SecurityAttributes));
  EXPECT_EQ(offsetof(cudaMemPoolProps, maxSize), offsetof(CUmemPoolProps, maxSize));
  EXPECT_EQ(offsetof(cudaMemPoolProps, usage), offsetof(CUmemPoolProps, usage));
  EXPECT_EQ(offsetof(cudaMemPoolProps, reserved), offsetof(CUmemPoolProps, reserved));
  EXPECT_EQ(offsetof(cudaMemAccessDesc, location), offsetof(CUmemAccessDesc, location));
  EXPECT_EQ(offsetof(cudaMemAccessDesc, flags), offsetof(CUmemAccessDesc, flags));
  EXPECT_EQ(offsetof(cudaMemLocation, type), offsetof(CUmemLocation, type));
  EXPECT_EQ(offsetof(cudaMemLocation, id), offsetof(CUmemLocation, id));
  EXPECT_EQ(offsetof(cudaMemPoolPtrExportData, reserved),
            offsetof(CUmemPoolPtrExportData, reserved));
  // 任务书 §八.4 记的关键偏移。
  EXPECT_EQ(offsetof(cudaMemPoolProps, allocType), static_cast<size_t>(0));
  EXPECT_EQ(offsetof(cudaMemPoolProps, location), static_cast<size_t>(8));
  EXPECT_EQ(offsetof(cudaMemPoolProps, maxSize), static_cast<size_t>(24));
  EXPECT_EQ(offsetof(cudaMemAccessDesc, location), static_cast<size_t>(0));
  EXPECT_EQ(offsetof(cudaMemAccessDesc, flags), static_cast<size_t>(8));
  EXPECT_EQ(offsetof(cudaMemLocation, type), static_cast<size_t>(0));
  EXPECT_EQ(offsetof(cudaMemLocation, id), static_cast<size_t>(4));
}

TEST(MempoolAbi, EnumsMatchDriverSide) {
  // 分配类型（⚠ 对应驱动的 CU_MEM_ALLOCATION_TYPE_*，不是 LOCATION_TYPE_*）
  EXPECT_EQ(static_cast<int>(cudaMemAllocationTypeInvalid),
            static_cast<int>(CU_MEM_ALLOCATION_TYPE_INVALID));
  EXPECT_EQ(static_cast<int>(cudaMemAllocationTypePinned),
            static_cast<int>(CU_MEM_ALLOCATION_TYPE_PINNED));
  EXPECT_EQ(static_cast<int>(cudaMemAllocationTypeManaged),
            static_cast<int>(CU_MEM_ALLOCATION_TYPE_MANAGED));
  // 访问标志
  EXPECT_EQ(static_cast<int>(cudaMemAccessFlagsProtNone),
            static_cast<int>(CU_MEM_ACCESS_FLAGS_PROT_NONE));
  EXPECT_EQ(static_cast<int>(cudaMemAccessFlagsProtRead),
            static_cast<int>(CU_MEM_ACCESS_FLAGS_PROT_READ));
  EXPECT_EQ(static_cast<int>(cudaMemAccessFlagsProtReadWrite),
            static_cast<int>(CU_MEM_ACCESS_FLAGS_PROT_READWRITE));
  // 句柄类型
  EXPECT_EQ(static_cast<int>(cudaMemHandleTypeNone),
            static_cast<int>(CU_MEM_HANDLE_TYPE_NONE));
  EXPECT_EQ(static_cast<int>(cudaMemHandleTypePosixFileDescriptor),
            static_cast<int>(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR));
  EXPECT_EQ(static_cast<int>(cudaMemHandleTypeWin32),
            static_cast<int>(CU_MEM_HANDLE_TYPE_WIN32));
  EXPECT_EQ(static_cast<int>(cudaMemHandleTypeWin32Kmt),
            static_cast<int>(CU_MEM_HANDLE_TYPE_WIN32_KMT));
  EXPECT_EQ(static_cast<int>(cudaMemHandleTypeFabric),
            static_cast<int>(CU_MEM_HANDLE_TYPE_FABRIC));
  // 位置类型
  EXPECT_EQ(static_cast<int>(cudaMemLocationTypeNone),
            static_cast<int>(CU_MEM_LOCATION_TYPE_NONE));
  EXPECT_EQ(static_cast<int>(cudaMemLocationTypeDevice),
            static_cast<int>(CU_MEM_LOCATION_TYPE_DEVICE));
  EXPECT_EQ(static_cast<int>(cudaMemLocationTypeHost),
            static_cast<int>(CU_MEM_LOCATION_TYPE_HOST));
  EXPECT_EQ(static_cast<int>(cudaMemLocationTypeHostNuma),
            static_cast<int>(CU_MEM_LOCATION_TYPE_HOST_NUMA));
  EXPECT_EQ(static_cast<int>(cudaMemLocationTypeHostNumaCurrent),
            static_cast<int>(CU_MEM_LOCATION_TYPE_HOST_NUMA_CURRENT));
  // 池属性 1..8
  EXPECT_EQ(static_cast<int>(cudaMemPoolReuseFollowEventDependencies),
            static_cast<int>(CU_MEMPOOL_ATTR_REUSE_FOLLOW_EVENT_DEPENDENCIES));
  EXPECT_EQ(static_cast<int>(cudaMemPoolReuseAllowOpportunistic),
            static_cast<int>(CU_MEMPOOL_ATTR_REUSE_ALLOW_OPPORTUNISTIC));
  EXPECT_EQ(static_cast<int>(cudaMemPoolReuseAllowInternalDependencies),
            static_cast<int>(CU_MEMPOOL_ATTR_REUSE_ALLOW_INTERNAL_DEPENDENCIES));
  EXPECT_EQ(static_cast<int>(cudaMemPoolAttrReleaseThreshold),
            static_cast<int>(CU_MEMPOOL_ATTR_RELEASE_THRESHOLD));
  EXPECT_EQ(static_cast<int>(cudaMemPoolAttrReservedMemCurrent),
            static_cast<int>(CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT));
  EXPECT_EQ(static_cast<int>(cudaMemPoolAttrReservedMemHigh),
            static_cast<int>(CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH));
  EXPECT_EQ(static_cast<int>(cudaMemPoolAttrUsedMemCurrent),
            static_cast<int>(CU_MEMPOOL_ATTR_USED_MEM_CURRENT));
  EXPECT_EQ(static_cast<int>(cudaMemPoolAttrUsedMemHigh),
            static_cast<int>(CU_MEMPOOL_ATTR_USED_MEM_HIGH));
}

TEST(MempoolAbi, OpaqueHandleTypesAreIdentical) {
  // cudaMemPool_t 必须就是 CUmemoryPool（同一个不透明指针类型）。
  // ⚠️ 宏参数里的逗号要包一层括号，否则 EXPECT_TRUE 会以为有 2 个参数。
  EXPECT_TRUE((std::is_same<cudaMemPool_t, CUmemoryPool>::value));
  EXPECT_TRUE((std::is_same<cudaStream_t, CUstream>::value));
  EXPECT_TRUE((std::is_same<CUdevice, int>::value));
  EXPECT_EQ(sizeof(CUdeviceptr), sizeof(void*));
  // 宽度陷阱：runtime 的 flags 是 4 字节，驱动是 8 字节。
  EXPECT_EQ(sizeof(unsigned int), static_cast<size_t>(4));
  EXPECT_EQ(sizeof(unsigned long long), static_cast<size_t>(8));
}

// ════════════════════════════════════════════════════════════════════════════
// 四、cudaMallocAsync / cudaFreeAsync / cudaMallocFromPoolAsync
// ════════════════════════════════════════════════════════════════════════════

TEST(MempoolAsync, MallocAsyncNormalPathMatches) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  cudaStream_t so = nullptr, su = nullptr;
  ASSERT_EQ(static_cast<int>(r.official.stream_create(&so)), kSuccess);
  ASSERT_EQ(static_cast<int>(r.ours.stream_create(&su)), kSuccess);
  void* po = nullptr;
  void* pu = nullptr;
  EXPECT_SAME_RC("cudaMallocAsync(1024, stream)", r.official.malloc_async(&po, 1024, so),
                 r.ours.malloc_async(&pu, 1024, su));
  EXPECT_EQ(static_cast<int>(r.official.free_async(po, so)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.free_async(pu, su)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.official.stream_sync(so)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.stream_sync(su)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.official.stream_destroy(so)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.stream_destroy(su)), kSuccess);
}

TEST(MempoolAsync, MallocAsyncErrorPathsMatch) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  cudaStream_t so = nullptr, su = nullptr;
  ASSERT_EQ(static_cast<int>(r.official.stream_create(&so)), kSuccess);
  ASSERT_EQ(static_cast<int>(r.ours.stream_create(&su)), kSuccess);

  // devPtr == NULL
  EXPECT_SAME_RC("devPtr=NULL", r.official.malloc_async(nullptr, 1024, so),
                 r.ours.malloc_async(nullptr, 1024, su));
  // size == SIZE_MAX
  {
    void* po = nullptr;
    void* pu = nullptr;
    EXPECT_SAME_RC("size=SIZE_MAX", r.official.malloc_async(&po, (size_t)-1, so),
                   r.ours.malloc_async(&pu, (size_t)-1, su));
  }
  // **两个参数同时非法**：devPtr=NULL + size=0 → 官方 1（devPtr 先被校验）
  EXPECT_SAME_RC("DOUBLE devPtr=NULL+size=0", r.official.malloc_async(nullptr, 0, so),
                 r.ours.malloc_async(nullptr, 0, su));
  // **两个参数同时非法**：devPtr=NULL + size=SIZE_MAX
  EXPECT_SAME_RC("DOUBLE devPtr=NULL+size=SIZE_MAX",
                 r.official.malloc_async(nullptr, (size_t)-1, so),
                 r.ours.malloc_async(nullptr, (size_t)-1, su));

  EXPECT_EQ(static_cast<int>(r.official.stream_destroy(so)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.stream_destroy(su)), kSuccess);
}

TEST(MempoolAsync, MallocAsyncSizeZeroWritesNullPointer) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  cudaStream_t so = nullptr, su = nullptr;
  ASSERT_EQ(static_cast<int>(r.official.stream_create(&so)), kSuccess);
  ASSERT_EQ(static_cast<int>(r.ours.stream_create(&su)), kSuccess);
  // 实测：官方返回 0 且把出参写成 NULL。
  void* po = reinterpret_cast<void*>(0xA5);
  void* pu = reinterpret_cast<void*>(0xA5);
  EXPECT_EQ(static_cast<int>(r.official.malloc_async(&po, 0, so)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.malloc_async(&pu, 0, su)), kSuccess);
  EXPECT_TRUE(po == nullptr);
  EXPECT_TRUE(pu == nullptr);
  EXPECT_EQ(static_cast<int>(r.official.stream_destroy(so)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.stream_destroy(su)), kSuccess);
}

TEST(MempoolAsync, MallocAsyncLegacyAndPerThreadStreamsMatch) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  // legacy 流（runtime 的 0 → 我们映射成 CU_STREAM_LEGACY）
  {
    void* po = nullptr;
    void* pu = nullptr;
    EXPECT_SAME_RC("stream=legacy(0)", r.official.malloc_async(&po, 1024, nullptr),
                   r.ours.malloc_async(&pu, 1024, nullptr));
    EXPECT_EQ(static_cast<int>(r.official.free_async(po, nullptr)), kSuccess);
    EXPECT_EQ(static_cast<int>(r.ours.free_async(pu, nullptr)), kSuccess);
    EXPECT_EQ(static_cast<int>(r.official.stream_sync(nullptr)), kSuccess);
    EXPECT_EQ(static_cast<int>(r.ours.stream_sync(nullptr)), kSuccess);
  }
  // per-thread 流
  {
    void* po = nullptr;
    void* pu = nullptr;
    EXPECT_SAME_RC("stream=perThread", r.official.malloc_async(&po, 1024, cudaStreamPerThread),
                   r.ours.malloc_async(&pu, 1024, cudaStreamPerThread));
    EXPECT_EQ(static_cast<int>(r.official.free_async(po, cudaStreamPerThread)), kSuccess);
    EXPECT_EQ(static_cast<int>(r.ours.free_async(pu, cudaStreamPerThread)), kSuccess);
    EXPECT_EQ(static_cast<int>(r.official.stream_sync(cudaStreamPerThread)), kSuccess);
    EXPECT_EQ(static_cast<int>(r.ours.stream_sync(cudaStreamPerThread)), kSuccess);
  }
}

TEST(MempoolAsync, FreeAsyncNullPointerIsSuccessOnBothSides) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  cudaStream_t so = nullptr, su = nullptr;
  ASSERT_EQ(static_cast<int>(r.official.stream_create(&so)), kSuccess);
  ASSERT_EQ(static_cast<int>(r.ours.stream_create(&su)), kSuccess);
  // 实测：官方对空指针返回 **0**（合法 no-op），不是 1。
  EXPECT_SAME_RC("cudaFreeAsync(NULL, stream)", r.official.free_async(nullptr, so),
                 r.ours.free_async(nullptr, su));
  // **两个参数同时非法**（NULL + legacy 流）也是 0。
  EXPECT_SAME_RC("DOUBLE NULL+legacy", r.official.free_async(nullptr, nullptr),
                 r.ours.free_async(nullptr, nullptr));
  EXPECT_EQ(static_cast<int>(r.official.stream_destroy(so)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.stream_destroy(su)), kSuccess);
}

TEST(MempoolAsync, FreeAsyncHostPointerIsInvalidValue) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  cudaStream_t so = nullptr, su = nullptr;
  ASSERT_EQ(static_cast<int>(r.official.stream_create(&so)), kSuccess);
  ASSERT_EQ(static_cast<int>(r.ours.stream_create(&su)), kSuccess);
  int host = 0;
  // 实测：主机栈指针 → 1（两侧一致）。
  EXPECT_SAME_RC("cudaFreeAsync(主机栈指针)", r.official.free_async(&host, so),
                 r.ours.free_async(&host, su));
  EXPECT_EQ(static_cast<int>(r.official.stream_destroy(so)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.stream_destroy(su)), kSuccess);
}

TEST(MempoolAsync, FreeAsyncDoubleFreeMatches) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  cudaStream_t so = nullptr, su = nullptr;
  ASSERT_EQ(static_cast<int>(r.official.stream_create(&so)), kSuccess);
  ASSERT_EQ(static_cast<int>(r.ours.stream_create(&su)), kSuccess);
  void* po = nullptr;
  void* pu = nullptr;
  ASSERT_EQ(static_cast<int>(r.official.malloc_async(&po, 1024, so)), kSuccess);
  ASSERT_EQ(static_cast<int>(r.ours.malloc_async(&pu, 1024, su)), kSuccess);
  ASSERT_EQ(static_cast<int>(r.official.free_async(po, so)), kSuccess);
  ASSERT_EQ(static_cast<int>(r.ours.free_async(pu, su)), kSuccess);
  ASSERT_EQ(static_cast<int>(r.official.stream_sync(so)), kSuccess);
  ASSERT_EQ(static_cast<int>(r.ours.stream_sync(su)), kSuccess);
  // 实测：重复 free → 1（两侧一致，不崩）。
  EXPECT_SAME_RC("重复 free", r.official.free_async(po, so), r.ours.free_async(pu, su));
  EXPECT_EQ(static_cast<int>(r.official.stream_destroy(so)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.stream_destroy(su)), kSuccess);
}

TEST(MempoolAsync, MallocFromPoolAsyncMatches) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  cudaStream_t so = nullptr, su = nullptr;
  ASSERT_EQ(static_cast<int>(r.official.stream_create(&so)), kSuccess);
  ASSERT_EQ(static_cast<int>(r.ours.stream_create(&su)), kSuccess);
  cudaMemPool_t po_pool = MakePool(r.official);
  cudaMemPool_t pu_pool = MakePool(r.ours);
  ASSERT_TRUE(po_pool != nullptr);
  ASSERT_TRUE(pu_pool != nullptr);

  // 正常
  {
    void* po = nullptr;
    void* pu = nullptr;
    EXPECT_SAME_RC("normal", r.official.malloc_from_pool(&po, 1024, po_pool, so),
                   r.ours.malloc_from_pool(&pu, 1024, pu_pool, su));
    EXPECT_EQ(static_cast<int>(r.official.free_async(po, so)), kSuccess);
    EXPECT_EQ(static_cast<int>(r.ours.free_async(pu, su)), kSuccess);
    EXPECT_EQ(static_cast<int>(r.official.stream_sync(so)), kSuccess);
    EXPECT_EQ(static_cast<int>(r.ours.stream_sync(su)), kSuccess);
  }
  // pool == NULL
  {
    void* po = nullptr;
    void* pu = nullptr;
    EXPECT_SAME_RC("pool=NULL", r.official.malloc_from_pool(&po, 1024, nullptr, so),
                   r.ours.malloc_from_pool(&pu, 1024, nullptr, su));
  }
  // ptr == NULL
  EXPECT_SAME_RC("ptr=NULL", r.official.malloc_from_pool(nullptr, 1024, po_pool, so),
                 r.ours.malloc_from_pool(nullptr, 1024, pu_pool, su));
  // size == SIZE_MAX
  {
    void* po = nullptr;
    void* pu = nullptr;
    EXPECT_SAME_RC("size=SIZE_MAX", r.official.malloc_from_pool(&po, (size_t)-1, po_pool, so),
                   r.ours.malloc_from_pool(&pu, (size_t)-1, pu_pool, su));
  }
  // **两个同时非法**：ptr=NULL + size=0
  EXPECT_SAME_RC("DOUBLE ptr=NULL+size=0",
                 r.official.malloc_from_pool(nullptr, 0, po_pool, so),
                 r.ours.malloc_from_pool(nullptr, 0, pu_pool, su));
  // **两个同时非法**：pool=NULL + size=0
  {
    void* po = nullptr;
    void* pu = nullptr;
    EXPECT_SAME_RC("DOUBLE pool=NULL+size=0",
                   r.official.malloc_from_pool(&po, 0, nullptr, so),
                   r.ours.malloc_from_pool(&pu, 0, nullptr, su));
  }
  // **两个同时非法**：ptr=NULL + pool=NULL
  EXPECT_SAME_RC("DOUBLE ptr=NULL+pool=NULL",
                 r.official.malloc_from_pool(nullptr, 1024, nullptr, so),
                 r.ours.malloc_from_pool(nullptr, 1024, nullptr, su));
  // **三个同时非法**
  EXPECT_SAME_RC("TRIPLE", r.official.malloc_from_pool(nullptr, 0, nullptr, so),
                 r.ours.malloc_from_pool(nullptr, 0, nullptr, su));
  // size == 0 → 0 且出参写 NULL
  {
    void* po = reinterpret_cast<void*>(0xA5);
    void* pu = reinterpret_cast<void*>(0xA5);
    EXPECT_EQ(static_cast<int>(r.official.malloc_from_pool(&po, 0, po_pool, so)), kSuccess);
    EXPECT_EQ(static_cast<int>(r.ours.malloc_from_pool(&pu, 0, pu_pool, su)), kSuccess);
    EXPECT_TRUE(po == nullptr);
    EXPECT_TRUE(pu == nullptr);
  }
  // legacy 流
  {
    void* po = nullptr;
    void* pu = nullptr;
    EXPECT_SAME_RC("stream=legacy", r.official.malloc_from_pool(&po, 1024, po_pool, nullptr),
                   r.ours.malloc_from_pool(&pu, 1024, pu_pool, nullptr));
    EXPECT_EQ(static_cast<int>(r.official.free_async(po, nullptr)), kSuccess);
    EXPECT_EQ(static_cast<int>(r.ours.free_async(pu, nullptr)), kSuccess);
    EXPECT_EQ(static_cast<int>(r.official.stream_sync(nullptr)), kSuccess);
    EXPECT_EQ(static_cast<int>(r.ours.stream_sync(nullptr)), kSuccess);
  }

  EXPECT_EQ(static_cast<int>(r.official.pool_destroy(po_pool)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.pool_destroy(pu_pool)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.official.stream_destroy(so)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.stream_destroy(su)), kSuccess);
}

// ════════════════════════════════════════════════════════════════════════════
// 五、cudaMemPoolCreate（§九.3 的组合矩阵）
// ════════════════════════════════════════════════════════════════════════════

TEST(MempoolCreate, PropsMatrixMatchesOfficial) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  struct Row {
    const char* name;
    int alloc_type;
    int handle_types;
    int loc_type;
    int loc_id;
    size_t max_size;
    unsigned short usage;
  };
  // ⚠️ **不测 `maxSize >= 1TB`**：实测官方与驱动都**卡死**（100% CPU 不返回）。
  const Row rows[] = {
      {"Pinned+Device0+max0", 1, 0, 1, 0, 0, 0},
      {"Pinned+Device0+max1M", 1, 0, 1, 0, (size_t)1 << 20, 0},
      {"Pinned+Device0+max1G", 1, 0, 1, 0, (size_t)1 << 30, 0},
      {"Pinned+Device0+max4G", 1, 0, 1, 0, (size_t)1 << 32, 0},
      {"Pinned+handlePosixFD", 1, 1, 1, 0, 0, 0},
      {"Pinned+handleWin32", 1, 2, 1, 0, 0, 0},
      {"Pinned+handleWin32Kmt", 1, 4, 1, 0, 0, 0},
      {"Pinned+handleFabric", 1, 8, 1, 0, 0, 0},
      {"Pinned+handle3(非法)", 1, 3, 1, 0, 0, 0},
      {"Pinned+handle99", 1, 99, 1, 0, 0, 0},
      {"Pinned+locNone(0)", 1, 0, 0, 0, 0, 0},
      {"Pinned+locHost(2)", 1, 0, 2, 0, 0, 0},
      {"Pinned+locHostNuma(3)", 1, 0, 3, 0, 0, 0},
      {"Pinned+locHostNumaCurrent(4)", 1, 0, 4, 0, 0, 0},
      {"Pinned+locType99", 1, 0, 99, 0, 0, 0},
      {"Pinned+Device99", 1, 0, 1, 99, 0, 0},
      {"Pinned+Device-1", 1, 0, 1, -1, 0, 0},
      {"Pinned+Device1", 1, 0, 1, 1, 0, 0},
      {"Managed+None", 2, 0, 0, 0, 0, 0},
      {"Managed+Device", 2, 0, 1, 0, 0, 0},
      {"Managed+Host", 2, 0, 2, 0, 0, 0},
      {"Invalid+Device", 0, 0, 1, 0, 0, 0},
      {"Invalid+None", 0, 0, 0, 0, 0, 0},
      {"allocType=3", 3, 0, 1, 0, 0, 0},
      {"allocType=99", 99, 0, 1, 0, 0, 0},
      {"allocType=-1", -1, 0, 1, 0, 0, 0},
      {"allocType=MAX", 0x7FFFFFFF, 0, 1, 0, 0, 0},
      {"usage=HwDecompress", 1, 0, 1, 0, 0, 0x2},
      {"usage=0x1(未定义)", 1, 0, 1, 0, 0, 0x1},
      {"usage=0xFFFF", 1, 0, 1, 0, 0, 0xFFFF},
      // **两个参数同时非法**
      {"DOUBLE at99+lt99", 99, 0, 99, 0, 0, 0},
      {"DOUBLE at99+dev99", 99, 0, 1, 99, 0, 0},
      {"DOUBLE at99+ht99", 99, 99, 1, 0, 0, 0},
      {"DOUBLE lt99+dev99", 1, 0, 99, 99, 0, 0},
      {"DOUBLE at0+lt99", 0, 0, 99, 0, 0, 0},
      {"DOUBLE ht1+lt99", 1, 1, 99, 0, 0, 0},
  };
  for (const Row& row : rows) {
    const cudaMemPoolProps po = MakeProps(row.alloc_type, row.handle_types, row.loc_type,
                                          row.loc_id, row.max_size, row.usage);
    const cudaMemPoolProps pu = MakeProps(row.alloc_type, row.handle_types, row.loc_type,
                                          row.loc_id, row.max_size, row.usage);
    cudaMemPool_t pool_o = nullptr;
    cudaMemPool_t pool_u = nullptr;
    const int rc_o = static_cast<int>(r.official.pool_create(&pool_o, &po));
    const int rc_u = static_cast<int>(r.ours.pool_create(&pool_u, &pu));
    if (rc_o != rc_u) {
      ::opencuda::test::ReportFailure(
          __FILE__, __LINE__,
          std::string("cudaMemPoolCreate 两侧返回码不同 [") + row.name + "]: 官方=" +
              std::to_string(rc_o) + " 我们=" + std::to_string(rc_u));
    }
    if (rc_o == kSuccess) {
      EXPECT_EQ(static_cast<int>(r.official.pool_destroy(pool_o)), kSuccess);
    }
    if (rc_u == kSuccess) {
      EXPECT_EQ(static_cast<int>(r.ours.pool_destroy(pool_u)), kSuccess);
    }
  }
}

TEST(MempoolCreate, ReservedArrayMustBeZero) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  cudaMemPoolProps po = MakeProps(1, 0, 1, 0);
  cudaMemPoolProps pu = MakeProps(1, 0, 1, 0);
  for (int i = 0; i < 54; ++i) {
    po.reserved[i] = 0xAB;
    pu.reserved[i] = 0xAB;
  }
  cudaMemPool_t pool_o = nullptr;
  cudaMemPool_t pool_u = nullptr;
  // 实测：reserved[] 非 0 → 1（两侧一致）。
  EXPECT_SAME_RC("reserved[] 脏", r.official.pool_create(&pool_o, &po),
                 r.ours.pool_create(&pool_u, &pu));
}

TEST(MempoolCreate, NullArgumentsMatch) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  // poolProps == NULL
  {
    cudaMemPool_t pool_o = nullptr;
    cudaMemPool_t pool_u = nullptr;
    EXPECT_SAME_RC("poolProps=NULL", r.official.pool_create(&pool_o, nullptr),
                   r.ours.pool_create(&pool_u, nullptr));
  }
  // memPool == NULL
  {
    const cudaMemPoolProps po = MakeProps(1, 0, 1, 0);
    const cudaMemPoolProps pu = MakeProps(1, 0, 1, 0);
    EXPECT_SAME_RC("memPool=NULL", r.official.pool_create(nullptr, &po),
                   r.ours.pool_create(nullptr, &pu));
  }
  // **两个同时非法**：memPool=NULL + poolProps=NULL
  EXPECT_SAME_RC("DOUBLE 两个都 NULL", r.official.pool_create(nullptr, nullptr),
                 r.ours.pool_create(nullptr, nullptr));
  // **两个同时非法**：memPool=NULL + allocType=99
  {
    const cudaMemPoolProps po = MakeProps(99, 0, 1, 0);
    const cudaMemPoolProps pu = MakeProps(99, 0, 1, 0);
    EXPECT_SAME_RC("DOUBLE memPool=NULL+allocType=99",
                   r.official.pool_create(nullptr, &po), r.ours.pool_create(nullptr, &pu));
  }
}

TEST(MempoolCreate, Win32SecurityAttributesIgnoredOnLinux) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  cudaMemPoolProps po = MakeProps(1, 0, 1, 0);
  cudaMemPoolProps pu = MakeProps(1, 0, 1, 0);
  po.win32SecurityAttributes = reinterpret_cast<void*>(0x1000);
  pu.win32SecurityAttributes = reinterpret_cast<void*>(0x1000);
  cudaMemPool_t pool_o = nullptr;
  cudaMemPool_t pool_u = nullptr;
  // 实测：Linux 上被忽略 → 0（两侧一致）。
  EXPECT_SAME_RC("win32SecurityAttributes 非 NULL", r.official.pool_create(&pool_o, &po),
                 r.ours.pool_create(&pool_u, &pu));
  if (pool_o != nullptr) {
    EXPECT_EQ(static_cast<int>(r.official.pool_destroy(pool_o)), kSuccess);
  }
  if (pool_u != nullptr) {
    EXPECT_EQ(static_cast<int>(r.ours.pool_destroy(pool_u)), kSuccess);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 六、cudaMemPoolDestroy
// ════════════════════════════════════════════════════════════════════════════

TEST(MempoolDestroy, NormalAndNullMatch) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  cudaMemPool_t po = MakePool(r.official);
  cudaMemPool_t pu = MakePool(r.ours);
  ASSERT_TRUE(po != nullptr);
  ASSERT_TRUE(pu != nullptr);
  EXPECT_SAME_RC("正常销毁", r.official.pool_destroy(po), r.ours.pool_destroy(pu));
  // pool == NULL → 1
  EXPECT_SAME_RC("pool=NULL", r.official.pool_destroy(nullptr), r.ours.pool_destroy(nullptr));
}

TEST(MempoolDestroy, DefaultPoolCannotBeDestroyed) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  cudaMemPool_t def_o = nullptr;
  cudaMemPool_t def_u = nullptr;
  ASSERT_EQ(static_cast<int>(r.official.device_get_default_pool(&def_o, 0)), kSuccess);
  ASSERT_EQ(static_cast<int>(r.ours.device_get_default_pool(&def_u, 0)), kSuccess);
  // 实测：销毁默认池 → **1**（会失败）。
  EXPECT_SAME_RC("销毁默认池", r.official.pool_destroy(def_o), r.ours.pool_destroy(def_u));
}

TEST(MempoolDestroy, CurrentPoolCannotBeDestroyed) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  cudaMemPool_t cur_o = nullptr;
  cudaMemPool_t cur_u = nullptr;
  ASSERT_EQ(static_cast<int>(r.official.device_get_pool(&cur_o, 0)), kSuccess);
  ASSERT_EQ(static_cast<int>(r.ours.device_get_pool(&cur_u, 0)), kSuccess);
  // 实测：销毁设备当前池 → 1。
  EXPECT_SAME_RC("销毁设备当前池", r.official.pool_destroy(cur_o), r.ours.pool_destroy(cur_u));
}

// ════════════════════════════════════════════════════════════════════════════
// 七、cudaMemPoolSetAttribute / GetAttribute
// ════════════════════════════════════════════════════════════════════════════

TEST(MempoolAttr, SetAttributeMatrixMatches) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  cudaMemPool_t po = MakePool(r.official);
  cudaMemPool_t pu = MakePool(r.ours);
  ASSERT_TRUE(po != nullptr);
  ASSERT_TRUE(pu != nullptr);
  // 实测：可写 = 1/2/3/4/6/8；只读 = 5/7/9..40；0/99/-1 → 1。
  for (int a = 0; a <= 20; ++a) {
    unsigned long long vo = 0;
    unsigned long long vu = 0;
    const int rc_o =
        static_cast<int>(r.official.pool_set_attr(po, static_cast<enum cudaMemPoolAttr>(a), &vo));
    const int rc_u =
        static_cast<int>(r.ours.pool_set_attr(pu, static_cast<enum cudaMemPoolAttr>(a), &vu));
    if (rc_o != rc_u) {
      ::opencuda::test::ReportFailure(
          __FILE__, __LINE__,
          "cudaMemPoolSetAttribute 两侧返回码不同 [attr=" + std::to_string(a) +
              "]: 官方=" + std::to_string(rc_o) + " 我们=" + std::to_string(rc_u));
    }
  }
  // 越界 attr
  {
    unsigned long long vo = 0;
    unsigned long long vu = 0;
    EXPECT_SAME_RC("attr=99", r.official.pool_set_attr(po, static_cast<enum cudaMemPoolAttr>(99), &vo),
                   r.ours.pool_set_attr(pu, static_cast<enum cudaMemPoolAttr>(99), &vu));
    EXPECT_SAME_RC("attr=-1", r.official.pool_set_attr(po, static_cast<enum cudaMemPoolAttr>(-1), &vo),
                   r.ours.pool_set_attr(pu, static_cast<enum cudaMemPoolAttr>(-1), &vu));
  }
  // pool == NULL
  {
    unsigned long long vo = 0;
    unsigned long long vu = 0;
    EXPECT_SAME_RC("pool=NULL",
                   r.official.pool_set_attr(nullptr, cudaMemPoolAttrReleaseThreshold, &vo),
                   r.ours.pool_set_attr(nullptr, cudaMemPoolAttrReleaseThreshold, &vu));
  }
  // **两个同时非法**：pool=NULL + attr=99
  {
    unsigned long long vo = 0;
    unsigned long long vu = 0;
    EXPECT_SAME_RC("DOUBLE pool=NULL+attr=99",
                   r.official.pool_set_attr(nullptr, static_cast<enum cudaMemPoolAttr>(99), &vo),
                   r.ours.pool_set_attr(nullptr, static_cast<enum cudaMemPoolAttr>(99), &vu));
  }
  EXPECT_EQ(static_cast<int>(r.official.pool_destroy(po)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.pool_destroy(pu)), kSuccess);
}

TEST(MempoolAttr, SetAttributeNullValueDoesNotCrash) {
  // ⚠️ 官方与驱动在 value==NULL 时**都段错误** → 本用例**只调我们那侧**。
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  cudaMemPool_t pu = MakePool(r.ours);
  ASSERT_TRUE(pu != nullptr);
  // 合法 attr + NULL value
  EXPECT_EQ(static_cast<int>(r.ours.pool_set_attr(pu, cudaMemPoolAttrReleaseThreshold, nullptr)),
            kInvalidValue);
  // attr=99 + NULL value（官方崩；我们返回 1）
  EXPECT_EQ(static_cast<int>(
                r.ours.pool_set_attr(pu, static_cast<enum cudaMemPoolAttr>(99), nullptr)),
            kInvalidValue);
  // **两个同时非法**：pool=NULL + value=NULL（官方返回 1，不崩）
  EXPECT_EQ(static_cast<int>(
                r.ours.pool_set_attr(nullptr, cudaMemPoolAttrReleaseThreshold, nullptr)),
            kInvalidValue);
  EXPECT_EQ(static_cast<int>(r.ours.pool_destroy(pu)), kSuccess);
}

TEST(MempoolAttr, GetAttributeMatrixMatches) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  cudaMemPool_t po = MakePool(r.official);
  cudaMemPool_t pu = MakePool(r.ours);
  ASSERT_TRUE(po != nullptr);
  ASSERT_TRUE(pu != nullptr);
  // 实测：合法 attr 范围 = **1..15**；0 与 ≥16 → 1。
  // 写入宽度：1/2/3/9..15 写 4 字节；4..8 写 8 字节 → 两侧必须写**同样多**字节。
  for (int a = 0; a <= 20; ++a) {
    unsigned char buf_o[16];
    unsigned char buf_u[16];
    std::memset(buf_o, 0xA5, sizeof(buf_o));
    std::memset(buf_u, 0xA5, sizeof(buf_u));
    const int rc_o = static_cast<int>(
        r.official.pool_get_attr(po, static_cast<enum cudaMemPoolAttr>(a), buf_o));
    const int rc_u =
        static_cast<int>(r.ours.pool_get_attr(pu, static_cast<enum cudaMemPoolAttr>(a), buf_u));
    if (rc_o != rc_u) {
      ::opencuda::test::ReportFailure(
          __FILE__, __LINE__,
          "cudaMemPoolGetAttribute 两侧返回码不同 [attr=" + std::to_string(a) +
              "]: 官方=" + std::to_string(rc_o) + " 我们=" + std::to_string(rc_u));
      continue;
    }
    if (rc_o != kSuccess) {
      continue;
    }
    if (std::memcmp(buf_o, buf_u, sizeof(buf_o)) != 0) {
      ::opencuda::test::ReportFailure(
          __FILE__, __LINE__,
          "cudaMemPoolGetAttribute 出参不同 [attr=" + std::to_string(a) + "]");
    }
  }
  // attr=99 / -1
  {
    unsigned long long vo = 0;
    unsigned long long vu = 0;
    EXPECT_SAME_RC("attr=99",
                   r.official.pool_get_attr(po, static_cast<enum cudaMemPoolAttr>(99), &vo),
                   r.ours.pool_get_attr(pu, static_cast<enum cudaMemPoolAttr>(99), &vu));
    EXPECT_SAME_RC("attr=-1",
                   r.official.pool_get_attr(po, static_cast<enum cudaMemPoolAttr>(-1), &vo),
                   r.ours.pool_get_attr(pu, static_cast<enum cudaMemPoolAttr>(-1), &vu));
  }
  // value == NULL → 1（官方**不崩**）
  EXPECT_SAME_RC("value=NULL",
                 r.official.pool_get_attr(po, cudaMemPoolAttrReleaseThreshold, nullptr),
                 r.ours.pool_get_attr(pu, cudaMemPoolAttrReleaseThreshold, nullptr));
  // pool == NULL → 1
  {
    unsigned long long vo = 0;
    unsigned long long vu = 0;
    EXPECT_SAME_RC("pool=NULL",
                   r.official.pool_get_attr(nullptr, cudaMemPoolAttrReleaseThreshold, &vo),
                   r.ours.pool_get_attr(nullptr, cudaMemPoolAttrReleaseThreshold, &vu));
  }
  // **两个同时非法**：attr=99 + value=NULL
  EXPECT_SAME_RC("DOUBLE attr=99+value=NULL",
                 r.official.pool_get_attr(po, static_cast<enum cudaMemPoolAttr>(99), nullptr),
                 r.ours.pool_get_attr(pu, static_cast<enum cudaMemPoolAttr>(99), nullptr));
  // **三个同时非法**
  EXPECT_SAME_RC("TRIPLE",
                 r.official.pool_get_attr(nullptr, static_cast<enum cudaMemPoolAttr>(99), nullptr),
                 r.ours.pool_get_attr(nullptr, static_cast<enum cudaMemPoolAttr>(99), nullptr));
  EXPECT_EQ(static_cast<int>(r.official.pool_destroy(po)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.pool_destroy(pu)), kSuccess);
}

TEST(MempoolAttr, GetAttributeWriteWidthMatches) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  cudaMemPool_t po = MakePool(r.official);
  cudaMemPool_t pu = MakePool(r.ours);
  ASSERT_TRUE(po != nullptr);
  ASSERT_TRUE(pu != nullptr);
  // 实测：attr 1/2/3/9..15 写 **4** 字节；attr 4..8 写 **8** 字节。
  for (int a = 1; a <= 15; ++a) {
    unsigned char buf_o[16];
    unsigned char buf_u[16];
    std::memset(buf_o, 0xA5, sizeof(buf_o));
    std::memset(buf_u, 0xA5, sizeof(buf_u));
    const int rc_o = static_cast<int>(
        r.official.pool_get_attr(po, static_cast<enum cudaMemPoolAttr>(a), buf_o));
    const int rc_u =
        static_cast<int>(r.ours.pool_get_attr(pu, static_cast<enum cudaMemPoolAttr>(a), buf_u));
    if (rc_o != kSuccess || rc_u != kSuccess) {
      continue;
    }
    int width_o = 0;
    int width_u = 0;
    for (int i = 0; i < 16; ++i) {
      if (buf_o[i] != 0xA5) width_o = i + 1;
      if (buf_u[i] != 0xA5) width_u = i + 1;
    }
    if (width_o != width_u) {
      ::opencuda::test::ReportFailure(
          __FILE__, __LINE__,
          "cudaMemPoolGetAttribute 写入宽度不同 [attr=" + std::to_string(a) +
              "]: 官方=" + std::to_string(width_o) + " 我们=" + std::to_string(width_u));
    }
  }
  EXPECT_EQ(static_cast<int>(r.official.pool_destroy(po)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.pool_destroy(pu)), kSuccess);
}

TEST(MempoolAttr, GetAttributeDefaultsMatch) {
  // §九.4：池属性的默认值。⚠️ 数值可能随运行时变化 → 只比「两侧相等」，不钉死。
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  cudaMemPool_t po = MakePool(r.official);
  cudaMemPool_t pu = MakePool(r.ours);
  ASSERT_TRUE(po != nullptr);
  ASSERT_TRUE(pu != nullptr);
  for (int a = 1; a <= 8; ++a) {
    unsigned long long vo = 0xDEADBEEFDEADBEEFull;
    unsigned long long vu = 0xDEADBEEFDEADBEEFull;
    const int rc_o = static_cast<int>(
        r.official.pool_get_attr(po, static_cast<enum cudaMemPoolAttr>(a), &vo));
    const int rc_u =
        static_cast<int>(r.ours.pool_get_attr(pu, static_cast<enum cudaMemPoolAttr>(a), &vu));
    EXPECT_EQ(rc_o, kSuccess);
    EXPECT_EQ(rc_u, kSuccess);
    EXPECT_EQ(vo, vu);
  }
  EXPECT_EQ(static_cast<int>(r.official.pool_destroy(po)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.pool_destroy(pu)), kSuccess);
}

// ════════════════════════════════════════════════════════════════════════════
// 八、cudaMemPoolTrimTo
// ════════════════════════════════════════════════════════════════════════════

TEST(MempoolTrim, MatchesOfficial) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  cudaMemPool_t po = MakePool(r.official);
  cudaMemPool_t pu = MakePool(r.ours);
  ASSERT_TRUE(po != nullptr);
  ASSERT_TRUE(pu != nullptr);
  EXPECT_SAME_RC("minBytesToKeep=0", r.official.pool_trim(po, 0), r.ours.pool_trim(pu, 0));
  EXPECT_SAME_RC("minBytesToKeep=SIZE_MAX", r.official.pool_trim(po, (size_t)-1),
                 r.ours.pool_trim(pu, (size_t)-1));
  EXPECT_SAME_RC("pool=NULL", r.official.pool_trim(nullptr, 0), r.ours.pool_trim(nullptr, 0));
  EXPECT_EQ(static_cast<int>(r.official.pool_destroy(po)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.pool_destroy(pu)), kSuccess);
}

TEST(MempoolTrim, DefaultPoolCanBeTrimmed) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  cudaMemPool_t def_o = nullptr;
  cudaMemPool_t def_u = nullptr;
  ASSERT_EQ(static_cast<int>(r.official.device_get_default_pool(&def_o, 0)), kSuccess);
  ASSERT_EQ(static_cast<int>(r.ours.device_get_default_pool(&def_u, 0)), kSuccess);
  // 实测：默认池 trim → 0（与「销毁默认池 → 1」不同）。
  EXPECT_SAME_RC("默认池 trim", r.official.pool_trim(def_o, 0), r.ours.pool_trim(def_u, 0));
}

// ════════════════════════════════════════════════════════════════════════════
// 九、cudaMemPoolSetAccess / GetAccess
// ════════════════════════════════════════════════════════════════════════════

TEST(MempoolAccess, SetAccessMatrixMatches) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  cudaMemPool_t po = MakePool(r.official);
  cudaMemPool_t pu = MakePool(r.ours);
  ASSERT_TRUE(po != nullptr);
  ASSERT_TRUE(pu != nullptr);
  // flags 矩阵（实测：0 → 101；1 → 801；2/4/5/99/-1 → 1；3 → 0）
  for (int f : {0, 1, 2, 3, 4, 5, 99, -1}) {
    const cudaMemAccessDesc d = MakeDesc(1 /*Device*/, 0, f);
    const int rc_o = static_cast<int>(r.official.pool_set_access(po, &d, 1));
    const int rc_u = static_cast<int>(r.ours.pool_set_access(pu, &d, 1));
    if (rc_o != rc_u) {
      ::opencuda::test::ReportFailure(
          __FILE__, __LINE__,
          "cudaMemPoolSetAccess 两侧返回码不同 [flags=" + std::to_string(f) +
              "]: 官方=" + std::to_string(rc_o) + " 我们=" + std::to_string(rc_u));
    }
  }
  // location 矩阵
  struct LocRow {
    int type;
    int id;
  };
  const LocRow locs[] = {{1, 0}, {1, 99}, {1, -1}, {2, 0}, {0, 0}, {3, 0}, {99, 0}, {99, 99}};
  for (const LocRow& row : locs) {
    const cudaMemAccessDesc d = MakeDesc(row.type, row.id, 3);
    const int rc_o = static_cast<int>(r.official.pool_set_access(po, &d, 1));
    const int rc_u = static_cast<int>(r.ours.pool_set_access(pu, &d, 1));
    if (rc_o != rc_u) {
      ::opencuda::test::ReportFailure(
          __FILE__, __LINE__,
          "cudaMemPoolSetAccess 两侧返回码不同 [loc.type=" + std::to_string(row.type) +
              " loc.id=" + std::to_string(row.id) + "]: 官方=" + std::to_string(rc_o) +
              " 我们=" + std::to_string(rc_u));
    }
  }
  // **两个同时非法**：location.type=99 + flags=99
  {
    const cudaMemAccessDesc d = MakeDesc(99, 0, 99);
    EXPECT_SAME_RC("DOUBLE loc.type=99+flags=99",
                   r.official.pool_set_access(po, &d, 1), r.ours.pool_set_access(pu, &d, 1));
  }
  // **两个同时非法**：location.id=99 + flags=99
  {
    const cudaMemAccessDesc d = MakeDesc(1, 99, 99);
    EXPECT_SAME_RC("DOUBLE loc.id=99+flags=99",
                   r.official.pool_set_access(po, &d, 1), r.ours.pool_set_access(pu, &d, 1));
  }
  // count 矩阵（⚠️ 不测 count ≥ 1<<20：官方会越界读后崩）
  for (size_t n : {(size_t)0, (size_t)1, (size_t)2, (size_t)4, (size_t)8, (size_t)16,
                   (size_t)64, (size_t)1024}) {
    std::vector<cudaMemAccessDesc> descs(n > 0 ? n : 1);
    for (size_t i = 0; i < descs.size(); ++i) {
      descs[i] = MakeDesc(1, 0, 3);
    }
    const int rc_o = static_cast<int>(r.official.pool_set_access(po, descs.data(), n));
    const int rc_u = static_cast<int>(r.ours.pool_set_access(pu, descs.data(), n));
    if (rc_o != rc_u) {
      ::opencuda::test::ReportFailure(
          __FILE__, __LINE__,
          "cudaMemPoolSetAccess 两侧返回码不同 [count=" + std::to_string(n) +
              "]: 官方=" + std::to_string(rc_o) + " 我们=" + std::to_string(rc_u));
    }
  }
  // pool == NULL
  {
    const cudaMemAccessDesc d = MakeDesc(1, 0, 3);
    EXPECT_SAME_RC("pool=NULL", r.official.pool_set_access(nullptr, &d, 1),
                   r.ours.pool_set_access(nullptr, &d, 1));
  }
  // **两个同时非法**：pool=NULL + count=0（合法 descList）
  {
    const cudaMemAccessDesc d = MakeDesc(1, 0, 3);
    EXPECT_SAME_RC("DOUBLE pool=NULL+count=0",
                   r.official.pool_set_access(nullptr, &d, 0),
                   r.ours.pool_set_access(nullptr, &d, 0));
  }
  EXPECT_EQ(static_cast<int>(r.official.pool_destroy(po)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.pool_destroy(pu)), kSuccess);
}

// ⚠️ **本批唯一一处「官方 ≠ 驱动」的显式修正** —— 必须有专门的回归用例。
TEST(MempoolAccess, NullDescListWithZeroCountIsSuccessOnBothSides) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  cudaMemPool_t po = MakePool(r.official);
  cudaMemPool_t pu = MakePool(r.ours);
  ASSERT_TRUE(po != nullptr);
  ASSERT_TRUE(pu != nullptr);
  // 实测（重复验证两次）：
  //   官方 `cudaMemPoolSetAccess(合法池, NULL, 0)` → **0**（纯 no-op）
  //   驱动 `cuMemPoolSetAccess(合法池, NULL, 0)`   → **1**
  // → 我们必须短路返回 cudaSuccess（否则会与官方不一致）。
  EXPECT_EQ(static_cast<int>(r.official.pool_set_access(po, nullptr, 0)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.pool_set_access(pu, nullptr, 0)), kSuccess);
  // 状态没被改动：GetAccess 仍是默认的 3（ProtReadWrite）。
  {
    enum cudaMemAccessFlags flags = static_cast<enum cudaMemAccessFlags>(0x5A);
    cudaMemLocation loc = MakeLoc(1, 0);
    EXPECT_EQ(static_cast<int>(r.ours.pool_get_access(&flags, pu, &loc)), kSuccess);
    EXPECT_EQ(static_cast<int>(flags), 3);
  }
  // ⚠️ **不能无条件短路**：`cudaMemPoolSetAccess(NULL, NULL, 0)` 官方返回 **1**。
  EXPECT_SAME_RC("pool=NULL + NULL desc + count=0",
                 r.official.pool_set_access(nullptr, nullptr, 0),
                 r.ours.pool_set_access(nullptr, nullptr, 0));
  // 之后正常的 SetAccess 仍然成功（官方那次是纯 no-op，没破坏状态）。
  {
    const cudaMemAccessDesc d = MakeDesc(1, 0, 3);
    EXPECT_EQ(static_cast<int>(r.official.pool_set_access(po, &d, 1)), kSuccess);
    EXPECT_EQ(static_cast<int>(r.ours.pool_set_access(pu, &d, 1)), kSuccess);
  }
  EXPECT_EQ(static_cast<int>(r.official.pool_destroy(po)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.pool_destroy(pu)), kSuccess);
}

TEST(MempoolAccess, NullDescListWithNonZeroCountDoesNotCrash) {
  // ⚠️ 官方在 `descList==NULL && count!=0` 时**段错误** → 只调我们那侧。
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  cudaMemPool_t pu = MakePool(r.ours);
  ASSERT_TRUE(pu != nullptr);
  // 合法池 + NULL desc + count=1 → 我们返回 1（不崩）。
  EXPECT_EQ(static_cast<int>(r.ours.pool_set_access(pu, nullptr, 1)), kInvalidValue);
  // pool=NULL + NULL desc + count=1 → 1（不崩）。
  EXPECT_EQ(static_cast<int>(r.ours.pool_set_access(nullptr, nullptr, 1)), kInvalidValue);
  EXPECT_EQ(static_cast<int>(r.ours.pool_destroy(pu)), kSuccess);
}

TEST(MempoolAccess, GetAccessMatches) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  cudaMemPool_t po = MakePool(r.official);
  cudaMemPool_t pu = MakePool(r.ours);
  ASSERT_TRUE(po != nullptr);
  ASSERT_TRUE(pu != nullptr);
  // 先设成 ReadWrite
  {
    const cudaMemAccessDesc d = MakeDesc(1, 0, 3);
    EXPECT_EQ(static_cast<int>(r.official.pool_set_access(po, &d, 1)), kSuccess);
    EXPECT_EQ(static_cast<int>(r.ours.pool_set_access(pu, &d, 1)), kSuccess);
  }
  // 成功路径：*flags = 3；location 不被改
  {
    enum cudaMemAccessFlags fo = static_cast<enum cudaMemAccessFlags>(0x5A);
    enum cudaMemAccessFlags fu = static_cast<enum cudaMemAccessFlags>(0x5A);
    cudaMemLocation lo = MakeLoc(1, 0);
    cudaMemLocation lu = MakeLoc(1, 0);
    EXPECT_SAME_RC("normal", r.official.pool_get_access(&fo, po, &lo),
                   r.ours.pool_get_access(&fu, pu, &lu));
    EXPECT_EQ(static_cast<int>(fo), static_cast<int>(fu));
    // location 出参不被改
    EXPECT_EQ(static_cast<int>(lo.type), 1);
    EXPECT_EQ(lo.id, 0);
    EXPECT_EQ(static_cast<int>(lu.type), 1);
    EXPECT_EQ(lu.id, 0);
  }
  // location == NULL → 1，且 *flags 保持原值
  {
    enum cudaMemAccessFlags fo = static_cast<enum cudaMemAccessFlags>(0x5A);
    enum cudaMemAccessFlags fu = static_cast<enum cudaMemAccessFlags>(0x5A);
    EXPECT_SAME_RC("location=NULL", r.official.pool_get_access(&fo, po, nullptr),
                   r.ours.pool_get_access(&fu, pu, nullptr));
    EXPECT_EQ(static_cast<int>(fo), 0x5A);
    EXPECT_EQ(static_cast<int>(fu), 0x5A);
  }
  // **两个同时非法**：flags=NULL + location=NULL
  EXPECT_SAME_RC("DOUBLE flags=NULL+location=NULL",
                 r.official.pool_get_access(nullptr, po, nullptr),
                 r.ours.pool_get_access(nullptr, pu, nullptr));
  // pool == NULL
  {
    enum cudaMemAccessFlags fo = static_cast<enum cudaMemAccessFlags>(0x5A);
    enum cudaMemAccessFlags fu = static_cast<enum cudaMemAccessFlags>(0x5A);
    cudaMemLocation lo = MakeLoc(1, 0);
    cudaMemLocation lu = MakeLoc(1, 0);
    EXPECT_SAME_RC("pool=NULL", r.official.pool_get_access(&fo, nullptr, &lo),
                   r.ours.pool_get_access(&fu, nullptr, &lu));
  }
  // **三个同时非法**
  EXPECT_SAME_RC("TRIPLE 全 NULL", r.official.pool_get_access(nullptr, nullptr, nullptr),
                 r.ours.pool_get_access(nullptr, nullptr, nullptr));
  // location.type / id 非法 → 1，*flags 保持原值
  for (int t : {99, 0}) {
    for (int id : {0, 99, -1}) {
      enum cudaMemAccessFlags fo = static_cast<enum cudaMemAccessFlags>(0x5A);
      enum cudaMemAccessFlags fu = static_cast<enum cudaMemAccessFlags>(0x5A);
      cudaMemLocation lo = MakeLoc(t, id);
      cudaMemLocation lu = MakeLoc(t, id);
      const int rc_o = static_cast<int>(r.official.pool_get_access(&fo, po, &lo));
      const int rc_u = static_cast<int>(r.ours.pool_get_access(&fu, pu, &lu));
      if (rc_o != rc_u) {
        ::opencuda::test::ReportFailure(
            __FILE__, __LINE__,
            "cudaMemPoolGetAccess 两侧返回码不同 [loc.type=" + std::to_string(t) +
                " loc.id=" + std::to_string(id) + "]: 官方=" + std::to_string(rc_o) +
                " 我们=" + std::to_string(rc_u));
      }
      EXPECT_EQ(static_cast<int>(fo), static_cast<int>(fu));
      // location 出参不被改
      EXPECT_EQ(static_cast<int>(lo.type), t);
      EXPECT_EQ(lo.id, id);
      EXPECT_EQ(static_cast<int>(lu.type), t);
      EXPECT_EQ(lu.id, id);
    }
  }
  // location.type = Host → 0，*flags = 0（ProtNone）
  {
    enum cudaMemAccessFlags fo = static_cast<enum cudaMemAccessFlags>(0x5A);
    enum cudaMemAccessFlags fu = static_cast<enum cudaMemAccessFlags>(0x5A);
    cudaMemLocation lo = MakeLoc(2, 0);
    cudaMemLocation lu = MakeLoc(2, 0);
    EXPECT_SAME_RC("location.type=Host", r.official.pool_get_access(&fo, po, &lo),
                   r.ours.pool_get_access(&fu, pu, &lu));
    EXPECT_EQ(static_cast<int>(fo), static_cast<int>(fu));
  }
  EXPECT_EQ(static_cast<int>(r.official.pool_destroy(po)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.pool_destroy(pu)), kSuccess);
}

TEST(MempoolAccess, GetAccessNullFlagsDoesNotCrash) {
  // ⚠️ 官方在 `flags==NULL` 时**段错误** → 只调我们那侧。
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  cudaMemPool_t pu = MakePool(r.ours);
  ASSERT_TRUE(pu != nullptr);
  cudaMemLocation loc = MakeLoc(1, 0);
  EXPECT_EQ(static_cast<int>(r.ours.pool_get_access(nullptr, pu, &loc)), kInvalidValue);
  EXPECT_EQ(static_cast<int>(r.ours.pool_destroy(pu)), kSuccess);
}

TEST(MempoolAccess, GetAccessOnNeverSetPoolReturnsDefault) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  cudaMemPool_t po = MakePool(r.official);
  cudaMemPool_t pu = MakePool(r.ours);
  ASSERT_TRUE(po != nullptr);
  ASSERT_TRUE(pu != nullptr);
  // 实测：从未 SetAccess 过的池 → 0，*flags = 3（默认 ProtReadWrite）。
  enum cudaMemAccessFlags fo = static_cast<enum cudaMemAccessFlags>(0x5A);
  enum cudaMemAccessFlags fu = static_cast<enum cudaMemAccessFlags>(0x5A);
  cudaMemLocation lo = MakeLoc(1, 0);
  cudaMemLocation lu = MakeLoc(1, 0);
  EXPECT_SAME_RC("从未 SetAccess", r.official.pool_get_access(&fo, po, &lo),
                 r.ours.pool_get_access(&fu, pu, &lu));
  EXPECT_EQ(static_cast<int>(fo), static_cast<int>(fu));
  EXPECT_EQ(static_cast<int>(r.official.pool_destroy(po)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.pool_destroy(pu)), kSuccess);
}

// ════════════════════════════════════════════════════════════════════════════
// 十、导入 / 导出（4 个符号）
//
// ⚠️ **本机 `cudaDevAttrMemPoolSupportedHandleTypes == 0x0`**
//   → 这 4 个符号在本机**全部失败**，正常路径无法验证。
//   我们仍然测「两侧的失败码逐字一致」（这是本机能验的全部）。
// ════════════════════════════════════════════════════════════════════════════

TEST(MempoolShare, ExportPointerMatches) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  cudaStream_t so = nullptr, su = nullptr;
  ASSERT_EQ(static_cast<int>(r.official.stream_create(&so)), kSuccess);
  ASSERT_EQ(static_cast<int>(r.ours.stream_create(&su)), kSuccess);
  cudaMemPool_t po = MakePool(r.official);
  cudaMemPool_t pu = MakePool(r.ours);
  ASSERT_TRUE(po != nullptr);
  ASSERT_TRUE(pu != nullptr);
  void* ptr_o = nullptr;
  void* ptr_u = nullptr;
  ASSERT_EQ(static_cast<int>(r.official.malloc_from_pool(&ptr_o, 4096, po, so)), kSuccess);
  ASSERT_EQ(static_cast<int>(r.ours.malloc_from_pool(&ptr_u, 4096, pu, su)), kSuccess);
  ASSERT_EQ(static_cast<int>(r.official.stream_sync(so)), kSuccess);
  ASSERT_EQ(static_cast<int>(r.ours.stream_sync(su)), kSuccess);

  // 正常（本机必然失败 → 1）
  {
    cudaMemPoolPtrExportData eo;
    cudaMemPoolPtrExportData eu;
    std::memset(&eo, 0xEE, sizeof(eo));
    std::memset(&eu, 0xEE, sizeof(eu));
    EXPECT_SAME_RC("normal(本机无 handle type 支持)",
                   r.official.pool_export_ptr(&eo, ptr_o), r.ours.pool_export_ptr(&eu, ptr_u));
    // 失败时出参**一个字节都不写**（两侧一致）。
    EXPECT_EQ(std::memcmp(&eo, &eu, sizeof(eo)), 0);
  }
  // ptr == NULL
  {
    cudaMemPoolPtrExportData eo;
    cudaMemPoolPtrExportData eu;
    std::memset(&eo, 0xEE, sizeof(eo));
    std::memset(&eu, 0xEE, sizeof(eu));
    EXPECT_SAME_RC("ptr=NULL", r.official.pool_export_ptr(&eo, nullptr),
                   r.ours.pool_export_ptr(&eu, nullptr));
  }
  // exportData == NULL
  EXPECT_SAME_RC("exportData=NULL", r.official.pool_export_ptr(nullptr, ptr_o),
                 r.ours.pool_export_ptr(nullptr, ptr_u));
  // **两个同时非法**
  EXPECT_SAME_RC("DOUBLE 两个都 NULL", r.official.pool_export_ptr(nullptr, nullptr),
                 r.ours.pool_export_ptr(nullptr, nullptr));
  // 主机指针
  {
    int host = 0;
    cudaMemPoolPtrExportData eo;
    cudaMemPoolPtrExportData eu;
    std::memset(&eo, 0xEE, sizeof(eo));
    std::memset(&eu, 0xEE, sizeof(eu));
    EXPECT_SAME_RC("ptr=主机栈指针", r.official.pool_export_ptr(&eo, &host),
                   r.ours.pool_export_ptr(&eu, &host));
  }
  EXPECT_EQ(static_cast<int>(r.official.free_async(ptr_o, so)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.free_async(ptr_u, su)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.official.stream_sync(so)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.stream_sync(su)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.official.pool_destroy(po)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.pool_destroy(pu)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.official.stream_destroy(so)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.stream_destroy(su)), kSuccess);
}

TEST(MempoolShare, ImportPointerMatches) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  cudaMemPool_t po = MakePool(r.official);
  cudaMemPool_t pu = MakePool(r.ours);
  ASSERT_TRUE(po != nullptr);
  ASSERT_TRUE(pu != nullptr);
  cudaMemPoolPtrExportData eo;
  cudaMemPoolPtrExportData eu;
  std::memset(&eo, 0, sizeof(eo));
  std::memset(&eu, 0, sizeof(eu));
  // exportData == NULL
  {
    void* io = nullptr;
    void* iu = nullptr;
    EXPECT_SAME_RC("exportData=NULL", r.official.pool_import_ptr(&io, po, nullptr),
                   r.ours.pool_import_ptr(&iu, pu, nullptr));
  }
  // ptr == NULL
  EXPECT_SAME_RC("ptr=NULL", r.official.pool_import_ptr(nullptr, po, &eo),
                 r.ours.pool_import_ptr(nullptr, pu, &eu));
  // **两个同时非法**
  EXPECT_SAME_RC("DOUBLE ptr=NULL+exportData=NULL",
                 r.official.pool_import_ptr(nullptr, po, nullptr),
                 r.ours.pool_import_ptr(nullptr, pu, nullptr));
  // pool == NULL
  {
    void* io = nullptr;
    void* iu = nullptr;
    EXPECT_SAME_RC("pool=NULL", r.official.pool_import_ptr(&io, nullptr, &eo),
                   r.ours.pool_import_ptr(&iu, nullptr, &eu));
  }
  // **两个同时非法**：pool=NULL + exportData=NULL
  {
    void* io = nullptr;
    void* iu = nullptr;
    EXPECT_SAME_RC("DOUBLE pool=NULL+exportData=NULL",
                   r.official.pool_import_ptr(&io, nullptr, nullptr),
                   r.ours.pool_import_ptr(&iu, nullptr, nullptr));
  }
  // **三个同时非法**
  EXPECT_SAME_RC("TRIPLE", r.official.pool_import_ptr(nullptr, nullptr, nullptr),
                 r.ours.pool_import_ptr(nullptr, nullptr, nullptr));
  // exportData 全 0
  {
    void* io = nullptr;
    void* iu = nullptr;
    EXPECT_SAME_RC("exportData 全 0", r.official.pool_import_ptr(&io, po, &eo),
                   r.ours.pool_import_ptr(&iu, pu, &eu));
    // 失败时 `*ptr` 不被写（两侧一致）
    EXPECT_TRUE(io == nullptr);
    EXPECT_TRUE(iu == nullptr);
  }
  EXPECT_EQ(static_cast<int>(r.official.pool_destroy(po)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.pool_destroy(pu)), kSuccess);
}

TEST(MempoolShare, ExportToShareableHandleMatches) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  cudaMemPool_t po = MakePool(r.official);
  cudaMemPool_t pu = MakePool(r.ours);
  ASSERT_TRUE(po != nullptr);
  ASSERT_TRUE(pu != nullptr);
  // handleType 矩阵（本机全部失败）
  for (int t : {0, 1, 2, 4, 8, 99}) {
    unsigned char buf_o[256];
    unsigned char buf_u[256];
    std::memset(buf_o, 0xA5, sizeof(buf_o));
    std::memset(buf_u, 0xA5, sizeof(buf_u));
    const int rc_o = static_cast<int>(r.official.pool_export_handle(
        buf_o, po, static_cast<enum cudaMemAllocationHandleType>(t), 0));
    const int rc_u = static_cast<int>(r.ours.pool_export_handle(
        buf_u, pu, static_cast<enum cudaMemAllocationHandleType>(t), 0));
    if (rc_o != rc_u) {
      ::opencuda::test::ReportFailure(
          __FILE__, __LINE__,
          "cudaMemPoolExportToShareableHandle 两侧返回码不同 [handleType=" +
              std::to_string(t) + "]: 官方=" + std::to_string(rc_o) +
              " 我们=" + std::to_string(rc_u));
    }
    // §九.2：失败时官方**一个字节都不写** → 我们也不写。
    EXPECT_EQ(std::memcmp(buf_o, buf_u, sizeof(buf_o)), 0);
  }
  // shareableHandle == NULL
  EXPECT_SAME_RC("handle=NULL",
                 r.official.pool_export_handle(nullptr, po,
                                               cudaMemHandleTypePosixFileDescriptor, 0),
                 r.ours.pool_export_handle(nullptr, pu, cudaMemHandleTypePosixFileDescriptor, 0));
  // **两个同时非法**：handleType=99 + handle=NULL
  EXPECT_SAME_RC("DOUBLE handleType=99+handle=NULL",
                 r.official.pool_export_handle(nullptr, po,
                                               static_cast<enum cudaMemAllocationHandleType>(99),
                                               0),
                 r.ours.pool_export_handle(nullptr, pu,
                                           static_cast<enum cudaMemAllocationHandleType>(99), 0));
  // pool == NULL
  {
    unsigned char buf_o[64];
    unsigned char buf_u[64];
    std::memset(buf_o, 0, sizeof(buf_o));
    std::memset(buf_u, 0, sizeof(buf_u));
    EXPECT_SAME_RC("pool=NULL",
                   r.official.pool_export_handle(buf_o, nullptr,
                                                 cudaMemHandleTypePosixFileDescriptor, 0),
                   r.ours.pool_export_handle(buf_u, nullptr,
                                             cudaMemHandleTypePosixFileDescriptor, 0));
  }
  // **三个同时非法**
  EXPECT_SAME_RC("TRIPLE",
                 r.official.pool_export_handle(nullptr, nullptr,
                                               static_cast<enum cudaMemAllocationHandleType>(99),
                                               0),
                 r.ours.pool_export_handle(nullptr, nullptr,
                                           static_cast<enum cudaMemAllocationHandleType>(99), 0));
  // ⚠️ 宽度陷阱：flags 是 unsigned int(4) → 驱动是 unsigned long long(8)，必须零扩展。
  for (unsigned int f : {0u, 1u, 0x80000000u, 0xFFFFFFFFu}) {
    unsigned char buf_o[64];
    unsigned char buf_u[64];
    std::memset(buf_o, 0, sizeof(buf_o));
    std::memset(buf_u, 0, sizeof(buf_u));
    EXPECT_SAME_RC("flags 宽度",
                   r.official.pool_export_handle(buf_o, po,
                                                 cudaMemHandleTypePosixFileDescriptor, f),
                   r.ours.pool_export_handle(buf_u, pu, cudaMemHandleTypePosixFileDescriptor, f));
  }
  EXPECT_EQ(static_cast<int>(r.official.pool_destroy(po)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.pool_destroy(pu)), kSuccess);
}

TEST(MempoolShare, ExportToShareableHandleWritesNothingOnThisMachine) {
  // §九.2：本机 `cudaDevAttrMemPoolSupportedHandleTypes == 0`
  //   → 官方返回 1 且**写 0 字节**。我们必须与它一致（不越界写）。
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  cudaMemPool_t pu = MakePool(r.ours);
  ASSERT_TRUE(pu != nullptr);
  for (size_t buf_size : {(size_t)1, (size_t)4, (size_t)8, (size_t)16, (size_t)64,
                          (size_t)128}) {
    const size_t kGuard = 256;
    std::vector<unsigned char> block(buf_size + kGuard, 0xA5);
    const int rc = static_cast<int>(r.ours.pool_export_handle(
        block.data(), pu, cudaMemHandleTypePosixFileDescriptor, 0));
    EXPECT_EQ(rc, kInvalidValue);
    // 哨兵区必须完好（我们没有越界写）。
    bool guard_ok = true;
    for (size_t i = buf_size; i < buf_size + kGuard; ++i) {
      if (block[i] != 0xA5) {
        guard_ok = false;
      }
    }
    EXPECT_TRUE(guard_ok);
  }
  EXPECT_EQ(static_cast<int>(r.ours.pool_destroy(pu)), kSuccess);
}

TEST(MempoolShare, ImportFromShareableHandleMatches) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  int fd = 0;
  // handle == NULL
  {
    cudaMemPool_t pool_o = nullptr;
    cudaMemPool_t pool_u = nullptr;
    EXPECT_SAME_RC("handle=NULL",
                   r.official.pool_import_handle(&pool_o, nullptr,
                                                 cudaMemHandleTypePosixFileDescriptor, 0),
                   r.ours.pool_import_handle(&pool_u, nullptr,
                                             cudaMemHandleTypePosixFileDescriptor, 0));
  }
  // handleType 矩阵
  for (int t : {0, 1, 2, 4, 8, 99}) {
    cudaMemPool_t pool_o = nullptr;
    cudaMemPool_t pool_u = nullptr;
    const int rc_o = static_cast<int>(r.official.pool_import_handle(
        &pool_o, &fd, static_cast<enum cudaMemAllocationHandleType>(t), 0));
    const int rc_u = static_cast<int>(r.ours.pool_import_handle(
        &pool_u, &fd, static_cast<enum cudaMemAllocationHandleType>(t), 0));
    if (rc_o != rc_u) {
      ::opencuda::test::ReportFailure(
          __FILE__, __LINE__,
          "cudaMemPoolImportFromShareableHandle 两侧返回码不同 [handleType=" +
              std::to_string(t) + "]: 官方=" + std::to_string(rc_o) +
              " 我们=" + std::to_string(rc_u));
    }
  }
  // **两个同时非法**：handle=NULL + handleType=99
  {
    cudaMemPool_t pool_o = nullptr;
    cudaMemPool_t pool_u = nullptr;
    EXPECT_SAME_RC("DOUBLE handle=NULL+handleType=99",
                   r.official.pool_import_handle(
                       &pool_o, nullptr, static_cast<enum cudaMemAllocationHandleType>(99), 0),
                   r.ours.pool_import_handle(
                       &pool_u, nullptr, static_cast<enum cudaMemAllocationHandleType>(99), 0));
  }
  // memPool == NULL
  EXPECT_SAME_RC("memPool=NULL",
                 r.official.pool_import_handle(nullptr, &fd,
                                               cudaMemHandleTypePosixFileDescriptor, 0),
                 r.ours.pool_import_handle(nullptr, &fd, cudaMemHandleTypePosixFileDescriptor, 0));
  // **两个同时非法**：memPool=NULL + handle=NULL
  EXPECT_SAME_RC("DOUBLE memPool=NULL+handle=NULL",
                 r.official.pool_import_handle(nullptr, nullptr,
                                               cudaMemHandleTypePosixFileDescriptor, 0),
                 r.ours.pool_import_handle(nullptr, nullptr,
                                           cudaMemHandleTypePosixFileDescriptor, 0));
  // **三个同时非法**
  EXPECT_SAME_RC("TRIPLE",
                 r.official.pool_import_handle(
                     nullptr, nullptr, static_cast<enum cudaMemAllocationHandleType>(99), 0),
                 r.ours.pool_import_handle(
                     nullptr, nullptr, static_cast<enum cudaMemAllocationHandleType>(99), 0));
  // fd = -1 → 801（实测）
  {
    int bad = -1;
    cudaMemPool_t pool_o = nullptr;
    cudaMemPool_t pool_u = nullptr;
    EXPECT_SAME_RC("handle=fd(-1)",
                   r.official.pool_import_handle(&pool_o, &bad,
                                                 cudaMemHandleTypePosixFileDescriptor, 0),
                   r.ours.pool_import_handle(&pool_u, &bad,
                                             cudaMemHandleTypePosixFileDescriptor, 0));
  }
  // ⚠️ 宽度陷阱：flags 零扩展
  for (unsigned int f : {0u, 1u, 0x80000000u, 0xFFFFFFFFu}) {
    cudaMemPool_t pool_o = nullptr;
    cudaMemPool_t pool_u = nullptr;
    EXPECT_SAME_RC("flags 宽度",
                   r.official.pool_import_handle(&pool_o, &fd,
                                                 cudaMemHandleTypePosixFileDescriptor, f),
                   r.ours.pool_import_handle(&pool_u, &fd,
                                             cudaMemHandleTypePosixFileDescriptor, f));
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 十一、cudaMemSetMemPool / GetMemPool / GetDefaultMemPool
// ════════════════════════════════════════════════════════════════════════════

TEST(MempoolLocation, SetMemPoolMatches) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  // ⚠️ 每个用例都**还原**设备 0 的池（这是全局状态）。
  cudaMemPool_t saved_o = nullptr;
  cudaMemPool_t saved_u = nullptr;
  {
    cudaMemLocation lo = MakeLoc(1, 0);
    cudaMemLocation lu = MakeLoc(1, 0);
    ASSERT_EQ(static_cast<int>(r.official.mem_get_pool(&saved_o, &lo,
                                                       cudaMemAllocationTypePinned)),
              kSuccess);
    ASSERT_EQ(static_cast<int>(r.ours.mem_get_pool(&saved_u, &lu,
                                                   cudaMemAllocationTypePinned)),
              kSuccess);
  }
  cudaMemPool_t po = MakePool(r.official);
  cudaMemPool_t pu = MakePool(r.ours);
  ASSERT_TRUE(po != nullptr);
  ASSERT_TRUE(pu != nullptr);

  // 正常（{Device,0} + Pinned）
  {
    cudaMemLocation lo = MakeLoc(1, 0);
    cudaMemLocation lu = MakeLoc(1, 0);
    EXPECT_SAME_RC("normal", r.official.mem_set_pool(&lo, cudaMemAllocationTypePinned, po),
                   r.ours.mem_set_pool(&lu, cudaMemAllocationTypePinned, pu));
    // 还原
    cudaMemLocation lo2 = MakeLoc(1, 0);
    cudaMemLocation lu2 = MakeLoc(1, 0);
    EXPECT_EQ(static_cast<int>(
                  r.official.mem_set_pool(&lo2, cudaMemAllocationTypePinned, saved_o)),
              kSuccess);
    EXPECT_EQ(static_cast<int>(r.ours.mem_set_pool(&lu2, cudaMemAllocationTypePinned, saved_u)),
              kSuccess);
  }
  // location == NULL
  EXPECT_SAME_RC("location=NULL", r.official.mem_set_pool(nullptr, cudaMemAllocationTypePinned, po),
                 r.ours.mem_set_pool(nullptr, cudaMemAllocationTypePinned, pu));
  // type 矩阵
  for (int t : {0, 1, 2, 3, 99, -1}) {
    cudaMemLocation lo = MakeLoc(1, 0);
    cudaMemLocation lu = MakeLoc(1, 0);
    const int rc_o = static_cast<int>(
        r.official.mem_set_pool(&lo, static_cast<enum cudaMemAllocationType>(t), po));
    const int rc_u = static_cast<int>(
        r.ours.mem_set_pool(&lu, static_cast<enum cudaMemAllocationType>(t), pu));
    if (rc_o != rc_u) {
      ::opencuda::test::ReportFailure(
          __FILE__, __LINE__,
          "cudaMemSetMemPool 两侧返回码不同 [type=" + std::to_string(t) +
              "]: 官方=" + std::to_string(rc_o) + " 我们=" + std::to_string(rc_u));
    }
    // 还原（只有 type=Pinned 会真的改状态）
    if (t == 1) {
      cudaMemLocation lo2 = MakeLoc(1, 0);
      cudaMemLocation lu2 = MakeLoc(1, 0);
      (void)r.official.mem_set_pool(&lo2, cudaMemAllocationTypePinned, saved_o);
      (void)r.ours.mem_set_pool(&lu2, cudaMemAllocationTypePinned, saved_u);
    }
  }
  // pool == NULL
  {
    cudaMemLocation lo = MakeLoc(1, 0);
    cudaMemLocation lu = MakeLoc(1, 0);
    EXPECT_SAME_RC("pool=NULL", r.official.mem_set_pool(&lo, cudaMemAllocationTypePinned, nullptr),
                   r.ours.mem_set_pool(&lu, cudaMemAllocationTypePinned, nullptr));
  }
  // **两个同时非法**：location=NULL + type=99
  EXPECT_SAME_RC("DOUBLE location=NULL+type=99",
                 r.official.mem_set_pool(nullptr, static_cast<enum cudaMemAllocationType>(99), po),
                 r.ours.mem_set_pool(nullptr, static_cast<enum cudaMemAllocationType>(99), pu));
  // **两个同时非法**：location=NULL + pool=NULL
  EXPECT_SAME_RC("DOUBLE location=NULL+pool=NULL",
                 r.official.mem_set_pool(nullptr, cudaMemAllocationTypePinned, nullptr),
                 r.ours.mem_set_pool(nullptr, cudaMemAllocationTypePinned, nullptr));
  // **两个同时非法**：location.type=99 + type=99
  {
    cudaMemLocation lo = MakeLoc(99, 0);
    cudaMemLocation lu = MakeLoc(99, 0);
    EXPECT_SAME_RC("DOUBLE loc.type=99+type=99",
                   r.official.mem_set_pool(&lo, static_cast<enum cudaMemAllocationType>(99), po),
                   r.ours.mem_set_pool(&lu, static_cast<enum cudaMemAllocationType>(99), pu));
  }
  // location.type 矩阵（不含 id<0 的 Device —— 那个会崩）
  for (int t : {0, 1, 2, 3, 4, 99}) {
    cudaMemLocation lo = MakeLoc(t, 0);
    cudaMemLocation lu = MakeLoc(t, 0);
    const int rc_o =
        static_cast<int>(r.official.mem_set_pool(&lo, cudaMemAllocationTypePinned, po));
    const int rc_u = static_cast<int>(r.ours.mem_set_pool(&lu, cudaMemAllocationTypePinned, pu));
    if (rc_o != rc_u) {
      ::opencuda::test::ReportFailure(
          __FILE__, __LINE__,
          "cudaMemSetMemPool 两侧返回码不同 [loc.type=" + std::to_string(t) +
              "]: 官方=" + std::to_string(rc_o) + " 我们=" + std::to_string(rc_u));
    }
  }
  // location.id = 99（不崩）
  {
    cudaMemLocation lo = MakeLoc(1, 99);
    cudaMemLocation lu = MakeLoc(1, 99);
    EXPECT_SAME_RC("loc.id=99", r.official.mem_set_pool(&lo, cudaMemAllocationTypePinned, po),
                   r.ours.mem_set_pool(&lu, cudaMemAllocationTypePinned, pu));
  }
  EXPECT_EQ(static_cast<int>(r.official.pool_destroy(po)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.pool_destroy(pu)), kSuccess);
}

TEST(MempoolLocation, NegativeDeviceIdDoesNotCrash) {
  // ⚠️ `{Device, id<0}` 在 `cudaMemSet/Get/GetDefaultMemPool` 上**官方与驱动都段错误**
  //   → 只调我们那侧，断言「不崩 + 返回 1」。
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  cudaMemPool_t pu = MakePool(r.ours);
  ASSERT_TRUE(pu != nullptr);
  {
    cudaMemLocation lu = MakeLoc(1, -1);
    EXPECT_EQ(static_cast<int>(r.ours.mem_set_pool(&lu, cudaMemAllocationTypePinned, pu)),
              kInvalidValue);
  }
  {
    cudaMemLocation lu = MakeLoc(1, -1);
    cudaMemPool_t out = nullptr;
    EXPECT_EQ(static_cast<int>(r.ours.mem_get_pool(&out, &lu, cudaMemAllocationTypePinned)),
              kInvalidValue);
  }
  {
    cudaMemLocation lu = MakeLoc(1, -1);
    cudaMemPool_t out = nullptr;
    EXPECT_EQ(static_cast<int>(
                  r.ours.mem_get_default_pool(&out, &lu, cudaMemAllocationTypePinned)),
              kInvalidValue);
  }
  EXPECT_EQ(static_cast<int>(r.ours.pool_destroy(pu)), kSuccess);
}

TEST(MempoolLocation, GetMemPoolMatches) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  // 正常
  {
    cudaMemLocation lo = MakeLoc(1, 0);
    cudaMemLocation lu = MakeLoc(1, 0);
    cudaMemPool_t po = nullptr;
    cudaMemPool_t pu = nullptr;
    EXPECT_SAME_RC("normal", r.official.mem_get_pool(&po, &lo, cudaMemAllocationTypePinned),
                   r.ours.mem_get_pool(&pu, &lu, cudaMemAllocationTypePinned));
    EXPECT_TRUE(po != nullptr);
    EXPECT_TRUE(pu != nullptr);
  }
  // location == NULL → 1，出参保持原值
  {
    cudaMemPool_t po = reinterpret_cast<cudaMemPool_t>(0xA5);
    cudaMemPool_t pu = reinterpret_cast<cudaMemPool_t>(0xA5);
    EXPECT_SAME_RC("location=NULL",
                   r.official.mem_get_pool(&po, nullptr, cudaMemAllocationTypePinned),
                   r.ours.mem_get_pool(&pu, nullptr, cudaMemAllocationTypePinned));
    EXPECT_TRUE(po == reinterpret_cast<cudaMemPool_t>(0xA5));
    EXPECT_TRUE(pu == reinterpret_cast<cudaMemPool_t>(0xA5));
  }
  // ⚠️ **memPool == NULL → 官方返回 0**（不校验出参！）→ 我们必须原样透传 NULL。
  {
    cudaMemLocation lo = MakeLoc(1, 0);
    cudaMemLocation lu = MakeLoc(1, 0);
    EXPECT_SAME_RC("memPool=NULL（官方返回 0）",
                   r.official.mem_get_pool(nullptr, &lo, cudaMemAllocationTypePinned),
                   r.ours.mem_get_pool(nullptr, &lu, cudaMemAllocationTypePinned));
  }
  // **两个同时非法**：memPool=NULL + location=NULL → 1
  EXPECT_SAME_RC("DOUBLE memPool=NULL+location=NULL",
                 r.official.mem_get_pool(nullptr, nullptr, cudaMemAllocationTypePinned),
                 r.ours.mem_get_pool(nullptr, nullptr, cudaMemAllocationTypePinned));
  // **三个同时非法**
  EXPECT_SAME_RC("TRIPLE",
                 r.official.mem_get_pool(nullptr, nullptr,
                                         static_cast<enum cudaMemAllocationType>(99)),
                 r.ours.mem_get_pool(nullptr, nullptr,
                                     static_cast<enum cudaMemAllocationType>(99)));
  // type 矩阵（实测 Managed → 801）
  for (int t : {0, 1, 2, 3, 99, -1}) {
    cudaMemLocation lo = MakeLoc(1, 0);
    cudaMemLocation lu = MakeLoc(1, 0);
    cudaMemPool_t po = nullptr;
    cudaMemPool_t pu = nullptr;
    const int rc_o = static_cast<int>(
        r.official.mem_get_pool(&po, &lo, static_cast<enum cudaMemAllocationType>(t)));
    const int rc_u = static_cast<int>(
        r.ours.mem_get_pool(&pu, &lu, static_cast<enum cudaMemAllocationType>(t)));
    if (rc_o != rc_u) {
      ::opencuda::test::ReportFailure(
          __FILE__, __LINE__,
          "cudaMemGetMemPool 两侧返回码不同 [type=" + std::to_string(t) +
              "]: 官方=" + std::to_string(rc_o) + " 我们=" + std::to_string(rc_u));
    }
  }
  // location 矩阵（⚠️ 不含 {Device, id<0} —— 那个会崩）
  for (int t : {0, 1, 2, 3, 4, 99}) {
    for (int id : {0, 1, 99}) {
      cudaMemLocation lo = MakeLoc(t, id);
      cudaMemLocation lu = MakeLoc(t, id);
      cudaMemPool_t po = nullptr;
      cudaMemPool_t pu = nullptr;
      const int rc_o =
          static_cast<int>(r.official.mem_get_pool(&po, &lo, cudaMemAllocationTypePinned));
      const int rc_u =
          static_cast<int>(r.ours.mem_get_pool(&pu, &lu, cudaMemAllocationTypePinned));
      if (rc_o != rc_u) {
        ::opencuda::test::ReportFailure(
            __FILE__, __LINE__,
            "cudaMemGetMemPool 两侧返回码不同 [loc.type=" + std::to_string(t) +
                " loc.id=" + std::to_string(id) + "]: 官方=" + std::to_string(rc_o) +
                " 我们=" + std::to_string(rc_u));
      }
    }
  }
  // Host 的 id 被完全忽略（任意 id 都 → 0）
  for (int id : {-1, 0, 1, 99, 0x7FFFFFFF}) {
    cudaMemLocation lo = MakeLoc(2, id);
    cudaMemLocation lu = MakeLoc(2, id);
    cudaMemPool_t po = nullptr;
    cudaMemPool_t pu = nullptr;
    EXPECT_SAME_RC("loc.type=Host 任意 id",
                   r.official.mem_get_pool(&po, &lo, cudaMemAllocationTypePinned),
                   r.ours.mem_get_pool(&pu, &lu, cudaMemAllocationTypePinned));
  }
}

TEST(MempoolLocation, GetDefaultMemPoolMatches) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  // 正常
  {
    cudaMemLocation lo = MakeLoc(1, 0);
    cudaMemLocation lu = MakeLoc(1, 0);
    cudaMemPool_t po = nullptr;
    cudaMemPool_t pu = nullptr;
    EXPECT_SAME_RC("normal",
                   r.official.mem_get_default_pool(&po, &lo, cudaMemAllocationTypePinned),
                   r.ours.mem_get_default_pool(&pu, &lu, cudaMemAllocationTypePinned));
    EXPECT_TRUE(po != nullptr);
    EXPECT_TRUE(pu != nullptr);
  }
  // location == NULL
  EXPECT_SAME_RC("location=NULL",
                 r.official.mem_get_default_pool(nullptr, nullptr, cudaMemAllocationTypePinned),
                 r.ours.mem_get_default_pool(nullptr, nullptr, cudaMemAllocationTypePinned));
  // ⚠️ memPool == NULL → 官方返回 0
  {
    cudaMemLocation lo = MakeLoc(1, 0);
    cudaMemLocation lu = MakeLoc(1, 0);
    EXPECT_SAME_RC("memPool=NULL（官方返回 0）",
                   r.official.mem_get_default_pool(nullptr, &lo, cudaMemAllocationTypePinned),
                   r.ours.mem_get_default_pool(nullptr, &lu, cudaMemAllocationTypePinned));
  }
  // **两个同时非法**
  EXPECT_SAME_RC("DOUBLE", r.official.mem_get_default_pool(nullptr, nullptr,
                                                            cudaMemAllocationTypePinned),
                 r.ours.mem_get_default_pool(nullptr, nullptr, cudaMemAllocationTypePinned));
  // type 矩阵
  for (int t : {0, 1, 2, 3, 99}) {
    cudaMemLocation lo = MakeLoc(1, 0);
    cudaMemLocation lu = MakeLoc(1, 0);
    cudaMemPool_t po = nullptr;
    cudaMemPool_t pu = nullptr;
    const int rc_o = static_cast<int>(
        r.official.mem_get_default_pool(&po, &lo, static_cast<enum cudaMemAllocationType>(t)));
    const int rc_u = static_cast<int>(
        r.ours.mem_get_default_pool(&pu, &lu, static_cast<enum cudaMemAllocationType>(t)));
    if (rc_o != rc_u) {
      ::opencuda::test::ReportFailure(
          __FILE__, __LINE__,
          "cudaMemGetDefaultMemPool 两侧返回码不同 [type=" + std::to_string(t) +
              "]: 官方=" + std::to_string(rc_o) + " 我们=" + std::to_string(rc_u));
    }
  }
  // location 矩阵
  for (int t : {0, 1, 2, 3, 99}) {
    for (int id : {0, 1, 99}) {
      cudaMemLocation lo = MakeLoc(t, id);
      cudaMemLocation lu = MakeLoc(t, id);
      cudaMemPool_t po = nullptr;
      cudaMemPool_t pu = nullptr;
      const int rc_o = static_cast<int>(
          r.official.mem_get_default_pool(&po, &lo, cudaMemAllocationTypePinned));
      const int rc_u = static_cast<int>(
          r.ours.mem_get_default_pool(&pu, &lu, cudaMemAllocationTypePinned));
      if (rc_o != rc_u) {
        ::opencuda::test::ReportFailure(
            __FILE__, __LINE__,
            "cudaMemGetDefaultMemPool 两侧返回码不同 [loc.type=" + std::to_string(t) +
                " loc.id=" + std::to_string(id) + "]: 官方=" + std::to_string(rc_o) +
                " 我们=" + std::to_string(rc_u));
      }
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 十二、cudaDeviceGetMemPool / SetMemPool / GetDefaultMemPool
// ════════════════════════════════════════════════════════════════════════════

TEST(MempoolDevice, GetMemPoolMatches) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  // device 矩阵
  for (int dev : {0, 1, 99, -1}) {
    cudaMemPool_t po = nullptr;
    cudaMemPool_t pu = nullptr;
    const int rc_o = static_cast<int>(r.official.device_get_pool(&po, dev));
    const int rc_u = static_cast<int>(r.ours.device_get_pool(&pu, dev));
    if (rc_o != rc_u) {
      ::opencuda::test::ReportFailure(
          __FILE__, __LINE__,
          "cudaDeviceGetMemPool 两侧返回码不同 [device=" + std::to_string(dev) +
              "]: 官方=" + std::to_string(rc_o) + " 我们=" + std::to_string(rc_u));
    }
  }
  // memPool == NULL
  EXPECT_SAME_RC("memPool=NULL", r.official.device_get_pool(nullptr, 0),
                 r.ours.device_get_pool(nullptr, 0));
  // **两个同时非法**：memPool=NULL + device=99
  EXPECT_SAME_RC("DOUBLE memPool=NULL+device=99", r.official.device_get_pool(nullptr, 99),
                 r.ours.device_get_pool(nullptr, 99));
  // **两个同时非法**：memPool=NULL + device=-1
  EXPECT_SAME_RC("DOUBLE memPool=NULL+device=-1", r.official.device_get_pool(nullptr, -1),
                 r.ours.device_get_pool(nullptr, -1));
}

TEST(MempoolDevice, SetMemPoolMatches) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  // ⚠️ 每个会成功的用例都必须**还原**设备 0 的池。
  cudaMemPool_t saved_o = nullptr;
  cudaMemPool_t saved_u = nullptr;
  ASSERT_EQ(static_cast<int>(r.official.device_get_pool(&saved_o, 0)), kSuccess);
  ASSERT_EQ(static_cast<int>(r.ours.device_get_pool(&saved_u, 0)), kSuccess);
  cudaMemPool_t po = MakePool(r.official);
  cudaMemPool_t pu = MakePool(r.ours);
  ASSERT_TRUE(po != nullptr);
  ASSERT_TRUE(pu != nullptr);

  // 正常
  {
    EXPECT_SAME_RC("normal", r.official.device_set_pool(0, po), r.ours.device_set_pool(0, pu));
    EXPECT_EQ(static_cast<int>(r.official.device_set_pool(0, saved_o)), kSuccess);
    EXPECT_EQ(static_cast<int>(r.ours.device_set_pool(0, saved_u)), kSuccess);
  }
  // device 矩阵
  for (int dev : {0, 1, 99, -1}) {
    const int rc_o = static_cast<int>(r.official.device_set_pool(dev, po));
    const int rc_u = static_cast<int>(r.ours.device_set_pool(dev, pu));
    if (rc_o != rc_u) {
      ::opencuda::test::ReportFailure(
          __FILE__, __LINE__,
          "cudaDeviceSetMemPool 两侧返回码不同 [device=" + std::to_string(dev) +
              "]: 官方=" + std::to_string(rc_o) + " 我们=" + std::to_string(rc_u));
    }
    if (dev == 0) {
      EXPECT_EQ(static_cast<int>(r.official.device_set_pool(0, saved_o)), kSuccess);
      EXPECT_EQ(static_cast<int>(r.ours.device_set_pool(0, saved_u)), kSuccess);
    }
  }
  // pool == NULL
  EXPECT_SAME_RC("pool=NULL", r.official.device_set_pool(0, nullptr),
                 r.ours.device_set_pool(0, nullptr));
  // **两个同时非法**：device=99 + pool=NULL
  EXPECT_SAME_RC("DOUBLE device=99+pool=NULL", r.official.device_set_pool(99, nullptr),
                 r.ours.device_set_pool(99, nullptr));
  // **两个同时非法**：device=-1 + pool=NULL
  EXPECT_SAME_RC("DOUBLE device=-1+pool=NULL", r.official.device_set_pool(-1, nullptr),
                 r.ours.device_set_pool(-1, nullptr));
  // Host 位置的池 → 1（实测）
  {
    const cudaMemPoolProps props_o = MakeProps(1, 0, 2 /*Host*/, 0);
    const cudaMemPoolProps props_u = MakeProps(1, 0, 2, 0);
    cudaMemPool_t host_o = nullptr;
    cudaMemPool_t host_u = nullptr;
    ASSERT_EQ(static_cast<int>(r.official.pool_create(&host_o, &props_o)), kSuccess);
    ASSERT_EQ(static_cast<int>(r.ours.pool_create(&host_u, &props_u)), kSuccess);
    EXPECT_SAME_RC("Host 位置的池", r.official.device_set_pool(0, host_o),
                   r.ours.device_set_pool(0, host_u));
    EXPECT_EQ(static_cast<int>(r.official.device_set_pool(0, saved_o)), kSuccess);
    EXPECT_EQ(static_cast<int>(r.ours.device_set_pool(0, saved_u)), kSuccess);
    EXPECT_EQ(static_cast<int>(r.official.pool_destroy(host_o)), kSuccess);
    EXPECT_EQ(static_cast<int>(r.ours.pool_destroy(host_u)), kSuccess);
  }
  EXPECT_EQ(static_cast<int>(r.official.pool_destroy(po)), kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.pool_destroy(pu)), kSuccess);
}

TEST(MempoolDevice, GetDefaultMemPoolMatches) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  // device 矩阵（实测：99 / -1 → **101**，与 cudaDeviceGetMemPool 的 1 不同）
  for (int dev : {0, 1, 99, -1}) {
    cudaMemPool_t po = nullptr;
    cudaMemPool_t pu = nullptr;
    const int rc_o = static_cast<int>(r.official.device_get_default_pool(&po, dev));
    const int rc_u = static_cast<int>(r.ours.device_get_default_pool(&pu, dev));
    if (rc_o != rc_u) {
      ::opencuda::test::ReportFailure(
          __FILE__, __LINE__,
          "cudaDeviceGetDefaultMemPool 两侧返回码不同 [device=" + std::to_string(dev) +
              "]: 官方=" + std::to_string(rc_o) + " 我们=" + std::to_string(rc_u));
    }
  }
  // memPool == NULL
  EXPECT_SAME_RC("memPool=NULL", r.official.device_get_default_pool(nullptr, 0),
                 r.ours.device_get_default_pool(nullptr, 0));
  // **两个同时非法**：memPool=NULL + device=99 → **101**（device 先被校验）
  EXPECT_SAME_RC("DOUBLE memPool=NULL+device=99",
                 r.official.device_get_default_pool(nullptr, 99),
                 r.ours.device_get_default_pool(nullptr, 99));
  // **两个同时非法**：memPool=NULL + device=-1 → 101
  EXPECT_SAME_RC("DOUBLE memPool=NULL+device=-1",
                 r.official.device_get_default_pool(nullptr, -1),
                 r.ours.device_get_default_pool(nullptr, -1));
}

TEST(MempoolDevice, DefaultPoolEqualsCurrentPool) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  // 实测：`cudaDeviceGetDefaultMemPool(0)` 与 `cudaDeviceGetMemPool(0)` 是**同一个句柄**。
  {
    cudaMemPool_t def = nullptr;
    cudaMemPool_t cur = nullptr;
    ASSERT_EQ(static_cast<int>(r.ours.device_get_default_pool(&def, 0)), kSuccess);
    ASSERT_EQ(static_cast<int>(r.ours.device_get_pool(&cur, 0)), kSuccess);
    EXPECT_TRUE(def == cur);
  }
  // 且与 `cudaMemGetDefaultMemPool({Device,0}, Pinned)` 也是同一个
  {
    cudaMemPool_t a = nullptr;
    cudaMemPool_t b = nullptr;
    ASSERT_EQ(static_cast<int>(r.ours.device_get_default_pool(&a, 0)), kSuccess);
    cudaMemLocation loc = MakeLoc(1, 0);
    ASSERT_EQ(static_cast<int>(r.ours.mem_get_default_pool(&b, &loc,
                                                            cudaMemAllocationTypePinned)),
              kSuccess);
    EXPECT_TRUE(a == b);
  }
}
