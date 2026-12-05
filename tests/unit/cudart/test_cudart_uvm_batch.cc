// OpenCuda · 单元测试 · libcudart「UVM / 批量内存操作族」（13 个符号）
//
// 任务：T-m7-uvm-batch-memory-ops · SA-0049（续派自 SA-0042，阶段 2 · E2c）
//
// ── 这一批在验证什么 ─────────────────────────────────────────────────────────
//
// 13 个符号（8 基名 + 5 `_ptsz`）全部是**驱动 API 的薄封装**（实现见
// src/libcudart/memory/uvm_batch.cc）。验收判据与 mempool 族（SA-0038）相同：
//   * 返回码**逐值相等**（含全部错误路径、「两个参数同时非法」的组合）；
//   * 出参的**写入语义**一致（`cudaMemRangeGetAttribute(s)` 的 `data`：
//     官方不写的我们也不写 → 哨兵值不被改写）；
//   * **数据真的搬**（`cudaMemcpyBatchAsync` 逐字节断言 —— 本族唯一能在
//     本机真正成功的符号）；
//   * `_ptsz` 变体与基名 / 官方 `_ptsz` 的返回码逐个相同。
//
// ── 验证策略：「同一进程、官方那侧 / 我们那侧、并排比对」 ────────────────────
//
// 对每一个场景：从**产物**（我们那份）与**改名副本**（官方那份）各 dlsym 一份，
// 同一进程里对同一输入各调一次 → 比对返回值与出参。
// ⚠ 为什么必须用改名副本：见 tests/unit/cudart/cudart_test_support.h。
//
// ── 本机硬事实（2026-12-05 实测 · 官方 runtime 13000 · RTX 4070 Laptop sm_89 ·
//    WSL2 · 驱动 617.14 · 探针 /tmp 独立进程）────────────────────────────────
//
//   cudaDevAttrUnifiedAddressing                    = 1
//   cudaDevAttrPageableMemoryAccess                 = 0
//   cudaDevAttrConcurrentManagedAccess              = 0   ← **本机没有 UVM**
//   cudaDevAttrPageableMemoryAccessUsesHostPageTables = 0
//   cudaDevAttrDirectManagedMemAccessFromHost       = 0
//   cudaMallocManaged(&p, 4096, 0)                  → 1（p 保持 NULL）
//
//   → 「托管内存的成功路径」（预取真的搬页 / 建议真的生效 / 丢弃真的丢页）
//     在本机**无法实测**。涉及它们的 4 条行为验证里：
//       ① 预取真的发生   → 本机 SKIP（UVM 机器上自动生效）；
//       ② 建议真的生效   → 本机 SKIP（同上）；
//       ③ 批量拷贝搬数据 → ✅ 本机可测（设备指针即可，已逐字节验证）；
//       ④ 丢弃           → 只断言返回码与官方一致（文档：读已丢弃范围是 UB，
//                          **不做读回断言**）；本机返回码恒为 1，同样只能比一致。
//
//   cudaMemcpyBatchAsync 的流语义（官方实测，驱动 cuda.h:11165
//   「Must not be legacy NULL stream」）：
//     自定义流 → 0；per-thread(0x2) → 0；默认流(0) → **1**；legacy(0x1) → **1**。
//   cudaMemcpyBatchAsync_ptsz 与基名相同（官方**没有**把 0 翻译成 per-thread
//   —— 与 SA-0034 在 cudaMemcpy3DBatchAsync_ptsz 上的例外同一类）。
//
// ── 实测表 dump ──────────────────────────────────────────────────────────────
//
// 设环境变量 OPENCUDA_UVM_BATCH_DUMP=1 后运行，每个场景都会向 stdout 打印
//   DUMP <符号> | <场景> | official=<rc> ours=<rc>
// → docs/reports/surface/SA-0042.md 的实测表就从这份输出整理（PM 可复跑）。
//
// ── 安全边界（AGENTS.md §9.2.1 第 3 条）──────────────────────────────────────
//
// * 不用伪造句柄 / 野指针探路径（UVM 路径上官方会段错误 → 整个测试进程报废）；
// * 「count 很大」只用 **NULL 数组 + 1<<24**（驱动在解引用前就会拒；不测
//   SIZE_MAX —— SA-0038 踩过官方段错误的坑）；
// * 每个异步调用之后都同步流（用例自清理，不留下在途工作污染后续用例）。

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>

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
using opencuda::cudart_test::ProductPath;
using opencuda::cudart_test::ProductSymbol;

// ── 13 个目标符号的函数指针类型（**显式**写，与官方声明 cuda_runtime_api.h
//    6435 / 7152 / 7193 / 7226 / 7274 / 7399 / 7481 / 7524 逐字一致；
//    `_ptsz` 变体的参数列表与基名相同 —— 官方只是改名）──────────────────────
using MemAdviseFn = cudaError_t (*)(const void*, size_t, enum cudaMemoryAdvise,
                                    struct cudaMemLocation);
using MemPrefetchAsyncFn = cudaError_t (*)(const void*, size_t, struct cudaMemLocation,
                                           unsigned int, cudaStream_t);
using MemPrefetchBatchAsyncFn = cudaError_t (*)(void**, size_t*, size_t, struct cudaMemLocation*,
                                                size_t*, size_t, unsigned long long, cudaStream_t);
using MemDiscardBatchAsyncFn = cudaError_t (*)(void**, size_t*, size_t, unsigned long long,
                                               cudaStream_t);
using MemDiscardAndPrefetchBatchAsyncFn = cudaError_t (*)(void**, size_t*, size_t,
                                                          struct cudaMemLocation*, size_t*, size_t,
                                                          unsigned long long, cudaStream_t);
using MemRangeGetAttributeFn = cudaError_t (*)(void*, size_t, enum cudaMemRangeAttribute,
                                               const void*, size_t);
using MemRangeGetAttributesFn = cudaError_t (*)(void**, size_t*, enum cudaMemRangeAttribute*,
                                                size_t, const void*, size_t);
using MemcpyBatchAsyncFn = cudaError_t (*)(void* const*, const void* const*, const size_t*, size_t,
                                           struct cudaMemcpyAttributes*, size_t*, size_t,
                                           cudaStream_t);

// 两侧都用到的辅助（一律取**官方**那份 —— 分配 / 流是共享 primary context 里的
// 资源，两侧的目标函数拿到同一个句柄都合法；也避免把「辅助符号」的实现差异
// 混进本族的结论里）。
using SetDeviceFn = cudaError_t (*)(int);
using MallocFn = cudaError_t (*)(void**, size_t);
using FreeFn = cudaError_t (*)(void*);
using MemsetFn = cudaError_t (*)(void*, int, size_t);
using MemcpyFn = cudaError_t (*)(void*, const void*, size_t, enum cudaMemcpyKind);
using MallocHostFn = cudaError_t (*)(void**, size_t);
using FreeHostFn = cudaError_t (*)(void*);
using StreamCreateFn = cudaError_t (*)(cudaStream_t*);
using StreamDestroyFn = cudaError_t (*)(cudaStream_t);
using StreamSyncFn = cudaError_t (*)(cudaStream_t);
using DeviceSyncFn = cudaError_t (*)(void);
using MallocManagedFn = cudaError_t (*)(void**, size_t, unsigned int);
using LocalCountFn = unsigned long long (*)(void);

// 13 个符号的名字（产物级检查用）。
const char* const kThirteenSymbols[] = {
    "cudaMemAdvise",
    "cudaMemPrefetchAsync",
    "cudaMemPrefetchBatchAsync",
    "cudaMemDiscardBatchAsync",
    "cudaMemDiscardAndPrefetchBatchAsync",
    "cudaMemRangeGetAttribute",
    "cudaMemRangeGetAttributes",
    "cudaMemcpyBatchAsync",
    "cudaMemPrefetchAsync_ptsz",
    "cudaMemPrefetchBatchAsync_ptsz",
    "cudaMemDiscardBatchAsync_ptsz",
    "cudaMemDiscardAndPrefetchBatchAsync_ptsz",
    "cudaMemcpyBatchAsync_ptsz",
};

// 官方实测（2026-12-05，见文件头）的行为常量。
constexpr int kSuccess = 0;

// 特殊流句柄（与 driver_types.h:100/111/121 的官方宏 cudaStreamDefault /
// cudaStreamLegacy / cudaStreamPerThread 同值；整数→指针的转换不是常量表达式
// → 只能 const 不能 constexpr，官方头文件自己也是这么转的）。
const cudaStream_t kStreamDefault = nullptr;   // 0x00
const cudaStream_t kStreamLegacy = (cudaStream_t)0x1;
const cudaStream_t kStreamPerThread = (cudaStream_t)0x2;

// ── 「一侧」= 13 个目标符号 ──────────────────────────────────────────────────
struct Side {
  const char* name = "";
  MemAdviseFn mem_advise = nullptr;
  MemPrefetchAsyncFn mem_prefetch_async = nullptr;
  MemPrefetchBatchAsyncFn mem_prefetch_batch_async = nullptr;
  MemDiscardBatchAsyncFn mem_discard_batch_async = nullptr;
  MemDiscardAndPrefetchBatchAsyncFn mem_discard_and_prefetch_batch_async = nullptr;
  MemRangeGetAttributeFn mem_range_get_attribute = nullptr;
  MemRangeGetAttributesFn mem_range_get_attributes = nullptr;
  MemcpyBatchAsyncFn memcpy_batch_async = nullptr;
  MemPrefetchAsyncFn mem_prefetch_async_ptsz = nullptr;
  MemPrefetchBatchAsyncFn mem_prefetch_batch_async_ptsz = nullptr;
  MemDiscardBatchAsyncFn mem_discard_batch_async_ptsz = nullptr;
  MemDiscardAndPrefetchBatchAsyncFn mem_discard_and_prefetch_batch_async_ptsz = nullptr;
  MemcpyBatchAsyncFn memcpy_batch_async_ptsz = nullptr;
  bool ok = false;
};

template <typename Loader>
Side LoadSide(const char* name, Loader loader) {
  Side s;
  s.name = name;
  s.mem_advise = loader.template operator()<MemAdviseFn>("cudaMemAdvise");
  s.mem_prefetch_async = loader.template operator()<MemPrefetchAsyncFn>("cudaMemPrefetchAsync");
  s.mem_prefetch_batch_async =
      loader.template operator()<MemPrefetchBatchAsyncFn>("cudaMemPrefetchBatchAsync");
  s.mem_discard_batch_async =
      loader.template operator()<MemDiscardBatchAsyncFn>("cudaMemDiscardBatchAsync");
  s.mem_discard_and_prefetch_batch_async = loader.template operator()<
      MemDiscardAndPrefetchBatchAsyncFn>("cudaMemDiscardAndPrefetchBatchAsync");
  s.mem_range_get_attribute =
      loader.template operator()<MemRangeGetAttributeFn>("cudaMemRangeGetAttribute");
  s.mem_range_get_attributes =
      loader.template operator()<MemRangeGetAttributesFn>("cudaMemRangeGetAttributes");
  s.memcpy_batch_async = loader.template operator()<MemcpyBatchAsyncFn>("cudaMemcpyBatchAsync");
  s.mem_prefetch_async_ptsz =
      loader.template operator()<MemPrefetchAsyncFn>("cudaMemPrefetchAsync_ptsz");
  s.mem_prefetch_batch_async_ptsz = loader.template operator()<MemPrefetchBatchAsyncFn>(
      "cudaMemPrefetchBatchAsync_ptsz");
  s.mem_discard_batch_async_ptsz =
      loader.template operator()<MemDiscardBatchAsyncFn>("cudaMemDiscardBatchAsync_ptsz");
  s.mem_discard_and_prefetch_batch_async_ptsz =
      loader.template operator()<MemDiscardAndPrefetchBatchAsyncFn>(
          "cudaMemDiscardAndPrefetchBatchAsync_ptsz");
  s.memcpy_batch_async_ptsz =
      loader.template operator()<MemcpyBatchAsyncFn>("cudaMemcpyBatchAsync_ptsz");
  s.ok = s.mem_advise && s.mem_prefetch_async && s.mem_prefetch_batch_async &&
         s.mem_discard_batch_async && s.mem_discard_and_prefetch_batch_async &&
         s.mem_range_get_attribute && s.mem_range_get_attributes && s.memcpy_batch_async &&
         s.mem_prefetch_async_ptsz && s.mem_prefetch_batch_async_ptsz &&
         s.mem_discard_batch_async_ptsz && s.mem_discard_and_prefetch_batch_async_ptsz &&
         s.memcpy_batch_async_ptsz;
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

// ── 辅助符号（一律官方那份）──────────────────────────────────────────────────
struct Helpers {
  SetDeviceFn set_device = nullptr;
  MallocFn malloc_fn = nullptr;
  FreeFn free_fn = nullptr;
  MemsetFn memset_fn = nullptr;
  MemcpyFn memcpy_fn = nullptr;
  MallocHostFn malloc_host = nullptr;
  FreeHostFn free_host = nullptr;
  StreamCreateFn stream_create = nullptr;
  StreamDestroyFn stream_destroy = nullptr;
  StreamSyncFn stream_sync = nullptr;
  DeviceSyncFn device_sync = nullptr;
  MallocManagedFn malloc_managed = nullptr;
  LocalCountFn local_count = nullptr;      // 产物的观测钩子
  LocalCountFn forward_count = nullptr;    // 产物的转发计数钩子
  bool ok = false;
};

Helpers LoadHelpers() {
  Helpers h;
  h.set_device = OfficialSymbol<SetDeviceFn>("cudaSetDevice");
  h.malloc_fn = OfficialSymbol<MallocFn>("cudaMalloc");
  h.free_fn = OfficialSymbol<FreeFn>("cudaFree");
  h.memset_fn = OfficialSymbol<MemsetFn>("cudaMemset");
  h.memcpy_fn = OfficialSymbol<MemcpyFn>("cudaMemcpy");
  h.malloc_host = OfficialSymbol<MallocHostFn>("cudaMallocHost");
  h.free_host = OfficialSymbol<FreeHostFn>("cudaFreeHost");
  h.stream_create = OfficialSymbol<StreamCreateFn>("cudaStreamCreate");
  h.stream_destroy = OfficialSymbol<StreamDestroyFn>("cudaStreamDestroy");
  h.stream_sync = OfficialSymbol<StreamSyncFn>("cudaStreamSynchronize");
  h.device_sync = OfficialSymbol<DeviceSyncFn>("cudaDeviceSynchronize");
  h.malloc_managed = OfficialSymbol<MallocManagedFn>("cudaMallocManaged");
  h.local_count = ProductSymbol<LocalCountFn>("opencuda_cudart_uvm_batch_local_count");
  h.forward_count = ProductSymbol<LocalCountFn>("opencuda_cudart_runtime_forward_count");
  h.ok = h.set_device && h.malloc_fn && h.free_fn && h.memset_fn && h.memcpy_fn &&
         h.malloc_host && h.free_host && h.stream_create && h.stream_destroy && h.stream_sync &&
         h.device_sync && h.malloc_managed;
  return h;
}

// 官方 runtime 必须先初始化（建 primary context）→ 驱动 API 才能用。
bool EnsureRuntimeReady(const Helpers& h) {
  if (h.set_device(0) != cudaSuccess) {
    return false;
  }
  void* probe = nullptr;
  if (h.malloc_fn(&probe, 16) != cudaSuccess) {
    return false;
  }
  h.free_fn(probe);
  return true;
}

// ── 前置条件：两侧都能取到 + 辅助齐 + runtime 已就绪 ─────────────────────────
struct Ready {
  Side official;
  Side ours;
  Helpers h;
  bool ok = false;
};

Ready GetReady() {
  Ready r;
  r.h = LoadHelpers();
  r.official = LoadSide("官方", OfficialLoader{});
  r.ours = LoadSide("我们", ProductLoader{});
  if (!r.official.ok || !r.ours.ok || !r.h.ok) {
    return r;
  }
  if (!EnsureRuntimeReady(r.h)) {
    return r;
  }
  r.ok = true;
  return r;
}

// ── 比对工具 ─────────────────────────────────────────────────────────────────

// dump 开关（OPENCUDA_UVM_BATCH_DUMP=1）：把每个场景的两侧返回码打到 stdout，
// 供 docs/reports/surface/SA-0042.md 的实测表取材。
inline bool DumpEnabled() {
  static const bool enabled = (std::getenv("OPENCUDA_UVM_BATCH_DUMP") != nullptr);
  return enabled;
}

// 并排比对一次调用的返回码（两侧调用**都已经发生**，这里只比对与记录）。
inline void CmpRc(const char* file, int line, const char* sym, const char* scenario,
                  int official_rc, int ours_rc) {
  if (DumpEnabled()) {
    std::printf("DUMP %s | %s | official=%d ours=%d\n", sym, scenario, official_rc, ours_rc);
    std::fflush(stdout);
  }
  if (official_rc != ours_rc) {
    ::opencuda::test::ReportFailure(
        file, line,
        std::string("两侧返回码不同 [") + sym + " / " + scenario + "]: 官方=" +
            std::to_string(official_rc) + " 我们=" + std::to_string(ours_rc));
  }
}

#define CMP_RC(sym, scenario, official_rc, ours_rc) \
  CmpRc(__FILE__, __LINE__, (sym), (scenario), (int)(official_rc), (int)(ours_rc))

// 小工具：构造 location。
cudaMemLocation MakeLoc(int type, int id) {
  cudaMemLocation l;
  std::memset(&l, 0, sizeof(l));
  l.type = static_cast<enum cudaMemLocationType>(type);
  l.id = id;
  return l;
}

// 小工具：构造批量拷贝属性。
cudaMemcpyAttributes MakeAttr(int src_access_order, int src_loc_type, int src_loc_id,
                              int dst_loc_type, int dst_loc_id, unsigned int flags) {
  cudaMemcpyAttributes a;
  std::memset(&a, 0, sizeof(a));
  a.srcAccessOrder = static_cast<enum cudaMemcpySrcAccessOrder>(src_access_order);
  a.srcLocHint = MakeLoc(src_loc_type, src_loc_id);
  a.dstLocHint = MakeLoc(dst_loc_type, dst_loc_id);
  a.flags = flags;
  return a;
}

// 流守卫（RAII）：用例结束必销毁（自清理，AGENTS.md §9.2.1 第 2 条）。
class StreamGuard {
 public:
  explicit StreamGuard(const Helpers& h) : h_(h) {
    if (h_.stream_create && h_.stream_create(&st_) != cudaSuccess) {
      st_ = nullptr;
    }
  }
  ~StreamGuard() {
    if (st_ && h_.stream_destroy) {
      h_.stream_destroy(st_);
    }
  }
  StreamGuard(const StreamGuard&) = delete;
  StreamGuard& operator=(const StreamGuard&) = delete;
  cudaStream_t get() const { return st_; }

 private:
  const Helpers& h_;
  cudaStream_t st_ = nullptr;
};

// 设备缓冲守卫（RAII）：分配设备内存，析构时 free。
// 支持移动（CopyRig 等聚合体按值返回 / 逐成员赋值需要）。
class DevBuf {
 public:
  explicit DevBuf(const Helpers& h, size_t bytes = 64) : h_(h) {
    if (h_.malloc_fn && h_.malloc_fn(&p_, bytes) != cudaSuccess) {
      p_ = nullptr;
    }
  }
  ~DevBuf() {
    if (p_ && h_.free_fn) {
      h_.free_fn(p_);
    }
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  DevBuf(DevBuf&& other) noexcept : h_(other.h_), p_(other.p_) {
    other.p_ = nullptr;
  }
  // 注意：**没有**移动赋值 —— h_ 是引用成员不可重绑；CopyRig 走聚合初始化
  // （prvalue 逐项构造成员）+ 移动构造（NRVO 回退），不需要移动赋值。
  void* get() const { return p_; }

 private:
  const Helpers& h_;
  void* p_ = nullptr;
};

// 主机缓冲守卫（RAII，cudaMallocHost）。
class HostBuf {
 public:
  explicit HostBuf(const Helpers& h, size_t bytes = 64) : h_(h) {
    if (h_.malloc_host && h_.malloc_host(&p_, bytes) != cudaSuccess) {
      p_ = nullptr;
    }
  }
  ~HostBuf() {
    if (p_ && h_.free_host) {
      h_.free_host(p_);
    }
  }
  HostBuf(const HostBuf&) = delete;
  HostBuf& operator=(const HostBuf&) = delete;
  void* get() const { return p_; }

 private:
  const Helpers& h_;
  void* p_ = nullptr;
};

// 哨兵：range-get 的出参缓冲（官方不写 → 我们必须保持原值）。
constexpr unsigned int kSentinel = 0x5a5a5a5au;

void FillSentinel(unsigned int* buf, size_t count_words) {
  for (size_t i = 0; i < count_words; ++i) {
    buf[i] = kSentinel;
  }
}

bool SentinelIntact(const unsigned int* buf, size_t count_words) {
  for (size_t i = 0; i < count_words; ++i) {
    if (buf[i] != kSentinel) {
      return false;
    }
  }
  return true;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 一、产物级检查（不依赖 GPU 行为）
// ════════════════════════════════════════════════════════════════════════════

TEST(UvmBatchSurface, AllThirteenSymbolsAreStrongDefinitions) {
  const std::string path = ProductPath();
  if (path.empty()) {
    SKIP_TEST("产物 libcudart.so.13 没找到（构建目录问题，不是代码缺陷）");
  }
  for (const char* symbol : kThirteenSymbols) {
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

TEST(UvmBatchSurface, AllSymbolsResolveFromBothSides) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("改名副本 / 产物 / runtime 未就绪（部署状态，不是代码缺陷）");
  }
  EXPECT_TRUE(r.official.ok);
  EXPECT_TRUE(r.ours.ok);
}

TEST(UvmBatchSurface, ProductSymbolsComeFromOurLibrary) {
  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("产物没找到");
  }
  // 13 个都反查归属（dladdr）—— 证明取到的全是我们那份而不是转发到的官方那份。
  const void* addresses[13] = {
      reinterpret_cast<const void*>(
          reinterpret_cast<uintptr_t>(ProductSymbol<MemAdviseFn>("cudaMemAdvise"))),
      reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(
          ProductSymbol<MemPrefetchAsyncFn>("cudaMemPrefetchAsync"))),
      reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(
          ProductSymbol<MemPrefetchBatchAsyncFn>("cudaMemPrefetchBatchAsync"))),
      reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(
          ProductSymbol<MemDiscardBatchAsyncFn>("cudaMemDiscardBatchAsync"))),
      reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(
          ProductSymbol<MemDiscardAndPrefetchBatchAsyncFn>(
              "cudaMemDiscardAndPrefetchBatchAsync"))),
      reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(
          ProductSymbol<MemRangeGetAttributeFn>("cudaMemRangeGetAttribute"))),
      reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(
          ProductSymbol<MemRangeGetAttributesFn>("cudaMemRangeGetAttributes"))),
      reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(
          ProductSymbol<MemcpyBatchAsyncFn>("cudaMemcpyBatchAsync"))),
      reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(
          ProductSymbol<MemPrefetchAsyncFn>("cudaMemPrefetchAsync_ptsz"))),
      reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(
          ProductSymbol<MemPrefetchBatchAsyncFn>("cudaMemPrefetchBatchAsync_ptsz"))),
      reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(
          ProductSymbol<MemDiscardBatchAsyncFn>("cudaMemDiscardBatchAsync_ptsz"))),
      reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(
          ProductSymbol<MemDiscardAndPrefetchBatchAsyncFn>(
              "cudaMemDiscardAndPrefetchBatchAsync_ptsz"))),
      reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(
          ProductSymbol<MemcpyBatchAsyncFn>("cudaMemcpyBatchAsync_ptsz"))),
  };
  for (size_t i = 0; i < 13; ++i) {
    if (addresses[i] == nullptr) {
      ::opencuda::test::ReportFailure(__FILE__, __LINE__,
                                      std::string(kThirteenSymbols[i]) + " 在产物里取不到");
      continue;
    }
    const std::string owner = OwnerPathOf(addresses[i]);
    if (owner != product) {
      ::opencuda::test::ReportFailure(
          __FILE__, __LINE__,
          std::string(kThirteenSymbols[i]) + " 归属不是产物: " + owner);
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 二、本地路径证明（不是转发）
// ════════════════════════════════════════════════════════════════════════════

TEST(UvmBatchLocalPath, CallCounterProvesLocalImplementation) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  if (r.h.local_count == nullptr) {
    ::opencuda::test::ReportFailure(__FILE__, __LINE__,
                                    "产物里没有 opencuda_cudart_uvm_batch_local_count");
    return;
  }
  const unsigned long long before = r.h.local_count();
  // 三次「怎么都会返回」的调用（本机无 UVM → 全是错误码，但入口一定走到了）。
  r.ours.mem_advise(nullptr, 0, cudaMemAdviseSetReadMostly, MakeLoc(1, 0));
  r.ours.mem_range_get_attribute(nullptr, 0, cudaMemRangeAttributeReadMostly, nullptr, 0);
  r.ours.memcpy_batch_async(nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0, kStreamPerThread);
  const unsigned long long after = r.h.local_count();
  // 3 次调用 → 计数至少 +3（证明走的是本地实现，不是转发层的弱桩）。
  EXPECT_TRUE(after >= before + 3);
}

TEST(UvmBatchLocalPath, ForwardCounterDoesNotMove) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  if (r.h.forward_count == nullptr) {
    SKIP_TEST("产物里没有 opencuda_cudart_runtime_forward_count");
  }
  const unsigned long long before = r.h.forward_count();
  r.ours.mem_advise(nullptr, 0, cudaMemAdviseSetReadMostly, MakeLoc(1, 0));
  r.ours.mem_range_get_attribute(nullptr, 0, cudaMemRangeAttributeReadMostly, nullptr, 0);
  const unsigned long long after = r.h.forward_count();
  // 我们的实现是**驱动直通**，不经过转发层 → 转发计数不应增加。
  EXPECT_EQ(after, before);
}

// ════════════════════════════════════════════════════════════════════════════
// 三、ABI / 布局 / 枚举（与驱动侧逐项一致；实现里已有 static_assert，
//     这里是**运行期**复核 + 给实测表供数）
// ════════════════════════════════════════════════════════════════════════════

TEST(UvmBatchAbi, StructSizesAndOffsetsMatchDriverSide) {
  // cudaMemLocation ↔ CUmemLocation（实测 sizeof=8、type@0、id@4）
  EXPECT_EQ(sizeof(cudaMemLocation), sizeof(CUmemLocation));
  EXPECT_EQ(sizeof(cudaMemLocation), static_cast<size_t>(8));
  EXPECT_EQ(offsetof(cudaMemLocation, type), offsetof(CUmemLocation, type));
  EXPECT_EQ(offsetof(cudaMemLocation, id), offsetof(CUmemLocation, id));
  EXPECT_EQ(offsetof(cudaMemLocation, type), static_cast<size_t>(0));
  EXPECT_EQ(offsetof(cudaMemLocation, id), static_cast<size_t>(4));
  // cudaMemcpyAttributes ↔ CUmemcpyAttributes（实测 sizeof=24、0/4/12/20）
  EXPECT_EQ(sizeof(cudaMemcpyAttributes), sizeof(CUmemcpyAttributes));
  EXPECT_EQ(sizeof(cudaMemcpyAttributes), static_cast<size_t>(24));
  EXPECT_EQ(offsetof(cudaMemcpyAttributes, srcAccessOrder),
            offsetof(CUmemcpyAttributes, srcAccessOrder));
  EXPECT_EQ(offsetof(cudaMemcpyAttributes, srcLocHint), offsetof(CUmemcpyAttributes, srcLocHint));
  EXPECT_EQ(offsetof(cudaMemcpyAttributes, dstLocHint), offsetof(CUmemcpyAttributes, dstLocHint));
  EXPECT_EQ(offsetof(cudaMemcpyAttributes, flags), offsetof(CUmemcpyAttributes, flags));
  EXPECT_EQ(offsetof(cudaMemcpyAttributes, srcAccessOrder), static_cast<size_t>(0));
  EXPECT_EQ(offsetof(cudaMemcpyAttributes, srcLocHint), static_cast<size_t>(4));
  EXPECT_EQ(offsetof(cudaMemcpyAttributes, dstLocHint), static_cast<size_t>(12));
  EXPECT_EQ(offsetof(cudaMemcpyAttributes, flags), static_cast<size_t>(20));
  EXPECT_EQ(sizeof(cudaMemcpyAttributes::flags), sizeof(unsigned int));
  // 指针数组 reinterpret 的前提（实现里的 static_assert 的运行期版）。
  EXPECT_EQ(sizeof(CUdeviceptr), sizeof(void*));
}

TEST(UvmBatchAbi, EnumValuesMatchDriverSide) {
  // cudaMemoryAdvise ↔ CUmem_advise（1..6）
  EXPECT_EQ(static_cast<int>(cudaMemAdviseSetReadMostly),
            static_cast<int>(CU_MEM_ADVISE_SET_READ_MOSTLY));
  EXPECT_EQ(static_cast<int>(cudaMemAdviseUnsetReadMostly),
            static_cast<int>(CU_MEM_ADVISE_UNSET_READ_MOSTLY));
  EXPECT_EQ(static_cast<int>(cudaMemAdviseSetPreferredLocation),
            static_cast<int>(CU_MEM_ADVISE_SET_PREFERRED_LOCATION));
  EXPECT_EQ(static_cast<int>(cudaMemAdviseUnsetPreferredLocation),
            static_cast<int>(CU_MEM_ADVISE_UNSET_PREFERRED_LOCATION));
  EXPECT_EQ(static_cast<int>(cudaMemAdviseSetAccessedBy),
            static_cast<int>(CU_MEM_ADVISE_SET_ACCESSED_BY));
  EXPECT_EQ(static_cast<int>(cudaMemAdviseUnsetAccessedBy),
            static_cast<int>(CU_MEM_ADVISE_UNSET_ACCESSED_BY));
  // cudaMemRangeAttribute ↔ CUmem_range_attribute（1..8）
  EXPECT_EQ(static_cast<int>(cudaMemRangeAttributeReadMostly),
            static_cast<int>(CU_MEM_RANGE_ATTRIBUTE_READ_MOSTLY));
  EXPECT_EQ(static_cast<int>(cudaMemRangeAttributePreferredLocation),
            static_cast<int>(CU_MEM_RANGE_ATTRIBUTE_PREFERRED_LOCATION));
  EXPECT_EQ(static_cast<int>(cudaMemRangeAttributeAccessedBy),
            static_cast<int>(CU_MEM_RANGE_ATTRIBUTE_ACCESSED_BY));
  EXPECT_EQ(static_cast<int>(cudaMemRangeAttributeLastPrefetchLocation),
            static_cast<int>(CU_MEM_RANGE_ATTRIBUTE_LAST_PREFETCH_LOCATION));
  EXPECT_EQ(static_cast<int>(cudaMemRangeAttributePreferredLocationType),
            static_cast<int>(CU_MEM_RANGE_ATTRIBUTE_PREFERRED_LOCATION_TYPE));
  EXPECT_EQ(static_cast<int>(cudaMemRangeAttributePreferredLocationId),
            static_cast<int>(CU_MEM_RANGE_ATTRIBUTE_PREFERRED_LOCATION_ID));
  EXPECT_EQ(static_cast<int>(cudaMemRangeAttributeLastPrefetchLocationType),
            static_cast<int>(CU_MEM_RANGE_ATTRIBUTE_LAST_PREFETCH_LOCATION_TYPE));
  EXPECT_EQ(static_cast<int>(cudaMemRangeAttributeLastPrefetchLocationId),
            static_cast<int>(CU_MEM_RANGE_ATTRIBUTE_LAST_PREFETCH_LOCATION_ID));
  // cudaMemLocationType ↔ CUmemLocationType（Invalid=None=0、Device=1、Host=2、
  // HostNuma=3、HostNumaCurrent=4）
  EXPECT_EQ(static_cast<int>(cudaMemLocationTypeInvalid),
            static_cast<int>(CU_MEM_LOCATION_TYPE_INVALID));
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
  // cudaMemcpySrcAccessOrder ↔ CUmemcpySrcAccessOrder（0..3、Max=0x7FFFFFFF）
  EXPECT_EQ(static_cast<int>(cudaMemcpySrcAccessOrderInvalid),
            static_cast<int>(CU_MEMCPY_SRC_ACCESS_ORDER_INVALID));
  EXPECT_EQ(static_cast<int>(cudaMemcpySrcAccessOrderStream),
            static_cast<int>(CU_MEMCPY_SRC_ACCESS_ORDER_STREAM));
  EXPECT_EQ(static_cast<int>(cudaMemcpySrcAccessOrderDuringApiCall),
            static_cast<int>(CU_MEMCPY_SRC_ACCESS_ORDER_DURING_API_CALL));
  EXPECT_EQ(static_cast<int>(cudaMemcpySrcAccessOrderAny),
            static_cast<int>(CU_MEMCPY_SRC_ACCESS_ORDER_ANY));
  EXPECT_EQ(static_cast<int>(cudaMemcpySrcAccessOrderMax),
            static_cast<int>(CU_MEMCPY_SRC_ACCESS_ORDER_MAX));
  // cudaMemcpyFlags ↔ CUmemcpyFlags（0 / 1）
  EXPECT_EQ(static_cast<int>(cudaMemcpyFlagDefault),
            static_cast<int>(CU_MEMCPY_FLAG_DEFAULT));
  EXPECT_EQ(static_cast<int>(cudaMemcpyFlagPreferOverlapWithCompute),
            static_cast<int>(CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE));
}

// ════════════════════════════════════════════════════════════════════════════
// 四、cudaMemAdvise —— 全矩阵（advice × location × 指针 × count）
//
// 本机（无 UVM）的预期（2026-12-05 实测，供实测表对照）：
//   * location.type ∈ {HostNuma, HostNumaCurrent} → 0（驱动早退，连 NULL 也是）；
//   * advice ∈ {3,5,6} 且 location={Device,..} → 101（cudaErrorInvalidDevice）；
//   * 其余 → 1。
// ⚠ 断言的**契约**是「两侧逐值相等」；具体数值只 dump 不硬编码
//   （硬编码会在驱动升级时变成假失败 —— 数值表进 docs/reports/surface/）。
// ════════════════════════════════════════════════════════════════════════════

TEST(UvmBatchAdvise, MatrixMatchesOfficial) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  DevBuf dev(r.h, 4096);
  ASSERT_TRUE(dev.get() != nullptr);
  std::vector<unsigned char> hostbuf(64, 0x33);
  void* host_ptr = hostbuf.data();

  const int advices[] = {1, 2, 3, 4, 5, 6, 0, 7, 99, -1};
  const int loc_types[] = {1 /*Device*/, 2 /*Host*/, 3 /*HostNuma*/, 4 /*HostNumaCurrent*/,
                           0 /*Invalid*/, 99};
  for (int advice : advices) {
    for (int lt : loc_types) {
      const cudaMemLocation loc = MakeLoc(lt, 0);
      CMP_RC("cudaMemAdvise",
             ("dev+advice=" + std::to_string(advice) + "+locType=" + std::to_string(lt)).c_str(),
             r.official.mem_advise(dev.get(), 4096, static_cast<cudaMemoryAdvise>(advice), loc),
             r.ours.mem_advise(dev.get(), 4096, static_cast<cudaMemoryAdvise>(advice), loc));
    }
  }

  // id 越界 / 负数（Device 与 Host 与 HostNuma 三种 type 下）。
  const int ids[] = {0, 1, 99, -1};
  for (int advice : {1, 3}) {
    for (int lt : {1, 2, 3}) {
      for (int id : ids) {
        const cudaMemLocation loc = MakeLoc(lt, id);
        CMP_RC("cudaMemAdvise",
               ("dev+advice=" + std::to_string(advice) + "+locType=" + std::to_string(lt) +
                "+id=" + std::to_string(id))
                   .c_str(),
               r.official.mem_advise(dev.get(), 4096, static_cast<cudaMemoryAdvise>(advice), loc),
               r.ours.mem_advise(dev.get(), 4096, static_cast<cudaMemoryAdvise>(advice), loc));
      }
    }
  }

  // 指针 / count 变体（advice=1、{Device,0}）。
  CMP_RC("cudaMemAdvise", "NULL+count4096+advice1+{Device,0}",
         r.official.mem_advise(nullptr, 4096, cudaMemAdviseSetReadMostly, MakeLoc(1, 0)),
         r.ours.mem_advise(nullptr, 4096, cudaMemAdviseSetReadMostly, MakeLoc(1, 0)));
  CMP_RC("cudaMemAdvise", "hostptr+count64+advice1+{Device,0}",
         r.official.mem_advise(host_ptr, 64, cudaMemAdviseSetReadMostly, MakeLoc(1, 0)),
         r.ours.mem_advise(host_ptr, 64, cudaMemAdviseSetReadMostly, MakeLoc(1, 0)));
  CMP_RC("cudaMemAdvise", "dev+count0+advice1+{Device,0}",
         r.official.mem_advise(dev.get(), 0, cudaMemAdviseSetReadMostly, MakeLoc(1, 0)),
         r.ours.mem_advise(dev.get(), 0, cudaMemAdviseSetReadMostly, MakeLoc(1, 0)));
  CMP_RC("cudaMemAdvise", "dev+count1MB+advice1+{Device,0}",
         r.official.mem_advise(dev.get(), 1024 * 1024, cudaMemAdviseSetReadMostly, MakeLoc(1, 0)),
         r.ours.mem_advise(dev.get(), 1024 * 1024, cudaMemAdviseSetReadMostly, MakeLoc(1, 0)));

  // 「两个（多个）参数同时非法」—— 校验顺序探针（本项目已因此错过 4 次）。
  CMP_RC("cudaMemAdvise", "BOTH-INVALID NULL+count0+advice99+{99,-1}",
         r.official.mem_advise(nullptr, 0, static_cast<cudaMemoryAdvise>(99), MakeLoc(99, -1)),
         r.ours.mem_advise(nullptr, 0, static_cast<cudaMemoryAdvise>(99), MakeLoc(99, -1)));
  CMP_RC("cudaMemAdvise", "BOTH-INVALID NULL+advice99+{Device,0}",
         r.official.mem_advise(nullptr, 4096, static_cast<cudaMemoryAdvise>(99), MakeLoc(1, 0)),
         r.ours.mem_advise(nullptr, 4096, static_cast<cudaMemoryAdvise>(99), MakeLoc(1, 0)));
  CMP_RC("cudaMemAdvise", "BOTH-INVALID dev+count0+advice99+{Invalid,0}",
         r.official.mem_advise(dev.get(), 0, static_cast<cudaMemoryAdvise>(99), MakeLoc(0, 0)),
         r.ours.mem_advise(dev.get(), 0, static_cast<cudaMemoryAdvise>(99), MakeLoc(0, 0)));
  CMP_RC("cudaMemAdvise", "BOTH-INVALID hostptr+advice99+{HostNuma,99}",
         r.official.mem_advise(host_ptr, 64, static_cast<cudaMemoryAdvise>(99), MakeLoc(3, 99)),
         r.ours.mem_advise(host_ptr, 64, static_cast<cudaMemoryAdvise>(99), MakeLoc(3, 99)));
}

// ════════════════════════════════════════════════════════════════════════════
// 五、cudaMemPrefetchAsync（基名 + _ptsz）
//
// 本机（无 UVM）实测：任何入参组合 → 1（驱动在入口就拒）。校验顺序本机
// 测不出来 → 契约仍是「两侧逐值相等」。
// ════════════════════════════════════════════════════════════════════════════

TEST(UvmBatchPrefetch, MatrixMatchesOfficial) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  DevBuf dev(r.h, 4096);
  ASSERT_TRUE(dev.get() != nullptr);
  std::vector<unsigned char> hostbuf(64, 0x44);
  StreamGuard st(r.h);
  ASSERT_TRUE(st.get() != nullptr);

  const cudaStream_t streams[] = {kStreamDefault, kStreamLegacy, kStreamPerThread};
  // 自定义流 + 三种特殊流 × location 全类型 × flags 变体。
  for (int lt : {1, 2, 3, 4, 0, 99}) {
    for (cudaStream_t s : streams) {
      CMP_RC("cudaMemPrefetchAsync",
             ("dev+{locType=" + std::to_string(lt) + ",0}+flags0+special-stream").c_str(),
             r.official.mem_prefetch_async(dev.get(), 4096, MakeLoc(lt, 0), 0, s),
             r.ours.mem_prefetch_async(dev.get(), 4096, MakeLoc(lt, 0), 0, s));
    }
  }
  CMP_RC("cudaMemPrefetchAsync", "dev+{Device,0}+flags0+custom-stream",
         r.official.mem_prefetch_async(dev.get(), 4096, MakeLoc(1, 0), 0, st.get()),
         r.ours.mem_prefetch_async(dev.get(), 4096, MakeLoc(1, 0), 0, st.get()));
  for (unsigned int flags : {0u, 1u, 0x80000000u}) {
    CMP_RC("cudaMemPrefetchAsync",
           ("dev+{Device,0}+flags=" + std::to_string(flags) + "+custom").c_str(),
           r.official.mem_prefetch_async(dev.get(), 4096, MakeLoc(1, 0), flags, st.get()),
           r.ours.mem_prefetch_async(dev.get(), 4096, MakeLoc(1, 0), flags, st.get()));
  }
  // 指针 / count 变体。
  CMP_RC("cudaMemPrefetchAsync", "NULL+{Device,0}+custom",
         r.official.mem_prefetch_async(nullptr, 4096, MakeLoc(1, 0), 0, st.get()),
         r.ours.mem_prefetch_async(nullptr, 4096, MakeLoc(1, 0), 0, st.get()));
  CMP_RC("cudaMemPrefetchAsync", "hostptr+{Device,0}+custom",
         r.official.mem_prefetch_async(hostbuf.data(), 64, MakeLoc(1, 0), 0, st.get()),
         r.ours.mem_prefetch_async(hostbuf.data(), 64, MakeLoc(1, 0), 0, st.get()));
  CMP_RC("cudaMemPrefetchAsync", "dev+count0+{Device,0}+custom",
         r.official.mem_prefetch_async(dev.get(), 0, MakeLoc(1, 0), 0, st.get()),
         r.ours.mem_prefetch_async(dev.get(), 0, MakeLoc(1, 0), 0, st.get()));
  CMP_RC("cudaMemPrefetchAsync", "dev+count1MB+{Device,0}+custom",
         r.official.mem_prefetch_async(dev.get(), 1024 * 1024, MakeLoc(1, 0), 0, st.get()),
         r.ours.mem_prefetch_async(dev.get(), 1024 * 1024, MakeLoc(1, 0), 0, st.get()));
  CMP_RC("cudaMemPrefetchAsync", "dev+{Device,99}+custom",
         r.official.mem_prefetch_async(dev.get(), 4096, MakeLoc(1, 99), 0, st.get()),
         r.ours.mem_prefetch_async(dev.get(), 4096, MakeLoc(1, 99), 0, st.get()));
  // 「两个参数同时非法」。
  CMP_RC("cudaMemPrefetchAsync", "BOTH-INVALID NULL+count0+{99,99}+flags1+legacy",
         r.official.mem_prefetch_async(nullptr, 0, MakeLoc(99, 99), 1, kStreamLegacy),
         r.ours.mem_prefetch_async(nullptr, 0, MakeLoc(99, 99), 1, kStreamLegacy));
  CMP_RC("cudaMemPrefetchAsync", "BOTH-INVALID hostptr+count0+{Invalid,0}+default-stream",
         r.official.mem_prefetch_async(hostbuf.data(), 0, MakeLoc(0, 0), 0, kStreamDefault),
         r.ours.mem_prefetch_async(hostbuf.data(), 0, MakeLoc(0, 0), 0, kStreamDefault));
  r.h.device_sync();
}

TEST(UvmBatchPrefetch, PtszVariantMatchesOfficial) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  DevBuf dev(r.h, 4096);
  ASSERT_TRUE(dev.get() != nullptr);
  StreamGuard st(r.h);
  ASSERT_TRUE(st.get() != nullptr);

  // 本机无 UVM → 四种流下官方 _ptsz 与基名都返回 1（实测）→ 翻译差异**测不出**。
  // 契约：我们的 _ptsz == 官方 _ptsz（逐流）。
  const cudaStream_t streams[] = {kStreamDefault, kStreamLegacy, kStreamPerThread};
  for (cudaStream_t s : streams) {
    CMP_RC("cudaMemPrefetchAsync_ptsz",
           ("dev+{Device,0}+special-stream=" + std::to_string(reinterpret_cast<uintptr_t>(s))).c_str(),
           r.official.mem_prefetch_async_ptsz(dev.get(), 4096, MakeLoc(1, 0), 0, s),
           r.ours.mem_prefetch_async_ptsz(dev.get(), 4096, MakeLoc(1, 0), 0, s));
  }
  CMP_RC("cudaMemPrefetchAsync_ptsz", "dev+{Device,0}+custom",
         r.official.mem_prefetch_async_ptsz(dev.get(), 4096, MakeLoc(1, 0), 0, st.get()),
         r.ours.mem_prefetch_async_ptsz(dev.get(), 4096, MakeLoc(1, 0), 0, st.get()));
  CMP_RC("cudaMemPrefetchAsync_ptsz", "BOTH-INVALID NULL+{99,99}+flags1+default",
         r.official.mem_prefetch_async_ptsz(nullptr, 0, MakeLoc(99, 99), 1, kStreamDefault),
         r.ours.mem_prefetch_async_ptsz(nullptr, 0, MakeLoc(99, 99), 1, kStreamDefault));
  r.h.device_sync();
}

// ════════════════════════════════════════════════════════════════════════════
// 六、cudaMemPrefetchBatchAsync / DiscardBatch / DiscardAndPrefetchBatch
//     （+ 各自 _ptsz）
//
// 本机（无 UVM）实测：全部 → 1；无一段错误。校验顺序本机测不出 → 契约是
// 「两侧逐值相等」。⚠ count 很大只用 NULL 数组 + 1<<24（不测 SIZE_MAX）。
// ════════════════════════════════════════════════════════════════════════════

namespace {
// 批量族的公共场景跑法：官方与我们各调一次。
// dptrs/sizes/locs/idxs 由调用方准备好（本函数不复制数组）。
void RunPrefetchBatchCase(const Ready& r, const char* scenario, void** dptrs, size_t* sizes,
                          size_t count, cudaMemLocation* locs, size_t* idxs, size_t num_locs,
                          unsigned long long flags, cudaStream_t stream) {
  CMP_RC("cudaMemPrefetchBatchAsync", scenario,
         r.official.mem_prefetch_batch_async(dptrs, sizes, count, locs, idxs, num_locs, flags,
                                             stream),
         r.ours.mem_prefetch_batch_async(dptrs, sizes, count, locs, idxs, num_locs, flags,
                                         stream));
}
void RunDiscardBatchCase(const Ready& r, const char* scenario, void** dptrs, size_t* sizes,
                         size_t count, unsigned long long flags, cudaStream_t stream) {
  CMP_RC("cudaMemDiscardBatchAsync", scenario,
         r.official.mem_discard_batch_async(dptrs, sizes, count, flags, stream),
         r.ours.mem_discard_batch_async(dptrs, sizes, count, flags, stream));
}
void RunDiscardPrefetchBatchCase(const Ready& r, const char* scenario, void** dptrs,
                                 size_t* sizes, size_t count, cudaMemLocation* locs,
                                 size_t* idxs, size_t num_locs, unsigned long long flags,
                                 cudaStream_t stream) {
  CMP_RC("cudaMemDiscardAndPrefetchBatchAsync", scenario,
         r.official.mem_discard_and_prefetch_batch_async(dptrs, sizes, count, locs, idxs,
                                                         num_locs, flags, stream),
         r.ours.mem_discard_and_prefetch_batch_async(dptrs, sizes, count, locs, idxs, num_locs,
                                                     flags, stream));
}
}  // namespace

TEST(UvmBatchPrefetchBatch, MatrixMatchesOfficial) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  DevBuf d0(r.h, 64), d1(r.h, 64);
  ASSERT_TRUE(d0.get() && d1.get());
  void* dptrs[2] = {d0.get(), d1.get()};
  size_t sizes[2] = {64, 64};
  size_t zero_sizes[2] = {0, 64};
  size_t big_sizes[2] = {4096, 4096};  // 超出 64 字节的分配
  cudaMemLocation locs[2] = {MakeLoc(1, 0), MakeLoc(1, 0)};
  cudaMemLocation bad_locs[2] = {MakeLoc(99, 99), MakeLoc(1, 0)};
  size_t idxs01[2] = {0, 1};
  size_t idxs_bad[2] = {5, 5};  // ≥ count
  size_t idxs_one[1] = {0};
  StreamGuard st(r.h);
  ASSERT_TRUE(st.get());

  RunPrefetchBatchCase(r, "valid+custom", dptrs, sizes, 2, locs, idxs01, 2, 0, st.get());
  RunPrefetchBatchCase(r, "valid+locsNULL+numLocs0", dptrs, sizes, 2, nullptr, nullptr, 0, 0,
                       st.get());
  RunPrefetchBatchCase(r, "locsNULL+numLocs2", dptrs, sizes, 2, nullptr, nullptr, 2, 0,
                       st.get());
  RunPrefetchBatchCase(r, "locs!=NULL+numLocs0", dptrs, sizes, 2, locs, idxs01, 0, 0,
                       st.get());
  RunPrefetchBatchCase(r, "idxs={5,5}(>=count)+numLocs2", dptrs, sizes, 2, locs, idxs_bad, 2, 0,
                       st.get());
  RunPrefetchBatchCase(r, "idxsNULL+numLocs1", dptrs, sizes, 2, locs, nullptr, 1, 0, st.get());
  RunPrefetchBatchCase(r, "dptrsNULL+sizesOK", nullptr, sizes, 2, locs, idxs01, 2, 0,
                       st.get());
  RunPrefetchBatchCase(r, "sizesNULL+dptrsOK", dptrs, nullptr, 2, locs, idxs01, 2, 0,
                       st.get());
  RunPrefetchBatchCase(r, "NULLs+count0", nullptr, nullptr, 0, nullptr, nullptr, 0, 0,
                       st.get());
  RunPrefetchBatchCase(r, "NULLs+count(1<<24)", nullptr, nullptr, static_cast<size_t>(1) << 24,
                       nullptr, nullptr, 0, 0, st.get());
  RunPrefetchBatchCase(r, "count0+validArrays", dptrs, sizes, 0, locs, idxs01, 2, 0,
                       st.get());
  RunPrefetchBatchCase(r, "sizes={0,64}", dptrs, zero_sizes, 2, locs, idxs01, 2, 0, st.get());
  RunPrefetchBatchCase(r, "sizes={4096,4096}(>alloc)", dptrs, big_sizes, 2, locs, idxs01, 2, 0,
                       st.get());
  RunPrefetchBatchCase(r, "locs={99,99}", dptrs, sizes, 2, bad_locs, idxs01, 2, 0, st.get());
  RunPrefetchBatchCase(r, "flags=1", dptrs, sizes, 2, locs, idxs01, 2, 1, st.get());
  RunPrefetchBatchCase(r, "flags=ULLONG_MAX", dptrs, sizes, 2, locs, idxs01, 2,
                       ~0ull, st.get());
  for (cudaStream_t s : {kStreamDefault, kStreamLegacy, kStreamPerThread}) {
    RunPrefetchBatchCase(r, "valid+special-stream", dptrs, sizes, 2, locs, idxs01, 2, 0, s);
  }
  RunPrefetchBatchCase(r, "BOTH-INVALID dptrsNULL+idxs={9}+flagsMAX", nullptr, sizes, 2, locs,
                       idxs_one, 1, ~0ull, st.get());
  r.h.device_sync();

  // _ptsz：三种特殊流 + 自定义流。
  for (cudaStream_t s : {kStreamDefault, kStreamLegacy, kStreamPerThread}) {
    CMP_RC("cudaMemPrefetchBatchAsync_ptsz", "valid+special-stream",
           r.official.mem_prefetch_batch_async_ptsz(dptrs, sizes, 2, locs, idxs01, 2, 0, s),
           r.ours.mem_prefetch_batch_async_ptsz(dptrs, sizes, 2, locs, idxs01, 2, 0, s));
  }
  CMP_RC("cudaMemPrefetchBatchAsync_ptsz", "valid+custom",
         r.official.mem_prefetch_batch_async_ptsz(dptrs, sizes, 2, locs, idxs01, 2, 0,
                                                  st.get()),
         r.ours.mem_prefetch_batch_async_ptsz(dptrs, sizes, 2, locs, idxs01, 2, 0, st.get()));
  CMP_RC("cudaMemPrefetchBatchAsync_ptsz", "BOTH-INVALID NULLs+count0+default",
         r.official.mem_prefetch_batch_async_ptsz(nullptr, nullptr, 0, nullptr, nullptr, 0, 0,
                                                  kStreamDefault),
         r.ours.mem_prefetch_batch_async_ptsz(nullptr, nullptr, 0, nullptr, nullptr, 0, 0,
                                              kStreamDefault));
  r.h.device_sync();
}

TEST(UvmBatchDiscardBatch, MatrixMatchesOfficial) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  DevBuf d0(r.h, 64), d1(r.h, 64);
  ASSERT_TRUE(d0.get() && d1.get());
  void* dptrs[2] = {d0.get(), d1.get()};
  size_t sizes[2] = {64, 64};
  size_t zero_sizes[2] = {0, 64};
  size_t big_sizes[2] = {4096, 4096};
  StreamGuard st(r.h);
  ASSERT_TRUE(st.get());

  RunDiscardBatchCase(r, "valid+custom", dptrs, sizes, 2, 0, st.get());
  RunDiscardBatchCase(r, "dptrsNULL", nullptr, sizes, 2, 0, st.get());
  RunDiscardBatchCase(r, "sizesNULL", dptrs, nullptr, 2, 0, st.get());
  RunDiscardBatchCase(r, "NULLs+count0", nullptr, nullptr, 0, 0, st.get());
  RunDiscardBatchCase(r, "NULLs+count(1<<24)", nullptr, nullptr, static_cast<size_t>(1) << 24,
                      0, st.get());
  RunDiscardBatchCase(r, "count0+validArrays", dptrs, sizes, 0, 0, st.get());
  RunDiscardBatchCase(r, "sizes={0,64}", dptrs, zero_sizes, 2, 0, st.get());
  RunDiscardBatchCase(r, "sizes={4096,4096}(>alloc)", dptrs, big_sizes, 2, 0, st.get());
  RunDiscardBatchCase(r, "flags=1", dptrs, sizes, 2, 1, st.get());
  RunDiscardBatchCase(r, "flags=ULLONG_MAX", dptrs, sizes, 2, ~0ull, st.get());
  for (cudaStream_t s : {kStreamDefault, kStreamLegacy, kStreamPerThread}) {
    RunDiscardBatchCase(r, "valid+special-stream", dptrs, sizes, 2, 0, s);
  }
  RunDiscardBatchCase(r, "BOTH-INVALID NULLs+flagsMAX+default", nullptr, nullptr, 0, ~0ull,
                      kStreamDefault);
  r.h.device_sync();

  for (cudaStream_t s : {kStreamDefault, kStreamLegacy, kStreamPerThread}) {
    CMP_RC("cudaMemDiscardBatchAsync_ptsz", "valid+special-stream",
           r.official.mem_discard_batch_async_ptsz(dptrs, sizes, 2, 0, s),
           r.ours.mem_discard_batch_async_ptsz(dptrs, sizes, 2, 0, s));
  }
  CMP_RC("cudaMemDiscardBatchAsync_ptsz", "valid+custom",
         r.official.mem_discard_batch_async_ptsz(dptrs, sizes, 2, 0, st.get()),
         r.ours.mem_discard_batch_async_ptsz(dptrs, sizes, 2, 0, st.get()));
  CMP_RC("cudaMemDiscardBatchAsync_ptsz", "BOTH-INVALID NULLs+flagsMAX+default",
         r.official.mem_discard_batch_async_ptsz(nullptr, nullptr, 0, ~0ull, kStreamDefault),
         r.ours.mem_discard_batch_async_ptsz(nullptr, nullptr, 0, ~0ull, kStreamDefault));
  r.h.device_sync();
}

TEST(UvmBatchDiscardAndPrefetchBatch, MatrixMatchesOfficial) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  DevBuf d0(r.h, 64), d1(r.h, 64);
  ASSERT_TRUE(d0.get() && d1.get());
  void* dptrs[2] = {d0.get(), d1.get()};
  size_t sizes[2] = {64, 64};
  size_t zero_sizes[2] = {0, 64};
  cudaMemLocation locs[2] = {MakeLoc(1, 0), MakeLoc(1, 0)};
  size_t idxs01[2] = {0, 1};
  size_t idxs_bad[2] = {5, 5};
  StreamGuard st(r.h);
  ASSERT_TRUE(st.get());

  RunDiscardPrefetchBatchCase(r, "valid+custom", dptrs, sizes, 2, locs, idxs01, 2, 0,
                              st.get());
  RunDiscardPrefetchBatchCase(r, "locsNULL+numLocs0", dptrs, sizes, 2, nullptr, nullptr, 0, 0,
                              st.get());
  RunDiscardPrefetchBatchCase(r, "locsNULL+numLocs2", dptrs, sizes, 2, nullptr, nullptr, 2, 0,
                              st.get());
  RunDiscardPrefetchBatchCase(r, "locs!=NULL+numLocs0", dptrs, sizes, 2, locs, idxs01, 0, 0,
                              st.get());
  RunDiscardPrefetchBatchCase(r, "idxs={5,5}(>=count)", dptrs, sizes, 2, locs, idxs_bad, 2, 0,
                              st.get());
  RunDiscardPrefetchBatchCase(r, "idxsNULL+numLocs1", dptrs, sizes, 2, locs, nullptr, 1, 0,
                              st.get());
  RunDiscardPrefetchBatchCase(r, "dptrsNULL", nullptr, sizes, 2, locs, idxs01, 2, 0, st.get());
  RunDiscardPrefetchBatchCase(r, "sizesNULL", dptrs, nullptr, 2, locs, idxs01, 2, 0, st.get());
  RunDiscardPrefetchBatchCase(r, "NULLs+count0", nullptr, nullptr, 0, nullptr, nullptr, 0, 0,
                              st.get());
  RunDiscardPrefetchBatchCase(r, "NULLs+count(1<<24)", nullptr, nullptr,
                              static_cast<size_t>(1) << 24, nullptr, nullptr, 0, 0, st.get());
  RunDiscardPrefetchBatchCase(r, "count0+validArrays", dptrs, sizes, 0, locs, idxs01, 2, 0,
                              st.get());
  RunDiscardPrefetchBatchCase(r, "sizes={0,64}", dptrs, zero_sizes, 2, locs, idxs01, 2, 0,
                              st.get());
  RunDiscardPrefetchBatchCase(r, "flags=1", dptrs, sizes, 2, locs, idxs01, 2, 1, st.get());
  RunDiscardPrefetchBatchCase(r, "flags=ULLONG_MAX", dptrs, sizes, 2, locs, idxs01, 2, ~0ull,
                              st.get());
  for (cudaStream_t s : {kStreamDefault, kStreamLegacy, kStreamPerThread}) {
    RunDiscardPrefetchBatchCase(r, "valid+special-stream", dptrs, sizes, 2, locs, idxs01, 2, 0,
                                s);
  }
  RunDiscardPrefetchBatchCase(r, "BOTH-INVALID dptrsNULL+idxs={9}+flagsMAX", nullptr, sizes, 2,
                              locs, idxs01, 1, ~0ull, st.get());
  r.h.device_sync();

  for (cudaStream_t s : {kStreamDefault, kStreamLegacy, kStreamPerThread}) {
    CMP_RC("cudaMemDiscardAndPrefetchBatchAsync_ptsz", "valid+special-stream",
           r.official.mem_discard_and_prefetch_batch_async_ptsz(dptrs, sizes, 2, locs, idxs01, 2,
                                                                0, s),
           r.ours.mem_discard_and_prefetch_batch_async_ptsz(dptrs, sizes, 2, locs, idxs01, 2, 0,
                                                            s));
  }
  CMP_RC("cudaMemDiscardAndPrefetchBatchAsync_ptsz", "valid+custom",
         r.official.mem_discard_and_prefetch_batch_async_ptsz(dptrs, sizes, 2, locs, idxs01, 2, 0,
                                                              st.get()),
         r.ours.mem_discard_and_prefetch_batch_async_ptsz(dptrs, sizes, 2, locs, idxs01, 2, 0,
                                                          st.get()));
  CMP_RC("cudaMemDiscardAndPrefetchBatchAsync_ptsz", "BOTH-INVALID NULLs+count0+default",
         r.official.mem_discard_and_prefetch_batch_async_ptsz(nullptr, nullptr, 0, nullptr,
                                                              nullptr, 0, 0, kStreamDefault),
         r.ours.mem_discard_and_prefetch_batch_async_ptsz(nullptr, nullptr, 0, nullptr, nullptr,
                                                          0, 0, kStreamDefault));
  r.h.device_sync();
}

// ════════════════════════════════════════════════════════════════════════════
// 七、cudaMemRangeGetAttribute / cudaMemRangeGetAttributes
//
// 本机（无 UVM）实测：全部 → 1，且出参 `data` **不被改写**。
// 契约：① 两侧返回码逐值相等；② 两侧的出参都保持哨兵（「官方不写的我们
// 也不写」—— 实现是原样透传，不复制不中转）。
// ════════════════════════════════════════════════════════════════════════════

TEST(UvmBatchRangeGet, MatrixMatchesOfficial) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  DevBuf dev(r.h, 4096);
  ASSERT_TRUE(dev.get());
  std::vector<unsigned char> hostbuf(64, 0x55);

  unsigned int buf_off[4] = {0, 0, 0, 0};
  unsigned int buf_our[4] = {0, 0, 0, 0};

  // 属性 1..8 × dataSize=4（两侧各用自己的哨兵缓冲）。
  for (int attr = 1; attr <= 8; ++attr) {
    FillSentinel(buf_off, 4);
    FillSentinel(buf_our, 4);
    CMP_RC("cudaMemRangeGetAttribute",
           ("attr=" + std::to_string(attr) + "+size4+dev").c_str(),
           r.official.mem_range_get_attribute(buf_off, 4,
                                              static_cast<cudaMemRangeAttribute>(attr), dev.get(),
                                              4096),
           r.ours.mem_range_get_attribute(buf_our, 4,
                                          static_cast<cudaMemRangeAttribute>(attr), dev.get(),
                                          4096));
    // 出参不被改写（哨兵 intact）—— 两侧分别断言。
    EXPECT_TRUE(SentinelIntact(buf_off, 4));
    EXPECT_TRUE(SentinelIntact(buf_our, 4));
  }

  // dataSize 变体（attr=1，int 型属性；0/1/3 与类型不符，8/12/1024 超宽）。
  for (size_t size : {static_cast<size_t>(0), static_cast<size_t>(1),
                      static_cast<size_t>(3), static_cast<size_t>(8),
                      static_cast<size_t>(12), static_cast<size_t>(1024)}) {
    FillSentinel(buf_off, 4);
    FillSentinel(buf_our, 4);
    CMP_RC("cudaMemRangeGetAttribute",
           ("attr=1+size=" + std::to_string(size)).c_str(),
           r.official.mem_range_get_attribute(buf_off, size, cudaMemRangeAttributeReadMostly,
                                              dev.get(), 4096),
           r.ours.mem_range_get_attribute(buf_our, size, cudaMemRangeAttributeReadMostly,
                                          dev.get(), 4096));
    EXPECT_TRUE(SentinelIntact(buf_off, 4));
    EXPECT_TRUE(SentinelIntact(buf_our, 4));
  }

  // attr=3（AccessedBy：dataSize 须为 4 的非零倍数）的宽度变体。
  for (size_t size : {static_cast<size_t>(0), static_cast<size_t>(3),
                      static_cast<size_t>(8), static_cast<size_t>(16)}) {
    FillSentinel(buf_off, 4);
    FillSentinel(buf_our, 4);
    CMP_RC("cudaMemRangeGetAttribute",
           ("attr=3+size=" + std::to_string(size)).c_str(),
           r.official.mem_range_get_attribute(buf_off, size, cudaMemRangeAttributeAccessedBy,
                                              dev.get(), 4096),
           r.ours.mem_range_get_attribute(buf_our, size, cudaMemRangeAttributeAccessedBy,
                                          dev.get(), 4096));
    EXPECT_TRUE(SentinelIntact(buf_off, 4));
    EXPECT_TRUE(SentinelIntact(buf_our, 4));
  }

  // 非法属性值。
  for (int attr : {0, 9, 99, -1}) {
    FillSentinel(buf_off, 4);
    FillSentinel(buf_our, 4);
    CMP_RC("cudaMemRangeGetAttribute",
           ("attr=" + std::to_string(attr) + "+size4").c_str(),
           r.official.mem_range_get_attribute(buf_off, 4,
                                              static_cast<cudaMemRangeAttribute>(attr), dev.get(),
                                              4096),
           r.ours.mem_range_get_attribute(buf_our, 4,
                                          static_cast<cudaMemRangeAttribute>(attr), dev.get(),
                                          4096));
    EXPECT_TRUE(SentinelIntact(buf_off, 4));
    EXPECT_TRUE(SentinelIntact(buf_our, 4));
  }

  // data=NULL / devPtr=NULL / count 变体 / 主机指针。
  CMP_RC("cudaMemRangeGetAttribute", "dataNULL+attr1",
         r.official.mem_range_get_attribute(nullptr, 4, cudaMemRangeAttributeReadMostly,
                                            dev.get(), 4096),
         r.ours.mem_range_get_attribute(nullptr, 4, cudaMemRangeAttributeReadMostly, dev.get(),
                                        4096));
  CMP_RC("cudaMemRangeGetAttribute", "devPtrNULL+count4096+attr1",
         r.official.mem_range_get_attribute(buf_off, 4, cudaMemRangeAttributeReadMostly, nullptr,
                                            4096),
         r.ours.mem_range_get_attribute(buf_our, 4, cudaMemRangeAttributeReadMostly, nullptr,
                                        4096));
  FillSentinel(buf_off, 4);
  FillSentinel(buf_our, 4);
  CMP_RC("cudaMemRangeGetAttribute", "dev+count0+attr1",
         r.official.mem_range_get_attribute(buf_off, 4, cudaMemRangeAttributeReadMostly,
                                            dev.get(), 0),
         r.ours.mem_range_get_attribute(buf_our, 4, cudaMemRangeAttributeReadMostly, dev.get(),
                                        0));
  CMP_RC("cudaMemRangeGetAttribute", "dev+count1MB+attr1",
         r.official.mem_range_get_attribute(buf_off, 4, cudaMemRangeAttributeReadMostly,
                                            dev.get(), 1024 * 1024),
         r.ours.mem_range_get_attribute(buf_our, 4, cudaMemRangeAttributeReadMostly, dev.get(),
                                        1024 * 1024));
  CMP_RC("cudaMemRangeGetAttribute", "hostptr+attr1",
         r.official.mem_range_get_attribute(buf_off, 4, cudaMemRangeAttributeReadMostly,
                                            hostbuf.data(), 64),
         r.ours.mem_range_get_attribute(buf_our, 4, cudaMemRangeAttributeReadMostly,
                                        hostbuf.data(), 64));
  EXPECT_TRUE(SentinelIntact(buf_off, 4));
  EXPECT_TRUE(SentinelIntact(buf_our, 4));

  // 「两个参数同时非法」。
  CMP_RC("cudaMemRangeGetAttribute", "BOTH-INVALID dataNULL+size0+attr99+devPtrNULL+count0",
         r.official.mem_range_get_attribute(nullptr, 0, static_cast<cudaMemRangeAttribute>(99),
                                            nullptr, 0),
         r.ours.mem_range_get_attribute(nullptr, 0, static_cast<cudaMemRangeAttribute>(99),
                                        nullptr, 0));
  CMP_RC("cudaMemRangeGetAttribute", "BOTH-INVALID devPtrNULL+attr99+size4",
         r.official.mem_range_get_attribute(buf_off, 4, static_cast<cudaMemRangeAttribute>(99),
                                            nullptr, 4096),
         r.ours.mem_range_get_attribute(buf_our, 4, static_cast<cudaMemRangeAttribute>(99),
                                        nullptr, 4096));
  EXPECT_TRUE(SentinelIntact(buf_off, 4));
  EXPECT_TRUE(SentinelIntact(buf_our, 4));
}

TEST(UvmBatchRangeGetAttributes, MatrixMatchesOfficial) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  DevBuf dev(r.h, 4096);
  ASSERT_TRUE(dev.get());

  // 每侧 4 个独立的哨兵缓冲（出参原样透传 → 谁都不该被写）。
  unsigned int bufs_off[4][4];
  unsigned int bufs_our[4][4];
  void* data_off[4] = {bufs_off[0], bufs_off[1], bufs_off[2], bufs_off[3]};
  void* data_our[4] = {bufs_our[0], bufs_our[1], bufs_our[2], bufs_our[3]};
  size_t data_sizes_off[4] = {4, 4, 4, 4};
  size_t data_sizes_our[4] = {4, 4, 4, 4};

  auto fill_all = [&]() {
    for (int i = 0; i < 4; ++i) {
      FillSentinel(bufs_off[i], 4);
      FillSentinel(bufs_our[i], 4);
    }
  };
  auto check_all = [&](const char* what) {
    for (int i = 0; i < 4; ++i) {
      EXPECT_TRUE(SentinelIntact(bufs_off[i], 4));
      EXPECT_TRUE(SentinelIntact(bufs_our[i], 4));
    }
    (void)what;
  };

  // numAttributes = 1..4（attrs = {1,2,3,4} 全合法值）。
  for (size_t n = 1; n <= 4; ++n) {
    fill_all();
    cudaMemRangeAttribute attrs_off[4] = {cudaMemRangeAttributeReadMostly,
                                          cudaMemRangeAttributePreferredLocation,
                                          cudaMemRangeAttributeAccessedBy,
                                          cudaMemRangeAttributeLastPrefetchLocation};
    cudaMemRangeAttribute attrs_our[4] = {cudaMemRangeAttributeReadMostly,
                                          cudaMemRangeAttributePreferredLocation,
                                          cudaMemRangeAttributeAccessedBy,
                                          cudaMemRangeAttributeLastPrefetchLocation};
    CMP_RC("cudaMemRangeGetAttributes", ("numAttributes=" + std::to_string(n) + "+dev").c_str(),
           r.official.mem_range_get_attributes(data_off, data_sizes_off, attrs_off, n, dev.get(),
                                               4096),
           r.ours.mem_range_get_attributes(data_our, data_sizes_our, attrs_our, n, dev.get(),
                                           4096));
    check_all("valid");
  }

  // 三个数组各自为 NULL。
  fill_all();
  cudaMemRangeAttribute attrs2[2] = {cudaMemRangeAttributeReadMostly,
                                     cudaMemRangeAttributePreferredLocation};
  CMP_RC("cudaMemRangeGetAttributes", "dataNULL+numAttributes2",
         r.official.mem_range_get_attributes(nullptr, data_sizes_off, attrs2, 2, dev.get(), 4096),
         r.ours.mem_range_get_attributes(nullptr, data_sizes_our, attrs2, 2, dev.get(), 4096));
  fill_all();
  CMP_RC("cudaMemRangeGetAttributes", "dataSizesNULL+numAttributes2",
         r.official.mem_range_get_attributes(data_off, nullptr, attrs2, 2, dev.get(), 4096),
         r.ours.mem_range_get_attributes(data_our, nullptr, attrs2, 2, dev.get(), 4096));
  fill_all();
  CMP_RC("cudaMemRangeGetAttributes", "attributesNULL+numAttributes2",
         r.official.mem_range_get_attributes(data_off, data_sizes_off, nullptr, 2, dev.get(),
                                             4096),
         r.ours.mem_range_get_attributes(data_our, data_sizes_our, nullptr, 2, dev.get(), 4096));
  fill_all();
  CMP_RC("cudaMemRangeGetAttributes", "allNULL+numAttributes0",
         r.official.mem_range_get_attributes(nullptr, nullptr, nullptr, 0, dev.get(), 4096),
         r.ours.mem_range_get_attributes(nullptr, nullptr, nullptr, 0, dev.get(), 4096));
  check_all("null-arrays");

  // 数组里「一个合法一个非法」。
  fill_all();
  cudaMemRangeAttribute mixed[2] = {cudaMemRangeAttributeReadMostly,
                                    static_cast<cudaMemRangeAttribute>(99)};
  CMP_RC("cudaMemRangeGetAttributes", "attrs={1,99}+numAttributes2",
         r.official.mem_range_get_attributes(data_off, data_sizes_off, mixed, 2, dev.get(), 4096),
         r.ours.mem_range_get_attributes(data_our, data_sizes_our, mixed, 2, dev.get(), 4096));
  check_all("mixed");

  // dataSizes 一个为 0。
  fill_all();
  size_t sizes_mixed[2] = {4, 0};
  CMP_RC("cudaMemRangeGetAttributes", "dataSizes={4,0}+numAttributes2",
         r.official.mem_range_get_attributes(data_off, sizes_mixed, attrs2, 2, dev.get(), 4096),
         r.ours.mem_range_get_attributes(data_our, sizes_mixed, attrs2, 2, dev.get(), 4096));
  check_all("sizes-mixed");

  // devPtr=NULL / count=0。
  fill_all();
  CMP_RC("cudaMemRangeGetAttributes", "devPtrNULL+numAttributes2",
         r.official.mem_range_get_attributes(data_off, data_sizes_off, attrs2, 2, nullptr, 4096),
         r.ours.mem_range_get_attributes(data_our, data_sizes_our, attrs2, 2, nullptr, 4096));
  fill_all();
  CMP_RC("cudaMemRangeGetAttributes", "dev+count0+numAttributes2",
         r.official.mem_range_get_attributes(data_off, data_sizes_off, attrs2, 2, dev.get(), 0),
         r.ours.mem_range_get_attributes(data_our, data_sizes_our, attrs2, 2, dev.get(), 0));
  check_all("ptr-count");

  // 「两个参数同时非法」。
  fill_all();
  cudaMemRangeAttribute bad2[2] = {static_cast<cudaMemRangeAttribute>(99),
                                   static_cast<cudaMemRangeAttribute>(0)};
  CMP_RC("cudaMemRangeGetAttributes",
         "BOTH-INVALID dataNULL+attrs={99,0}+numAttributes2+devPtrNULL",
         r.official.mem_range_get_attributes(nullptr, data_sizes_off, bad2, 2, nullptr, 0),
         r.ours.mem_range_get_attributes(nullptr, data_sizes_our, bad2, 2, nullptr, 0));
  check_all("both-invalid");
}

// ════════════════════════════════════════════════════════════════════════════
// 八、cudaMemcpyBatchAsync —— 本族唯一能在本机真正成功的符号
// ════════════════════════════════════════════════════════════════════════════

namespace {

// 行为验证 ③ 的公共装置：三段拷贝 32/16/16 字节，源填 0x10/0x11/0x12。
// dsts = {d1, d2, d0+32}；sizes = {32, 16, 16}；attrs = {Stream}；idxs = {0}。
// 期望（两侧各自）：d1[0..31]=0x11 其余 0；d2[0..15]=0x12 其余 0；
//                   d0[32..47]=0x10 其余 0。
struct CopyRig {
  DevBuf s0, s1, s2;       // 源（设备）
  DevBuf d0, d1, d2;       // 目标（设备，先清零）
  bool ok = false;
};

CopyRig MakeCopyRig(const Helpers& h) {
  // 聚合初始化（DevBuf 只有带参构造 + 移动 → 不能默认构造 → CopyRig 也不能
  // 默认构造；用 prvalue 逐项初始化成员）。
  CopyRig rig{DevBuf(h, 64), DevBuf(h, 64), DevBuf(h, 64), DevBuf(h, 64), DevBuf(h, 64),
              DevBuf(h, 64), false};
  if (!rig.s0.get() || !rig.s1.get() || !rig.s2.get() || !rig.d0.get() || !rig.d1.get() ||
      !rig.d2.get()) {
    return rig;
  }
  unsigned char pat0[64], pat1[64], pat2[64];
  std::memset(pat0, 0x10, 64);
  std::memset(pat1, 0x11, 64);
  std::memset(pat2, 0x12, 64);
  if (h.memcpy_fn(rig.s0.get(), pat0, 64, cudaMemcpyHostToDevice) != cudaSuccess ||
      h.memcpy_fn(rig.s1.get(), pat1, 64, cudaMemcpyHostToDevice) != cudaSuccess ||
      h.memcpy_fn(rig.s2.get(), pat2, 64, cudaMemcpyHostToDevice) != cudaSuccess) {
    return rig;
  }
  if (h.memset_fn(rig.d0.get(), 0, 64) != cudaSuccess ||
      h.memset_fn(rig.d1.get(), 0, 64) != cudaSuccess ||
      h.memset_fn(rig.d2.get(), 0, 64) != cudaSuccess) {
    return rig;
  }
  rig.ok = true;
  return rig;
}

// 跑一次「三段拷贝」并逐字节校验目标区域（返回两侧 rc 是否都为 0 且数据对）。
bool RunAndVerifyCopy(const Side& side, const Helpers& h, const CopyRig& rig, cudaStream_t stream,
                      int* rc_out) {
  void* dsts[3] = {rig.d1.get(), rig.d2.get(), (char*)rig.d0.get() + 32};
  const void* srcs[3] = {rig.s1.get(), rig.s2.get(), rig.s0.get()};
  size_t sizes[3] = {32, 16, 16};
  cudaMemcpyAttributes attrs[1];
  attrs[0] = MakeAttr(static_cast<int>(cudaMemcpySrcAccessOrderStream), 0, 0, 0, 0, 0);
  size_t idxs[1] = {0};
  const int rc = static_cast<int>(
      side.memcpy_batch_async(dsts, srcs, sizes, 3, attrs, idxs, 1, stream));
  *rc_out = rc;
  if (rc != 0) {
    return false;
  }
  if (h.stream_sync(stream) != cudaSuccess) {
    return false;
  }
  // 逐字节回读校验（64 字节全量比对，不止边界）。
  unsigned char back[64];
  unsigned char expect[64];
  std::memset(expect, 0, 64);
  for (int i = 0; i < 32; ++i) expect[i] = 0x11;  // d1
  if (h.memcpy_fn(back, rig.d1.get(), 64, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
  if (std::memcmp(back, expect, 64) != 0) return false;
  std::memset(expect, 0, 64);
  for (int i = 0; i < 16; ++i) expect[i] = 0x12;  // d2
  if (h.memcpy_fn(back, rig.d2.get(), 64, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
  if (std::memcmp(back, expect, 64) != 0) return false;
  std::memset(expect, 0, 64);
  for (int i = 32; i < 48; ++i) expect[i] = 0x10;  // d0+32..47
  if (h.memcpy_fn(back, rig.d0.get(), 64, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
  if (std::memcmp(back, expect, 64) != 0) return false;
  return true;
}

}  // namespace

TEST(UvmBatchMemcpyBatch, DataMovesByteByByte) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  // 两侧各建一套 rig（各自的源 / 目标缓冲 —— 共用会互相污染）。
  CopyRig rig_off = MakeCopyRig(r.h);
  CopyRig rig_our = MakeCopyRig(r.h);
  ASSERT_TRUE(rig_off.ok && rig_our.ok);

  StreamGuard st_off(r.h), st_our(r.h);
  ASSERT_TRUE(st_off.get() && st_our.get());

  int rc_off = -1, rc_our = -1;
  const bool ok_off = RunAndVerifyCopy(r.official, r.h, rig_off, st_off.get(), &rc_off);
  const bool ok_our = RunAndVerifyCopy(r.ours, r.h, rig_our, st_our.get(), &rc_our);

  // 契约：两侧都成功且逐字节数据一致（本机实测官方 = 0 + 数据对）。
  EXPECT_EQ(rc_off, kSuccess);
  EXPECT_EQ(rc_our, kSuccess);
  EXPECT_TRUE(ok_off);
  EXPECT_TRUE(ok_our);
  if (DumpEnabled()) {
    std::printf("DUMP cudaMemcpyBatchAsync | 3-segment D2D copy+verify | official=%d(verify=%d) "
                "ours=%d(verify=%d)\n",
                rc_off, static_cast<int>(ok_off), rc_our, static_cast<int>(ok_our));
    std::fflush(stdout);
  }
  // rig（未用的那套）也释放 —— RAII 自动处理。
}

TEST(UvmBatchMemcpyBatch, ValidationMatrixMatchesOfficial) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  CopyRig rig = MakeCopyRig(r.h);
  ASSERT_TRUE(rig.ok);
  StreamGuard st(r.h);
  ASSERT_TRUE(st.get());

  HostBuf pinned(r.h, 64);
  ASSERT_TRUE(pinned.get());
  unsigned char pat_pinned[64];
  std::memset(pat_pinned, 0x33, 64);
  ASSERT_EQ(static_cast<int>(r.h.memcpy_fn(pinned.get(), pat_pinned, 64,
                                           cudaMemcpyHostToDevice)),
            kSuccess);
  std::vector<unsigned char> plain(64, 0x44);

  // 每次都重置目标（上一个场景可能已搬过数据 —— 状态自清理）。
  auto reset_dsts = [&]() {
    r.h.memset_fn(rig.d0.get(), 0, 64);
    r.h.memset_fn(rig.d1.get(), 0, 64);
    r.h.memset_fn(rig.d2.get(), 0, 64);
  };

  // 一次「两侧各调 + 同步 + 比对」的完整场景（顺序执行，避免参数求值顺序
  // 不确定带来的异步交错）。
  auto run_case = [&](const char* scenario, void* const* dsts, const void* const* srcs,
                      const size_t* sizes, size_t count, cudaMemcpyAttributes* attrs,
                      size_t* attrs_idxs, size_t num_attrs, cudaStream_t stream) {
    reset_dsts();
    const int rc_off = static_cast<int>(r.official.memcpy_batch_async(
        dsts, srcs, sizes, count, attrs, attrs_idxs, num_attrs, stream));
    if (stream != kStreamDefault && stream != kStreamLegacy) {
      r.h.stream_sync(stream);
    }
    const int rc_our = static_cast<int>(r.ours.memcpy_batch_async(
        dsts, srcs, sizes, count, attrs, attrs_idxs, num_attrs, stream));
    if (stream != kStreamDefault && stream != kStreamLegacy) {
      r.h.stream_sync(stream);
    }
    CmpRc(__FILE__, __LINE__, "cudaMemcpyBatchAsync", scenario, rc_off, rc_our);
  };

  const void* srcs3[3] = {rig.s1.get(), rig.s2.get(), rig.s0.get()};
  void* dsts3[3] = {rig.d1.get(), rig.d2.get(), (char*)rig.d0.get() + 32};
  size_t sizes3[3] = {32, 16, 16};
  size_t sizes_zero[3] = {32, 0, 16};
  size_t sizes_big[3] = {4096, 16, 16};  // 超出 64 字节分配

  cudaMemcpyAttributes attr_stream[2];
  attr_stream[0] = MakeAttr(static_cast<int>(cudaMemcpySrcAccessOrderStream), 0, 0, 0, 0, 0);
  attr_stream[1] = MakeAttr(static_cast<int>(cudaMemcpySrcAccessOrderStream), 0, 0, 0, 0, 0);
  cudaMemcpyAttributes attr_any[1];
  attr_any[0] = MakeAttr(static_cast<int>(cudaMemcpySrcAccessOrderAny), 0, 0, 0, 0, 0);
  cudaMemcpyAttributes attr_during[1];
  attr_during[0] = MakeAttr(static_cast<int>(cudaMemcpySrcAccessOrderDuringApiCall), 0, 0, 0, 0, 0);
  cudaMemcpyAttributes attr_invalid_order[1];
  attr_invalid_order[0] = MakeAttr(static_cast<int>(cudaMemcpySrcAccessOrderInvalid), 0, 0, 0, 0, 0);
  cudaMemcpyAttributes attr_order4[1];
  attr_order4[0] = MakeAttr(4, 0, 0, 0, 0, 0);
  cudaMemcpyAttributes attr_order99[1];
  attr_order99[0] = MakeAttr(99, 0, 0, 0, 0, 0);
  cudaMemcpyAttributes attr_flag1[1];
  attr_flag1[0] = MakeAttr(static_cast<int>(cudaMemcpySrcAccessOrderStream), 0, 0, 0, 0, 1u);
  cudaMemcpyAttributes attr_flag99[1];
  attr_flag99[0] = MakeAttr(static_cast<int>(cudaMemcpySrcAccessOrderStream), 0, 0, 0, 0, 99u);
  cudaMemcpyAttributes attr_badloc[1];
  attr_badloc[0] = MakeAttr(static_cast<int>(cudaMemcpySrcAccessOrderStream), 99, 99, 99, 99, 0);
  cudaMemcpyAttributes attr_devloc[1];
  attr_devloc[0] =
      MakeAttr(static_cast<int>(cudaMemcpySrcAccessOrderStream), 1, 0, 1, 0, 0);
  cudaMemcpyAttributes attr_hostloc[1];
  attr_hostloc[0] =
      MakeAttr(static_cast<int>(cudaMemcpySrcAccessOrderStream), 2, 0, 2, 0, 0);

  size_t idxs0[1] = {0};
  size_t idxs1[1] = {1};
  size_t idxs00[2] = {0, 0};
  size_t idxs01[2] = {0, 1};
  size_t idxs3[1] = {3};
  size_t idxs5[1] = {5};
  size_t idxs9[1] = {9};

  // 基线（合法 → 0；数据逐字节校验由 UvmBatchBehavior.BatchCopyMovesData 负责）。
  run_case("baseline valid 3-seg custom-stream", dsts3, srcs3, sizes3, 3, attr_stream, idxs0, 1,
           st.get());
  // 合法变体：per-thread 流 / Any / DuringApiCall / flag=1 / locHint={Device,0} / {Host,0}。
  run_case("valid perthread-stream", dsts3, srcs3, sizes3, 3, attr_stream, idxs0, 1,
           kStreamPerThread);
  run_case("valid srcAccessOrder=Any", dsts3, srcs3, sizes3, 3, attr_any, idxs0, 1, st.get());
  run_case("valid srcAccessOrder=DuringApiCall", dsts3, srcs3, sizes3, 3, attr_during, idxs0, 1,
           st.get());
  run_case("valid flags=PreferOverlapWithCompute", dsts3, srcs3, sizes3, 3, attr_flag1, idxs0, 1,
           st.get());
  run_case("valid locHint={Device,0}", dsts3, srcs3, sizes3, 3, attr_devloc, idxs0, 1, st.get());
  run_case("valid locHint={Host,0}", dsts3, srcs3, sizes3, 3, attr_hostloc, idxs0, 1, st.get());
  run_case("valid numAttrs=2 idxs={0,1}", dsts3, srcs3, sizes3, 3, attr_stream, idxs01, 2,
           st.get());

  // NULL 数组。
  run_case("dstsNULL", nullptr, srcs3, sizes3, 3, attr_stream, idxs0, 1, st.get());
  run_case("srcsNULL", dsts3, nullptr, sizes3, 3, attr_stream, idxs0, 1, st.get());
  run_case("sizesNULL", dsts3, srcs3, nullptr, 3, attr_stream, idxs0, 1, st.get());
  run_case("attrsNULL+numAttrs0", dsts3, srcs3, sizes3, 3, nullptr, nullptr, 0, st.get());
  run_case("attrsNULL+numAttrs1", dsts3, srcs3, sizes3, 3, nullptr, nullptr, 1, st.get());
  run_case("attrsIdxsNULL+numAttrs1", dsts3, srcs3, sizes3, 3, attr_stream, nullptr, 1,
           st.get());
  run_case("NULLs+count0", nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0, st.get());
  run_case("NULLs+count(1<<24)", nullptr, nullptr, nullptr, static_cast<size_t>(1) << 24,
           nullptr, nullptr, 0, st.get());

  // count / size 变体。
  run_case("count0+validArrays", dsts3, srcs3, sizes3, 0, attr_stream, idxs0, 1, st.get());
  run_case("sizes={32,0,16}(one zero)", dsts3, srcs3, sizes_zero, 3, attr_stream, idxs0, 1,
           st.get());
  run_case("sizes={4096,..}(>alloc)", dsts3, srcs3, sizes_big, 3, attr_stream, idxs0, 1,
           st.get());

  // attrsIdxs 变体（文档 cuda.h:11123-11127：从 0 开始、严格递增、最后 < count）。
  run_case("attrsIdxs={1}", dsts3, srcs3, sizes3, 3, attr_stream, idxs1, 1, st.get());
  run_case("attrsIdxs={0,0}(not increasing)", dsts3, srcs3, sizes3, 3, attr_stream, idxs00, 2,
           st.get());
  run_case("attrsIdxs={3}(==count)", dsts3, srcs3, sizes3, 3, attr_stream, idxs3, 1, st.get());
  run_case("attrsIdxs={5}(>count)", dsts3, srcs3, sizes3, 3, attr_stream, idxs5, 1, st.get());
  // numAttrs=3 > count=2：数组给足 3 项（避免驱动按 numAttrs 迭代时越界读栈）。
  cudaMemcpyAttributes attr_stream3[3] = {attr_stream[0], attr_stream[0], attr_stream[0]};
  size_t idxs012[3] = {0, 1, 2};
  run_case("numAttrs3>count2", dsts3, srcs3, sizes3, 2, attr_stream3, idxs012, 3, st.get());

  // srcAccessOrder / flags / locHint 非法。
  run_case("srcAccessOrder=Invalid(0)", dsts3, srcs3, sizes3, 3, attr_invalid_order, idxs0, 1,
           st.get());
  run_case("srcAccessOrder=4", dsts3, srcs3, sizes3, 3, attr_order4, idxs0, 1, st.get());
  run_case("srcAccessOrder=99", dsts3, srcs3, sizes3, 3, attr_order99, idxs0, 1, st.get());
  run_case("flags=99", dsts3, srcs3, sizes3, 3, attr_flag99, idxs0, 1, st.get());
  run_case("locHint={99,99}", dsts3, srcs3, sizes3, 3, attr_badloc, idxs0, 1, st.get());

  // 主机指针当源（cudaMallocHost 的 / 普通 malloc 的）。
  const void* srcs_pinned[3] = {pinned.get(), rig.s2.get(), rig.s0.get()};
  run_case("src=cudaMallocHost ptr", dsts3, srcs_pinned, sizes3, 3, attr_stream, idxs0, 1,
           st.get());
  const void* srcs_plain[3] = {plain.data(), rig.s2.get(), rig.s0.get()};
  run_case("src=plain malloc ptr", dsts3, srcs_plain, sizes3, 3, attr_stream, idxs0, 1,
           st.get());

  // 「两个（多个）参数同时非法」。
  run_case("BOTH-INVALID dstsNULL+srcsNULL+sizesNULL+count0+attrsNULL", nullptr, nullptr, nullptr,
           0, nullptr, nullptr, 0, st.get());
  run_case("BOTH-INVALID dstsNULL+attrsIdxs={9}+numAttrs1+count0", nullptr, srcs3, sizes3, 0,
           attr_stream, idxs9, 1, st.get());
  run_case("BOTH-INVALID sizes>alloc+attrsIdxs={5}", dsts3, srcs3, sizes_big, 3, attr_stream,
           idxs5, 1, st.get());

  r.h.device_sync();
}

TEST(UvmBatchMemcpyBatch, StreamSemanticsMatchOfficial) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  CopyRig rig = MakeCopyRig(r.h);
  ASSERT_TRUE(rig.ok);
  StreamGuard st(r.h);
  ASSERT_TRUE(st.get());

  void* dsts[1] = {rig.d1.get()};
  const void* srcs[1] = {rig.s1.get()};
  size_t sizes[1] = {32};
  cudaMemcpyAttributes attrs[1];
  attrs[0] = MakeAttr(static_cast<int>(cudaMemcpySrcAccessOrderStream), 0, 0, 0, 0, 0);
  size_t idxs[1] = {0};

  // 本机实测（官方）：custom → 0；perthread → 0；default(0) → 1；legacy(0x1) → 1。
  // 契约：两侧逐值相等（默认流被拒是 cuda.h:11165 的文档行为，不硬编码数值）。
  struct {
    const char* label;
    cudaStream_t stream;
    bool syncable;
  } cases[] = {
      {"custom", st.get(), true},
      {"perthread", kStreamPerThread, true},
      {"default(0)", kStreamDefault, false},
      {"legacy(0x1)", kStreamLegacy, false},
  };
  for (const auto& c : cases) {
    r.h.memset_fn(rig.d1.get(), 0, 64);
    const int rc_off = static_cast<int>(r.official.memcpy_batch_async(
        dsts, srcs, sizes, 1, attrs, idxs, 1, c.stream));
    if (c.syncable) r.h.stream_sync(c.stream);
    r.h.memset_fn(rig.d1.get(), 0, 64);
    const int rc_our = static_cast<int>(
        r.ours.memcpy_batch_async(dsts, srcs, sizes, 1, attrs, idxs, 1, c.stream));
    if (c.syncable) r.h.stream_sync(c.stream);
    CmpRc(__FILE__, __LINE__, "cudaMemcpyBatchAsync",
          (std::string("stream=") + c.label).c_str(), rc_off, rc_our);
  }
  r.h.device_sync();
}

// ════════════════════════════════════════════════════════════════════════════
// 九、`_ptsz` 变体族（cudaMemcpyBatchAsync_ptsz 重点：官方**没有**把 0 翻译
//     成 per-thread —— 与 SA-0034 在 cudaMemcpy3DBatchAsync_ptsz 的例外同类）
// ════════════════════════════════════════════════════════════════════════════

TEST(UvmBatchPtsz, MemcpyBatchPtszMatchesOfficial) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  CopyRig rig_off = MakeCopyRig(r.h);
  CopyRig rig_our = MakeCopyRig(r.h);
  ASSERT_TRUE(rig_off.ok && rig_our.ok);
  StreamGuard st(r.h);
  ASSERT_TRUE(st.get());

  // 四种流：自定义 / per-thread / 默认(0) / legacy。
  //   custom → 0（数据校验）；perthread → 0（数据校验）；
  //   default → 1；legacy → 1（本机实测，官方 _ptsz 不翻译 0）。
  struct Case {
    const char* label;
    cudaStream_t stream;
    bool syncable;
  } cases[] = {
      {"custom", st.get(), true},
      {"perthread", kStreamPerThread, true},
      {"default(0)", kStreamDefault, false},
      {"legacy(0x1)", kStreamLegacy, false},
  };
  for (const auto& c : cases) {
    r.h.memset_fn(rig_off.d1.get(), 0, 64);
    r.h.memset_fn(rig_our.d1.get(), 0, 64);

    void* dsts_off[3] = {rig_off.d1.get(), rig_off.d2.get(), (char*)rig_off.d0.get() + 32};
    const void* srcs_off[3] = {rig_off.s1.get(), rig_off.s2.get(), rig_off.s0.get()};
    void* dsts_our[3] = {rig_our.d1.get(), rig_our.d2.get(), (char*)rig_our.d0.get() + 32};
    const void* srcs_our[3] = {rig_our.s1.get(), rig_our.s2.get(), rig_our.s0.get()};
    size_t sizes[3] = {32, 16, 16};
    cudaMemcpyAttributes attrs[1];
    attrs[0] = MakeAttr(static_cast<int>(cudaMemcpySrcAccessOrderStream), 0, 0, 0, 0, 0);
    size_t idxs[1] = {0};

    const int rc_off = static_cast<int>(r.official.memcpy_batch_async_ptsz(
        dsts_off, srcs_off, sizes, 3, attrs, idxs, 1, c.stream));
    if (c.syncable) r.h.stream_sync(c.stream);
    const int rc_our = static_cast<int>(r.ours.memcpy_batch_async_ptsz(
        dsts_our, srcs_our, sizes, 3, attrs, idxs, 1, c.stream));
    if (c.syncable) r.h.stream_sync(c.stream);
    CmpRc(__FILE__, __LINE__, "cudaMemcpyBatchAsync_ptsz",
          (std::string("stream=") + c.label).c_str(), rc_off, rc_our);

    // 成功的流上数据必须真的搬（两侧逐字节）。
    if (rc_off == kSuccess && c.syncable) {
      unsigned char back[64], expect[64];
      std::memset(expect, 0, 64);
      for (int i = 0; i < 32; ++i) expect[i] = 0x11;
      r.h.memcpy_fn(back, rig_off.d1.get(), 64, cudaMemcpyDeviceToHost);
      EXPECT_EQ(std::memcmp(back, expect, 64), 0);
      r.h.memcpy_fn(back, rig_our.d1.get(), 64, cudaMemcpyDeviceToHost);
      EXPECT_EQ(std::memcmp(back, expect, 64), 0);
    }
  }

  // _ptsz 与基名在四种流上的返回码必须逐个相同（官方 _ptsz 不翻译 0 →
  // 我们的实现也不翻译 —— 两边行为一致）。
  for (const auto& c : cases) {
    r.h.memset_fn(rig_off.d1.get(), 0, 64);
    void* dsts[3] = {rig_off.d1.get(), rig_off.d2.get(), (char*)rig_off.d0.get() + 32};
    const void* srcs[3] = {rig_off.s1.get(), rig_off.s2.get(), rig_off.s0.get()};
    size_t sizes[3] = {32, 16, 16};
    cudaMemcpyAttributes attrs[1];
    attrs[0] = MakeAttr(static_cast<int>(cudaMemcpySrcAccessOrderStream), 0, 0, 0, 0, 0);
    size_t idxs[1] = {0};
    const int rc_base_off = static_cast<int>(r.official.memcpy_batch_async(
        dsts, srcs, sizes, 3, attrs, idxs, 1, c.stream));
    if (c.syncable) r.h.stream_sync(c.stream);
    const int rc_ptsz_off = static_cast<int>(r.official.memcpy_batch_async_ptsz(
        dsts, srcs, sizes, 3, attrs, idxs, 1, c.stream));
    if (c.syncable) r.h.stream_sync(c.stream);
    CmpRc(__FILE__, __LINE__, "cudaMemcpyBatchAsync_ptsz",
          (std::string("official base vs _ptsz, stream=") + c.label).c_str(), rc_base_off,
          rc_ptsz_off);
  }

  // 「两个参数同时非法」（_ptsz 版）：默认流 + NULL 数组。
  {
    const int rc_off = static_cast<int>(r.official.memcpy_batch_async_ptsz(
        nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0, kStreamDefault));
    const int rc_our = static_cast<int>(r.ours.memcpy_batch_async_ptsz(
        nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0, kStreamDefault));
    CmpRc(__FILE__, __LINE__, "cudaMemcpyBatchAsync_ptsz",
          "BOTH-INVALID NULLs+count0+default-stream", rc_off, rc_our);
  }
  r.h.device_sync();
}

// ════════════════════════════════════════════════════════════════════════════
// 十、四条「行为真的发生」的验收（任务书 §九.3）
// ════════════════════════════════════════════════════════════════════════════

TEST(UvmBatchBehavior, PrefetchActuallyHappens) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  // 本机无 UVM（cudaMallocManaged → 1，2026-12-05 实测）→ 无法验证「预取真的
  // 发生」。有 UVM 的机器上本用例自动生效。
  void* mp = nullptr;
  if (r.h.malloc_managed(&mp, 4096, 0) != cudaSuccess) {
    SKIP_TEST("本机没有 UVM（cudaMallocManaged 失败）—— 预取行为验证需在统一内存机器上跑");
  }
  // 写数据 → 预取到 device 0 → 同步 → 读回 LAST_PREFETCH_*。
  std::memset(mp, 0x11, 4096);
  EXPECT_EQ(static_cast<int>(r.ours.mem_prefetch_async(mp, 4096, MakeLoc(1, 0), 0,
                                                       kStreamPerThread)),
            kSuccess);
  r.h.device_sync();
  int loc = -1, lt = -1, lid = -1;
  EXPECT_EQ(static_cast<int>(r.ours.mem_range_get_attribute(
      &loc, sizeof(loc), cudaMemRangeAttributeLastPrefetchLocation, mp, 4096)),
            kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.mem_range_get_attribute(
      &lt, sizeof(lt), cudaMemRangeAttributeLastPrefetchLocationType, mp, 4096)),
            kSuccess);
  EXPECT_EQ(static_cast<int>(r.ours.mem_range_get_attribute(
      &lid, sizeof(lid), cudaMemRangeAttributeLastPrefetchLocationId, mp, 4096)),
            kSuccess);
  // 预取到 {Device,0} → 读回应为 device 0。
  EXPECT_EQ(loc, 0);
  EXPECT_EQ(lt, static_cast<int>(cudaMemLocationTypeDevice));
  EXPECT_EQ(lid, 0);
  r.h.free_fn(mp);
}

TEST(UvmBatchBehavior, AdviseActuallyTakesEffect) {
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  void* mp = nullptr;
  if (r.h.malloc_managed(&mp, 4096, 0) != cudaSuccess) {
    SKIP_TEST("本机没有 UVM（cudaMallocManaged 失败）—— 建议生效验证需在统一内存机器上跑");
  }
  // SET_READ_MOSTLY → 读回 1；UNSET → 读回 0。
  EXPECT_EQ(static_cast<int>(
                r.ours.mem_advise(mp, 4096, cudaMemAdviseSetReadMostly, MakeLoc(1, 0))),
            kSuccess);
  int rm = -1;
  EXPECT_EQ(static_cast<int>(r.ours.mem_range_get_attribute(
      &rm, sizeof(rm), cudaMemRangeAttributeReadMostly, mp, 4096)),
            kSuccess);
  EXPECT_EQ(rm, 1);
  EXPECT_EQ(static_cast<int>(
                r.ours.mem_advise(mp, 4096, cudaMemAdviseUnsetReadMostly, MakeLoc(1, 0))),
            kSuccess);
  rm = -1;
  EXPECT_EQ(static_cast<int>(r.ours.mem_range_get_attribute(
      &rm, sizeof(rm), cudaMemRangeAttributeReadMostly, mp, 4096)),
            kSuccess);
  EXPECT_EQ(rm, 0);
  r.h.free_fn(mp);
}

TEST(UvmBatchBehavior, BatchCopyMovesData) {
  // 行为验证 ③：批量拷贝真的搬数据（逐字节断言）。
  // 与 UvmBatchMemcpyBatch.DataMovesByteByByte 同一装置，这里显式对应任务书
  // §九.3 的第 3 条（验收追溯用）。
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  CopyRig rig = MakeCopyRig(r.h);
  ASSERT_TRUE(rig.ok);
  StreamGuard st(r.h);
  ASSERT_TRUE(st.get());
  int rc = -1;
  const bool ok = RunAndVerifyCopy(r.ours, r.h, rig, st.get(), &rc);
  EXPECT_EQ(rc, kSuccess);
  EXPECT_TRUE(ok);
}

TEST(UvmBatchBehavior, DiscardReturnCodeOnly) {
  // 行为验证 ④：丢弃**只测返回码**（官方文档：读已丢弃的范围是 UB → 不做
  // 读回断言）。本机无 UVM → 返回码恒为 1，只能断言「与官方一致」。
  const Ready r = GetReady();
  if (!r.ok) {
    SKIP_TEST("未就绪");
  }
  DevBuf d0(r.h, 64), d1(r.h, 64);
  ASSERT_TRUE(d0.get() && d1.get());
  void* dptrs[2] = {d0.get(), d1.get()};
  size_t sizes[2] = {64, 64};
  StreamGuard st(r.h);
  ASSERT_TRUE(st.get());

  // 两侧顺序调用（各自同步），比对返回码。
  const int rc_off = static_cast<int>(
      r.official.mem_discard_batch_async(dptrs, sizes, 2, 0, st.get()));
  r.h.stream_sync(st.get());
  const int rc_our = static_cast<int>(
      r.ours.mem_discard_batch_async(dptrs, sizes, 2, 0, st.get()));
  r.h.stream_sync(st.get());
  CmpRc(__FILE__, __LINE__, "cudaMemDiscardBatchAsync", "behavior: valid device ptrs + custom",
        rc_off, rc_our);
  r.h.device_sync();
  // ⚠ 不断言「页真的被丢弃」：本机无 UVM（rc 恒 1），且读回已丢弃范围是 UB。
}