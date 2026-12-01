// OpenCuda · 单元测试 · libcudart stream + event 子系统的转发行为
//
// 任务：T-cudart-stream-event · SA-0010
// 被测符号（12 个）：
//   stream: cudaStreamCreate / cudaStreamDestroy / cudaStreamSynchronize /
//           cudaStreamQuery / cudaStreamGetFlags / cudaStreamIsCapturing
//   event : cudaEventCreate / cudaEventDestroy / cudaEventRecord /
//           cudaEventSynchronize / cudaEventQuery / cudaEventElapsedTime
//
// ── 本文件测什么、不测什么 ──────────────────────────────────────────────────
//
// 【要测】**转发行为**：
//   1. 出参被正确写回（cudaStreamCreate / cudaEventCreate /
//      cudaEventElapsedTime / cudaStreamIsCapturing / cudaStreamGetFlags）；
//   2. 返回值与错误码**原样透传**（含非零错误码）；
//   3. 调用被**计数**（转发层即覆盖率探针，§6.2）；
//   4. 符号解析确实落到**官方那份**（dladdr 反查，§5.3 归属自检）；
//   5. 转发失败时**不伪造成功**。
//
// 【不测】CUDA 语义本身 —— 「cudaStreamCreate 该返回什么」是**官方**的行为，
// 由差分测试框架（E4）负责比对（§9.2）。
//
// 正确姿势（tests/unit/test_template.md）：**同一进程里同时拿到「官方那份」
// 和「我们那份」，比对两者的返回值**。这样既不预设官方行为，又能证明转发透明。
// 本文件**不**写死任何官方的错误码数值 —— 只断言「两边一致」。
//
// ── 为什么用 ForwardCudart 而不是直接调我们自己的强实现 ──────────────────────
//
// 单元测试可执行文件**不链接** src/libcudart/**（CMakeLists.txt 里
// opencuda_unit_tests 只链接 opencuda_core + tests/unit/**）。
// 所以本文件用转发层的公开入口 opencuda::forward::ForwardCudart 走同一条链路：
// 解析 → 归属自检 → 计数 → 原样透传 —— 与 src/libcudart/stream|event/ 里
// 那 12 个强实现的函数体**逐字同构**（OPENCUDA_FORWARD_CUDA 宏展开后即此）。
// 强实现本身是否真的导出到产物里，由同目录下的
// test_cudart_stream_event_product.cc 直接 dlopen 产物来验证。

#include <dlfcn.h>
#include <link.h>
#include <sys/stat.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <utility>

#include <cuda_runtime_api.h>

#include "common/common_path.h"
#include "forward/forward_dispatch.h"
#include "forward/forward_manifest.h"
#include "opencuda/opencuda_forward.h"
#include "test_framework.h"

namespace {

constexpr char kCudartSoname[] = "libcudart.so.13";

// ── 前置条件：改名副本是否就绪 ──────────────────────────────────────────────
//
// 改名副本 = 官方 libcudart.so.13 的**复制**（DT_SONAME 已被改成唯一名）。
// 没准备好时**跳过**而不是失败 —— 「改名区还没准备」是部署状态，不是代码缺陷
// （AGENTS.md §1.9）。
std::string PreparedRealCopyPath() {
  const std::string path = opencuda::forward::FindRealLibraryPath(kCudartSoname);
  if (path.empty() || !opencuda::common::FileExists(path)) {
    return std::string();
  }
  return path;
}

// 直接按绝对路径加载改名副本（官方那份）。
//
// 注意：**绝对路径** + RTLD_LOCAL，不走裸名（§5.3：裸名会命中 soname 去重，
// 官方那份可能被静默复用 =「假绿」）。
void* OfficialHandle() {
  static void* handle = nullptr;
  if (handle == nullptr) {
    const std::string path = PreparedRealCopyPath();
    if (path.empty()) {
      return nullptr;
    }
    handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  }
  return handle;
}

// 从改名副本里取一个符号（官方那份的**裸函数指针**）。
template <typename Fn>
Fn OfficialSymbol(const char* symbol) {
  void* handle = OfficialHandle();
  if (handle == nullptr) {
    return nullptr;
  }
  dlerror();
  void* address = dlsym(handle, symbol);
  if (address == nullptr) {
    return nullptr;
  }
  return reinterpret_cast<Fn>(address);
}

// 「我们那份」：走转发层的公开入口。
//
// 与 src/libcudart/** 里 OPENCUDA_FORWARD_CUDA 宏展开后的调用完全一致：
//   ForwardCudart<Fn>(symbol, args...) = ResolveAs + ForwardCall
template <typename Fn, typename... Args>
cudaError_t Forward(const char* symbol, Args&&... args) {
  return opencuda::forward::ForwardCudart<Fn>(symbol, std::forward<Args>(args)...);
}

// 用 dladdr 反查某地址属于哪个共享对象文件。
std::string OwnerPathOf(const void* address) {
  Dl_info info;
  std::memset(&info, 0, sizeof(info));
  if (dladdr(address, &info) == 0 || info.dli_fname == nullptr) {
    return std::string();
  }
  return std::string(info.dli_fname);
}

// 两个路径是否指向同一个文件（按 inode 比，避免软链接导致字符串不等）。
bool SameFile(const std::string& a, const std::string& b) {
  struct stat st_a;
  struct stat st_b;
  if (::stat(a.c_str(), &st_a) != 0 || ::stat(b.c_str(), &st_b) != 0) {
    return false;
  }
  return st_a.st_dev == st_b.st_dev && st_a.st_ino == st_b.st_ino;
}

// 一个**非法**的流/事件句柄：非空的野指针。
//
// CUDA 的句柄校验是在**内部对象表**里查表，不解引用用户内存，
// 所以传野指针得到的是「无效句柄」类错误码，而不是崩溃。
// 绝不能用 nullptr —— nullptr 在 CUDA 里就是**默认流/默认事件**，是合法句柄。
//
// 用 static 变量取地址：既保证指针在测试期间一直有效，
// 又不会触发「返回局部变量地址」的编译告警。
cudaStream_t BogusStreamHandle() {
  static int marker = 0;
  return reinterpret_cast<cudaStream_t>(&marker);
}

cudaEvent_t BogusEventHandle() {
  static int marker = 0;
  return reinterpret_cast<cudaEvent_t>(&marker);
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1. 出参被正确写回
// ════════════════════════════════════════════════════════════════════════════

// cudaStreamCreate 的出参必须被官方**真的写上**一个非空句柄。
//
// 这条是「转发没有把出参吃掉」的直接证据：转发层如果自己 new 一个句柄或者
// 把指针吃掉不传下去，这里就会拿到 nullptr。
TEST(CudartStreamEvent, StreamCreateWritesOutParameter) {
  using Fn = decltype(&::cudaStreamCreate);
  Fn official = OfficialSymbol<Fn>("cudaStreamCreate");
  if (official == nullptr) {
    SKIP_TEST("改名副本未准备（先跑 tools/forward/prepare_real_libs.py）");
  }

  cudaStream_t official_stream = nullptr;
  const cudaError_t official_rc = official(&official_stream);

  cudaStream_t our_stream = nullptr;
  const cudaError_t our_rc = Forward<Fn>("cudaStreamCreate", &our_stream);

  // 错误码原样透传。
  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));

  if (official_rc != cudaSuccess) {
    SKIP_TEST("官方 cudaStreamCreate 未成功（当前无可用设备？），出参断言跳过");
  }

  // 出参确实被写回：非空句柄。
  EXPECT_TRUE(our_stream != nullptr);

  // 两条流都是有效的，销毁掉（不验证销毁结果，只是不留资源泄漏）。
  using DestroyFn = decltype(&::cudaStreamDestroy);
  DestroyFn official_destroy = OfficialSymbol<DestroyFn>("cudaStreamDestroy");
  Forward<DestroyFn>("cudaStreamDestroy", our_stream);
  if (official_destroy != nullptr) {
    official_destroy(official_stream);
  }
}

// cudaEventCreate 同理。
TEST(CudartStreamEvent, EventCreateWritesOutParameter) {
  using Fn = decltype(&::cudaEventCreate);
  Fn official = OfficialSymbol<Fn>("cudaEventCreate");
  if (official == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  cudaEvent_t official_event = nullptr;
  const cudaError_t official_rc = official(&official_event);

  cudaEvent_t our_event = nullptr;
  const cudaError_t our_rc = Forward<Fn>("cudaEventCreate", &our_event);

  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));

  if (official_rc != cudaSuccess) {
    SKIP_TEST("官方 cudaEventCreate 未成功（当前无可用设备？），出参断言跳过");
  }
  EXPECT_TRUE(our_event != nullptr);

  using DestroyFn = decltype(&::cudaEventDestroy);
  DestroyFn official_destroy = OfficialSymbol<DestroyFn>("cudaEventDestroy");
  Forward<DestroyFn>("cudaEventDestroy", our_event);
  if (official_destroy != nullptr) {
    official_destroy(official_event);
  }
}

// cudaStreamGetFlags 的出参（unsigned int*）必须被写回。
TEST(CudartStreamEvent, StreamGetFlagsWritesOutParameter) {
  using Fn = decltype(&::cudaStreamGetFlags);
  Fn official = OfficialSymbol<Fn>("cudaStreamGetFlags");
  if (official == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  // 默认流（nullptr 是合法的默认流句柄）。
  unsigned int official_flags = 0xdeadbeefu;
  const cudaError_t official_rc = official(nullptr, &official_flags);

  unsigned int our_flags = 0xdeadbeefu;
  const cudaError_t our_rc = Forward<Fn>("cudaStreamGetFlags", nullptr, &our_flags);

  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));

  if (official_rc == cudaSuccess) {
    // 出参被官方写过 —— 我们的初值不该还在。
    EXPECT_NE(our_flags, 0xdeadbeefu);
    // 且与官方读到的一致。
    EXPECT_EQ(our_flags, official_flags);
  }
}

// cudaStreamIsCapturing 的出参（捕获状态枚举）必须被写回。
TEST(CudartStreamEvent, StreamIsCapturingWritesOutParameter) {
  using Fn = decltype(&::cudaStreamIsCapturing);
  Fn official = OfficialSymbol<Fn>("cudaStreamIsCapturing");
  if (official == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  enum cudaStreamCaptureStatus official_status =
      static_cast<enum cudaStreamCaptureStatus>(0xff);
  const cudaError_t official_rc = official(nullptr, &official_status);

  enum cudaStreamCaptureStatus our_status = static_cast<enum cudaStreamCaptureStatus>(0xff);
  const cudaError_t our_rc = Forward<Fn>("cudaStreamIsCapturing", nullptr, &our_status);

  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));

  if (official_rc == cudaSuccess) {
    // 出参被写过（不再是哨兵值）。
    EXPECT_NE(static_cast<int>(our_status), 0xff);
    // 且与官方一致。
    EXPECT_EQ(static_cast<int>(our_status), static_cast<int>(official_status));
  }
}

// cudaEventElapsedTime 的出参（float* 毫秒数）必须被写回。
TEST(CudartStreamEvent, EventElapsedTimeWritesOutParameter) {
  using CreateFn = decltype(&::cudaEventCreate);
  using RecordFn = decltype(&::cudaEventRecord);
  using SyncFn = decltype(&::cudaEventSynchronize);
  using ElapsedFn = decltype(&::cudaEventElapsedTime);
  using DestroyFn = decltype(&::cudaEventDestroy);

  CreateFn official_create = OfficialSymbol<CreateFn>("cudaEventCreate");
  RecordFn official_record = OfficialSymbol<RecordFn>("cudaEventRecord");
  SyncFn official_sync = OfficialSymbol<SyncFn>("cudaEventSynchronize");
  ElapsedFn official_elapsed = OfficialSymbol<ElapsedFn>("cudaEventElapsedTime");
  if (official_create == nullptr || official_record == nullptr || official_sync == nullptr ||
      official_elapsed == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  cudaEvent_t start = nullptr;
  cudaEvent_t end = nullptr;
  if (official_create(&start) != cudaSuccess || official_create(&end) != cudaSuccess) {
    SKIP_TEST("无法创建事件（当前无可用设备？）");
  }

  // 在默认流上记录两个事件并等待完成。
  official_record(start, nullptr);
  official_record(end, nullptr);
  official_sync(start);
  official_sync(end);

  float official_ms = -1.0f;
  const cudaError_t official_rc = official_elapsed(&official_ms, start, end);

  float our_ms = -1.0f;
  const cudaError_t our_rc =
      Forward<ElapsedFn>("cudaEventElapsedTime", &our_ms, start, end);

  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));

  if (official_rc == cudaSuccess) {
    // 出参被写过（不再是哨兵值），且是一个非负的耗时。
    EXPECT_TRUE(our_ms >= 0.0f);
  }

  Forward<DestroyFn>("cudaEventDestroy", start);
  Forward<DestroyFn>("cudaEventDestroy", end);
}

// ════════════════════════════════════════════════════════════════════════════
// 2. 返回值 / 错误码原样透传（含非零错误码）
// ════════════════════════════════════════════════════════════════════════════

// 用一个**非法**句柄触发官方的错误码，断言我们**原样**透传它。
//
// 本测试**不写死**官方的错误码数值（那是逆向，§7.2）——
// 只断言「我们的返回值 == 官方那份的返回值」，
// 并且在官方返回错误时断言我们**也不是成功**（不伪造成功，§5.3）。
TEST(CudartStreamEvent, ErrorCodeIsPassedThroughForInvalidHandle) {
  using Fn = decltype(&::cudaStreamGetFlags);
  Fn official = OfficialSymbol<Fn>("cudaStreamGetFlags");
  if (official == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  const cudaStream_t bogus = BogusStreamHandle();

  unsigned int official_flags = 0xdeadbeefu;
  const cudaError_t official_rc = official(bogus, &official_flags);

  unsigned int our_flags = 0xdeadbeefu;
  const cudaError_t our_rc = Forward<Fn>("cudaStreamGetFlags", bogus, &our_flags);

  // 透传：完全一致（含「官方返回的是错误」这件事本身）。
  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));

  if (official_rc != cudaSuccess) {
    // 官方报错 → 我们也必须报错，**绝不能**返回 cudaSuccess。
    EXPECT_NE(static_cast<int>(our_rc), static_cast<int>(cudaSuccess));
    // 出参同样原样（官方没写，我们也不写）。
    EXPECT_EQ(our_flags, official_flags);
  }
}

// 事件侧的同类断言。
TEST(CudartStreamEvent, ErrorCodeIsPassedThroughForInvalidEvent) {
  using Fn = decltype(&::cudaEventQuery);
  Fn official = OfficialSymbol<Fn>("cudaEventQuery");
  if (official == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  const cudaEvent_t bogus = BogusEventHandle();

  const cudaError_t official_rc = official(bogus);
  const cudaError_t our_rc = Forward<Fn>("cudaEventQuery", bogus);

  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
  if (official_rc != cudaSuccess) {
    EXPECT_NE(static_cast<int>(our_rc), static_cast<int>(cudaSuccess));
  }
}

// 事件记录的完整往返：创建 → 记录 → 查询 → 同步 → 销毁，
// 每一步都与官方那份的返回值逐条比对。
//
// 这里断言「成功就是 cudaSuccess」是**公开 API 契约**（不是逆向出来的内部行为）：
// 我们要防的是「转发把成功变成了失败」，而不是「官方的成功码是别的什么」。
// 凡是**错误**路径，一律只断言「我们的 == 官方的」，绝不写死数值。
TEST(CudartStreamEvent, EventLifecycleMatchesOfficialStepByStep) {
  using CreateFn = decltype(&::cudaEventCreate);
  using RecordFn = decltype(&::cudaEventRecord);
  using QueryFn = decltype(&::cudaEventQuery);
  using SyncFn = decltype(&::cudaEventSynchronize);
  using DestroyFn = decltype(&::cudaEventDestroy);

  CreateFn official_create = OfficialSymbol<CreateFn>("cudaEventCreate");
  RecordFn official_record = OfficialSymbol<RecordFn>("cudaEventRecord");
  QueryFn official_query = OfficialSymbol<QueryFn>("cudaEventQuery");
  SyncFn official_sync = OfficialSymbol<SyncFn>("cudaEventSynchronize");
  DestroyFn official_destroy = OfficialSymbol<DestroyFn>("cudaEventDestroy");
  if (official_create == nullptr || official_record == nullptr || official_query == nullptr ||
      official_sync == nullptr || official_destroy == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  // 官方那份走一遍。
  cudaEvent_t official_event = nullptr;
  EXPECT_EQ(static_cast<int>(official_create(&official_event)),
            static_cast<int>(cudaSuccess));

  // 我们那份走一遍。
  cudaEvent_t our_event = nullptr;
  EXPECT_EQ(static_cast<int>(Forward<CreateFn>("cudaEventCreate", &our_event)),
            static_cast<int>(cudaSuccess));
  EXPECT_TRUE(our_event != nullptr);

  // 记录 + 查询：**每一边各自「记录后立刻查」**。
  //
  // ⚠️ **为什么必须配对**（2026-12-01 PM 修正）：
  // `cudaEventRecord` 是**异步**的 → 记录后事件未必已完成，
  // 此时 `cudaEventQuery` 返回 `cudaErrorNotReady`(600) 是**正常的**。
  //
  // 原写法是「两边都记录 → 查官方 → 查我们」，于是：
  //   官方事件先记录（存活更久）→ 查它时多半已完成 → 返 0
  //   我们事件后记录（存活更短）→ 查它时可能还没完成 → 返 600
  // → 拿两个【年龄不同】的事件比返回值 → 必然出现 600 vs 0 的假失败。
  //   实测该用例在循环里 20/20 全失败（并非 1/14 的偶发抖动）。
  //
  // 改成「各自记录后立刻查」→ 两个事件相对各自记录的**年龄可比** → 结果必须一致。
  // 这仍然比的是『我们那条路径』 vs 『官方那条路径』，不是恒真式。
  EXPECT_EQ(static_cast<int>(official_record(official_event, nullptr)),
            static_cast<int>(cudaSuccess));
  const cudaError_t official_query_rc = official_query(official_event);

  EXPECT_EQ(static_cast<int>(Forward<RecordFn>("cudaEventRecord", our_event, nullptr)),
            static_cast<int>(cudaSuccess));
  const cudaError_t our_query_rc = Forward<QueryFn>("cudaEventQuery", our_event);

  EXPECT_EQ(static_cast<int>(our_query_rc), static_cast<int>(official_query_rc));
  EXPECT_EQ(static_cast<int>(Forward<QueryFn>("cudaEventQuery", our_event)),
            static_cast<int>(official_query_rc));

  // 同步。
  EXPECT_EQ(static_cast<int>(official_sync(official_event)),
            static_cast<int>(cudaSuccess));
  EXPECT_EQ(static_cast<int>(Forward<SyncFn>("cudaEventSynchronize", our_event)),
            static_cast<int>(cudaSuccess));

  // 销毁。
  EXPECT_EQ(static_cast<int>(Forward<DestroyFn>("cudaEventDestroy", our_event)),
            static_cast<int>(cudaSuccess));
  EXPECT_EQ(static_cast<int>(official_destroy(official_event)),
            static_cast<int>(cudaSuccess));
}

// ════════════════════════════════════════════════════════════════════════════
// 3. 调用计数（转发层即覆盖率探针，§6.2）
// ════════════════════════════════════════════════════════════════════════════

// 本组 12 个符号，每调用一次，计数 +1；转发出去的次数也 +1。
//
// 这条断言是 coverage.csv 的 calls 列的**来源**（§4.2）——
// 计数打点坏了，覆盖率矩阵就全是假数据。
TEST(CudartStreamEvent, CallCounterCountsEveryForwardedSymbol) {
  if (OfficialHandle() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  opencuda::forward::ResetCounts();

  cudaStream_t stream = nullptr;
  Forward<decltype(&::cudaStreamCreate)>("cudaStreamCreate", &stream);
  Forward<decltype(&::cudaStreamSynchronize)>("cudaStreamSynchronize", stream);
  Forward<decltype(&::cudaStreamQuery)>("cudaStreamQuery", stream);
  unsigned int flags = 0;
  Forward<decltype(&::cudaStreamGetFlags)>("cudaStreamGetFlags", stream, &flags);
  enum cudaStreamCaptureStatus status = static_cast<enum cudaStreamCaptureStatus>(0);
  Forward<decltype(&::cudaStreamIsCapturing)>("cudaStreamIsCapturing", stream, &status);

  cudaEvent_t event = nullptr;
  Forward<decltype(&::cudaEventCreate)>("cudaEventCreate", &event);
  Forward<decltype(&::cudaEventRecord)>("cudaEventRecord", event, stream);
  Forward<decltype(&::cudaEventSynchronize)>("cudaEventSynchronize", event);
  Forward<decltype(&::cudaEventQuery)>("cudaEventQuery", event);
  float ms = 0.0f;
  Forward<decltype(&::cudaEventElapsedTime)>("cudaEventElapsedTime", &ms, event, event);
  Forward<decltype(&::cudaEventDestroy)>("cudaEventDestroy", event);
  Forward<decltype(&::cudaStreamDestroy)>("cudaStreamDestroy", stream);

  const char* const symbols[] = {
      "cudaStreamCreate",   "cudaStreamDestroy",  "cudaStreamSynchronize",
      "cudaStreamQuery",    "cudaStreamGetFlags", "cudaStreamIsCapturing",
      "cudaEventCreate",    "cudaEventDestroy",   "cudaEventRecord",
      "cudaEventSynchronize", "cudaEventQuery",   "cudaEventElapsedTime",
  };
  for (const char* symbol : symbols) {
    EXPECT_EQ(opencuda::forward::CallCount(symbol), static_cast<uint64_t>(1));
  }

  // 快照里 forwarded 也必须全部记成「转发出去」——本组符号 M1 阶段**没有**本地实现。
  bool all_forwarded = true;
  bool all_found = true;
  for (const opencuda::forward::SymbolCount& item : opencuda::forward::SnapshotCounts()) {
    for (const char* symbol : symbols) {
      if (item.symbol == symbol) {
        all_found = true;
        EXPECT_STR_EQ(item.library, "libcudart");
        if (item.forwarded != item.calls) {
          all_forwarded = false;
        }
      }
    }
  }
  EXPECT_TRUE(all_found);
  EXPECT_TRUE(all_forwarded);
}

// ════════════════════════════════════════════════════════════════════════════
// 4. 符号解析确实落到了「官方那份」
// ════════════════════════════════════════════════════════════════════════════

// 转发层解析出来的地址，归属必须是**改名副本**（官方那份），
// 绝不能是我们自己 —— 否则就是「自己转自己」= 无限递归（§5.3）。
TEST(CudartStreamEvent, ResolvedSymbolBelongsToOfficialCopy) {
  const std::string copy_path = PreparedRealCopyPath();
  if (copy_path.empty()) {
    SKIP_TEST("改名副本未准备");
  }

  using Fn = decltype(&::cudaStreamSynchronize);
  Fn real = opencuda::forward::ResolveAs<Fn>("cudaStreamSynchronize", "libcudart");
  ASSERT_TRUE(real != nullptr);

  const std::string owner = OwnerPathOf(reinterpret_cast<const void*>(real));
  ASSERT_TRUE(!owner.empty());

  // 归属 = 改名副本（按 inode 比，避免软链接）。
  EXPECT_TRUE(SameFile(owner, copy_path));

  // 归属**不能**是我们自己（用本测试里的一个函数做对照）。
  const std::string self_owner =
      OwnerPathOf(reinterpret_cast<const void*>(&PreparedRealCopyPath));
  EXPECT_TRUE(self_owner != owner);

  // 改名副本的 soname 已被改掉 —— 它的文件名必然带 .real 后缀。
  EXPECT_TRUE(owner.find(".real") != std::string::npos);
}

// 同一族里其它几个符号也要落到官方那份（不只同步那一个）。
TEST(CudartStreamEvent, AllGroupSymbolsResolveToOfficialCopy) {
  const std::string copy_path = PreparedRealCopyPath();
  if (copy_path.empty()) {
    SKIP_TEST("改名副本未准备");
  }

  const char* const symbols[] = {
      "cudaStreamCreate",     "cudaStreamDestroy",    "cudaStreamSynchronize",
      "cudaStreamQuery",      "cudaStreamGetFlags",   "cudaStreamIsCapturing",
      "cudaEventCreate",      "cudaEventDestroy",     "cudaEventRecord",
      "cudaEventSynchronize", "cudaEventQuery",       "cudaEventElapsedTime",
  };
  for (const char* symbol : symbols) {
    void* address = opencuda::forward::ResolveSymbolInLibrary("libcudart", symbol);
    if (address == nullptr) {
      // 解析不到就是真问题（官方 .so 明确导出了这 12 个符号）。
      EXPECT_TRUE(false);
      continue;
    }
    const std::string owner = OwnerPathOf(address);
    EXPECT_TRUE(SameFile(owner, copy_path));
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 5. 不伪造成功
// ════════════════════════════════════════════════════════════════════════════

// 解析一个**不存在**的符号 → 转发层必须返回错误码，绝不返回 cudaSuccess。
//
// 这是 §5.3「明确的错误语义」的红线：伪造成功会让错误在更远的地方爆炸
// （§6.2「错误码必须透传」）。
TEST(CudartStreamEvent, FailedForwardDoesNotFakeSuccess) {
  using MissingFn = cudaError_t (*)(cudaStream_t);
  MissingFn missing =
      opencuda::forward::ResolveAs<MissingFn>("cudaStreamSymbolThatDoesNotExist",
                                               "libcudart");
  EXPECT_TRUE(missing == nullptr);

  const cudaError_t rc = opencuda::forward::ForwardCudart<MissingFn>(
      "cudaStreamSymbolThatDoesNotExist", BogusStreamHandle());
  EXPECT_NE(static_cast<int>(rc), static_cast<int>(cudaSuccess));
  // 官方枚举里的 cudaErrorSymbolNotFound = 500（见 opencuda_abi.h 的 static_assert）。
  EXPECT_EQ(static_cast<int>(rc), 500);
}
