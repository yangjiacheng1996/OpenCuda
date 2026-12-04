// OpenCuda · 单元测试 · 「驱动直通路径的驱动初始化」（ISSUE-0001 的回归测试）
//
// 任务：T-fix-driver-init-ordering · SA-0039
//
// ════════════════════════════════════════════════════════════════════════════
// 一、这个文件在验证什么
// ════════════════════════════════════════════════════════════════════════════
//
// 缺陷（PM 实测）：若一个**驱动直通**符号是**进程的第一个 CUDA 调用**，
// 我们返回 **3**（`cudaErrorNotInitialized` / `CUDA_ERROR_NOT_INITIALIZED`），
// 而**官方 runtime 会惰性初始化驱动** → 官方返回正常的业务错误码。
//
// 修法：所有驱动直通路径的**公开入口**先调
// `::opencuda::common::EnsureDriverInitialized()`（`src/common/driver_init.h`）。
//
// ════════════════════════════════════════════════════════════════════════════
// 二、为什么**必须**用「独立进程 + 只调一个符号」
// ════════════════════════════════════════════════════════════════════════════
//
// **差分框架测不出这个问题**：差分的全部用例在**同一个进程**里跑 →
// 前面的用例（走转发层的 `cudaRuntimeGetVersion` / `cudaDriverGetVersion`）
// **已经把驱动初始化了** → 后面的驱动直通用例看不到「驱动未初始化」。
//
// 同理，本文件**不能**在主进程里直接调那些符号 —— 主进程跑到这里时，
// 前面几百个用例早就把驱动初始化完了。
//
// → 做法：`fork()` + `execl("/proc/self/exe")` 起一个**全新进程**，
//   在里面**只调一个符号**，把返回值写进结果文件；父进程读回来比对。
//   （`fork` 不 `exec` 不行 —— 子进程会**继承**父进程已经初始化好的驱动状态。）
//
// ════════════════════════════════════════════════════════════════════════════
// 三、子进程的行为（为什么 `_exit`）
// ════════════════════════════════════════════════════════════════════════════
//
// 子进程写完结果文件后**立刻 `_exit(0)`**，跳过所有 atexit / 析构：
//   * 探针会**故意**留下未销毁的流 / 事件（只测返回码，不做清理）；
//   * 跳过 CUDA 的进程级 teardown → 子进程的退出行为是**确定的**
//     （否则「退出时崩」与「符号调用时崩」分不开）。
//
// 子进程**不做任何断言**（它的唯一职责是产出那个整数）；断言全在父进程。
//
// ════════════════════════════════════════════════════════════════════════════
// 四、期望值怎么来（AGENTS.md §9.2.1 第 1 条）
// ════════════════════════════════════════════════════════════════════════════
//
// **不写死数值**：父进程对每个用例**各起两个子进程** ——
//   * 一个 dlopen **官方改名副本**（官方那份）；
//   * 一个 dlopen **本项目产物**（我们那份）；
// 然后比对两个整数。→ 期望值永远是「官方在**我们这个输入**下的返回值」。
//
// ⚠️ 官方会段错误的入参组合**不进本文件**（§9.2.1 第 3 条）：
//   整个探针进程崩 → 所有用例的结果都没了。
//   本文件选的 14 个用例**全部**是官方会正常返回的组合（实测）。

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

using opencuda::cudart_test::OfficialCopyPath;
using opencuda::cudart_test::ProductPath;

// 符号解析不到时写进结果文件的哨兵值（父进程会把它判成失败）。
constexpr int kUnresolved = -999999;

// 驱动侧符号：产物**不得**在链接期引用它们 → 必须全部走 dlsym。
// （验收标准 §七.1 第 3/4 条：`readelf -d | grep NEEDED` 无 libcuda.so.1；
//   `nm -D --undefined-only | grep -i cuInit` 为 0 个。）
const char* const kDriverSymbols[] = {
    "cuInit",
    "cuCtxGetCurrent",
    "cuDevicePrimaryCtxRetain",
    "cuCtxSetCurrent",
};

// ── 14 个「独立进程」用例 ───────────────────────────────────────────────────
//
// 每个用例 = **一个**公开入口 + **一组**官方会正常返回的入参。
// 覆盖 SA-0031 / SA-0032 / SA-0035 / SA-0036 / SA-0037 五个批次。
const char* const kCases[] = {
    // SA-0031 · runtime_occupancy.cc
    "occ_blocks_flags",
    // SA-0032 · runtime_memcpy_2d3d.cc
    "memcpy2d", "memcpy3d",
    // SA-0035 · graph_capture_chain.cc
    "begin_capture", "graph_get_nodes", "graph_instantiate", "graph_destroy",
    // SA-0036 · stream_launch_dispatch_event.cc
    "event_create", "kernel_attr", "stream_priority", "stream_create_flags", "stream_get_id",
    // SA-0037 · ipc_p2p.cc（回归护栏：改用共享工具后行为不能变）
    "can_access_peer", "ipc_get_mem",
};

template <typename Fn>
Fn Resolve(void* handle, const char* symbol) {
  dlerror();
  void* address = dlsym(handle, symbol);
  if (address == nullptr) {
    return nullptr;
  }
  return reinterpret_cast<Fn>(address);
}

// 在**已载入的库**上跑一个用例，返回该符号的返回值（int）。
//
// ⚠️ 每个用例都**只调一个符号**，且它是本进程里的**第一个** CUDA 调用
//   （子进程是 exec 出来的全新进程，CUDA 状态是干净的）。
int RunCase(void* handle, const std::string& name) {
  if (name == "occ_blocks_flags") {
    using Fn = cudaError_t (*)(int*, const void*, int, size_t, unsigned int);
    const Fn fn = Resolve<Fn>(handle, "cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags");
    if (fn == nullptr) return kUnresolved;
    int blocks = -7;
    return static_cast<int>(fn(&blocks, nullptr, 0, 0, 0));
  }
  if (name == "memcpy2d") {
    using Fn = cudaError_t (*)(void*, size_t, const void*, size_t, size_t, size_t,
                               enum cudaMemcpyKind);
    const Fn fn = Resolve<Fn>(handle, "cudaMemcpy2D");
    if (fn == nullptr) return kUnresolved;
    return static_cast<int>(
        fn(nullptr, 64, nullptr, 64, 64, 4, cudaMemcpyHostToHost));
  }
  if (name == "memcpy3d") {
    using Fn = cudaError_t (*)(const struct cudaMemcpy3DParms*);
    const Fn fn = Resolve<Fn>(handle, "cudaMemcpy3D");
    if (fn == nullptr) return kUnresolved;
    return static_cast<int>(fn(nullptr));
  }
  if (name == "begin_capture") {
    using Fn = cudaError_t (*)(cudaStream_t, enum cudaStreamCaptureMode);
    const Fn fn = Resolve<Fn>(handle, "cudaStreamBeginCapture");
    if (fn == nullptr) return kUnresolved;
    return static_cast<int>(fn(nullptr, cudaStreamCaptureModeGlobal));
  }
  if (name == "graph_get_nodes") {
    using Fn = cudaError_t (*)(cudaGraph_t, cudaGraphNode_t*, size_t*);
    const Fn fn = Resolve<Fn>(handle, "cudaGraphGetNodes");
    if (fn == nullptr) return kUnresolved;
    size_t count = 0;
    return static_cast<int>(fn(nullptr, nullptr, &count));
  }
  if (name == "graph_instantiate") {
    using Fn = cudaError_t (*)(cudaGraphExec_t*, cudaGraph_t, unsigned long long);
    const Fn fn = Resolve<Fn>(handle, "cudaGraphInstantiateWithFlags");
    if (fn == nullptr) return kUnresolved;
    cudaGraphExec_t exec = reinterpret_cast<cudaGraphExec_t>(0xABCD);
    return static_cast<int>(fn(&exec, nullptr, 0));
  }
  if (name == "graph_destroy") {
    using Fn = cudaError_t (*)(cudaGraph_t);
    const Fn fn = Resolve<Fn>(handle, "cudaGraphDestroy");
    if (fn == nullptr) return kUnresolved;
    return static_cast<int>(fn(nullptr));
  }
  if (name == "event_create") {
    using Fn = cudaError_t (*)(cudaEvent_t*, unsigned int);
    const Fn fn = Resolve<Fn>(handle, "cudaEventCreateWithFlags");
    if (fn == nullptr) return kUnresolved;
    cudaEvent_t event = reinterpret_cast<cudaEvent_t>(0xABCD);
    return static_cast<int>(fn(&event, cudaEventDisableTiming));
  }
  if (name == "kernel_attr") {
    using Fn = cudaError_t (*)(cudaKernel_t, enum cudaFuncAttribute, int, int);
    const Fn fn = Resolve<Fn>(handle, "cudaKernelSetAttributeForDevice");
    if (fn == nullptr) return kUnresolved;
    return static_cast<int>(
        fn(nullptr, cudaFuncAttributeMaxDynamicSharedMemorySize, 1024, 0));
  }
  if (name == "stream_priority") {
    using Fn = cudaError_t (*)(cudaStream_t, int*);
    const Fn fn = Resolve<Fn>(handle, "cudaStreamGetPriority");
    if (fn == nullptr) return kUnresolved;
    int priority = -7;
    return static_cast<int>(fn(nullptr, &priority));
  }
  if (name == "stream_create_flags") {
    using Fn = cudaError_t (*)(cudaStream_t*, unsigned int);
    const Fn fn = Resolve<Fn>(handle, "cudaStreamCreateWithFlags");
    if (fn == nullptr) return kUnresolved;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(0xABCD);
    return static_cast<int>(fn(&stream, cudaStreamDefault));
  }
  if (name == "stream_get_id") {
    using Fn = cudaError_t (*)(cudaStream_t, unsigned long long*);
    const Fn fn = Resolve<Fn>(handle, "cudaStreamGetId");
    if (fn == nullptr) return kUnresolved;
    unsigned long long id = 0;
    return static_cast<int>(fn(nullptr, &id));
  }
  if (name == "can_access_peer") {
    using Fn = cudaError_t (*)(int*, int, int);
    const Fn fn = Resolve<Fn>(handle, "cudaDeviceCanAccessPeer");
    if (fn == nullptr) return kUnresolved;
    int can = -7;
    return static_cast<int>(fn(&can, 0, 0));
  }
  if (name == "ipc_get_mem") {
    using Fn = cudaError_t (*)(cudaIpcMemHandle_t*, void*);
    const Fn fn = Resolve<Fn>(handle, "cudaIpcGetMemHandle");
    if (fn == nullptr) return kUnresolved;
    cudaIpcMemHandle_t handle_out;
    std::memset(&handle_out, 0, sizeof(handle_out));
    return static_cast<int>(fn(&handle_out, nullptr));
  }
  return kUnresolved;
}

// 结果文件（每个子进程一个）。
std::string ResultFile(const std::string& side, const std::string& name) {
  char buffer[512];
  std::snprintf(buffer, sizeof(buffer), "/tmp/opencuda-sa0039-%d-%s-%s.txt",
                static_cast<int>(::getpid()), name.c_str(), side.c_str());
  return std::string(buffer);
}

// 读结果文件；读不到返回 false（= 子进程崩了或没跑）。
bool ReadResult(const std::string& path, int* out) {
  std::FILE* file = std::fopen(path.c_str(), "r");
  if (file == nullptr) {
    return false;
  }
  int value = 0;
  const bool ok = std::fscanf(file, "%d", &value) == 1;
  std::fclose(file);
  if (!ok) {
    return false;
  }
  *out = value;
  return true;
}

// 起一个子进程跑**一个**用例，把返回值写进结果文件。
//
// 返回 true = 子进程正常退出（结果文件可能仍需读）；false = 起不来。
bool SpawnProbe(const std::string& side, const std::string& name) {
  const std::string result = ResultFile(side, name);
  ::unlink(result.c_str());

  std::fflush(stdout);
  std::fflush(stderr);

  const pid_t pid = ::fork();
  if (pid < 0) {
    return false;
  }
  if (pid == 0) {
    ::setenv("OPENCUDA_DRIVER_INIT_CHILD", "1", 1);
    ::setenv("OPENCUDA_DRIVER_INIT_SIDE", side.c_str(), 1);
    ::setenv("OPENCUDA_DRIVER_INIT_CASE", name.c_str(), 1);
    ::setenv("OPENCUDA_DRIVER_INIT_RESULT", result.c_str(), 1);
    ::setenv("OPENCUDA_TEST_FILTER", "DriverInit.ChildProbe", 1);
    ::execl("/proc/self/exe", "opencuda_unit_tests", static_cast<char*>(nullptr));
    ::_exit(127);  // exec 失败
  }

  int status = 0;
  if (::waitpid(pid, &status, 0) != pid) {
    return false;
  }
  // 子进程被信号打死（段错误）→ 结果文件不存在 → 父进程会判失败。
  return true;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 子进程探针（只在 OPENCUDA_DRIVER_INIT_CHILD 被设置时真的跑）
// ════════════════════════════════════════════════════════════════════════════

TEST(DriverInit, ChildProbe) {
  if (std::getenv("OPENCUDA_DRIVER_INIT_CHILD") == nullptr) {
    SKIP_TEST("只在隔离子进程里执行（主进程里驱动早就被前面的用例初始化了）");
  }

  const char* side_env = std::getenv("OPENCUDA_DRIVER_INIT_SIDE");
  const char* case_env = std::getenv("OPENCUDA_DRIVER_INIT_CASE");
  const char* result_env = std::getenv("OPENCUDA_DRIVER_INIT_RESULT");
  if (side_env == nullptr || case_env == nullptr || result_env == nullptr) {
    SKIP_TEST("子进程缺少 OPENCUDA_DRIVER_INIT_{SIDE,CASE,RESULT}");
  }

  const std::string side(side_env);
  const std::string path = (side == "official") ? OfficialCopyPath() : ProductPath();
  if (path.empty()) {
    SKIP_TEST("子进程找不到要测的库（" + side + "）");
  }

  void* handle = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    SKIP_TEST("子进程 dlopen 失败（" + side + "）");
  }

  const int value = RunCase(handle, std::string(case_env));

  std::FILE* file = std::fopen(result_env, "w");
  if (file != nullptr) {
    std::fprintf(file, "%d\n", value);
    std::fclose(file);
  }

  // ⚠️ 立刻 _exit：跳过 atexit / 析构（探针故意留下未销毁的流 / 事件，
  //   跳过 CUDA 的进程级 teardown → 子进程退出行为是确定的）。
  std::fflush(nullptr);
  ::_exit(0);
}

// ════════════════════════════════════════════════════════════════════════════
// 主用例：14 个符号，各自「独立进程 + 只调一个符号」→ 官方 vs 我们
// ════════════════════════════════════════════════════════════════════════════

TEST(DriverInit, FirstCallMatchesOfficial) {
  if (std::getenv("OPENCUDA_DRIVER_INIT_CHILD") != nullptr) {
    SKIP_TEST("本用例只在主进程里跑（子进程由 ChildProbe 承担）");
  }
  if (OfficialCopyPath().empty()) {
    SKIP_TEST("改名副本未准备（官方那侧跑不起来）");
  }
  if (ProductPath().empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  for (const char* name : kCases) {
    const std::string case_name(name);

    // 官方那侧（改名副本）与 我们那侧（产物）**各起一个全新进程**。
    ASSERT_TRUE(SpawnProbe("official", case_name));
    ASSERT_TRUE(SpawnProbe("ours", case_name));

    int official = 0;
    int ours = 0;
    const bool have_official = ReadResult(ResultFile("official", case_name), &official);
    const bool have_ours = ReadResult(ResultFile("ours", case_name), &ours);

    if (!have_official) {
      ::opencuda::test::ReportFailure(__FILE__, __LINE__,
                                      "官方那侧的子进程没有产出结果（崩了？）: " + case_name);
      continue;
    }
    if (!have_ours) {
      ::opencuda::test::ReportFailure(__FILE__, __LINE__,
                                      "我们那侧的子进程没有产出结果（崩了？）: " + case_name);
      continue;
    }

    // ⚠️ 修之前：我们返回 **3**（cudaErrorNotInitialized），官方返回业务错误码。
    //   修之后必须逐项相等。
    EXPECT_EQ(official, ours);

    // 额外的护栏：既不能是「符号没解析到」，也不能是「驱动没初始化」。
    EXPECT_NE(ours, kUnresolved);
    EXPECT_NE(ours, static_cast<int>(cudaErrorInitializationError));

    ::unlink(ResultFile("official", case_name).c_str());
    ::unlink(ResultFile("ours", case_name).c_str());
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 产物级：`cuInit` 等驱动入口**必须走 dlsym**（不得成为链接期依赖）
// ════════════════════════════════════════════════════════════════════════════

TEST(DriverInit, ProductHasNoLinkTimeDriverDependency) {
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
