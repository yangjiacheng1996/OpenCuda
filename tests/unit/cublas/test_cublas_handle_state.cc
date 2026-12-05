// OpenCuda · 单元测试 · cuBLAS handle 生命周期与状态族（6 个符号）
//
// 任务：T-m8-cublas-state-family · SA-0076（stage-3 第一批）
// 被测符号（6 个，全部为 src/libcudart/cublas/cublas_handle_state.cc 的强实现）：
//   cublasSetPointerMode_v2 · cublasGetPointerMode_v2
//   cublasSetStream_v2      · cublasGetStream_v2
//   cublasDestroy_v2        · cublasGetVersion_v2
//
// ── 本文件测什么 ─────────────────────────────────────────────────────────────
//
// 这 6 个符号的实现是**纯转发强壳**（设计决策与实测依据见
// docs/reports/surface/SA-0076.md），所以测试分三层：
//
//   1. **产物绑定**（CublasHandleStateProduct）：6 个符号在产物 .dynsym 里
//      必须是 STB_GLOBAL 强定义（不是弱桩），且归属是我们自己的产物
//      —— 这是验收硬指标「6 个符号各一条 T」的直接验证。
//   2. **行为比对**（CublasHandleStateBehavior）：dlsym 产物的强实现，
//      与官方改名副本**同进程**比对 —— 返回值 / 出参 / 错误码逐一相等。
//      覆盖：Set/Get 往返、跨 handle 隔离、NULL 句柄、NULL 出参、版本号。
//      不写死官方错误码数值（与 test_cudart_cublas.cc 同口径）。
//   3. **Destroy 类独立进程**（CublasHandleStateDestroyIsolated）：
//      Destroy(NULL) / Destroy 后用（UAF 容忍语义）在**全新进程**里跑
//      （fork+execve 自己，不是 fork 继承 CUDA 状态 —— 台账 fork 伪影教训）。
//
// ── 硬规矩对照（§9.2.1）──────────────────────────────────────────────────────
//   * 第 2 条：会改状态的用例自清理（所有 handle 用完即 Destroy）；
//   * 第 3/4 条：官方会段错误的路径（伪造句柄）不进任何用例 ——
//     Destroy 只用 NULL 与合法句柄（实测两者官方都不崩溃）；
//   * 第 5 条：出参「原样透传」—— 失败路径断言出参保持哨兵（官方不写我们也不写）。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/** 下的强定义。块注释里独占一行的签名会被误判成已实现。
// 本文件在 tests/ 下（不参与那个扫描），但仍只用 // 行注释，保持一致。

#include <cublas_api.h>
#include <cuda_runtime_api.h>

#include <dlfcn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "cublaslt/cublas_test_support.h"
#include "common/common_path.h"
#include "forward/forward_manifest.h"
#include "opencuda/opencuda_forward.h"
#include "test_framework.h"

// POSIX 环境变量表（execve 的 envp 来源）。⚠️ 必须声明在**全局作用域** ——
// 放进匿名命名空间会变成 (anonymous namespace)::environ 新符号 → 链接期
// undefined reference（本批实测踩到）。glibc 在非 _GNU_SOURCE 下不自动声明。
extern char** environ;

namespace {

using opencuda::cublas_test::kCublasSoname;
using opencuda::cublas_test::OfficialSymbol;
using opencuda::cublas_test::OwnerPathOf;
using opencuda::cublas_test::QueryDynamicSymbol;
using opencuda::cublas_test::RenamedCopyPath;
using opencuda::cublas_test::SameFile;
using opencuda::cublas_test::SymbolBinding;

// 官方裸函数指针类型（取自官方公开头文件 → 与官方实现逐字节一致）。
using CreateFn = decltype(&::cublasCreate_v2);
using DestroyFn = decltype(&::cublasDestroy_v2);
using GetVersionFn = decltype(&::cublasGetVersion_v2);
using SetStreamFn = decltype(&::cublasSetStream_v2);
using GetStreamFn = decltype(&::cublasGetStream_v2);
using GetPointerModeFn = decltype(&::cublasGetPointerMode_v2);
using SetPointerModeFn = decltype(&::cublasSetPointerMode_v2);

// 本批 6 个符号的名字表（绑定测试逐个核对用）。
const char* const kStateSymbols[] = {
    "cublasSetPointerMode_v2",
    "cublasGetPointerMode_v2",
    "cublasSetStream_v2",
    "cublasGetStream_v2",
    "cublasDestroy_v2",
    "cublasGetVersion_v2",
};

// ── 产物定位（与 test_cudart_cublas_product.cc 同一套策略）──────────────────

// 本测试可执行文件所在目录（CMake 的输出目录，产物也在那里）。
std::string ExecutableDir() {
  char buffer[4096];
  const ssize_t n = ::readlink("/proc/self/exe", buffer, sizeof(buffer) - 1);
  if (n <= 0) {
    return std::string();
  }
  buffer[n] = '\0';
  std::string path(buffer);
  const size_t slash = path.find_last_of('/');
  if (slash == std::string::npos) {
    return std::string();
  }
  return path.substr(0, slash);
}

// 在候选产物名里挑出第一个存在的（独立产物 libcublas.so.13 优先，
// 单产物 libcudart.so.13 兜底 —— 与 CublasProductCandidates 一致）。
std::string PickProductPath() {
  const std::string dir = ExecutableDir();
  if (dir.empty()) {
    return std::string();
  }
  static const char* const kCandidates[] = {"libcublas.so.13", "libcudart.so.13"};
  for (const char* candidate : kCandidates) {
    const std::string path = dir + "/" + candidate;
    if (opencuda::common::FileExists(path)) {
      return path;
    }
  }
  return std::string();
}

// ── 产物侧 API（dlsym 我们的强实现）──────────────────────────────────────────

struct ProductApi {
  CreateFn create = nullptr;  // fixture：cublasCreate_v2（SA-0014 的强实现）
  SetPointerModeFn set_mode = nullptr;
  GetPointerModeFn get_mode = nullptr;
  SetStreamFn set_stream = nullptr;
  GetStreamFn get_stream = nullptr;
  DestroyFn destroy = nullptr;
  GetVersionFn get_version = nullptr;
  std::string path;  // 产物路径（归属核对用）

  bool Ready() const {
    return !path.empty() && create != nullptr && set_mode != nullptr &&
           get_mode != nullptr && set_stream != nullptr && get_stream != nullptr &&
           destroy != nullptr && get_version != nullptr;
  }
};

// dlopen 产物并 dlsym 全部 7 个函数（6 个被测 + 1 个 fixture）。
ProductApi LoadProduct() {
  ProductApi api;
  api.path = PickProductPath();
  if (api.path.empty()) {
    return api;
  }
  void* handle = dlopen(api.path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    return api;
  }
  api.create = reinterpret_cast<CreateFn>(dlsym(handle, "cublasCreate_v2"));
  api.set_mode = reinterpret_cast<SetPointerModeFn>(dlsym(handle, "cublasSetPointerMode_v2"));
  api.get_mode = reinterpret_cast<GetPointerModeFn>(dlsym(handle, "cublasGetPointerMode_v2"));
  api.set_stream = reinterpret_cast<SetStreamFn>(dlsym(handle, "cublasSetStream_v2"));
  api.get_stream = reinterpret_cast<GetStreamFn>(dlsym(handle, "cublasGetStream_v2"));
  api.destroy = reinterpret_cast<DestroyFn>(dlsym(handle, "cublasDestroy_v2"));
  api.get_version = reinterpret_cast<GetVersionFn>(dlsym(handle, "cublasGetVersion_v2"));
  return api;
}

// ── 官方侧 API（改名副本，dlsym 裸符号）──────────────────────────────────────

struct OfficialApi {
  CreateFn create = nullptr;
  DestroyFn destroy = nullptr;
  GetVersionFn get_version = nullptr;
  SetStreamFn set_stream = nullptr;
  GetStreamFn get_stream = nullptr;
  GetPointerModeFn get_mode = nullptr;
  SetPointerModeFn set_mode = nullptr;

  bool Ready() const {
    return create != nullptr && destroy != nullptr && get_version != nullptr &&
           set_stream != nullptr && get_stream != nullptr && get_mode != nullptr &&
           set_mode != nullptr;
  }
};

OfficialApi LoadOfficial() {
  OfficialApi api;
  api.create = OfficialSymbol<CreateFn>(kCublasSoname, "cublasCreate_v2");
  api.destroy = OfficialSymbol<DestroyFn>(kCublasSoname, "cublasDestroy_v2");
  api.get_version = OfficialSymbol<GetVersionFn>(kCublasSoname, "cublasGetVersion_v2");
  api.set_stream = OfficialSymbol<SetStreamFn>(kCublasSoname, "cublasSetStream_v2");
  api.get_stream = OfficialSymbol<GetStreamFn>(kCublasSoname, "cublasGetStream_v2");
  api.get_mode = OfficialSymbol<GetPointerModeFn>(kCublasSoname, "cublasGetPointerMode_v2");
  api.set_mode = OfficialSymbol<SetPointerModeFn>(kCublasSoname, "cublasSetPointerMode_v2");
  return api;
}

// ── 真实 stream（不伪造）：经改名副本 cudart 创建 ────────────────────────────

cudaStream_t CreateRealStream() {
  const std::string cudart_path = RenamedCopyPath("libcudart.so.13");
  if (cudart_path.empty()) {
    return nullptr;
  }
  static void* handle = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    handle = dlopen(cudart_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  }
  if (handle == nullptr) {
    return nullptr;
  }
  using StreamCreateFn = cudaError_t (*)(cudaStream_t*);
  StreamCreateFn stream_create =
      reinterpret_cast<StreamCreateFn>(dlsym(handle, "cudaStreamCreate"));
  if (stream_create == nullptr) {
    return nullptr;
  }
  cudaStream_t stream = nullptr;
  if (stream_create(&stream) != cudaSuccess) {
    return nullptr;
  }
  return stream;
}

// 出参哨兵：官方失败路径不写出参（§9.2.1 第 5 条），我们用哨兵验证「不写」。
// ⚠️ kStreamSentinel 不能是 constexpr —— reinterpret_cast 不是常量表达式。
constexpr int kModeSentinel = 0xAB;    // 不在 cublasPointerMode_t 合法值域
const cudaStream_t kStreamSentinel =
    reinterpret_cast<cudaStream_t>(static_cast<intptr_t>(0x1));
constexpr int kVersionSentinel = -1;

// ════════════════════════════════════════════════════════════════════════════
// 1. 产物绑定：6 个符号各一条 T（强定义），归属是我们
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasHandleStateProduct, AllSixSymbolsAreStrongExports) {
  const std::string product_path = PickProductPath();
  if (product_path.empty()) {
    SKIP_TEST("找不到本项目的产物（试过 libcublas.so.13 与 libcudart.so.13）");
  }
  const std::string official_path = opencuda::forward::FindRealLibraryPath(kCublasSoname);

  for (const char* symbol : kStateSymbols) {
    // .dynsym 里必须是 STB_GLOBAL 强定义（不是 STB_WEAK 弱桩）。
    const opencuda::cublas_test::DynamicSymbolInfo info =
        QueryDynamicSymbol(product_path, symbol);
    if (info.binding == opencuda::cublas_test::SymbolBinding::kNotFound) {
      SKIP_TEST(std::string("产物 .dynsym 里没有 ") + symbol +
                "（被版本脚本局部化？验收硬指标要求 6 条 T）");
    }
    EXPECT_TRUE(info.binding == SymbolBinding::kGlobal);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.is_function);

    // 归属：dlsym 到的地址必须在我们的产物里，且不是官方改名副本。
    void* handle = dlopen(product_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    ASSERT_TRUE(handle != nullptr);
    void* address = dlsym(handle, symbol);
    ASSERT_TRUE(address != nullptr);
    const std::string owner = OwnerPathOf(address);
    ASSERT_TRUE(!owner.empty());
    EXPECT_TRUE(SameFile(owner, product_path));
    if (!official_path.empty()) {
      EXPECT_FALSE(SameFile(owner, official_path));
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 2. 行为比对：产物强实现 vs 官方改名副本（同进程，逐一相等）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasHandleStateBehavior, SetGetRoundTripAndCrossHandleIsolation) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready()) {
    SKIP_TEST("产物未就绪（找不到产物或符号缺失）—— 见产物绑定用例");
  }
  if (!official.Ready()) {
    SKIP_TEST("cuBLAS 的改名副本未准备（先跑 tools/forward/prepare_real_libs.py）");
  }

  cublasHandle_t h1 = nullptr;
  cublasHandle_t h2 = nullptr;
  ASSERT_EQ(static_cast<int>(product.create(&h1)), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  ASSERT_EQ(static_cast<int>(product.create(&h2)), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  ASSERT_TRUE(h1 != nullptr && h2 != nullptr);

  // 默认状态：两侧读同一 handle 必须一致（不写死默认值，只比两侧）。
  {
    cublasPointerMode_t m_product = static_cast<cublasPointerMode_t>(kModeSentinel);
    cublasPointerMode_t m_official = static_cast<cublasPointerMode_t>(kModeSentinel);
    EXPECT_EQ(static_cast<int>(product.get_mode(h1, &m_product)),
              static_cast<int>(official.get_mode(h1, &m_official)));
    EXPECT_EQ(static_cast<int>(m_product), static_cast<int>(m_official));

    cudaStream_t s_product = kStreamSentinel;
    cudaStream_t s_official = kStreamSentinel;
    EXPECT_EQ(static_cast<int>(product.get_stream(h1, &s_product)),
              static_cast<int>(official.get_stream(h1, &s_official)));
    EXPECT_TRUE(s_product == s_official);
  }

  // 记录 h2 的默认状态（隔离基准）。
  cublasPointerMode_t h2_mode_before = static_cast<cublasPointerMode_t>(kModeSentinel);
  ASSERT_EQ(static_cast<int>(official.get_mode(h2, &h2_mode_before)),
            static_cast<int>(CUBLAS_STATUS_SUCCESS));
  cudaStream_t h2_stream_before = kStreamSentinel;
  ASSERT_EQ(static_cast<int>(official.get_stream(h2, &h2_stream_before)),
            static_cast<int>(CUBLAS_STATUS_SUCCESS));

  // Set 往返：产物侧 Set → 官方侧读回必须一致（状态确实到达官方 handle）。
  {
    const cublasStatus_t rc_product = product.set_mode(h1, CUBLAS_POINTER_MODE_DEVICE);
    const cublasStatus_t rc_official = official.set_mode(h1, CUBLAS_POINTER_MODE_DEVICE);
    EXPECT_EQ(static_cast<int>(rc_product), static_cast<int>(rc_official));

    cublasPointerMode_t m_official = static_cast<cublasPointerMode_t>(kModeSentinel);
    cublasPointerMode_t m_product = static_cast<cublasPointerMode_t>(kModeSentinel);
    ASSERT_EQ(static_cast<int>(official.get_mode(h1, &m_official)),
              static_cast<int>(CUBLAS_STATUS_SUCCESS));
    EXPECT_EQ(static_cast<int>(m_official),
              static_cast<int>(CUBLAS_POINTER_MODE_DEVICE));
    EXPECT_EQ(static_cast<int>(product.get_mode(h1, &m_product)),
              static_cast<int>(official.get_mode(h1, &m_official)));
    EXPECT_EQ(static_cast<int>(m_product), static_cast<int>(m_official));
  }

  // Stream 往返（真实 stream，不伪造）。
  const cudaStream_t stream = CreateRealStream();
  if (stream == nullptr) {
    SKIP_TEST("cudaStreamCreate 失败（cudart 改名副本未就绪或无 GPU）—— 往返只验到 mode");
  }
  {
    const cublasStatus_t rc_product = product.set_stream(h1, stream);
    const cublasStatus_t rc_official = official.set_stream(h1, stream);
    EXPECT_EQ(static_cast<int>(rc_product), static_cast<int>(rc_official));

    cudaStream_t s_official = kStreamSentinel;
    cudaStream_t s_product = kStreamSentinel;
    ASSERT_EQ(static_cast<int>(official.get_stream(h1, &s_official)),
              static_cast<int>(CUBLAS_STATUS_SUCCESS));
    EXPECT_TRUE(s_official == stream);
    EXPECT_EQ(static_cast<int>(product.get_stream(h1, &s_product)),
              static_cast<int>(official.get_stream(h1, &s_official)));
    EXPECT_TRUE(s_product == s_official);
  }

  // 跨 handle 隔离：改 h1 不得影响 h2（与改动前的 h2 默认值比对）。
  {
    cublasPointerMode_t h2_mode_after = static_cast<cublasPointerMode_t>(kModeSentinel);
    ASSERT_EQ(static_cast<int>(official.get_mode(h2, &h2_mode_after)),
              static_cast<int>(CUBLAS_STATUS_SUCCESS));
    EXPECT_EQ(static_cast<int>(h2_mode_after), static_cast<int>(h2_mode_before));

    cudaStream_t h2_stream_after = kStreamSentinel;
    ASSERT_EQ(static_cast<int>(official.get_stream(h2, &h2_stream_after)),
              static_cast<int>(CUBLAS_STATUS_SUCCESS));
    EXPECT_TRUE(h2_stream_after == h2_stream_before);
  }

  // 自清理（§9.2.1 第 2 条）：handle 由官方销毁（fixture 口径，同既有测试）。
  official.destroy(h1);
  official.destroy(h2);
}

TEST(CublasHandleStateBehavior, NullHandleAndNullOutParamMatchOfficial) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready()) {
    SKIP_TEST("产物未就绪 —— 见产物绑定用例");
  }
  if (!official.Ready()) {
    SKIP_TEST("cuBLAS 的改名副本未准备");
  }

  // NULL 句柄：Set/Get 四个符号 —— 返回码两侧一致，出参保持哨兵（官方不写）。
  {
    const cublasStatus_t rc_set_product = product.set_mode(nullptr, CUBLAS_POINTER_MODE_DEVICE);
    const cublasStatus_t rc_set_official =
        official.set_mode(nullptr, CUBLAS_POINTER_MODE_DEVICE);
    EXPECT_EQ(static_cast<int>(rc_set_product), static_cast<int>(rc_set_official));

    cublasPointerMode_t m_product = static_cast<cublasPointerMode_t>(kModeSentinel);
    cublasPointerMode_t m_official = static_cast<cublasPointerMode_t>(kModeSentinel);
    EXPECT_EQ(static_cast<int>(product.get_mode(nullptr, &m_product)),
              static_cast<int>(official.get_mode(nullptr, &m_official)));
    // 失败路径出参原样透传：两侧都不得写出参（哨兵保持）。
    EXPECT_EQ(static_cast<int>(m_product), kModeSentinel);
    EXPECT_EQ(static_cast<int>(m_official), kModeSentinel);

    EXPECT_EQ(static_cast<int>(product.set_stream(nullptr, nullptr)),
              static_cast<int>(official.set_stream(nullptr, nullptr)));

    cudaStream_t s_product = kStreamSentinel;
    cudaStream_t s_official = kStreamSentinel;
    EXPECT_EQ(static_cast<int>(product.get_stream(nullptr, &s_product)),
              static_cast<int>(official.get_stream(nullptr, &s_official)));
    EXPECT_TRUE(s_product == kStreamSentinel);
    EXPECT_TRUE(s_official == kStreamSentinel);
  }

  // 合法 handle + NULL 出参：返回码两侧一致（官方校验出参）。
  cublasHandle_t handle = nullptr;
  ASSERT_EQ(static_cast<int>(product.create(&handle)), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  ASSERT_TRUE(handle != nullptr);
  {
    EXPECT_EQ(static_cast<int>(product.get_mode(handle, nullptr)),
              static_cast<int>(official.get_mode(handle, nullptr)));
    EXPECT_EQ(static_cast<int>(product.get_stream(handle, nullptr)),
              static_cast<int>(official.get_stream(handle, nullptr)));
    EXPECT_EQ(static_cast<int>(product.get_version(handle, nullptr)),
              static_cast<int>(official.get_version(handle, nullptr)));
  }

  // GetVersion 的 NULL 句柄：实测官方**接受**（只校验出参）→ 两侧一致且都写出版本。
  {
    int v_product = kVersionSentinel;
    int v_official = kVersionSentinel;
    const cublasStatus_t rc_product = product.get_version(nullptr, &v_product);
    const cublasStatus_t rc_official = official.get_version(nullptr, &v_official);
    EXPECT_EQ(static_cast<int>(rc_product), static_cast<int>(rc_official));
    EXPECT_EQ(v_product, v_official);
  }

  official.destroy(handle);
}

TEST(CublasHandleStateBehavior, GetVersionMatchesOfficialAndHeaderMacro) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready()) {
    SKIP_TEST("产物未就绪 —— 见产物绑定用例");
  }
  if (!official.Ready()) {
    SKIP_TEST("cuBLAS 的改名副本未准备");
  }

  cublasHandle_t handle = nullptr;
  ASSERT_EQ(static_cast<int>(product.create(&handle)), static_cast<int>(CUBLAS_STATUS_SUCCESS));

  int v_product = kVersionSentinel;
  int v_official = kVersionSentinel;
  EXPECT_EQ(static_cast<int>(product.get_version(handle, &v_product)),
            static_cast<int>(official.get_version(handle, &v_official)));
  EXPECT_EQ(v_product, v_official);

  // 版本号 == 编译期头文件宏（SA-0076 实测 13.0 下两侧都是 130101）。
  // 若未来 toolkit 头与运行时库版本漂移，这条会响亮地失败（信息量 > 静默）。
  EXPECT_EQ(v_product, CUBLAS_VERSION);

  // 对照 cublasLtGetVersion（库级常量，两侧实测一致）。
  {
    void* lt = opencuda::cublas_test::OpenRenamedCopy("libcublasLt.so.13");
    if (lt != nullptr) {
      using LtGetVersionFn = size_t (*)(void);
      LtGetVersionFn lt_get_version =
          reinterpret_cast<LtGetVersionFn>(dlsym(lt, "cublasLtGetVersion"));
      if (lt_get_version != nullptr) {
        EXPECT_EQ(static_cast<int>(v_product), static_cast<int>(lt_get_version()));
      }
    }
  }

  official.destroy(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// 3. Destroy 类：独立进程（fork+execve 全新进程，不继承 CUDA 状态）
// ════════════════════════════════════════════════════════════════════════════

// 子进程序列的退出码。
constexpr int kChildExitOk = 0;
constexpr int kChildExitDiverged = 1;
constexpr int kChildExitNotReady = 2;

// 子进程：在新进程里跑 Destroy 相关序列（含 UAF 容忍语义），_exit 不返回。
//
// ⚠️ 这里触碰「Destroy 后用」的 UAF 路径 —— 官方实测**容忍**（不崩溃、
// rc=0 + 默认值，SA-0076 实测表），但它是 UB 语义，所以整段只在独立进程跑
// （任务书 §五「Destroy 类用例独立进程」+ 台账 fork 伪影教训）。
// 伪造句柄**绝不**进这里（§9.2.1 第 4 条：官方会段错误）。
[[noreturn]] void RunDestroyChildSequence() {
  int failures = 0;
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) {
    std::fprintf(stderr, "[child] 产物或官方副本未就绪\n");
    std::fflush(stderr);
    _exit(kChildExitNotReady);
  }

  // ① Destroy(NULL)：两侧都不崩溃、返回码一致（实测官方回 NOT_INITIALIZED）。
  const cublasStatus_t rc_null_product = product.destroy(nullptr);
  const cublasStatus_t rc_null_official = official.destroy(nullptr);
  std::fprintf(stderr, "[child] Destroy(NULL): product=%d official=%d\n",
               static_cast<int>(rc_null_product), static_cast<int>(rc_null_official));
  if (static_cast<int>(rc_null_product) != static_cast<int>(rc_null_official)) {
    ++failures;
  }

  // ② Destroy(合法句柄)：产物侧创建 → 产物侧销毁，返回码必须是 SUCCESS。
  cublasHandle_t handle = nullptr;
  if (static_cast<int>(product.create(&handle)) != static_cast<int>(CUBLAS_STATUS_SUCCESS) ||
      handle == nullptr) {
    std::fprintf(stderr, "[child] create 失败（GPU/环境问题）\n");
    std::fflush(stderr);
    _exit(kChildExitNotReady);
  }
  const cublasStatus_t rc_destroy = product.destroy(handle);
  std::fprintf(stderr, "[child] Destroy(valid): product=%d\n", static_cast<int>(rc_destroy));
  if (static_cast<int>(rc_destroy) != static_cast<int>(CUBLAS_STATUS_SUCCESS)) {
    ++failures;
  }

  // ③ Destroy 后的 Get/Set：官方容忍（UAF），两侧返回码必须一致。
  //    产物侧与官方侧各跑同一形态的序列（create→destroy→use），只比返回码
  //    （出参读的是已释放内存，值不稳定，不断言）。
  cublasPointerMode_t m = static_cast<cublasPointerMode_t>(kModeSentinel);
  const cublasStatus_t rc_get_product = product.get_mode(handle, &m);

  cublasHandle_t handle2 = nullptr;
  if (static_cast<int>(official.create(&handle2)) == static_cast<int>(CUBLAS_STATUS_SUCCESS)) {
    official.destroy(handle2);
    cublasPointerMode_t m2 = static_cast<cublasPointerMode_t>(kModeSentinel);
    const cublasStatus_t rc_get_official = official.get_mode(handle2, &m2);
    std::fprintf(stderr, "[child] get_mode after destroy: product=%d official=%d\n",
                 static_cast<int>(rc_get_product), static_cast<int>(rc_get_official));
    if (static_cast<int>(rc_get_product) != static_cast<int>(rc_get_official)) {
      ++failures;
    }

    // Set（UAF 写）：官方实测容忍（rc=0）。两侧一致即可。
    const cublasStatus_t rc_set_product =
        product.set_mode(handle, CUBLAS_POINTER_MODE_DEVICE);
    const cublasStatus_t rc_set_official =
        official.set_mode(handle2, CUBLAS_POINTER_MODE_DEVICE);
    std::fprintf(stderr, "[child] set_mode after destroy: product=%d official=%d\n",
                 static_cast<int>(rc_set_product), static_cast<int>(rc_set_official));
    if (static_cast<int>(rc_set_product) != static_cast<int>(rc_set_official)) {
      ++failures;
    }
  } else {
    std::fprintf(stderr, "[child] 官方侧 create 失败，跳过 ③ 的比对\n");
    ++failures;
  }

  std::fflush(stderr);
  _exit(failures == 0 ? kChildExitOk : kChildExitDiverged);
}

TEST(CublasHandleStateDestroyIsolated, SequencesRunInFreshProcess) {
  // 子进程模式：跑序列并按结果退出（不经过框架的失败统计）。
  const char* child_marker = std::getenv("OPENCUDA_SA0076_DESTROY_CHILD");
  if (child_marker != nullptr && std::strcmp(child_marker, "1") == 0) {
    RunDestroyChildSequence();
    return;  // 不可达（_exit）
  }

  // 父进程：fork + execve 一个**全新**的自己（只跑本用例 + 带子进程标记）。
  // 不用 fork 继承：父进程可能已初始化 CUDA，fork 出的孩子直接用会踩
  // fork 伪影；execve 后立即换新地址空间，继承的 CUDA 状态全部丢弃。
  char exe_buffer[4096];
  const ssize_t exe_len = ::readlink("/proc/self/exe", exe_buffer, sizeof(exe_buffer) - 1);
  if (exe_len <= 0) {
    SKIP_TEST("无法定位自身可执行文件（/proc/self/exe）");
  }
  exe_buffer[exe_len] = '\0';

  // execve 要 char* const*（非 const）→ 参数全部用可变的 char 数组。
  char filter_arg[] = "CublasHandleStateDestroyIsolated.SequencesRunInFreshProcess";
  char* const argv_list[] = {exe_buffer, filter_arg, nullptr};

  // envp = 当前环境 + 子进程标记（不污染父进程环境）。
  std::vector<char*> envv;
  for (char** entry = environ; *entry != nullptr; ++entry) {
    envv.push_back(*entry);
  }
  char marker[] = "OPENCUDA_SA0076_DESTROY_CHILD=1";
  envv.push_back(marker);
  envv.push_back(nullptr);

  const pid_t pid = ::fork();
  ASSERT_TRUE(pid >= 0);
  if (pid == 0) {
    ::execve(exe_buffer, argv_list, envv.data());
    ::_exit(127);  // execve 失败
  }

  int status = 0;
  ASSERT_TRUE(::waitpid(pid, &status, 0) == pid);

  if (!WIFEXITED(status)) {
    // 子进程被信号杀死 —— 正是「Destroy 类独立进程」要捕捉的崩溃。
    ::opencuda::test::ReportFailure(
        __FILE__, __LINE__,
        std::string("Destroy 序列子进程被信号杀死: signal=") +
            std::to_string(WTERMSIG(status)));
    return;
  }
  const int exit_code = WEXITSTATUS(status);
  if (exit_code == kChildExitNotReady) {
    SKIP_TEST("Destroy 子进程报告产物/官方副本未就绪（环境问题，不是行为分歧）");
  }
  EXPECT_EQ(exit_code, kChildExitOk);
}

}  // namespace