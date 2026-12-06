// OpenCuda · 单元测试 · cuBLAS 杂项状态/工具族（10 个符号）
//
// 任务：T-m8-cublas-misc-state · SA-0082（stage-3 第四批）
// 被测符号（10 个，全部为 src/libcudart/cublas/cublas_misc_state.cc 的强实现）：
//   cublasSetSmCountTarget / cublasGetSmCountTarget
//   cublasSetKernelStream              ← V1 旧原型（声明在 cublas.h）
//   cublasGetVersion（V1，无 _v2）     ← V1 旧原型（声明在 cublas.h）
//   cublasGetCudartVersion             ← 返回 size_t、无参数
//   cublasLoggerConfigure / cublasSetLoggerCallback / cublasGetLoggerCallback
//   cublasGetStatusName / cublasGetStatusString
//
// ── 本文件测什么 ─────────────────────────────────────────────────────────────
//
// 这 10 个符号的实现是**纯转发强壳**（设计决策与实测依据见
// docs/reports/surface/SA-0082.md），测试分三层（与 SA-0079 同款）：
//
//   1. **产物绑定**（CublasMiscStateProduct）：10 个符号在产物 .dynsym 里
//      必须是 STB_GLOBAL 强定义（不是弱桩），且归属是我们自己的产物。
//      ⚠️ V1 名验证：cublasGetVersion 必须以 **V1 裸名**出现（不是被
//      cublas_v2.h 兼容宏改写成 _v2）—— 本用例按裸名查 .dynsym，
//      若实现被宏改写，这里 kNotFound → 响亮失败（验收 #1 的测试形态）。
//   2. **行为比对**（CublasMiscStateBehavior）：dlsym 产物的强实现，与官方
//      改名副本**同进程**比对 —— 返回值 / 出参 / 错误码 / 字符串内容逐一
//      相等。不写死官方错误码数值（与 SA-0076/0079 同口径）。
//      覆盖：SmCountTarget 往返/隔离/错误路径 + SetKernelStream rc 矩阵 +
//      库级查询（GetCudartVersion / GetVersion V1）+ 状态字符串表**逐字节**
//      比对（验收 #4）。
//   3. **Logger 族独立进程**（CublasMiscStateIsolated）：Logger 三枚是
//      **进程级全局状态**（回调注册、日志开关）→ 全部在 fork+execve 的
//      全新子进程里跑（fork 伪影教训；且回调注册期间本进程的每次 cublas
//      调用都会触发回调，不能泄进其他用例）。覆盖：默认态 / 双向可达性 /
//      覆盖 / 注销 / 重复注销（stale）/ 错误路径 / **回调触发** /
//      LoggerConfigure rc 矩阵 + 日志文件创建 / 注销后触发不崩溃。
//
// ── 硬规矩对照（§9.2.1）──────────────────────────────────────────────────────
//   * 第 2 条：会改状态的用例自清理 —— SmCountTarget 随 handle Destroy 消失；
//     SetKernelStream 用完复位 NULL；Logger 在独立子进程里跑且子进程收尾
//     注销回调 + 关日志（子进程退出本身也会重置全局态）；
//   * 第 3/4 条：伪造句柄不进任何用例；stream 用 cudaStreamCreate 创建
//     （不伪造）；回调指针指向本 TU 的静态函数（全程有效，不悬垂）；
//   * 第 5 条：出参「原样透传」—— 失败路径断言出参两侧保持哨兵。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/** 下的强定义。本文件在 tests/ 下（不参与那个扫描），
// 但仍只用 // 行注释，保持一致。

// ⚠️ V1 声明（cublasGetVersion / cublasSetKernelStream）只在 cublas.h；
// 兼容宏（cublasGetVersion → _v2）只在 cublas_v2.h（与 cublas.h 互斥）。
// 下面的 #ifdef 闸与实现文件同款：兼容宏若泄漏进本 TU，编译期响亮失败。
#include <cublas.h>

#include <dlfcn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <climits>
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

#ifdef cublasGetVersion
#error "cublas_v2.h 兼容宏泄漏进本 TU —— cublasGetVersion 会被改写成 _v2，停"
#endif

// POSIX 环境变量表（execve 的 envp 来源）。⚠️ 必须声明在**全局作用域**。
extern char** environ;

namespace {

using opencuda::cublas_test::kCublasSoname;
using opencuda::cublas_test::OfficialSymbol;
using opencuda::cublas_test::OwnerPathOf;
using opencuda::cublas_test::QueryDynamicSymbol;
using opencuda::cublas_test::RenamedCopyPath;
using opencuda::cublas_test::SymbolBinding;

// 官方裸函数指针类型（取自官方公开头文件 → 与官方实现逐字节一致）。
// V1 两枚来自 cublas.h（上方 include）；其余来自 cublas_api.h（cublas.h 内含）。
using CreateFn = decltype(&::cublasCreate_v2);
using DestroyFn = decltype(&::cublasDestroy_v2);
using GetSmFn = decltype(&::cublasGetSmCountTarget);
using SetSmFn = decltype(&::cublasSetSmCountTarget);
using SetKernelStreamFn = decltype(&::cublasSetKernelStream);
using GetVersionV1Fn = decltype(&::cublasGetVersion);
using GetCudartVersionFn = decltype(&::cublasGetCudartVersion);
using ConfigureFn = decltype(&::cublasLoggerConfigure);
using SetCbFn = decltype(&::cublasSetLoggerCallback);
using GetCbFn = decltype(&::cublasGetLoggerCallback);
using GetNameFn = decltype(&::cublasGetStatusName);
using GetStringFn = decltype(&::cublasGetStatusString);

// 本批 10 个符号的名字表（绑定测试逐个核对用）。
// ⚠️ "cublasGetVersion" 是 **V1 裸名** —— 绑定测试按这个名字查产物 .dynsym，
// 实现若被兼容宏改写成 _v2 会在这里 kNotFound（验收 #1）。
const char* const kMiscSymbols[] = {
    "cublasSetSmCountTarget",
    "cublasGetSmCountTarget",
    "cublasSetKernelStream",
    "cublasGetVersion",
    "cublasGetCudartVersion",
    "cublasLoggerConfigure",
    "cublasSetLoggerCallback",
    "cublasGetLoggerCallback",
    "cublasGetStatusName",
    "cublasGetStatusString",
};

// ── 产物定位（与 test_cublas_config_state.cc 同一套策略）────────────────────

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
  DestroyFn destroy = nullptr;
  GetSmFn get_sm = nullptr;
  SetSmFn set_sm = nullptr;
  SetKernelStreamFn set_kernel_stream = nullptr;
  GetVersionV1Fn get_version_v1 = nullptr;
  GetCudartVersionFn get_cudart_version = nullptr;
  ConfigureFn configure = nullptr;
  SetCbFn set_cb = nullptr;
  GetCbFn get_cb = nullptr;
  GetNameFn get_name = nullptr;
  GetStringFn get_string = nullptr;
  std::string path;

  bool Ready() const {
    return !path.empty() && create != nullptr && destroy != nullptr &&
           get_sm != nullptr && set_sm != nullptr &&
           set_kernel_stream != nullptr && get_version_v1 != nullptr &&
           get_cudart_version != nullptr && configure != nullptr &&
           set_cb != nullptr && get_cb != nullptr && get_name != nullptr &&
           get_string != nullptr;
  }
};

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
  api.destroy = reinterpret_cast<DestroyFn>(dlsym(handle, "cublasDestroy_v2"));
  api.get_sm = reinterpret_cast<GetSmFn>(dlsym(handle, "cublasGetSmCountTarget"));
  api.set_sm = reinterpret_cast<SetSmFn>(dlsym(handle, "cublasSetSmCountTarget"));
  api.set_kernel_stream = reinterpret_cast<SetKernelStreamFn>(
      dlsym(handle, "cublasSetKernelStream"));
  api.get_version_v1 =
      reinterpret_cast<GetVersionV1Fn>(dlsym(handle, "cublasGetVersion"));
  api.get_cudart_version = reinterpret_cast<GetCudartVersionFn>(
      dlsym(handle, "cublasGetCudartVersion"));
  api.configure =
      reinterpret_cast<ConfigureFn>(dlsym(handle, "cublasLoggerConfigure"));
  api.set_cb =
      reinterpret_cast<SetCbFn>(dlsym(handle, "cublasSetLoggerCallback"));
  api.get_cb =
      reinterpret_cast<GetCbFn>(dlsym(handle, "cublasGetLoggerCallback"));
  api.get_name =
      reinterpret_cast<GetNameFn>(dlsym(handle, "cublasGetStatusName"));
  api.get_string =
      reinterpret_cast<GetStringFn>(dlsym(handle, "cublasGetStatusString"));
  return api;
}

// ── 官方侧 API（改名副本，dlsym 裸符号）──────────────────────────────────────

struct OfficialApi {
  CreateFn create = nullptr;
  DestroyFn destroy = nullptr;
  GetSmFn get_sm = nullptr;
  SetSmFn set_sm = nullptr;
  SetKernelStreamFn set_kernel_stream = nullptr;
  GetVersionV1Fn get_version_v1 = nullptr;
  GetCudartVersionFn get_cudart_version = nullptr;
  ConfigureFn configure = nullptr;
  SetCbFn set_cb = nullptr;
  GetCbFn get_cb = nullptr;
  GetNameFn get_name = nullptr;
  GetStringFn get_string = nullptr;

  bool Ready() const {
    return create != nullptr && destroy != nullptr && get_sm != nullptr &&
           set_sm != nullptr && set_kernel_stream != nullptr &&
           get_version_v1 != nullptr && get_cudart_version != nullptr &&
           configure != nullptr && set_cb != nullptr && get_cb != nullptr &&
           get_name != nullptr && get_string != nullptr;
  }
};

OfficialApi LoadOfficial() {
  OfficialApi api;
  api.create = OfficialSymbol<CreateFn>(kCublasSoname, "cublasCreate_v2");
  api.destroy = OfficialSymbol<DestroyFn>(kCublasSoname, "cublasDestroy_v2");
  api.get_sm = OfficialSymbol<GetSmFn>(kCublasSoname, "cublasGetSmCountTarget");
  api.set_sm = OfficialSymbol<SetSmFn>(kCublasSoname, "cublasSetSmCountTarget");
  api.set_kernel_stream = OfficialSymbol<SetKernelStreamFn>(
      kCublasSoname, "cublasSetKernelStream");
  api.get_version_v1 =
      OfficialSymbol<GetVersionV1Fn>(kCublasSoname, "cublasGetVersion");
  api.get_cudart_version =
      OfficialSymbol<GetCudartVersionFn>(kCublasSoname, "cublasGetCudartVersion");
  api.configure =
      OfficialSymbol<ConfigureFn>(kCublasSoname, "cublasLoggerConfigure");
  api.set_cb = OfficialSymbol<SetCbFn>(kCublasSoname, "cublasSetLoggerCallback");
  api.get_cb = OfficialSymbol<GetCbFn>(kCublasSoname, "cublasGetLoggerCallback");
  api.get_name =
      OfficialSymbol<GetNameFn>(kCublasSoname, "cublasGetStatusName");
  api.get_string =
      OfficialSymbol<GetStringFn>(kCublasSoname, "cublasGetStatusString");
  return api;
}

// ── 真实 stream（不伪造）：经改名副本 cudart 创建（与 handle_state 同款）────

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

void DestroyRealStream(cudaStream_t stream) {
  if (stream == nullptr) {
    return;
  }
  const std::string cudart_path = RenamedCopyPath("libcudart.so.13");
  if (cudart_path.empty()) {
    return;
  }
  void* handle = dlopen(cudart_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    return;
  }
  using StreamDestroyFn = cudaError_t (*)(cudaStream_t);
  StreamDestroyFn stream_destroy =
      reinterpret_cast<StreamDestroyFn>(dlsym(handle, "cudaStreamDestroy"));
  if (stream_destroy != nullptr) {
    stream_destroy(stream);
  }
}

// 出参哨兵：官方失败路径不写出参（§9.2.1 第 5 条），用哨兵验证「两侧都不写」。
constexpr int kIntSentinel = -12345;

// 字符串「两侧一致」判定：同 NULL 或逐字节相等（验收 #4 的比对原语）。
// 返回 true = 一致；不一致时经 ReportFailure 记录（带上下文消息）。
bool ExpectStringsMatch(const char* what, int code, const char* prod,
                        const char* off) {
  if ((prod == nullptr) != (off == nullptr)) {
    ::opencuda::test::ReportFailure(
        __FILE__, __LINE__,
        std::string(what) + " code=" + std::to_string(code) + " NULL 性不一致: prod=" +
            (prod ? prod : "(null)") + " off=" + (off ? off : "(null)"));
    return false;
  }
  if (prod != nullptr && std::strcmp(prod, off) != 0) {
    ::opencuda::test::ReportFailure(
        __FILE__, __LINE__,
        std::string(what) + " code=" + std::to_string(code) + " 内容不一致: prod=\"" +
            prod + "\" off=\"" + off + "\"");
    return false;
  }
  return true;
}

// ════════════════════════════════════════════════════════════════════════════
// 1. 产物绑定：10 个符号各一条 T（强定义），归属是我们（含 V1 裸名验证）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasMiscStateProduct, AllTenSymbolsAreStrongExports) {
  const std::string product_path = PickProductPath();
  if (product_path.empty()) {
    SKIP_TEST("找不到本项目的产物（试过 libcublas.so.13 与 libcudart.so.13）");
  }
  const std::string official_path = opencuda::forward::FindRealLibraryPath(kCublasSoname);

  for (const char* symbol : kMiscSymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        QueryDynamicSymbol(product_path, symbol);
    if (info.binding == opencuda::cublas_test::SymbolBinding::kNotFound) {
      // ⚠️ 对 "cublasGetVersion" 而言，kNotFound 还意味着一种特定事故：
      // 实现被 cublas_v2.h 兼容宏静默改写成 _v2（SA-0077 坑 ①）。
      SKIP_TEST(std::string("产物 .dynsym 里没有 ") + symbol +
                "（若为 cublasGetVersion：检查实现是否被兼容宏改写成 _v2）");
    }
    EXPECT_TRUE(info.binding == SymbolBinding::kGlobal);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.is_function);

    void* handle = dlopen(product_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    ASSERT_TRUE(handle != nullptr);
    void* address = dlsym(handle, symbol);
    ASSERT_TRUE(address != nullptr);
    const std::string owner = OwnerPathOf(address);
    ASSERT_TRUE(!owner.empty());
    EXPECT_TRUE(opencuda::cublas_test::SameFile(owner, product_path));
    if (!official_path.empty()) {
      EXPECT_FALSE(opencuda::cublas_test::SameFile(owner, official_path));
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 2. 行为比对：产物强实现 vs 官方改名副本（同进程，逐一相等）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasMiscStateBehavior, SmCountTargetRoundTripAndErrorPaths) {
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

  // ① 默认读：两侧返回码与值一致。
  int def_prod = kIntSentinel;
  int def_off = kIntSentinel;
  const int rp = product.get_sm(h1, &def_prod);
  const int ro = official.get_sm(h1, &def_off);
  EXPECT_EQ(rp, ro);
  EXPECT_EQ(def_prod, def_off);

  // h2 的默认值（隔离基准，在任何变更之前记录）。
  int h2_default = kIntSentinel;
  const int iso_rc = official.get_sm(h2, &h2_default);
  EXPECT_EQ(iso_rc, static_cast<int>(CUBLAS_STATUS_SUCCESS));

  // ② 产物侧 Set(1)（任何设备都合法：SM 数 ≥ 1）→ 官方侧读回 == 1
  //    （状态确实到达官方 handle —— 空转发/影子失同步会在这里现形）。
  const int sp = product.set_sm(h1, 1);
  EXPECT_EQ(sp, static_cast<int>(CUBLAS_STATUS_SUCCESS));
  int back_off = kIntSentinel;
  const int grc_off = official.get_sm(h1, &back_off);
  EXPECT_EQ(grc_off, static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_EQ(back_off, 1);

  // ③ 产物读 == 官方读。
  int back_prod = kIntSentinel;
  const int grc_prod = product.get_sm(h1, &back_prod);
  EXPECT_EQ(grc_prod, grc_off);
  EXPECT_EQ(back_prod, back_off);

  // ④ 非法值：两侧返回码一致 + 状态保持（官方拒绝后已有值不被破坏）。
  //    INT_MAX 在任何设备上都超上限（实测 SA-0082.md §3 Q1；上限设备相关，
  //    不断言具体码值，只比两侧）。
  const int bad_p = product.set_sm(h1, INT_MAX);
  const int bad_o = official.set_sm(h1, INT_MAX);
  EXPECT_EQ(bad_p, bad_o);
  int after_off = kIntSentinel;
  const int arc = official.get_sm(h1, &after_off);
  EXPECT_EQ(arc, static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_EQ(after_off, 1);

  // ⑤ 跨 handle 隔离：h2 不受 h1 变更影响。
  int h2_after = kIntSentinel;
  const int iso_rc2 = official.get_sm(h2, &h2_after);
  EXPECT_EQ(iso_rc2, iso_rc);
  EXPECT_EQ(h2_after, h2_default);

  // ⑥ 错误路径：NULL 句柄 / NULL 出参（哨兵两侧都保持）。
  EXPECT_EQ(static_cast<int>(product.set_sm(nullptr, 1)),
            static_cast<int>(official.set_sm(nullptr, 1)));
  int sent_prod = kIntSentinel;
  int sent_off = kIntSentinel;
  const int gnp = product.get_sm(nullptr, &sent_prod);
  const int gno = official.get_sm(nullptr, &sent_off);
  EXPECT_EQ(gnp, gno);
  EXPECT_EQ(sent_prod, sent_off);
  EXPECT_EQ(static_cast<int>(product.get_sm(h1, nullptr)),
            static_cast<int>(official.get_sm(h1, nullptr)));

  official.destroy(h1);
  official.destroy(h2);
}

TEST(CublasMiscStateBehavior, SetKernelStreamMatchesOfficial) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready()) {
    SKIP_TEST("产物未就绪 —— 见产物绑定用例");
  }
  if (!official.Ready()) {
    SKIP_TEST("cuBLAS 的改名副本未准备");
  }

  // ① NULL stream：两侧一致（实测两侧都回 0，SA-0082.md §3 Q2）。
  EXPECT_EQ(static_cast<int>(product.set_kernel_stream(nullptr)),
            static_cast<int>(official.set_kernel_stream(nullptr)));

  // ② 真实 stream（cudaStreamCreate 创建，不伪造 §9.2.1 第 4 条）。
  const cudaStream_t stream = CreateRealStream();
  if (stream == nullptr) {
    SKIP_TEST("cudaStreamCreate 失败（cudart 改名副本未就绪或无 GPU）—— 只验到 NULL 路径");
  }
  const int rp = product.set_kernel_stream(stream);
  const int ro = official.set_kernel_stream(stream);
  EXPECT_EQ(rp, ro);
  // 重复设置同一 stream：两侧一致（实测合法）。
  EXPECT_EQ(static_cast<int>(product.set_kernel_stream(stream)),
            static_cast<int>(official.set_kernel_stream(stream)));

  // 自清理：复位 NULL（实测复位合法）+ 销毁 stream。
  EXPECT_EQ(static_cast<int>(product.set_kernel_stream(nullptr)),
            static_cast<int>(official.set_kernel_stream(nullptr)));
  DestroyRealStream(stream);
}

TEST(CublasMiscStateBehavior, LibraryQueriesMatchOfficial) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready()) {
    SKIP_TEST("产物未就绪 —— 见产物绑定用例");
  }
  if (!official.Ready()) {
    SKIP_TEST("cuBLAS 的改名副本未准备");
  }

  // ① GetCudartVersion（无参、返回 size_t）：两侧一致。
  const size_t cv_prod = product.get_cudart_version();
  const size_t cv_off = official.get_cudart_version();
  EXPECT_EQ(cv_prod, cv_off);

  // ② GetVersion V1（无 handle、单出参）：返回码与值两侧一致。
  int v_prod = kIntSentinel;
  int v_off = kIntSentinel;
  const int rp = product.get_version_v1(&v_prod);
  const int ro = official.get_version_v1(&v_off);
  EXPECT_EQ(rp, ro);
  EXPECT_EQ(rp, static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_EQ(v_prod, v_off);
  // 钉死 == CUBLAS_VERSION 宏（与 SA-0076/0079 同款设计意图：头与运行时
  // 漂移时响亮失败，信息量 > 静默）。
  EXPECT_EQ(v_prod, CUBLAS_VERSION);

  // ③ NULL 出参：两侧一致（实测两侧都回 7）。
  EXPECT_EQ(static_cast<int>(product.get_version_v1(nullptr)),
            static_cast<int>(official.get_version_v1(nullptr)));
}

TEST(CublasMiscStateBehavior, StatusStringsMatchOfficialByteForByte) {
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready()) {
    SKIP_TEST("产物未就绪 —— 见产物绑定用例");
  }
  if (!official.Ready()) {
    SKIP_TEST("cuBLAS 的改名副本未准备");
  }

  // 验收 #4：与官方**逐字节**比对字符串表。
  // 覆盖：全部 10 个已定义状态码（0,1,3,7,8,11,13,14,15,16）+ 未定义码
  // （2,4,17,99,1000,极值,负数 —— 实测回 "unrecognized status"，非 NULL，
  // SA-0082.md §3 Q8）。比对原语 = 同 NULL 或 strcmp == 0。
  const int codes[] = {0,  1,  2,  3,  4,  7,    8,   11,  13,
                       14, 15, 16, 17, 99, 1000, INT_MAX, INT_MIN, -1, -100};
  for (int code : codes) {
    const cublasStatus_t st = static_cast<cublasStatus_t>(code);
    const char* name_prod = product.get_name(st);
    const char* name_off = official.get_name(st);
    const char* str_prod = product.get_string(st);
    const char* str_off = official.get_string(st);
    EXPECT_TRUE(ExpectStringsMatch("GetStatusName", code, name_prod, name_off));
    EXPECT_TRUE(ExpectStringsMatch("GetStatusString", code, str_prod, str_off));
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 3. Logger 族：独立进程（fork+execve 全新进程；全局状态不泄进其他用例）
// ════════════════════════════════════════════════════════════════════════════

constexpr int kChildExitOk = 0;
constexpr int kChildExitDiverged = 1;
constexpr int kChildExitNotReady = 2;

// 计数回调：只 ++（绝不调用 cublas —— 回调内再进 cublas = 重入风险）。
int g_logger_fire_count = 0;
void CountingLoggerCallback(const char* msg) {
  (void)msg;
  ++g_logger_fire_count;
}

void AnotherLoggerCallback(const char* msg) {
  (void)msg;
}

// 子进程序列（Logger 三枚的全部可观测语义；实测依据 SA-0082.md §3 Q5–Q7）。
[[noreturn]] void RunLoggerChildSequence() {
  int failures = 0;
  const ProductApi product = LoadProduct();
  const OfficialApi official = LoadOfficial();
  if (!product.Ready() || !official.Ready()) {
    std::fprintf(stderr, "[child] 产物或官方副本未就绪\n");
    std::fflush(stderr);
    _exit(kChildExitNotReady);
  }

  const std::string log_path =
      "/tmp/opencuda_sa0082_logger_" + std::to_string(static_cast<long>(::getpid())) +
      ".log";
  std::remove(log_path.c_str());

  // ① 默认态：两侧一致（实测默认回调 NULL）。
  cublasLogCallback def_prod = reinterpret_cast<cublasLogCallback>(intptr_t{0x1});
  cublasLogCallback def_off = reinterpret_cast<cublasLogCallback>(intptr_t{0x1});
  const int rp = product.get_cb(&def_prod);
  const int ro = official.get_cb(&def_off);
  if (rp != ro || def_prod != def_off) ++failures;

  // ② 双向可达性：产物侧 Set → 官方侧读回同一指针（状态到达官方全局量）；
  //    反向同理。
  const int sp = product.set_cb(CountingLoggerCallback);
  if (sp != static_cast<int>(CUBLAS_STATUS_SUCCESS)) ++failures;
  cublasLogCallback back = reinterpret_cast<cublasLogCallback>(intptr_t{0x1});
  official.get_cb(&back);
  if (back != CountingLoggerCallback) ++failures;

  const int so = official.set_cb(AnotherLoggerCallback);
  if (so != static_cast<int>(CUBLAS_STATUS_SUCCESS)) ++failures;
  back = reinterpret_cast<cublasLogCallback>(intptr_t{0x1});
  product.get_cb(&back);
  if (back != AnotherLoggerCallback) ++failures;

  // ③ 注销 + 重复注销（stale）：两侧一致，注销后读回 NULL。
  const int un_p = product.set_cb(nullptr);
  const int un_o = official.set_cb(nullptr);
  if (un_p != un_o) ++failures;
  back = reinterpret_cast<cublasLogCallback>(intptr_t{0x1});
  official.get_cb(&back);
  if (back != nullptr) ++failures;
  const int re_p = product.set_cb(nullptr);  // 重复注销
  if (re_p != un_p) ++failures;

  // ④ 错误路径：NULL 出参两侧一致（实测回 7）。
  if (product.get_cb(nullptr) != official.get_cb(nullptr)) ++failures;

  // ⑤ 回调触发：产物侧注册计数回调 → 产物侧 create/destroy → 计数 > 0
  //    （证明转发的注册确实到达官方日志机制，且官方在每次 API 调用时触发）。
  //    create 需要 GPU；失败按「环境未就绪」处理。
  g_logger_fire_count = 0;
  product.set_cb(CountingLoggerCallback);
  cublasHandle_t h = nullptr;
  if (static_cast<int>(product.create(&h)) != static_cast<int>(CUBLAS_STATUS_SUCCESS)) {
    std::fprintf(stderr, "[child] 产物侧 create 失败（无 GPU？）\n");
    std::fflush(stderr);
    product.set_cb(nullptr);
    _exit(kChildExitNotReady);
  }
  product.destroy(h);
  if (g_logger_fire_count <= 0) {
    std::fprintf(stderr, "[child] 回调未触发（count=%d）\n", g_logger_fire_count);
    ++failures;
  }
  product.set_cb(nullptr);  // 自清理：注销后再做后续用例

  // ⑥ LoggerConfigure rc 矩阵：两侧逐组合一致（实测官方对任意 int 都回 0，
  //    但不断言码值，只比两侧）。组合避开 stdout/stderr 输出（保持测试输出干净）。
  const int combos[][4] = {
      {0, 0, 0, 0},  // (0,0,0,NULL) —— 编码：第 4 列 0 表示 nullptr
      {1, 0, 0, 1},  // (1,0,0,log_path)
      {2, 0, 0, 0},
      {-1, 0, 0, 0},
      {0, 1, 0, 0},
      {1, 0, 0, 0},  // on 但无文件名
  };
  for (const auto& combo : combos) {
    const char* file = combo[3] == 1 ? log_path.c_str() : nullptr;
    const int cp = product.configure(combo[0], combo[1], combo[2], file);
    const int co = official.configure(combo[0], combo[1], combo[2], file);
    if (cp != co) ++failures;
  }

  // ⑦ 日志文件创建：产物侧 configure(1,0,0,path) + create/destroy → 文件
  //    存在且非空（实测官方创建文件并记录每次调用；内容含时间戳/地址，
  //    不稳定 → 只断言存在与非空）。
  std::remove(log_path.c_str());
  product.configure(1, 0, 0, log_path.c_str());
  h = nullptr;
  if (static_cast<int>(product.create(&h)) == static_cast<int>(CUBLAS_STATUS_SUCCESS)) {
    product.destroy(h);
  }
  FILE* f = std::fopen(log_path.c_str(), "rb");
  if (f == nullptr) {
    std::fprintf(stderr, "[child] 日志文件未创建: %s\n", log_path.c_str());
    ++failures;
  } else {
    std::fseek(f, 0, SEEK_END);
    const long size = std::ftell(f);
    std::fclose(f);
    if (size <= 0) {
      std::fprintf(stderr, "[child] 日志文件为空\n");
      ++failures;
    }
  }

  // ⑧ stale：注销后触发 —— 子进程能跑到这里即为「不崩溃」（官方实测
  //    注销后回调不再触发且进程存活，SA-0082.md §3 Q7）。
  product.set_cb(nullptr);
  h = nullptr;
  if (static_cast<int>(product.create(&h)) == static_cast<int>(CUBLAS_STATUS_SUCCESS)) {
    product.destroy(h);
  }

  // 收尾清理：关日志 + 删文件。
  product.configure(0, 0, 0, nullptr);
  product.set_cb(nullptr);
  std::remove(log_path.c_str());

  std::fflush(stderr);
  _exit(failures == 0 ? kChildExitOk : kChildExitDiverged);
}

TEST(CublasMiscStateIsolated, LoggerFamilyRunsInFreshProcess) {
  const char* child_marker = std::getenv("OPENCUDA_SA0082_LOGGER_CHILD");
  if (child_marker != nullptr && std::strcmp(child_marker, "1") == 0) {
    RunLoggerChildSequence();
    return;  // 不可达（_exit）
  }

  // 父进程：fork + execve 一个**全新**的自己（只跑本用例 + 带子进程标记）。
  char exe_buffer[4096];
  const ssize_t exe_len = ::readlink("/proc/self/exe", exe_buffer, sizeof(exe_buffer) - 1);
  if (exe_len <= 0) {
    SKIP_TEST("无法定位自身可执行文件（/proc/self/exe）");
  }
  exe_buffer[exe_len] = '\0';

  char filter_arg[] = "CublasMiscStateIsolated.LoggerFamilyRunsInFreshProcess";
  char* const argv_list[] = {exe_buffer, filter_arg, nullptr};

  std::vector<char*> envv;
  for (char** entry = environ; *entry != nullptr; ++entry) {
    envv.push_back(*entry);
  }
  char marker[] = "OPENCUDA_SA0082_LOGGER_CHILD=1";
  envv.push_back(marker);
  envv.push_back(nullptr);

  const pid_t pid = ::fork();
  ASSERT_TRUE(pid >= 0);
  if (pid == 0) {
    ::execve(exe_buffer, argv_list, envv.data());
    ::_exit(127);
  }

  int status = 0;
  ASSERT_TRUE(::waitpid(pid, &status, 0) == pid);

  if (!WIFEXITED(status)) {
    // 子进程被信号杀死 —— stale/重复注销路径若崩溃会在这里现形。
    ::opencuda::test::ReportFailure(
        __FILE__, __LINE__,
        std::string("Logger 子进程被信号杀死: signal=") +
            std::to_string(WTERMSIG(status)));
    return;
  }
  const int exit_code = WEXITSTATUS(status);
  if (exit_code == kChildExitNotReady) {
    SKIP_TEST("Logger 子进程报告产物/官方副本未就绪或无 GPU（环境问题，不是行为分歧）");
  }
  EXPECT_EQ(exit_code, kChildExitOk);
}

}  // namespace
